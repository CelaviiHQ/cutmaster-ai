"""Analyze pipeline endpoints: POST /analyze, GET /events/{run_id}, GET /state/{run_id}."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from ....cutmaster.core import state
from ....cutmaster.core.pipeline import run_analyze
from ....logging_setup import with_run_id
from ._gate import READ_TIMEOUT_S, gated_thread
from ._models import AnalyzeRequest, AnalyzeResponse, RunId
from ._sensory_gates import layer_audio_enabled, layer_c_enabled, preset_to_cut_intent

log = logging.getLogger("cutmaster-ai.http.cutmaster")

router = APIRouter()


def _resolve_sensory_layers(body: AnalyzeRequest) -> tuple[bool, bool]:
    """Resolved ``(layer_c, layer_audio)`` for an analyze request (shared with the estimate)."""
    # v4 Phase 4.4: when the caller supplies sensory_master_enabled but
    # no explicit per-layer overrides, resolve via the matrix against the
    # preset (timeline_mode isn't known yet — use the default "raw_dump"
    # row). Panel callers already send pre-resolved booleans so this is
    # a no-op for them; pure-API callers (scripts, tests) get sane
    # defaults from just toggling master.
    # Resolve sensory layers via the same axis-keyed gate helpers
    # ``build.py`` uses, so analyze + build share one mental model for
    # activation. Tri-state semantics: explicit ``True`` / ``False``
    # always wins; ``None`` (default) follows the matrix row for the
    # preset's collapsed cut intent + ``raw_dump`` placeholder mode (the
    # actual timeline mode isn't known until build).
    cut_intent = preset_to_cut_intent(body.preset)
    gate_inputs: dict = {
        "sensory_master_enabled": body.sensory_master_enabled,
        "layer_c_enabled": body.layer_c_enabled,
        "layer_a_enabled": None,
        "layer_audio_enabled": body.layer_audio_enabled,
    }
    layer_c_resolved = layer_c_enabled(gate_inputs, cut_intent=cut_intent, timeline_mode="raw_dump")
    layer_audio_resolved = layer_audio_enabled(
        gate_inputs, cut_intent=cut_intent, timeline_mode="raw_dump"
    )
    return layer_c_resolved, layer_audio_resolved


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(body: AnalyzeRequest) -> AnalyzeResponse:
    """Kick off the analyze pipeline in the background, return a run_id.

    The client should then open an SSE connection at ``/cutmaster/events/{run_id}``
    to receive stage progress. Final state is always available at
    ``/cutmaster/state/{run_id}`` once the run finishes.
    """
    run = state.new_run(body.timeline_name, body.preset)
    state.save(run)

    layer_c_resolved, layer_audio_resolved = _resolve_sensory_layers(body)

    log.info(
        "Analyze run %s starting for timeline '%s' (preset=%s, layer_c=%s, layer_audio=%s)",
        run["run_id"],
        body.timeline_name,
        body.preset,
        layer_c_resolved,
        layer_audio_resolved,
    )

    async def _run_with_ctx(run_id: str) -> None:
        # Bind run_id for structured logs inside this task. ContextVars
        # are asyncio-aware so awaits inside run_analyze inherit the id.
        with with_run_id(run_id):
            await run_analyze(
                run_id=run_id,
                timeline_name=body.timeline_name,
                preset=body.preset,
                scrub_params=body.scrub_params,
                per_clip_stt=body.per_clip_stt,
                expected_speakers=body.expected_speakers,
                stt_provider=body.stt_provider,
                layer_c_enabled=layer_c_resolved,
                layer_audio_enabled=layer_audio_resolved,
                video_track=body.video_track,
                audio_track=body.audio_track,
                audio_tracks=body.audio_tracks,
                mix_tracks=body.mix_tracks,
                stt_model=body.stt_model,
                stt_language=body.stt_language,
            )

    task = asyncio.create_task(_run_with_ctx(run["run_id"]))
    # Register so /cancel can .cancel() the in-flight task.
    state.set_task(run["run_id"], task)

    return AnalyzeResponse(run_id=run["run_id"], status="pending")


def _sum_of(rows: list, *keys: str) -> float | None:
    """Sum the first of ``keys`` that any row carries; ``None`` when none does."""
    for key in keys:
        vals = [r[key] for r in rows if isinstance(r.get(key), int | float)]
        if vals:
            return float(sum(vals))
    return None


def _confirm_threshold_frames() -> int:
    """Frames below which the Analyze confirm is skipped (``CUTMASTER_ESTIMATE_CONFIRM_FRAMES``).

    Default 0: the confirm shows whenever a sensory layer is on.
    """
    try:
        return max(0, int(os.environ.get("CUTMASTER_ESTIMATE_CONFIRM_FRAMES", "0")))
    except ValueError:
        return 0


def normalise_estimate(raw: dict) -> dict:
    """Flatten L8's ``estimate_for_run`` result into the panel's ``{frames, calls, ...}``.

    L8's shape is ``{layers: [{name, frames, calls, input_tokens_est, output_tokens_est,
    audio_seconds, est_cost_usd}], totals, assumptions}``; a total the estimator already
    computed wins over a sum of the layers.  ``cost_estimate`` is ``None`` when nothing was
    priced (never ``0``, which would read as free).
    """
    layers = [r for r in (raw.get("layers") or []) if isinstance(r, dict)]
    totals = raw.get("totals") if isinstance(raw.get("totals"), dict) else {}

    def pick(*total_keys: str, layer_keys: tuple[str, ...]) -> float | None:
        for key in total_keys:
            if isinstance(totals.get(key), int | float):
                return float(totals[key])
        return _sum_of(layers, *layer_keys)

    tin = pick("input_tokens_est", layer_keys=("input_tokens_est",))
    tout = pick("output_tokens_est", layer_keys=("output_tokens_est",))
    tokens = pick("tokens_estimate", layer_keys=())
    if tokens is None and (tin is not None or tout is not None):
        tokens = (tin or 0.0) + (tout or 0.0)
    cost = pick("est_cost_usd", "cost_estimate", layer_keys=("est_cost_usd",))
    # The estimator sums the priced layers and says whether every layer was priced; a sum of
    # nothing priced is "unknown", not "free".
    complete = bool(totals.get("cost_complete", cost is not None))
    if cost is not None and cost == 0 and not complete:
        cost = None
    return {
        "frames": int(pick("frames", layer_keys=("frames",)) or 0),
        "calls": int(pick("calls", layer_keys=("calls",)) or 0),
        "tokens_estimate": int(tokens or 0),
        "cost_estimate": cost,
        "cost_complete": complete,
        "layers": layers,
        "assumptions": raw.get("assumptions") or [],
    }


@router.post("/analyze/estimate")
async def analyze_estimate(body: AnalyzeRequest) -> dict:
    """Preview what Analyze would send, before it sends it (a preview, not a gate).

    Takes the same body as ``POST /analyze`` and answers ``{frames, calls, tokens_estimate,
    cost_estimate, layers, assumptions, needs_confirm, ...}`` from the analyze cost estimator
    (``core.estimate.estimate_for_run``), which reads cheap counts from the timeline and
    makes no model call.  ``needs_confirm`` is true when a sensory layer is on and the frame
    count reaches ``CUTMASTER_ESTIMATE_CONFIRM_FRAMES`` (default 0: always, unless the
    layers would send nothing).  501
    ``ESTIMATE_UNAVAILABLE`` when the estimator is not installed in this build.
    """
    try:
        estimate_mod = importlib.import_module("cutmaster_ai.cutmaster.core.estimate")
        estimator = estimate_mod.estimate_for_run
    except (ImportError, AttributeError) as exc:
        raise HTTPException(
            status_code=501,
            detail={
                "code": "ESTIMATE_UNAVAILABLE",
                "message": "no analyze estimator in this build",
            },
        ) from exc

    layer_c, layer_audio = _resolve_sensory_layers(body)
    # A run record in memory only: the estimator reads the same fields a saved run would carry.
    probe = state.new_run(body.timeline_name, body.preset)
    probe.update(
        {
            "video_track": body.video_track,
            "audio_track": body.audio_track,
            "stt_provider": body.stt_provider,
            "stt_model": body.stt_model,
            "per_clip_stt": body.per_clip_stt,
            "layer_c_enabled": layer_c,
            "layer_audio_enabled": layer_audio,
            "sensory_master_enabled": body.sensory_master_enabled,
        }
    )
    try:
        raw = await gated_thread(
            "panel:analyze-estimate", estimator, probe, gate_timeout=READ_TIMEOUT_S
        )
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("analyze estimate failed for '%s'", body.timeline_name)
        raise HTTPException(status_code=500, detail=f"estimate failed: {exc}") from exc

    out = normalise_estimate(raw if isinstance(raw, dict) else {})
    n_tracks = len(set(body.audio_tracks or []))
    if n_tracks >= 2:
        out["assumptions"] = [
            *out["assumptions"],
            f"stt: priced for one audio track; {n_tracks} tracks are transcribed, "
            f"so about {n_tracks}x that audio is billed",
        ]
    layers_on = bool(layer_c or layer_audio)
    threshold = _confirm_threshold_frames()
    out.update(
        {
            "layer_c_enabled": layer_c,
            "layer_audio_enabled": layer_audio,
            "confirm_threshold_frames": threshold,
            "needs_confirm": layers_on
            and (out["frames"] > 0 or out["calls"] > 0)
            and out["frames"] >= threshold,
        }
    )
    return out


@router.get("/events/{run_id}")
async def events(run_id: RunId):
    """SSE stream of pipeline events for a run.

    The stream closes when a ``done`` or ``error`` event arrives.
    """
    if state.load(run_id) is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")

    queue = state.get_queue(run_id)

    # Close on "cancelled" too so clients that cancel mid-run get a clean
    # terminal event instead of waiting on the keepalive.
    _TERMINAL_STAGES = {"done", "error", "cancelled"}

    async def gen():
        # Replay any events that already fired before the subscriber arrived.
        # Only send the historical ones; live events continue from the queue.
        persisted = state.load(run_id) or {}
        for past in persisted.get("events", []):
            yield {
                "event": past.get("stage", "event"),
                "data": json.dumps(past),
            }
            if past.get("stage") in _TERMINAL_STAGES:
                return

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=300.0)
            except TimeoutError:
                yield {"event": "keepalive", "data": "{}"}
                continue

            yield {
                "event": event.get("stage", "event"),
                "data": json.dumps(event),
            }
            if event.get("stage") in _TERMINAL_STAGES:
                state.drop_queue(run_id)
                return

    return EventSourceResponse(gen())


@router.get("/state/{run_id}")
async def get_state(run_id: RunId) -> dict:
    """Return the current persisted state for a run (including full transcript)."""
    data = state.load(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return data


@router.post("/cancel/{run_id}")
async def cancel(run_id: RunId) -> dict:
    """Mark a run as cancelled. v3-2.2.

    This does NOT hard-abort any in-flight LLM / STT request — those complete
    on their own and become orphaned results. The marker is advisory: the UI
    uses it to free the user to return to the Preset screen immediately, and
    any subscribers to the SSE stream receive a terminal ``cancelled`` event
    so they can tear down their listeners.
    """
    cancel_event = {
        "stage": "cancelled",
        "status": "cancelled",
        "message": "Run cancelled by user",
        "data": None,
    }

    # Track what the mutator observed so we can report dispatch outcome.
    dispatched: dict[str, bool] = {"noop": False, "execute_running": False}

    def _mutate(data: dict) -> None:
        execute = data.get("execute") or {}
        exec_running = execute.get("status") == "running"
        # Top-level 'done' is not terminal: an execute can still fire from
        # a done analyze. Only 'failed' and 'cancelled' are fully terminal
        # — and even then, an in-flight execute wins over the terminal
        # status (rare but possible if something raced).
        top_terminal = data.get("status") in {"failed", "cancelled"}
        if top_terminal and not exec_running:
            dispatched["noop"] = True
            return
        if exec_running:
            # Signal execute_plan's cancel_check to abort at its next
            # checkpoint. The /execute handler then deletes any partially
            # built timeline before returning 409.
            execute["cancel_requested"] = True
            data["execute"] = execute
            dispatched["execute_running"] = True
        data["status"] = "cancelled"
        data["cancelled_at"] = state._now_iso()  # type: ignore[attr-defined]
        state.append_event(data, cancel_event)

    updated = await state.update(run_id, _mutate)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")

    if dispatched["noop"]:
        return {"run_id": run_id, "status": updated["status"], "noop": True}

    # Interrupt the in-flight analyze task at its next await point.
    # cancel_run_task returns False if nothing's registered (e.g. analyze
    # already finished or this run is past build-plan).
    analyze_cancelled = state.cancel_run_task(run_id)

    queue = state.get_queue(run_id)
    try:
        queue.put_nowait(cancel_event)
    except asyncio.QueueFull:  # pragma: no cover — queue is unbounded in practice
        pass

    log.info(
        "Run %s cancelled: analyze_task=%s execute_running=%s",
        run_id,
        analyze_cancelled,
        dispatched["execute_running"],
    )
    return {
        "run_id": run_id,
        "status": "cancelled",
        "noop": False,
        "analyze_task_cancelled": analyze_cancelled,
        "execute_running": dispatched["execute_running"],
    }
