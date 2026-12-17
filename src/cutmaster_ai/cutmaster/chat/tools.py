"""MCP tools for cutting from chat (L8-E-033 to 036).

The chat model makes the editorial decisions the panel's pipeline sends to six LLM calls;
these tools are the deterministic half:

* ``cutmaster_cut_prepare``: transcribe the timeline with Deepgram (cached, priced first),
  find cut-point candidates, return a paged digest and a ``source_fingerprint``.
* ``cutmaster_cut_digest``: the next page of that digest, a skim, or per-word times.
* ``cutmaster_cut_validate_plan``: check a plan and return it normalised, every problem named.
* ``cutmaster_cut_review``: the plan and what it does as a review page (HTML) or plain chat text.
* ``cutmaster_cut_build``: build the approved plan into a new timeline through ``execute_plan``.

The plain functions (``prepare_cut``, ``build_cut`` ...) are what tests and the panel call; the
``@mcp.tool`` wrappers are thin.  Only audio leaves the machine, and only to Deepgram.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

from ... import addressing, resolve_gate
from ...config import mcp
from ...errors import (
    AddressNotFound,
    AmbiguousAddress,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
    safe_resolve_call,
)
from ...resolve import _boilerplate
from ..analysis.audio_cues import analyze_audio_cues
from ..analysis.take_dedup import detect_take_groups
from ..analysis.take_ranking import take_evidence_for_groups
from ..core import cache_sig, state
from ..core.director import CutSegment
from ..core.execute import ExecuteError, SourceTimelineChanged, execute_plan
from ..media.ffmpeg_audio import read_audio_sources, write_segments_wav
from ..media.vfr import detect_vfr
from ..resolve_ops.segments import resolve_segments
from ..resolve_ops.timeline_fingerprint import find_timeline
from ..resolve_ops.track_picker import (
    NoDialogueTrackError,
    NoSourceTrackError,
    pick_audio_tracks,
    pick_video_track,
)
from ..stt.multitrack import transcribe_timeline_tracks
from . import digest as D
from . import guidance, source
from .cost import estimate_transcription
from .plan import validate_plan
from .report import build_cut_report, compact_report, lifts
from .review import render_review_html, render_review_markdown
from .schema import CUT_PLAN_SCHEMA, PLAN_SCHEMA_ID

log = logging.getLogger("cutmaster-ai.cutmaster.chat")

STT_PROVIDER = "deepgram"  # a requirement, not a default: no other engine is offered from chat
STT_CACHE_VERSION = "v1"


class CutRefused(ResolveError):
    """The chat cut refused to go on; ``code`` names why and ``remediation`` what to do."""

    code = "CUT_REFUSED"
    category = "refused"

    def __init__(self, *args, issues: list | None = None, **kw):
        super().__init__(*args, **kw)
        self.issues = list(issues or [])


# ---------------------------------------------------------------------------
# Run storage
# ---------------------------------------------------------------------------

_EXAMPLE_PLAN = {
    "fingerprint": "<source_fingerprint from the overview>",
    "format": "horizontal",
    "segments": [
        {
            "words": [0, 212],
            "drop": ["c4", {"kind": "pause", "min_confidence": "high"}],
            "reason": "why this stays",
        },
        {
            "start_s": 301.2,
            "end_s": 330.8,
            "reason": "a time-based piece must start and end on a word edge",
        },
    ],
    "markers": [{"at_s": 55.2, "name": "B-roll: the shop", "color": "Blue"}],
}


def _load(run_id: str) -> tuple[dict, dict, list[dict]]:
    """``(run, digest, words)`` of a prepared run, or raise."""
    run = state.load(run_id) if isinstance(run_id, str) else None
    chat = (run or {}).get("chat") or {}
    if run is None or "digest" not in chat:
        raise AddressNotFound(
            f"no prepared cut run {run_id!r}: call cutmaster_cut_prepare first",
            unresolved=[run_id],
        )
    return run, chat["digest"], run.get("transcript") or []


def _words_of(response) -> list[dict]:
    return [w.model_dump() for w in response.words]


# ---------------------------------------------------------------------------
# Transcription (Deepgram only), cached by what determines the answer
# ---------------------------------------------------------------------------


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stt_settings() -> tuple[str, str]:
    from ..stt import deepgram

    return deepgram.DEFAULT_MODEL, deepgram.DEFAULT_LANGUAGE


def _stt_cache_path(wav: Path) -> Path:
    model, language = _stt_settings()
    sig = cache_sig.signature(
        "chat_stt",
        provider=STT_PROVIDER,
        model=model,
        language=language,
        audio_sha1=_file_sha1(wav),
    )
    return state.RUN_ROOT / "chat-stt" / f"{sig}.json"


def _transcribe_words(wav: Path) -> list[dict]:
    from ..stt.base import transcribe_audio

    return _words_of(transcribe_audio(wav, None, STT_PROVIDER))


def _cached_transcribe(hits: list[bool]):
    """``wav -> words`` through the local cache; ``hits`` collects whether each call was served from it."""

    def run(wav: Path) -> list[dict]:
        path = _stt_cache_path(Path(wav))
        if path.exists():
            hits.append(True)
            return json.loads(path.read_text())["words"]
        words = _transcribe_words(Path(wav))
        model, _ = _stt_settings()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"provider": STT_PROVIDER, "model": model, "words": words}))
        hits.append(False)
        return words

    return run


def _require_deepgram() -> None:
    from ..stt import deepgram

    if not deepgram.is_configured():
        raise CutRefused(
            "Deepgram is the transcription engine for cutting from chat and DEEPGRAM_API_KEY is not set",
            code="STT_NOT_CONFIGURED",
            category="unsupported",
            remediation="set DEEPGRAM_API_KEY in the environment of the MCP server and call again",
        )


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def _pick_tracks(tl, video_track: int, audio_track: int) -> tuple[int, int]:
    try:
        v = int(video_track) or pick_video_track(tl)
    except NoSourceTrackError as exc:
        raise CutRefused(
            str(exc), code="NO_SOURCE_TRACK", remediation="put the footage on a video track"
        ) from exc
    try:
        a = int(audio_track) or pick_audio_tracks(tl)[0]
    except NoDialogueTrackError as exc:
        raise CutRefused(
            str(exc),
            code="NO_DIALOGUE_TRACK",
            remediation="put dialogue on an audio track or pass audio_track",
        ) from exc
    return v, a


def _vfr_problems(items: list[dict]) -> tuple[list[dict], list[str]]:
    """``(vfr files, files that could not be probed)`` over the picked track's sources."""
    bad: list[dict] = []
    unprobed: list[str] = []
    for path in sorted({it["path"] for it in items if it.get("path")}):
        try:
            result = detect_vfr(Path(path))
        except Exception as exc:  # ffprobe missing, file gone, unreadable
            log.info("chat cut: VFR probe skipped for %s (%s)", path, exc)
            unprobed.append(path)
            continue
        if result.get("is_vfr"):
            bad.append(result)
    return bad, unprobed


def _compute_cues(wav: Path, words: list[dict], tightness: str):
    """``(cues or None, unverified, method or None)`` from the silence analysis; never raises.

    ``method`` is what found the silences (``AudioCueResult.method``: ``vad``, ``rms_gate`` or
    ``fixed``), ``None`` when the audio could not be analysed.
    """
    try:
        result = analyze_audio_cues(wav, words, tightness=tightness)
    except Exception as exc:  # ffmpeg missing or failed: the pauses rest on word timing alone
        log.warning("chat cut: audio cues unavailable (%s)", exc)
        return None, [], None
    return result.cues, list(result.unverified), getattr(result, "method", None)


def prepare_cut(
    timeline: str = "",
    preset: str = "auto",
    video_track: int = 0,
    audio_track: int = 0,
    max_cost_usd: float = 1.0,
    estimate_only: bool = False,
    pause_min_s: float = 0.0,
    page_words: int = D.PAGE_WORDS,
    audio_tracks: list[int] | None = None,
) -> dict:
    """Transcribe and analyse a timeline; store the run; return the overview and the first page."""
    if preset not in guidance.preset_keys():
        raise InvalidAddress(f"unknown preset {preset!r}: choose from {guidance.preset_keys()}")
    _require_deepgram()
    guide = guidance.preset_guidance(preset)
    params = guidance.scrub_params_for(preset)
    wanted = list(dict.fromkeys(int(t) for t in audio_tracks or []))
    multi = len(wanted) >= 2
    if len(wanted) == 1 and not audio_track:
        audio_track = wanted[0]

    # --- Resolve section: reads only, one hold --------------------------------------------
    with resolve_gate.hold("cut_prepare"):
        _, project, _ = _boilerplate()
        if timeline:
            tl = addressing.resolve_timeline(project, timeline)
        else:
            tl = project.GetCurrentTimeline()
            if not tl:
                raise TimelineNotFound("No current timeline.")
        facts = source.timeline_facts(tl)
        v_track, a_track = _pick_tracks(tl, video_track, audio_track)
        items = source.read_video_items(tl, v_track, facts["fps"], facts["start_frame"])
        if not items:
            raise CutRefused(f"video track V{v_track} has no clips", code="NO_SOURCE_TRACK")
        markers = source.read_markers(tl, facts["fps"])
        fingerprint = source.timeline_fingerprint(tl)
        if multi:
            by_track = {t: read_audio_sources(tl, t) for t in wanted}
            segments = [seg for _, segs, _ in by_track.values() for seg in segs]
            skipped_audio = [x for _, _, sk in by_track.values() for x in sk]
        else:
            a_track, segments, skipped_audio = read_audio_sources(tl, a_track)

    unverified: list[dict] = []
    # --- no Resolve handle below (the multi-track call takes the gate itself) ------------
    with resolve_gate.released():
        vfr, unprobed = _vfr_problems(items)
        if vfr:
            raise CutRefused(
                f"{len(vfr)} source file(s) have a variable frame rate: word times would drift from the picture",
                code="VFR_SOURCE",
                remediation="transcode them to constant frame rate and re-link, then prepare again",
                issues=vfr,
            )
        model, language = _stt_settings()
        planned_s = max((s.start_s + s.placed_s for s in segments), default=0.0)
        n_tracks = len(wanted) if multi else 1
        cost = estimate_transcription(planned_s, STT_PROVIDER, model, tracks=n_tracks)
        if estimate_only:
            return {
                "estimate_only": True,
                "timeline": facts["name"],
                "cost": cost,
                "cached": "unknown until the audio is extracted; prepare checks it",
            }
        run = state.new_run(facts["name"], preset)

        def refuse_if_dear(audio_s: float) -> None:
            ceiling = cost["est_cost_usd"]
            if ceiling is not None and ceiling > float(max_cost_usd):
                raise ConfirmationRequired(
                    f"transcribing {audio_s / 60:.1f} min of audio ({n_tracks} track(s)) is estimated at "
                    f"${ceiling:.2f}, over max_cost_usd={max_cost_usd}",
                    remediation=f"call again with max_cost_usd={max(ceiling, 0.01):.2f} to go ahead",
                )

        hits: list[bool] = []
        wav = None
        cues = None
        silence_method = None
        if not multi:
            wav = state.audio_path_for(run["run_id"])
            audio_s = float(write_segments_wav(segments, wav, 16000, 1)["duration_s"])
            cost = estimate_transcription(audio_s, STT_PROVIDER, model)
            if not _stt_cache_path(wav).exists():
                refuse_if_dear(audio_s)
            words = _cached_transcribe(hits)(wav)
            words = [
                w for w in words if w["end_time"] <= audio_s + 0.25
            ]  # a provider can run past the end
        else:
            audio_s = planned_s
            refuse_if_dear(audio_s)
    if multi:
        merged = transcribe_timeline_tracks(
            tl,
            wanted,
            state.audio_path_for(run["run_id"]).parent / run["run_id"],
            mode="separate",
            provider=STT_PROVIDER,
            transcribe_fn=_cached_transcribe(hits),
        )
        words = [w for w in merged["words"] if w["end_time"] <= audio_s + 0.25]
        for track, why in (merged.get("left_out") or {}).items():
            unverified.append(
                {"what": f"audio track A{track}", "why": f"left out of the transcript: {why}"}
            )
        unverified.append(
            {
                "what": "silence under each pause",
                "why": "silence evidence needs one audio track; with several tracks the pauses rest on word timing alone",
            }
        )
    cached = bool(hits) and all(hits)
    if cached:
        cost["est_cost_usd"] = 0.0
        cost["assumptions"].append("transcript served from the local cache: nothing was bought")
    if not words:
        raise CutRefused("the transcript has no words", code="NO_SPEECH")

    with resolve_gate.released():
        ev = D.scrub_evidence(words, params)
        if wav is not None:
            cues, cue_unverified, silence_method = _compute_cues(wav, words, params.tightness)
            unverified += cue_unverified
        pause = float(pause_min_s) if pause_min_s else guidance.pause_min_for(preset)
        candidates, cand_unverified = D.find_candidates(
            words, ev.removed, pause, cues, meta=ev.meta, flagged=ev.flagged
        )
        unverified += [u for u in cand_unverified if not (multi and "silence under" in u["what"])]

    if unprobed:
        unverified.append(
            {
                "what": "constant frame rate",
                "why": f"{len(unprobed)} source file(s) could not be probed with ffprobe",
            }
        )
    if skipped_audio:
        unverified.append(
            {
                "what": "audio items",
                "why": f"{len(skipped_audio)} audio item(s) had no resolvable source and were not transcribed: {skipped_audio[:3]}",
            }
        )
    groups: list[list[int]] = []
    evidence: list[dict] = []
    if 2 <= len(items) <= 60:
        where = D.word_item_indexes(words, items)
        tagged = [{**w, "clip_index": where[i]} for i, w in enumerate(words)]
        groups = detect_take_groups(tagged)
        evidence = take_evidence_for_groups(tagged, groups)
    elif len(items) > 60:
        unverified.append(
            {
                "what": "near-duplicate takes",
                "why": f"{len(items)} clips on the track: the pairwise comparison was skipped",
            }
        )

    duration = max(float(items[-1]["end_s"]), float(words[-1]["end_time"]))
    timeline_row = {**facts, "duration_s": duration, "video_track": v_track, "audio_track": a_track}
    stt = {
        "provider": STT_PROVIDER,
        "model": model,
        "language": language,
        "cached": cached,
        "audio_s": round(audio_s, 1),
        "tracks": wanted if multi else [a_track],
    }
    dg = D.build_digest(
        run_id=run["run_id"],
        words=words,
        items=items,
        candidates=candidates,
        unverified=unverified,
        timeline=timeline_row,
        source_fingerprint=fingerprint,
        pause_min_s=pause,
        removed=ev.removed,
        markers=markers,
        take_groups=groups,
        take_evidence=evidence,
        preset=guide,
        stt=stt,
    )
    run.update(
        status="done",
        video_track=v_track,
        audio_track=a_track,
        transcript=words,
        scrubbed=ev.kept,
        scrub_counts=ev.counts,
        source_timeline_id=facts["id"],
        source_fingerprint=fingerprint,
        take_evidence=evidence,
        unverified=unverified,
        silence_method=silence_method,
        chat={"digest": dg, "builds": []},
    )
    state.save(run)
    return {
        "run_id": run["run_id"],
        "overview": {**D.overview(dg, page_words), "silence_method": silence_method},
        "page": D.digest_page(dg, 0, page_words),
        "cost": cost,
        "plan_schema": PLAN_SCHEMA_ID,
    }


# ---------------------------------------------------------------------------
# validate, review
# ---------------------------------------------------------------------------


def _segment_rows(plan: dict) -> dict:
    """The normalised plan with its segments as rows: a long plan stays small."""
    out = {k: v for k, v in plan.items() if k not in ("segments",)}
    out["segment_columns"] = ["id", "start_s", "end_s", "first_word", "last_word", "seconds"]
    out["segments"] = [
        [s["id"], s["start_s"], s["end_s"], s["first_word"], s["last_word"], s["duration_s"]]
        for s in plan["segments"]
    ]
    return out


def validate_cut_plan(run_id: str, plan) -> dict:
    run, dg, words = _load(run_id)
    if plan in (None, "", {}):
        return {
            "ok": False,
            "issues": [
                {
                    "level": "error",
                    "code": "EMPTY_PLAN",
                    "segment": None,
                    "message": "no plan given; the schema and an example follow",
                }
            ],
            "plan_schema": CUT_PLAN_SCHEMA,
            "example": {**_EXAMPLE_PLAN, "fingerprint": dg["source_fingerprint"]},
        }
    result = validate_plan(plan, dg, words)
    return {
        "ok": result["ok"],
        "plan_id": result["plan_id"],
        "counts": result["counts"],
        "issues": result["issues"],
        "unverified": result["unverified"],
        "plan": _segment_rows(result["plan"]) if result["plan"] else None,
        "next": (
            "show the review (cutmaster_cut_review), and build with approved_plan_id=plan_id once the user agrees"
            if result["ok"]
            else "fix the errors and validate again"
        ),
    }


def review_cut(run_id: str, plan, fmt: str = "html", inline: bool = False) -> dict:
    run, dg, words = _load(run_id)
    result = validate_plan(plan, dg, words)
    build = next(
        (
            b
            for b in reversed((run.get("chat") or {}).get("builds") or [])
            if b.get("plan_id") == result["plan_id"]
        ),
        None,
    )
    report = build_cut_report(
        result,
        dg,
        words,
        execution=(build or {}).get("execution"),
        source_unchanged=(build or {}).get("source_unchanged"),
    )
    head = {
        "ok": result["ok"],
        "plan_id": result["plan_id"],
        "counts": result["counts"],
        "summary": report["summary"],
        "built": bool(build),
    }
    if fmt == "markdown":
        head["markdown"] = render_review_markdown(result, report, dg, run_id)
        return head
    if fmt != "html":
        raise InvalidAddress("format must be 'html' or 'markdown'")
    page = render_review_html(result, report, dg, run_id)
    out_dir = state.RUN_ROOT / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_id}-{result['plan_id'] or 'noplan'}.html"
    path.write_text(page, encoding="utf-8")
    head.update(path=str(path), bytes=len(page.encode()))
    if inline:
        head["html"] = page
    else:
        head["how_to_publish"] = (
            "publish the file at `path` as an artifact (a host with a file-based artifact tool), "
            "or call again with inline=true to get the HTML text; without artifacts use format='markdown'"
        )
    return head


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _cut_records(plan: dict, dg: dict, words: list[dict]) -> list[dict]:
    """The lifts in the field names of L8-E-006's ``CutRecord`` (kind, span, action, confidence, rationale, evidence)."""
    out = []
    for item in lifts(plan, dg, words):
        out.append(
            {
                "kind": item["kind"] if item["kind"] != "editorial" else "director",
                "span": [item["start_s"], item["end_s"]],
                "action": "remove",
                "confidence": item["confidence"],
                "rationale": item["why"],
                "evidence": {"text": item["text"], "source": "chat"},
            }
        )
    return out


def build_cut(
    run_id: str,
    plan,
    approved_plan_id: str,
    review_cuts: bool = True,
    max_cuts: int = 8,
) -> dict:
    """Build the approved plan: returns ``{result, images}`` (images are ``[Image, legend]`` pairs, or empty)."""
    run, dg, words = _load(run_id)
    result = validate_plan(plan, dg, words)
    if not result["ok"]:
        errors = [i for i in result["issues"] if i["level"] == "error"]
        raise CutRefused(
            f"the plan has {len(errors)} error(s): "
            + "; ".join(f"{i['code']}: {i['message']}" for i in errors[:5]),
            code="PLAN_INVALID",
            remediation="fix the errors (cutmaster_cut_validate_plan names them) and show the review again",
            issues=errors,
        )
    normalised = result["plan"]
    if approved_plan_id != result["plan_id"]:
        raise CutRefused(
            f"the plan being built is {result['plan_id']}, not the approved {approved_plan_id!r}",
            code="PLAN_CHANGED_SINCE_REVIEW",
            remediation="show the review of this plan and build with its plan id once the user approves",
        )

    with resolve_gate.hold("cut_build"):
        resolve, project, _pool = _boilerplate()
        try:
            src_tl = find_timeline(project, dg["timeline"]["id"], dg["timeline"]["name"])
        except AmbiguousAddress as exc:
            raise CutRefused(
                str(exc),
                code="AMBIGUOUS_SOURCE",
                remediation="rename one of the timelines, then prepare again",
            ) from exc
        if src_tl is None:
            raise CutRefused(
                f"the analysed timeline {dg['timeline']['name']!r} is gone",
                code="SOURCE_TIMELINE_CHANGED",
                remediation="prepare the cut again on the timeline as it is now",
            )
        live = source.timeline_fingerprint(src_tl)
        if live != dg["source_fingerprint"]:
            raise CutRefused(
                f"the timeline changed since it was analysed (fingerprint {dg['source_fingerprint']} now {live})",
                code="SOURCE_TIMELINE_CHANGED",
                remediation="prepare the cut again so word times match the picture",
            )
        segs = [
            CutSegment(start_s=s["start_s"], end_s=s["end_s"], reason=s["reason"] or s["id"])
            for s in normalised["segments"]
        ]
        try:
            resolved = resolve_segments(src_tl, segs, video_track=dg["video_track"])
        except ValueError as exc:
            raise CutRefused(
                str(exc), code="NOT_RESOLVABLE", remediation="validate the plan again"
            ) from exc

        exec_run = {
            "run_id": run_id,
            "timeline_name": dg["timeline"]["name"],
            "source_timeline_id": dg["timeline"]["id"],
            "source_fingerprint": dg["source_fingerprint"],
            "video_track": dg["video_track"],
            "audio_track": dg["audio_track"],
            "transcript": words,
            "scrubbed": words,
            "cut_records": _cut_records(normalised, dg, words),
            "unverified": result["unverified"],
            "plan": {
                "preset": normalised.get("preset") or run.get("preset") or "auto",
                "chat_plan_id": result["plan_id"],
                "user_settings": {
                    "format": normalised["format"],
                    "captions_enabled": normalised["captions"],
                    "takes_already_scrubbed": True,  # captions come from the raw words inside the kept pieces
                    "preserve_secondary_tracks": False,
                },
                "director": {
                    "hook_index": 0,
                    "selected_clips": [s.model_dump() for s in segs],
                    "reasoning": "chat plan " + result["plan_id"],
                },
                "markers": {
                    "markers": [
                        {k: v for k, v in m.items() if k != "cut_out"}
                        for m in normalised["markers"]
                        if not m.get("cut_out")
                    ]
                },
                "resolved_segments": [r.model_dump() for r in resolved],
            },
        }
        try:
            summary = execute_plan(
                exec_run, custom_name=normalised.get("name") or None, strict_source=True
            )
        except SourceTimelineChanged as exc:
            raise CutRefused(
                str(exc),
                code="SOURCE_TIMELINE_CHANGED",
                remediation="prepare the cut again so word times match the picture",
            ) from exc
        except ExecuteError as exc:
            raise WriteNotApplied(
                f"the build failed and was rolled back: {exc}", code="BUILD_FAILED"
            ) from exc
        unchanged = summary.get("source_unchanged")
        if unchanged is None:  # an executor without the readback
            unchanged = source.timeline_fingerprint(src_tl) == dg["source_fingerprint"]
        new_id = None
        try:
            new_id = addressing.resolve_timeline(
                project, summary["new_timeline_name"]
            ).GetUniqueId()
        except Exception as exc:
            log.warning("chat cut: could not address the new timeline (%s)", exc)

        images: list = []
        review: dict = {"requested": bool(review_cuts)}
        if review_cuts and new_id:
            try:
                from ...intelligence import vision

                images = list(
                    vision.cutmaster_review_cuts(track=1, max_cuts=int(max_cuts), timeline=new_id)
                )
                legend = (
                    json.loads(images[1]) if len(images) > 1 and isinstance(images[1], str) else {}
                )
                review.update(
                    cuts_shown=len(legend.get("cuts") or []),
                    next_first_cut=legend.get("next_first_cut"),
                )
            except Exception as exc:  # the timeline is built; the sheet is a convenience
                review["error"] = str(exc)
                images = []

    report = build_cut_report(result, dg, words, execution=summary, source_unchanged=unchanged)
    run["plan"] = exec_run["plan"]
    run["execute"] = {  # the executor's own report stays under "report"; the chat one beside it
        **summary,
        "chat_report": {"sections": report["sections"], "summary": report["summary"]},
    }
    run["cut_records"] = exec_run["cut_records"]
    run.setdefault("chat", {}).setdefault("builds", []).append(
        {
            "plan_id": result["plan_id"],
            "at": datetime.now().isoformat(timespec="seconds"),
            "timeline": summary["new_timeline_name"],
            "timeline_id": new_id,
            "execution": {
                k: v for k, v in summary.items() if k not in ("accounting_full", "report")
            },
            "source_unchanged": unchanged,
        }
    )
    state.save(run)
    reply = {
        "built": True,
        "timeline": {"name": summary["new_timeline_name"], "id": new_id},
        "plan_id": result["plan_id"],
        "pieces_planned": len(resolved),
        "pieces_placed": summary["appended"],
        "markers_added": summary["markers_added"],
        "snapshot_path": summary["snapshot_path"],
        "source_unchanged": unchanged,
        "accounting": summary.get("accounting"),
        "review": review,
        "report": compact_report(report, max_rows=12),
        "next": "look at the cut sheet; call cutmaster_review_cuts(timeline=<id>, first_cut=next_first_cut) for the rest",
    }
    return {"result": reply, "images": images}


# ---------------------------------------------------------------------------
# MCP wrappers
# ---------------------------------------------------------------------------


def _json(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str)


@mcp.tool
@safe_resolve_call
def cutmaster_cut_prepare(
    timeline: str = "",
    preset: str = "auto",
    video_track: int = 0,
    audio_track: int = 0,
    max_cost_usd: float = 1.0,
    estimate_only: bool = False,
    pause_min_s: float = 0.0,
    page_words: int = 1500,
    audio_tracks: list[int] | None = None,
) -> str:
    """Transcribe a timeline with Deepgram and return a compact digest to cut from chat. DEEPGRAM_API_KEY.

    Start of cutting from chat: you make the editorial calls, CutMaster supplies the facts. It
    reads the picked video and dialogue tracks, extracts the audio, transcribes it (cached, and
    priced first: refuses over ``max_cost_usd``; ``estimate_only`` prices without buying), then
    finds candidate cut points (fillers, false starts, long pauses) with evidence and returns
    the overview, the first page of utterances with word indexes, the takes on the track and
    the ``source_fingerprint`` to put in your plan. No model is called. The audio leaves the
    machine for Deepgram, nothing else does. Read the rest with ``cutmaster_cut_digest``.

    Args:
        timeline: Timeline id, name or index; empty = current.
        preset: auto, vlog, interview, podcast, tutorial, wedding, product_demo, presentation,
            reaction, tightener, clip_hunter or short_generator; sets guidance and the pause
            threshold (the overview carries its text).
        video_track: Video track to cut from; 0 = pick.
        audio_track: Dialogue track to transcribe; 0 = pick.
        audio_tracks: Two or more dialogue tracks (host on A1, guest on A2): each is transcribed on
            its own and merged by time, the speaker label being the track (S1, S2 in the order
            given). Each track is billed in full.
        max_cost_usd: Refuse a transcription estimated above this.
        estimate_only: Price the transcription and stop.
        pause_min_s: Shortest gap that is a pause candidate; 0 = the preset's.
        page_words: Words on the first page.
    """
    return _json(
        prepare_cut(
            timeline,
            preset,
            video_track,
            audio_track,
            max_cost_usd,
            estimate_only,
            pause_min_s,
            page_words,
            audio_tracks,
        )
    )


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_cut_digest(
    run_id: str, start_word: int = 0, max_words: int = D.PAGE_WORDS, detail: str = "full"
) -> str:
    """Read the next page of a cut digest, a skim of it, or the words of a range. No key; local.

    Pages are by word cursor: ``start_word`` = ``next_start_word`` of the previous page.
    ``detail``: ``full`` (whole utterances), ``skim`` (each long utterance cut to its first and
    last words, about a third smaller), ``words`` (``[index, word, start_s, end_s, speaker]`` for
    ``max_words`` words from ``start_word``, at most 400: use it to pick an exact cut inside a
    sentence).

    Args:
        run_id: From ``cutmaster_cut_prepare``.
        start_word: First word index of the page.
        max_words: Words per page.
        detail: full, skim or words.
    """
    _, dg, words = _load(run_id)
    if detail == "words":
        return _json(D.word_rows(words, start_word, start_word + max(1, int(max_words)) - 1))
    return _json(D.digest_page(dg, start_word, max_words, detail))


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_cut_validate_plan(run_id: str, plan: dict | str) -> str:
    """Check a cut plan against the digest and return it normalised with every problem named. No key; local.

    Plan: ``{fingerprint, format, name?, handle_s?, captions?, allow_reuse?, segments: [{words:
    [first,last], drop?: [candidate id | [first,last] | {kind, min_confidence}], reason} or
    {start_s, end_s, reason}], markers?: [{at_s, name, color}]}`` in playback order; word indexes
    are the digest's, so a cut cannot land inside a word. Errors (out of bounds, cut inside a word,
    overlap, over a freeze or gap, stale fingerprint) block a build; warnings (short handles,
    near-duplicate takes) do not. Pass an empty plan to get the JSON schema and an example. The
    reply carries ``plan_id``, the id a build is approved against.

    Args:
        run_id: From ``cutmaster_cut_prepare``.
        plan: The plan object or its JSON text.
    """
    return _json(validate_cut_plan(run_id, plan))


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_cut_review(
    run_id: str, plan: dict | str, format: str = "html", inline: bool = False
) -> str:
    """Render the plan and what it does as a review page to show the user before a build. No key; local.

    ``format='html'``: a self-contained page (no network, light and dark) written to a file whose
    path is returned; publish that file as an artifact, or pass ``inline=true`` to get the HTML
    text. ``format='markdown'``: the same review as chat text, for a client without artifacts.
    Shows what plays, what is taken out and why, what needs a human, what was not verified;
    after a build it also shows what was placed. Never builds anything.

    Args:
        run_id: From ``cutmaster_cut_prepare``.
        plan: The plan object or its JSON text.
        format: html or markdown.
        inline: With html, also return the page text.
    """
    return _json(review_cut(run_id, plan, format, inline))


@mcp.tool(output_schema=None)
@safe_resolve_call(mcp_errors=True)  # the reply carries images
def cutmaster_cut_build(
    run_id: str,
    plan: dict | str,
    approved_plan_id: str,
    review_cuts: bool = True,
    max_cuts: int = 8,
) -> list:
    """Build an approved cut plan into a NEW timeline and return the report with a cut sheet to look at.

    Only after the user approved the review: pass its ``plan_id`` as ``approved_plan_id``; a plan
    that changed since, an invalid plan, or a timeline re-cut since the analysis is refused before
    anything is touched. Builds through ``execute_plan``: the source timeline is never modified,
    a project snapshot is taken first, a failed build is deleted and your timeline restored. Then
    returns the report and a sheet of the frames either side of the first ``max_cuts`` cuts
    (``cutmaster_review_cuts`` for the rest). Needs a saved project. No key.

    Args:
        run_id: From ``cutmaster_cut_prepare``.
        plan: The plan object or its JSON text.
        approved_plan_id: The ``plan_id`` the user approved.
        review_cuts: Also return the cut sheet.
        max_cuts: Cuts on the sheet.
    """
    out = build_cut(run_id, plan, approved_plan_id, review_cuts, max_cuts)
    return [_json(out["result"]), *out["images"]]
