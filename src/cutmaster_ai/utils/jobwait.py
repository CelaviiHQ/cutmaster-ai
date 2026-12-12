"""Start-then-poll helper for the six calls that are non-blocking since 21.1.1 (L0-F-050).

``TranscribeAudio``, ``AnalyzeForSlate``, ``CreateSubtitlesFromAudio``,
``DetectSceneCuts``, ``SmartReframe`` and ``RenderWithQuickExport`` return before
the work is done; progress is read from ``Project.Get<...>Status``. The start
call's return value is never completion.

The state table below comes from Blackmagic's 21.2.1 scripting stub (names and
status strings only; nothing is copied).  G-014 measured the live build
(``ledger/data/job_states.json``): every status seen is in the table.  What the
measurement added is behaviour: a start call can return a ``str`` or ``False`` with
the reason in the status ``Error``; a second start while one runs returns ``None``;
and ``RenderWithQuickExport`` reports no progress at all (state ``untracked``).

This module is the one place allowed to compare ``JobStatus`` strings. The strings
are English in the stub while render status is reported localised, so ``Error`` and
``CompletionPercentage`` are consulted first and an unrecognised string never ends
a wait on its own.

Result record (always data, never a string)::

    {"started": bool, "state": str, "status": raw JobStatus or None,
     "percent": number or None, "error": str or None, "elapsed": float,
     "timed_out": bool, "kind": str, "getter": str, "raw": dict or None,
     "note": str or None}

``state`` is one of: ``complete``, ``failed``, ``cancelled``, ``running`` (only
with ``timed_out``), ``not-started``, ``busy``, ``abandoned``, ``blocking-build``, and
``untracked`` (``quick_export`` only: the call was accepted, Resolve reports no progress).
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import jobs

__all__ = ["KINDS", "JobKind", "poll_once", "run_and_wait", "run_in_job"]


@dataclass(frozen=True)
class JobKind:
    getter: str  # Project method
    active: frozenset  # work in progress
    complete: frozenset  # terminal success
    failed: frozenset  # terminal failure
    cancelled: frozenset  # terminal, stopped
    inactive: str = "Inactive"


def _k(getter, active, complete, failed=(), cancelled=("Cancelled",)):
    return JobKind(
        getter, frozenset(active), frozenset(complete), frozenset(failed), frozenset(cancelled)
    )


KINDS: dict[str, JobKind] = {
    "transcribe": _k(
        "GetTranscribeAudioStatus", ("Initializing", "Analyzing", "Cancelling"), ("Complete",)
    ),
    "slate": _k(
        "GetAnalyzeForSlateStatus",
        ("Initializing", "Analyzing", "Cancelling"),
        ("Complete",),
        ("Failed",),
    ),
    "subtitles": _k(
        "GetCreateSubtitlesFromAudioStatus",
        ("Initializing", "Analyzing", "Cancelling"),
        ("Complete",),
        ("Failed",),
    ),
    "scene_cuts": _k("GetDetectSceneCutsStatus", ("Analyzing",), ("Complete",)),
    "smart_reframe": _k(
        "GetSmartReframeStatus", ("Initializing", "Analyzing"), ("Complete",), ("Failed",)
    ),
    "quick_export": _k(
        "GetRenderWithQuickExportStatus",
        ("Rendering", "Upload Pending", "Uploading"),
        ("Render Complete", "Upload Completed"),
        ("Render Failed", "Upload Failed", "Unexpected"),
        ("Render Cancelled", "Upload Cancelled"),
    ),
}

_in_flight: set[str] = set()
_in_flight_lock = threading.Lock()


# --------------------------------------------------------------------------
# Gate adapter: resolve_gate (F-022) may not exist yet; without it these are no-ops.
# --------------------------------------------------------------------------


def _gate_attr(name: str):
    try:
        from .. import resolve_gate  # type: ignore[attr-defined]
    except ImportError:
        return None
    return getattr(resolve_gate, name, None)


def _hold(name: str):
    fn = _gate_attr("hold")
    return fn(name) if fn else contextlib.nullcontext()


def _released():
    fn = _gate_attr("released")
    return fn() if fn else contextlib.nullcontext()


def _long_op(kind: str):
    fn = _gate_attr("long_resolve_op")
    return fn(kind) if fn else contextlib.nullcontext()


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def _record(kind: str, spec: JobKind, **kw) -> dict:
    rec = {
        "started": False,
        "state": "not-started",
        "status": None,
        "percent": None,
        "error": None,
        "elapsed": 0.0,
        "timed_out": False,
        "kind": kind,
        "getter": spec.getter,
        "raw": None,
        "note": None,
    }
    rec.update(kw)
    return rec


def _classify(
    spec: JobKind, raw: Any, *, upload: bool = False
) -> tuple[str | None, str | None, Any]:
    """Return (terminal state or None, error text, percent) for one getter reading."""
    if not isinstance(raw, dict):
        return None, None, None
    status = raw.get("JobStatus")
    pct = raw.get("CompletionPercentage")
    err = raw.get("Error") or None
    if err:
        return "failed", str(err), pct
    if status in spec.failed:
        return "failed", None, pct
    if status in spec.cancelled:
        return "cancelled", None, pct
    if status in spec.complete:
        # Quick export with upload: 'Render Complete' is only the first half.
        if upload and status == "Render Complete":
            return None, None, pct
        return "complete", None, pct
    if status in spec.active or status == spec.inactive:
        return None, None, pct
    # Unrecognised string (possibly localised): decide on the percentage alone.
    if isinstance(pct, int | float) and pct >= 100:
        return "complete", None, pct
    return None, None, pct


def _is_active(spec: JobKind, raw: Any) -> bool:
    return isinstance(raw, dict) and raw.get("JobStatus") in spec.active


def _read(getter: Callable) -> Any:
    with _hold("jobwait"):
        return getter()


def _getter_of(project: Any, spec: JobKind):
    g = getattr(project, spec.getter, None) if project is not None else None
    return g if callable(g) else None


def _resolve_project(project, get_project):
    if project is not None:
        return project
    if get_project is not None:
        return get_project()
    from ..resolve import _boilerplate  # lazy: needs a live Resolve

    return _boilerplate()[1]


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def poll_once(
    kind: str,
    *,
    project: Any = None,
    get_project: Callable[[], Any] | None = None,
    upload: bool = False,
) -> dict:
    """Read the status getter once and return the record, without starting anything."""
    spec = KINDS[kind]
    proj = _resolve_project(project, get_project)
    getter = _getter_of(proj, spec)
    if getter is None:
        return _record(
            kind, spec, state="blocking-build", note=f"{spec.getter} is not available on this build"
        )
    raw = _read(getter)
    terminal, err, pct = _classify(spec, raw, upload=upload)
    status = raw.get("JobStatus") if isinstance(raw, dict) else None
    if terminal is None:
        state = "running" if _is_active(spec, raw) else "not-started"
    else:
        state = terminal
    return _record(kind, spec, state=state, status=status, percent=pct, error=err, raw=raw)


def run_and_wait(
    start: Callable[[], Any],
    kind: str,
    *,
    timeout: float,
    poll: float = 0.5,
    grace: float = 3.0,
    on_progress: Callable[[dict], None] | None = None,
    project: Any = None,
    get_project: Callable[[], Any] | None = None,
    upload: bool = False,
    abandon_check: Callable[[], bool] | None = None,
) -> dict:
    """Call ``start()`` then poll the kind's status getter until terminal or *timeout*.

    ``start`` is a zero-argument callable that makes the Resolve call (for example
    ``lambda: timeline.DetectSceneCuts()``). A timeout does not cancel: the stub has
    no cancel method, so the record says the work may still be running in Resolve.

    ``abandon_check`` returning True (project closed, different current timeline)
    ends the wait with ``state: 'abandoned'``; the caller builds it from ``context``.
    """
    spec = KINDS[kind]
    t0 = time.monotonic()
    proj = _resolve_project(project, get_project)
    getter = _getter_of(proj, spec)

    if getter is None:  # build without the getter: the call blocks there
        result = start()
        return _record(
            kind,
            spec,
            started=bool(result) or isinstance(result, dict),
            state="blocking-build",
            raw=result if isinstance(result, dict) else None,
            elapsed=time.monotonic() - t0,
            note=f"{spec.getter} is not available on this build; the start call blocked until done",
        )

    with _in_flight_lock:
        busy_local = kind in _in_flight
        if not busy_local:
            _in_flight.add(kind)
    try:
        before = _read(getter)
        if busy_local or _is_active(spec, before):
            return _record(
                kind,
                spec,
                state="busy",
                status=(before or {}).get("JobStatus") if isinstance(before, dict) else None,
                raw=before if isinstance(before, dict) else None,
                note=f"another {kind} operation is active; {spec.getter} cannot tell two apart",
            )
        with _long_op(kind):
            with _hold(kind):
                ret = start()
            if isinstance(ret, str) or ret is None or ret is False:
                reason = ret if isinstance(ret, str) else f"Resolve returned {ret!r}"
                # Measured 21.2.1.7: a start call that fails can leave the *reason* in the status
                # (CreateSubtitlesFromAudio on a timeline with no audio returns False and the getter
                # then says Failed with Error "Auto Caption: There is no audio ...").  Use it when
                # the status was not already Failed before this call.
                after = _read(getter)
                was_failed = isinstance(before, dict) and before.get("JobStatus") in spec.failed
                if isinstance(after, dict) and after.get("Error") and not was_failed:
                    reason = f"{reason}: {after['Error']}"
                return _record(
                    kind, spec, state="not-started", error=reason, elapsed=time.monotonic() - t0
                )
            return _wait(
                kind,
                spec,
                getter,
                ret if isinstance(ret, dict) else None,
                t0,
                timeout,
                poll,
                grace,
                on_progress,
                upload,
                abandon_check,
            )
    finally:
        with _in_flight_lock:
            _in_flight.discard(kind)


def _wait(
    kind, spec, getter, first_raw, t0, timeout, poll, grace, on_progress, upload, abandon_check
):
    saw_active = False
    last_pct = None
    raw = first_raw
    while True:
        elapsed = time.monotonic() - t0
        if raw is None:
            raw = _read(getter)
        terminal, err, pct = _classify(spec, raw, upload=upload)
        status = raw.get("JobStatus") if isinstance(raw, dict) else None
        saw_active = saw_active or _is_active(spec, raw)
        rec = _record(
            kind,
            spec,
            started=True,
            status=status,
            percent=pct,
            error=err,
            raw=raw if isinstance(raw, dict) else None,
            elapsed=elapsed,
        )
        if on_progress is not None and pct != last_pct and pct is not None:
            last_pct = pct
            on_progress(rec)
        if terminal:
            rec["state"] = terminal
            return rec
        if status == spec.inactive and elapsed >= grace:
            # Finished or never started. If we saw it run, it finished.
            if not saw_active and kind == "quick_export":
                # Measured 21.2.1.7: the render runs (the file appears 5-50 s later and grows) while
                # GetRenderWithQuickExportStatus and IsRenderingInProgress both say Inactive and the
                # render job list is empty.  "Never started" would be wrong; nothing here can tell.
                rec["state"] = "untracked"
                rec["note"] = (
                    "RenderWithQuickExport accepted the call but reports no progress (status stays "
                    "Inactive while the file is written); watch the output file for completion"
                )
                return rec
            rec["state"] = "complete" if saw_active else "not-started"
            rec["note"] = (
                "status went Inactive after running; treated as finished"
                if saw_active
                else "status stayed Inactive; the start call did not begin any work"
            )
            return rec
        if abandon_check is not None and abandon_check():
            rec["state"] = "abandoned"
            rec["note"] = "project or timeline changed; the work may still be running in Resolve"
            return rec
        if elapsed >= timeout:
            rec["state"] = "running"
            rec["timed_out"] = True
            rec["note"] = (
                f"timed out after {timeout:g}s; nothing was cancelled and the work may still be "
                f"running in Resolve; call {spec.getter} to check"
            )
            return rec
        with _released():
            time.sleep(min(poll, max(0.0, timeout - elapsed)) or 0.0)
        raw = None


def run_in_job(start: Callable[[], Any], kind: str, **kwargs) -> str:
    """Run ``run_and_wait`` on a job-table thread; return the job id (see ``utils.jobs``)."""
    return jobs.start_job(f"jobwait:{kind}", run_and_wait, start, kind, **kwargs)
