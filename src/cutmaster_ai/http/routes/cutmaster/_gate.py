"""Resolve call gate for the panel routes (L9-E-007).

The panel is a second process driving the same single-threaded scripting bridge as the MCP
server.  Every segment of a route that touches Resolve runs inside
``resolve_gate.hold(label)`` (a cross-process file lock, built by L0); the Gemini, Deepgram and
ffmpeg work around it stays outside, so a minutes-long analysis never blocks an MCP call.

Classification of the panel's ``asyncio.to_thread`` sites (as of Phase 5):

* **Resolve** (gated here): ``execute_plan`` and the timeline deletions in ``execute.py``;
  ``_boilerplate`` / timeline lookup, ``resolve_segments``, ``read_items_on_track``,
  ``read_items_with_grouping_signals`` and the boundary-sample builders in ``build.py``;
  the three project reads in ``info.py``.
* **Not Resolve** (never gated): the Director, Marker, story-critic and theme agents,
  ``detect_preset``, STT, vision, ffmpeg.

A busy or hung gate becomes ``503 {"detail": {"code": "RESOLVE_BUSY" | "RESOLVE_HUNG", ...}}``;
``api.ts`` shows "Resolve is busy with <holder>" and retries the read routes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from .... import resolve_gate
from ....errors import ResolveBusy, ResolveHung

# Waiting this long for a read route keeps the panel's busy banner quick; ``execute`` and the
# other writes use the gate's default wait (30 s).
READ_TIMEOUT_S = 5.0


def gate_detail(exc: ResolveBusy | ResolveHung) -> dict[str, Any]:
    """The 503 body for a busy or hung gate: ``code``, ``message``, ``holder``, ``since``."""
    holder = getattr(exc, "holder", None) or {}
    return {
        "code": getattr(exc, "code", "RESOLVE_BUSY"),
        "message": str(exc),
        "holder": holder.get("tool") if isinstance(holder, dict) else None,
        "holder_pid": holder.get("pid") if isinstance(holder, dict) else None,
        "since": getattr(exc, "since", None),
        "retryable": bool(getattr(exc, "retryable", False)),
    }


def gate_http_error(exc: ResolveBusy | ResolveHung) -> HTTPException:
    return HTTPException(status_code=503, detail=gate_detail(exc))


def run_gated(
    label: str,
    fn: Callable[..., Any],
    *args: Any,
    gate_timeout: float | None = None,
    exclusive: bool = False,
    **kwargs: Any,
) -> Any:
    """Call ``fn(*args, **kwargs)`` while holding the Resolve gate (blocking).

    ``exclusive`` stops ``resolve_gate.released()`` inside ``fn`` from letting anyone in: use it
    for a write sequence that must not interleave with another caller's calls.
    """
    try:
        with resolve_gate.hold(label, gate_timeout, exclusive=exclusive):
            return fn(*args, **kwargs)
    except (ResolveBusy, ResolveHung) as exc:
        raise gate_http_error(exc) from exc


async def gated_thread(
    label: str,
    fn: Callable[..., Any],
    *args: Any,
    gate_timeout: float | None = None,
    exclusive: bool = False,
    **kwargs: Any,
) -> Any:
    """``asyncio.to_thread`` with the gate held for the call (the thread owns the lock)."""
    return await asyncio.to_thread(
        run_gated,
        label,
        fn,
        *args,
        gate_timeout=gate_timeout,
        exclusive=exclusive,
        **kwargs,
    )


def open_source_timeline(run: dict) -> tuple[Any, Any]:
    """``(project, timeline)`` for the run's source timeline.  Call it under the gate.

    Prefers the timeline id L8 records at analyze (``source_timeline_id``) and falls back to the
    name.  A source fingerprint check, when L8's
    ``check_source_fingerprint`` exists, is stored on ``run["_source_check"]`` (in memory only)
    for the plan's ``source_unchanged`` flag.  Raises ``HTTPException`` 503 when Resolve cannot be
    reached and 400 when the timeline is gone.
    """
    from ....cutmaster.core import execute as execute_mod
    from ....cutmaster.core import pipeline
    from ....resolve import _boilerplate  # lazy

    try:
        _, project, _ = _boilerplate()
    except (ResolveBusy, ResolveHung):
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Resolve unreachable: {exc}") from exc

    tl = None
    timeline_id = run.get("source_timeline_id")
    try:
        if timeline_id:
            # L8-E-005: the id wins, the name is the fallback, two same-name timelines raise.
            from ....cutmaster.resolve_ops.timeline_fingerprint import find_timeline

            tl = find_timeline(project, timeline_id, run["timeline_name"])
        else:
            tl = pipeline._find_timeline_by_name(project, run["timeline_name"])
    except (ResolveBusy, ResolveHung):
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if tl is None:
        raise HTTPException(
            status_code=400,
            detail=f"timeline '{run['timeline_name']}' not found (was it renamed?)",
        )

    check = getattr(execute_mod, "check_source_fingerprint", None)
    if callable(check) and run.get("source_fingerprint"):
        try:
            warning = check(run, project, strict=False)
            run["_source_check"] = {
                "unchanged": not warning,
                "warning": str(warning) if warning else None,
            }
        except (ResolveBusy, ResolveHung):
            raise
        except Exception as exc:  # the check is advisory on /build-plan
            run["_source_check"] = {
                "unchanged": None,
                "warning": f"fingerprint check failed: {exc}",
            }
    return project, tl
