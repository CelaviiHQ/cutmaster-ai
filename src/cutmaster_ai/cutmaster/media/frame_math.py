"""Seconds ↔ frame conversion — single source of truth.

Phase 0 validated the Resolve API round-trip (see v0_append_ranges.py and
v0_source_mapping.py). No other module in the pipeline is allowed to convert
seconds to frames; they all call through here so rounding and offset rules
are identical everywhere.
"""

from __future__ import annotations

import json
import re

from ... import addressing, compat
from ...config import mcp
from ...errors import InvalidAddress, TimelineNotFound, safe_resolve_call
from ...resolve import _boilerplate

# ---------------------------------------------------------------------------
# Plain functions — called from the HTTP backend and cutmaster pipeline
# ---------------------------------------------------------------------------


def _timeline_fps(tl) -> float:
    fps = compat.get_setting(tl, "timelineFrameRate")
    if fps is None:
        raise ValueError("Timeline has no timelineFrameRate setting.")
    return float(fps)


def _timeline_start_frame(tl) -> int:
    """Return the timeline's starting frame (Resolve's default is 86400).

    Raises ``ValueError`` when it cannot be read: a silent 0 would put every
    marker and ``recordFrame`` the whole start offset (86400 frames) wrong.
    """
    try:
        return int(tl.GetStartFrame())
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Timeline start frame is unreadable: {exc}") from exc


def _source_fps(mp_item, fallback: float | None = None) -> float:
    """Return the source media's native frame rate.

    When source fps differs from timeline fps (e.g. 30 fps source on a
    24 fps timeline), Resolve conforms the item to real-time on the
    timeline. Without this value, conversions between timeline-frames and
    source-media-frames silently compress or stretch pieces — the bug
    that parked v2-6 markers past the end of the cut timeline.

    Uses Resolve's ``GetClipProperty()["FPS"]`` which is a string like
    ``"24"`` / ``"29.97"``. Falls back to ``fallback`` (typically the
    timeline fps) so callers on single-fps projects don't need to branch.
    Returns ``0.0`` if no usable value can be read.
    """
    if mp_item is None:
        return float(fallback or 0.0)
    try:
        raw = compat.get_clip_property(mp_item, "FPS")
    except Exception:
        return float(fallback or 0.0)
    if not raw:
        return float(fallback or 0.0)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(fallback or 0.0)
    return value if value > 0 else float(fallback or 0.0)


def seconds_to_frame(tl, seconds: float) -> int:
    """Convert timeline-seconds to absolute timeline frame number.

    Uses banker's rounding (half-to-even) on the fractional frame so that
    consistent half-frame inputs don't bias in one direction.
    """
    fps = _timeline_fps(tl)
    return _timeline_start_frame(tl) + round(seconds * fps)


def frame_to_seconds(tl, frame: int) -> float:
    """Convert an absolute timeline frame to seconds relative to timeline start."""
    fps = _timeline_fps(tl)
    return (int(frame) - _timeline_start_frame(tl)) / fps


# ---------------------------------------------------------------------------
# Timecode (pure, no Resolve access)
# ---------------------------------------------------------------------------

_TC = re.compile(r"^\s*(\d{1,3})[:;.](\d{1,2})[:;.](\d{1,2})([:;.])(\d{1,3})\s*$")


def _is_drop_rate(fps: float) -> bool:
    return any(abs(float(fps) - rate) < 0.005 for rate in (29.97, 59.94))


def timecode_to_frames(tc: str, fps: float, drop_frame: bool | None = None) -> int:
    """Timecode label to a frame count from ``00:00:00:00`` (timeline-absolute).

    Drop-frame exists only at 29.97 (2 labels dropped per minute except every
    tenth) and 59.94 (4); a ``;`` at any other rate drops nothing and counts as
    plain. Non-drop at 29.97 / 59.94 counts at the nominal base (30 / 60), so
    ``01:00:00:00`` is 108000 at 29.97 where ``01:00:00;00`` is 107892. When
    ``drop_frame`` is None the separator before the frames decides (``;`` or
    ``.`` drop, ``:`` non-drop). A dropped label (``00:01:00;00``) raises
    ``ValueError``.
    """
    m = _TC.match(str(tc))
    if not m:
        raise ValueError(f"not a timecode: {tc!r}")
    if drop_frame is None:
        drop_frame = m[4] in ";."
    plain = f"{m[1]}:{m[2]}:{m[3]}:{m[5]}"
    try:
        return addressing.timecode_to_frames(
            plain, fps, drop=bool(drop_frame) and _is_drop_rate(fps)
        )
    except InvalidAddress as exc:
        raise ValueError(str(exc)) from exc


def frames_to_timecode(frames: int, fps: float, drop_frame: bool) -> str:
    """Frame count from ``00:00:00:00`` to a timecode label (``;`` before the frames when dropping).

    ``drop_frame`` is honoured only at 29.97 and 59.94; elsewhere the label is
    plain ``:`` form.
    """
    try:
        return addressing.frames_to_timecode(
            int(frames), fps, bool(drop_frame) and _is_drop_rate(fps)
        )
    except InvalidAddress as exc:
        raise ValueError(str(exc)) from exc


# ---------------------------------------------------------------------------
# MCP wrapper
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_seconds_to_frame(seconds: float) -> str:
    """Convert timeline-seconds to an absolute timeline frame on the current timeline.

    Args:
        seconds: Time in seconds, relative to the timeline start.

    Returns a JSON string like:
        {"seconds": 12.45, "frame": 86699, "fps": 24.0, "start_frame": 86400}
    """
    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")

    frame = seconds_to_frame(tl, seconds)
    return json.dumps(
        {
            "seconds": float(seconds),
            "frame": int(frame),
            "fps": _timeline_fps(tl),
            "start_frame": _timeline_start_frame(tl),
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_frame_to_seconds(frame: int) -> str:
    """Convert an absolute timeline frame to seconds (relative to timeline start).

    Args:
        frame: Timeline frame number.

    Returns a JSON string like:
        {"frame": 86700, "seconds": 12.5, "fps": 24.0, "start_frame": 86400}
    """
    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")

    seconds = frame_to_seconds(tl, int(frame))
    return json.dumps(
        {
            "frame": int(frame),
            "seconds": float(seconds),
            "fps": _timeline_fps(tl),
            "start_frame": _timeline_start_frame(tl),
        }
    )
