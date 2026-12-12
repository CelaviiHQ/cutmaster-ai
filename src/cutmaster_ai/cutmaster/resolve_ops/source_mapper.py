"""Map a timeline time → (media pool item, source frame).

Gemini transcribes a flat audio file of the whole timeline; its timestamps
are relative to that flattened audio, not to any specific source clip. This
module walks the timeline's V1 track to answer: at timeline time T, which
source clip is playing and at what source frame?

Phase 0 (v0_source_mapping.py) validated that ``GetLeftOffset()`` on a
timeline item equals ``GetSourceStartFrame()`` on unspeed-ramped clips and
that the basic offset math is correct. Speed-ramped clips are flagged in the
return payload so the pipeline can decide whether to skip them.
"""

from __future__ import annotations

import json

from ... import compat
from ...addressing import resolve_timeline, source_frames_to_timeline
from ...config import mcp
from ...errors import TimelineNotFound, safe_resolve_call
from ...resolve import _boilerplate
from ..media.frame_math import _source_fps, _timeline_fps, _timeline_start_frame


class TimelineMappingError(ValueError):
    """Raised when a timeline time cannot be mapped to a source clip."""


def _positive_number(value) -> float | None:
    """``float(value)`` for a real positive number, else ``None``.

    ``TimelineItem.GetProperty("Speed")`` returns ``False`` (a bool) on 21.2.1.7:
    ``Speed`` is not a timeline-item property there. ``float(False)`` is 0.0, which
    would read as a zero-speed clip, so booleans and non-positive values are no
    reading at all.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _item_speed_percent(item) -> float | None:
    """``TimelineItem.GetSpeed()["Percentage"]`` (Resolve 21.1+), or ``None`` when unreadable.

    Measured on 21.2.1.7 (api_verification.md, L8): ``GetSpeed()`` answers
    ``{"Percentage": 100.0}`` on a media item and exactly the percentage after ``SetSpeed``
    (50.0, 200.0, 25.0; ``149.99999999999997`` for 150), ``0.0`` for a freeze and
    ``-100.0`` for a reverse. It answers ``False`` on a generator or a transition.
    """
    method = getattr(item, "GetSpeed", None)
    if not callable(method):
        return None
    try:
        got = method()
    except Exception:
        return None
    percent = got.get("Percentage") if isinstance(got, dict) else None
    if isinstance(percent, bool) or not isinstance(percent, int | float):
        return None
    return float(percent)


def _item_clip_speed(item, mp_item) -> float:
    """Return the effective playback speed as a ratio (1.0 = normal).

    Prefers ``TimelineItem.GetSpeed()`` (21.1+; the only retime read that works on
    21.2.1.7: ``GetProperty("Speed")`` answers ``False`` there and ``Speed`` is not a
    key of ``GetProperties()``), then the item's ``Speed`` property and the media pool
    item's stored speed (a percentage) for builds without ``GetSpeed``. A freeze reads
    ``0.0`` and a reverse is negative: callers treat a speed of ``<= 0`` as a piece they
    cannot express as a source range. The result is rounded to four places so a
    ``149.99999999999997`` percentage compares equal to ``1.5``.
    """
    percent = _item_speed_percent(item)
    if percent is not None:
        return round(percent / 100.0, 4)
    try:
        speed = _positive_number(compat.get_property(item, "Speed"))
        if speed is not None:
            return speed
    except Exception:
        pass
    try:
        percent = _positive_number(compat.get_clip_property(mp_item, "Speed")) if mp_item else None
        return percent / 100.0 if percent is not None else 1.0
    except Exception:
        return 1.0


def source_span_frames(duration: int, src_fps: float, tl_fps: float, speed: float = 1.0) -> int:
    """Source frames to request so the placed item is ``duration`` timeline frames long.

    ``AppendToTimeline`` floors the timeline duration of a range whose media runs at
    another rate than the timeline: ``floor(N * tl_fps / src_fps)`` for an ``N``-frame
    range, exactly, on every row of a 5-source by 8-length sweep on 21.2.1.7 (24 fps
    media on a 23.976 timeline included). Rounding ``duration * src_fps / tl_fps`` to
    the nearest frame therefore lands one frame short about half the time and shifts
    everything after it. This returns the smallest ``N`` whose floored duration is
    ``duration``. A retimed item (``speed != 1``) keeps the rounded conversion: the
    floor rule is measured at normal speed only.
    """
    duration = int(duration)
    if src_fps <= 0 or tl_fps <= 0:
        return max(1, duration)
    n = max(1, int(round(duration * (src_fps / tl_fps) * speed)))
    if speed != 1.0:
        return n
    while source_frames_to_timeline(src_fps, tl_fps, n) < duration:
        n += 1
    while n > 1 and source_frames_to_timeline(src_fps, tl_fps, n - 1) >= duration:
        n -= 1
    return n


def item_source_in_frame(item) -> int | None:
    """In-point of a timeline item in **source** frames (the media's own rate), or ``None``.

    Reads ``GetSourceStartFrame()`` (file-relative; counts source frames even on
    an audio item, where ``GetLeftOffset`` counts timeline frames) and falls
    back to ``GetLeftOffset()``. The two agree on every one of 269 items read
    live on 21.2.1.7 (same-fps media). ``None`` means the read failed, returned
    ``False``/``None`` or is not a number: ``GetLeftOffset`` fails for items that
    are not media-backed (Fusion comps, generators, adjustment clips), and
    defaulting that to frame 0 would place the source in-point at the start of
    the file. Callers skip the piece with a warning.
    """
    for name in ("GetSourceStartFrame", "GetLeftOffset"):
        method = getattr(item, name, None)
        if not callable(method):
            continue
        try:
            value = method()
        except Exception:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        return int(value)
    return None


def timeline_time_to_source(tl, seconds: float, track_index: int = 1) -> dict:
    """Resolve a timeline time to the source clip frame at that moment.

    Args:
        tl: Resolve timeline object.
        seconds: Timeline time in seconds (0 = timeline start).
        track_index: Video track to scan (default V1).

    Returns:
        ``{"source_item_id": str, "source_item_name": str, "source_frame": int,
           "speed": float, "speed_ramped": bool}``

    Raises:
        TimelineMappingError: the time falls in a gap, the item has no media
            pool item (compound/nested/generator), or the track is empty.
    """
    fps = _timeline_fps(tl)
    start = _timeline_start_frame(tl)
    target_frame = start + round(seconds * fps)

    items = tl.GetItemListInTrack("video", track_index) or []
    if not items:
        raise TimelineMappingError(f"No items on video track {track_index}.")

    for item in items:
        item_start = item.GetStart()
        item_end = item.GetEnd()  # exclusive
        if not (item_start <= target_frame < item_end):
            continue

        mp_item = item.GetMediaPoolItem()
        if not mp_item:
            raise TimelineMappingError(
                f"Timeline item at t={seconds:.3f}s has no media pool item "
                "(compound clip, nested timeline, or generator)."
            )

        offset_in_item = target_frame - item_start
        speed = _item_clip_speed(item, mp_item)
        left_offset = item_source_in_frame(item)
        if left_offset is None:
            raise TimelineMappingError(
                f"Timeline item '{item.GetName()}' at t={seconds:.3f}s has no readable "
                "source in-point (not a media-backed item)."
            )
        # ``offset_in_item`` counts timeline frames; the in-point counts the media's own frames.
        src_fps = _source_fps(mp_item, fallback=fps)
        ratio = (src_fps / fps) if fps > 0 and src_fps > 0 else 1.0
        source_frame = left_offset + int(round(offset_in_item * ratio * speed))

        return {
            "source_item_id": mp_item.GetUniqueId(),
            "source_item_name": mp_item.GetName(),
            "source_frame": source_frame,
            "speed": speed,
            "speed_ramped": speed != 1.0,
        }

    raise TimelineMappingError(
        f"Timeline time t={seconds:.3f}s (frame {target_frame}) falls in a "
        f"gap on video track {track_index}."
    )


# ---------------------------------------------------------------------------
# MCP wrapper
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_resolve_timeline_time_to_source(
    seconds: float,
    track_index: int = 1,
    timeline: str = "",
) -> str:
    """Map a timeline time (seconds) to the source clip + source frame playing then.

    Args:
        seconds: Timeline time in seconds (0 = start of timeline).
        track_index: 1-based video track to scan (default V1).
        timeline: Timeline unique id (or name) to read; empty = the current timeline.

    Returns a JSON payload with ``source_item_id``, ``source_item_name``,
    ``source_frame``, ``speed``, and ``speed_ramped``. Fails if the time falls
    in a gap or the item has no source media.
    """
    _, project, _ = _boilerplate()
    if timeline:
        tl = resolve_timeline(project, timeline)
    else:
        tl = project.GetCurrentTimeline()
        if not tl:
            raise TimelineNotFound("No current timeline.")

    result = timeline_time_to_source(tl, float(seconds), int(track_index))
    return json.dumps(result)
