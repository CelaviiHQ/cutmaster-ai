"""Marker tools — add, delete, list, and update markers on timelines and clips.

Frame spaces (they differ, and Resolve accepts the wrong one without complaint):

* **Timeline markers** use a ``frameId`` **relative to the timeline start**: frame 0
  is the first frame even on a timeline that starts at 01:00:00:00.  Pass
  ``timecode`` instead of ``frame`` to give an absolute timecode; it is rebased by
  the timeline start.
* **Item (clip) markers** and **media pool clip markers** use frame offsets from
  the start of the clip.
"""

import json

from .. import addressing
from ..config import mcp
from ..constants import MARKER_COLORS
from ..errors import (
    InvalidAddress,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from .timeline_edit import _item_scope, _timeline_scope

#: ``DeleteMarkersByColor`` takes this word to mean every colour.
_ALL = "All"
_READ = ("GetMarkers", "GetStartFrame", "GetEndFrame", "GetSettings", "GetItemListInTrack")


def _check_color(color: str) -> None:
    if color not in MARKER_COLORS:
        raise InvalidAddress(f"Invalid color '{color}'. Valid: {', '.join(sorted(MARKER_COLORS))}")


def _delete_color(color: str) -> str:
    wanted = _ALL if color in ("", _ALL) else color
    if wanted != _ALL:
        _check_color(wanted)
    return wanted


def _marker_frame(tl, frame, timecode: str, warnings: list[str]) -> int:
    """Timeline-relative marker frame from ``frame`` or an absolute ``timecode``."""
    start = addressing.timeline_start_frame(tl)
    if timecode:
        fps = addressing.timeline_frame_rate(tl)
        if fps is None:
            raise InvalidAddress("cannot convert a timecode: the timeline frame rate is unreadable")
        rel = addressing.timecode_to_frames(
            timecode, fps, start_frame=start, drop=addressing.timeline_drop_frame(tl)
        )
        if rel < 0:
            raise InvalidAddress(f"timecode {timecode} is before the timeline start")
    else:
        if frame is None:
            raise InvalidAddress("give frame (timeline-relative) or timecode (absolute)")
        rel = int(frame)
    end = tl.GetEndFrame()
    if end is not None:
        span = int(end) - start
        if not 0 <= rel < span:
            msg = f"frame {rel} is outside the timeline [0, {span}); markers are timeline-relative"
            if start > 0 and rel >= start:
                msg += f" (it looks timeline-absolute: subtract the start frame {start})"
            warnings.append(msg)
    return rel


def _markers_of(obj) -> dict:
    return obj.GetMarkers() or {}


def _add_clip_frame_marker(obj, frame, color, name, note, duration, custom_data, label: str):
    """``AddMarker`` on an item or pool clip, refusing a frame Resolve would clamp.

    Measured on 21.2.1.7: a frame past the clip's end is clamped to its last frame and
    ``AddMarker`` still returns True, leaving a marker at a frame nobody asked for.  The
    stray marker is deleted and the call fails.
    """
    before = set(_markers_of(obj))
    ok = obj.AddMarker(frame, color, name, note, duration, custom_data)
    after = _markers_of(obj)
    if frame in after:
        return after[frame]
    stray = sorted(set(after) - before)
    for key in stray:
        obj.DeleteMarkerAtFrame(key)
    if stray:
        raise WriteNotApplied(
            f"frame {frame} is past the end of {label}: Resolve clamped it to frame "
            f"{stray[-1]} (the last frame), so that marker was removed again; nothing was added"
        )
    raise WriteNotApplied(f"AddMarker returned {ok!r} but {label} has no marker at frame {frame}")


# ---------------------------------------------------------------------------
# Timeline markers
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_add_timeline_marker(
    frame: int | None = None,
    color: str = "Blue",
    name: str = "",
    note: str = "",
    duration: int = 1,
    custom_data: str = "",
    timecode: str = "",
    timeline: str = "",
) -> str:
    """Add a marker to a timeline.

    ``frame`` is relative to the timeline start (0 = the first frame, even on a
    01:00:00:00 timeline).  Give ``timecode`` (absolute, e.g. '01:00:05:00') instead
    to have it rebased.  A frame outside the timeline is added with a warning.  The
    marker is read back; a marker already on that frame is an error.

    Args:
        frame: Timeline-relative frame number.
        color: Marker color (Blue, Cyan, Green, Yellow, Red, Pink, etc.).
        name: Marker name.
        note: Marker note text.
        duration: Marker duration in frames.
        custom_data: Optional custom data string.
        timecode: Absolute timecode; used instead of ``frame`` when given.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _check_color(color)
    _, project, _ = _boilerplate()
    warnings: list[str] = []
    with _timeline_scope(project, timeline) as tl:
        rel = _marker_frame(tl, frame, timecode, warnings)
        if rel in _markers_of(tl):
            raise WriteNotApplied(f"a marker already exists at frame {rel}", code="MARKER_EXISTS")
        ok = tl.AddMarker(rel, color, name, note, duration, custom_data)
        landed = _markers_of(tl).get(rel)
    if landed is None:
        raise WriteNotApplied(f"AddMarker returned {ok!r} but there is no marker at frame {rel}")
    return json.dumps(
        {"frame": rel, "color": color, "verified": True, "warnings": warnings}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_timeline_markers(timeline: str = "") -> str:
    """Get all markers on a timeline.

    Keys are timeline-relative frames.  Markers outside ``[0, end - start)`` are
    listed under ``out_of_range``.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, _READ) as tl:
        markers = _markers_of(tl)
        start = addressing.timeline_start_frame(tl)
        end = tl.GetEndFrame()
        span = None if end is None else int(end) - start
    out_of_range = [] if span is None else [f for f in markers if not 0 <= int(f) < span]
    return json.dumps(
        {
            "markers": _ser(markers),
            "frame_space": "timeline-relative (0 = first frame)",
            "out_of_range": out_of_range,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_timeline_marker_at_frame(
    frame: int | None = None, timecode: str = "", timeline: str = ""
) -> str:
    """Delete a timeline marker at a frame (timeline-relative) or absolute timecode.

    Args:
        frame: Timeline-relative frame number of the marker to delete.
        timecode: Absolute timecode; used instead of ``frame`` when given.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    warnings: list[str] = []
    with _timeline_scope(project, timeline) as tl:
        rel = _marker_frame(tl, frame, timecode, warnings)
        if rel not in _markers_of(tl):
            return json.dumps({"deleted": False, "frame": rel, "reason": "no marker there"})
        ok = tl.DeleteMarkerAtFrame(rel)
        gone = rel not in _markers_of(tl)
    if not gone:
        raise WriteNotApplied(f"DeleteMarkerAtFrame returned {ok!r} but the marker is still there")
    return json.dumps({"deleted": True, "frame": rel, "verified": True, "warnings": warnings})


@mcp.tool
@safe_resolve_call
def cutmaster_delete_timeline_markers_by_color(color: str = "All", timeline: str = "") -> str:
    """Delete timeline markers of one color, or every marker with 'All'.

    ``EXPORT_DRT`` drops item markers; OTIO keeps timeline and item markers (measured
    on 21.2.1.7).

    Args:
        color: Marker color to delete, or 'All' (empty also means all).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    wanted = _delete_color(color)
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        before = _markers_of(tl)
        targets = [f for f, m in before.items() if wanted == _ALL or m.get("color") == wanted]
        if not targets:
            return json.dumps({"deleted": 0, "color": wanted})
        ok = tl.DeleteMarkersByColor(wanted)
        after = _markers_of(tl)
    left = [f for f in targets if f in after]
    if left:
        raise WriteNotApplied(
            f"DeleteMarkersByColor returned {ok!r} but {len(left)} marker(s) remain"
        )
    return json.dumps({"deleted": len(targets), "color": wanted, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_update_timeline_marker_custom_data(
    frame: int | None = None, custom_data: str = "", timecode: str = "", timeline: str = ""
) -> str:
    """Update the custom data on a timeline marker and read it back.

    Args:
        frame: Timeline-relative frame number of the marker.
        custom_data: New custom data string.
        timecode: Absolute timecode; used instead of ``frame`` when given.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    warnings: list[str] = []
    with _timeline_scope(project, timeline) as tl:
        rel = _marker_frame(tl, frame, timecode, warnings)
        if rel not in _markers_of(tl):
            raise WriteNotApplied(f"no marker at frame {rel}")
        ok = tl.UpdateMarkerCustomData(rel, custom_data)
        landed = _markers_of(tl).get(rel, {}).get("customData")
    if landed != custom_data:
        raise WriteNotApplied(
            f"UpdateMarkerCustomData returned {ok!r} but the data reads {landed!r}"
        )
    return json.dumps({"frame": rel, "customData": landed, "verified": True})


# ---------------------------------------------------------------------------
# Timeline item (clip) markers
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_add_item_marker(
    frame: int,
    color: str = "Blue",
    name: str = "",
    note: str = "",
    duration: int = 1,
    custom_data: str = "",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add a marker to a timeline item (frame offset from the clip start) and read it back.

    The frame is counted from the start of the item's **source clip**, not from the
    item's in point: on a trimmed item (in point 10) a marker at frame 5 is accepted and
    keeps key 5 (measured on 21.2.1.7).  A frame past the clip's end is refused.

    Args:
        frame: Frame offset from the source clip's start (0 = the clip's first frame).
        color: Marker color.
        name: Marker name.
        note: Marker note.
        duration: Marker duration in frames.
        custom_data: Optional custom data.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _check_color(color)
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        if frame in _markers_of(item):
            raise WriteNotApplied(
                f"a marker already exists at clip frame {frame}", code="MARKER_EXISTS"
            )
        _add_clip_frame_marker(
            item, frame, color, name, note, duration, custom_data, "the item's source clip"
        )
    return json.dumps({"frame": frame, "color": color, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_markers(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get all markers on a timeline item (keys are frame offsets from the clip start).

    Args:
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ,
    ) as (_, item):
        markers = _markers_of(item)
    return json.dumps(_ser(markers), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_item_marker_at_frame(
    frame: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete a marker on a timeline item at a frame offset and read the markers back.

    Args:
        frame: Frame offset of the marker (from the clip start).
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        if frame not in _markers_of(item):
            return json.dumps({"deleted": False, "frame": frame, "reason": "no marker there"})
        ok = item.DeleteMarkerAtFrame(frame)
        gone = frame not in _markers_of(item)
    if not gone:
        raise WriteNotApplied(f"DeleteMarkerAtFrame returned {ok!r} but the marker is still there")
    return json.dumps({"deleted": True, "frame": frame, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_delete_item_markers_by_color(
    color: str = "All",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete markers of one color on a timeline item, or every marker with 'All'.

    ``EXPORT_DRT`` drops item markers.

    Args:
        color: Marker color to delete, or 'All' (empty also means all).
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    wanted = _delete_color(color)
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        before = _markers_of(item)
        targets = [f for f, m in before.items() if wanted == _ALL or m.get("color") == wanted]
        if not targets:
            return json.dumps({"deleted": 0, "color": wanted})
        ok = item.DeleteMarkersByColor(wanted)
        after = _markers_of(item)
    left = [f for f in targets if f in after]
    if left:
        raise WriteNotApplied(
            f"DeleteMarkersByColor returned {ok!r} but {len(left)} marker(s) remain"
        )
    return json.dumps({"deleted": len(targets), "color": wanted, "verified": True})


# ---------------------------------------------------------------------------
# Media pool item markers
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_add_clip_marker(
    clip_name: str,
    frame: int,
    color: str = "Blue",
    name: str = "",
    note: str = "",
    duration: int = 1,
    custom_data: str = "",
) -> str:
    """Add a marker to a media pool clip (frame offset from the clip start) and read it back.

    Args:
        clip_name: Clip name, id or file path (an ambiguous name is an error).
        frame: Frame offset from the clip start.
        color: Marker color.
        name: Marker name.
        note: Marker note.
        duration: Duration in frames.
        custom_data: Optional custom data.
    """
    _check_color(color)
    _, _, mp = _boilerplate()
    clip = addressing.resolve_clip(mp, clip_name)
    if frame in _markers_of(clip):
        raise WriteNotApplied(
            f"'{clip_name}' already has a marker at frame {frame}", code="MARKER_EXISTS"
        )
    _add_clip_frame_marker(clip, frame, color, name, note, duration, custom_data, f"'{clip_name}'")
    return json.dumps({"clip": clip_name, "frame": frame, "color": color, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_markers(clip_name: str) -> str:
    """Get all markers on a media pool clip (keys are frame offsets from the clip start).

    Args:
        clip_name: Clip name, id or file path (an ambiguous name is an error).
    """
    _, _, mp = _boilerplate()
    clip = addressing.resolve_clip(mp, clip_name)
    return json.dumps(_ser(_markers_of(clip)), indent=2)
