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


#: Resolve's ``AddMarker`` returns False for an empty name (measured on 21.2.1.7), so an empty
#: name becomes this.
DEFAULT_MARKER_NAME = "Marker"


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
        ok = tl.AddMarker(rel, color, name or DEFAULT_MARKER_NAME, note, duration, custom_data)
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
            item,
            frame,
            color,
            name or DEFAULT_MARKER_NAME,
            note,
            duration,
            custom_data,
            "the item's source clip",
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
    _add_clip_frame_marker(
        clip,
        frame,
        color,
        name or DEFAULT_MARKER_NAME,
        note,
        duration,
        custom_data,
        f"'{clip_name}'",
    )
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


# ===========================================================================
# Phase 3 (parity): markers addressed by custom data, pool-clip marker edits and the
# batch marker writer (L3-P-026, 027, 029, 031).
# ``GetMarkerByCustomData`` returns the marker without its frame, so the frame comes from
# ``GetMarkers()``; the delete removes only the first match (lowest frame), measured on
# 21.2.1.7.
# ===========================================================================


def _first_by_custom(markers: dict, data: str):
    for frame in sorted(markers, key=int):
        if markers[frame].get("customData") == data:
            return frame
    return None


def _find_by_custom(obj, data: str, space: str) -> dict:
    if not isinstance(data, str) or not data:
        raise InvalidAddress("custom_data must be a non-empty string")
    markers = _markers_of(obj)
    frame = _first_by_custom(markers, data)
    if frame is None:
        return {"found": False, "custom_data": data}
    return {
        "found": True,
        "frame": frame,
        "frame_space": space,
        "marker": _ser(markers[frame]),
        "matches": sum(1 for m in markers.values() if m.get("customData") == data),
    }


def _delete_by_custom(obj, data: str, space: str) -> dict:
    if not isinstance(data, str) or not data:
        raise InvalidAddress("custom_data must be a non-empty string")
    before = _markers_of(obj)
    frame = _first_by_custom(before, data)
    ok = obj.DeleteMarkerByCustomData(data)
    after = _markers_of(obj)
    if frame is None or (not ok and len(after) == len(before)):
        return {"deleted": False, "reason": "no marker with that custom data", "custom_data": data}
    if frame in after and after[frame].get("customData") == data or len(after) != len(before) - 1:
        raise WriteNotApplied(
            f"DeleteMarkerByCustomData returned {ok!r}; markers {len(before)} -> {len(after)}"
        )
    return {
        "deleted": True,
        "frame": frame,
        "frame_space": space,
        "remaining_with_same_data": sum(1 for m in after.values() if m.get("customData") == data),
        "note": "only the first match (lowest frame) is deleted per call",
        "verified": True,
    }


def _custom_data_at(obj, frame: int, space: str) -> dict:
    markers = _markers_of(obj)
    if frame not in markers:
        return {"found": False, "frame": frame, "frame_space": space}
    return {
        "found": True,
        "frame": frame,
        "frame_space": space,
        "custom_data": obj.GetMarkerCustomData(frame) or "",
    }


def _update_custom_data(obj, frame: int, data: str, space: str) -> dict:
    markers = _markers_of(obj)
    if frame not in markers:
        return {"updated": False, "reason": f"no marker at frame {frame}", "frame_space": space}
    ok = obj.UpdateMarkerCustomData(frame, data)
    landed = _markers_of(obj).get(frame, {}).get("customData")
    if landed != data:
        raise WriteNotApplied(f"UpdateMarkerCustomData returned {ok!r}; the data reads {landed!r}")
    return {"updated": True, "frame": frame, "custom_data": landed, "verified": True}


_TL_SPACE = "timeline-relative"
_ITEM_SPACE = "offset from the source clip start"


@mcp.tool
@safe_resolve_call
def cutmaster_get_timeline_marker_by_custom_data(custom_data: str, timeline: str = "") -> str:
    """Find the first timeline marker whose custom data equals ``custom_data``.

    Returns the marker (colour, name, note, duration, customData) and its timeline-relative
    ``frame`` (Resolve's own result omits the frame), plus how many markers share the data.

    Args:
        custom_data: Custom data string to look for.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, _READ + ("GetMarkerByCustomData",)) as tl:
        out = _find_by_custom(tl, custom_data, _TL_SPACE)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_timeline_marker_custom_data(
    frame: int | None = None, timecode: str = "", timeline: str = ""
) -> str:
    """Get the custom data of the timeline marker at a frame (timeline-relative) or timecode.

    Args:
        frame: Timeline-relative frame of the marker.
        timecode: Absolute timecode; used instead of ``frame`` when given.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, _READ + ("GetMarkerCustomData",)) as tl:
        rel = _marker_frame(tl, frame, timecode, [])
        out = _custom_data_at(tl, rel, _TL_SPACE)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_timeline_marker_by_custom_data(custom_data: str, timeline: str = "") -> str:
    """Delete the first timeline marker (lowest frame) with the given custom data.

    A call that matches nothing reports ``deleted: false``, not an error.  One marker per
    call even when several share the data (measured on 21.2.1.7).

    Args:
        custom_data: Custom data string of the marker to delete.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        out = _delete_by_custom(tl, custom_data, _TL_SPACE)
    return json.dumps(out, indent=2)


def _item_marker_scope(project, locator: dict, reads: bool = False):
    if reads:
        locator = {**locator, "calls": _READ + ("GetMarkerByCustomData", "GetMarkerCustomData")}
    return _item_scope(project, **locator)


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_marker_by_custom_data(
    custom_data: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Find the first marker on a timeline item whose custom data equals ``custom_data``.

    ``frame`` is an offset from the item's source clip start.

    Args:
        custom_data: Custom data string to look for.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    loc = dict(
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    )
    with _item_marker_scope(project, loc, True) as (_, item):
        out = _find_by_custom(item, custom_data, _ITEM_SPACE)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_marker_custom_data(
    frame: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get the custom data of the item marker at a frame offset from the source clip start.

    Args:
        frame: Frame offset of the marker.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    loc = dict(
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    )
    with _item_marker_scope(project, loc, True) as (_, item):
        out = _custom_data_at(item, frame, _ITEM_SPACE)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_update_item_marker_custom_data(
    frame: int,
    custom_data: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the custom data of the item marker at a frame offset and read it back.

    No marker at the frame reports ``updated: false``.

    Args:
        frame: Frame offset of the marker (from the source clip start).
        custom_data: New custom data string.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    loc = dict(
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    )
    with _item_marker_scope(project, loc) as (_, item):
        out = _update_custom_data(item, frame, custom_data, _ITEM_SPACE)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_item_marker_by_custom_data(
    custom_data: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete the first marker (lowest frame) on a timeline item with the given custom data.

    No match reports ``deleted: false``.

    Args:
        custom_data: Custom data string of the marker to delete.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    loc = dict(
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    )
    with _item_marker_scope(project, loc) as (_, item):
        out = _delete_by_custom(item, custom_data, _ITEM_SPACE)
    return json.dumps(out, indent=2)


# --- media pool clip markers (frames are offsets from the clip start) ----------


def _clip_of(clip: str):
    _, _, mp = _boilerplate()
    return addressing.resolve_clip(mp, clip)


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_marker_by_custom_data(clip: str, custom_data: str) -> str:
    """Find the first marker on a media pool clip whose custom data equals ``custom_data``.

    ``frame`` is an offset from the clip start.

    Args:
        clip: Clip name, id or file path (an ambiguous name is an error).
        custom_data: Custom data string to look for.
    """
    return json.dumps(_find_by_custom(_clip_of(clip), custom_data, _ITEM_SPACE), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_marker_custom_data(clip: str, frame: int) -> str:
    """Get the custom data of the media pool clip's marker at a frame offset from the clip start.

    Args:
        clip: Clip name, id or file path (an ambiguous name is an error).
        frame: Frame offset of the marker.
    """
    return json.dumps(_custom_data_at(_clip_of(clip), frame, _ITEM_SPACE), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_update_clip_marker_custom_data(clip: str, frame: int, custom_data: str) -> str:
    """Set the custom data of a media pool clip's marker at a frame offset and read it back.

    No marker at the frame reports ``updated: false``.

    Args:
        clip: Clip name, id or file path (an ambiguous name is an error).
        frame: Frame offset of the marker (from the clip start).
        custom_data: New custom data string.
    """
    return json.dumps(
        _update_custom_data(_clip_of(clip), frame, custom_data, _ITEM_SPACE), indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_clip_marker_at_frame(clip: str, frame: int) -> str:
    """Delete a media pool clip's marker at a frame offset and read the markers back.

    No marker there reports ``deleted: false``.

    Args:
        clip: Clip name, id or file path (an ambiguous name is an error).
        frame: Frame offset of the marker (from the clip start).
    """
    obj = _clip_of(clip)
    if frame not in _markers_of(obj):
        return json.dumps({"deleted": False, "frame": frame, "reason": "no marker there"})
    ok = obj.DeleteMarkerAtFrame(frame)
    if frame in _markers_of(obj):
        raise WriteNotApplied(f"DeleteMarkerAtFrame returned {ok!r} but the marker is still there")
    return json.dumps({"deleted": True, "frame": frame, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_delete_clip_markers_by_color(clip: str, color: str = "All") -> str:
    """Delete a media pool clip's markers of one colour, or all with 'All', and read back.

    Args:
        clip: Clip name, id or file path (an ambiguous name is an error).
        color: Marker colour, or 'All' (empty also means all).
    """
    wanted = _delete_color(color)
    obj = _clip_of(clip)
    before = _markers_of(obj)
    targets = [f for f, m in before.items() if wanted == _ALL or m.get("color") == wanted]
    if not targets:
        return json.dumps({"deleted": 0, "color": wanted})
    ok = obj.DeleteMarkersByColor(wanted)
    left = [f for f in targets if f in _markers_of(obj)]
    if left:
        raise WriteNotApplied(
            f"DeleteMarkersByColor returned {ok!r} but {len(left)} marker(s) remain"
        )
    return json.dumps({"deleted": len(targets), "color": wanted, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_delete_clip_marker_by_custom_data(clip: str, custom_data: str) -> str:
    """Delete the first marker (lowest frame) on a media pool clip with the given custom data.

    No match reports ``deleted: false``.

    Args:
        clip: Clip name, id or file path (an ambiguous name is an error).
        custom_data: Custom data string of the marker to delete.
    """
    return json.dumps(_delete_by_custom(_clip_of(clip), custom_data, _ITEM_SPACE), indent=2)


# --- batch writer ------------------------------------------------------------------

_BATCH_KEYS = frozenset(
    {"at_s", "frame", "timecode", "duration_frames", "color", "name", "note", "custom_data"}
)


def _batch_rows(markers) -> list[dict]:
    if isinstance(markers, str):
        try:
            markers = json.loads(markers)
        except ValueError as exc:
            raise InvalidAddress(f"markers is not valid JSON: {exc}") from exc
    if not isinstance(markers, list) or not markers:
        raise InvalidAddress("markers must be a non-empty list of marker rows")
    for n, row in enumerate(markers, 1):
        if not isinstance(row, dict):
            raise InvalidAddress(f"row {n} is not an object")
        unknown = sorted(set(row) - _BATCH_KEYS)
        if unknown:
            raise InvalidAddress(f"row {n}: unknown key(s) {unknown}; valid: {sorted(_BATCH_KEYS)}")
    return markers


@mcp.tool
@safe_resolve_call
def cutmaster_add_timeline_markers(
    markers: list[dict] | str, dry_run: bool = False, timeline: str = ""
) -> str:
    """Add many timeline markers in one call, with one readback.

    Each row has one position: ``at_s`` (seconds from the timeline start), ``frame``
    (timeline-relative) or ``timecode`` (absolute); and optional ``duration_frames``
    (default 1), ``color`` (default Blue; the caller decides it), ``name`` (empty becomes
    'Marker': Resolve refuses an empty name), ``note`` and ``custom_data``.  Every row is checked first and one bad row (bad colour, position
    outside the timeline, two rows on one frame) refuses the whole batch.  A frame that
    already holds a marker is reported in ``skipped_existing`` and left alone.
    ``dry_run`` lists what would be written.  Returns requested, added, skipped_existing,
    verified.

    Args:
        markers: List (or JSON string) of marker rows.
        dry_run: Validate and list, write nothing.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    rows = _batch_rows(markers)
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        start = addressing.timeline_start_frame(tl)
        end = tl.GetEndFrame()
        span = int(end) - start if end is not None else None
        fps = addressing.timeline_frame_rate(tl)
        plan: list[dict] = []
        seen: dict[int, int] = {}
        for n, row in enumerate(rows, 1):
            given = [k for k in ("at_s", "frame", "timecode") if row.get(k) not in (None, "")]
            if len(given) != 1:
                raise InvalidAddress(f"row {n}: give exactly one of at_s, frame, timecode")
            if given[0] == "at_s":
                if fps is None:
                    raise InvalidAddress(f"row {n}: the timeline frame rate is unreadable")
                at = row["at_s"]
                if isinstance(at, bool) or not isinstance(at, int | float) or at < 0:
                    raise InvalidAddress(f"row {n}: at_s must be a number of seconds, 0 or more")
                rel = int(round(float(at) * float(fps)))
            elif given[0] == "frame":
                if isinstance(row["frame"], bool) or not isinstance(row["frame"], int):
                    raise InvalidAddress(f"row {n}: frame must be a whole number")
                rel = row["frame"]
            else:
                rel = _marker_frame(tl, None, str(row["timecode"]), [])
            if span is not None and not 0 <= rel < span:
                raise InvalidAddress(
                    f"row {n}: frame {rel} is outside the timeline [0, {span}); markers are "
                    "timeline-relative"
                )
            if rel in seen:
                raise InvalidAddress(f"row {n}: frame {rel} is also row {seen[rel]}")
            seen[rel] = n
            color = row.get("color") or "Blue"
            _check_color(color)
            dur = row.get("duration_frames", 1)
            if isinstance(dur, bool) or not isinstance(dur, int) or dur < 1:
                raise InvalidAddress(
                    f"row {n}: duration_frames must be a whole number of 1 or more"
                )
            plan.append(
                {
                    "frame": rel,
                    "color": color,
                    "name": str(row.get("name") or DEFAULT_MARKER_NAME),
                    "note": str(row.get("note", "")),
                    "duration": dur,
                    "custom_data": str(row.get("custom_data", "")),
                }
            )
        existing = _markers_of(tl)
        todo = [p for p in plan if p["frame"] not in existing]
        skipped = [
            {"frame": p["frame"], "reason": f"marker exists at frame {p['frame']}"}
            for p in plan
            if p["frame"] in existing
        ]
        if dry_run:
            return json.dumps(
                {
                    "dry_run": True,
                    "requested": len(plan),
                    "would_add": todo,
                    "skipped_existing": skipped,
                },
                indent=2,
            )
        failed = []
        for p in todo:
            ok = tl.AddMarker(
                p["frame"], p["color"], p["name"], p["note"], p["duration"], p["custom_data"]
            )
            if not ok:
                failed.append(p["frame"])
        after = _markers_of(tl)
        landed = [p["frame"] for p in todo if after.get(p["frame"], {}).get("color") == p["color"]]
    missing = [p["frame"] for p in todo if p["frame"] not in landed]
    if missing:
        raise WriteNotApplied(
            f"{len(missing)} of {len(todo)} marker(s) did not read back: frames {missing} "
            f"(AddMarker refused {failed})"
        )
    return json.dumps(
        {
            "requested": len(plan),
            "added": len(landed),
            "skipped_existing": skipped,
            "verified": True,
        },
        indent=2,
    )
