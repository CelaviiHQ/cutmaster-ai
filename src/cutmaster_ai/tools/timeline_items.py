"""Timeline item tools — versions, takes, flags, color groups, playhead.

Item tools take ``timeline_item_id`` (a unique id) or the 1-based
``track_type`` / ``track_index`` / ``item_index`` triple, and ``timeline`` (a name
or unique id; empty = the current timeline).  See ``timeline_edit`` for the
addressing rules.
"""

import json

from .. import addressing, context, readback
from ..config import mcp
from ..constants import CLIP_COLORS, MARKER_COLORS, VERSION_TYPES
from ..errors import (
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from .timeline_edit import _brief, _item_scope, _kind_of, _timeline_scope

#: ``versionType`` argument of the version calls: ``0`` local, ``1`` remote.
_VERSION_TYPE_IDS = {"local": 0, "remote": 1}
#: ``ClearFlags`` / ``DeleteMarkersByColor`` take this word to mean every colour.
_ALL = "All"

_READ = ("GetItemListInTrack", "GetItemsByUniqueIds")


def _version_id(version_type: str) -> int:
    if version_type not in VERSION_TYPES:
        raise InvalidAddress(f"Invalid version type. Valid: {', '.join(sorted(VERSION_TYPES))}")
    return _VERSION_TYPE_IDS[version_type]


def _item(project, **kw):
    """Shorthand: the item scope with the common arguments."""
    return _item_scope(project, **kw)


# ---------------------------------------------------------------------------
# Versions (color grade versions)
# ---------------------------------------------------------------------------


def _version_state(item, vid: int) -> dict:
    names = [str(n) for n in (item.GetVersionNameList(vid) or [])]
    current = item.GetCurrentVersion() or {}
    return {
        "versions": names,
        "current": (str(current.get("versionName")) if isinstance(current, dict) else None),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_list_versions(
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """List all grade versions on a timeline item.

    Args:
        version_type: 'local' or 'remote'.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    vid = _version_id(version_type)
    resolve, project, _ = _boilerplate()
    with (
        _item(
            project,
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ) as (tl, item),
        context.restoring_page(resolve, "color", timeline=tl),
    ):
        state = _version_state(item, vid)
    return json.dumps({**state, "type": version_type}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_add_version(
    name: str,
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add a new grade version to a timeline item and make it the active one.

    ``AddVersion`` works on the Color page only; the tool opens it and puts the
    page back.  A name that already exists returns ``status: version_exists`` and
    changes nothing.  Version names are compared as text.

    Args:
        name: Version name.
        version_type: 'local' or 'remote'.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    vid = _version_id(version_type)
    resolve, project, _ = _boilerplate()
    with (
        _item(
            project,
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ) as (tl, item),
        context.restoring_page(resolve, "color", timeline=tl),
    ):
        before = _version_state(item, vid)
        if str(name) in before["versions"]:
            return json.dumps({"status": "version_exists", **before, "type": version_type})
        ok = item.AddVersion(name, vid)
        after = _version_state(item, vid)
    if str(name) not in after["versions"]:
        raise WriteNotApplied(
            f"AddVersion returned {ok!r} but {name!r} is not in {after['versions']}"
        )
    if after["current"] != str(name):
        raise WriteNotApplied(
            f"version {name!r} was added but the active version is {after['current']!r}",
            code="VERSION_NOT_ACTIVE",
        )
    return json.dumps({"status": "added", **after, "type": version_type}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_load_version(
    name: str,
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Switch to a specific grade version and read the active version back.

    Args:
        name: Version name to load.
        version_type: 'local' or 'remote'.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    vid = _version_id(version_type)
    resolve, project, _ = _boilerplate()
    with (
        _item(
            project,
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ) as (tl, item),
        context.restoring_page(resolve, "color", timeline=tl),
    ):
        ok = item.LoadVersionByName(name, vid)
        state = _version_state(item, vid)
    if state["current"] != str(name):
        raise WriteNotApplied(
            f"LoadVersionByName returned {ok!r} but the active version is {state['current']!r}",
            code="VERSION_NOT_ACTIVE",
        )
    return json.dumps({"status": "loaded", **state, "type": version_type}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_version(
    name: str,
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete a grade version and check it is gone.

    Resolve refuses to delete the active version (``DeleteVersionByName`` returns
    False; measured on 21.2.1.7): load another one first with ``cutmaster_load_version``.

    Args:
        name: Version name to delete.
        version_type: 'local' or 'remote'.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    vid = _version_id(version_type)
    resolve, project, _ = _boilerplate()
    with (
        _item(
            project,
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ) as (tl, item),
        context.restoring_page(resolve, "color", timeline=tl),
    ):
        active = item.GetCurrentVersion() or {}
        if str(active.get("versionName")) == str(name) and active.get("versionType") == vid:
            raise InvalidAddress(
                f"{name!r} is the active {version_type} version and Resolve refuses to delete "
                "the active version: load another version first (cutmaster_load_version)"
            )
        ok = item.DeleteVersionByName(name, vid)
        state = _version_state(item, vid)
    if str(name) in state["versions"]:
        raise WriteNotApplied(f"DeleteVersionByName returned {ok!r} but {name!r} still exists")
    return json.dumps({"status": "deleted", **state, "type": version_type}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_rename_version(
    old_name: str,
    new_name: str,
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Rename a grade version and read the names back.

    Args:
        old_name: Current version name.
        new_name: New version name.
        version_type: 'local' or 'remote'.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    vid = _version_id(version_type)
    resolve, project, _ = _boilerplate()
    with (
        _item(
            project,
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ) as (tl, item),
        context.restoring_page(resolve, "color", timeline=tl),
    ):
        ok = item.RenameVersionByName(old_name, new_name, vid)
        state = _version_state(item, vid)
    if str(new_name) not in state["versions"] or str(old_name) in state["versions"]:
        raise WriteNotApplied(
            f"RenameVersionByName returned {ok!r} but the versions are {state['versions']}"
        )
    return json.dumps({"status": "renamed", **state, "type": version_type}, indent=2)


# ---------------------------------------------------------------------------
# Takes
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_takes(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """List all takes on a timeline item.

    Args:
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ,
    ) as (_, item):
        count = item.GetTakesCount() or 0
        selected = item.GetSelectedTakeIndex()
        takes = []
        for i in range(1, count + 1):  # 1-based
            take = item.GetTakeByIndex(i)
            takes.append(_ser(take) if take else {"index": i})
    return json.dumps({"takes": takes, "selected": selected, "count": count}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_select_take(
    take_index: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Select a specific take on a timeline item and read the selection back.

    Args:
        take_index: 1-based take index.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        res = readback.verify_by_readback(
            lambda: item.SelectTakeByIndex(take_index), item.GetSelectedTakeIndex, take_index
        )
    if res["verified"] is False:
        raise WriteNotApplied(
            f"SelectTakeByIndex returned {res['write_result']!r} but take {res['readback']} "
            "is selected"
        )
    return json.dumps(
        {"requested": take_index, "selected": res["readback"], "verified": res["verified"]}
    )


@mcp.tool
@safe_resolve_call
def cutmaster_finalize_take(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Finalize the current take (remove other takes, keep selected).

    Args:
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        before = item.GetTakesCount() or 0
        ok = item.FinalizeTake()
        after = item.GetTakesCount() or 0
    if not ok:
        raise WriteNotApplied("FinalizeTake returned False (the item may have no takes)")
    return json.dumps({"finalized": True, "takes_before": before, "takes_after": after})


# ---------------------------------------------------------------------------
# Flags & colors
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_add_item_flag(
    color: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add a flag to a timeline item and read the flag list back.

    Flag colours are the marker palette (Blue, Cyan, Green, Yellow, Red, Pink,
    Purple, Fuchsia, Rose, Lavender, Sky, Mint, Lemon, Sand, Cocoa, Cream), not the
    clip-colour palette.

    Args:
        color: Flag colour (marker palette).
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if color not in MARKER_COLORS:
        raise InvalidAddress(
            f"Invalid flag color '{color}'. Valid: {', '.join(sorted(MARKER_COLORS))}"
        )
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        ok = item.AddFlag(color)
        flags = item.GetFlagList() or []
    if color not in flags:
        raise WriteNotApplied(f"AddFlag returned {ok!r} but the flags are {flags}")
    return json.dumps({"flags": flags, "added": color})


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_flags(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get all flags on a timeline item.

    Args:
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ,
    ) as (_, item):
        flags = item.GetFlagList() or []
    return json.dumps({"flags": flags}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_clear_item_flags(
    color: str = "",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Clear flags from a timeline item and read the flag list back.

    Args:
        color: Flag colour to clear (marker palette), or empty / 'All' to clear all.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    wanted = _ALL if color in ("", _ALL) else color
    if wanted != _ALL and wanted not in MARKER_COLORS:
        raise InvalidAddress(
            f"Invalid flag color '{color}'. Valid: All, {', '.join(sorted(MARKER_COLORS))}"
        )
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        ok = item.ClearFlags(wanted)
        flags = item.GetFlagList() or []
    still = flags if wanted == _ALL else [c for c in flags if c == wanted]
    if still:
        raise WriteNotApplied(f"ClearFlags({wanted!r}) returned {ok!r} but flags remain: {flags}")
    return json.dumps({"cleared": wanted, "flags": flags})


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_clip_color(
    color: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the clip color on a timeline item and read it back.

    Generators and titles accept the call, return True and drop the colour; the
    read-back catches that and the tool says so.

    Args:
        color: Clip color name.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if color not in CLIP_COLORS:
        raise InvalidAddress(f"Invalid color '{color}'. Valid: {', '.join(sorted(CLIP_COLORS))}")
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        res = readback.set_clip_color_checked(item, color)
        kind = _kind_of(item, track_type)
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetClipColor returned {res['write_result']!r} but the clip colour reads "
            f"{res['readback']!r}; a {kind or 'this'} item does not keep a clip colour"
        )
    return json.dumps({"requested": color, "readback": res["readback"], "verified": True})


# ---------------------------------------------------------------------------
# Color groups
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_color_groups() -> str:
    """List all color groups in the current project."""
    _, project, _ = _boilerplate()
    groups = project.GetColorGroupsList() or []
    names = [g.GetName() for g in groups if g]
    return json.dumps({"color_groups": names}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_assign_to_color_group(
    group_name: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Assign a timeline item to a color group and read the group back.

    Args:
        group_name: Color group name.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    groups = project.GetColorGroupsList() or []
    group = next((g for g in groups if g.GetName() == group_name), None)
    if not group:
        raise ResolveError(f"Color group '{group_name}' not found.", code="COLOR_GROUP_NOT_FOUND")
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        ok = item.AssignToColorGroup(group)
        landed = item.GetColorGroup()
        landed_name = landed.GetName() if landed else None
    if landed_name != group_name:
        raise WriteNotApplied(
            f"AssignToColorGroup returned {ok!r} but the item's group is {landed_name!r}"
        )
    return json.dumps({"group": landed_name, "verified": True})


# ---------------------------------------------------------------------------
# Playhead / timecode
# ---------------------------------------------------------------------------


def _playhead_info(tl) -> dict:
    tc = tl.GetCurrentTimecode()
    info: dict = {"timecode": tc, "timeline": tl.GetName()}
    fps = addressing.timeline_frame_rate(tl)
    if tc and fps:
        try:
            frame = addressing.timecode_to_frames(tc, fps)
            info["frame"] = frame
            info["frame_relative"] = frame - addressing.timeline_start_frame(tl)
        except ResolveError:
            pass
    return info


@mcp.tool
@safe_resolve_call
def cutmaster_get_playhead_position(timeline: str = "") -> str:
    """Get the current playhead timecode.

    ``frame`` is timeline-absolute (counted from 00:00:00:00); ``frame_relative``
    counts from the timeline start.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("GetCurrentTimecode",)) as tl:
        info = _playhead_info(tl)
    return json.dumps(info, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_playhead_position(timecode: str, timeline: str = "") -> str:
    """Set the playhead to a timecode and prove it landed.

    The timecode may be absolute (``01:00:05:12`` on a timeline that starts at
    01:00:00:00) or elapsed from the timeline start (``00:00:05:12``): a value below
    the timeline start is lifted by the start.  A drop-frame label that does not
    exist (``00:01:00;00`` at 29.97) is refused.  The tool reads the playhead back
    and compares frames, not strings (``;`` and padding differ), retrying 8 times.

    Args:
        timecode: Timecode string, e.g. '01:00:05:12' or '00:00:05:12'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("SetCurrentTimecode", "GetCurrentTimecode")) as tl:
        fps = addressing.timeline_frame_rate(tl)
        if fps is None:
            raise WriteNotApplied("cannot set the playhead: the timeline frame rate is unreadable")
        drop = addressing.timeline_drop_frame(tl)
        start = addressing.timeline_start_frame(tl)
        frames = addressing.timecode_to_frames(timecode, fps, drop=drop)
        elapsed = frames < start
        target = frames + start if elapsed else frames
        before = tl.GetCurrentTimecode()
        landed = readback.seek_verified(tl, target, fps=fps, drop=drop)
        target_label = addressing.frames_to_timecode(target, fps, bool(drop))
    return json.dumps(
        {
            "requested": timecode,
            "target": target_label,
            "interpreted_as": "elapsed from timeline start" if elapsed else "absolute",
            "before": before,
            "landed": landed,
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_video_item(timeline: str = "") -> str:
    """Get the timeline item currently under the playhead.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("GetCurrentVideoItem",)) as tl:
        item = tl.GetCurrentVideoItem()
        if not item:
            return "No video item at the playhead position."
        info = {
            "name": item.GetName(),
            "duration": item.GetDuration(),
            "unique_id": item.GetUniqueId(),
        }
    return json.dumps(info, indent=2)


# ===========================================================================
# Phase 3 (parity): mark in/out, selection, takes, clip colour, grade snapshots,
# effects (L3-P-001, 002, 021, 022, 030, 035, 036).
# ===========================================================================

_MARK_TYPES = ("video", "audio", "all")


def _mark_type(value) -> str:
    text = str(value or "all").strip().lower()
    if text not in _MARK_TYPES:
        raise InvalidAddress(f"mark_type must be one of {_MARK_TYPES}, got {value!r}")
    return text


def _marks(tl) -> dict:
    """``{video: {in, out} | None, audio: ...}`` from ``GetMarkInOut`` (empty dict = not set)."""
    raw = tl.GetMarkInOut() or {}
    out = {}
    for kind in ("video", "audio"):
        rng = raw.get(kind) or {}
        out[kind] = {"in": rng.get("in"), "out": rng.get("out")} if rng else None
    return out


def _mark_scope(project, timeline: str, call: str):
    """Mark in/out calls act on the handle (measured: Get/SetMarkInOut)."""
    return _timeline_scope(project, timeline, (call,))


@mcp.tool
@safe_resolve_call
def cutmaster_get_mark_in_out(timeline: str = "") -> str:
    """Get a timeline's mark in/out for video and audio.

    Frames are relative to the timeline start (0 = its first frame), unlike the render
    settings ``MarkIn`` / ``MarkOut``, which are timeline-absolute.  A type with no marks
    is ``null``.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _mark_scope(project, timeline, "GetMarkInOut") as tl:
        marks = _marks(tl)
    return json.dumps({**marks, "frame_space": "timeline-relative"}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_mark_in_out(
    mark_in: int, mark_out: int, mark_type: str = "all", timeline: str = ""
) -> str:
    """Set a timeline's mark in and out and read them back.

    Frames are relative to the timeline start.  ``mark_in`` above ``mark_out`` is
    refused (Resolve accepts it); a negative frame is refused (Resolve returns False);
    a frame past the end is accepted by Resolve and reported as a warning.  Do not pass
    these values to ``SetRenderSettings`` ``MarkIn`` / ``MarkOut``, which are absolute
    (a value below the start is clamped silently to frame 0).

    Args:
        mark_in: In frame, timeline-relative, 0 or more.
        mark_out: Out frame, timeline-relative, not below ``mark_in``.
        mark_type: 'video', 'audio' or 'all'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    kind = _mark_type(mark_type)
    for label, value in (("mark_in", mark_in), ("mark_out", mark_out)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InvalidAddress(f"{label} must be a whole frame number of 0 or more")
    if mark_in > mark_out:
        raise InvalidAddress(f"mark_in {mark_in} is after mark_out {mark_out}")
    _, project, _ = _boilerplate()
    warnings = []
    with _mark_scope(project, timeline, "SetMarkInOut") as tl:
        end = tl.GetEndFrame()
        if end is not None:
            span = int(end) - addressing.timeline_start_frame(tl)
            if mark_out > span:
                warnings.append(f"mark_out {mark_out} is past the timeline end ({span} frames)")
        ok = tl.SetMarkInOut(mark_in, mark_out, kind)
        got = _marks(tl)
    kinds = ("video", "audio") if kind == "all" else (kind,)
    want = {"in": mark_in, "out": mark_out}
    bad = [k for k in kinds if got[k] != want]
    if not ok or bad:
        raise WriteNotApplied(f"SetMarkInOut returned {ok!r}; the timeline reads {got}")
    return json.dumps(
        {**got, "requested": want, "type": kind, "verified": True, "warnings": warnings}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_clear_mark_in_out(mark_type: str = "all", timeline: str = "") -> str:
    """Clear a timeline's mark in/out (video, audio or both) and read back.

    Args:
        mark_type: 'video', 'audio' or 'all'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    kind = _mark_type(mark_type)
    _, project, _ = _boilerplate()
    with _mark_scope(project, timeline, "ClearMarkInOut") as tl:
        ok = tl.ClearMarkInOut(kind)
        got = _marks(tl)
    kinds = ("video", "audio") if kind == "all" else (kind,)
    if not ok or any(got[k] is not None for k in kinds):
        raise WriteNotApplied(f"ClearMarkInOut returned {ok!r}; the timeline reads {got}")
    return json.dumps({**got, "cleared": kind, "verified": True}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_selected_timeline_items(
    include_transitions: bool = False, timeline: str = ""
) -> str:
    """List the timeline items the user has selected in the UI (Resolve 21.0.4+).

    An empty list is a valid answer.  From 21.2.1 the selection can contain
    transitions: they are left out (counted in ``transitions_skipped``) unless
    ``include_transitions``, so "delete the selected clips" never takes one by accident.
    ``start`` / ``end`` are timeline-absolute, ``end`` exclusive.

    Args:
        include_transitions: Also return selected transitions (kind 'transition').
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _requires_method(tl, "GetSelectedClips", "21.0.4")
        selected = tl.GetSelectedClips() or []
        rows, skipped = [], 0
        for it in selected:
            kind = it.GetType() if api_has(it, "GetType") else _kind_of(it)
            if kind == "transition" and not include_transitions:
                skipped += 1
                continue
            row = _brief(it)
            row["kind"] = kind
            rows.append(row)
    return json.dumps({"count": len(rows), "items": rows, "transitions_skipped": skipped}, indent=2)


# --- takes, clip colour ------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_add_take(
    clip: str,
    start_frame: int | None = None,
    end_frame: int | None = None,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add a media pool clip as a new take on a timeline item.

    A first take turns the item into a take selector: its current clip becomes take 1
    and the new clip take 2 (measured: 0 takes becomes 2), and take 1 stays selected.
    ``start_frame`` / ``end_frame`` are source frames of the added clip (default: the
    whole clip).  Read back with the take count.

    Args:
        clip: Media pool clip name, id or file path (an ambiguous name is an error).
        start_frame: First source frame to use (optional).
        end_frame: Last source frame to use (optional).
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    for label, value in (("start_frame", start_frame), ("end_frame", end_frame)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise InvalidAddress(f"{label} must be a whole frame number of 0 or more")
    if None not in (start_frame, end_frame) and start_frame >= end_frame:
        raise InvalidAddress("start_frame must be below end_frame")
    _, project, mp = _boilerplate()
    pool_clip = addressing.resolve_clip(mp, clip)
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        before = int(item.GetTakesCount() or 0)
        args = [pool_clip]
        if start_frame is not None or end_frame is not None:
            args += [start_frame, end_frame]
        ok = item.AddTake(*args)
        after = int(item.GetTakesCount() or 0)
    expected = max(before, 1) + 1
    if not ok or after != expected:
        raise WriteNotApplied(
            f"AddTake returned {ok!r}; takes {before} -> {after} (expected {expected})"
        )
    return json.dumps(
        {
            "unique_id": item.GetUniqueId(),
            "takes_before": before,
            "takes_after": after,
            "verified": True,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_take(
    take_index: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete one take from a timeline item by its 1-based index and read the count back.

    Args:
        take_index: 1-based take index (1 to the take count).
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if isinstance(take_index, bool) or not isinstance(take_index, int):
        raise InvalidAddress("take_index must be a whole number")
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        count = int(item.GetTakesCount() or 0)
        if not 1 <= take_index <= count:
            raise InvalidAddress(
                f"take_index {take_index} is outside 1..{count} (takes are 1-based)"
                if count
                else "the item has no takes"
            )
        ok = item.DeleteTakeByIndex(take_index)
        after = int(item.GetTakesCount() or 0)
    if not ok or after != count - 1:
        raise WriteNotApplied(f"DeleteTakeByIndex returned {ok!r}; takes {count} -> {after}")
    return json.dumps(
        {
            "unique_id": item.GetUniqueId(),
            "takes_before": count,
            "takes_after": after,
            "verified": True,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_clip_color(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get a timeline item's clip colour ('' when it has none).

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ,
    ) as (_, item):
        color = item.GetClipColor()
    return json.dumps({"unique_id": item.GetUniqueId(), "clip_color": color or ""})


@mcp.tool
@safe_resolve_call
def cutmaster_clear_item_clip_color(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Clear a timeline item's clip colour and read it back.

    (``cutmaster_clear_clip_color`` is the media pool clip's colour.)

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        before = item.GetClipColor() or ""
        ok = item.ClearClipColor()
        after = item.GetClipColor() or ""
    if after:
        raise WriteNotApplied(f"ClearClipColor returned {ok!r} but the colour reads {after!r}")
    return json.dumps(
        {"unique_id": item.GetUniqueId(), "before": before, "clip_color": "", "verified": True}
    )


# --- grade version snapshots (L4 imports the two plain functions) ---------------


def grade_version_snapshot(item, name: str, version_type: int = 0) -> dict:
    """Add and activate a grade version called ``name``; never overwrites.

    Call it on the Color page (``AddVersion`` is refused elsewhere).  A name that already
    exists returns ``status: version_exists`` and changes nothing.  Returns the previous
    active version, the names now present and the active version read back.
    """
    if not name or not isinstance(name, str):
        raise InvalidAddress("a version name is required")
    before = _version_state(item, version_type)
    if str(name) in before["versions"]:
        return {"status": "version_exists", "previous": before["current"], **before}
    ok = item.AddVersion(name, version_type)
    after = _version_state(item, version_type)
    if str(name) not in after["versions"] or after["current"] != str(name):
        raise WriteNotApplied(
            f"AddVersion returned {ok!r}; versions {after['versions']}, active {after['current']!r}"
        )
    return {"status": "added", "previous": before["current"], **after}


def grade_version_restore(item, name: str, version_type: int = 0) -> dict:
    """Load the grade version ``name`` and read the active version back (names as text)."""
    state = _version_state(item, version_type)
    if str(name) not in state["versions"]:
        raise InvalidAddress(f"no {name!r} version; the item has {state['versions']}")
    ok = item.LoadVersionByName(name, version_type)
    after = _version_state(item, version_type)
    if after["current"] != str(name):
        raise WriteNotApplied(
            f"LoadVersionByName returned {ok!r} but the active version is {after['current']!r}",
            code="VERSION_NOT_ACTIVE",
        )
    return {"status": "restored", "previous": state["current"], **after}


def _grade_tool(fn, name, version_type, locator) -> str:
    vid = _version_id(version_type)
    resolve, project, _ = _boilerplate()
    with (
        _item(project, **locator) as (tl, item),
        context.restoring_page(resolve, "color", timeline=tl),
    ):
        out = fn(item, name, vid)
    return json.dumps({**out, "type": version_type}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_grade_version_snapshot(
    name: str,
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Save the item's current grade as a new named version before changing it.

    Adds version ``name`` and makes it active, returning the previous active version so
    ``cutmaster_grade_version_restore`` can go back.  A name that exists is refused
    (``status: version_exists``), never overwritten.  Opens the Color page for the call
    and puts the page back.

    Args:
        name: Version name to create.
        version_type: 'local' or 'remote'.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _grade_tool(
        grade_version_snapshot,
        name,
        version_type,
        dict(
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ),
    )


@mcp.tool
@safe_resolve_call
def cutmaster_grade_version_restore(
    name: str,
    version_type: str = "local",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Make a saved grade version active again and read the active version back.

    A missing name or a mismatch after loading is an error.

    Args:
        name: Version name to load.
        version_type: 'local' or 'remote'.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _grade_tool(
        grade_version_restore,
        name,
        version_type,
        dict(
            timeline=timeline,
            timeline_item_id=timeline_item_id,
            track_type=track_type,
            track_index=track_index,
            item_index=item_index,
        ),
    )


# --- effects ---------------------------------------------------------------------

_EFFECT_CATEGORIES = ("fusion", "ofx", "audio")


def _effect_category(category: str) -> str:
    text = str(category).strip().lower()
    if text not in _EFFECT_CATEGORIES:
        raise InvalidAddress(f"category must be one of {_EFFECT_CATEGORIES}, got {category!r}")
    return text


def _effect_rows(item, category: str) -> list[dict]:
    rows = []
    for fx in item.GetEffects(category) or []:
        info = fx.GetInfo() or {}
        rows.append(
            {
                "index": fx.GetIndex(),
                "id": info.get("id"),
                "name": info.get("name"),
                "category": info.get("category", category),
                "enabled": fx.GetIsEnabled(),
            }
        )
    return rows


@mcp.tool
@safe_resolve_call
def cutmaster_list_available_effects(media_type: str = "video", query: str = "") -> str:
    """List effects that can be added to a timeline item (Resolve 21.1.2+).

    ``video`` returns Fusion and OFX effects, ``audio`` returns Fairlight effects.  Each
    row is ``{category, id, name}``; pass ``category`` and ``id`` to ``cutmaster_add_effect``.
    The Photo page is out of scope.

    Args:
        media_type: 'video' (default) or 'audio'.
        query: Optional case-insensitive filter on the id or name.
    """
    if media_type not in ("video", "audio"):
        raise InvalidAddress("media_type must be 'video' or 'audio' (photo is not supported)")
    resolve, _, _ = _boilerplate()
    _requires_method(resolve, "GetEffectsList", "21.1.2")
    rows = list(resolve.GetEffectsList(media_type) or [])
    if query:
        needle = query.lower()
        rows = [r for r in rows if needle in f"{r.get('id', '')} {r.get('name', '')}".lower()]
    return json.dumps({"media_type": media_type, "count": len(rows), "effects": rows}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_add_effect(
    category: str,
    effect_id: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add an effect to a timeline item (Resolve 21.1.2+).

    The id is checked against ``cutmaster_list_available_effects`` first.  Resolve
    returns nothing for an id that does not fit the item (a video effect on an audio
    item, or the reverse).  An effect has no unique id: it is addressed by
    ``(category, 1-based index)``, and indexes shift after a delete or move.

    Args:
        category: 'fusion', 'ofx' or 'audio'.
        effect_id: Effect id from the available-effects list.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    cat = _effect_category(category)
    resolve, project, _ = _boilerplate()
    _requires_method(resolve, "GetEffectsList", "21.1.2")
    known = {
        (r.get("category"), r.get("id"))
        for m in ("audio" if cat == "audio" else "video",)
        for r in resolve.GetEffectsList(m) or []
    }
    if (cat, effect_id) not in known:
        raise InvalidAddress(
            f"{effect_id!r} is not an available {cat} effect (see cutmaster_list_available_effects)"
        )
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        _requires_method(item, "AddEffect", "21.1.2")
        before = len(item.GetEffects(cat) or [])
        fx = item.AddEffect(cat, effect_id)
        rows = _effect_rows(item, cat)
    if not fx or len(rows) != before + 1:
        raise WriteNotApplied(
            f"AddEffect returned {fx!r}; {cat} effects {before} -> {len(rows)}: this item type "
            "may not take that effect"
        )
    return json.dumps(
        {"unique_id": item.GetUniqueId(), "category": cat, "effects": rows, "verified": True},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_effects(
    category: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """List the effects of one category applied to a timeline item, in order (21.1.2+).

    Rows are ``{index, id, name, category, enabled}``; ``index`` is 1-based among the
    item's effects of that category.

    Args:
        category: 'fusion', 'ofx' or 'audio'.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    cat = _effect_category(category)
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ,
    ) as (_, item):
        _requires_method(item, "GetEffects", "21.1.2")
        rows = _effect_rows(item, cat)
    return json.dumps(
        {"unique_id": item.GetUniqueId(), "category": cat, "count": len(rows), "effects": rows},
        indent=2,
    )


def _effect_at(item, cat: str, index) -> object:
    if isinstance(index, bool) or not isinstance(index, int):
        raise InvalidAddress("effect index must be a whole number")
    effects = list(item.GetEffects(cat) or [])
    if not 1 <= index <= len(effects):
        raise InvalidAddress(f"no {cat} effect {index}: the item has {len(effects)} (1-based)")
    return effects[index - 1]


@mcp.tool
@safe_resolve_call
def cutmaster_delete_effects(
    category: str,
    indices: list[int],
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete effects from a timeline item by 1-based index within a category (21.1.2+).

    All or nothing: one index that does not resolve refuses the call.  Read the list
    again afterwards, indexes shift.

    Args:
        category: 'fusion', 'ofx' or 'audio'.
        indices: 1-based indexes among the item's effects of that category.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    cat = _effect_category(category)
    if not indices or len(set(indices)) != len(indices):
        raise InvalidAddress("give one or more distinct effect indexes")
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        _requires_method(item, "DeleteEffects", "21.1.2")
        doomed = [_effect_at(item, cat, i) for i in indices]
        before = len(item.GetEffects(cat) or [])
        ok = item.DeleteEffects(doomed)
        rows = _effect_rows(item, cat)
    if not ok or len(rows) != before - len(doomed):
        raise WriteNotApplied(
            f"DeleteEffects returned {ok!r}; {cat} effects {before} -> {len(rows)}"
        )
    return json.dumps(
        {"unique_id": item.GetUniqueId(), "category": cat, "effects": rows, "verified": True},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_effect_enabled(
    category: str,
    index: int,
    enabled: bool,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Enable or disable one effect on a timeline item and read the state back (21.1.2+).

    Args:
        category: 'fusion', 'ofx' or 'audio'.
        index: 1-based index among the item's effects of that category.
        enabled: True to enable, False to disable.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    cat = _effect_category(category)
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        fx = _effect_at(item, cat, index)
        _requires_method(fx, "SetIsEnabled", "21.1.2")
        res = readback.verify_by_readback(
            lambda: fx.SetIsEnabled(bool(enabled)),
            fx.GetIsEnabled,
            bool(enabled),
            compare=lambda e, a: bool(a) == e,
        )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetIsEnabled returned {res['write_result']!r} but the effect reads {res['readback']!r}"
        )
    return json.dumps({"category": cat, "index": index, "enabled": bool(enabled), "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_move_effect(
    category: str,
    index: int,
    new_index: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Move an effect to a new position in its category's stack and read the order back (21.1.2+).

    Order changes the render for stacked OFX and Fusion effects.  Indexes are 1-based
    among the item's effects of that category.

    Args:
        category: 'fusion', 'ofx' or 'audio'.
        index: Current 1-based index of the effect.
        new_index: Destination 1-based index.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    cat = _effect_category(category)
    _, project, _ = _boilerplate()
    with _item(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        fx = _effect_at(item, cat, index)
        count = len(item.GetEffects(cat) or [])
        if (
            isinstance(new_index, bool)
            or not isinstance(new_index, int)
            or not 1 <= new_index <= count
        ):
            raise InvalidAddress(f"new_index must be 1..{count}")
        _requires_method(fx, "SetIndex", "21.1.2")
        ok = fx.SetIndex(new_index)
        now = fx.GetIndex()
        rows = _effect_rows(item, cat)
    if now is None:
        raise WriteNotApplied("the effect handle is stale: it is no longer applied to the item")
    if not ok or now != new_index:
        raise WriteNotApplied(f"SetIndex returned {ok!r}; the effect is at index {now}")
    return json.dumps(
        {
            "category": cat,
            "effects": rows,
            "verified": True,
            "note": "effect order changes the render",
        },
        indent=2,
    )
