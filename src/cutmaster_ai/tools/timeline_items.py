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
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from .timeline_edit import _item_scope, _kind_of, _timeline_scope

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
