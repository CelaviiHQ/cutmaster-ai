"""Timeline management tools — CRUD, tracks, import/export, duplication.

Conventions in this file (lane L3):

* ``timeline`` (a name or unique id; empty = the current timeline) is accepted by
  every timeline-scoped tool.  An ambiguous name is an error, never a guess.
* Resolve's own return values are not believed: every write is read back.
* ``DuplicateTimeline``, ``CreateEmptyTimeline``, ``CreateTimelineFromClips`` and
  ``ImportTimelineFromFile`` leave a different timeline current; each tool puts the
  caller's timeline back unless ``make_current`` is set.
"""

import contextlib
import json
import os
import re

from .. import addressing, clipinfo, compat, context, readback
from ..config import mcp
from ..errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    InvalidClipInfo,
    OutputPathRefused,
    ResolveVersionTooOld,
    TimelineNotFound,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, resolve_safe_dir_ex
from ..utils import paths as _paths
from .timeline_edit import _check_track_type, _timeline_scope

MAX_TRACKS = 32

# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _build_of(resolve) -> str | None:
    """The connected build string, or None when unreadable."""
    try:
        value = resolve.GetVersionString()
    except Exception:
        return None
    return value if isinstance(value, str) and value else None


def _existing_names(project) -> list[str]:
    return [tl.GetName() for tl in addressing.list_timelines(project)]


def _current_id(project) -> str | None:
    cur = project.GetCurrentTimeline()
    return cur.GetUniqueId() if cur else None


def _has_picture(clip) -> bool:
    """True for a pool clip that places a video item (video, still or timeline), not audio-only."""
    kind = compat.get_clip_property(clip, "Type")
    return not (isinstance(kind, str) and kind.strip().lower() in ("audio", "audio only"))


def _count_items(tl, types=("video", "audio")) -> int:
    """Items on the video and audio tracks, counted from ``GetItemListInTrack``."""
    total = 0
    for kind in types:
        for i in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            total += len(tl.GetItemListInTrack(kind, i) or [])
    return total


def _next_version_name(name: str, names: list[str]) -> str:
    """``<name>_vNN``, past every version that exists."""
    pattern = re.compile(rf"^{re.escape(name)}_v(\d+)$")
    highest = 0
    for existing in names:
        m = pattern.match(existing or "")
        if m:
            highest = max(highest, int(m.group(1)))
    return f"{name}_v{highest + 1:02d}"


def _find_folder_for(mp, clips):
    """``(folder, in_one_bin)``: the bin that holds every clip, else the first clip's bin.

    Resolve builds a timeline from clips that sit in several bins (measured on 21.2.1.7,
    api_verification F-049), so a spread is a note for the caller, not an error.
    """
    wanted = {c.GetUniqueId() for c in clips}
    first = None
    for _path, folder in addressing.enumerate_bins(mp):
        ids = {c.GetUniqueId() for c in folder.GetClipList() or []}
        if wanted <= ids:
            return folder, True
        if first is None and clips[0].GetUniqueId() in ids:
            first = folder
    if first is None:
        raise InvalidClipInfo(
            "the first clip was not found in any media pool bin", code="CLIP_NOT_IN_ANY_BIN"
        )
    return first, False


def _set_folder_checked(mp, folder) -> None:
    want = folder.GetUniqueId()
    res = readback.verify_by_readback(
        lambda: mp.SetCurrentFolder(folder),
        lambda: mp.GetCurrentFolder().GetUniqueId() if mp.GetCurrentFolder() else None,
        want,
    )
    if res["verified"] is not True:
        raise WriteNotApplied("SetCurrentFolder did not make the clips' bin current")


def _floor_notes(clips, tl_fps) -> list[dict]:
    """Expected placed length of each clip whose rate differs from the timeline's."""
    notes = []
    if not tl_fps:
        return notes
    for c in clips:
        try:
            fps = float(compat.get_clip_property(c, "FPS"))
            frames = int(float(compat.get_clip_property(c, "Frames")))
        except (TypeError, ValueError):
            continue
        if abs(fps - tl_fps) <= 0.01:
            continue
        notes.append(
            {
                "clip": c.GetName(),
                "source_frames": frames,
                "clip_fps": fps,
                "placed_frames": addressing.source_frames_to_timeline(fps, tl_fps, frames),
            }
        )
    return notes


def _append_and_verify(resolve, project, mp, tl, rows: list[dict], warnings: list[str]) -> dict:
    """``AppendToTimeline`` for validated rows, then prove it from the tracks (R-056).

    Re-checks that ``tl`` is still the current timeline immediately before the call
    (the append writes to whichever timeline is current), refuses a falsy or short
    return, saves the project and re-counts the track items (placements from an
    errored chunk vanish on save), and never trusts the returned items' ids.
    """
    tl_id = tl.GetUniqueId()
    before = _count_items(tl)
    clipinfo.current_timeline_unchanged(project, tl_id)
    items = compat.append_to_timeline(mp, rows)
    res = clipinfo.check_result(len(rows), items)
    pm = resolve.GetProjectManager()
    saved = readback.save_project_if_safe(pm, project) if pm else {"saved": False}
    after = _count_items(tl)
    gained = after - before
    if res["short"]:
        raise WriteNotApplied(
            f"requested {res['requested']} clip(s) but Resolve returned {res['placed']} item(s); "
            f"the tracks gained {gained}"
        )
    if gained < len(rows):
        raise WriteNotApplied(
            f"requested {len(rows)} clip(s); Resolve returned {res['placed']} item(s) but after "
            f"saving the tracks gained only {gained}: the placement did not stick"
        )
    if res["empty_ids"]:
        warnings.append(
            f"{len(res['empty_ids'])} returned item(s) had empty ids; counted from the tracks instead"
        )
    return {
        "requested": len(rows),
        "placed": res["placed"],
        "items_before": before,
        "items_after": after,
        "saved": saved,
    }


# ---------------------------------------------------------------------------
# Timeline CRUD
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_timelines() -> str:
    """List all timelines in the current project.

    Each row has a 1-based ``index``, the ``name``, the ``unique_id`` (address a
    timeline by it when names repeat) and ``is_current``.
    """
    _, project, _ = _boilerplate()
    timelines = addressing.list_timelines(project)
    if not timelines:
        return "No timelines in the current project."
    current = _current_id(project)
    rows = []
    for i in range(1, int(project.GetTimelineCount() or 0) + 1):
        tl = project.GetTimelineByIndex(i)
        if tl:
            uid = tl.GetUniqueId()
            row = {"index": i, "name": tl.GetName(), "unique_id": uid, "is_current": uid == current}
            if api_has(tl, "GetIsEnabled"):  # 21.1.2
                row["enabled"] = tl.GetIsEnabled()
            rows.append(row)
    return json.dumps({"timelines": rows, "count": len(rows)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_timeline(timeline: str = "") -> str:
    """Get info about the current timeline (or the one named by ``timeline``).

    ``start_frame`` is timeline-absolute (86400 at 24 fps for a 01:00:00:00 start);
    ``end_frame`` is exclusive and ``duration_frames`` is ``end_frame - start_frame``.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    reads = (
        "GetName",
        "GetUniqueId",
        "GetStartFrame",
        "GetEndFrame",
        "GetStartTimecode",
        "GetTrackCount",
        "GetSettings",
    )
    with _timeline_scope(project, timeline, reads) as tl:
        start, end = tl.GetStartFrame(), tl.GetEndFrame()
        info = {
            "name": tl.GetName(),
            "unique_id": tl.GetUniqueId(),
            "start_frame": start,
            "end_frame": end,
            "duration_frames": None if start is None or end is None else end - start,
            "frame_rate": addressing.timeline_frame_rate(tl),
            "note": "end_frame is exclusive; duration_frames = end_frame - start_frame",
        }
        with contextlib.suppress(AttributeError, TypeError):
            info["start_timecode"] = tl.GetStartTimecode()
        for tt in ("video", "audio", "subtitle"):
            with contextlib.suppress(AttributeError, TypeError):
                info[f"{tt}_tracks"] = tl.GetTrackCount(tt) or 0
    return json.dumps(info, indent=2)


def _unused_name(project, name: str, if_exists: str, allow_reuse: bool):
    """``(final_name, existing_timeline_or_None)`` for the ``if_exists`` policy."""
    if if_exists not in ("fail", "version", "reuse"):
        raise InvalidAddress("if_exists must be 'fail', 'version' or 'reuse'")
    if if_exists == "reuse" and not allow_reuse:
        raise InvalidAddress("if_exists='reuse' is only available on cutmaster_create_timeline")
    same = [t for t in addressing.list_timelines(project) if t.GetName() == name]
    if not same:
        return name, None
    if if_exists == "reuse":
        if len(same) > 1:
            ids = [t.GetUniqueId() for t in same]
            raise AmbiguousAddress(
                f"timeline name {name!r} matches {len(same)} timelines (ids: {ids})",
                candidates=ids,
            )
        return name, same[0]
    if if_exists == "version":
        return _next_version_name(name, _existing_names(project)), None
    raise InvalidAddress(
        f"a timeline named {name!r} already exists; pass if_exists='version' for the next "
        "free _vNN name, or choose another name"
    )


@mcp.tool
@safe_resolve_call
def cutmaster_create_timeline(
    name: str,
    start_timecode: str = "",
    if_exists: str = "fail",
    make_current: bool = False,
) -> str:
    """Create a new empty timeline.

    ``CreateEmptyTimeline`` returns ``None`` for an empty name, a name already in
    use, or invalid characters, and says nothing more; this tool checks the name
    first.  The caller's current timeline is restored unless ``make_current``.

    Args:
        name: Name for the new timeline.
        start_timecode: Optional start timecode, e.g. '01:00:00:00'.
        if_exists: 'fail' (refuse an existing name), 'version' (use the next free
            ``<name>_vNN``) or 'reuse' (return the existing timeline's id).
        make_current: Leave the new timeline current.
    """
    _, project, mp = _boilerplate()
    final, existing = _unused_name(project, name, if_exists, allow_reuse=True)
    if existing is not None:
        return json.dumps(
            {"name": final, "unique_id": existing.GetUniqueId(), "created": False, "reused": True},
            indent=2,
        )
    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with guard:
        tl = mp.CreateEmptyTimeline(final, start_timecode) if start_timecode else None
        if not start_timecode:
            tl = mp.CreateEmptyTimeline(final)
        if not tl:
            raise WriteNotApplied(
                f"Resolve did not create timeline {final!r}. CreateEmptyTimeline returns None for "
                "an empty name, a name already used, or invalid characters"
            )
        new_id = tl.GetUniqueId()
        if new_id not in [t.GetUniqueId() for t in addressing.list_timelines(project)]:
            raise WriteNotApplied(f"timeline {final!r} is not in the project after creation")
        if make_current:
            readback.set_current_timeline_checked(project, tl)
    return json.dumps(
        {"name": final, "unique_id": new_id, "created": True, "is_current": make_current},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_create_timeline_from_clips(
    name: str,
    clip_names: list[str],
    if_exists: str = "fail",
    make_current: bool = False,
) -> str:
    """Create a timeline populated with the specified clips.

    Every name (or clip id or file path) must resolve to exactly one clip, or
    nothing is created.  ``CreateTimelineFromClips`` takes no track or media-type
    field: clips land where Resolve puts them.  The media pool's current bin is set
    to the clips' bin for the call and restored; Resolve files the new timeline's pool
    item in that bin (measured on 21.2.1.7), so the clips' bin ends up holding it.
    Ordinary clips are checked by pool id after creation.  The caller's current timeline is restored unless
    ``make_current``.

    Args:
        name: Timeline name.
        clip_names: Clip names, ids or file paths from the media pool (bins may differ).
        if_exists: 'fail' or 'version' (the next free ``<name>_vNN``).
        make_current: Leave the new timeline current.
    """
    resolve, project, mp = _boilerplate()
    final, _ = _unused_name(project, name, if_exists, allow_reuse=False)
    clips = addressing.resolve_clips(mp, clip_names)
    folder, in_one_bin = _find_folder_for(mp, clips)
    warnings: list[str] = []
    if not in_one_bin:
        warnings.append(
            "the clips sit in different bins; Resolve accepts that (measured), and the new "
            "timeline's pool item lands in the first clip's bin"
        )
    rows = clipinfo.validate_clip_infos(
        None,
        [{"mediaPoolItem": c} for c in clips],
        kind="create",
        build=_build_of(resolve),
        media_pool=None,
        warnings=warnings,
    )
    warnings = [w for w in warnings if "current media-pool folder not checked" not in w]
    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with guard, context.restoring_folder(mp):
        _set_folder_checked(mp, folder)
        tl = compat.create_timeline_from_clips(mp, final, rows)
        if not tl:
            raise WriteNotApplied(f"Resolve did not create timeline {final!r} from the clips")
        new_id = tl.GetUniqueId()
        if new_id not in [t.GetUniqueId() for t in addressing.list_timelines(project)]:
            raise WriteNotApplied(f"timeline {final!r} is not in the project after creation")
        placed = {
            pool.GetUniqueId()
            for kind in ("video", "audio")
            for i in range(1, int(tl.GetTrackCount(kind) or 0) + 1)
            for it in (tl.GetItemListInTrack(kind, i) or [])
            if (pool := it.GetMediaPoolItem())
        }
        missing = [c.GetName() for c in clips if c.GetUniqueId() not in placed]
        items = _count_items(tl)
        video_items = _count_items(tl, types=("video",))
        if items == 0:
            raise WriteNotApplied(f"timeline {final!r} was created but holds no items")
        if missing:
            warnings.append(
                f"{len(missing)} clip(s) not found by pool id on the new timeline: {missing}"
            )
        video_clips = [c for c in clips if _has_picture(c)]
        if video_items and video_items < len(video_clips):
            # Measured on 21.2.1.7: a clip id given twice is placed once, and the
            # video + audio item count hides it (one video and one audio item read as 2).
            distinct = len({c.GetUniqueId() for c in video_clips})
            cause = (
                "Resolve places a clip given more than once only once"
                if distinct < len(video_clips)
                else "check the new timeline's V1"
            )
            warnings.append(
                f"{len(video_clips)} video clip(s) requested but {video_items} video item(s) "
                f"placed: {cause}"
            )
        if make_current:
            readback.set_current_timeline_checked(project, tl)
    return json.dumps(
        {
            "name": final,
            "unique_id": new_id,
            "clips_requested": len(clips),
            "items": items,
            "video_items": video_items,
            "warnings": warnings,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_current_timeline(name: str) -> str:
    """Switch to a timeline by name or unique id and prove the switch took.

    ``SetCurrentTimeline`` can answer True and stay put, so the current timeline's
    id is read back.  An ambiguous name is an error listing the candidate ids.

    Args:
        name: Timeline name or unique id.
    """
    _, project, _ = _boilerplate()
    tl = addressing.resolve_timeline(project, name)
    readback.set_current_timeline_checked(project, tl)
    actual = _current_id(project)
    return json.dumps(
        {
            "requested": name,
            "name": tl.GetName(),
            "actual": actual,
            "verified": actual == tl.GetUniqueId(),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_timelines(names: list[str]) -> str:
    """Delete timelines by name or unique id.

    Every entry must resolve to exactly one timeline or nothing is deleted.  The
    count is read back.  If the current timeline is deleted the result says which
    timeline Resolve fell back to; otherwise the current timeline is restored.

    Args:
        names: Timeline names or unique ids to delete.
    """
    _, project, mp = _boilerplate()
    if isinstance(names, str) or not names:
        raise InvalidAddress("names must be a non-empty list of timeline names or ids")
    targets, unresolved, ambiguous = [], [], []
    for ref in names:
        try:
            tl = addressing.resolve_timeline(project, ref)
        except AddressNotFound:
            unresolved.append(ref)
            continue
        except AmbiguousAddress as exc:
            ambiguous.append({"ref": ref, "candidates": exc.candidates})
            continue
        if all(t.GetUniqueId() != tl.GetUniqueId() for t in targets):
            targets.append(tl)
    if unresolved or ambiguous:
        raise AddressNotFound(
            f"nothing deleted. Not found: {unresolved}; ambiguous (address by id): {ambiguous}",
            unresolved=unresolved + [a["ref"] for a in ambiguous],
        )
    current = project.GetCurrentTimeline()
    current_id = current.GetUniqueId() if current else None
    ids = [t.GetUniqueId() for t in targets]
    before = int(project.GetTimelineCount() or 0)
    if not mp.DeleteTimelines(targets):
        raise WriteNotApplied("Resolve returned False from DeleteTimelines; nothing was deleted")
    after = int(project.GetTimelineCount() or 0)
    remaining = {t.GetUniqueId() for t in addressing.list_timelines(project)}
    if before - after != len(targets) or remaining & set(ids):
        raise WriteNotApplied(
            f"asked to delete {len(targets)} timeline(s); the project went from {before} to "
            f"{after} and {sorted(remaining & set(ids))} still exist"
        )
    out: dict = {"deleted": len(targets), "ids": ids, "timelines_remaining": after}
    if current_id in ids:
        fallback = project.GetCurrentTimeline()
        out["current_deleted"] = True
        out["fell_back_to"] = (
            {"name": fallback.GetName(), "unique_id": fallback.GetUniqueId()} if fallback else None
        )
    elif current is not None:
        now = project.GetCurrentTimeline()
        if not now or now.GetUniqueId() != current_id:
            readback.set_current_timeline_checked(project, current)
        out["current_restored"] = True
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_duplicate_timeline(
    new_name: str = "",
    make_current: bool = False,
    timeline: str = "",
) -> str:
    """Duplicate a timeline.

    ``DuplicateTimeline`` makes the copy current; this tool puts the caller's
    timeline and the media pool's current bin back unless ``make_current``.  An
    existing name is refused (older builds block on a modal dialog for it).

    Args:
        new_name: Name for the duplicate; empty = '<name> copy'.
        make_current: Leave the duplicate current.
        timeline: Timeline to duplicate (name or unique id); empty = the current one.
    """
    _, project, mp = _boilerplate()
    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with context.restoring_folder(mp), guard:
        with _timeline_scope(project, timeline) as tl:
            names = _existing_names(project)
            source_name = tl.GetName()
            wanted = new_name or f"{source_name} copy"
            if wanted in names:
                if new_name:
                    raise InvalidAddress(f"a timeline named {wanted!r} already exists")
                wanted = _next_version_name(wanted, names)
            source_items = _count_items(tl)
            dup = tl.DuplicateTimeline(wanted)
            if not dup:
                raise WriteNotApplied(f"Resolve did not duplicate timeline {source_name!r}")
            dup_id = dup.GetUniqueId()
            copy_items = _count_items(dup)
        if dup_id not in [t.GetUniqueId() for t in addressing.list_timelines(project)]:
            raise WriteNotApplied(f"the duplicate {wanted!r} is not in the project")
        if make_current:
            readback.set_current_timeline_checked(project, dup)
    out = {
        "name": dup.GetName(),
        "unique_id": dup_id,
        "source_items": source_items,
        "copy_items": copy_items,
        "is_current": make_current,
    }
    if source_items != copy_items:
        out["warnings"] = ["the duplicate's item count differs from the source"]
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_timeline_name(name: str, timeline: str = "") -> str:
    """Rename a timeline (the current one unless ``timeline`` names another).

    Resolve accepts only a unique name.  Some builds refuse to rename the active
    timeline: the tool then switches to another timeline, renames, and switches
    back.  The new name is read back.

    Args:
        name: New name for the timeline.
        timeline: Timeline to rename (name or unique id); empty = the current one.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        target_id = tl.GetUniqueId()
        if name in _existing_names(project):
            raise InvalidAddress(f"a timeline named {name!r} already exists; names must be unique")
        tl.SetName(name)
        if tl.GetName() != name and _current_id(project) == target_id:
            others = [t for t in addressing.list_timelines(project) if t.GetUniqueId() != target_id]
            if not others:
                raise WriteNotApplied(
                    "Resolve refused to rename the active timeline and there is no other "
                    "timeline to switch to first"
                )
            with context.restoring_timeline(project, others[0]):
                tl.SetName(name)
        actual = tl.GetName()
    if actual != name:
        raise WriteNotApplied(f"SetName did not take: the timeline is still called {actual!r}")
    return json.dumps({"unique_id": target_id, "name": actual, "verified": True}, indent=2)


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------

_AUDIO_SUBTYPE = re.compile(r"^(mono|stereo|5\.1(film)?|7\.1(film)?|adaptive\d{1,2})$")


def _require_track(tl, track_type: str, track_index: int) -> int:
    """Validate the type and ``1 <= index <= GetTrackCount``; return the count."""
    _check_track_type(track_type)
    if isinstance(track_index, bool) or not isinstance(track_index, int):
        raise InvalidAddress(f"track_index must be a whole number, got {track_index!r}")
    count = int(tl.GetTrackCount(track_type) or 0)
    if track_index < 1 or track_index > count:
        raise AddressNotFound(
            f"{track_type} track {track_index} does not exist (1..{count}; indexes are 1-based)",
            unresolved=[(track_type, track_index)],
        )
    return count


def _track_signature(tl) -> list[tuple[str, tuple]]:
    sig = []
    for kind in ("video", "audio", "subtitle"):
        for i in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            ids = tuple(it.GetUniqueId() for it in (tl.GetItemListInTrack(kind, i) or []))
            sig.append((kind, ids))
    return sig


@mcp.tool
@safe_resolve_call
def cutmaster_get_track_count(track_type: str = "video", timeline: str = "") -> str:
    """Get the number of tracks of a given type.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _check_track_type(track_type)
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("GetTrackCount",)) as tl:
        count = tl.GetTrackCount(track_type) or 0
    return f"{count} {track_type} track(s)."


@mcp.tool
@safe_resolve_call
def cutmaster_add_track(
    track_type: str,
    sub_type: str = "",
    index: int | None = None,
    timeline: str = "",
) -> str:
    """Add a track to a timeline (at most 32 per type).

    Audio levels: A1 plays at source level, mono strips added as A2 to A16 play 3 dB
    down per channel, and an audio track cloned offline without a Fairlight strip
    renders silent.

    ``index`` places the new track (existing tracks from that index up, with their
    items, move up one).  Blackmagic documents only the ``sub_type`` form of
    ``AddTrack``; the placing form ``{"audioType", "index"}`` works on 21.2.1.7
    (measured), but Resolve itself appends silently for an index of 0 or past the end,
    so the tool refuses those before calling and checks that the track landed where
    asked, returning an error when it did not.  When every track from ``index`` up is
    empty a placed and an appended track look the same: ``placement_checked`` is then
    null and a warning says so.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        sub_type: Audio only: 'mono', 'stereo', '5.1', '5.1film', '7.1', '7.1film',
            'adaptive1'..'adaptive24'.
        index: 1-based position for the new track; empty = append.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _check_track_type(track_type)
    if sub_type:
        if track_type != "audio":
            raise InvalidAddress("sub_type applies to audio tracks only")
        if not _AUDIO_SUBTYPE.match(sub_type):
            raise InvalidAddress(
                f"Invalid audio sub_type {sub_type!r}. Valid: mono, stereo, 5.1, 5.1film, 7.1, "
                "7.1film, adaptive1..adaptive24"
            )
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        before = int(tl.GetTrackCount(track_type) or 0)
        if before >= MAX_TRACKS:
            raise InvalidAddress(f"{track_type} already has {before} tracks (limit {MAX_TRACKS})")
        if index is not None and (index < 1 or index > before + 1):
            raise InvalidAddress(f"index must be between 1 and {before + 1}")
        sig_before = _track_signature(tl)
        if index is None:
            ok = tl.AddTrack(track_type, sub_type) if sub_type else tl.AddTrack(track_type)
        else:
            opts: dict = {"index": index}
            if sub_type:
                opts["audioType"] = sub_type
            ok = tl.AddTrack(track_type, opts)
        after = int(tl.GetTrackCount(track_type) or 0)
        if not ok or after != before + 1:
            raise WriteNotApplied(
                f"AddTrack returned {ok!r}; {track_type} tracks went from {before} to {after}"
                + (" (the 'index' form is undocumented and may be unsupported)" if index else "")
            )
        landed = None
        note = None
        if index is not None:
            expected = list(sig_before)
            kind_positions = [i for i, (k, _) in enumerate(expected) if k == track_type]
            insert_at = (
                kind_positions[index - 1]
                if index - 1 < len(kind_positions)
                else (kind_positions[-1] + 1 if kind_positions else len(expected))
            )
            appended = list(expected)
            end_at = kind_positions[-1] + 1 if kind_positions else len(expected)
            expected.insert(insert_at, (track_type, ()))
            appended.insert(end_at, (track_type, ()))
            if expected == appended:
                # Every track from index on is empty: a placed track and an appended one look
                # the same, so the placement cannot be proved from the tracks.
                landed = None
                note = (
                    f"could not prove the track landed at index {index}: the tracks after it are "
                    "empty, so an appended track looks identical"
                )
            else:
                landed = _track_signature(tl) == expected
                if not landed:
                    raise WriteNotApplied(
                        f"the new {track_type} track was added but not at index {index}: the "
                        "placing form of AddTrack is not supported on this build (the track "
                        "was appended)"
                    )
    out = {"track_type": track_type, "tracks_before": before, "tracks_after": after}
    if index is not None:
        out["index"] = index
        out["placement_checked"] = landed
        if note:
            out["warnings"] = [note]
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_track(
    track_type: str, track_index: int, force: bool = False, timeline: str = ""
) -> str:
    """Delete a track from a timeline.

    A track that holds items is refused unless ``force`` is set.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        force: Delete even when the track holds items.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        before = _require_track(tl, track_type, track_index)
        items = tl.GetItemListInTrack(track_type, track_index) or []
        if items and not force:
            raise InvalidAddress(
                f"{track_type} track {track_index} holds {len(items)} item(s); pass force=True "
                "to delete it anyway"
            )
        ok = tl.DeleteTrack(track_type, track_index)
        after = int(tl.GetTrackCount(track_type) or 0)
        if not ok or after != before - 1:
            raise WriteNotApplied(
                f"DeleteTrack returned {ok!r}; {track_type} tracks went from {before} to {after}"
            )
    return json.dumps(
        {
            "deleted": f"{track_type} {track_index}",
            "items_deleted": len(items),
            "tracks_after": after,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_track_name(track_type: str, track_index: int, timeline: str = "") -> str:
    """Get the name of a track.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("GetTrackName", "GetTrackCount")) as tl:
        _require_track(tl, track_type, track_index)
        name = tl.GetTrackName(track_type, track_index)
    return f"{track_type} track {track_index}: '{name}'"


@mcp.tool
@safe_resolve_call
def cutmaster_set_track_name(
    track_type: str, track_index: int, name: str, timeline: str = ""
) -> str:
    """Rename a track and read the name back.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        name: New track name.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _require_track(tl, track_type, track_index)
        res = readback.verify_by_readback(
            lambda: tl.SetTrackName(track_type, track_index, name),
            lambda: tl.GetTrackName(track_type, track_index),
            name,
        )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetTrackName returned {res['write_result']!r} but the track reads {res['readback']!r}"
        )
    return json.dumps({"track": f"{track_type} {track_index}", "name": name, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_set_track_enabled(
    track_type: str, track_index: int, enabled: bool, timeline: str = ""
) -> str:
    """Enable or disable a track and read the state back.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        enabled: True to enable, False to disable.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _require_track(tl, track_type, track_index)
        res = readback.verify_by_readback(
            lambda: tl.SetTrackEnable(track_type, track_index, enabled),
            lambda: tl.GetIsTrackEnabled(track_type, track_index),
            bool(enabled),
            compare=lambda e, a: bool(a) == e,
        )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetTrackEnable returned {res['write_result']!r} but the track reads "
            f"enabled={res['readback']!r}"
        )
    return json.dumps(
        {"track": f"{track_type} {track_index}", "enabled": bool(enabled), "verified": True}
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_track_lock(
    track_type: str, track_index: int, locked: bool, timeline: str = ""
) -> str:
    """Lock or unlock a track and read the state back.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        locked: True to lock, False to unlock.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _require_track(tl, track_type, track_index)
        res = readback.verify_by_readback(
            lambda: tl.SetTrackLock(track_type, track_index, locked),
            lambda: tl.GetIsTrackLocked(track_type, track_index),
            bool(locked),
            compare=lambda e, a: bool(a) == e,
        )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetTrackLock returned {res['write_result']!r} but the track reads "
            f"locked={res['readback']!r}"
        )
    return json.dumps(
        {"track": f"{track_type} {track_index}", "locked": bool(locked), "verified": True}
    )


# ---------------------------------------------------------------------------
# Track info, start timecode, per-timeline settings, enabled flag (Phase 3)
# ---------------------------------------------------------------------------

_TC = re.compile(r"^\d{2}:\d{2}:\d{2}[:;]\d{2}$")


@mcp.tool
@safe_resolve_call
def cutmaster_get_track_info(track_type: str, track_index: int, timeline: str = "") -> str:
    """Get a track's name, sub type, enabled and locked state, and item count.

    ``item_count`` counts what ``GetItemListInTrack`` returns, which on Resolve 21.1+
    includes transitions.  ``sub_type`` is '' for video tracks and e.g. 'stereo' for audio.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    reads = (
        "GetTrackCount",
        "GetTrackName",
        "GetTrackSubType",
        "GetIsTrackEnabled",
        "GetIsTrackLocked",
        "GetItemListInTrack",
    )
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, reads) as tl:
        _require_track(tl, track_type, track_index)
        info = {
            "track": f"{track_type} {track_index}",
            "name": tl.GetTrackName(track_type, track_index),
            "sub_type": tl.GetTrackSubType(track_type, track_index),
            "enabled": tl.GetIsTrackEnabled(track_type, track_index),
            "locked": tl.GetIsTrackLocked(track_type, track_index),
            "item_count": len(tl.GetItemListInTrack(track_type, track_index) or []),
        }
    return json.dumps(info, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_timeline_start_timecode(timecode: str, timeline: str = "") -> str:
    """Set a timeline's start timecode (``HH:MM:SS:FF``) and read it back.

    Every item's timeline-absolute frame shifts with the start (86400 at 24 fps is
    01:00:00:00), so re-read item positions afterwards.  Clips before the new origin
    drop on an offline import.  The caller's current timeline is restored.

    Args:
        timecode: New start timecode, e.g. '01:00:00:00' ('HH:MM:SS;FF' for drop frame).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if not isinstance(timecode, str) or not _TC.match(timecode.strip()):
        raise InvalidAddress(f"timecode must look like HH:MM:SS:FF, got {timecode!r}")
    want = timecode.strip()
    _, project, _ = _boilerplate()
    with context.restoring_timeline(project), _timeline_scope(project, timeline) as tl:
        before = {"timecode": tl.GetStartTimecode(), "frame": tl.GetStartFrame()}
        res = readback.verify_by_readback(
            lambda: tl.SetStartTimecode(want),
            tl.GetStartTimecode,
            want.replace(";", ":"),
            compare=lambda e, a: str(a).replace(";", ":") == e,
        )
        after = {"timecode": tl.GetStartTimecode(), "frame": tl.GetStartFrame()}
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetStartTimecode returned {res['write_result']!r} but the start reads {after['timecode']!r}"
        )
    return json.dumps(
        {
            "requested": want,
            "before": before,
            "after": after,
            "verified": True,
            "warnings": [
                "item frames are timeline-absolute and shifted with the start; re-read them",
                "clips before the new origin drop on an offline import",
            ],
        },
        indent=2,
    )


def _custom_settings_flag(tl) -> str | None:
    """``useCustomSettings`` as Resolve reports it ('0' or '1'); it is absent from GetSettings()."""
    value = compat.get_setting(tl, "useCustomSettings")
    return None if value in (None, "") else str(value)


def _settings_arg(settings) -> dict:
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except ValueError as exc:
            raise InvalidAddress(f"settings is not valid JSON: {exc}") from exc
    if not isinstance(settings, dict) or not settings:
        raise InvalidAddress("settings must be a non-empty object of {key: value}")
    return dict(settings)


@mcp.tool
@safe_resolve_call
def cutmaster_get_timeline_setting(key: str = "", timeline: str = "") -> str:
    """Get a timeline setting, or all of them with an empty ``key``.

    Settings are the timeline's own (resolution, frame rate, ...) only while
    ``useCustomSettings`` is '1'; at '0' Resolve returns the project's.  Values are
    strings except ``timelineFrameRate`` (a number).

    Args:
        key: Setting name (e.g. 'timelineResolutionWidth'); empty = every setting.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("GetSettings", "GetSetting")) as tl:
        custom = _custom_settings_flag(tl)
        if key:
            value = compat.get_setting(tl, key)
            if value is None:
                raise InvalidAddress(f"{key!r} is not a timeline setting on this build")
            out = {key: value}
        else:
            out = compat.get_settings(tl)
    return json.dumps({"useCustomSettings": custom, "settings": out}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_timeline_setting(settings: dict | str, timeline: str = "") -> str:
    """Set per-timeline settings (resolution, frame rate, ...) and read each back.

    ``cutmaster_set_timeline_format`` writes the project, which only affects new
    timelines.  Every key except ``useCustomSettings`` can change only while
    ``useCustomSettings`` is '1', so set that first (the project's settings are kept
    for the timeline from 21.1.1).  A write that Resolve refuses names the first key.

    Args:
        settings: Object (or JSON string) of {setting: value}.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    values = _settings_arg(settings)
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        flag = _custom_settings_flag(tl)
        others = sorted(k for k in values if k != "useCustomSettings")
        turning_on = str(values.get("useCustomSettings", "")) in ("1", "True", "true")
        if others and flag != "1" and not turning_on:
            raise InvalidAddress(
                f"{others} can be changed only when useCustomSettings is '1' (it is {flag!r}): "
                "set useCustomSettings to '1' first (README)"
            )
        result = compat.set_settings(tl, values)
        if not result:
            raise WriteNotApplied(
                f"Resolve refused the setting write (key {result.failed_key!r} was the one "
                "tried); a read-only key, a bad value or useCustomSettings at '0' returns False"
            )
        entries = {}
        for k, want in values.items():
            got = compat.get_setting(tl, k)
            entries[k] = {
                "requested": want,
                "readback": got,
                "verified": None if got is None else str(got) == str(want),
            }
    bad = [k for k, e in entries.items() if e["verified"] is False]
    if bad:
        raise WriteNotApplied(f"settings {bad} were accepted but read back different: {entries}")
    return json.dumps({"settings": entries, "form": result.form}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_timeline_enabled(timeline: str = "") -> str:
    """Whether a timeline is enabled (Resolve 21.1.2 and later).

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("GetIsEnabled",)) as tl:
        _requires_method(tl, "GetIsEnabled", "21.1.2")
        return json.dumps({"timeline": tl.GetName(), "enabled": tl.GetIsEnabled()})


@mcp.tool
@safe_resolve_call
def cutmaster_set_timeline_enabled(enabled: bool, timeline: str = "") -> str:
    """Enable or disable a timeline and read the flag back (Resolve 21.1.2 and later).

    Blackmagic says only "enables/disables the timeline".  Measured on 21.2.1.7: a
    disabled timeline cannot be made current (``SetCurrentTimeline`` returns False), so
    any tool addressing it with ``timeline=`` fails with ``TIMELINE_SWITCH_FAILED`` until
    it is enabled again; this tool does not switch timelines, so it can always re-enable.
    What a disabled timeline does to render or export is not inferred.

    Args:
        enabled: True to enable, False to disable.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("SetIsEnabled",)) as tl:
        _requires_method(tl, "SetIsEnabled", "21.1.2")
        if not enabled and _current_id(project) == tl.GetUniqueId():
            raise InvalidAddress(
                "this is the current timeline: disabling it leaves Resolve with no current "
                "timeline (measured on 21.2.1.7). Switch to another timeline first "
                "(cutmaster_set_current_timeline)"
            )
        res = readback.verify_by_readback(
            lambda: tl.SetIsEnabled(bool(enabled)),
            tl.GetIsEnabled,
            bool(enabled),
            compare=lambda e, a: bool(a) == e,
        )
        name = tl.GetName()
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetIsEnabled returned {res['write_result']!r} but the timeline reads "
            f"enabled={res['readback']!r}"
        )
    return json.dumps(
        {
            "timeline": name,
            "requested": bool(enabled),
            "readback": res["readback"],
            "verified": True,
        }
    )


# ---------------------------------------------------------------------------
# Timeline export
# ---------------------------------------------------------------------------

_EXPORT_SIMPLE = {
    "DRT": "EXPORT_DRT",
    "FCP7XML": "EXPORT_FCP_7_XML",
    "OTIO": "EXPORT_OTIO",
    "CSV": "EXPORT_TEXT_CSV",
    "TAB": "EXPORT_TEXT_TAB",
    "ALE": "EXPORT_ALE",
    "ALE_CDL": "EXPORT_ALE_CDL",
    "DOLBY_VISION_2_9": "EXPORT_DOLBY_VISION_VER_2_9",
    "DOLBY_VISION_4_0": "EXPORT_DOLBY_VISION_VER_4_0",
    "DOLBY_VISION_5_1": "EXPORT_DOLBY_VISION_VER_5_1",
}
_EXPORT_AAF = {"NEW": "EXPORT_AAF_NEW", "EXISTING": "EXPORT_AAF_EXISTING"}
_EXPORT_EDL = {
    "NONE": "EXPORT_NONE",
    "CDL": "EXPORT_CDL",
    "SDL": "EXPORT_SDL",
    "MISSING_CLIPS": "EXPORT_MISSING_CLIPS",
}
_EXPORT_FCPXML = {
    "1.8": "EXPORT_FCPXML_1_8",
    "1.9": "EXPORT_FCPXML_1_9",
    "1.10": "EXPORT_FCPXML_1_10",
}
_EXPORT_HDR = {"A": "EXPORT_HDR_10_PROFILE_A", "B": "EXPORT_HDR_10_PROFILE_B"}
_EXPORT_ALIASES = {"FCP_7_XML": "FCP7XML", "FCP7": "FCP7XML", "TEXT_CSV": "CSV", "TEXT_TAB": "TAB"}

_EXPORT_WARNINGS = {
    "OTIO": [
        "OTIO source frames are timecode-absolute (it carries timeline and item markers; "
        "measured on 21.2.1.7)"
    ],
    "DRT": ["DRT drops item markers"],
    "EDL": [
        "EDL is video-only; the reel is AX and names are in '* FROM CLIP NAME' comments",
    ],
    "AAF": ["AAF writes one slot per audio channel with identical legs"],
    "FCP7XML": [
        "FCP7 XML flattens a compound clip to one media-less clipitem",
        "FCP7 XML source frames are timecode-absolute (86400 = 01:00:00:00 at 24 fps)",
    ],
}

EXPORT_KINDS = (
    "AAF",
    "DRT",
    "EDL",
    "FCP7XML",
    "FCPXML",
    "OTIO",
    "CSV",
    "TAB",
    "ALE",
    "ALE_CDL",
    "HDR10",
    "DOLBY_VISION_2_9",
    "DOLBY_VISION_4_0",
    "DOLBY_VISION_5_1",
)


def _constant(resolve, name: str):
    """A Resolve constant, tested with ``is None`` (``EXPORT_AAF`` is 0.0)."""
    value = getattr(resolve, name, None)
    if value is None:
        raise ResolveVersionTooOld(
            f"Resolve constant {name} is not exposed on this build "
            "(constants register after a timeline has been fetched)"
        )
    return value


def _norm(text: str) -> str:
    return re.sub(r"[\s\-.]+", "_", str(text).strip().upper())


def _export_spec(resolve, tl, kind: str, subtype: str = "") -> dict:
    """The one place export constants are chosen (L3-R-001).

    Returns ``{type, subtype, kind, subtype_name, warnings}``.  ``tl`` is required
    so the constants have been registered (they load after a timeline is fetched);
    they are read at call time and tested with ``is None``, never by truthiness.
    ``Timeline.Export`` takes all three arguments; the subtype is ``EXPORT_NONE``
    except for AAF (``new`` or ``existing``) and EDL (``none``, ``cdl``, ``sdl`` or
    ``missing_clips``), where Resolve requires it.
    """
    if tl is None:
        raise InvalidAddress("no timeline to export")
    canonical = _norm(kind)
    canonical = _EXPORT_ALIASES.get(canonical, canonical)
    sub = _norm(subtype) if subtype else ""
    subtype_name = ""
    type_name: str
    sub_name = "EXPORT_NONE"
    if canonical == "AAF":
        subtype_name = sub or "NEW"
        if subtype_name not in _EXPORT_AAF:
            raise InvalidAddress(f"AAF subtype must be one of {sorted(_EXPORT_AAF)}")
        type_name, sub_name = "EXPORT_AAF", _EXPORT_AAF[subtype_name]
    elif canonical == "EDL":
        subtype_name = sub or "NONE"
        if subtype_name not in _EXPORT_EDL:
            raise InvalidAddress(f"EDL subtype must be one of {sorted(_EXPORT_EDL)}")
        type_name, sub_name = "EXPORT_EDL", _EXPORT_EDL[subtype_name]
    elif canonical == "FCPXML":
        version = subtype.strip().lower().lstrip("v").replace("_", ".") if subtype else "1.10"
        if version not in _EXPORT_FCPXML:
            raise InvalidAddress(
                f"FCPXML version must be one of {sorted(_EXPORT_FCPXML)} "
                "(1.3 to 1.7 are unsupported since 18.1)"
            )
        subtype_name = version
        type_name = _EXPORT_FCPXML[version]
    elif canonical in ("HDR10", "HDR10_A", "HDR10_B"):
        profile = sub or (canonical[-1] if canonical != "HDR10" else "A")
        profile = profile.replace("PROFILE_", "")
        if profile not in _EXPORT_HDR:
            raise InvalidAddress("HDR10 profile must be A or B")
        canonical, subtype_name = "HDR10", profile
        type_name = _EXPORT_HDR[profile]
    elif canonical in _EXPORT_SIMPLE:
        type_name = _EXPORT_SIMPLE[canonical]
    else:
        raise InvalidAddress(f"Invalid export type {kind!r}. Valid: {', '.join(EXPORT_KINDS)}")
    return {
        "type": _constant(resolve, type_name),
        "subtype": _constant(resolve, sub_name),
        "kind": canonical,
        "subtype_name": subtype_name,
        "warnings": list(_EXPORT_WARNINGS.get(canonical, [])),
    }


def _safe_output_path(path: str) -> tuple[str, str | None]:
    """Redirect temp folders Resolve cannot write to, then confine the path."""
    full = os.path.abspath(os.path.expanduser(path))
    directory, base = os.path.split(full)
    safe_dir, note = resolve_safe_dir_ex(directory)
    if note:
        full = os.path.join(safe_dir, base)
    try:
        full = _paths.confine_output_path(full)
    except _paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    return full, note


def _exported_size(path: str) -> tuple[str | None, int]:
    """``(path_found, bytes)`` for a file, or an ``Info.fcpxml`` inside a bundle."""
    candidates = [path]
    if path.lower().endswith(".fcpxml"):
        candidates.append(path + "d")
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate, os.path.getsize(candidate)
        if os.path.isdir(candidate):
            info = os.path.join(candidate, "Info.fcpxml")
            if os.path.isfile(info):
                return candidate, os.path.getsize(info)
    return None, 0


def _export_timeline_file(resolve, project, tl, path: str, kind: str, subtype: str = "") -> dict:
    """Save, export ``tl`` and check the file exists and is not empty.

    The save is a precaution: measured on 21.2.1.7, ``Timeline.Export`` writes the live
    state (a marker added after the last save is in the OTIO file).
    """
    spec = _export_spec(resolve, tl, kind, subtype)
    final, note = _safe_output_path(path)
    os.makedirs(os.path.dirname(final) or ".", exist_ok=True)
    warnings = list(spec["warnings"])
    if note:
        warnings.append(note)
    pm = resolve.GetProjectManager()
    saved = readback.save_project_if_safe(pm, project) if pm else {"saved": False}
    if saved.get("skipped"):
        warnings.append(f"project not saved before export ({saved['skipped']})")
    if not tl.Export(final, spec["type"], spec["subtype"]):
        raise WriteNotApplied(
            f"Timeline.Export returned False for {spec['kind']} at {final} "
            "(check the folder is writable and the project is saved)"
        )
    found, size = _exported_size(final)
    if (
        (not found or size <= 0)
        and spec["kind"] == "EDL"
        and spec["subtype_name"] == "MISSING_CLIPS"
    ):
        # Measured on 21.2.1.7: Export returns True and writes no file when nothing is offline.
        warnings.append("Resolve wrote no file: the timeline has no missing (offline) clips")
        return {
            "path": final,
            "bytes": 0,
            "type": spec["kind"],
            "subtype": spec["subtype_name"],
            "warnings": warnings,
        }
    if not found or size <= 0:
        raise WriteNotApplied(f"export reported success but no non-empty file exists at {final}")
    return {
        "path": found,
        "bytes": size,
        "type": spec["kind"],
        "subtype": spec["subtype_name"],
        "warnings": warnings,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_export_timeline(
    path: str,
    export_type: str = "FCPXML",
    export_subtype: str = "",
    timeline: str = "",
) -> str:
    """Export a timeline to a file and verify the file.

    The project is saved first as a precaution (Resolve 21.2.1.7 exports the live state, so
    unsaved edits are included).  The result is
    ``{path, bytes, type, subtype, warnings}``; warnings list what the format drops
    (DRT drops item markers, EDL is video-only, ...; OTIO keeps timeline and item markers).

    Args:
        path: Output file path (temp folders Resolve cannot write to are redirected).
        export_type: AAF, DRT, EDL, FCP7XML, FCPXML, OTIO, CSV, TAB, ALE, ALE_CDL, HDR10,
            DOLBY_VISION_2_9, DOLBY_VISION_4_0 or DOLBY_VISION_5_1.
        export_subtype: AAF: 'new' or 'existing'. EDL: 'none', 'cdl', 'sdl' or
            'missing_clips'. FCPXML: '1.8', '1.9' or '1.10' (default). HDR10: 'A' or 'B'.
            Ignored by every other type.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    resolve, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        result = _export_timeline_file(resolve, project, tl, path, export_type, export_subtype)
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Timeline import / append
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_import_timeline(path: str, make_current: bool = False) -> str:
    """Import a timeline from a file (AAF, EDL, XML, FCPXML, DRT, OTIO).

    Same as ``cutmaster_import_timeline_file`` without options; the caller's
    timeline is restored unless ``make_current``.

    Args:
        path: Path to the timeline file.
        make_current: Leave the imported timeline current.
    """
    from .interchange import _import_timeline  # lazy: interchange imports this module

    resolve, project, mp = _boilerplate()
    return json.dumps(
        _import_timeline(resolve, project, mp, path, make_current=make_current), indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_append_clips_to_timeline(clip_names: list[str], timeline: str = "") -> str:
    """Append clips from the media pool to the end of a timeline.

    Every name must resolve to one clip or nothing is appended.  A Subtitle pool
    item is refused (appending one aborts Resolve 21+).  The result is proved from
    the track item counts after saving, not from Resolve's return value.  A clip whose
    frame rate differs from the timeline's is placed ``floor(N * timeline_fps / clip_fps)``
    frames long (measured: 144 frames of 24 fps media on a 23.976 timeline place 143);
    ``mixed_rate_durations`` lists the expected length per such clip.

    Args:
        clip_names: Clip names, ids or file paths to append.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    resolve, project, mp = _boilerplate()
    clips = addressing.resolve_clips(mp, clip_names)
    warnings: list[str] = []
    with context.restoring_timeline(project, timeline or None) as tl:
        if tl is None:
            raise TimelineNotFound("No current timeline.")
        rows = clipinfo.validate_clip_infos(
            tl,
            [{"mediaPoolItem": c} for c in clips],
            kind="append",
            build=_build_of(resolve),
            warnings=warnings,
        )
        result = _append_and_verify(resolve, project, mp, tl, rows, warnings)
        tl_fps = addressing.timeline_frame_rate(tl)
    notes = _floor_notes(clips, tl_fps)
    if notes:
        result["mixed_rate_durations"] = notes
    result["warnings"] = warnings
    return json.dumps(result, indent=2)
