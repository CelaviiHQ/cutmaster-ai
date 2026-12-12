"""Assembly workflow — create timelines and populate them with clips.

Compound tools for common editorial assembly patterns.  Every placement goes
through ``clipinfo.validate_clip_infos`` before Resolve is called and is proved from
the track item counts afterwards (``timeline_mgmt._append_and_verify``).
"""

import contextlib
import json

from .. import addressing, clipinfo, compat, context, readback
from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    InvalidClipInfo,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..tools.timeline_mgmt import (
    MAX_TRACKS,
    _append_and_verify,
    _build_of,
    _count_items,
    _existing_names,
    _set_folder_checked,
)


def _clip_frames(clip) -> int | None:
    """Whole frame count of a pool clip, or None when unknown (or a still)."""
    ptype = compat.get_clip_property(clip, "Type")
    if isinstance(ptype, str) and "still" in ptype.lower():
        return None
    frames = compat.get_clip_property(clip, "Frames")
    try:
        n = int(float(frames))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _without_timelines(clips, notes: list[str]) -> list:
    """A bin's clips minus the pool items that are timelines.

    Resolve stores a new timeline's pool item in the media pool's current folder, and
    ``CreateTimelineFromClips`` needs the clips' bin to be that folder, so bins that
    were assembled from earlier hold their timelines (measured on 21.2.1.7).  Taking
    those as footage would nest every earlier timeline.
    """
    kept, skipped = [], 0
    for c in clips:
        ptype = compat.get_clip_property(c, "Type")
        if isinstance(ptype, str) and ptype.strip().lower() == "timeline":
            skipped += 1
        else:
            kept.append(c)
    if skipped:
        notes.append(f"skipped {skipped} timeline pool item(s) in the bin; they are not footage")
    return kept


def _new_timeline(project, mp, name: str):
    if name in _existing_names(project):
        raise InvalidAddress(f"a timeline named {name!r} already exists; choose another name")
    tl = mp.CreateEmptyTimeline(name)
    if not tl:
        raise WriteNotApplied(
            f"Resolve did not create timeline {name!r}. CreateEmptyTimeline returns None for an "
            "empty name, a name already used, or invalid characters"
        )
    return tl


def _annotate(exc: Exception, note: str) -> None:
    """Add ``note`` to an error's message without changing its type or fields."""
    exc.args = (f"{exc.args[0]} ({note})", *exc.args[1:]) if exc.args else (note,)


@mcp.tool
@safe_resolve_call
def cutmaster_quick_assembly(
    timeline_name: str,
    clip_names: list[str] | None = None,
    bin_path: str = "",
    sort_by: str = "name",
    allow_missing: bool = False,
    make_current: bool = False,
) -> str:
    """Create a timeline and add clips to it in one step.

    This workflow:
    1. Resolves the clips (every name must resolve unless ``allow_missing``)
    2. Creates a new empty timeline (an existing name is refused)
    3. Appends the clips in order, then proves the placement from the tracks

    The caller's current timeline is restored unless ``make_current``.  If the
    append fails the new, empty timeline is left in place and the error says so.

    Args:
        timeline_name: Name for the new timeline.
        clip_names: Clip names, ids or file paths to add. If empty, adds all clips from bin_path.
        bin_path: Bin to pull clips from (used when clip_names is empty).
        sort_by: Sort order — 'name' (alphabetical, stable) or 'none' (pool order).
        allow_missing: Assemble the clips that resolve and report the rest.
        make_current: Leave the new timeline current.
    """
    resolve, project, mp = _boilerplate()
    if sort_by not in ("name", "none"):
        raise InvalidAddress("sort_by must be 'name' or 'none'")
    if timeline_name in _existing_names(project):
        raise InvalidAddress(f"a timeline named {timeline_name!r} already exists")

    not_found: list[str] = []
    folder_notes: list[str] = []
    if clip_names:
        clips = []
        for ref in clip_names:
            try:
                clips.append(addressing.resolve_clip(mp, ref))
            except AddressNotFound:
                not_found.append(ref)
        if not_found and not allow_missing:
            raise AddressNotFound(
                f"{len(not_found)} clip(s) not found: {not_found}; nothing was created "
                "(pass allow_missing=True to assemble the rest)",
                unresolved=not_found,
            )
    else:
        folder = (
            addressing.resolve_bin(mp, bin_path, allow_root=True)
            if bin_path
            else (mp.GetCurrentFolder() or mp.GetRootFolder())
        )
        clips = _without_timelines(list(folder.GetClipList() or []), folder_notes)
    if not clips:
        return json.dumps(
            {"timeline": timeline_name, "created": False, "reason": "no clips to add"}, indent=2
        )
    if sort_by == "name":
        clips.sort(key=lambda c: (c.GetName() or "").lower())

    rows = []
    for c in clips:
        row: dict = {"mediaPoolItem": c}
        frames = _clip_frames(c)
        if frames is not None:
            row["startFrame"] = 0
            row["endFrame"] = frames  # exclusive
        rows.append(row)

    warnings: list[str] = list(folder_notes)
    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with guard:
        tl = _new_timeline(project, mp, timeline_name)
        try:
            readback.set_current_timeline_checked(project, tl)
            rows = clipinfo.validate_clip_infos(
                tl, rows, kind="append", build=_build_of(resolve), warnings=warnings
            )
            placed = _append_and_verify(resolve, project, mp, tl, rows, warnings)
        except Exception as exc:
            _annotate(exc, f"timeline {timeline_name!r} was created and left empty")
            raise
        new_id = tl.GetUniqueId()
    result = {
        "timeline": timeline_name,
        "unique_id": new_id,
        "clips_added": placed["placed"],
        "clips_requested": len(clips),
        "items_on_tracks": placed["items_after"],
        "warnings": warnings,
    }
    if not_found:
        result["not_found"] = not_found
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_assembly_from_bin(
    timeline_name: str,
    bin_path: str,
    video_tracks: int = 1,
    audio_tracks: int = 2,
    rename_tracks: bool = False,
    make_current: bool = False,
) -> str:
    """Create a timeline from all clips in a bin with track configuration.

    This workflow:
    1. Creates a timeline from the bin's clips (the bin is made the media pool's
       current bin for the call and restored)
    2. Adds empty tracks up to the requested counts (at most 32 each; audio tracks
       are stereo)
    3. Names the newly added tracks (all tracks with ``rename_tracks``)

    Timeline pool items in the bin are skipped (Resolve files a new timeline in the
    current bin, so a bin that was assembled from holds them).
    ``CreateTimelineFromClips`` has no track or media-type field, so every clip lands
    where Resolve puts it and the extra tracks are empty.  The caller's current
    timeline is restored unless ``make_current``.

    Args:
        timeline_name: Name for the new timeline.
        bin_path: Bin (path, name or id) containing the clips.
        video_tracks: Number of video tracks wanted (1 to 32).
        audio_tracks: Number of audio tracks wanted (1 to 32).
        rename_tracks: Also rename the tracks Resolve created (V1, A1, ...); by default
            only tracks added here are named.
        make_current: Leave the new timeline current.
    """
    for label, n in (("video_tracks", video_tracks), ("audio_tracks", audio_tracks)):
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_TRACKS:
            raise InvalidClipInfo(
                f"{label} must be a whole number from 1 to {MAX_TRACKS}, got {n!r}",
                code="INVALID_TRACK_INDEX",
            )
    resolve, project, mp = _boilerplate()
    if timeline_name in _existing_names(project):
        raise InvalidAddress(f"a timeline named {timeline_name!r} already exists")
    folder = addressing.resolve_bin(mp, bin_path)
    folder_notes: list[str] = []
    clips = _without_timelines(list(folder.GetClipList() or []), folder_notes)
    if not clips:
        raise AddressNotFound(f"No clips in bin '{bin_path}'.", unresolved=[bin_path])

    warnings: list[str] = list(folder_notes)
    rows = clipinfo.validate_clip_infos(
        None,
        [{"mediaPoolItem": c} for c in clips],
        kind="create",
        build=_build_of(resolve),
        warnings=warnings,
    )
    warnings = [w for w in warnings if "current media-pool folder not checked" not in w]
    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with guard, context.restoring_folder(mp):
        _set_folder_checked(mp, folder)
        tl = compat.create_timeline_from_clips(mp, timeline_name, rows)
        if not tl:
            raise WriteNotApplied(f"Resolve did not create timeline {timeline_name!r} from the bin")
        if timeline_name not in _existing_names(project):
            raise WriteNotApplied(f"timeline {timeline_name!r} is not in the project")
        orig_v = int(tl.GetTrackCount("video") or 1)
        orig_a = int(tl.GetTrackCount("audio") or 1)
        added_v = added_a = 0
        for _ in range(max(0, video_tracks - orig_v)):
            if tl.AddTrack("video"):
                added_v += 1
        for _ in range(max(0, audio_tracks - orig_a)):
            if tl.AddTrack("audio", "stereo"):
                added_a += 1
        final_v = int(tl.GetTrackCount("video") or 0)
        final_a = int(tl.GetTrackCount("audio") or 0)
        for i in range(1, final_v + 1):
            if rename_tracks or i > orig_v:
                tl.SetTrackName("video", i, f"V{i}")
        for i in range(1, final_a + 1):
            if rename_tracks or i > orig_a:
                tl.SetTrackName("audio", i, f"A{i}")
        items = _count_items(tl)
        if items < len(clips):
            raise WriteNotApplied(
                f"timeline {timeline_name!r} holds {items} item(s) for {len(clips)} clip(s)"
            )
        new_id = tl.GetUniqueId()
    return json.dumps(
        {
            "timeline": timeline_name,
            "unique_id": new_id,
            "clips": len(clips),
            "items": items,
            "video_tracks": final_v,
            "audio_tracks": final_a,
            "tracks_added": added_v + added_a,
            "note": "CreateTimelineFromClips has no track field: clips land where Resolve puts "
            "them; the added tracks are empty",
            "warnings": warnings,
        },
        indent=2,
    )


def _track_rows(
    tl, clips, track_type, track_index, record_frame, record_frame_mode, start_frames, end_frames
) -> list[dict]:
    """``AppendClipInfo`` rows for a placement on one track (not yet validated)."""
    tl_fps = addressing.timeline_frame_rate(tl)
    cursor = None
    if record_frame is not None:
        cursor = (
            addressing.to_record_frame(tl, record_frame)
            if record_frame_mode == "relative"
            else int(record_frame)
        )
        if cursor < addressing.timeline_start_frame(tl):
            raise InvalidAddress(
                f"record_frame {record_frame} is before the timeline start frame "
                f"{addressing.timeline_start_frame(tl)}"
            )
    rows = []
    for i, c in enumerate(clips):
        row: dict = {
            "mediaPoolItem": c,
            "trackIndex": track_index,
            "mediaType": 1 if track_type == "video" else 2,
        }
        s = start_frames[i] if start_frames else None
        e = end_frames[i] if end_frames else None
        if s is not None:
            row["startFrame"] = s
        if e is not None:
            row["endFrame"] = e
        if cursor is not None:
            row["recordFrame"] = cursor
            length = (e - (s or 0)) if e is not None else _clip_frames(c)
            if i + 1 < len(clips):
                if length is None:
                    raise InvalidAddress(
                        f"cannot lay clip {i + 1} end to end: its length is unknown; give "
                        "end_frames or place the clips one at a time"
                    )
                fps = compat.get_clip_property(c, "FPS")
                try:
                    if fps and tl_fps:
                        length = addressing.source_frames_to_timeline(float(fps), tl_fps, length)
                except (TypeError, ValueError):
                    pass
                cursor += length
        rows.append(row)
    return rows


@mcp.tool
@safe_resolve_call
def cutmaster_add_clips_to_track(
    clip_names: list[str],
    track_type: str = "video",
    track_index: int = 1,
    record_frame: int | None = None,
    record_frame_mode: str = "relative",
    start_frames: list[int] | None = None,
    end_frames: list[int] | None = None,
    timeline: str = "",
) -> str:
    """Add specific clips to a specific track of a timeline.

    Every clip name must resolve to one clip, the track must exist and be
    unlocked, and a Subtitle pool item is refused (it aborts Resolve 21+).
    ``recordFrame`` is timeline-absolute: ``record_frame_mode='relative'`` (default)
    counts from the timeline start (0 = the first frame, even on a 01:00:00:00
    timeline) and is converted; 'absolute' takes Resolve's own number and refuses a
    value below the timeline start.  With several clips and a ``record_frame`` they
    are laid end to end from it.  Placement is proved from the track item counts.

    Args:
        clip_names: Clip names, ids or file paths to add.
        track_type: Target track type ('video' or 'audio').
        track_index: 1-based target track index.
        record_frame: Where the first clip starts; empty = append at the end.
        record_frame_mode: 'relative' or 'absolute'.
        start_frames: Optional source in-frames, one per clip.
        end_frames: Optional source out-frames (exclusive), one per clip.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    resolve, project, mp = _boilerplate()
    if track_type not in ("video", "audio"):
        raise InvalidAddress(
            f"track_type must be 'video' or 'audio', got {track_type!r} (a subtitle-type clipInfo "
            "aborts Resolve 21+)"
        )
    if record_frame_mode not in ("relative", "absolute"):
        raise InvalidAddress("record_frame_mode must be 'relative' or 'absolute'")
    n = len(clip_names)
    for label, seq in (("start_frames", start_frames), ("end_frames", end_frames)):
        if seq is not None and len(seq) != n:
            raise InvalidAddress(f"{label} needs one entry per clip ({n}), got {len(seq)}")
    if isinstance(track_index, str) and track_index.strip().isdigit():
        track_index = int(track_index)
    clips = addressing.resolve_clips(mp, clip_names)

    warnings: list[str] = []
    with context.restoring_timeline(project, timeline or None) as tl:
        if tl is None:
            raise AddressNotFound("No current timeline.", unresolved=[])
        rows = _track_rows(
            tl,
            clips,
            track_type,
            track_index,
            record_frame,
            record_frame_mode,
            start_frames,
            end_frames,
        )
        rows = clipinfo.validate_clip_infos(
            tl, rows, kind="append", build=_build_of(resolve), warnings=warnings
        )
        placed = _append_and_verify(resolve, project, mp, tl, rows, warnings)
    return json.dumps(
        {
            "added": placed["placed"],
            "requested": placed["requested"],
            "track": f"{track_type} {track_index}",
            "items_before": placed["items_before"],
            "items_after": placed["items_after"],
            "warnings": warnings,
        },
        indent=2,
    )
