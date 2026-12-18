"""Assembly workflow — create timelines and populate them with clips.

Compound tools for common editorial assembly patterns.  Every placement goes
through ``clipinfo.validate_clip_infos`` before Resolve is called and is proved from
the track item counts afterwards (``timeline_mgmt._append_and_verify``).

Phase 4 adds the plan-driven half (L3-W-001, W-002): ``build_timeline_from_plan`` builds
a new timeline from a plan and reads it back; ``snapshot_timeline_data`` and
``compare_snapshot_to_plan`` are the read-only pieces it is made of (the conform lint
runs over the same snapshot).  All three are plain functions returning dicts; the
``cutmaster_*`` tools are thin adapters, so the panel can call the functions directly.
"""

import contextlib
import json
import os

from .. import addressing, clipinfo, compat, context, readback
from ..config import mcp
from ..cutmaster.resolve_ops.subclips import append_subclips_with_ranges
from ..errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    InvalidClipInfo,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..tools.media_pool import checked_import, refresh_clips
from ..tools.timeline_edit import _timeline_scope, _whole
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
        total = _clip_frames(c)
        if s is not None and s < 0:
            raise InvalidAddress(f"clip {i + 1}: start_frames {s} is before the clip's first frame")
        if s is not None and e is not None and e <= s:
            raise InvalidAddress(f"clip {i + 1}: end_frames {e} must be after start_frames {s}")
        if total is not None:
            # Resolve accepts a range past the end and places the item that long (measured on
            # 21.2.1.7: end_frames=1920000 placed a 1.92M-frame item), so refuse it here.
            if e is not None and e > total:
                raise InvalidAddress(
                    f"clip {i + 1}: end_frames {e} is past the clip's last frame ({total} frames, "
                    f"end is exclusive); give at most {total}"
                )
            if s is not None and s >= total:
                raise InvalidAddress(
                    f"clip {i + 1}: start_frames {s} is past the clip's last frame ({total} frames)"
                )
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


# ---------------------------------------------------------------------------
# Phase 4 · plan-driven build (L3-W-001) and the read-back (L3-W-002)
# ---------------------------------------------------------------------------
#
# Frame spaces in a plan: ``in`` and ``out`` are source frames (``out`` exclusive, in the
# source's own rate); ``rec`` is a frame counted from the timeline start (the tool adds the
# timeline's start frame: Resolve's ``recordFrame`` is timeline-absolute).  A placed clip is
# ``floor(N * timeline_fps / source_fps)`` frames long when the rates differ (measured on
# 21.2.1.7), so the expected end of a mixed-rate entry is computed, not ``rec + out - in``.

PLAN_KEYS = ("file", "id", "track", "in", "out", "rec", "media", "track_name")
_FPS_EPSILON = 0.01
_ENTRY_KINDS = ("video", "audio")
_MEDIA = {"video": ("video", "both"), "audio": ("audio",)}


def _get(obj, method: str, *args):
    """``obj.method(*args)``, or None when the build (or a fake) has no such method."""
    if not api_has(obj, method):
        return None
    try:
        return getattr(obj, method)(*args)
    except Exception:  # an unreadable field is reported as missing, never fatal to a read
        return None


def _project_fps(project) -> float | None:
    """The project's default timeline rate (what a new timeline starts with)."""
    try:
        return float(compat.get_setting(project, "timelineFrameRate"))
    except (TypeError, ValueError):
        return None


def _norm_path(path) -> str:
    return os.path.normpath(str(path)) if path else ""


def _placed_length(n: int, clip_fps, timeline_fps, kind: str) -> int:
    """Frames a range of ``n`` source frames occupies on the timeline (floored on mixed rates)."""
    if (
        kind == "video"
        and clip_fps
        and timeline_fps
        and abs(clip_fps - timeline_fps) > _FPS_EPSILON
    ):
        return addressing.source_frames_to_timeline(clip_fps, timeline_fps, n)
    return n


def parse_plan(plan, make_current=None, save=None) -> dict:
    """Validate a plan before anything is sent to Resolve; returns the normalised plan.

    ``plan`` is a dict or a JSON string: ``{timeline, bin?, start_timecode?, video: [...],
    audio: [...], make_current?, save?}``.  An entry is ``{file | id, track, in, out, rec,
    media?, track_name?}``.  Refuses unknown keys, a missing or doubled clip reference,
    inverted ranges, an unsupported track and two entries that overlap on one track (the later
    one is dropped by Resolve, and overlapping audio is pushed later), naming the pair.
    """
    if isinstance(plan, str):
        try:
            plan = json.loads(plan)
        except ValueError as exc:
            raise InvalidAddress(f"the plan is not valid JSON: {exc}", code="INVALID_PLAN") from exc
    if not isinstance(plan, dict):
        raise InvalidAddress("the plan must be an object", code="INVALID_PLAN")
    unknown = sorted(
        set(plan)
        - {
            "timeline",
            "bin",
            "start_timecode",
            "video",
            "audio",
            "make_current",
            "save",
            "name_tracks",
            "total",  # ad.py resolve-plan writes the cut's length in frames; informational
        }
    )
    if unknown:
        raise InvalidAddress(f"unknown plan key(s) {unknown}", code="INVALID_PLAN")
    name = plan.get("timeline")
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress("the plan needs a non-empty 'timeline' name", code="INVALID_PLAN")
    bin_name = plan.get("bin") or name
    if not isinstance(bin_name, str) or "/" in bin_name:
        raise InvalidAddress("'bin' must be a bin name without '/'", code="INVALID_PLAN")
    tc = plan.get("start_timecode") or ""
    if tc:
        addressing.timecode_to_frames(tc, 24)  # shape check only (raises InvalidAddress)

    entries: list[dict] = []
    for kind in _ENTRY_KINDS:
        rows = plan.get(kind) or []
        if not isinstance(rows, list):
            raise InvalidAddress(f"'{kind}' must be a list of entries", code="INVALID_PLAN")
        for i, row in enumerate(rows):
            label = f"{kind}[{i}]"
            if not isinstance(row, dict):
                raise InvalidClipInfo(f"{label}: an entry must be an object", code="INVALID_ROW")
            bad = sorted(set(row) - set(PLAN_KEYS))
            if bad:
                raise InvalidClipInfo(
                    f"{label}: unknown key(s) {bad}; valid: {list(PLAN_KEYS)}", code="UNKNOWN_KEY"
                )
            if bool(row.get("file")) == bool(row.get("id")):
                raise InvalidClipInfo(
                    f"{label}: give exactly one of 'file' (a path) or 'id' (a pool clip id)",
                    code="MISSING_MEDIA_POOL_ITEM",
                )
            try:
                track = _whole(row.get("track", 1), f"{label}.track", minimum=1)
                src_in = _whole(row.get("in"), f"{label}.in")
                src_out = _whole(row.get("out"), f"{label}.out")
                rec = _whole(row.get("rec"), f"{label}.rec")
            except InvalidAddress as exc:
                raise InvalidClipInfo(str(exc), code="INVALID_FRAME") from exc
            if track > MAX_TRACKS:
                raise InvalidClipInfo(
                    f"{label}: track {track} exceeds the {MAX_TRACKS}-track limit",
                    code="TRACK_INDEX_OUT_OF_RANGE",
                )
            if src_out <= src_in:
                raise InvalidClipInfo(
                    f"{label}: out ({src_out}) must be greater than in ({src_in}); out is exclusive",
                    code="INVALID_RANGE",
                )
            media = row.get("media") or kind
            if media not in _MEDIA[kind]:
                raise InvalidClipInfo(
                    f"{label}: media must be one of {list(_MEDIA[kind])} here, got {media!r}",
                    code="INVALID_MEDIA_TYPE",
                )
            entries.append(
                {
                    "idx": len(entries),
                    "label": label,
                    "kind": kind,
                    "media": media,
                    "file": row.get("file") or "",
                    "id": row.get("id") or "",
                    "track": track,
                    "in": src_in,
                    "out": src_out,
                    "rec": rec,
                    "track_name": row.get("track_name") or "",
                }
            )
    if not entries:
        raise InvalidAddress("the plan places nothing: 'video' and 'audio' are both empty")
    _refuse_overlaps(entries, lambda e: e["out"] - e["in"])
    return {
        "timeline": name,
        "bin": bin_name,
        "start_timecode": tc,
        "entries": entries,
        "make_current": bool(
            plan.get("make_current", False) if make_current is None else make_current
        ),
        "save": bool(plan.get("save", True) if save is None else save),
        "name_tracks": bool(plan.get("name_tracks", True)),
    }


def _entry_tracks(entry: dict) -> list[str]:
    """The track types an entry occupies (a linked A/V entry takes both)."""
    return ["video", "audio"] if entry["media"] == "both" else [entry["kind"]]


def _refuse_overlaps(entries: list[dict], length) -> None:
    """Two entries on one track whose record ranges overlap: refuse, naming the pair."""
    spans: dict[tuple[str, int], list[tuple[int, int, str]]] = {}
    for e in entries:
        lo, hi = e["rec"], e["rec"] + length(e)
        for kind in _entry_tracks(e):
            for plo, phi, other in spans.setdefault((kind, e["track"]), []):
                if lo < phi and plo < hi:
                    raise InvalidClipInfo(
                        f"{other} and {e['label']} overlap on {kind} track {e['track']} "
                        f"([{plo}, {phi}) and [{lo}, {hi})); Resolve keeps the earlier clip and "
                        "drops the later one (overlapping audio is pushed later); give each "
                        "clip its own track or its own span",
                        code="OVERLAP",
                    )
            spans[(kind, e["track"])].append((lo, hi, e["label"]))


# --- the media pool as the plan sees it ------------------------------------


def _pool_index(mp) -> tuple[dict[str, list], dict[str, object]]:
    """``(by_path, by_id)`` over the whole pool; ``by_path`` maps a normalised File Path to clips."""
    by_path: dict[str, list] = {}
    by_id: dict[str, object] = {}
    for bin_path, clip in addressing.walk_clips(mp.GetRootFolder()):
        uid = clip.GetUniqueId()
        by_id[uid] = clip
        path = compat.get_clip_property(clip, "File Path")
        if isinstance(path, str) and path:
            by_path.setdefault(_norm_path(path), []).append((bin_path, clip))
    return by_path, by_id


def _pick_by_path(by_path, path: str, prefer_bin: str | None = None):
    hits = by_path.get(_norm_path(path)) or []
    if not hits:
        return None
    if len(hits) > 1 and prefer_bin:
        inside = [c for b, c in hits if b == prefer_bin or b.endswith("/" + prefer_bin)]
        if len(inside) == 1:
            return inside[0]
    if len(hits) > 1:
        raise AmbiguousAddress(
            f"file {path!r} is in the media pool {len(hits)} times: "
            + "; ".join(f"{c.GetUniqueId()} in {b}" for b, c in hits)
            + "; refer to it by 'id'",
            candidates=[c.GetUniqueId() for _, c in hits],
        )
    return hits[0][1]


def _bin_holds_media(folder) -> bool:
    """True when a bin has footage or sub-bins (timeline pool items do not count)."""
    if folder.GetSubFolderList():
        return True
    for clip in folder.GetClipList() or []:
        ptype = compat.get_clip_property(clip, "Type")
        if not (isinstance(ptype, str) and ptype.strip().lower() == "timeline"):
            return True
    return False


def _clip_facts(clip) -> dict:
    props = compat.get_clip_property(clip) or {}
    try:
        fps = float(props.get("FPS"))
    except (TypeError, ValueError):
        fps = None
    return {
        "clip": clip,
        "id": clip.GetUniqueId(),
        "name": clip.GetName(),
        "path": props.get("File Path") or "",
        "fps": fps if fps and fps > 0 else None,
    }


def _expectations(entries: list[dict], facts: list[dict | None], timeline_fps) -> list[dict]:
    """What the timeline should hold for each plan entry (relative frames, floored lengths)."""
    out = []
    for e, f in zip(entries, facts, strict=True):
        clip_fps = f["fps"] if f else None
        length = _placed_length(e["out"] - e["in"], clip_fps, timeline_fps, e["kind"])
        mixed = bool(
            e["kind"] == "video"
            and clip_fps
            and timeline_fps
            and abs(clip_fps - timeline_fps) > _FPS_EPSILON
        )
        base = {
            "plan": e["label"],
            "file": f["path"] if f else e["file"],
            "start": e["rec"],
            "end": e["rec"] + length,
            # GetLeftOffset is in timeline frames on a rate-converted placement, floored like the
            # length (measured 21.2.1.7: 24 fps file in 10 -> 9, 29.97 fps file in 5 -> 4).
            "left_offset": (
                addressing.source_frames_to_timeline(clip_fps, timeline_fps, e["in"])
                if mixed
                else e["in"]
            ),
            "mixed_rate": mixed,
        }
        out.append({**base, "kind": e["kind"], "track": e["track"]})
        if e["media"] == "both":  # the linked audio: Resolve chooses the track
            out.append({**base, "kind": "audio", "track": None, "left_offset": None})
    return out


# --- snapshot and compare (W-002) ------------------------------------------

_ITEM_FIELDS = (
    "left_offset",
    "source_start_timecode",
    "clip_fps",
    "media_path",
    "media_state",
    "reel_name",
    "opacity",
)


def _source_timecode(props: dict, left_offset, clip_fps) -> str | None:
    """Timecode of the item's first source frame: the file's start timecode plus the offset."""
    start_tc = props.get("Start TC")
    if not start_tc or left_offset is None or not clip_fps:
        return None
    try:
        base = addressing.timecode_to_frames(start_tc, clip_fps)
        return addressing.frames_to_timecode(
            base + int(left_offset), clip_fps, drop=";" in str(start_tc)
        )
    except (InvalidAddress, ValueError, TypeError):
        return None


def _effect_names(item, kind: str) -> list[str] | None:
    """Names of the effects on an item, or None when this build cannot list them."""
    if not api_has(item, "GetEffects"):
        return None
    cats = ("audio",) if kind == "audio" else ("fusion", "ofx")
    names: list[str] = []
    for cat in cats:
        try:
            for fx in item.GetEffects(cat) or []:
                info = fx.GetInfo() or {}
                names.append(str(info.get("name") or info.get("id") or ""))
        except Exception:
            return None
    return [n for n in names if n]


def snapshot_timeline_data(tl, *, include_effects: bool = True) -> dict:
    """One pass over every track of ``tl``: the dict the plan compare and the conform lint read.

    ``{timeline_name, timeline_id, timeline_fps, start_frame, end_frame, tracks, items,
    not_captured}``.  An item row carries ``track_type``, ``track_index``, ``item_id``, ``name``,
    ``kind`` (``clip``, ``generator``, ``transition`` or ``subtitle``: a transition is never
    read as a clip), ``enabled``, ``start`` / ``end`` (timeline-absolute, end exclusive),
    ``start_relative`` / ``end_relative``, ``left_offset`` (= ``source_start_frame``),
    ``source_start_timecode``, ``clip_fps``, ``media_path``, ``media_state``, ``reel_name``,
    ``opacity`` and, with ``include_effects``, ``effects``.  A field this build or item could
    not give is None, and ``not_captured`` names the fields that were None for every item that
    should have had them, so a lint never reports "clean" for a rule it could not run.
    Handle-bound reads only: it never switches the current timeline.
    """
    from .conform import _item_state  # lazy: conform imports this module

    start_frame = addressing.timeline_start_frame(tl)
    tl_fps = addressing.timeline_frame_rate(tl)
    tracks: list[dict] = []
    items: list[dict] = []
    for kind in ("video", "audio", "subtitle"):
        for idx in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            listed = tl.GetItemListInTrack(kind, idx) or []
            kinds = addressing.classify_items(listed, kind)
            tracks.append(
                {
                    "track_type": kind,
                    "index": idx,
                    "name": _get(tl, "GetTrackName", kind, idx),
                    "enabled": _get(tl, "GetIsTrackEnabled", kind, idx),
                    "locked": _get(tl, "GetIsTrackLocked", kind, idx),
                    "item_count": len(listed),
                }
            )
            for item, item_kind in zip(listed, kinds, strict=True):
                items.append(
                    _snapshot_item(item, item_kind, kind, idx, start_frame, include_effects)
                )
    for row in items:
        if row["kind"] == "clip":
            row["media_state"] = _item_state(row.pop("_item"))[0]
        else:
            row.pop("_item", None)
    expect = [r for r in items if r["kind"] == "clip"]
    not_captured = [
        f for f in _ITEM_FIELDS if expect and all(r.get(f) in (None, "") for r in expect)
    ]
    if include_effects and expect and all(r.get("effects") is None for r in expect):
        not_captured.append("effects")
    return {
        "timeline_name": _get(tl, "GetName"),
        "timeline_id": _get(tl, "GetUniqueId"),
        "timeline_fps": tl_fps,
        "start_frame": start_frame,
        "end_frame": _get(tl, "GetEndFrame"),
        "tracks": tracks,
        "items": items,
        "not_captured": not_captured,
    }


def _snapshot_item(item, kind: str, track_type: str, index: int, start_frame: int, effects: bool):
    start, end = _get(item, "GetStart"), _get(item, "GetEnd")
    row = {
        "track_type": track_type,
        "track_index": index,
        "item_id": _get(item, "GetUniqueId") or "",
        "name": _get(item, "GetName") or "",
        "kind": kind,
        "enabled": _get(item, "GetClipEnabled"),
        "start": start,
        "end": end,
        "start_relative": None if start is None else start - start_frame,
        "end_relative": None if end is None else end - start_frame,
        "left_offset": None,
        "source_start_timecode": None,
        "clip_fps": None,
        "media_path": None,
        "media_state": None,
        "reel_name": None,
        "opacity": None,
        "_item": item,
    }
    if kind == "clip":
        pool = _get(item, "GetMediaPoolItem")
        props = compat.get_clip_property(pool) if pool else {}
        props = props or {}
        left = _get(item, "GetLeftOffset")
        try:
            fps = float(props.get("FPS"))
        except (TypeError, ValueError):
            fps = None
        row.update(
            left_offset=left,
            clip_fps=fps if fps and fps > 0 else None,
            media_path=props.get("File Path") or None,
            reel_name=props.get("Reel Name") or None,
            source_start_timecode=_source_timecode(props, left, fps),
        )
        opacity = compat.get_properties(item).get("Opacity") if track_type == "video" else None
        row["opacity"] = opacity
        if effects:
            row["effects"] = _effect_names(item, track_type)
    return row


def _same(a, b) -> bool:
    return _norm_path(a) == _norm_path(b)


def compare_snapshot_to_plan(snapshot: dict, expectations: list[dict]) -> dict:
    """Match every expectation to a timeline item; report what differs.

    An expectation is ``{plan, kind, track (or None for any), file, start, end, left_offset}``
    (frames relative to the timeline start).  The comparison key is
    ``(kind, track, start, end, left offset, file path)``, the one the ad-production builder
    printed.  Returns ``{matched, mismatches, unplanned, transitions, gaps, overlaps}``: a
    mismatch is ``{plan, problem, want, got}``; ``unplanned`` lists clips and generators no
    entry claimed; transitions are counted apart and never read as clips; ``gaps`` and
    ``overlaps`` are per track, between neighbouring items.
    """
    clips = [r for r in snapshot["items"] if r["kind"] in ("clip", "generator")]
    transitions = sum(1 for r in snapshot["items"] if r["kind"] == "transition")
    used: set[int] = set()
    mismatches: list[dict] = []
    matched = 0
    for ex in expectations:
        want = {
            "kind": ex["kind"],
            "track": ex["track"],
            "start": ex["start"],
            "end": ex["end"],
            "left_offset": ex["left_offset"],
            "file": ex["file"],
        }
        cands = [
            (i, r)
            for i, r in enumerate(clips)
            if i not in used
            and r["track_type"] == ex["kind"]
            and (ex["track"] is None or r["track_index"] == ex["track"])
            and _same(r["media_path"], ex["file"])
        ]
        if not cands:
            mismatches.append(
                {"plan": ex["plan"], "problem": "not on the timeline", "want": want, "got": None}
            )
            continue
        i, row = min(
            cands,
            key=lambda c: (
                abs((c[1]["start_relative"] or 0) - ex["start"]),
                abs((c[1]["end_relative"] or 0) - ex["end"]),
            ),
        )
        used.add(i)
        got = {
            "kind": row["track_type"],
            "track": row["track_index"],
            "start": row["start_relative"],
            "end": row["end_relative"],
            "left_offset": row["left_offset"],
            "file": row["media_path"],
        }
        problems = [k for k in ("start", "end") if got[k] != want[k]]
        if ex["left_offset"] is not None and got["left_offset"] != ex["left_offset"]:
            problems.append("left_offset")
        if problems:
            mismatches.append(
                {
                    "plan": ex["plan"],
                    "problem": "differs: " + ", ".join(problems),
                    "want": want,
                    "got": got,
                }
            )
        else:
            matched += 1
    unplanned = [
        {
            "track": f"{r['track_type']} {r['track_index']}",
            "item_id": r["item_id"],
            "name": r["name"],
            "start": r["start_relative"],
            "end": r["end_relative"],
            "kind": r["kind"],
        }
        for i, r in enumerate(clips)
        if i not in used
    ]
    gaps, overlaps = track_gaps_and_overlaps(snapshot)
    return {
        "matched": matched,
        "mismatches": mismatches,
        "unplanned": unplanned,
        "transitions": transitions,
        "gaps": gaps,
        "overlaps": overlaps,
    }


def track_gaps_and_overlaps(snapshot: dict) -> tuple[list[dict], list[dict]]:
    """Per-track gaps and overlaps between neighbouring non-transition items (relative frames)."""
    gaps: list[dict] = []
    overlaps: list[dict] = []
    by_track: dict[tuple[str, int], list[dict]] = {}
    for r in snapshot["items"]:
        if (
            r.get("kind") == "transition"
            or r.get("start_relative") is None
            or r.get("end_relative") is None
        ):
            continue
        by_track.setdefault((r["track_type"], r["track_index"]), []).append(r)
    for (kind, idx), rows in sorted(by_track.items()):
        rows.sort(key=lambda r: r["start_relative"])
        for a, b in zip(rows, rows[1:], strict=False):
            if b["start_relative"] > a["end_relative"]:
                gaps.append(
                    {
                        "track": f"{kind} {idx}",
                        "start": a["end_relative"],
                        "end": b["start_relative"],
                        "frames": b["start_relative"] - a["end_relative"],
                    }
                )
            elif b["start_relative"] < a["end_relative"]:
                overlaps.append(
                    {
                        "track": f"{kind} {idx}",
                        "first": a.get("item_id"),
                        "second": b.get("item_id"),
                        "start": b["start_relative"],
                        "end": min(a["end_relative"], b["end_relative"]),
                        "frames": min(a["end_relative"], b["end_relative"]) - b["start_relative"],
                    }
                )
    return gaps, overlaps


# --- the build (W-001) -----------------------------------------------------


def _ensure_tracks(tl, kind: str, wanted: int) -> int:
    """Add tracks until ``tl`` has ``wanted`` of ``kind`` (AppendToTimeline needs them to exist)."""
    sub = "stereo" if kind == "audio" else None
    while int(tl.GetTrackCount(kind) or 0) < wanted:
        before = int(tl.GetTrackCount(kind) or 0)
        ok = tl.AddTrack(kind, sub) if sub else tl.AddTrack(kind)
        after = int(tl.GetTrackCount(kind) or 0)
        if not ok or after <= before:
            raise WriteNotApplied(f"AddTrack({kind!r}) did not add a track (count {before})")
    return int(tl.GetTrackCount(kind) or 0)


def _resolve_entries(entries, mp, folder, refreshed: dict[str, str], warnings: list[str]):
    """Pool clips for every entry: by id, else by path (importing what is missing into ``folder``)."""
    by_path, by_id = _pool_index(mp)
    prefer = None
    found: list = []
    need: list[str] = []
    for e in entries:
        if e["id"]:
            clip = by_id.get(e["id"])
            if clip is None:
                raise AddressNotFound(
                    f"{e['label']}: no media pool clip with id {e['id']!r}", unresolved=[e["id"]]
                )
            found.append(clip)
            continue
        path = refreshed.get(_norm_path(e["file"]), e["file"])
        clip = _pick_by_path(by_path, path, prefer)
        found.append(clip)
        if clip is None and path not in need:
            need.append(path)
    imported: list[str] = []
    if need:
        report = checked_import(mp, need, folder)
        if report.get("missing"):
            raise AddressNotFound(
                f"{len(report['missing'])} file(s) in the plan do not exist: {report['missing']}",
                unresolved=report["missing"],
            )
        by_path, by_id = _pool_index(mp)
        failed = [p for p in need if _pick_by_path(by_path, p) is None]
        if failed:
            raise WriteNotApplied(f"could not import: {failed}")
        imported = need
        if report.get("misplaced"):
            warnings.append(
                f"{len(report['misplaced'])} imported item(s) did not land in bin "
                f"{folder.GetName()!r}"
            )
        for i, e in enumerate(entries):
            if found[i] is None:
                found[i] = _pick_by_path(by_path, refreshed.get(_norm_path(e["file"]), e["file"]))
    return found, imported


def build_timeline_from_plan(plan, *, make_current=None, save=None, refresh=None) -> dict:
    """Build a NEW timeline from ``plan`` and read it back (L3-W-001, AP-2).

    Order: validate the plan (nothing is sent on a bad plan) → refuse an existing timeline
    name or a bin of that name that already holds media → create the bin → refresh clips
    listed in ``refresh`` → find every clip in the pool by id or File Path and import the
    missing files into the bin → create the timeline and make it current (proved by reading
    the current timeline back; if that fails nothing is appended) → add the tracks → one
    ``AppendToTimeline`` → name the audio tracks → save → read every track back and compare
    each planned entry with ``(kind, track, start, end, left offset, file)``.

    Returns ``{timeline, unique_id, placed, asked, matched, mismatches, unreadable_ids,
    unplanned, warnings, manifest, ...}``; ``manifest`` is ``{timeline, bin, bin_created,
    previous, imported}``, enough to undo the build.  A non-empty ``mismatches`` raises
    ``WriteNotApplied`` (code ``PLAN_MISMATCH``) with the same JSON in the message and on
    ``.result``.  Every failure after the first write names what was left behind.
    """
    spec = parse_plan(plan, make_current, save)
    resolve, project, mp = _boilerplate()
    name, bin_name, entries = spec["timeline"], spec["bin"], spec["entries"]
    if name in _existing_names(project):
        raise InvalidAddress(
            f"a timeline named {name!r} already exists; each draft gets a new timeline "
            "(a handed-over timeline is never edited)"
        )
    root = mp.GetRootFolder()
    folder = next((f for f in root.GetSubFolderList() or [] if f.GetName() == bin_name), None)
    if folder is not None and _bin_holds_media(folder):
        raise InvalidAddress(
            f"bin {bin_name!r} already holds media; name another 'bin' or timeline "
            "(the bin is named after the timeline by default)"
        )
    previous = project.GetCurrentTimeline()
    manifest = {
        "timeline": name,
        "bin": bin_name,
        "bin_created": False,
        "previous": previous.GetName() if previous else None,
        "imported": [],
    }
    warnings: list[str] = []
    guard = (
        contextlib.nullcontext() if spec["make_current"] else context.restoring_timeline(project)
    )
    try:
        with guard, context.restoring_folder(mp):
            if folder is None:
                folder = mp.AddSubFolder(root, bin_name)
                if not folder or not any(
                    f.GetName() == bin_name for f in root.GetSubFolderList() or []
                ):
                    raise WriteNotApplied(f"Resolve did not create bin {bin_name!r}")
                manifest["bin_created"] = True
            _set_folder_checked(mp, folder)

            refreshed: dict[str, str] = {}
            if refresh:
                for row in refresh_clips(mp, list(refresh)):
                    refreshed[_norm_path(row["copy"]["source"])] = row["copy"]["path"]
                    warnings.append(
                        f"refreshed {row['copy']['source']!r}: playing the copy {row['copy']['path']!r}"
                    )
            clips, imported = _resolve_entries(entries, mp, folder, refreshed, warnings)
            manifest["imported"] = imported
            facts = [_clip_facts(c) for c in clips]

            project_fps = _project_fps(project)
            _refuse_overlaps(
                entries,
                lambda e: _placed_length(
                    e["out"] - e["in"], facts[e["idx"]]["fps"], project_fps, e["kind"]
                ),
            )

            tc = spec["start_timecode"]
            tl = mp.CreateEmptyTimeline(name, tc) if tc else mp.CreateEmptyTimeline(name)
            if not tl:
                raise WriteNotApplied(
                    f"Resolve did not create timeline {name!r}. CreateEmptyTimeline returns None "
                    "for an empty name, a name already used, or invalid characters"
                )
            manifest["unique_id"] = tl.GetUniqueId()
            readback.set_current_timeline_checked(project, tl)
            tl_fps = addressing.timeline_frame_rate(tl)
            for e, f in zip(entries, facts, strict=True):
                if (
                    e["kind"] == "video"
                    and f["fps"]
                    and tl_fps
                    and abs(f["fps"] - tl_fps) > _FPS_EPSILON
                ):
                    warnings.append(
                        f"{e['label']}: {f['name']} is {f['fps']:g} fps on a {tl_fps:g} fps "
                        f"timeline; {e['out'] - e['in']} source frames place "
                        f"{_placed_length(e['out'] - e['in'], f['fps'], tl_fps, 'video')} "
                        "frames (floored)"
                    )

            for kind in _ENTRY_KINDS:
                wanted = max([e["track"] for e in entries if kind in _entry_tracks(e)], default=0)
                if wanted:
                    _ensure_tracks(tl, kind, wanted)

            segments = []
            for e, f in zip(entries, facts, strict=True):
                segments.append(
                    {
                        "source_item_id": f["id"],
                        "start_frame": e["in"],
                        "end_frame": e["out"],
                        "track_index": e["track"],
                        "media_type": e["media"],
                        "record_frame": addressing.to_record_frame(tl, e["rec"]),
                    }
                )
            # AppendToTimeline writes to the current timeline: the helper re-reads it once more
            # immediately before the call, and the handle passed here is the one we made current.
            appended = append_subclips_with_ranges(
                project, mp, segments, timeline=tl, build=_build_of(resolve)
            )
            if appended["errors"]:
                raise WriteNotApplied(
                    f"{len(appended['errors'])} entries were skipped: {appended['errors']}"
                )
            warnings.extend(appended["warnings"])
            items = appended["items"]
            unreadable = [i for i, it in enumerate(items) if not _get(it, "GetUniqueId")]

            if spec["name_tracks"]:
                _name_audio_tracks(tl, entries, facts, warnings)
            if spec["save"]:
                pm = resolve.GetProjectManager()
                saved = readback.save_project_if_safe(pm, project) if pm else {"saved": False}
                if not saved.get("saved"):
                    warnings.append(
                        f"project not saved: {saved.get('skipped') or 'SaveProject failed'}"
                    )
            snap = snapshot_timeline_data(tl, include_effects=False)
            compared = compare_snapshot_to_plan(snap, _expectations(entries, facts, tl_fps))
            unique_id = tl.GetUniqueId()
            if appended["short"]:
                warnings.append(appended.get("note", "Resolve returned fewer items than requested"))
    except Exception as exc:
        if manifest["bin_created"] or manifest["imported"] or "unique_id" in manifest:
            _annotate(exc, f"left behind: {json.dumps(manifest)}")
        raise

    result = {
        "timeline": name,
        "unique_id": unique_id,
        "placed": appended["appended"],
        "asked": len(segments),
        "matched": compared["matched"],
        "mismatches": compared["mismatches"],
        "unreadable_ids": unreadable,
        "unplanned": compared["unplanned"],
        "transitions": compared["transitions"],
        "gaps": compared["gaps"],
        "warnings": warnings,
        "manifest": manifest,
        "is_current": spec["make_current"],
    }
    if compared["mismatches"]:
        err = WriteNotApplied(
            f"timeline {name!r} was built but {len(compared['mismatches'])} of {len(segments)} "
            f"planned entries do not match what Resolve placed: "
            f"{json.dumps(compared['mismatches'][:10])}; manifest {json.dumps(manifest)}",
            code="PLAN_MISMATCH",
        )
        err.result = result
        raise err
    return result


def _name_audio_tracks(tl, entries, facts, warnings: list[str]) -> None:
    """Name each audio track after its first entry's file (or ``track_name``); read it back."""
    named: dict[int, str] = {}
    for e, f in zip(entries, facts, strict=True):
        if e["kind"] != "audio" or e["track"] in named:
            continue
        stem = e["track_name"] or os.path.splitext(os.path.basename(f["path"] or f["name"]))[0]
        named[e["track"]] = stem[:30]
    for track, label in sorted(named.items()):
        tl.SetTrackName("audio", track, label)
        got = tl.GetTrackName("audio", track)
        if got != label:
            warnings.append(
                f"audio track {track}: asked for the name {label!r}, Resolve reads {got!r}"
            )


@mcp.tool
@safe_resolve_call
def cutmaster_build_timeline_from_plan(
    plan: dict | str,
    make_current: bool | None = None,
    save: bool | None = None,
    refresh: list[str] | None = None,
) -> str:
    """Build a new timeline from a plan of clips, tracks and frames, then read it back.

    Replaces the build-timeline script in the ad-production flow.  ``plan`` is an object (or JSON
    string) ``{timeline, bin?, start_timecode?, video: [...], audio: [...]}``; an entry is
    ``{file | id, track, in, out, rec, media?, track_name?}``: ``in`` and ``out`` are source
    frames (``out`` exclusive), ``rec`` is counted from the timeline start.  It refuses an
    existing timeline name and a bin of that name that holds media, creates the bin, imports
    missing files into it, makes the new timeline current (proved), adds the tracks, places
    every clip in one ``AppendToTimeline``, saves, and compares each entry with what the
    timeline holds (kind, track, start, end, left offset, file).  Overlapping entries on one
    track are refused up front.  A clip at another frame rate places ``floor(N * timeline_fps /
    source_fps)`` frames.  A mismatch raises; the result and the error carry a ``manifest``
    (timeline, bin, whether the bin was created, previous timeline) to undo the build.  The
    caller's current timeline is restored unless ``make_current``.

    Args:
        plan: The plan object or its JSON text.
        make_current: Leave the new timeline current (also readable from the plan).
        save: Save the project before the read-back (default true).
        refresh: File paths already in the pool that were re-rendered; each is copied to a new
            versioned name and imported (``cutmaster_refresh_clip``), and the plan uses the copy.
    """
    return json.dumps(
        build_timeline_from_plan(plan, make_current=make_current, save=save, refresh=refresh),
        indent=2,
    )


_READ_CALLS = (
    "GetItemListInTrack",
    "GetTrackCount",
    "GetTrackName",
    "GetStartFrame",
    "GetEndFrame",
    "GetName",
    "GetSettings",
    "GetIsTrackEnabled",
    "GetIsTrackLocked",
)


@mcp.tool
@safe_resolve_call
def cutmaster_snapshot_timeline(timeline: str = "", include_effects: bool = True) -> str:
    """Read every item on every track of a timeline into one JSON snapshot, changing nothing.

    Each item row has the track, unique id, name, kind (a transition is never read as a clip),
    start and end (timeline-absolute and relative, end exclusive), left offset, source start
    timecode, clip frame rate, media path and state (online, missing, unlinked...), reel name,
    opacity and effect names.  ``not_captured`` names the fields this build or timeline could
    not give.  The snapshot feeds ``cutmaster_conform_lint`` and can be kept to compare a
    timeline before and after someone else edits it.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
        include_effects: Also list each item's effects (one call per item and category, 21.1.2+).
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, _READ_CALLS) as tl:
        snap = snapshot_timeline_data(tl, include_effects=include_effects)
    for row in snap["items"]:
        row.pop("_item", None)
    return json.dumps(snap, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_compare_timeline_to_plan(plan: dict | str, timeline: str = "") -> str:
    """Check a timeline against a build plan and list what differs, changing nothing.

    Takes the same plan as ``cutmaster_build_timeline_from_plan``.  Every entry is matched on
    kind, track, start, end, left offset and file; the result lists ``matched``, ``mismatches``
    (what the plan wants and what is there), ``unplanned`` clips and generators nobody
    asked for (for example overlay tracks someone added), the transition count, and per-track
    gaps and overlaps.  Use it to re-check a timeline after other people edited it.  Files not
    in the media pool are compared at their nominal length.

    Args:
        plan: The plan object or its JSON text.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    spec = parse_plan(plan)
    _, project, mp = _boilerplate()
    by_path, by_id = _pool_index(mp)
    facts: list[dict | None] = []
    notes: list[str] = []
    for e in spec["entries"]:
        clip = by_id.get(e["id"]) if e["id"] else _pick_by_path(by_path, e["file"])
        facts.append(_clip_facts(clip) if clip is not None else None)
        if clip is None:
            notes.append(f"{e['label']}: not in the media pool; compared at its nominal length")
    with _timeline_scope(project, timeline, _READ_CALLS) as tl:
        snap = snapshot_timeline_data(tl, include_effects=False)
    compared = compare_snapshot_to_plan(
        snap, _expectations(spec["entries"], facts, snap["timeline_fps"])
    )
    compared.update(timeline=snap["timeline_name"], timeline_id=snap["timeline_id"], warnings=notes)
    return json.dumps(compared, indent=2)
