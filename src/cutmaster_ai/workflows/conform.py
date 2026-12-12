"""Conform workflow — import EDL/XML, relink media, and verify.

Compound tools for conform and round-trip editorial workflows.

Media state of a timeline item or pool clip (``_path_state``):

* ``online``: the file (or, for an image sequence, its first or last frame) exists;
* ``missing``: a path is set but the file is absent;
* ``foreign_os_path``: the path is another OS's (``E:\\DCIM\\x.MOV`` on macOS), so
  the volume is not "unmounted", the project came from another machine;
* ``unlinked``: a timeline item with no media pool item (an AAF imported with
  ``importSourceClips=False`` gives these);
* ``unreadable``: Resolve raised while reading the item.
"""

import contextlib
import glob
import json
import os
import re

from .. import addressing, compat, context
from ..config import mcp
from ..errors import InvalidAddress, safe_resolve_call
from ..resolve import _boilerplate
from ..tools.interchange import _import_timeline
from ..tools.timeline_edit import _timeline_scope

_RANGE = re.compile(r"\[(\d+)-(\d+)\]")
_PRINTF = re.compile(r"%0?(\d*)d")
_HASHES = re.compile(r"#+")
_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_foreign_os_path(path: str) -> bool:
    """A path from another OS: a drive letter or backslashes on POSIX, and the reverse."""
    if os.name == "nt":
        return path.startswith("/") and not path.startswith("//")
    return bool(_DRIVE.match(path)) or path.startswith("\\\\") or "\\" in path


def _sequence_exists(path: str) -> bool | None:
    """True/False for an image-sequence path, None when ``path`` is not one.

    ``name.[0000-8999].jpeg`` checks the first and last frame (either is enough);
    printf (``%04d``) and ``####`` patterns match any file.
    """
    m = _RANGE.search(path)
    if m:
        first, last = m.group(1), m.group(2)
        width = len(first)
        for n in (first, str(int(last)).zfill(width)):
            if os.path.isfile(path[: m.start()] + n + path[m.end() :]):
                return True
        return False
    for pattern in (_PRINTF, _HASHES):
        if pattern.search(path):
            return bool(glob.glob(pattern.sub("*", path, count=1)))
    return None


def _path_state(path: str | None) -> str:
    """``online``, ``missing`` or ``foreign_os_path`` for a media file path."""
    if not path:
        return "missing"
    if _is_foreign_os_path(path):
        return "foreign_os_path"
    seq = _sequence_exists(path)
    if seq is not None:
        return "online" if seq else "missing"
    return "online" if os.path.isfile(path) else "missing"


def _item_state(item) -> tuple[str, str | None]:
    """``(state, file_path)`` of a timeline item."""
    try:
        pool = item.GetMediaPoolItem()
        if not pool:
            return "unlinked", None
        path = compat.get_clip_property(pool, "File Path")
        if not path:
            return "missing", None
        return _path_state(path), path
    except (AttributeError, TypeError, ValueError):
        return "unreadable", None


def _walk_timeline_items(tl):
    for track_type in ("video", "audio"):
        for ti in range(1, int(tl.GetTrackCount(track_type) or 0) + 1):
            for pos, item in enumerate(tl.GetItemListInTrack(track_type, ti) or [], 1):
                yield track_type, ti, pos, item


def _identity_suspects(tl, limit: int = 20) -> list[dict]:
    """Items whose name matches neither the pool clip's file name nor its clip name.

    Resolve merges media pool entries across imports by a coarse identity, so the
    second file's clips can silently play the first file's picture.  Names are
    compared as they are (no trailing numbers stripped).
    """
    out = []
    for track_type, ti, pos, item in _walk_timeline_items(tl):
        try:
            pool = item.GetMediaPoolItem()
            if not pool:
                continue
            name = item.GetName() or ""
            props = compat.get_clip_property(pool) or {}
            candidates = {
                str(props.get("File Name") or ""),
                str(props.get("Clip Name") or ""),
                os.path.splitext(str(props.get("File Name") or ""))[0],
            }
            if name and name not in candidates:
                out.append(
                    {
                        "item": name,
                        "track": f"{track_type} {ti}",
                        "index": pos,
                        "pool_file": props.get("File Name"),
                    }
                )
        except (AttributeError, TypeError, ValueError):
            continue
        if len(out) >= limit:
            break
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_conform_timeline(
    timeline_path: str,
    media_path: str = "",
    relink: bool = True,
    import_source_clips: bool = True,
    source_clips_folders: list[str] | None = None,
    set_project_settings: bool = False,
    make_current: bool = False,
) -> str:
    """Import a timeline file and report its conform status.

    This workflow:
    1. Imports a timeline from EDL/XML/AAF/FCPXML/DRT/OTIO (``media_path`` is passed to
       Resolve as ``sourceClipsPath``; ``relink`` is accepted for compatibility and
       relinking is done by ``cutmaster_relink_offline_clips``)
    2. Counts the items by media state (see below)
    3. Flags items whose name matches neither their pool clip's file name nor clip
       name, because Resolve merges media across imports by a coarse identity

    Buckets: ``online``; ``missing`` (path set, file absent); ``unlinked`` (no media
    pool item; an AAF imported with ``import_source_clips=False`` gives these);
    ``foreign_os_path``; ``unreadable``.  On Resolve 21.2.1 an import changes the
    project's frame rate and resolution unless told otherwise: ``set_project_settings``
    is False here.  The caller's current timeline is restored unless ``make_current``.

    Args:
        timeline_path: Path to the timeline file.
        media_path: Folder searched for source media (``sourceClipsPath``).
        relink: Kept for compatibility; see above.
        import_source_clips: Import the sequence's source clips (retry with False when the
            import fails because source paths do not resolve).
        source_clips_folders: Media pool bins (names or ids) searched for source clips when
            ``import_source_clips`` is False.
        set_project_settings: Let Resolve change project settings to match the file (21.2.1+).
        make_current: Leave the imported timeline current.
    """
    resolve, project, mp = _boilerplate()
    if not os.path.exists(timeline_path):
        raise InvalidAddress(f"Timeline file '{timeline_path}' not found.")

    options: dict = {}
    if media_path:
        options["sourceClipsPath"] = media_path
    if not import_source_clips:
        options["importSourceClips"] = False
    if source_clips_folders:
        options["sourceClipsFolders"] = [
            addressing.resolve_bin(mp, ref, allow_root=True) for ref in source_clips_folders
        ]
    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with guard:
        imported = _import_timeline(
            resolve,
            project,
            mp,
            timeline_path,
            options,
            make_current=True,  # inspect the imported timeline while it is current
            set_project_settings=set_project_settings,
        )
        tl = addressing.resolve_timeline(project, imported["unique_id"])
        counts = {"online": 0, "missing": 0, "unlinked": 0, "foreign_os_path": 0, "unreadable": 0}
        total = 0
        for _t, _i, _p, item in _walk_timeline_items(tl):
            total += 1
            counts[_item_state(item)[0]] += 1
        suspects = _identity_suspects(tl)
    result = {
        "imported_timelines": [imported["timeline"]],
        "unique_id": imported["unique_id"],
        "total_clips": total,
        "online": counts["online"],
        "offline": total - counts["online"],
        "missing": counts["missing"],
        "unlinked": counts["unlinked"],
        "foreign_os_path": counts["foreign_os_path"],
        "unreadable": counts["unreadable"],
        "identity_suspects": suspects,
        "source_file": timeline_path,
        "warnings": imported["warnings"],
        "is_current": make_current,
    }
    if "project_settings_diff" in imported:
        result["project_settings_diff"] = imported["project_settings_diff"]
    if media_path:
        result["media_path"] = media_path
    return json.dumps(result, indent=2)


def _offline_pool_clips(folder) -> list[dict]:
    """Pool clips whose file is not online, with their state (clips with no path skipped)."""
    seen = set()
    out = []
    for _bin, clip in addressing.walk_clips(folder):
        uid = clip.GetUniqueId()
        if uid in seen:
            continue
        seen.add(uid)
        try:
            path = compat.get_clip_property(clip, "File Path")
        except (AttributeError, TypeError):
            path = None
        if not path:
            continue  # timelines, generators and compound clips have no file path
        state = _path_state(path)
        if state != "online":
            out.append(
                {
                    "clip": clip,
                    "name": clip.GetName(),
                    "unique_id": uid,
                    "path": path,
                    "state": state,
                }
            )
    return out


def _find_candidate(media_path: str, basename: str) -> str | None:
    """First file called ``basename`` (either OS's separators) under ``media_path``."""
    wanted = re.split(r"[\\/]", basename)[-1]
    for root, _dirs, files in os.walk(media_path):
        if wanted in files:
            return os.path.join(root, wanted)
    return None


@mcp.tool
@safe_resolve_call
def cutmaster_relink_offline_clips(
    media_path: str,
    bin_path: str = "",
    dry_run: bool = True,
) -> str:
    """Relink offline clips in a bin to media at a new path.

    Scans the media pool for clips whose file is not online and, with
    ``dry_run=False``, relinks them to files in ``media_path``.  The default is a
    preview: it lists each offline clip's current path and where it would relink.  A
    relink changes which file every use of the clip points at and Resolve keeps no
    record of the old path, so the result carries before and after per clip.  Paths
    are split on both ``/`` and ``\\`` (a project moved between macOS and Windows
    keeps the other OS's paths: ``foreign_os_path``, not an unmounted volume).
    Image-sequence paths are not missing when their first or last frame exists.  Clips
    with no file path (timelines, generators, compound clips) are skipped.

    Args:
        media_path: Directory containing source media files.
        bin_path: Bin to scan (path, name or id). Scans the entire pool if empty.
        dry_run: True (default) lists what would change; False relinks.
    """
    _, _, mp = _boilerplate()
    if not os.path.isdir(media_path):
        raise InvalidAddress(f"Media path '{media_path}' is not a directory.")
    folder = (
        addressing.resolve_bin(mp, bin_path, allow_root=True) if bin_path else mp.GetRootFolder()
    )
    offline = _offline_pool_clips(folder)
    if not offline:
        return json.dumps({"offline": 0, "dry_run": dry_run, "message": "all clips are online"})
    rows = []
    for entry in offline:
        candidate = _find_candidate(media_path, entry["path"])
        rows.append(
            {
                "name": entry["name"],
                "unique_id": entry["unique_id"],
                "current_path": entry["path"],
                "state": entry["state"],
                "would_relink_to": candidate,
            }
        )
    if dry_run:
        return json.dumps(
            {"offline": len(rows), "dry_run": True, "clips": rows, "media_path": media_path},
            indent=2,
        )
    ok = mp.RelinkClips([e["clip"] for e in offline], media_path)
    remaining = {e["unique_id"]: e for e in _offline_pool_clips(folder)}
    for entry, row in zip(offline, rows, strict=True):
        after = None
        try:
            after = compat.get_clip_property(entry["clip"], "File Path")
        except (AttributeError, TypeError):
            pass
        row["before"] = row.pop("current_path")
        row["after"] = after
        row["still_offline"] = entry["unique_id"] in remaining
    return json.dumps(
        {
            "attempted": len(offline),
            "relink_returned": bool(ok),
            "still_offline": len(remaining),
            "relinked": len(offline) - len(remaining),
            "dry_run": False,
            "clips": rows,
            "media_path": media_path,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_verify_timeline_media(timeline: str = "") -> str:
    """Verify that all clips in a timeline are online.

    Reports each issue with the item's ``unique_id`` and a 1-based ``index`` on its
    track.  ``unlinked`` (no media pool item) is kept apart from ``missing`` (file
    absent); a foreign-OS path (``E:\\`` on macOS) is ``foreign_os_path``, not an
    unmounted volume; an image-sequence path (``name.[0000-8999].jpeg``) is online
    when its first or last frame exists.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(
        project, timeline, ("GetItemListInTrack", "GetTrackCount", "GetName")
    ) as tl:
        issues = []
        counts = {"online": 0, "missing": 0, "unlinked": 0, "foreign_os_path": 0, "unreadable": 0}
        total = 0
        for track_type, ti, pos, item in _walk_timeline_items(tl):
            total += 1
            state, path = _item_state(item)
            counts[state] += 1
            if state != "online":
                issues.append(
                    {
                        "clip": item.GetName(),
                        "unique_id": item.GetUniqueId(),
                        "track": f"{track_type} {ti}",
                        "index": pos,
                        "issue": state,
                        "path": path,
                    }
                )
        name = tl.GetName()
    return json.dumps(
        {
            "timeline": name,
            "total_clips": total,
            "issues": len(issues),
            "all_online": len(issues) == 0,
            "counts": counts,
            "details": issues if issues else "All clips online",
        },
        indent=2,
    )
