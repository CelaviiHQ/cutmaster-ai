"""Media pool tools — bins, clips, import, metadata, search, and organisation.

Addressing (L2-R-001): every clip tool takes ``clip_id`` (the clip's
``GetUniqueId()``) or ``clip_ids`` first; a name, stem or file path is accepted
as a convenience and a name that matches more than one clip is an error that
lists each candidate as ``{name, unique_id, bin_path, file_path}``.  Bins take
``folder_id`` or a ``/`` path (``Master/Footage/Day1`` and ``Footage/Day1`` are
the same bin).  A plural call resolves every reference before Resolve is
touched and fails whole when one is missing.

The module also holds three helpers that other L2 files import so the rule
exists once: :func:`checked_import`, :func:`ensure_bin_path` and
:func:`run_status_job`.
"""

import csv
import json
import os

from .. import addressing, compat, context, readback
from ..config import mcp
from ..constants import CLIP_COLORS, MARKER_COLORS
from ..errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    OutputPathRefused,
    ResolveBusy,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser, resolve_safe_dir_ex
from ..safety.destructive import register_destructive
from ..utils import jobwait
from ..utils import paths as _paths

REEL_NAME_HINT = (
    "Resolve drops Reel Name writes while the project derives reel names itself: set "
    "Project Settings > General Options > 'Assist using reel names from the:' to a "
    "setting that allows manual reel names, then retry."
)

# Tightened here (next to the tool, per safety/destructive.py): unlinking a proxy
# changes which file every timeline use plays.
register_destructive("unlink_proxy_media", rating="medium", snapshot="project")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _same(requested, actual) -> bool:
    """Resolve returns numbers as strings and may change case; compare leniently."""
    if requested == actual:
        return True
    if actual is None:
        return False
    a, b = str(requested).strip(), str(actual).strip()
    if a.lower() == b.lower():
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def _fps_of(props: dict):
    try:
        return float(props.get("FPS"))
    except (TypeError, ValueError):
        return None


def clip_row(bin_path: str, clip, props: dict | None = None) -> dict:
    """``{name, unique_id, bin_path, file_path}`` for one pool clip."""
    props = props if props is not None else compat.get_clip_property(clip)
    return {
        "name": clip.GetName(),
        "unique_id": clip.GetUniqueId(),
        "bin_path": bin_path,
        "file_path": props.get("File Path") or "",
    }


def _ambiguous_with_rows(mp, exc: AmbiguousAddress) -> AmbiguousAddress:
    """Rebuild an ambiguity error so each candidate is a full row, not only an id."""
    wanted = {c for c in exc.candidates if isinstance(c, str)}
    rows = []
    if wanted:
        for bin_path, clip in addressing.walk_clips(mp.GetRootFolder()):
            if clip.GetUniqueId() in wanted:
                rows.append(clip_row(bin_path, clip))
    if not rows:
        return exc
    return AmbiguousAddress(f"{exc}. Candidates: {json.dumps(rows)}", candidates=rows)


def _resolve_clip(mp, clip_id: str = "", clip_name: str = ""):
    """One clip.  ``clip_id`` must match a unique id exactly; ``clip_name`` is a convenience."""
    ref = clip_id or clip_name
    if not ref:
        raise InvalidAddress("give clip_id (preferred) or clip_name")
    try:
        clip = addressing.resolve_clip(mp, ref)
    except AmbiguousAddress as exc:
        raise _ambiguous_with_rows(mp, exc) from exc
    if clip_id and clip.GetUniqueId() != clip_id:
        raise AddressNotFound(f"no clip with unique id {clip_id!r}", unresolved=[clip_id])
    return clip


def _ref_list(clip_ids, clip_names) -> list[str]:
    refs: list[str] = []
    for label, value in (("clip_ids", clip_ids), ("clip_names", clip_names)):
        if value is None:
            continue
        if isinstance(value, str) or not isinstance(value, list | tuple):
            raise InvalidAddress(f"{label} must be a list of strings, not {type(value).__name__}")
        refs.extend(value)
    if not refs:
        raise InvalidAddress("give clip_ids (preferred) or clip_names; an empty list is refused")
    return refs


def _resolve_clips(mp, clip_ids=None, clip_names=None) -> list:
    """All-or-nothing clips for ids and names; nothing reaches Resolve on a miss."""
    refs = _ref_list(clip_ids, clip_names)
    try:
        found = addressing.resolve_clips(mp, refs)
    except AddressNotFound as exc:
        unresolved = list(exc.unresolved)
        resolved = [r for r in refs if r not in unresolved]
        raise AddressNotFound(
            f"{len(unresolved)} of {len(refs)} clip reference(s) not found; nothing was changed. "
            f"resolved={json.dumps(resolved)} unresolved={json.dumps(unresolved)}",
            unresolved=unresolved,
        ) from exc
    except AmbiguousAddress as exc:
        raise _ambiguous_with_rows(mp, exc) from exc
    unique, seen = [], set()
    for clip in found:
        uid = clip.GetUniqueId()
        if uid not in seen:
            seen.add(uid)
            unique.append(clip)
    return unique


def _bin_rows(mp) -> list[dict]:
    """Every bin with its stable id, child count, staleness and parent id."""
    rows: list[dict] = []

    def visit(folder, prefix: str, parent_id):
        name = folder.GetName() or ""
        path = f"{prefix}/{name}" if prefix else name
        subs = folder.GetSubFolderList() or []
        uid = folder.GetUniqueId()
        stale = folder.GetIsFolderStale() if api_has(folder, "GetIsFolderStale") else None
        rows.append(
            {
                "path": path,
                "name": name,
                "unique_id": uid,
                "parent_folder_id": parent_id,
                "clip_count": len(folder.GetClipList() or []),
                "subfolder_count": len(subs),
                "is_stale": stale,
            }
        )
        for sub in subs:
            visit(sub, path, uid)

    visit(mp.GetRootFolder(), "", None)
    return rows


def _bin_path(mp, folder) -> str:
    """The ``Master/...`` path of ``folder`` ('' when it is not in the tree)."""
    uid = folder.GetUniqueId()
    for path, candidate in addressing.enumerate_bins(mp):
        if candidate.GetUniqueId() == uid:
            return path
    return ""


def _resolve_bin(mp, bin_path: str = "", folder_id: str = "", *, allow_root: bool = False):
    """One bin by ``folder_id`` (strict) or path/name; never falls back to another bin."""
    ref = folder_id or bin_path
    if not ref:
        raise InvalidAddress("give folder_id (preferred) or bin_path")
    folder = addressing.resolve_bin(mp, ref, allow_root=allow_root)
    if folder_id and folder.GetUniqueId() != folder_id:
        raise AddressNotFound(f"no bin with unique id {folder_id!r}", unresolved=[folder_id])
    return folder


def _resolve_bins(mp, bin_names=None, bin_ids=None, *, what: str = "bins") -> list:
    """All-or-nothing bins (root refused).  Lists ``resolved`` and ``unresolved`` on a miss."""
    refs: list[tuple[str, str]] = []
    for label, value in (("bin_ids", bin_ids), ("bin_names", bin_names)):
        if value is None:
            continue
        if isinstance(value, str) or not isinstance(value, list | tuple):
            raise InvalidAddress(f"{label} must be a list of strings, not {type(value).__name__}")
        refs.extend((label, v) for v in value)
    if not refs:
        raise InvalidAddress(f"give bin_ids (preferred) or bin_names for the {what}")
    found, resolved, unresolved = [], [], []
    for label, ref in refs:
        try:
            folder = _resolve_bin(
                mp,
                bin_path=ref if label == "bin_names" else "",
                folder_id=ref if label == "bin_ids" else "",
            )
        except (AddressNotFound, AmbiguousAddress) as exc:
            unresolved.append({"ref": ref, "reason": str(exc)})
            continue
        resolved.append(ref)
        found.append(folder)
    if unresolved:
        raise AddressNotFound(
            f"{len(unresolved)} of {len(refs)} bin reference(s) not resolved; nothing was "
            f"changed. resolved={json.dumps(resolved)} unresolved={json.dumps(unresolved)}",
            unresolved=[u["ref"] for u in unresolved],
        )
    unique, seen = [], set()
    for folder in found:
        uid = folder.GetUniqueId()
        if uid not in seen:
            seen.add(uid)
            unique.append(folder)
    return unique


def _not_applied(outcome: dict) -> bool:
    """A readback that differs, or no evidence at all and Resolve said False."""
    verified = outcome["verified"]
    return verified is False or (verified is None and not outcome["write_result"])


def _set_current_folder_checked(mp, folder) -> None:
    want = folder.GetUniqueId()

    def current_id():
        cur = mp.GetCurrentFolder()
        return cur.GetUniqueId() if cur else None

    res = readback.verify_by_readback(lambda: mp.SetCurrentFolder(folder), current_id, want)
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetCurrentFolder returned {res['write_result']!r} but the current bin is "
            f"{res['readback']!r}, not {want!r}"
        )


def ensure_bin_path(mp, parts, created: list | None = None):
    """Walk ``parts`` (names below the root), reusing a bin that exists at each level.

    ``AddSubFolder`` accepts a name a sibling already has and adds a second bin
    with it, so each level looks the name up in ``GetSubFolderList()`` first.  A
    failed ``AddSubFolder`` (it returns None) raises naming the bin; nothing is
    created below it.  New bin paths are appended to ``created``.
    """
    current = mp.GetRootFolder()
    prefix = current.GetName() or ""
    for part in parts:
        existing = [s for s in (current.GetSubFolderList() or []) if s.GetName() == part]
        if existing:
            current = existing[0]
        else:
            new_folder = mp.AddSubFolder(current, part)
            if not new_folder:
                raise WriteNotApplied(
                    f"AddSubFolder could not create bin {part!r} under {prefix!r}"
                )
            current = new_folder
            if created is not None:
                created.append(f"{prefix}/{part}")
        prefix = f"{prefix}/{part}"
    return current


def checked_import(mp, paths, target=None) -> dict:
    """The one way this package imports files into the media pool (L2-R-005).

    Existing paths go through ``compat.import_media`` into ``target`` (a Folder; the
    current bin when None), and the current bin is restored afterwards.  On 21.2.1.7
    the plain path list is the form that imports an ordinary file;
    ``[{"FilePath": p}]`` returns None there (the helper tries it second).  A path that does not
    exist is reported in ``missing`` and not sent.  Each returned item's
    ``GetParentFolder()`` (21.1.2+) is compared with the destination bin.

    Returns ``{requested, imported, missing, items:[{name, unique_id}], bin}``,
    plus ``misplaced`` (items that landed elsewhere) and ``not_imported`` with
    ``not_imported_files`` (a shortfall and the files Resolve refused, e.g. an
    unreadable file; only when every path is a plain file).
    """
    if isinstance(paths, str) or not isinstance(paths, list | tuple) or not paths:
        raise InvalidAddress("paths must be a non-empty list of absolute file paths")
    for p in paths:
        if not isinstance(p, str) or not p:
            raise InvalidAddress(f"path must be a non-empty string, got {p!r}")
    existing = [p for p in paths if os.path.exists(p)]
    missing = [p for p in paths if not os.path.exists(p)]
    if not existing:
        raise AddressNotFound(
            f"none of the {len(paths)} path(s) exist: {missing}", unresolved=missing
        )

    with context.restoring_folder(mp):
        if target is not None:
            _set_current_folder_checked(mp, target)
        dest = mp.GetCurrentFolder()
        items = compat.import_media(mp, existing) or []
    dest_id = dest.GetUniqueId() if dest else None

    rows, misplaced = [], []
    for clip in items:
        row = {"name": clip.GetName(), "unique_id": clip.GetUniqueId()}
        rows.append(row)
        if dest_id and api_has(clip, "GetParentFolder"):
            parent = clip.GetParentFolder()
            if not parent or parent.GetUniqueId() != dest_id:
                misplaced.append(row)
    result = {
        "requested": len(paths),
        "imported": len(items),
        "missing": missing,
        "items": rows,
        "bin": _bin_path(mp, dest) if dest else None,
    }
    if misplaced:
        result["misplaced"] = misplaced
    if not any(os.path.isdir(p) for p in existing) and len(items) < len(existing):
        result["not_imported"] = len(existing) - len(items)
        landed = {
            os.path.normpath(compat.get_clip_property(c).get("File Path") or "?") for c in items
        }
        result["not_imported_files"] = [p for p in existing if os.path.normpath(p) not in landed]
    return result


def apply_metadata_checked(clip, metadata: dict) -> dict:
    """``SetMetadata({...})`` then read every key back: ``{requested, readback, verified, ...}``."""
    write = compat.set_metadata(clip, metadata)
    current = compat.get_metadata(clip) or {}
    got = {k: current.get(k) for k in metadata}
    mismatched = [k for k in metadata if not _same(metadata[k], got[k])]
    out = {
        "requested": dict(metadata),
        "readback": got,
        "verified": not mismatched,
        "mismatched": mismatched,
        "write_accepted": bool(write),
    }
    if not write:
        out["failed_key"] = write.failed_key
    if "Reel Name" in mismatched:
        out["hint"] = REEL_NAME_HINT
    return out


#: Seconds between status reads, and how long an ``Inactive`` read right after the start
#: still means "not started yet".  Module constants so a test can shorten them.
STATUS_POLL_SECONDS = 0.5
STATUS_GRACE_SECONDS = 3.0


def run_status_job(start, kind: str, *, project, wait_seconds: float = 30.0) -> dict:
    """Start a call Resolve runs asynchronously since 21.1.1 and poll its status getter.

    A thin wrapper over :func:`utils.jobwait.run_and_wait`.  The record it
    returns carries the start call's own return in ``start_return`` and the raw
    status dict (``CompletionPercentage``, ``CurrentClipIndex`` ...) in ``raw``.
    A job already in progress raises ``ResolveBusy`` carrying its status.
    """
    holder: dict = {}

    def _start():
        holder["ret"] = start()
        return holder["ret"]

    record = jobwait.run_and_wait(
        _start,
        kind,
        timeout=max(0.0, float(wait_seconds)),
        poll=STATUS_POLL_SECONDS,
        grace=STATUS_GRACE_SECONDS,
        project=project,
    )
    record["start_return"] = holder.get("ret")
    if record["state"] == "busy":
        raise ResolveBusy(
            f"a {kind} job is already in progress; status {json.dumps(_ser(record['raw']))}",
            remediation="Wait for it to finish (or read the status again) and retry.",
        )
    return record


# ---------------------------------------------------------------------------
# Bin / folder operations
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_bins() -> str:
    """List every bin (folder) in the media pool.

    Each row is ``{path, name, unique_id, parent_folder_id, clip_count,
    subfolder_count, is_stale}``.  ``unique_id`` is the stable address: pass it
    as ``folder_id`` to any bin tool.  ``is_stale`` is ``Folder.GetIsFolderStale``
    (null when the build lacks it).  The root bin is named ``Master``; a path
    printed here is accepted by every bin tool, with or without the ``Master/``
    prefix.
    """
    _, _, mp = _boilerplate()
    return json.dumps(_bin_rows(mp), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_bin() -> str:
    """Get the currently selected bin in the media pool."""
    _, _, mp = _boilerplate()
    folder = mp.GetCurrentFolder()
    if not folder:
        return "No current bin selected."
    clips = folder.GetClipList() or []
    return json.dumps(
        {
            "name": folder.GetName(),
            "path": _bin_path(mp, folder),
            "clip_count": len(clips),
            "unique_id": folder.GetUniqueId(),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_current_bin(bin_path: str = "", folder_id: str = "") -> str:
    """Set the current bin by id, name or path (e.g. 'Master/Footage/Day1').

    A bin that cannot be resolved is an error; the current bin never silently
    stays or falls back to the root.  The change is read back.

    Args:
        bin_path: Bin name or /-separated path from root ('Master' is the root).
        folder_id: The bin's unique id (preferred; from cutmaster_list_bins).
    """
    _, _, mp = _boilerplate()
    folder = _resolve_bin(mp, bin_path, folder_id, allow_root=True)
    _set_current_folder_checked(mp, folder)
    return json.dumps(
        {"unique_id": folder.GetUniqueId(), "path": _bin_path(mp, folder), "verified": True},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_create_bin(
    name: str,
    parent_path: str = "",
    parent_id: str = "",
    allow_duplicate: bool = False,
) -> str:
    """Create a new bin (folder) in the media pool.

    Resolve's ``AddSubFolder`` happily adds a second bin with a name a sibling
    already has.  This tool reads the parent's sub-bins first and returns the
    existing bin (``created: false``) unless ``allow_duplicate`` is true.

    Args:
        name: Name for the new bin.
        parent_path: Parent bin path. Uses the current bin if both parent args are empty.
        parent_id: Parent bin unique id (preferred).
        allow_duplicate: Create another bin even when a sibling has this name.
    """
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress("name must be a non-empty string")
    _, _, mp = _boilerplate()
    if parent_path or parent_id:
        parent = _resolve_bin(mp, parent_path, parent_id, allow_root=True)
    else:
        parent = mp.GetCurrentFolder() or mp.GetRootFolder()
    if not allow_duplicate:
        for sub in parent.GetSubFolderList() or []:
            if sub.GetName() == name:
                return json.dumps(
                    {
                        "created": False,
                        "name": name,
                        "unique_id": sub.GetUniqueId(),
                        "path": _bin_path(mp, sub),
                    },
                    indent=2,
                )
    with context.restoring_folder(mp):  # AddSubFolder makes the new bin current (21.2.1.7)
        new_folder = mp.AddSubFolder(parent, name)
    if not new_folder:
        raise WriteNotApplied(f"AddSubFolder returned nothing for bin {name!r}")
    return json.dumps(
        {
            "created": True,
            "name": name,
            "unique_id": new_folder.GetUniqueId(),
            "path": _bin_path(mp, new_folder),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_bins(
    bin_names: list[str] | None = None, bin_ids: list[str] | None = None
) -> str:
    """Delete bins by id or name.  The root bin is refused.

    **This deletes the clips inside the bin too.**  Measured on 21.2.1.7:
    ``MediaPool.DeleteFolders`` on a bin that held two clips removed the bin and
    both clips from the pool (Blackmagic's text is only "Deletes specified
    subfolders in the media pool"); timelines held in the bin go with it.  The
    result lists every bin and every clip that was inside, and
    ``clips_still_in_pool`` is read back afterwards.  Resolve also makes the
    deleted bin's parent the current bin; this tool puts the previous one back
    (unless that bin was itself deleted).

    Every reference is resolved before anything is deleted; one miss fails the
    whole call.

    Args:
        bin_names: Bin names or paths.
        bin_ids: Bin unique ids (preferred).
    """
    _, _, mp = _boilerplate()
    folders = _resolve_bins(mp, bin_names, bin_ids, what="bins to delete")
    removed_bins = [{"unique_id": f.GetUniqueId(), "path": _bin_path(mp, f)} for f in folders]
    inside = []
    for folder in folders:
        for bin_path, clip in addressing.walk_clips(folder):
            inside.append(
                {"name": clip.GetName(), "unique_id": clip.GetUniqueId(), "bin": bin_path}
            )
    with context.restoring_folder(mp):  # DeleteFolders makes the parent bin current (21.2.1.7)
        result = mp.DeleteFolders(folders)
    remaining_bins = {row["unique_id"] for row in _bin_rows(mp)}
    gone = [b for b in removed_bins if b["unique_id"] not in remaining_bins]
    if len(gone) != len(removed_bins):
        raise WriteNotApplied(
            f"DeleteFolders returned {result!r} but {len(removed_bins) - len(gone)} of "
            f"{len(removed_bins)} bin(s) are still in the pool"
        )
    pool_ids = {c.GetUniqueId() for _, c in addressing.walk_clips(mp.GetRootFolder())}
    survivors = [c for c in inside if c["unique_id"] in pool_ids]
    return json.dumps(
        {
            "deleted_bins": removed_bins,
            "clips_inside": inside,
            "clips_still_in_pool": len(survivors),
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_move_bins(
    bin_names: list[str] | None = None,
    target_path: str = "",
    bin_ids: list[str] | None = None,
    target_id: str = "",
) -> str:
    """Move bins to a different parent bin.  The root bin cannot be moved.

    Args:
        bin_names: Bin names or paths to move.
        target_path: Destination bin path.
        bin_ids: Bin unique ids to move (preferred).
        target_id: Destination bin unique id (preferred).
    """
    _, _, mp = _boilerplate()
    target = _resolve_bin(mp, target_path, target_id, allow_root=True)
    folders = _resolve_bins(mp, bin_names, bin_ids, what="bins to move")
    target_uid = target.GetUniqueId()
    result = mp.MoveFolders(folders, target)
    parents = {row["unique_id"]: row["parent_folder_id"] for row in _bin_rows(mp)}
    moved = [
        {"unique_id": f.GetUniqueId(), "in_target": parents.get(f.GetUniqueId()) == target_uid}
        for f in folders
    ]
    if not all(m["in_target"] for m in moved):
        raise WriteNotApplied(f"MoveFolders returned {result!r} but read-back says {moved}")
    return json.dumps(
        {
            "target": {"unique_id": target_uid, "path": _bin_path(mp, target)},
            "moved": moved,
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_refresh_bins() -> str:
    """Ask Resolve to refresh the media pool folders (collaboration mode only).

    ``MediaPool.RefreshFolders`` "updates the folders in collaboration mode".
    Outside collaboration mode a False return means "not applicable", not a
    failure (some builds return True there too, so the result only reports what
    Resolve returned).  It is not a general refresh.
    """
    _, _, mp = _boilerplate()
    returned = bool(mp.RefreshFolders())
    note = (
        "RefreshFolders only updates the folders in collaboration mode; "
        "outside it the pool is already current."
    )
    if not returned:
        note = "Not applicable: " + note
    return json.dumps({"resolve_returned": returned, "note": note}, indent=2)


# ---------------------------------------------------------------------------
# Clip operations
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_clips(bin_path: str = "", folder_id: str = "") -> str:
    """List clips in a bin (not its sub-bins). Defaults to the current bin.

    Each row is ``{name, unique_id, bin_path, file_path, duration, fps,
    resolution}``; ``unique_id`` is the address to pass as ``clip_id``.

    Args:
        bin_path: Bin name/path, or empty for current bin.
        folder_id: Bin unique id (preferred).
    """
    _, _, mp = _boilerplate()
    if bin_path or folder_id:
        folder = _resolve_bin(mp, bin_path, folder_id, allow_root=True)
    else:
        folder = mp.GetCurrentFolder() or mp.GetRootFolder()
    path = _bin_path(mp, folder)
    rows = []
    for clip in folder.GetClipList() or []:
        props = compat.get_clip_property(clip)
        row = clip_row(path, clip, props)
        row["duration"] = props.get("Duration", "")
        row["fps"] = props.get("FPS", "")
        row["resolution"] = (
            f"{props.get('Resolution Width', '')}x{props.get('Resolution Height', '')}"
            if props.get("Resolution Width")
            else props.get("Resolution", "")
        )
        rows.append(row)
    return json.dumps(
        {
            "bin": folder.GetName(),
            "bin_path": path,
            "folder_id": folder.GetUniqueId(),
            "clips": rows,
            "count": len(rows),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_search_clips(
    query: str, bin_path: str = "", folder_id: str = "", limit: int = 50
) -> str:
    """Search for clips by name substring (case-insensitive), including sub-bins.

    One row per clip: same-name clips in different bins are different clips.
    ``limit`` caps the rows returned; when more clips match, ``truncated`` is
    true and ``total`` is the full match count.

    Args:
        query: Search string to match against clip names.
        bin_path: Optionally limit the search to a bin (and its sub-bins).
        folder_id: Bin unique id (preferred).
        limit: Maximum rows to return (default 50).
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise InvalidAddress("limit must be a positive integer")
    _, _, mp = _boilerplate()
    if bin_path or folder_id:
        folder = _resolve_bin(mp, bin_path, folder_id, allow_root=True)
        prefix = _bin_path(mp, folder).rpartition("/")[0]
    else:
        folder, prefix = mp.GetRootFolder(), ""
    needle = query.lower()
    matches, total = [], 0
    for path, clip in _walk_with_prefix(folder, prefix):
        if needle in (clip.GetName() or "").lower():
            total += 1
            if len(matches) < limit:
                matches.append(clip_row(path, clip))
    return json.dumps(
        {"query": query, "total": total, "truncated": total > len(matches), "matches": matches},
        indent=2,
    )


def _walk_with_prefix(folder, prefix: str):
    """``addressing.walk_clips`` with the path of the folder's parent prepended."""
    for path, clip in addressing.walk_clips(folder):
        yield (f"{prefix}/{path}" if prefix else path), clip


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_info(clip_name: str = "", clip_id: str = "") -> str:
    """Get all properties and metadata for a media pool clip.

    Besides the full ``properties`` and ``metadata`` dicts this returns, parsed:
    ``fps`` (float from the ``FPS`` property; never assume 24), ``start_tc``
    (``Start TC``) and ``audio_sample_rate`` (``Sample Rate``).  For an audio
    clip, source frames count in the media's own sample/frame rate, not the
    timeline's (a WAV freezes the project frame rate at import).

    Args:
        clip_name: Clip name (with or without extension); ambiguous names are an error.
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    props = compat.get_clip_property(clip)
    rate = props.get("Sample Rate")
    try:
        rate = int(float(rate)) if rate not in (None, "") else None
    except (TypeError, ValueError):
        rate = None
    return json.dumps(
        {
            "name": clip.GetName(),
            "unique_id": clip.GetUniqueId(),
            "media_id": clip.GetMediaId(),
            "fps": _fps_of(props),
            "start_tc": props.get("Start TC") or None,
            "audio_sample_rate": rate,
            "properties": _ser(props),
            "metadata": _ser(clip.GetMetadata() or {}),
        },
        indent=2,
    )


def _metadata_mapping(key, value, metadata) -> dict:
    mapping: dict = {}
    if metadata is not None:
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError as exc:
                raise InvalidAddress(f"metadata is a string but not valid JSON: {exc}") from exc
        if not isinstance(metadata, dict):
            raise InvalidAddress(f"metadata must be an object, got {type(metadata).__name__}")
        mapping.update(metadata)
    if key:
        mapping[key] = value
    if not mapping:
        raise InvalidAddress("give key and value, or a metadata object")
    for k, v in mapping.items():
        if not isinstance(k, str) or isinstance(v, dict | list):
            raise InvalidAddress(f"metadata key {k!r}: the value must be a string or a number")
        mapping[k] = v if isinstance(v, str) else str(v)
    return mapping


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_metadata(
    clip_name: str = "",
    key: str = "",
    value: str = "",
    clip_id: str = "",
    metadata: dict | None = None,
) -> str:
    """Set metadata fields on a media pool clip and read them back.

    Send one field with ``key``/``value`` or several with ``metadata``
    (``{"Scene": "1", "Comments": "Interview"}``).  Returns ``{requested,
    readback, verified}``; a field that Resolve accepted but did not keep is an
    error.  ``Reel Name`` is dropped while the project derives reel names
    automatically (General Options > "Assist using reel names from the:").

    Args:
        clip_name: Clip name (ambiguous names are an error).
        key: Metadata key (e.g. 'Description', 'Comments', 'Keywords').
        value: Value to set.
        clip_id: Clip unique id (preferred).
        metadata: Several fields at once, as an object.
    """
    mapping = _metadata_mapping(key, value, metadata)
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    result = apply_metadata_checked(clip, mapping)
    if not result["verified"]:
        raise WriteNotApplied(
            f"metadata not applied on {clip.GetName()!r}: {json.dumps(result)}",
            remediation=result.get("hint", ""),
        )
    result["unique_id"] = clip.GetUniqueId()
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_property(
    clip_name: str = "", key: str = "", value: str = "", clip_id: str = ""
) -> str:
    """Set a property on a media pool clip and read it back.

    Returns ``{requested, readback, verified}``.  ``verified`` is null when the
    property cannot be read back; a readback that differs is an error.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        key: Property key (e.g. 'Clip Color', 'Reel Name', 'PAR').
        value: Property value.
        clip_id: Clip unique id (preferred).
    """
    if not key:
        raise InvalidAddress("key is required")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    outcome = readback.verify_by_readback(
        lambda: clip.SetClipProperty(key, value),
        lambda: compat.get_clip_property(clip).get(key),
        value,
        compare=lambda want, got: _same(want, got),
    )
    result = {
        "unique_id": clip.GetUniqueId(),
        "requested": {key: value},
        "readback": {key: outcome["readback"]},
        "verified": outcome["verified"],
    }
    if _not_applied(outcome):
        raise WriteNotApplied(
            f"property not applied on {clip.GetName()!r}: {json.dumps(result)}",
            remediation=REEL_NAME_HINT if key == "Reel Name" else "",
        )
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_import_media(file_paths: list[str], bin_path: str = "", folder_id: str = "") -> str:
    """Import media files into the media pool.

    Every path is checked first; a missing one is named in ``missing`` and not
    sent.  The files go into the target bin (the current bin when none is
    given), the current bin is put back afterwards, and each imported item's
    parent bin is checked.  Returns ``{requested, imported, missing, items,
    bin}``; folder paths are accepted and then only ``imported`` and
    ``missing`` are meaningful.

    Args:
        file_paths: List of absolute file paths to import.
        bin_path: Target bin path. Uses current bin if empty.
        folder_id: Target bin unique id (preferred).
    """
    _, _, mp = _boilerplate()
    target = (
        _resolve_bin(mp, bin_path, folder_id, allow_root=True) if (bin_path or folder_id) else None
    )
    result = checked_import(mp, file_paths, target)
    if not result["imported"]:
        raise WriteNotApplied(
            f"Resolve imported nothing from {len(file_paths)} path(s); check formats. "
            f"missing={json.dumps(result['missing'])}"
        )
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_clips(
    clip_names: list[str] | None = None, clip_ids: list[str] | None = None
) -> str:
    """Delete clips from the media pool by id or name.

    Every reference is resolved first (one miss or ambiguity fails the whole
    call before Resolve is touched).  Returns the name and id of each clip
    removed, confirmed by a re-read of the pool.

    Args:
        clip_names: Clip names (ambiguous names are an error).
        clip_ids: Clip unique ids (preferred).
    """
    _, _, mp = _boilerplate()
    clips = _resolve_clips(mp, clip_ids, clip_names)
    removed = [{"name": c.GetName(), "unique_id": c.GetUniqueId()} for c in clips]
    result = mp.DeleteClips(clips)
    pool_ids = {c.GetUniqueId() for _, c in addressing.walk_clips(mp.GetRootFolder())}
    left = [r for r in removed if r["unique_id"] in pool_ids]
    if left:
        raise WriteNotApplied(
            f"DeleteClips returned {result!r} but {len(left)} clip(s) are still in the pool: {left}"
        )
    return json.dumps({"deleted": removed, "verified": True}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_move_clips(
    clip_names: list[str] | None = None,
    target_bin: str = "",
    clip_ids: list[str] | None = None,
    target_id: str = "",
) -> str:
    """Move clips to a different bin.

    Args:
        clip_names: Clip names to move (ambiguous names are an error).
        target_bin: Destination bin name/path.
        clip_ids: Clip unique ids to move (preferred).
        target_id: Destination bin unique id (preferred).
    """
    _, _, mp = _boilerplate()
    target = _resolve_bin(mp, target_bin, target_id, allow_root=True)
    clips = _resolve_clips(mp, clip_ids, clip_names)
    target_path = _bin_path(mp, target)
    result = mp.MoveClips(clips, target)
    where = {c.GetUniqueId(): p for p, c in addressing.walk_clips(mp.GetRootFolder())}
    moved = [
        {
            "name": c.GetName(),
            "unique_id": c.GetUniqueId(),
            "in_target": where.get(c.GetUniqueId()) == target_path,
        }
        for c in clips
    ]
    if not all(m["in_target"] for m in moved):
        raise WriteNotApplied(f"MoveClips returned {result!r} but read-back says {moved}")
    return json.dumps({"target": target_path, "moved": moved, "verified": True}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_color(clip_name: str = "", color: str = "", clip_id: str = "") -> str:
    """Set the clip color label on a media pool clip and read it back.

    Clip colours are the 16 below, not the marker palette.  Resolve returns
    True for a valid name on generators and titles without keeping it; a
    readback that differs is an error.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        color: Color name (Orange, Apricot, Yellow, Lime, Olive, Green, Teal,
               Navy, Blue, Purple, Violet, Pink, Tan, Beige, Brown, Chocolate).
        clip_id: Clip unique id (preferred).
    """
    if color not in CLIP_COLORS:
        extra = (
            f" '{color}' is a marker colour, not a clip colour." if color in MARKER_COLORS else ""
        )
        raise InvalidAddress(
            f"Invalid clip color '{color}'.{extra} Valid: {', '.join(sorted(CLIP_COLORS))}"
        )
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    outcome = readback.set_clip_color_checked(clip, color)
    if _not_applied(outcome):
        raise WriteNotApplied(
            f"clip color not applied on {clip.GetName()!r}: wanted {color!r}, read "
            f"{outcome['readback']!r}",
            remediation="Generators and titles accept SetClipColor without keeping it.",
        )
    outcome.pop("write_result", None)
    outcome["unique_id"] = clip.GetUniqueId()
    return json.dumps(outcome, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_clear_clip_color(clip_name: str = "", clip_id: str = "") -> str:
    """Clear the clip color label from a media pool clip and read it back.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    outcome = readback.verify_by_readback(lambda: clip.ClearClipColor(), clip.GetClipColor, "")
    if _not_applied(outcome):
        raise WriteNotApplied(
            f"clip color not cleared on {clip.GetName()!r}: read {outcome['readback']!r}"
        )
    return json.dumps(
        {
            "unique_id": clip.GetUniqueId(),
            "readback": outcome["readback"],
            "verified": outcome["verified"],
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Relink, proxies, replace (before-and-after record, L2-R-007)
# ---------------------------------------------------------------------------


def _media_paths(clip) -> dict:
    props = compat.get_clip_property(clip)
    return {
        "file_path": props.get("File Path") or "",
        "proxy_path": props.get("Proxy Media Path") or "",
        "online_status": props.get("Online Status") or "",
    }


def _records(clips, before, judge) -> list[dict]:
    """``[{unique_id, name, before, after, verified}]``; ``judge(before, after)`` decides."""
    out = []
    for clip in clips:
        uid = clip.GetUniqueId()
        after = _media_paths(clip)
        out.append(
            {
                "unique_id": uid,
                "name": clip.GetName(),
                "before": before[uid],
                "after": after,
                "verified": bool(judge(before[uid], after)),
            }
        )
    return out


def _require_applied(what: str, result, records: list[dict]) -> None:
    if not any(r["verified"] for r in records):
        raise WriteNotApplied(
            f"{what} returned {result!r} but no clip changed as asked: {json.dumps(records)}"
        )


def _absolute_file(path: str, label: str) -> str:
    if not isinstance(path, str) or not os.path.isabs(path):
        raise InvalidAddress(f"{label} must be an absolute path, got {path!r}")
    if not os.path.isfile(path):
        raise AddressNotFound(f"{label} does not exist: {path}", unresolved=[path])
    return path


@mcp.tool
@safe_resolve_call
def cutmaster_relink_clips(
    clip_names: list[str] | None = None,
    new_path: str = "",
    clip_ids: list[str] | None = None,
) -> str:
    """Relink clips to media found in a folder.

    ``MediaPool.RelinkClips(clips, folderPath)`` "updates the folder location of
    specified media pool clips", so ``new_path`` must be an existing directory.
    Resolve keeps no record of the old path; this returns ``[{unique_id, name,
    before, after, verified}]`` (file path, proxy path, online status) so the
    caller holds the undo information.

    Args:
        clip_names: Clip names (ambiguous names are an error).
        new_path: Existing folder that now holds the media files.
        clip_ids: Clip unique ids (preferred).
    """
    if not isinstance(new_path, str) or not os.path.isdir(new_path):
        raise InvalidAddress(f"new_path must be an existing directory, got {new_path!r}")
    _, _, mp = _boilerplate()
    clips = _resolve_clips(mp, clip_ids, clip_names)
    before = {c.GetUniqueId(): _media_paths(c) for c in clips}
    result = mp.RelinkClips(clips, new_path)
    records = _records(
        clips,
        before,
        lambda b, a: bool(a["file_path"]) and _paths.is_within(a["file_path"], new_path),
    )
    _require_applied("RelinkClips", result, records)
    return json.dumps({"relinked": records}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_unlink_clips(
    clip_names: list[str] | None = None, clip_ids: list[str] | None = None
) -> str:
    """Unlink clips from their media files (make offline).

    Every timeline use of the clip goes offline.  Returns the before-and-after
    file path and online status of each clip so the old path is on record.

    Args:
        clip_names: Clip names (ambiguous names are an error).
        clip_ids: Clip unique ids (preferred).
    """
    _, _, mp = _boilerplate()
    clips = _resolve_clips(mp, clip_ids, clip_names)
    before = {c.GetUniqueId(): _media_paths(c) for c in clips}
    result = mp.UnlinkClips(clips)
    records = _records(
        clips,
        before,
        lambda b, a: a["file_path"] != b["file_path"] or a["online_status"].lower() == "offline",
    )
    _require_applied("UnlinkClips", result, records)
    return json.dumps({"unlinked": records}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_link_proxy_media(clip_name: str = "", proxy_path: str = "", clip_id: str = "") -> str:
    """Link proxy media to a clip.

    Resolve can link and unlink proxies but cannot generate them.  Returns the
    before-and-after ``Proxy Media Path``.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        proxy_path: Absolute path to the proxy media file.
        clip_id: Clip unique id (preferred).
    """
    _absolute_file(proxy_path, "proxy_path")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    before = {clip.GetUniqueId(): _media_paths(clip)}
    result = clip.LinkProxyMedia(proxy_path)
    records = _records(
        [clip],
        before,
        lambda b, a: os.path.normpath(a["proxy_path"] or "?") == os.path.normpath(proxy_path),
    )
    _require_applied("LinkProxyMedia", result, records)
    return json.dumps({"linked": records[0]}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_unlink_proxy_media(clip_name: str = "", clip_id: str = "") -> str:
    """Unlink proxy media from a clip; returns the before-and-after proxy path.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    before = {clip.GetUniqueId(): _media_paths(clip)}
    result = clip.UnlinkProxyMedia()
    records = _records([clip], before, lambda b, a: not a["proxy_path"])
    _require_applied("UnlinkProxyMedia", result, records)
    return json.dumps({"unlinked": records[0]}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_replace_clip(clip_name: str = "", new_path: str = "", clip_id: str = "") -> str:
    """Replace a clip's media with a different file.

    ``MediaPoolItem.ReplaceClip`` "replaces the underlying asset and metadata"
    of the item with the file at an absolute path; every timeline use of the
    clip changes.  Returns the before-and-after file path.  This does not
    refresh Resolve's playback cache of a file re-rendered in place.

    Args:
        clip_name: Clip name to replace (ambiguous names are an error).
        new_path: Absolute path to the replacement media file.
        clip_id: Clip unique id (preferred).
    """
    _absolute_file(new_path, "new_path")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    before = {clip.GetUniqueId(): _media_paths(clip)}
    result = clip.ReplaceClip(new_path)
    records = _records(
        [clip],
        before,
        lambda b, a: os.path.normpath(a["file_path"] or "?") == os.path.normpath(new_path),
    )
    _require_applied("ReplaceClip", result, records)
    return json.dumps({"replaced": records[0]}, indent=2)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _csv_rows(path: str) -> int:
    """Data rows in the file Resolve wrote.  Resolve writes UTF-16 with a byte-order mark."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    records = [r for r in csv.reader(text.splitlines()) if any(cell.strip() for cell in r)]
    return max(0, len(records) - 1)


@mcp.tool
@safe_resolve_call
def cutmaster_export_metadata(
    path: str,
    clip_names: list[str] | None = None,
    clip_ids: list[str] | None = None,
    all_clips: bool = False,
) -> str:
    """Export media pool metadata to a CSV file.

    Name specific clips with ``clip_ids`` or ``clip_names``, or pass
    ``all_clips=True`` to export every clip (``ExportMetadata`` with no clip
    list).  An empty list is refused rather than treated as "all".  The path is
    moved out of the temp folders Resolve cannot write to, and the file is
    checked afterwards: the result carries its path and row count.

    Args:
        path: Output CSV file path.
        clip_names: Clip names (ambiguous names are an error).
        clip_ids: Clip unique ids (preferred).
        all_clips: Export the whole pool.
    """
    if not isinstance(path, str) or not path.strip():
        raise InvalidAddress("path must be a non-empty string")
    _, _, mp = _boilerplate()
    clips = None
    if all_clips:
        if clip_ids or clip_names:
            raise InvalidAddress("give all_clips=True or clip references, not both")
    else:
        clips = _resolve_clips(mp, clip_ids, clip_names)
    full = os.path.abspath(os.path.expanduser(path))
    safe_dir, note = resolve_safe_dir_ex(os.path.dirname(full))
    target = os.path.join(safe_dir, os.path.basename(full))
    try:
        target = _paths.confine_output_path(target)
    except _paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    os.makedirs(os.path.dirname(target), exist_ok=True)
    before = os.stat(target).st_mtime_ns if os.path.exists(target) else None
    result = mp.ExportMetadata(target, clips) if clips is not None else mp.ExportMetadata(target)
    exists = os.path.isfile(target) and os.path.getsize(target) > 0
    fresh = before is None or os.stat(target).st_mtime_ns != before
    if not exists or not (fresh or result):
        raise WriteNotApplied(
            f"ExportMetadata returned {result!r} but no new file with content is at {target}"
        )
    rows = _csv_rows(target)
    return json.dumps({"path": target, "rows": rows, "note": note}, indent=2)
