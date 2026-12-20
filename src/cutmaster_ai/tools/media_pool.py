"""Media pool tools — bins, clips, import, metadata, search, and organisation.

Addressing (L2-R-001): every clip tool takes ``clip_id`` (the clip's
``GetUniqueId()``) or ``clip_ids`` first; a name, stem or file path is accepted
as a convenience and a name that matches more than one clip is an error that
lists each candidate as ``{name, unique_id, bin_path, file_path}``.  Bins take
``folder_id`` or a ``/`` path (``Master/Footage/Day1`` and ``Footage/Day1`` are
the same bin).  A plural call resolves every reference before Resolve is
touched and fails whole when one is missing.

The module also holds helpers that other L2 files import so the rule exists
once: :func:`checked_import`, :func:`ensure_bin_path`, :func:`run_status_job`
(start a non-blocking call and poll it), :func:`read_status_job` (``status_only``),
:func:`run_as_job` (``background``), :func:`create_multicam_clips` and
:func:`refresh_clips` (AP-8: a re-rendered file is imported under a new version name).
"""

import csv
import json
import os
import re
import shutil
import tempfile

from .. import addressing, compat, context, readback, resolve_gate
from ..config import mcp
from ..constants import CLIP_COLORS, MARKER_COLORS
from ..errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    OutputPathRefused,
    ResolveBusy,
    ResolveVersionTooOld,
    WriteNotApplied,
    _requires_method,
    api_has,
    compare_builds,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser, known_build_string, resolve_safe_dir_ex
from ..safety.destructive import register_destructive
from ..utils import jobs, jobwait, proc, visual_index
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


def _build_below(floor: str) -> bool:
    """True only when the connected build is known and older than ``floor`` (never connects)."""
    version = known_build_string()
    return bool(version) and compare_builds(version, floor) < 0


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


def _selected_clips(mp) -> list:
    """The clips selected in the media pool (``GetSelectedClips``), one entry per clip."""
    unique, seen = [], set()
    for clip in mp.GetSelectedClips() or []:
        uid = clip.GetUniqueId()
        if uid not in seen:
            seen.add(uid)
            unique.append(clip)
    return unique


def _resolve_clips(mp, clip_ids=None, clip_names=None, selected: bool = False) -> list:
    """All-or-nothing clips for ids and names; nothing reaches Resolve on a miss.

    ``selected=True`` means the clips selected in the media pool instead of references.
    """
    if selected:
        if clip_ids or clip_names:
            raise InvalidAddress("give selected=True or clip references, not both")
        clips = _selected_clips(mp)
        if not clips:
            raise InvalidAddress("selected=True but no clips are selected in the media pool")
        return clips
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


def bin_path_of(mp, obj) -> str:
    """``Master/...`` path of a pool item or a bin, by walking up ``GetParentFolder`` (21.1.2+).

    Below 21.1.2, or when the parent link is missing, the existing downward walk
    answers.  The format is the one ``cutmaster_list_bins`` prints.
    """
    folder = obj if api_has(obj, "GetClipList") else None
    if folder is None and api_has(obj, "GetParentFolder"):
        folder = obj.GetParentFolder()
    if folder is not None and api_has(folder, "GetParentFolder"):
        names, cur = [], folder
        while cur is not None and len(names) < 64:
            names.append(cur.GetName() or "")
            cur = cur.GetParentFolder()
        return "/".join(reversed(names))
    if folder is not None:
        return _bin_path(mp, folder)
    uid = obj.GetUniqueId()
    return next(
        (
            path
            for path, clip in addressing.walk_clips(mp.GetRootFolder())
            if clip.GetUniqueId() == uid
        ),
        "",
    )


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


_FRAME_PATTERN = re.compile(r"%0?\d*d")


def _sequence_rows(sequences) -> tuple[list[dict], list[str]]:
    """``ImportClipInfo`` rows for image sequences, and the first/last frames that are missing.

    A sequence is ``{pattern, start, end}``; ``pattern`` carries a ``%0Nd`` frame number
    (``/media/frame_%04d.dpx``).  A sequence whose first or last frame is missing is not sent.
    """
    rows, missing = [], []
    for i, seq in enumerate(sequences or []):
        if not isinstance(seq, dict):
            raise InvalidAddress(f"sequences[{i}] must be an object {{pattern, start, end}}")
        pattern, start, end = seq.get("pattern"), seq.get("start"), seq.get("end")
        if not isinstance(pattern, str) or not _FRAME_PATTERN.search(pattern):
            raise InvalidAddress(
                f"sequences[{i}].pattern needs a %0Nd frame number, got {pattern!r}"
            )
        for label, value in (("start", start), ("end", end)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise InvalidAddress(f"sequences[{i}].{label} must be a whole number >= 0")
        if end < start:
            raise InvalidAddress(f"sequences[{i}]: end {end} is before start {start}")
        frames = [
            _FRAME_PATTERN.sub(lambda m, n=n: m.group(0) % n, pattern, count=1)
            for n in (start, end)
        ]
        absent = [f for f in frames if not os.path.exists(f)]
        missing.extend(absent)
        if not absent:
            rows.append({"FilePath": pattern, "StartIndex": start, "EndIndex": end})
    return rows, missing


def checked_import(mp, paths, target=None, sequences=None) -> dict:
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
    if paths is None and sequences:
        paths = []
    if isinstance(paths, str) or not isinstance(paths, list | tuple) or not (paths or sequences):
        raise InvalidAddress("give file_paths (a non-empty list of absolute paths) or sequences")
    for p in paths:
        if not isinstance(p, str) or not p:
            raise InvalidAddress(f"path must be a non-empty string, got {p!r}")
    existing = [p for p in paths if os.path.exists(p)]
    missing = [p for p in paths if not os.path.exists(p)]
    seq_rows, seq_missing = _sequence_rows(sequences)
    missing += seq_missing
    requested = len(paths) + len(sequences or [])
    if not existing and not seq_rows:
        raise AddressNotFound(
            f"none of the {requested} path(s) exist: {missing}", unresolved=missing
        )

    with context.restoring_folder(mp):
        if target is not None:
            _set_current_folder_checked(mp, target)
        dest = mp.GetCurrentFolder()
        items = list(compat.import_media(mp, existing) or []) if existing else []
        if seq_rows:  # the dict form is the one that takes StartIndex/EndIndex (21.2.1.7)
            items += list(compat.import_media(mp, seq_rows) or [])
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
        "requested": requested,
        "imported": len(items),
        "missing": missing,
        "items": rows,
        "bin": _bin_path(mp, dest) if dest else None,
    }
    if misplaced:
        result["misplaced"] = misplaced
    if not any(os.path.isdir(p) for p in existing) and len(items) < len(existing) + len(seq_rows):
        result["not_imported"] = len(existing) + len(seq_rows) - len(items)
        landed = {
            os.path.normpath(compat.get_clip_property(c).get("File Path") or "?") for c in items
        }
        result["not_imported_files"] = [p for p in existing if os.path.normpath(p) not in landed]
    return result


def apply_metadata_checked(clip, metadata: dict, third_party: bool = False) -> dict:
    """``SetMetadata({...})`` then read every key back: ``{requested, readback, verified, ...}``.

    ``third_party=True`` writes and reads the third-party metadata instead.
    """
    if third_party:
        write = compat.set_third_party_metadata(clip, metadata)
        current = clip.GetThirdPartyMetadata() or {}
    else:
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
    query: str,
    bin_path: str = "",
    folder_id: str = "",
    limit: int = 50,
    content: bool = False,
) -> str:
    """Search for clips by name substring (case-insensitive), or by what is in them, including sub-bins.

    One row per clip: same-name clips in different bins are different clips.
    ``limit`` caps the rows returned; when more clips match, ``truncated`` is
    true and ``total`` is the full match count.

    ``content=True`` searches the pictures instead of the names, fully offline: the
    query is a sentence ("a phone on a shelf") scored against frames already indexed
    by ``cutmaster_index_clips`` (run that first; nothing here sends a frame
    anywhere). Rows are ranked best first, and each adds ``score`` (0..1, SigLIP's
    own probability, so most good matches sit well under 0.5; the order is what
    counts; SigLIP only: other models give ``cosine``, compare within one result
    only, see ``score_kind``), ``frame_time`` (seconds into the file) and ``frame``
    (file frame) of the best-matching frame, ``frame_path`` (a JPEG you can look
    at), ``caption`` and, when the index was captioned with a Qwen3.5 model,
    ``description`` and ``shot``. Use a small ``limit`` (5 to 10): every indexed
    clip is scored, so the tail is noise. Only the active index is searched:
    ``unindexed`` counts online clips it cannot search (``indexed_other_models``: how many sit
    under another model), ``offline`` those with no file on disk. ``licence`` names the model.

    Args:
        query: Search string to match against clip names, or a sentence when content is true.
        bin_path: Optionally limit the search to a bin (and its sub-bins).
        folder_id: Bin unique id (preferred).
        limit: Maximum rows to return (default 50).
        content: Search frame content through the local index instead of names.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise InvalidAddress("limit must be a positive integer")
    _, _, mp = _boilerplate()
    if bin_path or folder_id:
        folder = _resolve_bin(mp, bin_path, folder_id, allow_root=True)
        prefix = _bin_path(mp, folder).rpartition("/")[0]
    else:
        folder, prefix = mp.GetRootFolder(), ""
    if content:
        return json.dumps(
            _search_by_content(query, list(_walk_with_prefix(folder, prefix)), limit), indent=2
        )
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


def _search_by_content(query: str, clips: list, limit: int) -> dict:
    """Rank the indexed clips among ``clips`` (``(bin_path, clip)``) against a sentence."""
    vi = visual_index
    video = []
    for path, clip in clips:
        props = compat.get_clip_property(clip)
        if "Video" in (props.get("Type") or "") or props.get("Type") == "Still":
            video.append((path, clip, props))
    if not video:
        raise AddressNotFound(
            "the scope has no video clips (audio, timelines and compound clips have no frames to search)"
        )
    model = vi.active_model()
    if model is None:
        raise vi.IndexNotBuilt("no clip has been indexed on this machine yet")
    status = vi.status()
    if not status["available"]:
        raise vi.VisualIndexUnavailable.missing(status["missing"])
    entries, rows_by_path, missing = [], {}, []
    for path, clip, props in video:
        file_path = props.get("File Path") or ""
        entry = vi.lookup(file_path, model) if file_path else None
        if entry is None:
            missing.append(file_path)
            continue
        entries.append(entry)
        rows_by_path.setdefault(entry.path, []).append(clip_row(path, clip, props))
    offline, online_missing = vi.split_offline(missing)
    unindexed = len(online_missing)
    elsewhere = vi.indexed_elsewhere(online_missing, model)
    if not entries:
        vi.raise_nothing_to_search(model, unindexed, offline, elsewhere)
    # The Resolve reads are done: let go of the call gate while the model loads and embeds.
    with resolve_gate.released(strict=False), vi.borrow_embedder(model) as embedder:
        ranked = vi.search_entries(query, entries, embedder)
    matches = []
    for hit in ranked[:limit]:
        row = dict(rows_by_path[hit["path"]].pop(0))
        row.update({k: v for k, v in hit.items() if k != "path"})
        matches.append(row)
    return {
        "query": query,
        "mode": "content",
        "model": model,
        "licence": vi.licence_of(model),
        **vi.ranked_index(entries),  # the revision and space of what was ranked
        "score_kind": "probability" if getattr(embedder, "calibrated", False) else "cosine",
        "total": len(ranked),
        "truncated": len(ranked) > len(matches),
        "indexed": len(entries),
        "unindexed": unindexed,
        "offline": offline,
        "indexed_other_models": elsewhere,
        **vi.recovery_fields(model),
        **({"note": vi.elsewhere_note(elsewhere, model)} if elsewhere else {}),
        "matches": matches,
    }


def _walk_with_prefix(folder, prefix: str):
    """``addressing.walk_clips`` with the path of the folder's parent prepended."""
    for path, clip in addressing.walk_clips(folder):
        yield (f"{prefix}/{path}" if prefix else path), clip


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_info(
    clip_name: str = "",
    clip_id: str = "",
    properties: list[str] | None = None,
    metadata: list[str] | None = None,
    skip_empty: bool = True,
) -> str:
    """Get properties and metadata for a media pool clip.

    Besides the full ``properties`` and ``metadata`` dicts this returns, parsed:
    ``fps`` (float from the ``FPS`` property; never assume 24), ``start_tc``
    (``Start TC``) and ``audio_sample_rate`` (``Sample Rate``).  For an audio
    clip, source frames count in the media's own sample/frame rate, not the
    timeline's (a WAV freezes the project frame rate at import).

    Args:
        clip_name: Clip name (with or without extension); ambiguous names are an error.
        clip_id: Clip unique id (preferred).
        properties: Only these property keys (a missing key maps to null).
        metadata: Only these metadata keys (a missing key maps to null).
        skip_empty: Leave out empty properties (Resolve 21.2.1+; ignored below).
    """
    for label, keys in (("properties", properties), ("metadata", metadata)):
        if keys is not None and (isinstance(keys, str) or not isinstance(keys, list | tuple)):
            raise InvalidAddress(f"{label} must be a list of key names")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    props = compat.get_clip_property(
        clip,
        skip_empty=bool(skip_empty) and properties is None and not _build_below("21.2.1"),
    )
    md = clip.GetMetadata() or {}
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
            "properties": _ser(
                props if properties is None else {k: props.get(k) for k in properties}
            ),
            "metadata": _ser(md if metadata is None else {k: md.get(k) for k in metadata}),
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
def cutmaster_import_media(
    file_paths: list[str] | None = None,
    bin_path: str = "",
    folder_id: str = "",
    sequences: list[dict] | None = None,
) -> str:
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
        sequences: Image sequences ``[{pattern, start, end}]``; ``pattern`` has a ``%0Nd`` frame
            number (``/media/f_%04d.png``).  The first and last frame must exist.  Each imports
            as one item unless Resolve's "Show Individual Frames" is on.
    """
    _, _, mp = _boilerplate()
    target = (
        _resolve_bin(mp, bin_path, folder_id, allow_root=True) if (bin_path or folder_id) else None
    )
    result = checked_import(mp, file_paths, target, sequences)
    if not result["imported"]:
        raise WriteNotApplied(
            f"Resolve imported nothing from {result['requested']} path(s); check formats. "
            f"missing={json.dumps(result['missing'])}"
        )
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_clips(
    clip_names: list[str] | None = None,
    clip_ids: list[str] | None = None,
    selected: bool = False,
) -> str:
    """Delete clips from the media pool by id or name.

    Every reference is resolved first (one miss or ambiguity fails the whole
    call before Resolve is touched).  Returns the name and id of each clip
    removed, confirmed by a re-read of the pool.

    Args:
        clip_names: Clip names (ambiguous names are an error).
        clip_ids: Clip unique ids (preferred).
        selected: Use the clips selected in the media pool instead.
    """
    _, _, mp = _boilerplate()
    clips = _resolve_clips(mp, clip_ids, clip_names, selected)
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
    selected: bool = False,
) -> str:
    """Move clips to a different bin.

    Args:
        clip_names: Clip names to move (ambiguous names are an error).
        target_bin: Destination bin name/path.
        clip_ids: Clip unique ids to move (preferred).
        target_id: Destination bin unique id (preferred).
        selected: Move the clips selected in the media pool instead.
    """
    _, _, mp = _boilerplate()
    target = _resolve_bin(mp, target_bin, target_id, allow_root=True)
    clips = _resolve_clips(mp, clip_ids, clip_names, selected)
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
    selected: bool = False,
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
        selected: Relink the clips selected in the media pool instead.
    """
    if not isinstance(new_path, str) or not os.path.isdir(new_path):
        raise InvalidAddress(f"new_path must be an existing directory, got {new_path!r}")
    _, _, mp = _boilerplate()
    clips = _resolve_clips(mp, clip_ids, clip_names, selected)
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
    clip_names: list[str] | None = None,
    clip_ids: list[str] | None = None,
    selected: bool = False,
) -> str:
    """Unlink clips from their media files (make offline).

    Every timeline use of the clip goes offline.  Returns the before-and-after
    file path and online status of each clip so the old path is on record.

    Args:
        clip_names: Clip names (ambiguous names are an error).
        clip_ids: Clip unique ids (preferred).
        selected: Unlink the clips selected in the media pool instead.
    """
    _, _, mp = _boilerplate()
    clips = _resolve_clips(mp, clip_ids, clip_names, selected)
    before = {c.GetUniqueId(): _media_paths(c) for c in clips}
    result = mp.UnlinkClips(clips)
    records = _records(
        clips,
        before,
        lambda b, a: a["file_path"] != b["file_path"] or a["online_status"].lower() == "offline",
    )
    _require_applied("UnlinkClips", result, records)
    return json.dumps({"unlinked": records}, indent=2)


def _ffprobe(path: str) -> dict | None:
    """Size, frame rate, frame count and audio rate of a media file (None when ffprobe is missing)."""
    tool = proc.find_tool("ffprobe")
    if not tool:
        return None
    res = proc.safe_run([tool, "-v", "error", "-show_streams", "-of", "json", path], timeout=30)
    try:
        streams = json.loads(res.stdout or "{}").get("streams", [])
    except json.JSONDecodeError:
        return None
    out: dict = {}
    for st in streams:
        if st.get("codec_type") == "video" and "width" not in out:
            num, _, den = str(st.get("r_frame_rate", "0/1")).partition("/")
            fps = float(num) / float(den or 1) if float(den or 1) else 0.0
            out.update(
                width=st.get("width"),
                height=st.get("height"),
                fps=fps,
                frames=int(st["nb_frames"]) if str(st.get("nb_frames", "")).isdigit() else None,
            )
        elif st.get("codec_type") == "audio" and "sample_rate" not in out:
            out["sample_rate"] = int(st["sample_rate"]) if st.get("sample_rate") else None
    return out


def _proxy_checks(clip, proxy: dict) -> list[dict]:
    """Compare a proxy with its clip: aspect (not size), frame rate, frame count, sample rate."""
    props = compat.get_clip_property(clip)
    checks = []

    def add(name, clip_value, proxy_value, ok, note=""):
        checks.append(
            {"check": name, "clip": clip_value, "proxy": proxy_value, "ok": ok, "note": note}
        )

    m = re.match(r"^(\d+)x(\d+)$", str(props.get("Resolution") or ""))
    if m and proxy.get("width") and proxy.get("height"):
        cw, ch = int(m.group(1)), int(m.group(2))
        pw, ph = proxy["width"], proxy["height"]
        add(
            "aspect",
            f"{cw}x{ch}",
            f"{pw}x{ph}",
            abs(cw / ch - pw / ph) < 0.01,
            "a smaller proxy with the same aspect is fine",
        )
    fps = _fps_of(props)
    if fps and proxy.get("fps"):
        add("frame_rate", fps, round(proxy["fps"], 3), abs(fps - proxy["fps"]) < 0.01)
    try:
        frames = int(props.get("Frames"))
    except (TypeError, ValueError):
        frames = None
    if frames is not None and proxy.get("frames") is not None:
        add("frame_count", frames, proxy["frames"], frames == proxy["frames"])
    rate = props.get("Sample Rate")
    if rate and proxy.get("sample_rate"):
        add(
            "sample_rate",
            int(float(rate)),
            proxy["sample_rate"],
            int(float(rate)) == proxy["sample_rate"],
        )
    return checks


@mcp.tool
@safe_resolve_call
def cutmaster_link_proxy_media(
    clip_name: str = "",
    proxy_path: str = "",
    clip_id: str = "",
    check: bool = True,
    require_compatible: bool = False,
) -> str:
    """Link proxy media to a clip.

    Resolve can link and unlink proxies but cannot generate them.  It refused a 30 fps proxy for a
    24 fps clip on 21.2.1.7 (False) but the research reports proxies with the wrong frame count or
    sample rate linking and then rendering wrong.
    With ``check`` the proxy is read with ffprobe first and compared with the clip: aspect (a
    smaller same-aspect proxy is compatible), frame rate, frame count, sample rate.  Differences
    come back in ``warnings``; ``require_compatible`` refuses instead.  Returns the
    before-and-after ``Proxy Media Path``, read back.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        proxy_path: Absolute path to the proxy media file.
        clip_id: Clip unique id (preferred).
        check: Compare the proxy with the clip before linking.
        require_compatible: Refuse a proxy that differs (needs ``check``).
    """
    _absolute_file(proxy_path, "proxy_path")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    checks: list[dict] = []
    warnings: list[str] = []
    if check:
        probed = _ffprobe(proxy_path)
        if probed is None:
            warnings.append("ffprobe is not available or could not read the proxy; not checked")
        else:
            checks = _proxy_checks(clip, probed)
            warnings += [
                f"{c['check']}: clip {c['clip']} vs proxy {c['proxy']}"
                for c in checks
                if not c["ok"]
            ]
        if require_compatible and warnings:
            raise InvalidAddress(
                "proxy is not compatible with the clip: " + "; ".join(warnings),
                remediation="Link it anyway with require_compatible=false, or render a matching proxy.",
            )
    before = {clip.GetUniqueId(): _media_paths(clip)}
    result = clip.LinkProxyMedia(proxy_path)
    records = _records(
        [clip],
        before,
        lambda b, a: os.path.normpath(a["proxy_path"] or "?") == os.path.normpath(proxy_path),
    )
    try:
        _require_applied("LinkProxyMedia", result, records)
    except WriteNotApplied as exc:
        if warnings:  # 21.2.1.7 refused a 30 fps proxy for a 24 fps clip: say what the check saw
            raise WriteNotApplied(
                f"{exc}. The pre-link check warned: {'; '.join(warnings)}"
            ) from exc
        raise
    return json.dumps({"linked": records[0], "checks": checks, "warnings": warnings}, indent=2)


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
    selected: bool = False,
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
        selected: Export the clips selected in the media pool.
    """
    if not isinstance(path, str) or not path.strip():
        raise InvalidAddress("path must be a non-empty string")
    _, _, mp = _boilerplate()
    clips = None
    if all_clips:
        if clip_ids or clip_names or selected:
            raise InvalidAddress("give all_clips=True or clip references, not both")
    else:
        clips = _resolve_clips(mp, clip_ids, clip_names, selected)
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


# ---------------------------------------------------------------------------
# Phase 3 (L2-P-*): clip colour, name, marks, audio mapping, third-party metadata
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_color(clip_name: str = "", clip_id: str = "") -> str:
    """Get a media pool clip's colour label (``''`` when it has none).

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    return json.dumps({"unique_id": clip.GetUniqueId(), "color": clip.GetClipColor() or ""})


@mcp.tool
@safe_resolve_call
def cutmaster_rename_clip(new_name: str, clip_name: str = "", clip_id: str = "") -> str:
    """Rename a media pool clip (``MediaPoolItem.SetName``) and read the name back.

    Only the pool item is renamed, never the file.  Bins are renamed with ``cutmaster_rename_bin``.

    Args:
        new_name: The new clip name.
        clip_name: Current clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    if not isinstance(new_name, str) or not new_name.strip():
        raise InvalidAddress("new_name must be a non-empty string")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    old = clip.GetName()
    outcome = readback.verify_by_readback(lambda: clip.SetName(new_name), clip.GetName, new_name)
    if _not_applied(outcome):
        raise WriteNotApplied(
            f"SetName returned {outcome['write_result']!r}; the clip is named {outcome['readback']!r}"
        )
    return json.dumps(
        {"unique_id": clip.GetUniqueId(), "old_name": old, "new_name": outcome["readback"]}
    )


def _read_marks(clip) -> dict:
    marks = clip.GetMarkInOut()
    return marks if isinstance(marks, dict) else {}


_MARK_TYPES = ("video", "audio", "all")


def _mark_type(value: str) -> str:
    kind = (value or "").strip().lower()
    if kind not in _MARK_TYPES:
        raise InvalidAddress(f"mark_type must be one of {', '.join(_MARK_TYPES)}, got {value!r}")
    return kind


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_marks(clip_name: str = "", clip_id: str = "") -> str:
    """Get a pool clip's mark in/out: ``{video: {in, out}, audio: {in, out}}`` (``{}`` = none set).

    Frames count from the file's first frame (0), the ``Start``/``End`` clip properties, not from
    its ``Start TC``.  A clip without audio has no ``audio`` entry.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    return json.dumps({"unique_id": clip.GetUniqueId(), "marks": _read_marks(clip)})


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_marks(
    in_frame: int,
    out_frame: int,
    mark_type: str = "all",
    clip_name: str = "",
    clip_id: str = "",
) -> str:
    """Set a pool clip's mark in/out (file frames, 0 = first frame) and read it back.

    ``AppendToTimeline`` and the Edit page use this range.  ``RemoveMotionBlur`` processes only
    the marked range by default.  ``in_frame`` above ``out_frame`` is refused (Resolve keeps it).

    Args:
        in_frame: Mark in, frames from the file's first frame.
        out_frame: Mark out, frames from the file's first frame (not before ``in_frame``).
        mark_type: ``video``, ``audio`` or ``all``.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    kind = _mark_type(mark_type)
    for label, value in (("in_frame", in_frame), ("out_frame", out_frame)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise InvalidAddress(f"{label} must be a whole number of frames >= 0, got {value!r}")
    if in_frame > out_frame:
        raise InvalidAddress(f"in_frame {in_frame} is after out_frame {out_frame}")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    last = str(compat.get_clip_property(clip, "End") or "")  # empty for an audio-only file
    if kind != "audio" and last.isdigit() and out_frame > int(last):
        raise InvalidAddress(
            f"out_frame {out_frame} is past the clip's last frame {last} (Resolve would keep it)"
        )
    write = clip.SetMarkInOut(in_frame, out_frame, kind)
    got = _read_marks(clip)
    kinds = ("video", "audio") if kind == "all" else (kind,)
    present = [k for k in kinds if got.get(k)]
    ok = bool(present) and all(
        got[k].get("in") == in_frame and got[k].get("out") == out_frame for k in present
    )
    if not ok:
        raise WriteNotApplied(
            f"SetMarkInOut returned {write!r} but the clip's marks read {json.dumps(got)}"
        )
    return json.dumps({"unique_id": clip.GetUniqueId(), "marks": got, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_clear_clip_marks(
    mark_type: str = "all", clip_name: str = "", clip_id: str = ""
) -> str:
    """Clear a pool clip's mark in/out (``video``, ``audio`` or ``all``) and read it back.

    Args:
        mark_type: ``video``, ``audio`` or ``all``.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    kind = _mark_type(mark_type)
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    write = clip.ClearMarkInOut(kind)
    got = _read_marks(clip)
    kinds = ("video", "audio") if kind == "all" else (kind,)
    left = {k: got[k] for k in kinds if got.get(k)}
    if left:
        raise WriteNotApplied(f"ClearMarkInOut returned {write!r} but marks remain: {left}")
    return json.dumps({"unique_id": clip.GetUniqueId(), "marks": got, "verified": True})


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_audio_mapping(clip_name: str = "", clip_id: str = "") -> str:
    """Get a pool clip's audio channel mapping, parsed (``MediaPoolItem.GetAudioMapping``).

    ``mapping`` holds ``embedded_audio_channels``, ``linked_audio`` (``{"1": {channels, offset,
    path}}``, linked files only) and ``track_mapping`` (``{"1": {channel_idx, mute, type}}``;
    ``channel_idx`` 0 = unconnected, else 1-based source channels).  ``offset`` is in samples of the linked file and has the sign
    of the ``Audio Offset`` property (frames): negative puts digital black before the file's first
    sample, positive skips that many samples.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    raw = clip.GetAudioMapping()
    if not isinstance(raw, str) or not raw:
        raise WriteNotApplied(f"GetAudioMapping returned {raw!r}, not a JSON string")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WriteNotApplied(f"GetAudioMapping returned text that is not JSON: {exc}") from exc
    return json.dumps({"unique_id": clip.GetUniqueId(), "mapping": parsed, "raw": raw})


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_third_party_metadata(
    keys: list[str] | None = None, clip_name: str = "", clip_id: str = ""
) -> str:
    """Get a pool clip's third-party metadata (``GetThirdPartyMetadata``); ``keys`` filters.

    Args:
        keys: Only these keys (a missing key maps to null); omitted = all.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    data = clip.GetThirdPartyMetadata() or {}
    if keys is not None:
        if isinstance(keys, str) or not isinstance(keys, list | tuple):
            raise InvalidAddress("keys must be a list of strings")
        data = {k: data.get(k) for k in keys}
    return json.dumps({"unique_id": clip.GetUniqueId(), "metadata": _ser(data)})


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_third_party_metadata(
    clip_name: str = "",
    key: str = "",
    value: str = "",
    clip_id: str = "",
    metadata: dict | None = None,
) -> str:
    """Set third-party metadata on a pool clip (``SetThirdPartyMetadata``, adds or updates) and read back.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        key: Metadata key.
        value: Value to set.
        clip_id: Clip unique id (preferred).
        metadata: Several fields at once, as an object.
    """
    mapping = _metadata_mapping(key, value, metadata)
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    result = apply_metadata_checked(clip, mapping, third_party=True)
    if not result["verified"]:
        raise WriteNotApplied(
            f"third-party metadata not applied on {clip.GetName()!r}: {json.dumps(result)}"
        )
    result["unique_id"] = clip.GetUniqueId()
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Phase 3: bins (rename, DRB export and import)
# ---------------------------------------------------------------------------


def _parent_of(mp, folder, path: str):
    """The bin that holds ``folder`` (``GetParentFolder`` on 21.1.2+, else by path)."""
    parent = folder.GetParentFolder() if api_has(folder, "GetParentFolder") else None
    return parent or _resolve_bin(mp, path.rpartition("/")[0], allow_root=True)


@mcp.tool
@safe_resolve_call
def cutmaster_rename_bin(
    new_name: str, bin_path: str = "", folder_id: str = "", allow_duplicate: bool = False
) -> str:
    """Rename a bin (``Folder.SetName``, Resolve 21.2.1+) and read the name back.

    The root is refused.  A name a sibling already has is refused unless ``allow_duplicate``.
    A rename changes the ``bin_path`` of every clip below the bin; ids stay the same, so address
    clips by id afterwards.  Returns ``{folder_id, old_name, new_name, old_path, new_path}``.

    Args:
        new_name: The new bin name.
        bin_path: Bin path (see ``cutmaster_list_bins``).
        folder_id: Bin unique id (preferred).
        allow_duplicate: Allow a name a sibling bin already has.
    """
    if not isinstance(new_name, str) or not new_name.strip():
        raise InvalidAddress("new_name must be a non-empty string")
    if "/" in new_name:
        raise InvalidAddress("new_name must not contain '/' (it separates bin paths)")
    _, _, mp = _boilerplate()
    folder = _resolve_bin(mp, bin_path, folder_id)
    _requires_method(folder, "SetName", "21.2.1")
    old_name, old_path, uid = folder.GetName(), bin_path_of(mp, folder), folder.GetUniqueId()
    if not allow_duplicate:
        parent = _parent_of(mp, folder, old_path)
        clash = [
            s.GetUniqueId()
            for s in parent.GetSubFolderList() or []
            if s.GetName() == new_name and s.GetUniqueId() != uid
        ]
        if clash:
            raise InvalidAddress(
                f"a sibling bin is already named {new_name!r} ({clash[0]}); "
                "pass allow_duplicate=true to rename anyway"
            )
    outcome = readback.verify_by_readback(
        lambda: folder.SetName(new_name), folder.GetName, new_name
    )
    if _not_applied(outcome):
        raise WriteNotApplied(
            f"SetName returned {outcome['write_result']!r}; the bin is named {outcome['readback']!r}"
        )
    return json.dumps(
        {
            "folder_id": uid,
            "old_name": old_name,
            "new_name": outcome["readback"],
            "old_path": old_path,
            "new_path": bin_path_of(mp, folder),
        }
    )


def _safe_target(path: str, suffix: str = "") -> tuple[str, str | None]:
    """An output path Resolve can write to: temp folders redirected, confined, parent created."""
    if not isinstance(path, str) or not path.strip():
        raise InvalidAddress("path must be a non-empty string")
    full = os.path.abspath(os.path.expanduser(path))
    if suffix and not full.lower().endswith(suffix):
        full += suffix
    safe_dir, note = resolve_safe_dir_ex(os.path.dirname(full))
    target = os.path.join(safe_dir, os.path.basename(full))
    try:
        target = _paths.confine_output_path(target)
    except _paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    os.makedirs(os.path.dirname(target), exist_ok=True)
    return target, note


def _count_clips(folder) -> int:
    return sum(1 for _ in addressing.walk_clips(folder))


@mcp.tool
@safe_resolve_call
def cutmaster_export_bin(path: str, bin_path: str = "", folder_id: str = "") -> str:
    """Export a bin with its sub-bins and clips as a DRB file (``Folder.Export``).

    Resolve exports the CURRENT bin whatever bin the call is made on, so this tool makes the
    target current and puts the previous bin back.  Returns ``{path, size, bin, clip_count}``.

    Args:
        path: Output ``.drb`` path (temp folders are redirected; ``.drb`` is added when missing).
        bin_path: Bin path (see ``cutmaster_list_bins``).
        folder_id: Bin unique id (preferred).
    """
    _, _, mp = _boilerplate()
    folder = _resolve_bin(mp, bin_path, folder_id, allow_root=True)
    target, note = _safe_target(path, ".drb")
    before = os.stat(target).st_mtime_ns if os.path.exists(target) else None
    with context.restoring_folder(mp):
        _set_current_folder_checked(mp, folder)
        result = folder.Export(target)
    exists = os.path.isfile(target) and os.path.getsize(target) > 0
    fresh = before is None or os.stat(target).st_mtime_ns != before
    if not exists or not (fresh or result):
        raise WriteNotApplied(f"Folder.Export returned {result!r} but no new file is at {target}")
    return json.dumps(
        {
            "path": target,
            "size": os.path.getsize(target),
            "bin": {"unique_id": folder.GetUniqueId(), "path": bin_path_of(mp, folder)},
            "clip_count": _count_clips(folder),
            "note": note,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_import_bin_file(
    path: str, bin_path: str = "", folder_id: str = "", source_clips_path: str = ""
) -> str:
    """Import a DRB bin file into a bin (``MediaPool.ImportFolderFromFile``).

    The imported bin is named after the exported one and lands in the target bin (the current
    bin when none is given); the previous current bin is put back.  Resolve returns only a
    bool, so the new bins are found by comparing the target's sub-bins before and after.

    Args:
        path: Absolute path of the ``.drb`` file.
        bin_path: Target bin path ('' = the current bin).
        folder_id: Target bin unique id (preferred).
        source_clips_path: Folder where Resolve looks for the source clips (sent only when given).
    """
    if not isinstance(path, str) or not os.path.isabs(path):
        raise InvalidAddress(f"path must be an absolute path, got {path!r}")
    if not os.path.isfile(path):
        raise AddressNotFound(f"no such file: {path}", unresolved=[path])
    if source_clips_path and not os.path.isdir(source_clips_path):
        raise InvalidAddress(
            f"source_clips_path must be an existing folder, got {source_clips_path!r}"
        )
    _, _, mp = _boilerplate()
    with context.restoring_folder(mp):
        if bin_path or folder_id:
            _set_current_folder_checked(mp, _resolve_bin(mp, bin_path, folder_id, allow_root=True))
        target = mp.GetCurrentFolder()
        known = {s.GetUniqueId() for s in target.GetSubFolderList() or []}
        args = (path, source_clips_path) if source_clips_path else (path,)
        result = mp.ImportFolderFromFile(*args)
        new = [s for s in target.GetSubFolderList() or [] if s.GetUniqueId() not in known]
    if not result or not new:
        raise WriteNotApplied(
            f"ImportFolderFromFile returned {result!r} and added {len(new)} bin(s) to the target"
        )
    return json.dumps(
        {
            "target": bin_path_of(mp, target),
            "imported_bins": [
                {
                    "unique_id": s.GetUniqueId(),
                    "path": bin_path_of(mp, s),
                    "clip_count": _count_clips(s),
                }
                for s in new
            ],
        }
    )


# ---------------------------------------------------------------------------
# Phase 3: selection, relink variants (before-and-after record as in L2-R-007)
# ---------------------------------------------------------------------------

register_destructive(
    "replace_clip_preserve_sub_clip", rating="high", snapshot="project", confirm=True
)
register_destructive("link_full_resolution_media", rating="medium", snapshot="project")


@mcp.tool
@safe_resolve_call
def cutmaster_get_selected_clips() -> str:
    """Clips selected in the media pool, from any bin: ``[{name, unique_id, bin_path, file_path}]``."""
    _, _, mp = _boilerplate()
    rows = [clip_row(bin_path_of(mp, c), c) for c in _selected_clips(mp)]
    return json.dumps({"count": len(rows), "clips": rows}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_selected_clip(clip_name: str = "", clip_id: str = "") -> str:
    """Select one clip in the media pool (replaces the selection) and read the selection back.

    Resolve makes the clip's bin the current bin, and putting the previous bin back clears the
    selection, so this tool leaves the current bin on the clip's bin and returns ``previous_bin``.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    previous = mp.GetCurrentFolder()
    result = mp.SetSelectedClip(clip)
    selected = _selected_clips(mp)
    if clip.GetUniqueId() not in {c.GetUniqueId() for c in selected}:
        raise WriteNotApplied(f"SetSelectedClip returned {result!r} but the clip is not selected")
    current = mp.GetCurrentFolder()
    return json.dumps(
        {
            "selected": [clip_row(bin_path_of(mp, c), c) for c in selected],
            "current_bin": bin_path_of(mp, current) if current else None,
            "previous_bin": bin_path_of(mp, previous) if previous else None,
        },
        indent=2,
    )


def _extents(clip) -> dict:
    props = compat.get_clip_property(clip)
    return {"start": props.get("Start"), "end": props.get("End")}


@mcp.tool
@safe_resolve_call
def cutmaster_link_full_resolution_media(
    full_res_path: str, clip_name: str = "", clip_id: str = ""
) -> str:
    """Link full-resolution media to a clip that currently points at a proxy-sized file.

    ``LinkFullResolutionMedia`` (Resolve 20.0+): the clip's ``File Path`` becomes the full file and
    its old file becomes the ``Proxy Media Path`` (measured on 21.2.1.7; the clip is also renamed
    to the new file).  Returns ``{unique_id, name, before, after, verified}``.  Resolve returns
    False when the file does not match.

    Args:
        full_res_path: Absolute path of the full-resolution file.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _absolute_file(full_res_path, "full_res_path")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    _requires_method(clip, "LinkFullResolutionMedia", "20.0")
    before = {clip.GetUniqueId(): _media_paths(clip)}
    result = clip.LinkFullResolutionMedia(full_res_path)
    records = _records(
        [clip],
        before,
        lambda b, a: os.path.normpath(a["file_path"] or "?") == os.path.normpath(full_res_path),
    )
    _require_applied("LinkFullResolutionMedia", result, records)
    return json.dumps({"linked": records[0]}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_replace_clip_preserve_sub_clip(
    new_path: str, clip_name: str = "", clip_id: str = ""
) -> str:
    """Replace a clip's media with another file and keep a sub-clip's extents (Resolve 20.0+).

    Like ``cutmaster_replace_clip`` (every timeline use changes; the item is renamed to the new
    file) but the ``Start``/``End`` frames of a sub-clip stay.  Returns ``{unique_id, before,
    after, verified, extents}`` with the extents before and after.

    Args:
        new_path: Absolute path of the replacement file.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _absolute_file(new_path, "new_path")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    _requires_method(clip, "ReplaceClipPreserveSubClip", "20.0")
    before = {clip.GetUniqueId(): _media_paths(clip)}
    extents_before = _extents(clip)
    result = clip.ReplaceClipPreserveSubClip(new_path)
    records = _records(
        [clip],
        before,
        lambda b, a: os.path.normpath(a["file_path"] or "?") == os.path.normpath(new_path),
    )
    _require_applied("ReplaceClipPreserveSubClip", result, records)
    return json.dumps(
        {
            "replaced": records[0],
            "extents": {"before": extents_before, "after": _extents(clip)},
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_monitor_growing_file(clip_name: str = "", clip_id: str = "") -> str:
    """Ask Resolve to keep watching a clip's file while it grows (``MonitorGrowingFile``, 20.0+).

    Resolve returns a bool and nothing readable changes (``File Path``, ``Duration`` stay), so the
    result reports that bool, the path and the file size.  It is not a cache refresh.  Measured on
    21.2.1.7 (2026-12-15): it returns at once and never froze Resolve (8 runs: finished files, a
    file being written by ffmpeg, repeated calls, a render and a project reload while watched), and
    a clip that points at a growing file reports a growing ``Frames`` whether or not this was
    called.  The watcher cannot be stopped from the API and deleting the pool item does not stop
    it: from 30 to 50 s after a call Resolve may log "Recording for <file> has stopped" every 2 s
    (about 100 bytes a second into its rotating log), until the project is closed and opened
    again.  Calls do not stack.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
    """
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    _requires_method(clip, "MonitorGrowingFile", "20.0")
    path = _media_paths(clip)["file_path"]
    returned = bool(clip.MonitorGrowingFile())
    if not returned:
        raise WriteNotApplied(f"MonitorGrowingFile returned False for {clip.GetName()!r}")
    size = os.path.getsize(path) if path and os.path.isfile(path) else None
    return json.dumps(
        {
            "unique_id": clip.GetUniqueId(),
            "resolve_returned": True,
            "file_path": path,
            "size": size,
            "note": MONITOR_GROWING_NOTE,
        }
    )


#: What the result says about the watcher (measured 21.2.1.7, ``api_verification.md``).
MONITOR_GROWING_NOTE = (
    "Resolve's watcher cannot be stopped from the API; it may log 'Recording for <file> has "
    "stopped' every 2 s until the project is closed and reopened (deleting the pool item does not "
    "stop it). A clip on a growing file reports a growing Frames without this call."
)


# ---------------------------------------------------------------------------
# Phase 3: multicam clip (MediaPool.CreateMulticamClip, 21.1+)
# ---------------------------------------------------------------------------

#: friendly word -> ``resolve.*`` constant name, per option (names from the 21.2.1 stub; the
#: constants are numbers on 21.2.1.7 and read through ``getattr`` after ``GetMediaPool()``).
_MULTICAM_ENUMS: dict[str, tuple[str, dict[str, str]]] = {
    "angleSyncMode": (
        "angle_sync_mode",
        {
            "timecode": "MULTICAM_ANGLE_SYNC_TIMECODE",
            "in": "MULTICAM_ANGLE_SYNC_IN",
            "out": "MULTICAM_ANGLE_SYNC_OUT",
            "audio": "MULTICAM_ANGLE_SYNC_AUDIO",
            "marker": "MULTICAM_ANGLE_SYNC_MARKER",
        },
    ),
    "multicamAudioMode": (
        "audio_mode",
        {
            "source": "MULTICAM_AUDIO_SOURCE",
            "adaptive": "MULTICAM_AUDIO_ADAPTIVE",
            "reference": "MULTICAM_AUDIO_REFERENCE",
            "all": "MULTICAM_AUDIO_ALL",
        },
    ),
    "angleNameMode": (
        "angle_name_mode",
        {
            "sequential": "MULTICAM_ANGLE_NAME_SEQUENTIAL",
            "angle": "MULTICAM_ANGLE_NAME_ANGLE",
            "camera": "MULTICAM_ANGLE_NAME_CAMERA",
            "clip": "MULTICAM_ANGLE_NAME_CLIP",
            "file": "MULTICAM_ANGLE_NAME_FILE",
        },
    ),
    "detectSameCameraClipsMode": (
        "detect_same_camera",
        {
            "none": "MULTICAM_DETECT_NONE",
            "camera_number": "MULTICAM_DETECT_BY_CAMERA_NUMBER",
            "angle": "MULTICAM_DETECT_BY_ANGLE",
            "reel_number": "MULTICAM_DETECT_BY_REEL_NUMBER",
            "reel_name": "MULTICAM_DETECT_BY_REEL_NAME",
            "roll_card": "MULTICAM_DETECT_BY_ROLL_CARD",
        },
    ),
}


def _multicam_constant(resolve, option: str, word: str):
    label, table = _MULTICAM_ENUMS[option]
    name = table.get((word or "").strip().lower().replace(" ", "_").replace("-", "_"))
    if name is None:
        raise InvalidAddress(f"{label} must be one of {', '.join(table)}, got {word!r}")
    value = getattr(resolve, name, None)
    if value is None:
        raise ResolveVersionTooOld(f"Resolve constant {name} is not exposed on this build")
    return value


def create_multicam_clips(
    resolve,
    mp,
    clips,
    *,
    name: str = "",
    angle_sync_mode: str = "",
    start_timecode: str = "",
    frame_rate: float | None = None,
    channel_config: int | None = None,
    audio_mode: str = "",
    angle_name_mode: str = "",
    detect_same_camera: str = "",
    split_at_gaps: bool | None = None,
    use_full_clip_extents: bool | None = None,
    create_bin_for_source_clips: bool = False,
) -> dict:
    """``CreateMulticamClip`` on resolved clips; ``{created: [{name, unique_id, type, bin_path}], options_sent}``.

    The one place that builds the option dict, sends only what was given (plus
    ``createBinForSourceClips``, False unless asked), and checks that every result is a
    ``Multicam`` item.  Used by ``cutmaster_create_multicam_clip`` and ``cutmaster_build_multicam``.
    """
    _requires_method(mp, "CreateMulticamClip", "21.1")
    if len(clips) < 2:
        raise InvalidAddress("a multicam clip needs at least two distinct clips")
    options: dict = {"createBinForSourceClips": bool(create_bin_for_source_clips)}
    if name:
        options["name"] = name
    if start_timecode:
        options["startTimecode"] = start_timecode
    if frame_rate is not None:
        options["frameRate"] = float(frame_rate)
    if channel_config is not None:
        if not isinstance(channel_config, int) or not 1 <= channel_config <= 8:
            raise InvalidAddress("channel_config must be a whole number from 1 to 8")
        options["channelConfig"] = channel_config
    for key, word in (
        ("angleSyncMode", angle_sync_mode),
        ("multicamAudioMode", audio_mode),
        ("angleNameMode", angle_name_mode),
        ("detectSameCameraClipsMode", detect_same_camera),
    ):
        if word:
            options[key] = _multicam_constant(resolve, key, word)
    if split_at_gaps is not None:
        options["splitAtGaps"] = bool(split_at_gaps)
    if use_full_clip_extents is not None:
        options["useFullClipExtents"] = bool(use_full_clip_extents)
    created = mp.CreateMulticamClip(clips, options)
    if not created:
        raise WriteNotApplied(f"CreateMulticamClip returned {created!r}; no multicam clip was made")
    rows = []
    for item in created:
        kind = str(compat.get_clip_property(item, "Type") or "")
        rows.append(
            {
                "name": item.GetName(),
                "unique_id": item.GetUniqueId(),
                "type": kind,
                "bin_path": bin_path_of(mp, item),
            }
        )
    bad = [r for r in rows if r["type"].lower() != "multicam"]
    if bad:
        raise WriteNotApplied(f"CreateMulticamClip returned items that are not Multicam: {bad}")
    return {"created": rows, "options_sent": sorted(options)}


@mcp.tool
@safe_resolve_call
def cutmaster_create_multicam_clip(
    clip_ids: list[str] | None = None,
    clip_names: list[str] | None = None,
    name: str = "",
    angle_sync_mode: str = "",
    start_timecode: str = "",
    frame_rate: float | None = None,
    channel_config: int | None = None,
    audio_mode: str = "",
    angle_name_mode: str = "",
    detect_same_camera: str = "",
    split_at_gaps: bool | None = None,
    use_full_clip_extents: bool | None = None,
    create_bin_for_source_clips: bool = False,
) -> str:
    """Create a multicam clip from pool clips (``MediaPool.CreateMulticamClip``, Resolve 21.1+).

    Lands in the current bin; every result is checked to be ``Type`` ``Multicam``.  Only options
    you pass are sent, except ``createBinForSourceClips``, which is False here (Resolve's default
    True moves the source clips into a new "Original Clips" bin).  Resolve defaults: ``timecode``
    sync, start 01:00:00:00, project frame rate, ``source`` audio, ``sequential`` angle names.

    Args:
        clip_ids: Clip unique ids (preferred); two or more.
        clip_names: Clip names (ambiguous names are an error).
        name: Multicam clip name.
        angle_sync_mode: ``timecode``, ``in``, ``out``, ``audio`` or ``marker``.
        start_timecode: e.g. ``01:00:00:00``.
        frame_rate: Frame rate of the clip.
        channel_config: Audio-sync channel 1 to 8 (``audio`` sync only).
        audio_mode: ``source``, ``adaptive``, ``reference`` or ``all``.
        angle_name_mode: ``sequential``, ``angle``, ``camera``, ``clip`` or ``file``.
        detect_same_camera: ``none``, ``camera_number``, ``angle``, ``reel_number``, ``reel_name``, ``roll_card``.
        split_at_gaps: Split at gaps (``audio`` sync only).
        use_full_clip_extents: Use each clip's full extents.
        create_bin_for_source_clips: Let Resolve move the source clips into a bin.
    """
    resolve, _, mp = _boilerplate()
    _requires_method(mp, "CreateMulticamClip", "21.1")
    clips = _resolve_clips(mp, clip_ids, clip_names)
    result = create_multicam_clips(
        resolve,
        mp,
        clips,
        name=name,
        angle_sync_mode=angle_sync_mode,
        start_timecode=start_timecode,
        frame_rate=frame_rate,
        channel_config=channel_config,
        audio_mode=audio_mode,
        angle_name_mode=angle_name_mode,
        detect_same_camera=detect_same_camera,
        split_at_gaps=split_at_gaps,
        use_full_clip_extents=use_full_clip_extents,
        create_bin_for_source_clips=create_bin_for_source_clips,
    )
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Phase 3: look at a pool clip (ExportFrame 21.1.2, ExportThumbnails 21.2)
# ---------------------------------------------------------------------------

_IMAGE_FORMATS = {"png": "png", "jpg": "jpg", "jpeg": "jpg"}
_INLINE_MAX = 2048
_SHEET_DEFAULT = 2048  # without it a 6-frame sheet of 1080p cells is 3900 px wide


def _image_format(value: str) -> str:
    fmt = _IMAGE_FORMATS.get((value or "").strip().lower())
    if fmt is None:
        raise InvalidAddress(f"image_format must be png or jpg, got {value!r}")
    return fmt


def _frame_target(file_path: str, fmt: str, stem: str) -> str:
    """The file to write: the caller's path (extension fixed to the format) or a private per-call folder."""
    if file_path:
        root, _ = os.path.splitext(file_path)
        target, _ = _safe_target(f"{root}.{fmt}")
        return target
    base, _ = resolve_safe_dir_ex(os.path.join(tempfile.gettempdir(), "cutmaster-frames"))
    os.makedirs(base, exist_ok=True)
    return os.path.join(tempfile.mkdtemp(prefix="pool-", dir=base), f"{stem}.{fmt}")


def _check_image_limits(max_dimension, quality) -> None:
    if max_dimension is not None and (
        not isinstance(max_dimension, int) or isinstance(max_dimension, bool) or max_dimension < 16
    ):
        raise InvalidAddress("max_dimension must be a whole number of pixels, 16 or more")
    if quality is not None and (not isinstance(quality, int) or not 1 <= quality <= 100):
        raise InvalidAddress("quality must be a whole number from 1 to 100")


def _image_result(res, target, inline: bool, what: str) -> dict:
    if not isinstance(res, dict) or not res.get("success"):
        err = res.get("error") if isinstance(res, dict) else res
        raise WriteNotApplied(f"{what} failed: {err or 'no result'}")
    out = {k: v for k, v in res.items() if k not in ("success", "error", "data")}
    if inline:
        if not res.get("data"):
            raise WriteNotApplied(f"{what} returned no image data")
        out["data_base64"] = res["data"]
    else:
        if not os.path.isfile(target) or os.path.getsize(target) == 0:
            raise WriteNotApplied(f"{what} reported success but wrote no file at {target}")
        out.update(path=target, size=os.path.getsize(target))
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_export_clip_frame(
    frame_offset: int = 0,
    clip_name: str = "",
    clip_id: str = "",
    file_path: str = "",
    inline: bool = False,
    image_format: str = "png",
    max_dimension: int | None = None,
    quality: int | None = None,
    region: list[float] | None = None,
) -> str:
    """Export one frame of a media pool clip as an image (``MediaPoolItem.ExportFrame``, 21.1.2+).

    ``frame_offset`` counts frames from the FILE's first frame (0), not from the clip's start
    timecode and not from a mark in (measured on 21.2.1.7).  The image is the project's timeline
    size, not the file's.  Default output is a file in a private per-call folder; ``inline`` returns
    base64 (``max_dimension`` defaults to 512, at most 2048).  Returns ``{path, size, width, height}``.

    Args:
        frame_offset: 0-based frame offset from the file's start.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
        file_path: Output path (the extension is set from ``image_format``).
        inline: Return base64 image data instead of a file.
        image_format: ``png`` or ``jpg``.
        max_dimension: Longest side in pixels.
        quality: JPEG quality 1 to 100.
        region: Region of interest ``[x, y, width, height]`` as fractions 0 to 1 (21.2+).
    """
    if not isinstance(frame_offset, int) or isinstance(frame_offset, bool) or frame_offset < 0:
        raise InvalidAddress("frame_offset must be a whole number >= 0")
    fmt = _image_format(image_format)
    _check_image_limits(max_dimension, quality)
    if region is not None:
        if len(region) != 4 or not all(isinstance(v, int | float) and 0 <= v <= 1 for v in region):
            raise InvalidAddress(
                "region must be [x, y, width, height], each a fraction from 0 to 1"
            )
        if _build_below("21.2"):
            raise ResolveVersionTooOld("region needs Resolve >= 21.2", floor="21.2")
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    _requires_method(clip, "ExportFrame", "21.1.2")
    if inline:
        cap = max_dimension or 512
        if cap > _INLINE_MAX:
            raise InvalidAddress(f"inline max_dimension is at most {_INLINE_MAX}")
        options: dict = {
            "outputType": "encodedString",
            "encodedImageFormat": fmt,
            "maxDimension": cap,
        }
        target = None
    else:
        target = _frame_target(file_path, fmt, f"frame_{frame_offset}")
        options = {"outputType": "file", "filePath": target}
        if max_dimension:
            options["maxDimension"] = max_dimension
    if quality is not None:
        options["quality"] = quality
    if region is not None:
        options.update(
            zip(("roiX", "roiY", "roiWidth", "roiHeight"), map(float, region), strict=True)
        )
    res = clip.ExportFrame(frame_offset, options)
    out = _image_result(res, target, inline, f"ExportFrame({frame_offset})")
    out.update(unique_id=clip.GetUniqueId(), frame_offset=frame_offset)
    return json.dumps(out)


@mcp.tool
@safe_resolve_call
def cutmaster_export_clip_thumbnails(
    frames: list[int | dict],
    clip_name: str = "",
    clip_id: str = "",
    file_path: str = "",
    inline: bool = False,
    image_format: str = "jpg",
    max_dimension: int | None = None,
) -> str:
    """Render frames of a media pool clip into one labelled grid image (``ExportThumbnails``, 21.2+).

    ``frames`` are file frame offsets (0 = first frame of the file) or ``{frameOffset, label}``;
    cells fill in the order given.  ``max_dimension`` caps the whole sheet (default 2048), so more frames means
    smaller cells.  Returns ``{path, size, width, height, columns, rows, cellWidth, cellHeight}``
    (or ``data_base64`` with ``inline``; default sheet size then 1024).

    Args:
        frames: Frame offsets or ``{frameOffset, label}`` objects.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
        file_path: Output path (the extension is set from ``image_format``).
        inline: Return base64 image data instead of a file.
        image_format: ``jpg`` or ``png``.
        max_dimension: Longest side of the whole sheet in pixels.
    """
    if isinstance(frames, str) or not isinstance(frames, list | tuple) or not frames:
        raise InvalidAddress("frames must be a non-empty list of frame offsets")
    for f in frames:
        offset = f.get("frameOffset") if isinstance(f, dict) else f
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise InvalidAddress(
                f"frame {f!r} must be a whole number >= 0 or {{frameOffset, label}}"
            )
    fmt = _image_format(image_format)
    _check_image_limits(max_dimension, None)
    _, _, mp = _boilerplate()
    clip = _resolve_clip(mp, clip_id, clip_name)
    _requires_method(clip, "ExportThumbnails", "21.2")
    if inline:
        cap = max_dimension or 1024
        if cap > _INLINE_MAX:
            raise InvalidAddress(f"inline max_dimension is at most {_INLINE_MAX}")
        options: dict = {
            "outputType": "encodedString",
            "encodedImageFormat": fmt,
            "maxDimension": cap,
        }
        target = None
    else:
        target = _frame_target(file_path, fmt, "thumbnails")
        options = {
            "outputType": "file",
            "filePath": target,
            "encodedImageFormat": fmt,
            "maxDimension": max_dimension or _SHEET_DEFAULT,
        }
    res = clip.ExportThumbnails(list(frames), options)
    out = _image_result(res, target, inline, "ExportThumbnails")
    out.update(unique_id=clip.GetUniqueId(), frames=len(frames))
    return json.dumps(out)


# ---------------------------------------------------------------------------
# Phase 4 (L2-W-*): refresh a re-rendered clip, status-only reads, background jobs
# ---------------------------------------------------------------------------

#: How ``refresh_clips`` makes Resolve read a file that was re-rendered in place.  L2-P-021
#: measured every in-place call (``ReplaceClip``, ``ReplaceClipPreserveSubClip``, unlink then
#: relink, delete then re-import, ``RefreshFolders``) as unreliable: each showed the cached
#: frame in at least one run.  Importing the new content under a new file name held.
REFRESH_FALLBACKS = ("versioned_import",)


def _folder_of(mp, clip):
    """The bin that holds ``clip``: ``GetParentFolder`` (21.1.2+), else a walk of the bins."""
    if api_has(clip, "GetParentFolder"):
        folder = clip.GetParentFolder()
        if folder is not None:
            return folder
    uid = clip.GetUniqueId()
    for _, folder in addressing.enumerate_bins(mp):
        if any(c.GetUniqueId() == uid for c in folder.GetClipList() or []):
            return folder
    raise AddressNotFound(f"clip {uid!r} is not in any bin", unresolved=[uid])


def _version_destination(directory: str, stem: str, ext: str) -> tuple[int, str]:
    """Next free ``<stem>_vNN<ext>`` beside the file (one more than the highest NN present)."""
    pattern = re.compile(rf"^{re.escape(stem)}_v(\d+){re.escape(ext)}$")
    highest = 0
    for name in os.listdir(directory):
        match = pattern.match(name)
        if match:
            highest = max(highest, int(match.group(1)))
    number = highest + 1
    return number, os.path.join(directory, f"{stem}_v{number:02d}{ext}")


def _copy_new(src: str) -> tuple[int, str]:
    """Copy ``src`` to the next free ``<stem>_vNN<ext>`` beside it.  Never overwrites.

    The destination is created exclusively, so a name that appears between the directory
    listing and the copy is skipped, not replaced.  A copy that fails part way is removed.
    """
    directory, base = os.path.split(src)
    stem, ext = os.path.splitext(base)
    for _ in range(100):
        number, dest = _version_destination(directory, stem, ext)
        try:
            with open(src, "rb") as fin, open(dest, "xb") as fout:
                shutil.copyfileobj(fin, fout, 1024 * 1024)
        except FileExistsError:
            continue
        except BaseException:
            if os.path.exists(dest):
                os.remove(dest)
            raise
        return number, dest
    raise WriteNotApplied(f"could not find a free versioned name beside {src}")


def _refresh_state(mp, clip, props: dict | None = None) -> dict:
    props = props if props is not None else compat.get_clip_property(clip)
    return {
        "unique_id": clip.GetUniqueId(),
        "name": clip.GetName(),
        "file_path": props.get("File Path") or "",
        "duration": props.get("Duration") or "",
        "bin_path": bin_path_of(mp, clip),
    }


def refresh_clips(mp, refs, *, fallback: str = "versioned_import") -> list[dict]:
    """Refresh pool clips whose files were re-rendered in place (L2-W-001, AP-8).

    ``refs`` are clip ids, file paths or names, resolved together against one walk of the pool
    (all-or-nothing; an ambiguous reference lists its candidates).  No Resolve call refreshes
    such a clip reliably (L2-P-021), so the one route is ``fallback="versioned_import"``: the
    file the clip points at is copied to ``<stem>_vNN<ext>`` beside it (never over a file) and
    imported into the same bin as a new pool item.  The old item is left alone, and **no
    timeline item is swapped**: no API replaces a timeline item's pool item.

    Returns one row per distinct clip: ``{refreshed, method, in_place, before, after, copy,
    timeline_items_swapped, note}``.  ``before`` and ``after`` carry ``unique_id``, ``name``,
    ``file_path``, ``duration`` and ``bin_path``.
    """
    if fallback not in REFRESH_FALLBACKS:
        raise InvalidAddress(
            f"fallback must be one of {list(REFRESH_FALLBACKS)}, got {fallback!r}: no Resolve call "
            "refreshes a clip re-rendered in place reliably, so a new file name is the only route"
        )
    clips = _resolve_clips(mp, clip_ids=list(refs))

    plan = []
    for clip in clips:  # everything that can be refused is refused before a file is written
        props = compat.get_clip_property(clip)
        path = props.get("File Path") or ""
        if not path or not os.path.isfile(path):
            raise AddressNotFound(
                f"clip {clip.GetName()!r} has no media file on disk to refresh "
                f"(File Path {path!r})",
                unresolved=[path or clip.GetUniqueId()],
            )
        directory, base = os.path.split(path)
        stem, ext = os.path.splitext(base)
        try:
            _paths.confine_output_path(_version_destination(directory, stem, ext)[1])
        except _paths.OutputPathRefused as exc:
            raise OutputPathRefused(str(exc)) from exc
        plan.append((clip, props, path, _folder_of(mp, clip)))

    results: list[dict] = []
    for clip, props, path, folder in plan:
        before = _refresh_state(mp, clip, props)
        number, dest = _copy_new(path)
        try:
            if os.path.getsize(dest) != os.path.getsize(path):
                raise WriteNotApplied(f"the copy {dest} is not the size of {path}")
            report = checked_import(mp, [dest], folder)
            if not report["imported"]:
                raise WriteNotApplied(
                    f"Resolve imported nothing from {dest}; the refresh stopped there. "
                    f"completed={json.dumps([r['before']['unique_id'] for r in results])}"
                )
        except BaseException:
            if os.path.exists(dest):  # our own copy, and no item reads it
                os.remove(dest)
            raise
        new_id = report["items"][0]["unique_id"]
        new_clip = next((c for c in folder.GetClipList() or [] if c.GetUniqueId() == new_id), None)
        if report.get("misplaced") or new_clip is None:
            raise WriteNotApplied(
                f"{dest} was imported but not into bin {before['bin_path']!r}: "
                f"{json.dumps(report.get('misplaced') or report['items'])}"
            )
        after = _refresh_state(mp, new_clip)
        if os.path.normpath(after["file_path"] or "?") != os.path.normpath(dest):
            raise WriteNotApplied(
                f"the new item reads {after['file_path']!r}, not the copy {dest!r}"
            )
        results.append(
            {
                "refreshed": True,
                "method": "versioned_import",
                "in_place": False,
                "before": before,
                "after": after,
                "copy": {
                    "source": path,
                    "path": dest,
                    "version": number,
                    "size": os.path.getsize(dest),
                },
                "timeline_items_swapped": False,
                "note": (
                    "A new pool item reads the copy; the old item and every timeline item that "
                    "uses it still read (and may play a cached copy of) the file at the old path."
                ),
            }
        )
    return results


@mcp.tool
@safe_resolve_call
def cutmaster_refresh_clip(
    clip_id: str = "", path: str = "", fallback: str = "versioned_import"
) -> str:
    """Refresh a clip whose file was re-rendered: Resolve keeps playing its cached copy of it.

    Use after re-rendering a stem, voiceover or graphic over the same file path.  No Resolve call
    refreshes such a clip reliably (``ReplaceClip``, ``ReplaceClipPreserveSubClip``, unlink and
    relink, delete and re-import each worked in one run and showed the old frame in another;
    measured on 21.2.1.7), so this copies the file to ``<name>_vNN.<ext>`` beside it (never over
    a file) and imports the copy into the same bin as a new clip.  Copies the whole file.  The
    old clip stays and **timeline items are not swapped** (no API does that); use the new clip
    id when placing the media again.  Returns ``{refreshed, method, in_place, before, after,
    copy}``; ``before`` and ``after`` carry id, name, file path, duration and bin.

    Args:
        clip_id: Clip unique id (preferred).
        path: Or the file path the clip points at (as in its ``File Path`` property).
        fallback: ``versioned_import`` (the only route; kept so a measured in-place call can be added).
    """
    if bool(clip_id) == bool(path):
        raise InvalidAddress("give clip_id or path, not both and not neither")
    _, _, mp = _boilerplate()
    row = refresh_clips(mp, [clip_id or path], fallback=fallback)[0]
    return json.dumps(row, indent=2)


def read_status_job(kind: str, *, project) -> dict:
    """One read of a non-blocking job's status getter (``status_only=True`` on the tools).

    Returns the :func:`utils.jobwait.poll_once` record.  The status is project wide: on
    21.2.1.7 it stays ``Complete`` after a job, so ``Complete`` means idle, not "this job".
    """
    return jobwait.poll_once(kind, project=project)


def run_as_job(label: str, body) -> str:
    """Run ``body()`` (a tool's own blocking call returning JSON) on a job-table thread.

    For calls Blackmagic does not document as non-blocking (``Stabilize``, ``RemoveMotionBlur``,
    ``PerformAudioClassification``, ``AnalyzeForIntellisearch``): the thread holds the Resolve
    gate and names the operation for the whole call, so with ``CUTMASTER_GATE=1`` another
    Resolve call gets ``ResolveBusy`` naming the holder instead of hanging in the bridge.
    Returns ``{job_id, state, label}`` at once; poll with ``cutmaster_job_status``.
    """

    def _run():
        with resolve_gate.hold(label), resolve_gate.long_resolve_op(label):
            return body()

    job_id = jobs.start_job(f"resolve:{label}", _run)
    return json.dumps(
        {
            "job_id": job_id,
            "state": "running",
            "label": label,
            "note": (
                "Started in the background; poll cutmaster_job_status with this job_id. The call "
                "blocks Resolve's scripting bridge until it ends: do not start another Resolve "
                "call meanwhile unless CUTMASTER_GATE=1 is set."
            ),
        }
    )
