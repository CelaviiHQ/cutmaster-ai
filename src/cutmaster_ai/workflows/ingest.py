"""Ingest workflow — import media, organise into bins, and set metadata.

A compound tool that chains multiple granular operations into a single
high-level action for common media ingest scenarios.  Both tools go through
``tools.media_pool.checked_import`` (one place for the ``ImportClipInfo`` form,
the existence check, the parent-bin check and the folder restore) and
``ensure_bin_path`` (look a bin up before adding it, so a second run reuses the
bins of the first).
"""

import json
import os
from pathlib import Path

from .. import addressing, compat, context
from ..config import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS, mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..tools.media_pool import (
    REEL_NAME_HINT,
    _bin_path,
    _resolve_bin,
    _resolve_clip,
    _resolve_clips,
    apply_metadata_checked,
    bin_path_of,
    checked_import,
    ensure_bin_path,
)

_MEDIA_TYPES = {
    "all": VIDEO_EXTS | AUDIO_EXTS | IMAGE_EXTS,
    "video": VIDEO_EXTS,
    "audio": AUDIO_EXTS,
    "image": IMAGE_EXTS,
}


def _metadata_dict(set_metadata) -> dict | None:
    """``set_metadata`` as a dict of string values; some MCP clients send a JSON string."""
    if set_metadata is None or set_metadata == "" or set_metadata == {}:
        return None
    value = set_metadata
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise InvalidAddress(f"set_metadata is a string but not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise InvalidAddress(f"set_metadata must be an object, got {type(value).__name__}")
    out = {}
    for key, item in value.items():
        if not isinstance(key, str) or isinstance(item, dict | list | None):
            raise InvalidAddress(
                f"set_metadata key {key!r}: the value must be a string or a number"
            )
        out[key] = item if isinstance(item, str) else str(item)
    return out


def _scan(source: Path, recursive: bool, media_types: str) -> list[str]:
    exts = _MEDIA_TYPES[media_types]
    if source.is_file():
        if source.suffix.lower() not in exts:
            raise InvalidAddress(
                f"'{source}' is not a {media_types} file (extension {source.suffix or 'none'})"
            )
        return [str(source)]
    if not source.is_dir():
        raise InvalidAddress(f"'{source}' is not a file or directory")
    if recursive:
        found = (f for f in source.rglob("*") if f.is_file())
    else:
        found = (f for f in source.iterdir() if f.is_file())
    return sorted(str(f) for f in found if f.suffix.lower() in exts)


#: A dry run lists at most this many skipped files (the count is always exact).
_SKIPPED_LISTED = 100


def _skipped_files(source: Path, recursive: bool, matched: list[str]) -> tuple[list[str], int]:
    """Files under ``source`` that the media filter leaves out: ``(first few paths, total)``."""
    if source.is_file():
        return [], 0
    walker = source.rglob("*") if recursive else source.iterdir()
    keep = set(matched)
    skipped = sorted(str(f) for f in walker if f.is_file() and str(f) not in keep)
    return skipped[:_SKIPPED_LISTED], len(skipped)


def _missing_bins(mp, parts, planned: set[str]) -> list[str]:
    """Paths of the bins ``ensure_bin_path`` would create for ``parts`` (read-only).

    ``planned`` holds paths an earlier call of this plan already counts as created, so a
    second directory under the same new bin does not list it twice.
    """
    current = mp.GetRootFolder()
    prefix = current.GetName() or ""
    new: list[str] = []
    for part in parts:
        path = f"{prefix}/{part}"
        sub = None
        if current is not None:  # below a bin that does not exist yet nothing can exist
            sub = next((s for s in current.GetSubFolderList() or [] if s.GetName() == part), None)
        if sub is None and path not in planned:
            new.append(path)
            planned.add(path)
        current, prefix = sub, path
    return new


def _ingest_media_plan(
    mp, source, source_path, files, target_bin, create_bin, metadata, recursive, media_types
) -> dict:
    """What ``cutmaster_ingest_media`` would do, with the same refusals; reads Resolve only."""
    would_create: list[str] = []
    if not target_bin:
        where = bin_path_of(mp, mp.GetCurrentFolder() or mp.GetRootFolder())
    else:
        try:
            where = bin_path_of(mp, addressing.resolve_bin(mp, target_bin, allow_root=True))
        except AddressNotFound:
            if not create_bin:
                raise AddressNotFound(
                    f"Bin '{target_bin}' not found. Set create_bin=True to create it.",
                    unresolved=[target_bin],
                ) from None
            parts = target_bin.strip("/").split("/")
            if parts and parts[0] == mp.GetRootFolder().GetName():
                parts = parts[1:]
            would_create = _missing_bins(mp, parts, set())
            where = "/".join([mp.GetRootFolder().GetName(), *parts])
    skipped, skipped_total = _skipped_files(source, recursive, files)
    plan = {
        "dry_run": True,
        "scanned": len(files),
        "files": files,
        "skipped": skipped,
        "skipped_count": skipped_total,
        "would_import": len(files),
        "source": source_path,
        "target_bin": where,
        "would_create_bins": would_create,
    }
    if metadata:
        plan["metadata"] = {"keys": list(metadata), "values": metadata, "clips": len(files)}
        if "Reel Name" in metadata:
            plan["metadata"]["hint"] = REEL_NAME_HINT
    return plan


@mcp.tool
@safe_resolve_call
def cutmaster_ingest_media(
    source_path: str,
    target_bin: str = "",
    create_bin: bool = False,
    set_metadata: dict | None = None,
    recursive: bool = False,
    media_types: str = "all",
    dry_run: bool = False,
) -> str:
    """Import media from a folder into the media pool with optional organisation.

    This workflow:
    1. Scans the source path for media files
    2. Creates the target bin if requested
    3. Imports all matching files into the bin (the current bin is put back afterwards)
    4. Optionally sets metadata on all imported clips, reading each key back

    Returns ``{scanned, imported, missing, items:[{name, unique_id}], ...}``;
    with ``set_metadata`` also ``metadata_verified`` per clip.  ``Reel Name`` is
    dropped by Resolve while the project derives reel names automatically
    (General Options > "Assist using reel names from the:").

    Args:
        source_path: Absolute path to folder or file(s) to import.
        target_bin: Target bin path (e.g. 'Footage/Day1') or id. Uses current bin if empty.
        create_bin: Create the target bin if it doesn't exist.
        set_metadata: Optional dict (or JSON string) of metadata to apply to all
                      imported clips (e.g. {"Scene": "1", "Comments": "Interview"}).
        recursive: Scan sub-folders for media files.
        media_types: Filter — 'all', 'video', 'audio', or 'image' (applies to a single file too).
        dry_run: Report the plan (files found, files the filter skips, bins that would be created,
                 metadata that would be written) and change nothing; Resolve is only read.
    """
    if media_types not in _MEDIA_TYPES:
        raise InvalidAddress(
            f"Invalid media_types {media_types!r}. Allowed: {', '.join(_MEDIA_TYPES)}"
        )
    metadata = _metadata_dict(set_metadata)
    source = Path(source_path)
    if not source.exists():
        raise AddressNotFound(
            f"Source path '{source_path}' does not exist.", unresolved=[source_path]
        )
    files = _scan(source, recursive, media_types)
    if not files:
        raise AddressNotFound(
            f"No matching media files found in '{source_path}' (filter: {media_types}).",
            unresolved=[source_path],
        )

    _, _, mp = _boilerplate()
    if dry_run:
        return json.dumps(
            _ingest_media_plan(
                mp,
                source,
                source_path,
                files,
                target_bin,
                create_bin,
                metadata,
                recursive,
                media_types,
            ),
            indent=2,
        )
    created: list[str] = []
    target = None
    # AddSubFolder makes each new bin current (measured 21.2.1.7), so the original bin is
    # restored around the whole call, not just around the import.
    with context.restoring_folder(mp):
        if target_bin:
            try:
                target = addressing.resolve_bin(mp, target_bin, allow_root=True)
            except AddressNotFound:
                if not create_bin:
                    raise AddressNotFound(
                        f"Bin '{target_bin}' not found. Set create_bin=True to create it.",
                        unresolved=[target_bin],
                    ) from None
                parts = target_bin.strip("/").split("/")
                if parts and parts[0] == mp.GetRootFolder().GetName():
                    parts = parts[1:]
                target = ensure_bin_path(mp, parts, created)

        report = checked_import(mp, files, target)
    if not report["imported"]:
        raise WriteNotApplied(
            f"Resolve imported nothing from {len(files)} file(s) in '{source_path}'. "
            "Check file paths and formats."
        )

    result = {
        "scanned": len(files),
        "imported": report["imported"],
        "missing": report["missing"],
        "items": report["items"],
        "source": source_path,
        "target_bin": report["bin"] if target_bin else "(current bin)",
        "bins_created": created,
    }
    for key in ("misplaced", "not_imported", "not_imported_files"):
        if key in report:
            result[key] = report[key]

    if metadata:
        by_id = {c.GetUniqueId(): c for _, c in addressing.walk_clips(mp.GetRootFolder())}
        verified = []
        for row in report["items"]:
            clip = by_id.get(row["unique_id"])
            if clip is None:
                verified.append({**row, "verified": None, "mismatched": list(metadata)})
                continue
            outcome = apply_metadata_checked(clip, metadata)
            entry = {**row, "verified": outcome["verified"], "mismatched": outcome["mismatched"]}
            if outcome.get("hint"):
                entry["hint"] = REEL_NAME_HINT
            verified.append(entry)
        result["metadata_verified"] = verified
        result["metadata_applied"] = sum(1 for v in verified if v["verified"])
        result["metadata_keys"] = list(metadata)
    return json.dumps(result, indent=2)


def _ingest_with_bins_plan(mp, source: Path, source_path: str) -> dict:
    """What ``cutmaster_ingest_with_bins`` would do, in the same walk order; reads Resolve only."""
    all_exts = _MEDIA_TYPES["all"]
    would_create: list[str] = []
    planned: set[str] = set()
    per_bin: dict[str, int] = {}
    skipped: list[str] = []
    skipped_total = 0
    for dirpath, dirnames, filenames in os.walk(source):
        dirnames.sort()
        media = [f for f in filenames if Path(f).suffix.lower() in all_exts]
        others = sorted(os.path.join(dirpath, f) for f in filenames if f not in media)
        skipped_total += len(others)
        skipped.extend(others[: max(0, _SKIPPED_LISTED - len(skipped))])
        if not media:
            continue
        rel = os.path.relpath(dirpath, source_path)
        parts = [source.name] if rel == "." else [source.name, *Path(rel).parts]
        would_create.extend(_missing_bins(mp, parts, planned))
        key = "/".join([mp.GetRootFolder().GetName(), *parts])
        per_bin[key] = per_bin.get(key, 0) + len(media)
    return {
        "dry_run": True,
        "total_would_import": sum(per_bin.values()),
        "would_create_bins": would_create,
        "would_import_per_bin": per_bin,
        "skipped": skipped,
        "skipped_count": skipped_total,
        "source": source_path,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_ingest_with_bins(
    source_path: str,
    bin_by: str = "subfolder",
    dry_run: bool = False,
) -> str:
    """Import media and auto-organise into bins based on folder structure.

    Creates bins mirroring the source directory structure and imports each
    folder's media into its corresponding bin.  Bins that already exist are
    reused (``AddSubFolder`` would add a duplicate), so running the same ingest
    twice does not double the bins.  If a bin cannot be created the directory is
    skipped and named in ``errors``; its files never land in a parent bin.  The
    current bin is restored afterwards.

    Returns ``{bins_created: [paths], imported_per_bin: {path: count},
    total_imported, errors, ...}``.  ``dry_run`` returns the same plan as
    ``{would_create_bins, would_import_per_bin, total_would_import, skipped, ...}`` and
    changes nothing (Resolve is only read).

    Args:
        source_path: Root folder to scan.
        bin_by: Organisation strategy — only 'subfolder' (bins matching the
                source folder structure) is supported.
        dry_run: Report the plan without creating bins or importing.
    """
    if bin_by != "subfolder":
        raise InvalidAddress(f"Invalid bin_by {bin_by!r}. Only 'subfolder' is supported.")
    source = Path(source_path)
    if not source.is_dir():
        raise InvalidAddress(f"'{source_path}' is not a directory.")
    _, _, mp = _boilerplate()

    all_exts = _MEDIA_TYPES["all"]
    bins_created: list[str] = []
    imported_per_bin: dict[str, int] = {}
    errors: list[dict] = []
    misplaced: list[dict] = []
    total = 0

    if dry_run:
        return json.dumps(_ingest_with_bins_plan(mp, source, source_path), indent=2)

    with context.restoring_folder(mp):  # AddSubFolder makes each new bin current (21.2.1.7)
        for dirpath, dirnames, filenames in os.walk(source):
            dirnames.sort()  # a stable order: bins are created in the same order on every run
            media_files = sorted(
                os.path.join(dirpath, f) for f in filenames if Path(f).suffix.lower() in all_exts
            )
            if not media_files:
                continue
            rel = os.path.relpath(dirpath, source_path)
            parts = [source.name] if rel == "." else [source.name, *Path(rel).parts]
            try:
                folder = ensure_bin_path(mp, parts, bins_created)
                report = checked_import(mp, media_files, folder)
            except (WriteNotApplied, AddressNotFound) as exc:
                errors.append({"directory": dirpath, "error": str(exc)})
                continue
            key = "/".join([mp.GetRootFolder().GetName(), *parts])
            imported_per_bin[key] = imported_per_bin.get(key, 0) + report["imported"]
            total += report["imported"]
            misplaced.extend(report.get("misplaced", []))

    if errors and not total:
        raise WriteNotApplied(f"nothing was imported; {json.dumps(errors)}")
    result = {
        "total_imported": total,
        "bins_created": bins_created,
        "imported_per_bin": imported_per_bin,
        "errors": errors,
        "source": source_path,
    }
    if misplaced:
        result["misplaced"] = misplaced
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Phase 4: sort clips into bins by a property, copy metadata between clips
# ---------------------------------------------------------------------------


def _clip_value(clip, key: str) -> str:
    """The clip's value for ``key``: its property if set, else its metadata field ('' if neither)."""
    value = compat.get_clip_property(clip).get(key)
    if value in (None, ""):
        value = (compat.get_metadata(clip) or {}).get(key)
    return "" if value is None else str(value).strip()


def _relative_parts(value: str, mapping: dict) -> list[str]:
    """Bin names below the parent for one value: a mapped path, or the value as one name."""
    if value in mapping:
        parts = [p for p in str(mapping[value]).strip("/").split("/") if p.strip()]
        if not parts:
            raise InvalidAddress(f"mapping[{value!r}] is empty; give a bin name")
        return parts
    return [value.replace("/", "-")]


def _parent_parts(mp, parent: str) -> list[str]:
    """Names below the root for the parent bin path ('' parts means the root)."""
    names = parent.split("/") if parent else []
    return names[1:] if names and names[0] == (mp.GetRootFolder().GetName() or "") else names


def _existing_bin(mp, parts):
    """The bin at ``parts`` below the root, or None (never creates)."""
    current = mp.GetRootFolder()
    for part in parts:
        current = next((s for s in current.GetSubFolderList() or [] if s.GetName() == part), None)
        if current is None:
            return None
    return current


@mcp.tool
@safe_resolve_call
def cutmaster_organize_clips(
    by: str,
    folder_id: str = "",
    bin_path: str = "",
    clip_ids: list[str] | None = None,
    parent_id: str = "",
    parent_path: str = "",
    mapping: dict | None = None,
    unmatched_bin: str = "",
    create_missing: bool = True,
    dry_run: bool = False,
) -> str:
    """Sort media pool clips into bins by a property or metadata value (``Resolution``, ``FPS``, ``Scene``).

    One bin per distinct value of the ``by`` key, under the parent bin; a clip already in its bin stays.
    The value is the clip property of that name, else the metadata field.  Every clip and bin is
    resolved and planned before anything moves, so a miss changes nothing; each move is read back; the
    current bin is restored.  Clips with no value stay where they are unless ``unmatched_bin`` names
    a bin for them.  ``dry_run`` returns the plan.  Bins are reused, never duplicated.

    Args:
        by: Property or metadata key to group by (e.g. ``Resolution``, ``FPS``, ``Type``, ``Scene``).
        folder_id: Source bin id (preferred): its own clips, not its sub-bins.  Default: the current bin.
        bin_path: Source bin path, as an alternative to ``folder_id``.
        clip_ids: Sort these clips instead of a bin.
        parent_id: Bin that receives the new bins (default: the source bin; the current bin with ``clip_ids``).
        parent_path: Parent bin path, as an alternative to ``parent_id``.
        mapping: ``{value: bin name}`` to name a bin differently (a ``/`` path makes nested bins).
        unmatched_bin: Bin name (below the parent) for clips that have no value.
        create_missing: Create bins that do not exist; false refuses a plan that needs one.
        dry_run: Return the plan and change nothing.
    """
    if not isinstance(by, str) or not by.strip():
        raise InvalidAddress("by must be a property or metadata key such as 'Resolution'")
    if mapping is not None and not isinstance(mapping, dict):
        raise InvalidAddress(
            f"mapping must be an object {{value: bin name}}, got {type(mapping).__name__}"
        )
    mapping = {str(k): v for k, v in (mapping or {}).items()}
    if clip_ids is not None and (folder_id or bin_path):
        raise InvalidAddress("give clip_ids or a source bin, not both")

    _, _, mp = _boilerplate()
    root = mp.GetRootFolder()
    where = {c.GetUniqueId(): p for p, c in addressing.walk_clips(root)}
    if clip_ids is not None:
        clips = _resolve_clips(mp, clip_ids)
        source = None
    else:
        source = (
            _resolve_bin(mp, bin_path, folder_id, allow_root=True)
            if (bin_path or folder_id)
            else (mp.GetCurrentFolder() or root)
        )
        clips = list(source.GetClipList() or [])
    if parent_id or parent_path:
        parent_folder = _resolve_bin(mp, parent_path, parent_id, allow_root=True)
    else:
        parent_folder = source or mp.GetCurrentFolder() or root
    parent = _bin_path(mp, parent_folder)
    base = _parent_parts(mp, parent)

    groups: dict[tuple, list] = {}
    unmatched = []
    for clip in clips:
        value = _clip_value(clip, by)
        if value:
            groups.setdefault(tuple(base + _relative_parts(value, mapping)), []).append(
                (value, clip)
            )
        elif unmatched_bin.strip():
            rel = [p for p in unmatched_bin.strip("/").split("/") if p]
            groups.setdefault(tuple(base + rel), []).append(("", clip))
        else:
            unmatched.append({"name": clip.GetName(), "unique_id": clip.GetUniqueId()})

    planned: set[str] = set()
    would_create: list[str] = []
    plan_rows, to_move, already = [], [], []
    for parts, members in groups.items():
        folder = _existing_bin(mp, parts)
        new = _missing_bins(mp, list(parts), planned)
        would_create.extend(new)
        target_id = folder.GetUniqueId() if folder else None
        row = {
            "bin": "/".join([root.GetName() or "", *parts]),
            "exists": folder is not None,
            "value": members[0][0],
            "clips": [],
        }
        moving = []
        for _value, clip in members:
            uid = clip.GetUniqueId()
            entry = {"name": clip.GetName(), "unique_id": uid, "from": where.get(uid, "")}
            if target_id and where.get(uid) == row["bin"]:
                already.append(entry)
                continue
            row["clips"].append(entry)
            moving.append(clip)
        if moving:
            to_move.append((parts, moving))
        plan_rows.append(row)
    if would_create and not create_missing:
        raise AddressNotFound(
            f"{len(would_create)} bin(s) would have to be created and create_missing is false: "
            f"{would_create}",
            unresolved=would_create,
        )
    plan = {
        "by": by,
        "parent": parent,
        "clips_considered": len(clips),
        "bins": plan_rows,
        "would_create_bins": would_create,
        "already_in_place": already,
        "unmatched": unmatched,
    }
    if dry_run:
        return json.dumps({"dry_run": True, **plan}, indent=2)

    created: list[str] = []
    moved = []
    with context.restoring_folder(mp):  # AddSubFolder makes each new bin current (21.2.1.7)
        for parts, members in to_move:
            folder = ensure_bin_path(mp, list(parts), created)
            mp.MoveClips(members, folder)
            moved.append((folder, members))
    now = {c.GetUniqueId(): p for p, c in addressing.walk_clips(root)}
    report, failed = [], []
    for folder, members in moved:
        target = _bin_path(mp, folder)
        for clip in members:
            uid = clip.GetUniqueId()
            ok = now.get(uid) == target
            row = {
                "name": clip.GetName(),
                "unique_id": uid,
                "from": where.get(uid, ""),
                "to": target,
            }
            report.append(row)
            if not ok:
                failed.append({**row, "now": now.get(uid)})
    if failed:
        raise WriteNotApplied(
            f"MoveClips did not put {len(failed)} of {len(report)} clip(s) where planned: "
            f"{json.dumps(failed)}; moved so far: {json.dumps(report)}"
        )
    return json.dumps(
        {
            "by": by,
            "parent": parent,
            "clips_considered": len(clips),
            "created_bins": created,
            "moved": report,
            "already_in_place": already,
            "unmatched": unmatched,
            "verified": True,
        },
        indent=2,
    )


#: Metadata fields that name the clip itself.  ``cutmaster_copy_clip_metadata`` leaves them out
#: unless the caller lists them in ``keys``, so a copy never renames or re-reels the targets.
_IDENTITY_KEYS = frozenset({"Clip Name", "File Name", "Reel Name"})


def _filled(values: dict | None) -> dict:
    """The fields of a metadata dict that have a value."""
    return {k: v for k, v in (values or {}).items() if v not in (None, "")}


def _copy_into(target, wanted: dict, current: dict, overwrite: bool, third_party: bool) -> dict:
    """Write ``wanted`` fields to ``target`` (verified); ``{written, skipped, failed, previous}``."""
    skipped = {}
    write = {}
    for key, value in wanted.items():
        if not overwrite and key in _filled(current):
            skipped[key] = "the target already has a value"
        else:
            write[key] = value
    out = {"written": {}, "skipped": skipped, "failed": [], "previous": {}}
    if not write:
        return out
    outcome = apply_metadata_checked(target, write, third_party=third_party)
    out["failed"] = outcome["mismatched"]
    out["written"] = {k: v for k, v in write.items() if k not in outcome["mismatched"]}
    out["previous"] = {k: current.get(k, "") for k in out["written"]}
    if outcome.get("hint"):
        out["hint"] = outcome["hint"]
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_copy_clip_metadata(
    source_id: str = "",
    source_name: str = "",
    target_ids: list[str] | None = None,
    target_names: list[str] | None = None,
    keys: list[str] | None = None,
    overwrite: bool = False,
    include_third_party: bool = True,
) -> str:
    """Copy metadata (Description, Keywords, Comments ...) from one media pool clip to others.

    Reads the source's metadata and third-party metadata, writes the fields that have a value to each
    target and reads every one back.  By default only fields the target has empty are filled
    (``overwrite=false``); with ``overwrite=true`` the replaced values come back as ``previous`` per
    target so the copy can be undone.  ``Clip Name``, ``File Name`` and ``Reel Name`` are left out
    unless listed in ``keys``.  Every clip is resolved first (a miss changes nothing); a field Resolve
    accepts but does not keep is an error that carries the full report.

    Args:
        source_id: Source clip unique id (preferred).
        source_name: Source clip name (ambiguous names are an error).
        target_ids: Target clip unique ids (preferred).
        target_names: Target clip names.
        keys: Only these fields (standard or third-party names).
        overwrite: Replace fields the target already has.
        include_third_party: Copy third-party metadata too.
    """
    if keys is not None and (
        isinstance(keys, str) or not isinstance(keys, list | tuple) or not keys
    ):
        raise InvalidAddress("keys must be a non-empty list of field names")
    _, _, mp = _boilerplate()
    source = _resolve_clip(mp, source_id, source_name)
    targets = _resolve_clips(mp, target_ids, target_names)
    if any(t.GetUniqueId() == source.GetUniqueId() for t in targets):
        raise InvalidAddress("the source clip is also in the target list")

    standard = _filled(compat.get_metadata(source))
    third = _filled(source.GetThirdPartyMetadata()) if include_third_party else {}
    if keys is None:
        standard = {k: v for k, v in standard.items() if k not in _IDENTITY_KEYS}
    else:
        standard = {k: v for k, v in standard.items() if k in keys}
        third = {k: v for k, v in third.items() if k in keys}
    not_on_source = [k for k in keys or [] if k not in standard and k not in third]
    if not standard and not third:
        raise InvalidAddress(
            "the source has no values to copy"
            + (f" for keys {list(keys)}" if keys else " (identity fields are left out)")
        )

    rows, failed = [], False
    for target in targets:
        std_out = _copy_into(target, standard, compat.get_metadata(target) or {}, overwrite, False)
        tp_out = (
            _copy_into(target, third, target.GetThirdPartyMetadata() or {}, overwrite, True)
            if third
            else None
        )
        row = {
            "unique_id": target.GetUniqueId(),
            "name": target.GetName(),
            "metadata": std_out,
            "third_party": tp_out,
            "verified": not std_out["failed"] and not (tp_out and tp_out["failed"]),
        }
        failed = failed or not row["verified"]
        rows.append(row)
    report = {
        "source": {"unique_id": source.GetUniqueId(), "name": source.GetName()},
        "keys_offered": sorted({*standard, *third}),
        "not_on_source": not_on_source,
        "targets": rows,
    }
    if failed:
        raise WriteNotApplied(f"metadata copy not applied everywhere: {json.dumps(report)}")
    return json.dumps(report, indent=2)
