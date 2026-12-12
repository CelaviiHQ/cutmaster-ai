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

from .. import addressing, context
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
    apply_metadata_checked,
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


@mcp.tool
@safe_resolve_call
def cutmaster_ingest_media(
    source_path: str,
    target_bin: str = "",
    create_bin: bool = False,
    set_metadata: dict | None = None,
    recursive: bool = False,
    media_types: str = "all",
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


@mcp.tool
@safe_resolve_call
def cutmaster_ingest_with_bins(
    source_path: str,
    bin_by: str = "subfolder",
) -> str:
    """Import media and auto-organise into bins based on folder structure.

    Creates bins mirroring the source directory structure and imports each
    folder's media into its corresponding bin.  Bins that already exist are
    reused (``AddSubFolder`` would add a duplicate), so running the same ingest
    twice does not double the bins.  If a bin cannot be created the directory is
    skipped and named in ``errors``; its files never land in a parent bin.  The
    current bin is restored afterwards.

    Returns ``{bins_created: [paths], imported_per_bin: {path: count},
    total_imported, errors, ...}``.

    Args:
        source_path: Root folder to scan.
        bin_by: Organisation strategy — only 'subfolder' (bins matching the
                source folder structure) is supported.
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
