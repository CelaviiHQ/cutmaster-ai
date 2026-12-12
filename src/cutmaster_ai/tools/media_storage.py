"""Media storage tools — volumes, file browsing, and import to media pool."""

from __future__ import annotations

import json
from typing import Any

from .. import compat
from ..config import mcp
from ..errors import (
    InvalidAddress,
    ResolveNotRunning,
    ScriptingUnavailable,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import _boilerplate, get_resolve


def _storage():
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    ms = resolve.GetMediaStorage()
    if not ms:
        raise ScriptingUnavailable("Could not access Media Storage.")
    return ms


@mcp.tool
@safe_resolve_call
def cutmaster_list_volumes() -> str:
    """List all mounted media storage volumes."""
    volumes = _storage().GetMountedVolumeList() or []
    if not volumes:
        return "No mounted volumes found."
    return "Mounted volumes:\n" + "\n".join(f"  - {v}" for v in volumes)


@mcp.tool
@safe_resolve_call
def cutmaster_browse_storage(path: str) -> str:
    """List sub-folders in a media storage path.

    Args:
        path: Absolute path to browse (e.g. '/Volumes/Media').
    """
    folders = _storage().GetSubFolderList(path) or []
    if not folders:
        return f"No sub-folders found at {path}."
    return f"Sub-folders in {path}:\n" + "\n".join(f"  - {f}" for f in folders)


@mcp.tool
@safe_resolve_call
def cutmaster_list_files_in_storage(path: str, limit: int = 100, offset: int = 0) -> str:
    """List files in a media storage path, one page at a time.

    Returns ``{path, total, shown, offset, truncated, files}``; ``truncated`` is
    True when more files follow the page (raise ``offset`` to read on).

    Args:
        path: Absolute path to list files from.
        limit: Maximum files to return (default 100).
        offset: Files to skip from the start.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise InvalidAddress("limit must be a positive whole number.")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise InvalidAddress("offset must be a whole number of zero or more.")
    files = list(_storage().GetFileList(path) or [])
    page = files[offset : offset + limit]
    return json.dumps(
        {
            "path": path,
            "total": len(files),
            "shown": len(page),
            "offset": offset,
            "truncated": offset + len(page) < len(files),
            "files": [str(f) for f in page],
        },
        indent=2,
    )


def _item_infos(paths: list[str] | None, item_infos: list[dict] | None) -> list[dict[str, Any]]:
    """Validated ``[{media, startFrame?, endFrame?}]`` from either argument."""
    if bool(paths) == bool(item_infos):
        raise InvalidAddress("give exactly one of paths or item_infos.")
    rows: list[dict[str, Any]] = []
    for i, entry in enumerate(item_infos or [{"media": p} for p in paths or []]):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("media"), str)
            or not entry["media"]
        ):
            raise InvalidAddress(f"entry {i}: needs a 'media' path, got {entry!r}.")
        unknown = set(entry) - {"media", "startFrame", "endFrame"}
        if unknown:
            raise InvalidAddress(f"entry {i}: unknown key(s) {sorted(unknown)}.")
        row: dict[str, Any] = {"media": entry["media"]}
        for key in ("startFrame", "endFrame"):
            if key in entry:
                value = entry[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise InvalidAddress(f"entry {i}: {key} must be a whole number of 0 or more.")
                row[key] = value
        if "startFrame" in row and "endFrame" in row and row["startFrame"] > row["endFrame"]:
            raise InvalidAddress(f"entry {i}: startFrame is after endFrame.")
        rows.append(row)
    return rows


@mcp.tool
@safe_resolve_call
def cutmaster_import_from_storage(
    paths: list[str] | None = None, item_infos: list[dict] | None = None
) -> str:
    """Import media files from storage directly into the current media pool folder.

    Give ``paths`` for whole files, or ``item_infos`` for a bounded range of a
    clip.  Either way Resolve is sent the canonical ``[{"media": path}]`` form.
    Returns the folder the items landed in and the created item names, and says
    when the count differs from the request.

    Args:
        paths: Absolute file paths to import whole.
        item_infos: ``[{media, startFrame?, endFrame?}]``; with frames the pool
            item covers only that range (``endFrame`` is inclusive on 21.1.1).
    """
    rows = _item_infos(paths, item_infos)
    _, project, media_pool = _boilerplate()
    ms = _storage()
    folder = media_pool.GetCurrentFolder()
    if any("startFrame" in r or "endFrame" in r for r in rows):
        # compat only wraps whole paths; frame ranges need the dict rows as given.
        items = ms.AddItemListToMediaPool(rows)
    else:
        items = compat.add_item_list_to_media_pool(ms, [r["media"] for r in rows])
    items = [i for i in (items or []) if i is not None]
    if not items:
        raise WriteNotApplied("Failed to import media. Check file paths and formats.")
    names = [i.GetName() for i in items]
    out: dict[str, Any] = {
        "imported": len(items),
        "requested": len(rows),
        "folder": folder.GetName() if folder else None,
        "items": names,
    }
    if len(items) != len(rows):
        out["warning"] = f"{len(rows)} requested but {len(items)} imported."
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_reveal_in_storage(path: str) -> str:
    """Reveal a file or folder in the Media Storage browser.

    Args:
        path: Absolute path to reveal.
    """
    if not _storage().RevealInStorage(path):
        raise WriteNotApplied(f"Failed to reveal {path}.")
    return f"Revealed {path} in Media Storage."
