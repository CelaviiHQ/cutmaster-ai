"""Gallery tools — still albums, stills management, export/import, power grades."""

import json
import os
import shutil
import uuid

from ..config import mcp
from ..errors import (
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, resolve_safe_dir_ex
from ..utils.paths import confine_output_path

#: Still file formats ``ExportStills`` is documented to take (research; 21.2.1 docs list none).
#: Each is probed on the build in use before it is trusted.
STILL_FORMATS = ("dpx", "cin", "tif", "jpg", "png", "ppm", "bmp", "xpm", "drx")
_SUFFIXES = {"tif": (".tif", ".tiff"), "jpg": (".jpg", ".jpeg")}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gallery(project):
    gallery = project.GetGallery()
    if not gallery:
        raise ResolveError(
            "Could not access the Gallery.", code="NO_GALLERY", category="not_connected"
        )
    return gallery


def _album_name(gallery, album):
    return gallery.GetAlbumName(album) if api_has(gallery, "GetAlbumName") else None


def _albums(gallery, power_grade: bool) -> list:
    getter = gallery.GetGalleryPowerGradeAlbums if power_grade else gallery.GetGalleryStillAlbums
    return list(getter() or [])


def _get_album(gallery, album_index=None, power_grade=False):
    """The album at ``album_index`` of the still or PowerGrade albums; default: the current one."""
    if album_index is None:
        if power_grade:
            raise InvalidAddress("give album_index to address a PowerGrade album")
        album = gallery.GetCurrentStillAlbum()
        if not album:
            raise ResolveError(
                "No current album selected.", code="NO_CURRENT_ALBUM", category="not_applied"
            )
        return album
    albums = _albums(gallery, power_grade)
    kind = "PowerGrade album" if power_grade else "album"
    if isinstance(album_index, bool) or not isinstance(album_index, int):
        raise InvalidAddress("album_index must be an integer")
    if not albums:
        raise InvalidAddress(f"There is no {kind} in the Gallery.")
    if not 0 <= album_index < len(albums):
        raise InvalidAddress(f"{kind} index {album_index} is outside 0..{len(albums) - 1}")
    return albums[album_index]


def _check_indices(indices, count: int, what: str = "still") -> list[int]:
    """Validate the whole list; one bad index refuses the call (negatives are not 'last')."""
    if not indices:
        raise InvalidAddress(f"give at least one {what} index")
    bad = [
        i for i in indices if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count
    ]
    if bad:
        raise InvalidAddress(f"invalid {what} indices {bad}; valid are 0..{count - 1}")
    return list(dict.fromkeys(indices))


def _album_record(gallery, album, index, current=None) -> dict:
    return {
        "index": index,
        "name": _album_name(gallery, album),
        "still_count": len(album.GetStills() or []),
        "current": current,
    }


def _still_label(album, still):
    return album.GetLabel(still) if api_has(album, "GetLabel") else None


# ---------------------------------------------------------------------------
# Albums
# ---------------------------------------------------------------------------


def _album_records(gallery) -> list[dict]:
    albums = _albums(gallery, False)
    cur = gallery.GetCurrentStillAlbum()
    flags = [a == cur for a in albums]
    if cur and not any(flags):
        cur_name = _album_name(gallery, cur)
        flags = [_album_name(gallery, a) == cur_name for a in albums]
    return [_album_record(gallery, a, i, flags[i]) for i, a in enumerate(albums)]


@mcp.tool
@safe_resolve_call
def cutmaster_list_gallery_albums() -> str:
    """List all still albums in the gallery as ``[{index, name, still_count, current}]``."""
    _, project, _ = _boilerplate()
    records = _album_records(_gallery(project))
    return json.dumps({"albums": records, "count": len(records)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_album() -> str:
    """Get the currently selected still album as ``{index, name, still_count, current}``."""
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    if not gallery.GetCurrentStillAlbum():
        raise ResolveError(
            "No current album selected.", code="NO_CURRENT_ALBUM", category="not_applied"
        )
    current = next((r for r in _album_records(gallery) if r["current"]), None)
    if current is None:
        album = gallery.GetCurrentStillAlbum()
        current = _album_record(gallery, album, None, True)
    return json.dumps(current, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_current_album(album_index: int) -> str:
    """Set the current still album by index and read it back.

    Args:
        album_index: 0-based album index from cutmaster_list_gallery_albums.
    """
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index)
    ok = gallery.SetCurrentStillAlbum(album)
    now = next((r for r in _album_records(gallery) if r["current"]), None)
    if now is None or now["index"] != album_index:
        raise WriteNotApplied(
            f"SetCurrentStillAlbum returned {ok!r} but album {album_index} is not current."
        )
    return json.dumps({"requested": album_index, "readback": now, "verified": True}, indent=2)


# ---------------------------------------------------------------------------
# Power grade albums
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_power_grade_albums() -> str:
    """List all power grade albums as ``[{index, name, still_count}]``."""
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    albums = _albums(gallery, True)
    records = [_album_record(gallery, a, i) for i, a in enumerate(albums)]
    for r in records:
        r.pop("current")
    return json.dumps({"power_grade_albums": records, "count": len(records)}, indent=2)


# ---------------------------------------------------------------------------
# Stills
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_stills(album_index: int | None = None, power_grade: bool = False) -> str:
    """List the stills of an album (default: the current one) without changing the current album.

    Args:
        album_index: 0-based index into the still albums (or PowerGrade albums).
        power_grade: Address a PowerGrade album instead.
    """
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    stills = album.GetStills() or []
    rows = [{"index": i, "label": _still_label(album, s)} for i, s in enumerate(stills)]
    return json.dumps({"stills": rows, "count": len(rows)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_still_label(
    still_index: int,
    label: str,
    album_index: int | None = None,
    power_grade: bool = False,
) -> str:
    """Set the label on a still of an album (default: the current one) and read it back.

    Args:
        still_index: 0-based still index.
        label: Label text.
        album_index: 0-based album index (default: current album).
        power_grade: Address a PowerGrade album instead.
    """
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    stills = album.GetStills() or []
    (idx,) = _check_indices([still_index], len(stills))
    ok = album.SetLabel(stills[idx], label)
    read = _still_label(album, stills[idx])
    if read is not None and read != label:
        raise WriteNotApplied(f"SetLabel returned {ok!r} but the still reads back {read!r}.")
    if read is None and not ok:
        raise WriteNotApplied("Resolve refused to set the label.")
    return json.dumps({"requested": label, "readback": read, "verified": read == label}, indent=2)


def _unique_target(folder: str, name: str) -> str:
    stem, ext = os.path.splitext(name)
    target, n = os.path.join(folder, name), 1
    while os.path.exists(target):
        target = os.path.join(folder, f"{stem}-{n}{ext}")
        n += 1
    return target


@mcp.tool
@safe_resolve_call
def cutmaster_export_stills(
    output_path: str,
    still_indices: list[int] | None = None,
    prefix: str = "still",
    format: str = "dpx",
    album_index: int | None = None,
    power_grade: bool = False,
) -> str:
    """Export stills of an album (default: the current one) to files.

    ``ExportStills`` returns False and writes nothing unless the Gallery panel is visible on
    the Color page, so open the Gallery there first. Files are written to a private subfolder
    and moved into ``output_path`` under names that do not collide; only files this call
    produced are touched, and the call fails when the count does not match. Format ``drx``
    exports the stills' grades. For a plain image of the current frame use
    ``cutmaster_export_current_frame`` (no Gallery panel needed).

    Args:
        output_path: Directory to export stills to (created if missing).
        still_indices: 0-based indices of stills to export (all if omitted).
        prefix: Filename prefix.
        format: One of dpx, cin, tif, jpg, png, ppm, bmp, xpm, drx.
        album_index: 0-based album index (default: current album).
        power_grade: Address a PowerGrade album instead.
    """
    if not output_path or not str(output_path).strip():
        raise InvalidAddress("output_path must not be empty")
    fmt = str(format).lower()
    if fmt not in STILL_FORMATS:
        raise InvalidAddress(f"format must be one of {', '.join(STILL_FORMATS)}")
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    stills = album.GetStills() or []
    if not stills:
        raise InvalidAddress("There are no stills in that album.")
    selected = (
        [stills[i] for i in _check_indices(still_indices, len(stills))]
        if still_indices is not None
        else list(stills)
    )

    safe_path, redirect = resolve_safe_dir_ex(output_path)
    out_dir = confine_output_path(safe_path)
    os.makedirs(out_dir, exist_ok=True)
    stage = os.path.join(out_dir, f".cutmaster-stage-{uuid.uuid4().hex[:8]}")
    os.makedirs(stage)
    moved: list[str] = []
    try:
        ok = album.ExportStills(selected, stage, prefix, fmt)
        produced = sorted(os.listdir(stage))
        if not ok and not produced:
            raise ResolveError(
                "ExportStills wrote nothing: the Gallery panel is probably closed. "
                "Open the Gallery on the Color page and retry.",
                code="GALLERY_PANEL_CLOSED",
                category="not_applied",
                remediation="Color page > Gallery (top left) must be visible.",
            )
        for name in produced:
            target = _unique_target(out_dir, name)
            shutil.move(os.path.join(stage, name), target)
            moved.append(target)
    finally:
        try:
            os.rmdir(stage)  # only ours, and only when empty
        except OSError:
            pass
    suffixes = _SUFFIXES.get(fmt, (f".{fmt}",))
    wanted = [m for m in moved if m.lower().endswith(suffixes)]
    if len(wanted) != len(selected):
        raise WriteNotApplied(
            f"Exported {len(wanted)} {fmt} file(s) for {len(selected)} still(s); "
            f"files left in {out_dir}: {moved}"
        )
    return json.dumps(
        {"directory": out_dir, "files": moved, "format": fmt, "note": redirect}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_import_stills(
    file_paths: list[str],
    album_index: int | None = None,
    power_grade: bool = False,
) -> str:
    """Import still files into an album (default: the current one).

    ``ImportStills`` answers True when at least one file imported, so the album's still count
    is compared before and after and the paths that did not import are listed.

    Args:
        file_paths: List of image file paths to import.
        album_index: 0-based album index (default: current album).
        power_grade: Address a PowerGrade album instead.
    """
    if not file_paths:
        raise InvalidAddress("give at least one file path")
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    missing = [p for p in file_paths if not os.path.isfile(p)]
    present = [p for p in file_paths if p not in missing]
    before = len(album.GetStills() or [])
    ok = bool(album.ImportStills(present)) if present else False
    after = len(album.GetStills() or [])
    imported = after - before
    if present and not ok and imported <= 0:
        raise WriteNotApplied(f"ImportStills imported nothing from {present}.")
    return json.dumps(
        {
            "imported": imported,
            "requested": len(file_paths),
            "refused_missing": missing,
            "unaccounted": max(0, len(present) - imported),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_stills(
    still_indices: list[int],
    confirm: bool = False,
    album_index: int | None = None,
    power_grade: bool = False,
) -> str:
    """Delete stills from an album (default: the current one).

    DESTRUCTIVE. Without ``confirm=True`` this lists the stills that would be removed and
    refuses. Any invalid or negative index refuses the whole call.

    Args:
        still_indices: 0-based indices of stills to delete.
        confirm: Must be True to delete.
        album_index: 0-based album index (default: current album).
        power_grade: Address a PowerGrade album instead.
    """
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    stills = album.GetStills() or []
    idxs = _check_indices(still_indices, len(stills))
    selected = [stills[i] for i in idxs]
    rows = [{"index": i, "label": _still_label(album, stills[i])} for i in idxs]
    if not confirm:
        raise ConfirmationRequired(
            "These stills would be deleted:\n"
            + json.dumps(rows, indent=2)
            + "\nCall again with confirm=True."
        )
    ok = album.DeleteStills(selected)
    after = len(album.GetStills() or [])
    if after != len(stills) - len(selected):
        raise WriteNotApplied(
            f"DeleteStills returned {ok!r} but the album holds {after} still(s), "
            f"expected {len(stills) - len(selected)}."
        )
    return json.dumps({"deleted": rows, "stills_after": after, "verified": True}, indent=2)
