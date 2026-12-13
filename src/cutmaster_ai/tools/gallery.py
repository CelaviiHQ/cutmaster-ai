"""Gallery tools — still albums, stills management, export/import, power grades."""

import json
import logging
import os
import shutil
import uuid

from .. import context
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

log = logging.getLogger("cutmaster-ai")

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
    """The album at the 1-based ``album_index`` of the still or PowerGrade albums.

    Default: the current album.  Every tool-facing gallery index is 1-based.
    """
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
    if not 1 <= album_index <= len(albums):
        raise InvalidAddress(f"{kind} index {album_index} is outside 1..{len(albums)}")
    return albums[album_index - 1]


def _check_indices(indices, count: int, what: str = "still") -> list[int]:
    """Validate the whole list of 1-based indices; return their 0-based list positions.

    One bad index refuses the call; 0 and negatives are invalid, never 'last'.
    """
    if not indices:
        raise InvalidAddress(f"give at least one {what} index")
    bad = [
        i for i in indices if isinstance(i, bool) or not isinstance(i, int) or not 1 <= i <= count
    ]
    if bad:
        valid = f"1..{count}" if count else "none (the album is empty)"
        raise InvalidAddress(f"invalid {what} indices {bad}; valid are {valid}")
    return [i - 1 for i in dict.fromkeys(indices)]


def _album_record(gallery, album, index, current=None) -> dict:
    return {
        "index": index,
        "name": _album_name(gallery, album),
        "still_count": len(album.GetStills() or []),
        "current": current,
    }


def _still_label(album, still):
    return album.GetLabel(still) if api_has(album, "GetLabel") else None


def locate_stills(album, stills) -> list[int | None]:
    """1-based positions in ``album`` of the still objects ``stills`` (None when not found).

    Resolve hands out a new object on every ``GetStills()`` so they never compare equal, and
    a still is sorted into the album by clip and timeline position, not appended.  Each still
    is therefore given a unique label for an instant, found by it, and its own label put back.
    """
    positions: list[int | None] = []
    for k, still in enumerate(stills):
        original = album.GetLabel(still) or ""
        token = f"cutmaster-locate-{uuid.uuid4().hex[:8]}-{k}"
        found = None
        if album.SetLabel(still, token):
            labels = [album.GetLabel(s) for s in album.GetStills() or []]
            found = labels.index(token) + 1 if token in labels else None
            album.SetLabel(still, original)
        positions.append(found)
    return positions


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
    return [_album_record(gallery, a, i, flags[i - 1]) for i, a in enumerate(albums, 1)]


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
        album_index: 1-based album index from cutmaster_list_gallery_albums.
    """
    resolve, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index)
    with context.restoring_page(resolve):  # measured 21.2.1.7: this call moves Resolve to Color
        ok = gallery.SetCurrentStillAlbum(album)
    now = next((r for r in _album_records(gallery) if r["current"]), None)
    if now is None or now["index"] != album_index:
        raise WriteNotApplied(
            f"SetCurrentStillAlbum returned {ok!r} but album {album_index} is not current."
        )
    return json.dumps({"requested": album_index, "readback": now, "verified": True}, indent=2)


def _new_album(resolve, gallery, power_grade: bool) -> str:
    """Create a still or PowerGrade album; the album list before and after proves it."""
    before = _albums(gallery, power_grade)
    current = gallery.GetCurrentStillAlbum()
    create = (
        gallery.CreateGalleryPowerGradeAlbum if power_grade else gallery.CreateGalleryStillAlbum
    )
    with context.restoring_page(resolve):
        made = create()
        after = _albums(gallery, power_grade)
        now = gallery.GetCurrentStillAlbum() if current else None
        restored = None
        if current and _album_name(gallery, now) != _album_name(gallery, current):
            # Measured 21.2.1.7: creating a still album makes it the current one.
            restored = bool(gallery.SetCurrentStillAlbum(current))
    if len(after) != len(before) + 1:
        raise WriteNotApplied(
            f"Resolve returned {made!r} but the album count went {len(before)} to {len(after)}."
        )
    record = _album_record(gallery, after[-1], len(after))
    record.pop("current")
    note = (
        "The Scripting API cannot delete an album: remove it in the Gallery panel. "
        "Use cutmaster_set_current_album to select it."
    )
    return json.dumps(
        {
            "album": record,
            "albums_before": len(before),
            "albums_after": len(after),
            "current_album_restored": restored,
            "note": note,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_create_still_album() -> str:
    """Create a still album at the end of the list. No API deletes an album."""
    resolve, project, _ = _boilerplate()
    return _new_album(resolve, _gallery(project), False)


@mcp.tool
@safe_resolve_call
def cutmaster_create_power_grade_album() -> str:
    """Create a PowerGrade album at the end of the list. No API deletes an album."""
    resolve, project, _ = _boilerplate()
    return _new_album(resolve, _gallery(project), True)


@mcp.tool
@safe_resolve_call
def cutmaster_rename_album(album_index: int, name: str, power_grade: bool = False) -> str:
    """Rename a still or PowerGrade album and read the name back.

    Args:
        album_index: 1-based album index.
        name: New album name.
        power_grade: Address a PowerGrade album instead.
    """
    if not name or not str(name).strip():
        raise InvalidAddress("name must not be empty")
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    before = _album_name(gallery, album)
    ok = gallery.SetAlbumName(album, name)
    read = _album_name(gallery, album)
    if read != name:
        raise WriteNotApplied(f"SetAlbumName returned {ok!r} but the album reads {read!r}.")
    return json.dumps(
        {"requested": name, "readback": read, "previous": before, "verified": True}, indent=2
    )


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
    records = [_album_record(gallery, a, i) for i, a in enumerate(albums, 1)]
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
        album_index: 1-based index into the still albums (or PowerGrade albums).
        power_grade: Address a PowerGrade album instead.
    """
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    stills = album.GetStills() or []
    rows = [{"index": i, "label": _still_label(album, s)} for i, s in enumerate(stills, 1)]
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
        still_index: 1-based still index.
        label: Label text.
        album_index: 1-based album index (default: current album).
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


def _export_staged(album, selected: list, out_dir: str, prefix: str, fmt: str) -> list[str]:
    """``ExportStills`` into a private subfolder of ``out_dir`` and move out this call's files.

    Names that would collide with existing files get a ``-<n>`` suffix and nothing else in
    the folder is touched.  Raises when Resolve wrote nothing (the Gallery panel is probably
    closed) or when the number of ``fmt`` files differs from the stills exported.  Every
    image format also writes a ``.drx`` sidecar, so the returned list can hold both.
    """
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
    return moved


def _check_format(format: str) -> str:
    fmt = str(format).lower()
    if fmt not in STILL_FORMATS:
        raise InvalidAddress(f"format must be one of {', '.join(STILL_FORMATS)}")
    return fmt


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
        still_indices: 1-based indices of stills to export (all if omitted).
        prefix: Filename prefix.
        format: One of dpx, cin, tif, jpg, png, ppm, bmp, xpm, drx.
        album_index: 1-based album index (default: current album).
        power_grade: Address a PowerGrade album instead.
    """
    if not output_path or not str(output_path).strip():
        raise InvalidAddress("output_path must not be empty")
    fmt = _check_format(format)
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
    moved = _export_staged(album, selected, out_dir, prefix, fmt)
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
        album_index: 1-based album index (default: current album).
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
        still_indices: 1-based indices of stills to delete.
        confirm: Must be True to delete.
        album_index: 1-based album index (default: current album).
        power_grade: Address a PowerGrade album instead.
    """
    _, project, _ = _boilerplate()
    gallery = _gallery(project)
    album = _get_album(gallery, album_index, power_grade)
    stills = album.GetStills() or []
    idxs = _check_indices(still_indices, len(stills))
    selected = [stills[i] for i in idxs]
    rows = [{"index": i + 1, "label": _still_label(album, stills[i])} for i in idxs]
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


def _current_timeline(project):
    tl = project.GetCurrentTimeline()
    if not tl:
        raise ResolveError(
            "No current timeline.", code="NO_CURRENT_TIMELINE", category="not_applied"
        )
    return tl


@mcp.tool
@safe_resolve_call
def cutmaster_grab_all_stills(still_frame_source: int = 1) -> str:
    """Grab one still per clip of the current timeline into the current album.

    Adds one still per clip to the Gallery (no bulk undo: remove them with
    ``cutmaster_delete_stills``). Refused while the playhead is moving. Resolve moves to the
    Color page for the grab; the starting page is put back. Stills sort in by clip position,
    so ``new_still_indices`` (1-based) are not at the end.

    Args:
        still_frame_source: 1 first frame of each clip, 2 middle frame.
    """
    if isinstance(still_frame_source, bool) or still_frame_source not in (1, 2):
        raise InvalidAddress("still_frame_source must be 1 (first frame) or 2 (middle frame)")
    resolve, project, _ = _boilerplate()
    tl = _current_timeline(project)
    context.playback_guard(tl)
    gallery = _gallery(project)
    with context.restoring_page(resolve):
        album = gallery.GetCurrentStillAlbum()
        if not album:
            raise ResolveError(
                "No current album selected.", code="NO_CURRENT_ALBUM", category="not_applied"
            )
        before = len(album.GetStills() or [])
        made = tl.GrabAllStills(still_frame_source)
        album = gallery.GetCurrentStillAlbum()
        after = len(album.GetStills() or []) if album else 0
        grabbed = list(made) if isinstance(made, list | tuple) else []
        indices = sorted(i for i in locate_stills(album, grabbed) if i) if grabbed else []
    added = after - before
    if added <= 0:
        raise WriteNotApplied(f"GrabAllStills returned {made!r} but no still was added.")
    return json.dumps(
        {
            "album": _album_name(gallery, album),
            "stills_before": before,
            "stills_after": after,
            "added": added,
            "new_still_indices": indices,
            "still_frame_source": still_frame_source,
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_grab_and_export_still(
    output_path: str, prefix: str = "still", format: str = "png"
) -> str:
    """Grab the current frame, export it with its ``.drx`` grade, and delete the still again.

    For a plain image of the frame use ``cutmaster_export_current_frame``; this route is for
    the companion ``.drx`` of the graded frame. Files go through a private staging folder,
    only this call's files are returned, and the album count is the same afterwards. Resolve
    moves to the Color page for the grab; the starting page is put back.

    Args:
        output_path: Directory for the image and its ``.drx`` (created if missing).
        prefix: Filename prefix.
        format: One of dpx, cin, tif, jpg, png, ppm, bmp, xpm, drx.
    """
    if not output_path or not str(output_path).strip():
        raise InvalidAddress("output_path must not be empty")
    fmt = _check_format(format)
    resolve, project, _ = _boilerplate()
    safe_path, redirect = resolve_safe_dir_ex(output_path)
    out_dir = confine_output_path(safe_path)
    tl = _current_timeline(project)
    context.playback_guard(tl)
    gallery = _gallery(project)
    left_behind = False
    with context.restoring_page(resolve):
        album = gallery.GetCurrentStillAlbum()
        if not album:
            raise ResolveError(
                "No current album selected.", code="NO_CURRENT_ALBUM", category="not_applied"
            )
        before = len(album.GetStills() or [])
        still = tl.GrabStill()
        if not still:
            raise WriteNotApplied("GrabStill produced no still.")
        try:
            moved = _export_staged(album, [still], out_dir, prefix, fmt)
        finally:
            album.DeleteStills([still])
            left_behind = len(album.GetStills() or []) != before
            if left_behind:
                log.warning("grab_and_export_still: the grabbed still is still in the album")
    if left_behind:
        raise WriteNotApplied(
            f"The files were exported ({moved}) but the grabbed still could not be deleted; "
            "remove it with cutmaster_delete_stills."
        )
    suffix = _SUFFIXES.get(fmt, (f".{fmt}",))
    image = next((m for m in moved if m.lower().endswith(suffix)), None)
    drx = next((m for m in moved if m.lower().endswith(".drx")), None)
    return json.dumps(
        {
            "directory": out_dir,
            "image": image if fmt != "drx" else None,
            "drx": drx,
            "files": moved,
            "format": fmt,
            "still_deleted": True,
            "note": redirect,
        },
        indent=2,
    )
