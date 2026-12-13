"""Media utilities — frame export and frame metadata.

Provides the one implementation of "get a frame out of Resolve" used by the AI
tools (Gemini vision, colour assist) and, through thin adapters, by the atomic
frame tools.

Two routes, in order (L7 decision D-L7-1):

* **A, ``Timeline.ExportFrame`` (21.1.2+).**  Takes a 0-based frame offset from
  the timeline start, so it needs no playhead move.  Measured on 21.2.1.7: works on every
  page, on a timeline that is not current, writes the viewer's graded output (Fusion titles
  included), accepts ``jpg``, ``png``, ``tif`` (16-bit), ``bmp`` and ``dpx`` extensions (not
  ``tiff`` or ``exr``) and rejects a region of interest for ``tif``.
* **B, ``Project.ExportCurrentFrameAsStill``.**  Exports the frame under the
  playhead; needs a page that has a playhead, an idle transport, and a seek when
  a named frame is wanted.

There is no Gallery (``GrabStill`` + ``ExportStills``) route: it fails in exactly
the cases route B fails in and additionally leaves stills behind.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence

from .. import addressing, readback
from ..context import playback_guard, restoring_page, restoring_playhead, restoring_timeline
from ..errors import (
    InvalidAddress,
    PlaybackActive,
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
)
from ..resolve import _boilerplate, resolve_safe_dir_ex
from . import paths, proc

log = logging.getLogger("cutmaster-ai")

ROUTE_EXPORT_FRAME = "export_frame"
ROUTE_STILL = "export_current_frame_as_still"

#: Accepted spellings -> the extension that is written (the extension picks the format).
_FORMATS = {"jpg": "jpg", "jpeg": "jpg", "png": "png", "tif": "tif", "tiff": "tif"}

#: Pages on which ``ExportCurrentFrameAsStill`` returns False (fairlight, deliver) or that
#: report no timeline playhead (media, fusion); measured on 19.1.3.7 and again on 21.2.1.7
#: (edit, cut and color export; the other four write nothing).
_NO_STILL_PAGES = frozenset({"fairlight", "deliver", "media", "fusion"})

#: Longest wait for Resolve to finish writing an exported file.
_FILE_WAIT_S = 10.0
_FILE_POLL_S = 0.1

#: Largest file that is also returned base64-encoded.
_BASE64_LIMIT = 20 * 1024 * 1024

STAGING_PARENT = "cutmaster-frames"


class FrameExportError(ResolveError):
    """A frame could not be exported from Resolve."""

    code = "FRAME_EXPORT_FAILED"
    category = "not_applied"
    remediation = (
        "Open the Edit, Cut or Color page, put the playhead on a video item, stop playback "
        "and retry."
    )


# ---------------------------------------------------------------------------
# Argument checks
# ---------------------------------------------------------------------------


def _normalise_format(fmt: str) -> str:
    key = str(fmt or "").strip().lower().lstrip(".")
    if key not in _FORMATS:
        raise ValueError(
            f"format must be one of jpg, jpeg, png, tif, tiff; got {fmt!r} "
            "(dpx and exr have no evidence on either export route)"
        )
    return _FORMATS[key]


def _check_roi(roi: Sequence[float] | None) -> tuple[float, float, float, float] | None:
    if roi is None:
        return None
    try:
        x, y, w, h = (float(v) for v in roi)
    except (TypeError, ValueError):
        raise ValueError("roi must be four fractions (x, y, width, height) of the frame") from None
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError(f"roi fractions must lie in 0..1 with a non-empty size; got {roi!r}")
    if x + w > 1 + 1e-9 or y + h > 1 + 1e-9:
        raise ValueError(f"roi {roi!r} reaches outside the frame")
    return x, y, w, h


def _check_limits(max_dimension: int, quality: int | None) -> None:
    if not isinstance(max_dimension, int) or isinstance(max_dimension, bool) or max_dimension < 0:
        raise ValueError(f"max_dimension must be a non-negative integer; got {max_dimension!r}")
    if quality is not None and (
        not isinstance(quality, int) or isinstance(quality, bool) or not 1 <= quality <= 100
    ):
        raise ValueError(f"quality must be an integer from 1 to 100; got {quality!r}")


# ---------------------------------------------------------------------------
# Staging directory
# ---------------------------------------------------------------------------


def _make_staging_dir(output_dir: str) -> str:
    """``<safe dir>/cutmaster-frames/<uuid>``: private to one call, so a stale file never matches."""
    base, note = resolve_safe_dir_ex(output_dir or tempfile.gettempdir())
    if note:
        log.info("frame export: %s", note)
    base = paths.confine_output_path(base)
    staging = os.path.join(base, STAGING_PARENT, uuid.uuid4().hex)
    os.makedirs(staging, exist_ok=True)
    return staging


def _wait_for_file(path: str, timeout: float = _FILE_WAIT_S) -> bool:
    """True when ``path`` is a non-empty file: checked at once, then every 0.1 s up to ``timeout``."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return True
        except OSError:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(_FILE_POLL_S)


# ---------------------------------------------------------------------------
# Frame numbers
# ---------------------------------------------------------------------------


def _playhead_timecode(tl) -> str | None:
    try:
        tc = tl.GetCurrentTimecode()
    except Exception:
        return None
    return tc if isinstance(tc, str) and tc.strip() else None


def _frame_offset(tl, frame: int | None, timecode: str | None) -> tuple[int, int] | None:
    """``(offset from the timeline start, absolute frame)`` or None when it cannot be known.

    ``frame`` is an absolute timeline frame (the space of ``GetStart()``); None means the
    playhead, whose timecode is converted with the timeline's frame rate and drop-frame flag.
    An explicit frame outside the timeline raises ``InvalidAddress``.
    """
    start = addressing.timeline_start_frame(tl)
    if frame is None:
        if not timecode:
            return None
        fps = addressing.timeline_frame_rate(tl)
        if fps is None:
            return None
        drop = addressing.timeline_drop_frame(tl)
        try:
            absolute = addressing.timecode_to_frames(timecode, fps, drop=drop)
        except InvalidAddress:
            return None
        return absolute - start, absolute
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise InvalidAddress(f"frame must be an integer timeline frame; got {frame!r}")
    end = tl.GetEndFrame()
    # ``GetEndFrame`` is exclusive: ExportFrame refuses offset ``end - start`` (measured 21.2.1.7).
    if frame < start or (isinstance(end, int) and frame >= end):
        raise InvalidAddress(
            f"frame {frame} is outside the timeline ({start}..{end - 1 if isinstance(end, int) else end}); "
            f"frames are absolute, so the first frame is {start}"
        )
    return frame - start, frame


def _timecode_of(tl, absolute: int | None) -> str | None:
    if absolute is None:
        return None
    fps = addressing.timeline_frame_rate(tl)
    if fps is None:
        return None
    try:
        return addressing.frames_to_timecode(
            absolute, fps, bool(addressing.timeline_drop_frame(tl))
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Route A — Timeline.ExportFrame
# ---------------------------------------------------------------------------


def _export_options(path, roi, max_dimension, quality, ext) -> dict:
    options: dict = {"outputType": "file", "filePath": path}
    if max_dimension:
        options["maxDimension"] = int(max_dimension)
    if quality is not None and ext == "jpg":
        options["quality"] = int(quality)
    if roi:
        options.update(roiX=roi[0], roiY=roi[1], roiWidth=roi[2], roiHeight=roi[3])
    return options


def _route_export_frame(tl, offset: int, path: str, ext: str, roi, max_dimension, quality):
    """Call ``Timeline.ExportFrame``; return ``(result dict, native_error)``.

    Any failure (``success`` not True, an exception, no file) returns the reason so the caller
    can fall through to route B.
    """
    try:
        res = tl.ExportFrame(offset, _export_options(path, roi, max_dimension, quality, ext))
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    ok = res.get("success") is True if isinstance(res, dict) else res is True
    if not ok:
        reason = res.get("error") if isinstance(res, dict) else res
        return None, f"ExportFrame reported failure: {reason!r}"
    if not _wait_for_file(path):
        return None, "ExportFrame reported success but wrote no file"
    meta = res if isinstance(res, dict) else {}
    return {"width": meta.get("width"), "height": meta.get("height")}, None


# ---------------------------------------------------------------------------
# Route B — Project.ExportCurrentFrameAsStill
# ---------------------------------------------------------------------------


def _route_still(resolve, project, tl, path: str, frame: int | None, native_error: str | None):
    """Export the frame under the playhead; returns the timecode that was exported.

    Switches to the Edit page when the current page cannot export (and restores it), refuses
    while the transport runs, and refuses when the playhead moved during the export.
    """
    if not api_has(project, "ExportCurrentFrameAsStill"):
        raise FrameExportError(
            "This Resolve build has no Project.ExportCurrentFrameAsStill and no usable "
            f"Timeline.ExportFrame{f' ({native_error})' if native_error else ''}."
        )
    page = str(resolve.GetCurrentPage() or "").lower()
    with contextlib.ExitStack() as stack:
        if page in _NO_STILL_PAGES:
            try:
                stack.enter_context(restoring_page(resolve, "edit", timeline=tl))
            except WriteNotApplied as exc:
                raise FrameExportError(
                    f"Could not leave the {page} page for the Edit page, and frames cannot be "
                    f"exported from it ({exc}); open the Edit, Cut or Color page and retry."
                ) from exc
        else:
            playback_guard(tl)
        if frame is not None:
            stack.enter_context(restoring_playhead(tl))
            readback.seek_verified(tl, frame)
        before = _export_under_playhead(project, tl, path, page, native_error)
    return before


def _export_under_playhead(project, tl, path: str, page: str, native_error: str | None) -> str:
    """``ExportCurrentFrameAsStill`` at the playhead, proved; returns the timecode exported.

    Raises when the page has no playhead, when the playhead moved during the export (the file
    is removed) and when nothing was written.
    """
    before = _playhead_timecode(tl)
    if before is None:
        raise FrameExportError(
            f"The {page or 'current'} page has no timeline playhead; open the Edit, Cut "
            "or Color page."
        )
    ok = project.ExportCurrentFrameAsStill(path)
    if ok and not _wait_for_file(path):
        ok = False
    after = _playhead_timecode(tl)
    if after != before:
        _remove(path)
        raise PlaybackActive(
            f"the playhead moved during the export ({before} -> {after}); the file was removed"
        )
    if not ok:
        _remove(path)
        detail = {"page": page, "timecode": before, "path": path}
        raise FrameExportError(
            f"ExportCurrentFrameAsStill wrote nothing {detail}; make sure a video item is "
            "under the playhead"
            + (f". Timeline.ExportFrame said: {native_error}" if native_error else "")
        )
    return before


def _remove(path: str) -> None:
    with contextlib.suppress(OSError):
        os.remove(path)


# ---------------------------------------------------------------------------
# ffmpeg post-processing (route B only) and size probing
# ---------------------------------------------------------------------------


def _postprocess(path: str, ext: str, roi, max_dimension: int, quality: int | None) -> None:
    """Apply ``roi`` / ``max_dimension`` / ``quality`` to an exported file with ffmpeg."""
    if not (roi or max_dimension or quality is not None):
        return
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise FrameExportError(
            "ffmpeg is needed to crop or resize a frame on this route and was not found; "
            "install it (brew install ffmpeg) or omit roi and max_dimension."
        )
    filters = []
    if roi:
        x, y, w, h = roi
        filters.append(f"crop=iw*{w:.6f}:ih*{h:.6f}:iw*{x:.6f}:ih*{y:.6f}")
    if max_dimension:
        m = int(max_dimension)
        filters.append(
            f"scale=w='min(iw,{m})':h='min(ih,{m})':force_original_aspect_ratio=decrease"
        )
    args = ["-y", "-i", path]
    if filters:
        args += ["-vf", ",".join(filters)]
    if quality is not None and ext == "jpg":
        args += ["-q:v", str(max(2, min(31, round(31 - quality * 0.29))))]
    out = os.path.join(os.path.dirname(path), f"processed.{ext}")
    args += ["-frames:v", "1", "-update", "1", out]
    from .. import resolve_gate

    with resolve_gate.released(strict=False):  # file work only; a lost gate must not lose the file
        res = proc.safe_run(proc.ffmpeg_cmd(*args, ffmpeg=ffmpeg), timeout=60)
    if not res.ok or not os.path.isfile(out):
        _remove(out)
        raise FrameExportError(
            f"ffmpeg could not process the frame: {(res.stderr or res.error or '').strip()[-300:]}"
        )
    os.replace(out, path)


def _probe_size(path: str) -> tuple[int | None, int | None]:
    """Pixel size through ffprobe; ``(None, None)`` when ffprobe is absent or fails."""
    ffprobe = proc.which_tool("ffprobe")
    if not ffprobe:
        return None, None
    res = proc.safe_run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            path,
        ],
        timeout=15,
    )
    try:
        w, h = res.stdout.strip().split("x")
        return int(w), int(h)
    except (ValueError, AttributeError):
        return None, None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def export_current_frame(
    output_dir: str = "",
    format: str = "jpg",
    *,
    frame: int | None = None,
    roi: Sequence[float] | None = None,
    max_dimension: int = 0,
    quality: int | None = None,
    route: str = "auto",
) -> dict:
    """Export one frame of the current timeline to an image file.

    Route A (``Timeline.ExportFrame``, 21.1.2+, ``jpg``/``png``) is tried first; when it is
    missing or fails, route B (``Project.ExportCurrentFrameAsStill``) runs with its page and
    playback preconditions.  ``Timeline.ExportFrame``'s ROI, ``maxDimension`` and ``quality``
    options need 21.2; on route B they are applied afterwards with ffmpeg.

    Args:
        output_dir: Directory to export into.  Empty uses a safe temp location.  The file is
            written to ``<output_dir>/cutmaster-frames/<unique>/frame.<ext>``.
        format: ``jpg``, ``jpeg``, ``png``, ``tif`` or ``tiff`` (written as ``.tif``).  Resolve
            refuses a region of interest for ``tif``; that case runs on route B.
        frame: Absolute timeline frame (the space of ``TimelineItem.GetStart()``); None is the
            playhead.
        roi: ``(x, y, width, height)`` as fractions 0-1 of the frame.
        max_dimension: Longer edge in pixels; 0 keeps the size.
        quality: JPEG quality 1-100.
        route: ``auto`` (route A, then B) or ``still`` (route B only; the second opinion when
            an exported frame is suspected stale or missing a grade).

    Returns:
        ``path``, ``format``, ``route``, ``timecode``, ``timeline``, ``timeline_id``, ``frame`` (absolute, when
        known), ``width``, ``height``, ``native_error`` (why route A was not used, or None),
        ``staging_dir`` (the directory this call created), and for jpg/png under 20 MB
        ``base64`` and ``size_bytes``.

    Raises:
        TimelineNotFound, InvalidAddress, PlaybackActive, FrameExportError, ValueError.
    """
    ext = _normalise_format(format)
    roi = _check_roi(roi)
    _check_limits(max_dimension, quality)
    if route not in ("auto", "still"):
        raise ValueError(f"route must be 'auto' or 'still'; got {route!r}")

    resolve, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")

    staging = _make_staging_dir(output_dir)
    path = os.path.join(staging, f"frame.{ext}")
    try:
        result = _export(resolve, project, tl, path, ext, frame, roi, max_dimension, quality, route)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    result["staging_dir"] = staging
    return result


def _export(
    resolve, project, tl, path, ext, frame, roi, max_dimension, quality, route="auto"
) -> dict:
    native_error: str | None = None
    result: dict | None = None
    absolute: int | None = frame
    timecode: str | None = None

    if route == "still":
        native_error = "route B (ExportCurrentFrameAsStill) was asked for"
    elif api_has(tl, "ExportFrame"):
        timecode = _playhead_timecode(tl) if frame is None else None
        located = _frame_offset(tl, frame, timecode)
        if located is None:
            native_error = "the playhead position could not be read"
        else:
            offset, absolute = located
            meta, native_error = _route_export_frame(
                tl, offset, path, ext, roi, max_dimension, quality
            )
            if meta is not None:
                result = {"route": ROUTE_EXPORT_FRAME, **meta}
                timecode = timecode or _timecode_of(tl, absolute)
    else:
        native_error = "Timeline.ExportFrame is not available (needs Resolve 21.1.2)"

    if result is None:
        _remove(path)
        timecode = _route_still(resolve, project, tl, path, frame, native_error)
        _postprocess(path, ext, roi, max_dimension, quality)
        located = _frame_offset(tl, None, timecode) if frame is None else None
        absolute = located[1] if located else frame
        result = {"route": ROUTE_STILL}

    if result.get("width") is None or result.get("height") is None:
        result["width"], result["height"] = _probe_size(path)

    result.update(
        path=path,
        format=ext,
        timecode=timecode,
        frame=absolute,
        native_error=native_error if result["route"] != ROUTE_EXPORT_FRAME else None,
    )
    try:
        result["timeline"] = tl.GetName()
    except (AttributeError, TypeError):
        result["timeline"] = None
    try:
        result["timeline_id"] = tl.GetUniqueId()
    except (AttributeError, TypeError):
        result["timeline_id"] = None

    if ext in ("jpg", "png"):
        size = os.path.getsize(path)
        if size < _BASE64_LIMIT:
            try:
                with open(path, "rb") as fh:
                    result["base64"] = base64.b64encode(fh.read()).decode("ascii")
                result["size_bytes"] = size
            except OSError as exc:
                log.warning("Failed to encode frame as base64: %s", exc)
    return result


@contextlib.contextmanager
def captured_frame(
    output_dir: str = "", format: str = "jpg", keep: bool = False, **kwargs
) -> Iterator[dict]:
    """``export_current_frame`` whose staging directory is removed on exit, also on an exception.

    Only the directory this call created is removed (never the caller's ``output_dir`` and
    never a directory it did not make).  ``keep=True`` leaves the file for callers that return
    a path.  Extra keyword arguments (``frame``, ``roi``, ...) go to ``export_current_frame``.
    """
    result = export_current_frame(output_dir, format, **kwargs)
    try:
        yield result
    finally:
        if not keep:
            _remove_staging(result.get("staging_dir"))


def _remove_staging(staging: str | None) -> None:
    if not staging:
        return
    parent, leaf = os.path.split(os.path.normpath(staging))
    if os.path.basename(parent) == STAGING_PARENT and leaf:
        shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------------------
# Named frames (L7-P-001)
# ---------------------------------------------------------------------------


def _timeline_handle(project, timeline):
    """``timeline`` as a handle: a handle passes through, an id/name/index is resolved, None is current."""
    if timeline is None or timeline == "":
        tl = project.GetCurrentTimeline()
        if not tl:
            raise TimelineNotFound("No current timeline.")
        return tl
    if isinstance(timeline, str | int) and not isinstance(timeline, bool):
        return addressing.resolve_timeline(project, timeline)
    return timeline


def _same_timeline(a, b) -> bool:
    if a is None or b is None:
        return False
    try:
        return a.GetUniqueId() == b.GetUniqueId()
    except Exception:
        return a is b


def _check_frames(frames) -> list[int]:
    if isinstance(frames, int) and not isinstance(frames, bool):
        frames = [frames]
    try:
        out = list(frames)
    except TypeError:
        raise ValueError("frames must be a list of absolute timeline frames") from None
    if not out:
        raise ValueError("frames is empty")
    return out


def capture_frames(
    frames: Sequence[int],
    *,
    timeline=None,
    format: str = "jpg",
    roi: Sequence[float] | None = None,
    max_dimension: int = 0,
    quality: int | None = None,
    output_dir: str = "",
    force_seek: bool = False,
) -> list[dict]:
    """Export named frames of a timeline; one row each, failures collected not raised.

    ``frames`` are absolute timeline frames (the space of ``GetStart()``).  ``timeline`` is a
    handle, an id, a name, an index or None (the current timeline).

    **Native route** (``Timeline.ExportFrame``, 21.1.2+): one call per frame with the offset
    from the timeline start; no seek, no playhead move, no page switch and, measured on
    21.2.1.7, no change of the current timeline.  A frame whose native call fails falls back to
    the seek route.  **Seek route** (no ``ExportFrame``, ``force_seek`` or a native failure):
    one playback guard, the timeline made current (and restored) when it is not, the Edit page
    entered (and restored) when the page has no playhead, a verified ``SetCurrentTimecode`` and
    ``ExportCurrentFrameAsStill`` per frame, and the playhead put back once at the end; an
    unconfirmed restore is returned as ``playhead_warning`` on those rows.

    Each row: ``frame``, ``relative_frame`` (from the timeline start), ``timecode``, ``route``
    and ``path`` (or ``error``), plus ``width``/``height`` when known, ``native_error`` when the
    native call failed and ``staging_dir``.  All files share one staging directory
    (``captured_frames`` removes it).  ``roi``, ``max_dimension`` and ``quality`` are as in
    :func:`export_current_frame`; on the seek route ffmpeg applies them.
    """
    ext = _normalise_format(format)
    roi = _check_roi(roi)
    _check_limits(max_dimension, quality)
    wanted = _check_frames(frames)

    resolve, project, _ = _boilerplate()
    tl = _timeline_handle(project, timeline)
    staging = _make_staging_dir(output_dir)
    try:
        rows = _capture(
            resolve, project, tl, wanted, staging, ext, roi, max_dimension, quality, force_seek
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    for row in rows:
        row["staging_dir"] = staging
    return rows


def _capture(resolve, project, tl, wanted, staging, ext, roi, max_dimension, quality, force_seek):
    native = api_has(tl, "ExportFrame") and not force_seek
    rows: list[dict] = []
    pending: list[dict] = []
    for i, frame in enumerate(wanted):
        row: dict = {"frame": frame, "route": None}
        rows.append(row)
        try:
            offset, absolute = _frame_offset(tl, frame, None)  # type: ignore[misc]
        except InvalidAddress as exc:
            row["error"] = str(exc)
            continue
        row["relative_frame"] = offset
        row["timecode"] = _timecode_of(tl, absolute)
        row["_path"] = os.path.join(staging, f"frame_{i:03d}_{absolute}.{ext}")
        if native:
            meta, err = _route_export_frame(
                tl, offset, row["_path"], ext, roi, max_dimension, quality
            )
            if meta is not None:
                row.update(route=ROUTE_EXPORT_FRAME, **meta)
                continue
            row["native_error"] = err
            _remove(row["_path"])
        elif not force_seek:
            row["native_error"] = "Timeline.ExportFrame is not available (needs Resolve 21.1.2)"
        pending.append(row)
    if pending:
        _capture_by_seek(resolve, project, tl, pending, ext, roi, max_dimension, quality)
    for row in rows:
        path = row.pop("_path", None)
        if "error" in row:
            continue
        row["path"] = path
        if row.get("width") is None or row.get("height") is None:
            row["width"], row["height"] = _probe_size(path)
    return rows


def _capture_by_seek(resolve, project, tl, pending, ext, roi, max_dimension, quality) -> None:
    """The seek route for ``pending`` rows; sets ``route`` and ``width``/``height`` or ``error``."""
    if not api_has(project, "ExportCurrentFrameAsStill"):
        for row in pending:
            row["error"] = (
                "no usable frame route: Timeline.ExportFrame "
                f"({row.get('native_error') or 'unavailable'}) and Project.ExportCurrentFrameAsStill "
                "is missing on this build"
            )
        return
    page = str(resolve.GetCurrentPage() or "").lower()
    start_tc = None
    with contextlib.ExitStack() as stack:
        try:
            if not _same_timeline(project.GetCurrentTimeline(), tl):
                stack.enter_context(restoring_timeline(project, tl))
            if page in _NO_STILL_PAGES:
                stack.enter_context(restoring_page(resolve, "edit", timeline=tl))
            else:
                playback_guard(tl)
            start_tc = _playhead_timecode(tl)
        except (PlaybackActive, WriteNotApplied, ResolveError) as exc:
            for row in pending:
                row["error"] = f"{type(exc).__name__}: {exc}"
            return
        try:
            for row in pending:
                try:
                    readback.seek_verified(tl, row["frame"])
                    row["timecode"] = _export_under_playhead(
                        project, tl, row["_path"], page, row.get("native_error")
                    )
                    _postprocess(row["_path"], ext, roi, max_dimension, quality)
                    row["route"] = ROUTE_STILL
                except (ResolveError, ValueError) as exc:
                    _remove(row["_path"])
                    row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            warning = _restore_playhead(tl, start_tc)
            if warning:
                for row in pending:
                    row["playhead_warning"] = warning


def _restore_playhead(tl, start_tc: str | None) -> str | None:
    """Put the playhead back; a warning naming the timecode to set when that cannot be confirmed."""
    if not start_tc:
        return None
    try:
        if _playhead_timecode(tl) != start_tc:
            readback.seek_verified(tl, start_tc)
        return None
    except Exception as exc:
        log.warning("could not restore playhead %r: %s", start_tc, exc)
        return f"the playhead was not restored ({exc}); set it to {start_tc}"


@contextlib.contextmanager
def captured_frames(frames: Sequence[int], **kwargs) -> Iterator[list[dict]]:
    """``capture_frames`` whose staging directory is removed on exit, also on an exception."""
    rows = capture_frames(frames, **kwargs)
    try:
        yield rows
    finally:
        for staging in {r.get("staging_dir") for r in rows}:
            _remove_staging(staging)


# ---------------------------------------------------------------------------
# Contact sheets (L7-P-003, P-012)
# ---------------------------------------------------------------------------

#: Most cells in one sheet; Resolve's ``ExportThumbnails`` refuses more than 48 itself.
SHEET_MAX_CELLS = 48
#: Wider than about this and the viewer downscales a sheet (OQ-6), so it is the default width.
SHEET_TARGET_WIDTH = 1568
_SHEET_PAD = 4
_SHEET_FORMATS = {"jpg": "jpg", "jpeg": "jpg", "png": "png"}


def image_ext(fmt: str) -> str:
    key = str(fmt or "").strip().lower().lstrip(".")
    if key not in _SHEET_FORMATS:
        raise ValueError(f"a sheet is written as jpg or png; got {fmt!r}")
    return _SHEET_FORMATS[key]


def _cell_width(cols: int, width: int) -> int:
    if width:
        return int(width)
    room = SHEET_TARGET_WIDTH - 2 * _SHEET_PAD - (cols - 1) * _SHEET_PAD
    return max(160, min(720, room // cols))


def _check_cols(cols: int) -> int:
    if isinstance(cols, bool) or not isinstance(cols, int) or not 1 <= cols <= SHEET_MAX_CELLS:
        raise ValueError(f"cols must be an integer from 1 to {SHEET_MAX_CELLS}; got {cols!r}")
    return cols


def _grid(n: int, cols: int) -> tuple[int, int]:
    rows = -(-n // cols)
    return min(cols, n), rows


def _legend(cells: list[dict], cols: int) -> list[dict]:
    out = []
    for i, cell in enumerate(cells):
        out.append({"cell": i, "row": i // cols, "col": i % cols, **cell})
    return out


def _run_ffmpeg(args: list[str], what: str) -> None:
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise FrameExportError(
            f"ffmpeg is needed to build the {what} and was not found; install it (brew install ffmpeg)."
        )
    from .. import resolve_gate

    with resolve_gate.released(strict=False):  # file work only; a lost gate must not lose the file
        res = proc.safe_run(proc.ffmpeg_cmd("-nostdin", *args, ffmpeg=ffmpeg), timeout=180)
    if not res.ok:
        raise FrameExportError(
            f"ffmpeg could not build the {what}: {(res.stderr or res.error or '').strip()[-400:]}"
        )


def build_sheet(
    *,
    images: Sequence[str] | None = None,
    cells: Sequence[dict] | None = None,
    path: str = "",
    first: int = 0,
    last: int | None = None,
    step: int = 1,
    frames: Sequence[int] | None = None,
    crop: Sequence[int] | None = None,
    cols: int = 4,
    width: int = 0,
    format: str = "jpg",
    output_dir: str = "",
) -> dict:
    """Tile frames into one sheet with ffmpeg; the legend, not drawn text, says what each cell is.

    Two inputs: ``images`` (frame files already exported; ``cells`` optionally describes each:
    ``frame``, ``timecode``, ``relative_frame``) or ``path`` (a media or render file; frame
    indexes ``first``..``last`` inclusive every ``step``, or the explicit ``frames`` list,
    0-based in that file, shown in file order; ``crop=[x, y, w, h]`` in source pixels).  ``width`` is the width of one cell (default: a
    sheet about 1568 px wide, the width a viewer shows without downscaling).  A variable-frame-
    rate file is refused: its frame numbers mean nothing.  At most 48 cells.

    Returns ``{path, staging_dir, format, cols, rows, cell_px, width, height, cells, route:
    "ffmpeg", labelled: False}``.  The file is in a staging directory this call made.
    """
    ext = image_ext(format)
    cols = _check_cols(cols)
    if bool(images) == bool(path):
        raise ValueError("pass either images or path")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError(f"step must be a positive integer; got {step!r}")
    descriptors: list[dict]
    if images:
        n = len(images)
        if n > SHEET_MAX_CELLS:
            raise ValueError(f"{n} cells is over the {SHEET_MAX_CELLS}-cell cap")
        descriptors = [dict(c) for c in (cells or [])]
        if descriptors and len(descriptors) != n:
            raise ValueError("cells must describe every image")
        descriptors = descriptors or [{} for _ in range(n)]
    else:
        n = None
        descriptors = []
    cell_w = _cell_width(cols, width)
    staging = _make_staging_dir(output_dir)
    out = os.path.join(staging, f"sheet.{ext}")
    try:
        if images:
            work = os.path.join(staging, "cells")
            os.makedirs(work)
            for i, src in enumerate(images):
                suffix = os.path.splitext(src)[1] or f".{ext}"
                shutil.copyfile(src, os.path.join(work, f"cell_{i:04d}{suffix}"))
            suffix = os.path.splitext(images[0])[1] or f".{ext}"
            ncols, nrows = _grid(n, cols)
            vf = f"scale={cell_w}:-2,tile={ncols}x{nrows}:padding={_SHEET_PAD}:margin={_SHEET_PAD}:color=black"
            _run_ffmpeg(
                ["-y", "-framerate", "1", "-i", os.path.join(work, f"cell_%04d{suffix}"),
                 "-vf", vf, "-frames:v", "1", "-q:v", "3", out],
                "sheet",
            )  # fmt: skip
            shutil.rmtree(work, ignore_errors=True)
        else:
            descriptors = _file_sheet(path, first, last, step, frames, crop, cols, cell_w, out)
            n = len(descriptors)
            ncols, nrows = _grid(n, cols)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if not os.path.isfile(out):
        shutil.rmtree(staging, ignore_errors=True)
        raise FrameExportError("ffmpeg wrote no sheet")
    w, h = _probe_size(out)
    return {
        "path": out,
        "staging_dir": staging,
        "format": ext,
        "cols": ncols,
        "rows": nrows,
        "cell_px": cell_w,
        "width": w,
        "height": h,
        "cells": _legend(descriptors, ncols),
        "route": "ffmpeg",
        "labelled": False,
    }


def _file_sheet(path, first, last, step, frames, crop, cols, cell_w, out) -> list[dict]:
    """File mode of :func:`build_sheet`; returns the cell descriptors."""
    from ..cutmaster.media.vfr import VFRProbeError, detect_vfr

    real = os.path.realpath(os.path.expanduser(path))
    option_err = proc.option_like_path_error(path)
    if option_err:
        raise ValueError(option_err)
    if not os.path.isfile(real):
        raise FileNotFoundError(f"no such file: {path}")
    try:
        info = detect_vfr(real)
    except VFRProbeError as exc:
        raise FrameExportError(f"cannot read the frame rate of {path}: {exc}") from exc
    if info["is_vfr"]:
        raise FrameExportError(
            f"{path} is variable frame rate (r={info['r_frame_rate']}, avg={info['avg_frame_rate']}); "
            "frame numbers do not map to time. Convert it to constant frame rate first."
        )
    fps = float(info["r_fps"])
    if frames:
        indexes = sorted({int(f) for f in frames})
        if indexes[0] < 0:
            raise ValueError(f"frame indexes start at 0; got {indexes[0]}")
        select = "select=" + "+".join(f"eq(n\\,{i})" for i in indexes)
    else:
        if last is None:
            last = first
        if first < 0 or last < first:
            raise ValueError(f"need 0 <= first <= last; got first={first}, last={last}")
        indexes = list(range(first, last + 1, step))
        select = f"select=between(n\\,{first}\\,{last})*not(mod(n-{first}\\,{step}))"
    if len(indexes) > SHEET_MAX_CELLS:
        raise ValueError(
            f"{len(indexes)} cells is over the {SHEET_MAX_CELLS}-cell cap; use step="
            f"{-(-(indexes[-1] - indexes[0] + 1) // SHEET_MAX_CELLS)} or larger"
        )
    ncols, nrows = _grid(len(indexes), cols)
    vf = select
    if crop:
        try:
            x, y, w, h = (int(v) for v in crop)
        except (TypeError, ValueError):
            raise ValueError("crop must be [x, y, width, height] in pixels") from None
        if x < 0 or y < 0 or w < 1 or h < 1:
            raise ValueError(f"crop {list(crop)!r} must have x, y >= 0 and a positive size")
        vf += f",crop={w}:{h}:{x}:{y}"
    vf += f",scale={cell_w}:-2,tile={ncols}x{nrows}:padding={_SHEET_PAD}:margin={_SHEET_PAD}:color=black"
    _run_ffmpeg(
        ["-y", "-i", real, "-vf", vf, "-frames:v", "1", "-fps_mode", "vfr", "-q:v", "3", out],
        "sheet",
    )  # fmt: skip
    cells = []
    for idx in indexes:
        try:
            tc = addressing.frames_to_timecode(idx, fps)
        except Exception:
            tc = None
        cells.append({"frame": idx, "timecode": tc, "seconds": round(idx / fps, 3)})
    return cells


def native_sheet(
    tl,
    frames: Sequence[int],
    *,
    labels: Sequence[str] | None = None,
    max_dimension: int = SHEET_TARGET_WIDTH,
    format: str = "jpg",
    quality: int | None = None,
    output_dir: str = "",
) -> dict:
    """A labelled contact sheet from one ``Timeline.ExportThumbnails`` call (21.2).

    ``frames`` are absolute timeline frames (a duplicate gets its own cell).  ``labels`` (one
    per frame, drawn by Resolve over the cell) default to the record timecode; Resolve clips a
    label at the cell width, so keep them short.  Resolve chooses the grid and reports it
    (``columns``/``rows`` are not options), and ``max_dimension`` caps the longer edge of the
    WHOLE sheet, so a 48-cell sheet has cells of about 270 px.

    Returns the keys of :func:`build_sheet` plus ``cell_w``/``cell_h`` and ``route: "native"``,
    ``labelled: True``.  Raises ``FrameExportError`` with Resolve's error when the call fails;
    the caller may fall back to :func:`capture_frames` + :func:`build_sheet`.
    """
    ext = image_ext(format)
    _check_limits(max_dimension, quality)
    wanted = _check_frames(frames)
    if len(wanted) > SHEET_MAX_CELLS:
        raise ValueError(
            f"{len(wanted)} frames is over the {SHEET_MAX_CELLS}-cell cap; use a larger step"
        )
    if labels is not None and len(labels) != len(wanted):
        raise ValueError("labels needs one entry per frame")
    if not api_has(tl, "ExportThumbnails"):
        raise FrameExportError("Timeline.ExportThumbnails is not available (needs Resolve 21.2).")

    items = []
    cells = []
    for i, frame in enumerate(wanted):
        offset, absolute = _frame_offset(tl, frame, None)  # type: ignore[misc]
        tc = _timecode_of(tl, absolute)
        label = str(labels[i]) if labels is not None else (tc or str(offset))
        items.append({"frameOffset": offset, "label": label})
        cells.append({"frame": absolute, "relative_frame": offset, "timecode": tc, "label": label})

    staging = _make_staging_dir(output_dir)
    out = os.path.join(staging, f"sheet.{ext}")
    options: dict = {"outputType": "file", "filePath": out}
    if max_dimension:
        options["maxDimension"] = int(max_dimension)
    if quality is not None and ext == "jpg":
        options["quality"] = int(quality)
    try:
        try:
            res = tl.ExportThumbnails(items, options)
        except Exception as exc:
            raise FrameExportError(
                f"Timeline.ExportThumbnails raised {type(exc).__name__}: {exc}"
            ) from exc
        if not (isinstance(res, dict) and res.get("success") is True):
            reason = res.get("error") if isinstance(res, dict) else res
            raise FrameExportError(f"Timeline.ExportThumbnails failed: {reason!r}")
        if not _wait_for_file(out):
            raise FrameExportError("Timeline.ExportThumbnails reported success but wrote no file")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    columns = int(res.get("columns") or 1)
    return {
        "path": out,
        "staging_dir": staging,
        "format": ext,
        "cols": columns,
        "rows": int(res.get("rows") or -(-len(wanted) // columns)),
        "cell_px": res.get("cellWidth"),
        "cell_w": res.get("cellWidth"),
        "cell_h": res.get("cellHeight"),
        "width": res.get("width"),
        "height": res.get("height"),
        "cells": _legend(cells, columns),
        "route": "native",
        "labelled": True,
    }


def playhead_frame(tl) -> int | None:
    """The playhead as an absolute timeline frame, or None when the page has no readable playhead."""
    located = _frame_offset(tl, None, _playhead_timecode(tl))
    return located[1] if located else None


def timeline_resolution(tl) -> tuple[int, int] | None:
    """``(width, height)`` of the timeline, or None when the settings are unreadable."""
    from .. import compat

    try:
        return (
            int(compat.get_setting(tl, "timelineResolutionWidth")),
            int(compat.get_setting(tl, "timelineResolutionHeight")),
        )
    except (TypeError, ValueError):
        return None


def extract_file_frame(
    path: str,
    frame: int = 0,
    *,
    crop: Sequence[int] | None = None,
    max_dimension: int = 0,
    format: str = "jpg",
    output_dir: str = "",
) -> dict:
    """One frame of a media or render file through ffmpeg; no Resolve call.

    ``frame`` is a 0-based frame index of that file; ``crop`` is ``[x, y, w, h]`` in source
    pixels.  A variable-frame-rate file is refused.  Returns ``path``, ``staging_dir``,
    ``format``, ``frame``, ``timecode`` (the file's own, non-drop), ``seconds``, ``width``,
    ``height``, ``fps`` and ``route: "ffmpeg_file"``.
    """
    from ..cutmaster.media.vfr import VFRProbeError, detect_vfr

    ext = image_ext(format)
    _check_limits(max_dimension, None)
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError(f"frame must be a 0-based frame index of the file; got {frame!r}")
    option_err = proc.option_like_path_error(path)
    if option_err:
        raise ValueError(option_err)
    real = os.path.realpath(os.path.expanduser(path))
    if not os.path.isfile(real):
        raise FileNotFoundError(f"no such file: {path}")
    try:
        info = detect_vfr(real)
    except VFRProbeError as exc:
        raise FrameExportError(f"cannot read the frame rate of {path}: {exc}") from exc
    if info["is_vfr"]:
        raise FrameExportError(
            f"{path} is variable frame rate; frame numbers do not map to time. "
            "Convert it to constant frame rate first."
        )
    fps = float(info["r_fps"])
    vf = f"select=eq(n\\,{frame})"
    if crop:
        try:
            x, y, w, h = (int(v) for v in crop)
        except (TypeError, ValueError):
            raise ValueError("crop must be [x, y, width, height] in pixels") from None
        if x < 0 or y < 0 or w < 1 or h < 1:
            raise ValueError(f"crop {list(crop)!r} must have x, y >= 0 and a positive size")
        vf += f",crop={w}:{h}:{x}:{y}"
    if max_dimension:
        m = int(max_dimension)
        vf += f",scale=w='min(iw,{m})':h='min(ih,{m})':force_original_aspect_ratio=decrease"
    staging = _make_staging_dir(output_dir)
    out = os.path.join(staging, f"frame.{ext}")
    try:
        _run_ffmpeg(
            ["-y", "-i", real, "-vf", vf, "-frames:v", "1", "-fps_mode", "vfr", "-q:v", "2", out],
            "frame",
        )
        if not os.path.isfile(out):
            raise FrameExportError(f"{path} has no frame {frame}")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    w, h = _probe_size(out)
    try:
        tc = addressing.frames_to_timecode(frame, fps)
    except Exception:
        tc = None
    return {
        "path": out,
        "staging_dir": staging,
        "format": ext,
        "frame": frame,
        "timecode": tc,
        "seconds": round(frame / fps, 3),
        "fps": fps,
        "width": w,
        "height": h,
        "route": "ffmpeg_file",
    }


# ---------------------------------------------------------------------------
# Frame evidence (L7-W-002)
# ---------------------------------------------------------------------------
#
# Structural readback cannot see render-level failures: an offline-placed title passes every
# readback and renders nothing, and a CDL cannot be read back on builds before 21.2.  These
# two functions look at exported frame files (no Resolve call, no numpy) so any lane's proof
# step can ask "is the frame black?" and "did the frame change?".

#: ffmpeg's ``psnr`` prints ``average:inf`` for two identical pictures.
_PSNR_AVERAGE = re.compile(r"PSNR[^\n]*?average:(inf|[0-9.]+)")


def _frame_file(path: str) -> str:
    """``path`` as a real file ffmpeg may be given, or a clear error."""
    option_err = proc.option_like_path_error(path)
    if option_err:
        raise ValueError(option_err)
    real = os.path.realpath(os.path.expanduser(str(path)))
    if not os.path.isfile(real):
        raise FileNotFoundError(f"no such file: {path}")
    return real


def _ffmpeg_capture(args: list[str], what: str):
    """Run ffmpeg and return the finished ``ProcResult``; a failure raises ``FrameExportError``."""
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise FrameExportError(
            f"ffmpeg is needed for the {what} and was not found; install it (brew install ffmpeg)."
        )
    res = proc.safe_run(proc.ffmpeg_cmd(*args, ffmpeg=ffmpeg), timeout=60)
    if not res.ok:
        raise FrameExportError(
            f"ffmpeg could not make the {what}: {(res.stderr or res.error or '').strip()[-400:]}"
        )
    return res


def frame_luma(path: str) -> dict:
    """Luma of an image file on a 0-255 scale: ``{y_min, y_avg, y_max}``.

    The picture is converted to full-range grey first, so a black frame reads 0 and a white
    one 255 whatever the file's own range (ffmpeg's limited-range black is 16).  The first
    frame of a video file is read.  A frame that renders nothing (an offline title over
    black) has ``y_max`` of 0.
    """
    real = _frame_file(path)
    res = _ffmpeg_capture(
        [
            "-v", "error", "-i", real, "-frames:v", "1",
            "-vf", "scale=in_range=full:out_range=full,format=gray,signalstats,"
            "metadata=mode=print:file=-",
            "-f", "null", "-",
        ],
        "luma reading",
    )  # fmt: skip
    found: dict[str, float] = {}
    for line in res.stdout.splitlines():
        key, _, value = line.strip().partition("=")
        if key.startswith("lavfi.signalstats.Y") and key[19:] in ("MIN", "AVG", "MAX"):
            try:
                found[key[19:]] = float(value)
            except ValueError:
                pass
    if len(found) != 3:
        raise FrameExportError(f"ffmpeg gave no luma statistics for {path}")
    return {
        "y_min": int(found["MIN"]),
        "y_avg": round(found["AVG"], 3),
        "y_max": int(found["MAX"]),
    }


def frame_diff(a: str, b: str) -> dict:
    """How far two image files of the same size are apart: ``{psnr, identical}``.

    ``identical`` is true only when every pixel matches (``psnr`` is then ``None``: the ratio
    is infinite).  Otherwise ``psnr`` is the average PSNR in dB, so lower means more change
    (a lossy re-encode of the same picture stays above about 40).  Files of different sizes
    cannot be compared and raise ``FrameExportError``.
    """
    res = _ffmpeg_capture(
        ["-i", _frame_file(a), "-i", _frame_file(b), "-lavfi", "psnr", "-f", "null", "-"],
        "frame comparison",
    )
    match = _PSNR_AVERAGE.search(res.stderr)
    if not match:
        raise FrameExportError("ffmpeg gave no PSNR for the two frames")
    if match.group(1) == "inf":
        return {"psnr": None, "identical": True}
    return {"psnr": round(float(match.group(1)), 3), "identical": False}


def save_sheet(sheet: dict, legend: dict, output_dir: str = "") -> dict:
    """Copy a sheet out of its staging directory with a ``.json`` sidecar; remove the staging.

    The files go to ``<output_dir or ~/Documents/resolve-exports>/contact-sheets/`` under a
    unique name.  Returns ``{path, sidecar}``.
    """
    base = output_dir or os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports")
    target = paths.confine_output_path(os.path.join(base, "contact-sheets"))
    os.makedirs(target, exist_ok=True)
    stem = f"sheet_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}"
    dest = os.path.join(target, f"{stem}.{sheet['format']}")
    sidecar = os.path.join(target, f"{stem}.json")
    shutil.copyfile(sheet["path"], dest)
    paths.write_atomically(sidecar, json.dumps({**legend, "path": dest}, indent=2, default=str))
    _remove_staging(sheet.get("staging_dir"))
    return {"path": dest, "sidecar": sidecar}


def get_timeline_frame_info() -> dict:
    """Get metadata about the current frame without exporting it.

    Returns the timeline name, timecode, start/end frame (end exclusive), the clip under the
    playhead, and what can be done about a frame right now: ``current_page``,
    ``playhead_readable``, ``can_export_frame`` (``Timeline.ExportFrame`` works on every page;
    without it the page must have a playhead for ``ExportCurrentFrameAsStill``), ``routes``
    (which export calls this build has), ``ffmpeg`` (path or None) and ``current_item``.
    Raises ``TimelineNotFound`` when no timeline is current.
    """
    resolve, project, _ = _boilerplate()

    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")

    info = {
        "timeline": tl.GetName(),
    }

    try:
        info["timecode"] = tl.GetCurrentTimecode()
    except (AttributeError, TypeError):
        pass

    try:
        info["start_frame"] = tl.GetStartFrame()
        info["end_frame"] = tl.GetEndFrame()
    except (AttributeError, TypeError):
        pass

    # Get current video item under playhead
    item = None
    try:
        item = tl.GetCurrentVideoItem()
        if item:
            info["current_clip"] = item.GetName()
            info["clip_duration"] = item.GetDuration()
    except (AttributeError, TypeError):
        pass

    try:
        page = str(resolve.GetCurrentPage() or "").lower() or None
    except Exception:
        page = None
    routes = {
        "export_frame": api_has(tl, "ExportFrame"),
        "export_current_frame_as_still": api_has(project, "ExportCurrentFrameAsStill"),
        "export_thumbnails": api_has(tl, "ExportThumbnails"),
    }
    info["current_page"] = page
    info["playhead_readable"] = _playhead_timecode(tl) is not None
    info["routes"] = routes
    info["can_export_frame"] = routes["export_frame"] or (
        routes["export_current_frame_as_still"]
        and page not in _NO_STILL_PAGES
        and info["playhead_readable"]
    )
    info["ffmpeg"] = proc.which_tool("ffmpeg")
    current = None
    if item:
        try:
            current = {"id": item.GetUniqueId(), "name": item.GetName()}
        except (AttributeError, TypeError):
            current = None
    info["current_item"] = current
    return info
