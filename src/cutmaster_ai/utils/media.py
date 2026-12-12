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
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence

from .. import addressing, readback
from ..context import playback_guard, restoring_page, restoring_playhead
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

    with resolve_gate.released():  # file work only: other Resolve calls may run meanwhile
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

    resolve, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")

    staging = _make_staging_dir(output_dir)
    path = os.path.join(staging, f"frame.{ext}")
    try:
        result = _export(resolve, project, tl, path, ext, frame, roi, max_dimension, quality)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    result["staging_dir"] = staging
    return result


def _export(resolve, project, tl, path, ext, frame, roi, max_dimension, quality) -> dict:
    native_error: str | None = None
    result: dict | None = None
    absolute: int | None = frame
    timecode: str | None = None

    if api_has(tl, "ExportFrame"):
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


def get_timeline_frame_info() -> dict:
    """Get metadata about the current frame without exporting it.

    Returns timecode, frame numbers, timeline name, and current clip info.
    Raises ``TimelineNotFound`` when no timeline is current.
    """
    _, project, _ = _boilerplate()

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
    try:
        item = tl.GetCurrentVideoItem()
        if item:
            info["current_clip"] = item.GetName()
            info["clip_duration"] = item.GetDuration()
    except (AttributeError, TypeError):
        pass

    return info
