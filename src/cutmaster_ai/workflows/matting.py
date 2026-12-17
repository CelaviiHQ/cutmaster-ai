"""Matting workflows (L7-O-006, L7-O-008, L7-O-009): SAM 2.1 mattes, depth clips, and placing them.

``cutmaster_segment_object`` finds the source file and frame range of a timeline item or a media
pool clip, then runs SAM 2.1 on it in a background job (``utils/jobs.py``) and writes one matte clip
per object through ``utils/matte.py``. Resolve is read once, before the job starts; the job itself
never touches Resolve, so the bridge stays free while the model runs.

``cutmaster_estimate_depth`` does the same for a depth clip: Depth Anything V2 Small over a frame
range in a background job, one range for the whole clip, written through the same writer.

``cutmaster_place_matte`` imports a matte or depth clip and puts it on the track above its source
item, on the same frames, and reads back where it landed.

Frame numbers in both tools are offsets from the first visible frame of a timeline item (0 = the
item's first frame on the timeline) or from the first frame of a media pool clip, the same offset
space ``ExportFrame`` uses. Prompt coordinates are pixels of the source file.

The method is the validated "SAM Phone Comp" one used for the StoreMingle b-roll: one object per
SAM pass, a box plus a point for a surface, a point plus a negative point for what covers it.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

from .. import addressing, clipinfo, compat, context, readback
from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    InvalidClipInfo,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from ..tools.media_pool import checked_import
from ..tools.timeline_mgmt import _append_and_verify, _build_of
from ..utils import depth, jobs, matte, paths, sam
from .titles import MEDIA_VIDEO, _check_target, _video_snapshot

DEFAULT_MATTE_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports", "mattes")

#: An object whose mask covers this share of the frame on any frame took more than the object.
_TOO_BIG = 0.9
#: Mask value that counts as "in" when measuring coverage.
_IN = 0.5


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


def _tc_frames(props: dict, fps: float) -> tuple[int, bool]:
    """``(start TC as a frame count, drop frame)`` of a clip from its ``Start TC`` property."""
    tc = (props.get("Start TC") or "").strip()
    if not tc:
        return 0, False
    try:
        return addressing.timecode_to_frames(tc, fps), ";" in tc
    except Exception:  # an odd timecode string: treat the clip as starting at zero
        return 0, False


def _find_source(project, mp, source: str, timeline: str) -> dict:
    """The file, fps and frame range behind ``source`` (timeline item id, else media pool clip id)."""
    tl = (
        addressing.resolve_timeline(project, timeline) if timeline else project.GetCurrentTimeline()
    )
    item = None
    if tl:
        with contextlib.suppress(AddressNotFound):
            item = addressing.resolve_item(tl, source)
    if item is not None:
        pool = item.GetMediaPoolItem()
        if pool is None:
            raise InvalidAddress(
                f"item {item.GetName()!r} has no media pool clip (a generator, title or nested "
                "timeline has no file to segment)"
            )
        props = compat.get_clip_property(pool) or {}
        fps = float(props.get("FPS") or 0)
        tl_fps = addressing.timeline_frame_rate(tl)
        if not fps or (tl_fps and abs(fps - tl_fps) > 0.01):
            raise InvalidAddress(
                f"the clip runs at {fps} fps on a {tl_fps} fps timeline; segment the media pool "
                "clip itself (pass its clip id) or conform the rate first"
            )
        duration = int(item.GetDuration())
        src_start, src_end = int(item.GetSourceStartFrame()), int(item.GetSourceEndFrame())
        if abs((src_end - src_start) - duration) > 1:
            raise InvalidAddress(
                f"item {item.GetName()!r} is retimed ({duration} timeline frames show "
                f"{src_end - src_start} source frames); its frames do not map one to one"
            )
        tc, drop = _tc_frames(props, fps)
        file_first = src_start - tc if tc and src_start >= tc else src_start
        return {
            "kind": "item",
            "id": item.GetUniqueId(),
            "name": item.GetName(),
            "path": props.get("File Path") or "",
            "fps": fps,
            "frames": duration,
            "file_first": file_first,
            "tc_frames": tc,
            "drop": drop,
            "timeline": tl,
            "item": item,
        }
    try:
        clip = addressing.resolve_clip(mp, source)
    except AddressNotFound:
        raise AddressNotFound(
            f"{source!r} is neither a timeline item (on {tl.GetName() if tl else 'no timeline'}) "
            "nor a media pool clip; pass a unique id",
            unresolved=[source],
        ) from None
    props = compat.get_clip_property(clip) or {}
    fps = float(props.get("FPS") or 0)
    frames = int(props.get("Frames") or 0)
    if not fps or not frames:
        raise InvalidAddress(f"clip {clip.GetName()!r} has no frame rate or length (is it video?)")
    tc, drop = _tc_frames(props, fps)
    return {
        "kind": "clip",
        "id": clip.GetUniqueId(),
        "name": clip.GetName(),
        "path": props.get("File Path") or "",
        "fps": fps,
        "frames": frames,
        "file_first": 0,
        "tc_frames": tc,
        "drop": drop,
        "timeline": None,
        "item": None,
    }


def _source_range(source: str, timeline: str, first_frame: int, last_frame: int):
    """``(src, first, last, count, start_tc)``: the file behind ``source`` and the range asked for."""
    _, project, mp = _boilerplate()
    src = _find_source(project, mp, source, timeline)
    if not src["path"] or not os.path.isfile(src["path"]):
        raise InvalidAddress(
            f"the media file for {src['name']!r} is not on disk ({src['path'] or 'no path'}); "
            "relink it first"
        )
    first = first_frame
    last = src["frames"] - 1 if last_frame < 0 else last_frame
    if first < 0 or last < first or last >= src["frames"]:
        raise InvalidAddress(
            f"frames {first}..{last} are outside the source's 0..{src['frames'] - 1}"
        )
    first_tc = src["tc_frames"] + src["file_first"] + first
    start_tc = addressing.frames_to_timecode(first_tc, src["fps"], src["drop"])
    return src, first, last, last - first + 1, start_tc


def _parse_object(raw, default_frame: int, index: int) -> sam.ObjectPrompt:
    if not isinstance(raw, dict):
        raise InvalidAddress(f"objects[{index}] must be an object with name, box and/or points")
    unknown = set(raw) - {"name", "box", "points", "frame"}
    if unknown:
        raise InvalidAddress(
            f"objects[{index}]: unknown key(s) {sorted(unknown)}; use name, box, points, frame"
        )
    name = raw.get("name") or f"object{index + 1}"
    try:
        paths.safe_id_filename(name)
    except ValueError as exc:
        raise InvalidAddress(f"objects[{index}]: {exc}") from None
    box = raw.get("box")
    if box is not None:
        if not isinstance(box, list | tuple) or len(box) != 4:
            raise InvalidAddress(f"objects[{index}]: box is [x0, y0, x1, y1]")
        box = tuple(float(v) for v in box)
    points = []
    for p in raw.get("points") or []:
        if not isinstance(p, list | tuple) or len(p) not in (2, 3):
            raise InvalidAddress(f"objects[{index}]: a point is [x, y] or [x, y, label]")
        points.append((float(p[0]), float(p[1]), int(p[2]) if len(p) == 3 else 1))
    frame = raw.get("frame", default_frame)
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise InvalidAddress(f"objects[{index}]: frame must be a whole number")
    return sam.ObjectPrompt(name=name, frame=frame, points=points, box=box)


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------


def _coverage(masks: list) -> dict:
    """How much of the frame an object's mask covers: the check against 'returned nothing'."""
    area = [float((m > _IN).mean()) for m in masks]
    return {
        "min": round(min(area), 4),
        "max": round(max(area), 4),
        "mean": round(sum(area) / len(area), 4),
        "empty_frames": sum(1 for a in area if a == 0.0),
    }


def _segment_job(spec: dict) -> dict:
    """Runs on the job thread: SAM, the debug sheet, one matte clip per object."""
    started = time.monotonic()
    seg = sam.segment_video(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        spec["objects"],
        model=spec["model"],
        device=spec["device"],
        max_dimension=spec["max_dimension"],
    )
    sam_seconds = time.monotonic() - started
    width, height = seg.source_size
    out_dir = spec["out_dir"]
    stem = spec["stem"]
    sheet = sam.debug_sheet(seg, os.path.join(out_dir, f"{stem}-debug.png"))
    mattes, warnings = [], list(seg.notes)
    for obj in spec["objects"]:
        cover = _coverage(seg.masks[obj.name])
        if cover["empty_frames"]:
            warnings.append(
                f"{obj.name}: no mask on {cover['empty_frames']} frame(s); move the point onto "
                "the object and look at the debug sheet"
            )
        if cover["max"] > _TOO_BIG:
            warnings.append(
                f"{obj.name}: the mask covers over {int(_TOO_BIG * 100)}% of the frame on some "
                "frame; the prompt probably took more than the object"
            )
        written = matte.write_matte(
            sam.iter_matte_frames(seg, obj.name, width, height),
            os.path.join(out_dir, f"{stem}-{obj.name}.mov"),
            fps=spec["fps"],
            fmt=spec["fmt"],
            start_timecode=spec["start_tc"],
            expected_frames=spec["count"],
        )
        mattes.append(
            {
                "object": obj.name,
                "path": written["path"],
                "format": written["format"],
                "frames": written["frames"],
                "start_timecode": written["start_timecode"],
                "seconds_of_sam": seg.seconds[obj.name],
                "coverage": cover,
            }
        )
    total = time.monotonic() - started
    return {
        "mattes": mattes,
        "debug_sheet": sheet,
        "model": seg.model,
        "device": seg.device,
        "frames": spec["count"],
        "decoded_size": list(seg.size),
        "matte_size": [width, height],
        "seconds": {
            "sam": round(sam_seconds, 2),
            "total": round(total, 2),
            "sam_per_frame_per_object": round(
                sam_seconds / (spec["count"] * max(1, len(spec["objects"]))), 3
            ),
        },
        "place_with": {
            "tool": "cutmaster_place_matte",
            "source": spec["source_id"],
            "first_frame": spec["first"],
        },
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# cutmaster_segment_object
# ---------------------------------------------------------------------------


def segment_object(
    *,
    source: str,
    objects: list,
    first_frame: int = 0,
    last_frame: int = -1,
    prompt_frame: int = -1,
    model: str = sam.DEFAULT_MODEL,
    output: str = "prores4444",
    output_dir: str = "",
    max_dimension: int = sam.DEFAULT_MAX_DIMENSION,
    device: str = "auto",
    timeline: str = "",
) -> dict:
    """The plain function behind ``cutmaster_segment_object``; starts the job, returns its id."""
    if output not in matte.FORMATS:
        raise InvalidAddress(f"output must be one of {matte.FORMATS}, got {output!r}")
    if not isinstance(objects, list) or not objects:
        raise InvalidAddress("objects must be a non-empty list of {name, box, points, frame}")
    for label, value in (("first_frame", first_frame), ("last_frame", last_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    model_name = sam.model_id(model)  # refuse an unknown size before Resolve is read
    status = sam.sam_status()
    if not status["available"]:
        raise sam.SamUnavailable(f"missing: {', '.join(status['missing'])}")

    src, first, last, count, start_tc = _source_range(source, timeline, first_frame, last_frame)
    default_prompt = first if prompt_frame < 0 else prompt_frame
    prompts = []
    for i, raw in enumerate(objects):
        obj = _parse_object(raw, default_prompt, i)
        if not first <= obj.frame <= last:
            raise InvalidAddress(
                f"objects[{i}] ({obj.name}): prompt frame {obj.frame} is outside {first}..{last}"
            )
        obj.frame -= first  # an index into the decoded range from here on
        prompts.append(obj)

    stem_src = Path(src["path"]).stem
    stem = f"{stem_src}_{first}-{last}"
    base = paths.confine_output_path(output_dir or DEFAULT_MATTE_DIR)
    out_dir = os.path.join(base, f"{stem_src}-{int(time.time())}")
    spec = {
        "path": src["path"],
        "file_first": src["file_first"],
        "first": first,
        "count": count,
        "objects": prompts,
        "model": model,
        "device": device,
        "max_dimension": max_dimension,
        "out_dir": out_dir,
        "stem": stem,
        "fps": src["fps"],
        "fmt": output,
        "start_tc": start_tc,
        "source_id": src["id"],
    }
    job_id = jobs.start_job("segment_object", _segment_job, spec)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source": {"kind": src["kind"], "id": src["id"], "name": src["name"], "path": src["path"]},
        "range": {"first_frame": first, "last_frame": last, "frames": count, "fps": src["fps"]},
        "objects": [o.name for o in prompts],
        "model": model_name,
        "output": output,
        "output_dir": out_dir,
        "start_timecode": start_tc,
        "note": (
            "SAM runs in the background and never touches Resolve. The job result lists one "
            "matte per object, a debug sheet (look at it first) and the place_with arguments."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_segment_object(
    source: str,
    objects: list[dict],
    first_frame: int = 0,
    last_frame: int = -1,
    prompt_frame: int = -1,
    model: str = "small",
    output: str = "prores4444",
    output_dir: str = "",
    max_dimension: int = 1280,
    device: str = "auto",
    timeline: str = "",
) -> str:
    """Cut an object out of a clip with SAM 2.1 and write a matte clip per object (background job).

    Prompt each object on one frame; SAM follows it forward and backward over the range and the
    result is one soft matte per object, same frame count, fps and start timecode as the source
    range. Returns a ``job_id`` at once: poll ``cutmaster_job_status`` for the matte paths, a debug
    sheet and the arguments for ``cutmaster_place_matte``. Look at the debug sheet before using a
    matte: a box often takes the whole object (a phone, case and all), and a point that misses
    the object returns nothing. For a thumb or hand in front of a surface use two objects: the
    surface (box plus a point on it) and the occluder (a point on it, a negative point on the
    surface). Magic Mask (``cutmaster_create_magic_mask``) and ``cutmaster_chroma_key`` need no
    install; use this when they do not hold the edge. Needs ``pip install 'cutmaster-ai[sam]'``
    (torch, transformers >= 4.56) and ffmpeg. The first run downloads the weights from
    huggingface.co once (the Hugging Face cache, or ``CUTMASTER_MODEL_CACHE``). Runs on Apple
    ``mps`` and falls back to ``cpu``. About 2 minutes per object for 90 frames at 1280 px.

    Args:
        source: Unique id of a timeline item (frames are offsets from its first visible frame; it
            must not be retimed and must run at the timeline's rate) or of a media pool clip
            (offsets from the clip's first frame).
        objects: One entry per matte: ``{"name": "phone", "box": [x0, y0, x1, y1], "points":
            [[x, y], [x, y, 0]], "frame": N}``. Points are ``[x, y]`` (on the object) or
            ``[x, y, label]`` with label 1 (on it) or 0 (on what it must not take). Pixels of the
            source file. ``frame`` is the frame the prompt was read from (default ``prompt_frame``).
            Names use letters, digits, space, dot, dash and underscore and become file names.
        first_frame: First frame of the range.
        last_frame: Last frame of the range, inclusive; -1 = to the end of the item or clip.
        prompt_frame: Default prompt frame; -1 = ``first_frame``.
        model: ``tiny``, ``small`` (the validated default), ``base_plus``, ``large`` or a Hugging
            Face model id.
        output: ``prores4444`` (alpha) or ``gray`` (a grayscale matte clip).
        output_dir: Folder for the mattes; empty = ``~/Documents/resolve-exports/mattes``.
        max_dimension: Longest side SAM sees (0 = the file's own size). Mattes are written at the
            file's size either way.
        device: ``auto`` (mps, then cpu), ``mps``, ``cpu`` or ``cuda``.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
    """
    return json.dumps(
        _ser(
            segment_object(
                source=source,
                objects=objects,
                first_frame=first_frame,
                last_frame=last_frame,
                prompt_frame=prompt_frame,
                model=model,
                output=output,
                output_dir=output_dir,
                max_dimension=max_dimension,
                device=device,
                timeline=timeline,
            )
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# cutmaster_estimate_depth
# ---------------------------------------------------------------------------


def _depth_job(spec: dict) -> dict:
    """Runs on the job thread: the depth model, one range for the clip, the preview, the clip."""
    started = time.monotonic()
    est = depth.estimate_video(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        model=spec["model"],
        device=spec["device"],
        max_dimension=spec["max_dimension"],
    )
    low, high = depth.clip_range(est.raw)
    warnings = list(est.notes)
    if high - low <= 1e-6:
        warnings.append(
            "the model found no depth range in this clip (a flat or empty picture); the clip is black"
        )
    width, height = est.source_size
    out_dir = spec["out_dir"]
    sheet = depth.preview_sheet(
        est, low, high, spec["invert"], os.path.join(out_dir, f"{spec['stem']}-depth-preview.png")
    )
    written = matte.write_matte(
        depth.iter_depth_frames(est, low, high, spec["invert"], width, height),
        os.path.join(out_dir, f"{spec['stem']}-depth.mov"),
        fps=spec["fps"],
        fmt=spec["fmt"],
        start_timecode=spec["start_tc"],
        expected_frames=spec["count"],
        bits=16,
    )
    total = time.monotonic() - started
    return {
        "depth": {
            "path": written["path"],
            "format": written["format"],
            "frames": written["frames"],
            "start_timecode": written["start_timecode"],
            "near": "black" if spec["invert"] else "white",
            "bits": written["bits"],
            "range": {
                "low": round(low, 4),
                "high": round(high, 4),
                "percentiles": [1, 99],
                "scope": "one range for every frame of the clip",
            },
            "mean_frame_change": depth.frame_change(est.raw, low, high),
        },
        "preview": sheet,
        "model": est.model,
        "licence": depth.licence_of(est.model),
        "licence_note": depth.licence_note(est.model),
        "device": est.device,
        "frames": spec["count"],
        "decoded_size": list(est.size),
        "depth_size": list(est.depth_size),
        "matte_size": [width, height],
        "seconds": {
            "model": round(est.seconds, 2),
            "total": round(total, 2),
            "model_per_frame": round(est.seconds / spec["count"], 3),
        },
        "place_with": {
            "tool": "cutmaster_place_matte",
            "matte_clip": written["path"],
            "source": spec["source_id"],
            "first_frame": spec["first"],
        },
        "warnings": warnings,
    }


def estimate_depth(
    *,
    source: str,
    first_frame: int = 0,
    last_frame: int = -1,
    model: str = depth.DEFAULT_MODEL,
    output: str = "gray",
    invert: bool = False,
    output_dir: str = "",
    max_dimension: int = depth.DEFAULT_MAX_DIMENSION,
    device: str = "auto",
    timeline: str = "",
) -> dict:
    """The plain function behind ``cutmaster_estimate_depth``; starts the job, returns its id."""
    if output not in matte.FORMATS:
        raise InvalidAddress(f"output must be one of {matte.FORMATS}, got {output!r}")
    for label, value in (("first_frame", first_frame), ("last_frame", last_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    model_name = depth.model_id(model)  # refuse an unknown model before Resolve is read
    status = depth.depth_status()
    if not status["available"]:
        raise depth.DepthUnavailable(f"missing: {', '.join(status['missing'])}")

    src, first, last, count, start_tc = _source_range(source, timeline, first_frame, last_frame)
    stem_src = Path(src["path"]).stem
    base = paths.confine_output_path(output_dir or DEFAULT_MATTE_DIR)
    out_dir = os.path.join(base, f"{stem_src}-{int(time.time())}")
    spec = {
        "path": src["path"],
        "file_first": src["file_first"],
        "first": first,
        "count": count,
        "model": model,
        "device": device,
        "max_dimension": max_dimension,
        "invert": bool(invert),
        "out_dir": out_dir,
        "stem": f"{stem_src}_{first}-{last}",
        "fps": src["fps"],
        "fmt": output,
        "start_tc": start_tc,
        "source_id": src["id"],
    }
    job_id = jobs.start_job("estimate_depth", _depth_job, spec)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source": {"kind": src["kind"], "id": src["id"], "name": src["name"], "path": src["path"]},
        "range": {"first_frame": first, "last_frame": last, "frames": count, "fps": src["fps"]},
        "model": model_name,
        "licence": depth.licence_of(model_name),
        "licence_note": depth.licence_note(model_name),
        "output": output,
        "near": "black" if invert else "white",
        "output_dir": out_dir,
        "start_timecode": start_tc,
        "note": (
            "The depth model runs in the background and never touches Resolve. The job result "
            "gives the depth clip, a preview sheet (look at it first) and the place_with arguments."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_estimate_depth(
    source: str,
    first_frame: int = 0,
    last_frame: int = -1,
    model: str = "small",
    output: str = "gray",
    invert: bool = False,
    output_dir: str = "",
    max_dimension: int = 1024,
    device: str = "auto",
    timeline: str = "",
) -> str:
    """Estimate relative depth for a frame range and write it as a depth clip (background job).

    Resolve Studio's own Depth Map effect and Magic Mask are the zero-dependency route: they need
    no install and no export, so use them first. Use this when you need the depth as a clip on disk
    (for a Fusion or Color-page matte, a defocus, fog or a relight) or when the built-in effect does
    not hold the shot. The default model is Depth Anything V2 Small (Apache-2.0) run through
    ``transformers``; Base and Large are sharper but CC-BY-NC-4.0 (non commercial), and the result
    names the licence of the model that ran (``licence``, ``licence_note``). It gives relative depth
    only, with no metric scale: near is white (``invert`` makes near black), and one range for the
    whole clip (the 1st to 99th percentile over every frame) keeps the brightness from pumping
    between frames. The clip has the source range's frame count, fps and start timecode and the
    file's own size. Returns a ``job_id`` at once: poll ``cutmaster_job_status`` for the clip path,
    a preview sheet (each plate over its depth map; look at it first) and the arguments for
    ``cutmaster_place_matte``, which places the depth clip above its source unchanged. Needs
    ``pip install 'cutmaster-ai[depth]'`` (torch, transformers) and ffmpeg. The first run downloads
    the weights from huggingface.co once (the Hugging Face cache, or ``CUTMASTER_MODEL_CACHE``).
    Runs on Apple ``mps`` and falls back to ``cpu``. The ``gray`` output keeps 16-bit samples into
    ProRes 422 HQ luma (10 bits), which holds a smooth depth ramp; the ``prores4444`` alpha steps
    in 8 bits.

    Args:
        source: Unique id of a timeline item (frames are offsets from its first visible frame; it
            must not be retimed and must run at the timeline's rate) or of a media pool clip
            (offsets from the clip's first frame).
        first_frame: First frame of the range.
        last_frame: Last frame of the range, inclusive; -1 = to the end of the item or clip.
        model: ``small`` (Depth Anything V2 Small, Apache-2.0, the default), ``base`` or ``large``
            (CC-BY-NC-4.0, non commercial; slower, more detail), or any Hugging Face id of a
            depth-estimation model (its licence is yours to check).
        output: ``gray`` (a grayscale clip, the default for a picture of depth) or ``prores4444``
            (depth in the alpha channel).
        invert: False = near is white; True = near is black.
        output_dir: Folder for the clip; empty = ``~/Documents/resolve-exports/mattes``.
        max_dimension: Longest side decoded for the model (0 = the file's own size). The clip is
            written at the file's size either way.
        device: ``auto`` (mps, then cpu), ``mps``, ``cpu`` or ``cuda``.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
    """
    return json.dumps(
        _ser(
            estimate_depth(
                source=source,
                first_frame=first_frame,
                last_frame=last_frame,
                model=model,
                output=output,
                invert=invert,
                output_dir=output_dir,
                max_dimension=max_dimension,
                device=device,
                timeline=timeline,
            )
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# cutmaster_place_matte
# ---------------------------------------------------------------------------


def _matte_clip(mp, matte_ref: str) -> tuple[object, bool]:
    """The pool clip for a matte file path or clip id; imports the file when it is not in the pool."""
    if os.path.isfile(matte_ref):
        with contextlib.suppress(AddressNotFound):
            return addressing.resolve_clip(mp, matte_ref), False
        result = checked_import(mp, [matte_ref])
        if not result["imported"]:
            raise WriteNotApplied(f"Resolve imported nothing from {matte_ref}")
        return addressing.resolve_clip(mp, result["items"][0]["unique_id"]), True
    return addressing.resolve_clip(mp, matte_ref), False


def place_matte(
    *,
    matte_clip: str,
    source: str,
    first_frame: int = 0,
    track_index: int = 0,
    timeline: str = "",
) -> dict:
    """The plain function behind ``cutmaster_place_matte``; returns a result dict."""
    for label, value in (("first_frame", first_frame), ("track_index", track_index)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InvalidAddress(f"{label} must be a whole number from 0, got {value!r}")
    resolve, project, mp = _boilerplate()
    warnings: list[str] = []
    with context.restoring_timeline(project):
        target = (
            addressing.resolve_timeline(project, timeline)
            if timeline
            else project.GetCurrentTimeline()
        )
        if not target:
            raise TimelineNotFound("No current timeline.")
        item = addressing.resolve_item(target, source)
        landed_on = item.GetTrackTypeAndIndex()
        if not landed_on or landed_on[0] != "video":
            raise InvalidAddress(f"{item.GetName()!r} is not on a video track")
        src_track = int(landed_on[1])
        track = track_index or src_track + 1

        clip, imported = _matte_clip(mp, matte_clip)
        props = compat.get_clip_property(clip) or {}
        frames = int(props.get("Frames") or 0)
        fps = float(props.get("FPS") or 0)
        tl_fps = addressing.timeline_frame_rate(target)
        if not frames:
            raise InvalidAddress(f"clip {clip.GetName()!r} has no frames; is it a matte clip?")
        if tl_fps and abs(fps - tl_fps) > 0.01:
            raise InvalidClipInfo(
                f"the matte runs at {fps} fps and the timeline at {tl_fps}; a matte is written at "
                "its source's rate, so it only lines up on a timeline of the same rate",
                code="RATE_MISMATCH",
            )
        start = int(item.GetStart()) + first_frame
        end = addressing.end_exclusive(start, frames)
        if end > int(item.GetEnd()):
            raise InvalidClipInfo(
                f"the matte ({frames} frames from offset {first_frame}) runs past the end of "
                f"{item.GetName()!r} ({item.GetDuration()} frames)",
                code="OUT_OF_RANGE",
            )

        count = int(target.GetTrackCount("video") or 0)
        added_track = False
        while count < track:
            before = count
            if not api_has(target, "AddTrack") or not target.AddTrack("video"):
                raise WriteNotApplied(f"could not add video track {before + 1}")
            count = int(target.GetTrackCount("video") or 0)
            if count != before + 1:
                raise WriteNotApplied(f"AddTrack left {count} video tracks (wanted {before + 1})")
            added_track = True
        _check_target(target, track, start, end, None)
        before_items = _video_snapshot(target)

        readback.set_current_timeline_checked(project, target)
        rows = clipinfo.validate_clip_infos(
            target,
            [
                {
                    "mediaPoolItem": clip,
                    "startFrame": 0,
                    "endFrame": frames,
                    "mediaType": MEDIA_VIDEO,
                    "trackIndex": track,
                    "recordFrame": start,
                }
            ],
            kind="append",
            build=_build_of(resolve),
            warnings=warnings,
        )
        with context.restoring_playhead(target):
            _append_and_verify(resolve, project, mp, target, rows, warnings)

        after = _video_snapshot(target)
        known = {row[0] for rows_ in before_items.values() for row in rows_}
        fresh = [row for row in after.get(track, []) if row[0] not in known]
        if len(fresh) != 1:
            raise WriteNotApplied(f"expected one new item on V{track}, found {len(fresh)}: {fresh}")
        new_id, got_start, got_end = fresh[0]
        placed = addressing.resolve_item(target, new_id)
        where = placed.GetTrackTypeAndIndex()
        where = list(where) if where else None
        if where != ["video", track] or (got_start, got_end) != (start, end):
            raise WriteNotApplied(
                f"the matte landed on {where} at [{got_start}, {got_end}), not on "
                f"['video', {track}] at [{start}, {end}); it was left in place"
            )
        disturbed = [
            {"track": t, "id": row[0], "was": list(row[1:])}
            for t, rows_ in before_items.items()
            for row in rows_
            if {r[0]: r for r in after.get(t, [])}.get(row[0]) != row
        ]
        if disturbed:
            warnings.append("the append moved or removed existing items (see disturbed)")
        alpha_mode = (compat.get_clip_property(clip) or {}).get("Alpha mode")
        return {
            "placed": {
                "unique_id": new_id,
                "track": where,
                "start": got_start,
                "end": got_end,
                "start_relative": got_start - addressing.timeline_start_frame(target),
                "duration": got_end - got_start,
            },
            "aligned_to_source": {
                "source_item": item.GetUniqueId(),
                "source_track": src_track,
                "source_start": int(item.GetStart()),
                "offset": first_frame,
                "delta_frames": got_start - (int(item.GetStart()) + first_frame),
            },
            "matte_clip": {
                "unique_id": clip.GetUniqueId(),
                "name": clip.GetName(),
                "imported_now": imported,
                "frames": frames,
                "fps": fps,
                "alpha_mode": alpha_mode,
            },
            "track_added": added_track,
            "disturbed": disturbed,
            "warnings": warnings,
            "verification": "structurally verified: track, start and duration read back from the timeline",
        }


@mcp.tool
@safe_resolve_call
def cutmaster_place_matte(
    matte_clip: str,
    source: str,
    first_frame: int = 0,
    track_index: int = 0,
    timeline: str = "",
) -> str:
    """Put a matte or depth clip on the track above its source item, on the same frames, and read it back.

    Imports the matte (a file path from ``cutmaster_segment_object`` or ``cutmaster_estimate_depth``,
    or the id of a clip already in the pool) and appends it as a video-only item so that its first frame sits on the source item's
    frame ``first_frame``. The result reads back track, start, end and duration from the timeline
    and states the offset from the source (``delta_frames`` is 0 when aligned). A ProRes 4444 matte
    carries its alpha, so on the track above the source it paints white where the object is; use a
    ``gray`` matte, or wire the alpha into Fusion MatteControl, to key with it. Adds the track when
    none exists above; refuses an occupied span, a matte that runs past the item, and a matte whose
    frame rate differs from the timeline's. Uses only AppendToTimeline, AddTrack and import, so it has no build floor of its own.

    Args:
        matte_clip: Matte file path (imported when not already in the pool) or media pool clip id.
        source: Unique id of the timeline item the matte belongs to.
        first_frame: Offset from the source item's first frame where the matte starts (the
            ``first_frame`` given to ``cutmaster_segment_object``).
        track_index: 1-based video track to place on; 0 = the track above the source item.
        timeline: Timeline id, name or index; empty = the current timeline.
    """
    return json.dumps(
        _ser(
            place_matte(
                matte_clip=matte_clip,
                source=source,
                first_frame=first_frame,
                track_index=track_index,
                timeline=timeline,
            )
        ),
        indent=2,
    )
