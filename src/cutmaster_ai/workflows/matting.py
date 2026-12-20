"""Matting workflows (L7-O-006, L7-O-008, L7-O-009): SAM 2.1 mattes, depth clips, and placing them.

``cutmaster_segment_object`` finds the source file and frame range of a timeline item or a media
pool clip, then runs SAM 2.1 on it in a background job (``utils/jobs.py``) and writes one matte clip
per object through ``utils/matte.py``. Resolve is read once, before the job starts; the job itself
never touches Resolve, so the bridge stays free while the model runs.

An object can be given in words instead of a box or points (L7-O-014): ``{"name": "hand",
"text": "a hand"}``. An open-vocabulary detector (``utils/detect.py``, OWLv2 by default) boxes it on the
prompt frame, the box prompts SAM, and the result reports every detection and saves the prompt-frame
overlay. A low score, no match, or several matches is reported, not guessed.

``cutmaster_cutout_subject`` (L7-O-015) takes no prompt at all: BiRefNet cuts the foreground subject
out of every frame (PyTorch on the Apple or NVIDIA GPU, ONNX Runtime on the CPU; no remote code) and
the soft mattes go through the same writer.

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
import re
import time
from dataclasses import dataclass, field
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
from ..utils import birefnet, depth, detect, jobs, matte, model_backend, paths, sam, sam3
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
        # GetLeftOffset is exact at 100% speed (retimed items are refused above); GetSourceStartFrame
        # reads back one frame off on some items and may be timecode-based (ledger: upstream_traps)
        left = item.GetLeftOffset()
        if left is None:
            raise InvalidAddress(
                f"Resolve returned no left offset for item {item.GetName()!r}, so its first source "
                "frame is unknown; segment the media pool clip itself (pass its clip id)"
            )
        file_first = int(round(left))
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


@dataclass
class TextObject:
    """An object given in words: the detector turns it into a box on its prompt frame."""

    name: str
    text: str
    frame: int
    points: list = field(default_factory=list)  # optional refinements handed to SAM with the box


def _parse_object(raw, default_frame: int, index: int) -> sam.ObjectPrompt | TextObject:
    if not isinstance(raw, dict):
        raise InvalidAddress(
            f"objects[{index}] must be an object with name and text, box or points"
        )
    unknown = set(raw) - {"name", "box", "points", "frame", "text"}
    if unknown:
        raise InvalidAddress(
            f"objects[{index}]: unknown key(s) {sorted(unknown)}; use name, text, box, points, frame"
        )
    name = raw.get("name") or f"object{index + 1}"
    try:
        paths.safe_id_filename(name)
    except ValueError as exc:
        raise InvalidAddress(f"objects[{index}]: {exc}") from None
    text = raw.get("text")
    if text is not None:
        if not isinstance(text, str) or not text.strip() or len(text) > 200:
            raise InvalidAddress(
                f"objects[{index}]: text is a short phrase naming the object, such as 'a phone'"
            )
        if raw.get("box") is not None:
            raise InvalidAddress(
                f"objects[{index}]: give text or a box, not both; the text finds the box"
            )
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
    if text is not None:
        return TextObject(name=name, text=text.strip(), frame=frame, points=points)
    return sam.ObjectPrompt(name=name, frame=frame, points=points, box=box)


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------


def _coverage(masks: list) -> dict:
    """How much of the frame an object's mask covers: the check against 'returned nothing'."""
    areas = getattr(masks, "areas", None)  # SAM 3's lazy masks read it from the low-res logits
    area = areas() if areas else [float((m > _IN).mean()) for m in masks]
    return {
        "min": round(min(area), 4),
        "max": round(max(area), 4),
        "mean": round(sum(area) / len(area), 4),
        "empty_frames": sum(1 for a in area if a == 0.0),
    }


def _box_row(d: detect.Detection) -> dict:
    return {
        "label": d.label,
        "score": round(d.score, 3),
        "box": [round(v, 1) for v in d.box],
    }


def _check_names(names: list) -> None:
    """Refuse two mattes with one name; ``matches="all"`` makes ``name-1``, ``name-2`` after the fact."""
    lowered = [n.lower() for n in names]
    clash = sorted({n for n in names if lowered.count(n.lower()) > 1})
    if clash:
        raise InvalidAddress(
            f"object names must be unique, but {clash} appear more than once (a text object "
            "found by matches='all' is named name-1, name-2; rename the one that clashes)"
        )


def _resolve_text(spec: dict) -> tuple[list, list, list, dict | None]:
    """Detect every text object on its prompt frame: ``(prompts, detections, warnings, detector)``.

    ``prompts`` is ``spec["objects"]`` with each text object replaced by the SAM prompt(s) its
    boxes make (an object with no match is dropped and reported); box and point objects pass
    through unchanged.
    """
    texts = [o for o in spec["objects"] if isinstance(o, TextObject)]
    if not texts:
        return list(spec["objects"]), [], [], None
    found = detect.locate(
        spec["path"],
        [
            {
                "name": o.name,
                "text": o.text,
                "file_frame": spec["file_first"] + spec["first"] + o.frame,
            }
            for o in texts
        ],
        detector=spec["detector"],
        device=spec["device"],
        min_score=spec["min_score"],
        matches=spec["matches"],
        out_dir=spec["out_dir"],
        stem=spec["stem"],
    )
    info = detect.detector_info(spec["detector"])
    prompts: list = []
    detections: list = []
    warnings = list(found.notes)
    for o in spec["objects"]:
        if not isinstance(o, TextObject):
            prompts.append(o)
            continue
        hit = found.per_object[o.name]
        used = [hit["matches"][i] for i in hit["used"]]
        names = [o.name] if len(used) == 1 else [f"{o.name}-{i + 1}" for i in range(len(used))]
        kept_points = set()
        for name, d in zip(names, used, strict=True):
            pts = list(o.points)
            if len(used) > 1:  # several boxes: a point belongs only to the box that holds it
                x0, y0, x1, y1 = d.box
                pts = [p for p in pts if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
                kept_points.update(pts)
            prompts.append(sam.ObjectPrompt(name, o.frame, pts, tuple(d.box)))
        if len(used) > 1 and len(kept_points) < len(set(o.points)):
            warnings.append(
                f"{o.name}: {len(set(o.points)) - len(kept_points)} point(s) fall inside none of "
                f"the {len(used)} boxes and were dropped; each point is sent only with the box "
                "that holds it"
            )
        warnings += hit["warnings"]
        detections.append(
            {
                "object": o.name,
                "text": o.text,
                "prompt_frame": o.frame + spec["first"],
                "status": hit["status"],
                "used": [{"object": n, **_box_row(d)} for n, d in zip(names, used, strict=True)],
                "also_found": [
                    _box_row(d) for i, d in enumerate(hit["matches"]) if i not in hit["used"]
                ],
                "near_misses": [_box_row(d) for d in hit["below"]],
                "overlay": found.overlays.get(hit["file_frame"]),
            }
        )
    _check_names([o.name for o in prompts])
    detector = {
        "name": found.detector,
        "model": found.model,
        "revision": info["revision"],
        "licence": info["licence"],
        "licence_note": detect.licence_note(info),
        "device": found.device,
        "min_score": spec["min_score"] or info["min_score"],
        "matches": spec["matches"],
        "seconds": found.seconds,
    }
    return prompts, detections, warnings, detector


def _segment_job_sam3(spec: dict) -> dict:
    """Runs on the job thread (``model="sam3"``): SAM 3 finds, segments and tracks every text object
    in one pass; box and point objects go to its tracker; then the debug sheet and one matte each."""
    started = time.monotonic()
    out_dir, stem = spec["out_dir"], spec["stem"]
    warnings = list(spec["warnings"])
    texts = [(o.name, o.text) for o in spec["objects"] if isinstance(o, TextObject)]
    boxes = [o for o in spec["objects"] if isinstance(o, sam.ObjectPrompt)]
    for o in spec["objects"]:
        if isinstance(o, TextObject) and o.frame != 0:
            warnings.append(
                f"{o.name}: the prompt frame is not used with sam3; SAM 3 looks for "
                f"{o.text!r} on every frame of the range"
            )
    place_with = {
        "tool": "cutmaster_place_matte",
        "source": spec["source_id"],
        "first_frame": spec["first"],
    }
    sam_started = time.monotonic()
    run = sam3.segment_video_sam3(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        texts,
        boxes,
        matches=spec["matches"],
        device=spec["device"],
        max_dimension=spec["max_dimension"],
        frame_offset=spec["first"],
    )
    sam_seconds = time.monotonic() - sam_started - run.wait_seconds
    seg = run.segmentation
    warnings += run.warnings + seg.notes
    detections = []
    for name, text in texts:
        rows = run.found[name]
        used = [r for r in rows if r["used"]]
        detections.append(
            {
                "object": name,
                "text": text,
                "status": "found" if rows else "no_match",
                "ids": [r["object_id"] for r in rows],
                "used": used,
                "also_found": [r for r in rows if not r["used"]],
            }
        )
        if spec["matches"] == "best" and len(rows) > 1:
            warnings.append(
                f"{name}: SAM 3 tracked {len(rows)} instances of {text!r}; the most visible one "
                "was used and the others are listed in also_found (matches='all' makes a matte "
                "for each)"
            )
    if not seg.masks:
        warnings.append("nothing was segmented: SAM 3 found none of the text objects")
        return {
            "mattes": [],
            "debug_sheet": None,
            "model": sam3.MODEL_ID,
            "revision": sam3.REVISION,
            "licence": sam3.LICENCE,
            "licence_note": sam3.LICENCE_NOTE,
            "detections": detections,
            "frames": spec["count"],
            "seconds": {"total": round(time.monotonic() - started, 2)},
            "place_with": place_with,
            "warnings": warnings,
        }
    width, height = seg.source_size
    sheet = sam.debug_sheet(seg, os.path.join(out_dir, f"{stem}-debug.png"), labels=run.labels)
    mattes = []
    for name in seg.masks:
        cover = _coverage(seg.masks[name])
        track = run.tracks.get(name)
        if cover["empty_frames"] and track is not None:
            warnings.append(
                f"{name}: absent on {cover['empty_frames']} frame(s) (left or hidden), which SAM 3 reports"
            )
        elif cover["empty_frames"]:
            warnings.append(
                f"{name}: no mask on {cover['empty_frames']} frame(s); move the point onto "
                "the object and look at the debug sheet"
            )
        if cover["max"] > _TOO_BIG:
            warnings.append(
                f"{name}: the mask covers over {int(_TOO_BIG * 100)}% of the frame on some "
                "frame; the prompt probably took more than the object"
            )
        written = matte.write_matte(
            sam.iter_matte_frames(seg, name, width, height),
            os.path.join(out_dir, f"{stem}-{name}.mov"),
            fps=spec["fps"],
            fmt=spec["fmt"],
            start_timecode=spec["start_tc"],
            expected_frames=spec["count"],
        )
        row = {
            "object": name,
            "path": written["path"],
            "format": written["format"],
            "frames": written["frames"],
            "start_timecode": written["start_timecode"],
            "coverage": cover,
        }
        if track is not None:
            row.update(
                object_id=track.obj_id,
                first_frame=track.first + spec["first"],
                last_frame=track.last + spec["first"],
                mean_score=round(track.mean_score, 3),
            )
        mattes.append(row)
    total = time.monotonic() - started
    return {
        "mattes": mattes,
        "debug_sheet": sheet,
        "model": sam3.MODEL_ID,
        "revision": sam3.REVISION,
        "licence": sam3.LICENCE,
        "licence_note": sam3.LICENCE_NOTE,
        "postprocess": run.postprocess,
        "device": seg.device,
        "dtype": run.dtype,
        "objects_found": {name: len(rows) for name, rows in run.found.items()},
        "detections": detections,
        "frames": spec["count"],
        "decoded_size": list(seg.size),
        "matte_size": [width, height],
        "waited_for_another_model": round(run.wait_seconds, 2),
        "seconds": {
            "sam": round(sam_seconds, 2),
            "total": round(total - run.wait_seconds, 2),
            "sam_per_frame": round(sam_seconds / spec["count"], 3),
        },
        "place_with": place_with,
        "warnings": warnings,
    }


def _segment_job(spec: dict) -> dict:
    """Runs on the job thread: detection of text objects, SAM, the debug sheet, one matte each."""
    if sam.is_sam3(spec["model"]):
        return _segment_job_sam3(spec)
    started = time.monotonic()
    prompts, detections, warnings, detector = _resolve_text(spec)
    out_dir = spec["out_dir"]
    stem = spec["stem"]
    place_with = {
        "tool": "cutmaster_place_matte",
        "source": spec["source_id"],
        "first_frame": spec["first"],
    }
    if not prompts:
        warnings.append("nothing was segmented: no text object matched, so no SAM pass ran")
        return {
            "mattes": [],
            "debug_sheet": None,
            "detections": detections,
            "detector": detector,
            "frames": spec["count"],
            "seconds": {"total": round(time.monotonic() - started, 2)},
            "place_with": place_with,
            "warnings": warnings,
        }
    sam_started = time.monotonic()
    seg = sam.segment_video(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        prompts,
        model=spec["model"],
        device=spec["device"],
        max_dimension=spec["max_dimension"],
    )
    sam_seconds = time.monotonic() - sam_started
    width, height = seg.source_size
    sheet = sam.debug_sheet(seg, os.path.join(out_dir, f"{stem}-debug.png"))
    mattes = []
    warnings += seg.notes
    for obj in prompts:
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
    result = {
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
            "sam_per_frame_per_object": round(sam_seconds / (spec["count"] * len(prompts)), 3),
        },
        "place_with": place_with,
        "warnings": warnings,
    }
    if detector:
        result["detector"] = detector
        result["detections"] = detections
        result["seconds"]["detect"] = detector["seconds"]
    return result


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
    detector: str = detect.DEFAULT_DETECTOR,
    min_score: float = 0.0,
    matches: str = "best",
    backend: str = "local",
) -> dict:
    """The plain function behind ``cutmaster_segment_object``; starts the job, returns its id."""
    model_backend.require_backend(backend)  # only local runs; refuses before Resolve is read
    if output not in matte.FORMATS:
        raise InvalidAddress(f"output must be one of {matte.FORMATS}, got {output!r}")
    if not isinstance(objects, list) or not objects:
        raise InvalidAddress(
            "objects must be a non-empty list of {name, text | box, points, frame}"
        )
    use_sam3 = sam.is_sam3(model)
    sam3_warnings: list[str] = []
    if use_sam3:  # SAM 3 finds the objects itself: the detector and its score are not used
        if matches not in detect.MATCH_MODES:
            raise InvalidAddress(f"matches must be one of {detect.MATCH_MODES}, got {matches!r}")
        detector_info = None
        if detector != detect.DEFAULT_DETECTOR or min_score:
            sam3_warnings.append(
                "detector and min_score are not used with sam3: SAM 3 finds the objects itself"
            )
    else:
        detector_info = detect.check_options(detector, min_score, matches)
    for label, value in (("first_frame", first_frame), ("last_frame", last_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    model_name = sam.model_id(model)  # refuse an unknown size (and sam3.1) before Resolve is read
    if use_sam3:
        sam3_warnings += sam3.preflight()  # extra installed, machine tier, weights downloaded
    else:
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
    names = [o.name for o in prompts]
    if len({n.lower() for n in names}) != len(names):  # "Cup" and "cup" are one file on a Mac
        raise InvalidAddress(f"object names must be unique, ignoring case, got {names}")
    if matches == "all":  # the split would make name-1, name-2: refuse a clash before the detector
        for t in (o.name for o in prompts if isinstance(o, TextObject)):
            clash = [n for n in names if re.fullmatch(re.escape(t) + r"-\d+", n, re.IGNORECASE)]
            if clash:
                raise InvalidAddress(
                    f"with matches='all' the text object {t!r} makes {t}-1, {t}-2 and so on, which "
                    f"clashes with {clash}; rename one"
                )
    has_text = any(isinstance(o, TextObject) for o in prompts)
    if use_sam3:
        phrases = [o.text.lower() for o in prompts if isinstance(o, TextObject)]
        if len(set(phrases)) != len(phrases):
            raise InvalidAddress(
                "two objects use the same text; SAM 3 would give both the same instances. Use one "
                "object, with matches='all' for a matte per instance"
            )
        sam3.check_frame_cap(count)  # the whole range is held in memory: refuse a long one up front
        for o in prompts:
            if isinstance(o, TextObject) and o.points:
                sam3_warnings.append(
                    f"{o.name}: the points on a text object are not used with sam3 (SAM 3 finds "
                    "the object from the words alone); give a box or points without text to refine"
                )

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
        "detector": detector,
        "min_score": float(min_score),
        "matches": matches,
        "warnings": sam3_warnings,
    }
    job_id = jobs.start_job("segment_object", _segment_job, spec)
    started = {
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
    if use_sam3:
        text_count = max(1, sum(isinstance(o, TextObject) for o in prompts))
        typical = (
            text_count * sam3.TYPICAL_INSTANCES
        )  # the real count is known only once SAM 3 looks
        crowd = text_count * sam3.CROWD_INSTANCES
        device_used = sam3.expected_device(device)
        estimate = sam3.estimate_seconds(count, typical, device_used)
        peak = sam3.estimate_gpu_gb(typical, count)
        budget = sam3.gpu_budget_gb()
        started.update(
            revision=sam3.REVISION,
            licence=sam3.LICENCE,
            licence_note=sam3.LICENCE_NOTE,
            warnings=sam3_warnings,
            estimate_s=estimate,
            estimate_range_s=[
                sam3.estimate_seconds(count, text_count, device_used),
                sam3.estimate_seconds(count, crowd, device_used),
            ],
            assumed_instances=typical,
            memory_gb={
                "peak_one_instance": sam3.estimate_gpu_gb(text_count, count),
                "peak_typical": peak,
                "peak_crowd": sam3.estimate_gpu_gb(crowd, count),
                "budget": budget,
                "most_instances_for_this_range": sam3.max_instances(count),
                "note": "bf16 at 1008 px; grows with the instances SAM 3 finds and with the frames",
            },
        )
        if peak > budget:
            started["warnings"] = [
                *sam3_warnings,
                f"if the range holds {typical} instances it needs about {peak:g} GB and this machine "
                f"plans on {budget:g} GB: the run stops with an error if more than "
                f"{sam3.max_instances(count)} appear. Narrow the range to be safe.",
            ]
        started["note"] = (
            "SAM 3 runs in the background and never touches Resolve. It finds every instance of "
            "each phrase itself (the detector is not used), tracks each with a stable id, and runs "
            "on the Apple GPU in bfloat16. The weights must already be downloaded "
            "(`cutmaster-ai models fetch sam3`): nothing is downloaded inside this call. "
            + (
                f"Estimated {estimate / 60:.1f} minutes on this machine for {typical} instances "
                f"(each tracked instance adds about 0.3 s a frame; "
                f"{started['estimate_range_s'][0] / 60:.1f} to {started['estimate_range_s'][1] / 60:.1f} "
                "minutes for one to a crowd)"
                + (
                    "; a long range of a crowd takes many minutes, shorten the range. "
                    if estimate > 600
                    else ". "
                )
                if estimate is not None
                else "Speed on this device was not measured. "
            )
            + "The job result lists one matte per tracked instance, a debug sheet with each id "
            "labelled (look at it first) and the place_with arguments."
        )
    if has_text and not use_sam3:
        started["detector"] = {
            "name": detector_info["name"],
            "model": detector_info["model"],
            "revision": detector_info["revision"],
            "licence": detector_info["licence"],
            "licence_note": detect.licence_note(detector_info),
            "min_score": float(min_score) or detector_info["min_score"],
            "matches": matches,
        }
        started["note"] += (
            " Objects given as text are found on their prompt frame first: the result's "
            "detections list every box with its score, and the overlay PNG shows what was picked."
        )
    return started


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
    detector: str = "owlv2",
    min_score: float = 0.0,
    matches: str = "best",
    backend: str = "local",
) -> str:
    """Cut an object out of a clip with SAM 2.1 and write a matte clip per object (background job).

    Prompt each object on one frame, by words (``text``), a box or points; SAM follows it forward
    and backward over the range and the result is one soft matte per object, same frame count, fps
    and start timecode as the source range. Returns a ``job_id`` at once: poll
    ``cutmaster_job_status`` for the matte paths, a debug sheet and the arguments for
    ``cutmaster_place_matte``. Look at the debug sheet before using a matte: a box often takes the
    whole object (a phone, case and all), and a point that misses the object returns nothing.

    **Masks from words.** Give ``{"name": "hand", "text": "a hand"}`` instead of a box. An
    open-vocabulary detector (OWLv2, Apache-2.0, by default) boxes the object on the prompt frame
    and the box prompts SAM, which finds the whole object, fingers included, where one point
    does not. Use a plain noun phrase ("a phone", "a hand", "a coffee cup"). The result's
    ``detections`` lists every box with its label, score and the prompt-frame overlay PNG that
    shows what was picked; nothing is guessed: a score under the detector's low line, no match
    (that object is skipped and the warning says how close the best box came) and several matches
    (``matches="best"`` uses the top box and lists the rest; ``"all"`` makes one matte per box,
    named ``name-1``, ``name-2``) are all reported in ``warnings``. ``text`` may be combined with
    ``points`` to refine the box (a negative point on what must not be taken). The detector
    runs on the prompt frame only; SAM does the tracking. For a thumb or hand in front of a
    surface use two objects, the surface and the occluder, each its own prompt.

    Magic Mask (``cutmaster_create_magic_mask``) and ``cutmaster_chroma_key`` need no install; use
    this when they do not hold the edge, and ``cutmaster_cutout_subject`` when you want the whole
    foreground subject with no prompt at all. Needs ``pip install 'cutmaster-ai[sam]'`` (torch,
    transformers >= 4.56) and ffmpeg. The first run downloads the weights (SAM, and the detector
    when ``text`` is used) from huggingface.co once (the Hugging Face cache, or
    ``CUTMASTER_MODEL_CACHE``). Runs on Apple ``mps`` and falls back to ``cpu``. About 0.5 s a
    frame per object on Apple ``mps`` (measured 0.45 to 0.65; 90 frames take about a minute per
    object), plus a few seconds for the detector.

    **SAM 3 (``model="sam3"``, a choice, never automatic).** Every instance of a phrase ("person",
    "the red car") is found, segmented and tracked with a stable id in one pass, so
    ``matches="all"`` gives one matte per instance (``people-1``, ``people-2``) and the detector is
    not used. It is under Meta's SAM License (commercial use allowed, conditions apply; the result
    carries ``licence`` and ``licence_note``), the weights are gated, and it needs
    ``pip install 'cutmaster-ai[sam3]'``, a standard or heavy machine (16 GB or more; refused on a
    light one) and the weights downloaded first: accept Meta's terms at
    https://huggingface.co/facebook/sam3, run ``hf auth login``, then
    ``cutmaster-ai models fetch sam3`` (3.4 GB, once; nothing downloads inside a tool call). Slow:
    about 2.5 s a frame for one person and 6.6 s for nine on an M4 Pro (bfloat16), so a long range
    of a crowd takes many minutes and the start response gives an estimate; a range over 120
    frames (standard machine) or 300 (heavy) is refused. SAM 2.1 plus OWLv2 stays the default.

    Args:
        source: Unique id of a timeline item (frames are offsets from its first visible frame; it
            must not be retimed and must run at the timeline's rate) or of a media pool clip
            (offsets from the clip's first frame).
        objects: One entry per matte: ``{"name": "phone", "text": "a phone", "frame": N}`` or
            ``{"name": "phone", "box": [x0, y0, x1, y1], "points": [[x, y], [x, y, 0]], "frame": N}``.
            Give ``text`` or ``box``, not both. Points are ``[x, y]`` (on the object) or
            ``[x, y, label]`` with label 1 (on it) or 0 (on what it must not take). Pixels of the
            source file. ``frame`` is the frame the prompt was read from (default ``prompt_frame``).
            Names use letters, digits, space, dot, dash and underscore and become file names.
        first_frame: First frame of the range.
        last_frame: Last frame of the range, inclusive; -1 = to the end of the item or clip.
        prompt_frame: Default prompt frame; -1 = ``first_frame``.
        model: ``tiny``, ``small`` (the validated default), ``base_plus``, ``large``, ``sam3``
            (SAM 3, see above) or a Hugging Face SAM 2.1 model id.
        output: ``prores4444`` (alpha) or ``gray`` (a grayscale matte clip).
        output_dir: Folder for the mattes; empty = ``~/Documents/resolve-exports/mattes``.
        max_dimension: Longest side SAM sees (0 = the file's own size). Mattes are written at the
            file's size either way.
        device: ``auto`` (mps, then cpu), ``mps``, ``cpu`` or ``cuda``.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
        detector: For ``text`` objects: ``owlv2`` (default, Apache-2.0), ``grounding-dino-tiny``
            or ``grounding-dino-base`` (Apache-2.0; they hallucinate objects that are absent more
            readily), or a Hugging Face id of an OWLv2, OWL-ViT or Grounding DINO model (its
            licence is yours to check; the result names the licence of the one that ran).
        min_score: The score a box needs to count as a match; 0 = the detector's own cut (0.10
            for OWLv2, 0.40 for Grounding DINO). Scores differ between detectors.
        matches: ``best`` (default: the top box per ``text`` object) or ``all`` (every distinct
            box becomes its own matte).
        backend: ``local`` (default). Remote backends are not available yet and are refused.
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
                detector=detector,
                min_score=min_score,
                matches=matches,
                backend=backend,
            )
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# cutmaster_cutout_subject
# ---------------------------------------------------------------------------


def _cutout_job(spec: dict) -> dict:
    """Runs on the job thread: BiRefNet streamed over the range into the matte clip, then the numbers."""
    started = time.monotonic()
    run = birefnet.CutoutRun(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        model=spec["model"],
        max_dimension=spec["max_dimension"],
        max_frames=spec["max_frames"],
        device=spec["device"],
        profile=spec["profile"],
    )
    width, height = run.source_size
    out_dir = spec["out_dir"]
    written = matte.write_matte(
        run.iter_matte_frames(width, height),
        os.path.join(out_dir, f"{spec['stem']}-cutout.mov"),
        fps=spec["fps"],
        fmt=spec["fmt"],
        start_timecode=spec["start_tc"],
        expected_frames=spec["count"],
    )
    stats = run.stats
    cover = stats.coverage()
    warnings = stats.quality_warnings()
    if cover["empty_frames"]:
        warnings.append(
            f"no subject found on {cover['empty_frames']} frame(s); BiRefNet cuts out the salient "
            "foreground, so a frame with no clear subject gives an empty matte. For one named "
            "object use cutmaster_segment_object with text, a box or points"
        )
    if cover["full_frames"]:
        warnings.append(
            f"the matte covers over {int(birefnet._TOO_BIG * 100)}% of the frame on "
            f"{cover['full_frames']} frame(s): the whole picture counted as the subject"
        )
    warnings.extend(run.notes)  # a fallback to the CPU, a missing route: say so
    sheet = stats.preview(os.path.join(out_dir, f"{spec['stem']}-cutout-preview.png"))
    total = time.monotonic() - started - run.wait_seconds
    info = run.info
    return {
        "matte": {
            "path": written["path"],
            "format": written["format"],
            "frames": written["frames"],
            "start_timecode": written["start_timecode"],
            "coverage": cover,
            "mean_frame_change": stats.frame_change(),
            **stats.edge_stats(),
        },
        "preview": sheet,
        "model": info["repo"],
        "model_id": info["id"],
        "revision": info["revision"],
        "licence": info["licence"],
        "licence_note": birefnet.licence_note(spec["model"]),
        "runtime": run.runtime,
        "device": run.device,
        "dtype": run.dtype,
        "frames": spec["count"],
        "decoded_size": list(run.size),
        "model_size": list(run.mask_size),
        "matte_size": [width, height],
        "waited_for_another_model": round(run.wait_seconds, 2),  # not in ``total``
        "seconds": {
            "model": round(run.model_seconds, 2),
            "total": round(total, 2),  # without the wait
            "waited_for_another_cutout": round(run.wait_seconds, 2),  # the old name, one release
            "model_per_frame": round(run.model_seconds / spec["count"], 3),
        },
        "place_with": {
            "tool": "cutmaster_place_matte",
            "matte_clip": written["path"],
            "source": spec["source_id"],
            "first_frame": spec["first"],
        },
        "warnings": warnings,
    }


def cutout_subject(
    *,
    source: str,
    first_frame: int = 0,
    last_frame: int = -1,
    model: str = birefnet.DEFAULT_MODEL,
    output: str = "prores4444",
    output_dir: str = "",
    max_dimension: int = birefnet.DEFAULT_MAX_DIMENSION,
    timeline: str = "",
    max_frames: int = birefnet.DEFAULT_MAX_FRAMES,
    device: str = "auto",
) -> dict:
    """The plain function behind ``cutmaster_cutout_subject``; starts the job, returns its id."""
    if output not in matte.FORMATS:
        raise InvalidAddress(f"output must be one of {matte.FORMATS}, got {output!r}")
    for label, value in (("first_frame", first_frame), ("last_frame", last_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    birefnet.model_info(model)  # refuse an unknown model before Resolve is read
    status = birefnet.cutout_status()
    if not status["available"]:
        missing = status["routes_missing"]
        raise birefnet.CutoutUnavailable(
            f"neither route can run: the PyTorch route is missing {', '.join(missing['torch'])}; "
            f"the ONNX route is missing {', '.join(missing['onnx'])}"
        )
    profile = birefnet._profile()  # this machine, read once for the whole call
    route = birefnet.pick_route(
        model, device, profile
    )  # refuse an unknown device, or one this machine lacks
    birefnet.refuse_if_unfit(route, profile)  # where the doctor says "none", say why
    birefnet.require_weights(route)  # a run never downloads: `cutmaster-ai models fetch <id>`
    info = birefnet.model_info(route.key)

    src, first, last, count, start_tc = _source_range(source, timeline, first_frame, last_frame)
    birefnet.check_frame_cap(
        model, count, max_frames, device, profile
    )  # refuse a long range up front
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
        "profile": profile,
        "max_frames": max_frames,
        "max_dimension": max_dimension,
        "out_dir": out_dir,
        "stem": f"{stem_src}_{first}-{last}",
        "fps": src["fps"],
        "fmt": output,
        "start_tc": start_tc,
        "source_id": src["id"],
    }
    job_id = jobs.start_job("cutout_subject", _cutout_job, spec)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source": {"kind": src["kind"], "id": src["id"], "name": src["name"], "path": src["path"]},
        "range": {"first_frame": first, "last_frame": last, "frames": count, "fps": src["fps"]},
        "model": info["repo"],
        "model_id": info["id"],
        "revision": info["revision"],
        "licence": info["licence"],
        "licence_note": birefnet.licence_note(model),
        "runtime": route.runtime,
        "device": route.device,
        "dtype": route.dtype,
        "notes": list(route.notes),
        "output": output,
        "output_dir": out_dir,
        "start_timecode": start_tc,
        "estimate": birefnet.estimate(model, count, device, profile),
        "memory": birefnet.memory(model, device, profile),
        "note": (
            f"BiRefNet runs in the background ({route.runtime} on the {route.device}) and never "
            "touches Resolve; one cutout runs at a time. The job result gives the matte clip, a "
            "preview sheet (look at it first) and the place_with arguments."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_cutout_subject(
    source: str,
    first_frame: int = 0,
    last_frame: int = -1,
    model: str = "auto",
    output: str = "prores4444",
    output_dir: str = "",
    max_dimension: int = 1280,
    timeline: str = "",
    max_frames: int = -1,
    device: str = "auto",
) -> str:
    """Cut the foreground subject out of a frame range with BiRefNet and write a matte clip (background job).

    One call, no prompt: BiRefNet (MIT) segments the salient foreground subject of every frame
    (a person, a product, an animal) with a soft edge that keeps hair and fur, and the mattes are
    written as a clip with the source range's frame count, fps and start timecode, in the same
    form as the SAM mattes, so ``cutmaster_place_matte`` places it above its source unchanged.
    Use it when you want everything in front, not one named thing: for a single object among
    several (the phone, not the hand holding it) use ``cutmaster_segment_object`` with ``text``,
    a box or points. Magic Mask (``cutmaster_create_magic_mask``) and ``cutmaster_chroma_key``
    need no install and are the first things to try. Returns a ``job_id`` at once: poll
    ``cutmaster_job_status`` for the clip path, a preview sheet (each cutout over flat magenta,
    its matte beneath; look at it first, hair and fingers show there) and the arguments for
    ``cutmaster_place_matte``. The result reports the matte's coverage, ``mean_frame_change`` (the
    flicker figure, whole frame), ``edge_change`` (the change on the edge pixels, motion included), ``min_overlap`` (how little two
    neighbouring mattes overlap at worst: under 0.5 is a pop) and
    ``soft_share`` (how much of the edge is partial coverage: near zero is a hard cut-out), and
    the model, licence, ``runtime``, ``device`` and ``dtype`` that ran. It runs about 0.2 s a frame
    on Apple silicon GPUs (a 10-second shot in under a minute), a few seconds a frame on a machine
    with no GPU torch can use. The route is chosen from the machine: PyTorch on the Apple (``mps``)
    or NVIDIA (``cuda``) GPU in half precision, ONNX Runtime on the CPU otherwise (Intel Macs, CPU-only
    machines). BiRefNet's own code is vendored and its safetensors weights are loaded at a pinned
    revision, so no code is fetched or run from the Hugging Face repository (no ``trust_remote_code``).
    Needs ``pip install 'cutmaster-ai[cutout]'`` (torch, torchvision, safetensors, onnxruntime,
    huggingface-hub, pillow) and ffmpeg. A run never downloads: fetch the weights once with
    ``cutmaster-ai models fetch birefnet-lite`` (about 0.2 GB; ``birefnet`` is 0.45 GB, the ONNX ids
    ``birefnet-lite-onnx`` and ``birefnet-onnx`` are for the CPU route), into the Hugging Face cache or
    ``CUTMASTER_MODEL_CACHE``; a missing model is refused with that command. A range over the cap (``max_frames=-1``: 2400 frames on a GPU route,
    240 on the CPU) is refused with an estimate of its time (the model's time plus decoding and
    encoding). Frames stream through in chunks and into the encoder as they are cut out, so a long
    range costs time, not memory or disk; the model itself peaks at about 4.2 GB (``lite``) or 6.5 GB
    (``birefnet``) on Apple silicon (10.4 and 13.1 GB on the CPU route), the start response gives the
    peak in ``memory`` and warns when this machine is short of it. One heavy model runs at a time
    (a second cutout, or a SAM 3 job, waits: ``cutmaster_job_status`` shows ``waiting for another
    model``, then loading, cutting out with a frame count, and encoding; the result reports the wait
    separately). The result warns when the matte looks wrong: large semi-transparent areas (the full
    model can do this with two people in shot) or an edge that jumps between frames, and when the GPU
    could not be used, or failed partway, and the CPU ran instead. A GPU that fails partway on a
    long range is not followed onto the CPU past its cap: the job stops, says at which file frame,
    and keeps nothing; narrow the range from there or pass ``max_frames=0``.

    Args:
        source: Unique id of a timeline item (frames are offsets from its first visible frame; it
            must not be retimed and must run at the timeline's rate) or of a media pool clip
            (offsets from the clip's first frame).
        first_frame: First frame of the range.
        last_frame: Last frame of the range, inclusive; -1 = to the end of the item or clip.
        model: ``auto`` (BiRefNet_lite, MIT, the default on every machine), ``birefnet`` (the full
            model, MIT, bigger and slower), ``lite-onnx`` or ``birefnet-onnx`` (force the ONNX
            Runtime CPU route), or a Hugging Face id of a BiRefNet ONNX export with
            ``onnx/model.onnx`` (the result says when its licence is not one this package knows).
        output: ``prores4444`` (alpha, the default) or ``gray`` (a grayscale matte clip).
        output_dir: Folder for the clip; empty = ``~/Documents/resolve-exports/mattes``.
        max_dimension: Longest side decoded for the model (0 = the file's own size). The model
            sees 1024 x 1024 either way; the clip is written at the file's size.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
        max_frames: The longest range accepted: -1 (default) is the route's own cap (2400 frames
            on a GPU route, 240 on the CPU), 0 = no cap, a number is that cap. A longer range is
            refused with an estimate of its time, so raising this is a decision.
        device: ``auto`` (the machine's GPU when torch can use it, else the CPU), ``mps``, ``cuda``
            or ``cpu`` (forces the CPU, which uses the ONNX route when onnxruntime is installed).
    """
    return json.dumps(
        _ser(
            cutout_subject(
                source=source,
                first_frame=first_frame,
                last_frame=last_frame,
                model=model,
                output=output,
                output_dir=output_dir,
                max_dimension=max_dimension,
                timeline=timeline,
                max_frames=max_frames,
                device=device,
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
