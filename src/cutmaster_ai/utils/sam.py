"""SAM 2.1 video segmentation from point and box prompts (L7-O-006).

The one place that touches torch. ``segment_video`` decodes a frame range of a media file with
ffmpeg, prompts each object on its own frame, propagates the prompt forward and backward over the
range, and returns one soft mask per frame per object. ``utils.matte.write_matte`` turns those into
a clip.

Method (ported from the "SAM Phone Comp" workflow, ad-production ``sam_obj.py``, Apache-2.0 model
and transformers code; see docs/THIRD_PARTY.md):

* Hugging Face ``transformers`` ``Sam2VideoModel`` and ``Sam2VideoProcessor`` (>= 4.56), not the
  ``sam2`` package. Weights ``facebook/sam2.1-hiera-<size>`` come from the Hugging Face cache on
  first use and are never part of this package.
* float32 on Apple ``mps`` when available, else ``cpu``. A run that fails on ``mps`` is repeated
  on ``cpu`` and the result says so.
* One inference session per object and direction: the prompt frame forward (``reverse=False``),
  then backward (``reverse=True``). Logits go through a sigmoid without binarising, so masks are
  soft (0..1).
* A surface is a box plus a positive point; an occluder is a positive point plus a negative point
  (on what it covers). A box often takes the whole object, so the debug sheet is how you check.

Install the optional extra: ``pip install 'cutmaster-ai[sam]'``. Nothing in this module imports
torch until a predictor is built, so the rest of the package and the offline tests never need it.
"""

from __future__ import annotations

import colorsys
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

from ..errors import InvalidAddress, ResolveError
from . import proc
from .lazy_numpy import np

__all__ = [
    "DEFAULT_MODEL",
    "REVISIONS",
    "SIZES",
    "ObjectPrompt",
    "SamUnavailable",
    "Segmentation",
    "debug_sheet",
    "model_id",
    "overlay_colour",
    "pick_device",
    "probe_video",
    "sam_status",
    "segment_video",
    "upscale_mask",
    "write_png",
]

#: Size name -> Hugging Face model id. ``small`` is what the validated workflow used.
SIZES = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base_plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}
DEFAULT_MODEL = "small"

#: Pinned commit of each SAM 2.1 repository (Hub API, 2026-12-17; the same snapshot the ``small``
#: weights were first cached at, so nobody downloads again). Passed as ``revision=`` to both
#: ``from_pretrained`` calls. ``tests/test_model_register.py`` compares these to the register.
REVISIONS = {
    "facebook/sam2.1-hiera-tiny": "de431c4043854a71d8101e17995dfe596bf101a5",
    "facebook/sam2.1-hiera-small": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "facebook/sam2.1-hiera-base-plus": "b7320756a13354e7530a63935656d35b2f91a290",
    "facebook/sam2.1-hiera-large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
}

#: Longest side the frames are decoded at before SAM sees them. SAM resizes to 1024 square
#: itself, so a higher number costs decode time and memory, not detail.
DEFAULT_MAX_DIMENSION = 1280

#: The choice that selects SAM 3 (``utils.sam3``) and its repository, kept here so ``model_id`` and
#: ``is_sam3`` need no import of the torch module.
SAM3_ID = "sam3"
SAM3_REPO = "facebook/sam3"

_OVERLAY_COLOURS = ((0, 200, 90), (230, 40, 40), (60, 120, 255), (255, 190, 0), (200, 60, 220))


def overlay_colour(k: int) -> tuple[int, int, int]:
    """The debug-sheet tint of the k-th object: the five fixed ones, then golden-ratio hues in three
    saturation and brightness steps, so the first 25 are at least 70 apart in RGB (SAM 3 can track
    that many instances; five repeating tints made them impossible to tell apart)."""
    if k < len(_OVERLAY_COLOURS):
        return _OVERLAY_COLOURS[k]
    j = k - len(_OVERLAY_COLOURS)
    hue = (0.07 + j * 0.61803398875) % 1.0
    sat, val = ((1.0, 1.0), (0.55, 1.0), (1.0, 0.62))[j % 3]
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (round(r * 255), round(g * 255), round(b * 255))


class SamUnavailable(ResolveError):
    """torch, transformers or the weights are missing, so SAM cannot run."""

    code = "SAM_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[sam]' (torch, torchvision, "
        "transformers >= 4.56). The weights download once on first use."
    )


@dataclass
class ObjectPrompt:
    """One object to segment: where to prompt it and with what.

    ``frame`` is an index into the decoded range (0 = the range's first frame). ``points`` are
    ``(x, y, label)`` with label 1 (on the object) or 0 (on what it must not take), in the pixels
    of the *decoded* frames. ``box`` is ``(x0, y0, x1, y1)`` in the same pixels, or ``None``.
    """

    name: str
    frame: int
    points: list[tuple[float, float, int]] = field(default_factory=list)
    box: tuple[float, float, float, float] | None = None


@dataclass
class Segmentation:
    """What ``segment_video`` found. ``masks[name][i]`` is a float32 0..1 array for frame i."""

    masks: dict[str, list]
    frames: list  # decoded RGB frames (uint8), kept so a debug sheet can be drawn
    size: tuple[int, int]  # decoded (width, height)
    source_size: tuple[int, int]  # the file's (width, height)
    device: str
    model: str
    seconds: dict[str, float]
    notes: list[str]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def model_id(model: str = DEFAULT_MODEL) -> str:
    """A size name (``tiny``, ``small``, ``base_plus``, ``large``) or a full Hugging Face id."""
    key = (model or DEFAULT_MODEL).strip()
    if key == SAM3_ID:
        return SAM3_REPO
    if key.lower().startswith("sam3."):
        raise InvalidAddress(
            f"{key!r}: SAM 3.1 has no transformers loader (it ships Meta's own checkpoint only and "
            "needs CUDA and Meta's sam3 package), so it is not offered; use model='sam3'"
        )
    if key in SIZES:
        return SIZES[key]
    if "/" in key and not key.startswith(("-", "/", ".")):
        return key
    raise InvalidAddress(
        f"model must be one of {sorted(SIZES)} or a Hugging Face id, got {model!r}"
    )


def is_sam3(model: str) -> bool:
    """True for ``model="sam3"`` (or its Hugging Face id): run on ``utils.sam3``, not here."""
    return (model or "").strip() in (SAM3_ID, SAM3_REPO)


def _cache_dir() -> str | None:
    """``CUTMASTER_MODEL_CACHE`` when set, else Hugging Face's own cache (shared with other tools)."""
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    return os.path.expanduser(value) if value else None


def sam_status() -> dict:
    """What is installed, without importing torch: ``{available, missing, device_hint}``."""
    import importlib.util

    missing = [
        name
        for name in ("torch", "torchvision", "transformers", "PIL")
        if importlib.util.find_spec(name) is None
    ]
    return {"available": not missing, "missing": missing}


def pick_device(request: str = "auto") -> str:
    """``mps`` when torch has it, else ``cpu``; ``request`` may force either."""
    request = (request or "auto").lower()
    if request not in ("auto", "mps", "cpu", "cuda"):
        raise InvalidAddress(f"device must be auto, mps, cpu or cuda, got {request!r}")
    env = os.environ.get("CUTMASTER_SAM_DEVICE", "").lower()
    if request == "auto" and env in ("mps", "cpu", "cuda"):
        request = env
    if request != "auto":
        return request
    try:
        import torch
    except ImportError as exc:
        raise SamUnavailable(f"torch is not installed ({exc})") from exc
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------


def probe_video(path: str) -> dict:
    """``{width, height, fps, frames}`` of a file's first video stream (rotation refused)."""
    exe = proc.which_tool("ffprobe")
    if not exe:
        raise ResolveError("ffprobe was not found; install ffmpeg (brew install ffmpeg)")
    res = proc.safe_run(
        [
            exe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:"
            "stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
            path,
        ],
        timeout=60,
    )
    streams = json.loads(res.stdout or "{}").get("streams") or [] if res.ok else []
    if not streams:
        raise InvalidAddress(f"ffprobe found no video stream in {path}")
    s = streams[0]
    rotation = (s.get("tags") or {}).get("rotate") or next(
        (d.get("rotation") for d in s.get("side_data_list") or [] if "rotation" in d), 0
    )
    if int(float(rotation or 0)) % 180 != 0:
        raise InvalidAddress(
            f"{path} is stored rotated ({rotation} degrees); rotate it to upright first, because "
            "the decoded frames and Resolve's picture would not match"
        )
    num, den = (int(x) for x in str(s["r_frame_rate"]).split("/"))
    avg_num, avg_den = (int(x) for x in str(s.get("avg_frame_rate") or "0/1").split("/"))
    if avg_den and num * avg_den and abs(num / den - avg_num / avg_den) > 0.01 * (num / den):
        raise InvalidAddress(f"{path} is variable frame rate; frame numbers would not map to time")
    nb = s.get("nb_frames")
    frames = int(nb) if nb and str(nb).isdigit() else None
    if frames is None and s.get("duration"):
        frames = int(round(float(s["duration"]) * num / den))
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps": num / den,
        "frames": frames,
    }


def _decoded_size(width: int, height: int, max_dimension: int) -> tuple[int, int]:
    if not max_dimension or max(width, height) <= max_dimension:
        return width - width % 2, height - height % 2
    ratio = max_dimension / max(width, height)
    return max(2, int(round(width * ratio / 2)) * 2), max(2, int(round(height * ratio / 2)) * 2)


def decode_range(path: str, first: int, count: int, info: dict, max_dimension: int) -> list:
    """``count`` RGB frames of ``path`` from file frame ``first``, scaled to ``max_dimension``."""
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ResolveError("ffmpeg was not found; install it (brew install ffmpeg)")
    w, h = _decoded_size(info["width"], info["height"], max_dimension)
    # Half a frame early: the seek then lands on the wanted frame, never the one after it.
    start = max(0.0, (first - 0.5) / info["fps"]) if first > 0 else 0.0
    work = tempfile.mkdtemp(prefix="cm-sam-")
    raw = os.path.join(work, "frames.rgb")
    try:
        res = proc.safe_run(
            proc.ffmpeg_cmd(
                "-ss",
                f"{start:.6f}",
                "-i",
                path,
                "-an",
                "-frames:v",
                str(count),
                "-vf",
                f"scale={w}:{h}:flags=bicubic",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                raw,
                ffmpeg=ffmpeg,
            ),
            timeout=proc.timeout_for(count / info["fps"], factor=8.0, floor=120.0),
        )
        if not res.ok or not os.path.isfile(raw):
            raise ResolveError(
                f"ffmpeg could not decode {path}: {(res.stderr or res.error or '')[-300:]}"
            )
        data = np.fromfile(raw, dtype=np.uint8)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    per = w * h * 3
    got = data.size // per
    if got < count:
        raise InvalidAddress(
            f"{path} has only {got} frame(s) from file frame {first}; {count} were asked for"
        )
    return [data[i * per : (i + 1) * per].reshape(h, w, 3) for i in range(count)]


def upscale_mask(mask, width: int, height: int):
    """Bilinear resize of a float 0..1 mask to ``height`` x ``width`` (numpy only)."""
    m = np.asarray(mask, dtype=np.float32)
    h, w = m.shape
    if (h, w) == (height, width):
        return m
    ys = (np.arange(height, dtype=np.float32) + 0.5) * h / height - 0.5
    xs = (np.arange(width, dtype=np.float32) + 0.5) * w / width - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1, x1 = np.clip(y0 + 1, 0, h - 1), np.clip(x0 + 1, 0, w - 1)
    fy = np.clip(ys - y0, 0, 1)[:, None]
    fx = np.clip(xs - x0, 0, 1)[None, :]
    top = m[y0][:, x0] * (1 - fx) + m[y0][:, x1] * fx
    bottom = m[y1][:, x0] * (1 - fx) + m[y1][:, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


# ---------------------------------------------------------------------------
# Predictor (the only torch code)
# ---------------------------------------------------------------------------


class Predictor:
    """SAM 2.1 through ``transformers``. ``segment`` returns ``{frame index: float32 0..1 mask}``."""

    def __init__(self, model: str, device: str):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from transformers import Sam2VideoModel, Sam2VideoProcessor
        except ImportError as exc:
            raise SamUnavailable(f"{exc.name or exc} is not installed") from exc
        self.torch = torch
        self.device = device
        self.model_name = model_id(model)
        cache = _cache_dir()
        kwargs = {"cache_dir": cache} if cache else {}
        revision = REVISIONS.get(self.model_name)  # a pinned commit; a custom id has none
        if revision:
            kwargs["revision"] = revision
        try:
            self.processor = Sam2VideoProcessor.from_pretrained(self.model_name, **kwargs)
            self.model = Sam2VideoModel.from_pretrained(self.model_name, **kwargs).to(
                device, dtype=torch.float32
            )
        except OSError as exc:
            raise SamUnavailable(
                f"could not load {self.model_name} (first use downloads it from huggingface.co): {exc}"
            ) from exc

    def segment(self, frames, ref, points, labels, box) -> dict:
        from PIL import Image

        torch, proc_, model = self.torch, self.processor, self.model
        pil = [Image.fromarray(f) for f in frames]
        out: dict = {}
        for reverse in (False, True):
            sess = proc_.init_video_session(
                video=pil, inference_device=self.device, dtype=torch.float32
            )
            kw = {"inference_session": sess, "frame_idx": ref, "obj_ids": 1}
            if points:  # a box-only prompt (a detector's box, L7-O-014) carries no points
                kw["input_points"] = [[points]]
                kw["input_labels"] = [[labels]]
            if box is not None:
                kw["input_boxes"] = [[list(box)]]
            proc_.add_inputs_to_inference_session(**kw)
            model(inference_session=sess, frame_idx=ref)
            for o in model.propagate_in_video_iterator(sess, start_frame_idx=ref, reverse=reverse):
                m = proc_.post_process_masks(
                    [o.pred_masks],
                    original_sizes=[[sess.video_height, sess.video_width]],
                    binarize=False,
                )[0]
                out[o.frame_idx] = torch.sigmoid(m[0, 0].float()).cpu().numpy().astype(np.float32)
        return out

    def close(self) -> None:
        torch = self.torch
        self.model = self.processor = None
        if self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def load_predictor(model: str, device: str) -> Predictor:
    """Build the real predictor. Tests replace this to run without torch."""
    return Predictor(model, device)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _check_objects(objects: Sequence[ObjectPrompt], count: int, size: tuple[int, int]) -> None:
    if not objects:
        raise InvalidAddress("give at least one object to segment")
    names = [o.name for o in objects]
    if len(set(names)) != len(names):
        raise InvalidAddress(f"object names must be unique, got {names}")
    w, h = size
    for o in objects:
        if not 0 <= o.frame < count:
            raise InvalidAddress(
                f"object {o.name!r}: prompt frame {o.frame} is outside 0..{count - 1}"
            )
        if not o.points and o.box is None:
            raise InvalidAddress(f"object {o.name!r}: give a box or at least one point")
        if o.points and not any(p[2] == 1 for p in o.points) and o.box is None:
            raise InvalidAddress(f"object {o.name!r}: give a positive point (label 1) or a box")
        for x, y, label in o.points:
            if label not in (0, 1):
                raise InvalidAddress(f"object {o.name!r}: a point's label is 1 or 0, got {label!r}")
            if not (0 <= x <= w and 0 <= y <= h):
                raise InvalidAddress(
                    f"object {o.name!r}: point ({x}, {y}) is outside the {w}x{h} frame"
                )
        if o.box is not None:
            x0, y0, x1, y1 = o.box
            if not (0 <= x0 < x1 <= w + 1e-6 and 0 <= y0 < y1 <= h + 1e-6):
                raise InvalidAddress(
                    f"object {o.name!r}: box {list(o.box)} must be x0<x1, y0<y1 inside {w}x{h}"
                )


def _run_all(predictor, frames, objects, progress) -> tuple[dict, dict]:
    masks: dict[str, list] = {}
    seconds: dict[str, float] = {}
    for obj in objects:
        t0 = time.monotonic()
        points = [[p[0], p[1]] for p in obj.points]
        labels = [p[2] for p in obj.points]
        found = predictor.segment(frames, obj.frame, points, labels, obj.box)
        missing = [i for i in range(len(frames)) if i not in found]
        if missing:
            raise ResolveError(
                f"SAM returned no mask for {len(missing)} frame(s) of {obj.name!r} (first: {missing[0]})"
            )
        masks[obj.name] = [found[i] for i in range(len(frames))]
        seconds[obj.name] = round(time.monotonic() - t0, 3)
        if progress:
            progress(obj.name, seconds[obj.name])
    return masks, seconds


def segment_video(
    path: str,
    first_frame: int,
    count: int,
    objects: Sequence[ObjectPrompt],
    *,
    model: str = DEFAULT_MODEL,
    device: str = "auto",
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    scale_prompts: bool = True,
    progress: Callable[[str, float], None] | None = None,
) -> Segmentation:
    """Decode ``count`` frames from file frame ``first_frame`` and segment every object.

    Prompt coordinates are in the file's own pixels when ``scale_prompts`` is True (the default)
    and are scaled to the decoded size here; frames are indexed from the range's first frame.
    """
    if count < 1 or first_frame < 0:
        raise InvalidAddress("first_frame must be >= 0 and the range at least one frame")
    info = probe_video(path)
    frames = decode_range(path, first_frame, count, info, max_dimension)
    h, w = frames[0].shape[:2]
    sx, sy = (w / info["width"], h / info["height"]) if scale_prompts else (1.0, 1.0)
    scaled = [
        ObjectPrompt(
            o.name,
            o.frame,
            [(x * sx, y * sy, label) for x, y, label in o.points],
            None if o.box is None else (o.box[0] * sx, o.box[1] * sy, o.box[2] * sx, o.box[3] * sy),
        )
        for o in objects
    ]
    _check_objects(scaled, count, (w, h))

    notes: list[str] = []
    chosen = pick_device(device)
    used = chosen
    predictor = load_predictor(model, chosen)
    try:
        try:
            masks, seconds = _run_all(predictor, frames, scaled, progress)
        except SamUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - an mps failure is retried on cpu
            if chosen != "mps":
                raise
            notes.append(f"mps failed ({type(exc).__name__}: {exc}); repeated on cpu")
            predictor.close()
            used = "cpu"
            predictor = load_predictor(model, "cpu")
            masks, seconds = _run_all(predictor, frames, scaled, progress)
    finally:
        predictor.close()
    return Segmentation(
        masks=masks,
        frames=frames,
        size=(w, h),
        source_size=(info["width"], info["height"]),
        device=used,
        model=model_id(model),
        seconds=seconds,
        notes=notes,
    )


def iter_matte_frames(seg: Segmentation, name: str, width: int, height: int) -> Iterator:
    """The object's masks upscaled one at a time to ``width`` x ``height`` (float 0..1).

    A mask sequence that can produce a frame straight at the final size (``at``: SAM 3's low-res
    logits, ``utils.sam3.LazyMasks``) does so, with no full-size array kept per frame."""
    masks = seg.masks[name]
    at = getattr(masks, "at", None)
    if at is not None:
        for i in range(len(masks)):
            yield at(i, width, height)
        return
    for mask in masks:
        yield upscale_mask(mask, width, height)


# ---------------------------------------------------------------------------
# Debug sheet
# ---------------------------------------------------------------------------


def write_png(rgb, out_path: str) -> None:
    """Write an ``(h, w, 3)`` uint8 array as a PNG through ffmpeg (no imaging library needed)."""
    sheet = np.ascontiguousarray(rgb, dtype=np.uint8)
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ResolveError("ffmpeg was not found; install it (brew install ffmpeg)")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    work = tempfile.mkdtemp(prefix="cm-sheet-")
    try:
        raw = os.path.join(work, "sheet.rgb")
        sheet.tofile(raw)
        res = proc.safe_run(
            proc.ffmpeg_cmd(
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{sheet.shape[1]}x{sheet.shape[0]}",
                "-i",
                raw,
                "-frames:v",
                "1",
                out_path,
                ffmpeg=ffmpeg,
            ),
            timeout=60,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if not res.ok:
        raise ResolveError(f"ffmpeg could not write the PNG: {(res.stderr or '')[-300:]}")


def _label_cell(cell, seg: Segmentation, i: int, scale: float, labels: dict, colours: dict):
    """``cell`` with each object's label drawn in its tint at the top-left of its mask (Pillow)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(cell)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow before 10.1 has one size
        font = ImageFont.load_default()
    for name, text in labels.items():
        mask = seg.masks[name][i] > 0.5
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        x = int(xs.min() * scale) + 3
        y = int(ys.min() * scale) + 3
        draw.text(
            (x, y),
            text,
            fill=tuple(colours[name]),
            font=font,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    return np.asarray(img, dtype=np.uint8)


def debug_sheet(
    seg: Segmentation,
    out_path: str,
    *,
    tiles: int = 8,
    cols: int = 4,
    tile_width: int = 427,
    labels: dict | None = None,
) -> dict:
    """A PNG of evenly spaced frames with every object's mask tinted over it.

    No text is drawn unless ``labels`` (``{object name: text}``) is given, which draws each text in
    the object's tint with Pillow; the result's ``legend`` lists each cell's frame index and
    ``colours`` the tint of each object. Look at it before trusting a matte: a
    box prompt often takes the whole object, and a point on the wrong thing returns nothing.
    """
    n = len(seg.frames)
    picks = sorted({int(i) for i in np.linspace(0, n - 1, min(tiles, n))})
    h, w = seg.frames[0].shape[:2]
    tw = min(tile_width, w)
    th = max(2, int(round(h * tw / w)))
    cells = []
    colours = {}
    for k, name in enumerate(seg.masks):
        colours[name] = overlay_colour(k)
    for i in picks:
        img = seg.frames[i].astype(np.float32)
        for name, colour in colours.items():
            m = seg.masks[name][i][..., None]
            img = img * (1 - 0.5 * m) + np.array(colour, np.float32) * 0.5 * m
        ys = np.minimum((np.arange(th) * h / th).astype(int), h - 1)
        xs = np.minimum((np.arange(tw) * w / tw).astype(int), w - 1)
        cell = img[ys][:, xs].clip(0, 255).astype(np.uint8)
        if labels:  # SAM 3 tracks many ids that share five tints: name each one on the picture
            cell = _label_cell(cell, seg, i, tw / w, labels, colours)
        cells.append(cell)
    rows = (len(cells) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for idx, cell in enumerate(cells):
        r, c = divmod(idx, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = cell
    write_png(sheet, out_path)
    return {
        "path": out_path,
        "cols": cols,
        "legend": [{"cell": k, "frame": i} for k, i in enumerate(picks)],
        "colours": {name: list(c) for name, c in colours.items()},
    }
