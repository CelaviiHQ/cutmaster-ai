"""Monocular depth estimation for a frame range (L7-O-008).

The second place that touches torch (after ``utils.sam``). ``estimate_video`` decodes a frame range
with the ffmpeg helpers ``utils.sam`` already has, runs one depth model over it frame by frame and
returns the raw relative depth. ``utils.matte.write_matte`` turns that into a clip.

Model decision (L7-O-008, recorded in docs/THIRD_PARTY.md):

* ``depth-anything/Depth-Anything-V2-Small-hf`` through ``transformers`` (``AutoModelForDepthEstimation``),
  Apache-2.0 for the Small checkpoint, the default. Base and Large of the same family are offered
  too; they are CC-BY-NC-4.0 (non commercial), and the result names the licence of the model that
  ran so the user can decide. Any other Hugging Face id is accepted as given. Weights come from the Hugging Face cache on first use and
  are never part of this package.
* The model outputs *relative* inverse depth per frame: larger = nearer, with no metric scale and a
  scale and shift of its own on every frame. One frame is therefore not comparable to the next until
  they share a range. ``clip_range`` takes the 1st and 99th percentile over every frame of the clip
  once inference is done, and every frame is normalised with that one range, so the clip does not
  pump in brightness from frame to frame. Near is white by default; ``invert`` flips it.
* float32 on Apple ``mps`` when available, else ``cpu`` (a failed mps run is repeated on cpu and
  the result says so), reusing ``utils.sam.pick_device``.

Install the optional extra: ``pip install 'cutmaster-ai[depth]'``. Nothing here imports torch until
a predictor is built, so the rest of the package and the offline tests never need it.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from dataclasses import dataclass

from ..errors import InvalidAddress, ResolveError
from . import sam
from .lazy_numpy import np

__all__ = [
    "DEFAULT_MAX_DIMENSION",
    "DEFAULT_MODEL",
    "LICENCES",
    "SIZES",
    "Depth",
    "DepthUnavailable",
    "clip_range",
    "depth_status",
    "estimate_video",
    "frame_change",
    "iter_depth_frames",
    "licence_note",
    "licence_of",
    "model_id",
    "normalise",
    "preview_sheet",
]

#: Model name -> Hugging Face id. Small is Apache-2.0; Base and Large are CC-BY-NC-4.0 (non commercial).
SIZES = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}
LICENCES = {
    "depth-anything/Depth-Anything-V2-Small-hf": "Apache-2.0",
    "depth-anything/Depth-Anything-V2-Base-hf": "CC-BY-NC-4.0",
    "depth-anything/Depth-Anything-V2-Large-hf": "CC-BY-NC-4.0",
}
DEFAULT_MODEL = "small"

#: Longest side the frames are decoded at. The model itself sees about 518 px on the short side,
#: so a larger number costs decode time and memory, not detail.
DEFAULT_MAX_DIMENSION = 1024

_BATCH = 4
#: One sample in this many (each way) goes into the range percentiles.
_STRIDE = 4
_LOW_PERCENTILE, _HIGH_PERCENTILE = 1.0, 99.0
#: A range narrower than this (in the model's own units) is a flat scene: nothing to normalise.
_FLAT = 1e-6


class DepthUnavailable(ResolveError):
    """torch, transformers or the weights are missing, so the depth model cannot run."""

    code = "DEPTH_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[depth]' (torch, torchvision, "
        "transformers). The weights download once on first use. Resolve Studio's own Depth Map "
        "effect and Magic Mask need no install."
    )


@dataclass
class Depth:
    """What ``estimate_video`` found. ``raw[i]`` is the model's float32 depth for frame i."""

    raw: list
    frames: list  # decoded RGB frames (uint8), kept for the preview sheet
    size: tuple[int, int]  # decoded (width, height)
    depth_size: tuple[int, int]  # what the model returned (width, height)
    source_size: tuple[int, int]  # the file's (width, height)
    device: str
    model: str
    seconds: float
    notes: list[str]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def model_id(model: str = DEFAULT_MODEL) -> str:
    """The Hugging Face id for ``small``, ``base`` or ``large``, or a Hugging Face id as given."""
    key = (model or DEFAULT_MODEL).strip()
    if key in SIZES:
        return SIZES[key]
    if "/" in key:
        return key
    raise InvalidAddress(
        f"model must be one of {sorted(SIZES)} or a Hugging Face id (org/name), got {model!r}"
    )


def licence_of(model_name: str) -> str:
    """The licence of a model this module knows, else a pointer to its model card."""
    return LICENCES.get(model_name, "unknown: read the model card on huggingface.co")


def licence_note(model_name: str) -> str | None:
    """A one-line warning when the model is not cleared for commercial use, else None."""
    lic = LICENCES.get(model_name)
    if lic is None:
        return (
            f"{model_name} is not a model CutMaster knows; check its licence before commercial use."
        )
    if "NC" in lic:
        return f"{model_name} is {lic}: non-commercial use only. Use model='small' for commercial work."
    return None


def depth_status() -> dict:
    """What is installed, without importing torch: ``{available, missing}``."""
    import importlib.util

    missing = [
        name
        for name in ("torch", "torchvision", "transformers", "PIL")
        if importlib.util.find_spec(name) is None
    ]
    return {"available": not missing, "missing": missing}


def pick_device(request: str = "auto") -> str:
    """``mps`` when torch has it, else ``cpu``; the choice and its overrides are SAM's."""
    try:
        return sam.pick_device(request)
    except sam.SamUnavailable as exc:
        raise DepthUnavailable(str(exc)) from exc


# ---------------------------------------------------------------------------
# Predictor (the only torch code)
# ---------------------------------------------------------------------------


class Predictor:
    """Depth Anything V2 through ``transformers``. ``predict`` returns one float32 array per frame."""

    def __init__(self, model: str, device: str):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise DepthUnavailable(f"{exc.name or exc} is not installed") from exc
        self.torch = torch
        self.device = device
        self.model_name = model_id(model)
        cache = sam._cache_dir()
        kwargs = {"cache_dir": cache} if cache else {}
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_name, **kwargs)
            self.model = (
                AutoModelForDepthEstimation.from_pretrained(self.model_name, **kwargs)
                .to(device, dtype=torch.float32)
                .eval()
            )
        except OSError as exc:
            raise DepthUnavailable(
                f"could not load {self.model_name} (first use downloads it from huggingface.co): {exc}"
            ) from exc

    def predict(self, frames) -> list:
        from PIL import Image

        out = []
        with self.torch.inference_mode():
            for i in range(0, len(frames), _BATCH):
                pil = [Image.fromarray(f) for f in frames[i : i + _BATCH]]
                inputs = self.processor(images=pil, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                depth = self.model(**inputs).predicted_depth  # (batch, h, w)
                out.extend(np.asarray(d, dtype=np.float32) for d in depth.float().cpu().numpy())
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


def _run(predictor, frames) -> list:
    raw = predictor.predict(frames)
    if len(raw) != len(frames):
        raise ResolveError(f"the depth model returned {len(raw)} frame(s) for {len(frames)}")
    shapes = {np.asarray(r).shape for r in raw}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ResolveError(f"the depth model returned frames of different shapes: {sorted(shapes)}")
    return raw


def estimate_video(
    path: str,
    first_frame: int,
    count: int,
    *,
    model: str = DEFAULT_MODEL,
    device: str = "auto",
    max_dimension: int = DEFAULT_MAX_DIMENSION,
) -> Depth:
    """Decode ``count`` frames from file frame ``first_frame`` and run the depth model over them."""
    if count < 1 or first_frame < 0:
        raise InvalidAddress("first_frame must be >= 0 and the range at least one frame")
    started = time.monotonic()
    info = sam.probe_video(path)
    frames = sam.decode_range(path, first_frame, count, info, max_dimension)
    h, w = frames[0].shape[:2]
    notes: list[str] = []
    chosen = pick_device(device)
    used = chosen
    predictor = load_predictor(model, chosen)
    try:
        try:
            raw = _run(predictor, frames)
        except DepthUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - an mps failure is retried on cpu
            if chosen != "mps":
                raise
            notes.append(f"mps failed ({type(exc).__name__}: {exc}); repeated on cpu")
            predictor.close()
            used = "cpu"
            predictor = load_predictor(model, "cpu")
            raw = _run(predictor, frames)
    finally:
        predictor.close()
    dh, dw = raw[0].shape
    return Depth(
        raw=raw,
        frames=frames,
        size=(w, h),
        depth_size=(dw, dh),
        source_size=(info["width"], info["height"]),
        device=used,
        model=model_id(model),
        seconds=round(time.monotonic() - started, 3),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# One range for the whole clip
# ---------------------------------------------------------------------------


def clip_range(raw: list) -> tuple[float, float]:
    """``(low, high)``: the 1st and 99th percentile of every frame's depth taken together.

    One range for the whole clip is what stops brightness pumping from frame to frame; a range
    per frame would stretch each frame to the full scale on its own.
    """
    sample = np.concatenate(
        [np.asarray(r, dtype=np.float32)[::_STRIDE, ::_STRIDE].ravel() for r in raw]
    )
    low, high = np.percentile(sample, [_LOW_PERCENTILE, _HIGH_PERCENTILE])
    return float(low), float(high)


def normalise(frame, low: float, high: float, invert: bool = False):
    """Float32 0..1 with near = 1 (white); ``invert`` makes near = 0. A flat range gives zeros."""
    d = np.asarray(frame, dtype=np.float32)
    if high - low <= _FLAT:
        return np.zeros(d.shape, np.float32)
    n = np.clip((d - low) / (high - low), 0.0, 1.0).astype(np.float32)
    return 1.0 - n if invert else n


def iter_depth_frames(
    depth: Depth, low: float, high: float, invert: bool, width: int, height: int
) -> Iterator:
    """The depth frames normalised and upscaled one at a time to ``width`` x ``height``."""
    for frame in depth.raw:
        yield sam.upscale_mask(normalise(frame, low, high, invert), width, height)


def frame_change(raw: list, low: float, high: float) -> float:
    """Mean absolute change (0..1) between consecutive normalised frames: a flicker figure."""
    if len(raw) < 2:
        return 0.0
    prev = normalise(raw[0], low, high)
    total = 0.0
    for frame in raw[1:]:
        cur = normalise(frame, low, high)
        total += float(np.abs(cur - prev).mean())
        prev = cur
    return round(total / (len(raw) - 1), 5)


# ---------------------------------------------------------------------------
# Preview sheet
# ---------------------------------------------------------------------------


def preview_sheet(
    depth: Depth,
    low: float,
    high: float,
    invert: bool,
    out_path: str,
    *,
    tiles: int = 8,
    cols: int = 4,
    tile_width: int = 320,
) -> dict:
    """A PNG of evenly spaced frames, each plate with its depth map beneath it.

    No text is drawn; ``legend`` lists each cell's frame index. Look at it before trusting the
    clip: the depth should rise smoothly toward the camera, hold its shape from cell to cell, and
    not step in brightness between frames.
    """
    n = len(depth.frames)
    picks = sorted({int(i) for i in np.linspace(0, n - 1, min(tiles, n))})
    h, w = depth.frames[0].shape[:2]
    tw = min(tile_width, w)
    th = max(2, int(round(h * tw / w)))
    ys = np.minimum((np.arange(th) * h / th).astype(int), h - 1)
    xs = np.minimum((np.arange(tw) * w / tw).astype(int), w - 1)
    cells = []
    for i in picks:
        plate = depth.frames[i][ys][:, xs]
        grey = sam.upscale_mask(normalise(depth.raw[i], low, high, invert), tw, th)
        grey = (grey * 255.0 + 0.5).astype(np.uint8)[..., None].repeat(3, axis=2)
        cells.append(np.concatenate([plate, grey], axis=0))
    rows = (len(cells) + cols - 1) // cols
    sheet = np.zeros((rows * 2 * th, cols * tw, 3), np.uint8)
    for idx, cell in enumerate(cells):
        r, c = divmod(idx, cols)
        sheet[r * 2 * th : (r + 1) * 2 * th, c * tw : (c + 1) * tw] = cell
    sam.write_png(sheet, out_path)
    return {
        "path": out_path,
        "cols": cols,
        "legend": [{"cell": k, "frame": i} for k, i in enumerate(picks)],
        "layout": "each cell is the plate over its depth map",
    }
