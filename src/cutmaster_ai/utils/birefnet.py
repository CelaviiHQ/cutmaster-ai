"""One-call subject cutout with BiRefNet (L7-O-015).

The fourth place that runs a model (after ``utils.sam``, ``utils.depth`` and ``utils.detect``), and
the only one that does not use torch. ``CutoutRun`` decodes a frame range with the ffmpeg helpers
``utils.sam`` already has, in chunks of 64 frames, runs BiRefNet (Bilateral Reference for
High-Resolution Dichotomous Image Segmentation, Zheng et al., MIT) over each chunk and streams one
soft matte per frame to ``utils.matte.write_matte``, the same output contract as the SAM mattes,
so ``cutmaster_place_matte`` takes it unchanged. Nothing but a chunk of frames, the previous matte
and a few preview tiles is held in memory, whatever the length of the range.

Model route (L7-O-015, recorded in docs/THIRD_PARTY.md):

* BiRefNet on the Hugging Face Hub (``ZhengPeng7/BiRefNet``) is custom modelling code: it loads
  only with ``trust_remote_code`` switched on, which runs Python from the model repository on the
  user's machine, and it needs ``timm``, ``kornia`` and ``einops`` besides. ``transformers`` 5.27
  has no native BiRefNet class. So this module does **not** use remote code. It runs the community
  ONNX export of the same weights, ``onnx-community/BiRefNet-ONNX`` (MIT), through ONNX Runtime
  (MIT), which executes a graph of tensor operations and no repository code. The revision of
  each ONNX repository is pinned below, so the file that runs is the file that was measured.
* Input: the frame resized to 1024 x 1024 (squashed, as the model was trained), scaled to 0..1 and
  normalised with the ImageNet mean and deviation. Output: one logit map, through a sigmoid, then
  resized to the frame. The matte is soft (hair and fur keep their partial coverage).
* ``birefnet`` is the full model (about 1 GB of weights); ``lite`` is ``BiRefNet_lite`` (MIT),
  a smaller backbone. Any other Hugging Face id of an ONNX export with the same input and output
  (``onnx/model.onnx``) is accepted as given; its licence is yours to check, and the result says
  so when this package does not know it.
* Memory: the weights are small (0.5 to 2 GB) but the 1024 x 1024 activations are not, and the
  peak is the same whatever the range (measured on an M4 Pro, one frame or seventy). With the
  arena, the memory pattern and graph optimisation off (``_session_options``, measured) it is
  about 11 GB for ``lite`` (10.5 measured for the whole process) and 13 GB for ``birefnet`` (13.2), down from about 14 GB for both; float16
  exports, fewer threads and a smaller input did not help (the input is fixed at 1024). The start
  response states the peak and warns on a machine with less than ``MIN_RAM_GB`` of RAM.
* CPU only. ONNX Runtime's CoreML provider cannot run this graph on Apple silicon (measured: the
  default format never finished compiling it, the ML Program format refuses its deformable
  convolutions), so the run is on ``CPUExecutionProvider`` and says so. It is slow (seconds a
  frame), so a range is capped (``MAX_FRAMES``) unless the caller raises the cap on purpose, and one
  cutout runs at a time: a second job waits instead of fighting the first for the cores.

BiRefNet cuts out the salient foreground subject with no prompt: for one named thing among several
use ``cutmaster_segment_object`` with ``text`` or a box instead.

Install the optional extra: ``pip install 'cutmaster-ai[cutout]'``. Nothing here imports
onnxruntime until a predictor is built, so the rest of the package and the offline tests never
need it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from ..errors import InvalidAddress, ResolveError
from . import sam
from .lazy_numpy import np

__all__ = [
    "CHUNK",
    "DEFAULT_MAX_DIMENSION",
    "DEFAULT_MODEL",
    "MAX_FRAMES",
    "MIN_RAM_GB",
    "MODELS",
    "CutoutRun",
    "CutoutUnavailable",
    "Stats",
    "check_frame_cap",
    "cutout_status",
    "estimate",
    "licence_note",
    "memory",
    "model_info",
]

#: Model name -> the ONNX export that runs, the pinned revision of its repository, the licence of
#: the weights it was exported from (read from each model card, 2026-12-17), and the measured
#: seconds a frame on an Apple M4 Pro CPU (``birefnet`` 4.0 to 4.9 s, ``lite`` 2.3 s, 2026-12-17) and the measured peak memory in GB (``peak_gb``).
#: ``logits`` says the graph's output goes through a sigmoid (measured range -80 to 17).
MODELS = {
    "birefnet": {
        "repo": "onnx-community/BiRefNet-ONNX",
        "revision": "534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67",
        "file": "onnx/model.onnx",
        "base": "ZhengPeng7/BiRefNet",
        "licence": "MIT",
        "seconds_per_frame": 4.5,
        "peak_gb": 13,
        "logits": True,
    },
    "lite": {
        "repo": "onnx-community/BiRefNet_lite-ONNX",
        "revision": "de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
        "file": "onnx/model.onnx",
        "base": "ZhengPeng7/BiRefNet_lite",
        "licence": "MIT",
        "seconds_per_frame": 2.4,
        "peak_gb": 11,
        "logits": True,
    },
}
DEFAULT_MODEL = "birefnet"

#: Longest side the frames are decoded at. The model sees 1024 x 1024 whatever this is, so a
#: larger number costs decode time and memory, not detail.
DEFAULT_MAX_DIMENSION = 1280
#: A range longer than this is refused unless the caller passes a larger cap (about 16 minutes of
#: the full model on the machine it was measured on).
MAX_FRAMES = 240
#: Frames decoded and predicted at a time (about 180 MB of decoded 720p frames).
CHUNK = 64

_INPUT_SIZE = 1024
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
#: Mask value that counts as "in" when measuring coverage; a pixel between these is soft.
_IN = 0.5
_SOFT_LOW, _SOFT_HIGH = 0.02, 0.98
#: How far (pixels, at model size) from the boundary the edge band reaches.
_EDGE_RADIUS = 3
#: A subject covering more than this share of the frame on any frame is the whole picture.
_TOO_BIG = 0.9
#: Below this much RAM the start response warns: the peak is 11 to 13 GB and the machine has its own work.
MIN_RAM_GB = 24
#: A matte whose partial-coverage pixels are more than this share of its non-empty pixels has part
#: of the subject semi-transparent (hair and a soft edge make 4 to 8% on real clips).
SOFT_AREA_WARN = 0.15
#: A mean edge change above this is an edge that jumps from frame to frame (0.02 on a steady clip).
EDGE_CHANGE_WARN = 0.10
#: One cutout at a time: two jobs would each use every core and both run at half speed.
_RUN_LOCK = threading.Lock()


class CutoutUnavailable(ResolveError):
    """onnxruntime or the weights are missing, so the cutout model cannot run."""

    code = "CUTOUT_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[cutout]' (onnxruntime, "
        "huggingface-hub, pillow). The weights download once on first use. Resolve Studio's own "
        "Magic Mask and cutmaster_segment_object need no such install."
    )


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def model_info(model: str = DEFAULT_MODEL) -> dict:
    """``{name, repo, revision, file, base, licence, ...}`` for ``birefnet``, ``lite`` or a Hub id."""
    key = (model or DEFAULT_MODEL).strip()
    if key in MODELS:
        return {"name": key, **MODELS[key]}
    if "/" in key and not key.startswith(("-", "/", ".")):
        return {
            "name": key,
            "repo": key,
            "revision": None,
            "file": "onnx/model.onnx",
            "base": None,
            "licence": "unknown: read the model card on huggingface.co",
            "seconds_per_frame": MODELS[DEFAULT_MODEL]["seconds_per_frame"],
            "peak_gb": MODELS[DEFAULT_MODEL]["peak_gb"],
            "logits": None,  # decided once, on the first frame
        }
    raise InvalidAddress(
        f"model must be one of {sorted(MODELS)} or a Hugging Face id (org/name) of a BiRefNet ONNX "
        f"export, got {model!r}"
    )


def licence_note(model: str) -> str | None:
    """A one-line warning when this package does not know the model's licence, else None."""
    info = model_info(model)
    if info["name"] in MODELS:
        return None
    return (
        f"{info['repo']} is not a model CutMaster knows; check its licence before commercial use."
    )


def cutout_status() -> dict:
    """What is installed, without importing onnxruntime: ``{available, missing}``."""
    import importlib.util

    missing = [
        name
        for name in ("onnxruntime", "huggingface_hub", "PIL")
        if importlib.util.find_spec(name) is None
    ]
    return {"available": not missing, "missing": missing}


def estimate(model: str, count: int) -> dict:
    """``{seconds_per_frame, seconds, basis}``: a rough time for ``count`` frames, to set the cap against."""
    per = model_info(model)["seconds_per_frame"]
    return {
        "seconds_per_frame": per,
        "seconds": round(per * count),
        "basis": "measured on an Apple M4 Pro CPU; other machines differ",
    }


def _machine_gb() -> float | None:
    """Physical RAM in GB (sysconf: macOS and Linux), or None when the system will not say."""
    import os

    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        return None


def memory(model: str) -> dict:
    """``{peak_gb, machine_gb, warning}``: the model's measured peak against this machine's RAM."""
    peak = model_info(model)["peak_gb"]
    have = _machine_gb()
    warning = None
    if have is not None and have < MIN_RAM_GB:
        warning = (
            f"this cutout peaks at about {peak} GB of memory whatever the range, and this machine "
            f"has {have:g} GB: it may swap or be killed. Close other apps first, or use "
            "cutmaster_segment_object, which needs far less."
        )
    return {
        "peak_gb": peak,
        "machine_gb": have,
        "basis": "measured on an Apple M4 Pro CPU; the peak does not grow with the range",
        "warning": warning,
    }


def check_frame_cap(model: str, count: int, max_frames: int) -> None:
    """Refuse a range over ``max_frames`` (0 = no cap), with the estimate and the way round it."""
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0:
        raise InvalidAddress(
            f"max_frames must be a whole number from 0 (0 = no cap), got {max_frames!r}"
        )
    if max_frames and count > max_frames:
        est = estimate(model, count)
        raise InvalidAddress(
            f"{count} frames would take about {round(est['seconds'] / 60)} minutes at about "
            f"{est['seconds_per_frame']:g} s a frame ({est['basis']}); the cap is {max_frames}. "
            "Narrow first_frame and last_frame, or pass max_frames=0 (or a larger number) to run it anyway."
        )


# ---------------------------------------------------------------------------
# Predictor (the only onnxruntime code)
# ---------------------------------------------------------------------------


def _session_options(ort):
    """ONNX Runtime options that cut the peak memory (measured: ``lite`` 13.9 to 9.9 GB, ``birefnet``
    13.9 to 13.0 GB) without a measurable change in speed: no arena, no memory-pattern planning, no
    graph rewrites (they materialise extra copies of the large feature maps)."""
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return opts


class Predictor:
    """BiRefNet through ONNX Runtime. ``predict`` returns one uint8 0..255 matte per frame."""

    device = "cpu"

    def __init__(self, model: str):
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise CutoutUnavailable(f"{exc.name or exc} is not installed") from exc
        self.info = model_info(model)
        self.logits = self.info["logits"]
        cache = sam._cache_dir()
        try:
            path = hf_hub_download(
                self.info["repo"],
                self.info["file"],
                revision=self.info["revision"],
                **({"cache_dir": cache} if cache else {}),
            )
            self.session = ort.InferenceSession(
                path, _session_options(ort), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001 - offline, missing file, bad graph: one typed error
            raise CutoutUnavailable(
                f"could not load {self.info['repo']} (first use downloads it from huggingface.co): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        spec = self.session.get_inputs()[0]
        self.input_name = spec.name
        shape = spec.shape  # [1, 3, 1024, 1024] on the exports this package pins
        self.size = (
            (int(shape[3]), int(shape[2]))
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int)
            else (_INPUT_SIZE, _INPUT_SIZE)
        )

    def predict(self, frames) -> list:
        from PIL import Image

        mean = np.array(_MEAN, np.float32)
        std = np.array(_STD, np.float32)
        out = []
        for frame in frames:
            img = Image.fromarray(frame).resize(self.size, Image.BILINEAR)
            x = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
            x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
            raw = np.asarray(self.session.run(None, {self.input_name: x})[0], dtype=np.float32)
            m = raw.reshape(raw.shape[-2], raw.shape[-1])
            if self.logits is None:  # an export this package does not know: decide once
                self.logits = bool(m.min() < 0.0 or m.max() > 1.0)
            if self.logits:
                m = 1.0 / (1.0 + np.exp(-np.clip(m, -60.0, 60.0)))
            out.append((np.clip(m, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        return out

    def close(self) -> None:
        self.session = None


def load_predictor(model: str) -> Predictor:
    """Build the real predictor. Tests replace this to run without onnxruntime."""
    return Predictor(model)


# ---------------------------------------------------------------------------
# What the matte looks like in numbers, collected while the clip streams past
# ---------------------------------------------------------------------------


def _f(mask):
    return np.asarray(mask, dtype=np.float32) / 255.0


def _edge_band(inside, radius: int = _EDGE_RADIUS):
    """Pixels within ``radius`` of the subject's boundary (dilation minus erosion of a bool mask)."""
    padded = np.pad(inside, radius, mode="edge")
    h, w = inside.shape
    grown = inside.copy()
    shrunk = inside.copy()
    for d in range(-radius, radius + 1):
        for axis in (0, 1):
            window = (
                padded[radius + d : radius + d + h, radius : radius + w]
                if axis == 0
                else padded[radius : radius + h, radius + d : radius + d + w]
            )
            grown |= window
            shrunk &= window
    return grown & ~shrunk


class Stats:
    """Numbers and preview tiles gathered one frame at a time (``add``), so no clip is held in memory.

    ``coverage()`` is the share of the frame the subject covers (the check against 'found
    nothing'). ``frame_change()`` is the mean absolute change (0..1) between consecutive mattes
    over the whole frame, a flicker figure. ``edge_stats()`` gives ``soft_share`` and
    ``edge_change``: the edge band is every pixel within a few pixels of the boundary (where the
    matte crosses 0.5); ``soft_share`` is the share of that band that is partial coverage (between
    0.02 and 0.98), near zero for a hard cut-out and a third or more for a soft edge, and
    ``edge_change`` is the mean absolute change between consecutive mattes on the band of either
    frame, the flicker of the edge itself, which ``frame_change`` dilutes with the still areas.
    ``preview`` draws the sheet from the ``tiles`` evenly spaced frames kept.
    """

    def __init__(self, count: int, *, tiles: int = 8, tile_width: int = 320):
        self.count = count
        self.picks = sorted({int(i) for i in np.linspace(0, count - 1, min(tiles, count))})
        self.tile_width = tile_width
        self.area: list[float] = []
        self._change = 0.0
        self._soft: list[float] = []
        self._soft_area: list[float] = []
        self._edge: list[float] = []
        self._prev = None
        self._prev_band = None
        self._tiles: dict = {}

    def add(self, index: int, frame, mask) -> None:
        cur = _f(mask)
        self.area.append(float((cur > _IN).mean()))
        band = _edge_band(cur > _IN)
        partial = (cur > _SOFT_LOW) & (cur < _SOFT_HIGH)
        self._soft_area.append(float(partial.sum()) / max(1, int((cur > _SOFT_LOW).sum())))
        if band.any():
            self._soft.append(float(((cur > _SOFT_LOW) & (cur < _SOFT_HIGH))[band].mean()))
        if self._prev is not None:
            self._change += float(np.abs(cur - self._prev).mean())
            edge = band | self._prev_band
            if edge.any():
                self._edge.append(float(np.abs(cur - self._prev)[edge].mean()))
        self._prev, self._prev_band = cur, band
        if frame is not None and index in self.picks:
            h, w = frame.shape[:2]
            tw = min(self.tile_width, w)
            th = max(2, int(round(h * tw / w)))
            ys = np.minimum((np.arange(th) * h / th).astype(int), h - 1)
            xs = np.minimum((np.arange(tw) * w / tw).astype(int), w - 1)
            self._tiles[index] = (frame[ys][:, xs], sam.upscale_mask(cur, tw, th))

    def coverage(self) -> dict:
        area = self.area
        return {
            "min": round(min(area), 4),
            "max": round(max(area), 4),
            "mean": round(sum(area) / len(area), 4),
            "empty_frames": sum(1 for a in area if a == 0.0),
            "full_frames": sum(1 for a in area if a > _TOO_BIG),
        }

    def frame_change(self) -> float:
        n = len(self.area)
        return round(self._change / (n - 1), 5) if n > 1 else 0.0

    def edge_stats(self) -> dict:
        return {
            "soft_share": round(sum(self._soft) / len(self._soft), 4) if self._soft else 0.0,
            "edge_change": round(sum(self._edge) / len(self._edge), 4) if self._edge else 0.0,
            "soft_area": round(sum(self._soft_area) / len(self._soft_area), 4),
        }

    def quality_warnings(self) -> list[str]:
        """Warnings for a matte whose numbers say it is not clean: see ``SOFT_AREA_WARN`` and ``EDGE_CHANGE_WARN``."""
        out, e = [], self.edge_stats()
        if e["soft_area"] > SOFT_AREA_WARN:
            out.append(
                f"{round(e['soft_area'] * 100)}% of the matte's pixels are partial coverage (a "
                f"clean cutout has about 4 to 8%): part of the subject is semi-transparent, "
                "which the full model can do with two people in shot. Look at the preview, then "
                "try model='lite' or cutmaster_segment_object"
            )
        if e["edge_change"] > EDGE_CHANGE_WARN:
            out.append(
                f"the edge changes by {e['edge_change']:.2f} from frame to frame on average (a "
                f"steady clip is about 0.02): the matte jumps, or drops part of the subject on "
                "some frames. Look at the preview, then try model='lite' or cutmaster_segment_object"
            )
        return out

    def preview(
        self, out_path: str, *, cols: int = 4, backdrop: tuple[int, int, int] = (255, 0, 255)
    ) -> dict:
        """A PNG of the kept frames: the cutout over a flat colour, the matte beneath it.

        A flat magenta backdrop shows every halo, hole and missed strand of hair. No text is
        drawn; ``legend`` lists each cell's frame index. Look at it before trusting the clip.
        """
        picks = [i for i in self.picks if i in self._tiles]
        if not picks:
            raise ResolveError("no preview frames were kept")
        th, tw = self._tiles[picks[0]][1].shape
        bg = np.array(backdrop, np.float32)
        cells = []
        for i in picks:
            plate, a = self._tiles[i]
            comp = (plate.astype(np.float32) * a[..., None] + bg * (1.0 - a[..., None])).clip(
                0, 255
            )
            grey = (a * 255.0 + 0.5).astype(np.uint8)[..., None].repeat(3, axis=2)
            cells.append(np.concatenate([comp.astype(np.uint8), grey], axis=0))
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
            "layout": f"each cell is the cutout over flat {list(backdrop)} above its matte",
        }


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


class CutoutRun:
    """A cutout of ``count`` frames from file frame ``first_frame``, streamed.

    Build it (this checks the range, the model name and the cap, and probes the file but loads
    nothing), then hand ``iter_matte_frames(width, height)`` to ``matte.write_matte``. While it
    streams, ``stats`` fills in and, after the last frame, ``size``, ``mask_size``,
    ``model_seconds`` (time in the model, not in the writer) and ``device`` are set.
    """

    def __init__(
        self,
        path: str,
        first_frame: int,
        count: int,
        *,
        model: str = DEFAULT_MODEL,
        max_dimension: int = DEFAULT_MAX_DIMENSION,
        max_frames: int = MAX_FRAMES,
    ):
        if count < 1 or first_frame < 0:
            raise InvalidAddress("first_frame must be >= 0 and the range at least one frame")
        self.info = model_info(model)  # refuse an unknown model before any decoding
        check_frame_cap(model, count, max_frames)
        self.video = sam.probe_video(path)
        have = self.video["frames"]
        if have is not None and first_frame + count > have:
            raise InvalidAddress(
                f"{path} has only {max(0, have - first_frame)} frame(s) from file frame "
                f"{first_frame}; {count} were asked for"
            )
        self.path, self.first, self.count = path, first_frame, count
        self.model, self.max_dimension = model, max_dimension
        self.source_size = (self.video["width"], self.video["height"])
        self.stats = Stats(count)
        self.size: tuple[int, int] | None = None
        self.mask_size: tuple[int, int] | None = None
        self.model_seconds = 0.0
        self.wait_seconds = 0.0  # time spent waiting for another cutout to finish
        self.device = "cpu"

    def iter_matte_frames(self, width: int, height: int) -> Iterator:
        """The mattes, upscaled one at a time to ``width`` x ``height`` (float 0..1), in order."""
        waiting = time.monotonic()
        with _RUN_LOCK:
            self.wait_seconds = time.monotonic() - waiting
            predictor = load_predictor(self.model)
            try:
                self.device = getattr(predictor, "device", "cpu")
                done = 0
                while done < self.count:
                    n = min(CHUNK, self.count - done)
                    frames = sam.decode_range(
                        self.path, self.first + done, n, self.video, self.max_dimension
                    )
                    t0 = time.monotonic()
                    masks = predictor.predict(frames)
                    self.model_seconds += time.monotonic() - t0
                    if len(masks) != n:
                        raise ResolveError(
                            f"the cutout model returned {len(masks)} matte(s) for {n} frame(s)"
                        )
                    shapes = {np.asarray(m).shape for m in masks}
                    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
                        raise ResolveError(
                            f"the cutout model returned mattes of different shapes: {sorted(shapes)}"
                        )
                    self.size = (frames[0].shape[1], frames[0].shape[0])
                    self.mask_size = (masks[0].shape[1], masks[0].shape[0])
                    for k, (frame, mask) in enumerate(zip(frames, masks, strict=True)):
                        self.stats.add(done + k, frame, mask)
                        yield sam.upscale_mask(_f(mask), width, height)
                    done += n
            finally:
                predictor.close()
