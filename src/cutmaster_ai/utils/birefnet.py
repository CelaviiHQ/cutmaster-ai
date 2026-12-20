"""One-call subject cutout with BiRefNet (L7-O-015; PyTorch route on the GPU, L7 swaps feature 10).

``CutoutRun`` decodes a frame range with the ffmpeg helpers ``utils.sam`` already has, in chunks of
64 frames, runs BiRefNet (Bilateral Reference for High-Resolution Dichotomous Image Segmentation,
Zheng et al., MIT) over each chunk and streams one soft matte per frame to ``utils.matte.write_matte``,
the same output contract as the SAM mattes, so ``cutmaster_place_matte`` takes it unchanged. Nothing
but a chunk of frames, the previous matte and a few preview tiles is held in memory, whatever the
length of the range.

Two ways to run the same network (``pick_route`` chooses; the result says which ran):

* **PyTorch** (``TorchPredictor``, the default on Apple silicon and NVIDIA): the network is
  vendored in ``utils.birefnet_model`` and the weights are loaded into it from the model's
  ``model.safetensors`` at a pinned revision, checked against a pinned SHA-256. fp16 on ``mps`` or
  ``cuda``, fp32 on the CPU. **No code from the model repository runs** (no ``trust_remote_code``, no
  ``from_pretrained``, no ``transformers``): the Hub repository's own ``birefnet.py`` is custom
  modelling code that ``transformers`` would execute on this machine, so this module never loads it.
  Measured on an Apple M4 Pro (see the register, ``utils.model_register``): about 0.2 s a frame for
  ``lite`` and 0.6 s for ``birefnet`` on the GPU, against 2.3 s and 3.6 s through ONNX Runtime on the
  CPU, with masks that agree with the ONNX ones at an IoU of 0.999.
* **ONNX Runtime** (``Predictor``, the CPU route): the community ONNX exports of the same weights,
  ``onnx-community/BiRefNet_lite-ONNX`` and ``onnx-community/BiRefNet-ONNX`` (MIT), run on
  ``CPUExecutionProvider``. A graph of tensor operations, no repository code. It is the route on
  machines with no GPU torch can use (Intel Macs, which have no torch wheel; CPU-only Linux and
  Windows), where it is twice as fast as PyTorch on the CPU, and the route for a Hugging Face id
  given as ``model`` (an ONNX export with ``onnx/model.onnx``; its licence is yours to check).
  ONNX Runtime's CoreML provider cannot run this graph on Apple silicon (measured), and its peak
  memory is high (about 10 GB for ``lite``, 13 GB for ``birefnet``), so it is never preferred when a
  GPU route exists.

Input: the frame resized to 1024 x 1024 (squashed, as the model was trained), scaled to 0..1 and
normalised with the ImageNet mean and deviation. Output: one logit map, through a sigmoid, then
resized to the frame. The matte is soft (hair and fur keep their partial coverage).

``lite`` (``BiRefNet_lite``, MIT) is the default on every machine tier; ``birefnet`` is the full model,
one parameter away. At load the torch route runs one tiny deformable convolution on the device and
falls back to the CPU, with a note, when the device has no kernel for it; a failure on the device
in the middle of a range is repeated on the CPU for the rest of it, and noted. A range is capped
(2400 frames on a GPU route, 240 on the CPU) unless the caller raises the cap on purpose, and one
cutout runs at a time: GPU memory as much as cores.

BiRefNet cuts out the salient foreground subject with no prompt: for one named thing among several
use ``cutmaster_segment_object`` with ``text`` or a box instead.

Install the optional extra: ``pip install 'cutmaster-ai[cutout]'``. Nothing here imports torch or
onnxruntime until a predictor is built, so the rest of the package and the offline tests never
need them.
"""

from __future__ import annotations

import gc
import hashlib
import time
from collections.abc import Callable, Iterator
from typing import NamedTuple

from ..errors import InvalidAddress, ResolveError
from . import jobs, model_fetch, model_lock, model_register, sam
from .lazy_numpy import np

__all__ = [
    "CHUNK",
    "DEFAULT_MAX_DIMENSION",
    "DEFAULT_MAX_FRAMES",
    "DEFAULT_MODEL",
    "DEVICES",
    "MAX_FRAMES_BY_RUNTIME",
    "MODELS",
    "TORCH_ROUTE_MODULES",
    "CutoutRun",
    "CutoutUnavailable",
    "Route",
    "Stats",
    "check_frame_cap",
    "cutout_status",
    "estimate",
    "licence_note",
    "memory",
    "model_info",
    "pick_route",
]

_M4 = "Apple M4 Pro"

#: Model name -> what runs. ``runtime`` is ``torch`` (the vendored network, safetensors weights at a
#: pinned ``revision`` and ``sha256``; ``backbone`` picks the architecture) or ``onnxruntime`` (the
#: community ONNX export at a pinned revision). ``id`` is the row in ``utils.model_register``;
#: ``licence`` is the weights' (read from each model card, 2026-12-17); ``seconds_per_frame`` is
#: measured per device on an Apple M4 Pro with a 1024 x 1024 input (the register holds the same
#: numbers and a test fails when they drift); ``peak_gb`` is the measured peak footprint (GPU plus
#: process on Apple silicon, process on the CPU; a number, or one per device), the same whatever the range. ``logits`` says an ONNX
#: graph's output goes through a sigmoid (measured range -80 to 17).
MODELS = {
    "lite": {
        "id": "birefnet-lite",
        "runtime": "torch",
        "repo": "ZhengPeng7/BiRefNet_lite",
        "revision": "aa62cd87eafb9cc43056d08ef3615a14628b831d",
        "file": "model.safetensors",
        "sha256": "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815",
        "backbone": "swin_v1_t",
        "base": "ZhengPeng7/BiRefNet_lite",
        "licence": "MIT",
        "seconds_per_frame": {"mps": 0.2, "cpu": 5.2},
        "peak_gb": {"mps": 4.2, "cpu": 5.9},
    },
    "birefnet": {
        "id": "birefnet",
        "runtime": "torch",
        "repo": "ZhengPeng7/BiRefNet",
        "revision": "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
        "file": "model.safetensors",
        "sha256": "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
        "backbone": "swin_v1_l",
        "base": "ZhengPeng7/BiRefNet",
        "licence": "MIT",
        "seconds_per_frame": {"mps": 0.6, "cpu": 6.4},
        "peak_gb": {"mps": 6.5, "cpu": 9.0},
    },
    "lite-onnx": {
        "id": "birefnet-lite-onnx",
        "runtime": "onnxruntime",
        "repo": "onnx-community/BiRefNet_lite-ONNX",
        "revision": "de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
        "file": "onnx/model.onnx",
        "base": "ZhengPeng7/BiRefNet_lite",
        "licence": "MIT",
        "seconds_per_frame": {"cpu": 2.3},
        "peak_gb": 10.4,
        "logits": True,
    },
    "birefnet-onnx": {
        "id": "birefnet-onnx",
        "runtime": "onnxruntime",
        "repo": "onnx-community/BiRefNet-ONNX",
        "revision": "534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67",
        "file": "onnx/model.onnx",
        "base": "ZhengPeng7/BiRefNet",
        "licence": "MIT",
        "seconds_per_frame": {"cpu": 3.6},
        "peak_gb": 13.1,
        "logits": True,
    },
}
#: ``auto`` is ``lite`` on every tier (decision D4, 2026-12-17); the route (GPU torch or CPU ONNX) is
#: chosen from the machine. ``"birefnet"`` is the full model.
DEFAULT_MODEL = "auto"
DEVICES = ("auto", "mps", "cuda", "cpu")
#: The ONNX twin of each torch model, for a CPU run.
_ONNX_TWIN = {"lite": "lite-onnx", "birefnet": "birefnet-onnx"}

#: Longest side the frames are decoded at. The model sees 1024 x 1024 whatever this is, so a
#: larger number costs decode time and memory, not detail.
DEFAULT_MAX_DIMENSION = 1280
#: Frames a range may have before it is refused, by route: a GPU route (2400 frames is about 10 minutes
#: of ``lite`` and 26 of the full model, decoding and encoding included) and the CPU (240 frames is
#: about 10 minutes of ``lite``, 15 of the full ONNX model). ``max_frames=-1`` (the default) means this
#: cap, 0 means no cap, a number is that cap.
MAX_FRAMES_BY_RUNTIME = {"torch-gpu": 2400, "cpu": 240}
#: Seconds a frame the rest of the pipeline adds to the model's own time: decoding, the edge
#: statistics, upscaling the matte and encoding it (measured 0.04 at 1280 x 720 on an M4 Pro; a
#: margin for larger frames). Added to every estimate.
PIPELINE_SECONDS_PER_FRAME = 0.05
DEFAULT_MAX_FRAMES = -1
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
#: A matte whose partial-coverage pixels are more than this share of its non-empty pixels has part
#: of the subject semi-transparent (hair and a soft edge make 4 to 8% on real clips).
SOFT_AREA_WARN = 0.15
#: Two consecutive mattes that overlap (soft intersection over union) by less than this are a matte that
#: popped in or out, or dropped part of the subject: a subject does not move more than about half its
#: own size in one frame. Measured on real clips (a fast dancer, a portrait, busy hair, 48 frames each)
#: the lowest overlap was 0.7 or more, where ``edge_change`` read 0.2 to 0.45 on all of them because
#: it also counts the subject's own motion. A cut in the source range does this too.
JUMP_OVERLAP = 0.5
#: One heavy model run at a time, shared with SAM 3 (``utils.model_lock``): two jobs would each use every core (or the whole GPU) and both run slower.
_RUN_LOCK = model_lock.RUN_LOCK

#: Modules each route needs (looked up with ``find_spec``; ``cutout_status`` and ``pick_route``). The torch
#: route is the ``cutout-torch`` extra of ``utils.machine`` and the ONNX route is the ``cutout`` extra.
_ONNX_MODULES = ("onnxruntime", "huggingface_hub", "PIL")
TORCH_ROUTE_MODULES = ("torch", "torchvision", "safetensors", "huggingface_hub", "PIL")


class CutoutUnavailable(ResolveError):
    """No route can run the cutout model: a module or the weights are missing."""

    code = "CUTOUT_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[cutout]' (torch, torchvision, "
        "safetensors for the GPU route; onnxruntime for the CPU route; huggingface-hub, pillow). "
        "The weights download once on first use. Resolve Studio's own Magic Mask and "
        "cutmaster_segment_object need no such install."
    )


class CutoutNotDownloaded(CutoutUnavailable):
    """The weights are not in the model cache: a run never downloads, ``models fetch`` does."""


def _not_downloaded(info: dict) -> CutoutNotDownloaded:
    """The refusal for weights that are missing: names the command that fetches exactly these."""
    label = info["repo"]
    if info["id"]:
        spec = model_register.get_model(info["id"])
        command = model_fetch.fetch_command(info["id"])
        how = f"Run `{command}` (about {spec.size_gb:g} GB, once)" if spec else f"Run `{command}`"
        remediation = f"run `{command}`, then try again"
    else:  # a Hugging Face id of the caller's own: nothing in the register to fetch it by
        how = (
            f"Download it once yourself (`hf download {info['repo']} {info['file']}`, after reading "
            "its model card: its licence is yours to check)"
        )
        remediation = f"download {info['repo']} once, then try again"
    return CutoutNotDownloaded(
        f"{label} is not downloaded, and a run never downloads. {how}, then try again.",
        remediation=remediation,
    )


def _local_file(info: dict, hf_hub_download) -> str:
    """The cached weights file of ``info`` (the pinned revision), or ``CutoutNotDownloaded``. Never the network."""
    cache = sam._cache_dir()
    try:
        return hf_hub_download(
            info["repo"],
            info["file"],
            revision=info["revision"],
            local_files_only=True,
            **({"cache_dir": cache} if cache else {}),
        )
    except Exception:  # noqa: BLE001 - not in the cache, in whatever words the Hub library uses
        raise _not_downloaded(info) from None


def weights_downloaded(route: Route) -> bool | None:
    """True when the weights ``route`` runs are in the model cache, False when not, None when it cannot be told."""
    info = model_info(route.key)
    spec = model_register.get_model(info["id"]) if info["id"] else None
    if spec is not None:
        return model_fetch.is_downloaded(spec)
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    cache = sam._cache_dir()
    return isinstance(
        try_to_load_from_cache(
            info["repo"], info["file"], cache_dir=cache, revision=info["revision"]
        ),
        str,
    )


def require_weights(route: Route) -> None:
    """Refuse, before a job starts, when the route's weights are not downloaded (a run never downloads)."""
    if weights_downloaded(route) is False:
        raise _not_downloaded(model_info(route.key))


def refuse_if_unfit(route: Route, profile) -> None:
    """Refuse a run the register says this machine cannot do at all (less memory than it needs).

    The same verdict the doctor prints (``utils.model_advice``): where the doctor says "none", the run
    says why instead of swapping or being killed. A machine whose memory could not be read is not
    judged, and neither is PyTorch on the CPU (only a fallback, with its own memory warning).
    """
    from . import model_advice

    if route.runtime == "torch" and route.device == "cpu":
        return
    info = model_info(route.key)
    row = model_register.get_model(info["id"] or "birefnet-onnx")
    if row is None:
        return
    verdict = model_advice.verdict_for(profile, row)
    if verdict["verdict"] == "avoid":
        raise CutoutUnavailable(
            f"{verdict['reason']} Use cutmaster_segment_object, which needs far less, or run the "
            "cutout on a machine with more memory.",
            remediation="use cutmaster_segment_object, or a machine with more memory",
        )


# ---------------------------------------------------------------------------
# Environment and the route
# ---------------------------------------------------------------------------


def _canon(model) -> str:
    """The model name with ``""``, None and ``auto`` read as the default (``lite``)."""
    if model is not None and not isinstance(model, str):
        raise InvalidAddress(f"model must be a string, got {model!r}")
    key = (model or "auto").strip() or "auto"
    return "lite" if key == "auto" else key


def model_info(model: str = DEFAULT_MODEL) -> dict:
    """``{name, id, runtime, repo, revision, file, base, licence, ...}`` for a model name or a Hub id.

    ``auto`` is ``lite``. A Hugging Face id (org/name) is an ONNX export run as is, with no register
    row (``id`` None) and an unknown licence.
    """
    key = _canon(model)
    if key in MODELS:
        return {"name": key, **MODELS[key]}
    if "/" in key and not key.startswith(("-", "/", ".")):
        twin = MODELS["birefnet-onnx"]
        return {
            "name": key,
            "id": None,
            "runtime": "onnxruntime",
            "repo": key,
            "revision": None,
            "file": "onnx/model.onnx",
            "base": None,
            "licence": "unknown: read the model card on huggingface.co",
            "seconds_per_frame": twin["seconds_per_frame"],
            "peak_gb": twin["peak_gb"],
            "logits": None,  # decided once, on the first frame
        }
    raise InvalidAddress(
        f"model must be auto, one of {sorted(MODELS)} or a Hugging Face id (org/name) of a BiRefNet "
        f"ONNX export, got {model!r}"
    )


def licence_note(model: str) -> str | None:
    """A one-line warning when this package does not know the model's licence, else None."""
    info = model_info(model)
    if info["name"] in MODELS:
        return None
    return (
        f"{info['repo']} is not a model CutMaster knows; check its licence before commercial use."
    )


def _have(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _profile():
    """This machine (``utils.machine``): read without importing torch. One call reads it fresh."""
    from . import machine

    return machine.detect_profile()


def _default_device(profile=None) -> str:
    """The accelerator this machine has (``mps``, ``cuda`` or ``cpu``)."""
    return (profile or _profile()).device


def _peak(info: dict, device: str) -> float:
    """The measured peak memory in GB of ``info`` on ``device`` (a model with one figure has one for all)."""
    peak = info["peak_gb"]
    if isinstance(peak, dict):
        return peak.get(device, peak.get("mps", max(peak.values())))
    return peak


def cutout_status() -> dict:
    """What is installed, without importing torch or onnxruntime.

    ``{available, routes: {torch, onnx}, missing, routes_missing}``: ``available`` is true when either
    route can run; ``missing`` lists what is absent only when neither can.
    """
    torch_missing = [m for m in TORCH_ROUTE_MODULES if not _have(m)]
    onnx_missing = [m for m in _ONNX_MODULES if not _have(m)]
    routes = {"torch": not torch_missing, "onnx": not onnx_missing}
    available = routes["torch"] or routes["onnx"]
    return {
        "available": available,
        "routes": routes,
        "missing": [] if available else sorted(set(torch_missing) | set(onnx_missing)),
        "routes_missing": {"torch": torch_missing, "onnx": onnx_missing},
    }


class Route(NamedTuple):
    """What will run: ``key`` (a ``MODELS`` key or a Hub id), ``runtime`` (``torch`` or
    ``onnxruntime``), ``device``, ``dtype``, and ``notes`` (why it is not what the caller might expect)."""

    key: str
    runtime: str
    device: str
    dtype: str
    notes: tuple[str, ...] = ()

    @property
    def gpu(self) -> bool:
        return self.runtime == "torch" and self.device in ("mps", "cuda")

    @property
    def cap_key(self) -> str:
        return "torch-gpu" if self.gpu else "cpu"


def pick_route(model: str = DEFAULT_MODEL, device: str = "auto", profile=None) -> Route:
    """Choose the runtime, device and dtype for ``model`` here, without importing torch.

    ``auto``, ``lite`` and ``birefnet`` run through PyTorch on the machine's GPU (``mps``, ``cuda``,
    in fp16) when torch, torchvision and safetensors are installed; on the CPU they run through ONNX
    Runtime when it is installed (twice as fast as torch on the CPU), else torch in fp32.
    ``device="cpu"`` forces the CPU. ``lite-onnx``, ``birefnet-onnx`` and a Hub id always run
    through ONNX Runtime, on the CPU. A GPU named on purpose that cannot be used raises; ``auto``
    falls back and says so in ``notes``. ``auto`` also takes the CPU route when the register's verdict
    for the GPU model on this machine is worse than for its ONNX twin (a card with too little video
    memory: the same rule ``utils.model_advice.recommend`` uses). ``profile`` is the machine as read once by the caller (default: read it here).
    """
    if device not in DEVICES:
        raise InvalidAddress(f"device must be one of {list(DEVICES)}, got {device!r}")
    info = model_info(model)
    name = info["name"]
    status = cutout_status()
    have_torch, have_onnx = status["routes"]["torch"], status["routes"]["onnx"]

    def unavailable(route: str, what: str):
        absent = ", ".join(status["routes_missing"][route])
        return CutoutUnavailable(f"{what} needs {absent}, not installed")

    if info["runtime"] == "onnxruntime":
        if device not in ("auto", "cpu"):
            raise InvalidAddress(
                f"{name} runs through ONNX Runtime on the CPU only, so device={device!r} cannot be used; "
                "use model='lite' or 'birefnet' for the GPU"
            )
        if not have_onnx:
            raise unavailable("onnx", f"the ONNX route for {name}")
        return Route(name, "onnxruntime", "cpu", "float32")

    profile = profile or _profile()
    actual = _default_device(profile)
    if device in ("mps", "cuda") and device != actual:
        raise InvalidAddress(
            f"device={device!r} was asked for, but this machine's accelerator is {actual!r}"
        )
    wanted = actual if device == "auto" else device
    twin = _ONNX_TWIN[name]
    if (
        wanted != "cpu"
        and device == "auto"
        and have_onnx
        and _onnx_fits_better(info, twin, profile)
    ):
        wanted = "cpu"
    if wanted == "cpu":
        if have_onnx:
            return Route(twin, "onnxruntime", "cpu", "float32")
        if have_torch:
            return Route(
                name,
                "torch",
                "cpu",
                "float32",
                (
                    "onnxruntime is not installed, so this runs on the CPU through PyTorch, about twice as slow",
                ),
            )
        raise unavailable("torch", "cutout")
    if have_torch:
        return Route(name, "torch", wanted, "float16")
    if device != "auto":
        raise unavailable("torch", f"device={device!r}")
    if have_onnx:
        return Route(
            twin,
            "onnxruntime",
            "cpu",
            "float32",
            (
                f"the PyTorch route is not installed ({', '.join(status['routes_missing']['torch'])} "
                f"missing), so this runs on the CPU through ONNX Runtime: slow, and about "
                f"{_peak(MODELS[twin], 'cpu'):g} GB of memory",
            ),
        )
    raise unavailable("torch", "cutout")


def _onnx_fits_better(info: dict, twin: str, profile) -> bool:
    """True when the register says the ONNX twin suits this machine better than the GPU model: the same
    comparison ``utils.model_advice.recommend`` makes (comfortable before warned before refused, a tie
    going to the PyTorch model), so the doctor and the run name the same model. A card with less video
    memory than the model needs is the common case."""
    from . import model_advice

    gpu_row = model_register.get_model(info["id"])
    cpu_row = model_register.get_model(MODELS[twin]["id"])
    if gpu_row is None or cpu_row is None:
        return False
    order = {"ok": 0, "warn": 1, "avoid": 2}
    gpu = model_advice.verdict_for(profile, gpu_row)["verdict"]
    cpu = model_advice.verdict_for(profile, cpu_row)["verdict"]
    return order[cpu] < order[gpu]


def _speed(route: Route) -> tuple[float, str]:
    """``(seconds a frame, basis)`` for the route: the model's measured time on its device plus the
    pipeline's own (decoding, statistics, encoding)."""
    speeds = model_info(route.key)["seconds_per_frame"]
    if route.device in speeds:
        model_s = speeds[route.device]
        how = f"measured on an {_M4} ({route.device})"
    elif "mps" in speeds:  # a device nobody measured: the GPU figure is the nearest guess
        model_s = speeds["mps"]
        how = f"estimate: not measured on {route.device}; the {_M4} GPU figure is used"
    else:
        model_s = max(speeds.values())
        how = f"estimate from the {_M4} CPU figures"
    return round(model_s + PIPELINE_SECONDS_PER_FRAME, 3), (
        f"{how}, the model's {model_s:g} s plus about {PIPELINE_SECONDS_PER_FRAME:g} s of decoding, "
        "statistics and encoding; other machines differ"
    )


def estimate(model: str, count: int, device: str = "auto", profile=None) -> dict:
    """``{seconds_per_frame, seconds, basis}``: a rough time for ``count`` frames, to set the cap against."""
    per, basis = _speed(pick_route(model, device, profile))
    return {"seconds_per_frame": per, "seconds": round(per * count), "basis": basis}


def memory(model: str, device: str = "auto", profile=None) -> dict:
    """``{peak_gb, machine_gb, basis, warning}``: the route's measured peak against this machine.

    The warning is the model register's verdict for this machine (``utils.model_advice``): none when
    the model fits comfortably. The PyTorch route on the CPU (only when onnxruntime is missing) has no
    register row, so it is judged by its own peak plus 4 GB for Resolve and the system.
    """
    from . import model_advice

    profile = profile or _profile()
    route = pick_route(model, device, profile)
    info = model_info(route.key)
    peak = _peak(info, route.device)
    warning = None
    if route.runtime == "torch" and route.device == "cpu":
        have = profile.ram_total_gb
        if have and have < peak + 4:
            warning = (
                f"BiRefNet on the CPU through PyTorch peaks at about {peak:g} GB of memory; this "
                f"machine has {have:g} GB, and Resolve needs memory too. Close other apps first, "
                "or use cutmaster_segment_object, which needs far less."
            )
    else:
        row = model_register.get_model(info["id"] or "birefnet-onnx")
        if row is not None:
            verdict = model_advice.verdict_for(profile, row)
            if verdict["verdict"] != "ok":
                warning = (
                    f"{verdict['reason']} The peak is the same whatever the range. Close other apps "
                    "first, or use cutmaster_segment_object, which needs far less."
                )
    return {
        "peak_gb": peak,
        "machine_gb": profile.ram_total_gb or None,
        "basis": (
            f"measured on an {_M4}"
            + (
                " (GPU memory plus the process; the same memory pool)"
                if route.gpu and route.device == "mps"
                else ""
            )
            + "; the peak does not grow with the range"
        ),
        "warning": warning,
    }


def _cap(route: Route, max_frames: int) -> int | None:
    """The frame cap for ``route``: None for no cap."""
    if max_frames == 0:
        return None
    return MAX_FRAMES_BY_RUNTIME[route.cap_key] if max_frames == -1 else max_frames


def _minutes(seconds: float) -> str:
    n = max(1, round(seconds / 60))
    return f"{n} minute" + ("" if n == 1 else "s")


def check_frame_cap(
    model: str, count: int, max_frames: int, device: str = "auto", profile=None
) -> None:
    """Refuse a range over the cap (``max_frames`` -1 = the route's, 0 = none), with the estimate and the way round it."""
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < -1:
        raise InvalidAddress(
            f"max_frames must be a whole number: -1 (the default, the route's own cap), 0 (no cap) "
            f"or a limit, got {max_frames!r}"
        )
    route = pick_route(model, device, profile)
    cap = _cap(route, max_frames)
    if cap is not None and count > cap:
        per, basis = _speed(route)
        raise InvalidAddress(
            f"{count} frames would take about {_minutes(per * count)} at about "
            f"{per:g} s a frame ({basis}); the cap is {cap}. "
            "Narrow first_frame and last_frame, or pass max_frames=0 (or a larger number) to run it anyway."
        )


# ---------------------------------------------------------------------------
# Predictors (the only torch and onnxruntime code)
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


def _preprocess(frame, size):
    """A frame as the model sees it: resized to ``size`` (w, h), 0..1, ImageNet-normalised, NCHW float32."""
    from PIL import Image

    img = Image.fromarray(frame).resize(size, Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - np.array(_MEAN, np.float32)) / np.array(
        _STD, np.float32
    )
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


class Predictor:
    """BiRefNet through ONNX Runtime on the CPU. ``predict`` returns one uint8 0..255 matte per frame."""

    device = "cpu"
    dtype = "float32"
    runtime = "onnxruntime"

    def __init__(self, model: str):
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise CutoutUnavailable(f"{exc.name or exc} is not installed") from exc
        info = model_info(model)
        if info["runtime"] != "onnxruntime":  # a torch model name: its ONNX twin
            info = model_info(_ONNX_TWIN[info["name"]])
        self.info = info
        self.notes: list[str] = []
        self.logits = self.info["logits"]
        path = _local_file(self.info, hf_hub_download)
        try:
            self.session = ort.InferenceSession(
                path, _session_options(ort), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001 - a damaged file or a bad graph: one typed error
            raise CutoutUnavailable(
                f"could not load {self.info['repo']} ({self.info['file']} in the model cache; "
                f"delete it and run `{model_fetch.fetch_command(self.info['id'])}` again if it is "
                f"damaged): {type(exc).__name__}: {exc}"
                if self.info["id"]
                else f"could not load {self.info['repo']}: {type(exc).__name__}: {exc}"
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
        out = []
        for frame in frames:
            x = _preprocess(frame, self.size)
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


#: Paths whose SHA-256 was already checked in this process (hashing 444 MB takes a fraction of a second, not zero).
_VERIFIED: dict[str, str] = {}


def _verify_sha256(path: str, expected: str) -> None:
    if _VERIFIED.get(path) == expected:
        return
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise CutoutUnavailable(
            f"{path} does not match the pinned SHA-256 {expected}: delete it from the model cache "
            "and run again to download it afresh"
        )
    _VERIFIED[path] = expected


def _onnx_available() -> bool:
    return cutout_status()["routes"]["onnx"]


class TorchPredictor:
    """BiRefNet through PyTorch with the vendored network and safetensors weights.

    ``requested`` is the device the caller named (``auto`` to take ``wanted``, the device
    ``pick_route`` chose, or what the machine has). The model is built on that device (fp16 on
    ``mps``/``cuda``, fp32 on the CPU) after a probe of the deformable convolution there. A device
    without the kernel, or an ``auto`` device torch cannot use, means the CPU, with a note in
    ``notes``; a failure on the device while predicting (an error, or output that is not finite) moves
    the rest of the range to the CPU too, and says so. Either way the CPU run is the ONNX twin when
    onnxruntime is installed (twice as fast as PyTorch on the CPU), else PyTorch in fp32; ``runtime``,
    ``device``, ``dtype`` and ``info`` always describe what is running now. The accelerator's memory
    is released after a fallback and at ``close``.
    """

    runtime = "torch"
    #: Frames run through the network at once. Measured on the M4 Pro: batch 4 was no faster and
    #: used three times the memory (see the register note).
    BATCH = 1

    def __init__(self, model: str, device: str = "auto", *, wanted: str | None = None):
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            from . import birefnet_model
        except ImportError as exc:
            raise CutoutUnavailable(f"{exc.name or exc} is not installed") from exc
        info = model_info(model)
        if info["runtime"] != "torch":
            raise CutoutUnavailable(f"{info['name']} is not a PyTorch model")
        self.info = info
        self.notes: list[str] = []
        self.model = None
        #: Called, with the accelerator already freed, before any work moves to the CPU: the caller
        #: raises to refuse a CPU run it cannot afford (``CutoutRun`` checks the CPU frame cap here).
        self.before_cpu: Callable[[], None] | None = None
        self._fallback = None  # the ONNX twin, once the accelerator is given up
        self._gpu: str | None = None  # the accelerator the model was on, to empty after a fallback
        self._torch, self._model_module = torch, birefnet_model
        self._path = _local_file(info, hf_hub_download)
        _verify_sha256(self._path, info["sha256"])
        self._load_file = load_file
        self.device, self.dtype_obj = self._choose_device(device, wanted)
        if self.device == "cpu" and device != "cpu" and _onnx_available():
            self._use_onnx()
        else:
            self.model = self._build(self.device, self.dtype_obj)
            if self.device != "cpu":
                self._gpu = self.device

    @property
    def dtype(self) -> str:
        if self._fallback is not None:
            return self._fallback.dtype
        return str(self.dtype_obj).removeprefix("torch.")

    def _choose_device(self, requested: str, wanted: str | None = None):
        torch = self._torch
        want = requested
        if want == "auto":
            want = wanted or _default_device()
        usable = {
            "mps": lambda: bool(
                getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            ),
            "cuda": lambda: torch.cuda.is_available(),
            "cpu": lambda: True,
        }.get(want, lambda: False)()
        if not usable:
            if requested != "auto":
                raise CutoutUnavailable(
                    f"device={requested!r} was asked for, but this PyTorch build cannot use it"
                )
            self.notes.append(
                f"{want} is not available to this PyTorch build, so the cutout runs on the CPU"
            )
            want = "cpu"
        if want != "cpu":
            try:
                self._model_module.deform_conv_probe(want, torch.float16)
            except (NotImplementedError, RuntimeError) as exc:
                self.notes.append(
                    f"this torchvision has no deformable convolution for {want} "
                    f"({type(exc).__name__}), so the cutout runs on the CPU"
                )
                want = "cpu"
        return want, (torch.float32 if want == "cpu" else torch.float16)

    def _build(self, device, dtype):
        try:
            state = self._load_file(self._path)
            model = self._model_module.load_weights(
                self._model_module.build(self.info["backbone"]), state, device, dtype
            )
        except Exception as exc:  # noqa: BLE001 - a bad file or a device that cannot hold it
            raise CutoutUnavailable(
                f"could not build {self.info['repo']} on {device}: {type(exc).__name__}: {exc}"
            ) from exc
        return model

    def _use_onnx(self) -> None:
        """Run the ONNX twin on the CPU from now on (it is what ``info`` and ``runtime`` then say)."""
        twin = Predictor(_ONNX_TWIN[self.info["name"]])
        self._fallback, self.info, self.runtime = twin, twin.info, twin.runtime
        self.device, self.dtype_obj, self.model = "cpu", None, None

    def _leave_gpu(self, why: str) -> None:
        """After a failure on the accelerator: free its memory, then carry on on the CPU."""
        gpu = self.device
        self.model = None
        gc.collect()
        self._empty_cache()
        if _onnx_available():
            how = "ONNX Runtime"
        else:
            how = "PyTorch"
        self.notes.append(
            f"the {gpu} failed on a frame ({why}), so the rest of the range moves to the CPU through "
            f"{how}, much slower"
        )
        if self.before_cpu is not None:
            self.before_cpu()  # may refuse: nothing has run, and nothing has loaded, on the CPU yet
        if how == "ONNX Runtime":
            self._use_onnx()
        else:
            self.device, self.dtype_obj = "cpu", self._torch.float32
            self.model = self._build("cpu", self._torch.float32)

    def _run(self, frames) -> list:
        torch = self._torch
        out = []
        with torch.inference_mode():
            for start in range(0, len(frames), self.BATCH):
                batch = np.concatenate(
                    [
                        _preprocess(f, (_INPUT_SIZE, _INPUT_SIZE))
                        for f in frames[start : start + self.BATCH]
                    ]
                )
                x = torch.from_numpy(batch).to(device=self.device, dtype=self.dtype_obj)
                logits = self.model(x).float()
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("the model produced NaN or infinite values")
                for p in logits.sigmoid().cpu().numpy():
                    out.append((np.clip(p[0], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        return out

    def predict(self, frames) -> list:
        if self._fallback is not None:
            return self._fallback.predict(frames)
        why = None
        try:
            return self._run(frames)
        except (RuntimeError, NotImplementedError) as exc:
            if self.device == "cpu":
                raise
            why = f"{type(exc).__name__}: {str(exc)[:120]}"
        # Outside the except block: its traceback holds the accelerator's tensors, which must go
        # before the CPU copy of the weights is built.
        self._leave_gpu(why)
        return self._fallback.predict(frames) if self._fallback is not None else self._run(frames)

    def _empty_cache(self) -> None:
        torch = self._torch
        if self._gpu == "mps":
            torch.mps.empty_cache()
        elif self._gpu == "cuda":
            torch.cuda.empty_cache()

    def close(self) -> None:
        self.model = None
        gc.collect()
        self._empty_cache()
        if self._fallback is not None:
            self._fallback.close()


def load_predictor(model: str, device: str = "auto", profile=None):
    """Build the real predictor for the route ``pick_route`` chose. Tests replace this to run without a model.

    A torch model whose weights cannot be loaded falls back to the ONNX twin on the CPU, with a
    note, only when the caller did not name a model (``auto``): a named one is an error.
    """
    route = pick_route(model, device, profile)
    if route.runtime == "onnxruntime":
        predictor = Predictor(route.key)
        predictor.notes.extend(route.notes)
        return predictor
    try:
        predictor = TorchPredictor(route.key, device, wanted=route.device)
    except CutoutNotDownloaded:
        raise  # the ONNX twin is a different download: the refusal names the model that was chosen
    except CutoutUnavailable as exc:
        named = (model or "auto").strip() not in ("", "auto")
        if named or device != "auto" or not _onnx_available():
            raise
        predictor = Predictor(_ONNX_TWIN[route.key])
        predictor.notes.append(
            f"the PyTorch route could not load ({exc}), so this ran on the CPU through ONNX Runtime"
        )
        return predictor
    predictor.notes[:0] = route.notes
    return predictor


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
    frame (the edge's own change, which ``frame_change`` dilutes with the still areas; it includes
    the subject's motion, so it is reported but not a flicker alarm). ``min_overlap`` is the lowest
    soft intersection over union between two consecutive mattes (1.0 = identical) and ``jump_frames``
    counts the frames where it fell under ``JUMP_OVERLAP``: that is the alarm for a matte that pops in
    or out or drops part of the subject. ``preview`` draws the sheet from the ``tiles`` evenly spaced frames kept.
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
        self._overlap: list[float] = []
        self._jumps: list[int] = []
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
            union = float(np.maximum(cur, self._prev).sum())
            overlap = float(np.minimum(cur, self._prev).sum()) / union if union > 0 else 1.0
            self._overlap.append(overlap)
            if overlap < JUMP_OVERLAP:
                self._jumps.append(index)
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
            "min_overlap": round(min(self._overlap), 4) if self._overlap else 1.0,
            "jump_frames": len(self._jumps),
        }

    def quality_warnings(self) -> list[str]:
        """Warnings for a matte whose numbers say it is not clean: see ``SOFT_AREA_WARN`` and ``JUMP_OVERLAP``."""
        out, e = [], self.edge_stats()
        if e["soft_area"] > SOFT_AREA_WARN:
            out.append(
                f"{round(e['soft_area'] * 100)}% of the matte's pixels are partial coverage (a "
                f"clean cutout has about 4 to 8%): part of the subject is semi-transparent, "
                "which the full model can do with two people in shot. Look at the preview, then "
                "try model='lite' or cutmaster_segment_object"
            )
        if e["jump_frames"]:
            first = self._jumps[0]
            out.append(
                f"the matte changes almost completely between neighbouring frames on "
                f"{e['jump_frames']} frame(s), the first at range frame {first} (the least overlap "
                f"is {e['min_overlap']:.2f}; a steady subject keeps 0.7 or more): it pops in or out, "
                "or drops part of the subject. A cut in the range does this too. Look at the "
                "preview, then try model='birefnet' or cutmaster_segment_object"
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

    Build it (this checks the range, the model name, the route and the cap, and probes the file but
    loads nothing), then hand ``iter_matte_frames(width, height)`` to ``matte.write_matte``. While it
    streams, ``stats`` fills in and, after the last frame, ``size``, ``mask_size``,
    ``model_seconds`` (time in the model, not in the writer), ``device``, ``dtype``, ``runtime``,
    ``info`` (the model that is really running: it changes if the run falls back) and ``notes`` (what
    the predictor did that the caller should know) are set. ``progress(done, total, stage)`` is told
    where the run is (``jobs.report_progress`` by default: a no-op outside a job): waiting for another
    model, loading, cutting out, and encoding when the last frame has gone to the writer.
    """

    def __init__(
        self,
        path: str,
        first_frame: int,
        count: int,
        *,
        model: str = DEFAULT_MODEL,
        max_dimension: int = DEFAULT_MAX_DIMENSION,
        max_frames: int = DEFAULT_MAX_FRAMES,
        device: str = "auto",
        profile=None,
        progress: Callable[[int, int, str], None] | None = None,
    ):
        if count < 1 or first_frame < 0:
            raise InvalidAddress("first_frame must be >= 0 and the range at least one frame")
        self.profile = profile or _profile()
        self.route = pick_route(
            model, device, self.profile
        )  # refuse an unknown model or device before any decoding
        self.info = model_info(self.route.key)
        check_frame_cap(model, count, max_frames, device, self.profile)
        self.video = sam.probe_video(path)
        have = self.video["frames"]
        if have is not None and first_frame + count > have:
            raise InvalidAddress(
                f"{path} has only {max(0, have - first_frame)} frame(s) from file frame "
                f"{first_frame}; {count} were asked for"
            )
        self.path, self.first, self.count = path, first_frame, count
        self.model, self.max_dimension, self.requested_device = model, max_dimension, device
        self.max_frames = max_frames
        self.progress = progress or jobs.report_progress
        self.source_size = (self.video["width"], self.video["height"])
        self.stats = Stats(count)
        self.size: tuple[int, int] | None = None
        self.mask_size: tuple[int, int] | None = None
        self.model_seconds = 0.0
        self.wait_seconds = 0.0  # time spent waiting for another cutout to finish
        self.device, self.dtype, self.runtime = (
            self.route.device,
            self.route.dtype,
            self.route.runtime,
        )
        self.notes: list[str] = list(self.route.notes)

    def _refuse_over_cpu_cap(self, notes, remaining: int, at: int) -> None:
        """Refuse a CPU run of ``remaining`` frames from range frame ``at`` when the route was a GPU's, the
        cap is the default (``max_frames=-1``: a number the caller chose is theirs) and the CPU cap is
        exceeded. ``remaining`` counts from ``at``: both name the first frame still to be cut out."""
        cap = MAX_FRAMES_BY_RUNTIME["cpu"]
        if self.route.gpu and self.max_frames == -1 and remaining > cap:
            raise InvalidAddress(
                f"the cutout fell back to the CPU at file frame {self.first + at} "
                f"({'; '.join(notes)}), and the {remaining} frames from there on are over the "
                f"{cap}-frame cap for the CPU. Narrow the range (first_frame {self.first + at} on "
                "has the rest), or pass max_frames=0 to run it anyway on the CPU. What was cut out "
                "so far was not kept."
            )

    def _sync(self, predictor, remaining: int, at: int) -> None:
        """Take what the predictor really is now (it may have fallen back), and refuse to go on when it
        is on the CPU with more frames left (from range frame ``at``) than the CPU cap allows."""
        self.device = getattr(predictor, "device", self.device)
        self.dtype = getattr(predictor, "dtype", self.dtype)
        self.runtime = getattr(predictor, "runtime", self.runtime)
        self.info = getattr(predictor, "info", self.info)
        self.notes = list(getattr(predictor, "notes", self.notes))
        if self.device != self.route.device:
            self._refuse_over_cpu_cap(self.notes, remaining, at)

    def iter_matte_frames(self, width: int, height: int) -> Iterator:
        """The mattes, upscaled one at a time to ``width`` x ``height`` (float 0..1), in order."""
        self.progress(0, self.count, "waiting for another model to finish")
        waiting = time.monotonic()
        with _RUN_LOCK:
            self.wait_seconds = time.monotonic() - waiting
            self.progress(0, self.count, "loading the model")
            predictor = load_predictor(self.model, self.requested_device, self.profile)
            try:
                self._sync(predictor, self.count, 0)
                done = 0
                while done < self.count:
                    n = min(CHUNK, self.count - done)
                    frames = sam.decode_range(
                        self.path, self.first + done, n, self.video, self.max_dimension
                    )
                    # a GPU that fails on this chunk is checked against the CPU cap before the CPU runs it
                    predictor.before_cpu = lambda d=done: self._refuse_over_cpu_cap(
                        getattr(predictor, "notes", []), self.count - d, d
                    )
                    t0 = time.monotonic()
                    masks = predictor.predict(frames)
                    self.model_seconds += time.monotonic() - t0
                    self._sync(predictor, self.count - done, done)  # a predictor with no such hook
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
                    self.progress(done, self.count, "cutting out")
                self.progress(self.count, self.count, "encoding")
            finally:
                predictor.close()
