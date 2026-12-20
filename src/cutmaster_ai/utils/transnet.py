"""Shot-boundary detection with TransNetV2 (L7-O-018).

The third place that touches torch (after ``utils.sam`` and ``utils.depth``). ``detect_cuts`` decodes
a frame range with ffmpeg at the 48x27 the network wants, runs TransNetV2 over it and returns the
cuts and dissolves with a confidence each. It reads media; it never touches Resolve and writes
nothing.

Model decision (L7-O-018, recorded in docs/THIRD_PARTY.md):

* TransNetV2 (Soucek and Lokoc, 2020), MIT, https://github.com/soCzech/TransNetV2. The official
  inference code is TensorFlow; the authors also publish PyTorch inference code and the weights are
  converted from the TensorFlow checkpoint. The network class is vendored here
  (``utils/transnetv2_model.py``, the authors' PyTorch code with the unsupported options removed,
  MIT notice kept). The weights are taken from the PyPI wheel ``transnetv2-pytorch`` (MIT, one
  maintainer, 30 MB), pinned in the extra as the carrier of the weights file only: the file is
  found without importing the package and read with ``torch.load(..., weights_only=True)``, so
  nothing in the port runs. That package's own code reseeds torch, numpy and ``random``, sets cudnn
  flags and torch's deterministic mode, sets ``PYTORCH_ENABLE_MPS_FALLBACK`` and a warnings filter
  when it is imported or constructed; none of that happens here. Nothing downloads at run time.
* The network returns two probabilities per frame: ``single`` (this frame is the last frame of a
  shot, which is where a hard cut or the middle of a dissolve fires) and ``many`` (this frame is
  inside a transition). ``find_cuts`` turns them into events:

  - a run of ``single`` >= threshold is one cut at its peak. The peak is the *last frame of the
    outgoing shot*, so the cut's ``frame`` (the first frame of the incoming shot, the number an
    editor puts the edit on) is the peak plus one.
  - a run of ``many`` >= ``SPAN_FLOOR`` that reaches the threshold and is at least ``MIN_DISSOLVE``
    frames long is a dissolve (or fade, or wipe): its ``frame`` is the middle of the run, with
    ``start`` and ``end`` (``partial`` when the run touches the edge of the range, so its true span
    reaches past it; a weak cut within a few frames of an end is marked the same way, because a
    range that ends inside a dissolve looks like a cut where it is padded). A slow dissolve often never reaches the threshold on ``single``, which is
    why ``many`` is read too.
  - ``confidence`` is the probability that fired it: the peak of ``single`` for a cut, the larger of
    the peak of ``single`` and the mean of ``many`` for a dissolve.

* float32. On this machine (M4 Pro) the CPU is faster than ``mps`` for this network (267 against
  212 frames per second on a 720p file) and the package authors report ``mps`` giving different
  results, so ``auto`` means ``cuda`` when present, else ``cpu``; ``mps`` is accepted by name and a
  run that fails on it is repeated on ``cpu`` and says so.

Install the optional extra: ``pip install 'cutmaster-ai[shots]'``. Nothing here imports torch until a
model is built, so the rest of the package and the offline tests never need it.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

from ..errors import InvalidAddress, ResolveError
from . import proc, sam
from .lazy_numpy import np

__all__ = [
    "DEFAULT_THRESHOLD",
    "MAX_FRAMES",
    "TransNetUnavailable",
    "check_media",
    "check_threshold",
    "decode_range",
    "detect_cuts",
    "find_cuts",
    "pick_device",
    "transnet_status",
]

#: Probability a frame needs before it counts as a cut (the authors' own default).
DEFAULT_THRESHOLD = 0.5
#: ``many`` level that bounds how far a transition reaches. Lower than the threshold on purpose:
#: a slow dissolve sits around 0.4 to 0.7 across its whole length.
SPAN_FLOOR = 0.3
#: A transition at least this many frames long is a dissolve; shorter is a cut.
MIN_DISSOLVE = 6
#: Two firing frames this close or closer are one event.
_MERGE_GAP = 1
#: A range that starts or ends inside a transition makes the network see a cut where the range is
#: padded. A cut within ``_EDGE`` frames of either end of the range and under ``_EDGE_CONFIDENCE`` is
#: marked ``partial``; a sure cut near an end is a cut.
_EDGE = 8
#: The network answers a little weakly right at a padded end, so a transition within this many
#: frames of an end is taken as touching it.
_EDGE_SLACK = 2
_EDGE_CONFIDENCE = 0.8
#: The network's input: 27 rows by 48 columns, RGB.
_H, _W = 27, 48
#: Most frames one call takes. A frame is 3.9 KB, so 36000 frames are 140 MB decoded and about
#: 280 MB at the peak (torch pads a second copy); the time is about 4 ms a frame.
MAX_FRAMES = 36000
#: A file whose frame count is estimated from its duration can be a frame or two short of it.
_SHORT_OK = 2
#: The weights file inside the ``transnetv2-pytorch`` wheel.
_WEIGHTS = "transnetv2-pytorch-weights.pth"


class TransNetUnavailable(ResolveError):
    """torch or the TransNetV2 weights are missing, so TransNetV2 cannot run."""

    code = "TRANSNET_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[shots]' (torch and "
        "transnetv2-pytorch, which carries the weights). Without it, Resolve's own "
        "cutmaster_detect_scene_cuts works on a timeline."
    )


def _weights_path() -> str | None:
    """The weights file in the installed ``transnetv2-pytorch`` wheel, or None. Found from the
    package spec; the package itself is never imported."""
    spec = importlib.util.find_spec("transnetv2_pytorch")
    for base in (spec.submodule_search_locations or []) if spec else []:
        path = os.path.join(base, _WEIGHTS)
        if os.path.isfile(path):
            return path
    return None


def transnet_status() -> dict:
    """What is installed, without importing torch: ``{available, missing}``."""
    missing = [name for name in ("torch", "numpy") if importlib.util.find_spec(name) is None]
    if _weights_path() is None:
        missing.append("transnetv2-pytorch (the weights)")
    return {"available": not missing, "missing": missing}


def pick_device(request: str = "auto") -> str:
    """``cuda`` when torch has it, else ``cpu``; ``request`` may force ``mps``, ``cpu`` or ``cuda``."""
    request = (request or "auto").lower()
    if request not in ("auto", "mps", "cpu", "cuda"):
        raise InvalidAddress(f"device must be auto, mps, cpu or cuda, got {request!r}")
    if request != "auto":
        return request
    try:
        import torch
    except ImportError as exc:
        raise TransNetUnavailable(f"torch is not installed ({exc})") from exc
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------


def decode_range(
    path: str,
    first: int,
    count: int | None,
    info: dict,
    *,
    cap: int | None = None,
    size: tuple[int, int] = (_W, _H),
) -> Any:
    """``[n, h, w, 3]`` uint8 RGB frames of ``path`` from file frame ``first`` (``count`` frames,
    or to the end when ``count`` is None), scaled to ``size`` = ``(w, h)`` (27 rows by 48 columns
    unless asked). A count within ``_SHORT_OK`` frames of what the file
    holds is taken as asked (a frame count estimated from the duration can overshoot). ``cap`` stops
    a to-the-end decode after that many frames. ``utils.omnishotcut`` decodes through this too."""
    width, height = size
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ResolveError("ffmpeg was not found; install it (brew install ffmpeg)")
    # Half a frame early: the seek then lands on the wanted frame, never the one after it.
    start = max(0.0, (first - 0.5) / info["fps"]) if first > 0 else 0.0
    args = ["-ss", f"{start:.6f}", "-i", path, "-an"]
    if count is not None or cap is not None:
        args += ["-frames:v", str(count if count is not None else cap)]
    work = tempfile.mkdtemp(prefix="cm-shots-")
    raw = os.path.join(work, "frames.rgb")
    try:
        duration = (count or info.get("frames") or 0) / info["fps"]
        res = proc.safe_run(
            proc.ffmpeg_cmd(
                *args,
                "-vf",
                f"scale={width}:{height}:flags=bicubic",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                raw,
                ffmpeg=ffmpeg,
            ),
            timeout=proc.timeout_for(duration, factor=2.0, floor=120.0),
        )
        if not res.ok or not os.path.isfile(raw):
            raise ResolveError(
                f"ffmpeg could not decode {path}: {(res.stderr or res.error or '')[-300:]}"
            )
        data = np.fromfile(raw, dtype=np.uint8)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    per = height * width * 3
    got = data.size // per
    if count is not None and count - got > _SHORT_OK:
        raise InvalidAddress(
            f"{path} has only {got} frame(s) from file frame {first}; {count} were asked for"
        )
    if got == 0:
        raise InvalidAddress(f"{path} has no frames from file frame {first}")
    return data[: got * per].reshape(got, height, width, 3)


# ---------------------------------------------------------------------------
# Model (the only torch code)
# ---------------------------------------------------------------------------

_MODELS: dict[str, Any] = {}
_LOAD_LOCK = threading.Lock()


def _load_model(device: str):
    """The vendored TransNetV2 with the authors' weights on ``device``, built once per device.

    Building draws parameters from torch's default generator; the generator is put back, so a load
    changes no global state (seeds, deterministic mode, environment, warnings filters).
    """
    with _LOAD_LOCK:
        if device in _MODELS:
            return _MODELS[device]
        try:
            import torch

            from .transnetv2_model import TransNetV2
        except ImportError as exc:
            raise TransNetUnavailable(f"{exc.name or exc} is not installed") from exc
        weights = _weights_path()
        if weights is None:
            raise TransNetUnavailable("the TransNetV2 weights file was not found")
        with torch.random.fork_rng(devices=[]):
            model = TransNetV2()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.eval().to(torch.device(device))
        _MODELS[device] = model
        return model


def _windows(frames, torch):
    """The authors' windowing: 100-frame windows, step 50, the middle 50 predictions of each kept;
    the ends are padded by repeating the first and last frame."""
    n = len(frames)
    pad_end = 25 + 50 - (n % 50 if n % 50 else 50)
    padded = torch.cat([frames[:1]] * 25 + [frames] + [frames[-1:]] * pad_end, 0)
    ptr = 0
    while ptr + 100 <= len(padded):
        yield padded[ptr : ptr + 100][None]
        ptr += 50


def _predict(frames, device: str):
    """``(single, many)`` float arrays, one value per frame, from the real network."""
    import torch

    model = _load_model(device)
    single, many = [], []
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(frames)).to(torch.device(device))
        for window in _windows(tensor, torch):
            one_hot, rest = model(window)
            single.append(torch.sigmoid(one_hot)[0, 25:75, 0].cpu())
            many.append(torch.sigmoid(rest["many_hot"])[0, 25:75, 0].cpu())
    n = len(frames)
    return (
        torch.cat(single)[:n].numpy().astype("float32"),
        torch.cat(many)[:n].numpy().astype("float32"),
    )


# ---------------------------------------------------------------------------
# Cut finding (numpy only)
# ---------------------------------------------------------------------------


def _runs(mask) -> list[tuple[int, int]]:
    """Inclusive ``(first, last)`` index pairs of the True runs in a boolean array, runs separated
    by ``_MERGE_GAP`` or fewer False values joined."""
    idx = np.flatnonzero(np.asarray(mask))
    if idx.size == 0:
        return []
    out: list[list[int]] = [[int(idx[0]), int(idx[0])]]
    for i in idx[1:]:
        i = int(i)
        if i - out[-1][1] <= _MERGE_GAP + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a, b) for a, b in out]


def find_cuts(single, many, threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    """Cuts and dissolves from the two per-frame probabilities, in frame order.

    Each event is ``{frame, confidence, kind}`` (``kind`` is ``cut`` or ``dissolve``); a dissolve
    also has ``start`` and ``end``. ``partial`` marks an event the range may have cut off: a
    dissolve touching either end, or a cut under ``_EDGE_CONFIDENCE`` within ``_EDGE`` frames of one. ``frame`` is an offset from the first decoded frame: the first
    frame of the incoming shot for a cut, the middle of the transition for a dissolve.
    """
    single = np.asarray(single, dtype=np.float32)
    many = np.asarray(many, dtype=np.float32)
    n = len(single)
    events: list[dict] = []

    taken = np.zeros(n, dtype=bool)  # frames a dissolve already accounts for
    for a, b in _runs(many >= SPAN_FLOOR):
        if b - a + 1 < MIN_DISSOLVE or float(many[a : b + 1].max()) < threshold:
            continue
        confidence = max(float(single[a : b + 1].max()), float(many[a : b + 1].mean()))
        event = {
            "frame": (a + b) // 2,
            "confidence": round(confidence, 3),
            "kind": "dissolve",
            "start": a,
            "end": b,
        }
        if a <= _EDGE_SLACK or b >= n - 1 - _EDGE_SLACK:  # the transition runs past an edge
            event["partial"] = True
        events.append(event)
        taken[a : b + 1] = True

    for a, b in _runs(single >= threshold):
        peak = a + int(np.argmax(single[a : b + 1]))
        if taken[peak] or peak + 1 >= n:  # inside a dissolve, or no incoming shot in the range
            continue
        cut = {"frame": peak + 1, "confidence": round(float(single[peak]), 3), "kind": "cut"}
        if cut["confidence"] < _EDGE_CONFIDENCE and (peak + 1 <= _EDGE or peak + 1 >= n - _EDGE):
            cut["partial"] = True
        events.append(cut)

    events.sort(key=lambda e: e["frame"])
    return events


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------


def check_threshold(threshold) -> None:
    if not isinstance(threshold, int | float) or isinstance(threshold, bool):
        raise InvalidAddress(f"threshold must be a number, got {threshold!r}")
    if not 0.05 <= threshold <= 0.95:
        raise InvalidAddress(f"threshold must be between 0.05 and 0.95, got {threshold}")


def check_media(
    path: str,
    first: int,
    count: int | None,
    info: dict | None,
    limit: int = MAX_FRAMES,
) -> tuple[dict, str]:
    """Refuse a bad file or range before anything is decoded. Returns ``(info, too_long)``: the probe
    of ``path`` (``info`` when the caller has it) and the sentence for a range over ``limit`` frames.
    ``utils.omnishotcut`` checks its ranges through this too."""
    err = proc.option_like_path_error(path)
    if err:
        raise InvalidAddress(err)
    if not os.path.isfile(path):
        raise InvalidAddress(f"{path} is not a file")
    info = info or sam.probe_video(path)
    total = info["frames"]
    if first < 0 or (total is not None and first >= total):
        raise InvalidAddress(f"first frame {first} is outside the file's 0..{(total or 1) - 1}")
    if count is not None and count < 2:
        raise InvalidAddress("a range needs at least 2 frames to have a cut in it")
    expected = count if count is not None else (None if total is None else total - first)
    too_long = f"over the {limit}-frame limit of one call ({limit / info['fps'] / 60:.0f} minutes at {info['fps']:g} fps); ask for it in ranges (first_frame and last_frame)"
    if expected is not None and expected > limit:
        raise InvalidAddress(f"{expected} frames is {too_long}")
    return info, too_long


def detect_cuts(
    path: str,
    first: int = 0,
    count: int | None = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    device: str = "auto",
    info: dict | None = None,
    predictor: Callable[[Any, str], tuple[Any, Any]] | None = None,
) -> dict:
    """Cuts and dissolves in ``count`` frames of ``path`` from file frame ``first``.

    ``count`` None = to the end of the file, taking the frames that come back (a file with no frame
    count in its header, MKV and some MP4 and MOV, has only an estimate). Returns ``{cuts, frames,
    fps, device, seconds, notes}`` where each cut's ``frame`` is an offset from ``first``. ``info``
    is ``sam.probe_video(path)`` when the caller already has it. ``predictor(frames, device)``
    replaces the network in tests.
    """
    check_threshold(threshold)
    info, too_long = check_media(path, first, count, info)
    if predictor is None:
        status = transnet_status()
        if not status["available"]:
            raise TransNetUnavailable(f"missing: {', '.join(status['missing'])}")
    run = predictor or _predict
    used = pick_device(device) if predictor is None else device

    started = time.monotonic()
    frames = decode_range(path, first, count, info, cap=MAX_FRAMES + 1)
    if len(frames) > MAX_FRAMES:
        raise InvalidAddress(
            f"the file runs past {MAX_FRAMES} frames from frame {first}, {too_long}"
        )
    decoded = time.monotonic()
    notes: list[str] = []
    if len(frames) < 2:
        raise InvalidAddress("a range needs at least 2 frames to have a cut in it")
    try:
        single, many = run(frames, used)
    except Exception as exc:
        if used == "cpu" or predictor is not None or isinstance(exc, ResolveError):
            raise
        notes.append(f"the run on {used} failed ({type(exc).__name__}: {exc}); repeated on cpu")
        used = "cpu"
        single, many = run(frames, used)
    done = time.monotonic()
    return {
        "cuts": find_cuts(single, many, threshold),
        "frames": int(len(frames)),
        "fps": info["fps"],
        "device": used,
        "seconds": {
            "decode": round(decoded - started, 2),
            "model": round(done - decoded, 2),
        },
        "notes": notes,
    }
