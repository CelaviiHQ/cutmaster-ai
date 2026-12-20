"""Shot, jump-cut and transition detection with OmniShotCut v1.5 (#1 shot cuts).

Beside ``utils.transnet`` and with the same shape: ``detect_cuts`` decodes a frame range with ffmpeg
(here at the 128x96 the network wants), runs the network and returns events with a confidence each.
It reads media; it never touches Resolve and writes nothing.

Model decision (recorded in docs/THIRD_PARTY.md):

* OmniShotCut v1.5 (UVA Computer Vision Lab, 2026, arXiv 2604.24762), MIT for the code and the
  weights. It labels each shot by how it begins (``Hard_Cut``, ``Sudden_Jump``, or a transition of
  one of seven kinds), which TransNetV2 cannot: a jump cut, where a piece of one continuous shot
  was taken out, is a ``jump`` here. 52.8M parameters, 211 MB, about 450 frames/s on an M4 Pro CPU.
* The network class is vendored (``utils/omnishotcut_model.py``), not the ``omnishotcut`` package
  (git only), because that package hard-codes ``.to("cuda")``, loads the checkpoint with
  ``weights_only=False``, builds its ResNet with ``pretrained=True`` (a download from
  download.pytorch.org on every first build), sets a global warnings filter when imported and
  calls the Hugging Face Hub just to count a download. None of that happens here.
* The weights, ``OmniShotCut_ckpt.pth`` of ``uva-cv-lab/OmniShotCut_v1.5``, are fetched once from
  the Hugging Face Hub at ``REVISION``, checked against ``SHA256`` before they are read, and read
  with ``torch.load(weights_only=True)`` allowing only ``argparse.Namespace`` (the checkpoint holds
  the training arguments, which are strings and numbers). The network is built from ``HYPER``
  here, not from the checkpoint's arguments, and a checkpoint whose arguments disagree is refused.
* ``auto`` means ``cuda`` when present, else ``mps`` (Apple silicon: 450 to 1,500 frames/s measured,
  against tens to a few hundred on cpu, with identical shots), else ``cpu``. A run that fails on
  a GPU device is repeated on ``cpu`` and says so, the failure is remembered for the rest of the
  process and the device's cached model is dropped.
* The windowing is the authors': 100-frame windows overlapping by 10, the window's opening shot
  skipped (the neighbouring window sees it as an interior boundary), each window keeping only the
  boundaries in its own share of the overlap, the last window padded with black. A boundary is the
  start of a shot, labelled by what that shot begins with. ``find_events`` turns the shots into
  events: a ``Hard_Cut`` is ``cut``, a ``Sudden_Jump`` is ``jump``, and a transition (a shot whose
  intra label is not ``General``) is one ``dissolve`` event with a ``transition`` name, its span
  and its middle as the frame; the ``Transition`` shot that follows it is where it ends, not a
  second event. ``confidence`` is the probability the network gave the chosen label of that boundary
  (the package throws it away); for a transition it is the smaller of the intra (which kind) and
  inter (that it is a transition source) probabilities.
* A range is run with up to ``LEAD`` frames before it and ``TAIL`` after it (clamped to the media),
  and only the events in the range are kept: a cut one or two frames into the range, or a range
  that starts inside a transition, are seen with their context. The context is one analysis
  window (100 frames), which is as far as the network sees a transition; with 10 frames a range
  starting or ending inside a transition of over 20 frames found it 0 to 3 times in 9 and with 100
  frames 9 in 9 (measured). A transition that sticks out of the range comes back clipped to it
  and ``partial``.
* A last window with fewer than 100 frames is padded by repeating its last frame (as TransNetV2
  does), not with black as the authors do: with black padding a cut in the file's last two frames
  was missed, and with repeats it is found (measured at 58 and 59 of a 60-frame file).
* One call takes at most ``MAX_FRAMES`` frames (10,000, about 370 MB decoded): the window loop needs
  the decoded frames in memory, so a longer file is asked for in ranges.

Install the optional extra: ``pip install 'cutmaster-ai[shots]'``. Nothing here imports torch until a
model is built, so the rest of the package and the offline tests never need it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from ..errors import InvalidAddress, ResolveError
from . import sam, transnet
from .lazy_numpy import np

__all__ = [
    "FILE",
    "HYPER",
    "MAX_FRAMES",
    "MODEL_ID",
    "REPO",
    "REVISION",
    "SHA256",
    "OmniShotCutUnavailable",
    "check_device",
    "detect_cuts",
    "find_events",
    "omnishotcut_status",
    "pick_device",
    "predict",
]

#: The register id (``utils.model_register``) of the model this module runs.
MODEL_ID = "omnishotcut-v1.5"
REPO = "uva-cv-lab/OmniShotCut_v1.5"
#: The checkpoint's commit on the Hub (2026-09-03) and the file's size and SHA-256 at it.
REVISION = "1bc678977ad48c65d57d600296d95f97c1be293f"
FILE = "OmniShotCut_ckpt.pth"
SIZE_BYTES = 211_261_519
SHA256 = "5bafe33d8d0dde16c6e24fc63dfc580da9d5731804d6e51e1fc8de21d4600999"
#: The network's hyper-parameters (the repository's ``config.json``), which build the model. The
#: checkpoint's own ``args`` must agree on every one of them.
HYPER: dict[str, Any] = {
    "backbone": "resnet18",
    "position_embedding": "sine",
    "hidden_dim": 576,
    "enc_layers": 3,
    "dec_layers": 6,
    "dim_feedforward": 2048,
    "nheads": 8,
    "dropout": 0.0,
    "pre_norm": False,
    "num_queries": 24,
    "num_intra_relation_classes": 10,
    "num_inter_relation_classes": 7,
    "process_height": 96,
    "process_width": 128,
    "max_process_window_length": 100,
}
#: Width and height the frames are decoded at.
INPUT = (HYPER["process_width"], HYPER["process_height"])
WINDOW = HYPER["max_process_window_length"]
OVERLAP = 10
#: Most frames one call takes. A decoded frame is 36.9 KB, so 10,000 frames are 370 MB; TransNetV2
#: takes 36,000 because its frames are 3.9 KB.
MAX_FRAMES = 10_000
#: Frames decoded before and after the asked range, so a boundary at its edge has context: one
#: analysis window, the longest stretch the network judges a transition over.
LEAD = TAIL = WINDOW
#: The oldest torch with ``torch.serialization.safe_globals``, which the safe load needs.
_MIN_TORCH = (2, 5)

# Label ids, from the repository's ``label_correspondence.py``.
_GENERAL, _PADDING_INTRA = 0, 8
_NEW_START, _HARD_CUT, _TRANSITION_SOURCE, _TRANSITION, _SUDDEN_JUMP, _PADDING_INTER = range(6)
#: Intra label id -> the name a transition event carries.
_TRANSITIONS = {1: "dissolve", 2: "wipe", 3: "push", 4: "slide", 5: "zoom", 6: "fade", 7: "doorway"}

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


#: What to do about a missing package, in the message itself (a tool may return only the message).
_INSTALL = (
    "run: pip install 'cutmaster-ai[shots]' (or pass model='transnetv2' if that is installed)"
)


class OmniShotCutUnavailable(ResolveError):
    """torch, torchvision or the OmniShotCut weights are missing, so OmniShotCut cannot run."""

    code = "OMNISHOTCUT_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[shots]' (torch, torchvision and "
        "huggingface-hub). The OmniShotCut weights (211 MB) download once from huggingface.co on "
        "first use; with model='transnetv2' nothing downloads."
    )


def _torch_too_old() -> bool:
    """True when torch is installed at a version below ``_MIN_TORCH`` (read from its metadata)."""
    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return False
    parts = tuple(int(n) for n in re.findall(r"\d+", version)[:2])
    return parts < _MIN_TORCH


def omnishotcut_status() -> dict:
    """What is installed, without importing torch: ``{available, missing, weights_cached}``.

    ``available`` means the packages are there (and torch is new enough for the safe load); the
    weights download on first use, so ``weights_cached`` says whether that first use will fetch
    211 MB.
    """
    names = ("torch", "torchvision", "numpy", "huggingface_hub")
    missing = [n.replace("_", "-") for n in names if importlib.util.find_spec(n) is None]
    if "torch" not in missing and _torch_too_old():
        missing.append("torch>=2.5")
    cached = False
    if "huggingface-hub" not in missing:
        try:
            from huggingface_hub import try_to_load_from_cache

            cache = sam._cache_dir()
            found = try_to_load_from_cache(
                REPO, FILE, revision=REVISION, **({"cache_dir": cache} if cache else {})
            )
            cached = isinstance(found, str)
        except Exception:  # noqa: BLE001 - a cache that cannot be read is a cache with nothing in it
            cached = False
    return {"available": not missing, "missing": missing, "weights_cached": cached}


def check_device(request: str = "auto") -> str:
    """The device name, lower-cased, refused unless auto, mps, cpu or cuda (and refused for cuda on
    a Mac, which has none). Imports nothing, so a tool can call it on its own thread without
    paying for torch."""
    request = (request or "auto").lower()
    if request not in ("auto", "mps", "cpu", "cuda"):
        raise InvalidAddress(f"device must be auto, mps, cpu or cuda, got {request!r}")
    if request == "cuda" and sys.platform == "darwin":
        raise InvalidAddress(
            "device 'cuda' is not available on a Mac (there is no CUDA on macOS); use auto, mps or cpu"
        )
    return request


def pick_device(request: str = "auto") -> str:
    """``cuda`` when torch has it, else ``mps`` (unless it failed earlier in this process), else
    ``cpu``; ``request`` may force ``mps`` or ``cpu``, or ``cuda`` when torch sees a CUDA device
    (refused otherwise)."""
    request = check_device(request)
    if request in ("mps", "cpu"):
        return request
    try:
        import torch
    except ImportError as exc:
        raise OmniShotCutUnavailable(f"torch is not installed ({exc}); {_INSTALL}") from exc
    has_cuda = torch.cuda.is_available()
    if request == "cuda" and not has_cuda:
        raise InvalidAddress(
            "device 'cuda' was asked for but torch sees no CUDA device; use auto or cpu"
        )
    if has_cuda:
        return "cuda"
    if "mps" not in _FAILED and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Model (the only torch code)
# ---------------------------------------------------------------------------

_MODELS: dict[str, Any] = {}
_LOAD_LOCK = threading.Lock()
_VERIFIED: set[tuple[str, int, int]] = set()
#: Devices a run failed on in this process: later runs on them go straight to cpu.
_FAILED: set[str] = set()


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: str) -> None:
    """Refuse a weights file whose SHA-256 is not ``SHA256``; the check runs once per process."""
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns)
    if key in _VERIFIED:
        return
    if _sha256(path) != SHA256:
        raise OmniShotCutUnavailable(
            f"{path} is not the OmniShotCut v1.5 weights at revision {REVISION[:7]} (SHA-256 "
            "mismatch); it was not read. Delete it so the right file downloads again, or pass "
            "model='transnetv2'"
        )
    _VERIFIED.add(key)


def _weights_path() -> str:
    """The cached weights file at the pinned revision, downloading it on first use."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise OmniShotCutUnavailable(f"{exc.name or exc} is not installed; {_INSTALL}") from exc
    cache = sam._cache_dir()
    try:
        return hf_hub_download(
            REPO, FILE, revision=REVISION, **({"cache_dir": cache} if cache else {})
        )
    except Exception as exc:  # noqa: BLE001 - offline, no disk, a blocked host: one typed error
        raise OmniShotCutUnavailable(
            f"could not get {REPO} (the first use downloads 211 MB from huggingface.co): "
            f"{type(exc).__name__}: {exc}. Connect to the internet and unset HF_HUB_OFFLINE, "
            "then run it once to download the weights, or pass model='transnetv2'"
        ) from exc


def _read_checkpoint(path: str) -> dict:
    """The checkpoint, read with ``weights_only=True``; only ``argparse.Namespace`` may be unpickled."""
    import torch

    with torch.serialization.safe_globals([argparse.Namespace]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "args" not in ckpt:
        raise OmniShotCutUnavailable("the OmniShotCut checkpoint has no 'model' and 'args'")
    args = vars(ckpt["args"])
    wrong = {k: (args.get(k), v) for k, v in HYPER.items() if args.get(k) != v}
    if wrong:
        raise OmniShotCutUnavailable(
            f"the checkpoint's arguments differ from the ones this module builds the network from "
            f"(name: found, expected): {wrong}; it was not loaded"
        )
    return ckpt


def _load_model(device: str):
    """The vendored network with the authors' weights on ``device``, built once per device.

    Building draws parameters from torch's default generator; the generator is put back, so a load
    changes no global state (seeds, deterministic mode, environment, warnings filters).
    """
    with _LOAD_LOCK:
        if device in _MODELS:
            return _MODELS[device]
        try:
            import torch

            from .omnishotcut_model import build_model
        except ImportError as exc:
            raise OmniShotCutUnavailable(f"{exc.name or exc} is not installed; {_INSTALL}") from exc
        path = _weights_path()
        _verify(path)
        ckpt = _read_checkpoint(path)
        with torch.random.fork_rng(devices=[]):
            model = build_model(HYPER)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval().to(torch.device(device))
        _MODELS[device] = model
        return model


def _infer_window(chunk, device: str):
    """One window, ``[WINDOW, 96, 128, 3]`` uint8, through the network: per query the intra label,
    the inter label, the end frame, and the probabilities of the inter and the intra label (the
    labels are ``argmax`` of the softmax without its last, no-object, class)."""
    import torch

    model = _load_model(device)
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(chunk)).to(torch.device(device))
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(_STD, device=x.device).view(1, 3, 1, 1)
        out = model(((x - mean) / std)[None])
        intra = out["intra_clip_logits"].softmax(-1)[0, :, :-1]
        inter = out["inter_clip_logits"].softmax(-1)[0, :, :-1]
        end = out["pred_shot_logits"].softmax(-1)[0, :, :-1]
        inter_idx, intra_idx = inter.argmax(-1), intra.argmax(-1)
        return (
            intra_idx.cpu().numpy(),
            inter_idx.cpu().numpy(),
            end.argmax(-1).cpu().numpy(),
            inter.gather(1, inter_idx[:, None])[:, 0].cpu().numpy(),
            intra.gather(1, intra_idx[:, None])[:, 0].cpu().numpy(),
        )


# ---------------------------------------------------------------------------
# Windowing and stitching (numpy only; the authors' algorithm)
# ---------------------------------------------------------------------------


def _windows(n: int, window: int = WINDOW, overlap: int = OVERLAP):
    """``(start, valid_start, valid_end, valid_len)`` for each window over ``n`` frames. Each window
    owns the boundaries in ``(valid_start, valid_end]``: the overlap is split in half between
    neighbours, the first window owns from 0 and the last to the end."""
    stride = window - overlap
    left = overlap // 2
    right = overlap - left
    start = 0
    while start < n:
        end = start + window
        yield (
            start,
            0 if start == 0 else start + left,
            n if end >= n else end - right,
            min(window, n - start),
        )
        if end >= n:
            break
        start += stride


def _window_segments(intra, inter, end, prob, intra_prob, valid_len: int) -> list[tuple]:
    """One window's queries as contiguous local ``(start, end, intra, inter, inter probability,
    intra probability)`` shots. A shot's labels are the network's for the shot that begins at
    ``start``. An empty or backwards query is skipped, and the walk stops where the window's real
    frames end."""
    segments: list[tuple] = []
    start = 0
    for q in range(len(intra)):
        stop = min(int(end[q]), valid_len)
        if start >= stop:
            continue
        segments.append(
            (start, stop, int(intra[q]), int(inter[q]), float(prob[q]), float(intra_prob[q]))
        )
        start = stop
        if stop >= valid_len:
            break
    return segments


def predict(
    frames, device: str, infer: Callable | None = None, progress: Callable | None = None
) -> list[dict]:
    """The shots of ``frames`` (``[n, 96, 128, 3]`` uint8), each ``{start, end, intra, inter,
    confidence, intra_confidence}``: ``end`` is exclusive and the shots tile ``0..n``. The first is
    the opening shot (``General``, ``New_Start``, no confidences); every other one carries the
    labels and the probabilities of the boundary that begins it. ``infer(chunk, device)`` replaces
    the network; ``progress(done, total, stage)`` is called after each window."""
    infer = infer or _infer_window
    n = len(frames)
    cuts: list[dict] = []
    windows = list(_windows(n))
    for done, (start, valid_start, valid_end, valid_len) in enumerate(windows, 1):
        chunk = frames[start : start + WINDOW]
        if len(chunk) < WINDOW:  # repeat the last frame (the authors pad with black)
            pad = np.repeat(chunk[-1:], WINDOW - len(chunk), axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        segments = _window_segments(*infer(chunk, device), valid_len)
        for seg in segments[1:]:  # the window's opening shot is its neighbour's boundary
            pos = start + seg[0]
            if valid_start < pos <= valid_end:
                cuts.append(
                    {
                        "pos": pos,
                        "intra": seg[2],
                        "inter": seg[3],
                        "confidence": seg[4],
                        "intra_confidence": seg[5],
                    }
                )
        if progress:
            progress(done, len(windows), "finding shots")
    return _stitch(cuts, n)


def _stitch(cuts: list[dict], n: int) -> list[dict]:
    """The shots that tile ``0..n`` from the boundaries, in order, one per position."""
    shots: list[dict] = []
    prev, label = 0, (_GENERAL, _NEW_START, None, None)
    for cut in sorted(cuts, key=lambda c: c["pos"]):
        pos = cut["pos"]
        if pos <= prev or pos >= n:  # a repeat of the last position, or outside the range
            continue
        shots.append(_shot(prev, pos, *label))
        prev = pos
        label = (cut["intra"], cut["inter"], cut["confidence"], cut["intra_confidence"])
    shots.append(_shot(prev, n, *label))
    return shots


def _shot(
    start: int,
    end: int,
    intra: int,
    inter: int,
    confidence: float | None,
    intra_confidence: float | None = None,
) -> dict:
    return {
        "start": start,
        "end": end,
        "intra": intra,
        "inter": inter,
        "confidence": confidence,
        "intra_confidence": confidence if intra_confidence is None else intra_confidence,
    }


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def find_events(
    shots: list[dict],
    n: int,
    threshold: float | None = None,
    *,
    lo: int = 0,
    hi: int | None = None,
    edge_start: bool = True,
    edge_end: bool = True,
) -> list[dict]:
    """Cuts, jump cuts and transitions from the shots of ``n`` frames, in frame order.

    Each event is ``{frame, confidence, kind}``: ``kind`` is ``cut`` (``Hard_Cut``), ``jump``
    (``Sudden_Jump``) or ``dissolve`` (any transition, with ``transition`` naming it and ``start``
    and ``end``, the first and last frame of it, ``frame`` the middle). Only the events in
    ``lo..hi`` (``hi`` exclusive, default ``n``) are kept, numbered from ``lo``: the frames outside
    are context the caller decoded. A transition that overlaps the range but starts or ends outside
    it is clipped to it and ``partial``. ``edge_start`` and ``edge_end`` say the ``n`` frames begin
    or end where the media does (nothing to see beyond): there a transition touching the edge is
    ``partial``, and so is a cut or jump under ``transnet._EDGE_CONFIDENCE`` within
    ``transnet._EDGE`` frames of it. A transition's ``confidence`` is the smaller of its inter and
    intra probabilities (is it a transition, and of this kind); the shot after a transition
    (``Transition``) and the opening shot are not events. ``threshold`` drops events under it.
    """
    hi = n if hi is None else hi
    slack = transnet._EDGE_SLACK
    events: list[dict] = []
    for shot in shots[1:]:
        intra, inter, start = shot["intra"], shot["inter"], shot["start"]
        if intra == _PADDING_INTRA or inter == _PADDING_INTER:
            continue
        confidence = float(shot["confidence"])
        if intra != _GENERAL:  # the transition itself: from start to where the next shot begins
            last = shot["end"] - 1
            if last < lo or start >= hi:
                continue
            confidence = min(confidence, float(shot["intra_confidence"]))
            clipped = start < lo or last >= hi
            first_in, last_in = max(start, lo), min(last, hi - 1)
            event = {
                "frame": (first_in + last_in) // 2 - lo,
                "confidence": round(confidence, 3),
                "kind": "dissolve",
                "transition": _TRANSITIONS.get(intra, "dissolve"),
                "start": first_in - lo,
                "end": last_in - lo,
            }
            if clipped or (edge_start and start <= slack) or (edge_end and last >= n - 1 - slack):
                event["partial"] = True
        elif inter in (_HARD_CUT, _SUDDEN_JUMP):
            if not lo <= start < hi:
                continue
            event = {
                "frame": start - lo,
                "confidence": round(confidence, 3),
                "kind": "cut" if inter == _HARD_CUT else "jump",
            }
            near_edge = (edge_start and start <= transnet._EDGE) or (
                edge_end and start >= n - transnet._EDGE
            )
            if event["confidence"] < transnet._EDGE_CONFIDENCE and near_edge:
                event["partial"] = True
        else:  # Transition (where a transition ends), Transition_Source of nothing, New_Start
            continue
        if threshold is None or event["confidence"] >= threshold:
            events.append(event)
    return events


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------


def detect_cuts(
    path: str,
    first: int = 0,
    count: int | None = None,
    *,
    threshold: float | None = None,
    device: str = "auto",
    info: dict | None = None,
    predictor: Callable[[Any, str], list[dict]] | None = None,
    progress: Callable[[int, int, str | None], None] | None = None,
) -> dict:
    """Cuts, jump cuts and transitions in ``count`` frames of ``path`` from file frame ``first``.

    The same call and result as ``transnet.detect_cuts`` plus ``model`` (the register id), and
    ``threshold`` None = keep every event the network chose. Up to ``LEAD`` frames before the range
    and ``TAIL`` after it are decoded and run too, so an event at the edge has context; the events
    returned are the ones in the range, numbered from ``first``. ``predictor(frames, device)``
    replaces the network and returns the shots ``predict`` would for those frames.
    ``progress(done, total, stage)`` is told how far it is (``jobs.report_progress`` in a job).
    """
    if threshold is not None:
        transnet.check_threshold(threshold)
    info, too_long = transnet.check_media(path, first, count, info, MAX_FRAMES)
    if predictor is None:
        status = omnishotcut_status()
        if not status["available"]:
            raise OmniShotCutUnavailable(f"missing: {', '.join(status['missing'])}; {_INSTALL}")
    used = pick_device(device) if predictor is None else device
    notes: list[str] = []
    if used in _FAILED:
        notes.append(f"{used} failed earlier in this session; ran on cpu")
        used = "cpu"
    elif used == "cpu" and "mps" in _FAILED and (device or "auto").lower() == "auto":
        notes.append("mps failed earlier in this session; ran on cpu")

    total = info["frames"]
    lead = min(first, LEAD)
    if count is None:
        want, tail = None, 0
    else:
        room = 0 if total is None else max(0, total - first - count)
        tail = min(TAIL, room)
        want = lead + count + tail

    started = time.monotonic()
    frames = transnet.decode_range(
        path, first - lead, want, info, cap=MAX_FRAMES + lead + 1, size=INPUT
    )
    if count is None and len(frames) - lead > MAX_FRAMES:
        raise InvalidAddress(
            f"the file runs past {MAX_FRAMES} frames from frame {first}, {too_long}"
        )
    in_range = len(frames) - lead if count is None else min(count, len(frames) - lead)
    if in_range < 2:
        raise InvalidAddress("a range needs at least 2 frames to have a cut in it")
    decoded = time.monotonic()

    def run(device_: str):
        if predictor is not None:
            return predictor(frames, device_)
        if progress:
            cached = omnishotcut_status()["weights_cached"]
            progress(0, 0, "loading the model" if cached else "downloading the weights (211 MB)")
        _load_model(device_)
        return predict(frames, device_, progress=progress)

    try:
        shots = run(used)
    except Exception as exc:
        if used == "cpu" or predictor is not None or isinstance(exc, ResolveError):
            raise
        notes.append(f"the run on {used} failed ({type(exc).__name__}: {exc}); repeated on cpu")
        _FAILED.add(used)
        with _LOAD_LOCK:
            _MODELS.pop(used, None)
        used = "cpu"
        shots = run(used)
    done = time.monotonic()
    # the span ends at the media's end when nothing was left to decode after the range
    edge_end = count is None or tail < TAIL
    return {
        "cuts": find_events(
            shots,
            len(frames),
            threshold,
            lo=lead,
            hi=lead + in_range,
            edge_start=first - lead == 0,
            edge_end=edge_end,
        ),
        "frames": int(in_range),
        "fps": info["fps"],
        "device": used,
        "model": MODEL_ID,
        "seconds": {
            "decode": round(decoded - started, 2),
            "model": round(done - decoded, 2),
        },
        "notes": notes,
    }
