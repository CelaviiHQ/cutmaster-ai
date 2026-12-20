"""SAM 3 (Meta, SAM License) as a choice beside SAM 2.1: words to tracked masks, every instance (#7).

``cutmaster_segment_object(model="sam3")`` runs here instead of ``utils.sam``. SAM 3 finds the
objects itself from a phrase ("person", "the red car"), segments each one and tracks it with a
stable id, so the detector step (OWLv2) is not used. Box and point objects run on SAM 3's tracker
model, the same prompt API as SAM 2.1.

Safety rules this module keeps (a test holds each one):

* **No network during a run.** The weights are downloaded by ``cutmaster-ai models fetch sam3``,
  never inside a tool call: the loaders get ``local_files_only=True`` and a pinned ``revision``, and
  ``preflight`` refuses, with the exact steps, when the snapshot is not in the cache.
* **No hidden binary.** transformers 5 downloads a compiled kernel (``kernels-community/cv-utils``)
  from the Hub on first use of the video model and, offline, silently skips non-maximum suppression
  and hole filling. ``install_cv_utils_stand_in`` replaces it with ~30 lines of numpy/scipy before
  the first forward pass, so nothing is fetched and the post-processing runs on every device.
* **No remote code, no pickle.** ``use_safetensors=True``, ``trust_remote_code`` is never passed,
  Meta's own ``sam3.pt`` checkpoint is never loaded (and ``models fetch`` skips it).
* **The Hugging Face token is never read here**: ``huggingface_hub`` reads it itself when
  ``models fetch`` runs. Every error text goes through ``model_fetch.scrub_secrets``.
* bf16 on Apple ``mps`` and CUDA, fp32 on the CPU; a failed bf16 run is repeated in fp32 and says so.

Nothing here imports torch until a predictor is built, so the offline tests need no model.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..errors import InvalidAddress, ResolveError
from . import jobs, model_advice, model_fetch, model_lock, model_register, sam
from .lazy_numpy import np

__all__ = [
    "LICENCE",
    "LICENCE_NOTE",
    "MAX_OBJECTS",
    "MODEL_ID",
    "REGISTER_ID",
    "REVISION",
    "RUN_LOCK",
    "LazyMasks",
    "Sam3Gated",
    "Sam3Run",
    "Sam3Unavailable",
    "Track",
    "check_frame_cap",
    "check_instances",
    "estimate_gpu_gb",
    "estimate_seconds",
    "expected_device",
    "gpu_budget_gb",
    "install_cv_utils_stand_in",
    "max_frames",
    "max_instances",
    "preflight",
    "sam3_status",
    "segment_video_sam3",
]

REGISTER_ID = "sam3"
MODEL_ID = "facebook/sam3"
#: ``facebook/sam3`` as of 2025-11-20, the commit every number in the register was measured on.
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
LICENCE = "SAM License"
LICENCE_NOTE = (
    "SAM 3 is under Meta's SAM License: commercial use is allowed; redistribution must carry the "
    "licence; no military, weapons, ITAR or espionage use. CutMaster does not ship the weights; "
    "you downloaded them from Hugging Face after accepting Meta's terms."
)
#: Most instances kept per run: the rest are dropped with a warning (a crowd is slow and memory heavy).
MAX_OBJECTS = 16
#: SAM 3's native size; frames decoded larger cost decode time and memory, not detail.
NATIVE_SIZE = 1008
#: Seconds a frame on Apple mps at 1008 px, bf16: a base plus a share per tracked INSTANCE (not per
#: phrase: "person" can be one person or twenty-five). Fitted to what was measured on an M4 Pro
#: (2 instances 2.0 s, 4 instances 4.9 s, 8 instances 5.5 s, 25 instances 9.7 s a frame): the
#: line is 2.7 + 0.28 an instance, rounded up so an estimate errs long.
_BASE_S, _PER_INSTANCE_S = 2.8, 0.3
#: How many instances a phrase is assumed to find when the count is not known yet (it is known only
#: once SAM 3 has looked), for the estimate in the start response. The result's ``estimate_range_s``
#: gives one instance and a crowd (``CROWD_INSTANCES``) either side.
TYPICAL_INSTANCES, CROWD_INSTANCES = 8, 25
#: Peak GPU memory in GB, fitted to what was measured on an M4 Pro in bf16 (2 instances over 24
#: frames 3.2 GB, 10 over 30 5.1, 9 over 60 7.1, 8 over 60 7.7, 25 over 120 16.6; every point within
#: 0.6 GB), plus 0.6 GB on the constant so it errs high: base + per instance + per frame. The frame
#: term is real: memory grows with the range, not only with the crowd.
_MEM_BASE_GB, _MEM_PER_INSTANCE_GB, _MEM_PER_FRAME_GB = 0.9, 0.21, 0.092
#: The share of a machine's memory a SAM 3 run may plan to use (Resolve and the system need the rest):
#: unified memory or RAM on Apple silicon and the CPU, video memory on CUDA.
_MEMORY_SHARE, _VRAM_SHARE = 0.4, 0.8
#: The longest range ever accepted: the longest one measured (120 frames, 25 people, 19 minutes).
MAX_FRAMES = 120
RUN_LOCK = (
    model_lock.RUN_LOCK
)  # one heavy local model at a time (shared with any job that adopts it)
#: What a failed bf16 or mps attempt is retried for: a dtype or operator the device lacks, or memory.
_RETRYABLE = (RuntimeError, NotImplementedError, MemoryError)


class Sam3Unavailable(ResolveError):
    """torch, transformers 5 or scipy is missing, so SAM 3 cannot run."""

    code = "SAM3_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[sam3]' (transformers >= 5.0, "
        "scipy, torch). SAM 2.1 (model='small') needs only [sam]."
    )


class Sam3Gated(ResolveError):
    """The SAM 3 weights are not on this machine: the user has not accepted Meta's terms or logged in."""

    code = "SAM3_GATED"
    category = "not_applied"
    remediation = (
        "SAM 3's weights are gated. 1) Open https://huggingface.co/facebook/sam3 while signed in "
        "and accept Meta's terms. 2) Run `hf auth login` on this machine (or set HF_TOKEN). "
        "3) Run `cutmaster-ai models fetch sam3` (about 3.4 GB, once). Then run this again."
    )


# ---------------------------------------------------------------------------
# What is installed and cached (no network, no torch import)
# ---------------------------------------------------------------------------


def _version_tuple(text: str) -> tuple[int, ...]:
    out = []
    for part in text.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def _cached() -> bool:
    """True when every file the loader needs is in the cache at the pinned revision (disk only)."""
    return not model_fetch.missing_files(model_register.get_model(REGISTER_ID))


def _requirements():
    from . import machine

    return machine.EXTRA_REQUIREMENTS["sam3"]


def sam3_status() -> dict:
    """``{available, missing, cached, gated}`` without importing torch or touching the network."""
    spec = model_register.get_model(REGISTER_ID)
    wanted = ("torch", "torchvision", "transformers", "PIL", "scipy", "huggingface_hub")
    missing = [name for name in wanted if importlib.util.find_spec(name) is None]
    from importlib import metadata

    for module, dist, floor in _requirements():
        if module not in ("transformers", "huggingface_hub") or module in missing or not floor:
            continue
        try:
            have = metadata.version(dist)
        except Exception:  # noqa: BLE001 - an unreadable version is not a missing package
            continue
        if _version_tuple(have) < _version_tuple(floor):
            missing.append(f"{dist}>={floor} (found {have})")
    return {
        "available": not missing,
        "missing": missing,
        "cached": "huggingface_hub" not in missing and _cached(),
        "gated": bool(spec and spec.gated),
    }


_PROFILE: list = []


def machine_profile():
    """This machine's profile, read once per process (the seam the tests replace). No torch import."""
    if not _PROFILE:
        from . import machine

        _PROFILE.append(machine.detect_profile())
    return _PROFILE[0]


def preflight(profile=None) -> list[str]:
    """Refuse a run SAM 3 cannot do, return the warnings of one it can. Order: install, machine, weights.

    * ``Sam3Unavailable``: the extra is not installed.
    * ``InvalidAddress``: a ``light`` machine (the register verdict is ``avoid``): SAM 3 needs about
      5 GB of GPU memory for one object and 7 to 12.5 GB for a crowd, beside Resolve.
    * ``Sam3Gated``: the weights are not (all) in the cache; the error says how to get them.
    A ``standard`` machine is allowed, with a warning.
    """
    status = sam3_status()
    if not status["available"]:
        raise Sam3Unavailable(f"missing: {', '.join(status['missing'])}")
    spec = model_register.get_model(REGISTER_ID)
    verdict = model_advice.verdict_for(profile or machine_profile(), spec)
    if verdict["verdict"] == "avoid":
        raise InvalidAddress(
            f"{verdict['reason']} Use model='small' with the same text (SAM 2.1 plus OWLv2), or run "
            "SAM 3 on a machine with more memory."
        )
    if not status["cached"]:
        raise Sam3Gated(
            "the SAM 3 weights are not (all) on this machine. " + model_fetch.gated_help(spec)
        )
    return [verdict["reason"]] if verdict["verdict"] == "warn" else []


def expected_device(request: str = "auto", profile=None) -> str | None:
    """The device a run will use, from the machine profile: no torch import, so it is safe on the
    request thread (``sam.pick_device`` imports torch)."""
    if request in ("mps", "cuda", "cpu"):
        return request
    return model_advice.verdict_for(
        profile or machine_profile(), model_register.get_model(REGISTER_ID)
    )["device"]


def estimate_seconds(frames: int, instances: int, device: str | None) -> float | None:
    """About how long a run takes for ``instances`` tracked instances: only Apple ``mps`` was
    measured, so other devices give None."""
    if device != "mps":
        return None
    return round(frames * (_BASE_S + _PER_INSTANCE_S * max(1, instances)), 1)


def estimate_gpu_gb(instances: int, frames: int) -> float:
    """Peak GPU memory in GB for ``instances`` tracked over ``frames`` (bf16, 1008 px): see the fit above."""
    return round(
        _MEM_BASE_GB + _MEM_PER_INSTANCE_GB * max(1, instances) + _MEM_PER_FRAME_GB * frames, 1
    )


def gpu_budget_gb(profile=None) -> float:
    """The memory a run may plan to use here: 40% of unified memory or RAM, 80% of CUDA video memory.
    A machine whose memory could not be read is treated as the smallest standard one (16 GB)."""
    profile = profile or machine_profile()
    if profile.device == "cuda" and (profile.gpu_memory_gb or 0) > 0:
        return round(profile.gpu_memory_gb * _VRAM_SHARE, 1)
    return round((profile.ram_total_gb or 16.0) * _MEMORY_SHARE, 1)


def max_frames(instances: int, profile=None) -> int:
    """The longest range whose estimated peak for ``instances`` fits the budget (0 when none does)."""
    room = gpu_budget_gb(profile) - _MEM_BASE_GB - _MEM_PER_INSTANCE_GB * max(1, instances)
    return max(0, min(MAX_FRAMES, int(room / _MEM_PER_FRAME_GB)))


def max_instances(frames: int, profile=None) -> int:
    """The most instances a ``frames``-frame range can track within the budget (0 when none)."""
    room = gpu_budget_gb(profile) - _MEM_BASE_GB - _MEM_PER_FRAME_GB * frames
    return max(0, int(room / _MEM_PER_INSTANCE_GB))


def check_frame_cap(count: int, profile=None) -> None:
    """Refuse a range that would not fit this machine even for one instance, with the way round it."""
    profile = profile or machine_profile()
    cap = max_frames(1, profile)
    if count > cap:
        raise InvalidAddress(
            f"{count} frames is over the {cap}-frame limit for SAM 3 on this machine "
            f"({profile.ram_total_gb:g} GB: a run may plan on about {gpu_budget_gb(profile):g} GB, "
            f"and it needs about {estimate_gpu_gb(1, count):g} GB for one instance over {count} "
            "frames, more for a crowd). Narrow first_frame and last_frame, or use model='small' "
            "with the same text."
        )


def check_instances(instances: int, frames: int, profile=None) -> None:
    """Stop a run that found more instances than its range can hold: raised from inside the run as soon
    as the count is known, so the machine is not pushed into swap."""
    limit = max_instances(frames, profile)
    if instances > limit:
        raise InvalidAddress(
            f"SAM 3 is tracking {instances} instances over {frames} frames, which needs about "
            f"{estimate_gpu_gb(instances, frames):g} GB; a run here may plan on "
            f"{gpu_budget_gb(profile):g} GB (room for {limit} instances at this length, or "
            f"{max_frames(instances, profile)} frames at this many). The run was stopped. Narrow "
            "first_frame and last_frame."
        )


# ---------------------------------------------------------------------------
# The replacement for kernels-community/cv-utils
# ---------------------------------------------------------------------------


class _CvUtils:
    """NMS and connected components with the call shapes ``modeling_sam3_video`` expects.

    The Hub kernel they replace is compiled code downloaded at run time. These are plain numpy and
    scipy on the CPU: the inputs are a few hundred detections and 288 px masks, so speed is moot.
    """

    @staticmethod
    def generic_nms(ious, probs, iou_threshold, use_iou_matrix=True):
        """Indices (long tensor, on ``probs``' device) kept by greedy NMS in descending probability."""
        import torch

        n = int(probs.shape[0])
        order = np.argsort(-probs.detach().float().cpu().numpy(), kind="stable")
        overlap = ious.detach().float().cpu().numpy()
        dead = np.zeros(n, dtype=bool)
        keep: list[int] = []
        for i in order.tolist():
            if dead[i]:
                continue
            keep.append(i)
            dead |= overlap[i] > iou_threshold
        return torch.tensor(keep, dtype=torch.long, device=probs.device)

    @staticmethod
    def cc_2d(mask, get_counts=True):
        """``(labels, counts)`` int32, same shape as ``mask`` (``N, 1, H, W``): a component's label,
        and the pixel count of the component each pixel is in (0 on background). 8-connected, as
        ``skimage.measure.label`` does by default for 2-D (the CPU path of Meta's own code)."""
        import torch
        from scipy import ndimage

        data = mask.detach().cpu().numpy() > 0
        labels = np.zeros(data.shape, dtype=np.int32)
        counts = np.zeros(data.shape, dtype=np.int32)
        structure = np.ones((3, 3), dtype=bool)
        for idx in np.ndindex(*data.shape[:-2]):
            lab, _n = ndimage.label(data[idx], structure=structure)
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            labels[idx] = lab
            counts[idx] = sizes[lab]
        return torch.from_numpy(labels).to(mask.device), torch.from_numpy(counts).to(mask.device)


def _no_hub_kernel(*_args, **_kwargs):
    raise RuntimeError("CutMaster does not download kernels from the Hugging Face Hub")


def install_cv_utils_stand_in() -> bool:
    """Put ``_CvUtils`` where transformers looks for the Hub kernel. True when it was installed.

    ``_load_cv_utils_kernel_once`` returns at once when ``cv_utils_kernel`` is already set, so the
    ``get_kernel`` download is never reached; ``get_kernel`` itself is also replaced by a refusal, so
    a future code path that calls it fails loudly instead of fetching a binary. A transformers that
    no longer has the attribute is left alone (it is not the version this was written for).
    """
    try:
        module = importlib.import_module("transformers.models.sam3_video.modeling_sam3_video")
    except ImportError:
        return False
    if not hasattr(module, "cv_utils_kernel"):
        return False
    module.cv_utils_kernel = _CvUtils()
    if hasattr(module, "get_kernel"):
        module.get_kernel = _no_hub_kernel
    return True


# ---------------------------------------------------------------------------
# Predictor (the only torch code)
# ---------------------------------------------------------------------------


def _release(device: str | None) -> None:
    """Free what a finished or failed attempt held: collect garbage, then empty the device's cache."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class Track:
    """One tracked instance: a phrase's object id, where it was seen, and its low-res mask logits."""

    obj_id: int
    prompt: str
    logits: dict = field(default_factory=dict)  # frame -> float16 (h, w) logits, low resolution
    scores: dict = field(default_factory=dict)  # frame -> detection score
    best_box: tuple | None = None  # xyxy in decoded pixels, on the best-scoring frame
    _best: float = -1.0

    @property
    def first(self) -> int:
        return min(self.logits)

    @property
    def last(self) -> int:
        return max(self.logits)

    @property
    def mean_score(self) -> float:
        return sum(self.scores.values()) / len(self.scores) if self.scores else 0.0

    def see(self, frame: int, logit, score: float, box) -> None:
        self.logits[frame] = logit
        self.scores[frame] = score
        if score > self._best:
            self._best = score
            self.best_box = tuple(float(v) for v in box)


class LazyMasks:
    """A track's soft masks as a read-only sequence, computed from the low-res logits when asked.

    ``masks[i]`` is a float32 0..1 array at the decoded size; ``at(i, w, h)`` goes straight to the
    size a matte is written at (``sam.iter_matte_frames`` uses it), so a 300-frame crowd keeps
    16 x 300 small float16 arrays instead of that many full-size float32 ones. A frame the instance is
    absent from is all zero.
    """

    def __init__(self, logits: dict, count: int, size: tuple[int, int]):
        self._logits, self._count, self._size = logits, count, size

    def __len__(self) -> int:
        return self._count

    def at(self, i: int, width: int, height: int):
        logit = self._logits.get(i)
        if logit is None:
            return np.zeros((height, width), dtype=np.float32)
        up = sam.upscale_mask(logit.astype(np.float32), width, height)
        return (1.0 / (1.0 + np.exp(-np.clip(up, -30.0, 30.0)))).astype(np.float32)

    def __getitem__(self, i: int):
        if not -self._count <= i < self._count:
            raise IndexError(i)
        return self.at(i % self._count, *self._size)

    def __iter__(self):
        for i in range(self._count):
            yield self[i]

    def areas(self) -> list[float]:
        """The share of the frame each frame's mask covers (logit above 0), read at low resolution."""
        out = []
        for i in range(self._count):
            logit = self._logits.get(i)
            out.append(0.0 if logit is None else float((logit > 0).mean()))
        return out


class Sam3Predictor:
    """SAM 3 through transformers: ``segment_text`` (every instance of a phrase) and ``segment_prompts``.

    The text model and the tracker model are never in memory together: ``segment_prompts`` frees the
    text model first (the text pass always runs first). Weights load lazily so a failure of
    ``.to(device, dtype)`` reaches the caller's retry as the error it is, not as an install problem.
    """

    def __init__(self, device: str, dtype: str):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
        except ImportError as exc:
            raise Sam3Unavailable(f"{exc.name or exc} is not installed") from exc
        self.torch, self.device, self.dtype_name = torch, device, dtype
        self.dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        # before any forward pass, on every path; the answer is reported, not assumed
        self.stand_in = install_cv_utils_stand_in()
        self.postprocess = (
            "cutmaster-stand-in" if self.stand_in else "none (transformers skips NMS)"
        )
        self._kwargs = {"revision": REVISION, "local_files_only": True}
        cache = sam._cache_dir()
        if cache:
            self._kwargs["cache_dir"] = cache
        self.processor = self.model = None
        self._tracker = None
        self._session = self._session_key = None
        #: Called with the number of instances seen so far after each frame; raises to stop a run
        #: that found more than its range can hold (set by ``_run_once``).
        self.guard = None

    def _ensure_text(self) -> None:
        if self.model is not None:
            return
        try:
            from transformers import Sam3VideoModel, Sam3VideoProcessor

            self.processor = Sam3VideoProcessor.from_pretrained(MODEL_ID, **self._kwargs)
            model = Sam3VideoModel.from_pretrained(
                MODEL_ID, use_safetensors=True, use_kernels=False, **self._kwargs
            )
        except Exception as exc:  # noqa: BLE001
            raise _map_load_error(exc) from None
        self.model = model.to(self.device, dtype=self.dtype).eval()  # a failure here is a retry

    def _free_text(self) -> None:
        self.model = self.processor = None
        _release(self.device)

    def _ensure_tracker(self) -> None:
        if self._tracker is not None:
            return
        self._free_text()
        try:
            from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor

            processor = Sam3TrackerVideoProcessor.from_pretrained(MODEL_ID, **self._kwargs)
            model = Sam3TrackerVideoModel.from_pretrained(
                MODEL_ID, use_safetensors=True, use_kernels=False, **self._kwargs
            )
        except Exception as exc:  # noqa: BLE001
            raise _map_load_error(exc) from None
        self._tracker = (processor, model.to(self.device, dtype=self.dtype).eval())

    def segment_text(self, frames, phrases: list[str], progress=None) -> dict[int, Track]:
        """Track every instance of each phrase over ``frames``: ``{object id: Track}``."""
        self._ensure_text()
        torch, proc_, model = self.torch, self.processor, self.model
        sess = proc_.init_video_session(
            video=list(frames),
            inference_device=self.device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=self.dtype,
        )
        proc_.add_text_prompt(sess, phrases)
        tracks: dict[int, Track] = {}
        with torch.inference_mode():
            for out in model.propagate_in_video_iterator(inference_session=sess):
                post = proc_.postprocess_outputs(sess, out)
                ids = [int(i) for i in post["object_ids"].tolist()]
                scores = post["scores"].float().tolist()
                boxes = post["boxes"].float().tolist()
                owner = {oid: p for p, oids in post["prompt_to_obj_ids"].items() for oid in oids}
                for oid, score, box in zip(ids, scores, boxes, strict=True):
                    track = tracks.setdefault(oid, Track(oid, owner[oid]))
                    logit = out.obj_id_to_mask[oid][0].float().cpu().numpy().astype(np.float16)
                    track.see(out.frame_idx, logit, float(score), box)
                if self.guard:
                    self.guard(len(tracks))
                if progress:
                    progress(out.frame_idx + 1, len(frames))
        return tracks

    def _tracker_session(self, frames):
        """One preprocessed session per range, reset between objects and directions."""
        proc_, _model = self._tracker
        if self._session_key is not frames:
            self._session = proc_.init_video_session(
                video=list(frames),
                inference_device=self.device,
                processing_device="cpu",
                video_storage_device="cpu",
                dtype=self.dtype,
            )
            self._session_key = frames
        return self._session

    def segment_prompts(self, frames, ref, points, labels, box) -> dict:
        """One box or point object on SAM 3's tracker model: ``{frame: float32 0..1 mask}``."""
        self._ensure_tracker()
        torch = self.torch
        proc_, model = self._tracker
        sess = self._tracker_session(frames)
        out: dict = {}
        with torch.inference_mode():
            for reverse in (False, True):
                sess.reset_inference_session()
                kw = {"inference_session": sess, "frame_idx": ref, "obj_ids": 1}
                if points:
                    kw["input_points"] = [[points]]
                    kw["input_labels"] = [[labels]]
                if box is not None:
                    kw["input_boxes"] = [[list(box)]]
                proc_.add_inputs_to_inference_session(**kw)
                model(inference_session=sess, frame_idx=ref)
                for o in model.propagate_in_video_iterator(
                    sess, start_frame_idx=ref, reverse=reverse
                ):
                    m = proc_.post_process_masks(
                        [o.pred_masks],
                        original_sizes=[[sess.video_height, sess.video_width]],
                        binarize=False,
                    )[0]
                    out[o.frame_idx] = (
                        torch.sigmoid(m[0, 0].float()).cpu().numpy().astype(np.float32)
                    )
        return out

    def close(self) -> None:
        self.model = self.processor = self._tracker = None
        self._session = self._session_key = None
        _release(self.device)


def load_predictor(device: str, dtype: str) -> Sam3Predictor:
    """Build the real predictor. Tests replace this to run without torch."""
    return Sam3Predictor(device, dtype)


def default_dtype(device: str) -> str:
    """bf16 on mps and cuda (1.65x faster and 43% less memory on mps, measured), fp32 on the CPU."""
    return "bf16" if device in ("mps", "cuda") else "fp32"


def _map_load_error(exc: BaseException) -> ResolveError:
    """A loader failure as a typed error with no secret in it."""
    if isinstance(exc, ResolveError):
        return exc
    if model_fetch.is_gate_error(exc):
        return Sam3Gated(
            "Hugging Face refused the SAM 3 weights. "
            + model_fetch.gated_help(model_register.get_model(REGISTER_ID))
        )
    return Sam3Unavailable(
        f"could not load SAM 3 from the cache: {type(exc).__name__}: "
        f"{model_fetch.scrub_secrets(str(exc))[:300]}"
    )


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass
class Sam3Run:
    """What ``segment_video_sam3`` found, on top of a ``sam.Segmentation`` the writers already take."""

    segmentation: sam.Segmentation
    dtype: str
    #: text object name -> rows, one per tracked instance, best first (the order they were named in)
    found: dict[str, list[dict]]
    #: matte name -> the track it came from (text objects only)
    tracks: dict[str, Track]
    warnings: list[str]
    labels: dict[str, str]  # matte name -> label to draw on the debug sheet
    postprocess: str = "cutmaster-stand-in"
    wait_seconds: float = 0.0  # time spent waiting for another heavy model run to finish


def _row(track: Track, scale: tuple[float, float], used: bool, offset: int) -> dict:
    """One instance for the result: frames are offsets in the item, like every other frame number."""
    sx, sy = scale
    box = track.best_box
    return {
        "object_id": track.obj_id,
        "first_frame": track.first + offset,
        "last_frame": track.last + offset,
        "frames": len(track.logits),
        "mean_score": round(track.mean_score, 3),
        "best_box": None
        if box is None
        else [
            round(box[0] / sx, 1),
            round(box[1] / sy, 1),
            round(box[2] / sx, 1),
            round(box[3] / sy, 1),
        ],
        "used": used,
    }


def _apply_non_overlap(tracks: dict[int, Track]) -> None:
    """Where two instances of one phrase both claim a pixel, only the stronger keeps it.

    Per frame and per phrase the logit maps are compared: the loser's logit is pushed below the
    winner's (``min(loser, -max(winner, 0))``), so the edge stays smooth and the two mattes do not
    both cover the overlap. Works on the low-resolution logits, in place.
    """
    by_prompt: dict[str, list[Track]] = {}
    for t in tracks.values():
        by_prompt.setdefault(t.prompt, []).append(t)
    for group in by_prompt.values():
        if len(group) < 2:
            continue
        frames = sorted({f for t in group for f in t.logits})
        for f in frames:
            present = [t for t in group if f in t.logits]
            if len(present) < 2 or len({t.logits[f].shape for t in present}) != 1:
                continue
            stack = np.stack([t.logits[f].astype(np.float32) for t in present])
            top = stack.max(axis=0)
            win = stack.argmax(axis=0)
            for j, t in enumerate(present):
                lg = stack[j]
                t.logits[f] = np.where(win == j, lg, np.minimum(lg, -np.maximum(top, 0.0))).astype(
                    np.float16
                )


def _select(
    tracks: dict[int, Track], texts: list[tuple[str, str]], matches: str
) -> tuple[dict[str, Track], dict[str, list[Track]], list[str]]:
    """Name the tracks: ``({matte name: track}, {object name: tracks best first}, warnings)``."""
    warnings: list[str] = []
    named: dict[str, Track] = {}
    ranked_by: dict[str, list[Track]] = {}
    for name, phrase in texts:
        mine = [t for t in tracks.values() if t.prompt == phrase]
        ranked = sorted(mine, key=lambda t: t.mean_score * len(t.logits), reverse=True)
        ranked_by[name] = ranked
        if not ranked:
            continue
        if matches == "best":
            named[name] = ranked[0]
            continue
        order = sorted(ranked[:MAX_OBJECTS], key=lambda t: (t.first, -t.mean_score))
        if len(ranked) > MAX_OBJECTS:
            warnings.append(
                f"{name}: SAM 3 tracked {len(ranked)} instances of {phrase!r}; the {MAX_OBJECTS} "
                "most visible got a matte and the rest were dropped"
            )
        if len(order) == 1:
            named[name] = order[0]
        else:
            for i, t in enumerate(order, 1):
                named[f"{name}-{i}"] = t
    return named, ranked_by, warnings


def _attempts(device: str) -> list[tuple[str, str]]:
    """``(device, dtype)`` in the order to try: bf16, then fp32 on the same device, then the CPU."""
    first = default_dtype(device)
    plan = [(device, first)]
    if first == "bf16":
        plan.append((device, "fp32"))
    if device == "mps":
        plan.append(("cpu", "fp32"))
    return plan


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def _run_once(device, dtype, frames, texts, prompts, progress):
    predictor = None
    try:
        try:
            predictor = load_predictor(device, dtype)
        except Exception as exc:  # noqa: BLE001
            raise _map_load_error(exc) from None
        predictor.guard = lambda instances: check_instances(instances, len(frames))
        phrases = [phrase for _name, phrase in texts]
        seconds: dict[str, float] = {}
        tracks: dict[int, Track] = {}
        if phrases:
            t0 = time.monotonic()
            tracks = predictor.segment_text(frames, phrases, progress)
            seconds["text"] = round(time.monotonic() - t0, 3)
        boxed: dict[str, list] = {}
        for obj in prompts:
            t0 = time.monotonic()
            pts = [[p[0], p[1]] for p in obj.points]
            found = predictor.segment_prompts(
                frames, obj.frame, pts, [p[2] for p in obj.points], obj.box
            )
            missing = [i for i in range(len(frames)) if i not in found]
            if missing:
                raise ResolveError(
                    f"SAM 3 returned no mask for {len(missing)} frame(s) of {obj.name!r} "
                    f"(first: {missing[0]})"
                )
            boxed[obj.name] = [found[i] for i in range(len(frames))]
            seconds[obj.name] = round(time.monotonic() - t0, 3)
        return tracks, boxed, seconds, getattr(predictor, "postprocess", "cutmaster-stand-in")
    finally:
        if predictor is not None:
            predictor.close()


def segment_video_sam3(
    path: str,
    first_frame: int,
    count: int,
    texts: list[tuple[str, str]],
    prompts: list[sam.ObjectPrompt],
    *,
    matches: str = "best",
    device: str = "auto",
    max_dimension: int = NATIVE_SIZE,
    frame_offset: int = 0,
    progress: Callable[[int, int], None] | None = jobs.report_progress,
) -> Sam3Run:
    """Decode ``count`` frames from file frame ``first_frame`` and run SAM 3.

    ``texts`` is ``[(object name, phrase)]``: every instance of each phrase is tracked in one pass.
    ``prompts`` are box and point objects (``sam.ObjectPrompt``, prompt frames as indexes into the
    range) and run on the tracker. Frames are decoded at no more than 1008 px, SAM 3's own size.
    ``frame_offset`` is added to the frame numbers in the result rows (the range's first frame in
    the item). One run at a time: a second waits on ``RUN_LOCK`` and ``wait_seconds`` says how long.
    """
    if count < 1 or first_frame < 0:
        raise InvalidAddress("first_frame must be >= 0 and the range at least one frame")
    if not texts and not prompts:
        raise InvalidAddress("give at least one object to segment")
    phrases = [p for _n, p in texts]
    if len(set(phrases)) != len(phrases):
        raise InvalidAddress(
            f"two objects use the same text {sorted({p for p in phrases if phrases.count(p) > 1})}; "
            "SAM 3 would give both the same instances. Use one object with matches='all'"
        )
    info = sam.probe_video(path)
    notes: list[str] = []
    decode_at = min(max_dimension or NATIVE_SIZE, NATIVE_SIZE)
    asked = sam._decoded_size(info["width"], info["height"], max_dimension)
    frames = sam.decode_range(path, first_frame, count, info, decode_at)
    h, w = frames[0].shape[:2]
    if (w, h) != asked:
        notes.append(
            f"frames were decoded at {w}x{h}, SAM 3's own size ({NATIVE_SIZE} px), "
            f"not the {asked[0]}x{asked[1]} asked for"
        )
    sx, sy = w / info["width"], h / info["height"]
    scaled = [
        sam.ObjectPrompt(
            o.name,
            o.frame,
            [(x * sx, y * sy, label) for x, y, label in o.points],
            None if o.box is None else (o.box[0] * sx, o.box[1] * sy, o.box[2] * sx, o.box[3] * sy),
        )
        for o in prompts
    ]
    if scaled:
        sam._check_objects(scaled, count, (w, h))

    chosen = sam.pick_device(device)
    result = None
    last_message = ""
    skip_devices: set[str] = set()
    waiting = time.monotonic()
    if not RUN_LOCK.acquire(blocking=False):  # another heavy model is running: say so while we wait
        if progress:
            progress(0, count, "waiting for another model to finish")
        RUN_LOCK.acquire()
    try:
        wait_seconds = time.monotonic() - waiting
        if progress:
            progress(0, count, "loading the model")
        for try_device, dtype in _attempts(chosen):
            if try_device in skip_devices:
                continue
            failed = None
            try:
                result = _run_once(try_device, dtype, frames, texts, scaled, progress)
                used_device, used_dtype = try_device, dtype
                break
            except ResolveError:
                raise  # a typed refusal or a missing mask is not a precision problem
            except _RETRYABLE as exc:  # a dtype, operator or memory limit of this device
                failed = (
                    f"{try_device} {dtype} failed "
                    f"({model_fetch.scrub_secrets(f'{type(exc).__name__}: {exc}')[:200]})"
                )
                if _is_oom(exc):
                    skip_devices.add(try_device)  # fp32 needs more memory, not less
                    failed += "; out of memory, use a shorter range or max_dimension=720"
            # the exception (and the frames its traceback holds, with the model) is gone here
            last_message = failed
            notes.append(f"{failed}; repeated more safely")
            _release(try_device)
    finally:
        RUN_LOCK.release()
    if result is None:
        raise ResolveError(
            "SAM 3 failed on every device and precision tried: " + last_message
        ) from None
    tracks, boxed, seconds, postprocess = result

    _apply_non_overlap(tracks)
    named, ranked_by, warnings = _select(tracks, texts, matches)
    if postprocess != "cutmaster-stand-in":
        warnings.append(
            "CutMaster's NMS and hole-filling stand-in could not be installed with this "
            "transformers version, so overlapping detections were not suppressed"
        )
    masks: dict[str, object] = {}
    found: dict[str, list[dict]] = {}
    labels: dict[str, str] = {}
    chosen_tracks: dict[str, Track] = {}
    used_ids = {id(t) for t in named.values()}
    for name, phrase in texts:
        ranked = ranked_by[name]
        found[name] = [_row(t, (sx, sy), id(t) in used_ids, frame_offset) for t in ranked]
        if not ranked:
            warnings.append(
                f"SAM 3 found no {phrase!r} above its threshold in frames 0..{count - 1} of the range"
            )
    for matte_name, track in named.items():
        masks[matte_name] = LazyMasks(track.logits, count, (w, h))
        chosen_tracks[matte_name] = track
        labels[matte_name] = f"{matte_name} #{track.obj_id}"
        seconds[matte_name] = seconds.get("text", 0.0)
    for obj in scaled:
        masks[obj.name] = boxed[obj.name]
    seg = sam.Segmentation(
        masks=masks,
        frames=frames,
        size=(w, h),
        source_size=(info["width"], info["height"]),
        device=used_device,
        model=MODEL_ID,
        seconds=seconds,
        notes=notes,
    )
    return Sam3Run(
        seg, used_dtype, found, chosen_tracks, warnings, labels, postprocess, wait_seconds
    )
