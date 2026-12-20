"""2D body pose (rotomation slice 1): ViTPose keypoints for every tracked person, smoothed per track.

The people come from ``utils/reframe.py`` (RF-DETR finds them, ByteTrack keeps ids, the tracker is
reset at every shot cut: ``iter_person_tracks``); this module adds the 17 COCO keypoints of each
person on each frame, joins the per-shot ids into one numbered track list, smooths the joints, and
draws the result (skeleton, glow and trail overlays, a contact sheet). It never touches Resolve and
imports no torch, transformers or PIL until a model or a drawing is needed.

Model: ViTPose (Apache-2.0 code and checkpoints) through ``transformers`` (``VitPoseForPoseEstimation``),
top-down: a person box in, 17 keypoints out. Loaded at the register's pinned revision with
``use_safetensors=True`` and ``local_files_only=True``; no ``trust_remote_code``; never downloaded
inside a call (``cutmaster-ai models fetch <id>`` is the explicit step).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..errors import InvalidAddress, ResolveError
from . import model_fetch
from .lazy_numpy import np

__all__ = [
    "DEFAULT_MODEL",
    "EDGES",
    "JOINTS",
    "MODELS",
    "BodyTrack",
    "PoseEstimator",
    "PoseUnavailable",
    "joint_index",
    "gesture_peaks",
    "joint_series",
    "joint_visibility",
    "suspect_id_swaps",
    "quality",
    "pose_status",
    "smooth_tracks",
]

#: COCO-17 keypoint order, as ViTPose returns it. ``left`` and ``right`` are the person's own.
JOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
#: The skeleton's bones as joint index pairs.
EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
#: Extra names a user might say for a joint.
_ALIASES = {
    "head": "nose",
    "face": "nose",
    "hand": "wrist",
    "foot": "ankle",
    "arm": "wrist",
    "r": "right",
    "l": "left",
}

#: model id -> (repo, pinned revision, takes a dataset index). The register rows carry the same
#: repo and revision; ``tests/test_pose.py`` fails when they drift.
MODELS: dict[str, tuple[str, str, bool]] = {
    "vitpose-base": (
        "usyd-community/vitpose-base-simple",
        "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
        False,
    ),
    "vitpose-plus-small": (
        "usyd-community/vitpose-plus-small",
        "0c30b6534bb621af0162b481176742577264e36e",
        True,
    ),
    "vitpose-plus-base": (
        "usyd-community/vitpose-plus-base",
        "92be54d7a29e42fad47b6e2ca01dd9e685a61e0d",
        True,
    ),
}
DEFAULT_MODEL = "vitpose-base"
#: ViTPose++ checkpoints are mixture-of-experts: dataset index 0 is the COCO head (17 keypoints).
_COCO_DATASET_INDEX = 0

#: A keypoint scoring under this is treated as not seen (interpolated, not drawn).
MIN_SCORE = 0.3

LICENCE = "Apache-2.0"
HF_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{6,}")


class PoseUnavailable(ResolveError):
    """The pose extra or a weights snapshot is missing."""

    code = "POSE_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[body]' (torch, transformers, "
        "the reframe detector), then download the weights once: cutmaster-ai models fetch "
        "vitpose-base, rfdetr-nano and yunet. Nothing downloads inside a tool call."
    )


# ---------------------------------------------------------------------------
# Environment and names
# ---------------------------------------------------------------------------


def pose_status() -> dict:
    """What is installed, without importing torch: ``{available, missing}``."""
    import importlib.util

    missing = [
        name
        for name in (
            "torch",
            "torchvision",
            "transformers",
            "PIL",
            "numpy",
            "rfdetr",
            "trackers",
            "cv2",
        )
        if importlib.util.find_spec(name) is None
    ]
    return {"available": not missing, "missing": missing}


def model_id_of(model: str) -> str:
    """The register id for ``model`` (``auto`` and the default are ``vitpose-base``)."""
    key = (model or "auto").strip().lower()
    if key in ("auto", ""):
        return DEFAULT_MODEL
    if key not in MODELS:
        raise InvalidAddress(f"model must be auto or one of {sorted(MODELS)}, got {model!r}")
    return key


def joint_index(name: str) -> int:
    """The COCO-17 index of a joint named loosely (``right wrist``, ``r_wrist``, ``Right-Hand``)."""
    raw = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    if raw in JOINTS:
        return JOINTS.index(raw)
    parts = [_ALIASES.get(p, p) for p in raw.split("_") if p]
    key = "_".join(parts)
    if key in JOINTS:
        return JOINTS.index(key)
    side = [p for p in parts if p in ("left", "right")]
    base = [p for p in parts if p not in ("left", "right")]
    if len(side) == 1 and len(base) == 1 and f"{side[0]}_{base[0]}" in JOINTS:
        return JOINTS.index(f"{side[0]}_{base[0]}")
    if len(base) == 1 and base[0] in JOINTS:  # nose
        return JOINTS.index(base[0])
    raise InvalidAddress(
        f"unknown joint {name!r}; the joints are {', '.join(JOINTS)} (left and right are the "
        "person's own)"
    )


def scrub(text: str) -> str:
    """Remove anything shaped like a Hugging Face token from an error text."""
    return HF_TOKEN_PATTERN.sub("hf_***", str(text))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class PoseEstimator:
    """ViTPose from the local cache at its pinned revision. ``estimate`` is one forward per frame."""

    def __init__(self, model: str, device: str):
        self.model_id = model_id_of(model)
        repo, revision, self.plus = MODELS[self.model_id]
        self.repo, self.revision, self.device = repo, revision, device
        try:
            import torch
            from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
        except ImportError as exc:
            raise PoseUnavailable(f"transformers or torch is not installed ({exc})") from exc
        self._torch = torch
        kwargs = {"revision": revision, "local_files_only": True}
        cache = os.environ.get("CUTMASTER_MODEL_CACHE")
        if cache:
            kwargs["cache_dir"] = os.path.expanduser(cache)
        try:
            self.processor = VitPoseImageProcessor.from_pretrained(repo, **kwargs)
            self.net = (
                VitPoseForPoseEstimation.from_pretrained(repo, use_safetensors=True, **kwargs)
                .to(device)
                .eval()
            )
        except (OSError, ValueError) as exc:
            raise PoseUnavailable(
                f"{self.model_id}: the weights are not downloaded ({scrub(exc)[:200]}); run "
                f"`{model_fetch.fetch_command(self.model_id)}` once. A tool call never downloads.",
                remediation=f"run `{model_fetch.fetch_command(self.model_id)}`",
            ) from exc

    def estimate(self, rgb, boxes: Sequence[Sequence[float]]) -> list[tuple]:
        """Keypoints of each box (``x0, y0, x1, y1``) on one RGB frame.

        Returns ``[(xy (17, 2) float, score (17,) float), ...]`` in the frame's pixels, in box order.
        """
        if not len(boxes):
            return []
        from PIL import Image

        torch = self._torch
        coco = np.array(
            [[b[0], b[1], max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])] for b in boxes],
            dtype=np.float32,
        )
        image = Image.fromarray(rgb)
        inputs = self.processor(image, boxes=[coco], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        extra = {}
        if self.plus:
            extra["dataset_index"] = torch.full(
                (len(coco),), _COCO_DATASET_INDEX, dtype=torch.long, device=self.device
            )
        with torch.inference_mode():
            outputs = self.net(**inputs, **extra)
        people = self.processor.post_process_pose_estimation(outputs, boxes=[coco])[0]
        return [
            (p["keypoints"].cpu().numpy().astype(float), p["scores"].cpu().numpy().astype(float))
            for p in people
        ]

    def close(self) -> None:
        """Free the model (and the MPS cache)."""
        self.net = None
        torch = self._torch
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache"):
            try:
                mps.empty_cache()
            except Exception:  # noqa: BLE001 - freeing memory is best effort
                pass


# ---------------------------------------------------------------------------
# Tracks: one numbered list across shots, smoothed
# ---------------------------------------------------------------------------


@dataclass
class BodyTrack:
    """One person through the range. ``frames`` are offsets from the range's first frame (0-based);
    ``xy_raw`` is ``(n, 17, 2)`` and ``score`` ``(n, 17)`` in source pixels, one row per analysed frame.
    ``smooth_tracks`` fills ``xy`` (smoothed), ``conf`` (the score; 0 across a gap), ``observed`` and
    ``gaps``, each on every frame of ``span``."""

    number: int
    shot: int
    local_id: int
    frames: list[int] = field(default_factory=list)
    xy_raw: list = field(default_factory=list)
    score: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    xy: object = None  # smoothed, on every frame of ``span`` (filled by ``smooth_tracks``)
    span: tuple[int, int] = (0, -1)  # first and last frame offset of ``xy``
    conf: object = (
        None  # score per frame on the span: interpolated between analysed frames, 0 in a gap
    )
    observed: object = None  # True on the frames the model actually looked at
    gaps: list = field(
        default_factory=list
    )  # [first, last] frame offsets of each unobserved stretch
    size: float = 400.0  # median person-box height in source px (the scale the smoothing works in)


#: Smoothing in person-height units: the cutoff rises by ``BETA`` for each person-height per second
#: of joint speed, so a 4K and an HD clip of the same shot are smoothed the same (a 400 px person at
#: HD with the old 0.02 per px/s is 8.0 here).
MIN_CUTOFF = 1.2
BETA = 8.0


def _interp_series(frames: Sequence[int], values, span: tuple[int, int]):
    """Linear interpolation of an ``(n, ...)`` series onto every integer frame of ``span``."""
    values = np.asarray(values, dtype=float)
    grid = np.arange(span[0], span[1] + 1)
    flat = values.reshape(len(frames), -1)
    out = np.empty((len(grid), flat.shape[1]))
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(grid, frames, flat[:, j])
    return out.reshape((len(grid), *values.shape[1:]))


def _zero_phase(values, fps: float, min_cutoff: float, beta: float):
    """One-euro forward then backward over ``values``: the smoothing has no lag, so a joint keyed from
    the result does not trail the picture."""
    from .reframe import OneEuro

    fwd_filter = OneEuro(fps, min_cutoff=min_cutoff, beta=beta)
    fwd = [fwd_filter(float(v)) for v in values]
    back_filter = OneEuro(fps, min_cutoff=min_cutoff, beta=beta)
    back = [back_filter(v) for v in reversed(fwd)]
    return back[::-1]


def smooth_tracks(
    tracks: Sequence[BodyTrack],
    fps: float,
    *,
    step: int = 1,
    min_score: float = MIN_SCORE,
    min_cutoff: float = MIN_CUTOFF,
    beta: float = BETA,
) -> dict:
    """Smooth every joint of every track and fill the frames in between.

    * Frames the model looked at are *observed*. Between two observed frames no more than ``step``
      apart the position and score are interpolated (every Nth frame analysis). A longer stretch is a
      *gap* (the tracker lost the person): its score is 0 and nothing is drawn or keyed there, and
      each gap is listed in ``track.gaps``. Smoothing restarts after a gap, so a pose is never
      invented across one.
    * Joints under ``min_score`` count as not seen: they are replaced by the interpolation of the
      seen frames of that joint before filtering (a hidden wrist glides instead of jumping to a bad
      guess), but their score stays low so they are known to be guesses.
    * The filter is a one-euro run forward and backward (zero phase) on coordinates in person-height
      units, so the cutoff does not depend on the clip's resolution.

    Returns the jitter numbers ``{before, after, unit}``: the mean joint speed in px per frame over
    the observed stretches.
    """
    jit_before, jit_after, n_obs = 0.0, 0.0, 0
    for tr in tracks:
        frames = np.asarray(tr.frames)
        if not len(frames):
            tr.xy, tr.conf, tr.span = np.zeros((0, 17, 2)), np.zeros((0, 17)), (0, -1)
            tr.observed, tr.gaps = np.zeros(0, bool), []
            continue
        span = (int(frames[0]), int(frames[-1]))
        grid = np.arange(span[0], span[1] + 1)
        raw = np.asarray(tr.xy_raw, dtype=float)  # (n, 17, 2)
        sc = np.asarray(tr.score, dtype=float)  # (n, 17)
        heights = [b[3] - b[1] for b in tr.boxes if len(b) == 4 and b[3] > b[1]]
        tr.size = float(np.median(heights)) if heights else 400.0
        full_raw = _interp_series(frames, raw, span)
        full_sc = _interp_series(frames, sc, span)
        observed = np.isin(grid, frames)
        gap = np.zeros(len(grid), bool)
        for f0, f1 in zip(frames[:-1], frames[1:], strict=True):
            if f1 - f0 > max(step, 1):
                gap[(grid > f0) & (grid < f1)] = True
        full_sc[gap] = 0.0
        seen = sc >= min_score
        filled = full_raw.copy()
        for j in range(17):
            ok = seen[:, j]
            if ok.sum() >= 1:
                for c in (0, 1):
                    filled[:, j, c] = np.interp(grid, frames[ok], raw[ok, j, c])
        smooth = filled.copy()
        runs, start = [], 0
        for i in range(1, len(grid) + 1):
            if i == len(grid) or gap[i] != gap[start]:
                if not gap[start]:
                    runs.append((start, i))
                start = i
        for i0, i1 in runs:
            if i1 - i0 < 2:
                continue
            for j in range(17):
                for c in (0, 1):
                    seg = filled[i0:i1, j, c] / tr.size
                    smooth[i0:i1, j, c] = (
                        np.asarray(_zero_phase(seg, fps, min_cutoff, beta)) * tr.size
                    )
        tr.xy, tr.conf, tr.span = smooth, full_sc, span
        tr.observed, tr.gaps = observed, _spans(np.flatnonzero(gap), span[0])
        for i0, i1 in runs:
            if i1 - i0 > 1:
                d_before = np.linalg.norm(np.diff(full_raw[i0:i1], axis=0), axis=-1)
                d_after = np.linalg.norm(np.diff(smooth[i0:i1], axis=0), axis=-1)
                jit_before += float(d_before.sum())
                jit_after += float(d_after.sum())
                n_obs += d_before.size
    return {
        "before": round(jit_before / n_obs, 3) if n_obs else 0.0,
        "after": round(jit_after / n_obs, 3) if n_obs else 0.0,
        "unit": "mean joint speed, px per frame",
    }


def _spans(indices, origin: int) -> list[list[int]]:
    """``[[first, last], ...]`` of the runs of consecutive ``indices``, as frame offsets from ``origin``."""
    out: list[list[int]] = []
    for i in indices:
        i = int(i) + origin
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def joint_visibility(conf, first_frame: int, min_score: float = MIN_SCORE) -> dict:
    """Where one joint was not seen: ``conf`` is its score on consecutive frames from ``first_frame``.

    Returns ``{frames, hidden_frames, hidden_spans, never_seen}``; a frame under ``min_score``
    (including a gap, which scores 0) is hidden.
    """
    conf = np.asarray(conf, dtype=float)
    hidden = np.flatnonzero(conf < min_score)
    return {
        "frames": int(len(conf)),
        "hidden_frames": int(len(hidden)),
        "hidden_spans": _spans(hidden, first_frame),
        "never_seen": bool(len(conf) and len(hidden) == len(conf)),
    }


#: A hip centre that moves farther than this many torso lengths between two consecutive frames is
#: more likely two people swapped ids than one person moving.
SWAP_TORSOS_PER_FRAME = 0.5


def suspect_id_swaps(track: BodyTrack, min_score: float = MIN_SCORE) -> list[dict]:
    """Frames where the person's centre jumps too far to be one body: likely an id swap.

    Uses the hip centre (shoulder centre, then the box centre, when the hips are not seen) of the raw
    poses on consecutive analysed frames. Returns ``[{frame, jump_torsos}]`` (jump per frame).
    """
    out: list[dict] = []
    frames = track.frames
    xy, sc = np.asarray(track.xy_raw, dtype=float), np.asarray(track.score, dtype=float)
    centres, torsos = [], []
    for i in range(len(frames)):
        hip = xy[i, [11, 12]][sc[i, [11, 12]] >= min_score]
        sho = xy[i, [5, 6]][sc[i, [5, 6]] >= min_score]
        box = track.boxes[i] if i < len(track.boxes) else None
        if len(hip):
            c = hip.mean(axis=0)
        elif len(sho):
            c = sho.mean(axis=0)
        elif box is not None and len(box) == 4:
            c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        else:
            c = None
        if len(hip) and len(sho):
            t = float(np.linalg.norm(hip.mean(axis=0) - sho.mean(axis=0)))
        elif box is not None and len(box) == 4:
            t = 0.35 * (box[3] - box[1])
        else:
            t = 0.0
        centres.append(c)
        torsos.append(t)
    for i in range(1, len(frames)):
        if centres[i] is None or centres[i - 1] is None:
            continue
        t = max(torsos[i], torsos[i - 1])
        dt = max(1, frames[i] - frames[i - 1])
        if t <= 0:
            continue
        jump = float(np.linalg.norm(centres[i] - centres[i - 1])) / t / dt
        if jump > SWAP_TORSOS_PER_FRAME:
            out.append({"frame": int(frames[i]), "jump_torsos": round(jump, 2)})
    return out


def joint_series(track: BodyTrack, joint: int | str) -> list[tuple[int, float, float, float]]:
    """``[(frame offset, x, y, score)]`` of one joint of a track, on every frame of its span."""
    j = joint if isinstance(joint, int) else joint_index(joint)
    a, _ = track.span
    return [
        (a + i, float(track.xy[i, j, 0]), float(track.xy[i, j, 1]), float(track.conf[i, j]))
        for i in range(len(track.xy))
    ]


def gesture_peaks(
    track: BodyTrack, fps: float, *, joints=("left_wrist", "right_wrist"), min_gap_s: float = 0.6
) -> list[dict]:
    """Frames where a wrist moves fastest: candidates for markers, not edits.

    A peak is a local maximum of wrist speed that is over the track's median plus three median
    absolute deviations of that speed and at least ``min_gap_s`` from the previous peak.
    """
    peaks: list[dict] = []
    if track.xy is None or len(track.xy) < 4:
        return peaks
    idx = [joint_index(j) for j in joints]
    speed = np.zeros(len(track.xy))
    for j in idx:
        speed = np.maximum(
            speed, np.r_[0.0, np.linalg.norm(np.diff(track.xy[:, j], axis=0), axis=-1)]
        )
    med = float(np.median(speed))
    mad = float(np.median(np.abs(speed - med))) or 1e-6
    limit = med + 3 * mad
    gap = max(1, int(min_gap_s * fps))
    last = -gap
    for i in range(1, len(speed) - 1):
        if track.conf[i, idx].max() < MIN_SCORE:  # a gap or a hidden wrist: not a gesture
            continue
        if speed[i] > limit and speed[i] >= speed[i - 1] and speed[i] > speed[i + 1]:
            frame = track.span[0] + i
            if frame - last >= gap:
                peaks.append(
                    {
                        "frame": frame,
                        "track": track.number,
                        "joint": "wrist",
                        "speed_px_per_frame": round(float(speed[i]), 2),
                    }
                )
                last = frame
    return peaks


def quality(tracks: Sequence[BodyTrack], analysed: int, empty: int, fps: float) -> dict:
    """The numbers that say whether to trust the pose: mean score, coverage, gaps, jitter inputs."""
    scores = [s for t in tracks for s in np.asarray(t.score).ravel()]
    seen_share = float(np.mean([s >= MIN_SCORE for s in scores])) if scores else 0.0
    return {
        "mean_score": round(float(np.mean(scores)), 3) if scores else 0.0,
        "joints_seen_share": round(seen_share, 3),
        "tracks": len(tracks),
        "analysed_frames": analysed,
        "frames_without_person": empty,
        "fps": fps,
    }
