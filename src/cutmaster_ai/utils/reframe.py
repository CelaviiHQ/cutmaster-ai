"""Auto reframe to a vertical frame (#8): find the subject, hold the head in the crop, write a plan.

Everything here reads media and writes images and one JSON file. It never touches Resolve: the
Resolve reads and writes are in ``workflows/reframe.py``, which starts :func:`analyse` as a
background job (``utils/jobs.py``) and applies the plan it writes.

The method, measured on public-domain clips (``docs`` and the spec, section 2.6):

* RF-DETR (nano on a light machine, small otherwise; Apache-2.0) finds people, ByteTrack
  (``trackers``, Apache-2.0) keeps ids, YuNet (MIT, OpenCV) finds the faces. The tracker is reset
  at every shot cut, and the subject is picked per shot (ids do not survive a cut).
* The crop follows the **head**, not the body box: the face box widened by half a face each side,
  or the middle half of the person box when no face is found. A gesturing arm widens a body box past
  the crop and drags the window off the face.
* ``hold`` framing: greedy static windows, each kept while the head span fits inside the crop with
  a 4 per cent margin; ``item`` framing: one window per timeline item; ``follow``: a one-euro
  smoothed path written as keyframes (applied by an FCPXML import, see the workflow).

Nothing imports torch, cv2 or PIL until a model or a sheet is needed, so the pure functions and the
offline tests need none of them. Weights are never downloaded here: ``cutmaster-ai models fetch
<id>`` is the explicit step, and :func:`model_path` refuses with that command when a file is missing
or does not match the SHA-256 the register pins.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..errors import InvalidAddress, ResolveError
from . import jobs, model_fetch, model_register, proc
from .lazy_numpy import np

__all__ = [
    "ASPECTS",
    "COCO",
    "DEFAULT_MODEL",
    "DETECTORS",
    "Detector",
    "FACE_MODEL",
    "FRAMINGS",
    "FaceFinder",
    "Frame",
    "Models",
    "OneEuro",
    "PLAN_VERSION",
    "RULES",
    "ReframeUnavailable",
    "SUBJECTS",
    "Tracker",
    "analyse",
    "analyse_item",
    "crop_size",
    "crop_to_transform",
    "decimate_path",
    "decoded_size",
    "draw_sheets",
    "effective_route",
    "frame_scale",
    "grab_frames",
    "head_span",
    "holds",
    "item_centre",
    "iter_frames",
    "item_route_problem",
    "iter_person_tracks",
    "load_models",
    "model_path",
    "models_ready",
    "overview_sheet",
    "pick_device",
    "parse_wanted_tracks",
    "pick_subject",
    "reframe_status",
    "smooth_zero_phase",
    "subject_series",
    "transform_to_crop",
]

PLAN_VERSION = 1
DEFAULT_MODEL = "rfdetr-nano"
#: The detectors, by register id.
DETECTORS = ("rfdetr-nano", "rfdetr-small", "rfdetr-medium")
FACE_MODEL = "yunet"
#: Target frames by name: ``(width, height)``.
ASPECTS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
}
#: The subjects a detector can look for (COCO-91 ids, which is what RF-DETR returns). Free text
#: is not accepted: a phrase needs SAM 3.
COCO: dict[str, int] = {
    "person": 1,
    "car": 3,
    "cat": 17,
    "dog": 18,
    "horse": 19,
    "sports ball": 37,
}
SUBJECTS = ("face", *COCO)
RULES = ("largest", "center", "group", "track")
FRAMINGS = ("auto", "hold", "item", "follow")

#: Share of the crop width kept free on each side of the head span in a hold.
HOLD_MARGIN = 0.04
#: A person detection must reach this confidence to be tracked.
DETECT_THRESHOLD = 0.5
#: YuNet: score, NMS and top-k (the OpenCV zoo defaults).
FACE_SCORE, FACE_NMS, FACE_TOP_K = 0.7, 0.3, 50
#: Long side of a decoded analysis frame.
DECODE_MAX = 960
SHEET_CELLS = 12
SHEET_CELL_W = 480

_VERIFIED: dict[tuple[str, int, int], bool] = {}


class ReframeUnavailable(ResolveError):
    """The reframe extra or a weights file is missing."""

    code = "REFRAME_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[reframe]' (torch, rfdetr, trackers, "
        "opencv-python), then download the weights once: cutmaster-ai models fetch rfdetr-nano "
        "(and yunet). Nothing downloads inside a tool call."
    )


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def reframe_status() -> dict:
    """What is installed, without importing torch: ``{available, missing}``."""
    import importlib.util

    missing = [
        name
        for name in (
            "torch",
            "torchvision",
            "rfdetr",
            "trackers",
            "supervision",
            "cv2",
            "PIL",
            "numpy",
        )
        if importlib.util.find_spec(name) is None
    ]
    return {"available": not missing, "missing": missing}


def pick_device(request: str = "auto") -> str:
    """``mps`` when torch has it, else ``cuda``, else ``cpu``; ``request`` may force any of them."""
    request = (request or "auto").lower()
    if request not in ("auto", "mps", "cpu", "cuda"):
        raise InvalidAddress(f"device must be auto, mps, cpu or cuda, got {request!r}")
    env = os.environ.get("CUTMASTER_REFRAME_DEVICE", "").lower()
    if request == "auto" and env in ("mps", "cpu", "cuda"):
        request = env
    if request != "auto":
        return request
    try:
        import torch
    except ImportError as exc:
        raise ReframeUnavailable(f"torch is not installed ({exc})") from exc
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_path(model_id: str) -> Path:
    """The verified weights file of a register row: present, and equal to the pinned SHA-256.

    Never downloads. A missing file raises with the ``models fetch`` command; a file whose hash
    differs is refused (it is not loaded). The hash is computed once per process and file state.
    """
    spec = model_register.get_model(model_id)
    if spec is None or not spec.url:
        raise InvalidAddress(f"{model_id!r} is not a downloadable reframe model")
    path = model_fetch.weights_path(spec)
    if path is None or not path.is_file():
        raise ReframeUnavailable(
            f"{spec.label}: the weights are not downloaded; run `{model_fetch.fetch_command(spec.id)}` "
            f"once ({spec.size_gb * 1000:.0f} MB from {spec.url.split('/')[2]}). A tool call never "
            "downloads."
        )
    st = path.stat()
    key = (str(path), st.st_size, int(st.st_mtime))
    if key not in _VERIFIED:
        _VERIFIED[key] = model_fetch.file_sha256(path) == spec.sha256
    if not _VERIFIED[key]:
        raise ReframeUnavailable(
            f"{spec.label}: {path.name} does not match the pinned SHA-256; it was not loaded. "
            f"Delete it and run `{model_fetch.fetch_command(spec.id)}`."
        )
    return path


def models_ready(detector: str) -> list[str]:
    """The ``models fetch`` commands still needed before ``detector`` can run (empty = ready)."""
    need = []
    for model_id in (detector, FACE_MODEL):
        spec = model_register.get_model(model_id)
        if spec is None or not model_fetch.is_fetched(spec):
            need.append(model_fetch.fetch_command(model_id))
    return need


# ---------------------------------------------------------------------------
# Pure geometry
# ---------------------------------------------------------------------------


class OneEuro:
    """One-euro filter (Casiez, Roussel and Vogel, 2012): smooth when still, quick when moving."""

    def __init__(self, freq: float, min_cutoff: float = 0.4, beta: float = 0.004, d_cutoff=1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff
        self.x: float | None = None
        self.dx = 0.0

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def __call__(self, x: float) -> float:
        if self.x is None:
            self.x, self.dx = float(x), 0.0
            return self.x
        dx = (x - self.x) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), self.freq)
        self.x = a * x + (1 - a) * self.x
        return self.x


def holds(xs, lo, hi, crop_w: float, frame_w: float, min_len: int) -> list[list[float]]:
    """Greedy static windows over one shot: ``[[first, last, centre], ...]`` (frame indices, inclusive).

    A hold keeps one centre while the union of the head spans ``[lo, hi]`` over it fits inside the
    crop with a 4 per cent margin on each side; when the next frame would not fit, a new hold starts.
    A hold shorter than ``min_len`` frames is merged into the one before it. A window is clamped
    inside the frame. A head span wider than the crop on its own is centred on its median.
    """
    xs, lo, hi = np.asarray(xs, float), np.asarray(lo, float), np.asarray(hi, float)
    out: list[list[float]] = []
    n = len(xs)
    margin = HOLD_MARGIN * crop_w
    i = 0
    while i < n:
        j = i
        left, right = lo[i], hi[i]
        while j + 1 < n:
            left2, right2 = min(left, lo[j + 1]), max(right, hi[j + 1])
            if right2 - left2 + 2 * margin > crop_w:
                break
            left, right, j = left2, right2, j + 1
        fits = right - left + 2 * margin <= crop_w
        centre = (left + right) / 2 if fits else float(np.median(xs[i : j + 1]))
        out.append([i, j, min(max(centre, crop_w / 2), frame_w - crop_w / 2)])
        i = j + 1
    merged: list[list[float]] = []
    for h in out:
        if merged and (h[1] - h[0] + 1) < min_len:
            merged[-1][1] = h[1]
            merged[-1][2] = None  # the union is not what the first hold was fitted to: refit below
        else:
            merged.append(h)
    for h in merged:
        if h[2] is None:
            i, j = int(h[0]), int(h[1])
            left, right = float(lo[i : j + 1].min()), float(hi[i : j + 1].max())
            fits = right - left + 2 * margin <= crop_w
            centre = (left + right) / 2 if fits else float(np.median(xs[i : j + 1]))
            h[2] = min(max(centre, crop_w / 2), frame_w - crop_w / 2)
    return merged


def item_centre(xs, lo, hi, crop_w: float, frame_w: float) -> tuple[float, float]:
    """``(centre, inside)``: the single window centre that keeps the head inside on the most frames.

    ``inside`` is the share of frames whose head span lies inside the window with the 4 per cent
    margin. Ties go to the candidate nearest the median target. The centre is clamped in the frame.
    """
    xs, lo, hi = np.asarray(xs, float), np.asarray(lo, float), np.asarray(hi, float)
    if len(xs) == 0:
        return frame_w / 2, 0.0
    margin = HOLD_MARGIN * crop_w
    half = crop_w / 2
    median = float(np.median(xs))
    cand = np.unique(np.round(np.concatenate([xs, (lo + hi) / 2, [median]]), 1))
    if len(cand) > 400:
        cand = cand[np.linspace(0, len(cand) - 1, 400).astype(int)]
    cand = np.clip(cand, half, frame_w - half)
    inside = (lo[None, :] >= cand[:, None] - half + margin) & (
        hi[None, :] <= cand[:, None] + half - margin
    )
    share = inside.mean(axis=1)
    best = share.max()
    near = np.flatnonzero(share >= best - 1e-9)
    pick = near[int(np.argmin(np.abs(cand[near] - median)))]
    return float(cand[pick]), float(best)


def head_span(box: Sequence[float], face: Sequence[float] | None) -> tuple[float, float]:
    """The x extent that the crop must hold: the face widened by half a face each side, else the
    middle half of the box (a body box is never used whole)."""
    if face is not None:
        return (face[0] - 0.5 * face[2], face[0] + 1.5 * face[2])  # face is (x, y, w, h)
    width = box[2] - box[0]
    return (box[0] + 0.25 * width, box[2] - 0.25 * width)


def decimate_path(
    points: Sequence[tuple[float, float]], tolerance: float
) -> list[tuple[float, float]]:
    """Fewest ``(frame, value)`` keys whose straight lines stay within ``tolerance`` of the path."""
    pts = list(points)
    if len(pts) <= 2:
        return pts
    keep = [0]
    anchor = 0
    for i in range(2, len(pts)):
        (x0, y0), (x1, y1) = pts[anchor], pts[i]
        span = x1 - x0
        for k in range(anchor + 1, i):
            t = (pts[k][0] - x0) / span if span else 0.0
            if abs(pts[k][1] - (y0 + (y1 - y0) * t)) > tolerance:
                keep.append(i - 1)
                anchor = i - 1
                break
    keep.append(len(pts) - 1)
    return [pts[i] for i in dict.fromkeys(keep)]


def _fit(src_w: float, src_h: float, tl_w: float, tl_h: float) -> float:
    return min(tl_w / src_w, tl_h / src_h)


def crop_to_transform(
    src_w: float,
    src_h: float,
    tl_w: float,
    tl_h: float,
    center_x: float,
    center_y: float | None = None,
    zoom: float = 1.0,
) -> dict:
    """The Inspector values that put source pixel ``(center_x, center_y)`` at the middle of the frame.

    The crop is the full source height divided by ``zoom``; ``center_y`` defaults to the middle.
    Calibrated on Resolve 21.2.1.7 with a synthetic bar clip (``docs/reframe`` and the spec's
    spike section), the item scaled "to fit" on a timeline of ``tl_w`` x ``tl_h``:

    * ``ZoomX`` = ``ZoomY`` = ``Z``, relative to the fitted image: the image is drawn at
      ``S = fit * Z`` output pixels per source pixel, ``fit = min(tl_w / src_w, tl_h / src_h)``;
      filling the height needs ``S = tl_h * zoom / src_h``, so ``Z = S / fit`` (3.1605 for a
      1920x1080 source in 1080x1920).
    * ``Pan`` moves the picture ``Pan * fitted_w / tl_w`` output pixels to the right and does NOT
      depend on the zoom (measured at Z = 1, 2, 3.16 and 4.74: 100 gave 100 px each time, and 150
      gave 150 px at Z = 2 and 4.74). So ``Pan = -(center_x - src_w / 2) * S * tl_w / fitted_w``.
    * ``Tilt`` moves the picture UP by ``Tilt * fitted_h / tl_h`` output pixels, also independent of
      the zoom (150 gave 48 px of a 607.5 px fitted height on a 1920 px timeline at Z = 3.16 and
      4.74). So ``Tilt = (center_y - src_h / 2) * S * tl_h / fitted_h``.
    * Both are in the units of the **current** timeline's resolution: write them while the item's
      own timeline is current (an item on another timeline reads and writes Pan and Tilt scaled by
      the width and height ratio of the two timelines; measured 1.7778 and 0.5625).
    """
    if center_y is None:
        center_y = src_h / 2
    fit = _fit(src_w, src_h, tl_w, tl_h)
    scale = tl_h * zoom / src_h  # output px per source px with the height filled (zoom 1)
    scale = max(scale, tl_w / src_w)  # a window never wider than the frame
    z = scale / fit
    fitted_w, fitted_h = src_w * fit, src_h * fit
    pan = -(center_x - src_w / 2) * scale * tl_w / fitted_w
    tilt = (center_y - src_h / 2) * scale * tl_h / fitted_h
    return {
        "ZoomX": round(z, 6),
        "ZoomY": round(z, 6),
        "Pan": round(pan, 4),
        "Tilt": round(tilt, 4),
    }


def transform_to_crop(src_w: float, src_h: float, tl_w: float, tl_h: float, props: dict) -> dict:
    """The inverse of :func:`crop_to_transform`: the source-pixel window a set of values shows."""
    fit = _fit(src_w, src_h, tl_w, tl_h)
    scale = fit * props["ZoomX"]
    fitted_w, fitted_h = src_w * fit, src_h * fit
    cx = src_w / 2 - props.get("Pan", 0.0) * fitted_w / tl_w / scale
    cy = src_h / 2 + props.get("Tilt", 0.0) * fitted_h / tl_h / scale
    return {
        "center_x": cx,
        "center_y": cy,
        "width": tl_w / scale,
        "height": tl_h / scale,
        "scale": scale,
    }


def crop_size(src_w: float, src_h: float, aspect: str, zoom: float) -> tuple[float, float]:
    """``(crop_w, crop_h)`` in source pixels for a target aspect at ``zoom`` (height filled at 1)."""
    tw, th = ASPECTS[aspect]
    crop_h = src_h / zoom
    return crop_h * tw / th, crop_h


# ---------------------------------------------------------------------------
# Subject
# ---------------------------------------------------------------------------


def pick_subject(
    rows: Sequence[dict], rule: str, frame_w: float, wanted: int | None = None
) -> tuple[int | str | None, dict, bool, str]:
    """Pick the subject of one shot from its per-frame track tables.

    ``rows`` is one dict per frame: ``{track id: {"box": [x0, y0, x1, y1], ...}}``. Returns
    ``(subject, scores, ambiguous, note)``: ``subject`` is a track id, ``"group"`` for the group
    rule, or None when nobody was tracked; ``scores`` maps id to its score; ``ambiguous`` is True
    when the runner-up scores within 20 per cent of the winner (the editor should look at the sheet).

    * ``largest``: the highest sum of box area over the shot.
    * ``center``: the nearest the frame's middle, among tracks present on over half the frames.
    * ``group``: everyone present; the caller falls back to ``largest`` when the group is too wide.
    * ``track``: ``wanted``; when that id is not in the shot the note says so and ``largest`` is used.
    """
    area: dict[int, float] = {}
    dist: dict[int, float] = {}
    seen: dict[int, int] = {}
    for row in rows:
        for tid, t in row.items():
            b = t["box"]
            area[tid] = area.get(tid, 0.0) + (b[2] - b[0]) * (b[3] - b[1])
            dist[tid] = dist.get(tid, 0.0) + abs((b[0] + b[2]) / 2 - frame_w / 2)
            seen[tid] = seen.get(tid, 0) + 1
    if not area:
        return None, {}, False, "no one was tracked in this shot"
    if rule == "group":
        return "group", {k: round(v, 1) for k, v in area.items()}, False, ""
    note = ""
    if rule == "track" and wanted is not None:
        if wanted in area:
            return wanted, {k: round(v, 1) for k, v in area.items()}, False, ""
        note = f"track {wanted} is not in this shot; used the largest instead"
    if rule == "center":
        eligible = {k: dist[k] / seen[k] for k in seen if seen[k] > len(rows) / 2}
        if eligible:
            ordered = sorted(eligible, key=eligible.get)
            first = ordered[0]
            second = ordered[1] if len(ordered) > 1 else None
            ambiguous = (
                second is not None
                and eligible[first] > 0
                and eligible[second] <= eligible[first] * 1.2
                or (second is not None and eligible[first] == 0 and eligible[second] == 0)
            )
            return first, {k: round(-v, 1) for k, v in eligible.items()}, bool(ambiguous), note
        note = note or "no one was present on over half the shot; used the largest instead"
    ordered = sorted(area, key=area.get, reverse=True)
    ambiguous = len(ordered) > 1 and area[ordered[1]] >= 0.8 * area[ordered[0]]
    return ordered[0], {k: round(v, 1) for k, v in area.items()}, bool(ambiguous), note


def subject_series(
    rows: Sequence[dict], subject, frame_w: float, crop_w: float, stitch: bool = True
) -> dict:
    """Per-frame head target for a shot: ``xs`` (centre), ``lo``/``hi`` (span), ``ys`` (face height or
    None), ``found`` (the subject, or a track stitched to it, was on that frame), ``seen`` (how many),
    ``too_wide`` (share of frames whose head span is wider than the crop), ``reassociated`` (share of
    frames carried by a track other than the chosen id) and ``left_frame`` (frames the subject was
    gone after leaving through an edge). A frame with no subject holds the last target.

    When the chosen id disappears with the subject mid-frame (the tracker lost it and started a new
    id), the track whose head is nearest the last head, within 20 per cent of the frame width, is
    taken to be the same person from then on. A subject last seen within 5 per cent of an edge is
    taken to have left the frame and nothing is stitched.
    """
    xs, lo, hi, ys, found = [], [], [], [], []
    last_x, last_lo, last_hi, last_y = frame_w / 2, frame_w / 2, frame_w / 2, None
    seen = wide = reassoc = left = 0
    alias = {subject} if subject not in (None, "group") else set()
    ever = False
    for row in rows:
        spans, ys_now, used = [], [], None
        if subject == "group":
            spans = [t["head"] for t in row.values()]
            ys_now = [t.get("face_cy") for t in row.values() if t.get("face_cy") is not None]
        elif alias:
            present = [t for t in alias if t in row]
            if present:
                used = min(present, key=lambda t: abs(sum(row[t]["head"]) / 2 - last_x))
            elif stitch and ever and row:
                edge = 0.05 * frame_w
                if last_lo <= edge or last_hi >= frame_w - edge:
                    pass  # it walked out of frame: hold the last target
                else:
                    cands = [t for t in row if t not in alias]
                    if cands:
                        near = min(cands, key=lambda t: abs(sum(row[t]["head"]) / 2 - last_x))
                        if abs(sum(row[near]["head"]) / 2 - last_x) <= 0.2 * frame_w:
                            alias.add(near)
                            used = near
            if used is not None:
                spans = [row[used]["head"]]
                if row[used].get("face_cy") is not None:
                    ys_now = [row[used]["face_cy"]]
                if used != subject:
                    reassoc += 1
            elif ever:
                left += 1
        found.append(bool(spans))
        if spans:
            ever = True
            seen += 1
            last_lo = min(s[0] for s in spans)
            last_hi = max(s[1] for s in spans)
            last_x = (last_lo + last_hi) / 2
            last_y = sum(ys_now) / len(ys_now) if ys_now else last_y
        if last_hi - last_lo > crop_w:
            wide += 1
        xs.append(last_x)
        lo.append(last_lo)
        hi.append(last_hi)
        ys.append(last_y)
    n = max(len(rows), 1)
    return {
        "xs": xs,
        "lo": lo,
        "hi": hi,
        "ys": ys,
        "found": found,
        "seen": seen,
        "too_wide": wide / n,
        "reassociated": reassoc / n,
        "left_frame": left,
    }


def smooth_zero_phase(xs: Sequence[float], freq: float) -> list[float]:
    """The one-euro path run forward and then backward over its own output: the lag of a filter that
    only looks back cancels, so a moving head is not trailed (the 48 px of the first follow run)."""
    forward = OneEuro(freq, min_cutoff=0.4, beta=0.004)
    first = [forward(x) for x in xs]
    backward = OneEuro(freq, min_cutoff=0.4, beta=0.004)
    return [backward(x) for x in reversed(first)][::-1]


def effective_route(framing: str, items: Sequence[dict]) -> str:
    """``item``, ``hold`` or ``follow``: what an apply will build for these plan items. ``auto`` and
    ``hold`` are the item route when no item needs a framing change inside it."""
    if framing == "follow":
        return "follow"
    splits = any(len(i.get("holds", [])) > 1 for i in items if not i.get("skip"))
    if framing == "item" or not splits:
        return "item"
    return "hold"


#: Below this share of analysed frames with the head inside one item-wide crop, the item route is
#: warned about (measured: 18% on an item of two shots with the people at opposite edges).
ITEM_INSIDE_WARN = 0.8


def item_route_problem(pi: dict) -> str | None:
    """Why one framing for the whole item is a poor fit, or None. The item route writes one Pan and
    Zoom per item, so an item that spans several shots, or whose subject moves across the frame, has
    the head outside the crop for the frames the one framing does not suit."""
    if pi.get("skip"):
        return None
    shots = len(pi.get("shots") or [])
    inside = (pi.get("item_framing") or {}).get("inside")
    reasons = []
    if shots > 1:
        reasons.append(f"spans {shots} shots")
    if inside is not None and inside < ITEM_INSIDE_WARN:
        reasons.append(f"the head is inside the frame on {inside:.0%} of the frames")
    if not reasons:
        return None
    hold = pi.get("hold_inside")
    better = f", {hold:.0%} on the hold route" if hold is not None else ""
    return (
        f"{pi.get('name') or pi['item_id']!r} {' and '.join(reasons)} with one framing for the whole "
        f"item: use framing='hold' (jumps at the shot cuts{better}) or framing='follow' (a smooth pan)"
    )


# ---------------------------------------------------------------------------
# Models (the only code that imports torch, rfdetr, trackers and cv2)
# ---------------------------------------------------------------------------


class Detector:
    """RF-DETR from a verified local file. ``trust_checkpoint`` is never passed (safe loading only)."""

    def __init__(self, model_id: str, device: str):
        path = model_path(model_id)
        try:
            import rfdetr
        except ImportError as exc:
            raise ReframeUnavailable(f"rfdetr is not installed ({exc})") from exc
        cls = {
            "rfdetr-nano": rfdetr.RFDETRNano,
            "rfdetr-small": rfdetr.RFDETRSmall,
            "rfdetr-medium": rfdetr.RFDETRMedium,
        }[model_id]
        self.model_id, self.device = model_id, device
        self.net = cls(device=device, pretrain_weights=str(path))

    def detect(self, rgb, class_id: int, threshold: float = DETECT_THRESHOLD) -> list[tuple]:
        """``[(x0, y0, x1, y1, score), ...]`` of one class on an RGB frame."""
        from PIL import Image

        det = self.net.predict(Image.fromarray(rgb), threshold=threshold)
        if len(det) == 0:
            return []
        keep = det.class_id == class_id
        return [
            (*(float(v) for v in b), float(s))
            for b, s in zip(det.xyxy[keep], det.confidence[keep], strict=True)
        ]


class FaceFinder:
    """YuNet (OpenCV ``FaceDetectorYN``) from a verified local file."""

    def __init__(self):
        path = model_path(FACE_MODEL)
        try:
            import cv2
        except ImportError as exc:
            raise ReframeUnavailable(f"opencv-python is not installed ({exc})") from exc
        self.cv2, self.path, self.size, self.net = cv2, str(path), None, None

    def faces(self, rgb) -> list[tuple]:
        """``[(x, y, w, h, score), ...]`` on an RGB frame."""
        h, w = rgb.shape[:2]
        if self.size != (w, h):
            self.net = self.cv2.FaceDetectorYN.create(
                self.path, "", (w, h), FACE_SCORE, FACE_NMS, FACE_TOP_K
            )
            self.size = (w, h)
        _, found = self.net.detect(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        if found is None:
            return []
        return [tuple(float(v) for v in f[:4]) + (float(f[14]),) for f in found]


class Tracker:
    """ByteTrack (the ``trackers`` package). ``reset`` starts a new one: call it at every shot cut."""

    def __init__(self):
        try:
            from trackers import ByteTrackTracker
        except ImportError as exc:
            raise ReframeUnavailable(f"trackers is not installed ({exc})") from exc
        self._cls = ByteTrackTracker
        self.reset()

    def reset(self) -> None:
        self.tracker = self._cls()

    def update(self, dets: Sequence[tuple]) -> list[tuple[int, list[float]]]:
        """``dets`` are ``(x0, y0, x1, y1, score)``; returns ``[(id, [x0, y0, x1, y1])]`` (confirmed only)."""
        import supervision as sv

        if dets:
            arr = np.asarray(dets, dtype=float)
            d = sv.Detections(
                xyxy=arr[:, :4], confidence=arr[:, 4], class_id=np.zeros(len(arr), dtype=int)
            )
        else:
            d = sv.Detections.empty()
        out = self.tracker.update(d)
        ids = out.tracker_id if out.tracker_id is not None else []
        return [
            (int(t), [float(v) for v in b]) for b, t in zip(out.xyxy, ids, strict=False) if t >= 0
        ]


@dataclass
class Models:
    detector: Detector | None  # None when the subject is "face"
    faces: FaceFinder
    tracker: Tracker
    detector_id: str
    device: str


def load_models(detector_id: str, device: str, subject: str = "person") -> Models:
    """Load the models for a run (the seam tests replace). Raises ``ReframeUnavailable`` when a
    package or weights file is missing; never downloads."""
    status = reframe_status()
    if not status["available"]:
        raise ReframeUnavailable(f"missing: {', '.join(status['missing'])}")
    from .hf_offline import hf_offline

    with hf_offline():  # whatever a library would fetch for a backbone, nothing leaves this machine
        faces = FaceFinder()
        det = None if subject == "face" else Detector(detector_id, device)
        return Models(det, faces, Tracker(), detector_id, device)


def _read_row(models: Models, rgb, subject: str) -> list[tuple]:
    """Detections of the subject on one frame: ``[(x0, y0, x1, y1, score)]``."""
    if subject == "face":
        return [(f[0], f[1], f[0] + f[2], f[1] + f[3], f[4]) for f in models.faces.faces(rgb)]
    return models.detector.detect(rgb, COCO[subject])


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------


def decoded_size(width: int, height: int, max_dimension: int = DECODE_MAX) -> tuple[int, int]:
    if max(width, height) <= max_dimension:
        return width - width % 2, height - height % 2
    ratio = max_dimension / max(width, height)
    return max(2, int(round(width * ratio / 2)) * 2), max(2, int(round(height * ratio / 2)) * 2)


def iter_frames(
    path: str, first: int, count: int, info: dict, analysis_fps: float, size: tuple[int, int]
) -> Iterator[tuple[int, int, object]]:
    """Stream ``(k, source frame, RGB array)`` for ``count`` file frames from ``first`` at
    ``analysis_fps`` (ffmpeg's ``fps`` filter), one frame in memory at a time."""
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ResolveError("ffmpeg was not found; install it (brew install ffmpeg)")
    w, h = size
    fps = info["fps"]
    start = max(0.0, (first - 0.5) / fps) if first > 0 else 0.0
    # How many analysis frames ``count`` file frames make. The window below is a little longer than
    # the range (the fps filter's rounding put the last frame outside a tight one), so the count is
    # fixed here: ``-frames:v`` stops the decoder, and without it a range starting at frame 0 came out
    # one frame long (the last frame twice).
    n = max(1, math.ceil(count * analysis_fps / fps - 1e-6))
    cmd = proc.ffmpeg_cmd(
        "-ss", f"{start:.6f}", "-i", path, "-t", f"{count / fps + 0.5 / fps + 1 / analysis_fps:.6f}",
        "-an", "-sn", "-vf", f"fps={analysis_fps:g},scale={w}:{h}:flags=bicubic",
        "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ffmpeg=ffmpeg,
    )  # fmt: skip
    per = w * h * 3
    p = subprocess.Popen(  # noqa: S603 - argv list built above
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=proc.child_env(),
        start_new_session=True,
    )
    k = 0
    try:
        while True:
            buf = p.stdout.read(per)
            if len(buf) < per:
                break
            src = first + min(count - 1, int(round(k * fps / analysis_fps)))
            yield k, src, np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            k += 1
    finally:
        with contextlib.suppress(Exception):
            p.stdout.close()
        proc.kill_tree(p)
    if k == 0:
        raise ResolveError(f"ffmpeg decoded no frames from {path} at frame {first}")


# ---------------------------------------------------------------------------
# Detect and track: the part other tools reuse (cutmaster_track_body)
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    """One analysed frame: ``k`` (analysis index), ``src_frame`` (file frame), ``shot`` (index into the
    shots the cut frames make), the decoded ``rgb`` frame and ``tracks``: ``{track id: {"box": [x0, y0,
    x1, y1], "head": (x0, x1), "face": (x, y, w, h) | None, "face_cy": float | None}}`` in decoded
    pixels (``frame_scale`` gives the factor back to source pixels). ``rgb`` is the decoder's buffer
    view: read it, never write to it, and copy it to keep it past the next frame."""

    k: int
    src_frame: int
    shot: int
    rgb: object
    tracks: dict


def frame_scale(info: dict, max_dimension: int = DECODE_MAX) -> tuple[float, float]:
    """``(kx, ky)``: multiply a decoded-pixel x or y by these to get source pixels."""
    dw, dh = decoded_size(info["width"], info["height"], max_dimension)
    return info["width"] / dw, info["height"] / dh


def iter_person_tracks(
    path: str,
    first: int,
    count: int,
    *,
    info: dict | None = None,
    analysis_fps: float = 10.0,
    subject: str = "person",
    models: Models | None = None,
    detector: str = DEFAULT_MODEL,
    device: str = "auto",
    cut_frames: Sequence[int] = (),
    faces: bool = True,
    max_dimension: int = DECODE_MAX,
    on_frame: Callable[[int], None] | None = None,
) -> Iterator[Frame]:
    """Stream the tracked subjects of ``count`` file frames from ``first``, one frame in memory at a time.

    ``cut_frames`` are file frames where a new shot starts: the tracker is reset there, so a track id
    is unique only within a shot (``Frame.shot``). ``subject`` is ``person``, ``face`` or a name in
    ``COCO``. Models are loaded here when ``models`` is None (never downloaded: a missing weights file
    raises ``ReframeUnavailable`` with the ``models fetch`` command). Nothing touches Resolve.
    """
    if subject not in SUBJECTS:
        raise InvalidAddress(f"subject must be one of {list(SUBJECTS)}, got {subject!r}")
    if info is None:
        from . import sam

        info = sam.probe_video(path)
    if models is None:
        models = load_models(detector, pick_device(device), subject)
    size = decoded_size(info["width"], info["height"], max_dimension)
    bounds = [first, *sorted(c for c in cut_frames if c > first), first + count]
    shot = 0
    models.tracker.reset()
    for k, src, rgb in iter_frames(path, first, count, info, analysis_fps, size):
        while shot + 1 < len(bounds) - 1 and src >= bounds[shot + 1]:
            shot += 1
            models.tracker.reset()
        tracked = models.tracker.update(_read_row(models, rgb, subject))
        found = [] if (subject == "face" or not faces) else models.faces.faces(rgb)
        row = {}
        for tid, box in tracked:
            face = None
            if subject == "face":
                face = (box[0], box[1], box[2] - box[0], box[3] - box[1])
            else:
                for f in found:
                    cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
                    if box[0] <= cx <= box[2] and box[1] <= cy <= box[1] + 0.4 * (box[3] - box[1]):
                        face = tuple(f[:4])
            row[tid] = {
                "box": box,
                "head": head_span(box, face),
                "face": face,
                "face_cy": None if face is None else face[1] + face[3] / 2,
            }
        if on_frame:
            on_frame(1)
        yield Frame(k, src, shot, rgb, row)


# ---------------------------------------------------------------------------
# Analysis of one item
# ---------------------------------------------------------------------------


def _src_at(k: int, first: int, count: int, fps: float, afps: float) -> int:
    return first + min(count - 1, int(round(k * fps / afps)))


def _cache_key(item: dict, params: dict, cache: dict, cuts: Sequence[int]) -> str:
    st = os.stat(item["media_path"])
    blob = json.dumps(
        [
            os.path.realpath(item["media_path"]),
            st.st_size,
            st.st_mtime_ns,
            item["source_first"],
            item["frames"],
            params["analysis_fps"],
            params["subject"],
            cache["detector"],
            cache["device"],
            list(cuts),
        ]
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _cache_load(cache: dict | None, key: str):
    if not cache or not cache.get("dir"):
        return None
    path = os.path.join(cache["dir"], key + ".json")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        rows = [
            {
                int(t): {
                    "box": v["box"],
                    "head": tuple(v["head"]),
                    "face": None if v["face"] is None else tuple(v["face"]),
                    "face_cy": v["face_cy"],
                }
                for t, v in row.items()
            }
            for row in data["rows"]
        ]
        return rows, data["src_of"], data["shot_of"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _cache_save(cache: dict | None, key: str, rows, src_of, shot_of) -> None:
    if not cache or not cache.get("dir"):
        return
    with contextlib.suppress(OSError):
        os.makedirs(cache["dir"], exist_ok=True)
        path = os.path.join(cache["dir"], key + ".json")
        with open(path + ".part", "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "src_of": src_of, "shot_of": shot_of}, fh)
        os.replace(path + ".part", path)


def grab_frames(
    path: str, srcs: Sequence[int], info: dict, size: tuple[int, int]
) -> dict[int, object]:
    """``{source frame: RGB array}`` for single frames (the sheet cells of a run whose tracks came
    from the cache, so nothing was decoded)."""
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ResolveError("ffmpeg was not found; install it (brew install ffmpeg)")
    w, h = size
    out = {}
    for src in srcs:
        cmd = proc.ffmpeg_cmd(
            "-ss", f"{max(0.0, (src - 0.5) / info['fps']):.6f}", "-i", path, "-an", "-frames:v", "1",
            "-vf", f"scale={w}:{h}:flags=bicubic", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ffmpeg=ffmpeg,
        )  # fmt: skip
        res = subprocess.run(  # noqa: S603 - argv list built above
            cmd, stdin=subprocess.DEVNULL, capture_output=True, env=proc.child_env(), timeout=120
        )
        if len(res.stdout) == w * h * 3:
            out[src] = np.frombuffer(res.stdout, dtype=np.uint8).reshape(h, w, 3)
    return out


def analyse_item(
    item: dict,
    params: dict,
    models,
    find_cuts: Callable[[str, int, int], list[int]] | None,
    progress: Callable[[int], None] | None = None,
    cache: dict | None = None,
) -> tuple[dict, dict]:
    """Detect, track and frame one item. Returns ``(plan_item, scratch)``; ``scratch`` holds what
    the sheets need (thumbnails, the tracks and windows at the sheet frames) and is not saved.

    ``models`` is a :class:`Models` or a function that returns one (called only when the tracks are
    not in the cache). ``cache`` is ``{dir, detector, device}``: the tracks of a run are kept by file,
    range, rate, subject, model and cuts, so a re-plan with another rule or ``subject_track`` reads
    the same ids instead of detecting again (ids from a second detection could differ).
    """
    afps = params["analysis_fps"]
    info = item["info"]
    sw, sh = info["width"], info["height"]
    dw, dh = decoded_size(sw, sh)
    kx, ky = sw / dw, sh / dh
    aspect = params["aspect"]
    zoom = params["zoom"]
    crop_w, crop_h = crop_size(dw, dh, aspect, zoom)
    first, count, fps = item["source_first"], item["frames"], info["fps"]
    last = first + count - 1
    subject = params["subject"]
    warnings: list[str] = []
    if crop_w >= dw - 0.5:
        return (
            {
                **_plan_stub(item),
                "shots": [],
                "warnings": [
                    "the source is not wider than the target frame at this zoom: nothing to reframe"
                ],
                "skip": True,
            },
            {},
        )

    # Shot cuts: file frames where an incoming shot starts, inside (first, last].
    cuts: list[int] = []
    if find_cuts is not None:
        try:
            cuts = sorted(
                {c for c in find_cuts(item["media_path"], first, last) if first < c <= last}
            )
        except ResolveError as exc:
            warnings.append(f"shot cuts inside this item were not looked for ({exc})")
    else:
        warnings.append(
            "shot cuts inside this item were not looked for (the shots extra is not installed)"
        )
    bounds = [first, *cuts, last + 1]
    n_shots = len(bounds) - 1

    n_expected = max(1, int(count / fps * afps))
    sheet_at = {int(round(v)) for v in np.linspace(0, n_expected - 1, min(SHEET_CELLS, n_expected))}
    thumb_w = SHEET_CELL_W
    thumbs: dict[int, object] = {}
    rows: list[dict] = []
    src_of: list[int] = []
    shot_of: list[int] = []
    key = _cache_key(item, params, cache, cuts) if cache else None
    hit = _cache_load(cache, key) if key else None
    if hit:
        rows, src_of, shot_of = hit
        if progress:
            progress(len(rows))
        grabbed = grab_frames(
            item["media_path"],
            [src_of[k] for k in sorted(sheet_at) if k < len(src_of)],
            info,
            (dw, dh),
        )
        for k in sheet_at:
            if k < len(src_of) and src_of[k] in grabbed:
                thumbs[k] = _thumb(grabbed[src_of[k]], thumb_w)
        warnings.append(
            "the tracks came from the cache of an earlier run (same file, range, model and cuts)"
        )
    else:
        live = models() if callable(models) else models
        for fr in iter_person_tracks(
            item["media_path"], first, count, info=info, analysis_fps=afps, subject=subject,
            models=live, cut_frames=cuts, faces=True, on_frame=progress,
        ):  # fmt: skip
            rows.append(fr.tracks)
            src_of.append(fr.src_frame)
            shot_of.append(fr.shot)
            if fr.k in sheet_at:
                thumbs[fr.k] = _thumb(fr.rgb, thumb_w)
        if key:
            _cache_save(
                cache,
                key,
                [
                    {
                        str(t): {"box": v["box"], "head": list(v["head"]), "face": None if v["face"] is None else list(v["face"]), "face_cy": v["face_cy"]}
                        for t, v in row.items()
                    }
                    for row in rows
                ],
                src_of,
                shot_of,
            )  # fmt: skip
    n = len(rows)
    afps_eff = afps
    min_len = max(1, int(round(params["min_hold_s"] * afps_eff)))
    wanted_tracks = (params.get("subject_track") or {}).get(item["item_id"])
    try:
        gone = sorted(
            {s for s, _ in parse_wanted_tracks(wanted_tracks) if s is not None and s >= n_shots}
        )
    except ValueError:
        gone = []  # reported per shot by _wanted_track
    if gone:
        warnings.append(
            f"subject_track names shot(s) {[f's{s}' for s in gone]} but this item has {n_shots} "
            f"shot(s) (s0 to s{n_shots - 1}): those entries were ignored"
        )

    shots_out, xs_all, lo_all, hi_all, ys_all, found_all = [], [], [], [], [], []
    hold_of = np.zeros(n)  # window centre per analysis frame (decoded px)
    hold_y = [None] * n  # window centre y per frame (None: the full height)
    follow_of = np.zeros(n)
    subject_of_shot: dict[int, object] = {}
    all_holds: list[
        tuple[int, int, int, float, float | None]
    ] = []  # shot, a, b, centre_x, centre_y
    for s in range(n_shots):
        idx = [i for i in range(n) if shot_of[i] == s]
        if not idx:
            continue
        a, b = idx[0], idx[-1]
        srows = rows[a : b + 1]
        wanted, wnote = _wanted_track(wanted_tracks, s, n_shots)
        subj, scores, ambiguous, note = pick_subject(srows, params["rule"], dw, wanted)
        shot_warnings = [w for w in (wnote, note) if w]
        series = subject_series(srows, subj, dw, crop_w)
        if subj == "group" and series["too_wide"] > 0.5:
            subj, scores, _, _ = pick_subject(srows, "largest", dw)
            series = subject_series(srows, subj, dw, crop_w)
            shot_warnings.append("the group is wider than the crop; framed the largest person")
        subject_of_shot[s] = subj
        if subj is None:
            shot_warnings.append("no_subject: framed at the centre")
        if series["too_wide"] > 0.1:
            shot_warnings.append(
                f"too_wide: the head is wider than the crop on {series['too_wide']:.0%} of frames; "
                "the window centres on it"
            )
        if series["reassociated"] > 0:
            shot_warnings.append(
                f"the tracker lost the chosen id; {series['reassociated']:.0%} of the frames follow "
                "the nearest head instead (check the sheet)"
            )
        if series["left_frame"]:
            shot_warnings.append(
                f"the subject left the frame or was lost on {series['left_frame']} frame(s); the window holds"
            )
        xs, lo, hi = np.array(series["xs"]), np.array(series["lo"]), np.array(series["hi"])
        ys = list(series["ys"])
        hs = holds(xs, lo, hi, crop_w, dw, min_len)
        path = np.clip(smooth_zero_phase(xs, afps_eff), crop_w / 2, dw - crop_w / 2)
        follow_of[a : b + 1] = path
        for h0, h1, c in hs:
            hold_of[a + int(h0) : a + int(h1) + 1] = c
            cy = _centre_y(ys[int(h0) : int(h1) + 1], crop_h, dh, zoom)
            for k in range(a + int(h0), a + int(h1) + 1):
                hold_y[k] = cy
            all_holds.append((s, a + int(h0), a + int(h1), c, cy))
        seen_share = series["seen"] / max(len(srows), 1)
        shots_out.append(
            {
                "shot": s,
                "first": int(bounds[s]),
                "last": int(bounds[s + 1] - 1),
                "subject": {
                    "track": subj if subj != "group" else "group",
                    "rule": params["rule"],
                    "seen": round(seen_share, 3),
                    "ambiguous": ambiguous,
                    "reassociated": round(series["reassociated"], 3),
                    "scores": {str(k): v for k, v in scores.items()},
                },
                "warnings": shot_warnings,
                "_a": a,
                "_b": b,
            }
        )
        xs_all += list(xs)
        lo_all += list(lo)
        hi_all += list(hi)
        ys_all += ys
        found_all += series["found"]

    # Holds as source frame ranges (inclusive): each starts where its first analysis frame begins (a
    # shot's first hold at the exact cut) and ends one frame before the next hold; they tile the item.
    starts = []
    first_idx = {r["shot"]: r["_a"] for r in shots_out}
    for s, a, _b, _c, _cy in all_holds:
        starts.append(
            int(bounds[s])
            if a == first_idx[s]
            else _boundary(a, first, count, fps, afps_eff, bounds[s])
        )
    starts[0] = first
    hold_rows: list[dict] = []
    for pos, (s, ha, hb, c, cy) in enumerate(all_holds):
        last_src = starts[pos + 1] - 1 if pos + 1 < len(starts) else last
        hold_rows.append(
            {
                "shot": s,
                "head_x": round(float(np.median(xs_all[ha : hb + 1])) * kx, 2),
                "source_first": starts[pos],
                "source_last": max(starts[pos], last_src),
                "center_x": round(c * kx, 2),
                "center_y": None if cy is None else round(cy * ky, 2),
                "zoom": zoom,
            }
        )

    ic, inside = item_centre(xs_all, lo_all, hi_all, crop_w, dw)
    cy_item = _centre_y(ys_all, crop_h, dh, zoom)
    hold_inside = (
        float(
            np.mean(
                [
                    lo_all[i] >= hold_of[i] - crop_w / 2 and hi_all[i] <= hold_of[i] + crop_w / 2
                    for i in range(n)
                ]
            )
        )
        if n
        else 0.0
    )
    # One follow row per shot, tiling the item: a shot with no analysed frame (shorter than the
    # analysis step) is framed at the previous centre.
    by_shot = {r["shot"]: r for r in shots_out}
    follow_rows = []
    previous = sw / 2
    for s in range(n_shots):
        lo_f, hi_f = int(bounds[s]), int(bounds[s + 1] - 1)
        r = by_shot.get(s)
        if r:
            pts = [(src_of[i], float(follow_of[i]) * kx) for i in range(r["_a"], r["_b"] + 1)]
            keys = [[int(f), round(x, 2)] for f, x in decimate_path(pts, tolerance=1.5)]
            previous = keys[-1][1]
        else:
            keys = [[lo_f, round(previous, 2)]]
        follow_rows.append(
            {
                "shot": s,
                "source_first": lo_f,
                "source_last": hi_f,
                "center_y": None if cy_item is None else round(cy_item * ky, 2),
                "zoom": zoom,
                "keys": keys,
            }
        )
    for r in shots_out:
        r.pop("_a"), r.pop("_b")
    n_holds_item = len(hold_rows)
    reframe_cuts = [
        {
            "source_frame": hold_rows[i]["source_first"],
            "from_x": hold_rows[i - 1]["center_x"],
            "to_x": hold_rows[i]["center_x"],
        }
        for i in range(1, len(hold_rows))
        if hold_rows[i]["shot"] == hold_rows[i - 1]["shot"]
    ]
    plan_item = {
        **_plan_stub(item),
        "shots": shots_out,
        "holds": hold_rows,
        "item_framing": {
            "center_x": round(ic * kx, 2),
            "center_y": None if cy_item is None else round(cy_item * ky, 2),
            "zoom": zoom,
            "head_x": round(float(np.median(xs_all)) * kx, 2) if xs_all else None,
            "inside": round(inside, 3),
        },
        "follow": follow_rows,
        "hold_inside": round(hold_inside, 3),
        "reframe_cuts": reframe_cuts,
        "heads": [
            [src_of[i], round(xs_all[i] * kx, 2) if found_all[i] else None]
            for i in range(0, n, max(1, int(round(afps / 2))))
        ],
        "needs_split": n_holds_item > 1,
        "decoded": [dw, dh],
        "analysis_frames": n,
        "warnings": warnings,
    }
    if params.get("framing") == "item" and (problem := item_route_problem(plan_item)):
        warnings.append(problem)
    at = sorted(thumbs)
    scratch = {
        "thumbs": thumbs,
        "rows": {k: rows[k] for k in at},
        "shot_of": {k: shot_of[k] for k in at},
        "subject_of_shot": subject_of_shot,
        "hold_x": {k: float(hold_of[k]) for k in at},
        "hold_y": {k: hold_y[k] for k in at},
        "follow_x": {k: float(follow_of[k]) for k in at},
        "item_x": float(ic),
        "item_y": cy_item,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "size": (dw, dh),
    }
    return plan_item, scratch


def _thumb(rgb, width: int):
    """A downscaled copy of a decoded frame for the sheets (read-only use), with its scale kept."""
    from PIL import Image

    im = Image.fromarray(rgb).convert("RGB")
    scale = width / im.width
    return im.resize((width, max(1, int(round(im.height * scale))))), scale


def _plan_stub(item: dict) -> dict:
    return {
        "item_id": item["item_id"],
        "name": item.get("name", ""),
        "track": item.get("track", 1),
        "media_path": item["media_path"],
        "source_first": item["source_first"],
        "source_last": item["source_first"] + item["frames"] - 1,
        "record_first": item.get("record_first"),
        "frames": item["frames"],
        "source_size": [item["info"]["width"], item["info"]["height"]],
        "fps": item["info"]["fps"],
    }


_TRACK_ENTRY = re.compile(r"s?(\d+):(\d+)|(\d+)", re.IGNORECASE)


def parse_wanted_tracks(wanted) -> list[tuple[int | None, int]]:
    """``[(shot or None, track id), ...]`` from the forms ``subject_track`` takes for one item: an id
    (``5`` or ``"5"``), ``"s<shot>:<id>"``, a list of those, or ``{"s<shot>": id}``. A plain id has
    shot None. Raises ValueError naming the entry that is none of these."""
    if wanted is None:
        return []
    if isinstance(wanted, dict):
        out = []
        for k, v in wanted.items():
            m = re.fullmatch(r"s?(\d+)", str(k).strip(), re.IGNORECASE)
            if not m or isinstance(v, bool) or not str(v).strip().isdigit():
                raise ValueError(f"{k!r}: {v!r} (use {{'s<shot>': <id>}})")
            out.append((int(m.group(1)), int(str(v).strip())))
        return out
    entries = list(wanted) if isinstance(wanted, list | tuple) else [wanted]
    out = []
    for e in entries:
        m = None if isinstance(e, bool) else _TRACK_ENTRY.fullmatch(str(e).strip())
        if not m:
            raise ValueError(
                f"{e!r} (use an id, 's<shot>:<id>', a list of those or {{'s<shot>': id}})"
            )
        out.append(
            (int(m.group(1)), int(m.group(2)))
            if m.group(1) is not None
            else (None, int(m.group(3)))
        )
    return out


def _wanted_track(wanted, shot: int, n_shots: int) -> tuple[int | None, str]:
    """The track the caller asked for in ``shot``, and a note when a request could not be used.

    Ids restart at every cut, so a plain id (``5`` or ``"5"``) is only unambiguous in an item of one
    shot. Otherwise name the shot: ``"s2:5"``, a list of those, or ``{"s2": 5}``."""
    try:
        entries = parse_wanted_tracks(wanted)
    except ValueError as exc:
        return None, f"subject_track was not understood and was ignored: {exc}"
    plain = None
    for label, tid in entries:
        if label == shot:
            return tid, ""
        if label is None:
            plain = tid
    if plain is not None:
        if n_shots == 1:
            return plain, ""
        return None, (
            f"track {plain} was given without a shot, and this item has {n_shots} shots (ids restart "
            "at every cut); use 's<shot>:<id>' from the sheet"
        )
    return None, ""


def _boundary(k: int, first: int, count: int, fps: float, afps: float, floor: int) -> int:
    """The file frame where analysis frame ``k`` begins (never before ``floor``)."""
    return max(int(floor), first + min(count - 1, int(round((k - 0.5) * fps / afps))))


def _centre_y(ys: Sequence, crop_h: float, frame_h: float, zoom: float) -> float | None:
    """Window centre y for ``zoom > 1``: the face a third from the top, clamped. None at zoom 1."""
    if zoom <= 1.0 + 1e-9:
        return None
    seen = [y for y in ys if y is not None]
    if not seen:
        return frame_h / 2
    face_cy = float(np.median(seen))
    centre = face_cy + crop_h / 6  # face at one third of the crop height from its top
    return float(min(max(centre, crop_h / 2), frame_h - crop_h / 2))


# ---------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------


def draw_sheets(
    plan_item: dict,
    scratch: dict,
    out_dir: str,
    stem: str,
    aspect: str = "9:16",
    route: str = "hold",
) -> dict:
    """Write ``<stem>-source.jpg`` (every track box numbered ``s<shot>:<id>``, the subject thick, the
    crop window of the ROUTE THAT WILL APPLY: the hold window for ``hold`` (blue), the one item window
    for ``item`` (blue), the smoothed path for ``follow`` (green), each with the height and vertical
    centre it will have at zoom above 1) and ``<stem>-crops.jpg`` (those windows cropped, side by
    side). Built from the frames kept in memory; no Resolve call."""
    from PIL import ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow before 10.1 has one size only
        font = ImageFont.load_default()
    thumbs = scratch.get("thumbs") or {}
    if not thumbs:
        return {}
    os.makedirs(out_dir, exist_ok=True)
    dw, dh = scratch["size"]
    crop_w, crop_h = scratch["crop_w"], scratch["crop_h"]
    colour = (0, 220, 90) if route == "follow" else (60, 140, 255)
    cells, crops = [], []
    for k in sorted(thumbs):
        thumb, f = thumbs[k]
        im = thumb.copy()
        draw = ImageDraw.Draw(im)
        s = scratch["shot_of"][k]
        subject = scratch["subject_of_shot"].get(s)
        for tid, t in scratch["rows"][k].items():
            hot = tid == subject or subject == "group"
            box = [v * f for v in t["box"]]
            draw.rectangle(
                box, outline=(255, 200, 0) if hot else (150, 150, 150), width=4 if hot else 2
            )
            draw.text((box[0] + 4, box[1] + 4), f"s{s}:{tid}", fill=(255, 255, 0), font=font)
        if route == "follow":
            cx, cy = scratch["follow_x"][k], None
        elif route == "item":
            cx, cy = scratch["item_x"], scratch["item_y"]
        else:
            cx, cy = scratch["hold_x"][k], scratch["hold_y"][k]
        x0, x1 = cx - crop_w / 2, cx + crop_w / 2
        y0, y1 = (0, dh) if cy is None else (cy - crop_h / 2, cy + crop_h / 2)
        win = [x0 * f, y0 * f, x1 * f - 1, y1 * f - 1]
        draw.rectangle(win, outline=colour, width=4)
        cells.append(im)
        crop = thumb.crop(tuple(int(round(v)) for v in (x0 * f, y0 * f, x1 * f, y1 * f)))
        crops.append(crop.resize((135, max(1, int(135 * crop.height / max(crop.width, 1))))))
    cell_w = cells[0].width
    cols = 4
    rows_n = (len(cells) + cols - 1) // cols
    from PIL import Image

    sheet = Image.new("RGB", (cell_w * cols, cells[0].height * rows_n))
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * cell_w, (i // cols) * cell.height))
    source = os.path.join(out_dir, f"{stem}-source.jpg")
    sheet.save(source, quality=80)
    strip = Image.new("RGB", (135 * len(crops), max(c.height for c in crops)))
    for i, crop in enumerate(crops):
        strip.paste(crop, (i * 135, 0))
    crops_path = os.path.join(out_dir, f"{stem}-crops.jpg")
    strip.save(crops_path, quality=80)
    return {"source": source, "crops": crops_path, "route": route}


def overview_sheet(strips: Sequence[tuple[str, str]], out_path: str) -> str | None:
    """One sheet for the timeline: a row per item (its crops strip). ``strips`` are ``(name, path)``."""
    from PIL import Image, ImageDraw

    rows = [(n, Image.open(p)) for n, p in strips if p and os.path.isfile(p)]
    if not rows:
        return None
    width = max(im.width for _, im in rows)
    height = sum(im.height + 16 for _, im in rows)
    sheet = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for name, im in rows:
        draw.text((4, y + 2), name[:80], fill=(230, 230, 230))
        sheet.paste(im, (0, y + 16))
        y += im.height + 16
    sheet.save(out_path, quality=80)
    return out_path


# ---------------------------------------------------------------------------
# The job body
# ---------------------------------------------------------------------------


def analyse(spec: dict) -> dict:
    """The job body: analyse every item in ``spec`` and write the plan and the sheets.

    ``spec``: ``{items, params, models, device, out_dir, plan_header, find_cuts, load, licence}``
    where ``items`` are the dicts ``analyse_item`` takes, ``find_cuts`` finds shot cuts in a file
    (or is None) and ``load`` replaces :func:`load_models` (tests). Reports progress as frames.
    Never touches Resolve.
    """
    started = time.time()
    params = spec["params"]
    load = spec.get("load") or load_models
    state = {"device": spec["device"], "models": None}
    notes = list(spec.get("notes", []))

    def get_models():
        """Load once, on the first item whose tracks are not cached; retry on cpu if the GPU fails."""
        if state["models"] is None:
            try:
                state["models"] = load(spec["detector"], state["device"], params["subject"])
            except ReframeUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001
                if state["device"] == "cpu":
                    raise
                notes.append(f"{state['device']} failed ({type(exc).__name__}); ran on cpu")
                state["device"] = "cpu"
                state["models"] = load(spec["detector"], "cpu", params["subject"])
        return state["models"]

    total = sum(
        max(1, int(it["frames"] / it["info"]["fps"] * params["analysis_fps"]))
        for it in spec["items"]
    )
    done = [0]

    def tick(n: int) -> None:
        done[0] += n
        jobs.report_progress(min(done[0], total), total)

    out_dir = spec["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    cache = {
        "dir": spec.get("cache_dir"),
        "detector": spec["detector"],
        "device": spec["device"],
    }
    items_out, scratches = [], []
    for item in spec["items"]:
        plan_item, scratch = analyse_item(
            item, params, get_models, spec.get("find_cuts"), tick, cache
        )
        items_out.append(plan_item)
        scratches.append(scratch)
    device = state["device"]
    route = effective_route(params.get("framing", "auto"), items_out)
    sheets, strips = [], []
    for n, (item, plan_item, scratch) in enumerate(
        zip(spec["items"], items_out, scratches, strict=True)
    ):
        if scratch:
            stem = f"{n + 1:02d}-{_slug(item.get('name') or item['item_id'])}"
            made = draw_sheets(plan_item, scratch, out_dir, stem, params["aspect"], route)
            plan_item["sheets"] = made
            sheets.append({"item_id": item["item_id"], **made})
            strips.append((item.get("name") or item["item_id"], made.get("crops", "")))
    overview = overview_sheet(strips, os.path.join(out_dir, "overview.jpg")) if strips else None
    detector_row = model_register.get_model(spec["detector"])
    face_row = model_register.get_model(FACE_MODEL)
    models_info = {
        "detector": {
            "id": detector_row.id,
            "sha256": detector_row.sha256,
            "licence": detector_row.licence,
            "device": device,
        },
        "tracker": {"id": "bytetrack", "package": "trackers", "licence": "Apache-2.0"},
        "faces": {
            "id": face_row.id,
            "sha256": face_row.sha256,
            "licence": face_row.licence,
            "note": "model files MIT; trained on WIDER FACE, whose images are for non-commercial research",
        },
    }
    plan = {
        "version": PLAN_VERSION,
        **spec["plan_header"],
        "models": models_info,
        "params": params,
        "route": route,
        "items": items_out,
        "warnings": [w for i in items_out for w in i.get("warnings", [])],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    plan_path = os.path.join(out_dir, "plan.json")
    tmp = plan_path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=1)
    os.replace(tmp, plan_path)
    cuts = sum(len(i.get("reframe_cuts", [])) for i in items_out)
    return {
        "plan": plan_path,
        "out_dir": out_dir,
        "overview": overview,
        "sheets": sheets,
        "items": [
            {
                "item_id": i["item_id"],
                "name": i["name"],
                "shots": len(i.get("shots", [])),
                "holds": len(i.get("holds", [])),
                "needs_split": i.get("needs_split", False),
                "hold_inside": i.get("hold_inside"),
                "item_inside": (i.get("item_framing") or {}).get("inside"),
                "subjects": [
                    {
                        "shot": s["shot"],
                        "track": s["subject"]["track"],
                        "seen": s["subject"]["seen"],
                        "ambiguous": s["subject"]["ambiguous"],
                    }
                    for s in i.get("shots", [])
                ],
                "warnings": i.get("warnings", [])
                + [w for s in i.get("shots", []) for w in s["warnings"]],
            }
            for i in items_out
        ],
        "reframe_cuts": cuts,
        "models": models_info,
        "route": route,
        "seconds": round(time.time() - started, 1),
        "notes": notes,
        "next": "look at overview and each -source.jpg / -crops.jpg, then cutmaster_auto_reframe(apply_plan=<plan>)",
    }


def _slug(text: str) -> str:
    keep = "".join(c if c.isalnum() or c in "-_" else "-" for c in str(text))[:40].strip("-")
    return keep or "item"
