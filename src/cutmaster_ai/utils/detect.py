"""Open-vocabulary detection: words in, boxes out (L7-O-014, masks from words).

The third place that touches torch (after ``utils.sam`` and ``utils.depth``). ``locate`` decodes the
prompt frame of each text object with the ffmpeg helpers ``utils.sam`` already has, runs one
open-vocabulary detector on it ("a phone", "a hand"), keeps the boxes that clear a score, and hands
them back as SAM 2.1 box prompts. ``cutmaster_segment_object`` then follows each box through the
shot. The detector never produces a matte itself; it only decides where SAM is prompted.

Detector decision (L7-O-014, measured on a real 1280x720 frame, recorded in docs/THIRD_PARTY.md):

* ``owlv2`` = ``google/owlv2-base-patch16-ensemble`` (Apache-2.0), the default. On five frames of
  one shot it found the phone (score 0.77 to 0.79) and the hand (0.19 to 0.31), returned nothing
  above 0.03 for objects that were not there ("a dog", "a bicycle"), and took 0.27 s a frame.
* ``grounding-dino-tiny`` and ``grounding-dino-base`` (``IDEA-Research``, Apache-2.0) are offered.
  Their boxes are as good (the hand box reaches the fingertips slightly better), but they
  hallucinate: "a dog" scored 0.33 to 0.37 on a frame with no dog, a box over the whole frame, which
  is above the usual 0.35 cut. They are 2 to 10 times slower. Pick one when OWLv2 misses a rare noun.
* Any other Hugging Face id of an OWLv2, OWL-ViT or Grounding DINO model is accepted as given
  (its licence is yours to check).
* float32 on Apple ``mps`` when available, else ``cpu``; a run that fails on ``mps`` is repeated on
  ``cpu`` and the result says so. Weights come from the Hugging Face cache on first use and are
  never part of this package. The three named detectors are pinned to the Hub revision that was
  measured (``revision``); an id given as is loads from its default branch.

A score is not a probability and means something different for each detector, so each has its own
default cut (``min_score``) and its own "low" line below which the result warns. Zero matches and
several matches are reported, never guessed: with ``matches="best"`` the top box is used and the
others are listed; with ``matches="all"`` every distinct box becomes its own object.

Install the optional extra: ``pip install 'cutmaster-ai[sam]'`` (the same torch and transformers).
Nothing here imports torch until a detector is built, so the rest of the package and the offline
tests never need it.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..errors import InvalidAddress, ResolveError
from . import sam
from .lazy_numpy import np

__all__ = [
    "DEFAULT_DETECTOR",
    "DETECTORS",
    "MATCH_MODES",
    "Detection",
    "DetectorUnavailable",
    "Located",
    "check_options",
    "detector_info",
    "licence_note",
    "locate",
    "nms",
    "select",
]

#: Detector name -> the Hugging Face model and its pinned revision (the snapshot that was measured), family, licence, the cut below which a box is not a
#: match, and the score under which a match is reported as low (see the module notes).
DETECTORS = {
    "owlv2": {
        "model": "google/owlv2-base-patch16-ensemble",
        "revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "family": "owlv2",
        "licence": "Apache-2.0",
        "min_score": 0.10,
        "low_score": 0.20,
    },
    "grounding-dino-tiny": {
        "model": "IDEA-Research/grounding-dino-tiny",
        "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "family": "grounding-dino",
        "licence": "Apache-2.0",
        "min_score": 0.40,
        "low_score": 0.60,
    },
    "grounding-dino-base": {
        "model": "IDEA-Research/grounding-dino-base",
        "revision": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        "family": "grounding-dino",
        "licence": "Apache-2.0",
        "min_score": 0.40,
        "low_score": 0.60,
    },
}
DEFAULT_DETECTOR = "owlv2"
MATCH_MODES = ("best", "all")

#: Longest side the prompt frame is decoded at for the detector. OWLv2 pads to a square of 960 and
#: Grounding DINO resizes to 800 on the short side, so more pixels cost decode time only.
_DETECT_MAX_DIMENSION = 1280
#: Boxes of one label that overlap more than this are one object (several boxes per object is normal).
_NMS_IOU = 0.5
_BOX_COLOURS = ((0, 200, 90), (230, 40, 40), (60, 120, 255), (255, 190, 0), (200, 60, 220))


class DetectorUnavailable(ResolveError):
    """torch, transformers or the weights are missing, so the detector cannot run."""

    code = "DETECTOR_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[sam]' (torch, torchvision, "
        "transformers). The detector weights download once on first use. Give a box or points "
        "instead of text to segment without a detector."
    )


@dataclass
class Detection:
    """One box a detector returned: ``box`` is ``(x0, y0, x1, y1)`` in the pixels of the image given."""

    label: str
    score: float
    box: tuple[float, float, float, float]


@dataclass
class Located:
    """What ``locate`` found for a list of text objects."""

    per_object: dict  # name -> {"matches": [Detection], "others": [Detection], "frame": int, ...}
    overlays: dict  # file frame -> PNG path
    detector: str
    model: str
    device: str
    seconds: float
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def detector_info(detector: str = DEFAULT_DETECTOR) -> dict:
    """``{name, model, family, licence, min_score, low_score}`` for a name or a Hugging Face id."""
    key = (detector or DEFAULT_DETECTOR).strip()
    if key in DETECTORS:
        return {"name": key, **DETECTORS[key]}
    low = key.lower()
    if "/" in key and not key.startswith(("-", "/", ".")):
        family = (
            "owlv2"
            if "owlv2" in low
            else "owlvit"
            if "owlvit" in low
            else "grounding-dino"
            if "grounding-dino" in low or "grounding_dino" in low
            else None
        )
        if family:
            base = DETECTORS["owlv2" if family.startswith("owl") else "grounding-dino-tiny"]
            return {
                "name": key,
                "model": key,
                "revision": None,
                "family": family,
                "licence": "unknown: read the model card on huggingface.co",
                "min_score": base["min_score"],
                "low_score": base["low_score"],
            }
    raise InvalidAddress(
        f"detector must be one of {sorted(DETECTORS)} or a Hugging Face id of an OWLv2, OWL-ViT or "
        f"Grounding DINO model, got {detector!r}"
    )


def check_options(detector: str, min_score: float, matches: str) -> dict:
    """Refuse a bad detector name, score or match mode; return the detector's info."""
    info = detector_info(detector)
    if matches not in MATCH_MODES:
        raise InvalidAddress(f"matches must be one of {MATCH_MODES}, got {matches!r}")
    if isinstance(min_score, bool) or not isinstance(min_score, int | float):
        raise InvalidAddress(f"min_score must be a number from 0 to 1, got {min_score!r}")
    if not 0.0 <= float(min_score) < 1.0:
        raise InvalidAddress(
            f"min_score must be from 0 to 1 (0 = the detector's own cut), got {min_score!r}"
        )
    return info


def licence_note(info: dict) -> str | None:
    """A one-line warning when the detector's licence is not one this package knows, else None."""
    if info["licence"].startswith("unknown"):
        return f"{info['model']} is not a detector CutMaster knows; check its licence before commercial use."
    return None


def pick_device(request: str = "auto") -> str:
    """``mps`` when torch has it, else ``cpu``; the choice and its overrides are SAM's."""
    try:
        return sam.pick_device(request)
    except sam.SamUnavailable as exc:
        raise DetectorUnavailable(str(exc)) from exc


# ---------------------------------------------------------------------------
# Predictor (the only torch code)
# ---------------------------------------------------------------------------


class Detector:
    """OWLv2 or Grounding DINO through ``transformers``. ``detect`` returns boxes for each query."""

    def __init__(self, detector: str, device: str):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise DetectorUnavailable(f"{exc.name or exc} is not installed") from exc
        self.torch = torch
        self.device = device
        self.info = detector_info(detector)
        cache = sam._cache_dir()
        kwargs = {"cache_dir": cache} if cache else {}
        if self.info["revision"]:  # the snapshot that was measured, not whatever main is today
            kwargs["revision"] = self.info["revision"]
        try:
            self.processor = AutoProcessor.from_pretrained(self.info["model"], **kwargs)
            self.model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(self.info["model"], **kwargs)
                .to(device, dtype=torch.float32)
                .eval()
            )
        except OSError as exc:
            raise DetectorUnavailable(
                f"could not load {self.info['model']} (first use downloads it from huggingface.co): {exc}"
            ) from exc

    def detect(self, frame, queries: Sequence[str], floor: float) -> list[Detection]:
        """Every box of every query scoring at least ``floor``, best first."""
        from PIL import Image

        img = Image.fromarray(frame)
        proc_, model, dev = self.processor, self.model, self.device
        found: list[Detection] = []
        with self.torch.inference_mode():
            if self.info["family"].startswith("owl"):
                inputs = proc_(text=[list(queries)], images=img, return_tensors="pt").to(dev)
                out = model(**inputs)
                side = max(img.size)  # the model pads the frame to a square
                res = proc_.post_process_grounded_object_detection(
                    out, threshold=floor, target_sizes=[(side, side)], text_labels=[list(queries)]
                )[0]
                for label, score, box in zip(
                    res["text_labels"], res["scores"], res["boxes"], strict=True
                ):
                    found.append(_clip(label, float(score), box.tolist(), img.size))
            else:
                for query in queries:  # one query per pass: a phrase maps back to its own label
                    inputs = proc_(
                        images=img, text=query.rstrip(".") + ".", return_tensors="pt"
                    ).to(dev)
                    out = model(**inputs)
                    res = proc_.post_process_grounded_object_detection(
                        out,
                        inputs.input_ids,
                        threshold=floor,
                        text_threshold=floor,
                        target_sizes=[img.size[::-1]],
                    )[0]
                    for score, box in zip(res["scores"], res["boxes"], strict=True):
                        found.append(_clip(query, float(score), box.tolist(), img.size))
        return sorted(found, key=lambda d: -d.score)

    def close(self) -> None:
        torch = self.torch
        self.model = self.processor = None
        if self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def _clip(label: str, score: float, box, size) -> Detection:
    w, h = size
    x0, y0, x1, y1 = box
    return Detection(
        label, score, (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1))
    )


def load_detector(detector: str, device: str) -> Detector:
    """Build the real detector. Tests replace this to run without torch."""
    return Detector(detector, device)


# ---------------------------------------------------------------------------
# Choosing boxes (numpy only)
# ---------------------------------------------------------------------------


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets: Sequence[Detection], iou: float = _NMS_IOU) -> list[Detection]:
    """Drop a box that overlaps a better one of the same label by more than ``iou``."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if all(k.label != d.label or _iou(k.box, d.box) <= iou for k in kept):
            kept.append(d)
    return kept


def select(dets: Sequence[Detection], label: str, min_score: float) -> tuple[list, list]:
    """``(matches, below)`` for one label: distinct boxes at or above ``min_score``, best first, and
    the best few boxes that fell short (so a zero-match report can say how close it came)."""
    solid = [d for d in dets if d.box[2] - d.box[0] >= 1.0 and d.box[3] - d.box[1] >= 1.0]
    mine = nms([d for d in solid if d.label == label])
    return [d for d in mine if d.score >= min_score], [d for d in mine if d.score < min_score][:3]


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------


def draw_overlay(frame, rows: list[dict], out_path: str) -> str:
    """A PNG of the prompt frame with every object's boxes: the chosen one thick, the rest thin.

    ``rows`` is one dict per object: ``{name, matches: [Detection], chosen: [indices]}``. Each
    box carries its label and score, so the user can see what was picked and what was passed over.
    """
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
    draw = ImageDraw.Draw(img)
    thick = max(3, round(max(img.size) / 400))
    for k, row in enumerate(rows):
        colour = _BOX_COLOURS[k % len(_BOX_COLOURS)]
        for i, d in enumerate(row["matches"]):
            chosen = i in row["chosen"]
            x0, y0, x1, y1 = d.box
            width = thick if chosen else max(1, thick // 3)
            draw.rectangle([x0, y0, x1, y1], outline=colour, width=width)
            tag = f"{row['name']} {d.score:.2f}" + ("" if chosen else " (not used)")
            tw = draw.textlength(tag)
            draw.rectangle([x0, y0, x0 + tw + 8, y0 + 16], fill=colour)
            draw.text((x0 + 4, y0 + 2), tag, fill=(255, 255, 255))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _run(detector_obj, frames: dict, wanted: dict, floor: float) -> dict:
    """``{file frame: [Detection]}`` for every frame in ``frames``, asking only for its labels."""
    return {
        f: detector_obj.detect(img, sorted(wanted[f]), floor) for f, img in sorted(frames.items())
    }


def locate(
    path: str,
    items: Sequence[dict],
    *,
    detector: str = DEFAULT_DETECTOR,
    device: str = "auto",
    min_score: float = 0.0,
    matches: str = "best",
    max_dimension: int = _DETECT_MAX_DIMENSION,
    out_dir: str | None = None,
    stem: str = "detect",
) -> Located:
    """Find each text object on its prompt frame and return its box(es) in the file's own pixels.

    ``items`` is ``[{"name": "hand", "text": "a hand", "file_frame": 120}, ...]``; ``file_frame`` is
    a frame of the media file. ``min_score`` of 0 takes the detector's own cut. With
    ``matches="best"`` an object gets its best box; with ``"all"`` every distinct box. The result's
    ``per_object[name]`` has ``matches`` (every box at or above the cut, best first),
    ``used`` (the indices handed to SAM), ``below`` (the near misses) and ``status``
    (``matched``, ``multiple`` or ``no_match``). An overlay PNG per prompt frame lands in
    ``out_dir`` when it is given.
    """
    if not items:
        raise InvalidAddress("give at least one text object to locate")
    info = check_options(detector, min_score, matches)
    cut = float(min_score) or info["min_score"]
    low_line = max(info["low_score"], cut)
    floor = max(0.02, cut * 0.5)

    started = time.monotonic()
    video = sam.probe_video(path)
    frames: dict[int, object] = {}
    wanted: dict[int, set] = {}
    for it in items:
        wanted.setdefault(it["file_frame"], set()).add(it["text"])
        if it["file_frame"] not in frames:
            frames[it["file_frame"]] = sam.decode_range(
                path, it["file_frame"], 1, video, max_dimension
            )[0]
    h, w = next(iter(frames.values())).shape[:2]
    sx, sy = video["width"] / w, video["height"] / h  # detector pixels -> the file's pixels

    notes: list[str] = []
    chosen = pick_device(device)
    used = chosen
    det = load_detector(detector, chosen)
    try:
        try:
            found = _run(det, frames, wanted, floor)
        except DetectorUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - an mps failure is retried on cpu
            if chosen != "mps":
                raise
            notes.append(f"mps failed ({type(exc).__name__}: {exc}); repeated on cpu")
            det.close()
            used = "cpu"
            det = load_detector(detector, "cpu")
            found = _run(det, frames, wanted, floor)
    finally:
        det.close()

    per_object: dict = {}
    overlay_rows: dict[int, list] = {}
    for it in items:
        dets = found[it["file_frame"]]
        ok, below = select(dets, it["text"], cut)
        use = list(range(len(ok))) if matches == "all" else list(range(min(1, len(ok))))
        status = "no_match" if not ok else "multiple" if len(ok) > 1 else "matched"
        warnings = []
        if not ok:
            near = f"; the best box that fell short scored {below[0].score:.2f}" if below else ""
            warnings.append(
                f"{it['name']}: no match for {it['text']!r} on frame {it['file_frame']} at score "
                f">= {cut:g}{near}. Rephrase it (a plain noun phrase such as 'a phone'), lower "
                "min_score, try another detector, or give a box or points."
            )
        else:
            if len(ok) > 1 and matches == "best":
                rest = ", ".join(f"{d.score:.2f}" for d in ok[1:])
                warnings.append(
                    f"{it['name']}: {len(ok)} boxes match {it['text']!r}; used the best "
                    f"({ok[0].score:.2f}), also found {rest}. Look at the overlay; matches='all' "
                    "takes every box, or give a box to pick one."
                )
            if ok[0].score < low_line:
                warnings.append(
                    f"{it['name']}: the best score for {it['text']!r} is {ok[0].score:.2f}, under "
                    f"{low_line:g}, low for {info['name']}; check the overlay before trusting it."
                )
        per_object[it["name"]] = {
            "text": it["text"],
            "file_frame": it["file_frame"],
            "status": status,
            "matches": [
                Detection(
                    d.label, d.score, (d.box[0] * sx, d.box[1] * sy, d.box[2] * sx, d.box[3] * sy)
                )
                for d in ok
            ],
            "used": use,
            "below": [
                Detection(
                    d.label, d.score, (d.box[0] * sx, d.box[1] * sy, d.box[2] * sx, d.box[3] * sy)
                )
                for d in below
            ],
            "warnings": warnings,
        }
        overlay_rows.setdefault(it["file_frame"], []).append(
            {"name": it["name"], "matches": ok, "chosen": use}
        )

    groups: dict = {}
    for it in items:
        groups.setdefault((it["file_frame"], it["text"].strip().lower()), []).append(it["name"])
    for (frame, text), names in groups.items():
        if len(names) > 1:
            for n in names:
                per_object[n]["warnings"].append(
                    f"{n}: {names} use the phrase {text!r} on frame {frame}, so they get the same "
                    "box and the same matte; give them different phrases or boxes"
                )

    overlays: dict[int, str] = {}
    if out_dir:
        for f, rows in overlay_rows.items():
            overlays[f] = draw_overlay(
                frames[f], rows, os.path.join(out_dir, f"{stem}-detect-f{f}.png")
            )
    return Located(
        per_object=per_object,
        overlays=overlays,
        detector=info["name"],
        model=info["model"],
        device=used,
        seconds=round(time.monotonic() - started, 3),
        notes=notes,
    )
