"""Body tracking (rotomation slice 1): 2D pose per person, an overlay clip, joint-driven Fusion keys.

``cutmaster_track_body`` finds the people in a timeline item or clip range (RF-DETR and ByteTrack,
the same code as the reframe tool: ``utils/reframe.iter_person_tracks``), estimates the 17 COCO
keypoints of each person on each frame with ViTPose (``utils/pose.py``), splits the work at shot cuts,
smooths each joint, and writes in a background job: one pose file per track, an overlay clip with
alpha (skeleton, glow or trail on named joints) that ``cutmaster_place_matte`` places, and a contact
sheet. Resolve is read once, before the job starts; the job never touches it.

``cutmaster_attach_joint`` is the second, short call under the gate: it writes Fusion Point keyframes
so a tool input in the item's comp (a glow's ``Center``, a mask's ``Center``) follows a joint, reads
the keys back and exports frames to check where the joint is.

Frame numbers are offsets from the first visible frame of a timeline item (0 = its first frame on the
timeline), the same space ``cutmaster_segment_object`` uses. A pose file records which file frame its
first sample is (``source.file_first`` + ``range.first_frame``), so ``cutmaster_attach_joint`` keys the
right frames even when the item was re-trimmed since, and refuses a pose from another clip.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from .. import addressing, compat
from ..config import mcp
from ..errors import (
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from ..tools import fusion as fu
from ..tools import fusion_anim as fa
from ..utils import (
    body3d,
    bodyfit,
    bodypasses,
    jobs,
    machine,
    matte,
    media,
    model_advice,
    model_backend,
    model_fetch,
    model_lock,
    paths,
    pose,
    pose_draw,
    proc,
    reframe,
)
from ..utils import sam as _sam
from ..utils.lazy_numpy import np
from .matting import _source_range

DEFAULT_POSE_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports", "pose")

#: Tracks seen on fewer analysed frames than this are dropped: a one-frame detection is not a person.
MIN_TRACK_FRAMES = 3
#: Analysis frames decoded and tracked before ``first_frame`` (never posed, never written) so the
#: tracker has confirmed the people by the first frame asked for. ByteTrack needs about three frames to
#: confirm a person; a short range (3 frames) used to come back with no track at all. Only as many as
#: the file has before the range and its shot allows (none at the file's first frame or just after a cut).
PREROLL_FRAMES = 6
#: Under this many frames a range may still come back empty (the pre-roll cannot always be had).
MIN_RANGE_FRAMES = 10
#: Seconds a frame costs, from the measured numbers on an M4 Pro (detector, tracker and decode; ViTPose
#: per person on a 1280x720 decode; the overlay writer per pixel of a skeleton clip: 0.0265 s a 720p frame).
_BASE_S, _PER_PERSON_S, _OVERLAY_S_PER_PIXEL = 0.06, 0.06, 2.9e-8
#: The people on a typical shot, for the estimate only.
_TYPICAL_PEOPLE = 2
#: The most frames one run takes (the overlay clip, the pose arrays and the time all grow with it).
MAX_FRAMES = 4000
#: Bytes a ProRes 4444 overlay frame takes per pixel (163 KB for 1280x720, measured), for the disk check.
_OVERLAY_BYTES_PER_PIXEL = 0.18
#: Bytes a person's 3D fit takes per frame on disk (vertices as float16, compressed), for the disk check.
_FIT_BYTES_PER_FRAME = 250_000
#: The most frames a 3D run takes (a fit is about half a second a person a frame, and each frame's mesh is held in memory
#: until the track is smoothed).
MAX_FRAMES_3D = 300
#: Seconds a frame costs with SAM 3D Body, a person, on an M4 Pro on mps, body decoder only: measured 0.23 to
#: 0.51 over five clips (1.2 with ``hands=True``); the estimate takes the top of that range.
_BODY3D_S_PER_PERSON = 0.5
#: Measured on the same clips: the fit is about 32 times slower on the CPU (16 s a person-frame) and 2.4 times
#: slower with the hand decoder on (1.2 s a person-frame on mps).
_BODY3D_CPU_FACTOR, _BODY3D_HANDS_FACTOR = 32.0, 2.4


def _body3d_s_per_person(device: str, hands: bool) -> float:
    """Seconds one person-frame of the 3D fit takes on ``device``, with or without the hand decoder."""
    return (
        _BODY3D_S_PER_PERSON
        * (_BODY3D_CPU_FACTOR if device == "cpu" else 1.0)
        * (_BODY3D_HANDS_FACTOR if hands else 1.0)
    )


def _place_with(spec: dict, matte_path: str, **extra) -> dict:
    """The arguments for ``cutmaster_place_matte``. It names the timeline the job ran on, so the call
    still finds the item when another timeline has become the current one."""
    out = {
        "tool": "cutmaster_place_matte",
        "matte_clip": matte_path,
        "source": spec["source_id"],
        "first_frame": spec["first"],
        **extra,
    }
    if spec.get("timeline_id"):
        out["timeline"] = spec["timeline_id"]
    return out


#: Seconds a frame of 1280x720 costs per rendered pass (measured on the proxy mesh: the shadow 12 taps).
_PASS_S_PER_PIXEL = 4.0e-8
#: ViTPose reads crops of the person from a decode up to this long side (the detector sees at most
#: ``reframe.DECODE_MAX``): a person 100 px tall in the detector's frame is 200 px tall here.
POSE_DECODE_MAX = 1920

#: Licence lines of what runs, for every result.
LICENCES = {
    "pose": "Apache-2.0",
    "detector": "Apache-2.0",
    "tracker": "Apache-2.0",
    "faces": "MIT",
}
LICENCES_3D = {"body3d": body3d.LICENCE, "body_rig": body3d.MHR_LICENCE, "renderer": "MIT"}
LICENCE_NOTE_3D = body3d.LICENCE_NOTE
LICENCE_NOTE = (
    "ViTPose (the checkpoints and code) is Apache-2.0, RF-DETR and ByteTrack are Apache-2.0, YuNet "
    "is MIT. ViTPose base was trained on COCO (CC BY 4.0 annotations); the ViTPose++ choices also "
    "use AI Challenger, MPII, AP-10K, APT-36K and COCO-WholeBody, whose terms are yours to check. "
    "Nothing leaves the machine."
)

#: Inspector values that change where a joint lands in the frame, with their defaults.
_TRANSFORM_DEFAULTS = {
    "Pan": 0.0,
    "Tilt": 0.0,
    "ZoomX": 1.0,
    "ZoomY": 1.0,
    "RotationAngle": 0.0,
    "AnchorPointX": 0.0,
    "AnchorPointY": 0.0,
    "Pitch": 0.0,
    "Yaw": 0.0,
    "FlipX": 0.0,
    "FlipY": 0.0,
    "CropLeft": 0.0,
    "CropRight": 0.0,
    "CropTop": 0.0,
    "CropBottom": 0.0,
}


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

#: Progress is reported out of this many units, split by the measured share of the time each stage
#: takes (on a 1280x720 shot with an overlay: finding people and joints about 63 %, the overlay about
#: 30 %, the rest 7 %), so the bar does not reach 100 % while the job still has a third of its work.
_PROGRESS_UNITS = 1000
_OVERLAY_SHARE = 0.30


def _analysis_end(with_overlay: bool, with_3d: bool = False) -> float:
    if with_3d:  # the fit dominates the analysis; the passes and the sheet take the rest
        return 0.40 if with_overlay else 0.55
    return 0.63 if with_overlay else 0.88


def _stage(share: float, stage: str) -> None:
    """Report ``share`` (0..1) of the whole job done and what it is doing now."""
    jobs.report_progress(int(max(0.0, min(share, 0.999)) * _PROGRESS_UNITS), _PROGRESS_UNITS, stage)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _parse_people(people: str) -> list[int] | None:
    """``None`` for all, else the 1-based track numbers asked for."""
    raw = str(people or "all").strip().lower()
    if raw in ("all", ""):
        return None
    if raw.startswith("text:"):
        raise InvalidAddress(
            "people='text:<phrase>' needs SAM 3 to pick the person by words, which is not wired to "
            "the pose tracker yet. Run once with people='all', look at the contact sheet and pass "
            "the track numbers you want, e.g. people='1' or people='1,3'"
        )
    out: list[int] = []
    for part in re.split(r"[,\s]+", raw):
        if not part:
            continue
        if not part.isdigit() or int(part) < 1:
            raise InvalidAddress(
                "people must be 'all' or track numbers like '1' or '1,3' (from the contact "
                f"sheet), got {people!r}"
            )
        out.append(int(part))
    if not out:
        raise InvalidAddress(f"people must be 'all' or track numbers, got {people!r}")
    return sorted(set(out))


#: The files a ViTPose snapshot must hold before a run can load it.
_POSE_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def _pose_cached(model_id: str) -> bool:
    """True when every file the loader needs is in the cache (no network, no torch import)."""
    repo, revision, _ = pose.MODELS[model_id]
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    cache = os.environ.get("CUTMASTER_MODEL_CACHE")
    return all(
        isinstance(
            try_to_load_from_cache(
                repo,
                name,
                revision=revision,
                cache_dir=os.path.expanduser(cache) if cache else None,
            ),
            str,
        )
        for name in _POSE_FILES
    )


def _choose_detector(detector: str) -> str:
    key = (detector or "auto").strip().lower()
    if key == "auto":
        try:
            rec = model_advice.recommend(machine.detect_profile(), "reframe")["use"]
        except Exception:  # noqa: BLE001 - advice is a convenience, never a reason to refuse
            rec = None
        return rec or reframe.DEFAULT_MODEL
    if key not in reframe.DETECTORS:
        raise InvalidAddress(
            f"detector must be auto or one of {list(reframe.DETECTORS)}, got {detector!r}"
        )
    return key


def _preflight(model_id: str, detector_id: str) -> None:
    """Refuse a run that cannot start: the extra, then the weights (never downloaded here). The
    remediation names the weights this run needs: the pose model and detector that were picked."""
    status = pose.pose_status()
    if not status["available"]:
        wanted = " ".join([model_id, detector_id, reframe.FACE_MODEL])
        raise pose.PoseUnavailable(
            f"missing: {', '.join(status['missing'])}",
            remediation=(
                "Install the optional extra: pip install 'cutmaster-ai[body]' (torch, transformers, "
                "the reframe detector), then download the weights once: "
                f"cutmaster-ai models fetch {wanted}. Nothing downloads inside a tool call."
            ),
        )
    need = list(reframe.models_ready(detector_id))
    if not _pose_cached(model_id):
        need.insert(0, model_fetch.fetch_command(model_id))
    if need:
        raise pose.PoseUnavailable(
            "the model weights are not downloaded yet; run once: "
            + "; ".join(need)
            + ". A tool call never downloads.",
            remediation="Run once: " + "; ".join(need) + ". Nothing downloads inside a tool call.",
        )


def _pixel_aspect(path: str) -> float:
    """The stream's sample (pixel) aspect ratio; 1.0 when it is square or unreadable."""
    exe = proc.which_tool("ffprobe")
    if not exe:
        return 1.0
    res = proc.safe_run(
        [
            exe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=sample_aspect_ratio",
            "-of",
            "json",
            path,
        ],
        timeout=30,
    )
    try:
        text = (json.loads(res.stdout or "{}").get("streams") or [{}])[0].get("sample_aspect_ratio")
        num, den = (float(v) for v in str(text).split(":"))
        return num / den if num > 0 and den > 0 else 1.0
    except (ValueError, ZeroDivisionError, TypeError, IndexError):
        return 1.0


def _item_transform(item) -> dict:
    """The item's Inspector values that move a joint on screen (Pan, Tilt, Zoom, rotation, crop...)."""
    props = compat.get_properties(item) or {}
    out = {}
    for key, default in _TRANSFORM_DEFAULTS.items():
        try:
            out[key] = float(props.get(key, default))
        except (TypeError, ValueError):
            out[key] = default
    return out


def _transform_note(transform: dict) -> str | None:
    changed = {k: v for k, v in transform.items() if abs(v - _TRANSFORM_DEFAULTS[k]) > 1e-6}
    if not changed:
        return None
    return (
        f"the item has a transform ({', '.join(f'{k}={v:g}' for k, v in changed.items())}): an "
        "overlay clip placed above it does not inherit it, so it will not line up; put the same "
        "values on the overlay item, or reset them on the source"
    )


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------


def _sheet_offsets(total: int, cells: int = 12) -> set[int]:
    """Analysis indexes of the frames the contact sheet shows: evenly spaced, first and last included."""
    if total <= 0:
        return set()
    return {int(round(v)) for v in np.linspace(0, total - 1, min(cells, total))}


def _write_json(path: str, data) -> None:
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))
    os.replace(tmp, path)


def _load_models(spec: dict):
    """Detector and tracker models, then the pose model; an Apple GPU failure retries on the CPU."""
    load_models = spec.get("load_models") or reframe.load_models
    make_pose = spec.get("load_pose") or pose.PoseEstimator
    device = spec["device"]
    notes: list[str] = []
    try:
        return (
            load_models(spec["detector"], device),
            make_pose(spec["model"], device),
            device,
            notes,
        )
    except reframe.ReframeUnavailable:
        raise
    except pose.PoseUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - a failing GPU path is retried on the CPU
        if device == "cpu":
            raise
        notes.append(f"{device} failed ({type(exc).__name__}: {pose.scrub(exc)[:120]}); ran on cpu")
        return load_models(spec["detector"], "cpu"), make_pose(spec["model"], "cpu"), "cpu", notes


def _load_body3d(spec: dict, device: str, notes: list[str]):
    """The SAM 3D Body estimator (``spec['body3d']['load']`` in tests), or None for a 2D run. An Apple
    GPU failure retries on the CPU and says so."""
    cfg = spec.get("body3d")
    if not cfg:
        return None
    make = cfg.get("load") or body3d.Body3DEstimator
    try:
        return make(device, hands=cfg["hands"])
    except (
        body3d.Body3DDeviceError
    ) as exc:  # the estimator says "not on this device": retry on the CPU
        if device == "cpu":
            raise
        notes.append(f"{body3d.scrub(exc)}; ran on cpu")
        return make("cpu", hands=cfg["hands"])
    except ResolveError:
        raise
    except Exception as exc:  # noqa: BLE001 - a loader that raises a bare error is retried on the CPU too
        if device == "cpu":
            raise
        notes.append(
            f"SAM 3D Body failed on {device} ({type(exc).__name__}: {body3d.scrub(exc)[:120]}); "
            "ran on cpu"
        )
        return make("cpu", hands=cfg["hands"])


def _find_cuts(spec: dict, warnings: list[str]) -> tuple[list[int], int]:
    """``(cuts, pre_roll)``: the shot-cut file frames inside the range, and how many file frames before
    the range can be tracked as warm-up (up to ``PREROLL_FRAMES`` analysis frames, none from before the
    start of the range's shot or of the file)."""
    finder = spec.get("find_cuts")
    if finder is None:
        try:
            from . import reframe as reframe_workflow

            finder = reframe_workflow.find_cuts_in_file
        except ImportError:
            warnings.append("shot cuts were not looked for (the cut finder is not available)")
            return [], 0
    first = spec["file_first"] + spec["first"]
    last = first + spec["count"] - 1
    step = spec["step"]
    want = spec.get("preroll", PREROLL_FRAMES) * step
    start = max(0, first - want)
    try:
        found = sorted(
            {int(c) for c in finder(spec["path"], start, last) if start < int(c) <= last}
        )
    except ResolveError as exc:
        warnings.append(f"shot cuts were not looked for ({exc}); tracks may carry across a cut")
        return [], 0
    shot_start = max([c for c in found if c <= first], default=start)
    pre = (first - shot_start) // step * step
    return [c for c in found if c > first], pre


def _run_models(spec: dict, cuts: list[int], pre: int, warnings: list[str]) -> dict:
    """Detect, track and pose every frame, holding the shared model lock for the whole run. ``pre``
    file frames before the range are tracked for warm-up only (no pose, nothing recorded)."""
    info = spec["info"]
    fps, count = spec["fps"], spec["count"]
    first_file = spec["file_first"] + spec["first"]
    step = spec["step"]
    afps = fps / step
    kx, ky = reframe.frame_scale(info, reframe.DECODE_MAX)
    lo = reframe.decoded_size(info["width"], info["height"], reframe.DECODE_MAX)
    cap = min(spec.get("pose_decode_max", POSE_DECODE_MAX), max(info["width"], info["height"]))
    hi = reframe.decoded_size(info["width"], info["height"], cap)
    use_hi = hi != lo  # a second decode in step, for the pose crops
    total = max(1, -(-count // step))
    pre_k = pre // step
    picks = _sheet_offsets(total)
    end = _analysis_end(spec["overlay"]["style"] != "none", bool(spec.get("body3d")))

    by_key: dict[tuple[int, int], pose.BodyTrack] = {}
    fits: dict[tuple[int, int], bodyfit.FitSeries] = {}
    thumbs: dict[int, object] = {}
    analysed = empty = persons = 0
    t_pose = t_3d = 0.0
    est3d = None
    waiting = time.monotonic()
    _stage(0.0, "waiting for another model to finish")
    with model_lock.RUN_LOCK:
        waited = time.monotonic() - waiting
        _stage(0.0, "loading the models")
        models, estimator, device, notes = _load_models(spec)
        warnings += notes
        hi_frames = None
        try:
            est3d = _load_body3d(spec, device, warnings)
            if use_hi:
                hi_frames = reframe.iter_frames(
                    spec["path"], first_file - pre, count + pre, info, afps, hi
                )
            for fr in reframe.iter_person_tracks(
                spec["path"],
                first_file - pre,
                count + pre,
                info=info,
                analysis_fps=afps,
                models=models,
                cut_frames=cuts,
                faces=False,
                max_dimension=reframe.DECODE_MAX,
            ):
                rel_k = fr.k - pre_k
                offset = fr.src_frame - first_file
                if rel_k >= 0:
                    analysed += 1
                if rel_k in picks:
                    thumbs[offset] = fr.rgb.copy()
                pose_rgb, scale = fr.rgb, (1.0, 1.0)
                if hi_frames is not None:
                    k2, _src, hi_rgb = next(hi_frames, (None, None, None))
                    if k2 == fr.k:
                        pose_rgb, scale = hi_rgb, (hi[0] / lo[0], hi[1] / lo[1])
                    elif not any("pose decode" in w for w in warnings):
                        warnings.append(
                            "pose decode: the high-resolution stream fell out of step; the "
                            "detector's resolution was used for pose on some frames"
                        )
                ids = list(fr.tracks)
                if rel_k < 0:  # warm-up: the tracker has seen this frame, nothing else needs it
                    _stage(end * (fr.k + 1) / (total + pre_k), "warming the tracker up")
                    continue
                if not ids:
                    empty += 1
                else:
                    boxes = [
                        [v * s for v, s in zip(fr.tracks[i]["box"], scale * 2, strict=True)]
                        for i in ids
                    ]
                    t0 = time.monotonic()
                    out = estimator.estimate(pose_rgb, boxes)
                    t_pose += time.monotonic() - t0
                    persons += len(ids)
                    to_src = (info["width"] / pose_rgb.shape[1], info["height"] / pose_rgb.shape[0])
                    for tid, (xy, score) in zip(ids, out, strict=True):
                        tr = by_key.setdefault(
                            (fr.shot, tid), pose.BodyTrack(len(by_key) + 1, fr.shot, tid)
                        )
                        tr.frames.append(offset)
                        tr.xy_raw.append(xy * to_src)
                        tr.score.append(score)
                        tr.boxes.append(
                            [
                                v * k
                                for v, k in zip(
                                    fr.tracks[tid]["box"], (kx, ky, kx, ky), strict=True
                                )
                            ]
                        )
                    if est3d is not None:
                        t0 = time.monotonic()
                        bodies = est3d.estimate(pose_rgb, boxes)
                        t_3d += time.monotonic() - t0
                        for tid, body in zip(ids, bodies, strict=True):
                            series = fits.setdefault((fr.shot, tid), bodyfit.FitSeries())
                            series.add(
                                offset,
                                body["verts"],
                                body["cam_t"],
                                body["focal"] * to_src[0],
                                body["kp3d"],
                                np.asarray(body["kp2d"]) * np.asarray(to_src),
                                by_key[(fr.shot, tid)].boxes[-1],
                            )
                _stage(
                    end * (pre_k + min(analysed, total)) / (total + pre_k),
                    "finding people and joints",
                )
        finally:
            if hi_frames is not None:
                hi_frames.close()
            close = getattr(estimator, "close", None)
            if close is not None:
                close()
            if est3d is not None:
                warnings += list(getattr(est3d, "notes", []))  # a mid-run move to the CPU
                if getattr(est3d, "close", None):
                    est3d.close()
    return {
        "by_key": by_key,
        "fits": fits,
        "t_3d": t_3d,
        "body3d_faces": getattr(est3d, "faces", None),
        "thumbs": thumbs,
        "analysed": analysed,
        "empty": empty,
        "persons": persons,
        "t_pose": t_pose,
        "waited": waited,
        "device": device,
        "scale": (kx, ky),
        "pose_decode": list(hi if use_hi else lo),
    }


def _track_report(tr: pose.BodyTrack, spec: dict, shot_starts: list[int] | None = None) -> dict:
    """The per-track numbers: where it exists, what it lacks, what looks wrong."""
    a, b = tr.span
    count = spec["count"]
    gap_frames = sum(g[1] - g[0] + 1 for g in tr.gaps)
    covered = (b - a + 1) - gap_frames
    swaps = pose.suspect_id_swaps(tr)
    starts = shot_starts or [0]
    warm_up = max(0, a - starts[min(tr.shot, len(starts) - 1)])  # frames after its shot began
    return {
        "track": tr.number,
        "shot": tr.shot,
        "first_frame": spec["first"] + a,
        "last_frame": spec["first"] + b,
        "analysed_frames": len(tr.frames),
        "coverage": round(covered / count, 3),
        "warm_up_frames": warm_up,
        "tail_frames": count - 1 - b,
        "gaps": [[spec["first"] + g[0], spec["first"] + g[1]] for g in tr.gaps],
        "suspected_id_swaps": [
            {"frame": spec["first"] + s["frame"], "jump_torsos": s["jump_torsos"]} for s in swaps
        ],
        "mean_score": round(float(sum(float(s.mean()) for s in tr.score)) / len(tr.score), 3),
    }


def _write_track(tr: pose.BodyTrack, spec: dict, pose_dir: str, report: dict) -> str:
    """One track as ``<stem>-track-N.json`` (the header) beside ``.npz`` (the arrays)."""
    info = spec["info"]
    base = f"{spec['stem']}-track-{tr.number}"
    arrays = f"{base}.npz"
    np.savez_compressed(
        os.path.join(pose_dir, arrays),
        xy=np.asarray(tr.xy, np.float32),
        score=np.asarray(tr.conf, np.float32),
        observed=np.asarray(tr.observed, bool),
    )
    path = os.path.join(pose_dir, f"{base}.json")
    _write_json(
        path,
        {
            "version": 2,
            "kind": "cutmaster-body-pose",
            "coords": "source pixels, origin top-left; frames are offsets from range.first_frame",
            "arrays": arrays,
            "model": spec["model"],
            "source": {
                "path": spec["path"],
                "id": spec["source_id"],
                "kind": spec["source_kind"],
                "file_first": spec["file_first"],
                "fps": spec["fps"],
                "width": info["width"],
                "height": info["height"],
                "pixel_aspect": spec.get("pixel_aspect", 1.0),
            },
            "range": {
                "first_frame": spec["first"],
                "last_frame": spec["first"] + spec["count"] - 1,
                "frames": spec["count"],
                "start_timecode": spec["start_tc"],
            },
            "track": tr.number,
            "shot": tr.shot,
            "joints": list(pose.JOINTS),
            "first": tr.span[0],
            "last": tr.span[1],
            "size_px": round(tr.size, 1),
            "min_score": pose.MIN_SCORE,
            "coverage": report["coverage"],
            "gaps": tr.gaps,
        },
    )
    return path


def _write_fit(fit: bodyfit.BodyFit, spec: dict, fit_dir: str, faces) -> str:
    """One person's smoothed 3D fit as ``<stem>-fit-track-N.json`` beside ``.npz`` (vertices as float16)."""
    base = f"{spec['stem']}-fit-track-{fit.number}"
    np.savez_compressed(
        os.path.join(fit_dir, f"{base}.npz"),
        verts=np.asarray(fit.verts, np.float16),
        cam_t=np.asarray(fit.cam_t, np.float32),
        focal=np.asarray(fit.focal, np.float32),
        kp3d=np.asarray(fit.kp3d, np.float32),
        kp2d=np.asarray(fit.kp2d, np.float32),
        ok=np.asarray(fit.ok, bool),
        contacts=np.asarray(fit.contacts if fit.contacts is not None else [], bool),
        snap=np.asarray(fit.snap if fit.snap is not None else [], np.float32),
        faces=np.asarray(faces, np.int32),
    )
    path = os.path.join(fit_dir, f"{base}.json")
    _write_json(
        path,
        {
            "version": 1,
            "kind": "cutmaster-body-fit",
            "rig": "MHR (Momentum Human Rig), 70 keypoints, LOD 1 mesh",
            "coords": "camera system (x right, y down, z forward), metres; vertex = verts + cam_t; "
            "pixel = focal * X / Z + frame centre; arrays hold one row per frame of span",
            "arrays": f"{base}.npz",
            "model": body3d.REGISTER_ID,
            "licence": body3d.LICENCE,
            "source": {
                "path": spec["path"],
                "id": spec["source_id"],
                "file_first": spec["file_first"],
                "fps": spec["fps"],
                "width": spec["info"]["width"],
                "height": spec["info"]["height"],
            },
            "range": {"first_frame": spec["first"], "frames": spec["count"]},
            "track": fit.number,
            "span": list(fit.span),
            "failed_frames": fit.failed,
            "bridged_frames": fit.filled,
            "ground": fit.ground,
            "metrics": fit.metrics,
        },
    )
    return path


#: A floor resting on at least this many foot points is a good plane, whatever the person does.
_WELL_SUPPORTED_POINTS = 50


def _contact_warning(label: str, share: float | None, ground: dict | None) -> str | None:
    """The warning for a person whose foot is rarely on the floor, or None. A person who is airborne
    (a cartwheel) has few contacts on a floor that is itself well fitted; that is not a bad floor."""
    if share is None or share >= 0.2:
        return None
    if (
        ground
        and ground.get("source") in ("feet", "shared")
        and int(ground.get("support", 0)) >= _WELL_SUPPORTED_POINTS
    ):
        return None
    return (
        f"{label}: a foot is on the ground plane on only {share:.0%} of frames and the plane rests on "
        "few foot points, so the plane and the shadow are a guess (feet out of frame, or a camera that "
        "moves); look at the sheet before using the shadow"
    )


def _ground_by_shot(fits, shots, fps: float, size) -> dict:
    """Fit a floor for each shot (a cut can change the camera) and share it only inside its shot.

    Inside a shot the best-supported person (feet in the picture first, then most supporting foot points)
    gives the floor's direction and height; everyone else keeps that direction and gets their own height.
    Returns ``{shot: the fit whose floor the shot uses, or None}``.
    """
    best = {}
    for shot in sorted(set(shots)):
        group = [f for f, sh in zip(fits, shots, strict=True) if sh == shot]
        for fit in group:
            bodyfit.fit_ground(fit, fps, frame_size=size)
        chosen = max(
            (f for f in group if f.ground),
            key=lambda f: (f.ground["source"] == "feet", f.ground["support"], int(f.ok.sum())),
            default=None,
        )
        for fit in group:
            if fit is not chosen and chosen is not None:
                bodyfit.fit_ground(fit, fps, plane=chosen.ground, frame_size=size)
        best[shot] = chosen
    return best


def _fit_and_render(spec: dict, run: dict, kept, warnings: list[str], a_end: float) -> dict:
    """Smooth each kept person's raw 3D fits, ground them, write the fit files, render the passes and
    the digital-double sheet. Returns the ``body3d`` result block. When a step fails, every file this
    call wrote (fit files, pass clips) is removed before the error is raised."""
    written: list[str] = []
    try:
        return _fit_and_render_inner(spec, run, kept, warnings, a_end, written)
    except BaseException:
        for path in written:
            with contextlib.suppress(OSError):
                os.remove(path)
        raise


def _fit_and_render_inner(
    spec: dict, run: dict, kept, warnings: list[str], a_end: float, written: list[str]
) -> dict:
    cfg = spec["body3d"]
    info, fps, count = spec["info"], spec["fps"], spec["count"]
    _stage(a_end, "smoothing the 3D fits")
    fits: list[bodyfit.BodyFit] = []
    shots: list[int] = []
    size = (info["width"], info["height"])
    for tr in kept:
        series = run["fits"].get((tr.shot, tr.local_id))
        if series is None or not series.frames:
            warnings.append(f"track {tr.number}: SAM 3D Body gave no fit on any frame")
            continue
        fit = bodyfit.smooth_fit(
            tr.number,
            series,
            fps,
            step=spec["step"],
            pose_xy=tr.xy,
            pose_conf=tr.conf,
            pose_span=tr.span,
            frame_size=size,
            end=count - 1,
        )
        if not fit.ok.any():
            reasons = sorted(set(fit.metrics.get("reasons", {}).values()))
            warnings.append(
                f"track {tr.number}: no 3D fit survived ({'; '.join(reasons[:3]) or 'all failed'})"
            )
            continue
        fits.append(fit)
        shots.append(tr.shot)
    best_by_shot = _ground_by_shot(fits, shots, fps, size)
    best = next((b for _, b in sorted(best_by_shot.items()) if b is not None), None)
    faces = run["body3d_faces"]
    fit_dir = os.path.join(spec["out_dir"], "fit")
    os.makedirs(fit_dir, exist_ok=True)
    rows = []
    for fit, shot in zip(fits, shots, strict=True):
        rows.append(
            {
                "track": fit.number,
                "first_frame": spec["first"] + fit.span[0],
                "last_frame": spec["first"] + fit.span[1],
                "fitted_frames": int(fit.ok.sum()),
                "failed_frames": [spec["first"] + f for f in fit.failed],
                "bridged_frames": [spec["first"] + f for f in fit.filled],
                "held_tail_frames": fit.metrics.get("held_tail_frames", 0),
                "smoothing": fit.metrics.get("smoothing"),
                "reprojection_px": fit.metrics.get("reprojection_px"),
                "jitter_mm_per_frame": fit.metrics["jitter_mm_per_frame"],
                "contact_share": fit.metrics.get("contact_share"),
                "feet_seen_share": fit.metrics.get("feet_seen_share"),
                "ground": fit.ground,
                "shot": shot,
                "fit_json": _write_fit(fit, spec, fit_dir, faces),
            }
        )
        written += [rows[-1]["fit_json"], rows[-1]["fit_json"][: -len(".json")] + ".npz"]
    for row in rows:
        label = f"track {row['track']}"
        if row["failed_frames"]:
            shown = row["failed_frames"][:6]
            warnings.append(
                f"{label}: no usable 3D fit on {len(row['failed_frames'])} frame(s) {shown}"
                + (" ..." if len(row["failed_frames"]) > 6 else "")
                + ": nothing is drawn there"
            )
        if row["bridged_frames"]:
            shown = row["bridged_frames"][:6]
            warnings.append(
                f"{label}: no usable 3D fit on {len(row['bridged_frames'])} frame(s) {shown}"
                + (" ..." if len(row["bridged_frames"]) > 6 else "")
                + ": bridged from the frames either side, so the double is drawn there"
            )
        if row["held_tail_frames"]:
            warnings.append(
                f"{label}: the last {row['held_tail_frames']} frame(s) of the range come after the last "
                "analysed frame (analysis_fps is below the frame rate): the last fit is held to the end"
            )
        if row["smoothing"]:
            warnings.append(
                f"{label}: smoothing was {row['smoothing']}; its jitter figure is the raw one"
            )
        note = _contact_warning(label, row["contact_share"], row["ground"])
        if note:
            warnings.append(note)
    seen_share = [f.metrics.get("feet_seen_share", 0.0) for f in fits]
    if fits and sum(seen_share) / len(seen_share) < 0.5:
        warnings.append(
            "the feet are out of frame on most frames (waist-up or closer): SAM 3D Body still puts a "
            "whole body there, but the floor, the shadow and the lower body are guesses"
            + (
                " (the floor was taken from the body mesh itself, not from any foot in the picture)"
                if best is not None and best.ground["source"] != "feet"
                else ""
            )
            + "; the upper body is what the fit sees"
        )

    out: dict = {
        "model": body3d.REGISTER_ID,
        "licence": body3d.LICENCE,
        "rig_licence": body3d.MHR_LICENCE,
        "licence_note": body3d.LICENCE_NOTE,
        "camera": {
            "mode": "static",
            "focal_px": round(float(np.median([float(np.median(f.focal[f.ok])) for f in fits])), 1)
            if fits
            else None,
            "note": "the camera is assumed locked off, with the lens the model assumes (focal "
            "length from the picture's diagonal); a moving camera makes the double and the shadow "
            "drift, and the sheet shows it",
        },
        "ground": best.ground if best else None,  # the first shot's; "grounds" has every shot's
        "grounds": [
            {"shot": shot, **b.ground} for shot, b in sorted(best_by_shot.items()) if b is not None
        ],
        "light": cfg["light"],
        "hands": cfg["hands"],
        "tracks": rows,
        "passes": {},
        "contact_sheet": None,
        "quality": None,
    }
    if fits:
        weights = [int(f.ok.sum()) for f in fits]

        def mean_of(values):
            pairs = [(v, w) for v, w in zip(values, weights, strict=True) if v is not None]
            return (
                round(sum(v * w for v, w in pairs) / sum(w for _, w in pairs), 2) if pairs else None
            )

        out["quality"] = {
            "reprojection_px": mean_of([r["reprojection_px"] for r in rows]),
            "jitter_mm_per_frame": {
                "before": mean_of([r["jitter_mm_per_frame"]["before"] for r in rows]),
                "after": mean_of([r["jitter_mm_per_frame"]["after"] for r in rows]),
                "unit": "mean 3D joint speed, mm per frame",
            },
            "contact_share": mean_of([r["contact_share"] for r in rows]),
            "fitted_frames": sum(weights),
            "failed_frames": sum(len(r["failed_frames"]) for r in rows),
            "bridged_frames": sum(len(r["bridged_frames"]) for r in rows),
        }
        heights = [b[3] - b[1] for t in kept for b in t.boxes if len(b) == 4]
        rp = out["quality"]["reprojection_px"]
        if rp is not None and heights and rp > 0.08 * float(np.median(heights)):
            warnings.append(
                f"the fitted joints lie {rp} px from the 2D pose on average (over 8% of the person's "
                "height): the double may not sit on the person; check the sheet"
            )
    passes = spec["body3d"]["passes"]
    if fits and "shadow" in passes:
        for shot_no, b in sorted(best_by_shot.items()):
            if b is not None and not bodyfit.floor_usable(b.ground):
                warnings.append(
                    f"shot {shot_no}: the floor plane passes {b.ground['camera_height_m']} m from the "
                    "camera (under "
                    f"{bodyfit.MIN_CAMERA_HEIGHT_M} m), which is a bad fit and not a floor (an airborne "
                    "person or too few foot points); no shadow is cast for that shot"
                )
    if fits and passes:
        usable = any(bodyfit.floor_usable(f.ground) for f in fits)
        names = [n for n in passes if n != "shadow" or usable]
        if len(names) != len(passes):
            warnings.append(
                "no floor could be fitted (fewer than 3 usable frames on every person), so the "
                "shadow pass was not rendered"
                if best is None
                else "the shadow pass was not rendered: the floor plane passes too close to the camera "
                "to be a floor on every shot (see the warnings above)"
            )
        elif "shadow" in names:
            for shot_no, b in sorted(best_by_shot.items()):
                height = (b.ground or {}).get("camera_height_m") if b is not None else None
                if height is not None and height < bodyfit.LOW_CAMERA_M:
                    warnings.append(
                        f"shot {shot_no}: the camera is only {height} m above the floor, so the floor is "
                        "seen almost edge-on and the cast shadow will be a thin sliver at the bottom of "
                        "the frame; look at the sheet, or light it from the side (light azimuth near "
                        "90 or 270)"
                    )
        share = 0.9 - a_end - (_OVERLAY_SHARE if spec["overlay"]["style"] != "none" else 0.0)
        base = a_end + (_OVERLAY_SHARE if spec["overlay"]["style"] != "none" else 0.0)
        clips = bodypasses.render_clips(
            fits,
            width=info["width"],
            height=info["height"],
            faces=faces,
            fps=fps,
            count=count,
            start_tc=spec["start_tc"],
            out_dir=spec["out_dir"],
            stem=spec["stem"],
            passes=names,
            light=cfg["light"],
            progress=lambda frac, stage: _stage(base + share * frac, stage),
        )
        written += [c["path"] for c in clips.values()]
        track_base = spec.get("track_base")
        for n, name in enumerate(clips):
            place = None
            if spec["source_kind"] == "item":
                place = _place_with(
                    spec,
                    clips[name]["path"],
                    **({"track_index": track_base + n} if track_base else {}),
                )
            clips[name]["place_with"] = place
        out["passes"] = clips
        if spec["source_kind"] != "item":
            warnings.append(
                "the source is a media pool clip, not a timeline item: there is nothing to place the "
                "passes above. Put the clip on a timeline, then place each pass with "
                "cutmaster_place_matte against that item"
            )
    if fits and run["thumbs"]:
        _stage(0.92, "making the digital-double sheet")
        out["contact_sheet"] = bodypasses.double_sheet(
            run["thumbs"],
            fits,
            run["scale"],
            os.path.join(spec["out_dir"], f"{spec['stem']}-body3d-sheet.jpg"),
            faces=faces,
            source_size=(info["width"], info["height"]),
            light=cfg["light"],
        )
    return out


def _track_job(spec: dict) -> dict:
    """Runs on the job thread: detect, track, pose, smooth, then write the files. No Resolve call."""
    started = time.monotonic()
    warnings: list[str] = list(spec.get("warnings", []))
    info = spec["info"]
    fps, count = spec["fps"], spec["count"]
    cuts, pre = _find_cuts(spec, warnings)  # its own job, outside the model lock
    run = _run_models(spec, cuts, pre, warnings)
    first_file = spec["file_first"] + spec["first"]
    shot_starts = [0, *(c - first_file for c in cuts)]
    ov = spec["overlay"]
    a_end = _analysis_end(ov["style"] != "none", bool(spec.get("body3d")))
    _stage(a_end, "smoothing the joints")
    kx, ky = run["scale"]
    analysed, empty, persons = run["analysed"], run["empty"], run["persons"]

    tracks = sorted(run["by_key"].values(), key=lambda t: t.number)
    short = [t for t in tracks if len(t.frames) < MIN_TRACK_FRAMES]
    tracks = [t for t in tracks if len(t.frames) >= MIN_TRACK_FRAMES]
    if short:
        warnings.append(
            f"dropped {len(short)} track(s) seen on fewer than {MIN_TRACK_FRAMES} analysed frames: "
            "a one-frame detection is not a person, or the range is too short for the tracker to "
            "confirm one"
            + (
                f". This range is {count} frame(s); use at least {MIN_RANGE_FRAMES} (a range that "
                f"starts at the file's first frame or just after a cut has no frames before it to "
                "warm the tracker up on)"
                if count < MIN_RANGE_FRAMES
                else ""
            )
        )
    for n, tr in enumerate(tracks, 1):
        tr.number = n
    jitter = pose.smooth_tracks(tracks, fps, step=spec["step"])
    wanted = spec.get("people")
    kept = [t for t in tracks if wanted is None or t.number in wanted]
    if wanted:
        missing = [n for n in wanted if n not in {t.number for t in tracks}]
        if missing:
            warnings.append(
                f"track(s) {missing} do not exist in this run (there are {len(tracks)}); numbers "
                "come from first appearance, so they only match a run over the same range"
            )
    if not kept:
        warnings.append("no person was tracked: nothing to write beyond this report")

    out_dir, stem = spec["out_dir"], spec["stem"]
    pose_dir = os.path.join(out_dir, "pose")
    os.makedirs(pose_dir, exist_ok=True)
    files = []
    for tr in kept:
        report = _track_report(tr, spec, shot_starts)
        report["pose_json"] = _write_track(tr, spec, pose_dir, report)
        files.append(report)
        label = f"track {tr.number}"
        if report["warm_up_frames"] > 0:
            where = "the range" if tr.shot == 0 else "its shot"
            warnings.append(
                f"{label} has no pose on the first {report['warm_up_frames']} frame(s) of {where}: "
                "the tracker needs a few frames to confirm a person"
                + (
                    " (there are no frames before the range to warm up on)"
                    if tr.shot == 0 and not pre
                    else ""
                )
            )
        for g in report["gaps"]:
            warnings.append(f"{label} was lost on frames {g[0]} to {g[1]}: no pose there")
        if report["suspected_id_swaps"]:
            frames = [s["frame"] for s in report["suspected_id_swaps"]][:6]
            warnings.append(
                f"{label}: the person jumps farther than one body in a frame at {frames}: two "
                "people may have swapped ids; check those frames on the sheet"
            )

    overlay_out = None
    overlay_s = 0.0
    place_ok = spec["source_kind"] == "item"
    if ov["style"] != "none" and kept:
        t0 = time.monotonic()
        name = ov["style"] + ("-" + "-".join(ov["names"]) if ov["names"] else "")

        def drawn(frames):
            for n, frame in enumerate(frames, 1):
                _stage(a_end + _OVERLAY_SHARE * n / count, "drawing the overlay")
                yield frame

        written = matte.write_rgba(
            drawn(pose_draw.overlay_frames(kept, info["width"], info["height"], count, ov)),
            os.path.join(out_dir, f"{stem}-body-{name}.mov"),
            fps=fps,
            start_timecode=spec["start_tc"],
            expected_frames=count,
        )
        overlay_s = time.monotonic() - t0
        overlay_out = {
            "path": written["path"],
            "style": ov["style"],
            "joints": ov["names"],
            "frames": written["frames"],
            "size": [written["width"], written["height"]],
            "start_timecode": written["start_timecode"],
            "alpha": True,
            "colour": "Rec.709, limited range, tagged",
            "alpha_mode": "straight (Resolve reads it back as 'Alpha mode: Straight' when imported)",
            "readback": written["readback"],
            "place_with": _place_with(spec, written["path"]) if place_ok else None,
        }
        if not place_ok:
            warnings.append(
                "the source is a media pool clip, not a timeline item: there is nothing to place the "
                f"overlay above. Put the clip on a timeline, then place {written['path']} with "
                "cutmaster_place_matte against that item, first_frame set to "
                f"{spec['first']} plus the item's offset into the clip"
            )
    sheet_at = a_end + (_OVERLAY_SHARE if overlay_out else 0.0)
    _stage(sheet_at, "making the contact sheet")
    sheet = None
    if run["thumbs"] and kept:
        sheet = pose_draw.contact_sheet(
            run["thumbs"], kept, (kx, ky), os.path.join(out_dir, f"{stem}-body-sheet.jpg")
        )
    quality = pose.quality(kept, analysed, empty, fps)
    quality["jitter_px_per_frame"] = jitter
    quality["pose_decode"] = run["pose_decode"]
    if analysed and empty / analysed > 0.3:
        warnings.append(
            f"no person on {empty} of {analysed} analysed frames; the pose only covers the frames "
            "with someone in them"
        )
    if kept and quality["mean_score"] < 0.5:
        warnings.append(
            f"mean keypoint score {quality['mean_score']}: under 0.5 the pose is guessing "
            "(small, dark, blurred or cropped people); look at the contact sheet before using it"
        )
    markers = [m for t in kept for m in pose.gesture_peaks(t, fps)]
    for m in markers:
        m["frame"] = spec["first"] + m["frame"]
    body3d_out = None
    if spec.get("body3d") and kept:
        body3d_out = _fit_and_render(spec, run, kept, warnings, a_end)
        sheet_at = max(
            sheet_at, 0.93
        )  # the passes and the double sheet took the share after the analysis
    index = {
        "version": 2,
        "kind": "cutmaster-body-pose-index",
        "source": spec["source_id"],
        "range": {"first_frame": spec["first"], "frames": count, "fps": fps},
        "tracks": files,
    }
    index_path = os.path.join(out_dir, f"{stem}-pose.json")
    _stage(sheet_at + 0.04, "writing the pose index")
    _write_json(index_path, index)
    total_s = time.monotonic() - started - run["waited"]
    is3d = bool(spec.get("body3d"))
    return {
        "tracks": files,
        "pose_index": index_path,
        "pose_dir": pose_dir,
        "overlay": overlay_out,
        "contact_sheet": sheet,
        "quality": quality,
        "markers": markers,
        "shot_cuts": len(cuts),
        "model": {
            "pose": spec["model"],
            "detector": spec["detector"],
            "tracker": "bytetrack",
            "device": run["device"],
        },
        "licence": {**LICENCES, **LICENCES_3D} if is3d else LICENCES,
        "licence_note": f"{LICENCE_NOTE} {LICENCE_NOTE_3D}" if is3d else LICENCE_NOTE,
        "body3d": body3d_out,
        "frames": count,
        "analysed_frames": analysed,
        "waited_for_another_model": round(run["waited"], 2),
        "seconds": {
            "total": round(total_s, 2),  # without the wait
            "pose": round(run["t_pose"], 2),
            "pose_per_person": round(run["t_pose"] / persons, 4) if persons else None,
            "overlay": round(overlay_s, 2),
            "overlay_per_frame": round(overlay_s / count, 4) if overlay_s else None,
            "fit_3d": round(run["t_3d"], 2) if is3d else None,
            "fit_3d_per_person": round(run["t_3d"] / persons, 3) if is3d and persons else None,
        },
        "place_with": overlay_out["place_with"] if overlay_out else None,
        "warnings": warnings,
        "next": (
            "look at body3d.contact_sheet first (the grey double over the plate, each person "
            "numbered, the light written on it), read body3d.quality, then place each pass with "
            "cutmaster_place_matte (body3d.passes.<name>.place_with)"
            if body3d_out and body3d_out["passes"] and spec["source_kind"] == "item"
            else "look at body3d.contact_sheet first, read body3d.quality, then put the clip on a "
            "timeline and place each pass with cutmaster_place_matte against that item (a media pool "
            "clip has no place_with)"
            if body3d_out and body3d_out["passes"]
            else "look at contact_sheet first (each person is numbered), then place the overlay with "
            "cutmaster_place_matte or drive a Fusion input with cutmaster_attach_joint"
            if sheet
            else "place the overlay with cutmaster_place_matte or drive a Fusion input with "
            "cutmaster_attach_joint (no contact sheet was made)"
            if kept
            else "no person was tracked, so there is no contact sheet or pose file: see warnings "
            "(a longer range, an earlier first_frame or a clearer shot of the person)"
        ),
    }


# ---------------------------------------------------------------------------
# cutmaster_track_body
# ---------------------------------------------------------------------------


def _free_bytes(folder: str) -> int:
    probe = folder
    while probe and not os.path.exists(probe):
        probe = os.path.dirname(probe)
    return shutil.disk_usage(probe or os.getcwd()).free


def track_body(
    *,
    source: str,
    first_frame: int = 0,
    last_frame: int = -1,
    people: str = "all",
    model: str = "auto",
    overlay: str = "",
    analysis_fps: float = 0.0,
    detector: str = "auto",
    device: str = "auto",
    output_dir: str = "",
    timeline: str = "",
    backend: str = "local",
    max_cost_usd: float = 0.0,
    passes: list[str] | None = None,
    light: dict | None = None,
    hands: bool = False,
    _job_extras: dict | None = None,
) -> dict:
    """The plain function behind ``cutmaster_track_body``; starts the job, returns its id."""
    model_backend.require_backend(backend)  # only local runs; refuses before Resolve is read
    for label, value in (("first_frame", first_frame), ("last_frame", last_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    if (
        isinstance(analysis_fps, bool)
        or not isinstance(analysis_fps, int | float)
        or analysis_fps < 0
    ):
        raise InvalidAddress(
            "analysis_fps must be 0 (every frame) or a rate in frames per second, "
            f"got {analysis_fps!r}"
        )
    if last_frame >= 0 and last_frame < first_frame:
        raise InvalidAddress(
            f"last_frame {last_frame} is before first_frame {first_frame}: the range runs from "
            f"first_frame to last_frame, so swap them (first_frame={last_frame}, "
            f"last_frame={first_frame}) or leave last_frame at -1 for the end"
        )
    wanted = _parse_people(people)
    is3d = (model or "").strip().lower() == body3d.REGISTER_ID
    if not is3d and (passes or light or hands):
        raise InvalidAddress(
            "passes, light and hands belong to the 3D fit: add model='sam-3d-body' (a choice: gated "
            "weights, SAM License), or drop them for the 2D pose"
        )
    # the 2D overlay is the 2D model's output; a 3D run writes its passes instead. The overlay would also
    # want the track above the source, which the shadow pass already has, and place_matte refuses an
    # occupied span, so the two are not offered together.
    if is3d and (overlay or "none").strip().lower() != "none":
        raise InvalidAddress(
            f"overlay={overlay!r} is the 2D model's clip; a 3D run writes its passes (shadow, double, "
            "holdout) instead. Run once with model='auto' for the skeleton, glow or trail overlay, or "
            "leave overlay empty here"
        )
    ov = pose_draw.parse_overlay("none" if is3d else (overlay or "skeleton"))
    model_id = (
        pose.DEFAULT_MODEL if is3d else pose.model_id_of(model)
    )  # 3D still tracks with ViTPose
    detector_id = _choose_detector(detector)
    device = reframe.pick_device(device)  # refuses a bad device name now; resolves auto
    cfg3d = None
    if is3d:
        if not isinstance(hands, bool):
            raise InvalidAddress(f"hands must be true or false, got {hands!r}")
        cfg3d = {
            "passes": bodypasses.parse_passes(passes),
            "light": bodypasses.parse_light(light),
            "hands": bool(hands),
        }
        if _job_extras and "body3d_load" in _job_extras:
            cfg3d["load"] = _job_extras["body3d_load"]
    # the range is the cheap check (one Resolve read): it comes before the model and weights check
    src, first, last, count, start_tc = _source_range(source, timeline, first_frame, last_frame)
    if is3d and count > MAX_FRAMES_3D:
        raise InvalidAddress(
            f"{count} frames is over the {MAX_FRAMES_3D} one 3D run takes (a fit is about half a second a "
            "person a frame and every mesh is held in memory). Run it in ranges of "
            f"{MAX_FRAMES_3D} frames or fewer, with first_frame and last_frame; start with 2 to 3 "
            "seconds"
        )
    if count > MAX_FRAMES:
        raise InvalidAddress(
            f"{count} frames is over the {MAX_FRAMES} one run takes (the overlay clip, the pose "
            "arrays and the time all grow with the range). Run it in ranges of "
            f"{MAX_FRAMES} frames or fewer, with first_frame and last_frame"
        )
    if not _job_extras:  # tests inject loaders; a real run needs the extra and the weights
        _preflight(model_id, detector_id)
        if is3d:
            body3d.preflight()
            from ..utils import bodyrender as _bodyrender

            if not _bodyrender.available():
                raise _bodyrender.RenderUnavailable("moderngl is not installed")

    info = _sam.probe_video(src["path"])  # refuses a rotated or variable-rate file now
    fps = float(src["fps"])
    step = 1 if not analysis_fps else max(1, int(round(fps / min(float(analysis_fps), fps))))
    stem_src = Path(src["path"]).stem
    stem = f"{stem_src}_{first}-{last}"
    base = paths.confine_output_path(output_dir or DEFAULT_POSE_DIR)
    out_dir = os.path.join(base, f"{stem_src}-{int(time.time())}-{uuid.uuid4().hex[:6]}")
    overlay_bytes = (
        int(count * info["width"] * info["height"] * _OVERLAY_BYTES_PER_PIXEL)
        if ov["style"] != "none"
        else 0
    )
    # the passes are ProRes 4444 clips at the source's size too, and each person's fit is about 0.25 MB a frame
    pass_bytes = (
        int(
            count * info["width"] * info["height"] * _OVERLAY_BYTES_PER_PIXEL * len(cfg3d["passes"])
            + count * _FIT_BYTES_PER_FRAME
        )
        if cfg3d
        else 0
    )
    free = _free_bytes(base)
    if overlay_bytes and free < 2 * overlay_bytes:
        raise InvalidAddress(
            f"the overlay clip needs about {overlay_bytes / 1e9:.1f} GB and {base} has "
            f"{free / 1e9:.1f} GB free; free some space, shorten the range or use overlay='none'"
        )
    if pass_bytes and free < 2 * pass_bytes:
        raise InvalidAddress(
            f"the {len(cfg3d['passes'])} pass clip(s) and fit files need about {pass_bytes / 1e9:.1f} GB "
            f"and {base} has {free / 1e9:.1f} GB free; free some space, shorten the range or ask for "
            "fewer passes"
        )
    warnings: list[str] = []
    track_base = None
    if is3d and src["kind"] == "item":
        landed = src["item"].GetTrackTypeAndIndex()
        if landed and landed[0] == "video":
            track_base = int(landed[1]) + 1
    par = _pixel_aspect(src["path"])
    if abs(par - 1.0) > 0.01:
        warnings.append(
            f"the file has non-square pixels ({par:.3f}): pose and the overlay clip are in stored "
            "pixels, so the overlay will not line up with the picture Resolve shows; Fusion keys are "
            "normalised to the image and stay right"
        )
    if src["kind"] == "item":
        note = _transform_note(_item_transform(src["item"]))
        if note:
            warnings.append(note)
    spec = {
        "path": src["path"],
        "file_first": src["file_first"],
        "first": first,
        "count": count,
        "fps": fps,
        "info": info,
        "step": step,
        "model": model_id,
        "detector": detector_id,
        "device": device,
        "overlay": ov,
        "people": wanted,
        "out_dir": out_dir,
        "stem": stem,
        "start_tc": start_tc,
        "source_id": src["id"],
        "source_kind": src["kind"],
        "pixel_aspect": par,
        "timeline_id": src["timeline"].GetUniqueId() if src["kind"] == "item" else None,
        "warnings": warnings,
        "body3d": cfg3d,
        "track_base": track_base,
        **{k: v for k, v in (_job_extras or {}).items() if k != "body3d_load"},
    }
    job_id = jobs.start_job("track_body", _track_job, spec)
    analysed = -(-count // step)
    estimate = round(
        analysed
        * (
            _BASE_S
            + (_PER_PERSON_S + (_body3d_s_per_person(device, cfg3d["hands"]) if is3d else 0.0))
            * _TYPICAL_PEOPLE
        )
        + (
            count * info["width"] * info["height"] * _OVERLAY_S_PER_PIXEL
            if ov["style"] != "none"
            else 0
        )
        + (
            count * len(cfg3d["passes"]) * info["width"] * info["height"] * _PASS_S_PER_PIXEL
            if cfg3d
            else 0
        ),
        1,
    )
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source": {"kind": src["kind"], "id": src["id"], "name": src["name"], "path": src["path"]},
        "range": {"first_frame": first, "last_frame": last, "frames": count, "fps": fps},
        "analysed_frames": analysed,
        "overlay": ov["style"] + (":" + ",".join(ov["names"]) if ov["names"] else ""),
        "overlay_gb_estimate": round(overlay_bytes / 1e9, 2),
        "model": model_id,
        "detector": detector_id,
        "output_dir": out_dir,
        "estimate_s": estimate,
        "max_frames": MAX_FRAMES,
        "licence": {**LICENCES, **LICENCES_3D} if is3d else LICENCES,
        "licence_note": f"{LICENCE_NOTE} {LICENCE_NOTE_3D}" if is3d else LICENCE_NOTE,
        "body3d": (
            {
                "model": body3d.REGISTER_ID,
                "passes": cfg3d["passes"],
                "light": cfg3d["light"],
                "hands": cfg3d["hands"],
                "camera": "static",
                "max_frames": MAX_FRAMES_3D,
                "estimate_basis": "about half a second a person a frame for the fit on mps (0.23 to 0.5 "
                "measured; 1.2 with hands=True; 16 on the CPU) plus the passes; run 2 to 3 seconds first",
                "place_on_tracks": (
                    [track_base + n for n in range(len(cfg3d["passes"]))] if track_base else None
                ),
            }
            if cfg3d
            else None
        ),
        "warnings": warnings,
        "note": (
            "ViTPose runs in the background on this machine and never touches Resolve. The result "
            "lists one pose file per tracked person, the overlay clip with alpha and its place_with "
            "arguments (items only), and a contact sheet with each person numbered: look at the "
            "sheet first. The estimate is rough (people on the shot change it); run a short range "
            "first. Another model job running (SAM 3, a cutout) makes this one wait its turn."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_track_body(
    source: str,
    first_frame: int = 0,
    last_frame: int = -1,
    people: str = "all",
    model: str = "auto",
    overlay: str = "",
    analysis_fps: float = 0.0,
    detector: str = "auto",
    device: str = "auto",
    output_dir: str = "",
    timeline: str = "",
    backend: str = "local",
    max_cost_usd: float = 0.0,
    passes: list[str] | None = None,
    light: dict | None = None,
    hands: bool = False,
) -> str:
    """Track every person's 2D body pose (17 joints) over a clip range and write an overlay clip (background job).

    Finds and tracks the people (RF-DETR, ByteTrack; the tracker restarts at every shot cut, so a
    person who returns after a cut is a new track), estimates 17 COCO keypoints per person per frame
    with ViTPose on crops of a decode up to 1920 px, smooths each joint (one-euro, forward and
    backward so it does not lag; a hidden joint is interpolated and keeps a low score) and writes,
    under ``output_dir`` (default ``~/Documents/resolve-exports/pose``): one pose file per track (a
    JSON header and an ``.npz`` of arrays), an overlay clip with alpha (ProRes 4444, Rec.709) at the
    source's size, frame rate and start timecode, and a contact sheet of 12 frames with each person
    numbered. Returns a ``job_id`` at once; poll ``cutmaster_job_status`` for the paths, ``quality``
    (mean keypoint score, jitter before and after smoothing, frames with nobody), each track's
    ``coverage``, ``warm_up_frames``, ``gaps`` (where the tracker lost the person: no pose is drawn
    or keyed there) and ``suspected_id_swaps``, gesture-peak ``markers`` candidates and the
    ``place_with`` arguments for ``cutmaster_place_matte``. Open the contact sheet before saying
    anything: ids are numbered there.

    ``overlay`` is ``skeleton`` (bones and joints), ``glow:<joints>`` or ``trail:<joints>`` (a glowing
    dot, with a fading trail, on the named joints, e.g. ``glow:right_wrist,left_wrist``) or ``none``
    (pose files and sheet only). Then ``cutmaster_attach_joint`` makes a Fusion tool follow one joint.
    Joints are the COCO 17: nose, left_eye, right_eye, left_ear, right_ear, left_shoulder,
    right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee,
    right_knee, left_ankle, right_ankle (left and right are the person's own).

    A timeline item gets ``place_with`` for ``cutmaster_place_matte``; a media pool clip does not (a
    clip has no place on the timeline: put it on one and place the overlay against that item). The
    overlay is placed above the source and does not inherit its Inspector transform: the start
    response warns when the item has one. At most 4000 frames a run; the overlay's disk size is
    checked first. Needs ``pip install 'cutmaster-ai[body]'`` and ffmpeg. A file stored rotated
    (a phone portrait clip with a rotation tag) is refused: rotate it upright first. Weights are
    downloaded once by an explicit command, never inside a call: ``cutmaster-ai models fetch
    vitpose-base``, ``rfdetr-nano`` (or ``rfdetr-small``) and ``yunet`` (the error lists what is
    missing). Licences: ViTPose, RF-DETR and ByteTrack Apache-2.0, YuNet MIT (``licence`` and
    ``licence_note`` in the response). Nothing leaves the machine. About 0.06 s a frame for the
    detector and decodes plus 0.06 s per person (on a 720p source) and 0.03 s a frame to write a
    720p overlay, on an M4 Pro.

    ``model="sam-3d-body"`` fits a 3D body (SAM 3D Body on the MHR rig; a choice, never the default:
    gated weights, SAM License, ``licence`` and ``licence_note`` in every result) to each tracked person
    and renders ``passes`` at the source's size, frame rate and timecode, as clips with alpha for
    ``cutmaster_place_matte``: ``double`` (a grey mesh over the actor, the review view), ``shadow``
    (the body's shadow on a ground plane fitted from the feet, lit by ``light``) and ``holdout`` (the
    body silhouette, as a matte for a title that should pass behind the person). The camera is
    assumed static. ``body3d`` in the result holds the camera, the ground plane, per person
    ``reprojection_px`` (the fit against the 2D pose), ``jitter_mm_per_frame`` before and after
    smoothing, ``contact_share`` (frames with a foot on the plane), failed frames, one ``place_with`` per
    pass, the per-person fit files and a digital-double contact sheet (the mesh and shadow over the
    plate, the light written on each cell). Three-quarter and full-body shots fit best; with the feet out
    of frame the floor and the shadow are guesses and the result says so. The 2D ``overlay`` is off
    in this mode unless asked for. At most 300 frames a run; start with 2 to 3 seconds. Extra
    ``pip install 'cutmaster-ai[body3d]'``; weights once, after accepting Meta's terms on Hugging Face (manual approval): ``cutmaster-ai models fetch sam-3d-body``, then
    ``cutmaster-ai models fetch sam-3d-body-code``.

    Args:
        source: Unique id of a timeline item (frames are offsets from its first visible frame; it
            must not be retimed and must run at the timeline's rate) or of a media pool clip.
        first_frame: First frame of the range (offset as above).
        last_frame: Last frame, inclusive; -1 = to the end. Run a short range first.
        people: ``all``, or the track numbers to keep, e.g. ``1`` or ``1,3`` (numbers are by first
            appearance and match a run over the same range). Pose is still computed for everyone.
        model: ``auto`` (``vitpose-base``, Apache-2.0), ``vitpose-plus-small`` or ``vitpose-plus-base``
            for 2D pose; ``sam-3d-body`` for the 3D fit (still tracks with ViTPose).
        overlay: ``skeleton``, ``glow:<joints>``, ``trail:<joints>`` or ``none``. Empty = ``skeleton``
            for 2D, ``none`` for ``model="sam-3d-body"``, which refuses any other value (the overlay
            clip would want the track the shadow pass takes).
        analysis_fps: 0 = pose on every frame (the default); a lower rate analyses every Nth frame
            and interpolates between analysed frames (never across a gap).
        detector: ``auto`` (the machine's pick), ``rfdetr-nano``, ``rfdetr-small`` or ``rfdetr-medium``.
        device: ``auto`` (mps, then cuda, then cpu), ``mps``, ``cuda`` or ``cpu``.
        output_dir: Folder for the outputs; empty = ``~/Documents/resolve-exports/pose``.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
        backend: ``local`` (default). Remote backends are not available yet and are refused.
        max_cost_usd: Reserved for remote backends; nothing local costs money.
        passes: 3D only: any of ``double``, ``shadow``, ``holdout``; empty = all three. Each is placed
            on its own track above the source (``body3d.passes.<name>.place_with``).
        light: 3D only: ``{"azimuth": degrees, "elevation": degrees, "opacity": 0.05 to 1}`` for the
            shadow. Azimuth runs clockwise seen from above: 0 a lamp on the camera's side (shadow
            behind the person), 90 on the frame's right (shadow to the left), 180 behind the person
            (shadow towards the camera). Elevation 90 is overhead, 10 a low sun. Default 30, 50, 0.6.
            Match it to the plate's light; the value used is written on the contact sheet.
        hands: 3D only: also run SAM 3D Body's hand decoders (slower; only for hand work).
    """
    return json.dumps(
        _ser(
            track_body(
                source=source,
                first_frame=first_frame,
                last_frame=last_frame,
                people=people,
                model=model,
                overlay=overlay,
                analysis_fps=analysis_fps,
                detector=detector,
                device=device,
                output_dir=output_dir,
                timeline=timeline,
                backend=backend,
                max_cost_usd=max_cost_usd,
                passes=passes,
                light=light,
                hands=hands,
            )
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# cutmaster_attach_joint
# ---------------------------------------------------------------------------

#: A Point key written from a pose must read back within this (normalised units).
_KEY_TOLERANCE = 1e-4
#: A joint this close to the frame edge (share of the short side) is not judged by the frame check:
#: its effect is clipped there.
_EDGE_SHARE = 0.03
#: How many of the written keys are read back and compared (always includes first, middle, last).
_SAMPLES = 7
#: The most keys one call writes. The path is built as one BezierSpline per axis filled in a single
#: ``SetKeyFrames`` call and joined through an XYPath: measured on 21.2.1.7, 4000 keys take 1.6 to 2.4 s
#: in all (write, connect and read back), and the values read back exactly. 4000 is the most frames ``cutmaster_track_body``
#: takes in a run.
MAX_KEYS = 4000
#: The fallback, a PolyPath written one key at a time, costs more per key the more keys the input
#: holds (250 keys 0.2 s, 500 1.1 s, 1000 13 s, 1500 54 s, 3000 about 12 minutes) and holds the Resolve
#: gate while a client gives up after about a minute: it is only used up to this many keys.
MAX_KEYS_POLYPATH = 1000


def _read_track(pose_path: str, track: int) -> dict:
    """The pose header of one track plus its arrays: ``pose_path`` is a track's JSON, or a run's
    ``*-pose.json`` index. Returns the JSON dict with ``xy``, ``score`` and ``observed`` arrays added."""
    safe = paths.confine_output_path(pose_path)
    if not os.path.isfile(safe):
        raise InvalidAddress(
            f"{pose_path} is not a file; pass the pose_json or pose_index from the job result"
        )
    with open(safe, encoding="utf-8") as fh:
        data = json.load(fh)
    kind = data.get("kind")
    if kind == "cutmaster-body-pose-index":
        row = next((t for t in data["tracks"] if int(t["track"]) == int(track)), None)
        if row is None:
            raise InvalidAddress(
                f"track {track} is not in {pose_path} (tracks: {[t['track'] for t in data['tracks']]})"
            )
        return _read_track(row["pose_json"], track)
    if kind != "cutmaster-body-pose" or data.get("version") != 2:
        raise InvalidAddress(
            f"{pose_path} is not a CutMaster body pose file of this version; run cutmaster_track_body again"
        )
    if int(data["track"]) != int(track):
        raise InvalidAddress(f"{pose_path} holds track {data['track']}, not track {track}")
    arrays = paths.confine_output_path(os.path.join(os.path.dirname(safe), data["arrays"]))
    if not os.path.isfile(arrays):
        raise InvalidAddress(f"the arrays file {data['arrays']} beside {pose_path} is missing")
    with np.load(arrays, allow_pickle=False) as z:
        data["xy"], data["score"], data["observed"] = z["xy"], z["score"], z["observed"]
    return data


def _numeric_keys(raw) -> list[float]:
    """Frames of the keys in a ``GetKeyFrames()`` answer: ``{frame: {1: value, ...}}`` for a spline
    (the frames are the keys), ``{n: frame}`` for a PolyPath; ``__flags`` is not a key."""
    if not isinstance(raw, dict):
        return []
    out = []
    for k, v in raw.items():
        if k == "__flags":
            continue
        if isinstance(v, dict):
            out.append(float(k))
        elif isinstance(v, int | float) and not isinstance(v, bool) and abs(v) < 1e8:
            out.append(float(v))
    return sorted(out)


def _path_keys(tool, input_name: str) -> tuple[str | None, list[float], list[float]]:
    """``(modifier id, x key frames, y key frames)`` of a Point input's path, ``(None, [], [])`` when
    it has none. An XYPath keeps its keys on two splines (X and Y); a PolyPath on itself."""
    owner = fu.connected_tool(fa._input_obj(tool, input_name))
    if owner is None:
        return None, [], []
    kind = fu.tool_id(owner)
    if kind == "XYPath":
        keys = []
        for axis in ("X", "Y"):
            spline = fu.connected_tool(owner[axis])
            keys.append(_numeric_keys(spline.GetKeyFrames()) if spline is not None else [])
        return kind, keys[0], keys[1]
    keys = _numeric_keys(owner.GetKeyFrames())
    return kind, keys, keys


def _remove_modifier(tool, input_name: str) -> int:
    """Disconnect and delete the path on an input (an XYPath with its two splines, or a PolyPath).
    Returns how many keys it held; raises when the input is still connected afterwards."""
    inp = fa._input_obj(tool, input_name)
    owner = fu.connected_tool(inp)
    if owner is None:
        return 0
    kind, xs, _ys = _path_keys(tool, input_name)
    children = []
    if kind == "XYPath":
        for axis in ("X", "Y"):
            child = fu.connected_tool(owner[axis])
            if child is not None:
                children.append(child)
    inp.ConnectTo(None)
    for t in (owner, *children):
        with contextlib.suppress(Exception):
            t.Delete()
    if fu.connected_tool(fa._input_obj(tool, input_name)) is not None:
        raise WriteNotApplied(
            f"could not remove the {kind} on {input_name}; remove it with cutmaster_fusion_disconnect"
        )
    return len(xs)


#: The names Fusion gives an XYPath's two splines (``XYPath1X``, ``XYPath1Y1``, ``EllCenterXYPath1X``).
_XY_SPLINE_NAME = re.compile(r"XYPath\d+[XY]\d*$")


def _remove_orphan_splines(comp) -> list[str]:
    """Delete the BezierSplines an XYPath left behind: named like an XYPath's X or Y spline and
    connected to nothing. Edit > Undo of an attach removes the XYPath but not the splines that were
    made with it (measured on 21.2.1.7: after Undo, Redo and Undo the comp held four splines on no
    input), so a replace sweeps them. Returns the names removed; anything whose connections cannot be
    read is left alone."""
    doomed = []
    for t in fu.tools_iter(comp):
        if fu.tool_id(t) != "BezierSpline" or not _XY_SPLINE_NAME.search(fu.tool_name(t)):
            continue
        try:
            outputs = t.GetOutputList() or {}
            outputs = list(outputs.values()) if isinstance(outputs, dict) else list(outputs)
            if outputs and all(not (o.GetConnectedInputs() or {}) for o in outputs):
                doomed.append(t)
        except Exception:  # noqa: BLE001 - cannot tell: leave it
            continue
    names = [fu.tool_name(t) for t in doomed]
    for t in doomed:
        with contextlib.suppress(Exception):
            t.Delete()
    return names


class _RouteFailed(ResolveError):
    """The XYPath route did not take (the PolyPath fallback runs instead)."""

    code = "XYPATH_FAILED"


def _write_xypath(comp, tool, input_name: str, frames: list[int], point) -> None:
    """Join a BezierSpline per axis, filled in one call each, through an XYPath on the Point input.

    Measured on 21.2.1.7:

    * The XYPath must come from ``tool.AddModifier(input, "XYPath")``. One made with ``comp.XYPath()``
      and assigned to the input reads back right but renders as the input's default value on every
      frame after the first.
    * ``SetKeyFrames(keys, True)`` drops the first key, so keys go in with ``replace`` False. A new
      spline already holds a key at the comp's current time; any key that is not one of ours is deleted
      (``DeleteKeyFrames``). Fusion makes smooth tangents itself.
    * The splines are filled before they are connected to the XYPath (connecting an empty one adds a
      stray key).

    Nothing is left behind when it fails: the tools made so far are deleted and ``_RouteFailed`` is
    raised.
    """
    created: list = []
    inp = fa._input_obj(tool, input_name)
    wanted = {float(f) for f in frames}
    try:
        try:
            fa._attach(comp, tool, input_name, "XYPath")
        except ResolveError as exc:
            raise _RouteFailed(str(exc)) from exc
        owner = fu.connected_tool(inp)
        if owner is None or fu.tool_id(owner) != "XYPath":
            raise _RouteFailed("the XYPath did not connect to the input")
        created.append(owner)
        sx, sy = comp.BezierSpline(), comp.BezierSpline()
        created += [t for t in (sx, sy) if t is not None]
        if sx is None or sy is None:
            raise _RouteFailed("comp.BezierSpline() returned nothing")
        pts = [point(f) for f in frames]
        sx.SetKeyFrames({f: {1: p[0]} for f, p in zip(frames, pts, strict=True)}, False)
        sy.SetKeyFrames({f: {1: p[1]} for f, p in zip(frames, pts, strict=True)}, False)
        for spline in (sx, sy):
            for stray in [k for k in _numeric_keys(spline.GetKeyFrames()) if k not in wanted]:
                spline.DeleteKeyFrames(stray)
            if set(_numeric_keys(spline.GetKeyFrames())) != wanted:
                raise _RouteFailed("a spline did not hold exactly the keys that were written")
        owner["X"] = sx
        owner["Y"] = sy
        for f in {frames[0], frames[len(frames) // 2], frames[-1]}:
            want, got = point(f), _point_at(tool, input_name, f)
            if max(abs(want[0] - got[0]), abs(want[1] - got[1])) > _KEY_TOLERANCE:
                raise _RouteFailed(f"the path reads {got} at frame {f}, not {want}")
    except Exception:
        with contextlib.suppress(Exception):
            if fu.connected_tool(inp) is not None:
                inp.ConnectTo(None)
        for t in reversed(created):
            with contextlib.suppress(Exception):
                t.Delete()
        raise


def _write_polypath(comp, tool, input_name: str, frames: list[int], point, progress: dict) -> None:
    """The fallback: a PolyPath written one key at a time (``progress['written']`` counts them)."""
    first_x, first_y = point(frames[0])
    fa.key_input(comp, tool, input_name, float(frames[0]), [first_x, first_y])
    progress["written"] = 1
    for f in frames[1:]:
        x, y = point(f)
        tool.SetInput(input_name, {1: x, 2: y}, float(f))
        progress["written"] += 1


def _point_at(tool, input_name: str, frame: float):
    value = tool.GetInput(input_name, float(frame))
    if isinstance(value, dict):
        return float(value.get(1, value.get("1"))), float(value.get(2, value.get("2")))
    return float(value[0]), float(value[1])


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _comp_time_shift(comp, item) -> tuple[int | None, list[str]]:
    """``(shift, notes)``: item frame ``f`` shows the comp at time ``f + shift``.

    A Fusion comp's time is anchored to the clip's in-point *when the comp was made*, not to the item's
    current left offset: comp time = file frame + ``COMPN_GlobalStart`` (which reads minus that
    in-point), so after a head trim item frame ``f`` shows comp time ``f + left offset +
    GlobalStart``. ``COMPN_RenderStart`` is the comp time of the item's first frame and must agree.
    Measured on 21.2.1.7 with a red dot keyed to encode the comp time, on a clip placed at 30 and
    trimmed to 36 and to 25, and on a clip trimmed to 36 before the comp was made (the shift reads 6,
    -5 and 0). ``None`` when neither attribute can be read.
    """
    attrs = fu.attrs_of(comp)
    left = item.GetLeftOffset()
    found: dict[str, int] = {}
    if _number(attrs.get("COMPN_GlobalStart")) and left is not None:
        found["COMPN_GlobalStart plus the left offset"] = round(left + attrs["COMPN_GlobalStart"])
    if _number(attrs.get("COMPN_RenderStart")):
        found["COMPN_RenderStart"] = round(attrs["COMPN_RenderStart"])
    if not found:
        return None, [
            "the comp's time anchor (COMPN_GlobalStart) could not be read, so the keys are placed at "
            "the item's frame numbers; that is wrong on a trimmed item. The result is not verified"
        ]
    first = next(iter(found.values()))
    if len(set(found.values())) > 1:
        return first, [
            f"the comp's time anchors disagree ({found}): the keys use the first; the result is not "
            "verified until the exported frames confirm it"
        ]
    return first, []


def _to_timeline_px(
    item, tl, src_w: float, src_h: float, sx: float, sy: float
) -> tuple[float, float]:
    """Where source pixel ``(sx, sy)`` lands in an exported timeline frame, from the item's own
    Pan, Tilt and Zoom (the calibrated inverse in ``utils.reframe.transform_to_crop``)."""
    tl_w = float(compat.get_setting(tl, "timelineResolutionWidth"))
    tl_h = float(compat.get_setting(tl, "timelineResolutionHeight"))
    props = {}
    for key in ("Pan", "Tilt", "ZoomX"):
        try:
            props[key] = float(compat.get_property(item, key))
        except (TypeError, ValueError):
            props[key] = {"ZoomX": 1.0}.get(key, 0.0)
    crop = reframe.transform_to_crop(src_w, src_h, tl_w, tl_h, props)
    s = crop["scale"]
    return tl_w / 2 + (sx - crop["center_x"]) * s, tl_h / 2 + (sy - crop["center_y"]) * s


def _image_size(path: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def _find_colour(
    path: str, near: tuple[float, float], colour, tolerance: int = 45, radius: int = 160
):
    """The effect's centre: the cluster of pixels within ``tolerance`` of ``colour`` nearest to
    ``near`` (a window of ``radius`` px), so same-coloured clothing farther off does not drag it.
    Returns ``(x, y, pixel count)`` or None."""
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGB"))
    h, w = arr.shape[:2]
    x0, x1 = max(0, int(near[0]) - radius), min(w, int(near[0]) + radius)
    y0, y1 = max(0, int(near[1]) - radius), min(h, int(near[1]) + radius)
    if x0 >= x1 or y0 >= y1:
        return None
    win = arr[y0:y1, x0:x1].astype(int)
    hit = abs(win - [int(c) for c in colour]).sum(axis=-1) <= tolerance
    if hit.sum() < 6:
        return None
    ys, xs = hit.nonzero()
    xs, ys = xs + x0, ys + y0
    nearest = int(((xs - near[0]) ** 2 + (ys - near[1]) ** 2).argmin())
    keep = (xs - xs[nearest]) ** 2 + (ys - ys[nearest]) ** 2 <= 30**2
    if keep.sum() < 6:
        return None
    return float(xs[keep].mean()), float(ys[keep].mean()), int(keep.sum())


def _mark(path: str, expected: tuple[float, float], out_path: str) -> str:
    """A copy of the exported frame with a crosshair where the joint should be."""
    from PIL import Image, ImageDraw

    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    x, y = expected
    r = max(12, im.height // 60)
    d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 0), width=3)
    d.line([x - 2 * r, y, x + 2 * r, y], fill=(255, 255, 0), width=2)
    d.line([x, y - 2 * r, x, y + 2 * r], fill=(255, 255, 0), width=2)
    im.save(out_path)
    return out_path


def _check_source(item, data: dict) -> tuple[int, list[str]]:
    """Refuse a pose that is not of this item's media, and say how the frames map.

    Returns ``(shift, warnings)``: ``item frame = range.first_frame + offset + shift``. The pose file
    names the file frame its offsets count from (``source.file_first``); the item's left offset now
    may differ (a re-trim), and the shift is the difference.
    """
    src = data["source"]
    pool = item.GetMediaPoolItem()
    if pool is None:
        raise InvalidAddress(
            f"{item.GetName()!r} has no media pool clip (a generator, title or nested timeline), "
            "so a pose cannot belong to it"
        )
    if src["kind"] == "item":
        if item.GetUniqueId() != src["id"]:
            raise InvalidAddress(
                f"this pose was made from timeline item {src['id']}, not {item.GetUniqueId()}: "
                "run cutmaster_track_body on this item (the frames would not line up)"
            )
    elif pool.GetUniqueId() != src["id"]:
        raise InvalidAddress(
            f"this pose was made from media pool clip {src['id']}, but this item shows clip "
            f"{pool.GetUniqueId()}: run cutmaster_track_body on this item"
        )
    props = compat.get_clip_property(pool) or {}
    if props.get("File Path") and os.path.realpath(props["File Path"]) != os.path.realpath(
        src["path"]
    ):
        raise InvalidAddress(
            f"this pose was made from {src['path']}, but the item shows {props['File Path']}: "
            "run cutmaster_track_body on this item"
        )
    duration = int(item.GetDuration())
    if abs((int(item.GetSourceEndFrame()) - int(item.GetSourceStartFrame())) - duration) > 1:
        raise InvalidAddress(
            f"item {item.GetName()!r} is retimed: its frames do not map one to one to the file's, "
            "so a pose cannot be keyed onto it"
        )
    left = item.GetLeftOffset()
    if left is None:
        raise InvalidAddress(f"Resolve returned no left offset for item {item.GetName()!r}")
    shift = int(src["file_first"]) - int(round(left))
    notes = []
    if shift:
        notes.append(
            f"the item starts {-shift:+d} frame(s) differently into the file than when the pose was "
            f"made (it was re-trimmed): keys are shifted by {shift:+d} frame(s) to stay on the same "
            "picture"
        )
    return shift, notes


def attach_joint(
    *,
    pose_file: str,
    track: int,
    joint: str,
    timeline_item_id: str,
    tool_name: str,
    input_name: str = "Center",
    comp_index: int = 1,
    every_n_frames: int = 1,
    first_frame: int = -1,
    last_frame: int = -1,
    offset_px: list[float] | None = None,
    replace: bool = False,
    skip_hidden: bool = False,
    check_frames: bool = True,
    probe_colour: list[int] | None = None,
    timeline: str = "",
    output_dir: str = "",
) -> dict:
    """The plain function behind ``cutmaster_attach_joint``; returns a result dict."""
    for label, value in (
        ("track", track),
        ("every_n_frames", every_n_frames),
        ("first_frame", first_frame),
        ("last_frame", last_frame),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    if every_n_frames < 1:
        raise InvalidAddress("every_n_frames must be 1 or more")
    if last_frame >= 0 and last_frame < first_frame:
        raise InvalidAddress(
            f"last_frame {last_frame} is before first_frame {first_frame}: swap them "
            f"(first_frame={last_frame}, last_frame={first_frame}), or leave both at -1 for the "
            "whole track"
        )
    jx = pose.joint_index(joint)
    off = [0.0, 0.0] if offset_px is None else [float(v) for v in offset_px]
    if len(off) != 2:
        raise InvalidAddress("offset_px must be [dx, dy] in source pixels")
    data = _read_track(pose_file, track)
    src_w, src_h = float(data["source"]["width"]), float(data["source"]["height"])
    range_first, first_off, last_off = (
        int(data["range"]["first_frame"]),
        int(data["first"]),
        int(data["last"]),
    )
    min_score = float(data.get("min_score", pose.MIN_SCORE))

    _, project, _ = _boilerplate()
    item, comp = fu.comp_target(
        project, "video", 1, 1, comp_index, timeline_item_id, timeline, comp_name="", scope="item"
    )
    warnings: list[str] = []
    shift, notes = _check_source(item, data)
    warnings += notes
    duration = int(item.GetDuration())
    pose_first, pose_last = range_first + first_off + shift, range_first + last_off + shift
    lo = max(pose_first, 0, first_frame if first_frame >= 0 else 0)
    hi = min(pose_last, duration - 1, last_frame if last_frame >= 0 else pose_last)
    if hi < lo:
        raise InvalidAddress(
            f"track {track} has pose on item frames {pose_first}..{pose_last} (the item has "
            f"{duration} frames); nothing in {first_frame}..{last_frame}"
        )
    outside = max(0, -pose_first) + max(0, pose_last - (duration - 1))
    if outside:
        warnings.append(
            f"{outside} of the track's frames lie outside the item (it is shorter or trimmed "
            "differently than when the pose was made): they are not keyed"
        )
    asked_lo = first_frame if first_frame >= 0 else None
    asked_hi = last_frame if last_frame >= 0 else None
    if (asked_lo is not None and asked_lo < lo) or (asked_hi is not None and asked_hi > hi):
        warnings.append(
            f"track {track} covers item frames {lo} to {hi} of the {asked_lo}..{asked_hi} asked for "
            "(the person is not tracked before or after that): the keys stop there"
        )
    frames = list(range(lo, hi + 1, every_n_frames))
    if frames[-1] != hi:
        frames.append(hi)  # always key the last frame so the path does not stop short
    arr_xy, arr_score = data["xy"], data["score"]

    def idx(frame: int) -> int:
        return frame - shift - range_first - first_off

    seen = [float(arr_score[idx(f), jx]) >= min_score for f in frames]
    vis = pose.joint_visibility([arr_score[idx(f), jx] for f in frames], frames[0], min_score)
    if vis["never_seen"]:
        raise InvalidAddress(
            f"{pose.JOINTS[jx]} of track {track} is never seen (score under {min_score}) on item "
            f"frames {frames[0]}..{frames[-1]}: it is off screen, hidden or the person was lost, "
            "so every key would be a guess. Pick another joint or range"
        )
    hidden = {
        "hidden_frames": vis["hidden_frames"],
        "hidden_spans": _spans_to_frames(frames, seen),
        "skipped": bool(skip_hidden),
    }
    if skip_hidden:
        frames = [f for f, ok in zip(frames, seen, strict=True) if ok]
    elif vis["hidden_frames"]:
        warnings.append(
            f"{pose.JOINTS[jx]} is hidden (score under {min_score}) on {vis['hidden_frames']} of "
            f"{vis['frames']} keyed frames, item frames {hidden['hidden_spans'][:4]}: those keys are "
            "interpolated guesses, not the joint. Pass skip_hidden=True to key only where it is seen"
        )
    if len(frames) > MAX_KEYS:
        raise InvalidAddress(
            f"{len(frames)} keys is over the {MAX_KEYS} one call writes. Use every_n_frames="
            f"{-(-len(frames) // MAX_KEYS) + 1} for the whole range, or call again for a range of "
            f"{MAX_KEYS} frames or fewer with first_frame and last_frame (each call replaces the "
            "input's path, so key a separate input per range)"
        )

    def point(frame: int) -> tuple[float, float]:
        x, y = arr_xy[idx(frame), jx]
        return (float(x) + off[0]) / src_w, 1.0 - (float(y) + off[1]) / src_h

    tool = fu.find_tool(comp, tool_name)
    inp = fa._input_obj(tool, input_name)
    data_type = fu.attrs_of(inp).get("INPS_DataType")
    if data_type != "Point":
        raise InvalidAddress(
            f"{tool_name}.{input_name} is a {data_type or 'unknown'} input; a joint drives a Point "
            "input such as Center (a Number input like Angle has no x and y). Pass input_name of a "
            "Point input; cutmaster_fusion_get_inputs lists them"
        )
    media_in = next((t for t in fu.tools_iter(comp) if fu.tool_id(t) == "MediaIn"), None)
    if media_in is None:
        warnings.append(
            "the comp has no MediaIn tool, so its image size was not checked against the pose's "
            "source frame; the keys assume the comp image is the source frame"
        )
    else:
        attrs = fu.attrs_of(media_in)
        w, h = attrs.get("TOOLI_ImageWidth"), attrs.get("TOOLI_ImageHeight")
        if not (w and h):
            warnings.append("the comp's MediaIn size could not be read, so it was not checked")
        elif abs(w / h - src_w / src_h) > 0.01:
            warnings.append(
                f"the comp image is {w}x{h} but the pose was made on {int(src_w)}x{int(src_h)}: the "
                "keys are normalised to the source frame and will sit off the joint"
            )
    par = float(data["source"].get("pixel_aspect", 1.0))
    if abs(par - 1.0) > 0.01:
        warnings.append(
            f"the source has non-square pixels ({par:.3f}); the keys are normalised to the image so "
            "they stay right, but check the exported frames"
        )
    transform = _item_transform(item)
    note = _transform_note(transform)
    if note:
        warnings.append(
            note.split(": an overlay")[0]
            + ": the frame check models Pan, Tilt and Zoom only, as read now (not keyframed values)"
        )

    comp_shift, comp_notes = _comp_time_shift(comp, item)
    warnings += comp_notes
    comp_confirmed = comp_shift is not None and not comp_notes
    comp_shift = comp_shift or 0
    times = [f + comp_shift for f in frames]  # the comp times the keys go at
    wanted_frames = {float(t) for t in times}

    def point_at_time(t: float) -> tuple[float, float]:
        return point(int(round(t)) - comp_shift)

    if fa._has_expression(inp):
        raise InvalidAddress(
            f"{tool_name}.{input_name} has an expression; clear it first "
            "(cutmaster_fusion_bulk_set_expressions with expression null)"
        )
    owner = fu.connected_tool(inp)
    old_kind, old_x, _ = _path_keys(tool, input_name)
    if owner is not None and old_kind not in ("XYPath", "PolyPath"):
        raise InvalidAddress(
            f"{tool_name}.{input_name} is driven by {fu.tool_id(owner)}, which this tool does not "
            "replace; disconnect it first (cutmaster_fusion_disconnect)"
        )
    if owner is not None and not replace:
        raise InvalidAddress(
            f"{tool_name}.{input_name} already has a {old_kind} with {len(old_x)} key(s); writing "
            "the joint's path over it would mix two animations. Pass replace=True to remove it (all "
            "its keys) and write the path, or choose another input"
        )
    replaced = 0
    orphans: list[str] = []
    route = "xypath"
    progress = {"written": 0}
    started = time.monotonic()
    try:
        with fu.undo_group(comp, "CutMaster attach joint"):
            if owner is not None:
                replaced = _remove_modifier(tool, input_name)
            try:
                _write_xypath(comp, tool, input_name, times, point_at_time)
            except Exception as exc:  # noqa: BLE001 - fall back to the slower route, and say so
                if len(frames) > MAX_KEYS_POLYPATH:
                    raise WriteNotApplied(
                        f"the XYPath route failed ({type(exc).__name__}: {exc}) and the PolyPath "
                        f"fallback takes at most {MAX_KEYS_POLYPATH} keys (it slows as keys are "
                        f"added); use every_n_frames={-(-len(frames) // MAX_KEYS_POLYPATH) + 1}"
                    ) from exc
                route = "polypath"
                warnings.append(
                    f"the XYPath route failed ({type(exc).__name__}: {exc}); the path was written "
                    "as a PolyPath, one key at a time (slower)"
                )
                _write_polypath(comp, tool, input_name, times, point_at_time, progress)
            if owner is not None:
                orphans = _remove_orphan_splines(comp)
    except ResolveError:
        raise
    except Exception as exc:  # noqa: BLE001 - say how far it got and how to undo it
        raise WriteNotApplied(
            f"writing the path to {tool_name}.{input_name} failed after {progress['written']} of "
            f"{len(frames)} keys ({type(exc).__name__}: {exc}). "
            f"keys_written_before_failure={progress['written']}. It is one undo step: open the "
            "Fusion page with this comp open and use Edit > Undo, or run again with replace=True "
            "to overwrite it",
            remediation="undo on the Fusion page with the comp open, or retry with replace=True",
        ) from exc
    write_s = time.monotonic() - started
    modifier, keys_x, keys_y = _path_keys(tool, input_name)
    extra = [k for k in keys_x if k not in wanted_frames]
    if extra:
        warnings.append(
            f"the input holds {len(extra)} key(s) that were not written (frames {extra[:5]}...)"
        )
    picks = sorted(
        {frames[round(i * (len(frames) - 1) / max(_SAMPLES - 1, 1))] for i in range(_SAMPLES)}
    )
    sampled, worst = [], 0.0
    for f in picks:
        want = point(f)
        got = _point_at(tool, input_name, f + comp_shift)
        err = max(abs(want[0] - got[0]), abs(want[1] - got[1]))
        worst = max(worst, err)
        sampled.append(
            {"frame": f, "wanted": [round(v, 5) for v in want], "read": [round(v, 5) for v in got]}
        )
    written_back = len([k for k in keys_x if k in wanted_frames])
    same_keys = sorted(keys_x) == sorted(keys_y)
    keys_ok = written_back == len(frames) and worst <= _KEY_TOLERANCE and same_keys and not extra
    verified = keys_ok and comp_confirmed
    result = {
        "tool": tool_name,
        "input": input_name,
        "modifier": modifier,
        "route": route,
        "joint": pose.JOINTS[jx],
        "track": track,
        "frames": {
            "first": frames[0],
            "last": frames[-1],
            "keys_written": len(frames),
            "every_n": every_n_frames,
            "comp_time_shift": comp_shift,
        },
        "source": {"kind": data["source"]["kind"], "shift_frames": shift},
        "hidden": hidden,
        "replaced_keys": replaced,
        "replaced_modifier": old_kind if owner is not None else None,
        "orphan_splines_removed": orphans,
        "readback": {
            "keys_on_input": len(keys_x),
            "keys_in_range": written_back,
            "other_keys": extra[:20],
            "x_and_y_keys_match": same_keys,
            "sampled": sampled,
            "max_error": round(worst, 7),
            "tolerance": _KEY_TOLERANCE,
        },
        "verified": verified,
        "seconds": round(write_s, 2),
        "item_transform": transform,
        "warnings": warnings,
    }
    if not keys_ok:
        result["warnings"].append(
            "the keys did not read back as written (see readback); do not trust the effect until "
            "the exported frames confirm it"
        )
    if check_frames:
        result["frame_check"] = _frame_check(
            item,
            project,
            timeline,
            point_px=lambda f: (float(arr_xy[idx(f), jx, 0]), float(arr_xy[idx(f), jx, 1])),
            frames=frames,
            src=(src_w, src_h),
            off=off,
            probe_colour=probe_colour,
            output_dir=output_dir,
        )
        if result["frame_check"]["within_12px"] is False:
            # the keys read back as written but the picture disagrees: the geometry is wrong
            result["verified"] = False
            result["warnings"].append(
                "the effect is not where the joint is in the exported frames (frame_check "
                "within_12px is False): the keys are on the wrong frames or the wrong place; undo "
                "them (Edit > Undo on the Fusion page) and do not use this result"
            )
    return result


def _spans_to_frames(frames: list[int], seen: list[bool]) -> list[list[int]]:
    """``[[first, last], ...]`` item frames of the runs of keyed frames where the joint is not seen."""
    out: list[list[int]] = []
    previous_hidden = False
    for f, ok in zip(frames, seen, strict=True):
        if ok:
            previous_hidden = False
            continue
        if previous_hidden:
            out[-1][1] = f
        else:
            out.append([f, f])
        previous_hidden = True
    return out


def _frame_check(item, project, timeline, *, point_px, frames, src, off, probe_colour, output_dir):
    """Export the first, middle and last keyed frame and say where the joint should be on each."""
    tl = (
        addressing.resolve_timeline(project, timeline) if timeline else project.GetCurrentTimeline()
    )
    item_start = int(item.GetStart())
    picks = sorted({frames[0], frames[len(frames) // 2], frames[-1]})
    out = paths.confine_output_path(output_dir or DEFAULT_POSE_DIR)
    out = os.path.join(out, "frame-checks", f"{int(time.time())}-{uuid.uuid4().hex[:6]}")
    os.makedirs(out, exist_ok=True)
    tl_w = float(compat.get_setting(tl, "timelineResolutionWidth"))
    checks = []
    with media.captured_frames(
        [item_start + f for f in picks], timeline=tl, format="png", output_dir=out
    ) as rows:  # the exporter's staging folder is removed on exit: keep copies beside the marks
        for f, row in zip(picks, rows, strict=True):
            if row.get("error") or not row.get("path"):
                checks.append({"frame": f, "error": row.get("error") or "no frame was exported"})
                continue
            kept = shutil.copyfile(row["path"], os.path.join(out, f"frame-{f}.png"))
            width_px, height_px = _image_size(kept)
            sx, sy = point_px(f)
            ex, ey = _to_timeline_px(item, tl, src[0], src[1], sx + off[0], sy + off[1])
            scale = width_px / tl_w  # the exported file may not be the timeline's size
            ex, ey = ex * scale, ey * scale
            marked = _mark(kept, (ex, ey), os.path.join(out, f"frame-{f}-expected.png"))
            entry = {
                "frame": f,
                "exported": kept,
                "expected_px": [round(ex, 1), round(ey, 1)],
                "marked": marked,
            }
            margin = max(8.0, _EDGE_SHARE * min(width_px, height_px))
            if not (margin <= ex <= width_px - margin and margin <= ey <= height_px - margin):
                entry["edge"] = (
                    "the joint is at or past the frame edge, so the effect is cut off there: "
                    "its distance is not judged"
                )
            elif probe_colour:
                found = _find_colour(kept, (ex, ey), probe_colour, radius=max(40, int(160 * scale)))
                if found:
                    entry["found_px"] = [round(found[0], 1), round(found[1], 1)]
                    entry["distance_px"] = round(
                        ((found[0] - ex) ** 2 + (found[1] - ey) ** 2) ** 0.5, 1
                    )
                else:
                    entry["found_px"] = None
            checks.append(entry)
    judged = [c for c in checks if "edge" not in c and "error" not in c]
    verdict = None
    if probe_colour and judged:
        verdict = all(c.get("distance_px") is not None and c["distance_px"] <= 12 for c in judged)
    return {
        "checks": checks,
        "within_12px": verdict,
        "how": (
            "probe_colour found the effect and measured its distance from the joint"
            if probe_colour
            else "no probe_colour was given: open each marked image; the yellow ring is where the "
            "joint is, and the effect should be on it"
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_attach_joint(
    pose_file: str,
    track: int,
    joint: str,
    timeline_item_id: str,
    tool_name: str,
    input_name: str = "Center",
    comp_index: int = 1,
    every_n_frames: int = 1,
    first_frame: int = -1,
    last_frame: int = -1,
    offset_px: list[float] | None = None,
    replace: bool = False,
    skip_hidden: bool = False,
    check_frames: bool = True,
    probe_colour: list[int] | None = None,
    timeline: str = "",
    output_dir: str = "",
) -> str:
    """Make a Fusion tool input follow one body joint: writes the joint's path from a pose track and checks it.

    Reads the pose file that ``cutmaster_track_body`` wrote, and drives the Point input ``input_name``
    of the tool ``tool_name`` in the item's Fusion comp (``cutmaster_add_fusion_comp``, then
    ``cutmaster_fusion_add_tool`` and ``cutmaster_fusion_connect`` build the effect first) with the
    joint's position on each frame, in one undo step. Position is normalised to the comp image (the
    source frame: x from the left, y from the bottom, so ``Center`` of a Glow, Ellipse mask or Transform
    works as is). The path is an XYPath modifier whose X and Y are BezierSplines filled in one call
    each (measured: 4000 keys in 1.6 to 2.4 s; Fusion makes the tangents, so frames between keys
    move smoothly); if that fails it falls back to a PolyPath written key by key (at most 1000 keys,
    far slower) and the result says so (``route``). Needs the item's own comp, not the Fusion page.

    Refuses before writing: a pose made from another clip or another timeline item (the frames would
    not line up); a retimed item; a joint never seen on the keyed frames; more than 4000 keys in one
    call (use ``every_n_frames``); an input that already has a path (``replace=True`` removes the old
    XYPath or PolyPath with its splines, all its keys, and reports how many it held) or any other
    modifier or an expression (disconnect it first). A pose made before the item was re-trimmed is
    shifted to the same picture and the result says so. The keys go at the comp time each frame
    shows, read from the comp (it is anchored to the clip's in-point when the comp was made, so a
    head-trimmed item's comp time is not its frame number: ``frames.comp_time_shift``). A joint hidden for a while (off screen,
    behind the body, the person lost) is reported as ``hidden`` with its frame spans; those keys are
    guesses unless ``skip_hidden=True``, which keys only where the joint is seen.

    Reads back the key frames of both splines and seven sampled values (``verified``, which is also False when the comp time cannot be read or the frame
    check puts the effect off the joint), then exports
    the first, middle and last keyed frames and draws a yellow ring where the joint is
    (``frame_check``). With ``probe_colour`` ``[r, g, b]`` (the effect's colour, e.g. a red dot) it
    also finds the effect in the exported frame and reports the distance in pixels (``within_12px``;
    a joint at the frame edge is not judged); without it, open the marked images and look. The ring
    uses the item's Pan, Tilt and Zoom as read now; rotation, flips, crops and keyframed transforms
    are not modelled (the result lists ``item_transform`` and warns). If a write fails part way, the
    error says how far it got and how to undo (Edit > Undo on the Fusion page with the comp open).

    Args:
        pose_file: The ``pose_json`` of a track or the run's ``pose_index`` from the job result.
        track: Track number (from the contact sheet).
        joint: A COCO joint: ``right_wrist``, ``left_ankle``, ``nose``... (``right wrist`` also works).
        timeline_item_id: Unique id of the timeline item the pose was made from (the comp is on it).
        tool_name: Name of the tool in the comp (e.g. ``Ell`` or ``Glow1``).
        input_name: A Point input of that tool (default ``Center``).
        comp_index: 1-based Fusion comp index on the item.
        every_n_frames: Key every Nth frame (the last frame is always keyed); 1 = every frame (at most 4000 keys). More than 1 interpolates between keys and sat 9 to 54 px off fast motion in testing: keep 1 where the motion is fast.
        first_frame: First item frame to key (-1 = where the pose starts).
        last_frame: Last item frame to key (-1 = where the pose ends).
        offset_px: ``[dx, dy]`` in source pixels added to the joint (to sit above the wrist, e.g. ``[0, -60]``).
        replace: Remove the input's existing XYPath or PolyPath first (all of its keys, and any unconnected XYPath splines Undo left in the comp).
        skip_hidden: Key only the frames where the joint is seen (the path interpolates across the rest).
        check_frames: Export and mark frames (set False to skip the three exports).
        probe_colour: ``[r, g, b]`` of the effect, to measure it in the exported frames.
        timeline: Timeline id, name or index; empty = the current timeline.
        output_dir: Folder for the checked frames; empty = ``~/Documents/resolve-exports/pose``.
    """
    return json.dumps(
        _ser(
            attach_joint(
                pose_file=pose_file,
                track=track,
                joint=joint,
                timeline_item_id=timeline_item_id,
                tool_name=tool_name,
                input_name=input_name,
                comp_index=comp_index,
                every_n_frames=every_n_frames,
                first_frame=first_frame,
                last_frame=last_frame,
                offset_px=offset_px,
                replace=replace,
                skip_hidden=skip_hidden,
                check_frames=check_frames,
                probe_colour=probe_colour,
                timeline=timeline,
                output_dir=output_dir,
            )
        ),
        indent=2,
    )
