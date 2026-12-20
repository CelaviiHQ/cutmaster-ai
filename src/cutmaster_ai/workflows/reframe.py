"""Auto reframe to 9:16 (#8): ``cutmaster_auto_reframe``.

Two calls. The first reads the timeline's video items from Resolve (once, under the gate), then runs
``utils.reframe.analyse`` in a background job (``utils/jobs.py``): detect and track people, find
the shot cuts, pick the subject per shot, frame the head, write a ``plan.json`` and two contact
sheets per item. The job never touches Resolve and changes nothing in it.

The second call, ``apply_plan=<plan.json>``, builds a **new** vertical timeline from that plan. The
source timeline is never written (its items are read before and after and compared). Three routes,
chosen by the plan:

* ``item``: ``DuplicateTimeline`` of the source, the copy switched to the target resolution, and one
  ``Pan``/``Tilt``/``ZoomX``/``ZoomY`` per video item (``SetProperties``, read back). Keeps
  transitions, titles, effects and audio. Used when no item needs a framing change inside it.
* ``hold``: a new empty timeline, the source ranges appended as one item per hold (the framing jumps
  at the hold boundaries, listed in the result), each with its own values. Carries video and the
  video items' own audio only.
* ``follow``: the smoothed path as Inspector keyframes, through an FCPXML import (the spike's
  winner: keyframes land within a pixel of the plan). Carries video and the video items' own audio.

Every written value is read back, and an exported frame of each hold is checked for the subject's
head (a verification job runs the detector on it). The calibration of the values is in
``utils.reframe.crop_to_transform``.
"""

from __future__ import annotations

import json
import os
import re
import time
from fractions import Fraction
from urllib.parse import quote

from .. import addressing, compat, context, readback
from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    OutputPathRefused,
    ResolveError,
    ResolveVersionTooOld,
    WriteNotApplied,
    compare_builds,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from ..tools import interchange
from ..tools.timeline_edit import _write_properties
from ..tools.timeline_mgmt import _unused_name
from ..utils import (
    jobs,
    machine,
    media,
    model_advice,
    model_backend,
    model_register,
    paths,
    reframe,
)
from ..utils import sam as _sam
from ..utils.lazy_numpy import np
from . import matting, shots

#: Where plans and sheets go, unless ``paths`` says otherwise.
DEFAULT_REFRAME_DIR = os.path.join(
    os.path.expanduser("~"), "Documents", "resolve-exports", "reframe"
)

#: Item properties the apply step writes (and reads back).
_FRAME_KEYS = ("ZoomX", "ZoomY", "Pan", "Tilt")
#: ``Scaling`` values measured on 21.2.1.7: 0 project default, 1 crop, 2 fit, 3 fill, 4 stretch.
SCALING_FIT = 2
#: The model names the tool takes (``sam3`` is refused: see ``_check_args``).
MODELS = ("auto", "rfdetr-nano", "rfdetr-small", "rfdetr-medium")
#: Share of the output width inside which the subject's head must sit for ``verified``.
MIDDLE = 0.6
#: A head this near (share of the width) to where the plan says it should be is the subject.
FIND_TOLERANCE = 0.18


class ShotCutsUnavailable(ResolveError):
    """The shots extra is not installed or the cut finder failed."""

    code = "SHOT_CUTS_UNAVAILABLE"
    category = "not_applied"


# ---------------------------------------------------------------------------
# Shot cuts: the one call into workflows.shots
# ---------------------------------------------------------------------------

_CUT_CHUNK = 30000


def find_cuts_in_file(
    path: str, first: int, last: int, *, poll_s: float = 0.25, timeout_s: float | None = None
) -> list[int]:
    """File frames where a new shot starts inside ``first..last``, from ``shots.find_shot_cuts``.

    A thin wrapper over that public function (OmniShotCut, TransNetV2 when that is all that is
    installed): it starts the job, waits for it and returns the cut frames (a dissolve counts at its
    middle, a jump cut as a cut). A long range goes in chunks of 30000 frames that share one frame, so
    a cut on a chunk boundary is found. Raises ``ShotCutsUnavailable`` when the extra is missing, the
    job fails or one chunk takes longer than ``timeout_s`` (default: 25 frames a second of
    waiting at least, 120 s minimum); the analysis then says shot cuts were not looked for. Runs on the
    analysis job's thread.
    """
    out: list[int] = []
    start = first
    while start < last:
        end = min(last, start + _CUT_CHUNK - 1)
        try:
            started = shots.find_shot_cuts(path=path, first_frame=start, last_frame=end)
        except ResolveError as exc:
            raise ShotCutsUnavailable(f"{type(exc).__name__}: {exc}") from exc
        job_id = started["job_id"]
        limit = timeout_s if timeout_s is not None else max(120.0, (end - start + 1) / 25.0)
        deadline = time.monotonic() + limit
        while True:
            status = jobs.job_status(job_id)
            if status is None:
                raise ShotCutsUnavailable("the shot-cut job disappeared")
            if status["state"] == "failed":
                raise ShotCutsUnavailable(status.get("error") or "the shot-cut job failed")
            if status["state"] == "done":
                break
            if time.monotonic() > deadline:
                raise ShotCutsUnavailable(f"the shot-cut job took longer than {limit:.0f} s")
            time.sleep(poll_s)
        out += [int(c["frame"]) for c in (status["result"] or {}).get("cuts", [])]
        if end >= last:
            break
        start = end  # one frame shared with the next chunk: a cut at end + 1 needs frame end
    return sorted(set(out))


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _check_args(
    *,
    aspect,
    framing,
    rule,
    subject,
    subject_track,
    zoom,
    min_hold_s,
    analysis_fps,
    model,
    device,
    backend,
    max_cost_usd,
) -> None:
    """Every refusal that needs no Resolve call (raised before one is made)."""
    if aspect not in reframe.ASPECTS:
        raise InvalidAddress(f"aspect must be one of {list(reframe.ASPECTS)}, got {aspect!r}")
    if framing not in reframe.FRAMINGS:
        raise InvalidAddress(f"framing must be one of {list(reframe.FRAMINGS)}, got {framing!r}")
    if rule == "speaker":
        raise InvalidAddress(
            "rule 'speaker' needs speaker diarization and is not built yet (planned)"
        )
    if rule not in reframe.RULES:
        raise InvalidAddress(
            f"rule must be one of {list(reframe.RULES)} ('speaker' is reserved), got {rule!r}"
        )
    if isinstance(subject, str) and subject.startswith("text:"):
        raise InvalidAddress(
            "a subject given in words needs SAM 3 tracking, which this build does not wire into "
            "reframe yet. Use subject='person' and pick the person on the numbered sheet with "
            "rule='track' and subject_track"
        )
    if subject not in reframe.SUBJECTS:
        raise InvalidAddress(
            f"subject must be one of {list(reframe.SUBJECTS)} (free text is not accepted), got {subject!r}"
        )
    if subject_track is not None:
        if rule != "track":
            raise InvalidAddress("subject_track is only used with rule='track'")
        if not isinstance(subject_track, dict) or not subject_track:
            raise InvalidAddress("subject_track must be {item_id: track}, e.g. {'<id>': 's0:3'}")
        for item_key, want in subject_track.items():
            try:
                if not reframe.parse_wanted_tracks(want):
                    raise ValueError(f"{want!r} is empty")
            except ValueError as exc:
                raise InvalidAddress(
                    f"subject_track[{item_key!r}] must be an id, 's<shot>:<id>' (the label on the "
                    f"sheet), a list of those or {{'s<shot>': id}}: {exc}"
                ) from None
    if rule == "track" and not subject_track:
        raise InvalidAddress("rule='track' needs subject_track: {item_id: 's<shot>:<id>' or id}")
    if isinstance(zoom, bool) or not isinstance(zoom, int | float) or not 1.0 <= zoom <= 3.0:
        raise InvalidAddress(f"zoom must be between 1 and 3, got {zoom!r}")
    if framing == "follow" and zoom != 1.0:
        raise InvalidAddress(
            "framing='follow' keeps the full height (zoom 1): keyframes move the picture sideways "
            "only. Use framing='hold' for a tighter crop"
        )
    if isinstance(min_hold_s, bool) or not isinstance(min_hold_s, int | float) or min_hold_s < 0:
        raise InvalidAddress(f"min_hold_s must be 0 or more, got {min_hold_s!r}")
    if (
        isinstance(analysis_fps, bool)
        or not isinstance(analysis_fps, int | float)
        or not 2 <= analysis_fps <= 30
    ):
        raise InvalidAddress(f"analysis_fps must be between 2 and 30, got {analysis_fps!r}")
    if model == "sam3":
        raise InvalidAddress(
            "model='sam3' is for a subject given in words, which needs SAM 3 tracking: not wired "
            "into reframe yet"
        )
    if model not in MODELS:
        raise InvalidAddress(f"model must be one of {list(MODELS)}, got {model!r}")
    reframe.pick_device(device)  # a bad name is refused here, not in the job
    model_backend.require_backend(backend)
    if max_cost_usd not in (0, 0.0, None):
        raise InvalidAddress("max_cost_usd must be 0: reframe runs on this machine only")


def _choose_model(model: str) -> tuple[str, list[str]]:
    """``(register id, notes)``: ``auto`` follows ``model_advice`` (nano on light, small above)."""
    if model != "auto":
        return model, []
    try:
        use = model_advice.recommend(machine.detect_profile(), "reframe")["use"]
    except Exception:  # noqa: BLE001 - advice must never stop a tool
        use = None
    if use in reframe.DETECTORS:
        return use, []
    return reframe.DEFAULT_MODEL, ["the machine could not be judged; used the default RF-DETR nano"]


# ---------------------------------------------------------------------------
# Reading the timeline (analysis start: Resolve is read once, here)
# ---------------------------------------------------------------------------


def _video_items(tl, track_index: int, item_id: str) -> list[tuple[int, object]]:
    """``[(track, item)]`` of the video clips to reframe (transitions and generators are left out)."""
    found = []
    count = int(tl.GetTrackCount("video") or 0)
    tracks = [track_index] if track_index else range(1, count + 1)
    for t in tracks:
        if t < 1 or t > count:
            raise AddressNotFound(
                f"video track {t} does not exist (1..{count})", unresolved=[("video", t)]
            )
        items = tl.GetItemListInTrack("video", t) or []
        kinds = addressing.classify_items(items, track_type="video")
        for it, kind in zip(items, kinds, strict=True):
            if kind == "clip" and (not item_id or it.GetUniqueId() == item_id):
                found.append((t, it))
    return found


def _is_square(value) -> bool:
    """True for a pixel aspect ratio Resolve reports as square (or does not report)."""
    return str(value or "square").strip().lower() in ("square", "1", "1.0", "1.00", "1:1")


def _rotation(path: str) -> int:
    """The rotation a file is stored with (ffprobe, degrees; 0 when none or unreadable)."""
    from ..utils import proc

    exe = proc.which_tool("ffprobe")
    if not exe:
        return 0
    res = proc.safe_run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream_tags=rotate:stream_side_data=rotation", "-of", "json", path],
        timeout=30,
    )  # fmt: skip
    try:
        s0 = (json.loads(res.stdout or "{}").get("streams") or [{}])[0]
        value = (s0.get("tags") or {}).get("rotate") or next(
            (d.get("rotation") for d in s0.get("side_data_list") or [] if "rotation" in d), 0
        )
        return int(float(value or 0)) % 360
    except (ValueError, TypeError, IndexError):
        return 0


def _read_timeline(tl, track_index: int, item_id: str) -> tuple[list[dict], list[dict]]:
    """``(items, skipped)``: what the analysis can read, and what was left out and why."""
    items, skipped = [], []
    tl_id = tl.GetUniqueId()
    _, project, mp = _boilerplate()
    for track, it in _video_items(tl, track_index, item_id):
        uid, name = it.GetUniqueId(), it.GetName()
        try:
            src = matting._find_source(project, mp, uid, tl_id)
            path = src["path"]
            if not path or not os.path.isfile(path):
                raise InvalidAddress(f"the media file is not on disk ({path or 'no path'})")
            info = _sam.probe_video(path)
            pool_props = compat.get_clip_property(it.GetMediaPoolItem()) or {}
            if not _is_square(pool_props.get("Pixel Aspect Ratio")):
                raise InvalidAddress(
                    f"the clip has non-square pixels ({pool_props.get('Pixel Aspect Ratio')}): the "
                    "crop would be wrong"
                )
            if _rotation(path):
                raise InvalidAddress(
                    f"the file is stored rotated ({_rotation(path)} degrees): rotate it upright first"
                )
            if (
                info["frames"] is not None
                and src["file_first"] + src["frames"] > info["frames"] + 1
            ):
                raise InvalidAddress("the item runs past the end of its file")
        except (InvalidAddress, AddressNotFound) as exc:
            skipped.append({"item_id": uid, "name": name, "reason": str(exc)})
            continue
        items.append(
            {
                "item_id": uid,
                "name": name,
                "track": track,
                "media_path": path,
                "media_pool_id": it.GetMediaPoolItem().GetUniqueId(),
                "source_first": int(src["file_first"]),
                "frames": int(src["frames"]),
                "record_first": int(it.GetStart()),
                "info": info,
            }
        )
    return items, skipped


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")[:40] or "timeline"


#: Seconds to load the models and warm the device once per job (measured on an M4 Pro with
#: rfdetr-small on mps: 2.9 s of fixed cost over 7 single-item runs).
_LOAD_S = 3.0
#: How much slower a run was when other model jobs shared the GPU: three analyses at once each took
#: 1.9x as long; the review run on a busy machine took 4.2x the idle estimate.
_BUSY_FACTOR = 4.0


def _estimate(items: list[dict], afps: float, detector: str, device: str) -> tuple[int, float]:
    """``(frames, seconds)`` for an IDLE machine: one model load plus a time per analysed frame (the
    register's speed plus about 0.02 s of decoding, tracking and sheet drawing). Seven clips of 80 to
    346 frames (642 analysed frames, one of them 4K) measured 28.5 s against 28.9 s estimated."""
    frames = sum(max(1, int(i["frames"] / i["info"]["fps"] * afps)) for i in items)
    row = model_register.get_model(detector)
    per = (row.speed.get(device) or row.speed.get("cpu")).value if row and row.speed else 0.05
    return frames, round(_LOAD_S + frames * (per + 0.02), 1)


def _start_analysis(
    *,
    timeline,
    timeline_item_id,
    track_index,
    aspect,
    framing,
    rule,
    subject,
    subject_track,
    zoom,
    min_hold_s,
    analysis_fps,
    model,
    device,
) -> dict:
    detector, notes = _choose_model(model)
    status = reframe.reframe_status()
    if not status["available"]:
        raise reframe.ReframeUnavailable(f"missing: {', '.join(status['missing'])}")
    need = reframe.models_ready(detector)
    if need:
        raise reframe.ReframeUnavailable(
            "the weights are not downloaded; run once: "
            + "; ".join(need)
            + ". A tool call never downloads."
        )
    run_device = reframe.pick_device(device)
    _, project, _mp = _boilerplate()
    tl = (
        addressing.resolve_timeline(project, timeline) if timeline else project.GetCurrentTimeline()
    )
    if not tl:
        raise AddressNotFound("no timeline to reframe: open one or pass timeline=")
    items, skipped = _read_timeline(tl, track_index, timeline_item_id)
    if not items:
        raise InvalidAddress(
            "no video item can be reframed"
            + (f" (left out: {[s['reason'] for s in skipped][:3]})" if skipped else "")
        )
    if subject_track:
        known = {i["item_id"] for i in items}
        unknown = sorted(str(k) for k in subject_track if k not in known)
        if unknown:
            notes = [
                *notes,
                f"subject_track names item id(s) that are not being analysed and were ignored: {unknown[:5]}",
            ]
    tw, th = reframe.ASPECTS[aspect]
    fps = addressing.timeline_frame_rate(tl)
    header = {
        "source_timeline": {
            "id": tl.GetUniqueId(),
            "name": tl.GetName(),
            "fps": fps,
            "width": int(float(compat.get_setting(tl, "timelineResolutionWidth") or 0)),
            "height": int(float(compat.get_setting(tl, "timelineResolutionHeight") or 0)),
            "start_frame": int(tl.GetStartFrame()),
        },
        "target": {"width": tw, "height": th, "aspect": aspect},
        "skipped": skipped,
    }
    params = {
        "aspect": aspect,
        "framing": framing,
        "rule": rule,
        "subject": subject,
        "subject_track": subject_track,
        "zoom": float(zoom),
        "min_hold_s": float(min_hold_s),
        "analysis_fps": float(analysis_fps),
    }
    base = paths.confine_output_path(DEFAULT_REFRAME_DIR)
    out_dir = os.path.join(base, f"{_slug(tl.GetName())}-{int(time.time())}")
    spec = {
        "items": items,
        "params": params,
        "detector": detector,
        "device": run_device,
        "out_dir": out_dir,
        "plan_header": header,
        "find_cuts": _safe_find_cuts,
        "cache_dir": os.path.join(base, "tracks-cache"),
        "notes": notes,
    }
    frames, estimate = _estimate(items, float(analysis_fps), detector, run_device)
    job_id = jobs.start_job("auto_reframe", reframe.analyse, spec)
    row = model_register.get_model(detector)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source_timeline": header["source_timeline"]["name"],
        "items": [{"item_id": i["item_id"], "name": i["name"], "track": i["track"]} for i in items],
        "skipped": skipped,
        "frames_to_analyse": frames,
        "estimate_s": estimate,
        "estimate_busy_s": round(estimate * _BUSY_FACTOR, 1),
        "estimate_note": (
            "estimate_s is for an idle machine. estimate_busy_s is what it took when other model jobs "
            "(SAM 3, cutout, stems, another analysis) shared the GPU: poll cutmaster_job_status, "
            "which reports progress in frames"
        ),
        "model": detector,
        "device": run_device,
        "licence": {
            "detector": f"{row.label}: {row.licence}",
            "tracker": "ByteTrack (trackers): Apache-2.0",
            "faces": "YuNet: MIT (trained on WIDER FACE, non-commercial research images)",
        },
        "output_dir": out_dir,
        "notes": notes,
        "note": (
            "The analysis runs in the background on this machine and never touches Resolve; nothing "
            "in the project changes. The job result has the plan path, an overview sheet and, per "
            "item, a -source.jpg (every track numbered s<shot>:<id>, the subject thick, the hold "
            "window blue) and a -crops.jpg (the 9:16 frames). Look at them, then call "
            "cutmaster_auto_reframe(apply_plan=<plan>)."
        ),
    }


def _safe_find_cuts(path: str, first: int, last: int) -> list[int]:
    """``find_cuts_in_file`` for the analysis job; a missing extra becomes a note, not a failure."""
    return find_cuts_in_file(path, first, last)


# ---------------------------------------------------------------------------
# Plan and apply
# ---------------------------------------------------------------------------


def _load_plan(path: str) -> dict:
    try:
        full = paths.confine_output_path(path)
    except paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    if os.path.isdir(full):
        full = os.path.join(full, "plan.json")
    if not os.path.isfile(full):
        raise InvalidAddress(f"{full} is not a plan file (run the analysis first)")
    try:
        with open(full, encoding="utf-8") as fh:
            plan = json.load(fh)
    except (OSError, ValueError) as exc:
        raise InvalidAddress(f"{full} is not a readable plan: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("version") != reframe.PLAN_VERSION:
        raise InvalidAddress(
            f"{full} is not a reframe plan of version {reframe.PLAN_VERSION}; run the analysis again"
        )
    plan["_path"] = full
    return plan


def _item_signature(tl) -> list[tuple]:
    """What a timeline item reads as, for proving the source timeline did not change."""
    sig = []
    keys = (*_FRAME_KEYS, "Scaling")
    for t in range(1, int(tl.GetTrackCount("video") or 0) + 1):
        for it in tl.GetItemListInTrack("video", t) or []:
            props = compat.get_properties(it)
            sig.append(
                (
                    t,
                    it.GetUniqueId(),
                    int(it.GetStart()),
                    int(it.GetEnd()),
                    *(props.get(k) for k in keys),
                )
            )
    return sig


def _match_plan(tl, plan: dict) -> dict[str, object]:
    """Plan item id -> the source timeline's item; refuses when the timeline changed since the plan."""
    found = {}
    stale = []
    for pi in plan["items"]:
        try:
            it = addressing.resolve_item(tl, pi["item_id"])
        except AddressNotFound:
            stale.append(f"{pi['name']!r} is gone")
            continue
        if int(it.GetStart()) != pi["record_first"] or int(it.GetDuration()) != pi["frames"]:
            stale.append(f"{pi['name']!r} moved or was trimmed")
        elif int(round(it.GetLeftOffset() or 0)) != pi["source_first"]:
            stale.append(f"{pi['name']!r} shows other source frames")
        else:
            found[pi["item_id"]] = it
    if stale:
        raise InvalidAddress(
            "the timeline changed since the plan was made (" + "; ".join(stale[:4]) + "); "
            "run the analysis again"
        )
    return found


def _item_framing(pi: dict) -> dict | None:
    """The one framing for an item (item route): None for a skipped item."""
    if pi.get("skip") or not pi.get("item_framing"):
        return None
    return pi["item_framing"]


def _values(pi: dict, row: dict, tl_w: int, tl_h: int) -> dict:
    sw, sh = pi["source_size"]
    return reframe.crop_to_transform(
        sw, sh, tl_w, tl_h, row["center_x"], row.get("center_y"), row.get("zoom", 1.0)
    )


def _choose_route(plan: dict, framing: str) -> tuple[str, list[str]]:
    """``(route, notes)``: ``item``, ``hold`` or ``follow``. ``auto`` is item when no item needs a split."""
    notes = []
    want = framing if framing != "auto" else plan["params"].get("framing", "auto")
    route = reframe.effective_route(want, plan["items"])
    if want == "hold" and route == "item":
        notes.append(
            "no item needs a framing change inside it: used the item route, which keeps titles, "
            "effects and transitions"
        )
    return route, notes


def _is_fit(item, tl) -> bool:
    scaling = compat.get_property(item, "Scaling")
    if scaling == SCALING_FIT:
        return True
    return scaling in (0, None) and compat.get_setting(tl, "timelineInputResMismatchBehavior") in (
        "scaleToFit",
        None,
        "",
    )


def _set_target_format(tl, width: int, height: int, fps: float | None = None) -> dict:
    """Custom settings on the new timeline: ``useCustomSettings`` first (read back as "1" before the
    size is written), then the size and, when given, the frame rate; every value read back."""
    first = compat.set_settings(tl, {"useCustomSettings": "1"})
    custom = compat.get_setting(tl, "useCustomSettings")
    if not first or str(custom) != "1":
        raise WriteNotApplied(
            f"Resolve did not turn on custom settings for the new timeline (reads {custom!r})"
        )
    pairs = {"timelineResolutionWidth": str(width), "timelineResolutionHeight": str(height)}
    if fps:
        pairs["timelineFrameRate"] = f"{fps:g}"
    second = compat.set_settings(tl, pairs)
    if not second:
        raise WriteNotApplied(f"Resolve refused the timeline format {pairs}")
    got = {k: compat.get_setting(tl, k) for k in pairs}
    if (
        int(float(got["timelineResolutionWidth"])) != width
        or int(float(got["timelineResolutionHeight"])) != height
    ):
        raise WriteNotApplied(f"the new timeline reads back {got}, not {width}x{height}")
    if fps and abs(float(got["timelineFrameRate"]) - float(fps)) > 0.01:
        raise WriteNotApplied(
            f"the new timeline reads back a rate of {got['timelineFrameRate']}, not {fps:g}"
        )
    return got


def _video_track_items(tl) -> dict[int, list]:
    out = {}
    for t in range(1, int(tl.GetTrackCount("video") or 0) + 1):
        out[t] = list(tl.GetItemListInTrack("video", t) or [])
    return out


def _write_item(item, props: dict, tl, project, label: str) -> dict:
    """One all-or-none write of the framing values, with the readback per key."""
    out = _write_properties(item, props, tl=tl, project=project)
    # ``_write_properties`` compares floats exactly (184.5333 reads back 184.53329999999997): judge here
    # with a tolerance, and keep its own answer as ``exact``.
    ok = all(
        e["readback"] is not None
        and abs(float(e["readback"]) - float(e["requested"]))
        <= max(1e-3, 1e-5 * abs(float(e["requested"])))
        for e in out["properties"].values()
    )
    return {
        "label": label,
        "properties": out["properties"],
        "verified": ok,
        "exact": out["verified"],
    }


#: Inspector values an item may carry that would shift the crop: reset to these on the new timeline.
_RESET = {
    "CropLeft": 0.0,
    "CropRight": 0.0,
    "CropTop": 0.0,
    "CropBottom": 0.0,
    "FlipX": False,
    "FlipY": False,
    "RotationAngle": 0.0,
    "AnchorPointX": 0.0,
    "AnchorPointY": 0.0,
    "Pitch": 0.0,
    "Yaw": 0.0,
}


def _reset_values(item) -> dict:
    """The ``_RESET`` entries whose current value differs (an unreadable value is left alone)."""
    now = compat.get_properties(item)
    out = {}
    for key, zero in _RESET.items():
        value = now.get(key)
        if value is None:
            continue
        if isinstance(zero, bool):
            if bool(value) != zero:
                out[key] = zero
        elif abs(float(value) - zero) > 1e-6:
            out[key] = zero
    return out


def _discard(project, mp, tl) -> bool:
    """Delete a half-built timeline (the starting current timeline is put back); True when gone."""
    try:
        tid = tl.GetUniqueId()
        with context.restoring_timeline(project):
            mp.DeleteTimelines([tl])
        return tid not in {t.GetUniqueId() for t in addressing.list_timelines(project)}
    except Exception:  # noqa: BLE001 - cleanup must not hide the real error
        return False


def _apply_item_route(project, mp, src_tl, plan, name, tl_w, tl_h, matched, made) -> dict:
    """Duplicate the source timeline, switch the copy, write one framing per planned item."""
    with context.restoring_folder(mp), context.restoring_timeline(project, src_tl):
        dup = src_tl.DuplicateTimeline(name)
        if not dup:
            raise WriteNotApplied(f"Resolve did not duplicate the timeline {src_tl.GetName()!r}")
        made["timeline"] = dup
        dup_id = dup.GetUniqueId()
        readback.set_current_timeline_checked(project, dup)
        fmt = _set_target_format(dup, tl_w, tl_h)
        by_track = _video_track_items(dup)
        results, changed_scaling, replaced, planned_ids = [], [], [], set()
        for pi in plan["items"]:
            track = pi["track"]
            twin = next(
                (
                    it
                    for it in by_track.get(track, [])
                    if int(it.GetStart()) == pi["record_first"]
                    and int(it.GetDuration()) == pi["frames"]
                ),
                None,
            )
            if twin is None:
                results.append(
                    {"item_id": pi["item_id"], "framing": None, "error": "not in the copy"}
                )
                continue
            planned_ids.add(twin.GetUniqueId())
            framing = _item_framing(pi)
            if framing is None:
                results.append(
                    {
                        "item_id": pi["item_id"],
                        "framing": None,
                        "note": "left as it was (nothing to reframe)",
                    }
                )
                continue
            props = _values(pi, framing, tl_w, tl_h)
            before = {k: compat.get_property(twin, k) for k in _FRAME_KEYS}
            if any(
                abs(float(before[k] or 0) - d) > 1e-6
                for k, d in (("Pan", 0), ("Tilt", 0), ("ZoomX", 1), ("ZoomY", 1))
            ):
                replaced.append(pi["name"])
            reset = _reset_values(twin)
            props.update(reset)
            if not _is_fit(twin, dup):
                props["Scaling"] = SCALING_FIT
                changed_scaling.append(pi["name"])
            written = _write_item(twin, props, dup, project, pi["name"])
            results.append(
                {
                    "item_id": pi["item_id"],
                    "new_item_id": twin.GetUniqueId(),
                    "framing": {k: props[k] for k in _FRAME_KEYS},
                    "reset": sorted(reset),
                    "center_x": framing["center_x"],
                    "readback": written["properties"],
                    "verified": written["verified"],
                    "inside_share": framing.get("inside"),
                    "_track": track,
                    "_start": pi["record_first"],
                    "_head_x": framing.get("head_x"),
                    "_pi": pi,
                    "_row": framing,
                }
            )
        left_over = [
            it.GetName()
            for items in by_track.values()
            for it in items
            if it.GetUniqueId() not in planned_ids
        ]
    return {
        "timeline": dup,
        "timeline_id": dup_id,
        "format": fmt,
        "items": results,
        "scaling_set_to_fit": changed_scaling,
        "transform_replaced": replaced,
        "left_over": left_over,
    }


def _linked_audio(src_tl, item) -> bool:
    """True when the source timeline has an audio item of the same clip over the same frames."""
    pool = item.GetMediaPoolItem()
    pid = pool.GetUniqueId() if pool else None
    for t in range(1, int(src_tl.GetTrackCount("audio") or 0) + 1):
        for a in src_tl.GetItemListInTrack("audio", t) or []:
            p = a.GetMediaPoolItem()
            if (
                p
                and p.GetUniqueId() == pid
                and int(a.GetStart()) == int(item.GetStart())
                and int(a.GetDuration()) == int(item.GetDuration())
            ):
                return True
    return False


def _recheck_media(plan: dict, matched: dict, tl_fps: float) -> None:
    """Read each clip's file and rate from the media pool item NOW (not from the plan) and refuse when
    a file is missing, is not the one the plan analysed, or runs at another rate than the timeline."""
    bad = []
    for pi in plan["items"]:
        pool = matched[pi["item_id"]].GetMediaPoolItem()
        props = (compat.get_clip_property(pool) or {}) if pool else {}
        path = props.get("File Path") or ""
        try:
            fps = float(props.get("FPS") or 0)
        except (TypeError, ValueError):
            fps = 0.0
        if not path or not os.path.isfile(path):
            bad.append(f"{pi['name']!r}: the file is not on disk ({path or 'no path'})")
        elif os.path.realpath(path) != os.path.realpath(pi["media_path"]):
            bad.append(
                f"{pi['name']!r}: now points at {path}, the plan analysed {pi['media_path']}"
            )
        elif abs(fps - tl_fps) > 0.01 or abs(fps - float(pi["fps"])) > 0.01:
            bad.append(f"{pi['name']!r}: runs at {fps:g} fps, the timeline at {tl_fps:g}")
        elif not _is_square(props.get("Pixel Aspect Ratio")):
            bad.append(f"{pi['name']!r}: has non-square pixels")
    if bad:
        raise InvalidAddress(
            "the media changed since the plan (" + "; ".join(bad[:4]) + "); run the analysis again"
        )


def _apply_hold_route(project, mp, src_tl, plan, name, tl_w, tl_h, matched, made) -> dict:
    """A new empty timeline; one appended item per hold, each with its own values."""
    from ..cutmaster.resolve_ops.subclips import append_subclips_with_ranges

    fps = plan["source_timeline"]["fps"]
    src_start = int(src_tl.GetStartFrame())
    with context.restoring_folder(mp), context.restoring_timeline(project):
        new = mp.CreateEmptyTimeline(name)
        if not new:
            raise WriteNotApplied(f"Resolve did not create the timeline {name!r}")
        made["timeline"] = new
        new_id = new.GetUniqueId()
        readback.set_current_timeline_checked(project, new)
        fmt = _set_target_format(new, tl_w, tl_h, fps)
        new_start = int(new.GetStartFrame())
        tracks = max([pi["track"] for pi in plan["items"]] or [1])
        while int(new.GetTrackCount("video") or 0) < tracks:
            if not new.AddTrack("video"):
                raise WriteNotApplied("Resolve did not add a video track to the new timeline")
        segments, planned = [], []
        for pi in plan["items"]:
            item = matched[pi["item_id"]]
            media_type = "both" if _linked_audio(src_tl, item) else "video"
            rows = pi.get("holds") or []
            if pi.get("skip") or not rows:
                rows = [
                    {
                        "source_first": pi["source_first"],
                        "source_last": pi["source_last"],
                        "plain": True,
                    }
                ]
            for h in rows:
                record = (
                    new_start
                    + (pi["record_first"] - src_start)
                    + (h["source_first"] - pi["source_first"])
                )
                segments.append(
                    {
                        "source_item_id": item.GetMediaPoolItem().GetUniqueId(),
                        "start_frame": int(h["source_first"]),
                        "end_frame": int(h["source_last"]) + 1,
                        "track_index": pi["track"],
                        "media_type": media_type,
                        "record_frame": int(record),
                    }
                )
                planned.append((pi, h, int(record)))
        placed = append_subclips_with_ranges(project, mp, segments, timeline=new)
        if placed["errors"] or placed["short"]:
            raise WriteNotApplied(
                f"the new timeline did not take every range: {placed['errors'] or 'fewer items than asked'}"
            )
        by_track = _video_track_items(new)
        results = []
        for pi, h, record in planned:
            twin = next(
                (it for it in by_track.get(pi["track"], []) if int(it.GetStart()) == record), None
            )
            if twin is None:
                raise WriteNotApplied(f"no item at record frame {record} on the new timeline")
            if h.get("plain"):
                results.append(
                    {"item_id": pi["item_id"], "framing": None, "note": "copied as it was"}
                )
                continue
            props = _values(pi, h, tl_w, tl_h)
            if not _is_fit(twin, new):
                props["Scaling"] = SCALING_FIT
            written = _write_item(twin, props, new, project, pi["name"])
            results.append(
                {
                    "item_id": pi["item_id"],
                    "new_item_id": twin.GetUniqueId(),
                    "source_first": h["source_first"],
                    "source_last": h["source_last"],
                    "framing": {k: props[k] for k in _FRAME_KEYS},
                    "center_x": h["center_x"],
                    "readback": written["properties"],
                    "verified": written["verified"],
                    "_track": pi["track"],
                    "_start": record,
                    "_head_x": h.get("head_x"),
                    "_pi": pi,
                    "_row": h,
                }
            )
    return {"timeline": new, "timeline_id": new_id, "format": fmt, "items": results}


# --- follow: FCPXML with keyframed position -------------------------------------------------------

#: The only frame rates the follow route will write into a file: the project's rate and the file's
#: ``frameDuration`` must be one of these exactly (an unlisted rate, such as 47.952, was written to
#: the file as 48 by the first version). Non-drop-frame only.
FOLLOW_RATES: dict[float, tuple[int, int]] = {
    24000 / 1001: (1001, 24000),
    24.0: (1, 24),
    25.0: (1, 25),
    30000 / 1001: (1001, 30000),
    30.0: (1, 30),
    50.0: (1, 50),
    60000 / 1001: (1001, 60000),
    60.0: (1, 60),
}
#: The project settings the import must leave as they were.
_PROJECT_KEYS = (
    "timelineFrameRate",
    "timelineResolutionWidth",
    "timelineResolutionHeight",
    "timelinePlaybackFrameRate",
    "timelineDropFrameTimecode",
    "timelinePixelAspectRatio",
    "timelineInputResMismatchBehavior",
    "timelineOutputResMismatchBehavior",
)
#: The bin the imported clips and the timeline go to, so they are not scattered over the current bin.
FOLLOW_BIN = "CutMaster reframe imports"


def _frame_duration(fps: float) -> Fraction:
    for rate, (num, den) in FOLLOW_RATES.items():
        if abs(fps - rate) < 0.002:
            return Fraction(num, den)
    raise InvalidAddress(
        f"framing='follow' writes an FCPXML and is only proved at {', '.join(f'{r:g}' for r in FOLLOW_RATES)} "
        f"fps (non-drop-frame); {fps:g} fps is not one of them: use framing='hold'"
    )


def _t(frames: int | float, fd: Fraction) -> str:
    value = Fraction(frames) * fd
    return f"{value.numerator}/{value.denominator}s"


def _file_url(path: str) -> str:
    return "file://" + quote(os.path.abspath(path))


def _xml_attr(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )


def tile_follow_rows(pi: dict) -> list[dict]:
    """The item's follow rows so that they cover ``source_first..source_last`` exactly once: a hole
    (a shot with no analysed frame) gets a row at the previous centre, rows are clipped to the item."""
    lo, hi = pi["source_first"], pi["source_last"]
    sw = pi["source_size"][0]
    rows = sorted(pi.get("follow") or [], key=lambda r: r["source_first"])
    out, cursor, centre = [], lo, sw / 2
    for r in rows:
        first, last = max(r["source_first"], cursor), min(r["source_last"], hi)
        if last < first:
            continue
        if first > cursor:
            out.append(
                {
                    "source_first": cursor,
                    "source_last": first - 1,
                    "keys": [[cursor, centre]],
                    "zoom": 1.0,
                }
            )
        keys = [k for k in r["keys"] if first <= k[0] <= last] or [
            [first, r["keys"][0][1] if r["keys"] else centre]
        ]
        out.append({**r, "source_first": first, "source_last": last, "keys": keys})
        centre = keys[-1][1]
        cursor = last + 1
    if cursor <= hi:
        out.append(
            {"source_first": cursor, "source_last": hi, "keys": [[cursor, centre]], "zoom": 1.0}
        )
    return out


def build_follow_fcpxml(
    plan: dict,
    name: str,
    tl_w: int,
    tl_h: int,
    pools: dict,
    seq_size: tuple[int, int] | None = None,
) -> str:
    """The FCPXML of the vertical timeline: one asset-clip per shot, position keyframed.

    ``pools`` maps a plan item id to ``{"audio": bool, "tc_frames": int, "file_frames": int}``.
    ``seq_size`` is the width and height written as the sequence format: the PROJECT's own, so an
    import that ignores ``setProjectSettings`` has nothing to change (the timeline is made vertical
    after the import). Keyframe times are in the asset's own time (the clip's ``start`` included),
    which is how Resolve reads them (measured). Position is a percentage of the SEQUENCE format's height, and Resolve rescales the pixels it
    makes of it by the final width over the sequence width when the timeline is made vertical, so a
    shift of ``p`` target pixels is written as ``p / (seq_h * tl_w / seq_w) * 100`` percent (measured
    live: a sequence of 1920x1080 turned 1080x1920 gave +-300 px for exactly that value, +-95 px for
    a percent of 1920 and +-169 px for a percent of 1080; a sequence equal to the target gives
    ``p / tl_h * 100``). ``scale``
    is the Inspector zoom. An item that was not reframed is a plain clip.
    """
    fps = plan["source_timeline"]["fps"]
    fd = _frame_duration(fps)
    start = plan["source_timeline"]["start_frame"]
    seq_w, seq_h = seq_size or (tl_w, tl_h)
    assets, clips = {}, []
    cursor = start
    items = sorted(plan["items"], key=lambda i: i["record_first"])
    track = min((i["track"] for i in items), default=1)
    for pi in items:
        if pi["track"] != track:
            continue
        if pi["record_first"] > cursor:
            clips.append(
                f'            <gap name="Gap" offset="{_t(cursor, fd)}" '
                f'duration="{_t(pi["record_first"] - cursor, fd)}"/>'
            )
        sw, sh = pi["source_size"]
        key = pi["media_path"]
        if key not in assets:
            assets[key] = f"a{len(assets) + 1}"
        aid = assets[key]
        extra = pools.get(pi["item_id"], {})
        tc = int(extra.get("tc_frames", 0))
        rows = (
            [{"source_first": pi["source_first"], "source_last": pi["source_last"], "keys": []}]
            if pi.get("skip")
            else tile_follow_rows(pi)
        )
        for row in rows:
            n = row["source_last"] - row["source_first"] + 1
            offset = pi["record_first"] + (row["source_first"] - pi["source_first"])
            head = (
                f'            <asset-clip ref="{aid}" name="{_xml_attr(pi["name"])}" offset="{_t(offset, fd)}" '
                f'start="{_t(tc + row["source_first"], fd)}" duration="{_t(n, fd)}" format="rs{aid}" tcFormat="NDF"'
            )
            if pi.get("skip"):
                clips.append(head + "/>")
                continue
            scale = (tl_h / sh) / reframe._fit(sw, sh, tl_w, tl_h)  # zoom 1: the height is filled
            unit_h = seq_h * tl_w / seq_w  # what a percent of position is worth in the final frame
            kf = []
            for f, cx in row["keys"]:
                shift_px = -(cx - sw / 2) * (tl_h / sh)
                kf.append(
                    f'                <keyframe time="{_t(tc + f, fd)}" value="{shift_px / unit_h * 100:.5f} 0"/>'
                )
            clips.append(
                head + ">\n"
                f'              <adjust-transform anchor="0 0" scale="{scale:.5f} {scale:.5f}">\n'
                f'                <param name="position">\n                  <keyframeAnimation>\n'
                + "\n".join(kf)
                + "\n                  </keyframeAnimation>\n                </param>\n"
                "              </adjust-transform>\n            </asset-clip>"
            )
        cursor = pi["record_first"] + pi["frames"]
    total = cursor - start
    res = [
        f'    <format id="r0" name="FFVideoFormatRateUndefined" frameDuration="{fd.numerator}/{fd.denominator}s" '
        f'width="{seq_w}" height="{seq_h}"/>'
    ]
    seen_fmt = set()
    for pi in items:
        if pi["track"] != track:
            continue
        aid = assets[pi["media_path"]]
        if aid in seen_fmt:
            continue
        seen_fmt.add(aid)
        sw, sh = pi["source_size"]
        extra = pools.get(pi["item_id"], {})
        tc = int(extra.get("tc_frames", 0))
        dur = int(extra.get("file_frames", pi["source_last"] + 1))
        audio = ' hasAudio="1"' if extra.get("audio") else ""
        res.append(
            f'    <format id="rs{aid}" name="src" frameDuration="{fd.numerator}/{fd.denominator}s" '
            f'width="{sw}" height="{sh}"/>'
        )
        res.append(
            f'    <asset id="{aid}" name="{_xml_attr(os.path.basename(pi["media_path"]))}" start="{_t(tc, fd)}" '
            f'duration="{_t(dur, fd)}" hasVideo="1"{audio} format="rs{aid}">\n'
            f'      <media-rep kind="original-media" src="{_xml_attr(_file_url(pi["media_path"]))}"/>\n    </asset>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n<fcpxml version="1.10">\n  <resources>\n'
        + "\n".join(res)
        + f'\n  </resources>\n  <library>\n    <event name="{_xml_attr(name)}">\n'
        f'      <project name="{_xml_attr(name)}">\n'
        f'        <sequence format="r0" duration="{_t(total, fd)}" tcStart="{_t(start, fd)}" tcFormat="NDF">\n'
        "          <spine>\n" + "\n".join(clips) + "\n          </spine>\n        </sequence>\n"
        "      </project>\n    </event>\n  </library>\n</fcpxml>\n"
    )


def follow_preconditions(resolve, project, src_tl, plan: dict, matched: dict) -> dict:
    """Every refusal of the follow route, all BEFORE anything is written or imported.

    The import is the one Resolve call here that cannot be given a timeout (the scripting call blocks
    the process; the one hang seen, on a 24 fps file in a 23.976 project, needed Resolve relaunched),
    so the route only runs in the one combination that was proved live: Resolve 21.2.1 or later (the
    ``setProjectSettings`` option exists), a rate from ``FOLLOW_RATES`` equal in the project, the
    timeline and every clip, non-drop-frame, square pixels, scale-to-fit, one video track, zoom 1,
    files on disk where the media pool says. Returns the project's settings snapshot and size.
    """
    build = resolve.GetVersionString()
    if not build or compare_builds(build, "21.2.1") < 0:
        raise ResolveVersionTooOld(
            f"framing='follow' needs Resolve 21.2.1 or later (the import's setProjectSettings option "
            f"does not exist on {build or 'an unreadable build'}, and without it Resolve resizes the project)",
            build=build,
            floor="21.2.1",
        )
    fps = float(plan["source_timeline"]["fps"])
    _frame_duration(fps)  # an unlisted rate raises here
    before = compat.get_settings(project)
    proj_fps = float(before.get("timelineFrameRate") or 0)
    if abs(proj_fps - fps) > 0.002:
        raise InvalidAddress(
            f"framing='follow': the timeline runs at {fps:g} fps and the project at {proj_fps:g}; "
            "an import across rates is not proved. Use framing='hold'"
        )
    if str(before.get("timelineDropFrameTimecode") or "0") in ("1", "True", "true") or bool(
        addressing.timeline_drop_frame(src_tl)
    ):
        raise InvalidAddress(
            "framing='follow' is not proved on drop-frame timelines; use framing='hold'"
        )
    for label, value in (
        ("project", before.get("timelinePixelAspectRatio")),
        ("timeline", compat.get_setting(src_tl, "timelinePixelAspectRatio")),
    ):
        if not _is_square(value):
            raise InvalidAddress(f"framing='follow': the {label} has non-square pixels ({value})")
    mismatch = before.get("timelineInputResMismatchBehavior")
    if mismatch not in (None, "", "scaleToFit"):
        raise InvalidAddress(
            f"framing='follow' needs the project's input scaling at scale-to-fit (it is {mismatch!r}): "
            "the imported items would not be fit and the framing would be wrong"
        )
    if float(plan["params"].get("zoom", 1.0)) != 1.0:
        raise InvalidAddress("framing='follow' keeps the full height (zoom 1)")
    tracks = sorted({pi["track"] for pi in plan["items"]})
    if len(tracks) > 1:
        raise InvalidAddress(
            f"framing='follow' carries one video track and the plan reframes items on tracks {tracks}: "
            "re-run the analysis with track_index, or use framing='hold'"
        )
    _recheck_media(plan, matched, fps)
    return {
        "before": {k: before.get(k) for k in _PROJECT_KEYS},
        "size": (
            int(float(before.get("timelineResolutionWidth") or 1920)),
            int(float(before.get("timelineResolutionHeight") or 1080)),
        ),
    }


def _restore_project(project, before: dict) -> dict:
    """Put back any project setting the import changed. Returns ``{changed, restored, failed}``;
    a setting that cannot be restored is reported, not hidden."""
    now = compat.get_settings(project)
    changed = {
        k: (before[k], now.get(k))
        for k in _PROJECT_KEYS
        if before.get(k) is not None and str(now.get(k)) != str(before[k])
    }
    restored, failed = [], []
    for key, (old, _new) in changed.items():
        ok = compat.set_settings(project, {key: old})
        if ok and str(compat.get_setting(project, key)) == str(old):
            restored.append(key)
        else:
            failed.append(key)
    return {"changed": changed, "restored": restored, "failed": failed}


def _follow_bin(mp):
    """The bin the import goes to: made once, found by name afterwards."""
    root = mp.GetRootFolder()
    for f in root.GetSubFolderList() or []:
        if f.GetName() == FOLLOW_BIN:
            return f
    folder = mp.AddSubFolder(root, FOLLOW_BIN)
    if not folder:
        raise WriteNotApplied(f"Resolve did not create the bin {FOLLOW_BIN!r}")
    return folder


def _apply_follow_route(
    resolve, project, mp, src_tl, plan, name, tl_w, tl_h, matched, out_dir, made
) -> dict:
    """Write the FCPXML, import it without touching the project's settings, set the vertical format."""
    pre = follow_preconditions(resolve, project, src_tl, plan, matched)  # refuses before any write
    fps = plan["source_timeline"]["fps"]
    pools = {}
    for pi in plan["items"]:
        pool = matched[pi["item_id"]].GetMediaPoolItem()
        props = compat.get_clip_property(pool) or {}
        tc, _drop = matting._tc_frames(props, float(props.get("FPS") or fps))
        pools[pi["item_id"]] = {
            "audio": bool(_linked_audio(src_tl, matched[pi["item_id"]])),
            "tc_frames": tc,
            "file_frames": int(props.get("Frames") or 0) or pi["source_last"] + 1,
        }
    xml = build_follow_fcpxml(plan, name, tl_w, tl_h, pools, seq_size=pre["size"])
    expected = sum(1 if pi.get("skip") else len(tile_follow_rows(pi)) for pi in plan["items"])
    os.makedirs(out_dir, exist_ok=True)
    xml_path = paths.confine_output_path(os.path.join(out_dir, "follow.fcpxml"))
    paths.write_atomically(xml_path, xml)
    with context.restoring_folder(mp), context.restoring_timeline(project):
        folder = _follow_bin(mp)
        if not mp.SetCurrentFolder(folder):
            raise WriteNotApplied(f"Resolve would not make {FOLLOW_BIN!r} the current bin")
        out = interchange._import_timeline(
            resolve,
            project,
            mp,
            xml_path,
            {"timelineName": name, "importSourceClips": True, "setProjectSettings": False},
            make_current=True,
            set_project_settings=False,
        )
        new = addressing.resolve_timeline(project, out["unique_id"])
        made["timeline"] = new
        project_diff = _restore_project(project, pre["before"])
        if project_diff["failed"]:
            raise WriteNotApplied(
                f"the import changed the project's settings {project_diff['failed']} and they could not "
                f"be put back (were {pre['before']})"
            )
        readback.set_current_timeline_checked(project, new)
        fmt = _set_target_format(new, tl_w, tl_h)
        items = [
            it
            for it in _video_track_items(new).get(min(pi["track"] for pi in plan["items"]), [])
            if addressing.classify_item(it, track_type="video") == "clip"
        ]
        if len(items) != expected:
            raise WriteNotApplied(
                f"the import made {len(items)} video item(s); the plan has {expected}"
            )
        not_fit = [it.GetName() for it in items if not _is_fit(it, new)]
        if not_fit:
            raise WriteNotApplied(f"imported items are not set to scale-to-fit: {not_fit[:4]}")
    return {
        "timeline": new,
        "timeline_id": out["unique_id"],
        "format": fmt,
        "items": [],
        "fcpxml": xml_path,
        "imported_items": len(items),
        "bin": FOLLOW_BIN,
        "project_settings": project_diff,
        "import_warnings": out.get("warnings", []),
    }


# --- verification ------------------------------------------------------------------------------


def _sample(pi: dict, lo: int, hi: int) -> tuple[int, float | None]:
    """The source frame in ``lo..hi`` nearest its middle where the plan had the subject, with where
    the head was; ``(middle, None)`` when the subject was not seen anywhere in the range."""
    mid = (lo + hi) // 2
    seen = [(f, x) for f, x in pi.get("heads", []) if lo <= f <= hi and x is not None]
    if not seen:
        return mid, None
    f, x = min(seen, key=lambda fx: abs(fx[0] - mid))
    return int(f), float(x)


def _key_centre(keys: list, frame: int) -> float:
    """The follow path's centre at ``frame`` (straight lines between keys)."""
    if not keys:
        return 0.0
    if frame <= keys[0][0]:
        return float(keys[0][1])
    for (f0, x0), (f1, x1) in zip(keys, keys[1:], strict=False):
        if f0 <= frame <= f1:
            return float(x0 + (x1 - x0) * ((frame - f0) / (f1 - f0) if f1 != f0 else 0))
    return float(keys[-1][1])


def _verify_targets(route: str, result: dict, plan: dict, tl_w: int, tl_h: int) -> list[dict]:
    """Where to look: one record frame per hold (item route: per item; follow: per shot), at a frame
    where the plan saw the subject, with where the head should be in the output."""
    targets = []
    if route == "follow":
        for pi in plan["items"]:
            sw, sh = pi["source_size"]
            for row in pi.get("follow") or []:
                f, head = _sample(pi, row["source_first"], row["source_last"])
                expected = (
                    None
                    if head is None
                    else tl_w / 2 + (head - _key_centre(row["keys"], f)) * (tl_h / sh)
                )
                targets.append(
                    {
                        "item_id": pi["item_id"],
                        "record_frame": pi["record_first"] + (f - pi["source_first"]),
                        "expected_x": expected,
                        "subject_seen": head is not None,
                    }
                )
        return targets
    for r in result["items"]:
        if r.get("framing") is None:
            continue
        pi, row = r["_pi"], r["_row"]
        sw, sh = pi["source_size"]
        scale = max(tl_h * row.get("zoom", 1.0) / sh, tl_w / sw)
        if route == "item":
            lo, hi = pi["source_first"], pi["source_last"]
        else:
            lo, hi = row["source_first"], row["source_last"]
        f, head = _sample(pi, lo, hi)
        base = pi["record_first"] if route == "item" else r["_start"]
        origin = pi["source_first"] if route == "item" else row["source_first"]
        targets.append(
            {
                "item_id": r["item_id"],
                "record_frame": base + (f - origin),
                "expected_x": None if head is None else tl_w / 2 + (head - row["center_x"]) * scale,
                "subject_seen": head is not None,
                "fit_band": sh * reframe._fit(sw, sh, tl_w, tl_h) / tl_h,
            }
        )
    return targets


def _dark_rows(img, fit_band: float | None = None) -> bool:
    """True when the frame is a letterbox: black bands of about equal height above and below a
    picture, as an item that was not scaled looks in a vertical frame. When ``fit_band`` (the share of
    the height a fitted picture would fill) is given the picture's height must match it within 6 per
    cent of the frame, so a shot that is simply dark at the top and bottom is not taken for one."""
    lum = img.mean(axis=(1, 2))
    h = len(lum)
    dark = lum < 4
    top = int(np.argmin(dark)) if not dark.all() else h
    bottom = int(np.argmin(dark[::-1])) if not dark.all() else h
    if top >= h or top < 0.15 * h or bottom < 0.15 * h or abs(top - bottom) > 0.05 * h:
        return False
    band = h - top - bottom
    if lum[top : h - bottom].mean() <= 10:
        return False
    return fit_band is None or abs(band / h - fit_band) <= 0.06


def verify_frames(spec: dict) -> dict:
    """The verification job body: detect people and faces in each exported frame, and judge it.

    ``verified`` (a FACE is near where the plan put it and in the middle 60% of the width),
    ``body_only`` (no face was found, so only the person's box was checked; it is never ``verified``
    and carries a ``reason`` and ``would_be``), ``subject_off_centre``, ``no_subject_in_export``, ``override`` (the frame is letterboxed: the
    written values were read back but not rendered, as on an item with Inspector keyframes) or
    ``no_subject_planned``. Never touches Resolve.
    """
    from PIL import Image

    models = (spec.get("load") or reframe.load_models)(spec["detector"], spec["device"], "person")
    rows = []
    for t in spec["targets"]:
        entry = {k: t[k] for k in ("item_id", "record_frame", "path")}
        if not t.get("path"):
            rows.append({**entry, "status": "no_frame", "error": t.get("error")})
            continue
        rgb = np.asarray(Image.open(t["path"]).convert("RGB"))
        h, w = rgb.shape[:2]
        if _dark_rows(rgb, t.get("fit_band")):
            rows.append({**entry, "status": "override"})
            continue
        if not t["subject_seen"]:
            rows.append({**entry, "status": "no_subject_planned"})
            continue
        found = []
        dets = models.detector.detect(rgb, reframe.COCO["person"], reframe.DETECT_THRESHOLD)
        faces = models.faces.faces(rgb)
        for d in dets:
            face = next(
                (
                    f
                    for f in faces
                    if d[0] <= f[0] + f[2] / 2 <= d[2]
                    and d[1] <= f[1] + f[3] / 2 <= d[1] + 0.4 * (d[3] - d[1])
                ),
                None,
            )
            a, b = reframe.head_span(d, face)
            found.append(((a + b) / 2, face is not None))
        if not found:
            rows.append({**entry, "status": "no_subject_in_export"})
            continue
        want = t["expected_x"] if t["expected_x"] is not None else w / 2
        near, has_face = min(found, key=lambda hf: abs(hf[0] - want))
        if abs(near - want) > FIND_TOLERANCE * w:
            rows.append(
                {
                    **entry,
                    "status": "no_subject_in_export",
                    "nearest_head_x": round(near, 1),
                    "expected_x": round(want, 1),
                }
            )
            continue
        ok = (0.5 - MIDDLE / 2) * w <= near <= (0.5 + MIDDLE / 2) * w
        if not has_face:
            # The position is the middle of the person's box, not a head: that is not proof the
            # head is framed (black-and-white or soft footage, a back turned, a face too small).
            rows.append(
                {
                    **entry,
                    "status": "body_only",
                    "reason": (
                        "no face was found on this person in the exported frame"
                        + (f" ({len(faces)} elsewhere in it)" if faces else "")
                        + ": the position is the middle of the person's box, so the head is not "
                        "proved to be framed. Look at the frame"
                    ),
                    "would_be": "verified" if ok else "subject_off_centre",
                    "head_x": round(near, 1),
                    "head_share": round(near / w, 3),
                    "expected_x": round(want, 1),
                }
            )
            continue
        rows.append(
            {
                **entry,
                "status": "verified" if ok else "subject_off_centre",
                "head_x": round(near, 1),
                "head_share": round(near / w, 3),
                "expected_x": round(want, 1),
            }
        )
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "frames": rows,
        "counts": counts,
        "ok": all(r["status"] in ("verified", "no_subject_planned") for r in rows),
    }


def _left_out(plan: dict) -> list[dict]:
    """Every clip the analysis did not plan, and why: the ones it could not read (``skipped`` in the
    plan header) and the ones it read but found nothing to reframe in."""
    rows = [
        {"item_id": r.get("item_id"), "name": r.get("name", ""), "reason": r.get("reason", "")}
        for r in plan.get("skipped") or []
    ]
    for pi in plan["items"]:
        if pi.get("skip"):
            why = "; ".join(pi.get("warnings") or []) or "nothing to reframe"
            rows.append({"item_id": pi["item_id"], "name": pi.get("name", ""), "reason": why})
    return rows


def _apply(plan_path: str, framing: str, new_name: str) -> dict:
    plan = _load_plan(plan_path)
    resolve, project, mp = _boilerplate()
    src = plan["source_timeline"]
    try:
        src_tl = addressing.resolve_timeline(project, src["id"])
    except AddressNotFound:
        raise InvalidAddress(
            f"the source timeline {src['name']!r} no longer exists; run the analysis again"
        ) from None
    matched = _match_plan(src_tl, plan)
    tl_w, tl_h = plan["target"]["width"], plan["target"]["height"]
    route, notes = _choose_route(plan, framing)
    suffix = plan["target"]["aspect"].replace(":", "x")
    final, _ = _unused_name(
        project, new_name or f"{src['name']} {suffix}", "version", allow_reuse=False
    )
    before = _item_signature(src_tl)
    out_dir = os.path.dirname(plan["_path"])
    made: dict = {"timeline": None}

    def _run():
        if route == "item":
            _recheck_media(plan, matched, float(plan["source_timeline"]["fps"]))
            res = _apply_item_route(project, mp, src_tl, plan, final, tl_w, tl_h, matched, made)
        elif route == "hold":
            _recheck_media(plan, matched, float(plan["source_timeline"]["fps"]))
            res = _apply_hold_route(project, mp, src_tl, plan, final, tl_w, tl_h, matched, made)
        else:
            res = _apply_follow_route(
                resolve, project, mp, src_tl, plan, final, tl_w, tl_h, matched, out_dir, made
            )
        after = _item_signature(src_tl)
        new_tl = res["timeline"]
        targets = _verify_targets(route, res, plan, tl_w, tl_h)
        frames = media.capture_frames(
            [t["record_frame"] for t in targets],
            timeline=new_tl,
            format="png",
            output_dir=os.path.join(out_dir, "verify"),
        )
        for t, f in zip(targets, frames, strict=True):
            t["path"], t["error"] = f.get("path"), f.get("error")
        detector = plan["models"]["detector"]["id"]
        verify_job = None
        verify_note = None
        if reframe.reframe_status()["available"] and not reframe.models_ready(detector):
            verify_job = jobs.start_job(
                "auto_reframe_verify",
                verify_frames,
                {"targets": targets, "detector": detector, "device": reframe.pick_device("auto")},
            )
        else:
            verify_note = "the verification frames were exported, but the models are not available to read them"
        audio_items = sum(
            len(src_tl.GetItemListInTrack("audio", t) or [])
            for t in range(1, int(src_tl.GetTrackCount("audio") or 0) + 1)
        )
        cuts = (
            [c for pi in plan["items"] for c in pi.get("reframe_cuts", [])]
            if route == "hold"
            else []
        )
        result_items = [
            {k: v for k, v in r.items() if not k.startswith("_")} for r in res.get("items", [])
        ]
        unverified = [r["item_id"] for r in result_items if r.get("verified") is False]
        out = {
            "timeline": {
                "id": res["timeline_id"],
                "name": new_tl.GetName(),
                "width": tl_w,
                "height": tl_h,
                "format_readback": res["format"],
            },
            "route": route,
            "source_unchanged": before == after,
            "items": result_items,
            "reframe_cuts": cuts,
            "verification": {
                "job_id": verify_job,
                "poll": "cutmaster_job_status",
                "frames": [
                    {
                        "item_id": t["item_id"],
                        "record_frame": t["record_frame"],
                        "path": t.get("path"),
                        "error": t.get("error"),
                    }
                    for t in targets
                ],
                "note": verify_note
                or "the job result has a status per frame: verified, body_only (no face found: not proved), subject_off_centre, no_subject_in_export, override",
            },
            "notes": notes,
            "warnings": [],
        }
        if before != after:
            out["warnings"].append(
                "the source timeline's items read differently after the apply: check it"
            )
        if unverified:
            out["warnings"].append(
                f"{len(unverified)} framing write(s) did not read back as written"
            )
        if route == "item":
            out["warnings"] += [w for pi in plan["items"] if (w := reframe.item_route_problem(pi))]
            out["carried"] = {"transitions": True, "titles": True, "effects": True, "audio": True}
            out["scaling_set_to_fit"] = res["scaling_set_to_fit"]
            resets = [r for r in result_items if r.get("reset")]
            if resets:
                keys = sorted({k for r in resets for k in r["reset"]})
                out["warnings"].append(
                    f"{', '.join(keys)} were reset on {len(resets)} item(s) of the new timeline "
                    "(they would shift the crop)"
                )
            if res["left_over"]:
                out["warnings"].append(
                    "not reframed and left as they were (they stay letterboxed or at their old size; "
                    "titles and generators are not re-laid out for the vertical frame): "
                    + ", ".join(res["left_over"][:8])
                )
            if res["transform_replaced"]:
                out["warnings"].append(
                    "existing Pan, Tilt or Zoom on these items was replaced on the new timeline: "
                    + ", ".join(res["transform_replaced"][:8])
                )
        else:
            out["carried"] = {
                "video": True,
                "audio": "the video items' own audio",
                "transitions": False,
                "titles": False,
                "effects": False,
            }
            out["not_carried"] = [
                "titles, generators, transitions and effects",
                f"{audio_items} audio item(s) on the source timeline are not copied unless they are a video item's own audio",
                "video tracks other than the ones that held reframed items",
                "an item's own Inspector edits (crop, flip, rotation, speed), its grade and its markers",
            ]
        if res.get("fcpxml"):
            out["fcpxml"] = res["fcpxml"]
            out["imported_items"] = res["imported_items"]
            out["bin"] = res["bin"]
            out["project_settings"] = res["project_settings"]
            if res["project_settings"]["changed"]:
                out["warnings"].append(
                    "the import changed these project settings and they were put back: "
                    + ", ".join(res["project_settings"]["restored"])
                )
            out["warnings"] += res.get("import_warnings", [])
        out["warnings"] += [
            w for pi in plan["items"] if pi.get("skip") for w in pi.get("warnings", [])
        ]
        left_out = _left_out(plan)
        out["skipped"] = left_out
        if left_out:
            where = {
                "item": "they stay on the new timeline as they were (not reframed)",
                "hold": "they are NOT on the new timeline",
                "follow": "they are NOT on the new timeline",
            }[route]
            out["warnings"].append(
                f"{len(left_out)} clip(s) were skipped by the analysis and {where}: "
                + "; ".join(f"{r['name']!r}: {r['reason']}" for r in left_out[:8])
            )
        return out

    try:
        return _run()
    except Exception as exc:  # noqa: BLE001 - what was half built is removed, whatever went wrong
        tl = made.get("timeline")
        if tl is None:
            raise
        gone = _discard(project, mp, tl)
        what = (
            f"the half-built timeline {final!r} was deleted"
            if gone
            else f"the half-built timeline {final!r} could NOT be deleted: delete it by hand"
        )
        extra = f" (the imported clips are in the bin {FOLLOW_BIN!r})" if route == "follow" else ""
        raise WriteNotApplied(f"{exc}; {what}{extra}") from exc


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def auto_reframe(
    *,
    timeline: str = "",
    timeline_item_id: str = "",
    track_index: int = 0,
    aspect: str = "9:16",
    framing: str = "auto",
    rule: str = "largest",
    subject: str = "person",
    subject_track: dict | None = None,
    zoom: float = 1.0,
    min_hold_s: float = 1.5,
    analysis_fps: float = 10.0,
    model: str = "auto",
    device: str = "auto",
    backend: str = "local",
    max_cost_usd: float = 0.0,
    apply_plan: str = "",
    new_timeline_name: str = "",
) -> dict:
    """The plain function behind ``cutmaster_auto_reframe``."""
    _check_args(
        aspect=aspect,
        framing=framing,
        rule=rule,
        subject=subject,
        subject_track=subject_track,
        zoom=zoom,
        min_hold_s=min_hold_s,
        analysis_fps=analysis_fps,
        model=model,
        device=device,
        backend=backend,
        max_cost_usd=max_cost_usd,
    )
    if apply_plan:
        return _apply(apply_plan, framing, new_timeline_name)
    return _start_analysis(
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_index=track_index,
        aspect=aspect,
        framing=framing,
        rule=rule,
        subject=subject,
        subject_track=subject_track,
        zoom=zoom,
        min_hold_s=min_hold_s,
        analysis_fps=analysis_fps,
        model=model,
        device=device,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_auto_reframe(
    timeline: str = "",
    timeline_item_id: str = "",
    track_index: int = 0,
    aspect: str = "9:16",
    framing: str = "auto",
    rule: str = "largest",
    subject: str = "person",
    subject_track: dict | None = None,
    zoom: float = 1.0,
    min_hold_s: float = 1.5,
    analysis_fps: float = 10.0,
    model: str = "auto",
    device: str = "auto",
    backend: str = "local",
    max_cost_usd: float = 0.0,
    apply_plan: str = "",
    new_timeline_name: str = "",
) -> str:
    """Reframe a landscape timeline to 9:16 around a tracked subject, in a NEW timeline (two calls).

    Call 1 (no ``apply_plan``) starts a background job and returns a ``job_id``: it decodes each
    video item, finds shot cuts, tracks people (RF-DETR, ByteTrack) and faces (YuNet), picks the
    subject per shot, keeps the HEAD (not the body) in the crop, and writes a plan plus, per item,
    a ``-source.jpg`` sheet (every track numbered ``s<shot>:<id>``, the subject thick) and a
    ``-crops.jpg`` sheet (the 9:16 frames), and one overview sheet. It never touches Resolve and
    changes nothing. Look at the sheets, then re-run with ``rule="track"`` and ``subject_track`` to
    choose another person, or ``rule="center"``.

    Call 2 (``apply_plan=<plan.json>``) builds a new timeline named ``<source> 9x16`` (1080x1920, or
    1080x1350 for 4:5 and 1080x1080 for 1:1) and reads every written value back. The source timeline
    is never written (its items are compared before and after: ``source_unchanged``). Routes:
    ``item`` (a duplicate with one framing per item; keeps transitions, titles, effects and audio;
    chosen when no item needs a framing change inside it), ``hold`` (a new timeline with one item
    per hold; the jumps are listed in ``reframe_cuts``; carries video and each video item's own
    audio, NOT titles, effects, transitions or other audio) and ``follow`` (the smoothed path as
    Inspector keyframes through an FCPXML import). Items not set to scale-to-fit are set to fit on the
    new timeline (item and hold routes); crop, flip, rotation, anchor, pitch and yaw on an item are
    reset on the copy and listed. An exported
    frame per hold is checked for the subject's head by a second job (``verification.job_id``):
    ``verified`` (a face is where the plan put it), ``body_only`` (no face was found: only the
    person's box was checked, so the head is not proved; has a ``reason``), ``subject_off_centre``,
    ``no_subject_in_export`` or ``override`` (the values read back but the frame did not change, as on
    an item that already has Inspector keyframes).

    The result lists ``skipped``: every clip the analysis could not read or had nothing to reframe in,
    with the reason, and a warning says whether it is on the new timeline (it is not on ``hold`` or
    ``follow``). The item route warns on an item that spans several shots or keeps the head inside the
    one framing on under 80 per cent of the frames, and refuses a missing or relinked file like the
    other routes. ``subject_track`` entries that are not an id, ``'s<shot>:<id>'``, a list of those or
    ``{'s<shot>': id}`` are refused. The start result's ``estimate_s`` is for an idle machine;
    ``estimate_busy_s`` is what a run took while other model jobs shared the GPU.

    ``follow`` runs only where it was proved: Resolve 21.2.1 or later, a project and timeline rate of
    23.976, 24, 25, 29.97, 30, 50, 59.94 or 60 fps (non-drop-frame, square pixels), the project at
    scale-to-fit, the clips' files on disk where the media pool says, one video track, zoom 1. It
    imports into the bin ``CutMaster reframe imports`` with ``setProjectSettings`` off, reads the
    project's settings before and after and puts back any it changed. Every one of these is checked
    BEFORE the import: Resolve's scripting call cannot be given a timeout, and the one hang seen
    (a 24 fps file in a 23.976 project) needed Resolve relaunched.

    When one subject moves fast, ``cutmaster_smart_reframe`` (Resolve's own, keyframed) is the
    better tool: run it on the new vertical timeline. This tool wins on interviews, talking heads,
    panels and a whole edited timeline with a preview before anything is written.

    Needs ``pip install 'cutmaster-ai[reframe]'`` and ffmpeg, and the weights downloaded once:
    ``cutmaster-ai models fetch rfdetr-nano`` (or ``rfdetr-small``) and ``cutmaster-ai models fetch
    yunet``. Nothing downloads inside a call. Local only. Shot cuts use ``cutmaster_find_shot_cuts``
    (the ``shots`` extra); without it cuts inside an item are not looked for.

    Args:
        timeline: Timeline id, name or index; empty = the current timeline.
        timeline_item_id: Reframe one item only.
        track_index: One video track; 0 = every video track.
        aspect: ``9:16``, ``4:5`` or ``1:1``.
        framing: ``auto`` (item route when no item needs a split, else hold), ``hold``, ``item`` or
            ``follow``. In the apply call ``auto`` keeps what the plan was made with.
        rule: ``largest`` (default), ``center``, ``group`` or ``track``; ``speaker`` is reserved.
        subject: ``person`` (default), ``face``, or ``dog``, ``cat``, ``car``, ``horse``, ``sports ball``.
        subject_track: With ``rule="track"``, per item id: ``"s<shot>:<id>"`` (ids restart at every
            cut, so name the shot), a list of those, or ``{"s<shot>": id}``; a plain ``id`` only for an
            item that is one shot. The tracks of a run are kept, so a re-plan with another rule or
            track reads the same ids instead of detecting again.
        zoom: 1 fills the height; up to 3 is tighter (face a third from the top).
        min_hold_s: Shortest hold; shorter ones merge into the one before.
        analysis_fps: 2 to 30 frames a second analysed.
        model: ``auto`` (nano on a light machine, small otherwise), ``rfdetr-nano``, ``rfdetr-small`` or ``rfdetr-medium``.
        device: ``auto``, ``mps``, ``cuda`` or ``cpu``.
        backend: ``local``.
        max_cost_usd: Must be 0.
        apply_plan: A ``plan.json`` from a finished analysis job: build the new timeline from it.
        new_timeline_name: Name of the new timeline; default ``<source> 9x16`` (versioned if taken).
    """
    return json.dumps(
        _ser(
            auto_reframe(
                timeline=timeline,
                timeline_item_id=timeline_item_id,
                track_index=track_index,
                aspect=aspect,
                framing=framing,
                rule=rule,
                subject=subject,
                subject_track=subject_track,
                zoom=zoom,
                min_hold_s=min_hold_s,
                analysis_fps=analysis_fps,
                model=model,
                device=device,
                backend=backend,
                max_cost_usd=max_cost_usd,
                apply_plan=apply_plan,
                new_timeline_name=new_timeline_name,
            )
        ),
        indent=2,
    )
