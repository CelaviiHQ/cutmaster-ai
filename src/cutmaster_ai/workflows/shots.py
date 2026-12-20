"""Shot-cut finding (L7-O-018): ``cutmaster_find_shot_cuts``.

Reads the file behind a timeline item or media pool clip (or a file path) and returns where the
shots change, from OmniShotCut (``utils/omnishotcut.py``, the default) or TransNetV2
(``utils/transnet.py``), with a confidence for each. OmniShotCut also labels a jump cut (``jump``)
and names a transition (``transition``). It changes nothing: not the timeline (unlike Resolve's own ``cutmaster_detect_scene_cuts``, which splits the
clip in place), not the project, and it writes no file.

It is a background job like ``cutmaster_segment_object`` (``utils/jobs.py``): Resolve is read once,
here, before the job starts; the job never touches Resolve, so the bridge and the Resolve gate are
free while the model runs, and a long range cannot outlive the client's tool timeout. The result is
read with ``cutmaster_job_status``.

Frame numbers count from the first visible frame of a timeline item, or from frame 0 of a media pool
clip or file (the offset space the matting tools and ``ExportFrame`` use), not from the start of the
range asked for: asking for frames 100 to 200 returns cuts numbered 100 to 200. A cut's ``frame`` is
the first frame of the incoming shot. For a timeline item each cut also carries ``timeline_frame``
(the record frame an edit there would land on) so it can be put beside the timeline's own edit
points.
"""

from __future__ import annotations

import json
import os
import re

from .. import addressing
from ..config import mcp
from ..cutmaster.resolve_ops.source_mapper import _item_speed_percent
from ..errors import InvalidAddress, safe_resolve_call
from ..resolve import _ser
from ..utils import jobs, model_register, omnishotcut, sam, transnet
from . import matting

#: The model ``model="auto"`` runs when it is installed: ``"omnishotcut"`` or ``"transnetv2"``. The
#: register's ``default`` flag for ``shot_cuts`` says the same (``tests/test_model_register.py``
#: fails when they differ), so flipping the default is this line and that flag.
DEFAULT_MODEL = "omnishotcut"
#: The models by name: the register id and the module that runs it (``omnishotcut`` or ``transnet``;
#: its status function and error are looked up on it when used, so a test can patch them).
_MODELS = {
    "omnishotcut": (omnishotcut.MODEL_ID, omnishotcut),
    "transnetv2": ("transnetv2", transnet),
}
_ALIASES = {omnishotcut.MODEL_ID: "omnishotcut"}

#: A media pool path Resolve gives an image sequence, ``/folder/frame_[0001-0100].exr``.
_SEQUENCE = re.compile(r"\[\d+-\d+\]")


def _check_range(first_frame, last_frame) -> None:
    for label, value in (("first_frame", first_frame), ("last_frame", last_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidAddress(f"{label} must be a whole number, got {value!r}")
    if last_frame < -1:
        raise InvalidAddress(
            f"last_frame must be a frame number or -1 (to the end), got {last_frame}"
        )


def _item_source(source: str, timeline: str) -> dict:
    """The file, rate and frame count behind ``source``, read from Resolve (the only Resolve call)."""
    _, project, mp = matting._boilerplate()
    try:
        src = matting._find_source(project, mp, source, timeline)
    except InvalidAddress as exc:
        if type(exc) is not InvalidAddress:
            raise
        # matting words its refusals for segmenting; this tool finds cuts
        text = str(exc).replace(
            "segment the media pool clip itself", "find shot cuts in the media pool clip itself"
        )
        raise InvalidAddress(text.replace("no file to segment", "no file to read")) from exc
    if src["kind"] == "item":
        percent = _item_speed_percent(src["item"])
        if percent is not None and abs(percent - 100.0) > 0.01:
            raise InvalidAddress(
                f"item {src['name']!r} runs at {percent:g}% speed, so its frames do not map one to "
                "one to the file's; pass the media pool clip id to find shot cuts in the file itself"
            )
    path = src["path"]
    if not path or not os.path.isfile(path):
        if _SEQUENCE.search(path or ""):
            raise InvalidAddress(
                f"{src['name']!r} is an image sequence, which this tool does not read; render it "
                "to a movie file first and pass that as path"
            )
        raise InvalidAddress(
            f"the media file for {src['name']!r} is not on disk ({path or 'no path'}); relink it first"
        )
    return src


def _status(name: str) -> dict:
    module = _MODELS[name][1]
    return module.omnishotcut_status() if name == "omnishotcut" else module.transnet_status()


def _unavailable(name: str):
    module = _MODELS[name][1]
    return module.OmniShotCutUnavailable if name == "omnishotcut" else module.TransNetUnavailable


def _offline() -> bool:
    """True when ``HF_HUB_OFFLINE`` forbids any Hugging Face request."""
    return os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


def _name(model: str) -> str:
    """What the result calls a model: the register id, except TransNetV2's long-standing name."""
    return "TransNetV2" if model == "transnetv2" else _MODELS[model][0]


def _resolve_model(model: str, *, injected: bool) -> tuple[str, list[str], dict]:
    """The model to run, by name, the notes about the choice and its install status. ``auto`` is
    ``DEFAULT_MODEL`` when it can run, else the other one with a note saying why (not installed, or
    its weights are not downloaded and ``HF_HUB_OFFLINE`` forbids fetching them). ``injected`` (a
    test's predictor stands in for the network) skips the install checks."""
    name = (model or "auto").lower()
    name = _ALIASES.get(name, name)
    if name not in (*_MODELS, "auto"):
        raise InvalidAddress(f"model must be auto, omnishotcut or transnetv2, got {model!r}")
    preferred = DEFAULT_MODEL if name == "auto" else name
    if injected:
        return preferred, [], {}
    status = _status(preferred)
    if status["available"] and not (
        preferred == "omnishotcut" and not status.get("weights_cached") and _offline()
    ):
        return preferred, [], status
    if status["available"]:
        why = "its weights are not downloaded and HF_HUB_OFFLINE is set"
        fix = "unset HF_HUB_OFFLINE and run it once to download them (211 MB)"
        refusal = _unavailable(preferred)(f"{preferred}: {why}: {fix}, or pass model='transnetv2'")
    else:
        why = f"{preferred} is not installed (missing: {', '.join(status['missing'])})"
        fix = "pip install -U 'cutmaster-ai[shots]' adds it"
        install = (
            omnishotcut._INSTALL
            if preferred == "omnishotcut"
            else "run: pip install 'cutmaster-ai[shots]'"
        )
        refusal = _unavailable(preferred)(f"missing: {', '.join(status['missing'])}; {install}")
    other = next(m for m in _MODELS if m != preferred)
    if name != "auto" or not _status(other)["available"]:
        raise refusal
    return other, [f"ran {other} because {why}; {fix}"], {}


def _detect(model: str, spec: dict, threshold):
    detector = _MODELS[model][1]
    if model == "transnetv2" and spec["device"].lower() == "cuda" and spec.get("predictor") is None:
        import torch  # on the job's thread: ask for cuda where there is none and say so up front

        if not torch.cuda.is_available():
            raise InvalidAddress(
                "device 'cuda' was asked for but torch sees no CUDA device; use auto or cpu"
            )
    kwargs = {"progress": jobs.report_progress} if model == "omnishotcut" else {}
    if threshold is None and model == "transnetv2":  # TransNetV2's own default
        threshold = transnet.DEFAULT_THRESHOLD
    res = detector.detect_cuts(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        threshold=threshold,
        device=spec["device"],
        info=spec.get("info"),
        predictor=spec.get("predictor"),
        **kwargs,
    )
    return res, threshold


def _cuts_job(spec: dict) -> dict:
    """Runs on the job thread: decode, the model, then the cuts numbered for the caller."""
    model = spec["model"]
    notes = list(spec["notes"])
    try:
        res, threshold = _detect(model, spec, spec["threshold"])
    except omnishotcut.OmniShotCutUnavailable as exc:
        # ``auto`` never fails for want of OmniShotCut (a weights download that cannot happen, a hash
        # that does not match) while TransNetV2 can run; an explicit ``model`` does
        if not (
            spec["auto"] and spec.get("predictor") is None and _status("transnetv2")["available"]
        ):
            raise
        notes.append(f"ran transnetv2 because OmniShotCut could not run ({exc})")
        model = "transnetv2"
        res, threshold = _detect(model, spec, spec["threshold"])
    first, fps = spec["first"], spec["fps"]
    last = first + res["frames"] - 1

    def stamp(frame: int) -> dict:
        out = {"frame": first + frame}
        if spec["item_start"] is not None:
            out["timeline_frame"] = spec["item_start"] + first + frame
        if spec["tc_base"] is not None:
            base, drop = spec["tc_base"]
            out["timecode"] = addressing.frames_to_timecode(base + frame, fps, drop)
        return out

    cuts = []
    for ev in res["cuts"]:
        row = {**stamp(ev["frame"]), "confidence": ev["confidence"], "kind": ev["kind"]}
        if ev["kind"] == "dissolve":
            row["start"], row["end"] = first + ev["start"], first + ev["end"]
            if ev.get("transition"):
                row["transition"] = ev["transition"]
        if ev.get("partial"):
            row["partial"] = True
        cuts.append(row)
    n_jump = sum(1 for c in cuts if c["kind"] == "jump")
    n_transition = sum(1 for c in cuts if c["kind"] == "dissolve")
    notes += res["notes"]
    if model == "omnishotcut" and threshold is not None:
        notes.append(
            "threshold filters OmniShotCut's own event probability, not TransNetV2's, so the same "
            "number keeps different events"
        )
    if any(c.get("partial") for c in cuts):
        notes.append(
            "a transition at the edge of the range is marked partial: a dissolve may run past it, "
            "and a weak cut there may be the range ending inside a dissolve; widen the range"
        )
    row = model_register.get_model(_MODELS[model][0])
    return {
        "source": spec["where"],
        "range": {"first_frame": first, "last_frame": last, "frames": res["frames"], "fps": fps},
        "model": _name(model),
        "licence": row.licence,
        **({"revision": row.revision} if row.revision else {}),
        "threshold": threshold,
        "device": res["device"],
        "seconds": res["seconds"],
        "shots": len(cuts) + 1,
        "cuts": cuts,
        "summary": (
            f"{len(cuts) - n_jump - n_transition} cut(s), {n_jump} jump cut(s), "
            f"{n_transition} transition(s)"
        ),
        "notes": notes,
    }


def find_shot_cuts(
    *,
    source: str = "",
    path: str = "",
    first_frame: int = 0,
    last_frame: int = -1,
    threshold: float | None = None,
    device: str = "auto",
    timeline: str = "",
    model: str = "auto",
    predictor=None,
) -> dict:
    """The plain function behind ``cutmaster_find_shot_cuts``; starts the job, returns its id."""
    if bool(source) == bool(path):
        raise InvalidAddress("pass exactly one of source (an item or clip id) and path (a file)")
    _check_range(first_frame, last_frame)
    if threshold is not None:
        transnet.check_threshold(threshold)
    chosen, choice_notes, status = _resolve_model(model, injected=predictor is not None)

    if source:
        src = _item_source(source, timeline)
        first = first_frame
        last = src["frames"] - 1 if last_frame < 0 else last_frame
        if first < 0 or last >= src["frames"]:
            raise InvalidAddress(
                f"frames {first}..{last} are outside the source's 0..{src['frames'] - 1}"
            )
        if last < first:
            raise InvalidAddress(f"last_frame {last} is before first_frame {first}")
        media, file_first, fps, count = src["path"], src["file_first"], src["fps"], last - first + 1
        info = sam.probe_video(media)  # refuses a rotated or variable-rate file now, not in the job
        where = {"kind": src["kind"], "id": src["id"], "name": src["name"], "path": media}
        item_start = int(src["item"].GetStart()) if src["kind"] == "item" else None
        if item_start is not None:  # record timecode, the one the timeline shows
            drop = bool(addressing.timeline_drop_frame(src["timeline"]))
            tc_base = (item_start + first, drop)
        else:  # a clip: its own timecode
            tc_base = (src["tc_frames"] + file_first + first, src["drop"])
        range_out = {"first_frame": first, "last_frame": last, "frames": count, "fps": fps}
    else:
        media = os.path.abspath(
            os.path.expanduser(path)
        )  # absolute, so a name starting with "-" is a path
        if not os.path.isfile(media):
            raise InvalidAddress(f"{media} is not a file")
        info = sam.probe_video(media)  # once: the job reuses it
        total = info["frames"]
        file_first, fps, first = 0, info["fps"], first_frame
        if first < 0 or (total is not None and first >= total):
            raise InvalidAddress(f"first frame {first} is outside the file's 0..{(total or 1) - 1}")
        if last_frame < 0:  # to the end: the frames that decode decide where that is
            last, count = None, None
            range_out = {"first_frame": first, "last_frame": None, "frames": None, "fps": fps}
            range_out["to_end_of_file"] = True
            if total is not None:  # from the probe: an estimate when the header has no frame count
                range_out.update(last_frame=total - 1, frames=total - first, estimated=True)
        else:
            last = last_frame
            if last < first:
                raise InvalidAddress(f"last_frame {last} is before first_frame {first}")
            if total is not None and last >= total:
                raise InvalidAddress(
                    f"frames {first}..{last} are outside the file's 0..{(total or 1) - 1}"
                )
            count = last - first + 1
            range_out = {"first_frame": first, "last_frame": last, "frames": count, "fps": fps}
        where = {"kind": "file", "path": media}
        item_start = tc_base = None

    if count is not None and count < 2:
        raise InvalidAddress("a range needs at least 2 frames to have a cut in it")
    auto = (model or "auto").lower() == "auto"
    limit = _MODELS[chosen][1].MAX_FRAMES
    expected = count if count is not None else info["frames"] and info["frames"] - first
    if expected and expected > limit:
        other = next(m for m in _MODELS if m != chosen)
        if (
            auto
            and expected <= _MODELS[other][1].MAX_FRAMES
            and (predictor is not None or _status(other)["available"])
        ):  # a long file on auto goes to the model that takes it, and says so
            choice_notes.append(
                f"ran {other} because {expected} frames is over {chosen}'s {limit}-frame limit of "
                f"one call; ask for ranges (first_frame and last_frame) of at most {limit} frames "
                f"to run {chosen}"
            )
            chosen, limit = other, _MODELS[other][1].MAX_FRAMES
        else:
            fits = [m for m in _MODELS if expected <= _MODELS[m][1].MAX_FRAMES]
            raise InvalidAddress(
                f"{expected} frames is over the {limit}-frame limit of one call; ask for a "
                "long file in ranges (first_frame and last_frame)"
                + (
                    f", or pass model='{fits[0]}', which takes up to {_MODELS[fits[0]][1].MAX_FRAMES}"
                    if fits
                    else ""
                )
            )
    omnishotcut.check_device(device)  # names, and cuda on a Mac, refused for both models
    if predictor is None and chosen == "transnetv2":
        transnet.pick_device(device)
    spec = {
        "path": media,
        "file_first": file_first,
        "first": first,
        "count": count,
        "fps": fps,
        "threshold": threshold,
        "model": chosen,
        "auto": auto,
        "notes": choice_notes,
        "device": device,
        "item_start": item_start,
        "tc_base": tc_base,
        "where": where,
        "info": info,
        "predictor": predictor,
    }
    job_id = jobs.start_job("find_shot_cuts", _cuts_job, spec)
    row = model_register.get_model(_MODELS[chosen][0])
    speeds = ", ".join(  # the register's figures, each with where it was measured
        f"{sp.value:g} {sp.unit} on {dev} ({sp.on})" for dev, sp in row.speed.items()
    )
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source": where,
        "range": range_out,
        "model": _name(chosen),
        "licence": row.licence,
        "note": " ".join(
            [
                f"{row.label} runs in the background and never touches Resolve"
                + (f"; about {speeds}." if speeds else "."),
                *(
                    ["The first run downloads its 211 MB of weights from huggingface.co."]
                    if chosen == "omnishotcut" and status and not status.get("weights_cached")
                    else []
                ),
                "The job result has the cuts.",
                *choice_notes,
            ]
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_find_shot_cuts(
    source: str = "",
    path: str = "",
    first_frame: int = 0,
    last_frame: int = -1,
    threshold: float | None = None,
    device: str = "auto",
    timeline: str = "",
    model: str = "auto",
) -> str:
    """Find where the shots change in a clip or file, with a confidence for each (read-only job).

    Runs OmniShotCut (MIT) on the media, or TransNetV2 (MIT) with ``model``. It returns cut frames
    and changes nothing: Resolve's own ``cutmaster_detect_scene_cuts`` splits the clip on the
    timeline and is the route when you want the cuts made; use this one to look, to check, or to
    compare. Use it in a review to find cuts inside one long clip (a flattened export, a render of
    a cut), and in a conform to check that the edit points of a conformed timeline are where a
    reference render cuts (list them with ``cutmaster_list_timeline_items``, compare within one
    frame). OmniShotCut labels a jump cut (``jump``: the picture jumps inside one continuous shot)
    and names each transition; a jump in a nearly static shot can still be missed, and TransNetV2
    never labels jumps. It judges from the picture, so a flash, a strobe or a fast whip can read as
    a cut: look at ``cutmaster_contact_sheet`` for the frames before acting on a low confidence.
    Needs ``pip install 'cutmaster-ai[shots]'`` and ffmpeg. OmniShotCut downloads its 211 MB of
    weights once from huggingface.co (pinned revision); TransNetV2 downloads nothing.

    It is a background job: it returns a ``job_id`` at once and ``cutmaster_job_status`` gives the
    result (hundreds of frames a second on Apple silicon or CUDA, tens on cpu, with progress; one
    call takes at most 10,000 frames with OmniShotCut and 36,000 with TransNetV2, so ask for a
    long file in ranges; ``auto`` runs TransNetV2 for a file in between). The result names the ``model``, ``licence`` and ``revision``, and its
    ``cuts`` are ``{frame, confidence, kind}``. ``frame`` is the first frame of the incoming shot,
    counted from the first visible frame of an item or frame 0 of a clip or file (not from the
    start of the range: asking for frames 100 to 200 gives numbers from 100 to 200). ``kind`` is
    ``cut``, ``jump`` or ``dissolve``; a dissolve (any transition) also has ``start`` and ``end``,
    its ``frame`` is the middle, ``transition`` (OmniShotCut: dissolve, wipe, push, slide, zoom,
    fade, doorway) and ``partial`` true when it runs past the range or the media. ``confidence`` is
    the model's probability (0..1). For a timeline item each cut also has ``timeline_frame`` (the
    record frame); ``timecode`` is the record timecode for an item and the clip's own timecode for
    a clip.

    Args:
        source: Unique id of a timeline item (must not be retimed and must run at the timeline's
            rate) or of a media pool clip. Give this or ``path``. An image sequence is not read.
        path: A media file on disk, for a file that is not in the project (a reference render).
        first_frame: First frame of the range.
        last_frame: Last frame of the range, inclusive; -1 = to the end.
        threshold: Probability an event needs, 0.05 to 0.95. Lower finds more (and some that are
            not). Empty = the model's own choice (TransNetV2 0.5; OmniShotCut keeps every event).
        device: ``auto`` (OmniShotCut: cuda, else mps on Apple silicon, else cpu; TransNetV2: cuda
            or cpu), ``cpu``, ``mps`` or ``cuda`` (refused where there is none).
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
        model: ``auto`` (OmniShotCut; TransNetV2 when that is not installed), ``omnishotcut`` or
            ``transnetv2``.
    """
    return json.dumps(
        _ser(
            find_shot_cuts(
                source=source,
                path=path,
                first_frame=first_frame,
                last_frame=last_frame,
                threshold=threshold,
                device=device,
                timeline=timeline,
                model=model,
            )
        ),
        indent=2,
    )
