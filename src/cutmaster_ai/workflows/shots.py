"""Shot-cut finding (L7-O-018): ``cutmaster_find_shot_cuts``.

Reads the file behind a timeline item or media pool clip (or a file path) and returns where the
shots change, from TransNetV2 (``utils/transnet.py``), with a confidence for each. It changes
nothing: not the timeline (unlike Resolve's own ``cutmaster_detect_scene_cuts``, which splits the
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
from ..utils import jobs, sam, transnet
from . import matting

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


def _cuts_job(spec: dict) -> dict:
    """Runs on the job thread: decode, TransNetV2, then the cuts numbered for the caller."""
    res = transnet.detect_cuts(
        spec["path"],
        spec["file_first"] + spec["first"],
        spec["count"],
        threshold=spec["threshold"],
        device=spec["device"],
        info=spec.get("info"),
        predictor=spec.get("predictor"),
    )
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
        if ev.get("partial"):
            row["partial"] = True
        cuts.append(row)
    n_dissolve = sum(1 for c in cuts if c["kind"] == "dissolve")
    notes = list(res["notes"])
    if any(c.get("partial") for c in cuts):
        notes.append(
            "a transition at the edge of the range is marked partial: a dissolve may run past it, "
            "and a weak cut there may be the range ending inside a dissolve; widen the range"
        )
    return {
        "source": spec["where"],
        "range": {"first_frame": first, "last_frame": last, "frames": res["frames"], "fps": fps},
        "model": "TransNetV2",
        "threshold": spec["threshold"],
        "device": res["device"],
        "seconds": res["seconds"],
        "shots": len(cuts) + 1,
        "cuts": cuts,
        "summary": f"{len(cuts) - n_dissolve} cut(s), {n_dissolve} dissolve(s)",
        "notes": notes,
    }


def find_shot_cuts(
    *,
    source: str = "",
    path: str = "",
    first_frame: int = 0,
    last_frame: int = -1,
    threshold: float = transnet.DEFAULT_THRESHOLD,
    device: str = "auto",
    timeline: str = "",
    predictor=None,
) -> dict:
    """The plain function behind ``cutmaster_find_shot_cuts``; starts the job, returns its id."""
    if bool(source) == bool(path):
        raise InvalidAddress("pass exactly one of source (an item or clip id) and path (a file)")
    _check_range(first_frame, last_frame)
    transnet.check_threshold(threshold)
    if predictor is None:
        status = transnet.transnet_status()
        if not status["available"]:
            raise transnet.TransNetUnavailable(f"missing: {', '.join(status['missing'])}")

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
    if count is not None and count > transnet.MAX_FRAMES:
        raise InvalidAddress(
            f"{count} frames is over the {transnet.MAX_FRAMES}-frame limit of one call; ask for a "
            "long file in ranges (first_frame and last_frame)"
        )
    if predictor is None:
        transnet.pick_device(device)  # a bad device name is refused before a job starts
    spec = {
        "path": media,
        "file_first": file_first,
        "first": first,
        "count": count,
        "fps": fps,
        "threshold": threshold,
        "device": device,
        "item_start": item_start,
        "tc_base": tc_base,
        "where": where,
        "info": info,
        "predictor": predictor,
    }
    job_id = jobs.start_job("find_shot_cuts", _cuts_job, spec)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "source": where,
        "range": range_out,
        "model": "TransNetV2",
        "note": (
            "TransNetV2 runs in the background and never touches Resolve; about 250 frames a "
            "second on cpu. The job result has the cuts."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_find_shot_cuts(
    source: str = "",
    path: str = "",
    first_frame: int = 0,
    last_frame: int = -1,
    threshold: float = 0.5,
    device: str = "auto",
    timeline: str = "",
) -> str:
    """Find where the shots change in a clip or file, with a confidence for each (read-only job).

    Runs TransNetV2 (MIT) on the media. It returns cut frames and changes nothing: Resolve's own
    ``cutmaster_detect_scene_cuts`` splits the clip on the timeline and is the route when you want
    the cuts made; use this one to look, to check, or to compare. Use it in a review to find cuts
    inside one long clip (a flattened export, a render of a cut), and in a conform to check that the
    edit points of a conformed timeline are where a reference render cuts (list the timeline's
    edit points with ``cutmaster_list_timeline_items`` and compare, within one frame). It sees
    dissolves, fades and cuts between similar shots that a frame-difference threshold misses or
    over-fires on, and it does not see a jump cut inside one continuous shot. It judges from the
    picture, so a flash, a strobe or a fast whip can read as a cut: look at
    ``cutmaster_contact_sheet`` for the frames before acting on a low confidence. Needs
    ``pip install 'cutmaster-ai[shots]'`` (torch and transnetv2-pytorch) and ffmpeg; the weights
    come with the transnetv2-pytorch package that extra installs, so nothing downloads at run time. Runs on cpu unless you name ``mps`` or ``cuda``.

    It is a background job: it returns a ``job_id`` at once and ``cutmaster_job_status`` gives the
    result (about 250 frames a second on cpu; one call takes at most 36000 frames, so ask for a
    long file in ranges). The result's ``cuts`` are ``{frame, confidence, kind}``. ``frame`` is the
    first frame of the incoming shot, counted from the first visible frame of an item or frame 0
    of a clip or file (not from the start of the range: asking for frames 100 to 200 gives numbers
    from 100 to 200). ``kind`` is ``cut`` or ``dissolve``; a dissolve (any fade or wipe) also has
    ``start`` and ``end``, its ``frame`` is the middle, and ``partial`` is true when it touches the
    edge of the range. ``confidence`` is the model's probability (0..1). For a timeline item each
    cut also has ``timeline_frame`` (the record frame); ``timecode`` is the record timecode for an
    item and the clip's own timecode for a clip.

    Args:
        source: Unique id of a timeline item (must not be retimed and must run at the timeline's
            rate) or of a media pool clip. Give this or ``path``. An image sequence is not read.
        path: A media file on disk, for a file that is not in the project (a reference render).
        first_frame: First frame of the range.
        last_frame: Last frame of the range, inclusive; -1 = to the end.
        threshold: Probability a frame needs to count as a cut, 0.05 to 0.95. Lower finds more
            (and some that are not), higher finds only the sure ones.
        device: ``auto`` (cuda if present, else cpu), ``cpu``, ``mps`` or ``cuda``.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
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
            )
        ),
        indent=2,
    )
