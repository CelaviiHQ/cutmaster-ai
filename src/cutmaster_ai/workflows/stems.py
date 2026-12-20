"""Audio stems for the editor (D5): ``cutmaster_separate_stems``.

Splits a timeline item's audio, a media pool clip or a file into stems with Demucs (``utils/stems``:
vocals, drums, bass, other, and ``music``, the rest summed) in a background job. Resolve is read once,
before the job starts; the job does the decode and the model with the Resolve call gate released, and
takes the gate again only to import the stems into a ``CutMaster Stems`` bin and, for a timeline item,
put each stem on a new audio track under the existing ones, starting where the item starts.

The stems are written to a new folder under ``output_dir`` (``~/Documents/resolve-exports/stems/``
by default) with a sidecar JSON. The source file is only read, nothing is overwritten, and the
original stays on its track: mute it yourself once the stems are in.

Alignment: a stem's first sample is what Resolve plays at the item's in point (or at ``from_s``),
including the encoder delay Resolve keeps on an MP3 (``utils.beats.playback_offset``; a WAV or AAC
file has none), and the WAV is written at the source's sample rate so the placed clip is the
length of the item's range.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction

from .. import addressing, compat, context, readback, resolve_gate
from ..clipinfo import MEDIA_AUDIO, validate_clip_infos
from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from ..tools import audio_qc
from ..tools.media_pool import checked_import, ensure_bin_path
from ..tools.timeline_edit import _timeline_scope
from ..tools.timeline_mgmt import _append_and_verify, _build_of
from ..utils import beats, jobs, model_backend, paths, stems
from .beats import _READ, _float, _held, _locate_item

BIN_NAME = "CutMaster Stems"
DEFAULT_STEMS_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports", "stems")
#: Seconds under which a range is not worth separating (the model works in 7.8 s chunks).
MIN_SPAN_S = 1.0


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


def _project_key(project) -> dict:
    """What identifies the open project: its unique id where the build has one, and its name."""
    key = {"project": project.GetName(), "project_id": None}
    if api_has(project, "GetUniqueId"):
        key["project_id"] = project.GetUniqueId()
    return key


#: The NTSC family: the nominal rate n runs at n * 1000 / 1001 (23.976 is 24000/1001).
_NTSC = (24, 30, 48, 60, 120)


def exact_rate(value: float) -> Fraction:
    """A frame rate as the rational Resolve means: 23.976 is 24000/1001, 25 is 25.

    Seconds computed with the rounded 23.976 are 25 ppm off, which is a sample after 288 frames at
    48 kHz and grows with the offset.
    """
    for nominal in _NTSC:
        if abs(float(value) - nominal * 1000 / 1001) < 0.01:
            return Fraction(nominal * 1000, 1001)
    return Fraction(float(value)).limit_denominator(1000)


def _exact_range(loc: dict, item) -> None:
    """Put the item's first source second and its length on ``loc`` from ``GetLeftOffset``.

    ``GetSourceStartFrame`` reads back one frame off on some items and may count from the clip's
    start timecode (ledger: upstream_traps), so the range comes from the left offset, the frames
    into the file, over the clip's own frame rate, and the item's duration over the timeline's.
    """
    left = item.GetLeftOffset()
    props = compat.get_clip_property(item.GetMediaPoolItem()) or {}
    fps = _float(props.get("FPS"))
    if left is None or not fps:
        raise InvalidAddress(
            f"Resolve returned no left offset or frame rate for item {loc['name']!r}, so its first "
            "source second is unknown; separate the media pool clip itself (pass its clip id)"
        )
    duration = int(item.GetDuration())
    in_s = Fraction(int(round(left))) / exact_rate(fps)
    out_s = in_s + Fraction(duration) / exact_rate(float(loc["frame_rate"]))
    loc["in_s"], loc["out_s"] = float(in_s), float(out_s)
    loc["item_left"] = int(round(left))
    loc["item_duration"] = duration


def _locate(source: str, timeline: str, place: bool) -> dict:
    """What to separate, as plain data read from Resolve in one scope.

    ``kind`` is ``file`` (an absolute path), ``item`` (a timeline item: its visible source range, its
    place on the timeline) or ``clip`` (a media pool clip). ``project`` is the project's name when
    Resolve was read.
    """
    if not isinstance(source, str) or not source.strip():
        raise InvalidAddress(
            "source must be a timeline item id, a media pool clip id or a file path"
        )
    full = os.path.expanduser(source)
    if os.path.isabs(full):
        path = audio_qc.clean_path(full, "source")
        loc = {"kind": "file", "id": None, "name": os.path.basename(path), "path": path}
        loc.update(in_s=0.0, out_s=None, speed=1.0, project=None, project_id=None)
        if place:  # fail now, not after minutes of separating
            with _held("cutmaster_separate_stems"):
                _, project, _ = _boilerplate()
                loc.update(_project_key(project))
        return loc

    with _held("cutmaster_separate_stems"):
        _, project, mp = _boilerplate()
        with _timeline_scope(project, timeline, _READ) as tl:
            item = None
            try:
                item = addressing.resolve_item(tl, source)
            except AddressNotFound:
                pass
            if item is not None:
                loc = _locate_item(project, tl, item)
                _exact_range(loc, item)
                loc.update(_project_key(project))
                return loc
        try:
            clip = addressing.resolve_clip(mp, source)
        except AddressNotFound:
            raise AddressNotFound(
                f"{source!r} is not a timeline item, a media pool clip or an absolute file path",
                unresolved=[source],
            ) from None
        props = compat.get_clip_property(clip) or {}
        path = props.get("File Path") or ""
        if not path or not os.path.isfile(path):
            raise InvalidAddress(
                f"the media file for {clip.GetName()!r} is not on disk ({path or 'no path'}); relink it"
            )
        return {
            "kind": "clip",
            "id": clip.GetUniqueId(),
            "name": clip.GetName(),
            "path": path,
            "in_s": 0.0,
            "out_s": None,
            "speed": 1.0,
            "frame_rate": _float(props.get("FPS")),
            **_project_key(project),
        }


def _range(loc: dict, from_s: float | None, to_s: float | None, info: dict, offset: float) -> tuple:
    """``(start, end)`` in Resolve's seconds of the file: the item's range or the file, cut by ``from_s``/``to_s``."""
    for label, value in (("from_s", from_s), ("to_s", to_s)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)):
            raise InvalidAddress(f"{label} must be a number of seconds, got {value!r}")
    if from_s is not None and from_s < 0:
        raise InvalidAddress("from_s must be 0 or more")
    if to_s is not None and to_s <= (from_s or 0.0):
        raise InvalidAddress("to_s must be after from_s")
    lo = loc["in_s"]
    hi = loc["out_s"]
    if hi is None:
        duration = info.get("duration_seconds")
        hi = float(duration) + offset if duration else None
    if from_s is not None:
        lo = max(lo, float(from_s))
    if to_s is not None:
        hi = float(to_s) if hi is None else min(hi, float(to_s))
    if hi is None:
        raise InvalidAddress(
            "the length of the file is unknown: give to_s (and from_s) for the part to separate"
        )
    if hi - lo < MIN_SPAN_S:
        raise InvalidAddress(
            f"the range ({lo:g} to {hi:g} s) is under {MIN_SPAN_S:g} second(s); nothing to separate"
        )
    if hi - lo > stems.MAX_SPAN_S:
        raise InvalidAddress(
            f"the span is {hi - lo:.0f} s, over the {stems.MAX_SPAN_S / 60:.0f} minute limit of one "
            "call: give from_s and to_s for a part of it"
        )
    return lo, hi


# ---------------------------------------------------------------------------
# Placing the stems in Resolve
# ---------------------------------------------------------------------------


def _audio_snapshot(tl) -> dict[int, list[tuple]]:
    """``{track: [(item id, start, end)]}`` of every audio track."""
    out: dict[int, list[tuple]] = {}
    for track in range(1, int(tl.GetTrackCount("audio") or 0) + 1):
        out[track] = sorted(
            (it.GetUniqueId(), int(it.GetStart()), int(it.GetEnd()))
            for it in (tl.GetItemListInTrack("audio", track) or [])
        )
    return out


def _import_stems(mp, files: list[dict]) -> tuple[dict, dict]:
    """Import the stem files into the ``CutMaster Stems`` bin: ``({stem: clip}, import result)``.

    Each stem is matched to its clip by the file path Resolve reports, not by name.
    """
    with context.restoring_folder(mp):
        folder = ensure_bin_path(mp, [BIN_NAME])
        result = checked_import(mp, [f["path"] for f in files], target=folder)
    by_path = {}
    for row in result["items"]:
        clip = addressing.resolve_clip(mp, row["unique_id"])
        path = (compat.get_clip_property(clip) or {}).get("File Path") or ""
        by_path[os.path.realpath(path)] = clip
    clips = {}
    for f in files:
        clip = by_path.get(os.path.realpath(f["path"]))
        if clip is None:
            raise WriteNotApplied(
                f"Resolve imported {result['imported']} of {len(files)} stem file(s); none of its "
                f"clips is {f['path']}. The files are on disk: {[f['path'] for f in files]}"
            )
        clips[f["stem"]] = clip
    return clips, result


def _check_unchanged(project, spec: dict) -> None:
    """Refuse to place when the project, or the item the stems were made from, is not as it was.

    The job runs for seconds to minutes; the editor may have opened another project, or trimmed the
    item, meanwhile. Stems placed against a changed item would be out of sync, so nothing is placed.
    """
    now = _project_key(project)
    by_id = bool(now["project_id"] and spec.get("project_id"))
    same = (
        now["project_id"] == spec["project_id"] if by_id else now["project"] == spec.get("project")
    )
    if not same:
        raise WriteNotApplied(
            f"the open project ({now['project']!r}) is not the one the stems were made in "
            f"({spec.get('project')!r}); nothing was placed"
        )
    if spec["kind"] != "item":
        return
    tl = addressing.resolve_timeline(project, spec["timeline_id"])
    item = addressing.resolve_item(tl, spec["id"])
    left, duration = item.GetLeftOffset(), int(item.GetDuration())
    if left is None or int(round(left)) != spec["item_left"] or duration != spec["item_duration"]:
        raise WriteNotApplied(
            f"item {spec['name']!r} was trimmed while the stems were made (left offset "
            f"{spec['item_left']} -> {left}, duration {spec['item_duration']} -> {duration} "
            "frames); nothing was placed"
        )


#: Seconds the placement waits for the Resolve gate: another call may hold it for a while, and the
#: stems are already written (a wait that gives up leaves them on disk, named in the error).
PLACE_GATE_TIMEOUT_S = 300.0


def _place(spec: dict, result: dict) -> dict:
    """Take the gate, import the stems and, for a timeline item, put each on a new audio track.

    Whatever goes wrong after the stems are written (the gate, Resolve, the timeline, the
    placement), the error names their files.
    """
    files = result["files"]
    on_disk = [f["path"] for f in files]
    try:
        with resolve_gate.hold("cutmaster_separate_stems", timeout=PLACE_GATE_TIMEOUT_S):
            resolve, project, mp = _boilerplate()
            _check_unchanged(project, spec)
            clips, imported = _import_stems(mp, files)
            out = {
                "bin": imported["bin"],
                "imported": [
                    {"stem": s, "unique_id": c.GetUniqueId(), "name": c.GetName()}
                    for s, c in clips.items()
                ],
            }
            if imported.get("misplaced"):
                out["warnings"] = ["some stems landed outside the bin: see the pool"]
            if spec["kind"] != "item":
                return out
            out.update(_place_on_timeline(resolve, project, mp, spec, files, clips))
            return out
    except Exception as exc:
        note = f"(the stems are on disk: {on_disk})"
        if exc.args and isinstance(exc.args[0], str):
            exc.args = (f"{exc.args[0]} {note}", *exc.args[1:])
            raise
        raise WriteNotApplied(f"{type(exc).__name__}: {exc} {note}") from exc


def _remove_empty_tracks(project, tl, added: list[int]) -> str:
    """Delete the audio tracks this job added, top down, where they are empty: what happened.

    ``DeleteTrack`` only works on the current timeline, so it is made current first (the caller
    restores the editor's timeline). A locked track cannot be deleted and is left alone: it was
    locked by someone, and that is theirs to undo.
    """
    try:
        readback.set_current_timeline_checked(project, tl)
    except Exception as exc:  # noqa: BLE001 - cleanup must not hide the real error
        return (
            f"the audio track(s) {sorted(added)} it had added could not be checked or removed "
            f"because the timeline could not be made current ({type(exc).__name__})"
        )
    removed, holding, stuck = [], [], []
    for track in sorted(added, reverse=True):
        try:
            if tl.GetItemListInTrack("audio", track):
                holding.append(track)
            elif tl.GetIsTrackLocked("audio", track):
                stuck.append((track, "locked"))
            elif api_has(tl, "DeleteTrack") and tl.DeleteTrack("audio", track):
                removed.append(track)
            else:
                stuck.append((track, "DeleteTrack was refused"))
        except Exception as exc:  # noqa: BLE001
            stuck.append((track, type(exc).__name__))
    out = []
    if removed:
        out.append(f"the audio track(s) {sorted(removed)} it had added were removed again")
    if holding:
        out.append(f"audio track(s) {sorted(holding)} hold stems and were left")
    if stuck:
        out.append(
            "empty audio track(s) it had added could not be removed: "
            + ", ".join(f"A{t} ({why})" for t, why in sorted(stuck))
        )
    return "; ".join(out)


def _place_on_timeline(resolve, project, mp, spec: dict, files: list[dict], clips: dict) -> dict:
    warnings: list[str] = []
    added: list[int] = []
    with context.restoring_timeline(project):
        tl = addressing.resolve_timeline(project, spec["timeline_id"])
        # Current first: a track added to a timeline that is not current has no Fairlight strip and
        # renders silent (measured 21.2.1.7: stems placed that way played nothing in a render).
        readback.set_current_timeline_checked(project, tl)
        try:
            return _append_stems(resolve, project, mp, tl, spec, files, clips, warnings, added)
        except BaseException as exc:
            if added and exc.args:
                note = _remove_empty_tracks(project, tl, added)
                if note:
                    exc.args = (f"{exc.args[0]} ({note})", *exc.args[1:])
            raise


def _append_stems(resolve, project, mp, tl, spec, files, clips, warnings, added) -> dict:
    item = addressing.resolve_item(tl, spec["id"])
    start = int(item.GetStart())
    fps = float(addressing.timeline_frame_rate(tl) or spec["frame_rate"])
    have = int(tl.GetTrackCount("audio") or 0)
    tracks = {f["stem"]: have + 1 + i for i, f in enumerate(files)}
    for f in files:
        track = tracks[f["stem"]]
        if not api_has(tl, "AddTrack") or not tl.AddTrack("audio", "stereo"):
            raise WriteNotApplied(f"could not add audio track {track}")
        added.append(track)
        if int(tl.GetTrackCount("audio") or 0) != track:
            raise WriteNotApplied(f"AddTrack did not give {track} audio tracks")
        if tl.GetIsTrackLocked("audio", track):
            raise WriteNotApplied(f"audio track {track} is locked; nothing is placed on it")
        name = f"Stem {f['stem']}"
        if api_has(tl, "SetTrackName"):
            tl.SetTrackName("audio", track, name)
        if (tl.GetTrackName("audio", track) if api_has(tl, "GetTrackName") else None) != name:
            warnings.append(f"audio track {track} could not be named {name!r}")
    for track in tracks.values():  # locked since it was added (the editor, a script): not placed on
        if tl.GetIsTrackLocked("audio", track):
            raise WriteNotApplied(f"audio track {track} was locked while the stems were made")
    before = _audio_snapshot(tl)
    rows = validate_clip_infos(
        tl,
        [
            {
                "mediaPoolItem": clips[f["stem"]],
                "mediaType": MEDIA_AUDIO,
                "trackIndex": tracks[f["stem"]],
                "recordFrame": start,
            }
            for f in files
        ],
        kind="append",
        build=_build_of(resolve),
        warnings=warnings,
    )
    with context.restoring_playhead(tl):
        _append_and_verify(resolve, project, mp, tl, rows, warnings)
    after = _audio_snapshot(tl)
    placed, problems = [], []
    for f in files:
        track = tracks[f["stem"]]
        known = {row[0] for row in before.get(track, [])}
        fresh = [row for row in after.get(track, []) if row[0] not in known]
        want = round(f["seconds"] * fps)
        if len(fresh) != 1:
            problems.append(f"{f['stem']}: {len(fresh)} new items on A{track}, expected 1")
            continue
        uid, got_start, got_end = fresh[0]
        if got_start != start or abs((got_end - got_start) - want) > 1:
            problems.append(
                f"{f['stem']}: landed at [{got_start}, {got_end}) on A{track}, expected start "
                f"{start} and about {want} frames"
            )
        placed.append(
            {
                "stem": f["stem"],
                "unique_id": uid,
                "track": track,
                "track_name": f"Stem {f['stem']}",
                "start": got_start,
                "end": got_end,
                "start_relative": got_start - addressing.timeline_start_frame(tl),
                "duration": got_end - got_start,
            }
        )
    if problems:
        raise WriteNotApplied("placement not as asked: " + "; ".join(problems) + " (left in place)")
    disturbed = [
        {"track": t, "id": row[0]}
        for t, rows_ in before.items()
        for row in rows_
        if row not in after.get(t, [])
    ]
    if disturbed:
        warnings.append("the append moved or removed existing items (see disturbed)")
    return {
        "placed": placed,
        "aligned_to_source": {"source_item": spec["id"], "source_start": start, "delta_frames": 0},
        "tracks_added": len(files),
        "disturbed": disturbed,
        "warnings": warnings,
        "verification": "structurally verified: track, start and duration read back from the timeline",
    }


# ---------------------------------------------------------------------------
# The job and the tool
# ---------------------------------------------------------------------------


def _job(spec: dict) -> dict:
    """Runs on the job thread: decode and separate with the gate released, then import and place."""
    with resolve_gate.released(strict=False):
        result = stems.separate(
            spec["path"],
            spec["start_s"],
            spec["end_s"],
            out_dir=spec["out_dir"],
            model=spec["model"],
            device=spec["device"],
            stems=spec["stems"],
            offset_s=spec["offset_s"],
            source_rate=spec["source_rate"],
            base=spec["base"],
            source={k: spec[k] for k in ("kind", "id", "name", "path")},
            progress=jobs.report_progress,
            accurate_seek=spec["accurate_seek"],
            channels=spec["channels"],
        )
    result["warnings"] = [*spec["warnings"], *result["warnings"]]
    if spec["place"]:
        result["placement"] = _place(spec, result)
    return result


def separate_stems(
    *,
    source: str,
    stems_wanted: list[str] | None = None,
    model: str = "auto",
    place: bool = True,
    from_s: float | None = None,
    to_s: float | None = None,
    output_dir: str = "",
    backend: str = "local",
    device: str = "auto",
    timeline: str = "",
    dry_run: bool = False,
) -> dict:
    """The plain function behind ``cutmaster_separate_stems``; starts the job (or plans it) and returns."""
    model_backend.require_backend(backend)
    info = stems.model_info(model)
    names = stems.plan_stems(stems_wanted, info["id"])
    stems.require()
    run_device = stems.pick_device(device)
    cached = stems.status()["weights_cached"].get(info["id"], False)
    if not cached and not dry_run:
        raise stems.StemsUnavailable(
            f"the {info['id']} weights are not downloaded; run: cutmaster-ai models fetch "
            f"{info['id']} (a tool call never downloads)"
        )

    loc = _locate(source, timeline, place)
    probe = audio_qc.probe_media(loc["path"])
    speed = float(loc.get("speed") or 1.0)
    if abs(speed - 1.0) > 1e-6:
        raise InvalidAddress(
            f"item {loc['name']!r} is retimed ({speed:g}x); stems are made of the source audio at "
            "its own speed. Separate the clip instead, or reset the speed"
        )
    delay = beats.playback_offset(loc["path"])
    offset = delay["offset_s"] if loc["kind"] != "file" else 0.0
    start, end = _range(loc, from_s, to_s, probe, offset)
    stems.check_capacity(end - start, info["id"], run_device)
    stream = probe["audio_streams"][0]
    warnings = []
    if len(probe["audio_streams"]) > 1:
        warnings.append(
            f"the file has {len(probe['audio_streams'])} audio streams; the first is separated, "
            "whatever Resolve's channel mapping for the item says"
        )
    if (stream.get("channels") or 2) > 2:
        warnings.append(
            f"the file has {stream['channels']} channels; they are mixed down to stereo with "
            "ffmpeg's coefficients, not Resolve's: a 5.1 file measured 3.9 dB quieter in the stems "
            "than Resolve plays it, so raise the stem items by that much to match"
        )
    if offset:
        warnings.append(
            f"this MP3 carries encoder delay: Resolve plays it {offset * 1000:.1f} ms later than "
            "ffmpeg decodes it, and the stems start at what Resolve plays"
        )
    default_dir = (
        os.path.join(DEFAULT_STEMS_DIR, stems.safe_name(loc["project"]))
        if loc.get("project")
        else DEFAULT_STEMS_DIR
    )
    base_dir = paths.confine_output_path(output_dir or default_dir)
    rate = int(stream.get("sample_rate") or stems.SAMPLE_RATE)
    stems.check_disk(base_dir, len(names), end - start, rate)  # the plan says so too
    spec = {
        "kind": loc["kind"],
        "id": loc["id"],
        "name": loc["name"],
        "path": loc["path"],
        "start_s": start,
        "end_s": end,
        "offset_s": offset,
        "source_rate": stream.get("sample_rate"),
        "model": info["id"],
        "device": run_device,
        "stems": names,
        "out_dir": base_dir,
        "base": os.path.splitext(loc["name"])[0] if loc["kind"] != "file" else None,
        "place": bool(place),
        "timeline_id": loc.get("timeline_id"),
        "frame_rate": loc.get("frame_rate"),
        "accurate_seek": delay.get("codec") == "mp3",
        "channels": stream.get("channels"),
        "project": loc.get("project"),
        "project_id": loc.get("project_id"),
        "warnings": warnings,
    }
    if loc["kind"] == "item":
        spec["item_start_frame"] = loc["item_start_frame"]
        spec["item_left"] = loc["item_left"]
        spec["item_duration"] = loc["item_duration"]
    plan = {
        "source": {k: loc.get(k) for k in ("kind", "id", "name", "path")},
        "range": {
            "from_s": round(start, 4),
            "to_s": round(end, 4),
            "seconds": round(end - start, 3),
        },
        "stems": names,
        "model": info["repo"],
        "model_id": info["id"],
        "revision": info["revision"],
        "licence": info["licence"],
        "licence_note": info["licence_note"],
        "device": run_device,
        "sample_rate": spec["source_rate"] or stems.SAMPLE_RATE,
        "resolve_offset_s": round(offset, 5),
        "weights_cached": cached,
        "output_dir": base_dir,
        "place": spec["place"],
        "places_on_timeline": spec["place"] and loc["kind"] == "item",
        "estimate": stems.estimate(end - start, info["id"], run_device),
        "warnings": [*warnings, *([stems.SUNG_WARNING] if "vocals" in names else [])],
    }
    if dry_run:
        return {"dry_run": True, **plan, "writes": "nothing; this is the plan"}
    job_id = jobs.start_job("separate_stems", _job, spec)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        **plan,
        "note": (
            "Demucs runs in the background and never holds Resolve; the job takes Resolve only to "
            "import the stems into the 'CutMaster Stems' bin"
            + (
                " and put each on a new audio track under the item"
                if plan["places_on_timeline"]
                else ""
            )
            + ". The source is not changed: mute it when the stems are in."
        ),
    }


@mcp.tool
@safe_resolve_call(gate=False)  # the body holds the gate itself, only around Resolve calls
def cutmaster_separate_stems(
    source: str,
    stems: list[str] | None = None,
    model: str = "auto",
    place: bool = True,
    from_s: float | None = None,
    to_s: float | None = None,
    output_dir: str = "",
    backend: str = "local",
    device: str = "auto",
    timeline: str = "",
    dry_run: bool = False,
) -> str:
    """Split audio into stems (vocals, music, drums, bass) with Demucs and bring them into Resolve (background job).

    Use it to make an instrumental bed from a song, to pull speech out from under music in event
    or bar footage, or to hand a mixer separate stems. Returns a ``job_id`` at once; poll
    ``cutmaster_job_status``. The job writes one 24-bit WAV per stem to a new folder under
    ``output_dir`` (default ``~/Documents/resolve-exports/stems/<project>/``) with a sidecar
    ``.stems.json`` (model, revision, licence, source, range, offset), imports them into the
    ``CutMaster Stems`` bin and, for a timeline item, puts each stem on a new stereo audio track
    under the existing ones, starting where the item starts, and reads the placement back (track,
    start, duration). The source file is never changed or overwritten (every output is a new
    file), and the original item stays on its track: mute it yourself. The job does the model
    work without holding Resolve and takes it only for the import and placement.

    **Vocals is not dialogue.** Demucs separates a voice from instruments. A music bed that is
    sung puts its singer in the ``vocals`` stem together with the speaker (measured on a 1923
    record: the singer stayed in vocals); a bed with no lyrics comes out clean (the speaker rose
    from 3.5 dB to 14.0 dB over the bed). Every result repeats this when ``vocals`` is asked for.
    ``music`` is everything except vocals summed (drums, bass, other, and guitar and piano with
    ``htdemucs_6s``), so ``vocals`` plus ``music`` is the mix.

    The model is ``htdemucs`` (MIT, 84 MB). On an Apple M4 Pro with other jobs running it ran about
    17x realtime on the Apple GPU (``mps``, from its second run in a process; the first is slower)
    and about 4x on the CPU (11x on an idle CPU), so a 3 minute song takes 10 to 45 s; peak memory
    is about 2.6 GB for a 3 minute song and 4 MB more per extra second (4.4 GB for 10 minutes), and a
    span is refused when that is more than the memory free now (on a light-tier machine, over 5
    minutes). ``htdemucs_ft`` is a bag of four fine-tuned models (336 MB, 4.5 times slower, a
    little cleaner); ``htdemucs_6s`` adds guitar and piano (the piano stem is weak). ``auto`` is
    ``htdemucs``. ``device="auto"`` is CUDA when torch finds an NVIDIA card, else ``mps`` on an
    Apple machine of the standard tier or above, else the CPU; a device named but absent is refused
    up front. The weights are the safetensors files of the Hugging Face repositories
    ``adefossez/HTDemucs*`` at pinned commits, each checked against its SHA-256 and its metadata
    checked before loading; the pickle fallback of Demucs's own ``get_model`` is never used. A tool
    call downloads nothing: run ``cutmaster-ai models fetch htdemucs`` once. Needs ``pip install
    'cutmaster-ai[stems]'`` and ffmpeg. A span over 20 minutes is refused; give ``from_s`` and
    ``to_s``. ``dry_run`` returns the plan, the time and memory estimate, and writes nothing.

    An MP3 with encoder delay is aligned the way Resolve plays it (``resolve_offset_s`` in the
    result, and the file is decoded from its start so the cut is exact); the stems are written at
    the source's sample rate. Only the file's first audio stream is separated, with ffmpeg's own
    channel handling (more than two channels are mixed down): Resolve's channel mapping for the
    item is not followed. A timeline item that is retimed, a compound or multicam clip, a generator
    or a video-only item is refused. The job places nothing if the project or the item was changed
    while it ran; the stems are then on disk and the error names them. A failed placement removes
    the audio tracks it added when they are still empty. The new tracks are named ``Stem <name>``.

    Args:
        source: Unique id of a timeline item (its visible audio range is separated), of a media
            pool clip (the whole clip, or ``from_s`` to ``to_s``), or an absolute file path.
        stems: Which stems: any of ``vocals``, ``music``, ``drums``, ``bass``, ``other`` (and
            ``guitar``, ``piano`` with ``htdemucs_6s``). Default ``["vocals", "music"]``.
        model: ``auto`` (htdemucs), ``htdemucs_ft`` or ``htdemucs_6s``.
        place: Import into the ``CutMaster Stems`` bin and, for a timeline item, onto new audio
            tracks. False writes the files only.
        from_s: Start, in seconds of the source file as Resolve plays it (default: the item's
            start or the file's). For an MP3 with encoder delay that includes the delay, as for
            ``cutmaster_detect_beats``: a second of music is ``resolve_offset_s`` later than
            ffmpeg's time for the same file.
        to_s: End, in those seconds (default: the item's end or the file's).
        output_dir: Folder for the stems; empty = ``~/Documents/resolve-exports/stems/<project>``.
            A new subfolder is made in it for each run.
        backend: ``local`` (the only one that runs now).
        device: ``auto`` (CUDA when present, else the CPU), ``cpu``, ``cuda`` or ``mps``.
        timeline: Timeline id, name or index holding the item; empty = the current timeline.
        dry_run: Return the plan and estimate; start nothing.
    """
    return json.dumps(
        _ser(
            separate_stems(
                source=source,
                stems_wanted=stems,
                model=model,
                place=place,
                from_s=from_s,
                to_s=to_s,
                output_dir=output_dir,
                backend=backend,
                device=device,
                timeline=timeline,
                dry_run=dry_run,
            )
        ),
        indent=2,
    )
