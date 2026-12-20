"""Cut to whoever is talking (D4): speaker turns to a new flat timeline, or to switch markers.

``cutmaster_speaker_switch`` takes the speaker labels of a ``cutmaster_cut_prepare`` run (Deepgram
diarization, or one microphone per track) and the angles of a synced stack (V1 = camera A, V2 =
camera B, V3 = a wide) and writes either

* a NEW timeline with one video track cut to the speaker, over the programme audio kept whole
  (``output="timeline"``, built into the ``Cuts`` bin like the cut skill's builds, with the
  user's bin and current timeline put back), or
* one marker per switch on the timeline it was given (``output="markers"``), named for the angle,
  for switching by hand in Resolve's multicam viewer.

The timeline it reads is never edited in ``timeline`` mode: the cut is a second timeline, and
the stack's fingerprint is compared before and after. Resolve has no API to set the active angle
of a multicam clip, which is why the cut is a flat timeline of ranges of the angles' own media.

``angles`` omitted is a dry run that suggests the mapping: the camera whose own microphone heard a
speaker loudest is the one nearest to them. It reads each angle's audio during the speaker's turns
(ffmpeg, with the Resolve gate released) and says how sure it is (``margins_db``); confirm by
looking before you build.

The rules that choose shots are in ``cutmaster/analysis/speaker_turns.py``. Nothing here calls a
model or the network: the speaker labels are the ones the prepared run already holds (they went
to Deepgram in ``cutmaster_cut_prepare``), or the local diarizer of ``model=`` (D6).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import tempfile
from pathlib import Path

from .. import addressing, compat, readback, resolve_gate
from ..config import mcp
from ..cutmaster.analysis import speaker_turns as ST
from ..cutmaster.analysis import take_audio
from ..cutmaster.core import state
from ..cutmaster.core.director import CutSegment
from ..cutmaster.core.snapshot import SnapshotUnavailable, snapshot_project
from ..cutmaster.media import ffmpeg_audio
from ..cutmaster.media.frame_math import _source_fps
from ..cutmaster.resolve_ops import readback as placement
from ..cutmaster.resolve_ops.segments import resolve_segments
from ..cutmaster.resolve_ops.subclips import append_subclips_with_ranges
from ..cutmaster.resolve_ops.timeline_fingerprint import source_fingerprint
from ..cutmaster.stt.speakers import detect_speakers
from ..errors import (
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    gate_default,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..tools.markers import _check_color, _markers_of
from ..tools.timeline_edit import _timeline_scope
from ..utils import jobs
from ..utils.model_backend import require_backend

log = logging.getLogger("cutmaster-ai.workflows.speaker_switch")

#: Written into every switch marker so they can be found, and removed, again.
MARKER_TAG = "cm-switch"
#: Marker colour per video track (a fixed small palette; further tracks reuse the last ones).
TRACK_COLORS = {1: "Blue", 2: "Green", 3: "Yellow", 4: "Pink", 5: "Cyan", 6: "Purple"}
#: The most markers one call writes.
MAX_MARKERS = 500
_OUTPUTS = ("timeline", "markers")
MODEL_TRANSCRIPT = "transcript"
MODEL_PYANNOTE = "pyannote-community-1"
_MODELS = (MODEL_TRANSCRIPT, MODEL_PYANNOTE)
#: Reads of the stack, for ``_timeline_scope`` (a plain read never moves the user's timeline).
_READ = (
    "GetItemListInTrack",
    "GetTrackCount",
    "GetStartFrame",
    "GetEndFrame",
    "GetName",
    "GetSettings",
    "GetUniqueId",
    "GetMarkers",
)
#: Level suggestion: at most this many turns per speaker, each read for at most this long.
SUGGEST_TURNS = 6
SUGGEST_TURN_S = 10.0
SUGGEST_MAX_S = 60.0
#: Shots listed in a result (the rest are counted).
LIST_SHOTS = 200


class SwitchRefused(ResolveError):
    """The speaker switch refused to go on; ``code`` names why and ``remediation`` what to do."""

    code = "SWITCH_REFUSED"
    category = "refused"


def _refuse(message: str, code: str, remediation: str) -> None:
    raise SwitchRefused(message, code=code, remediation=remediation)


@contextlib.contextmanager
def _held(label: str):
    """Hold the Resolve call gate when the gate is on (``CUTMASTER_GATE=1``), as the beat tools do."""
    if gate_default():
        with resolve_gate.hold(label):
            yield
    else:
        yield


def _dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Inputs (no Resolve)
# ---------------------------------------------------------------------------


def _check_params(
    *,
    output: str,
    model: str,
    min_shot_s: float,
    audio_track: int,
    wide_track: int | None,
) -> None:
    if output not in _OUTPUTS:
        raise InvalidAddress(f"output must be one of {list(_OUTPUTS)}, got {output!r}")
    if model not in _MODELS:
        raise InvalidAddress(f"model must be one of {list(_MODELS)}, got {model!r}")
    if (
        isinstance(min_shot_s, bool)
        or not isinstance(min_shot_s, int | float)
        or not math.isfinite(min_shot_s)
        or min_shot_s <= 0
    ):
        raise InvalidAddress("min_shot_s must be a finite number of seconds above 0")
    if isinstance(audio_track, bool) or not isinstance(audio_track, int) or audio_track < 1:
        raise InvalidAddress("audio_track must be a whole number of 1 or more")
    if wide_track is not None and (
        isinstance(wide_track, bool) or not isinstance(wide_track, int) or wide_track < 1
    ):
        raise InvalidAddress("wide_track must be a whole video track number of 1 or more")


def _transcript_turns(run_id: str) -> tuple[dict, list[dict], list[str]]:
    """``(run, turns, speakers)`` of a prepared run, or a refusal that names what to call."""
    run = state.load(run_id) if isinstance(run_id, str) and run_id else None
    words = (run or {}).get("transcript") or []
    if not words:
        _refuse(
            "there is no prepared cut run with speaker labels to read"
            + (f" (run {run_id!r})" if run_id else " (run_id is empty)"),
            "NO_SPEAKER_LABELS",
            "call cutmaster_cut_prepare on the stack first (Deepgram labels the speakers), or "
            "use model='pyannote-community-1' to find them locally",
        )
    speakers = detect_speakers(words)
    if len(speakers) < 2:
        _refuse(
            f"the run has {len(speakers)} speaker ({', '.join(speakers) or 'none'}): there is "
            "nobody to switch between",
            "ONE_SPEAKER",
            "prepare again with the diarizer on two or more speakers, or with audio_tracks=[1, 2] "
            "(one microphone per track labels the speakers)",
        )
    return run, ST.turns_from_words(words), speakers


def _match_angles(angles: dict, speakers: list[str], wide_track: int | None) -> dict[str, int]:
    """``{speaker: track}``: keys match the run's speaker labels (case does not matter)."""
    by_lower = {s.lower(): s for s in speakers}
    out: dict[str, int] = {}
    for key, track in angles.items():
        speaker = by_lower.get(str(key).strip().lower())
        if speaker is None:
            _refuse(
                f"angles names {key!r}, which is not a speaker of this run "
                f"(speakers: {', '.join(speakers)})",
                "UNKNOWN_SPEAKER",
                "use the speaker labels of the run's digest (S1, S2, ...)",
            )
        if isinstance(track, bool) or not isinstance(track, int) or track < 1:
            raise InvalidAddress(f"angles[{key!r}] must be a video track number of 1 or more")
        out[speaker] = int(track)
    if wide_track is not None and wide_track in out.values():
        _refuse(
            f"wide_track {wide_track} is also a speaker's angle",
            "WIDE_IS_AN_ANGLE",
            "give the wide shot its own track, or omit wide_track",
        )
    return out


# ---------------------------------------------------------------------------
# The stack (reads)
# ---------------------------------------------------------------------------


class _StackView:
    """The stack with item lists read once; ``audio=True`` shows the audio tracks as video ones.

    ``resolve_segments`` reads ``GetItemListInTrack("video", n)`` for every shot. One read per
    track here keeps a long cut from making hundreds of listing calls, and the audio view lets
    the same source-frame maths place the programme audio.
    """

    def __init__(self, tl, audio: bool = False):
        self._tl = tl
        self._audio = audio
        self._items: dict[int, list] = {}

    def GetItemListInTrack(self, track_type, index):  # noqa: N802 - Resolve's name
        if index not in self._items:
            self._items[index] = (
                self._tl.GetItemListInTrack("audio" if self._audio else track_type, index) or []
            )
        return self._items[index]

    def __getattr__(self, name):
        return getattr(self._tl, name)

    def __dir__(self):  # ``errors.api_has`` asks ``name in dir(obj)``
        return sorted(set(dir(self._tl)) | {"GetItemListInTrack"})


def _stack_facts(tl) -> dict:
    fps = addressing.timeline_frame_rate(tl)
    if not fps:
        _refuse(
            "the timeline's frame rate is unreadable",
            "NO_FRAME_RATE",
            "open the timeline once in Resolve, then call again",
        )
    start = addressing.timeline_start_frame(tl)
    end = int(tl.GetEndFrame() or 0)
    tracks = {}
    for n in range(1, int(tl.GetTrackCount("video") or 0) + 1):
        if tl.GetItemListInTrack("video", n):
            tracks[n] = len(tl.GetItemListInTrack("video", n))
    return {
        "name": tl.GetName(),
        "id": tl.GetUniqueId(),
        "fps": float(fps),
        "start_frame": start,
        "total_frames": end - start,
        "video_tracks": tracks,
    }


def _tc(frames: int, fps: float) -> str:
    return f"{frames / fps:.2f} s"


def _check_tiles(
    parts, a: int, b: int, *, label: str, strict: bool, what: str, origin: int, fps: float
) -> list[str]:
    """Gaps in ``[a, b)`` (absolute frames) that the pieces leave; raises when ``strict``, else returns warnings."""
    cursor, gaps = a, []
    for p in sorted(parts, key=lambda x: x.timeline_start_frame):
        if p.timeline_start_frame > cursor:
            gaps.append((cursor, p.timeline_start_frame))
        cursor = max(cursor, p.timeline_end_frame)
    if cursor < b:
        gaps.append((cursor, b))
    if not gaps:
        return []
    skipped = sorted({w for p in parts for w in p.warnings if w.startswith("skipped")})
    where = ", ".join(
        f"{(x - origin) / fps:.2f} s to {(y - origin) / fps:.2f} s" for x, y in gaps[:3]
    )
    msg = f"{label} has no media from {where} ({what})" + (f"; {skipped[0]}" if skipped else "")
    if strict:
        _refuse(
            msg,
            "ANGLE_GAP",
            "fill the gap on that track, or map the speaker to another angle (a gap would put "
            "a hole in the cut)",
        )
    return [msg]


def _video_pieces(view, shots, fps: float, start_frame: int) -> tuple[list[dict], list[str]]:
    """Source-range pieces (video only) for every shot, read from the stack; refuses a gap.

    A gap in the wide on its opening or closing shot is not a refusal: the wide there is only an
    establishing shot, so the neighbouring speaker's angle is held instead (the shot is changed in
    place and a warning says so). Every other gap is refused.
    """
    pieces: list[dict] = []
    warnings: list[str] = []
    for k, shot in enumerate(shots):
        try:
            pieces_k, warn_k = _shot_pieces(view, shot, fps, start_frame)
        except SwitchRefused as err:
            held = _held_neighbour(shots, k)
            if err.code != "ANGLE_GAP" or held is None:
                raise
            warnings.append(_hold(shot, held, fps))
            pieces_k, warn_k = _shot_pieces(view, shot, fps, start_frame)
        pieces += pieces_k
        warnings += warn_k
    return pieces, sorted(set(warnings))


def _hold(shot: dict, held: dict, fps: float) -> str:
    """Give the opening or closing wide ``shot`` the neighbour's angle (in place); the warning to show."""
    text = (
        f"{shot['reason']} at {_tc(shot['start_frame'], fps)}: the wide has no media there, "
        f"V{held['track']} ({held['speaker']}) is held instead"
    )
    shot.update(
        track=held["track"], speaker=held["speaker"], reason=f"{shot['reason']} unavailable: held"
    )
    return text


def _hold_wide_ends(view, shots, fps: float, start_frame: int) -> list[str]:
    """For markers: the same hold as the timeline build, so a marker never says 'V3 wide' over a gap."""
    warnings: list[str] = []
    for k, shot in enumerate(shots):
        held = _held_neighbour(shots, k)
        if held is None:
            continue
        try:
            _shot_pieces(view, shot, fps, start_frame)
        except SwitchRefused as err:
            if err.code != "ANGLE_GAP":
                raise
            warnings.append(_hold(shot, held, fps))
    return warnings


def _held_neighbour(shots, k: int) -> dict | None:
    """The speaker shot next to an opening or closing wide at index ``k``, else None."""
    shot = shots[k]
    if shot["speaker"] is not None:
        return None
    if shot["reason"].startswith("opening wide") and k + 1 < len(shots):
        other = shots[k + 1]
    elif shot["reason"].endswith("closing wide") and k > 0:
        other = shots[k - 1]
    else:
        return None
    return other if other["speaker"] is not None else None


def _shot_pieces(view, shot, fps: float, start_frame: int) -> tuple[list[dict], list[str]]:
    pieces: list[dict] = []
    warnings: list[str] = []
    seg = CutSegment(
        start_s=shot["start_frame"] / fps, end_s=shot["end_frame"] / fps, reason=shot["reason"]
    )
    label = f"V{shot['track']}"
    try:
        parts = resolve_segments(view, [seg], video_track=shot["track"])
    except ValueError as exc:
        _refuse(
            f"{label} has no usable picture from {_tc(shot['start_frame'], fps)} to "
            f"{_tc(shot['end_frame'], fps)} ({exc}); the plan shows {shot['speaker'] or 'the wide'} there",
            "ANGLE_GAP",
            "fill the gap on that track, or map the speaker to another angle",
        )
    a, b = start_frame + shot["start_frame"], start_frame + shot["end_frame"]
    _check_tiles(
        parts,
        a,
        b,
        label=label,
        strict=True,
        what=f"the plan shows {shot['speaker'] or 'the wide'} from {_tc(shot['start_frame'], fps)}",
        origin=start_frame,
        fps=fps,
    )
    for p in parts:
        warnings += [w for w in p.warnings if not w.startswith("skipped")]
        pieces.append(
            {
                "track": shot["track"],
                "media": "video",
                "source_item_id": p.source_item_id,
                "name": p.source_item_name,
                "start_frame": p.source_in_frame,
                "end_frame": p.source_out_frame,
                "offset": p.timeline_start_frame - start_frame,
                "frames": p.timeline_end_frame - p.timeline_start_frame,
            }
        )
    return pieces, warnings


def _audio_pieces(tl, audio_track: int, fps: float, start_frame: int, total_frames: int):
    """Source-range pieces for the whole programme on ``audio_track`` (gaps are warned, not refused)."""
    view = _StackView(tl, audio=True)
    seg = CutSegment(start_s=0.0, end_s=total_frames / fps, reason="programme audio")
    try:
        parts = resolve_segments(view, [seg], video_track=audio_track)
    except ValueError as exc:
        _refuse(
            f"audio track A{audio_track} has nothing to use as the programme audio ({exc})",
            "NO_PROGRAMME_AUDIO",
            "set audio_track to the track that holds the programme audio",
        )
    warnings = _check_tiles(
        parts,
        start_frame,
        start_frame + total_frames,
        label=f"A{audio_track}",
        strict=False,
        what="the programme audio has a hole",
        origin=start_frame,
        fps=fps,
    )
    pieces = [
        {
            "track": 1,
            "media": "audio",
            "source_item_id": p.source_item_id,
            "name": p.source_item_name,
            "start_frame": p.source_in_frame,
            "end_frame": p.source_out_frame,
            "offset": p.timeline_start_frame - start_frame,
            "frames": p.timeline_end_frame - p.timeline_start_frame,
        }
        for p in parts
    ]
    warnings += [w for p in parts for w in p.warnings if not w.startswith("skipped")]
    return pieces, sorted(set(warnings))


# ---------------------------------------------------------------------------
# Suggesting the mapping (reads, then local decoding)
# ---------------------------------------------------------------------------


def _level_work(view, turns, speakers, tracks, facts) -> list[dict]:
    """What to decode: for each speaker's longest turns and each angle, the source file and range."""
    from ..addressing import walk_clips

    _, _, pool = _boilerplate()
    clips = {str(c.GetUniqueId()): c for _, c in walk_clips(pool.GetRootFolder())}
    fps = facts["fps"]
    work: list[dict] = []
    for speaker in speakers:
        mine = sorted(
            (t for t in turns if t["speaker"] == speaker and t["end_s"] - t["start_s"] >= 1.0),
            key=lambda t: t["end_s"] - t["start_s"],
            reverse=True,
        )[:SUGGEST_TURNS]
        budget = SUGGEST_MAX_S
        for t in mine:
            if budget <= 0:
                break
            end = min(t["end_s"], t["start_s"] + SUGGEST_TURN_S, t["start_s"] + budget)
            budget -= end - t["start_s"]
            seg = CutSegment(start_s=t["start_s"], end_s=end, reason=speaker)
            for track in tracks:
                try:
                    parts = resolve_segments(view, [seg], video_track=track)
                except ValueError:
                    continue
                for p in parts:
                    clip = clips.get(str(p.source_item_id))
                    path = compat.get_clip_property(clip, "File Path") if clip else None
                    if not path:
                        continue
                    sfps = _source_fps(clip, fallback=fps)
                    work.append(
                        {
                            "speaker": speaker,
                            "track": track,
                            "path": path,
                            "in_s": p.source_in_frame / sfps,
                            "out_s": p.source_out_frame / sfps,
                        }
                    )
    return work


def _measure_levels(work: list[dict]) -> dict[str, dict[int, float]]:
    """``{speaker: {track: mean dBFS}}`` of each angle's own audio during the speaker's turns."""
    energy: dict[tuple[str, int], list[float]] = {}
    with tempfile.TemporaryDirectory(prefix="cm-switch-") as tmp:
        for i, w in enumerate(work):
            wav = Path(tmp) / f"{i}.wav"
            try:
                ffmpeg_audio.extract_range_wav(
                    w["path"], w["in_s"], w["out_s"], wav, 16000, 1, what="speaker level read"
                )
                db = take_audio.measure_wav(wav)["rms_dbfs"]
            except (RuntimeError, ValueError, OSError):
                continue
            weight = w["out_s"] - w["in_s"]
            acc = energy.setdefault((w["speaker"], w["track"]), [0.0, 0.0])
            acc[0] += weight * 10 ** (db / 10)
            acc[1] += weight
    levels: dict[str, dict[int, float]] = {}
    for (speaker, track), (power, weight) in energy.items():
        if weight > 0 and power > 0:
            levels.setdefault(speaker, {})[track] = round(10 * math.log10(power / weight), 1)
    return levels


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def _unique_name(project, base: str) -> str:
    existing = {t.GetName() for t in addressing.list_timelines(project)}
    n = 1
    while f"{base} - speaker cut {n}" in existing:
        n += 1
    return f"{base} - speaker cut {n}"


def _verify_placed(new_tl, expected: list[dict], new_start: int) -> dict:
    """Read the new timeline back and compare every planned piece with what Resolve placed."""
    snap = placement.snapshot_timeline(new_tl)
    rows = [r for r in snap["items"] if r["kind"] != "transition"]
    used: set[int] = set()
    mismatches: list[dict] = []
    for e in expected:
        kind = e["media"]
        want = (e["offset"], e["offset"] + e["frames"])
        found = None
        for i, r in enumerate(rows):
            if i in used or r["track_type"] != kind or r["track_index"] != 1:
                continue
            same_place = r["start_relative"] == want[0]
            same_end = abs((r["end_relative"] or 0) - want[1]) <= 1  # a mixed-rate floor
            if same_place and same_end and r["media_pool_id"] in (None, e["source_item_id"]):
                found = i
                break
        if found is None:
            mismatches.append({"want": [kind, 1, *want, e["name"]]})
        else:
            used.add(found)
    return {
        "planned": len(expected),
        "placed": len(rows),
        "matched": len(used),
        "mismatches": mismatches[:10],
        "unplanned": len(rows) - len(used),
    }


def _snapshot(resolve, project, run_id: str) -> dict:
    """The project snapshot taken before anything is written (a markers call writes too)."""
    try:
        return snapshot_project(resolve, project, label=f"pre_speaker_switch_{run_id or 'run'}")
    except SnapshotUnavailable as exc:
        _refuse(str(exc), "SNAPSHOT_UNAVAILABLE", exc.remediation)
    raise AssertionError("unreachable")  # _refuse always raises


def _check_run_matches(run: dict, facts: dict, stack, ignore: bool, notes: list[str]) -> int:
    """Refuse a run that was not prepared on this stack; returns how many words fall past its end.

    The run's timeline id, source fingerprint and duration (within a frame, or the 0.1 s the digest
    rounds to) must match the stack, because its word times are trusted frame for frame.
    ``ignore`` turns the refusal into a note.
    """
    fps, total_s = facts["fps"], facts["total_frames"] / facts["fps"]
    problems: list[str] = []
    if run.get("source_timeline_id") and run["source_timeline_id"] != facts["id"]:
        problems.append(
            f"it was prepared on another timeline ({run.get('timeline_name')!r}, id "
            f"{run['source_timeline_id']}), this is {facts['name']!r} ({facts['id']})"
        )
    if run.get("source_fingerprint"):
        live = source_fingerprint(stack)
        if live != run["source_fingerprint"]:
            problems.append(
                f"the timeline changed since it was prepared (fingerprint {run['source_fingerprint']} "
                f"then, {live} now)"
            )
    prepared_s = ((run.get("chat") or {}).get("digest") or {}).get("duration_s")
    if prepared_s is not None and abs(float(prepared_s) - total_s) > max(1.0 / fps, 0.051):
        problems.append(
            f"it was prepared on {float(prepared_s):.2f} s of timeline, this stack is {total_s:.2f} s"
        )
    words = run.get("transcript") or []
    outside = sum(1 for w in words if float(w.get("end_time", 0.0)) > total_s + 1.0 / fps)
    if outside:
        problems.append(f"{outside} of its {len(words)} words fall after the end of this stack")
    if problems and not ignore:
        _refuse(
            "the speaker labels were not made from this timeline: " + "; ".join(problems),
            "RUN_TIMELINE_MISMATCH",
            "run cutmaster_cut_prepare on this stack and use its run_id, or pass "
            "ignore_run_mismatch=True if you know the word times still match",
        )
    notes.extend(f"run mismatch ignored: {p}" for p in problems)
    return outside


def _build_timeline(resolve, project, pool, stack, facts, v_pieces, a_pieces, run_id: str) -> dict:
    """Snapshot, then make the new timeline in the Cuts bin and place every piece in one append."""
    from ..cutmaster.chat.tools import _in_cuts_bin
    from ..cutmaster.core.execute import _discard_failed_build

    snap = _snapshot(resolve, project, run_id)
    before = source_fingerprint(stack)
    starting = project.GetCurrentTimeline()
    name = _unique_name(project, facts["name"])
    new_tl = None
    try:
        with _in_cuts_bin(pool) as cuts_bin:
            new_tl = pool.CreateEmptyTimeline(name)
            if not new_tl:
                raise WriteNotApplied(f"CreateEmptyTimeline({name!r}) returned None")
            readback.set_current_timeline_checked(project, new_tl)
            new_fps = addressing.timeline_frame_rate(new_tl)
            if new_fps is None or abs(new_fps - facts["fps"]) > 0.01:
                raise WriteNotApplied(
                    f"the new timeline runs at {new_fps} fps, the stack at {facts['fps']:g}; set "
                    "the project's timeline frame rate to match and call again",
                    code="FPS_MISMATCH",
                )
            new_start = addressing.timeline_start_frame(new_tl)
            segments = [
                {
                    "source_item_id": p["source_item_id"],
                    "start_frame": p["start_frame"],
                    "end_frame": p["end_frame"],
                    "track_index": 1,
                    "media_type": p["media"],
                    "record_frame": new_start + p["offset"],
                }
                for p in [*v_pieces, *a_pieces]
            ]
            build = resolve.GetVersionString()
            appended = append_subclips_with_ranges(
                project,
                pool,
                segments,
                timeline=new_tl,
                build=build if isinstance(build, str) else None,
            )
            if appended["errors"] or appended["appended"] == 0:
                raise WriteNotApplied(f"nothing was placed: {appended['errors']}")
            checked = _verify_placed(new_tl, [*v_pieces, *a_pieces], new_start)
            bin_name = f"Master/{cuts_bin.GetName()}" if cuts_bin is not None else None
    except Exception:
        if new_tl is not None:
            _discard_failed_build(project, pool, new_tl, starting)
        raise
    after = source_fingerprint(stack)
    result = {
        "timeline": {"name": name, "id": new_tl.GetUniqueId(), "bin": bin_name},
        "snapshot_path": snap["path"],
        "readback": checked,
        "source_unchanged": before == after,
        "warnings": sorted({re.sub(r"^row \d+: ", "", w) for w in appended["warnings"]}),
    }
    if before != after:
        # the new timeline stays (it is what was built); the stack is not what it was
        result["warning"] = (
            "THE STACK CHANGED WHILE THE CUT WAS BUILT (its fingerprint differs before and after): "
            "something else edited it; check it, and prepare the speaker labels again if it moved"
        )
        result["warnings"].insert(0, result["warning"])
    if checked["mismatches"] or checked["matched"] != checked["planned"]:
        err = WriteNotApplied(
            f"timeline {name!r} was built but {len(checked['mismatches'])} of {checked['planned']} "
            f"planned pieces do not match what Resolve placed: {_dumps(checked['mismatches'])}",
            code="PLAN_MISMATCH",
            remediation="look at the new timeline; delete it with cutmaster_delete_timelines and call again",
        )
        err.result = result
        raise err
    return result


def _marker_plan(tl, shots, wide_track: int | None) -> tuple[list[dict], list[dict], list[int]]:
    """``(plan, todo, skipped_frames)``: a marker per shot, those whose frame is free, and those that are not."""
    if len(shots) > MAX_MARKERS:
        raise InvalidAddress(
            f"{len(shots)} switches is over the {MAX_MARKERS} one call writes: raise min_shot_s"
        )
    plan = []
    for s in shots:
        color = TRACK_COLORS.get(s["track"], "Sand")
        _check_color(color)
        plan.append(
            {
                "frame": s["start_frame"],
                "color": color,
                "name": f"→ V{s['track']} · {s['speaker'] or ('wide' if s['track'] == wide_track else 'hold')}",
                "note": s["reason"],
            }
        )
    existing = _markers_of(tl)
    todo = [p for p in plan if p["frame"] not in existing]
    skipped = [p["frame"] for p in plan if p["frame"] in existing]
    return plan, todo, skipped


def _write_markers(tl, todo: list[dict], skipped: list[int]) -> dict:
    """Add the ``cm-switch`` markers of ``todo`` and read them back."""
    failed: list[int] = []

    def write():
        for p in todo:
            if not tl.AddMarker(p["frame"], p["color"], p["name"], p["note"], 1, MARKER_TAG):
                failed.append(p["frame"])

    def read():
        found = _markers_of(tl)
        return {p["frame"]: found[p["frame"]].get("color") for p in todo if p["frame"] in found}

    proof = readback.verify_by_readback(
        write, read, {p["frame"]: p["color"] for p in todo}, retries=2, interval=0.2
    )
    landed = proof["readback"] or {}
    missing = [p["frame"] for p in todo if landed.get(p["frame"]) != p["color"]]
    if missing:
        raise WriteNotApplied(
            f"{len(missing)} of {len(todo)} marker(s) did not read back: frames {missing} "
            f"(AddMarker refused {failed}); {len(todo) - len(missing)} landed. To remove the ones that "
            f"did, delete the timeline markers whose custom data is {MARKER_TAG!r} "
            "(cutmaster_delete_timeline_marker_by_custom_data)"
        )
    return {
        "added": len(todo),
        "skipped_existing": skipped,
        "verified": proof["verified"] is True or not todo,
        "first_frames": [p["frame"] for p in todo[:5]],
    }


# ---------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------


def _shot_rows(shots: list[dict], fps: float) -> list[list]:
    return [
        [
            round(s["start_frame"] / fps, 2),
            round(s["end_frame"] / fps, 2),
            s["track"],
            s["speaker"],
            s["reason"],
        ]
        for s in shots[:LIST_SHOTS]
    ]


def speaker_switch(
    *,
    timeline: str = "",
    run_id: str = "",
    angles: dict | None = None,
    wide_track: int | None = None,
    audio_track: int = 1,
    min_shot_s: float = 2.0,
    output: str = "timeline",
    model: str = MODEL_TRANSCRIPT,
    dry_run: bool = False,
    ignore_run_mismatch: bool = False,
    turns: list[dict] | None = None,
    speakers: list[str] | None = None,
    overlaps: list | None = None,
    extra: dict | None = None,
) -> dict:
    """The work behind ``cutmaster_speaker_switch``.

    ``turns``, ``speakers`` and ``overlaps`` come from a local diarizer when given (``overlaps`` is
    where it heard two people at once); otherwise from the prepared run, with the overlaps its
    word timings show.
    """
    run: dict = {}
    if turns is None or speakers is None:
        run, turns, speakers = _transcript_turns(run_id)
        if overlaps is None:
            overlaps = ST.overlaps_from_words(run.get("transcript") or [])
    matched = _match_angles(angles, speakers, wide_track) if angles else {}
    suggestion = not angles
    if suggestion and output == "markers":
        output = "timeline"  # the dry run is the same either way
    notes: list[str] = []

    with _held("cutmaster_speaker_switch"):
        resolve, project, pool = _boilerplate()
        with _timeline_scope(project, timeline, _READ) as stack:
            facts = _stack_facts(stack)
            fps, start, total_frames = facts["fps"], facts["start_frame"], facts["total_frames"]
            if total_frames <= 0:
                _refuse("the timeline is empty", "EMPTY_TIMELINE", "put the synced angles on it")
            outside = 0
            if run:
                outside = _check_run_matches(run, facts, stack, ignore_run_mismatch, notes)
            tracks = [t for t in facts["video_tracks"] if t != wide_track]
            if suggestion:
                if len(tracks) < 2:
                    _refuse(
                        f"the timeline has {len(facts['video_tracks'])} video track(s) with picture; a "
                        "stack needs one per camera",
                        "NOT_A_STACK",
                        "stack the synced angles on V1, V2, ... (cutmaster_auto_align_clips)",
                    )
                view = _StackView(stack)
                work = _level_work(view, turns, speakers, tracks, facts)
            else:
                work = []
                missing = [
                    t
                    for t in [*matched.values(), wide_track]
                    if t is not None and t not in facts["video_tracks"] and output == "timeline"
                ]
                if missing:
                    _refuse(
                        f"video track(s) {sorted(set(missing))} hold no picture on this timeline "
                        f"(tracks with picture: {sorted(facts['video_tracks'])})",
                        "EMPTY_ANGLE_TRACK",
                        "map the speakers to the tracks that hold the angles",
                    )

        if suggestion:
            with resolve_gate.released():
                levels = _measure_levels(work)
            if not levels:
                _refuse(
                    "no camera's own audio could be read during the speakers' turns",
                    "NO_ANGLE_AUDIO",
                    "give angles={'S1': 1, 'S2': 2} yourself, from looking at the cameras",
                )
            sug = ST.suggest_angles(levels)
            return {
                "levels_normalised_db": sug["levels_normalised_db"],
                "dry_run": True,
                "suggestion": True,
                "suggested_angles": sug["angles"],
                "margins_db": sug["margins_db"],
                "doubtful": sug["doubtful"],
                "levels_db": levels,
                "speakers": speakers,
                "stack": {"name": facts["name"], "id": facts["id"], "video_tracks": sorted(tracks)},
                "next": (
                    "confirm by looking (cutmaster_contact_sheet of a frame at each speaker's turn), "
                    "then call again with angles=<this mapping>; each camera's level is taken "
                    "relative to its own average over the speakers (a hotter camera does not win), "
                    "and a small margin_db means the cameras heard the speaker alike"
                ),
                "notes": notes,
                **(extra or {}),
            }

        total_s = total_frames / fps
        planned = ST.plan_switches(
            turns,
            matched,
            wide=wide_track,
            min_shot_s=float(min_shot_s),
            total_s=total_s,
            overlaps=overlaps,
        )
        if not planned:
            _refuse(
                "no speech to switch on: the speaker turns are empty",
                "NO_TURNS",
                "check that the run's words fall inside this timeline",
            )
        shots = ST.quantise_shots(planned, fps, total_frames)
        unmapped = sorted({t["speaker"] for t in turns} - set(matched))
        if unmapped:
            notes.append(f"{', '.join(unmapped)} have no angle: their turns hold the current shot")
        base = {
            "output": output,
            "stack": {"name": facts["name"], "id": facts["id"], "fps": fps},
            "angles": matched,
            "wide_track": wide_track,
            "shots_count": len(shots),
            "shots_columns": ["start_s", "end_s", "track", "speaker", "reason"],
            "shots": _shot_rows(shots, fps),
            "words_outside_stack": outside,
            "notes": notes,
            **(extra or {}),
        }

        if output == "markers":
            hold_warnings: list[str] = []
            if (
                wide_track in facts["video_tracks"]
            ):  # a stack: look before writing "wide" over a gap
                with _timeline_scope(project, timeline, _READ) as stack:
                    hold_warnings = _hold_wide_ends(_StackView(stack), shots, fps, start)
                base["shots"] = _shot_rows(shots, fps)
                base["warnings"] = hold_warnings
            if dry_run:
                return {**base, "dry_run": True}
            with _timeline_scope(project, timeline) as tl:
                _, todo, skipped = _marker_plan(tl, shots, wide_track)
                if dry_run:
                    return {
                        **base,
                        "dry_run": True,
                        "would_add": len(todo),
                        "skipped_existing": skipped,
                    }
                if not todo:  # a re-run: every frame holds its marker, nothing to protect
                    return {
                        **base,
                        "snapshot_path": None,
                        "added": 0,
                        "skipped_existing": skipped,
                        "verified": True,
                        "first_frames": [],
                    }
                snap = _snapshot(resolve, project, run_id)
                return {
                    **base,
                    "snapshot_path": snap["path"],
                    **_write_markers(tl, todo, skipped),
                }

        # output == "timeline": reads, then (unless dry) one build, in one scope
        with _timeline_scope(project, timeline, _READ) as stack:
            view = _StackView(stack)
            v_pieces, warnings = _video_pieces(view, shots, fps, start)
            a_pieces, a_warnings = _audio_pieces(stack, audio_track, fps, start, total_frames)
            warnings += a_warnings
            base["shots"] = _shot_rows(shots, fps)  # a held wide changes its shot
            base["pieces"] = {"video": len(v_pieces), "audio": len(a_pieces)}
            base["warnings"] = warnings
            if dry_run:
                return {**base, "dry_run": True}
            built = _build_timeline(
                resolve, project, pool, stack, facts, v_pieces, a_pieces, run_id
            )
        base["warnings"] = warnings + built.pop("warnings")
        return {**base, **built}


@mcp.tool
@safe_resolve_call
def cutmaster_speaker_switch(
    timeline: str = "",
    run_id: str = "",
    angles: dict[str, int] | None = None,
    wide_track: int | None = None,
    audio_track: int = 1,
    min_shot_s: float = 2.0,
    output: str = "timeline",
    model: str = "transcript",
    backend: str = "local",
    dry_run: bool = False,
    ignore_run_mismatch: bool = False,
) -> str:
    """Cut a synced multi-camera stack to whoever is speaking: a new timeline, or switch markers.

    Reads who speaks when from a ``cutmaster_cut_prepare`` run (``run_id``; Deepgram labels the
    speakers, or one microphone per track with ``audio_tracks=[1, 2]``) and the angles of the
    stack on ``timeline`` (V1 = camera A, V2 = camera B, V3 = a wide), and writes either

    * ``output="timeline"``: a NEW timeline named ``<stack> - speaker cut <n>`` in the ``Cuts``
      bin: one video track cut to the speaker over the programme audio of ``audio_track``,
      kept whole. The stack is never edited (its fingerprint is compared before and after; if it
      moved the result carries a top-level ``warning``), a project snapshot is written first, your
      current bin is put back, and every placed piece is read back and compared with the plan.
      **The new timeline is left as the current one** (your starting timeline is not put back, so
      you land on the cut; ``cutmaster_set_current_timeline`` goes back). Needs the angles to cover
      the programme (a gap on a mapped track is refused, naming the track and time; a gap in the
      wide on the opening or closing shot holds the neighbouring speaker's angle instead).
    * ``output="markers"``: one marker per switch on ``timeline`` named ``-> V2 · S2``, coloured by
      track (V1 Blue, V2 Green, V3 Yellow, V4 Pink), custom data ``cm-switch``, read back (a
      project snapshot first, as for the timeline); use it on a stack, or on the timeline of a
      multicam clip, to switch by hand in the multicam viewer.

    The run must have been prepared on this timeline: its timeline id, source fingerprint and
    duration are compared, and a mismatch is refused (``RUN_TIMELINE_MISMATCH``) unless
    ``ignore_run_mismatch`` is set; ``words_outside_stack`` says how many words fall past its end.

    ``angles`` omitted is a dry run that suggests the mapping from each camera's own audio during
    each speaker's turns (the closer microphone is louder, each camera taken relative to its own
    average over the speakers so a hotter camera does not win, cameras dealt out one to a speaker)
    and gives the margin in dB; confirm by looking before building. Rules (``cutmaster/analysis/speaker_turns.py``): cut 0.2 s before a
    new speaker's first word; a turn under 1.2 s ("yeah") does not switch; speakers overlapping by
    more than 0.4 s, a silence over 3 s, and the first and last ``min_shot_s`` go to
    ``wide_track`` (or hold the shot when none is given); a run of three or more short shots
    between speakers (a fast exchange) goes to the wide, or alternates no faster than
    ``min_shot_s``; a shot under ``min_shot_s`` joins its longer neighbour. **Overlap is only as
    good as the labels:** Deepgram labels one speaker per word, so cross-talk shows only where
    word timings overlap, and the local diarizer is asked for overlapping speech
    (``diarize_with_overlaps``); in most interviews the overlap rule will rarely fire. Each shot says why (``reason``). Resolve has no API to set a multicam angle,
    which is why the result is a flat timeline of ranges of the angles' own media.

    ``model="transcript"`` (default) uses the run's labels and sends nothing anywhere.
    ``model="pyannote-community-1"`` finds the turns locally instead (a job; needs
    ``pip install 'cutmaster-ai[diarize]'`` and the weights from ``cutmaster-ai models fetch
    pyannote-community-1``; licence CC-BY-4.0, attribution required, the result says so).

    Args:
        timeline: The synced stack (name or id); empty = the current timeline.
        run_id: The ``cutmaster_cut_prepare`` run whose transcript carries the speaker labels.
        angles: Speaker label to video track, such as ``{"S1": 1, "S2": 2}``; omit for a suggestion.
        wide_track: Video track of the wide shot, for cross-talk, long silences and the open and close.
        audio_track: Audio track kept whole as the programme audio of the new timeline.
        min_shot_s: No shot shorter than this many seconds.
        output: ``timeline`` or ``markers``.
        model: ``transcript`` or ``pyannote-community-1``.
        backend: ``local`` (the only one that runs).
        dry_run: Show the shots and what would be placed; write nothing.
        ignore_run_mismatch: Use the run's labels although its timeline, fingerprint or duration differs.
    """
    require_backend(backend)
    _check_params(
        output=output,
        model=model,
        min_shot_s=min_shot_s,
        audio_track=audio_track,
        wide_track=wide_track,
    )
    params = {
        "timeline": timeline,
        "run_id": run_id,
        "angles": angles,
        "wide_track": wide_track,
        "audio_track": audio_track,
        "min_shot_s": min_shot_s,
        "output": output,
        "model": model,
        "dry_run": dry_run,
        "ignore_run_mismatch": ignore_run_mismatch,
    }
    if model == MODEL_PYANNOTE:
        from ..utils import diarize

        diarize.require()
        job_id = jobs.start_job("speaker_switch", _diarize_job, params)
        return _dumps(
            {
                "job_id": job_id,
                "state": "running",
                "model": diarize.MODEL_ID,
                "licence": diarize.LICENCE,
                "licence_note": diarize.LICENCE_NOTE,
                "next": "poll cutmaster_job_status(job_id); its result is this tool's result",
            }
        )
    return _dumps(speaker_switch(**params))


def _diarize_job(params: dict) -> dict:
    """Job body for ``model='pyannote-community-1'``: the programme audio, the turns, then the switch."""
    from ..utils import diarize

    return diarize.run_switch_job(params, speaker_switch)
