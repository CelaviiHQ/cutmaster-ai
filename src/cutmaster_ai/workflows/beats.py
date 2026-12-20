"""Beat detection for cutting to music (L7-O-019).

``cutmaster_detect_beats`` reads a music file, media pool clip or timeline item and returns its
tempo, beat times, bar starts and a confidence, with the beats mapped to the timeline's marker
frames when the source is a timeline item. It writes nothing.

``cutmaster_mark_beats`` runs the same analysis on a timeline item and puts timeline markers on
the beats or the bar starts, then reads them back.

Why two tools and no ``markers=`` option on the analysis tool: a tool's safety class is fixed, and
a tool that sometimes writes cannot be classed read (safe mode ``readonly`` hides writes). The
write does not go through ``cutmaster_add_timeline_markers`` from the caller's side either: a
three minute track at 120 BPM is 360 rows to carry through the model's context, so the write tool
runs the analysis itself and writes server side with the same checks (colour, existing frame).

The analysis is ``utils/beat_this.py`` (Beat This!, MIT, the default once its weights are
downloaded with ``cutmaster-ai models fetch``; a tool never downloads) or ``utils/beats.py``
(librosa, ISC licence, no model weights, a choice and the fallback). Both read the samples that
ffmpeg decodes, so the MP3 encoder-delay shift applies to either. Resolve is read in
one scope first; decoding and analysis (seconds, and about 25 s on the first run of librosa after
an install while numba compiles) run after it with the Resolve call gate released, so other calls are not
held up (``CUTMASTER_GATE=1`` holds the gate for the body of a write tool otherwise). The write
takes the gate again. ``cutmaster_detect_beats`` holds the gate only around its Resolve reads, and
only when the gate is on.

Output names follow the music record the ad-production skill keeps (``tempo_bpm``, ``beats_s``,
``bar_starts_s``), in seconds of the source file, so that skill can read the result later.
"""

from __future__ import annotations

import contextlib
import json
import os

from .. import addressing, compat, readback, resolve_gate
from ..config import mcp
from ..cutmaster.media import ffmpeg_audio, source_resolver
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    WriteNotApplied,
    gate_default,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..tools import audio_qc
from ..tools.markers import DEFAULT_MARKER_NAME, _check_color, _markers_of
from ..tools.timeline_edit import _timeline_scope
from ..utils import beat_this, beats, model_backend, model_register
from ..utils import sections as song_sections

#: Written into every marker so the beats can be found, and removed, again.
MARKER_TAG = "cm-beat"
#: Written into every section marker (``cutmaster_mark_beats(which="sections")``).
SECTION_TAG = "cm-section"
#: A section marker moves up to this many frames forward past our own beat markers (a frame holds one marker).
SECTION_SHIFT_FRAMES = 3
_READ = ("GetMarkers", "GetStartFrame", "GetEndFrame", "GetSettings", "GetItemListInTrack")
_WHICH = ("beats", "downbeats", "sections")
_UNITS = ("auto", "seconds", "frames", "both")
#: Seconds of audio either side of the window that are analysed and then dropped.
PAD_S = 4.0
#: The longest span analysed in one call (about 150 MB of samples and minutes of work above it).
MAX_SPAN_S = 900.0
#: ``model`` choices: ``auto`` is Beat This! when it can run here, else librosa.
_MODELS = ("auto", "beat_this", "beat_this_dbn", "librosa")
#: A call refuses before decoding when its estimated run (load + span / speed) is over this many
#: seconds (MCP clients give up at 60). librosa's figures are measured: 45 s for 15 minutes.
MAX_RUN_S = 40.0
LIBRARY_X_REALTIME, LIBRARY_LOAD_S = 20.0, 2.0
LIBROSA_ID = "librosa-beats"
SECTIONS_ID = "ssm-sections"
#: The most markers one call writes (or lists in a dry run); ``every`` or a range brings it down.
MAX_MARKERS = 500
#: A section the window moves by less than this (a file end a few ms short of the decode) is not cut.
CLIP_TOL_S = 0.05


@contextlib.contextmanager
def _held(label: str):
    """Hold the Resolve call gate around Resolve reads when the gate is on (``CUTMASTER_GATE=1``)."""
    if gate_default():
        with resolve_gate.hold(label):
            yield
    else:
        yield


def _dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


def _locate(
    source: str, timeline: str, window_start_s: float | None, window_end_s: float | None
) -> dict:
    """What to analyse and how to place it: plain data, read from Resolve in one scope.

    ``kind`` is ``file`` (an absolute path), ``item`` (a timeline item: its visible source range,
    speed and place on the timeline) or ``clip`` (a media pool clip: the whole file or the window).
    A window is in seconds of the source file; on an item it is cut to what the item shows.
    """
    if not isinstance(source, str) or not source.strip():
        raise InvalidAddress(
            "source must be a timeline item id, a media pool clip id or a file path"
        )
    full = os.path.expanduser(source)
    if os.path.isabs(full):
        path = audio_qc.clean_path(full, "source")
        return _window(
            {"kind": "file", "id": None, "name": os.path.basename(path), "path": path},
            window_start_s,
            window_end_s,
        )

    with _held("cutmaster_detect_beats"):
        _, project, mp = _boilerplate()
        with _timeline_scope(project, timeline, _READ) as tl:
            item = None
            with contextlib.suppress(AddressNotFound):
                item = addressing.resolve_item(tl, source)
            if item is not None:
                loc = _locate_item(project, tl, item)
                return _cut_window(loc, window_start_s, window_end_s)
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
                f"the media file for {clip.GetName()!r} is not on disk ({path or 'no path'}); "
                "relink it"
            )
        return _window(
            {
                "kind": "clip",
                "id": clip.GetUniqueId(),
                "name": clip.GetName(),
                "path": path,
                "frame_rate": _float(props.get("FPS")),
            },
            window_start_s,
            window_end_s,
        )


def _float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _check_window(start: float | None, end: float | None) -> None:
    if start is not None and start < 0:
        raise InvalidAddress("window_start_s must be 0 or more")
    if end is not None and end <= (start or 0.0):
        raise InvalidAddress("window_end_s must be after window_start_s")


def _window(loc: dict, start: float | None, end: float | None) -> dict:
    _check_window(start, end)
    loc["in_s"] = float(start or 0.0)
    loc["out_s"] = float(end) if end is not None else None
    loc["speed"] = 1.0
    return loc


def _cut_window(loc: dict, start: float | None, end: float | None) -> dict:
    """Limit the part of an item that is analysed to source seconds ``[start, end)``."""
    _check_window(start, end)
    if start is None and end is None:
        return loc
    lo = max(loc["in_s"], start or 0.0)
    hi = min(loc["out_s"], end if end is not None else loc["out_s"])
    if hi - lo < 2.0:
        raise InvalidAddress(
            f"the window leaves under two seconds of what item {loc['name']!r} shows "
            f"(source {loc['in_s']:.2f} to {loc['out_s']:.2f} s)"
        )
    loc["win_in"], loc["win_out"] = lo, hi
    return loc


def _locate_item(project, tl, item) -> dict:
    fps = addressing.timeline_frame_rate(tl)
    if not fps:
        raise InvalidAddress("the timeline frame rate is unreadable")
    pool = item.GetMediaPoolItem()
    if pool is None:
        raise InvalidAddress(
            f"item {item.GetName()!r} has no media pool clip (a generator, title or gap has no "
            "audio file)"
        )
    segments = source_resolver.resolve_item_to_segments(project, item, outer_fps=float(fps))
    speed = 1.0
    if segments:
        segments, speed, why = ffmpeg_audio.apply_item_speed(item, pool, segments)
        if why:
            raise InvalidAddress(f"item {item.GetName()!r} cannot be mapped: {why}")
    if len(segments) != 1:
        raise InvalidAddress(
            f"item {item.GetName()!r} does not resolve to one source file "
            f"({len(segments)} found); a nested timeline needs its inner clip analysed instead"
        )
    seg = segments[0]
    tl_start = addressing.timeline_start_frame(tl)
    return {
        "kind": "item",
        "id": item.GetUniqueId(),
        "name": item.GetName(),
        "path": str(seg.path),
        "in_s": float(seg.in_s),
        "out_s": float(seg.out_s),
        "speed": float(speed),
        "frame_rate": float(fps),
        "item_start_frame": int(item.GetStart()) - tl_start,
        "item_end_frame": int(item.GetEnd()) - tl_start,
        "source_start_frame": int(item.GetSourceStartFrame() or 0),
        "timeline": tl.GetName(),
        "timeline_id": tl.GetUniqueId(),
        "timeline_start_frame": tl_start,
    }


# ---------------------------------------------------------------------------
# Analysis and mapping
# ---------------------------------------------------------------------------


def _choose_engine(model: str) -> tuple[str, list[str]]:
    """``(engine, notes)``: ``beat_this``, ``beat_this_dbn`` or ``librosa`` for a ``model`` argument.

    Refuses before anything is decoded: an unknown name, a chosen model that cannot run (the
    weights are not downloaded: ``BEATS_MODEL_MISSING``; torch or madmom missing). ``auto`` falls
    back to librosa and says why. The weights are never downloaded here.
    """
    if model not in _MODELS:
        raise InvalidAddress(f"model must be one of {_MODELS}")
    if model == "librosa":
        return "librosa", []
    if model == "auto":
        st = beat_this.status(verify=True)  # a file that is not the pinned one is not used
        if st["available"]:
            return "beat_this", []
        return "librosa", [
            f"Beat This! was not used ({st['reason']}), so librosa tracked the beats and its bar "
            "starts are a heuristic"
        ]
    beat_this.require(dbn=model == "beat_this_dbn")
    return model, []


def _require_for(model: str) -> tuple[str, list[str]]:
    """``_choose_engine`` plus the packages that engine needs: librosa only for the librosa engine."""
    engine, notes = _choose_engine(model)
    if engine == "librosa":
        beats.require()
    else:
        beats.require_decode()
    return engine, notes


def _check_section_model(section_model: str, needed: bool = True) -> None:
    """Refuse an unknown ``section_model``, and All-In-One, which has no local run: before anything is decoded.

    Checked even when sections are not asked for (a value that is ignored silently hides a typo);
    ``needed`` says the packages for sections are required too.
    """
    if section_model not in song_sections.METHODS:
        raise InvalidAddress(f"section_model must be one of {song_sections.METHODS}")
    if section_model == "allin1":
        raise model_backend.BackendUnavailable(
            "section_model='allin1' is not available: it runs only on Replicate, which has no "
            "backend yet, and it does not install locally. Use section_model='ssm' (the default; "
            "local, no weights). For information: "
            f"{song_sections.ALLIN1_REPLICATE.split(':')[0]}, licence {song_sections.ALLIN1_LICENCE}, "
            "about $0.05 a song, third-party community code",
            remediation="Use section_model='ssm' (the default; local, no weights).",
        )
    if needed:
        song_sections.require()


def _guard_run_time(engine: str, span_s: float, with_sections: bool = False) -> None:
    """Refuse a span the engine could not finish inside a client's timeout (the tools are synchronous).

    The speeds are the register's, measured on an Apple M4 Pro, scaled down for a machine with fewer
    cores; the start-up is added (librosa: its numba compile on the first run after an install;
    Beat This!: reading the model and, the first time, importing torch).
    """
    if engine == "librosa":
        speed = LIBRARY_X_REALTIME * beats.machine_scale(0.25)
        load = LIBRARY_LOAD_S + beats.cold_start_s()
    else:
        speed, load = beat_this.x_realtime(), beat_this.load_seconds()
    estimate = span_s / speed + load
    if with_sections:  # the sections' constant-Q transform, and numba's compile on a first run
        sec_speed = song_sections.x_realtime()
        # the librosa engine's start-up already counts that compile: a second one is not paid
        sec_load = 0.0 if engine == "librosa" else song_sections.cold_start_s()
        estimate += span_s / sec_speed + sec_load
    if estimate > MAX_RUN_S:
        longest = max(0.0, (MAX_RUN_S - load) * speed)
        if with_sections:
            longest = max(0.0, (MAX_RUN_S - load - sec_load) / (1 / speed + 1 / sec_speed))
        raise InvalidAddress(
            f"{span_s:.0f} s of audio would take about {estimate:.0f} s with {engine} on this "
            f"machine, over the {MAX_RUN_S:.0f} s one call may take: narrow the window to about "
            f"{longest:.0f} s (window_start_s and window_end_s, or from_s and to_s for "
            "cutmaster_mark_beats)"
            + (
                ", or use model='beat_this'"
                if engine == "librosa" and beat_this.status()["available"]
                else ""
            )
            + (
                "; the first librosa run after an install also compiles its numba code (about "
                f"{beats.COLD_COMPILE_S:.0f} s), which a shorter window pays once"
                if engine == "librosa" and beats.cold_start_s()
                else ""
            )
        )


def _model_fields(analysis: dict) -> dict:
    """The model a result names; the librosa path also keeps ``library`` (the music record reads it)."""
    out = {"model": analysis["model"]}
    if analysis["model"]["id"] == LIBROSA_ID:
        out["library"] = beats.LIBRARY
    return out


def _analyse(
    loc: dict,
    *,
    beats_per_bar: int | None,
    bpm_hint: float | None,
    min_bpm: float,
    max_bpm: float,
    downbeat_at_s: float | None,
    model: str = "auto",
    sections: bool = False,
) -> dict:
    """Decode the located window and analyse it; times come back in seconds of the source file.

    With ``sections`` the song's sections are found on the same decoded samples and mapped through
    the same ``shift`` (the MP3 encoder-delay correction applies once, to beats and sections alike).
    """
    engine, engine_notes = _require_for(model)
    info = audio_qc.probe_media(loc["path"])
    duration = info.get("duration_seconds")
    # Times here are Resolve's: for a timeline item or a clip, Resolve plays an MP3 that carries
    # encoder delay later than ffmpeg decodes it (``playback_offset``), so the decode window
    # moves earlier by that and the beats found move later. A bare file is in ffmpeg's time.
    probe = beats.playback_offset(loc["path"])
    offset = probe["offset_s"] if loc["kind"] != "file" else 0.0
    if duration:
        duration = float(duration) + offset
    start = loc.get("win_in", loc["in_s"])
    end = loc.get("win_out", loc["out_s"])
    if end is None:
        end = duration
    if duration and end is not None:
        end = min(end, duration)
    if end is not None and end - start < 2.0:
        raise InvalidAddress(f"the window ({start:g} to {end:g} s) is under two seconds")
    if end is None or end - start > MAX_SPAN_S:
        raise InvalidAddress(
            f"the span to analyse is {'unknown' if end is None else f'{end - start:.0f} s'}, over "
            f"the {MAX_SPAN_S:.0f} s limit of one call: give window_start_s and window_end_s "
            "(cutmaster_detect_beats) or from_s and to_s (cutmaster_mark_beats) for a part of it"
        )
    _guard_run_time(engine, end - start, sections)
    # Four seconds of music either side (where the file has it) keep the tracker's start-up and
    # tail out of the part asked for: measured on a 30 s excerpt, the first beats were off by up
    # to 0.24 s without it and within 5 ms with it.
    lead = min(PAD_S, start)
    tail = 0.0 if duration is None else max(0.0, min(PAD_S, duration - end))
    decode_start = max(0.0, start - lead - offset)
    shift = decode_start + offset  # Resolve time of the first decoded sample
    samples = beats.decode_mono(loc["path"], decode_start, (end + tail - offset) - decode_start)
    anchor = None if downbeat_at_s is None else float(downbeat_at_s) - shift
    if engine == "librosa":
        result = beats.analyse(
            samples,
            beats_per_bar=beats_per_bar or beats.DEFAULT_BEATS_PER_BAR,
            bpm_hint=bpm_hint,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            downbeat_at_s=anchor,
        )
        result["model"] = {
            "id": LIBROSA_ID,
            "label": "librosa beat tracker",
            "licence": beats.LIBRARY["licence"],
            "postprocessing": "tempo-curve tracking; bar starts by heuristic",
            "weights_sha256": None,
        }
    else:
        result = beat_this.analyse(
            samples,
            beats_per_bar=beats_per_bar,
            bpm_hint=bpm_hint,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            downbeat_at_s=anchor,
            dbn=engine == "beat_this_dbn",
        )
    result["notes"] = [*engine_notes, *result["notes"]]
    found = None
    if sections:  # in decode time, before the shift and the window are applied
        found = song_sections.segment(
            samples,
            beats.SAMPLE_RATE,
            result["bar_starts_s"],
            result["beats_s"],
            beats_per_bar=result["beats_per_bar"],
        )

    def keep(times):
        return [round(t + shift, 4) for t in times if start <= t + shift < end]

    result["beats_s"] = keep(result["beats_s"])
    result["bar_starts_s"] = keep(result["bar_starts_s"])
    if found is not None:
        result["sections"] = _place_sections(
            found,
            shift,
            start,
            end,
            result["bar_starts_s"],
            f"{engine}:{result['downbeat_source']}",
        )
        result["notes"].extend(found["notes"])
        src = result["sections"]["bars_source"]
        if src.startswith("librosa:") or src.endswith(":heuristic"):
            result["notes"].append(_SECTION_BAR_WARNING)
    if probe["note"] and loc["kind"] != "file":
        result["notes"].append(probe["note"])
    elif probe["offset_s"]:
        result["notes"].append(
            f"this MP3 carries encoder delay: these are ffmpeg's times for the file; Resolve "
            f"plays it {probe['offset_s'] * 1000:.1f} ms later (a timeline item or clip result "
            "includes that)"
        )
    result["resolve_offset_s"] = round(offset, 5)
    segments = []
    for seg in result["tempo_segments"]:
        a, b = max(seg["start_s"] + shift, start), min(seg["end_s"] + shift, end)
        if b > a:
            count = sum(1 for t in result["beats_s"] if a <= t <= b)
            segments.append({**seg, "start_s": round(a, 3), "end_s": round(b, 3), "beats": count})
    result["tempo_segments"] = segments
    result["steady"] = len(segments) <= 1
    result["window"] = {"start_s": round(start, 3), "end_s": round(end, 3)}
    return result


def _place_sections(found: dict, shift: float, start: float, end: float, bars, source: str) -> dict:
    """Sections in source seconds of the file (Resolve's time): shifted like the beats and cut to the window.

    A section that the window cuts keeps its letter and loses the bars outside; a part under half a
    bar at an edge of the window is joined to its neighbour, so no section starts in the pad. Bars
    are recounted for every section that was cut or joined, and the roles are guessed again for
    what is left (an intro only where the window starts with the song, an outro where it ends with it).
    """
    gaps = [b - a for a, b in zip(bars, bars[1:], strict=False)]
    # the bars of the result: the regrouped ones (several short tracker bars) when the method joined them
    bar_s = found.get("bar_s") or (sorted(gaps)[len(gaps) // 2] if gaps else None)

    def recount(row: dict) -> None:
        if bar_s:
            row["bars"] = max(1, round((row["end_s"] - row["start_s"]) / bar_s))

    rows = []
    for sec in found["sections"]:
        a, b = sec["start_s"] + shift, sec["end_s"] + shift
        lo, hi = max(a, start), min(b, end)
        if hi - lo <= 0:
            continue
        row = {**sec, "start_s": round(lo, 3), "end_s": round(hi, 3)}
        if lo > a + CLIP_TOL_S or hi < b - CLIP_TOL_S:
            recount(row)
        rows.append((row, bar_s is not None and (hi - lo) < 0.5 * bar_s))
    if len(rows) > 1 and rows[0][1]:
        rows[1][0]["start_s"] = rows[0][0]["start_s"]
        recount(rows[1][0])
        rows.pop(0)
    if len(rows) > 1 and rows[-1][1]:
        rows[-2][0]["end_s"] = rows[-1][0]["end_s"]
        recount(rows[-2][0])
        rows.pop()
    out = [r for r, _ in rows]
    for row in out:
        row["repeat"] = sum(1 for o in out if o["letter"] == row["letter"])
    raw = found["sections"]
    song_sections.guess_roles(
        out,
        at_start=bool(raw) and start <= raw[0]["start_s"] + shift + CLIP_TOL_S,
        at_end=bool(raw) and end >= raw[-1]["end_s"] + shift - CLIP_TOL_S,
        repeats_strong=found.get("repeat_strong", True),
    )
    return {
        "sections": out,
        "k": found["k"],
        "method": found["method"],
        "bars_source": source if found["bars_from"] == "bar_starts" else "beats_every_nth",
        "role_source": found["role_source"],
        "bar_s": bar_s,
        "repeat_score": found.get("repeat_score"),
    }


def _section_frames(sections_: list[dict], loc: dict) -> list[dict]:
    """The sections with ``start_frame`` and ``end_frame`` (timeline-relative marker frames), cut to the item."""

    def frame_at(t: float) -> int:
        f = loc["item_start_frame"] + round((t - loc["in_s"]) / loc["speed"] * loc["frame_rate"])
        return min(max(f, loc["item_start_frame"]), loc["item_end_frame"])

    out = []
    for sec in sections_:
        first = frame_at(sec["start_s"])
        if first >= loc["item_end_frame"]:
            continue
        out.append(
            {
                **sec,
                "start_frame": first,
                "end_frame": min(max(frame_at(sec["end_s"]), first + 1), loc["item_end_frame"]),
            }
        )
    return out


def _plan_section_writes(
    plan: list[dict], existing: dict, note: str
) -> tuple[list, list, list, list]:
    """``(todo, skipped, moved, replaced)``: what to write for section markers and why not the rest.

    A marker of ours (``cm-section``) that overlaps a planned one is replaced when its extent
    differs (a truncated marker from an earlier ranged run, an overlap from a partial run) and
    left when it already covers the planned extent (``skipped`` says so). Where one of our beat
    markers (``cm-beat``) holds a section's first frame, the marker goes on the first free frame
    up to ``SECTION_SHIFT_FRAMES`` later, ends where the section does, and is listed in ``moved``;
    anything else on the frame (a marker of someone else's) is left alone and ``skipped`` says why.
    ``skipped`` rows are ``{"frame", "reason"}``; ``replaced`` lists the frames to delete first.
    """

    def length(marker: dict) -> int:
        return int(marker.get("duration") or 1)

    ours = {f: m for f, m in existing.items() if m.get("customData") == SECTION_TAG}
    occupied = set(existing)
    todo, skipped, moved, replaced = [], [], [], []
    for p in plan:
        first, end = p["frame"], p["frame"] + p["duration"]
        over = {
            g: length(m)
            for g, m in ours.items()
            if g < end and g + length(m) > first and g not in replaced
        }
        # the same marker, or the one an earlier run wrote a few frames late past a beat marker
        same = [
            g
            for g, n in over.items()
            if first <= g <= first + SECTION_SHIFT_FRAMES and g + n == end
        ]
        covering = [g for g, n in over.items() if g <= first and g + n >= end]
        if same:
            skipped.append(
                {
                    "frame": first,
                    "reason": "a section marker with this start and length is already there",
                }
            )
            continue
        if covering:
            skipped.append(
                {
                    "frame": first,
                    "reason": f"inside the section marker that starts at frame {covering[0]}",
                }
            )
            continue
        for g in over:  # ours, and different: replaced
            replaced.append(g)
            occupied.discard(g)
        frame = first
        if frame in occupied:
            holder = existing.get(frame, {})
            if holder.get("customData") != MARKER_TAG:
                skipped.append(
                    {"frame": first, "reason": "a marker that is not ours holds the frame"}
                )
                continue
            free = next(
                (
                    f
                    for f in range(first + 1, min(first + SECTION_SHIFT_FRAMES, end - 1) + 1)
                    if f not in occupied
                ),
                None,
            )
            if free is None:
                skipped.append(
                    {
                        "frame": first,
                        "reason": f"beat markers hold its first {SECTION_SHIFT_FRAMES + 1} frames",
                    }
                )
                continue
            frame = free
            moved.append([first, frame])
        occupied.add(frame)
        row = {**p, "frame": frame, "duration": end - frame}
        if frame != first:
            row["note"] = (
                f"{note}; {frame - first} frame(s) after the section start, a beat marker is there"
            )
        todo.append(row)
    return todo, skipped, moved, replaced


def _section_row(p: dict) -> dict:
    """A planned section marker in named fields, for the caller to read."""
    return {
        "frame": p["frame"],
        "duration": p["duration"],
        "letter": p["letter"],
        "role": p["role"],
        "start_s": p["start_s"],
        "bars": p["bars"],
        "name": p["name"],
    }


def _role_label(sec: dict, info: dict) -> str:
    """The role a marker shows: ``chorus?`` while it is a guess, ``part`` where there is none."""
    role = sec.get("role_guess")
    if not role:
        return "part"
    return role + ("?" if info["role_source"] == "heuristic" and role != "silence" else "")


def _section_model_fields() -> dict:
    spec = model_register.get_model(SECTIONS_ID)
    return {"id": spec.id, "label": spec.label, "licence": spec.licence}


def place(times_s, loc: dict) -> tuple[list[tuple[float, int]], int, int]:
    """``(rows, collapsed, at_edge)``: ``(source second, timeline-relative marker frame)`` rows.

    A time is shown when it lies in the analysed part of the item's source range. The place on the
    timeline is the item's start plus the time into the source range divided by the item's speed,
    rounded to the nearest frame (marker frames are relative to the timeline start, so a timeline
    that starts at 01:00:00:00 needs no extra offset). Two times that round to one frame keep the
    first (``collapsed`` counts the others); a time that rounds past either end of the item is
    dropped (``at_edge``).
    """
    fps = loc["frame_rate"]
    lo = loc.get("win_in", loc["in_s"])
    hi = loc.get("win_out", loc["out_s"])
    rows: list[tuple[float, int]] = []
    seen: set[int] = set()
    collapsed = at_edge = 0
    for t in times_s:
        if t < lo or t >= hi:
            continue
        frame = loc["item_start_frame"] + round((t - loc["in_s"]) / loc["speed"] * fps)
        if frame < loc["item_start_frame"] or frame >= loc["item_end_frame"]:
            at_edge += 1
        elif frame in seen:
            collapsed += 1
        else:
            seen.add(frame)
            rows.append((t, frame))
    return rows, collapsed, at_edge


def to_timeline_frames(times_s, loc: dict) -> list[tuple[float, int]]:
    """The rows of :func:`place`."""
    return place(times_s, loc)[0]


def _report(loc: dict, analysis: dict, units: str) -> dict:
    out = {
        "source": {k: loc.get(k) for k in ("kind", "id", "name", "path")},
        **_model_fields(analysis),
        "tempo_bpm": analysis["tempo_bpm"],
        "tempo_alternatives": analysis["tempo_alternatives"],
        "steady": analysis["steady"],
        "tempo_segments": analysis["tempo_segments"],
        "confidence": analysis["confidence"],
        "confidence_parts": analysis["confidence_parts"],
        "beats_per_bar": analysis["beats_per_bar"],
        "downbeat_source": analysis["downbeat_source"],
        "downbeat_confidence": analysis["downbeat_confidence"],
        "window": analysis["window"],
        "resolve_offset_s": analysis["resolve_offset_s"],
        "beat_count": len(analysis["beats_s"]),
        "bar_count": len(analysis["bar_starts_s"]),
        "notes": list(analysis["notes"]),
    }
    if analysis["downbeat_source"] == "heuristic" and analysis["model"]["id"] == LIBROSA_ID:
        out["notes"].append(_BAR_WARNING)
    if "sections" in analysis:
        found = analysis["sections"]
        if loc["kind"] == "item":
            out["sections"] = _section_frames(found["sections"], loc)
        elif loc.get("frame_rate"):  # a clip: frames from the start of the file, like beat_frames
            rate = loc["frame_rate"]
            out["sections"] = [
                {
                    **s,
                    "start_frame": round(s["start_s"] * rate),
                    "end_frame": round(s["end_s"] * rate),
                }
                for s in found["sections"]
            ]
        else:
            out["sections"] = found["sections"]
        out["section_method"] = found["method"]
        out["section_model"] = _section_model_fields()
        out["bars_source"] = found["bars_source"]
        out["role_source"] = found["role_source"]
        out["repeat_score"] = found.get("repeat_score")
    frames = None
    if loc["kind"] == "item":
        beat_rows, collapsed, edge = place(analysis["beats_s"], loc)
        bar_rows, _, _ = place(analysis["bar_starts_s"], loc)
        out["item"] = {
            "timeline": loc["timeline"],
            "start_frame": loc["item_start_frame"],
            "end_frame": loc["item_end_frame"],
            "source_in_s": round(loc["in_s"], 4),
            "source_out_s": round(loc["out_s"], 4),
            "speed": loc["speed"],
            "frame_rate": loc["frame_rate"],
            "frame_space": "timeline-relative (0 = first frame of the timeline, as markers use)",
        }
        if collapsed or edge:
            out["beats_dropped"] = {"same_frame": collapsed, "at_item_edge": edge}
        frames = ([f for _, f in beat_rows], [f for _, f in bar_rows])
    elif loc.get("frame_rate"):
        rate = loc["frame_rate"]
        out["frame_rate"] = rate
        frames = (
            [round(t * rate) for t in analysis["beats_s"]],
            [round(t * rate) for t in analysis["bar_starts_s"]],
        )
        out["frame_space"] = "frames from the start of the file at frame_rate"
    want = units
    if want == "auto":
        want = "frames" if loc["kind"] == "item" else "seconds"
    if want in ("frames", "both"):
        if frames is None:
            raise InvalidAddress(
                "units='frames' needs a frame rate: a bare file has none (use a media pool "
                "clip or a timeline item, or ask for seconds)"
            )
        out["beat_frames"], out["bar_start_frames"] = frames
    if want in ("seconds", "both"):
        out["beats_s"] = analysis["beats_s"]
        out["bar_starts_s"] = analysis["bar_starts_s"]
    out["units"] = want
    return out


_SECTION_BAR_WARNING = (
    "the bars these sections sit on are a heuristic (bars_source says whose): the bar phase may be "
    "off, which moves every section start by a beat or more; check one by ear or use model='beat_this'"
)
_BAR_WARNING = (
    "bar starts are a heuristic (librosa has no downbeat tracker; one real track came out one "
    "beat off); check one by ear or pin it with downbeat_at_s"
)


def detect_beats(
    source: str,
    *,
    timeline: str = "",
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    beats_per_bar: int | None = None,
    bpm_hint: float | None = None,
    min_bpm: float = beats.DEFAULT_MIN_BPM,
    max_bpm: float = beats.DEFAULT_MAX_BPM,
    downbeat_at_s: float | None = None,
    units: str = "auto",
    model: str = "auto",
    sections: bool = False,
    section_model: str = "ssm",
    sections_only: bool = False,
) -> dict:
    if units not in _UNITS:
        raise InvalidAddress(f"units must be one of {_UNITS}")
    sections = sections or sections_only
    _check_section_model(section_model, sections)
    _require_for(model)  # before Resolve is read or anything decoded
    loc = _locate(source, timeline, window_start_s, window_end_s)
    analysis = _analyse(
        loc,
        beats_per_bar=beats_per_bar,
        bpm_hint=bpm_hint,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        downbeat_at_s=downbeat_at_s,
        model=model,
        sections=sections,
    )
    out = _report(loc, analysis, units)
    if (
        sections_only
    ):  # the beat arrays are the bulk of a result: the sections are what was asked for
        for key in ("beats_s", "bar_starts_s", "beat_frames", "bar_start_frames"):
            out.pop(key, None)
    return out


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_detect_beats(
    source: str,
    timeline: str = "",
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    beats_per_bar: int | None = None,
    bpm_hint: float | None = None,
    min_bpm: float = 70.0,
    max_bpm: float = 160.0,
    downbeat_at_s: float | None = None,
    units: str = "auto",
    model: str = "auto",
    sections: bool = False,
    section_model: str = "ssm",
    sections_only: bool = False,
) -> str:
    """Find the tempo, beats and bar starts of a music file, media pool clip or timeline item, and map them to frames.

    Reads only; writes nothing and needs no Resolve for a file path. ``source`` is an absolute file
    path, a media pool clip id or a timeline item id (a music item on an audio track). For a
    timeline item the part of the file it shows is analysed (its in and out offsets and its
    speed) and ``units="auto"`` returns ``beat_frames`` and ``bar_start_frames`` as
    timeline-relative marker frames (0 = the first frame, even on a 01:00:00:00 timeline); for a
    file or clip ``auto`` returns ``beats_s`` and ``bar_starts_s``, seconds of the source file.
    ``units`` can also be ``seconds``, ``frames`` (a clip's frames at its rate; a bare file has
    no rate) or ``both``. One call analyses at most 15 minutes: give a window for more.
    ``confidence`` (0 to 1) is how regular the beats are times how much stronger the onsets are
    on the beats than elsewhere: about 0.95 for steady music, near 0.3 for noise.

    Method: Beat This! (MIT, a neural net on the CPU: seconds for a song) by default, with real
    downbeats and the metre it hears (3/4 needs no telling); ``model="librosa"`` is the signal
    processing fallback (and the only tracker on an Intel Mac, with bars by a heuristic).
    ``model="auto"`` uses Beat This! once its 81 MB of weights are downloaded (run
    ``cutmaster-ai models fetch beat-this-final0`` once; a tool never downloads) and says in
    ``notes`` when it fell back. ``model="beat_this_dbn"`` adds the madmom DBN (steady grid in 3/4
    or 4/4) for a user who installed madmom from git. The tempo is read from the beats and folded
    into ``min_bpm`` to ``max_bpm`` (``tempo_alternatives`` lists half and double; with Beat This!
    ``bpm_hint`` only picks the octave, librosa forces a grid). A tempo change shows in
    ``tempo_segments``; the place of a change is approximate. Beats under a quiet or beatless
    intro are not reported, and ``notes`` says when the first or last beat is far from where the
    audio starts or stops; ``confidence`` scores the beats found, not the beats missing, so check
    the first and last beats by ear. Beats are within about 10 ms of the sound (the model's own
    20 ms steps, refined to a fraction). A call that would take over 40 s (librosa on more than
    about 12 minutes) is refused before decoding: give a window. For a timeline item or
    clip an MP3 with LAME encoder delay is placed later by the amount Resolve plays it later
    than ffmpeg decodes it (about 47 ms at 48 kHz, 51 ms at 44.1 kHz; ``resolve_offset_s`` in
    the result): a WAV or AAC copy has none. ``beats_per_bar`` (omit = the model's own bars; 4
    for librosa) re-derives bars as every Nth beat, and ``downbeat_at_s`` (a source second you know
    is a bar start, such as a drop) pins which beat starts a bar. Needs
    ``pip install 'cutmaster-ai[beats]'`` and ffmpeg.

    ``sections=True`` (experimental: exact on a clean synthetic song; on nine real tracks it finds
    about half the boundaries within 3 s, so check them by ear) also finds the song's sections on
    the bar grid (no model: self-similarity of the bars, ISC and BSD libraries) and returns
    ``sections``: ``letter`` (A, B...; a repeated part keeps its letter), ``bars``,
    ``start_s``/``end_s`` (source seconds; an item or clip also gets ``start_frame``/``end_frame``),
    ``repeat``, ``loudness_db``, ``confidence`` and ``role_guess``. ``confidence`` (0 to 1) is how
    close the section's bars are to the others of its letter: it is not a boundary-quality score
    (it did not tell right boundaries from wrong ones), so do not rank or filter by it. Roles
    (intro, verse, chorus, bridge, outro) are a guess, ``role_source`` says so; verse, chorus and
    bridge are named only when the parts that share a letter repeat closely (``repeat_score``, 0.45
    or more), and a window cut from the middle of a song gets no intro or outro. Bars shorter than
    2 s (a tracker that hears 2-beat bars) are joined first, a section is at least 6 s long, a
    jump of 20 dB or more in level is a boundary, silence of 4 s or more at either end is a
    section with letter ``S`` (found from the level, not the bars), and steady audio (a tone,
    noise) is one section. Under 9 bars gives none, and ``notes`` says why; ``bars_source`` says
    whose bars these are. ``sections_only=True`` implies ``sections`` and leaves out the beat and
    bar arrays. ``section_model='allin1'`` is Replicate only and refused here (even when
    ``sections`` is off). A window here is analysed on its own (the beats and sections are found
    from that audio); ``cutmaster_mark_beats`` analyses the whole item and then cuts to its range.

    Args:
        source: Absolute file path, media pool clip id or timeline item id.
        timeline: Timeline name or id for a timeline item; empty = the current timeline.
        window_start_s: Start of the part to analyse, seconds of the source file (on an item,
            cut to what the item shows).
        window_end_s: End of the part to analyse, seconds of the source file.
        beats_per_bar: Beats in a bar; omit to take the model's (4 for librosa).
        bpm_hint: Pick this tempo's octave (librosa: force the tempo); omit to detect.
        min_bpm: Lowest tempo the detected one is folded up to.
        max_bpm: Highest tempo the detected one is folded down to.
        downbeat_at_s: A source second that starts a bar; the nearest beat becomes bar 1.
        units: ``auto``, ``seconds``, ``frames`` or ``both``.
        model: ``auto``, ``beat_this``, ``beat_this_dbn`` (needs madmom) or ``librosa``.
        sections: Also return the song's sections.
        section_model: ``ssm`` (local) or ``allin1`` (Replicate only; refused now).
        sections_only: Return the sections without the beat and bar arrays (implies ``sections``).
    """
    return _dumps(
        detect_beats(
            source,
            timeline=timeline,
            window_start_s=window_start_s,
            window_end_s=window_end_s,
            beats_per_bar=beats_per_bar,
            bpm_hint=bpm_hint,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            downbeat_at_s=downbeat_at_s,
            units=units,
            model=model,
            sections=sections,
            section_model=section_model,
            sections_only=sections_only,
        )
    )


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------


def _pick(rows: list[tuple], every: int, from_s, to_s, fps: float) -> list[tuple]:
    """Rows inside the range, then every Nth of those counted from the first."""
    if from_s is not None or to_s is not None:
        lo = -1 if from_s is None else round(from_s * fps)
        hi = None if to_s is None else round(to_s * fps)
        rows = [r for r in rows if r[1] >= lo and (hi is None or r[1] < hi)]
    return rows[::every]


def _source_window(loc: dict, from_s, to_s) -> dict:
    """Limit the analysis of an item over the one-call limit to a range of timeline seconds."""
    if (from_s is None and to_s is None) or loc["out_s"] - loc["in_s"] <= MAX_SPAN_S:
        return loc  # the whole item is analysed, so beat numbers count from its first beat
    fps = loc["frame_rate"]

    def to_source(seconds: float) -> float:
        frames = seconds * fps - loc["item_start_frame"]
        return loc["in_s"] + frames / fps * loc["speed"]

    lo = to_source(from_s) if from_s is not None else None
    hi = to_source(to_s) if to_s is not None else None
    if (hi is not None and hi <= loc["in_s"]) or (lo is not None and lo >= loc["out_s"]):
        raise InvalidAddress("no beat falls inside the range asked for: it misses the item")
    return _cut_window(loc, lo, hi)


@mcp.tool
@safe_resolve_call
def cutmaster_mark_beats(
    item: str,
    which: str = "beats",
    every: int = 1,
    color: str = "Blue",
    downbeat_color: str = "",
    from_s: float | None = None,
    to_s: float | None = None,
    beats_per_bar: int | None = None,
    bpm_hint: float | None = None,
    downbeat_at_s: float | None = None,
    dry_run: bool = False,
    timeline: str = "",
    model: str = "auto",
    section_model: str = "ssm",
) -> str:
    """Put timeline markers on the beats or bar starts of a music item, and read them back.

    Runs the analysis of ``cutmaster_detect_beats`` on the timeline item ``item`` (the part of the
    music file it shows, with its offsets and speed) and adds one marker per chosen beat at the
    timeline frame where it plays. ``which`` is ``beats`` or ``downbeats`` (bar
    starts: the model's own bars, a heuristic with librosa; see ``cutmaster_detect_beats``). ``every`` keeps every Nth of the
    chosen beats (or bars) counted from the first one in the range. ``from_s`` and ``to_s`` limit the range, in
    seconds from the timeline start (the convention of ``cutmaster_add_timeline_markers``). An item
    longer than 15 minutes needs a range, and only that part is analysed (numbers then count from
    its first beat). With
    ``downbeat_color`` set, a chosen beat that is a bar start gets that colour. Markers are named
    ``Beat n`` or ``Bar n`` (n counts from the first beat of the music that was analysed), carry
    the tempo in the note and ``cm-beat`` as custom data, one frame long. One call writes at most
    500 markers (a dry run too): raise ``every`` or narrow the range.

    A frame that already holds a marker is left alone and listed in ``skipped_existing``
    (Resolve's ``AddMarker`` returns False for it without saying why); beats that fall on one
    frame at a low frame rate, or past the item's last frame, are counted in ``beats_dropped``.
    The markers are read back and the call raises when any did not land, saying how to remove
    the ones that did. ``dry_run`` lists the frames without writing. Method, licence, weights
    download and limits as ``cutmaster_detect_beats`` (Beat This!, MIT; librosa as a choice).
    Remove the markers with ``cutmaster_delete_timeline_markers_by_color`` or by ``cm-beat`` custom data.

    ``which="sections"`` (experimental: on nine real tracks about half the boundaries fall within
    3 s of a hand-marked one, so check them by ear) writes one duration marker per song section,
    the sections of ``cutmaster_detect_beats(sections=True)`` (a guess from self-similarity of the
    bars; see there), named ``<letter> · <role>? (<n> bars)`` (``part`` where no role is guessed;
    the ``?`` says the role is a guess; ``n`` counts the joined bars that ``cutmaster_detect_beats``
    reports, and is recounted for a section a range cuts), spanning the section, with
    ``cm-section`` custom data. ``every`` must stay 1 and ``downbeat_color`` is ignored.
    ``from_s`` and ``to_s`` keep the sections that overlap the range and cut them to it. Unlike
    ``cutmaster_detect_beats`` (which re-analyses only its window), this analyses the whole item
    (at most 15 minutes) and then cuts to the range, so the sections are those of the whole song.

    The result lists each marker in named fields (``sections`` for a write, ``would_add`` for a dry
    run: ``frame``, ``duration``, ``letter``, ``role``, ``start_s``, ``bars``, ``name``).
    ``skipped_existing`` is a list of ``{frame, reason}``. A frame holds one marker, so where one of
    this tool's beat or bar markers (``cm-beat``) sits on a section's first frame the section marker
    goes on the first free frame up to 3 later, ends where the section does, and is listed in
    ``moved_one_frame`` as ``[from, to]`` pairs. A ``cm-section`` marker of an earlier run that
    overlaps a new one and differs (cut by a range, or from a partial run) is replaced and listed in
    ``replaced``; one that already covers the new extent is kept and says so; a marker of anyone
    else's is never touched. Same readback (colour and duration) and 500 limit (narrow the range).

    Args:
        item: Timeline item id of the music clip.
        which: ``beats``, ``downbeats`` or ``sections`` (experimental).
        every: Keep every Nth chosen beat or bar (1 = all; must be 1 for sections).
        color: Marker colour (see the colours of ``cutmaster_add_timeline_marker``).
        downbeat_color: Colour for bar starts among the beats; empty = same as ``color``; ignored for sections.
        from_s: Range start, seconds from the timeline start.
        to_s: Range end (exclusive), seconds from the timeline start; sections that overlap the range are cut to it.
        beats_per_bar: Beats in a bar; omit to take the model's (4 for librosa).
        bpm_hint: Pick this tempo's octave (librosa: force the tempo); omit to detect.
        downbeat_at_s: A source second that starts a bar; pins the bar phase.
        dry_run: List what would be written, write nothing.
        timeline: Timeline name or id; empty = the current timeline.
        model: ``auto``, ``beat_this``, ``beat_this_dbn`` (needs madmom) or ``librosa``.
        section_model: For ``which="sections"``: ``ssm`` (local) or ``allin1`` (Replicate only; refused now).
    """
    if which not in _WHICH:
        raise InvalidAddress(f"which must be one of {_WHICH}")
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise InvalidAddress("every must be a whole number of 1 or more")
    sectioned = which == "sections"
    if sectioned and every != 1:
        raise InvalidAddress("every must be 1 with which='sections' (one marker per section)")
    _check_section_model(section_model, sectioned)
    _check_color(color)
    if downbeat_color:
        _check_color(downbeat_color)
    if from_s is not None and to_s is not None and to_s <= from_s:
        raise InvalidAddress("to_s must be after from_s")
    _require_for(model)  # before Resolve is read or anything decoded

    loc = _locate(item, timeline, None, None)
    if loc["kind"] != "item":
        raise InvalidAddress(
            "mark_beats needs a timeline item id (the music clip on the timeline); use "
            "cutmaster_detect_beats for a file or a media pool clip"
        )
    loc = _source_window(loc, from_s, to_s)
    with resolve_gate.released():  # decode and analysis do no Resolve calls and can take a while
        analysis = _analyse(
            loc,
            beats_per_bar=beats_per_bar,
            bpm_hint=bpm_hint,
            min_bpm=beats.DEFAULT_MIN_BPM,
            max_bpm=beats.DEFAULT_MAX_BPM,
            downbeat_at_s=downbeat_at_s,
            model=model,
            sections=sectioned,
        )
    if not analysis["beats_s"] and not (sectioned and analysis["sections"]["sections"]):
        raise InvalidAddress(f"no beats found in {loc['name']!r}: {'; '.join(analysis['notes'])}")

    if sectioned:
        found = _section_frames(analysis["sections"]["sections"], loc)
        if not found:
            raise InvalidAddress(
                f"no sections found in {loc['name']!r}: {'; '.join(analysis['notes'])}"
            )
        collapsed = at_edge = 0
        fps = loc["frame_rate"]
        lo = None if from_s is None else round(from_s * fps)
        hi = None if to_s is None else round(to_s * fps)
        chosen = []
        for sec in found:  # a section that overlaps the range stays, cut to it
            a, b = sec["start_frame"], sec["end_frame"]
            if (hi is not None and a >= hi) or (lo is not None and b <= lo):
                continue
            a2, b2 = (a if lo is None else max(a, lo)), (b if hi is None else min(b, hi))
            cut = {**sec, "start_frame": a2, "end_frame": b2}
            bar_s = analysis["sections"].get("bar_s")
            if (a2, b2) != (a, b) and bar_s:  # a range cut it: the bars are the part that is left
                frames_per_bar = bar_s / loc["speed"] * fps
                cut["bars"] = max(1, round((b2 - a2) / frames_per_bar))
            chosen.append(cut)
        rows = chosen
    else:
        bar_frames = {f for _, f in place(analysis["bar_starts_s"], loc)[0]}
        chosen = analysis["bar_starts_s"] if which == "downbeats" else analysis["beats_s"]
        if which == "downbeats" and not chosen:
            raise InvalidAddress("no bar starts could be placed (fewer than two bars of beats)")
        mapped, collapsed, at_edge = place(chosen, loc)
        number = {t: n for n, t in enumerate(chosen, 1)}
        rows = [(t, f, f in bar_frames, number[t]) for t, f in mapped]
        rows = _pick(rows, every, from_s, to_s, loc["frame_rate"])
    if not rows:
        raise InvalidAddress(
            f"no {'section' if sectioned else 'beat'} falls inside the range asked for"
        )
    if len(rows) > MAX_MARKERS:
        raise InvalidAddress(
            f"{len(rows)} markers is over the {MAX_MARKERS} one call writes: "
            + (
                "narrow the range with from_s and to_s"
                if sectioned
                else "raise every (every=2 halves it) or narrow the range with from_s and to_s"
            )
        )

    if sectioned:
        found_info = analysis["sections"]
        note = f"{analysis['tempo_bpm']} BPM; sections: {found_info['method']} (heuristic roles)"
        plan = [
            {
                "frame": sec["start_frame"],
                "color": color,
                "name": f"{sec['letter']} · {_role_label(sec, found_info)} ({sec['bars']} bars)",
                "duration": sec["end_frame"] - sec["start_frame"],
                "letter": sec["letter"],
                "role": sec["role_guess"],
                "start_s": sec["start_s"],
                "bars": sec["bars"],
            }
            for sec in chosen
        ]
    else:
        label = "Bar" if which == "downbeats" else "Beat"
        note = f"{analysis['tempo_bpm']} BPM"
        plan = [
            {
                "frame": frame,
                "color": downbeat_color if (is_bar and downbeat_color) else color,
                "name": f"{label} {n}" or DEFAULT_MARKER_NAME,
                "duration": 1,
            }
            for _, frame, is_bar, n in rows
        ]
    tag = SECTION_TAG if sectioned else MARKER_TAG
    notes = list(analysis["notes"])
    if (
        analysis["downbeat_source"] == "heuristic"
        and analysis["model"]["id"] == LIBROSA_ID
        and (which == "downbeats" or downbeat_color)
    ):
        notes.append(_BAR_WARNING)
    base = {
        "item": {"id": loc["id"], "name": loc["name"]},
        **_model_fields(analysis),
        "tempo_bpm": analysis["tempo_bpm"],
        "confidence": analysis["confidence"],
        "downbeat_source": analysis["downbeat_source"],
        "downbeat_confidence": analysis["downbeat_confidence"],
        "resolve_offset_s": analysis["resolve_offset_s"],
        "which": which,
        "every": every,
        "beats_analysed": len(chosen),
        "beats_dropped": {"same_frame": collapsed, "at_item_edge": at_edge},
        "notes": notes,
    }
    if sectioned:
        if downbeat_color:
            notes.append("downbeat_color is ignored for sections")
        del base["beats_analysed"], base["beats_dropped"], base["every"]
        base["sections_analysed"] = len(chosen)
        base["section_method"] = analysis["sections"]["method"]
        base["section_model"] = _section_model_fields()
        base["bars_source"] = analysis["sections"]["bars_source"]
        base["role_source"] = analysis["sections"]["role_source"]
        base["repeat_score"] = analysis["sections"].get("repeat_score")

    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        if tl.GetUniqueId() != loc["timeline_id"]:
            raise InvalidAddress("the timeline changed while the beats were analysed; run it again")
        current = addressing.resolve_item(tl, loc["id"])
        tl_start = addressing.timeline_start_frame(tl)
        moved = (
            int(current.GetStart()) - tl_start != loc["item_start_frame"]
            or int(current.GetEnd()) - tl_start != loc["item_end_frame"]
            or int(current.GetSourceStartFrame() or 0) != loc["source_start_frame"]
        )
        if moved:
            raise InvalidAddress(
                f"item {loc['name']!r} was moved or trimmed while the beats were analysed; "
                "run it again"
            )
        existing = _markers_of(tl)
        todo, skipped, moved, replaced = [], [], [], []
        if sectioned:
            todo, skipped, moved, replaced = _plan_section_writes(plan, existing, note)
        else:
            todo = [p for p in plan if p["frame"] not in existing]
            skipped = [p["frame"] for p in plan if p["frame"] in existing]
        if moved:
            notes.append(
                f"{len(moved)} section marker(s) start a few frames after the section start because one "
                f"of this tool's {MARKER_TAG!r} beat markers holds that frame (see moved_one_frame)"
            )
        if replaced:
            notes.append(
                f"{len(replaced)} earlier {SECTION_TAG!r} marker(s) with another extent were replaced"
            )
        listing = [_section_row(p) for p in todo] if sectioned else None
        extra = {
            **({"moved_one_frame": moved} if moved else {}),
            **({"replaced": replaced} if replaced else {}),
        }
        if dry_run:
            return _dumps(
                {
                    **base,
                    "dry_run": True,
                    "requested": len(plan),
                    "would_add": listing
                    if sectioned
                    else [[p["frame"], p["color"], p["name"]] for p in todo],
                    "skipped_existing": skipped,
                    **extra,
                }
            )
        failed: list[int] = []

        def write():
            for frame in replaced:
                tl.DeleteMarkerAtFrame(frame)
            for p in todo:
                if not tl.AddMarker(
                    p["frame"], p["color"], p["name"], p.get("note", note), p["duration"], tag
                ):
                    failed.append(p["frame"])

        def seen(marker: dict):
            if not sectioned:
                return marker.get("color")
            return marker.get("color"), int(marker.get("duration") or 0)

        def read():
            found = _markers_of(tl)
            return {p["frame"]: seen(found[p["frame"]]) for p in todo if p["frame"] in found}

        def expect(p: dict):
            return (p["color"], p["duration"]) if sectioned else p["color"]

        proof = readback.verify_by_readback(
            write, read, {p["frame"]: expect(p) for p in todo}, retries=2, interval=0.2
        )
    landed = proof["readback"] or {}
    missing = [p["frame"] for p in todo if landed.get(p["frame"]) != expect(p)]
    if missing:
        raise WriteNotApplied(
            f"{len(missing)} of {len(todo)} marker(s) did not read back: frames {missing} "
            f"(AddMarker refused {failed}); {len(todo) - len(missing)} landed"
            + (
                f"; the earlier markers at {replaced} had been deleted to be replaced"
                if replaced
                else ""
            )
            + ". To remove the ones "
            f"that did, delete the timeline markers whose custom data is {tag!r} "
            "(cutmaster_delete_timeline_marker_by_custom_data) or by their colour"
        )
    frames = [p["frame"] for p in todo]
    return _dumps(
        {
            **base,
            "requested": len(plan),
            "added": len(todo),
            "skipped_existing": skipped,
            **extra,
            **({"sections": listing} if sectioned else {}),
            "verified": proof["verified"] is True or not todo,
            "first_frames": frames[:5],
            "last_frame": frames[-1] if frames else None,
        }
    )
