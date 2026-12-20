"""Speaker turns to camera switches (D4). Pure and Resolve-free.

``turns_from_words`` groups a diarized transcript into who-speaks-when turns;
``plan_switches`` turns the turns into shots (which angle plays from when to when);
``quantise_shots`` puts the shot boundaries on whole frames; ``suggest_angles`` picks the
camera for each speaker from how loud each camera's own microphone heard them.

The rules are an editor's, written down so they can be tested (``plan_switches`` doc). They
read evidence (who spoke when) and never judge a performance, and a shot's ``reason`` says why
it is there so a person can overrule it.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

#: A gap between two words of one speaker over this many seconds is a new turn.
MERGE_GAP_S = 1.0
#: A word the diarizer is less sure of than this takes its neighbours' speaker.
MIN_SPEAKER_CONFIDENCE = 0.5
_EPS = 1e-6


def turns_from_words(
    words: Sequence[Mapping[str, Any]],
    *,
    merge_gap_s: float = MERGE_GAP_S,
    min_confidence: float = MIN_SPEAKER_CONFIDENCE,
) -> list[dict]:
    """``[{start_s, end_s, speaker}]`` from transcript words (``speaker_id``, ``start_time``, ``end_time``).

    Consecutive words of one speaker join into one turn while the gap between them is under
    ``merge_gap_s``. A word whose ``speaker_confidence`` is under ``min_confidence`` takes its
    neighbours' speaker only when the words either side (as the diarizer labelled them) agree,
    so one doubtful label does not cut the picture to the other camera for a moment, and a doubtful
    word at a real change of speaker is left where it is.
    """
    ordered = sorted(
        (w for w in words if str(w.get("speaker_id") or "").strip()),
        key=lambda w: (float(w["start_time"]), float(w["end_time"])),
    )
    original = [str(w["speaker_id"]).strip() for w in ordered]
    speakers = list(original)
    for i, w in enumerate(ordered):
        conf = w.get("speaker_confidence")
        if conf is None or float(conf) >= min_confidence or i == 0 or i + 1 >= len(original):
            continue
        # relabel only when both ORIGINAL neighbours agree on another speaker: a doubtful word
        # between two different speakers is where a change of speaker really is, and a label
        # given by one relabelled neighbour must not spread along a run of doubtful words
        if original[i - 1] == original[i + 1] != original[i]:
            speakers[i] = original[i - 1]
    turns: list[dict] = []
    for w, sp in zip(ordered, speakers, strict=True):
        start, end = float(w["start_time"]), float(w["end_time"])
        last = turns[-1] if turns else None
        if last and last["speaker"] == sp and start - last["end_s"] < merge_gap_s:
            last["end_s"] = max(last["end_s"], end)
        else:
            turns.append({"start_s": start, "end_s": end, "speaker": sp})
    return turns


def overlaps_from_words(words: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """Stretches where words of two different speakers overlap in time, ``[(start_s, end_s)]``.

    Deepgram labels one speaker per word and orders the stream, so this finds only the cross-talk
    its word timings show (a word starting before the other speaker's word has ended). It is a
    floor, not a measure of cross-talk: a diarizer that reports overlapping speech does better
    (pyannote: ``diarize.diarize_with_overlaps``).
    """
    ordered = sorted(
        (w for w in words if str(w.get("speaker_id") or "").strip()),
        key=lambda w: float(w["start_time"]),
    )
    out: list[tuple[float, float]] = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 : i + 6]:
            if float(b["start_time"]) >= float(a["end_time"]):
                break
            if str(a["speaker_id"]) != str(b["speaker_id"]):
                lo, hi = float(b["start_time"]), min(float(a["end_time"]), float(b["end_time"]))
                if hi > lo:
                    out.append((lo, hi))
    return merge_ranges(out)


def merge_ranges(
    ranges: Sequence[tuple[float, float]], gap_s: float = 0.3
) -> list[tuple[float, float]]:
    """Sorted ranges with those closer than ``gap_s`` joined."""
    merged: list[list[float]] = []
    for a, b in sorted(ranges):
        if merged and a - merged[-1][1] <= gap_s:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _clean_turns(turns: Sequence[Mapping[str, Any]], total_s: float) -> list[dict]:
    out = []
    for t in turns:
        start = max(0.0, float(t["start_s"]))
        end = min(float(total_s), float(t["end_s"]))
        if end - start > _EPS:
            out.append({"start_s": start, "end_s": end, "speaker": str(t["speaker"])})
    out.sort(key=lambda t: (t["start_s"], t["end_s"]))
    return out


def plan_switches(
    turns: Sequence[Mapping[str, Any]],
    angle_of: Mapping[str, int],
    *,
    wide: int | None = None,
    min_shot_s: float = 2.0,
    lead_s: float = 0.2,
    interject_s: float = 1.2,
    overlap_s: float = 0.4,
    silence_s: float = 3.0,
    total_s: float,
    overlaps: Sequence[tuple[float, float]] | None = None,
) -> list[dict]:
    """Shots ``[{start_s, end_s, track, speaker, reason}]`` that tile ``[0, total_s]``.

    ``turns`` is ``[{start_s, end_s, speaker}]``; ``angle_of`` maps a speaker to a video track;
    ``wide`` is the wide shot's track (``None``: hold the current angle where a wide would go).

    1. A turn shorter than ``interject_s`` ("yeah", "right") by another speaker, and a turn
       inside the previous one, does not switch; the shot stays and says so.
    2. The cut to a new speaker is ``lead_s`` before their first word (an early cut reads as
       anticipation), never before the previous turn ended.
    3. Two speakers overlapping by more than ``overlap_s`` go to the wide for the overlap; a
       silence longer than ``silence_s`` goes to the wide; so do the first and the last
       ``min_shot_s`` of the programme.
    4. Any shot under ``min_shot_s`` joins its longer neighbour.
    5. A speaker with no angle holds the current one.
    6. A run of three or more shots, each under ``min_shot_s`` and between two or more speakers (a
       fast exchange), goes to the wide as one shot ("rapid exchange S1/S2"); with no wide it
       alternates no faster than ``min_shot_s`` instead of collapsing onto one speaker.

    ``overlaps`` is ``[(start_s, end_s)]`` of simultaneous speech from a diarizer that reports it
    (:func:`overlaps_from_words` for Deepgram's word timings, which show little): each longer than
    ``overlap_s`` goes to the wide as "overlap". The turns themselves are one speaker at a time.
    """
    total_s = float(total_s)
    ordered = _clean_turns(turns, total_s)
    if not ordered or total_s <= 0:
        return []

    kept: list[dict] = []
    held: list[dict] = []
    runs = _exchange_runs(ordered, min_shot_s)
    exchange = {i for a, b in runs for i in range(a, b)}
    spans = [(ordered[a]["start_s"] - lead_s, ordered[b - 1]["end_s"]) for a, b in runs]
    for i, t in enumerate(ordered):
        prev = kept[-1] if kept else None
        inside = prev and t["end_s"] <= prev["end_s"] + _EPS
        # a short turn inside a fast exchange is part of it, not an interjection to hold
        short = t["end_s"] - t["start_s"] < interject_s and i not in exchange
        if prev and t["speaker"] != prev["speaker"] and (inside or short):
            held.append(t)
            continue
        kept.append(t)

    # events: (time, track, speaker, reason); a shot starts at each event
    events: list[tuple[float, int | None, str | None, str]] = []

    def angle(speaker: str) -> int | None:
        return angle_of.get(speaker)

    first = kept[0]
    cut_first = max(0.0, first["start_s"] - lead_s)
    if wide is not None:
        events.append((0.0, wide, None, "opening wide"))
        events.append((max(min_shot_s, cut_first), angle(first["speaker"]), first["speaker"], ""))
    else:
        events.append((0.0, angle(first["speaker"]), first["speaker"], ""))
    for prev, t in zip(kept, kept[1:], strict=False):
        gap = t["start_s"] - prev["end_s"]
        track = angle(t["speaker"])
        if gap < -overlap_s:  # cross-talk: the wide for the overlap, else hold until it ends
            if wide is not None:
                events.append((t["start_s"], wide, None, "overlap"))
            events.append((prev["end_s"], track, t["speaker"], ""))
            continue
        if gap > silence_s and wide is not None:
            events.append((prev["end_s"], wide, None, "silence"))
        cut = max(t["start_s"] - lead_s, min(prev["end_s"], t["start_s"]))
        events.append((cut, track, t["speaker"], ""))
    last = kept[-1]
    if wide is not None:
        trailing = total_s - last["end_s"]
        outro = last["end_s"] if trailing > silence_s else total_s - min_shot_s
        events.append((max(outro, events[-1][0]), wide, None, "closing wide"))

    shots = _events_to_shots(events, angle_of, total_s)
    if wide is not None:
        shots = _apply_overlaps(shots, overlaps or (), wide, overlap_s)
    shots = _fuse_same_track(_rapid_exchanges(shots, wide, min_shot_s, spans))
    shots = _merge_short(shots, min_shot_s)
    _annotate_held(shots, held)
    return shots


def _events_to_shots(events, angle_of, total_s: float) -> list[dict]:
    """Shots between the events; an event with no track (a speaker with no angle) holds."""
    events = sorted(events, key=lambda e: e[0])
    shots: list[dict] = []
    for i, (at, track, speaker, why) in enumerate(events):
        end = events[i + 1][0] if i + 1 < len(events) else total_s
        at = min(max(at, 0.0), total_s)
        end = min(max(end, at), total_s)
        if track is None:
            if shots:
                shots[-1]["end_s"] = max(shots[-1]["end_s"], end)
                if speaker and f"{speaker} has no angle" not in shots[-1]["reason"]:
                    shots[-1]["reason"] += f"; {speaker} has no angle: held"
            continue
        reason = why or (f"{speaker} speaks" if speaker else "wide")
        if shots and shots[-1]["track"] == track and abs(shots[-1]["end_s"] - at) < _EPS:
            shots[-1]["end_s"] = end
            continue
        if end - at > _EPS:
            shots.append(
                {"start_s": at, "end_s": end, "track": track, "speaker": speaker, "reason": reason}
            )
        elif shots:
            shots[-1]["end_s"] = max(shots[-1]["end_s"], end)
    if shots:
        shots[0]["start_s"] = 0.0
        shots[-1]["end_s"] = total_s
    return shots


def _apply_overlaps(shots, overlaps, wide: int, overlap_s: float) -> list[dict]:
    """Carve each reported overlap longer than ``overlap_s`` out of the shots and give it to the wide."""
    for a, b in merge_ranges([(x, y) for x, y in overlaps if y - x > overlap_s], gap_s=0.0):
        carved: list[dict] = []
        for s in shots:
            if s["end_s"] <= a + _EPS or s["start_s"] >= b - _EPS or s["track"] == wide:
                carved.append(s)
                continue
            if s["start_s"] < a - _EPS:
                carved.append({**s, "end_s": a})
            carved.append(
                {
                    "start_s": max(a, s["start_s"]),
                    "end_s": min(b, s["end_s"]),
                    "track": wide,
                    "speaker": None,
                    "reason": "overlap",
                }
            )
            if s["end_s"] > b + _EPS:
                carved.append({**s, "start_s": b})
        shots = carved
    fused: list[dict] = []
    for s in shots:  # neighbours that now share the wide are one shot
        if fused and fused[-1]["track"] == s["track"] == wide:
            fused[-1]["end_s"] = s["end_s"]
        else:
            fused.append(s)
    return fused


def _exchange_runs(turns: Sequence[Mapping[str, Any]], min_shot_s: float) -> list[tuple[int, int]]:
    """``[(first, last_exclusive)]`` index runs of a fast exchange: three or more turns in a row, each under ``min_shot_s``, by two or more speakers.

    An interjection is one short turn between a speaker's longer turns; a run of short turns
    passing between speakers is a different thing and is handled as such (:func:`_rapid_exchanges`),
    so its shortest turns must not be thrown away first.
    """
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(turns):
        j = i
        while j < len(turns) and turns[j]["end_s"] - turns[j]["start_s"] < min_shot_s - _EPS:
            j += 1
        if j - i >= 3 and len({t["speaker"] for t in turns[i:j]}) >= 2:
            runs.append((i, j))
        i = max(j, i + 1)
    return runs


def _fuse_same_track(shots: list[dict]) -> list[dict]:
    out: list[dict] = []
    for s in shots:
        if out and out[-1]["track"] == s["track"]:
            out[-1] = {
                **out[-1],
                "end_s": s["end_s"],
                "reason": out[-1]["reason"]
                if s["reason"] in out[-1]["reason"]
                else f"{out[-1]['reason']}; {s['reason']}",
            }
        else:
            out.append(dict(s))
    return out


def _rapid_exchanges(
    shots: list[dict],
    wide: int | None,
    min_shot_s: float,
    spans: Sequence[tuple[float, float]] = (),
) -> list[dict]:
    """Replace the shots inside a fast exchange (``spans``) by the wide, or by shots that last ``min_shot_s``."""

    def span_of(shot: dict) -> int | None:
        mid = (shot["start_s"] + shot["end_s"]) / 2
        return next((k for k, (a, b) in enumerate(spans) if a <= mid <= b), None)

    out: list[dict] = []
    i = 0
    while i < len(shots):
        k = span_of(shots[i])
        j = i + 1
        while k is not None and j < len(shots) and span_of(shots[j]) == k:
            j += 1
        run = shots[i:j]
        tracks = {s["track"] for s in run if s["track"] != wide}
        if k is None or len(run) < 2 or len(tracks) < 2:
            out.extend(run)
            i = j
            continue
        who = "/".join(dict.fromkeys(s["speaker"] for s in run if s["speaker"]))
        reason = f"rapid exchange {who} ({len(run)} short shots)"
        start, end = run[0]["start_s"], run[-1]["end_s"]
        if wide is not None:
            out.append(
                {"start_s": start, "end_s": end, "track": wide, "speaker": None, "reason": reason}
            )
        else:
            held = [{**run[0], "reason": reason}]
            for s in run[1:]:
                long_enough = s["start_s"] - held[-1]["start_s"] >= min_shot_s - _EPS
                if s["track"] != held[-1]["track"] and long_enough:
                    held.append({**s, "reason": reason})
            for n, s in enumerate(held):
                s["end_s"] = held[n + 1]["start_s"] if n + 1 < len(held) else end
            out.extend(held)
        i = j
    return out


def _with_notes(reason: str, other: str) -> str:
    """``reason`` plus the ``merged ...`` notes of ``other`` that it does not carry yet."""
    extra = [n.strip() for n in other.split(";")[1:] if n.strip() and n.strip() not in reason]
    return "; ".join([reason, *extra]) if extra else reason


def _merge_short(shots: list[dict], min_shot_s: float) -> list[dict]:
    """Join every shot under ``min_shot_s`` to its longer neighbour, then fuse same-track runs."""
    shots = [dict(s) for s in shots]
    while len(shots) > 1:
        lengths = [s["end_s"] - s["start_s"] for s in shots]
        i = min(range(len(shots)), key=lambda k: lengths[k])
        if lengths[i] >= min_shot_s - _EPS:
            break
        left = lengths[i - 1] if i > 0 else -1.0
        right = lengths[i + 1] if i + 1 < len(shots) else -1.0
        j = i - 1 if left >= right else i + 1
        keep, gone = shots[j], shots[i]
        note = (
            f"merged a {lengths[i]:.1f} s {gone['speaker'] or 'wide'} shot "
            f"(under min_shot_s {min_shot_s:g})"
        )
        keep["reason"] = (
            f"{keep['reason']}; {note}" if note not in keep["reason"] else keep["reason"]
        )
        keep["start_s"] = min(keep["start_s"], gone["start_s"])
        keep["end_s"] = max(keep["end_s"], gone["end_s"])
        del shots[i]
        k = shots.index(keep)
        # fuse neighbours that now share a track
        while k + 1 < len(shots) and shots[k + 1]["track"] == shots[k]["track"]:
            shots[k]["end_s"] = shots[k + 1]["end_s"]
            shots[k]["reason"] = _with_notes(shots[k]["reason"], shots[k + 1]["reason"])
            del shots[k + 1]
        while k > 0 and shots[k - 1]["track"] == shots[k]["track"]:
            shots[k - 1]["end_s"] = shots[k]["end_s"]
            shots[k - 1]["reason"] = _with_notes(shots[k - 1]["reason"], shots[k]["reason"])
            del shots[k]
            k -= 1
    return shots


def _annotate_held(shots: list[dict], held: Sequence[Mapping[str, Any]]) -> None:
    for h in held:
        mid = (h["start_s"] + h["end_s"]) / 2
        for s in shots:
            if s["start_s"] - _EPS <= mid < s["end_s"] + _EPS:
                if "interjection held" not in s["reason"]:
                    s["reason"] += "; interjection held"
                break


def quantise_shots(shots: Sequence[Mapping[str, Any]], fps: float, total_frames: int) -> list[dict]:
    """The shots with whole-frame ``start_frame`` / ``end_frame`` (end exclusive) that tile ``[0, total_frames)``.

    Each boundary is rounded once and shared by the two shots either side of it, so there is
    no gap and no overlap; a shot that rounds to no frames is dropped (the one before takes its
    frames).
    """
    if not shots:
        return []
    bounds = [0]
    for s in shots[:-1]:
        bounds.append(min(total_frames, max(bounds[-1], int(round(float(s["end_s"]) * fps)))))
    bounds.append(total_frames)
    out: list[dict] = []
    for s, a, b in zip(shots, bounds[:-1], bounds[1:], strict=True):
        if b <= a:
            continue
        if out and out[-1]["track"] == s["track"]:
            out[-1]["end_frame"] = b
            continue
        out.append({**s, "start_frame": a, "end_frame": b})
    if out:
        out[0]["start_frame"] = 0
    return out


def suggest_angles(
    levels_db: Mapping[str, Mapping[int, float]], *, min_margin_db: float = 3.0
) -> dict:
    """``{speaker: track}`` from ``levels_db[speaker][track]`` (mean dB of that camera's own audio during the speaker's turns).

    A camera with more gain, or a hotter microphone, reads louder for everyone, which says
    nothing about who sits nearest it. So each camera's level is taken relative to its own mean
    over the speakers (``levels_normalised_db``), and the cameras are then dealt out one to a
    speaker, the way that gives the highest total (every speaker a different camera).

    Returns ``{"angles": {speaker: track}, "margins_db": {speaker: dB}, "doubtful": [...],
    "levels_normalised_db": {...}}``. ``margins_db`` is how far the chosen camera is above the
    best other camera for that speaker, after normalising; a speaker is doubtful when it is under
    ``min_margin_db``, or when the speaker's own best camera went to another speaker, or when
    there was no camera left.
    """
    speakers = list(levels_db)
    tracks = sorted({t for by in levels_db.values() for t in by})
    mean = {
        t: sum(levels_db[s][t] for s in speakers if t in levels_db[s])
        / max(1, sum(1 for s in speakers if t in levels_db[s]))
        for t in tracks
    }
    norm = {s: {t: round(v - mean[t], 1) for t, v in levels_db[s].items()} for s in speakers}
    best_total, best = -math.inf, ()
    k = min(len(speakers), len(tracks))
    for cams in itertools.permutations(tracks, k):
        total = sum(norm[s].get(t, -math.inf) for s, t in zip(speakers, cams, strict=False))
        if total > best_total:
            best_total, best = total, cams
    angles = {s: int(t) for s, t in zip(speakers, best, strict=False)}
    margins: dict[str, float | None] = {}
    doubtful: list[str] = []
    for s in speakers:
        if s not in angles:
            doubtful.append(s)
            continue
        others = [v for t, v in norm[s].items() if t != angles[s]]
        margin = round(norm[s][angles[s]] - max(others), 1) if others else None
        margins[s] = margin
        favourite = max(norm[s], key=norm[s].get)
        if (margin is not None and margin < min_margin_db) or favourite != angles[s]:
            doubtful.append(s)
    return {
        "angles": angles,
        "margins_db": margins,
        "doubtful": doubtful,
        "levels_normalised_db": norm,
    }
