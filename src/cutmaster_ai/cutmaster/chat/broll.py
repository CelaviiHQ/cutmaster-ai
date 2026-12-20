"""Cutaway (b-roll) proposals for a built chat cut: what is said, mapped to where it plays.

Pure: the words, the build's ``resolved_segments`` with the placed V1 items, and the search
results go in; placement rows come out.  The chat model writes the search sentence per stretch
of speech (it knows that "bank" means the building); this maps the stretch to the record frame
on the built timeline (the arithmetic a model gets wrong) and pairs it with the ranked clips.
Nothing here places anything: the rows are the arguments of ``cutmaster_add_clips_to_track``.
"""

from __future__ import annotations

import math
from typing import Any

_EPS = 1e-6


def _frames(seconds: float, fps: float) -> int:
    return int(round(float(seconds) * float(fps)))


def pieces_from(resolved: list[dict], placed: list[tuple[int, int]]) -> list[dict]:
    """Join the build's pieces (source seconds) with the V1 items read from the built timeline.

    ``placed`` is ``[(start_relative, end_relative)]`` of the video items in track order, which
    is the append order of ``resolved``.  Reading the items, not computing lengths, keeps a
    30 fps clip on a 24 fps timeline (placed ``floor(n * 24 / 30)`` frames) and a retimed clip
    right.  Raises ``ValueError`` when the counts differ: the timeline is not the build.
    """
    if len(resolved) != len(placed):
        raise ValueError(
            f"the build placed {len(resolved)} piece(s) but the timeline's V1 holds {len(placed)} item(s)"
        )
    return [
        {
            "start_s": float(r["start_s"]),
            "end_s": float(r["end_s"]),
            "rec_start": int(a),
            "rec_end": int(b),
        }
        for r, (a, b) in zip(resolved, placed, strict=True)
    ]


def _rec_at(piece: dict, t: float) -> int:
    """Record frame of source time ``t`` inside ``piece``: linear in time, clamped to the item."""
    span_s = piece["end_s"] - piece["start_s"]
    length = piece["rec_end"] - piece["rec_start"]
    if span_s <= _EPS or length <= 0:
        return piece["rec_start"]
    frac = (t - piece["start_s"]) / span_s
    return piece["rec_start"] + max(0, min(length, int(round(frac * length))))


def placements(pieces: list[dict], start_s: float, end_s: float, fps: float) -> list[dict]:
    """Every place source time ``start_s``..``end_s`` plays on the built timeline.

    One row per appearance (with ``allow_reuse`` a passage can play twice):
    ``{record_frame, duration_frames, note}``.  A start within one frame before a piece's first
    word snaps to the piece (``resolve_segments`` rounds a start up to half a frame later than
    the word).  A stretch that crosses a dropped filler or a take join spans the following
    pieces while they continue it in source order; what is cut out of the middle shortens the
    cutaway, and a note says so.  Empty when no kept piece covers the start.
    """
    tol = 1.0 / float(fps) if fps > 0 else 0.0
    out: list[dict] = []
    k = 0
    while k < len(pieces):
        p = pieces[k]
        if not (p["start_s"] - tol - _EPS <= start_s < p["end_s"] - _EPS):
            k += 1
            continue
        t0 = max(start_s, p["start_s"])
        rec_start = _rec_at(p, t0)
        notes: list[str] = []
        j = k
        last_end = p["end_s"]
        while end_s > last_end + _EPS and j + 1 < len(pieces):
            nxt = pieces[j + 1]
            # The next appended piece continues the same stretch (later in source, overlapping it).
            if nxt["start_s"] + _EPS < last_end or nxt["start_s"] >= end_s - _EPS:
                break
            if nxt["start_s"] > last_end + _EPS:
                notes.append(
                    "the cut drops a stretch inside this span; the cutaway is shorter than the words"
                )
            j += 1
            last_end = nxt["end_s"]
        q = pieces[j]
        rec_end = _rec_at(q, min(end_s, q["end_s"]))
        if end_s > last_end + _EPS:
            notes.append("the stretch runs past the end of what is kept; the cutaway stops there")
        out.append(
            {
                "record_frame": rec_start,
                "duration_frames": max(0, rec_end - rec_start),
                "note": "; ".join(dict.fromkeys(notes)) or None,
            }
        )
        k = j + 1
    return out


def request_rows(
    requests: list[dict], words: list[dict], pieces: list[dict], fps: float
) -> list[dict]:
    """One row per request ``{words: [a, b], query}``: the text, where it plays, and the query."""
    n = len(words)
    rows = []
    for k, req in enumerate(requests):
        if not isinstance(req, dict) or not isinstance(req.get("query"), str) or not req["query"]:
            rows.append(
                {"request": k, "error": "a request is {words: [first, last], query: sentence}"}
            )
            continue
        w = req.get("words")
        if (
            not isinstance(w, list)
            or len(w) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in w)
            or not (0 <= w[0] <= w[1] < n)
        ):
            rows.append(
                {
                    "request": k,
                    "query": req["query"],
                    "error": f"words must be [first, last] within 0..{n - 1}",
                }
            )
            continue
        a, b = w
        start_s, end_s = float(words[a]["start_time"]), float(words[b]["end_time"])
        plays = placements(pieces, start_s, end_s, fps)
        first = plays[0] if plays else None
        rows.append(
            {
                "request": k,
                "words": [a, b],
                "text": " ".join(str(x["word"]) for x in words[a : b + 1])[:160],
                "source_start_s": round(start_s, 2),
                "source_end_s": round(end_s, 2),
                "query": req["query"],
                "record_frame": first["record_frame"] if first else None,
                "duration_frames": first["duration_frames"] if first else 0,
                "note": first["note"]
                if first
                else "no kept piece covers this stretch: it is not in the cut",
                "also_plays_at": plays[1:],
            }
        )
    return rows


def candidate_rows(
    matches: list[dict], duration_frames: int, tl_fps: float, clip_facts: dict | None = None
) -> list[dict]:
    """The search hits as placement candidates: source frames for ``cutmaster_add_clips_to_track``.

    ``duration_frames`` are timeline frames; a clip at another rate needs ``n * clip_fps /
    tl_fps`` of its own frames to fill them (``clip_facts[unique_id] = {fps, frames}``).  The
    range is shifted back to fit inside the clip, and a clip shorter than the stretch is
    flagged ``too_short`` with the frames it has.
    """
    facts = clip_facts or {}
    out = []
    for m in matches:
        f = facts.get(m.get("unique_id")) or {}
        clip_fps = float(f.get("fps") or 0.0)
        total = int(f.get("frames") or 0)
        rate = clip_fps / float(tl_fps) if clip_fps > 0 and tl_fps > 0 else 1.0
        need = int(math.ceil(int(duration_frames) * rate))
        frame = m.get("frame")
        if isinstance(frame, int | float):
            start = int(frame)
        else:
            start = _frames(m.get("frame_time") or 0.0, clip_fps if clip_fps > 0 else tl_fps)
        note = None
        if total > 0:
            if total < need:
                note = f"too_short: the clip has {total} frames, the stretch needs {need}"
                start, need = 0, total
            elif start + need > total:
                start = total - need
                note = "shifted back to fit inside the clip"
        row = {
            "unique_id": m.get("unique_id"),
            "name": m.get("name"),
            "bin_path": m.get("bin_path"),
            "frame_time": m.get("frame_time"),
            "frame_path": m.get("frame_path"),
            "caption": m.get("caption"),
            "score": m.get("score"),
            "cosine": m.get("cosine"),
            "clip_fps": clip_fps or None,
            "start_frame": start,
            "end_frame": start + need,
            "note": note,
        }
        # What the index wrote about the clip (a Qwen3.5 caption run): to read, not to rank by.
        if m.get("description"):
            row["description"] = m["description"]
        if m.get("shot"):
            row["shot"] = m["shot"]
            if m.get("shot_resolution_s") is not None:
                row["shot_resolution_s"] = m["shot_resolution_s"]  # a shot edge is only this exact
        out.append(row)
    return out


def mark_reused(rows: list[dict]) -> None:
    """Add ``reused_in`` (request indexes) to every candidate whose clip is the top pick of two or more requests.

    So the picker can vary the choices; nothing else changes, and a clip that tops one request
    only is left alone.
    """
    tops: dict[Any, list[int]] = {}
    for i, row in enumerate(rows):
        cands = row.get("candidates") or []
        if cands and cands[0].get("unique_id") is not None:
            tops.setdefault(cands[0]["unique_id"], []).append(row.get("request", i))
    shared = {uid: reqs for uid, reqs in tops.items() if len(reqs) > 1}
    if not shared:
        return
    for row in rows:
        for cand in row.get("candidates") or []:
            if cand.get("unique_id") in shared:
                cand["reused_in"] = list(shared[cand["unique_id"]])


def proposal(
    rows: list[dict],
    search: Any,
    limit: int,
    timeline: dict,
    clip_facts: dict | None = None,
    track_index: int = 2,
) -> dict:
    """Run ``search(query, limit)`` for each placeable row and shape the reply."""
    fps = float(timeline["fps"])
    for row in rows:
        if row.get("error") or row.get("record_frame") is None:
            continue
        found = search(row["query"], limit)
        row["candidates"] = candidate_rows(
            found.get("matches") or [], row["duration_frames"], fps, clip_facts
        )
        row["unindexed"] = found.get("unindexed")
    mark_reused(rows)
    placeable = [r for r in rows if r.get("candidates")]
    return {
        "timeline": timeline,
        "track_index": track_index,
        "requests": rows,
        "placeable": len(placeable),
        "place_with": (
            "look at each candidate's frame_path, pick one, then cutmaster_add_clips_to_track("
            f"[unique_id], track_type='video', track_index={track_index}, record_frame=record_frame, "
            "record_frame_mode='relative', start_frames=[start_frame], end_frames=[end_frame], "
            "timeline=<timeline id>); picture only, the dialogue stays on V1/A1; a passage that "
            "plays twice lists its other places under also_plays_at; when a candidate has shot, "
            "prefer a start_frame inside it (shot start/end are file seconds, good only to "
            "shot_resolution_s: keep away from an edge by that much); reused_in lists the "
            "other stretches that clip tops: pick something else for one of them"
        ),
    }
