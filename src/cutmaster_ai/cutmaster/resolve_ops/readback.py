"""Post-assembly readback and planned-versus-placed accounting (L8-E-002).

``AppendToTimeline`` can drop colliding records without an error, return items whose ids
are unreadable, return fewer items than were sent, and an errored chunk's placements can
vanish on save. So after the cut is built the new timeline is read back and compared with
the plan: :func:`snapshot_timeline` reads it (never trusting item ids), :func:`build_accounting`
compares it with what the plan asked for, :func:`compact_accounting` makes the payload small,
and :func:`check_durability` saves the project and re-reads the counts.

Nothing here raises for a Resolve refusal that the caller can act on: a readback that cannot
be done is reported as ``verified: false``, never as success.

The gaps/overlaps pass is the shared comparator in ``workflows/assembly.py``
(``track_gaps_and_overlaps``); this module keeps what is specific to the cut pipeline: the
planned list from ``resolved_segments``, the rate tolerance, matching, durability and the
compact payload.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ... import addressing, compat
from ... import readback as l0_readback
from ...errors import api_has
from ..media.frame_math import _source_fps
from .source_mapper import item_source_in_frame

log = logging.getLogger("cutmaster-ai.cutmaster.resolve_ops.readback")

#: Compact payload: this many pieces/gaps/overlaps from each end of the full list.
SAMPLE = 5
#: One frame of slack per piece when the media rate differs from the timeline's (R-011).
MIXED_RATE_TOLERANCE = 1
_RATE_EPSILON = 0.01

COUNT_DISAGREES = "PLACED COUNT DISAGREES WITH THE PLAN"


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def _get(obj: Any, method: str, *args: Any) -> Any:
    """``obj.method(*args)`` or ``None`` when the call is missing or raises."""
    fn = getattr(obj, method, None)
    if not callable(fn):
        return None
    try:
        return fn(*args)
    except Exception:
        return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value)


def _snapshot_row(item: Any, kind: str, track_type: str, index: int, tl_start: int) -> dict:
    start, end = _int_or_none(_get(item, "GetStart")), _int_or_none(_get(item, "GetEnd"))
    pool = _get(item, "GetMediaPoolItem")
    pool_id = _get(pool, "GetUniqueId") if pool else None
    return {
        "track_type": track_type,
        "track_index": index,
        "item_id": _get(item, "GetUniqueId") or "",  # informational: appended items can read ''
        "name": _get(item, "GetName") or "",
        "kind": kind,
        "start": start,
        "end": end,
        "start_relative": None if start is None else start - tl_start,
        "end_relative": None if end is None else end - tl_start,
        # File-relative source frames; None for an item that is not media-backed (21.2.1).
        "source_in": None if kind == "transition" else item_source_in_frame(item),
        "media_pool_id": str(pool_id) if pool_id else None,
    }


def snapshot_timeline(tl: Any) -> dict:
    """One pass over every video and audio track of ``tl``.

    ``{timeline_id, start_frame, tracks: {video: n, audio: n}, items: [row, ...]}``. A row is
    ``{track_type, track_index, item_id, name, kind, start, end, start_relative, end_relative,
    source_in, media_pool_id}``: ``kind`` is ``clip``, ``generator`` or ``transition`` (a
    transition is kept as a row but never counted as a clip), ``start``/``end`` are
    timeline-absolute with ``end`` exclusive, ``source_in`` is ``GetSourceStartFrame()`` (None
    when unreadable) and ``media_pool_id`` identifies the media; ``item_id`` is informational
    only. Reads through the handle: it never switches the current timeline.
    """
    tl_start = addressing.timeline_start_frame(tl)
    tracks: dict[str, int] = {}
    rows: list[dict] = []
    for track_type in ("video", "audio"):
        count = int(_get(tl, "GetTrackCount", track_type) or 0)
        tracks[track_type] = count
        for index in range(1, count + 1):
            listed = _get(tl, "GetItemListInTrack", track_type, index) or []
            kinds = addressing.classify_items(listed, track_type)
            for item, kind in zip(listed, kinds, strict=True):
                rows.append(_snapshot_row(item, kind, track_type, index, tl_start))
    return {
        "timeline_id": _get(tl, "GetUniqueId"),
        "start_frame": tl_start,
        "tracks": tracks,
        "items": rows,
    }


def placed_counts(snapshot: Mapping[str, Any]) -> dict[str, int]:
    """Non-transition item count per track, keyed ``"video 1"``, ``"audio 2"``..."""
    out: dict[str, int] = {}
    for row in snapshot["items"]:
        if row["kind"] == "transition":
            continue
        key = f"{row['track_type']} {row['track_index']}"
        out[key] = out.get(key, 0) + 1
    return out


# ---------------------------------------------------------------------------
# The plan side
# ---------------------------------------------------------------------------


def _has_audio(clip: Any) -> bool:
    """False only when the clip reports zero audio channels; unreadable reads as 'has audio'."""
    try:
        raw = compat.get_clip_property(clip, "Audio Ch") if clip is not None else None
        return not (raw is not None and int(float(raw)) <= 0)
    except Exception:
        return True


def planned_from_resolved(
    resolved: Iterable[Mapping[str, Any]],
    *,
    tl_fps: float,
    start_frame: int,
    clips_by_id: Mapping[str, Any] | None = None,
) -> dict:
    """The plan side of the accounting, from ``plan["resolved_segments"]``.

    ``{start_frame, pieces: [...], extras: []}``. A piece is ``{index, source_item_id,
    source_in, expected_frames, tolerance, audio}``. ``expected_frames`` is the length
    ``AppendToTimeline`` gives a ranged append, ``floor(N * tl_fps / src_fps)`` for ``N``
    source frames, which differs from the source-timeline span of a speed-ramped piece
    (the append carries no retime). ``tolerance`` is one frame when the media rate differs
    from the timeline's. ``audio`` is whether linked audio is expected (False only for a
    clip that reports no audio channels).
    """
    clips = clips_by_id or {}
    pieces = []
    for index, piece in enumerate(resolved):
        sid = str(piece["source_item_id"])
        clip = clips.get(sid)
        src_fps = _source_fps(clip, fallback=tl_fps) if clip is not None else float(tl_fps)
        n = int(piece["source_out_frame"]) - int(piece["source_in_frame"])
        if src_fps > 0 and tl_fps > 0:
            expected = addressing.source_frames_to_timeline(src_fps, tl_fps, n)
            mixed = abs(src_fps - tl_fps) > _RATE_EPSILON
        else:
            expected, mixed = n, False
        pieces.append(
            {
                "index": index,
                "source_item_id": sid,
                "source_in": int(piece["source_in_frame"]),
                "expected_frames": int(expected),
                "tolerance": MIXED_RATE_TOLERANCE if mixed else 0,
                "audio": _has_audio(clip) if clip is not None else True,
            }
        )
    return {"start_frame": int(start_frame), "pieces": pieces, "extras": []}


def extras_from_segments(segments: Iterable[Mapping[str, Any]], label: str) -> list[dict]:
    """Planned placements for positioned appends (secondary layers, mirrored dialogue audio).

    Each ``SubclipSegment`` with a ``record_frame`` becomes ``{track_type, track_index,
    start, source_item_id, label}`` (``start`` timeline-absolute). A ``both`` segment counts
    as video only; these appends are always ``video`` or ``audio``.
    """
    out = []
    for seg in segments:
        record = seg.get("record_frame")
        if record is None:
            continue
        kind = "audio" if seg.get("media_type") == "audio" else "video"
        out.append(
            {
                "track_type": kind,
                "track_index": int(seg.get("track_index", 1)),
                "start": int(record),
                "source_item_id": str(seg["source_item_id"]),
                "label": label,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _match_pieces(pieces: list[dict], video1: list[dict], tl_start: int) -> list[int | None]:
    """For each planned piece, the index into ``video1`` of the item that is it, or ``None``.

    Matching never trusts item ids: media pool id plus source in-point first, then media id
    alone (nearest to the expected start), so a wrong in-point is reported as that rather
    than as a missing piece.
    """
    used: set[int] = set()
    matched: list[int | None] = [None] * len(pieces)
    cursor = tl_start
    want_starts = []
    for piece in pieces:
        want_starts.append(cursor)
        cursor += piece["expected_frames"]
    for exact in (True, False):
        for n, piece in enumerate(pieces):
            if matched[n] is not None:
                continue
            best: tuple[int, int] | None = None
            for k, row in enumerate(video1):
                if k in used or row["media_pool_id"] != piece["source_item_id"]:
                    continue
                if exact and row["source_in"] != piece["source_in"]:
                    continue
                gap = abs((row["start"] or 0) - want_starts[n])
                if best is None or gap < best[0]:
                    best = (gap, k)
                if exact:
                    break  # first in track order wins among identical candidates
            if best is not None:
                matched[n] = best[1]
                used.add(best[1])
    return matched


def _track_table(planned: dict, snapshot: Mapping[str, Any]) -> dict:
    planned_by: dict[str, int] = {}
    for piece in planned["pieces"]:
        planned_by["video 1"] = planned_by.get("video 1", 0) + 1
        if piece["audio"]:
            planned_by["audio 1"] = planned_by.get("audio 1", 0) + 1
    for extra in planned["extras"]:
        key = f"{extra['track_type']} {extra['track_index']}"
        planned_by[key] = planned_by.get(key, 0) + 1
    placed_by = placed_counts(snapshot)
    table: dict[str, dict] = {}
    for track_type in ("video", "audio"):
        by_track: dict[str, dict] = {}
        keys = {k for k in (*planned_by, *placed_by) if k.startswith(track_type + " ")}
        for key in sorted(keys, key=lambda k: int(k.split()[1])):
            want, got = planned_by.get(key, 0), placed_by.get(key, 0)
            by_track[key.split()[1]] = {"planned": want, "placed": got, "delta": got - want}
        table[track_type] = {
            "planned": sum(v["planned"] for v in by_track.values()),
            "placed": sum(v["placed"] for v in by_track.values()),
            "delta": sum(v["delta"] for v in by_track.values()),
            "by_track": by_track,
            "readback": True,
        }
    return table


def build_accounting(planned: dict, placed: Mapping[str, Any]) -> dict:
    """Compare the plan with a :func:`snapshot_timeline`; the full diff.

    ``planned`` is :func:`planned_from_resolved` (plus ``extras`` for positioned appends);
    ``placed`` is the snapshot. Returns::

        {verified, readback: True, tracks: {video|audio: {planned, placed, delta, by_track,
         readback}}, duration: {planned_frames, placed_frames, delta, tolerance_frames,
         within_tolerance}, pieces: [...], extras: [...], unplanned: [...], gaps, overlaps,
         placed_starts: [abs start or None per planned piece], notes, warnings}

    A piece row is ``{index, source_item_id, planned_start, planned_end, placed_start,
    placed_end, status, problems}`` with ``status`` ``ok``, ``missing`` or ``differs``.
    ``verified`` is False on any count disagreement, any piece that is missing or differs,
    a V1 gap or any overlap, or a duration outside the tolerance. Transitions are never
    counted. Disagreements add a note starting with "PLACED COUNT DISAGREES WITH THE PLAN".
    """
    from ...workflows.assembly import track_gaps_and_overlaps  # lazy: assembly imports subclips

    tl_start = int(planned["start_frame"])
    items = [r for r in placed["items"] if r["kind"] != "transition"]
    video1 = sorted(
        (r for r in items if r["track_type"] == "video" and r["track_index"] == 1),
        key=lambda r: (r["start"] is None, r["start"] or 0),
    )
    pieces = planned["pieces"]
    matched = _match_pieces(pieces, video1, tl_start)

    notes: list[str] = []
    piece_rows: list[dict] = []
    placed_starts: list[int | None] = []
    cursor = tl_start
    for piece, k in zip(pieces, matched, strict=True):
        want_start, want_end = cursor, cursor + piece["expected_frames"]
        cursor = want_end
        row: dict[str, Any] = {
            "index": piece["index"],
            "source_item_id": piece["source_item_id"],
            "planned_start": want_start,
            "planned_end": want_end,
            "placed_start": None,
            "placed_end": None,
            "status": "missing",
            "problems": ["not on the timeline"],
        }
        placed_starts.append(None)
        if k is not None:
            got = video1[k]
            problems = []
            if got["start"] != want_start:
                problems.append("start")
            length = None if None in (got["start"], got["end"]) else got["end"] - got["start"]
            if length is None or abs(length - piece["expected_frames"]) > piece["tolerance"]:
                problems.append("length")
            if got["source_in"] is not None and got["source_in"] != piece["source_in"]:
                problems.append("source_in")
            row.update(
                placed_start=got["start"],
                placed_end=got["end"],
                status="differs" if problems else "ok",
                problems=problems,
            )
            placed_starts[-1] = got["start"]
        piece_rows.append(row)

    tracks = _track_table(planned, placed)

    placed_v1_frames = sum(
        (r["end"] - r["start"]) for r in video1 if r["start"] is not None and r["end"] is not None
    )
    planned_frames = sum(p["expected_frames"] for p in pieces)
    tolerance = sum(p["tolerance"] for p in pieces)
    duration = {
        "planned_frames": planned_frames,
        "placed_frames": placed_v1_frames,
        "delta": placed_v1_frames - planned_frames,
        "tolerance_frames": tolerance,
        "within_tolerance": abs(placed_v1_frames - planned_frames) <= tolerance,
    }

    extras_rows = _account_extras(planned["extras"], items)
    claimed = {k for k in matched if k is not None}
    unplanned = [
        {
            "track": "video 1",
            "name": r["name"],
            "start": r["start_relative"],
            "end": r["end_relative"],
            "kind": r["kind"],
        }
        for k, r in enumerate(video1)
        if k not in claimed
    ]

    snapshot_for_gaps = {"items": [r for r in placed["items"] if r["kind"] != "transition"]}
    gaps, overlaps = track_gaps_and_overlaps(snapshot_for_gaps)
    v1_gaps = [g for g in gaps if g["track"] == "video 1"]

    for table_type, table in tracks.items():
        for key, counts in table["by_track"].items():
            if counts["delta"]:
                notes.append(
                    f"{COUNT_DISAGREES}: {table_type} {key} planned {counts['planned']}, "
                    f"placed {counts['placed']}"
                )
    missing = [r for r in piece_rows if r["status"] == "missing"]
    differing = [r for r in piece_rows if r["status"] == "differs"]
    if missing:
        notes.append(f"{len(missing)} planned piece(s) are not on the timeline")
    if differing:
        notes.append(
            f"{len(differing)} piece(s) are not where the plan put them "
            f"({', '.join(sorted({p for r in differing for p in r['problems']}))})"
        )
    if not duration["within_tolerance"]:
        notes.append(
            f"cut length is {placed_v1_frames} frames, plan says {planned_frames} "
            f"(tolerance {tolerance})"
        )
    if v1_gaps:
        notes.append(f"{len(v1_gaps)} gap(s) on video 1")
    if overlaps:
        notes.append(f"{len(overlaps)} overlap(s) on the timeline")
    bad_extras = [r for r in extras_rows if r["status"] != "ok"]
    if bad_extras:
        notes.append(f"{len(bad_extras)} layer/audio placement(s) are not where the plan put them")

    verified = not (
        any(t["delta"] for t in tracks.values())
        or missing
        or differing
        or bad_extras
        or v1_gaps
        or overlaps
        or not duration["within_tolerance"]
    )
    return {
        "verified": verified,
        "readback": True,
        "tracks": tracks,
        "duration": duration,
        "pieces": piece_rows,
        "extras": extras_rows,
        "unplanned": unplanned,
        "gaps": gaps,
        "overlaps": overlaps,
        "placed_starts": placed_starts,
        "notes": notes,
        "warnings": [],
    }


def _account_extras(extras: list[dict], items: list[dict]) -> list[dict]:
    """Each positioned placement: is there an item of that media on that track at that frame."""
    rows = []
    used: set[int] = set()
    for extra in extras:
        found = None
        for k, row in enumerate(items):
            if (
                k not in used
                and row["track_type"] == extra["track_type"]
                and row["track_index"] == extra["track_index"]
                and row["media_pool_id"] == extra["source_item_id"]
                and row["start"] == extra["start"]
            ):
                found = k
                break
        if found is not None:
            used.add(found)
        rows.append(
            {
                "label": extra["label"],
                "track": f"{extra['track_type']} {extra['track_index']}",
                "source_item_id": extra["source_item_id"],
                "planned_start": extra["start"],
                "status": "ok" if found is not None else "missing",
            }
        )
    return rows


def unreadable_accounting(reason: str) -> dict:
    """The accounting of a run whose readback could not be done: never success."""
    return {
        "verified": False,
        "readback": False,
        "tracks": {},
        "duration": None,
        "pieces": [],
        "extras": [],
        "unplanned": [],
        "gaps": [],
        "overlaps": [],
        "placed_starts": [],
        "notes": [f"placement not verified: {reason}"],
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# Durability
# ---------------------------------------------------------------------------


def check_durability(
    tl: Any,
    before: Mapping[str, Any],
    pm: Any,
    project: Any,
    *,
    snapshot: Callable[[Any], dict] = snapshot_timeline,
) -> tuple[bool | str, str | None]:
    """Save the project, re-read ``tl`` and compare the per-track counts with ``before``.

    Returns ``(durable, note)``: ``True`` when the counts survived the save, ``False`` when
    they differ (a placement that vanished on save), ``"not_checked"`` when the project could
    not be saved (untitled, no project manager, a save that returned False or raised).
    """
    if pm is None or not api_has(pm, "SaveProject"):
        return "not_checked", "durability not checked: no project manager to save with"
    try:
        saved = l0_readback.save_project_if_safe(pm, project)
    except Exception as exc:
        return "not_checked", f"durability not checked: SaveProject raised ({exc})"
    if not saved.get("saved"):
        why = saved.get("skipped") or "SaveProject returned False"
        return "not_checked", f"durability not checked: {why}"
    try:
        after = snapshot(tl)
    except Exception as exc:
        return "not_checked", f"durability not checked: re-read after save failed ({exc})"
    want, got = placed_counts(before), placed_counts(after)
    if want != got:
        return False, f"item counts changed after SaveProject: before {want}, after {got}"
    return True, None


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------


def _head_tail(rows: list, sample: int) -> dict:
    if len(rows) <= 2 * sample:
        return {"count": len(rows), "head": list(rows), "tail": []}
    return {"count": len(rows), "head": rows[:sample], "tail": rows[-sample:]}


def compact_accounting(full: Mapping[str, Any], sample: int = SAMPLE) -> dict:
    """The execute payload: counts and verdicts, plus a head/tail sample of each long list.

    ``pieces``, ``extras``, ``gaps``, ``overlaps`` and ``unplanned`` become ``{count, head,
    tail}`` (``head`` holds every row when there are at most ``2 * sample``); ``pieces`` also
    carries ``mismatched`` and ``mismatches`` (the rows that are not ``ok``, up to
    ``2 * sample``). The full diff is ``accounting_full`` in the execute result. Everything
    else is carried unchanged.
    """
    out = dict(full)
    pieces = list(full.get("pieces") or [])
    bad = [r for r in pieces if r["status"] != "ok"]
    out["pieces"] = {
        **_head_tail(pieces, sample),
        "mismatched": len(bad),
        "mismatches": bad[: 2 * sample],
    }
    extras = list(full.get("extras") or [])
    out["extras"] = {
        **_head_tail(extras, sample),
        "mismatched": sum(1 for r in extras if r["status"] != "ok"),
    }
    for key in ("gaps", "overlaps", "unplanned"):
        out[key] = _head_tail(list(full.get(key) or []), sample)
    out.pop("placed_starts", None)  # internal: the executor's, kept in the full record only
    return out
