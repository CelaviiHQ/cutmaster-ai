"""Dialogue audio that is not linked to the picked video (L8-E-004).

The main append takes ``track_index: 1, media_type: "both"``: whatever audio Resolve links to
the V1 item follows it. Dialogue on its own audio item (dual-system sound, a WAV on A1,
screen recordings) is dropped from the cut unless it happens to be the linked audio.

After the main append has been read back, this module looks, for each placed piece, at the
items on the source timeline's dialogue track (``run["audio_track"]``, the track the run
transcribed) that overlap the picked range and asks whether the new timeline already holds
that media across the piece's window. The decision is on the readback of the new timeline
(media pool id and overlap), not on an inference from a link: if the linked audio did not
land, that is mirrored as well. Transitions are left out through the one classifier
(``addressing.classify_items``). Items that are speed-changed or have no readable source
in-point are skipped with a warning, as in the v6 secondary pass.

Returns the positioned audio-only segments to append (``media_type: "audio"``, ``record_frame``
timeline-absolute). Linked-audio footage yields none.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ... import addressing
from ..media.frame_math import _source_fps
from .source_mapper import _item_clip_speed, item_source_in_frame, source_span_frames
from .subclips import SubclipSegment


def _dialogue_candidates(source_tl: Any, audio_track: int) -> list[Any]:
    if audio_track < 1 or audio_track > int(source_tl.GetTrackCount("audio") or 0):
        return []
    items = source_tl.GetItemListInTrack("audio", audio_track) or []
    kinds = addressing.classify_items(items, "audio")
    return [item for item, kind in zip(items, kinds, strict=True) if kind != "transition"]


def _free_track(
    busy: dict[int, list[tuple[int, int]]], start: int, end: int, first: int, count: int
) -> int:
    """Lowest audio track index ``>= first`` with nothing in ``[start, end)``; ``count + 1``
    (a track to create) when every existing one is taken there."""
    for index in range(first, count + 1):
        if all(end <= s or start >= e for s, e in busy.get(index, [])):
            return index
    return max(count, first - 1) + 1


def plan_audio_mirror(
    source_tl: Any,
    resolved: Sequence[Any],
    pieces: Sequence[Mapping[str, Any]],
    placed: Mapping[str, Any],
    placed_starts: Sequence[int | None],
    *,
    audio_track: int,
    tl_fps: float,
    reserve_tracks: int = 0,
) -> tuple[list[SubclipSegment], list[str]]:
    """Audio-only segments for dialogue the main append did not carry.

    ``resolved`` are the executor's ``ResolvedCutSegment`` models, ``pieces`` the planned
    pieces (``expected_frames`` is the width of each piece's window on the new timeline),
    ``placed`` the readback of the new timeline (:func:`readback.snapshot_timeline`) and
    ``placed_starts`` where each piece landed (``None`` = not placed: skipped). A mirrored
    item goes on the lowest audio track above ``reserve_tracks`` that is free across its
    span, or on the next new track (the caller creates it); ``reserve_tracks`` is the number
    of tracks the secondary-layer pass will fill, so the two never collide.

    Returns ``(segments, warnings)``.
    """
    segments: list[SubclipSegment] = []
    warnings: list[str] = []
    audio_rows = [
        r for r in placed["items"] if r["track_type"] == "audio" and r["kind"] != "transition"
    ]
    count = int(placed["tracks"].get("audio", 0))
    busy: dict[int, list[tuple[int, int]]] = {}
    for r in audio_rows:
        if r["start"] is not None and r["end"] is not None:
            busy.setdefault(r["track_index"], []).append((r["start"], r["end"]))
    candidates = _dialogue_candidates(source_tl, audio_track)
    if not candidates:
        return segments, warnings

    for seg, piece, new_start in zip(resolved, pieces, placed_starts, strict=True):
        if new_start is None:
            continue  # not placed: the accounting reports it
        window_end = new_start + int(piece["expected_frames"])
        for item in candidates:
            item_start, item_end = item.GetStart(), item.GetEnd()
            ovl_in = max(item_start, seg.timeline_start_frame)
            ovl_out = min(item_end, seg.timeline_end_frame)
            if ovl_out <= ovl_in:
                continue
            mp_item = item.GetMediaPoolItem()
            if mp_item is None:
                warnings.append(
                    f"audio track {audio_track}: item '{item.GetName()}' has no media pool item "
                    "(compound / nested) — dialogue not mirrored"
                )
                continue
            media_id = str(mp_item.GetUniqueId())
            record = new_start + (ovl_in - seg.timeline_start_frame)
            record_end = record + (ovl_out - ovl_in)
            if any(
                r["media_pool_id"] == media_id
                and r["start"] is not None
                and r["end"] is not None
                and r["start"] < min(record_end, window_end)
                and r["end"] > record
                for r in audio_rows
            ):
                continue  # the new timeline already has this dialogue under the piece
            if _item_clip_speed(item, mp_item) != 1.0:
                warnings.append(
                    f"audio track {audio_track}: item '{item.GetName()}' is speed-changed — "
                    "dialogue not mirrored"
                )
                continue
            left = item_source_in_frame(item)
            if left is None:
                warnings.append(
                    f"audio track {audio_track}: item '{item.GetName()}' has no readable source "
                    "in-point — dialogue not mirrored"
                )
                continue
            src_fps = _source_fps(mp_item, fallback=tl_fps) if tl_fps else 0.0
            ratio = src_fps / tl_fps if tl_fps and src_fps > 0 else 1.0
            clip_in = left + round((ovl_in - item_start) * ratio)
            clip_out = clip_in + (
                source_span_frames(ovl_out - ovl_in, src_fps, tl_fps)
                if tl_fps and src_fps > 0
                else round((ovl_out - ovl_in) * ratio)
            )
            track = _free_track(busy, record, record_end, reserve_tracks + 1, count)
            busy.setdefault(track, []).append((record, record_end))
            count = max(count, track)
            segments.append(
                {
                    "source_item_id": media_id,
                    "start_frame": int(clip_in),
                    "end_frame": int(clip_out),
                    "track_index": track,
                    "media_type": "audio",
                    "record_frame": int(record),
                }
            )
    return segments, warnings
