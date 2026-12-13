"""v6 — Layer preservation across the editor pipeline's cut output.

The editor's executor appends V1+linked-A1 segments to the new cut
timeline. By default every V2+ video track (graphics, b-roll) and A2+
audio track (music, SFX) gets silently dropped because the executor
hardcodes ``track_index: 1`` + ``media_type: "both"``.

This module computes the *additional* append payloads needed to carry
those secondary-track items into the new cut at correctly-translated
positions. Pure Python over the Resolve API; no LLM, no schema change
to ``ResolvedCutSegment``.

Algorithm — for each picked V1 segment, find every item on V2+/A2+ that
overlaps the segment's source-timeline range, clip the item to the
overlap window, translate its position into new-timeline coordinates,
and emit a ``SubclipSegment`` carrying an explicit ``record_frame``.

The Phase 1.0 spike (api_verification.md §"Phase 1.0 spike") confirmed
``MediaPool.AppendToTimeline`` honours ``recordFrame`` exactly — items
land at the requested new-timeline frame, not sequentially.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from ..media.frame_math import _source_fps, _timeline_fps
from .segments import ResolvedCutSegment
from .source_mapper import _item_clip_speed, item_source_in_frame, source_span_frames
from .subclips import SubclipSegment

log = logging.getLogger("cutmaster-ai.cutmaster.resolve_ops.secondary_tracks")

# Tracks the helper considers "primary" — already handled by the main
# V1+A1 append in execute.py. Indices are 1-based per Resolve convention.
_PRIMARY_VIDEO_TRACK = 1
_PRIMARY_AUDIO_TRACK = 1


def _new_tl_segment_starts(resolved: list[ResolvedCutSegment], new_tl_start: int) -> list[int]:
    """Compute the new-timeline start frame for each picked segment.

    The main executor appends segments sequentially (no ``recordFrame``),
    so segment K lands at ``new_tl_start + sum(durations[:K])``.

    Speed-ramped segments are skipped — the new-timeline duration for a
    ramped segment doesn't equal its source duration, and translating
    overlapping V2+ items into that domain is out of Phase 1 scope.
    Callers should check for ``None`` in the returned list and skip those
    segments' overlap work.
    """
    starts: list[int | None] = []
    cursor = new_tl_start
    for seg in resolved:
        if seg.speed_ramped or seg.speed != 1.0:
            starts.append(None)
            # Still advance the cursor by an approximate amount so subsequent
            # segments land somewhere reasonable. Source-frame delta is the
            # safest available estimate.
            cursor += seg.timeline_end_frame - seg.timeline_start_frame
            continue
        starts.append(cursor)
        cursor += seg.timeline_end_frame - seg.timeline_start_frame
    return starts  # type: ignore[return-value]  # mixed list typed simply


def collect_secondary_track_overlaps(
    source_tl: Any,
    new_tl: Any,
    resolved: list[ResolvedCutSegment],
    placed_starts: Sequence[int | None] | None = None,
) -> tuple[list[SubclipSegment], list[str]]:
    """Return SubclipSegments for every V2+/A2+ item overlapping a picked range.

    Args:
        source_tl: the source Resolve Timeline (read-only)
        new_tl: the destination Resolve Timeline (used for its
            ``GetStartFrame()``)
        resolved: the executor's resolved cut segments
        placed_starts: where the readback found each piece on the new timeline, one
            timeline-absolute start frame per entry of ``resolved`` (``None`` for a piece
            the readback did not find). ``None`` (the default) keeps the planned cursor:
            every piece assumed placed at exactly its source-timeline duration, one after
            another. A piece the readback shows as not placed is skipped with a warning
            instead of getting layers positioned over empty timeline.

    Returns:
        ``(segments, warnings)``. ``segments`` is the list to feed to
        ``append_subclips_with_ranges``; ``warnings`` is a list of
        human-readable issues to surface in the run's event log.
    """
    if not resolved:
        return [], []

    segments_out: list[SubclipSegment] = []
    warnings: list[str] = []

    unplaced: set[int] = set()
    if placed_starts is None:
        seg_new_starts = _new_tl_segment_starts(resolved, new_tl.GetStartFrame())
    else:
        if len(placed_starts) != len(resolved):
            raise ValueError(
                f"placed_starts has {len(placed_starts)} entries for {len(resolved)} segments"
            )
        seg_new_starts = []
        for seg_idx, (seg, start) in enumerate(zip(resolved, placed_starts, strict=True)):
            if start is None:
                unplaced.add(seg_idx)
                warnings.append(
                    f"picked segment #{seg_idx} was not placed on the new timeline (readback) "
                    "— layers over it skipped"
                )
                seg_new_starts.append(None)
            elif seg.speed_ramped or seg.speed != 1.0:
                seg_new_starts.append(None)  # retimed: reported per item below
            else:
                seg_new_starts.append(int(start))
    try:
        tl_fps: float | None = _timeline_fps(source_tl)
    except Exception:
        tl_fps = None

    for track_type in ("video", "audio"):
        n_tracks = source_tl.GetTrackCount(track_type)
        primary = _PRIMARY_VIDEO_TRACK if track_type == "video" else _PRIMARY_AUDIO_TRACK
        for track_idx in range(primary + 1, n_tracks + 1):
            items = source_tl.GetItemListInTrack(track_type, track_idx) or []
            for item in items:
                item_start = item.GetStart()  # absolute source-tl frame
                item_end = item.GetEnd()  # exclusive
                mp_item = item.GetMediaPoolItem()
                if mp_item is None:
                    warnings.append(
                        f"{track_type} track {track_idx}: item '{item.GetName()}' "
                        f"[{item_start}, {item_end}] has no MediaPoolItem "
                        "(generator / compound / fusion) — skipped"
                    )
                    continue
                source_item_id = mp_item.GetUniqueId()
                # Source frame at item_start, in the media's own rate. ``None`` when the
                # read fails: defaulting to 0 would put the source at the file's start.
                left_offset = item_source_in_frame(item)
                if left_offset is None:
                    warnings.append(
                        f"{track_type} track {track_idx}: item '{item.GetName()}' "
                        f"[{item_start}, {item_end}] has no readable source in-point — skipped"
                    )
                    continue
                if _item_clip_speed(item, mp_item) != 1.0:
                    warnings.append(
                        f"{track_type} track {track_idx}: item '{item.GetName()}' "
                        f"[{item_start}, {item_end}] is speed-changed — skipped "
                        "(source ranges of retimed items are not translated)"
                    )
                    continue
                # Timeline frames -> source frames: the item's media can run at another rate.
                src_fps = _source_fps(mp_item, fallback=tl_fps or 0.0) if tl_fps else 0.0
                ratio = src_fps / tl_fps if tl_fps and src_fps > 0 else 1.0

                for seg_idx, seg in enumerate(resolved):
                    seg_in = seg.timeline_start_frame
                    seg_out = seg.timeline_end_frame
                    # Open-interval overlap
                    if item_end <= seg_in or item_start >= seg_out:
                        continue
                    new_seg_start = seg_new_starts[seg_idx]
                    if seg_idx in unplaced:
                        continue  # reported once, above
                    if new_seg_start is None:
                        warnings.append(
                            f"{track_type} track {track_idx}: item "
                            f"'{item.GetName()}' overlaps a speed-ramped picked "
                            f"segment (#{seg_idx}, speed={seg.speed}) — skipped "
                            "for that range (deferred to a future release)"
                        )
                        continue

                    # Clip the item's source-timeline range to the overlap window.
                    ovl_in = max(item_start, seg_in)
                    ovl_out = min(item_end, seg_out)
                    if ovl_out <= ovl_in:
                        continue
                    # Source-clip frame range corresponding to the overlap.
                    clip_in = left_offset + round((ovl_in - item_start) * ratio)
                    clip_out = clip_in + (
                        source_span_frames(ovl_out - ovl_in, src_fps, tl_fps)
                        if tl_fps and src_fps > 0
                        else round((ovl_out - ovl_in) * ratio)
                    )
                    # New-timeline position: same offset into the picked segment.
                    record_frame = new_seg_start + (ovl_in - seg_in)

                    segments_out.append(
                        {
                            "source_item_id": source_item_id,
                            "start_frame": int(clip_in),
                            "end_frame": int(clip_out),
                            "track_index": track_idx,
                            "media_type": "video" if track_type == "video" else "audio",
                            "record_frame": int(record_frame),
                        }
                    )

    log.info(
        "secondary-track overlap collection done: %d segments across %d picks, %d warnings",
        len(segments_out),
        len(resolved),
        len(warnings),
    )
    return segments_out, warnings
