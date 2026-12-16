"""Map Director ``CutSegment[]`` timeline-seconds to source-clip frames.

The Director returns ``start_s`` / ``end_s`` in timeline-seconds relative to
the analysed timeline's start. To execute the plan we need to know, for each
segment: which media pool item is playing, and at what source in/out frames.

A Director segment may span multiple timeline items (for raw-dump timelines
with clips butted end-to-end, this is the common case — sentences cross
camera takes). We **auto-split**: one logical segment becomes N timeline
pieces, one per overlapping item. Each piece still plays back seamlessly
because the pieces are anchored at the same source frames that were on the
original timeline.

Reads Resolve; does not mutate anything. Safe for dry-run preview.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from ..core.director import CutSegment
from ..media.frame_math import _source_fps, _timeline_fps, _timeline_start_frame
from .source_mapper import _item_clip_speed, item_source_in_frame, source_span_frames


class ResolvedCutSegment(BaseModel):
    """A CutSegment enriched with the Resolve-specific fields needed to append.

    If the source Director segment crossed a timeline-item boundary, it
    becomes multiple ``ResolvedCutSegment`` entries in order, each with
    ``part_index`` / ``part_total`` set. UIs should render them as a group.
    """

    start_s: float
    end_s: float
    reason: str
    # Resolved via source walk:
    source_item_id: str
    source_item_name: str
    source_in_frame: int
    source_out_frame: int
    # Debug/UI:
    timeline_start_frame: int
    timeline_end_frame: int
    speed: float
    speed_ramped: bool
    # Split info — index within the originating Director segment
    part_index: int = 0
    part_total: int = 1
    warnings: list[str] = []


def _find_overlapping_pieces(
    items: list,
    seg_start_frame: int,
    seg_end_frame: int,
) -> tuple[list[tuple], list[str]]:
    """Return (pieces, skip_warnings) for items overlapping the given range.

    Items without a MediaPoolItem (Smooth Cut transitions, Fusion generators,
    adjustment clips, compounds, nested timelines) are skipped — they
    typically span only a handful of frames between real clips, so dropping
    them leaves the surrounding pieces intact and the audible cut unchanged.
    Each skip emits a warning string the caller can surface to the user.
    """
    pieces: list[tuple] = []
    skip_warnings: list[str] = []
    for item in items:
        item_start = item.GetStart()
        item_end = item.GetEnd()  # exclusive
        tl_in = max(item_start, seg_start_frame)
        tl_out = min(item_end, seg_end_frame)
        if tl_out <= tl_in:
            continue
        mp_item = item.GetMediaPoolItem()
        if mp_item is None:
            skip_warnings.append(
                f"skipped non-clip item '{item.GetName()}' at [{item_start}, {item_end}] "
                f"({item_end - item_start}f) — no media pool item "
                "(transition / generator / compound)"
            )
            continue
        pieces.append((item, mp_item, tl_in, tl_out))
    return pieces, skip_warnings


def _snap_frames(offsets: Sequence[Mapping[str, Any]] | None, index: int, side: str) -> int:
    """``offsets[index][side]["offset_frames"]`` (``cut_snap.snap_plan_boundaries``), else 0."""
    try:
        return int(offsets[index][side]["offset_frames"]) if offsets else 0
    except (KeyError, IndexError, TypeError, ValueError):
        return 0


def resolve_segments(
    tl,
    segments: list[CutSegment],
    *,
    video_track: int | None = None,
    offsets: Sequence[Mapping[str, Any]] | None = None,
) -> list[ResolvedCutSegment]:
    """Turn timeline-seconds segments into source-frame pieces.

    Cross-boundary segments are auto-split into per-item pieces. If the
    entire segment falls in a gap (no overlapping items on the picked
    video track), raises :class:`ValueError`.

    ``video_track`` is 1-based; ``None`` auto-picks via
    :func:`track_picker.pick_video_track`. ``offsets`` is ``snap_plan_boundaries(...)["offsets"]``
    (one row per segment): each segment's head and tail move by their ``offset_frames``
    (timeline frames, inside the gap they were scored in) before the pieces are cut, so every
    downstream frame (source range, timeline range, seconds) agrees. ``None`` changes nothing.
    """
    from .track_picker import pick_video_track

    if video_track is None:
        video_track = pick_video_track(tl)

    fps = _timeline_fps(tl)
    tl_start = _timeline_start_frame(tl)
    items = tl.GetItemListInTrack("video", video_track) or []

    out: list[ResolvedCutSegment] = []

    for seg_index, seg in enumerate(segments):
        seg_start_frame = (
            tl_start + round(seg.start_s * fps) + _snap_frames(offsets, seg_index, "start")
        )
        seg_end_frame = tl_start + round(seg.end_s * fps) + _snap_frames(offsets, seg_index, "end")

        if seg_end_frame <= seg_start_frame:
            raise ValueError(f"segment [{seg.start_s},{seg.end_s}]s has non-positive duration")

        pieces, skip_warnings = _find_overlapping_pieces(items, seg_start_frame, seg_end_frame)

        if not pieces:
            extra = f" ({'; '.join(skip_warnings)})" if skip_warnings else ""
            raise ValueError(
                f"segment [{seg.start_s:.3f},{seg.end_s:.3f}]s does not overlap "
                f"any item on video track 1{extra}"
            )

        # An item whose source in-point cannot be read is skipped with a warning:
        # defaulting it to 0 would place the source at the start of the file.
        readable: list[tuple] = []
        for item, mp_item, tl_in, tl_out in pieces:
            in_frame = item_source_in_frame(item)
            if in_frame is None:
                skip_warnings.append(
                    f"skipped item '{item.GetName()}' at [{item.GetStart()}, {item.GetEnd()}] — "
                    "source in-point unreadable (not a media-backed item)"
                )
                continue
            speed = _item_clip_speed(item, mp_item)
            if speed <= 0:
                # A freeze reads 0%, a reverse is negative, and a nested timeline item reads
                # 0% too (measured on 21.2.1.7): none is a forward source range.
                skip_warnings.append(
                    f"skipped item '{item.GetName()}' at [{item.GetStart()}, {item.GetEnd()}] — "
                    f"speed reads {speed * 100:g}% (freeze, reverse or nested timeline); "
                    "it cannot be cut as a source range"
                )
                continue
            readable.append((item, mp_item, tl_in, tl_out, in_frame, speed))
        if not readable:
            extra = f" ({'; '.join(skip_warnings)})" if skip_warnings else ""
            raise ValueError(
                f"segment [{seg.start_s:.3f},{seg.end_s:.3f}]s has no item with a readable "
                f"source in-point{extra}"
            )

        part_total = len(readable)
        for i, (item, mp_item, tl_in, tl_out, left_offset, speed) in enumerate(readable):
            offset_in_item = tl_in - item.GetStart()  # timeline-frames
            duration = tl_out - tl_in  # timeline-frames
            # Source-vs-timeline fps: AppendToTimeline wants startFrame/endFrame
            # in source-media frames. A 30 fps clip on a 24 fps timeline needs
            # its timeline-frame offsets scaled by source_fps / tl_fps, else
            # Resolve under-appends each piece by tl_fps/source_fps (the v2-6
            # bug that parked markers past the cut timeline's end).
            src_fps = _source_fps(mp_item, fallback=fps)
            fps_ratio = (src_fps / fps) if fps > 0 else 1.0

            src_in = left_offset + int(round(offset_in_item * fps_ratio * speed))
            if speed == 1.0:
                # Resolve floors a ranged append's duration when the media rate differs from
                # the timeline's (floor(N * tl_fps / src_fps), measured live), so the range is
                # sized to land on ``duration`` exactly, not on the nearest source frame.
                src_out = src_in + source_span_frames(duration, src_fps, fps)
            else:
                src_out = left_offset + int(round((offset_in_item + duration) * fps_ratio * speed))

            piece_start_s = (tl_in - tl_start) / fps
            piece_end_s = (tl_out - tl_start) / fps

            reason = seg.reason
            if part_total > 1:
                reason = (
                    f"{seg.reason} (part {i + 1}/{part_total})"
                    if seg.reason
                    else f"(part {i + 1}/{part_total})"
                )

            warnings: list[str] = list(skip_warnings) if i == 0 else []
            if speed != 1.0:
                warnings.append(f"speed-ramped source ({speed}×) — verify in viewer")
            if abs(src_fps - fps) > 0.01:
                warnings.append(
                    f"source fps {src_fps:.2f} differs from timeline fps "
                    f"{fps:.2f} — pieces placed at real-time"
                )

            out.append(
                ResolvedCutSegment(
                    start_s=piece_start_s,
                    end_s=piece_end_s,
                    reason=reason,
                    source_item_id=mp_item.GetUniqueId(),
                    source_item_name=mp_item.GetName(),
                    source_in_frame=src_in,
                    source_out_frame=src_out,
                    timeline_start_frame=tl_in,
                    timeline_end_frame=tl_out,
                    speed=speed,
                    speed_ramped=speed != 1.0,
                    part_index=i,
                    part_total=part_total,
                    warnings=warnings,
                )
            )

    return out
