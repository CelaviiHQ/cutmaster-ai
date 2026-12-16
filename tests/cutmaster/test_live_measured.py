"""Behaviour measured on Resolve Studio 21.2.1.7 (L8 live verification), pinned offline.

Each test names the measurement it encodes; the rows are in ``api_verification.md``
under "L8 CutMaster Pipeline".
"""

from __future__ import annotations

import pytest

from cutmaster_ai.cutmaster.core.director import CutSegment
from cutmaster_ai.cutmaster.resolve_ops.segments import resolve_segments
from cutmaster_ai.cutmaster.resolve_ops.source_mapper import (
    _item_clip_speed,
    source_span_frames,
    timeline_time_to_source,
)

TL = 24000 / 1001  # 23.976 timeline, as in the scratch project


# --- the floor rule: placed = floor(N * tl_fps / src_fps) -----------------------

# (source fps, requested source frames N, placed timeline frames), copied from the
# live sweep of AppendToTimeline on a 23.976 timeline.
MEASURED = [
    (29.97, 31, 24),
    (29.97, 46, 36),
    (29.97, 76, 60),
    (30.0, 15, 11),
    (30.0, 30, 23),
    (30.0, 60, 47),
    (25.0, 25, 23),
    (25.0, 31, 29),
    (25.0, 50, 47),
    (24.0, 12, 11),
    (24.0, 48, 47),
    (24.0, 97, 96),
    (23.976, 97, 97),
]


@pytest.mark.parametrize(("src", "n", "placed"), MEASURED)
def test_the_floor_rule_matches_every_measured_row(src, n, placed):
    from cutmaster_ai.addressing import source_frames_to_timeline

    assert source_frames_to_timeline(src, TL, n) == placed


@pytest.mark.parametrize("src", [24.0, 25.0, 29.97, 30.0, 23.976, 60.0])
def test_span_is_the_smallest_range_that_places_the_planned_duration(src):
    from cutmaster_ai.addressing import source_frames_to_timeline

    for duration in range(1, 250):
        n = source_span_frames(duration, src, TL)
        assert source_frames_to_timeline(src, TL, n) == duration
        assert n == 1 or source_frames_to_timeline(src, TL, n - 1) < duration


def test_same_rate_span_is_the_duration():
    for duration in (1, 7, 48, 1000):
        assert source_span_frames(duration, 24.0, 24.0) == duration
        assert source_span_frames(duration, TL, TL) == duration


def test_rounding_to_the_nearest_frame_was_one_short():
    # 24 fps media on the 23.976 timeline: a 24-frame piece asked for 24 source frames
    # placed 23 on Resolve; the span asks for 25.
    assert source_span_frames(24, 24.0, TL) == 25
    assert source_span_frames(12, 30.0, TL) == 16


def test_retimed_item_keeps_the_rounded_conversion():
    assert source_span_frames(48, 24.0, 24.0, speed=0.5) == 24


# --- GetSpeed -------------------------------------------------------------------


class SpeedItem:
    def __init__(self, got):
        self._got = got

    def GetSpeed(self):
        return self._got


@pytest.mark.parametrize(
    ("got", "ratio"),
    [
        ({"Percentage": 100.0}, 1.0),
        ({"Percentage": 50.0}, 0.5),
        ({"Percentage": 200.0}, 2.0),
        ({"Percentage": 25.0}, 0.25),
        ({"Percentage": 149.99999999999997}, 1.5),
        ({"Percentage": 100.0, "PitchCorrection": True}, 1.0),
        ({"Percentage": 0.0}, 0.0),  # a freeze, and a nested timeline item
        ({"Percentage": -100.0}, -1.0),  # a reverse
    ],
)
def test_get_speed_percentage_is_the_retime_reading(got, ratio):
    assert _item_clip_speed(SpeedItem(got), None) == ratio


@pytest.mark.parametrize("got", [False, None, {}, {"Percentage": None}, {"Percentage": True}])
def test_get_speed_that_answers_nothing_falls_through_to_the_other_reads(got):
    # generators and transitions answer False on 21.2.1.7
    assert _item_clip_speed(SpeedItem(got), None) == 1.0


# --- fake timeline for resolve_segments -------------------------------------------


class Pool:
    def __init__(self, uid, fps):
        self._uid, self._fps = uid, fps

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return f"{self._uid}.mov"

    def GetClipProperty(self, key=None):
        props = {"FPS": str(self._fps), "Speed": None}
        return props if key is None else props.get(key)


class Item:
    def __init__(self, start, end, pool, *, ss, lo, speed=None):
        self._start, self._end, self._pool = start, end, pool
        self._ss, self._lo, self._speed = ss, lo, speed

    def GetStart(self):
        return self._start

    def GetEnd(self):
        return self._end

    def GetName(self):
        return "item"

    def GetMediaPoolItem(self):
        return self._pool

    def GetSourceStartFrame(self):
        return self._ss

    def GetLeftOffset(self):
        return self._lo

    def GetSpeed(self):
        return self._speed if self._speed is not None else {"Percentage": 100.0}

    def GetProperty(self, key=None):
        return False


class Timeline:
    def __init__(self, items, fps=TL, start=86400):
        self._items, self._fps, self._start = items, fps, start

    def GetSetting(self, key):
        return self._fps if key == "timelineFrameRate" else None

    def GetSettings(self):
        return {"timelineFrameRate": self._fps}

    def GetStartFrame(self):
        return self._start

    def GetTrackCount(self, kind):
        return 1 if kind == "video" else 0

    def GetItemListInTrack(self, kind, index):
        return self._items if (kind, index) == ("video", 1) else []


def test_every_piece_of_a_mixed_rate_cut_places_at_its_planned_length():
    """A 29.97 clip trimmed to start at source frame 30 sits on the timeline with
    GetLeftOffset 24 (timeline frames) and GetSourceStartFrame 30 (source frames)."""
    from cutmaster_ai.addressing import source_frames_to_timeline

    item = Item(86400, 86448, Pool("tc", 29.97), ss=30, lo=24)
    tl = Timeline([item])
    segs = [CutSegment(start_s=0.5, end_s=1.5, reason="a"), CutSegment(start_s=1.6, end_s=1.9)]
    pieces = resolve_segments(tl, segs)
    for piece in pieces:
        planned = piece.timeline_end_frame - piece.timeline_start_frame
        span = piece.source_out_frame - piece.source_in_frame
        assert source_frames_to_timeline(29.97, TL, span) == planned
    # in-point from GetSourceStartFrame (30), not GetLeftOffset (24): 12 timeline frames
    # into the item is 15 source frames
    assert pieces[0].source_in_frame == 30 + 15


@pytest.mark.parametrize("percent", [0.0, -100.0])
def test_a_freeze_or_reverse_item_is_skipped_with_the_reason(percent):
    frozen = Item(86400, 86448, Pool("a", 24.0), ss=10, lo=10, speed={"Percentage": percent})
    normal = Item(86448, 86520, Pool("b", 24.0), ss=0, lo=0)
    pieces = resolve_segments(
        Timeline([frozen, normal], fps=24.0), [CutSegment(start_s=1.0, end_s=2.5, reason="x")]
    )
    assert [p.source_item_id for p in pieces] == ["b"]
    assert any("freeze, reverse or nested timeline" in w for w in pieces[0].warnings)


def test_a_segment_over_only_a_frozen_item_is_refused():
    frozen = Item(86400, 86520, Pool("a", 24.0), ss=10, lo=10, speed={"Percentage": 0.0})
    with pytest.raises(ValueError, match="readable"):
        resolve_segments(Timeline([frozen], fps=24.0), [CutSegment(start_s=1.0, end_s=2.0)])


def test_a_retimed_item_still_resolves_at_its_speed():
    # 50% speed: 24 timeline frames cover 12 source frames
    item = Item(86400, 86520, Pool("a", 24.0), ss=0, lo=0, speed={"Percentage": 50.0})
    [piece] = resolve_segments(
        Timeline([item], fps=24.0), [CutSegment(start_s=1.0, end_s=2.0, reason="")]
    )
    assert piece.speed == 0.5 and piece.speed_ramped is True
    assert (piece.source_in_frame, piece.source_out_frame) == (12, 24)


# --- time -> source on a mixed-rate item ---------------------------------------------


def test_time_to_source_scales_the_offset_by_the_media_rate():
    """29.97 media on the 23.976 timeline: 12 timeline frames in is 15 source frames."""
    item = Item(86400, 86448, Pool("tc", 29.97), ss=30, lo=24)
    got = timeline_time_to_source(Timeline([item]), 0.5)  # frame 86412 -> offset 12
    assert got["source_frame"] == 30 + 15


def test_time_to_source_same_rate_is_unchanged():
    item = Item(86400, 86520, Pool("a", 24.0), ss=240, lo=240)
    got = timeline_time_to_source(Timeline([item], fps=24.0), 2.5)
    assert got["source_frame"] == 300
