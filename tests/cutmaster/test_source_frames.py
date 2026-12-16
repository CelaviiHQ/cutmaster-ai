"""Source in-point reads on mixed-rate and non-media items (L8-R-010, R-012)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from cutmaster_ai.cutmaster.core.director import CutSegment
from cutmaster_ai.cutmaster.resolve_ops import source_mapper
from cutmaster_ai.cutmaster.resolve_ops.secondary_tracks import collect_secondary_track_overlaps
from cutmaster_ai.cutmaster.resolve_ops.segments import ResolvedCutSegment, resolve_segments
from cutmaster_ai.cutmaster.resolve_ops.source_mapper import (
    TimelineMappingError,
    item_source_in_frame,
    timeline_time_to_source,
)


class Pool:
    def __init__(self, uid, fps="24", speed=None):
        self.uid, self.props = uid, {"FPS": fps}
        if speed:
            self.props["Speed"] = speed

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.uid

    def GetClipProperty(self, name=None):
        return dict(self.props) if name is None else self.props.get(name)


class Item:
    def __init__(self, start, end, pool=None, left=0, source_start=None, name="i", props=None):
        self._s, self._e, self._pool, self._left = start, end, pool, left
        self._ss, self._name, self._props = source_start, name, props or {}
        if source_start is not None:
            self.GetSourceStartFrame = lambda: self._ss

    def GetStart(self):
        return self._s

    def GetEnd(self):
        return self._e

    def GetName(self):
        return self._name

    def GetMediaPoolItem(self):
        return self._pool

    def GetLeftOffset(self):
        if isinstance(self._left, Exception):
            raise self._left
        return self._left

    def GetProperties(self):
        return dict(self._props)


class Tl:
    def __init__(self, items, fps=24, start=86400, v=None, a=None):
        self._items, self.fps, self._start = items, fps, start
        self._v, self._a = v or {1: items}, a or {}

    def GetSettings(self):
        return {"timelineFrameRate": str(self.fps)}

    def GetStartFrame(self):
        return self._start

    def GetItemListInTrack(self, kind, idx):
        return (self._v if kind == "video" else self._a).get(idx, [])

    def GetTrackCount(self, kind):
        return max((self._v if kind == "video" else self._a).keys(), default=0)


# --- item_source_in_frame -----------------------------------------------------


def test_prefers_source_start_frame_over_left_offset():
    assert item_source_in_frame(Item(0, 10, left=999, source_start=75784)) == 75784


def test_falls_back_to_left_offset_and_accepts_floats():
    assert item_source_in_frame(Item(0, 10, left=1000)) == 1000
    assert item_source_in_frame(Item(0, 10, left=12.0)) == 12


@pytest.mark.parametrize("bad", [False, None, RuntimeError("not media-backed"), "abc"])
def test_unreadable_in_point_is_none_never_zero(bad):
    assert item_source_in_frame(Item(0, 10, left=bad)) is None


def test_a_zero_in_point_is_a_real_value():
    assert item_source_in_frame(Item(0, 10, left=0)) == 0


def test_mock_attributes_are_not_numbers():
    item = MagicMock()
    item.GetSourceStartFrame.return_value = MagicMock()
    item.GetLeftOffset.return_value = 7
    assert item_source_in_frame(item) == 7


# --- segments: skip rather than default to 0 ----------------------------------


def test_segment_over_an_item_with_unreadable_in_point_is_refused_with_the_reason():
    tl = Tl([Item(86400, 86640, Pool("U1"), left=False)])
    with pytest.raises(ValueError, match="readable source in-point"):
        resolve_segments(tl, [CutSegment(start_s=1.0, end_s=2.0, reason="")], video_track=1)


def test_unreadable_piece_is_skipped_with_a_warning_and_the_rest_placed():
    good = Item(86400, 86520, Pool("U1"), left=100)
    bad = Item(86520, 86640, Pool("U2"), left=RuntimeError("x"), name="gen")
    tl = Tl([good, bad])
    out = resolve_segments(tl, [CutSegment(start_s=0.0, end_s=10.0, reason="")], video_track=1)
    assert [p.source_item_id for p in out] == ["U1"]
    assert any("'gen'" in w and "unreadable" in w for w in out[0].warnings)


def test_30fps_clip_on_a_24fps_timeline_scales_the_piece():
    item = Item(86400, 86640, Pool("U1", fps="30"), source_start=300)
    tl = Tl([item])
    [seg] = resolve_segments(tl, [CutSegment(start_s=2.0, end_s=3.0, reason="")], video_track=1)
    # 2.0 s into the item = 48 timeline frames = 60 source frames, after the 300-frame trim
    assert (seg.source_in_frame, seg.source_out_frame) == (360, 390)


# --- source mapper --------------------------------------------------------------


def test_mapper_raises_for_an_unreadable_in_point():
    tl = Tl([Item(86400, 86640, Pool("U1"), left=None)])
    with pytest.raises(TimelineMappingError, match="no readable source in-point"):
        timeline_time_to_source(tl, 1.0)


def test_mapper_uses_source_start_frame():
    tl = Tl([Item(86400, 86640, Pool("U1"), left=1, source_start=1000)])
    assert timeline_time_to_source(tl, 1.0)["source_frame"] == 1024


def test_tool_addresses_a_timeline_by_id_and_raises_when_none_is_current(monkeypatch):
    tl = Tl([Item(86400, 86640, Pool("U1"), left=0)])

    class Project:
        def GetCurrentTimeline(self):
            return None

        def GetTimelineCount(self):
            return 1

        def GetTimelineByIndex(self, i):
            return tl

    tl.GetUniqueId = lambda: "tl-id"
    tl.GetName = lambda: "T"
    monkeypatch.setattr(source_mapper, "_boilerplate", lambda: (None, Project(), None))
    out = json.loads(source_mapper.cutmaster_resolve_timeline_time_to_source(1.0, 1, "tl-id"))
    assert out["source_frame"] == 24
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    with pytest.raises(Exception, match="No current timeline"):
        source_mapper.cutmaster_resolve_timeline_time_to_source(1.0)


# --- secondary tracks -------------------------------------------------------------


def _pick(start, end, speed=1.0):
    return ResolvedCutSegment(
        start_s=0.0,
        end_s=0.0,
        reason="t",
        source_item_id="s",
        source_item_name="s",
        source_in_frame=0,
        source_out_frame=end - start,
        timeline_start_frame=start,
        timeline_end_frame=end,
        speed=speed,
        speed_ramped=speed != 1.0,
    )


class NewTl:
    def GetStartFrame(self):
        return 1000


def test_secondary_overlap_is_scaled_by_source_over_timeline_rate():
    graphic = Item(100, 300, Pool("G", fps="30"), source_start=60)
    src = Tl([], v={1: [], 2: [graphic]})
    segs, warns = collect_secondary_track_overlaps(src, NewTl(), [_pick(150, 250)])
    [seg] = segs
    # 50 timeline frames into the item = 62.5 -> 62 source frames after the 60-frame trim;
    # the 100-frame overlap is 125 source frames
    assert seg["start_frame"] == 60 + round(50 * 30 / 24)
    assert seg["end_frame"] - seg["start_frame"] == round(100 * 30 / 24)
    assert seg["record_frame"] == 1000
    assert warns == []


def test_secondary_same_rate_is_unchanged():
    item = Item(100, 300, Pool("G"), left=10)
    segs, _ = collect_secondary_track_overlaps(
        Tl([], v={1: [], 2: [item]}), NewTl(), [_pick(150, 250)]
    )
    assert (segs[0]["start_frame"], segs[0]["end_frame"]) == (60, 160)


def test_secondary_speed_changed_item_is_skipped_with_a_warning():
    item = Item(100, 300, Pool("G"), left=10, props={"Speed": 200.0})
    segs, warns = collect_secondary_track_overlaps(
        Tl([], v={1: [], 2: [item]}), NewTl(), [_pick(150, 250)]
    )
    assert segs == []
    assert any("speed-changed" in w for w in warns)


def test_secondary_unreadable_in_point_is_skipped_with_a_warning():
    item = Item(100, 300, Pool("G"), left=False)
    segs, warns = collect_secondary_track_overlaps(
        Tl([], v={1: [], 2: [item]}), NewTl(), [_pick(150, 250)]
    )
    assert segs == []
    assert any("no readable source in-point" in w for w in warns)


# --- speed read: False is not a speed -------------------------------------------


@pytest.mark.parametrize("reported", [False, None, True, "n/a", 0, -1.0])
def test_non_numeric_or_non_positive_item_speed_is_not_a_reading(reported):
    class FalseSpeedItem:
        """21.2.1.7: GetProperty('Speed') answers False and GetProperties() has no such key."""

        def GetProperty(self, key):
            return reported

    assert source_mapper._item_clip_speed(FalseSpeedItem(), Pool("U1")) == 1.0


def test_item_speed_is_read_when_the_build_reports_it():
    item = Item(0, 10, props={"Speed": 2.0})
    assert source_mapper._item_clip_speed(item, Pool("U1")) == 2.0
    assert source_mapper._item_clip_speed(Item(0, 10), Pool("U1", speed="50")) == 0.5
