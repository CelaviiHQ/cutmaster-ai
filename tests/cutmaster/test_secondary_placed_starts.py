"""L8-E-003: secondary-layer positions from the readback (``placed_starts``).

Extends tests/test_v6_secondary_tracks.py without touching it: the defaults (no
``placed_starts``) are exercised there and must stay unchanged.
"""

from __future__ import annotations

import pytest
from tests.test_v6_secondary_tracks import (
    FakeNewTimeline,
    FakeSourceTimeline,
    FakeTimelineItem,
    _make_segment,
)

from cutmaster_ai.cutmaster.resolve_ops.secondary_tracks import collect_secondary_track_overlaps


def _source():
    return FakeSourceTimeline(
        {1: [], 2: [FakeTimelineItem("g", 100, 400, "gfx", left_offset=0)]},
        {1: [], 2: []},
    )


def test_defaults_keep_the_planned_cursor():
    picks = [_make_segment(120, 180), _make_segment(220, 280)]
    segs, warns = collect_secondary_track_overlaps(_source(), FakeNewTimeline(1000), picks)
    assert [s["record_frame"] for s in segs] == [1000, 1060] and warns == []
    again, _ = collect_secondary_track_overlaps(_source(), FakeNewTimeline(1000), picks, None)
    assert again == segs


def test_placed_starts_replace_the_cursor():
    picks = [_make_segment(120, 180), _make_segment(220, 280)]
    # the readback found piece 1 five frames later than the cursor would have put it
    segs, warns = collect_secondary_track_overlaps(
        _source(), FakeNewTimeline(1000), picks, [1000, 1065]
    )
    assert [s["record_frame"] for s in segs] == [1000, 1065]
    assert warns == []


def test_offset_into_the_piece_is_kept():
    picks = [_make_segment(150, 250)]  # the layer starts at 100, before the pick
    segs, _ = collect_secondary_track_overlaps(_source(), FakeNewTimeline(0), picks, [5000])
    assert segs[0]["record_frame"] == 5000  # layer clipped to the pick: starts at the piece start
    picks = [_make_segment(50, 250)]  # the layer starts 50 frames into the pick
    segs, _ = collect_secondary_track_overlaps(_source(), FakeNewTimeline(0), picks, [5000])
    assert segs[0]["record_frame"] == 5050


def test_a_piece_the_readback_did_not_find_gets_no_layers_and_one_warning():
    picks = [_make_segment(120, 180), _make_segment(220, 280)]
    segs, warns = collect_secondary_track_overlaps(
        _source(), FakeNewTimeline(1000), picks, [None, 1060]
    )
    assert [s["record_frame"] for s in segs] == [1060]
    assert len(warns) == 1 and "#0" in warns[0] and "not placed" in warns[0]


def test_a_speed_ramped_piece_is_still_skipped_with_a_placed_start():
    picks = [_make_segment(120, 180, speed=2.0)]
    segs, warns = collect_secondary_track_overlaps(_source(), FakeNewTimeline(0), picks, [10])
    assert segs == [] and any("speed-ramped" in w for w in warns)


def test_a_length_mismatch_is_refused():
    with pytest.raises(ValueError, match="placed_starts"):
        collect_secondary_track_overlaps(_source(), FakeNewTimeline(0), [_make_segment(1, 2)], [])
