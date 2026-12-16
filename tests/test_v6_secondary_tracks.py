"""L1 tests for v6 layer-preservation helper.

Tests ``collect_secondary_track_overlaps`` over a fake source timeline
with V2+/A2+ items + a list of picked V1 segments. Asserts:
- happy path: overlapping items become SubclipSegments with the right
  source-clip ranges, track indices, media types, and new-tl recordFrames
- items fully outside picked ranges are excluded
- items spanning two non-adjacent picks are emitted twice (one per overlap window)
- speed-ramped picked segments produce a warning + no append for V2+
- empty source secondary tracks produce no segments
"""

from __future__ import annotations

from cutmaster_ai.cutmaster.resolve_ops.secondary_tracks import (
    collect_secondary_track_overlaps,
)
from cutmaster_ai.cutmaster.resolve_ops.segments import ResolvedCutSegment


class FakeMediaPoolItem:
    def __init__(self, unique_id: str):
        self._id = unique_id

    def GetUniqueId(self) -> str:
        return self._id


class FakeTimelineItem:
    def __init__(self, name: str, start: int, end: int, mpi_id: str, left_offset: int = 0):
        self._name = name
        self._start = start
        self._end = end
        self._mpi = FakeMediaPoolItem(mpi_id) if mpi_id else None
        self._left = left_offset

    def GetName(self) -> str:
        return self._name

    def GetStart(self) -> int:
        return self._start

    def GetEnd(self) -> int:
        return self._end

    def GetLeftOffset(self) -> int:
        return self._left

    def GetMediaPoolItem(self):
        return self._mpi


class FakeSourceTimeline:
    """Source timeline with V1=ignored, V2/V3 + A1=ignored, A2/A3 fixtures."""

    def __init__(
        self,
        v_tracks: dict[int, list[FakeTimelineItem]],
        a_tracks: dict[int, list[FakeTimelineItem]],
    ):
        self._v = v_tracks
        self._a = a_tracks

    def GetTrackCount(self, kind: str) -> int:
        if kind == "video":
            return max(self._v.keys(), default=0)
        if kind == "audio":
            return max(self._a.keys(), default=0)
        return 0

    def GetItemListInTrack(self, kind: str, idx: int):
        return (self._v if kind == "video" else self._a).get(idx, [])


class FakeNewTimeline:
    def __init__(self, start_frame: int):
        self._start = start_frame

    def GetStartFrame(self) -> int:
        return self._start


def _make_segment(start: int, end: int, source_id: str = "src", speed: float = 1.0):
    """Build a ResolvedCutSegment with sensible defaults for the test."""
    return ResolvedCutSegment(
        start_s=0.0,
        end_s=0.0,
        reason="test",
        source_item_id=source_id,
        source_item_name="src",
        source_in_frame=0,
        source_out_frame=end - start,
        timeline_start_frame=start,
        timeline_end_frame=end,
        speed=speed,
        speed_ramped=(speed != 1.0),
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_overlap_emits_correct_subclip_segments():
    # Source TL: V2 has a graphic spanning [100, 200], A2 has music [50, 300]
    v_tracks = {
        1: [],  # V1 ignored by helper
        2: [FakeTimelineItem("graphic.mov", 100, 200, "mpi-graphic", left_offset=0)],
    }
    a_tracks = {
        1: [],  # A1 ignored
        2: [FakeTimelineItem("music.mp3", 50, 300, "mpi-music", left_offset=10)],
    }
    src_tl = FakeSourceTimeline(v_tracks, a_tracks)
    new_tl = FakeNewTimeline(start_frame=1000)

    # Two picks: [120, 180] (overlaps both V2 + A2) and [220, 280] (overlaps only A2)
    resolved = [_make_segment(120, 180), _make_segment(220, 280)]

    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    assert warnings == []

    # Expected:
    # - V2 graphic [100, 200] ∩ [120, 180] = [120, 180]
    #     source-clip frames: left_offset(0) + (120 - 100) = 20 -> 80
    #     new-tl: 1000 + (120 - 120) = 1000
    # - A2 music [50, 300] ∩ [120, 180] = [120, 180]
    #     source-clip frames: left_offset(10) + (120 - 50) = 80 -> 140
    #     new-tl: 1000 + (120 - 120) = 1000
    # - A2 music [50, 300] ∩ [220, 280] = [220, 280]
    #     source-clip frames: left_offset(10) + (220 - 50) = 180 -> 240
    #     new-tl: 1000 + (180 - 120) + (220 - 220) = 1060
    by_track = sorted(
        segments, key=lambda s: (s["media_type"], s["track_index"], s["record_frame"])
    )
    assert len(by_track) == 3

    # V2 graphic on pick 1
    v2 = next(s for s in segments if s["track_index"] == 2 and s["media_type"] == "video")
    assert v2 == {
        "source_item_id": "mpi-graphic",
        "start_frame": 20,
        "end_frame": 80,
        "track_index": 2,
        "media_type": "video",
        "record_frame": 1000,
    }
    # A2 music on pick 1
    a2_pick1 = next(
        s
        for s in segments
        if s["track_index"] == 2 and s["media_type"] == "audio" and s["record_frame"] == 1000
    )
    assert a2_pick1["start_frame"] == 80
    assert a2_pick1["end_frame"] == 140
    # A2 music on pick 2 — translated past pick 1's contribution
    a2_pick2 = next(
        s
        for s in segments
        if s["track_index"] == 2 and s["media_type"] == "audio" and s["record_frame"] == 1060
    )
    assert a2_pick2["start_frame"] == 180
    assert a2_pick2["end_frame"] == 240


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_item_outside_all_picks_is_excluded():
    v_tracks = {
        1: [],
        2: [FakeTimelineItem("graphic.mov", 500, 600, "mpi-graphic")],
    }
    src_tl = FakeSourceTimeline(v_tracks, {})
    new_tl = FakeNewTimeline(0)
    resolved = [_make_segment(0, 100), _make_segment(200, 300)]
    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    assert segments == []
    assert warnings == []


def test_item_spanning_two_picks_emits_two_subclips():
    # V2 graphic spans [0, 1000]; picks are [100, 200] and [500, 600]
    v_tracks = {
        1: [],
        2: [FakeTimelineItem("hero-graphic.mov", 0, 1000, "mpi-hero")],
    }
    src_tl = FakeSourceTimeline(v_tracks, {})
    new_tl = FakeNewTimeline(0)
    resolved = [_make_segment(100, 200), _make_segment(500, 600)]
    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    assert warnings == []
    assert len(segments) == 2
    # First subclip: source [100, 200], new-tl [0, ...]
    assert segments[0]["start_frame"] == 100
    assert segments[0]["end_frame"] == 200
    assert segments[0]["record_frame"] == 0
    # Second subclip: source [500, 600], new-tl [100, ...] (pick 1 contributed 100 frames)
    assert segments[1]["start_frame"] == 500
    assert segments[1]["end_frame"] == 600
    assert segments[1]["record_frame"] == 100


def test_speed_ramped_segment_skipped_with_warning():
    v_tracks = {
        1: [],
        2: [FakeTimelineItem("graphic.mov", 100, 200, "mpi-graphic")],
    }
    src_tl = FakeSourceTimeline(v_tracks, {})
    new_tl = FakeNewTimeline(0)
    resolved = [_make_segment(120, 180, speed=2.0)]  # speed != 1
    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    assert segments == []
    assert any("speed-ramped" in w for w in warnings)


def test_item_with_no_media_pool_item_skipped_with_warning():
    # Generator / compound item — MPI is None
    v_tracks = {
        1: [],
        2: [FakeTimelineItem("title-generator", 100, 200, "")],
    }
    # Override: FakeTimelineItem with empty id returns None for MPI
    v_tracks[2][0]._mpi = None  # type: ignore[attr-defined]
    src_tl = FakeSourceTimeline(v_tracks, {})
    new_tl = FakeNewTimeline(0)
    resolved = [_make_segment(100, 200)]
    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    assert segments == []
    assert any("no MediaPoolItem" in w for w in warnings)


def test_empty_secondary_tracks_produce_no_segments():
    src_tl = FakeSourceTimeline({1: []}, {1: []})  # only V1/A1 exist, empty
    new_tl = FakeNewTimeline(0)
    resolved = [_make_segment(0, 100)]
    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    assert segments == []
    assert warnings == []


def test_empty_resolved_returns_empty():
    src_tl = FakeSourceTimeline({1: [], 2: [FakeTimelineItem("graphic.mov", 0, 100, "mpi")]}, {})
    new_tl = FakeNewTimeline(0)
    segments, warnings = collect_secondary_track_overlaps(src_tl, new_tl, [])
    assert segments == []
    assert warnings == []


def test_v1_and_a1_are_never_touched():
    # Even if V1/A1 has items, they belong to the main append path
    v_tracks = {
        1: [FakeTimelineItem("primary.mov", 0, 200, "mpi-primary")],
        2: [FakeTimelineItem("graphic.mov", 100, 150, "mpi-graphic")],
    }
    a_tracks = {
        1: [FakeTimelineItem("dialog.wav", 0, 200, "mpi-dialog")],
    }
    src_tl = FakeSourceTimeline(v_tracks, a_tracks)
    new_tl = FakeNewTimeline(0)
    resolved = [_make_segment(50, 175)]
    segments, _ = collect_secondary_track_overlaps(src_tl, new_tl, resolved)
    # Only V2 graphic should appear; V1 + A1 silently skipped
    assert len(segments) == 1
    assert segments[0]["track_index"] == 2
    assert segments[0]["media_type"] == "video"
    assert segments[0]["source_item_id"] == "mpi-graphic"
