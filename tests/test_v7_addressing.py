"""L0-F-016/017/041: addressing, frame spaces, timecode."""

import pytest
from tests.resolve_fakes import (
    FakeClip,
    FakeFolder,
    FakeItem,
    FakeMediaPool,
    FakeProject,
    FakeTimeline,
)

from cutmaster_ai import addressing as ad
from cutmaster_ai.errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    TimelineSwitchFailed,
)

# --- timelines --------------------------------------------------------------


def two_timelines():
    return FakeProject([FakeTimeline("id-a", "Cut"), FakeTimeline("id-b", "Cut2")])


def test_resolve_timeline_by_index_name_id_without_switching():
    p = two_timelines()
    assert ad.resolve_timeline(p, 2).GetUniqueId() == "id-b"
    assert ad.resolve_timeline(p, "Cut2").GetUniqueId() == "id-b"
    assert (
        ad.resolve_timeline(p, "id-b").GetUniqueId() == "id-b"
    )  # walk fallback (no GetTimelineFromUniqueId)
    assert p.current.GetUniqueId() == "id-a"


def test_resolve_timeline_uses_id_lookup_when_available():
    p = two_timelines()
    looked = []
    p.GetTimelineFromUniqueId = lambda uid: looked.append(uid) or p.timelines[1]
    assert ad.resolve_timeline(p, "id-b").GetUniqueId() == "id-b"
    assert looked == ["id-b"]


@pytest.mark.parametrize("bad", [0, 3, -1])
def test_timeline_index_out_of_range(bad):
    with pytest.raises(AddressNotFound):
        ad.resolve_timeline(two_timelines(), bad)


@pytest.mark.parametrize("bad", ["", None, True, 1.5])
def test_timeline_bad_ref(bad):
    with pytest.raises(InvalidAddress):
        ad.resolve_timeline(two_timelines(), bad)


def test_duplicate_timeline_name_is_ambiguous_with_ids():
    p = FakeProject([FakeTimeline("1", "Same"), FakeTimeline("2", "Same")])
    with pytest.raises(AmbiguousAddress) as ei:
        ad.resolve_timeline(p, "Same")
    assert ei.value.candidates == ["1", "2"]
    assert ad.resolve_timeline(p, "2").GetUniqueId() == "2"  # id wins


def test_use_timeline_with_no_calls_named_assumes_switch():
    p = two_timelines()
    with ad.use_timeline(p, "id-b"):
        assert p.current.GetUniqueId() == "id-b"
    assert p.current.GetUniqueId() == "id-a"


def test_use_timeline_switches_only_for_calls_that_follow_current(monkeypatch):
    from cutmaster_ai.ledger import current_timeline

    monkeypatch.setattr(current_timeline, "FOLLOWS_CURRENT", frozenset({"AppendToTimeline"}))
    p = two_timelines()
    with ad.use_timeline(p, "id-b", calls=["GetItemListInTrack"]) as tl:
        assert tl.GetUniqueId() == "id-b" and p.current.GetUniqueId() == "id-a"  # no switch
    with ad.use_timeline(p, "id-b", calls=["AppendToTimeline"]):
        assert p.current.GetUniqueId() == "id-b"
    assert p.current.GetUniqueId() == "id-a"  # restored


def test_use_timeline_restores_when_body_raises():
    p = two_timelines()
    with pytest.raises(RuntimeError), ad.use_timeline(p, "id-b"):  # no calls: assume it follows
        assert p.current.GetUniqueId() == "id-b"
        raise RuntimeError("body")
    assert p.current.GetUniqueId() == "id-a"


def test_use_timeline_proves_the_switch():
    p = two_timelines()
    p.switch_refused = True
    with pytest.raises(TimelineSwitchFailed), ad.use_timeline(p, "id-b"):
        pass


# --- media pool -------------------------------------------------------------


def pool():
    a1 = FakeClip("c1", "A001.mov", "/m/A001.mov")
    a2 = FakeClip("c2", "A001.wav", "/m/A001.wav")
    b = FakeClip("c3", "B002.mov", "/m/B002.mov")
    dup1 = FakeClip("c4", "Same.mov", "/x/Same.mov")
    dup2 = FakeClip("c5", "Same.mov", "/y/Same.mov")
    day1 = FakeFolder("Day1", [dup1, b])
    day2 = FakeFolder("Day1", [dup2], uid="f-day1-other")
    footage = FakeFolder("Footage", [a1, a2], [day1])
    other = FakeFolder("Other", [], [day2])
    return FakeMediaPool(FakeFolder("Master", [], [footage, other]))


def test_clip_by_id_path_and_name():
    p = pool()
    assert ad.resolve_clip(p, "c3").GetName() == "B002.mov"
    assert ad.resolve_clip(p, "/m/B002.mov").GetUniqueId() == "c3"
    assert ad.resolve_clip(p, "B002.mov").GetUniqueId() == "c3"


def test_stem_and_filename_do_not_collide():
    p = pool()
    assert ad.resolve_clip(p, "A001.mov").GetUniqueId() == "c1"
    assert ad.resolve_clip(p, "A001.wav").GetUniqueId() == "c2"
    with pytest.raises(AmbiguousAddress):  # the bare stem matches both files
        ad.resolve_clip(p, "A001")
    assert ad.resolve_clip(p, "B002").GetUniqueId() == "c3"  # unique stem is fine


def test_duplicate_names_ambiguous_listing_candidates():
    with pytest.raises(AmbiguousAddress, match="c4") as ei:
        ad.resolve_clip(pool(), "Same.mov")
    assert set(ei.value.candidates) == {"c4", "c5"}


def test_resolve_clips_is_all_or_nothing():
    p = pool()
    assert [c.GetUniqueId() for c in ad.resolve_clips(p, ["c3", "c1"])] == ["c3", "c1"]
    with pytest.raises(AddressNotFound) as ei:
        ad.resolve_clips(p, ["c3", "nope", "nada"])
    assert ei.value.unresolved == ["nope", "nada"]


@pytest.mark.parametrize("bad", [[], "c1", None, [""], [3]])
def test_resolve_clips_invalid_input(bad):
    with pytest.raises(InvalidAddress):
        ad.resolve_clips(pool(), bad)


def test_bin_by_path_with_and_without_root_name_and_id():
    p = pool()
    assert ad.resolve_bin(p, "Master/Footage/Day1").GetUniqueId() == "folder-Day1"
    assert ad.resolve_bin(p, "Footage/Day1").GetUniqueId() == "folder-Day1"
    assert ad.resolve_bin(p, "Footage").GetName() == "Footage"
    assert ad.resolve_bin(p, "f-day1-other").GetName() == "Day1"


def test_bin_ambiguous_name_lists_candidates_and_missing():
    p = pool()
    with pytest.raises(AmbiguousAddress) as ei:
        ad.resolve_bin(p, "Day1")
    assert ei.value.candidates == ["Master/Footage/Day1", "Master/Other/Day1"]
    with pytest.raises(AddressNotFound):
        ad.resolve_bin(p, "Nope")
    with pytest.raises(AddressNotFound):
        ad.resolve_bin(p, "Master/Nope")


def test_root_refused_unless_allowed():
    p = pool()
    for ref in ("Master", "/", "folder-Master"):
        with pytest.raises(InvalidAddress):
            ad.resolve_bin(p, ref)
    assert ad.resolve_bin(p, "Master", allow_root=True).GetName() == "Master"


# --- items ------------------------------------------------------------------


def item_timeline():
    v1 = [FakeItem("i0", "a", 0, 100), FakeItem("i1", "b", 100, 200)]
    a1 = [FakeItem("a0", "snd", 0, 100)]
    return FakeTimeline(tracks={"video": [v1], "audio": [a1], "subtitle": []})


def test_resolve_item_by_tuple_bounds_and_negatives():
    t = item_timeline()
    assert ad.resolve_item(t, ("video", 1, 1)).GetUniqueId() == "i0"
    assert ad.resolve_item(t, ("video", 1, 2)).GetUniqueId() == "i1"
    with pytest.raises(AddressNotFound, match=r"1-based.*timeline_item_id"):
        ad.resolve_item(t, ("video", 1, 0))
    for bad in [
        ("video", 1, 3),
        ("video", 1, 0),
        ("video", 1, -1),
        ("video", 0, 1),
        ("video", 2, 1),
        ("audio", 2, 1),
    ]:
        with pytest.raises(AddressNotFound):
            ad.resolve_item(t, bad)
    for bad in [("film", 1, 1), ("video", "1", 1), ("video", 1), 5, None]:
        with pytest.raises(InvalidAddress):
            ad.resolve_item(t, bad)


def test_resolve_items_by_walk_all_or_nothing():
    t = item_timeline()
    got = ad.resolve_items(t, ["a0", "i0"])
    assert [i.GetUniqueId() for i in got] == ["a0", "i0"]
    with pytest.raises(AddressNotFound) as ei:
        ad.resolve_items(t, ["i0", "zzz"])
    assert ei.value.unresolved == ["zzz"]
    with pytest.raises(AddressNotFound):
        ad.resolve_items(t, ["a0"], track_type="video")  # restricted to video
    for bad in ([], "i0", [None]):
        with pytest.raises(InvalidAddress):
            ad.resolve_items(t, bad)


def test_lookup_and_walk_give_the_same_answer():
    t = item_timeline()
    walked = ad.resolve_items(t, ["i1", "a0"])
    index = {i.GetUniqueId(): i for tr in ("video", "audio") for i in t.GetItemListInTrack(tr, 1)}
    calls = []
    t.GetItemsByUniqueIds = lambda ids: calls.append(list(ids)) or [index.get(i) for i in ids]
    looked = ad.resolve_items(t, ["i1", "a0"])
    assert looked == walked and calls == [["i1", "a0"]]  # one call for the whole list
    with pytest.raises(AddressNotFound) as ei:  # None marks a miss, raised before any write
        ad.resolve_items(t, ["i1", "ghost"])
    assert ei.value.unresolved == ["ghost"]


def test_classify_item_declared_type_wins_and_lowercase():
    assert ad.classify_item(FakeItem("x", pool=False, typ="Transition")) == "transition"
    assert ad.classify_item(FakeItem("x", pool=False, typ="Subtitle")) == "subtitle"
    assert ad.classify_item(FakeItem("x", pool=False, typ="Generator")) == "generator"
    assert ad.classify_item(FakeItem("x", pool=True)) == "clip"


def test_classify_by_geometry_transition_straddles_a_cut():
    prev = FakeItem("p", "a", 0, 100)
    nxt = FakeItem("n", "b", 100, 200)
    dissolve = FakeItem("t", "Cross Dissolve", 90, 110, pool=False)
    assert ad.classify_item(dissolve, neighbours=(prev, nxt)) == "transition"
    title = FakeItem("g", "Title", 300, 400, pool=False)
    assert ad.classify_item(title, neighbours=(prev, nxt)) == "generator"
    assert ad.classify_item(title, track_type="subtitle") == "subtitle"
    xfade = FakeItem("x", "", 0, 10, pool=False)
    assert ad.classify_item(xfade, track_type="audio") == "transition"
    kinds = ad.classify_items([prev, dissolve, nxt], "video")
    assert kinds == ["clip", "transition", "clip"]


# --- frame spaces -----------------------------------------------------------


def test_frame_space_helpers():
    t = FakeTimeline(start=86400, end=87400)
    assert ad.timeline_start_frame(t) == 86400
    assert ad.to_record_frame(t, 100) == 86500
    with pytest.raises(InvalidAddress):  # looks absolute already
        ad.to_record_frame(t, 86500)
    assert ad.to_marker_frame(t, 86500) == 100
    with pytest.raises(InvalidAddress):  # looks relative already
        ad.to_marker_frame(t, 100)
    w = []
    assert ad.to_marker_frame(t, 90000, warnings=w) == 3600 and w  # beyond the end: warn
    assert ad.end_exclusive(10, 5) == 15 and ad.duration_frames(10, 15) == 5
    zero = FakeTimeline(start=0, end=100)
    assert ad.to_record_frame(zero, 50) == 50  # start 0: nothing is ambiguous


@pytest.mark.parametrize(
    "src,tl,n,want",
    [
        (24, 24, 10, 10),
        (23.976, 24, 24, 24),
        (30, 24, 10, 8),
        (24, 30, 10, 12),
        (29.97, 24, 100, 80),
    ],
)
def test_source_frames_to_timeline_floors(src, tl, n, want):
    assert ad.source_frames_to_timeline(src, tl, n) == want


# --- timecode ---------------------------------------------------------------


@pytest.mark.parametrize("fps", [23.976, 24, 25, 29.97, 30, 50, 59.94, 60])
def test_non_drop_hour_and_start_offset(fps):
    base = round(fps)
    assert ad.frames_to_timecode(base * 3600, fps) == "01:00:00:00"
    assert ad.timecode_to_frames("01:00:00:00", fps) == base * 3600
    start = ad.timecode_to_frames("00:59:50:00", fps)
    assert start == base * 3590
    assert ad.frames_to_timecode(0, fps, start_frame=start) == "00:59:50:00"
    assert ad.frames_to_timecode(base * 10, fps, start_frame=start) == "01:00:00:00"
    assert ad.timecode_to_frames("01:00:00:00", fps, start_frame=start) == base * 10


def test_drop_frame_known_values():
    assert ad.frames_to_timecode(107892, 29.97, drop=True) == "01:00:00;00"
    assert ad.timecode_to_frames("01:00:00;00", 29.97) == 107892
    assert ad.frames_to_timecode(1800, 29.97, drop=True) == "00:01:00;02"  # 00:01:00;00/01 dropped
    assert ad.frames_to_timecode(1799, 29.97, drop=True) == "00:00:59;29"
    assert (
        ad.frames_to_timecode(17982, 29.97, drop=True) == "00:10:00;00"
    )  # tenth minute keeps frames
    assert ad.frames_to_timecode(215784, 59.94, drop=True) == "01:00:00;00"
    assert ad.timecode_to_frames("01:00:00;00", 59.94) == 215784


@pytest.mark.parametrize(
    "fps,drop", [(29.97, True), (29.97, False), (59.94, True), (23.976, False)]
)
def test_round_trip_every_frame_of_one_hour(fps, drop):
    step = 1 if fps < 40 else 7  # 59.94 is ~215k frames; sample densely but not all
    for n in range(0, 108000 * (2 if fps > 40 else 1) + 1, step):
        tc = ad.frames_to_timecode(n, fps, drop)
        assert ad.timecode_to_frames(tc, fps, drop=drop) == n
    if drop and fps < 40:
        assert ad.timecode_to_frames(ad.frames_to_timecode(107892, fps, True), fps) == 107892


def test_timecode_rejects_bad_input():
    with pytest.raises(InvalidAddress):
        ad.timecode_to_frames("01:00:00:24", 24)  # frames field out of range
    with pytest.raises(InvalidAddress):
        ad.timecode_to_frames("00:01:00;00", 29.97)  # dropped label
    with pytest.raises(InvalidAddress):
        ad.timecode_to_frames("nope", 24)
    with pytest.raises(InvalidAddress):
        ad.frames_to_timecode(10, 24, drop=True)  # drop only at 29.97 / 59.94
    with pytest.raises(InvalidAddress):
        ad.frames_to_timecode(-1, 24)


def test_timeline_rate_and_drop_flag():
    t = FakeTimeline(fps="29.97")
    assert ad.timeline_frame_rate(t) == 29.97
    assert ad.timeline_drop_frame(t) is None  # unreadable -> caller passes it explicitly
    t.settings["timelineDropFrameTimecode"] = "1"
    assert ad.timeline_drop_frame(t) is True
