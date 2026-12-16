"""L8-E-002: snapshot_timeline and build_accounting over fake timelines."""

from __future__ import annotations

from tests.cutmaster._l8_fakes import PlacedItem, Tl, clip
from tests.resolve_fakes import FakeItem

from cutmaster_ai.cutmaster.resolve_ops import readback as rb

START = 86400


def _clip(uid="M1", **props):
    return clip(uid, **props)


def _tl(video=(), audio=(), start=START):
    tl = Tl(start=start)
    tl.tracks = {"video": [list(video)], "audio": [list(audio)], "subtitle": []}
    return tl


def _planned(pieces, extras=()):
    return {
        "start_frame": START,
        "pieces": [
            {
                "index": i,
                "source_item_id": uid,
                "source_in": src_in,
                "expected_frames": n,
                "tolerance": 0,
                "audio": True,
            }
            for i, (uid, src_in, n) in enumerate(pieces)
        ],
        "extras": list(extras),
    }


def _placed_clean(clips):
    v, a, cursor = [], [], START
    for i, (c, src_in, n) in enumerate(clips):
        v.append(PlacedItem(f"v{i}", c, cursor, cursor + n, src_in))
        a.append(PlacedItem(f"a{i}", c, cursor, cursor + n, src_in, track=("audio", 1)))
        cursor += n
    return _tl(v, a)


def test_snapshot_reads_start_end_source_in_and_media_id_without_trusting_item_ids():
    c = _clip("M1")
    item = PlacedItem("", c, START, START + 24, source_in=7)  # an unreadable id comes back ''
    snap = rb.snapshot_timeline(_tl([item]))
    row = snap["items"][0]
    assert (row["start"], row["end"], row["source_in"], row["media_pool_id"]) == (
        START,
        START + 24,
        7,
        "M1",
    )
    assert row["start_relative"] == 0 and row["item_id"] == ""
    assert snap["tracks"] == {"video": 1, "audio": 1}


def test_a_transition_row_is_kept_but_never_counted():
    c = _clip("M1")
    a = PlacedItem("a", c, START, START + 48, 0)
    b = PlacedItem("b", c, START + 48, START + 96, 48)
    fade = FakeItem("x", name="Cross Dissolve", start=START + 40, end=START + 56, pool=False)
    snap = rb.snapshot_timeline(_tl([a, fade, b]))
    assert [r["kind"] for r in snap["items"]] == ["clip", "transition", "clip"]
    assert rb.placed_counts(snap) == {"video 1": 2}
    # and a dissolve straddling the cut does not read as an overlap
    acc = rb.build_accounting(_planned([("M1", 0, 48), ("M1", 48, 48)]), snap)
    assert acc["overlaps"] == []


def test_clean_cut_is_verified():
    c = _clip("M1")
    snap = rb.snapshot_timeline(_placed_clean([(c, 0, 48), (c, 100, 24)]))
    acc = rb.build_accounting(_planned([("M1", 0, 48), ("M1", 100, 24)]), snap)
    assert acc["verified"] is True
    assert acc["placed_starts"] == [START, START + 48]
    assert acc["notes"] == []
    assert [p["status"] for p in acc["pieces"]] == ["ok", "ok"]


def test_a_dropped_piece_is_missing_and_the_count_disagrees():
    c = _clip("M1")
    full = _placed_clean([(c, 0, 48), (c, 100, 24), (c, 200, 24)])
    full.tracks["video"][0].pop(1)
    full.tracks["audio"][0].pop(1)
    for item in (full.tracks["video"][0][1], full.tracks["audio"][0][1]):  # the tail closes up
        item._start -= 24
        item._end -= 24
    snap = rb.snapshot_timeline(full)
    acc = rb.build_accounting(_planned([("M1", 0, 48), ("M1", 100, 24), ("M1", 200, 24)]), snap)
    assert acc["verified"] is False
    assert acc["pieces"][1]["status"] == "missing" and acc["placed_starts"][1] is None
    # the piece after the hole sits 24 frames early against the planned cursor
    assert acc["pieces"][2]["status"] == "differs" and "start" in acc["pieces"][2]["problems"]
    assert any(n.startswith(rb.COUNT_DISAGREES) for n in acc["notes"])
    assert acc["tracks"]["video"]["by_track"]["1"] == {"planned": 3, "placed": 2, "delta": -1}


def test_a_short_return_for_a_piece_is_a_length_problem():
    c = _clip("M1")
    tl = _placed_clean([(c, 0, 48)])
    tl.tracks["video"][0][0]._end -= 3
    acc = rb.build_accounting(_planned([("M1", 0, 48)]), rb.snapshot_timeline(tl))
    assert acc["pieces"][0]["problems"] == ["length"]
    assert acc["duration"]["delta"] == -3 and acc["duration"]["within_tolerance"] is False
    assert acc["verified"] is False


def test_wrong_source_in_is_reported_as_that_not_as_missing():
    c = _clip("M1")
    snap = rb.snapshot_timeline(_placed_clean([(c, 12, 48)]))
    acc = rb.build_accounting(_planned([("M1", 0, 48)]), snap)
    assert acc["pieces"][0]["status"] == "differs"
    assert acc["pieces"][0]["problems"] == ["source_in"]


def test_unknown_source_in_is_not_compared():
    c = _clip("M1")
    tl = _placed_clean([(c, 0, 48)])
    tl.tracks["video"][0][0].GetSourceStartFrame = lambda: False  # not media-backed on 21.2.1
    tl.tracks["video"][0][0].GetLeftOffset = lambda: False
    acc = rb.build_accounting(_planned([("M1", 0, 48)]), rb.snapshot_timeline(tl))
    assert acc["pieces"][0]["status"] == "ok"


def test_overlap_and_v1_gap_are_found_and_make_it_unverified():
    c = _clip("M1")
    a = PlacedItem("a", c, START, START + 48, 0)
    b = PlacedItem("b", c, START + 40, START + 88, 48)  # overlaps a by 8
    acc = rb.build_accounting(
        _planned([("M1", 0, 48), ("M1", 48, 48)]), rb.snapshot_timeline(_tl([a, b]))
    )
    assert acc["overlaps"] and acc["overlaps"][0]["frames"] == 8
    c1 = PlacedItem("a", c, START, START + 48, 0)
    c2 = PlacedItem("b", c, START + 60, START + 108, 48)  # a 12-frame hole
    acc = rb.build_accounting(
        _planned([("M1", 0, 48), ("M1", 48, 48)]), rb.snapshot_timeline(_tl([c1, c2]))
    )
    assert acc["gaps"] and acc["gaps"][0]["frames"] == 12 and acc["verified"] is False


def test_extras_are_matched_by_track_media_and_start():
    c, m = _clip("M1"), _clip("M2")
    tl = _placed_clean([(c, 0, 48)])
    tl.tracks["video"].append([PlacedItem("l", m, START + 10, START + 20, 0, track=("video", 2))])
    extras = [
        {
            "track_type": "video",
            "track_index": 2,
            "start": START + 10,
            "source_item_id": "M2",
            "label": "secondary layer",
        },
        {
            "track_type": "audio",
            "track_index": 2,
            "start": START + 10,
            "source_item_id": "M3",
            "label": "dialogue audio",
        },
    ]
    acc = rb.build_accounting(_planned([("M1", 0, 48)], extras), rb.snapshot_timeline(tl))
    assert [e["status"] for e in acc["extras"]] == ["ok", "missing"]
    assert acc["verified"] is False  # a planned layer/audio item is not there


def test_compact_form_keeps_counts_and_head_tail_and_all_mismatches():
    c = _clip("M1")
    n = 40
    snap = rb.snapshot_timeline(_placed_clean([(c, i * 50, 24) for i in range(n)]))
    acc = rb.build_accounting(_planned([("M1", i * 50, 24) for i in range(n)]), snap)
    small = rb.compact_accounting(acc)
    assert small["pieces"]["count"] == n and len(small["pieces"]["head"]) == 5
    assert len(small["pieces"]["tail"]) == 5 and small["pieces"]["mismatched"] == 0
    assert "placed_starts" not in small and small["verified"] is True
    assert len(str(small)) < len(str(acc)) / 3


def test_unreadable_accounting_is_never_success():
    acc = rb.unreadable_accounting("boom")
    assert acc["verified"] is False and acc["readback"] is False
    assert acc["notes"] == ["placement not verified: boom"]
    assert rb.compact_accounting(acc)["verified"] is False


def test_durability_untitled_and_missing_manager_are_not_checked():
    class PM:
        def SaveProject(self):
            return True

    class Proj:
        def __init__(self, name):
            self._n = name

        def GetName(self):
            return self._n

    c = _clip("M1")
    tl = _placed_clean([(c, 0, 48)])
    snap = rb.snapshot_timeline(tl)
    assert rb.check_durability(tl, snap, PM(), Proj("P"))[0] is True
    assert rb.check_durability(tl, snap, PM(), Proj("Untitled Project"))[0] == "not_checked"
    assert rb.check_durability(tl, snap, None, Proj("P"))[0] == "not_checked"
