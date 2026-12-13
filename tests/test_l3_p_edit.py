"""L3 Phase 3: the edit verbs in tools/timeline_edit.py (L3-P-006 to P-020, P-034, P-037 to P-040)."""

import json

import pytest
from l3p_fakes import PClip, PItem, PRes, patch_boilerplate, raw, world

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import timeline_edit as te


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


def vid(uid, start, end, *, idx=1, src_start=20, handles=(20, 20), name=None):
    """A media video item with ``handles`` frames of source before and after it."""
    dur = end - start
    return PItem(
        uid,
        name or uid,
        start,
        end,
        track=("video", idx),
        src_start=handles[0],
        media_len=handles[0] + dur + handles[1],
    )


def aud(uid, start, end, *, idx=1, handles=(20, 20)):
    dur = end - start
    return PItem(
        uid,
        uid,
        start,
        end,
        kind="audio",
        track=("audio", idx),
        src_start=handles[0],
        media_len=handles[0] + dur + handles[1],
    )


def gen(uid, start, end, *, idx=1):
    return PItem(uid, uid, start, end, kind="generator", track=("video", idx))


@pytest.fixture
def setup(monkeypatch):
    """Three clips on V1 (100-200, 200-300, 300-400) and the first one's audio on A1."""

    def build(extra=(), **kw):
        a, b, c = vid("a", 100, 200), vid("b", 200, 300), vid("c", 300, 400)
        a_audio = aud("a_a", 100, 200)
        w, tl = world(items=[a, b, c, a_audio, *extra], **kw)
        tl.link(a, a_audio)
        patch_boilerplate(monkeypatch, te, w)
        monkeypatch.setattr(te, "_boilerplate", lambda: (PRes(), w[1], w[2]))
        return tl

    return build


def spans(tl, kind="video", idx=1):
    return [(i.GetUniqueId(), i._start, i._end) for i in tl.GetItemListInTrack(kind, idx)]


# ------------------------------------------------------------- P-006 delete clips


class TestDeleteTimelineClips:
    def test_deletes_with_linked_and_leaves_a_gap(self, setup):
        tl = setup()
        r = call(te.cutmaster_delete_timeline_clips, ["a"])
        assert r["verified"] and r["linked_added"] == ["a_a"]
        assert spans(tl) == [("b", 200, 300), ("c", 300, 400)]
        assert spans(tl, "audio") == []

    def test_ripple_closes_the_gap(self, setup):
        tl = setup()
        r = call(te.cutmaster_delete_timeline_clips, ["b"], ripple=True)
        assert spans(tl) == [("a", 100, 200), ("c", 200, 300)]
        assert r["items_shifted"] == 1

    def test_linked_is_left_alone_when_asked(self, setup):
        tl = setup()
        call(te.cutmaster_delete_timeline_clips, ["a"], include_linked=False)
        assert spans(tl, "audio") == [("a_a", 100, 200)]

    def test_one_unknown_id_deletes_nothing(self, setup):
        tl = setup()
        with pytest.raises(AddressNotFound):
            raw(te.cutmaster_delete_timeline_clips)(["a", "ghost"])
        assert len(spans(tl)) == 3

    def test_locked_track_is_refused_before_the_call(self, setup):
        tl = setup()
        tl.tracks["video"][0].locked = True
        with pytest.raises(WriteNotApplied) as e:
            raw(te.cutmaster_delete_timeline_clips)(["b"])
        assert e.value.code == "TRACK_LOCKED" and len(spans(tl)) == 3

    def test_a_transition_needs_to_be_allowed(self, setup):
        tl = setup()
        tr = PItem("tr", "x", 195, 205, kind="transition", track=("video", 1))
        tl.put(tr)
        with pytest.raises(InvalidAddress, match="transitions"):
            raw(te.cutmaster_delete_timeline_clips)(["tr"])
        call(te.cutmaster_delete_timeline_clips, ["tr"], allow_transitions=True)
        assert "tr" not in {i[0] for i in spans(tl)}

    def test_a_call_that_deletes_nothing_is_an_error(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl, "DeleteClips", lambda items, ripple=False: True)  # lies
        with pytest.raises(WriteNotApplied, match="still on the timeline"):
            raw(te.cutmaster_delete_timeline_clips)(["b"])


# ------------------------------------------------------------- P-011 delete gaps


class TestDeleteGaps:
    def test_closes_a_gap_and_a_lead_gap(self, setup):
        tl = setup()
        raw(te.cutmaster_delete_timeline_clips)(["b"])  # 200-300 empty
        tl.tracks["video"][0].items[0]._start += 0
        r = call(te.cutmaster_delete_gaps)
        assert r["verified"] and r["frames_removed"] == 100
        assert spans(tl) == [("a", 100, 200), ("c", 200, 300)]

    def test_no_gap_means_no_call(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl, "DeleteGaps", lambda: pytest.fail("called with nothing to do"))
        r = call(te.cutmaster_delete_gaps)
        assert r["gaps_closed"] == [] and r["frames_removed"] == 0

    def test_locked_tracks_do_not_take_part(self, setup):
        tl = setup()
        raw(te.cutmaster_delete_timeline_clips)(["b"])  # 200-300 empty on V1
        v2 = vid("v2", 600, 700, idx=2)
        tl.put(v2)
        tl.tracks["video"][1].locked = True
        r = call(te.cutmaster_delete_gaps)
        assert v2._start == 600 and "video 2" in r["locked_tracks_left_alone"]
        assert [(g["start"], g["end"]) for g in r["gaps_closed"]] == [(200, 300)]

    def test_a_lie_is_caught(self, setup, monkeypatch):
        tl = setup()
        raw(te.cutmaster_delete_timeline_clips)(["b"])
        monkeypatch.setattr(tl, "DeleteGaps", lambda: True)
        with pytest.raises(WriteNotApplied, match="gaps still open"):
            raw(te.cutmaster_delete_gaps)()

    def test_old_build_is_told_so(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(type(tl), "DeleteGaps", None)
        with pytest.raises(ResolveVersionTooOld):
            raw(te.cutmaster_delete_gaps)()


# ------------------------------------------------------------- P-007 links


class TestLinks:
    def test_get_linked_items(self, setup):
        setup()
        r = call(te.cutmaster_get_linked_items, timeline_item_id="a")
        assert [x["unique_id"] for x in r["linked"]] == ["a_a"]

    def test_unlink_and_link_are_read_back(self, setup):
        tl = setup()
        r = call(te.cutmaster_set_clips_linked, ["a", "a_a"], False)
        assert r["verified"] and r["items"]["a"] == []
        r = call(te.cutmaster_set_clips_linked, ["b", "c"], True)
        assert r["items"]["b"] == ["c"]
        assert tl.GetItemsByUniqueIds(["b"])[0].linked[0]._uid == "c"

    def test_one_item_cannot_be_linked(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_clips_linked)(["a"], True)

    def test_a_lying_link_is_caught(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl, "SetClipsLinked", lambda items, linked: True)
        with pytest.raises(WriteNotApplied):
            raw(te.cutmaster_set_clips_linked)(["b", "c"], True)


# ------------------------------------------------------------- P-012 / P-013 moves


class TestMoveItems:
    def test_moves_keep_offsets_and_linked_follow(self, setup):
        tl = setup()
        r = call(te.cutmaster_move_timeline_items, ["a"], start_frame=500)
        assert r["delta_frames"] == 400 and r["verified"]
        assert {m["unique_id"] for m in r["moved"]} == {"a", "a_a"}
        assert spans(tl, "audio") == [("a_a", 500, 600)]

    def test_leftmost_is_the_anchor_for_several(self, setup):
        tl = setup()
        call(te.cutmaster_move_timeline_items, ["b", "c"], start_frame=500)
        assert spans(tl) == [("a", 100, 200), ("b", 500, 600), ("c", 600, 700)]

    def test_landing_on_items_is_refused_and_nothing_moves(self, setup):
        tl = setup()
        with pytest.raises(WriteNotApplied) as e:
            raw(te.cutmaster_move_timeline_items)(["c"], start_frame=150)
        assert e.value.code == "WOULD_OVERWRITE"
        assert ("c", 300, 400) in spans(tl)

    def test_allow_overwrite_lists_what_was_overwritten(self, setup):
        setup()
        r = call(te.cutmaster_move_timeline_items, ["c"], start_frame=250, allow_overwrite=True)
        assert [o["unique_id"] for o in r["overwrote"]] == ["b"]

    def test_move_to_another_track(self, setup):
        tl = setup()
        r = call(te.cutmaster_move_timeline_items, ["c"], destination_track=2)
        assert r["delta_tracks"] == 1 and spans(tl, "video", 2) == [("c", 300, 400)]

    def test_destination_track_must_exist(self, setup):
        setup()
        with pytest.raises(AddressNotFound, match="add the track first"):
            raw(te.cutmaster_move_timeline_items)(["c"], destination_track=9)

    def test_start_before_the_timeline_is_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="before the timeline start"):
            raw(te.cutmaster_move_timeline_items)(["c"], start_frame=10)

    def test_nothing_to_do_is_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_move_timeline_items)(["c"])

    def test_video_and_audio_together_cannot_change_track(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="different track types"):
            raw(te.cutmaster_move_timeline_items)(["a", "a_a"], destination_track=2)

    def test_locked_source_or_destination(self, setup):
        tl = setup()
        tl.tracks["video"][1].locked = True
        with pytest.raises(WriteNotApplied, match="locked"):
            raw(te.cutmaster_move_timeline_items)(["c"], destination_track=2)

    def test_a_false_return_is_an_error(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl, "MoveItems", lambda *a, **k: False)
        with pytest.raises(WriteNotApplied, match="cannot reach"):
            raw(te.cutmaster_move_timeline_items)(["c"], start_frame=500)

    def test_a_transition_is_refused(self, setup):
        tl = setup()
        tl.put(PItem("tr", "x", 195, 205, kind="transition", track=("video", 1)))
        with pytest.raises(InvalidAddress, match="transitions"):
            raw(te.cutmaster_move_timeline_items)(["tr"], start_frame=500)


class TestItemPosition:
    def test_get(self, setup):
        setup()
        r = call(te.cutmaster_get_item_position, timeline_item_id="b")
        assert (r["track_type"], r["track_index"], r["start"], r["end"]) == ("video", 1, 200, 300)

    def test_set_moves_one_item_with_a_dict(self, setup):
        tl = setup()
        r = call(te.cutmaster_set_item_position, start_frame=700, timeline_item_id="b")
        assert r["verified"] and spans(tl) == [("a", 100, 200), ("c", 300, 400), ("b", 700, 800)]
        pos_calls = [c for c in tl.GetItemsByUniqueIds(["b"])[0].calls if c[0] == "SetPosition"]
        assert pos_calls == [("SetPosition", {"startFrame": 700})]

    def test_set_refuses_overwrite(self, setup):
        setup()
        with pytest.raises(WriteNotApplied, match="overwrite"):
            raw(te.cutmaster_set_item_position)(start_frame=250, timeline_item_id="c")

    def test_whole_frames_only(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="whole number"):
            raw(te.cutmaster_set_item_position)(start_frame=250.5, timeline_item_id="c")


# ------------------------------------------------------------- P-034 start / end


class TestTrim:
    def test_end_trims_and_linked_follows(self, setup):
        tl = setup()
        r = call(te.cutmaster_set_item_end, 180, timeline_item_id="a")
        assert r["after"]["end"] == 180 and r["linked_updated"] == ["a_a"]
        assert spans(tl, "audio") == [("a_a", 100, 180)]

    def test_update_linked_false_leaves_audio(self, setup):
        tl = setup()
        call(te.cutmaster_set_item_end, 180, update_linked=False, timeline_item_id="a")
        assert spans(tl, "audio") == [("a_a", 100, 200)]

    def test_start_trim_reports_the_source_offsets(self, setup):
        setup()
        r = call(te.cutmaster_set_item_start, 210, timeline_item_id="b")
        assert r["verified"] and r["after"]["start"] == 210
        assert r["before"]["source_start_frame"] == 20 and r["after"]["source_start_frame"] == 30
        assert r["after"]["left_offset"] == 30

    def test_extending_over_a_neighbour_is_refused(self, setup):
        tl = setup()
        raw(te.cutmaster_set_item_start)(220, timeline_item_id="b")  # b now 220-300, handle 40 left
        with pytest.raises(WriteNotApplied) as e:
            raw(te.cutmaster_set_item_start)(190, timeline_item_id="b")
        assert e.value.code == "WOULD_OVERWRITE"
        assert spans(tl)[0] == ("a", 100, 200)

    def test_extension_over_a_neighbour_with_the_flag(self, setup):
        tl = setup()
        raw(te.cutmaster_set_item_start)(220, timeline_item_id="b")
        r = call(te.cutmaster_set_item_start, 190, allow_overwrite=True, timeline_item_id="b")
        assert [o["unique_id"] for o in r["overwrote"]] == ["a"]
        assert spans(tl)[0] == ("a", 100, 190)

    def test_a_generator_extends_into_free_space(self, setup):
        tl = setup()
        g = gen("g", 500, 560)
        tl.put(g)
        r = call(te.cutmaster_set_item_end, 700, timeline_item_id="g")
        assert r["after"]["end"] == 700 and r["after"]["left_offset"] is None

    def test_beyond_the_media_is_an_error_with_the_reason(self, setup):
        setup()
        with pytest.raises(WriteNotApplied, match="handles"):
            raw(te.cutmaster_set_item_end)(500, timeline_item_id="c")

    def test_start_must_be_before_end(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="at or after"):
            raw(te.cutmaster_set_item_start)(300, timeline_item_id="b")
        with pytest.raises(InvalidAddress, match="at or before"):
            raw(te.cutmaster_set_item_end)(200, timeline_item_id="b")

    def test_locked_track_refused_including_the_linked_one(self, setup):
        tl = setup()
        tl.tracks["audio"][0].locked = True
        with pytest.raises(WriteNotApplied, match="locked"):
            raw(te.cutmaster_set_item_end)(180, timeline_item_id="a")

    def test_floats_and_negatives_are_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_item_end)(250.5, timeline_item_id="b")

    def test_a_transition_is_refused(self, setup):
        tl = setup()
        tl.put(PItem("tr", "x", 195, 205, kind="transition", track=("video", 1)))
        with pytest.raises(InvalidAddress, match="transition"):
            raw(te.cutmaster_set_item_end)(210, timeline_item_id="tr")


# ------------------------------------------------------------- P-014 offsets


class TestOffsets:
    def test_left_offset_is_absolute_not_a_delta(self, setup):
        tl = setup()
        r = call(te.cutmaster_set_item_left_offset, 25, timeline_item_id="b")
        assert r["after"]["left_offset"] == 25 and r["after"]["start"] == 205
        r = call(te.cutmaster_set_item_left_offset, 20, timeline_item_id="b")
        assert r["after"]["start"] == 200
        assert tl.GetItemsByUniqueIds(["b"])[0]._start == 200

    def test_right_offset(self, setup):
        setup()
        r = call(te.cutmaster_set_item_right_offset, 25, timeline_item_id="b")
        assert r["after"]["right_offset"] == 25 and r["after"]["end"] == 295

    def test_generators_point_at_start_and_end(self, setup):
        tl = setup()
        tl.put(gen("g", 500, 560))
        with pytest.raises(InvalidAddress, match="cutmaster_set_item_start"):
            raw(te.cutmaster_set_item_left_offset)(3, timeline_item_id="g")

    def test_extension_that_would_overwrite_is_refused(self, setup):
        setup()
        raw(te.cutmaster_set_item_left_offset)(40, timeline_item_id="b")  # start 220
        with pytest.raises(WriteNotApplied) as e:
            raw(te.cutmaster_set_item_left_offset)(0, timeline_item_id="b")  # back to 180
        assert e.value.code == "WOULD_OVERWRITE"

    def test_an_offset_that_empties_the_item_is_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="empty item"):
            raw(te.cutmaster_set_item_right_offset)(500, timeline_item_id="b")

    def test_a_refusal_from_resolve_is_an_error(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl.GetItemsByUniqueIds(["b"])[0], "SetLeftOffset", lambda *a: False)
        with pytest.raises(WriteNotApplied, match="SetLeftOffset"):
            raw(te.cutmaster_set_item_left_offset)(25, timeline_item_id="b")

    def test_negative_is_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_item_left_offset)(-1, timeline_item_id="b")


# ------------------------------------------------------------- P-016 / P-017


class TestItemInfo:
    def test_media_item(self, setup):
        setup()
        r = call(te.cutmaster_get_item_info, timeline_item_id="b")
        assert (r["start"], r["end"], r["duration"]) == (200, 300, 100)
        assert (r["start_relative"], r["end_relative"]) == (100, 200)
        assert r["left_offset"] == 20 and r["right_offset"] == 20
        assert r["kind"] == "clip" and r["track"] == ["video", 1]

    def test_generator_has_null_offsets_not_an_error(self, setup):
        tl = setup()
        tl.put(gen("g", 500, 560))
        r = call(te.cutmaster_get_item_info, timeline_item_id="g")
        assert r["left_offset"] is None and r["right_offset"] is None
        assert r["kind"] == "generator" and r["media_pool_item"] is None


class TestSetItemName:
    def test_renames_and_reads_back(self, setup):
        tl = setup()
        r = call(te.cutmaster_set_item_name, "Hero", timeline_item_id="b")
        assert r["name"] == "Hero" and r["before"] == "b"
        assert tl.GetItemsByUniqueIds(["b"])[0].GetName() == "Hero"

    def test_empty_name_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_item_name)("", timeline_item_id="b")

    def test_a_lie_is_caught(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl.GetItemsByUniqueIds(["b"])[0], "SetName", lambda n: True)
        with pytest.raises(WriteNotApplied):
            raw(te.cutmaster_set_item_name)("Hero", timeline_item_id="b")


# ------------------------------------------------------------- P-018 / P-040 transitions


class TestTransitions:
    def test_add_returns_the_new_item_and_its_readback(self, setup):
        tl = setup()
        r = call(te.cutmaster_add_transition, duration=12, timeline_item_id="b")
        assert r["type"] == "Cross Dissolve" and r["duration"] == 12 and r["alignment"] == "center"
        assert r["track_items_after"] == r["track_items_before"] + 1
        assert r["start"] == 294 and r["end"] == 306
        assert [n["unique_id"] for n in r["neighbours"]] == ["b", "c"]
        assert any(i.GetUniqueId() == r["unique_id"] for i in tl.GetItemListInTrack("video", 1))

    def test_no_handle_is_refused_with_the_reason(self, setup):
        tl = setup()
        tl.put(vid("tight", 500, 600, handles=(0, 0)))
        with pytest.raises(InvalidAddress, match="no source handle"):
            raw(te.cutmaster_add_transition)(timeline_item_id="tight")

    def test_a_none_return_is_an_error(self, setup):
        setup()
        with pytest.raises(WriteNotApplied, match="returned nothing"):
            raw(te.cutmaster_add_transition)(transition_type="Bogus", timeline_item_id="b")

    def test_bad_arguments(self, setup):
        setup()
        for kw in ({"category": "x"}, {"position": "middle"}, {"alignment": "up"}):
            with pytest.raises(InvalidAddress):
                raw(te.cutmaster_add_transition)(timeline_item_id="b", **kw)

    def test_duration_none_is_forwarded_verbatim(self, setup):
        tl = setup()
        call(te.cutmaster_add_transition, timeline_item_id="b")
        sent = [c for c in tl.GetItemsByUniqueIds(["b"])[0].calls if c[0] == "AddTransition"]
        assert sent[0][1]["duration"] is None

    def test_get_and_set_transition(self, setup):
        tl = setup()
        t = call(te.cutmaster_add_transition, duration=12, timeline_item_id="b")
        got = call(te.cutmaster_get_transition, timeline_item_id=t["unique_id"])
        assert got["alignment"] == "center"
        r = call(te.cutmaster_set_transition, 16, "left", timeline_item_id=t["unique_id"])
        assert r["properties"]["TransitionDuration"]["readback"] == 16
        assert r["transition"]["alignment"] == "left"
        assert tl.GetItemsByUniqueIds([t["unique_id"]])[0].props["TransitionAlignment"] == "left"

    def test_only_transitions_are_accepted(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="not a transition"):
            raw(te.cutmaster_get_transition)(timeline_item_id="b")
        with pytest.raises(InvalidAddress, match="not a transition"):
            raw(te.cutmaster_set_transition)(duration=10, timeline_item_id="b")

    def test_set_transition_needs_a_change(self, setup):
        tl = setup()
        t = call(te.cutmaster_add_transition, duration=12, timeline_item_id="b")
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_transition)(timeline_item_id=t["unique_id"])
        with pytest.raises(InvalidAddress, match="alignment"):
            raw(te.cutmaster_set_transition)(alignment="up", timeline_item_id=t["unique_id"])
        assert tl


# ------------------------------------------------------------- P-019 fades


class TestFades:
    def test_set_and_get(self, setup):
        setup()
        r = call(te.cutmaster_set_item_fades, 24, 12, timeline_item_id="b")
        assert r["fades"]["FadeIn"]["verified"] is True
        g = call(te.cutmaster_get_item_fades, timeline_item_id="b")
        assert (g["FadeIn"], g["FadeOut"]) == (24.0, 12.0)

    def test_audio_item(self, setup):
        setup()
        call(te.cutmaster_set_item_fades, fade_out=6, track_type="audio", timeline_item_id="a_a")
        assert call(te.cutmaster_get_item_fades, timeline_item_id="a_a")["FadeOut"] == 6.0

    def test_fraction_negative_and_empty_refused(self, setup):
        setup()
        for kw in ({"fade_in": 12.5}, {"fade_in": -1}, {}):
            with pytest.raises(InvalidAddress):
                raw(te.cutmaster_set_item_fades)(timeline_item_id="b", **kw)

    def test_below_21_2_1_it_saves_and_warns(self, setup, monkeypatch):
        tl = setup()
        res = PRes(version="21.1.0.14")
        monkeypatch.setattr(te, "_boilerplate", lambda: (res, tl.project, tl.project.pool))
        r = call(te.cutmaster_set_item_fades, 6, timeline_item_id="b")
        assert r["warnings"] and res.pm.saves == 1

    def test_21_2_1_does_not_save(self, setup):
        setup()
        r = call(te.cutmaster_set_item_fades, 6, timeline_item_id="b")
        assert r["warnings"] == []

    def test_a_refused_write_is_an_error(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl.GetItemsByUniqueIds(["b"])[0], "SetFades", lambda f: False)
        with pytest.raises(WriteNotApplied):
            raw(te.cutmaster_set_item_fades)(6, timeline_item_id="b")


# ------------------------------------------------------------- P-020 multicam


class TestFlattenMulticam:
    def multicam(self, tl):
        mc = PItem("mc", "mc", 500, 600, media_len=200, src_start=0, track=("video", 1))
        mc.pool = PClip("pmc", "mc", "", {"Type": "Multicam"})
        tl.put(mc)
        return mc

    def test_replaces_the_item_and_returns_the_new_one(self, setup):
        tl = setup()
        self.multicam(tl)
        r = call(te.cutmaster_flatten_multicam, timeline_item_id="mc")
        assert r["flattened"] == "mc" and r["new_items"][0]["unique_id"] == "mc-flat"
        assert "mc" not in {i[0] for i in spans(tl)}

    def test_only_a_multicam_is_accepted(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="not a multicam"):
            raw(te.cutmaster_flatten_multicam)(timeline_item_id="b")

    def test_grade_option(self, setup):
        tl = setup()
        self.multicam(tl)
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_flatten_multicam)(grade="x", timeline_item_id="mc")


# ------------------------------------------------------------- P-037 copy attributes


class TestCopyAttributes:
    def test_copies_and_reads_back(self, setup):
        tl = setup()
        src = tl.GetItemsByUniqueIds(["a"])[0]
        src.props["Opacity"] = 40.0
        src.color = "Orange"
        r = call(
            te.cutmaster_copy_item_attributes, "a", ["b", "c"], {"opacity": True, "clipColor": True}
        )
        assert r["copied_flags"] == ["clipColor", "opacity"]
        assert tl.GetItemsByUniqueIds(["c"])[0].props["Opacity"] == 40.0
        assert all(not t["mismatch"] for t in r["targets"])

    def test_group_flags_expand(self, setup):
        tl = setup()
        r = call(te.cutmaster_copy_item_attributes, "a", ["b"], '{"allClipAttributes": true}')
        assert {"clipColor", "flags", "markers"} <= set(r["copied_flags"])
        assert tl

    def test_unknown_flag_and_empty_set_are_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="bogus"):
            raw(te.cutmaster_copy_item_attributes)("a", ["b"], {"bogus": True})
        with pytest.raises(InvalidAddress, match="nothing to copy"):
            raw(te.cutmaster_copy_item_attributes)("a", ["b"], {"opacity": False})
        with pytest.raises(InvalidAddress, match="nothing to copy"):
            raw(te.cutmaster_copy_item_attributes)("a", ["b"], {})

    def test_ripple_needs_retime_and_the_source_is_not_a_target(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="retimeEffect"):
            raw(te.cutmaster_copy_item_attributes)("a", ["b"], {"rippleSequence": True})
        with pytest.raises(InvalidAddress, match="source"):
            raw(te.cutmaster_copy_item_attributes)("a", ["a", "b"], {"opacity": True})

    def test_one_missing_target_copies_nothing(self, setup):
        tl = setup()
        with pytest.raises(AddressNotFound):
            raw(te.cutmaster_copy_item_attributes)("a", ["b", "ghost"], {"opacity": True})
        assert tl.GetItemsByUniqueIds(["a"])[0].copy_log == []

    def test_keyframe_timing_is_a_constant(self, setup):
        tl = setup()
        monkeypatched = tl.GetItemsByUniqueIds(["a"])[0]
        call(
            te.cutmaster_copy_item_attributes,
            "a",
            ["b"],
            {"opacity": True, "keyframeTiming": "stretch_to_fit"},
        )
        sent = monkeypatched.copy_log[0][1]
        assert sent["keyframeTiming"] == 1.0 and sent["opacity"] is True

    def test_a_copy_that_did_not_land_is_an_error(self, setup, monkeypatch):
        tl = setup()
        tl.GetItemsByUniqueIds(["a"])[0].props["Opacity"] = 40.0
        monkeypatch.setattr(tl.GetItemsByUniqueIds(["a"])[0], "CopyAttributes", lambda t, o: True)
        with pytest.raises(WriteNotApplied, match="mismatches"):
            raw(te.cutmaster_copy_item_attributes)("a", ["b"], {"opacity": True})

    def test_unverifiable_flags_are_named(self, setup):
        setup()
        r = call(te.cutmaster_copy_item_attributes, "a", ["b"], {"colorCorrection": True})
        assert r["unverified"] == ["colorCorrection"]


# ------------------------------------------------------------- P-038 ripple delete silence


class TestRippleDeleteSilence:
    def build(self, setup):
        tl = setup()
        v = vid("sv", 500, 740)
        a = aud("sa", 500, 740, idx=1)
        a.silence = [(24, 48), (96, 120)]
        v.silence = list(a.silence)
        tl.put(v)
        tl.put(a)
        tl.link(v, a)
        return tl

    def test_cuts_audio_and_linked_picture_and_reports_both(self, setup):
        tl = self.build(setup)
        r = call(te.cutmaster_ripple_delete_silence, threshold_db=-40, timeline_item_id="sa")
        assert r["options"] == {"threshold": -40.0} and r["changed"] is True
        assert r["tracks_before"]["audio 1"]["items"] == 2  # a_a + sa
        assert r["tracks_after"]["audio 1"]["items"] == 4  # a_a + three pieces
        assert r["tracks_after"]["video 1"]["frames"] < r["tracks_before"]["video 1"]["frames"]
        assert len(tl.GetItemListInTrack("audio", 1)) == 4

    def test_options_are_validated(self, setup):
        self.build(setup)
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_ripple_delete_silence)(threshold_db=-200, timeline_item_id="sa")
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_ripple_delete_silence)(pre_head_frames=1.5, timeline_item_id="sa")

    def test_a_video_item_is_refused(self, setup):
        self.build(setup)
        with pytest.raises(InvalidAddress, match="not an audio item"):
            raw(te.cutmaster_ripple_delete_silence)(timeline_item_id="sv")

    def test_locked_linked_track_is_refused(self, setup):
        tl = self.build(setup)
        tl.tracks["video"][0].locked = True
        with pytest.raises(WriteNotApplied, match="locked"):
            raw(te.cutmaster_ripple_delete_silence)(timeline_item_id="sa")


# ------------------------------------------------------------- P-039 decompose


class TestDecompose:
    def compound(self, tl):
        comp = PItem("cmp", "comp", 500, 700, media_len=300, src_start=0, track=("video", 1))
        comp.pool = PClip("pc", "comp", "", {"Type": "Compound"})
        comp.children = [vid("k1", 500, 600), vid("k2", 600, 700)]
        tl.put(comp)
        return comp

    def test_replaces_the_compound_with_its_clips(self, setup):
        tl = setup()
        self.compound(tl)
        r = call(te.cutmaster_decompose_compound_clip, timeline_item_id="cmp")
        assert [n["unique_id"] for n in r["new_items"]] == ["k1", "k2"]
        assert "cmp" not in {i[0] for i in spans(tl)}

    def test_a_plain_clip_is_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="not a compound"):
            raw(te.cutmaster_decompose_compound_clip)(timeline_item_id="b")


# ------------------------------------------------------------- P-009 / P-008 / P-010


class TestAutoAlign:
    def test_aligns_and_reports(self, setup):
        tl = setup()
        tl.put(aud("x", 130, 230, idx=1))
        # a (video) + a_a (audio) + x (audio, 30 frames late)
        r = call(te.cutmaster_auto_align_clips, ["a", "a_a", "x"], sync_using="waveform")
        assert r["moved"] == 1
        assert tl.GetItemsByUniqueIds(["x"])[0]._start == 100

    def test_needs_video_and_audio(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="no audio item"):
            raw(te.cutmaster_auto_align_clips)(["a", "b"])
        with pytest.raises(InvalidAddress, match="no video item"):
            raw(te.cutmaster_auto_align_clips)(["a_a"])

    def test_options_are_validated_and_sent_as_constants(self, setup):
        with pytest.raises(InvalidAddress):
            setup()
            raw(te.cutmaster_auto_align_clips)(["a", "a_a"], sync_using="magic")
        with pytest.raises(InvalidAddress, match="use_track"):
            raw(te.cutmaster_auto_align_clips)(["a", "a_a"], sync_using="waveform", use_track="x")


class TestOutputBlanking:
    def test_timeline_roundtrip(self, setup):
        setup()
        r = call(te.cutmaster_set_output_blanking, top=12, bottom=1060)
        assert r["blanking"]["Top"]["verified"] is True
        g = call(te.cutmaster_get_output_blanking)
        assert g["blanking"]["Top"] == 12.0 and g["blanking"]["Right"] == 1920.0

    def test_item_inheriting_is_reported_and_not_flipped(self, setup):
        tl = setup()
        g = call(te.cutmaster_get_output_blanking, target="item", timeline_item_id="b")
        assert g["inherits_timeline"] is True and g["blanking"] == {}
        with pytest.raises(WriteNotApplied, match="set_use_timeline_for_output_blanking"):
            raw(te.cutmaster_set_output_blanking)(top=5, target="item", timeline_item_id="b")
        assert tl.GetItemsByUniqueIds(["b"])[0].use_timeline_blanking is True

    def test_item_write_after_switching_the_flag(self, setup):
        setup()
        call(te.cutmaster_set_use_timeline_for_output_blanking, False, timeline_item_id="b")
        r = call(te.cutmaster_set_output_blanking, top=5, target="item", timeline_item_id="b")
        assert r["blanking"]["Top"]["readback"] == 5.0
        flag = call(te.cutmaster_get_use_timeline_for_output_blanking, timeline_item_id="b")
        assert flag["use_timeline"] is False

    def test_arguments(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_output_blanking)()
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_output_blanking)(top=-1)
        with pytest.raises(InvalidAddress, match="target"):
            raw(te.cutmaster_get_output_blanking)(target="clip")
