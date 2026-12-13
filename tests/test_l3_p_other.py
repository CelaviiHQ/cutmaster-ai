"""L3 Phase 3: timeline_items, timeline_mgmt, markers, interchange and native-AI additions
(L3-P-001 to P-005, P-015, P-021, P-022, P-026 to P-033, P-035, P-036)."""

import json

import pytest
from l3p_fakes import PClip, PItem, PRes, raw, world

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import interchange as ic
from cutmaster_ai.tools import markers as mk
from cutmaster_ai.tools import timeline_edit as te
from cutmaster_ai.tools import timeline_items as ti
from cutmaster_ai.tools import timeline_mgmt as tm
from cutmaster_ai.tools import timeline_native_ai as na


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


def vid(uid, start, end, *, idx=1, handles=(20, 20)):
    dur = end - start
    return PItem(
        uid,
        uid,
        start,
        end,
        track=("video", idx),
        src_start=handles[0],
        media_len=handles[0] + dur + handles[1],
    )


@pytest.fixture
def setup(monkeypatch):
    def build(**kw):
        a, b = vid("a", 100, 200), vid("b", 200, 300)
        w, tl = world(items=[a, b], **kw)
        res = PRes()
        for mod in (te, ti, tm, mk, ic, na):
            monkeypatch.setattr(mod, "_boilerplate", lambda w=w, res=res: (res, w[1], w[2]))
        tl.project = w[1]
        return tl

    return build


# ------------------------------------------------------------- P-001 mark in/out


class TestMarkInOut:
    def test_roundtrip_all(self, setup):
        tl = setup()
        r = call(ti.cutmaster_set_mark_in_out, 10, 50)
        assert r["verified"] and r["video"] == {"in": 10, "out": 50} and r["audio"] == r["video"]
        assert call(ti.cutmaster_get_mark_in_out)["frame_space"] == "timeline-relative"
        r = call(ti.cutmaster_clear_mark_in_out)
        assert r["video"] is None and r["audio"] is None
        assert tl.marks == {"video": {}, "audio": {}}

    def test_one_type_only(self, setup):
        tl = setup()
        call(ti.cutmaster_set_mark_in_out, 10, 50, "video")
        call(ti.cutmaster_set_mark_in_out, 5, 20, "audio")
        r = call(ti.cutmaster_clear_mark_in_out, "video")
        assert r["video"] is None and r["audio"] == {"in": 5, "out": 20}
        assert tl.marks["audio"] == {"in": 5, "out": 20}

    def test_in_after_out_negative_and_bad_type_refused(self, setup):
        setup()
        for args in ((50, 10), (-1, 10), (1, 2, "both")):
            with pytest.raises(InvalidAddress):
                raw(ti.cutmaster_set_mark_in_out)(*args)

    def test_past_the_end_is_a_warning(self, setup):
        setup()
        r = call(ti.cutmaster_set_mark_in_out, 10, 5000)
        assert "past the timeline end" in r["warnings"][0]

    def test_a_refused_write_is_an_error(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl, "SetMarkInOut", lambda *a: True)  # accepts, stores nothing
        with pytest.raises(WriteNotApplied):
            raw(ti.cutmaster_set_mark_in_out)(10, 50)


# ------------------------------------------------------------- P-002 selection


class TestSelected:
    def test_empty_is_valid(self, setup):
        setup()
        assert call(ti.cutmaster_get_selected_timeline_items)["count"] == 0

    def test_transitions_are_skipped_unless_asked(self, setup):
        tl = setup()
        tr = PItem("tr", "x", 195, 205, kind="transition", track=("video", 1))
        tl.put(tr)
        tl.selected = [tl.GetItemsByUniqueIds(["a"])[0], tr]
        r = call(ti.cutmaster_get_selected_timeline_items)
        assert [i["unique_id"] for i in r["items"]] == ["a"] and r["transitions_skipped"] == 1
        r = call(ti.cutmaster_get_selected_timeline_items, include_transitions=True)
        assert [i["kind"] for i in r["items"]] == ["video", "transition"]

    def test_old_build_says_so(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(type(tl), "GetSelectedClips", None)
        with pytest.raises(ResolveVersionTooOld):
            raw(ti.cutmaster_get_selected_timeline_items)()


# ------------------------------------------------------------- P-021 / P-022


class TestTakes:
    def test_add_and_delete(self, setup):
        tl = setup()
        clip = PClip("c1", "alt.mov", "/m/alt.mov")
        tl.project.pool.root.clips.append(clip)
        r = call(ti.cutmaster_add_take, "alt.mov", timeline_item_id="a")
        assert (r["takes_before"], r["takes_after"]) == (0, 2)
        r = call(ti.cutmaster_add_take, "alt.mov", 10, 60, timeline_item_id="a")
        assert r["takes_after"] == 3
        r = call(ti.cutmaster_delete_take, 2, timeline_item_id="a")
        assert r["takes_after"] == 2

    def test_delete_range_is_checked(self, setup):
        setup()
        for bad in (0, 5):
            with pytest.raises(InvalidAddress):
                raw(ti.cutmaster_delete_take)(bad, timeline_item_id="a")

    def test_add_range_is_checked(self, setup):
        tl = setup()
        tl.project.pool.root.clips.append(PClip("c1", "alt.mov", "/m/alt.mov"))
        with pytest.raises(InvalidAddress):
            raw(ti.cutmaster_add_take)("alt.mov", 60, 10, timeline_item_id="a")

    def test_unknown_clip(self, setup):
        setup()
        with pytest.raises(AddressNotFound):
            raw(ti.cutmaster_add_take)("ghost.mov", timeline_item_id="a")


class TestClipColor:
    def test_get_and_clear(self, setup):
        tl = setup()
        item = tl.GetItemsByUniqueIds(["a"])[0]
        item.color = "Orange"
        assert (
            call(ti.cutmaster_get_item_clip_color, timeline_item_id="a")["clip_color"] == "Orange"
        )
        r = call(ti.cutmaster_clear_item_clip_color, timeline_item_id="a")
        assert r["before"] == "Orange" and item.color == ""

    def test_clear_that_does_not_clear_is_an_error(self, setup, monkeypatch):
        tl = setup()
        item = tl.GetItemsByUniqueIds(["a"])[0]
        item.color = "Orange"
        monkeypatch.setattr(item, "ClearClipColor", lambda: True, raising=False)
        with pytest.raises(WriteNotApplied):
            raw(ti.cutmaster_clear_item_clip_color)(timeline_item_id="a")


# ------------------------------------------------------------- P-030 grade snapshots


class TestGradeSnapshots:
    def test_snapshot_then_restore(self, setup):
        tl = setup()
        item = tl.GetItemsByUniqueIds(["a"])[0]
        r = call(ti.cutmaster_grade_version_snapshot, "before-edit", timeline_item_id="a")
        assert (
            r["status"] == "added"
            and r["previous"] == "Version 1"
            and r["current"] == "before-edit"
        )
        r = call(ti.cutmaster_grade_version_restore, "Version 1", timeline_item_id="a")
        assert r["status"] == "restored" and item.current_version == "Version 1"

    def test_an_existing_name_is_never_overwritten(self, setup):
        setup()
        call(ti.cutmaster_grade_version_snapshot, "keep", timeline_item_id="a")
        r = call(ti.cutmaster_grade_version_snapshot, "keep", timeline_item_id="a")
        assert r["status"] == "version_exists"

    def test_restore_of_a_missing_name(self, setup):
        setup()
        with pytest.raises(InvalidAddress, match="no 'ghost' version"):
            raw(ti.cutmaster_grade_version_restore)("ghost", timeline_item_id="a")

    def test_the_plain_functions_work_without_tools(self, setup):
        tl = setup()
        item = tl.GetItemsByUniqueIds(["a"])[0]
        out = ti.grade_version_snapshot(item, "x")
        assert out["status"] == "added"
        assert ti.grade_version_restore(item, "Version 1")["current"] == "Version 1"


# ------------------------------------------------------------- P-035 / P-036 effects


class TestEffects:
    def test_list_available(self, setup):
        setup()
        r = call(ti.cutmaster_list_available_effects)
        assert r["count"] == 3 and {e["category"] for e in r["effects"]} == {"fusion", "ofx"}
        assert call(ti.cutmaster_list_available_effects, "video", "blur")["count"] == 1
        assert call(ti.cutmaster_list_available_effects, "audio")["effects"][0]["name"] == "Chorus"
        with pytest.raises(InvalidAddress, match="photo"):
            raw(ti.cutmaster_list_available_effects)("photo")

    def test_add_get_move_disable_delete(self, setup):
        setup()
        call(ti.cutmaster_add_effect, "fusion", "Fusion/Effects/Zoom", timeline_item_id="a")
        r = call(ti.cutmaster_add_effect, "fusion", "Fusion/Effects/Warp", timeline_item_id="a")
        assert [e["name"] for e in r["effects"]] == ["Zoom", "Warp"]
        r = call(ti.cutmaster_move_effect, "fusion", 1, 2, timeline_item_id="a")
        assert [e["name"] for e in r["effects"]] == ["Warp", "Zoom"]
        r = call(ti.cutmaster_set_effect_enabled, "fusion", 2, False, timeline_item_id="a")
        assert r["enabled"] is False
        listed = call(ti.cutmaster_get_effects, "fusion", timeline_item_id="a")
        assert [(e["index"], e["enabled"]) for e in listed["effects"]] == [(1, True), (2, False)]
        r = call(ti.cutmaster_delete_effects, "fusion", [1], timeline_item_id="a")
        assert [e["name"] for e in r["effects"]] == ["Zoom"]

    def test_unknown_id_and_category_are_refused_before_the_call(self, setup):
        tl = setup()
        with pytest.raises(InvalidAddress, match="not an available"):
            raw(ti.cutmaster_add_effect)("fusion", "nope", timeline_item_id="a")
        with pytest.raises(InvalidAddress, match="category"):
            raw(ti.cutmaster_add_effect)("photo", "x", timeline_item_id="a")
        assert tl.GetItemsByUniqueIds(["a"])[0].effects["fusion"] == []

    def test_a_video_effect_on_an_audio_item_is_an_error(self, setup):
        tl = setup()
        tl.put(PItem("au", "au", 100, 200, kind="audio", track=("audio", 1), media_len=200))
        with pytest.raises(WriteNotApplied, match="may not take"):
            raw(ti.cutmaster_add_effect)(
                "fusion", "Fusion/Effects/Zoom", "audio", timeline_item_id="au"
            )

    def test_delete_is_all_or_nothing(self, setup):
        tl = setup()
        call(ti.cutmaster_add_effect, "fusion", "Fusion/Effects/Zoom", timeline_item_id="a")
        with pytest.raises(InvalidAddress, match="no fusion effect 5"):
            raw(ti.cutmaster_delete_effects)("fusion", [1, 5], timeline_item_id="a")
        assert len(tl.GetItemsByUniqueIds(["a"])[0].effects["fusion"]) == 1
        with pytest.raises(InvalidAddress):
            raw(ti.cutmaster_delete_effects)("fusion", [], timeline_item_id="a")
        with pytest.raises(InvalidAddress):
            raw(ti.cutmaster_delete_effects)("fusion", [1, 1], timeline_item_id="a")

    def test_move_index_range(self, setup):
        setup()
        call(ti.cutmaster_add_effect, "fusion", "Fusion/Effects/Zoom", timeline_item_id="a")
        with pytest.raises(InvalidAddress, match="new_index"):
            raw(ti.cutmaster_move_effect)("fusion", 1, 3, timeline_item_id="a")


# ------------------------------------------------------------- P-003 / P-004 / P-005 / P-033


class TestTrackInfo:
    def test_fields(self, setup):
        tl = setup()
        tl.tracks["video"][0].name = "Main"
        r = call(tm.cutmaster_get_track_info, "video", 1)
        assert (r["name"], r["enabled"], r["locked"], r["item_count"]) == ("Main", True, False, 2)
        assert call(tm.cutmaster_get_track_info, "audio", 1)["sub_type"] == "stereo"

    def test_range_is_checked(self, setup):
        setup()
        with pytest.raises(AddressNotFound):
            raw(tm.cutmaster_get_track_info)("video", 9)


class TestStartTimecode:
    def test_sets_and_reads_back_and_shifts_frames(self, setup):
        tl = setup()
        r = call(tm.cutmaster_set_timeline_start_timecode, "01:00:00:00")
        assert r["after"]["timecode"] == "01:00:00:00" and r["after"]["frame"] == 86400
        assert tl.GetItemsByUniqueIds(["a"])[0]._start == 100 + (86400 - 100)
        assert r["warnings"]

    def test_bad_timecode(self, setup):
        setup()
        for bad in ("", "1:00:00", "01:00:00:0x"):
            with pytest.raises(InvalidAddress):
                raw(tm.cutmaster_set_timeline_start_timecode)(bad)

    def test_a_refusal_is_an_error(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(tl, "SetStartTimecode", lambda tc: False)
        with pytest.raises(WriteNotApplied):
            raw(tm.cutmaster_set_timeline_start_timecode)("02:00:00:00")


class TestTimelineSettings:
    def test_write_needs_custom_settings(self, setup):
        tl = setup()
        with pytest.raises(InvalidAddress, match="useCustomSettings"):
            raw(tm.cutmaster_set_timeline_setting)({"timelineResolutionWidth": "1280"})
        r = call(tm.cutmaster_set_timeline_setting, {"useCustomSettings": "1"})
        assert r["settings"]["useCustomSettings"]["verified"] is True
        r = call(tm.cutmaster_set_timeline_setting, '{"timelineResolutionWidth": "1280"}')
        assert r["settings"]["timelineResolutionWidth"]["readback"] == "1280"
        assert tl.settings["timelineResolutionWidth"] == "1280"

    def test_turning_custom_on_and_writing_together_is_allowed(self, setup):
        setup()
        r = call(
            tm.cutmaster_set_timeline_setting,
            {"useCustomSettings": "1", "timelineResolutionWidth": "1280"},
        )
        assert r["settings"]["timelineResolutionWidth"]["verified"] is True

    def test_get_reports_the_flag_that_get_settings_omits(self, setup):
        setup()
        r = call(tm.cutmaster_get_timeline_setting)
        assert r["useCustomSettings"] == "0" and "timelineFrameRate" in r["settings"]
        one = call(tm.cutmaster_get_timeline_setting, "timelineResolutionWidth")
        assert one["settings"] == {"timelineResolutionWidth": "1920"}
        with pytest.raises(InvalidAddress, match="not a timeline setting"):
            raw(tm.cutmaster_get_timeline_setting)("bogusKey")

    def test_a_refused_key_is_named(self, setup):
        setup()
        call(tm.cutmaster_set_timeline_setting, {"useCustomSettings": "1"})
        with pytest.raises(WriteNotApplied, match="timelineBogus"):
            raw(tm.cutmaster_set_timeline_setting)({"timelineBogus": "1"})

    def test_empty_and_bad_json(self, setup):
        setup()
        for bad in ({}, "not json", "[1]"):
            with pytest.raises(InvalidAddress):
                raw(tm.cutmaster_set_timeline_setting)(bad)


class TestTimelineEnabled:
    def test_roundtrip_and_list(self, setup):
        from l3p_fakes import PTl

        tl = setup()
        other = PTl("b", "B")
        other.project = tl.project
        tl.project.timelines.append(other)
        r = call(tm.cutmaster_set_timeline_enabled, False, timeline="B")
        assert r["verified"] and other.enabled is False
        assert call(tm.cutmaster_get_timeline_enabled, timeline="B")["enabled"] is False
        assert call(tm.cutmaster_list_timelines)["timelines"][1]["enabled"] is False
        call(tm.cutmaster_set_timeline_enabled, True, timeline="B")
        assert other.enabled is True

    def test_the_current_timeline_cannot_be_disabled(self, setup):
        tl = setup()
        with pytest.raises(InvalidAddress, match="no current timeline"):
            raw(tm.cutmaster_set_timeline_enabled)(False)
        assert tl.enabled is True

    def test_old_build(self, setup, monkeypatch):
        tl = setup()
        monkeypatch.setattr(type(tl), "SetIsEnabled", None)
        with pytest.raises(ResolveVersionTooOld, match="21.1.2"):
            raw(tm.cutmaster_set_timeline_enabled)(False)


# ------------------------------------------------------------- the two carried-over items


class TestCarriedOver:
    def test_clips_from_several_bins_are_accepted(self, setup):
        tl = setup()
        pool = tl.project.pool
        c1, c2 = PClip("1", "x.mov", "/m/x.mov"), PClip("2", "y.mov", "/m/y.mov")
        pool.root.clips.append(c1)
        from l3_fakes import Folder

        sub = Folder("Bin2", [c2])
        pool.root.subs.append(sub)
        folder, one = tm._find_folder_for(pool, [c1, c2])
        assert one is False and folder is pool.root
        folder, one = tm._find_folder_for(pool, [c1])
        assert one is True

    def test_a_clip_in_no_bin_is_the_only_refusal(self, setup):
        tl = setup()
        with pytest.raises(Exception, match="not found in any media pool bin"):
            tm._find_folder_for(tl.project.pool, [PClip("9", "z.mov", "/m/z.mov")])

    def test_floor_notes_follow_the_measured_rule(self, setup):
        c = PClip("1", "x.mov", "/m/x.mov", {"FPS": "24", "Frames": "144"})
        notes = tm._floor_notes([c], 23.976)
        assert notes[0]["placed_frames"] == 143 and notes[0]["source_frames"] == 144
        same = PClip("2", "y.mov", "/m/y.mov", {"FPS": "23.976", "Frames": "144"})
        assert tm._floor_notes([same], 23.976) == []


# ------------------------------------------------------------- markers


class TestCustomDataMarkers:
    def add(self, tl, frame, data, color="Red"):
        tl.AddMarker(frame, color, f"m{frame}", "", 1, data)

    def test_timeline_find_delete_first_only(self, setup):
        tl = setup()
        self.add(tl, 10, "d")
        self.add(tl, 50, "d")
        r = call(mk.cutmaster_get_timeline_marker_by_custom_data, "d")
        assert r["found"] and r["frame"] == 10 and r["matches"] == 2
        assert call(mk.cutmaster_get_timeline_marker_by_custom_data, "zzz") == {
            "found": False,
            "custom_data": "zzz",
        }
        r = call(mk.cutmaster_delete_timeline_marker_by_custom_data, "d")
        assert r["deleted"] and r["frame"] == 10 and r["remaining_with_same_data"] == 1
        assert list(tl.markers) == [50]

    def test_delete_no_match_is_not_an_error(self, setup):
        setup()
        r = call(mk.cutmaster_delete_timeline_marker_by_custom_data, "zzz")
        assert r["deleted"] is False

    def test_custom_data_at_frame(self, setup):
        tl = setup()
        self.add(tl, 10, "d")
        assert call(mk.cutmaster_get_timeline_marker_custom_data, 10)["custom_data"] == "d"
        assert call(mk.cutmaster_get_timeline_marker_custom_data, 11)["found"] is False

    def test_empty_data_refused(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(mk.cutmaster_get_timeline_marker_by_custom_data)("")

    def test_item_family(self, setup):
        tl = setup()
        item = tl.GetItemsByUniqueIds(["a"])[0]
        item.AddMarker(5, "Green", "im", "x", 1, "icd")
        r = call(mk.cutmaster_get_item_marker_by_custom_data, "icd", timeline_item_id="a")
        assert r["found"] and r["frame"] == 5 and "source clip" in r["frame_space"]
        assert (
            call(mk.cutmaster_get_item_marker_custom_data, 5, timeline_item_id="a")["custom_data"]
            == "icd"
        )
        r = call(mk.cutmaster_update_item_marker_custom_data, 5, "new", timeline_item_id="a")
        assert r["verified"] and item.markers[5]["customData"] == "new"
        assert (
            call(mk.cutmaster_update_item_marker_custom_data, 9, "x", timeline_item_id="a")[
                "updated"
            ]
            is False
        )
        r = call(mk.cutmaster_delete_item_marker_by_custom_data, "new", timeline_item_id="a")
        assert r["deleted"] and item.markers == {}

    def test_a_lying_update_is_caught(self, setup, monkeypatch):
        tl = setup()
        item = tl.GetItemsByUniqueIds(["a"])[0]
        item.AddMarker(5, "Green", "im", "x", 1, "icd")
        monkeypatch.setattr(item, "UpdateMarkerCustomData", lambda f, d: True)
        with pytest.raises(WriteNotApplied):
            raw(mk.cutmaster_update_item_marker_custom_data)(5, "new", timeline_item_id="a")


class TestClipMarkerFamily:
    @pytest.fixture
    def clip(self, setup):
        tl = setup()
        clip = PClip("c1", "a.mov", "/m/a.mov")
        tl.project.pool.root.clips.append(clip)
        clip.AddMarker(7, "Cyan", "cm", "", 1, "ccd")
        clip.AddMarker(9, "Red", "cm2", "", 1, "ccd2")
        clip.AddMarker(20, "Red", "cm3", "", 1, "")
        return clip

    def test_custom_data_calls(self, clip):
        r = call(mk.cutmaster_get_clip_marker_by_custom_data, "a.mov", "ccd")
        assert r["found"] and r["frame"] == 7
        assert call(mk.cutmaster_get_clip_marker_custom_data, "a.mov", 9)["custom_data"] == "ccd2"
        assert call(mk.cutmaster_update_clip_marker_custom_data, "a.mov", 7, "z")["verified"]
        assert call(mk.cutmaster_delete_clip_marker_by_custom_data, "a.mov", "z")["deleted"]
        assert 7 not in clip.markers

    def test_delete_at_frame_and_by_colour(self, clip):
        assert call(mk.cutmaster_delete_clip_marker_at_frame, "a.mov", 9)["deleted"]
        assert call(mk.cutmaster_delete_clip_marker_at_frame, "a.mov", 9)["deleted"] is False
        r = call(mk.cutmaster_delete_clip_markers_by_color, "a.mov", "Red")
        assert r["deleted"] == 1 and list(clip.markers) == [7]
        r = call(mk.cutmaster_delete_clip_markers_by_color, "a.mov")
        assert r["deleted"] == 1 and clip.markers == {}

    def test_bad_colour_and_unknown_clip(self, clip):
        with pytest.raises(InvalidAddress):
            raw(mk.cutmaster_delete_clip_markers_by_color)("a.mov", "Mauve")
        with pytest.raises(AddressNotFound):
            raw(mk.cutmaster_get_clip_marker_custom_data)("ghost.mov", 1)


class TestBatchMarkers:
    def rows(self):
        return [
            {"at_s": 1.0, "color": "Red", "name": "cut", "duration_frames": 3},
            {"frame": 100, "color": "Yellow", "custom_data": "k"},
            {"timecode": "00:00:10:00"},
        ]

    def test_writes_with_one_readback(self, setup):
        tl = setup()
        tl.GetEndFrame = lambda: 100 + 2000  # long enough for 10 s at 24 fps
        tl.GetStartTimecode = lambda: "00:00:04:04"
        r = call(mk.cutmaster_add_timeline_markers, self.rows()[:2])
        assert r["requested"] == 2 and r["added"] == 2 and r["verified"]
        assert set(tl.markers) == {24, 100}
        assert tl.markers[24]["color"] == "Red" and tl.markers[24]["duration"] == 3
        assert tl.markers[100]["customData"] == "k"

    def test_existing_frame_is_reported_not_hidden(self, setup):
        tl = setup()
        tl.AddMarker(24, "Blue", "old", "", 1, "")
        r = call(mk.cutmaster_add_timeline_markers, [{"at_s": 1.0}, {"frame": 30}])
        assert r["added"] == 1 and r["skipped_existing"] == [
            {"frame": 24, "reason": "marker exists at frame 24"}
        ]
        assert tl.markers[24]["name"] == "old"

    def test_dry_run_writes_nothing(self, setup):
        tl = setup()
        r = call(mk.cutmaster_add_timeline_markers, [{"frame": 30}], dry_run=True)
        assert r["dry_run"] and len(r["would_add"]) == 1 and tl.markers == {}

    def test_one_bad_row_refuses_the_batch(self, setup):
        tl = setup()
        for bad in (
            [{"frame": 30}, {"frame": 31, "color": "Mauve"}],
            [{"frame": 30}, {"frame": 30}],
            [{"frame": 30}, {"frame": 99999}],
            [{"frame": 30, "at_s": 1}],
            [{}],
            [{"frame": 30, "bogus": 1}],
            [{"frame": 30, "duration_frames": 0}],
            "not json",
            [],
        ):
            with pytest.raises(InvalidAddress):
                raw(mk.cutmaster_add_timeline_markers)(bad)
        assert tl.markers == {}

    def test_json_string_input(self, setup):
        tl = setup()
        call(mk.cutmaster_add_timeline_markers, '[{"frame": 40, "color": "Green"}]')
        assert tl.markers[40]["color"] == "Green"


# ------------------------------------------------------------- interchange / native AI


class TestImportIntoTimeline:
    def test_merges_and_counts(self, setup, tmp_path, monkeypatch):
        tl = setup()
        monkeypatch.setattr(ic._paths, "confine_output_path", lambda p: p)
        f = tmp_path / "x.aaf"
        f.write_text("x")
        r = call(ic.cutmaster_import_into_timeline, str(f), {"linkToSourceCameraFiles": True})
        assert r["added"] == 1 and tl.imported[0][1] == {"linkToSourceCameraFiles": True}

    def test_only_aaf_unknown_keys_and_missing_file(self, setup, tmp_path, monkeypatch):
        setup()
        monkeypatch.setattr(ic._paths, "confine_output_path", lambda p: p)
        with pytest.raises(InvalidAddress, match="AAF"):
            raw(ic.cutmaster_import_into_timeline)(str(tmp_path / "x.edl"))
        f = tmp_path / "x.aaf"
        f.write_text("x")
        with pytest.raises(InvalidAddress, match="typo"):
            raw(ic.cutmaster_import_into_timeline)(str(f), {"typo": 1})
        with pytest.raises(InvalidAddress, match="does not exist"):
            raw(ic.cutmaster_import_into_timeline)(str(tmp_path / "gone.aaf"))

    def test_false_return_is_an_error(self, setup, tmp_path, monkeypatch):
        tl = setup()
        tl.import_ok = False
        monkeypatch.setattr(ic._paths, "confine_output_path", lambda p: p)
        f = tmp_path / "x.aaf"
        f.write_text("x")
        with pytest.raises(WriteNotApplied, match="ImportIntoTimeline"):
            raw(ic.cutmaster_import_into_timeline)(str(f))


class TestJobStatus:
    def test_reads_without_starting(self, setup):
        tl = setup()
        pj = tl.project
        pj.status_script["subtitles"] = [{"JobStatus": "Analyzing", "CompletionPercentage": 40}]
        r = call(na.cutmaster_get_timeline_ai_job_status, "subtitles")
        assert r["terminal"] is False and r["status"]["CompletionPercentage"] == 40
        pj.status_script["scene_cuts"] = [{"JobStatus": "Complete", "CompletionPercentage": 100}]
        r = call(na.cutmaster_get_timeline_ai_job_status, "scene_cuts")
        assert r["terminal"] is True and r["state"] == "complete"

    def test_failed_is_terminal_with_the_error(self, setup):
        tl = setup()
        tl.project.status_script["subtitles"] = [{"JobStatus": "Failed", "Error": "no extras"}]
        r = call(na.cutmaster_get_timeline_ai_job_status, "subtitles")
        assert r["terminal"] and r["error"] == "no extras"

    def test_bad_job_name(self, setup):
        setup()
        with pytest.raises(InvalidAddress):
            raw(na.cutmaster_get_timeline_ai_job_status)("render")


class TestCaptionLanguages:
    TEN = [
        "finnish",
        "hindi",
        "indonesian",
        "malay",
        "polish",
        "romanian",
        "turkish",
        "vietnamese",
        "tamil",
        "thai",
    ]

    def test_ten_new_languages_are_in_the_map(self):
        for name in self.TEN:
            assert na._LANGUAGES[name] == f"AUTO_CAPTION_{name.upper()}"

    def test_extended_languages_are_a_second_map(self):
        assert len(na._EXTENDED_LANGUAGES) == 35
        assert na._EXTENDED_LANGUAGES["czech"] == "AUTO_CAPTION_CZECH"
        assert not set(na._LANGUAGES) & set(na._EXTENDED_LANGUAGES)

    def test_available_list_only_has_what_the_build_has(self):
        res = PRes(constants={"AUTO_CAPTION_ENGLISH": 1.0, "AUTO_CAPTION_FINNISH": 5.0})
        assert na._available_languages(res) == ["english", "finnish"]

    def test_a_language_the_build_lacks_says_needs_21_1(self, setup, monkeypatch):
        tl = setup()
        tl.put(PItem("au", "au", 100, 200, kind="audio", track=("audio", 1), media_len=200))
        res = PRes(constants={"AUTO_CAPTION_ENGLISH": 1.0})
        monkeypatch.setattr(na, "_boilerplate", lambda: (res, tl.project, tl.project.pool))
        monkeypatch.setattr(na, "_require_studio", lambda *a, **k: None)
        with pytest.raises(ResolveVersionTooOld, match="21.1"):
            raw(na.cutmaster_create_subtitles_from_audio)(language="thai")
        with pytest.raises(ValueError, match="Allowed"):
            raw(na.cutmaster_create_subtitles_from_audio)(language="klingon")


class TestCompatGetSettingFallback:
    """``useCustomSettings`` is missing from ``GetSettings()`` but readable singly (21.2.1.7)."""

    def test_missing_key_falls_back_to_the_singular_getter(self):
        from cutmaster_ai import compat

        class Tlx:
            def GetSettings(self):
                return {"a": "1"}

            def GetSetting(self, key):
                return {"useCustomSettings": "1"}.get(key, "")

        assert compat.get_setting(Tlx(), "a") == "1"
        assert compat.get_setting(Tlx(), "useCustomSettings") == "1"
        assert compat.get_setting(Tlx(), "nope") is None

    def test_no_singular_getter_is_none(self):
        from cutmaster_ai import compat

        class OnlyPlural:
            def GetSettings(self):
                return {"a": "1"}

        assert compat.get_setting(OnlyPlural(), "b") is None
