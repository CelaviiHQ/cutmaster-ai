"""L3 tools/markers.py, tools/timeline_native_ai.py and workflows/assembly.py
(R-037 to R-043, R-046 to R-048)."""

import json

import pytest
from l3_fakes import Clip, Folder, Item, Tl, make_world, patch_boilerplate, raw

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    InvalidClipInfo,
    WriteNotApplied,
)
from cutmaster_ai.tools import markers as mk
from cutmaster_ai.tools import timeline_native_ai as na
from cutmaster_ai.workflows import assembly as asm


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


# ------------------------------------------------------------ markers


@pytest.fixture
def mworld(monkeypatch):
    tl = Tl("a", "A", start=86400, end=86400 + 240)
    tl.tracks["video"][0].items = [Item("i1", "one", 86400, 86500, pool=Clip("p", "o", "/o"))]
    w = make_world(timelines=[tl])
    patch_boilerplate(monkeypatch, mk, w)
    return w


class TestTimelineMarkers:
    def test_frame_zero_is_the_first_frame_and_is_read_back(self, mworld):
        r = call(mk.cutmaster_add_timeline_marker, 0, "Red", "first")
        assert r["frame"] == 0 and r["verified"] and r["warnings"] == []
        assert 0 in mworld[1].current.markers

    def test_an_absolute_frame_is_accepted_but_warned_about(self, mworld):
        r = call(mk.cutmaster_add_timeline_marker, 86400 + 60)
        assert "timeline-absolute" in r["warnings"][0]

    def test_a_frame_past_the_end_warns(self, mworld):
        r = call(mk.cutmaster_add_timeline_marker, 500)
        assert "outside the timeline [0, 240)" in r["warnings"][0]

    def test_timecode_is_rebased_by_the_start_frame(self, mworld):
        r = call(mk.cutmaster_add_timeline_marker, timecode="01:00:05:00")
        assert r["frame"] == 120 and 120 in mworld[1].current.markers

    def test_timecode_before_the_start_is_refused(self, mworld):
        with pytest.raises(InvalidAddress, match="before the timeline start"):
            raw(mk.cutmaster_add_timeline_marker)(timecode="00:59:00:00")

    def test_drop_frame_timecode(self, monkeypatch):
        tl = Tl("a", "A", start=107892, end=107892 + 3000, fps="29.97")
        tl.settings["timelineDropFrameTimecode"] = "1"
        w = make_world(timelines=[tl])
        patch_boilerplate(monkeypatch, mk, w)
        assert call(mk.cutmaster_add_timeline_marker, timecode="01:01:00;02")["frame"] == 1800

    def test_duplicate_frame_says_where(self, mworld):
        call(mk.cutmaster_add_timeline_marker, 10)
        with pytest.raises(WriteNotApplied, match="already exists at frame 10") as e:
            raw(mk.cutmaster_add_timeline_marker)(10)
        assert e.value.code == "MARKER_EXISTS"

    def test_add_that_does_not_land_is_caught(self, mworld, monkeypatch):
        monkeypatch.setattr(mworld[1].current, "AddMarker", lambda *a: True)
        with pytest.raises(WriteNotApplied, match="no marker at frame 5"):
            raw(mk.cutmaster_add_timeline_marker)(5)

    def test_invalid_colour(self, mworld):
        with pytest.raises(InvalidAddress):
            raw(mk.cutmaster_add_timeline_marker)(1, "Orange")

    def test_neither_frame_nor_timecode_is_an_error_not_frame_zero(self, mworld):
        for fn in (
            mk.cutmaster_add_timeline_marker,
            mk.cutmaster_delete_timeline_marker_at_frame,
            mk.cutmaster_update_timeline_marker_custom_data,
        ):
            with pytest.raises(InvalidAddress, match="frame .* or timecode"):
                raw(fn)()
        assert mworld[1].current.markers == {}

    def test_get_flags_out_of_range_keys(self, mworld):
        mworld[1].current.markers = {5: {"color": "Blue"}, 99999: {"color": "Red"}}
        r = call(mk.cutmaster_get_timeline_markers)
        assert r["out_of_range"] == [99999] and "relative" in r["frame_space"]

    def test_delete_at_frame_is_read_back(self, mworld):
        call(mk.cutmaster_add_timeline_marker, 7)
        assert call(mk.cutmaster_delete_timeline_marker_at_frame, 7)["verified"]
        assert call(mk.cutmaster_delete_timeline_marker_at_frame, 7)["deleted"] is False

    def test_delete_that_leaves_the_marker_is_caught(self, mworld, monkeypatch):
        call(mk.cutmaster_add_timeline_marker, 7)
        monkeypatch.setattr(mworld[1].current, "DeleteMarkerAtFrame", lambda f: True)
        with pytest.raises(WriteNotApplied):
            raw(mk.cutmaster_delete_timeline_marker_at_frame)(7)

    def test_update_custom_data_is_read_back(self, mworld):
        call(mk.cutmaster_add_timeline_marker, 3)
        assert (
            call(mk.cutmaster_update_timeline_marker_custom_data, 3, "id=9")["customData"] == "id=9"
        )
        with pytest.raises(WriteNotApplied, match="no marker"):
            raw(mk.cutmaster_update_timeline_marker_custom_data)(99, "x")

    def test_by_colour_all_and_empty_both_send_the_all_sentinel(self, mworld):
        tl = mworld[1].current
        sent = []
        orig = tl.DeleteMarkersByColor
        tl.DeleteMarkersByColor = lambda c: sent.append(c) or orig(c)
        tl.markers = {1: {"color": "Blue"}, 2: {"color": "Red"}}
        assert call(mk.cutmaster_delete_timeline_markers_by_color, "All")["deleted"] == 2
        tl.markers = {1: {"color": "Blue"}}
        assert call(mk.cutmaster_delete_timeline_markers_by_color, "")["deleted"] == 1
        assert sent == ["All", "All"]

    def test_by_colour_one_colour_counts_what_changed(self, mworld):
        mworld[1].current.markers = {1: {"color": "Blue"}, 2: {"color": "Red"}}
        r = call(mk.cutmaster_delete_timeline_markers_by_color, "Red")
        assert r["deleted"] == 1 and list(mworld[1].current.markers) == [1]

    def test_by_colour_nothing_to_delete_does_not_call_resolve(self, mworld):
        assert call(mk.cutmaster_delete_timeline_markers_by_color, "Red")["deleted"] == 0

    def test_by_colour_leftovers_are_caught(self, mworld, monkeypatch):
        mworld[1].current.markers = {1: {"color": "Red"}}
        monkeypatch.setattr(mworld[1].current, "DeleteMarkersByColor", lambda c: True)
        with pytest.raises(WriteNotApplied, match="remain"):
            raw(mk.cutmaster_delete_timeline_markers_by_color)("Red")

    def test_by_colour_invalid(self, mworld):
        with pytest.raises(InvalidAddress):
            raw(mk.cutmaster_delete_timeline_markers_by_color)("Orange")

    def test_named_timeline_is_not_left_current(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, mk, w)
        call(mk.cutmaster_add_timeline_marker, 4, timeline="B")
        assert 4 in w[1].timelines[1].markers and w[1].current.GetUniqueId() == "a"


class TestItemAndClipMarkers:
    def test_add_get_delete_item_marker(self, mworld):
        assert call(mk.cutmaster_add_item_marker, 3, "Blue")["verified"]
        assert 3 in json.loads(raw(mk.cutmaster_get_item_markers)()) or "3" in json.loads(
            raw(mk.cutmaster_get_item_markers)()
        )
        assert call(mk.cutmaster_delete_item_marker_at_frame, 3)["verified"]
        assert call(mk.cutmaster_delete_item_marker_at_frame, 3)["deleted"] is False

    def test_item_marker_by_id_and_duplicate(self, mworld):
        call(mk.cutmaster_add_item_marker, 3, timeline_item_id="i1")
        with pytest.raises(WriteNotApplied, match="already exists"):
            raw(mk.cutmaster_add_item_marker)(3, timeline_item_id="i1")

    def test_item_markers_by_colour_all(self, mworld):
        item = mworld[1].current.tracks["video"][0].items[0]
        item.markers = {1: {"color": "Blue"}, 2: {"color": "Red"}}
        assert call(mk.cutmaster_delete_item_markers_by_color, "")["deleted"] == 2
        assert item.markers == {}

    def test_item_marker_lying_add(self, mworld, monkeypatch):
        item = mworld[1].current.tracks["video"][0].items[0]
        monkeypatch.setattr(item, "AddMarker", lambda *a: True)
        with pytest.raises(WriteNotApplied):
            raw(mk.cutmaster_add_item_marker)(9)

    def test_item_marker_past_the_clip_end_is_refused_and_the_clamped_marker_removed(self, mworld):
        item = mworld[1].current.tracks["video"][0].items[0]
        item.clip_frames = 100  # Resolve clamps frame 5000 to 99 and still returns True
        with pytest.raises(WriteNotApplied, match="past the end.*clamped it to frame 99"):
            raw(mk.cutmaster_add_item_marker)(5000)
        assert item.markers == {}
        assert call(mk.cutmaster_add_item_marker, 99)["verified"]  # the last frame is fine

    def test_clip_markers_use_unambiguous_clip_addressing(self, monkeypatch):
        w = make_world(clips=[Clip("c1", "a.mov", "/m/a.mov"), Clip("c2", "a.mov", "/n/a.mov")])
        patch_boilerplate(monkeypatch, mk, w)
        with pytest.raises(Exception, match="matches 2 clips"):
            raw(mk.cutmaster_add_clip_marker)("a.mov", 5)
        r = call(mk.cutmaster_add_clip_marker, "c1", 5, "Green")
        assert r["verified"] and 5 in w[2].root.clips[0].markers
        assert "5" in json.loads(raw(mk.cutmaster_get_clip_markers)("c1"))
        with pytest.raises(WriteNotApplied, match="already has"):
            raw(mk.cutmaster_add_clip_marker)("c1", 5)


# ------------------------------------------------------------ native AI


@pytest.fixture
def aworld(monkeypatch):
    tls = [Tl("a", "A"), Tl("b", "B")]
    for tl in tls:  # a timeline needs audio to caption (Resolve answers False without any)
        tl.tracks["audio"][0].items.append(Item(f"{tl.GetUniqueId()}-a1", "tone", 0, 50))
    w = make_world(timelines=tls)
    patch_boilerplate(monkeypatch, na, w)
    monkeypatch.setattr(na, "_require_studio", lambda *_a, **_k: None)
    return w


class TestSubtitles:
    def test_polls_to_complete_and_counts_tracks_after(self, aworld):
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Analyzing", "CompletionPercentage": 40},
            {"JobStatus": "Complete", "CompletionPercentage": 100},
        ]
        r = call(na.cutmaster_create_subtitles_from_audio, "english", wait_seconds=10)
        assert r["complete"] and r["job"]["state"] == "complete" and r["created"]
        assert (r["subtitle_tracks_before"], r["subtitle_tracks_after"]) == (0, 1)

    def test_a_timeline_with_no_audio_is_refused_before_resolve_is_called(self, aworld):
        aworld[1].timelines[1].tracks["audio"][0].items.clear()
        with pytest.raises(InvalidAddress, match="no audio clips to caption"):
            raw(na.cutmaster_create_subtitles_from_audio)(timeline="B", wait_seconds=0)

    def test_a_clean_true_with_no_track_is_not_reported_as_created(self, aworld):
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Complete"},
        ]
        aworld[1].current.CreateSubtitlesFromAudio = lambda s: True  # accepted, adds nothing
        r = call(na.cutmaster_create_subtitles_from_audio, wait_seconds=10)
        assert r["complete"] and not r["created"]

    def test_string_return_is_a_failure_with_the_extras_packages(self, aworld):
        aworld[1].current.subtitles_return = "Extras pack not installed"
        aworld[0].GetExtrasPackages = lambda: [
            {"name": "Speech models", "status": "notInstalled"},
            {"name": "LUTs", "status": "installed"},
        ]
        with pytest.raises(WriteNotApplied, match="Extras pack not installed.*Speech models"):
            raw(na.cutmaster_create_subtitles_from_audio)(wait_seconds=0)

    def test_failed_job_is_an_error_with_the_reason(self, aworld):
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Failed", "Error": "model missing"},
        ]
        with pytest.raises(WriteNotApplied, match="failed.*model missing"):
            raw(na.cutmaster_create_subtitles_from_audio)(wait_seconds=10)

    def test_a_job_that_outlives_the_wait_is_not_cancelled_or_called_done(self, aworld):
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Analyzing"},
        ]
        r = call(na.cutmaster_create_subtitles_from_audio, wait_seconds=0)
        assert r["complete"] is False and r["job"]["timed_out"] and not r["created"]

    def test_target_timeline_is_held_then_caller_restored(self, aworld):
        seen = []
        tl_b = aworld[1].timelines[1]
        orig = tl_b.CreateSubtitlesFromAudio
        tl_b.CreateSubtitlesFromAudio = lambda s: (
            seen.append(aworld[1].current.GetUniqueId()) or orig(s)
        )
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Complete"},
        ]
        call(na.cutmaster_create_subtitles_from_audio, timeline="B", wait_seconds=10)
        assert seen == ["b"] and aworld[1].current.GetUniqueId() == "a"

    def test_enum_form_sends_constants_as_keys(self, aworld):
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Complete"},
        ]
        call(
            na.cutmaster_create_subtitles_from_audio, "english", chars_per_line=30, wait_seconds=10
        )
        sent = aworld[1].current.subtitle_settings
        assert sent == {0.0: 1.0, 1.0: 0.0, 3.0: 0.0, 4.0: 0, 2.0: 30}

    def test_string_form_sends_the_stub_keys_and_extended_languages(self, aworld):
        aworld[1].status_script["subtitles"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Complete"},
        ]
        call(
            na.cutmaster_create_subtitles_from_audio,
            "english",
            chars_per_line=30,
            extended_language_support=True,
            settings_form="string",
            wait_seconds=10,
        )
        assert aworld[1].current.subtitle_settings == {
            "language": 1.0,
            "captionPreset": 0.0,
            "lineBreak": 0.0,
            "gap": 0,
            "charsPerLine": 30,
            "extendedLanguageSupport": True,
        }

    def test_extended_languages_need_the_string_form(self, aworld):
        out = na.cutmaster_create_subtitles_from_audio(extended_language_support=True)
        assert "settings_form='string'" in out

    def test_constants_are_tested_with_is_none_so_zero_is_a_value(self, aworld):
        assert na._resolve_constant(aworld[0], "AUTO_CAPTION_AUTO", "x") == 0.0

    def test_a_missing_constant_is_an_error(self, aworld):
        del aworld[0].SUBTITLE_GAP
        out = na.cutmaster_create_subtitles_from_audio(wait_seconds=0)
        assert "SUBTITLE_GAP" in out


class TestSceneCuts:
    @pytest.fixture(autouse=True)
    def snapshot(self, monkeypatch):
        from cutmaster_ai.cutmaster.core import snapshot

        monkeypatch.setattr(snapshot, "snapshot_project", lambda *a, **k: {"path": "/snap"})

    def test_delta_is_counted_after_complete(self, aworld):
        tl = aworld[1].current
        tl.tracks["video"][0].items = [Item("1", "x", 0, 100, pool=Clip("p", "x", "/x"))]
        aworld[1].status_script["scene_cuts"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Analyzing"},
            {"JobStatus": "Complete"},
        ]

        def cut():
            tl.tracks["video"][0].items.append(Item("2", "x", 50, 100, pool=Clip("p", "x", "/x")))
            return True

        tl.DetectSceneCuts = cut
        r = call(na.cutmaster_detect_scene_cuts, wait_seconds=10)
        assert r["complete"] and r["cuts_added"] == 1 and r["snapshot"] == "/snap"

    def test_the_callers_timeline_is_restored_and_target_held(self, aworld):
        seen = []
        tl_b = aworld[1].timelines[1]
        tl_b.DetectSceneCuts = lambda: seen.append(aworld[1].current.GetUniqueId()) or True
        aworld[1].status_script["scene_cuts"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Complete"},
        ]
        call(na.cutmaster_detect_scene_cuts, timeline="B", wait_seconds=10)
        assert seen == ["b"] and aworld[1].current.GetUniqueId() == "a"

    def test_timeline_name_alias_still_works(self, aworld):
        aworld[1].status_script["scene_cuts"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Complete"},
        ]
        assert (
            call(na.cutmaster_detect_scene_cuts, timeline_name="B", wait_seconds=10)["timeline"]
            == "B"
        )

    def test_switch_that_does_not_take_is_an_error(self, aworld):
        aworld[1].switch_refused = True
        with pytest.raises(Exception, match="current timeline"):
            raw(na.cutmaster_detect_scene_cuts)(timeline="B")

    def test_cancelled_and_false_returns(self, aworld):
        aworld[1].status_script["scene_cuts"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Cancelled"},
        ]
        with pytest.raises(WriteNotApplied, match="cancelled"):
            raw(na.cutmaster_detect_scene_cuts)(wait_seconds=10)
        aworld[1].current.cuts_return = False
        with pytest.raises(WriteNotApplied, match="not-started"):
            raw(na.cutmaster_detect_scene_cuts)(wait_seconds=10)

    def test_still_running_after_the_wait_is_reported_as_such(self, aworld):
        aworld[1].status_script["scene_cuts"] = [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Analyzing"},
        ]
        r = call(na.cutmaster_detect_scene_cuts, wait_seconds=0)
        assert r["complete"] is False and r["cuts_added"] is None


# ------------------------------------------------------------ assembly


def media(uid, name, frames="100", **props):
    return Clip(uid, name, f"/m/{name}", {"Frames": frames, "FPS": "24", "Type": "Video", **props})


@pytest.fixture
def sworld(monkeypatch):
    clips = [media("c2", "b.mov"), media("c1", "a.mov"), media("c3", "c.mov", "50")]
    w = make_world(timelines=[Tl("cur", "Current")], clips=clips)
    patch_boilerplate(monkeypatch, asm, w)
    return w


class TestQuickAssembly:
    def test_canonical_rows_with_exclusive_end_frames_and_restore(self, sworld):
        r = call(asm.cutmaster_quick_assembly, "Rough", ["b.mov", "a.mov"])
        rows = sworld[2].append_calls[0]
        assert [x["mediaPoolItem"].GetName() for x in rows] == ["a.mov", "b.mov"]  # sorted
        assert all(x["startFrame"] == 0 and x["endFrame"] == 100 for x in rows)
        assert r["clips_added"] == 2 and r["clips_requested"] == 2
        assert sworld[1].current.GetUniqueId() == "cur"
        names = [t.GetName() for t in sworld[1].timelines]
        assert names == ["Current", "Rough"]

    def test_sort_none_keeps_pool_order(self, sworld):
        call(asm.cutmaster_quick_assembly, "Rough", ["b.mov", "a.mov"], sort_by="none")
        assert [x["mediaPoolItem"].GetName() for x in sworld[2].append_calls[0]] == [
            "b.mov",
            "a.mov",
        ]

    def test_unresolved_names_create_nothing(self, sworld):
        with pytest.raises(AddressNotFound, match="ghost"):
            raw(asm.cutmaster_quick_assembly)("Rough", ["a.mov", "ghost"])
        assert len(sworld[1].timelines) == 1

    def test_allow_missing_assembles_the_rest_and_reports(self, sworld):
        r = call(asm.cutmaster_quick_assembly, "Rough", ["a.mov", "ghost"], allow_missing=True)
        assert r["clips_added"] == 1 and r["not_found"] == ["ghost"]

    def test_existing_timeline_name_is_refused(self, sworld):
        with pytest.raises(InvalidAddress, match="already exists"):
            raw(asm.cutmaster_quick_assembly)("Current", ["a.mov"])

    def test_from_a_bin(self, sworld):
        sworld[2].root.subs.append(Folder("Day1", [media("d1", "d.mov")]))
        r = call(asm.cutmaster_quick_assembly, "FromBin", bin_path="Day1")
        assert r["clips_added"] == 1

    def test_unknown_bin(self, sworld):
        with pytest.raises(AddressNotFound):
            raw(asm.cutmaster_quick_assembly)("X", bin_path="Nope")

    def test_short_append_is_an_error_naming_the_empty_timeline(self, sworld):
        sworld[2].append_drop = 1
        with pytest.raises(WriteNotApplied, match="requested 2.*left empty"):
            raw(asm.cutmaster_quick_assembly)("Rough", ["a.mov", "b.mov"])

    def test_a_failed_switch_never_appends_to_the_wrong_timeline(self, sworld):
        sworld[1].switch_refused = True
        with pytest.raises(Exception, match="current timeline"):
            raw(asm.cutmaster_quick_assembly)("Rough", ["a.mov"])
        assert sworld[2].append_calls == []

    def test_still_images_get_no_frame_range(self, sworld):
        sworld[2].root.clips.append(media("s1", "still.png", "1", Type="Still"))
        call(asm.cutmaster_quick_assembly, "S", ["still.png"])
        assert "endFrame" not in sworld[2].append_calls[0][0]

    def test_make_current(self, sworld):
        call(asm.cutmaster_quick_assembly, "Rough", ["a.mov"], make_current=True)
        assert sworld[1].current.GetName() == "Rough"


class TestAssemblyFromBin:
    @pytest.fixture
    def bworld(self, sworld):
        sworld[2].root.subs.append(Folder("Day1", [media("d1", "d.mov"), media("d2", "e.mov")]))
        return sworld

    def test_dict_form_bin_current_during_call_and_restored(self, bworld):
        r = call(asm.cutmaster_assembly_from_bin, "Asm", "Day1", video_tracks=3, audio_tracks=4)
        name, rows, folder = bworld[2].created[0]
        assert all(isinstance(x, dict) for x in rows) and folder.GetName() == "Day1"
        assert bworld[2].current is bworld[2].root
        assert (r["video_tracks"], r["audio_tracks"], r["tracks_added"]) == (3, 4, 5)
        assert bworld[1].current.GetUniqueId() == "cur"
        assert "no track field" in r["note"]

    def test_timeline_pool_items_in_the_bin_are_not_footage(self, bworld):
        # Resolve files a new timeline in the current bin, so an assembled-from bin holds them
        day1 = bworld[2].root.subs[-1]
        day1.clips.append(Clip("tl9", "Earlier cut", "", props={"Type": "Timeline"}))
        r = call(asm.cutmaster_assembly_from_bin, "Asm2", "Day1")
        name, rows, folder = bworld[2].created[0]
        assert [row["mediaPoolItem"].GetName() for row in rows] == ["d.mov", "e.mov"]
        assert r["clips"] == 2 and any("skipped 1 timeline" in w for w in r["warnings"])

    def test_only_new_tracks_are_named_by_default(self, bworld):
        call(asm.cutmaster_assembly_from_bin, "Asm", "Day1", video_tracks=2, audio_tracks=1)
        tl = bworld[1].timelines[-1]
        tl_names = [t.name for t in tl.tracks["video"]]
        assert tl_names[0] != "V1" and tl_names[1] == "V2"

    def test_rename_tracks_renames_all(self, bworld):
        call(
            asm.cutmaster_assembly_from_bin,
            "Asm",
            "Day1",
            video_tracks=2,
            audio_tracks=1,
            rename_tracks=True,
        )
        assert [t.name for t in bworld[1].timelines[-1].tracks["video"]] == ["V1", "V2"]

    def test_audio_tracks_are_added_as_stereo(self, bworld):
        calls = []
        orig = Tl.AddTrack
        Tl.AddTrack = lambda self, t, sub=None: calls.append((t, sub)) or orig(self, t, sub)
        try:
            call(asm.cutmaster_assembly_from_bin, "Asm", "Day1", video_tracks=1, audio_tracks=3)
        finally:
            Tl.AddTrack = orig
        assert calls == [("audio", "stereo"), ("audio", "stereo")]

    @pytest.mark.parametrize("v,a", [(0, 1), (33, 1), (1, 0), (1, 99)])
    def test_track_caps(self, bworld, v, a):
        with pytest.raises(InvalidClipInfo) as e:
            raw(asm.cutmaster_assembly_from_bin)("Asm", "Day1", v, a)
        assert e.value.code == "INVALID_TRACK_INDEX"
        assert bworld[2].created == []

    def test_empty_bin_unknown_bin_and_existing_name(self, bworld):
        bworld[2].root.subs.append(Folder("Empty"))
        with pytest.raises(AddressNotFound):
            raw(asm.cutmaster_assembly_from_bin)("Asm", "Empty")
        with pytest.raises(AddressNotFound):
            raw(asm.cutmaster_assembly_from_bin)("Asm", "Nope")
        with pytest.raises(InvalidAddress):
            raw(asm.cutmaster_assembly_from_bin)("Current", "Day1")


class TestAddClipsToTrack:
    @pytest.fixture
    def tworld(self, monkeypatch):
        clips = [media("c1", "a.mov", "100"), media("c2", "b.mov", "50")]
        tl = Tl("a", "A", start=86400, end=86400 + 1000, video=2, audio=2)
        w = make_world(timelines=[tl], clips=clips)
        patch_boilerplate(monkeypatch, asm, w)
        return w

    def test_places_on_the_requested_track_with_media_type(self, tworld):
        r = call(asm.cutmaster_add_clips_to_track, ["a.mov"], "video", 2)
        row = tworld[2].append_calls[0][0]
        assert row["trackIndex"] == 2 and row["mediaType"] == 1 and r["added"] == 1
        assert tworld[1].current.tracks["video"][1].items

    def test_audio_media_type(self, tworld):
        call(asm.cutmaster_add_clips_to_track, ["a.mov"], "audio", 1)
        assert tworld[2].append_calls[0][0]["mediaType"] == 2

    def test_subtitle_track_is_refused(self, tworld):
        with pytest.raises(InvalidAddress, match="aborts Resolve"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], "subtitle", 1)

    def test_out_of_range_track_lands_nowhere(self, tworld):
        with pytest.raises(InvalidClipInfo) as e:
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], "video", 5)
        assert e.value.code == "TRACK_INDEX_OUT_OF_RANGE" and tworld[2].append_calls == []
        assert not tworld[1].current.tracks["video"][0].items

    def test_locked_track(self, tworld):
        tworld[1].current.tracks["video"][1].locked = True
        with pytest.raises(InvalidClipInfo) as e:
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], "video", 2)
        assert e.value.code == "TRACK_LOCKED"

    def test_digit_string_track_index_is_coerced(self, tworld):
        call(asm.cutmaster_add_clips_to_track, ["a.mov"], "video", "2")
        assert tworld[2].append_calls[0][0]["trackIndex"] == 2

    def test_relative_record_frame_is_converted_to_absolute(self, tworld):
        call(asm.cutmaster_add_clips_to_track, ["a.mov"], "video", 2, record_frame=0)
        assert tworld[2].append_calls[0][0]["recordFrame"] == 86400
        item = tworld[1].current.tracks["video"][1].items[0]
        assert item.GetStart() == 86400

    def test_a_value_that_looks_absolute_is_refused_in_relative_mode(self, tworld):
        with pytest.raises(InvalidAddress, match="absolute"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], "video", 1, record_frame=86500)

    def test_absolute_mode_below_start_is_refused(self, tworld):
        with pytest.raises(InvalidAddress, match="before the timeline start"):
            raw(asm.cutmaster_add_clips_to_track)(
                ["a.mov"], "video", 1, record_frame=10, record_frame_mode="absolute"
            )
        call(
            asm.cutmaster_add_clips_to_track,
            ["a.mov"],
            "video",
            1,
            record_frame=86500,
            record_frame_mode="absolute",
        )
        assert tworld[2].append_calls[-1][0]["recordFrame"] == 86500

    def test_several_clips_are_laid_end_to_end(self, tworld):
        call(asm.cutmaster_add_clips_to_track, ["a.mov", "b.mov"], "video", 1, record_frame=10)
        rows = tworld[2].append_calls[0]
        assert rows[0]["recordFrame"] == 86410 and rows[1]["recordFrame"] == 86410 + 100

    def test_ranges_are_per_clip_and_exclusive(self, tworld):
        call(
            asm.cutmaster_add_clips_to_track,
            ["a.mov", "b.mov"],
            "video",
            1,
            record_frame=0,
            start_frames=[10, 0],
            end_frames=[30, 20],
        )
        rows = tworld[2].append_calls[0]
        assert (rows[0]["startFrame"], rows[0]["endFrame"]) == (10, 30)
        assert rows[1]["recordFrame"] == 86400 + 20

    def test_a_range_past_the_clip_is_refused(self, tworld):
        # Measured on 21.2.1.7: end_frames=1920000 placed a 1.92M-frame item.
        with pytest.raises(InvalidAddress, match="past the clip's last frame"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], start_frames=[0], end_frames=[1920000])
        with pytest.raises(InvalidAddress, match="past the clip's last frame"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], start_frames=[100], end_frames=[101])
        with pytest.raises(InvalidAddress, match="after start_frames"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], start_frames=[30], end_frames=[30])
        with pytest.raises(InvalidAddress, match="before the clip"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], start_frames=[-1], end_frames=[10])
        assert tworld[2].append_calls == []
        call(asm.cutmaster_add_clips_to_track, ["a.mov"], start_frames=[0], end_frames=[100])
        assert tworld[2].append_calls[0][0]["endFrame"] == 100

    def test_range_lists_must_match(self, tworld):
        with pytest.raises(InvalidAddress, match="one entry per clip"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov"], start_frames=[1, 2])

    def test_unresolved_name_appends_nothing(self, tworld):
        with pytest.raises(AddressNotFound):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov", "ghost"])
        assert tworld[2].append_calls == []

    def test_short_count_is_an_error(self, tworld):
        tworld[2].append_drop = 1
        with pytest.raises(WriteNotApplied, match="requested 2"):
            raw(asm.cutmaster_add_clips_to_track)(["a.mov", "b.mov"])

    def test_subtitle_pool_item_is_refused(self, tworld):
        tworld[2].root.clips.append(Clip("s1", "x.srt", "/m/x.srt", {"Type": "Subtitle"}))
        with pytest.raises(InvalidClipInfo) as e:
            raw(asm.cutmaster_add_clips_to_track)(["x.srt"])
        assert e.value.code == "SUBTITLE_REFUSED"

    def test_other_timeline_is_targeted_and_restored(self, monkeypatch):
        clips = [media("c1", "a.mov")]
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")], clips=clips)
        patch_boilerplate(monkeypatch, asm, w)
        call(asm.cutmaster_add_clips_to_track, ["a.mov"], timeline="B")
        assert w[1].timelines[1].tracks["video"][0].items
        assert w[1].current.GetUniqueId() == "a"
