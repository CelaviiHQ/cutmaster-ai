"""L3 tools/timeline_mgmt.py (R-001 to R-011, R-056): timeline CRUD, tracks, export, append."""

import json

import pytest
from l3_fakes import (
    Clip,
    Folder,
    Item,
    Res,
    Tl,
    make_world,
    patch_boilerplate,
    raw,
)

from cutmaster_ai.errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    InvalidClipInfo,
    ResolveVersionTooOld,
    TimelineSwitchFailed,
    WriteNotApplied,
)
from cutmaster_ai.tools import timeline_mgmt as tm


@pytest.fixture
def world(monkeypatch):
    w = make_world(
        clips=[Clip("c1", "a.mov", "/m/a.mov"), Clip("c2", "b.mov", "/m/b.mov")],
        video=2,
        audio=2,
    )
    patch_boilerplate(monkeypatch, tm, w)
    monkeypatch.setattr(tm, "resolve_safe_dir_ex", lambda p: (p, None))
    return w


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


# ---------------------------------------------------------------- R-001 export


class TestExportSpec:
    def test_constants_are_read_at_call_time_and_aaf_zero_is_kept(self):
        res = Res()
        spec = tm._export_spec(res, Tl(), "AAF")
        assert spec["type"] == 0.0 and spec["subtype"] == 0.0  # EXPORT_AAF, EXPORT_AAF_NEW

    def test_missing_constant_is_an_error_not_a_silent_zero(self):
        res = Res(constants={})
        with pytest.raises(ResolveVersionTooOld, match="EXPORT_AAF"):
            tm._export_spec(res, Tl(), "AAF")

    @pytest.mark.parametrize(
        "kind,sub,type_,subtype",
        [
            ("EDL", "", 2.0, -1.0),
            ("EDL", "cdl", 2.0, 2.0),
            ("EDL", "missing_clips", 2.0, 4.0),
            ("AAF", "existing", 0.0, 1.0),
            ("FCPXML", "", 6.0, -1.0),
            ("FCPXML", "1.8", 4.0, -1.0),
            ("FCPXML", "1.9", 5.0, -1.0),
            ("OTIO", "", 15.0, -1.0),
            ("CSV", "", 10.0, -1.0),
            ("TAB", "", 11.0, -1.0),
            ("DRT", "", 1.0, -1.0),
            ("FCP7XML", "", 3.0, -1.0),
            ("ALE", "", 16.0, -1.0),
            ("ALE_CDL", "", 17.0, -1.0),
            ("HDR10", "B", 9.0, -1.0),
            ("DOLBY_VISION_2_9", "", 12.0, -1.0),
            ("dolby vision 5.1", "", 14.0, -1.0),
        ],
    )
    def test_type_and_subtype_selection(self, kind, sub, type_, subtype):
        spec = tm._export_spec(Res(), Tl(), kind, sub)
        assert (spec["type"], spec["subtype"]) == (type_, subtype)

    def test_otio_is_not_the_hdr10_value_and_csv_is_not_fcpxml(self):
        res, tl = Res(), Tl()
        assert tm._export_spec(res, tl, "OTIO")["type"] != tm._export_spec(res, tl, "HDR10")["type"]
        assert tm._export_spec(res, tl, "CSV")["type"] != tm._export_spec(res, tl, "FCPXML")["type"]

    @pytest.mark.parametrize(
        "kind,sub", [("nope", ""), ("FCPXML", "1.11"), ("AAF", "x"), ("EDL", "x")]
    )
    def test_bad_kind_or_subtype(self, kind, sub):
        with pytest.raises(InvalidAddress):
            tm._export_spec(Res(), Tl(), kind, sub)

    def test_format_warnings(self):
        res, tl = Res(), Tl()
        otio = tm._export_spec(res, tl, "OTIO")["warnings"]
        assert not any(
            "drops" in w for w in otio
        )  # measured: OTIO carries timeline and item markers
        assert any("item markers" in w for w in tm._export_spec(res, tl, "DRT")["warnings"])
        assert any("video-only" in w for w in tm._export_spec(res, tl, "EDL")["warnings"])


class TestExportTool:
    def test_exports_all_three_arguments_saves_first_and_verifies_the_file(self, world, tmp_path):
        out = tmp_path / "t.edl"
        r = call(tm.cutmaster_export_timeline, str(out), "EDL", "cdl")
        tl = world[1].current
        assert tl.export_calls == [(str(out), 2.0, 2.0)]
        assert world[0].pm.saves == 1
        assert r["bytes"] == 12 and r["type"] == "EDL" and r["subtype"] == "CDL"
        assert any("video-only" in w for w in r["warnings"])

    def test_fcpxml_bundle_is_verified_through_info_file(self, world, tmp_path):
        out = tmp_path / "t.fcpxml"
        r = call(tm.cutmaster_export_timeline, str(out), "FCPXML")
        assert r["path"].endswith(".fcpxmld") and r["bytes"] > 0

    def test_export_returning_false_is_an_error(self, world, tmp_path):
        world[1].current.export_ok = False
        with pytest.raises(WriteNotApplied):
            raw(tm.cutmaster_export_timeline)(str(tmp_path / "x.otio"), "OTIO")

    def test_true_without_a_file_is_an_error(self, world, tmp_path):
        world[1].current.export_writes = False
        with pytest.raises(WriteNotApplied, match="no non-empty file"):
            raw(tm.cutmaster_export_timeline)(str(tmp_path / "x.otio"), "OTIO")

    def test_missing_clips_edl_with_nothing_offline_writes_no_file_and_is_not_an_error(
        self, world, tmp_path
    ):
        world[1].current.export_writes = False  # Resolve: True, no file (measured on 21.2.1.7)
        r = call(tm.cutmaster_export_timeline, str(tmp_path / "m.edl"), "EDL", "missing_clips")
        assert r["bytes"] == 0 and any("no missing" in w for w in r["warnings"])

    def test_redirected_temp_path_is_reported(self, world, tmp_path, monkeypatch):
        safe = tmp_path / "safe"
        monkeypatch.setattr(tm, "resolve_safe_dir_ex", lambda p: (str(safe), "redirected"))
        r = call(tm.cutmaster_export_timeline, "/tmp/x/y.otio", "OTIO")
        assert r["path"] == str(safe / "y.otio") and "redirected" in r["warnings"]

    def test_policy_enforce_refuses_outside_roots(self, world, monkeypatch):
        from cutmaster_ai.utils import paths

        monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
        monkeypatch.setattr(paths, "default_output_roots", lambda: ["/nonexistent-root"])
        from cutmaster_ai.errors import OutputPathRefused

        with pytest.raises(OutputPathRefused):
            raw(tm.cutmaster_export_timeline)("/etc/evil.otio", "OTIO")


# ------------------------------------------------------------ R-002 switching


class TestSetCurrentTimeline:
    def test_switch_is_proved(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_set_current_timeline, "B")
        assert r["verified"] and w[1].current.GetUniqueId() == "b"

    def test_by_unique_id(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, tm, w)
        assert call(tm.cutmaster_set_current_timeline, "b")["actual"] == "b"

    def test_true_without_switching_is_an_error(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        w[1].switch_refused = True
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(TimelineSwitchFailed):
            raw(tm.cutmaster_set_current_timeline)("B")

    def test_two_timelines_with_one_name_list_their_ids(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "Same"), Tl("b", "Same")])
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(AmbiguousAddress) as e:
            raw(tm.cutmaster_set_current_timeline)("Same")
        assert set(e.value.candidates) == {"a", "b"}

    def test_unknown_timeline(self, world):
        with pytest.raises(AddressNotFound):
            raw(tm.cutmaster_set_current_timeline)("ghost")


# ------------------------------------------------------------ R-003 duplicate


class TestDuplicate:
    def test_restores_current_and_reports_copy(self, world):
        r = call(tm.cutmaster_duplicate_timeline, "Copy")
        assert world[1].current.GetUniqueId() == "tl1"
        assert r["name"] == "Copy" and r["unique_id"] == "tl1-dup"
        assert not r["is_current"] and "warnings" not in r

    def test_make_current_keeps_the_copy(self, world):
        call(tm.cutmaster_duplicate_timeline, "Copy", make_current=True)
        assert world[1].current.GetUniqueId() == "tl1-dup"

    def test_restores_the_media_pool_bin(self, world):
        other = Folder("Archive")
        world[2].current = other

        orig = Tl.DuplicateTimeline

        def dup(self, name):
            self.project.pool.current = self.project.pool.root  # Resolve moves it
            return orig(self, name)

        Tl.DuplicateTimeline = dup
        try:
            call(tm.cutmaster_duplicate_timeline, "Copy")
        finally:
            Tl.DuplicateTimeline = orig
        assert world[2].current is other

    def test_existing_name_is_refused_before_the_call(self, world):
        with pytest.raises(InvalidAddress, match="already exists"):
            raw(tm.cutmaster_duplicate_timeline)("T1")
        assert len(world[1].timelines) == 1

    def test_auto_name(self, world):
        assert call(tm.cutmaster_duplicate_timeline)["name"] == "T1 copy"

    def test_duplicates_the_named_timeline_not_the_current(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_duplicate_timeline, "B2", timeline="B")
        assert r["unique_id"] == "b-dup"
        assert w[1].current.GetUniqueId() == "a"


# --------------------------------------------------------------- R-004 rename


class TestRename:
    def test_rename_and_readback(self, world):
        r = call(tm.cutmaster_set_timeline_name, "New")
        assert r["name"] == "New" and r["verified"]

    def test_existing_name_refused(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_set_timeline_name)("B")

    def test_active_timeline_refusal_falls_back_to_switching(self, monkeypatch):
        a, b = Tl("a", "A"), Tl("b", "B")
        a.rename_active_refused = True
        w = make_world(timelines=[a, b])
        patch_boilerplate(monkeypatch, tm, w)
        assert call(tm.cutmaster_set_timeline_name, "A2")["name"] == "A2"
        assert w[1].current is a  # switched away and back

    def test_refusal_with_no_other_timeline(self, world):
        world[1].current.rename_active_refused = True
        with pytest.raises(WriteNotApplied):
            raw(tm.cutmaster_set_timeline_name)("X")


# ---------------------------------------------------------------- R-005 create


class TestCreate:
    def test_create_restores_current(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A")])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_create_timeline, "New")
        assert r["created"] and w[1].current.GetUniqueId() == "a"

    def test_start_timecode_is_passed(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A")])
        patch_boilerplate(monkeypatch, tm, w)
        call(tm.cutmaster_create_timeline, "New", start_timecode="01:00:00:00")
        assert w[1].timelines[-1]._start == 86400

    def test_fail_policy_refuses_existing(self, world):
        with pytest.raises(InvalidAddress, match="if_exists"):
            raw(tm.cutmaster_create_timeline)("T1")

    def test_version_policy_goes_past_existing_versions(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "T"), Tl("b", "T_v01"), Tl("c", "T_v03")])
        patch_boilerplate(monkeypatch, tm, w)
        assert call(tm.cutmaster_create_timeline, "T", if_exists="version")["name"] == "T_v04"

    def test_reuse_returns_the_existing_id(self, world):
        r = call(tm.cutmaster_create_timeline, "T1", if_exists="reuse")
        assert r["unique_id"] == "tl1" and r["reused"] and not r["created"]

    def test_none_return_names_the_causes(self, world, monkeypatch):
        monkeypatch.setattr(world[2], "CreateEmptyTimeline", lambda *a: None)
        with pytest.raises(WriteNotApplied, match="empty name"):
            raw(tm.cutmaster_create_timeline)("X")

    def test_bad_policy(self, world):
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_create_timeline)("X", if_exists="bogus")


class TestCreateFromClips:
    @pytest.fixture
    def pool_world(self, monkeypatch):
        c1, c2 = Clip("c1", "a.mov", "/m/a.mov"), Clip("c2", "b.mov", "/m/b.mov")
        w = make_world(timelines=[Tl("a", "A")], clips=[c1, c2])
        sub = Folder("Day1", [Clip("c3", "c.mov", "/m/c.mov")])
        w[2].root.subs.append(sub)
        patch_boilerplate(monkeypatch, tm, w)
        return w

    def test_creates_in_canonical_dict_form_and_restores(self, pool_world):
        w = pool_world
        r = call(tm.cutmaster_create_timeline_from_clips, "New", ["a.mov", "b.mov"])
        name, rows, _ = w[2].created[0]
        assert all(isinstance(x, dict) and set(x) == {"mediaPoolItem"} for x in rows)
        assert r["items"] == 2 and r["warnings"] == []
        assert w[1].current.GetUniqueId() == "a"
        assert w[2].current is w[2].root  # bin restored

    def test_sets_the_clips_bin_for_the_call(self, pool_world):
        w = pool_world
        call(tm.cutmaster_create_timeline_from_clips, "New", ["c.mov"])
        assert w[2].created[0][2].GetName() == "Day1"
        assert w[2].current is w[2].root

    def test_unresolved_name_means_nothing_reaches_resolve(self, pool_world):
        with pytest.raises(AddressNotFound, match="ghost"):
            raw(tm.cutmaster_create_timeline_from_clips)("New", ["a.mov", "ghost.mov"])
        assert pool_world[2].created == []

    def test_clips_from_two_bins_are_accepted_with_a_warning(self, pool_world):
        # Measured on 21.2.1.7 (F-049): Resolve builds the timeline from clips in several bins.
        r = call(tm.cutmaster_create_timeline_from_clips, "New", ["a.mov", "c.mov"])
        assert r["items"] == 2
        assert any("different bins" in w for w in r["warnings"])
        assert pool_world[2].created[0][2].GetName() == "Master"  # the first clip's bin

    def test_a_clip_given_twice_is_counted_from_the_video_track(self, pool_world, monkeypatch):
        """Measured on 21.2.1.7: Resolve places a clip id given twice once; the video + audio
        item count hid it (one video and one audio item read as 2)."""
        mp = pool_world[2]
        original = mp.CreateTimelineFromClips

        def dedupe(name, rows):
            seen, kept = set(), []
            for r in rows:
                uid = r["mediaPoolItem"].GetUniqueId()
                if uid not in seen:
                    seen.add(uid)
                    kept.append(r)
            tl = original(name, kept)
            tl.tracks["audio"][0].items.extend(list(tl.tracks["video"][0].items))  # linked audio
            return tl

        monkeypatch.setattr(mp, "CreateTimelineFromClips", dedupe)
        r = call(tm.cutmaster_create_timeline_from_clips, "New", ["a.mov", "a.mov"])
        assert r["clips_requested"] == 2 and r["items"] == 2 and r["video_items"] == 1
        assert any("placed" in w and "once" in w for w in r["warnings"])

    def test_an_audio_only_clip_does_not_trigger_the_duplicate_warning(self, pool_world):
        w = pool_world
        w[2].root.clips.append(Clip("c4", "music.wav", "/m/music.wav", {"Type": "Audio"}))
        original = w[2].CreateTimelineFromClips

        def audio_lands_on_a1(name, rows):
            video = [r for r in rows if r["mediaPoolItem"].GetClipProperty("Type") != "Audio"]
            tl = original(name, video)
            tl.tracks["audio"][0].items.extend(list(tl.tracks["video"][0].items))
            tl.tracks["audio"][0].items.extend(
                Item("a9", r["mediaPoolItem"].GetName(), 0, 24, r["mediaPoolItem"])
                for r in rows
                if r not in video
            )
            return tl

        w[2].CreateTimelineFromClips = audio_lands_on_a1
        r = call(tm.cutmaster_create_timeline_from_clips, "New", ["a.mov", "music.wav"])
        assert r["video_items"] == 1 and not any("placed" in x for x in r["warnings"])

    def test_make_current(self, pool_world):
        call(tm.cutmaster_create_timeline_from_clips, "New", ["a.mov"], make_current=True)
        assert pool_world[1].current.GetName() == "New"

    def test_existing_name_refused(self, pool_world):
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_create_timeline_from_clips)("A", ["a.mov"])

    def test_subtitle_pool_item_is_refused(self, monkeypatch):
        srt = Clip("s1", "x.srt", "/m/x.srt", {"Type": "Subtitle"})
        w = make_world(timelines=[Tl("a", "A")], clips=[srt])
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(InvalidClipInfo) as e:
            raw(tm.cutmaster_create_timeline_from_clips)("New", ["x.srt"])
        assert e.value.code == "SUBTITLE_REFUSED"


# ---------------------------------------------------------------- R-006 delete


class TestDelete:
    def test_delete_by_id_one_of_two_same_named(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "Same"), Tl("b", "Same"), Tl("c", "C")])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_delete_timelines, ["b"])
        assert r["deleted"] == 1 and [t.GetUniqueId() for t in w[1].timelines] == ["a", "c"]
        assert r["current_restored"]

    def test_ambiguous_name_refuses_everything(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "Same"), Tl("b", "Same"), Tl("c", "C")])
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(AddressNotFound):
            raw(tm.cutmaster_delete_timelines)(["C", "Same"])
        assert len(w[1].timelines) == 3

    def test_unresolved_refuses_everything(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("c", "C")])
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(AddressNotFound, match="ghost"):
            raw(tm.cutmaster_delete_timelines)(["A", "ghost"])
        assert len(w[1].timelines) == 2

    def test_deleting_the_current_timeline_reports_the_fallback(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("c", "C")])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_delete_timelines, ["A"])
        assert r["current_deleted"] and r["fell_back_to"]["unique_id"] == "c"

    def test_count_must_drop_by_exactly_the_request(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("c", "C")])
        patch_boilerplate(monkeypatch, tm, w)
        monkeypatch.setattr(w[2], "DeleteTimelines", lambda tls: True)  # lies
        with pytest.raises(WriteNotApplied):
            raw(tm.cutmaster_delete_timelines)(["C"])

    def test_empty_list(self, world):
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_delete_timelines)([])


# ------------------------------------------------------------ R-007 list / get


class TestListAndGet:
    def test_list_has_ids_and_current_flag(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, tm, w)
        rows = call(tm.cutmaster_list_timelines)["timelines"]
        assert rows == [
            {"index": 1, "name": "A", "unique_id": "a", "is_current": True},
            {"index": 2, "name": "B", "unique_id": "b", "is_current": False},
        ]

    def test_get_current_has_exclusive_end_and_duration(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A", start=86400, end=86400 + 240)])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_get_current_timeline)
        assert r["duration_frames"] == 240 and r["end_frame"] - r["start_frame"] == 240
        assert r["frame_rate"] == 24.0 and "exclusive" in r["note"]

    def test_get_named_timeline_without_switching(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B", end=100)])
        patch_boilerplate(monkeypatch, tm, w)
        r = call(tm.cutmaster_get_current_timeline, timeline="B")
        assert r["unique_id"] == "b" and w[1].current.GetUniqueId() == "a"


# -------------------------------------------------------------- R-008/R-009 tracks


class TestTracks:
    def test_add_track_reads_back(self, world):
        r = call(tm.cutmaster_add_track, "video")
        assert r["tracks_before"] == 2 and r["tracks_after"] == 3

    def test_audio_subtype_validation(self, world):
        assert call(tm.cutmaster_add_track, "audio", "5.1")["tracks_after"] == 3
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_add_track)("audio", "quad")
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_add_track)("video", "mono")

    def test_cap_at_32(self, monkeypatch):
        w = make_world(video=32)
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(InvalidAddress, match="limit 32"):
            raw(tm.cutmaster_add_track)("video")

    def test_index_unsupported_is_an_error_not_a_silent_append(self, world):
        world[1].current.tracks["audio"][0].items.append(Item("a1"))
        with pytest.raises(WriteNotApplied, match="not at index 1"):
            raw(tm.cutmaster_add_track)("audio", "stereo", index=1)

    def test_index_on_empty_neighbours_cannot_be_proved_and_says_so(self, world):
        r = call(tm.cutmaster_add_track, "audio", "stereo", index=1)
        assert r["placement_checked"] is None and "could not prove" in r["warnings"][0]

    def test_index_supported_lands_and_is_checked(self, world):
        world[1].current.add_track_dict_supported = True
        world[1].current.tracks["audio"][0].items.append(Item("a1"))
        r = call(tm.cutmaster_add_track, "audio", index=1)
        assert r["index"] == 1 and r["placement_checked"] is True
        assert world[1].current.tracks["audio"][0].name == "audio new"

    def test_index_out_of_range(self, world):
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_add_track)("audio", index=9)

    @pytest.mark.parametrize("index", [0, 5, -1])
    def test_index_range_is_checked_on_every_track_tool(self, world, index):
        for fn, args in (
            (tm.cutmaster_get_track_name, ("video", index)),
            (tm.cutmaster_set_track_name, ("video", index, "x")),
            (tm.cutmaster_set_track_enabled, ("video", index, False)),
            (tm.cutmaster_set_track_lock, ("video", index, True)),
            (tm.cutmaster_delete_track, ("video", index)),
        ):
            with pytest.raises(AddressNotFound):
                raw(fn)(*args)

    def test_bad_track_type(self, world):
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_get_track_name)("bogus", 1)
        with pytest.raises(InvalidAddress):
            raw(tm.cutmaster_get_track_count)("bogus")

    def test_round_trip_with_readback(self, world):
        tl = world[1].current
        assert call(tm.cutmaster_set_track_name, "video", 2, "FX")["verified"]
        assert tl.tracks["video"][1].name == "FX"
        assert call(tm.cutmaster_set_track_enabled, "audio", 1, False)["enabled"] is False
        assert tl.tracks["audio"][0].enabled is False
        assert call(tm.cutmaster_set_track_lock, "video", 1, True)["locked"] is True

    def test_lying_write_is_caught(self, world, monkeypatch):
        monkeypatch.setattr(world[1].current, "SetTrackLock", lambda *a: True)
        with pytest.raises(WriteNotApplied):
            raw(tm.cutmaster_set_track_lock)("video", 1, True)

    def test_delete_track_refuses_a_track_with_items_unless_forced(self, world):
        tl = world[1].current
        tl.tracks["video"][1].items.append(Item("i1"))
        with pytest.raises(InvalidAddress, match="force"):
            raw(tm.cutmaster_delete_track)("video", 2)
        r = call(tm.cutmaster_delete_track, "video", 2, force=True)
        assert r["items_deleted"] == 1 and tl.GetTrackCount("video") == 1

    def test_delete_empty_track(self, world):
        assert call(tm.cutmaster_delete_track, "audio", 2)["tracks_after"] == 1

    def test_timeline_argument_addresses_another_timeline(self, monkeypatch):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B", video=3)])
        patch_boilerplate(monkeypatch, tm, w)
        assert "3 video" in raw(tm.cutmaster_get_track_count)("video", timeline="B")
        assert w[1].current.GetUniqueId() == "a"
        call(tm.cutmaster_set_track_name, "video", 3, "x", timeline="B")
        assert w[1].timelines[1].tracks["video"][2].name == "x"
        assert w[1].current.GetUniqueId() == "a"  # restored


# ------------------------------------------------------------ R-010 append


class TestAppend:
    def test_append_counts_from_the_tracks(self, world):
        r = call(tm.cutmaster_append_clips_to_timeline, ["a.mov", "b.mov"])
        assert r["requested"] == 2 and r["items_after"] - r["items_before"] == 2
        rows = world[2].append_calls[0]
        assert all(isinstance(x, dict) for x in rows)  # canonical form, no bare items
        assert world[0].pm.saves == 1

    def test_no_current_timeline(self, world):
        world[1].current = None
        with pytest.raises(Exception, match="No current timeline"):
            raw(tm.cutmaster_append_clips_to_timeline)(["a.mov"])

    def test_unresolved_name_appends_nothing(self, world):
        with pytest.raises(AddressNotFound, match="ghost"):
            raw(tm.cutmaster_append_clips_to_timeline)(["a.mov", "ghost"])
        assert world[2].append_calls == []

    def test_subtitle_item_is_refused_before_resolve_is_called(self, monkeypatch):
        srt = Clip("s1", "x.srt", "/m/x.srt", {"Type": "Subtitle"})
        w = make_world(clips=[srt])
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(InvalidClipInfo) as e:
            raw(tm.cutmaster_append_clips_to_timeline)(["x.srt"])
        assert e.value.code == "SUBTITLE_REFUSED" and w[2].append_calls == []

    @pytest.mark.parametrize("ret", [None, False, []])
    def test_falsy_returns_are_errors(self, world, ret):
        world[2].append_returns = ret
        with pytest.raises(WriteNotApplied):
            raw(tm.cutmaster_append_clips_to_timeline)(["a.mov"])

    def test_short_return_reports_requested_and_placed(self, world):
        world[2].append_drop = 1
        with pytest.raises(WriteNotApplied, match="requested 2.*returned 1"):
            raw(tm.cutmaster_append_clips_to_timeline)(["a.mov", "b.mov"])

    def test_truthy_return_that_placed_nothing_is_caught(self, world):
        world[2].append_returns = [Item("ghost")]
        with pytest.raises(WriteNotApplied, match="did not stick"):
            raw(tm.cutmaster_append_clips_to_timeline)(["a.mov"])

    def test_appends_to_the_requested_timeline_and_restores(self, monkeypatch):
        w = make_world(
            timelines=[Tl("a", "A"), Tl("b", "B")],
            clips=[Clip("c1", "a.mov", "/m/a.mov")],
        )
        patch_boilerplate(monkeypatch, tm, w)
        call(tm.cutmaster_append_clips_to_timeline, ["a.mov"], timeline="B")
        assert w[1].timelines[1].tracks["video"][0].items
        assert not w[1].timelines[0].tracks["video"][0].items
        assert w[1].current.GetUniqueId() == "a"

    def test_a_switch_that_does_not_take_aborts_before_the_append(self, monkeypatch):
        w = make_world(
            timelines=[Tl("a", "A"), Tl("b", "B")], clips=[Clip("c1", "a.mov", "/m/a.mov")]
        )
        w[1].switch_refused = True
        patch_boilerplate(monkeypatch, tm, w)
        with pytest.raises(TimelineSwitchFailed):
            raw(tm.cutmaster_append_clips_to_timeline)(["a.mov"], timeline="B")
        assert w[2].append_calls == []


# ------------------------------------------------------------ R-011 import


class TestImportTimelineTool:
    def test_delegates_to_the_shared_helper(self, world, tmp_path, monkeypatch):
        f = tmp_path / "x.drt"
        f.write_text("x")
        r = call(tm.cutmaster_import_timeline, str(f))
        assert r["timeline"] == "Imported" and world[1].current.GetUniqueId() == "tl1"
        assert world[2].import_calls[0][1] == {"setProjectSettings": False}
