"""L3 tools/interchange.py and workflows/conform.py (R-014 to R-016, R-051 to R-053)."""

import json

import pytest
from l3_fakes import Clip, Folder, Item, Tl, make_world, patch_boilerplate, raw

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
)
from cutmaster_ai.tools import interchange as ic
from cutmaster_ai.tools import timeline_mgmt as tm
from cutmaster_ai.workflows import conform as cf


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


@pytest.fixture
def world(monkeypatch):
    w = make_world(
        timelines=[Tl("a", "A")],
        clips=[Clip("c1", "a.mov", "/m/a.mov")],
    )
    for mod in (ic, tm, cf):
        patch_boilerplate(monkeypatch, mod, w)
    monkeypatch.setattr(tm, "resolve_safe_dir_ex", lambda p: (p, None))
    return w


@pytest.fixture
def xml(tmp_path):
    f = tmp_path / "seq.xml"
    f.write_text("<xmeml/>")
    return f


# ------------------------------------------------------------ R-014 import helper


class TestImportHelper:
    def test_a_single_timeline_return_is_handled(self, world, xml):
        r = ic._import_timeline(*world, str(xml))
        assert r["timeline"] == "Imported" and r["item_count"] == 1
        assert r["unique_id"].startswith("imp-")

    def test_caller_timeline_is_restored(self, world, xml):
        ic._import_timeline(*world, str(xml))
        assert world[1].current.GetUniqueId() == "a"

    def test_make_current_keeps_the_import(self, world, xml):
        ic._import_timeline(*world, str(xml), make_current=True)
        assert world[1].current.GetName() == "Imported"

    def test_a_drt_import_drops_the_options_it_ignores_and_says_so(self, world, tmp_path):
        drt = tmp_path / "seq.drt"
        drt.write_text("x")
        seen = {}
        orig = world[2].ImportTimelineFromFile

        def spy(path, opts=None):
            seen["opts"] = dict(opts or {})
            return orig(path, opts) if opts else orig(path)

        world[2].ImportTimelineFromFile = spy
        r = ic._import_timeline(
            *world, str(drt), {"timelineName": "A", "importSourceClips": False}
        )  # "A" exists, but a DRT never uses the name
        assert "timelineName" not in seen["opts"] and "importSourceClips" not in seen["opts"]
        assert any("ignores" in w and "timelineName" in w for w in r["warnings"])

    def test_none_return_names_the_causes(self, world, xml):
        world[2].import_return = None
        with pytest.raises(WriteNotApplied, match="import_source_clips=False"):
            ic._import_timeline(*world, str(xml))

    def test_a_list_return_is_tolerated_with_a_warning(self, world, xml):
        tl = Tl("n1", "N1")
        tl.project = world[1]
        world[2].import_return = [tl]
        r = ic._import_timeline(*world, str(xml))
        assert r["unique_id"] == "n1" and "returned a list" in r["warnings"][0]

    def test_unknown_option_key_lists_the_valid_ones(self, world, xml):
        with pytest.raises(InvalidAddress, match="timelineNam.*sourceClipsPath"):
            ic._import_timeline(*world, str(xml), {"timelineNam": "x"})

    def test_untitled_project_is_refused(self, world, xml):
        world[1].name = "Untitled Project"
        with pytest.raises(ResolveError) as e:
            ic._import_timeline(*world, str(xml))
        assert e.value.code == "UNTITLED_PROJECT" and world[2].import_calls == []

    def test_existing_timeline_name_is_refused(self, world, xml):
        with pytest.raises(InvalidAddress, match="already exists"):
            ic._import_timeline(*world, str(xml), {"timelineName": "A"})

    def test_missing_file(self, world, tmp_path):
        with pytest.raises(InvalidAddress, match="does not exist"):
            ic._import_timeline(*world, str(tmp_path / "nope.xml"))

    def test_the_returned_timeline_already_existing_is_an_error(self, world, xml):
        world[2].import_return = world[1].timelines[0]  # FCP7 sequence name collided
        with pytest.raises(WriteNotApplied, match="existing timeline"):
            ic._import_timeline(*world, str(xml))

    def test_set_project_settings_false_is_sent_only_on_21_2_1(self, world, xml):
        ic._import_timeline(*world, str(xml))
        assert world[2].import_calls[-1][1] == {"setProjectSettings": False}
        world[0].version = "21.1.0.14"
        world[2].import_return = "unset"
        ic._import_timeline(*world, str(xml))
        assert world[2].import_calls[-1][1] is None  # no key at all on an older build

    def test_set_project_settings_true_returns_a_diff(self, world, xml):
        orig = world[2].ImportTimelineFromFile

        def changing(path, opts=None):
            tl = orig(path, opts)
            world[1].settings["timelineFrameRate"] = "30"
            return tl

        world[2].ImportTimelineFromFile = changing
        r = ic._import_timeline(*world, str(xml), set_project_settings=True)
        assert world[2].import_calls[-1][1] == {"setProjectSettings": True}
        assert r["project_settings_diff"] == {"timelineFrameRate": {"before": "24", "after": "30"}}

    def test_no_diff_when_settings_are_left_alone(self, world, xml):
        assert "project_settings_diff" not in ic._import_timeline(*world, str(xml))


class TestImportFileTool:
    def test_options_are_built_and_bins_resolved(self, world, xml):
        folder = Folder("Media", [Clip("c9", "z.mov", "/m/z.mov")])
        world[2].root.subs.append(folder)
        call(
            ic.cutmaster_import_timeline_file,
            str(xml),
            source_clips_path="/m",
            import_source_clips=False,
            source_clips_folders=["Media"],
            timeline_name="Conformed",
            interlace_processing=True,
        )
        opts = world[2].import_calls[0][1]
        assert opts["importSourceClips"] is False
        assert opts["sourceClipsFolders"] == [folder]
        assert opts["sourceClipsPath"] == "/m" and opts["timelineName"] == "Conformed"
        assert opts["interlaceProcessing"] is True and opts["setProjectSettings"] is False

    def test_unknown_bin(self, world, xml):
        with pytest.raises(AddressNotFound):
            raw(ic.cutmaster_import_timeline_file)(
                str(xml), import_source_clips=False, source_clips_folders=["Nope"]
            )


# ------------------------------------------------------------ R-016 export wrappers


class TestExportWrappers:
    @pytest.mark.parametrize(
        "tool,args,expected",
        [
            (ic.cutmaster_export_edl, {}, (2.0, -1.0)),
            (ic.cutmaster_export_edl, {"edl_mode": "sdl"}, (2.0, 3.0)),
            (ic.cutmaster_export_aaf, {}, (0.0, 0.0)),
            (ic.cutmaster_export_aaf, {"aaf_mode": "existing"}, (0.0, 1.0)),
            (ic.cutmaster_export_fcpxml, {}, (6.0, -1.0)),
            (ic.cutmaster_export_fcpxml, {"version": "1.9"}, (5.0, -1.0)),
            (ic.cutmaster_export_otio, {}, (15.0, -1.0)),
            (ic.cutmaster_export_csv, {}, (10.0, -1.0)),
        ],
    )
    def test_constant_selection(self, world, tmp_path, tool, args, expected):
        r = call(tool, str(tmp_path / "o.out"), **args)
        assert world[1].current.export_calls[-1][1:] == expected
        assert r["bytes"] > 0

    def test_otio_keeps_markers_and_says_source_frames_are_timecode_absolute(self, world, tmp_path):
        r = call(ic.cutmaster_export_otio, str(tmp_path / "o.otio"))
        assert not any("drops" in w for w in r["warnings"])
        assert any("timecode-absolute" in w for w in r["warnings"])

    def test_exports_the_named_timeline_and_restores(self, monkeypatch, tmp_path):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        for mod in (ic, tm):
            patch_boilerplate(monkeypatch, mod, w)
        monkeypatch.setattr(tm, "resolve_safe_dir_ex", lambda p: (p, None))
        call(ic.cutmaster_export_otio, str(tmp_path / "b.otio"), timeline="B")
        assert w[1].timelines[1].export_calls and not w[1].timelines[0].export_calls
        assert w[1].current.GetUniqueId() == "a"

    def test_bad_modes(self, world, tmp_path):
        with pytest.raises(InvalidAddress):
            raw(ic.cutmaster_export_edl)(str(tmp_path / "x"), edl_mode="bogus")
        with pytest.raises(InvalidAddress):
            raw(ic.cutmaster_export_fcpxml)(str(tmp_path / "x"), version="1.11")


# ------------------------------------------------------------ R-053 media state


class TestPathState:
    def test_online_missing(self, tmp_path):
        f = tmp_path / "a.mov"
        f.write_text("x")
        assert cf._path_state(str(f)) == "online"
        assert cf._path_state(str(tmp_path / "b.mov")) == "missing"
        assert cf._path_state("") == "missing"

    @pytest.mark.parametrize("path", ["E:\\DCIM\\x.MOV", "\\\\nas\\share\\x.mov", "C:/x/y.mov"])
    def test_foreign_os_paths_are_not_missing_volumes(self, path):
        assert cf._path_state(path) == "foreign_os_path"

    def test_image_sequence_range_first_or_last_frame(self, tmp_path):
        (tmp_path / "shot.0000.jpeg").write_text("x")
        assert cf._path_state(str(tmp_path / "shot.[0000-8999].jpeg")) == "online"
        (tmp_path / "other.8999.jpeg").write_text("x")
        assert cf._path_state(str(tmp_path / "other.[0000-8999].jpeg")) == "online"
        assert cf._path_state(str(tmp_path / "none.[0000-0010].jpeg")) == "missing"

    def test_printf_and_hash_patterns(self, tmp_path):
        (tmp_path / "s.0007.dpx").write_text("x")
        assert cf._path_state(str(tmp_path / "s.%04d.dpx")) == "online"
        assert cf._path_state(str(tmp_path / "s.####.dpx")) == "online"
        assert cf._path_state(str(tmp_path / "t.%04d.dpx")) == "missing"


class TestVerifyTimelineMedia:
    def test_buckets_ids_and_one_based_index(self, world, tmp_path):
        ok = tmp_path / "ok.mov"
        ok.write_text("x")
        tl = world[1].current
        tl.tracks["video"][0].items = [
            Item("i1", "ok", pool=Clip("p1", "ok.mov", str(ok))),
            Item("i2", "gone", pool=Clip("p2", "gone.mov", str(tmp_path / "gone.mov"))),
            Item("i3", "conform clip", pool=None),
            Item("i4", "win", pool=Clip("p4", "w.mov", "E:\\DCIM\\w.MOV")),
            Item("i5", "empty", pool=Clip("p5", "e.mov", "")),
        ]
        r = call(cf.cutmaster_verify_timeline_media)
        assert r["counts"] == {
            "online": 1,
            "missing": 2,
            "unlinked": 1,
            "foreign_os_path": 1,
            "unreadable": 0,
        }
        by_id = {d["unique_id"]: d for d in r["details"]}
        assert by_id["i3"]["issue"] == "unlinked" and by_id["i3"]["index"] == 3
        assert by_id["i4"]["issue"] == "foreign_os_path"
        assert not r["all_online"] and r["issues"] == 4

    def test_generators_titles_and_transitions_are_not_unlinked(self, world, tmp_path):
        # Measured 21.2.1.7: GetMediaPoolItem() is None for Solid Color, Text and Cross Dissolve,
        # and an offline clip (GetType 'video', no pool item) is still unlinked.
        ok = tmp_path / "ok.mov"
        ok.write_text("x")

        class Typed(Item):
            def __init__(self, uid, name, kind, pool=None):
                super().__init__(uid, name, pool=pool)
                self._kind = kind

            def GetType(self):
                return self._kind

        world[1].current.tracks["video"][0].items = [
            Typed("g", "Solid Color", "generator"),
            Typed("t", "Text+", "title"),
            Typed("x", "Cross Dissolve", "transition"),
            Typed("c", "ok", "video", pool=Clip("p1", "ok.mov", str(ok))),
            Typed("u", "offline", "video"),
        ]
        r = call(cf.cutmaster_verify_timeline_media)
        assert r["not_media"] == 3 and r["total_clips"] == 2
        assert r["counts"]["online"] == 1 and r["counts"]["unlinked"] == 1
        assert [d["unique_id"] for d in r["details"]] == ["u"]

    def test_all_online(self, world, tmp_path):
        ok = tmp_path / "ok.mov"
        ok.write_text("x")
        world[1].current.tracks["video"][0].items = [
            Item("i1", "ok", pool=Clip("p1", "ok.mov", str(ok)))
        ]
        r = call(cf.cutmaster_verify_timeline_media)
        assert r["all_online"] and r["details"] == "All clips online"

    def test_named_timeline_without_switching(self, monkeypatch, tmp_path):
        w = make_world(timelines=[Tl("a", "A"), Tl("b", "B")])
        patch_boilerplate(monkeypatch, cf, w)
        w[1].timelines[1].tracks["video"][0].items = [Item("x", "x", pool=None)]
        r = call(cf.cutmaster_verify_timeline_media, timeline="B")
        assert r["timeline"] == "B" and r["counts"]["unlinked"] == 1
        assert w[1].current.GetUniqueId() == "a"


# ------------------------------------------------------------ R-051 conform


class TestConform:
    def test_import_buckets_and_restore(self, world, xml, tmp_path):
        ok = tmp_path / "ok.mov"
        ok.write_text("x")
        tl = Tl("imp", "Conformed")
        tl.tracks["video"][0].items = [
            Item("1", "ok.mov", pool=Clip("p1", "ok.mov", str(ok))),
            Item("2", "gone.mov", pool=Clip("p2", "gone.mov", str(tmp_path / "gone.mov"))),
            Item("3", "x", pool=None),
        ]
        world[2].import_return = tl
        r = call(cf.cutmaster_conform_timeline, str(xml), media_path=str(tmp_path))
        assert (r["total_clips"], r["online"], r["missing"], r["unlinked"]) == (3, 1, 1, 1)
        assert r["offline"] == 2
        assert world[1].current.GetUniqueId() == "a"
        opts = world[2].import_calls[0][1]
        assert opts["sourceClipsPath"] == str(tmp_path) and opts["setProjectSettings"] is False

    def test_identity_suspects_flag_a_merged_pool_item(self, world, xml, tmp_path):
        tl = Tl("imp", "Conformed")
        tl.tracks["video"][0].items = [
            Item("1", "shot_02", pool=Clip("p1", "shot_01.mov", "/nope/shot_01.mov")),
        ]
        world[2].import_return = tl
        r = call(cf.cutmaster_conform_timeline, str(xml))
        assert r["identity_suspects"][0]["item"] == "shot_02"

    def test_passes_import_options_through(self, world, xml):
        folder = Folder("Media")
        world[2].root.subs.append(folder)
        call(
            cf.cutmaster_conform_timeline,
            str(xml),
            import_source_clips=False,
            source_clips_folders=["Media"],
            set_project_settings=True,
        )
        opts = world[2].import_calls[0][1]
        assert opts["importSourceClips"] is False and opts["sourceClipsFolders"] == [folder]
        assert opts["setProjectSettings"] is True

    def test_make_current_keeps_it(self, world, xml):
        call(cf.cutmaster_conform_timeline, str(xml), make_current=True)
        assert world[1].current.GetName() == "Imported"

    def test_missing_file(self, world, tmp_path):
        with pytest.raises(InvalidAddress):
            raw(cf.cutmaster_conform_timeline)(str(tmp_path / "nope.xml"))


# ------------------------------------------------------------ R-052 relink


class TestRelink:
    @pytest.fixture
    def offline_world(self, world, tmp_path):
        media = tmp_path / "media"
        media.mkdir()
        (media / "x.mov").write_text("x")
        gen = Clip("g1", "Fusion Title", "")  # no path: skipped
        noext = Clip("p3", "reel7", "/old/reel7")  # extension-less media is not skipped
        mac = Clip("p1", "x.mov", "/old/x.mov")
        win = Clip("p2", "y.mov", "E:\\DCIM\\y.mov")
        world[2].root.clips = [mac, win, noext, gen]
        return world, media, mac, win, noext

    def test_dry_run_is_the_default_and_changes_nothing(self, offline_world):
        world, media, *_ = offline_world
        r = call(cf.cutmaster_relink_offline_clips, str(media))
        assert r["dry_run"] and r["offline"] == 3 and world[2].relink_calls == []
        rows = {c["name"]: c for c in r["clips"]}
        assert rows["x.mov"]["would_relink_to"] == str(media / "x.mov")
        assert rows["y.mov"]["state"] == "foreign_os_path"
        assert rows["y.mov"]["would_relink_to"] is None
        assert "reel7" in rows  # extension-less names are no longer skipped
        assert "Fusion Title" not in rows

    def test_relink_reports_before_after_and_recount(self, offline_world):
        world, media, mac, *_ = offline_world

        def fix(clips, folder):
            mac.props["File Path"] = str(media / "x.mov")

        world[2].relink_fn = fix
        r = call(cf.cutmaster_relink_offline_clips, str(media), dry_run=False)
        assert r["attempted"] == 3 and r["relinked"] == 1 and r["still_offline"] == 2
        row = next(c for c in r["clips"] if c["name"] == "x.mov")
        assert row["before"] == "/old/x.mov" and row["after"] == str(media / "x.mov")
        assert not row["still_offline"]

    def test_all_online(self, world, tmp_path):
        world[2].root.clips = []
        r = call(cf.cutmaster_relink_offline_clips, str(tmp_path))
        assert r["offline"] == 0

    def test_media_path_must_be_a_directory(self, world, tmp_path):
        with pytest.raises(InvalidAddress):
            raw(cf.cutmaster_relink_offline_clips)(str(tmp_path / "nope"))

    def test_unknown_bin(self, world, tmp_path):
        with pytest.raises(AddressNotFound):
            raw(cf.cutmaster_relink_offline_clips)(str(tmp_path), bin_path="Nope")
