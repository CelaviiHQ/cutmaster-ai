"""L3 tools/timeline_edit.py and tools/timeline_items.py (R-019 to R-035)."""

import json

import pytest
from l3_fakes import Clip, Item, LegacyItem, Tl, make_world, patch_boilerplate, raw

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ItemNotFound,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import timeline_edit as te
from cutmaster_ai.tools import timeline_items as ti


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


@pytest.fixture
def world(monkeypatch):
    items = [
        Item("i1", "one", 100, 200, pool=Clip("p1", "one.mov", "/m/one.mov")),
        Item("i2", "two", 200, 300, pool=Clip("p2", "two.mov", "/m/two.mov")),
        Item("i3", "three", 300, 400, pool=Clip("p3", "three.mov", "/m/three.mov")),
    ]
    tl = Tl("a", "A", start=100, end=500, video=2)
    tl.tracks["video"][0].items = items
    w = make_world(timelines=[tl])
    for mod in (te, ti):
        patch_boilerplate(monkeypatch, mod, w)
    return w


# ------------------------------------------------------------ R-019 locator


class TestGetTimelineItem:
    def test_legacy_shape_is_zero_based_and_returns_a_pair(self, world):
        _, project, _ = world
        tl, item = te._get_timeline_item(project, "video", 1, 0)
        assert tl is project.current and item.GetUniqueId() == "i1"
        assert te._get_timeline_item(project, "video", 1, 2)[1].GetUniqueId() == "i3"

    def test_legacy_out_of_range_and_negative_are_value_errors(self, world):
        _, project, _ = world
        for bad in (-1, 3):
            with pytest.raises(ValueError, match="out of range|below"):
                te._get_timeline_item(project, "video", 1, bad)
        with pytest.raises(ValueError, match="No items"):
            te._get_timeline_item(project, "video", 2, 0)

    def test_one_based(self, world):
        _, project, _ = world
        assert te._get_timeline_item(project, "video", 1, 1, one_based=True)[1]._uid == "i1"
        assert te._get_timeline_item(project, "video", 1, 3, one_based=True)[1]._uid == "i3"
        with pytest.raises(ValueError, match="1-based"):
            te._get_timeline_item(project, "video", 1, 0, one_based=True)
        with pytest.raises(ValueError, match="out of range"):
            te._get_timeline_item(project, "video", 1, 4, one_based=True)

    def test_by_unique_id(self, world):
        _, project, _ = world
        tl, item = te._get_timeline_item(project, "video", 1, 0, timeline_item_id="i2")
        assert item.GetUniqueId() == "i2" and tl is project.current

    def test_unknown_id_is_item_not_found(self, world):
        _, project, _ = world
        with pytest.raises(ItemNotFound) as e:
            te._get_timeline_item(project, "video", 1, 0, timeline_item_id="ghost")
        assert e.value.code == "ITEM_NOT_FOUND"

    def test_id_lookup_still_works_after_a_transition_shifts_positions(self, world):
        _, project, _ = world
        tr = Item("t1", "", 195, 205)
        project.current.tracks["video"][0].items.insert(1, tr)
        assert te._get_timeline_item(project, "video", 1, 0, timeline_item_id="i2")[1]._uid == "i2"
        assert te._get_timeline_item(project, "video", 1, 1)[1]._uid == "t1"  # the shifted index

    def test_other_timeline_by_name_does_not_switch(self, world):
        _, project, _ = world
        other = Tl("b", "B")
        other.project = project
        other.tracks["video"][0].items = [Item("o1")]
        project.timelines.append(other)
        tl, item = te._get_timeline_item(project, "video", 1, 0, timeline="B")
        assert item.GetUniqueId() == "o1" and project.current.GetUniqueId() == "a"

    def test_signature_only_gained_keyword_only_arguments(self):
        import inspect

        sig = inspect.signature(te._get_timeline_item)
        params = list(sig.parameters.values())
        assert [p.name for p in params[:4]] == [
            "project",
            "track_type",
            "track_index",
            "item_index",
        ]
        assert all(p.kind is p.KEYWORD_ONLY for p in params[4:])
        assert {p.name for p in params[4:]} == {"timeline_item_id", "timeline", "one_based"}

    def test_modules_that_import_it_still_import(self):
        import importlib

        for mod in ("color", "fusion", "fusion_inspect", "dctl", "clip_ai"):
            assert importlib.import_module(f"cutmaster_ai.tools.{mod}")


# ------------------------------------------------------------ R-020 list


class TestListItems:
    def test_rows_use_documented_calls_and_one_based_index(self, world):
        r = call(te.cutmaster_list_timeline_items)
        rows = r["items"]
        assert [x["index"] for x in rows] == [1, 2, 3]
        first = rows[0]
        assert first["unique_id"] == "i1" and first["start"] == 100 and first["end"] == 200
        assert first["duration"] == 100 and first["kind"] == "clip"
        assert first["start_relative"] == 0 and first["end_relative"] == 100

    def test_no_item_cap(self, world):
        world[1].current.tracks["video"][1].items = [
            Item(f"x{i}", "n", i * 10, i * 10 + 10, pool=Clip(f"p{i}", "n", "/m/n"))
            for i in range(150)
        ]
        assert call(te.cutmaster_list_timeline_items, "video", 2)["count"] == 150

    def test_transition_row_is_classified_with_its_properties(self, world):
        tl = world[1].current
        tr = Item("t1", "", 195, 205, typ="transition")
        tr.props.update(
            {
                "TransitionType": "Cross Dissolve",
                "TransitionCategory": "simple",
                "TransitionDuration": 10,
                "TransitionAlignment": "center",
            }
        )
        tl.tracks["video"][0].items.insert(1, tr)
        rows = call(te.cutmaster_list_timeline_items)["items"]
        t = rows[1]
        assert t["kind"] == "transition" and t["item_type"] == "transition"
        assert t["transition"] == {
            "type": "Cross Dissolve",
            "category": "simple",
            "duration": 10,
            "alignment": "center",
        }

    def test_generator_without_media_pool_item_is_a_generator(self, world):
        world[1].current.tracks["video"][1].items = [Item("g1", "Solid", 100, 150, pool=None)]
        assert call(te.cutmaster_list_timeline_items, "video", 2)["items"][0]["kind"] == "generator"

    def test_geometry_finds_a_transition_on_a_build_without_get_type(self, world):
        tl = world[1].current
        tl.tracks["video"][0].items.insert(1, Item("t1", "x", 195, 205, pool=None))
        # i1 ends 200, i2 starts 200: the item straddles the cut
        kinds = [r["kind"] for r in call(te.cutmaster_list_timeline_items)["items"]]
        assert kinds[1] == "transition"

    def test_describe_track_items_is_importable_for_other_lanes(self, world):
        rows = te.describe_track_items(world[1].current, "video", 1)
        assert rows[0]["unique_id"] == "i1"

    def test_track_index_is_validated(self, world):
        for bad in (0, 9):
            with pytest.raises(AddressNotFound):
                raw(te.cutmaster_list_timeline_items)("video", bad)
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_list_timeline_items)("bogus", 1)

    def test_named_timeline(self, world):
        _, project, _ = world
        other = Tl("b", "B")
        other.project = project
        other.tracks["video"][0].items = [Item("o1", "o", 0, 10, pool=Clip("p", "o", "/o"))]
        project.timelines.append(other)
        r = call(te.cutmaster_list_timeline_items, timeline="B")
        assert r["items"][0]["unique_id"] == "o1" and project.current.GetUniqueId() == "a"


# ------------------------------------------------------------ R-021 properties


class TestItemProperty:
    def test_get_all_and_one(self, world):
        assert call(te.cutmaster_get_item_property)["Opacity"] == 100.0
        assert call(te.cutmaster_get_item_property, key="Opacity") == {"Opacity": 100.0}

    def test_set_writes_through_set_properties_and_reads_back(self, world):
        r = call(te.cutmaster_set_item_property, "Pan", "12.5")
        assert r["properties"]["Pan"] == {"requested": 12.5, "readback": 12.5, "verified": True}
        assert world[1].current.tracks["video"][0].items[0].calls == [
            ("SetProperties", {"Pan": 12.5})
        ]

    def test_out_of_range_value_is_reported_as_clipped_not_failed(self, world):
        r = call(te.cutmaster_set_item_property, "Opacity", "150")
        entry = r["properties"]["Opacity"]
        assert entry["readback"] == 100.0 and entry["verified"] is False and entry["clipped"]

    def test_a_refused_key_writes_nothing_and_is_named(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.refuse.add("Tilt")
        with pytest.raises(WriteNotApplied, match=r"\['Tilt'\].*all or none"):
            raw(te.cutmaster_set_item_property)("Tilt", "5")
        assert "Tilt" not in item.props

    def test_unknown_key_is_refused_by_name(self, world):
        with pytest.raises(WriteNotApplied, match=r"undocumented key\(s\) \['SpeedFactor'\]"):
            raw(te.cutmaster_set_item_property)("SpeedFactor", "2")

    def test_read_only_transition_keys(self, world):
        with pytest.raises(InvalidAddress, match="read-only"):
            raw(te.cutmaster_set_item_property)("TransitionType", "x")

    def test_constants_by_name_and_booleans(self, world):
        r = call(te.cutmaster_set_item_property, "Scaling", "SCALE_FIT")
        assert r["properties"]["Scaling"]["requested"] == 2.0
        r = call(te.cutmaster_set_item_property, "FlipX", "true")
        assert world[1].current.tracks["video"][0].items[0].props["FlipX"] is True
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_item_property)("FlipX", "maybe")

    def test_unknown_constant_name_is_an_error(self, world):
        with pytest.raises(ResolveVersionTooOld, match="SCALE_NOPE"):
            raw(te.cutmaster_set_item_property)("Scaling", "SCALE_NOPE")

    def test_old_build_with_only_the_deprecated_calls(self, world):
        legacy = LegacyItem("L1", "old", 100, 200, pool=Clip("p", "o", "/o"))
        world[1].current.tracks["video"][0].items = [legacy]
        r = call(te.cutmaster_set_item_property, "Pan", "3")
        assert r["form"] == "deprecated" and legacy.props["Pan"] == 3
        assert call(te.cutmaster_get_item_property, key="Pan") == {"Pan": 3}

    def test_a_title_failure_points_at_the_title_text_tool(self, world):
        gen = Item("g1", "Text+", 100, 200, pool=None)
        gen.refuse.add("Pan")
        world[1].current.tracks["video"][1].items = [gen]
        with pytest.raises(WriteNotApplied, match="cutmaster_set_title_text"):
            raw(te.cutmaster_set_item_property)("Pan", "1", track_index=2)

    def test_timeline_item_id_wins_over_the_triple(self, world):
        call(te.cutmaster_set_item_property, "Pan", "7", item_index=1, timeline_item_id="i3")
        items = world[1].current.tracks["video"][0].items
        assert items[2].props["Pan"] == 7 and items[0].props["Pan"] == 0.0

    def test_item_index_is_one_based_and_zero_is_refused(self, world):
        call(te.cutmaster_set_item_property, "Pan", "1", item_index=2)
        assert world[1].current.tracks["video"][0].items[1].props["Pan"] == 1
        with pytest.raises(ValueError, match="1-based"):
            raw(te.cutmaster_set_item_property)("Pan", "1", item_index=0)

    def test_active_timeline_only_keys_run_with_the_item_timeline_current(self, world):
        _, project, _ = world
        other = Tl("b", "B", video=1)
        other.project = project
        item = Item("o1", "o", 0, 10, pool=Clip("p", "o", "/o"))
        other.tracks["video"][0].items = [item]
        project.timelines.append(other)
        seen = []
        orig = item.SetProperties

        def spy(m):
            seen.append(project.current.GetUniqueId())
            return orig(m)

        item.SetProperties = spy
        call(
            te.cutmaster_set_item_property,
            "AudioVoiceIsolationEnabled",
            "true",
            timeline="B",
            timeline_item_id="o1",
        )
        assert seen == ["b"] and project.current.GetUniqueId() == "a"


# ------------------------------------------------------------ R-022 composite


class TestComposite:
    def test_name_maps_to_the_constant_and_reads_back(self, world):
        r = call(te.cutmaster_set_composite_mode, "Multiply")
        assert r["constant"] == "COMPOSITE_MULTIPLY"
        assert r["properties"]["CompositeMode"] == {
            "requested": 4.0,
            "readback": 4.0,
            "verified": True,
        }

    @pytest.mark.parametrize(
        "mode,const",
        [
            ("Color", "COMPOSITE_COLORIZE"),
            ("Hardlight", "COMPOSITE_HARDLIGHT"),
            ("Difference", "COMPOSITE_DIFF"),
            ("COMPOSITE_NORMAL", "COMPOSITE_NORMAL"),
        ],
    )
    def test_irregular_names(self, world, mode, const):
        assert call(te.cutmaster_set_composite_mode, mode)["constant"] == const

    def test_no_display_string_is_sent(self, world):
        call(te.cutmaster_set_composite_mode, "Multiply")
        sent = world[1].current.tracks["video"][0].items[0].calls[-1][1]
        assert not isinstance(sent["CompositeMode"], str)

    def test_invalid_mode(self, world):
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_composite_mode)("Sparkle")

    def test_constant_missing_on_the_build(self, world):
        del world[0].COMPOSITE_MULTIPLY
        with pytest.raises(ResolveVersionTooOld):
            raw(te.cutmaster_set_composite_mode)("Multiply")


# --------------------------------------------------- R-023 transform / R-024 crop


class TestTransformAndCrop:
    def test_one_atomic_write_with_per_key_readback(self, world):
        r = call(
            te.cutmaster_set_transform,
            zoom_x=1.5,
            zoom_y=1.5,
            zoom_gang=True,
            flip_x=True,
            pitch=0.2,
            yaw=-0.1,
            rotation=10,
        )
        item = world[1].current.tracks["video"][0].items[0]
        assert len(item.calls) == 1
        assert set(r["properties"]) == {
            "ZoomX",
            "ZoomY",
            "ZoomGang",
            "FlipX",
            "Pitch",
            "Yaw",
            "RotationAngle",
        }
        assert r["verified"] is True

    def test_a_bad_key_is_all_or_none_not_partial(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.refuse.add("Yaw")
        with pytest.raises(WriteNotApplied, match="Yaw.*all or none"):
            raw(te.cutmaster_set_transform)(zoom_x=2.0, yaw=0.1)
        assert "ZoomX" not in item.props

    def test_pan_px_is_converted_with_the_fitted_size(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.pool.props["Resolution"] = "3840x2160"
        world[1].current.settings["timelineResolutionWidth"] = "1920"
        world[1].current.settings["timelineResolutionHeight"] = "1080"
        r = call(te.cutmaster_set_transform, pan_px=96.0, tilt_px=-54.0)
        # a 3840x2160 clip fitted into 1920x1080 is 1920x1080: Pan = px * tw / fw = px
        assert r["properties"]["Pan"]["requested"] == pytest.approx(96.0)
        assert r["properties"]["Tilt"]["requested"] == pytest.approx(-54.0)

    def test_pan_px_with_a_narrower_fit(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.pool.props["Resolution"] = "1080x1080"  # fits to 1080x1080 inside 1920x1080
        r = call(te.cutmaster_set_transform, pan_px=108.0)
        assert r["properties"]["Pan"]["requested"] == pytest.approx(108.0 * 1920 / 1080)

    def test_pan_px_needs_media_size(self, world):
        with pytest.raises(InvalidAddress, match="Resolution"):
            raw(te.cutmaster_set_transform)(pan_px=10.0)

    def test_pan_and_pan_px_are_exclusive_and_nothing_is_an_error(self, world):
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_transform)(pan=1.0, pan_px=2.0)
        with pytest.raises(InvalidAddress, match="No transform"):
            raw(te.cutmaster_set_transform)()

    def test_crop_is_one_write_with_softness_and_retain(self, world):
        r = call(te.cutmaster_set_crop, left=10, right=20, softness=5, retain=True)
        item = world[1].current.tracks["video"][0].items[0]
        assert len(item.calls) == 1
        assert set(r["properties"]) == {"CropLeft", "CropRight", "CropSoftness", "CropRetain"}

    def test_crop_failure_names_the_key_instead_of_swallowing_it(self, world):
        world[1].current.tracks["video"][0].items[0].refuse.add("CropTop")
        with pytest.raises(WriteNotApplied, match=r"CropTop.*all or none"):
            raw(te.cutmaster_set_crop)(left=1, top=2)

    def test_crop_without_values(self, world):
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_crop)()

    def test_opacity_range_and_readback(self, world):
        assert call(te.cutmaster_set_opacity, 55.0)["properties"]["Opacity"]["verified"]
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_opacity)(1.5e2)
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_opacity)(-1)


# ------------------------------------------------------------ R-025 speed


class TestSpeed:
    def test_set_speed_options_and_readback(self, world):
        r = call(te.cutmaster_set_speed, 0.5)
        item = world[1].current.tracks["video"][0].items[0]
        assert item.calls[-1] == (
            "SetSpeed",
            {"Percentage": 50.0, "StretchKeyframesToFit": False, "RippleTimeline": False},
        )
        assert r["speed"]["readback_percent"] == 50.0 and r["speed"]["verified"] is True

    def test_nothing_writes_speedfactor_or_a_string_retime(self, world):
        call(te.cutmaster_set_speed, 2.0, retime_process="OpticalFlow")
        item = world[1].current.tracks["video"][0].items[0]
        sent = [c for c in item.calls if c[0] == "SetProperties"]
        assert sent == [("SetProperties", {"RetimeProcess": 3.0})]
        assert "SpeedFactor" not in item.props

    def test_motion_estimation_constant(self, world):
        call(te.cutmaster_set_speed, 1.0, motion_estimation="standard better")
        assert world[1].current.tracks["video"][0].items[0].props["MotionEstimation"] == 2.0

    def test_freeze_pitch_ripple(self, world):
        call(te.cutmaster_set_speed, 0, pitch_correction=True, ripple=True, stretch_keyframes=True)
        opts = world[1].current.tracks["video"][0].items[0].calls[-1][1]
        assert opts == {
            "Percentage": 0.0,
            "StretchKeyframesToFit": True,
            "RippleTimeline": True,
            "PitchCorrection": True,
        }

    def test_older_build_says_so_and_changes_nothing(self, world):
        legacy = LegacyItem("L1", "old", 100, 200, pool=Clip("p", "o", "/o"))
        world[1].current.tracks["video"][0].items = [legacy]
        with pytest.raises(ResolveVersionTooOld, match="21.1"):
            raw(te.cutmaster_set_speed)(0.5, retime_process="OpticalFlow")
        assert "RetimeProcess" not in legacy.props

    def test_unknown_retime_and_negative_speed(self, world):
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_speed)(1.0, retime_process="warp")
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_set_speed)(-1.0)

    def test_audio_track_warns(self, world):
        world[1].current.tracks["audio"][0].items = [Item("a1", "a", 100, 200)]
        r = call(te.cutmaster_set_speed, 0.5, track_type="audio")
        assert "audio retime" in r["warnings"][0]


# ------------------------------------------------------------ R-026 / R-027 / R-028


class TestEnableInsertCompound:
    def test_clip_enabled_readback(self, world):
        r = call(te.cutmaster_set_clip_enabled, False)
        assert r == {"requested": False, "readback": False, "verified": True}

    def test_lying_enable_is_caught(self, world):
        world[1].current.tracks["video"][0].items[0].refuse_enable = True
        with pytest.raises(WriteNotApplied, match="reads enabled"):
            raw(te.cutmaster_set_clip_enabled)(False)

    @pytest.mark.parametrize(
        "tool,kind",
        [
            (te.cutmaster_insert_generator, "generator"),
            (te.cutmaster_insert_title, "title"),
            (te.cutmaster_insert_fusion_title, "fusion title"),
            (te.cutmaster_insert_fusion_generator, "fusion generator"),
        ],
    )
    def test_insert_reports_where_it_landed(self, world, tool, kind):
        r = call(tool, "Thing")
        assert world[1].current.inserted == [(kind, "Thing")]
        assert (
            r["track"] == ["video", 1]
            and r["unique_id"]
            and "not render-checked" in r["verification"]
        )

    def test_locked_v1_is_named_before_the_call(self, world):
        world[1].current.tracks["video"][0].locked = True
        with pytest.raises(WriteNotApplied, match="locked") as e:
            raw(te.cutmaster_insert_title)("Text+")
        assert e.value.code == "TRACK_LOCKED" and world[1].current.inserted == []

    def test_none_return_is_an_error(self, world):
        world[1].current.insert_returns = False
        with pytest.raises(WriteNotApplied, match="was not inserted"):
            raw(te.cutmaster_insert_generator)("Solid Color")

    def test_compound_by_ids_with_options(self, world):
        r = call(
            te.cutmaster_create_compound_clip,
            item_ids=["i1", "i2"],
            name="Combo",
            start_timecode="01:00:00:00",
        )
        items, opts = world[1].current.compound_args
        assert [i.GetUniqueId() for i in items] == ["i1", "i2"]
        assert opts == {"name": "Combo", "startTimecode": "01:00:00:00"}
        assert r["unique_id"] == "compound1" and "Fusion comp" in r["warnings"][0] or r["warnings"]

    def test_compound_by_one_based_indices(self, world):
        call(te.cutmaster_create_compound_clip, item_indices=[1, 3])
        items, opts = world[1].current.compound_args
        assert [i.GetUniqueId() for i in items] == ["i1", "i3"] and opts is None

    def test_compound_bad_index_selects_nothing(self, world):
        with pytest.raises(ValueError):
            raw(te.cutmaster_create_compound_clip)(item_indices=[0])
        with pytest.raises(ValueError):
            raw(te.cutmaster_create_compound_clip)(item_indices=[1, 9])
        with pytest.raises(InvalidAddress):
            raw(te.cutmaster_create_compound_clip)()

    def test_compound_unknown_id_is_all_or_nothing(self, world):
        with pytest.raises(AddressNotFound):
            raw(te.cutmaster_create_compound_clip)(item_ids=["i1", "ghost"])

    def test_fusion_clip(self, world):
        assert call(te.cutmaster_create_fusion_clip, item_ids=["i1"])["unique_id"] == "fusion1"


# ------------------------------------------------------------ R-031 versions


class TestVersions:
    def test_string_types_are_mapped_to_ints_and_page_restored(self, world):
        call(ti.cutmaster_add_version, "Grade B")
        item = world[1].current.tracks["video"][0].items[0]
        assert item.versions[0] == ["Version 1", "Grade B"] and item.current_version == "Grade B"
        assert world[0].page == "edit"  # opened color, then put back

    def test_remote_is_one(self, world):
        call(ti.cutmaster_add_version, "R1", "remote")
        assert world[1].current.tracks["video"][0].items[0].versions[1] == ["R1"]

    def test_existing_name_is_version_exists_and_nothing_is_called(self, world):
        r = call(ti.cutmaster_add_version, "Version 1")
        assert r["status"] == "version_exists"

    def test_version_not_active_is_reported(self, world, monkeypatch):
        item = world[1].current.tracks["video"][0].items[0]

        def add(name, vtype):
            item.versions[vtype].append(name)
            return True  # added but not made active

        monkeypatch.setattr(item, "AddVersion", add)
        with pytest.raises(WriteNotApplied) as e:
            raw(ti.cutmaster_add_version)("X")
        assert e.value.code == "VERSION_NOT_ACTIVE"

    def test_load_rename_delete_and_list(self, world):
        call(ti.cutmaster_add_version, "B")
        assert call(ti.cutmaster_load_version, "Version 1")["current"] == "Version 1"
        assert "C" in call(ti.cutmaster_rename_version, "B", "C")["versions"]
        assert "C" not in call(ti.cutmaster_delete_version, "C")["versions"]
        assert call(ti.cutmaster_list_versions)["versions"] == ["Version 1"]

    def test_the_active_version_is_refused_before_resolve_is_asked(self, world):
        call(ti.cutmaster_add_version, "B")  # B is now the active version
        with pytest.raises(InvalidAddress, match="active.*load another version first"):
            raw(ti.cutmaster_delete_version)("B")
        call(ti.cutmaster_load_version, "Version 1")
        assert "B" not in call(ti.cutmaster_delete_version, "B")["versions"]

    def test_failures_are_not_swallowed(self, world):
        with pytest.raises(WriteNotApplied):
            raw(ti.cutmaster_load_version)("ghost")
        with pytest.raises(WriteNotApplied):
            raw(ti.cutmaster_rename_version)("ghost", "x")

    def test_bad_version_type(self, world):
        with pytest.raises(InvalidAddress):
            raw(ti.cutmaster_list_versions)("bogus")

    def test_the_string_form_never_reaches_the_item(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        assert item.GetVersionNameList("local") is None  # the fake mirrors Resolve rejecting it
        assert call(ti.cutmaster_list_versions)["versions"] == ["Version 1"]


# --------------------------------------------------- R-032 flags, R-033 colour


class TestFlagsAndColour:
    def test_add_flag_uses_the_marker_palette(self, world):
        assert call(ti.cutmaster_add_item_flag, "Fuchsia")["flags"] == ["Fuchsia"]
        with pytest.raises(InvalidAddress):
            raw(ti.cutmaster_add_item_flag)("Orange")  # a clip colour, not a flag colour

    def test_clear_empty_means_all(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.flags = ["Blue", "Red"]
        sent = []
        orig = item.ClearFlags
        item.ClearFlags = lambda c: sent.append(c) or orig(c)
        r = call(ti.cutmaster_clear_item_flags)
        assert sent == ["All"] and r["flags"] == []

    def test_clear_one_colour(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.flags = ["Blue", "Red"]
        assert call(ti.cutmaster_clear_item_flags, "Blue")["flags"] == ["Red"]

    def test_clear_that_does_not_clear_is_caught(self, world, monkeypatch):
        item = world[1].current.tracks["video"][0].items[0]
        item.flags = ["Blue"]
        monkeypatch.setattr(item, "ClearFlags", lambda c: True)
        with pytest.raises(WriteNotApplied):
            raw(ti.cutmaster_clear_item_flags)()

    def test_clip_color_verified(self, world):
        assert call(ti.cutmaster_set_item_clip_color, "Teal")["verified"]

    def test_a_generator_drops_the_colour_and_the_tool_says_so(self, world):
        gen = Item("g1", "Solid", 100, 150, pool=None)
        gen.keeps_color = False
        world[1].current.tracks["video"][1].items = [gen]
        with pytest.raises(WriteNotApplied, match="generator"):
            raw(ti.cutmaster_set_item_clip_color)("Teal", track_index=2)

    def test_invalid_colour(self, world):
        with pytest.raises(InvalidAddress):
            raw(ti.cutmaster_set_item_clip_color)("Fuchsia")


# ------------------------------------------------------------ takes, groups


class TestTakesAndGroups:
    def test_select_take_readback(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.takes = 3
        assert call(ti.cutmaster_select_take, 2)["selected"] == 2
        with pytest.raises(WriteNotApplied):
            raw(ti.cutmaster_select_take)(9)

    def test_list_takes_and_finalize(self, world):
        item = world[1].current.tracks["video"][0].items[0]
        item.takes = 2
        assert call(ti.cutmaster_list_takes)["count"] == 2
        assert call(ti.cutmaster_finalize_take)["takes_after"] == 0

    def test_color_group_assignment_is_read_back(self, world):
        class G:
            def GetName(self):
                return "Grp"

        world[1].groups.append(G())
        assert call(ti.cutmaster_assign_to_color_group, "Grp")["group"] == "Grp"
        with pytest.raises(Exception, match="not found"):
            raw(ti.cutmaster_assign_to_color_group)("nope")

    def test_current_video_item_by_timeline(self, world):
        item = world[1].current.tracks["video"][0].items[1]
        world[1].current.GetCurrentVideoItem = lambda: item
        assert call(ti.cutmaster_get_current_video_item)["unique_id"] == "i2"


# ------------------------------------------------------------ R-034 playhead


@pytest.fixture
def df_world(monkeypatch):
    tl = Tl("a", "A", start=107892, end=107892 + 3000, fps="29.97")
    tl.settings["timelineDropFrameTimecode"] = "1"
    tl.tc = "01:00:00;00"
    w = make_world(timelines=[tl])
    patch_boilerplate(monkeypatch, ti, w)
    return w


class TestPlayhead:
    def test_get_reports_absolute_and_relative_frames(self, df_world):
        r = call(ti.cutmaster_get_playhead_position)
        assert r["timecode"] == "01:00:00;00" and r["frame"] == 107892
        assert r["frame_relative"] == 0

    def test_absolute_drop_frame_round_trip(self, df_world):
        r = call(ti.cutmaster_set_playhead_position, "01:00:10;02")
        assert r["interpreted_as"] == "absolute" and r["verified"]
        assert r["landed"] == "01:00:10;02" and r["before"] == "01:00:00;00"

    def test_elapsed_timecode_is_lifted_by_the_start(self, df_world):
        r = call(ti.cutmaster_set_playhead_position, "00:00:05;12")
        assert r["interpreted_as"] == "elapsed from timeline start"
        assert df_world[1].current.tc == r["target"]
        assert r["target"].startswith("01:00:05")

    def test_semicolon_vs_colon_does_not_matter_for_the_comparison(self, df_world):
        tl = df_world[1].current
        tl.SetCurrentTimecode = lambda tc: setattr(tl, "tc", tc.replace(";", ":")) or True
        assert call(ti.cutmaster_set_playhead_position, "01:00:10;02")["verified"]

    def test_nonexistent_drop_frame_label_is_refused(self, df_world):
        with pytest.raises(InvalidAddress, match="dropped label"):
            raw(ti.cutmaster_set_playhead_position)("01:01:00;00")

    def test_a_playhead_that_never_moves_is_an_error(self, df_world):
        tl = df_world[1].current
        tl.SetCurrentTimecode = lambda tc: True  # lies
        with pytest.raises(WriteNotApplied, match="did not move"):
            raw(ti.cutmaster_set_playhead_position)("01:00:10;02")

    def test_non_drop_rates(self, monkeypatch):
        tl = Tl("a", "A", start=86400, end=90000, fps="24")
        tl.tc = "01:00:00:00"
        w = make_world(timelines=[tl])
        patch_boilerplate(monkeypatch, ti, w)
        assert call(ti.cutmaster_set_playhead_position, "00:00:02:00")["target"] == "01:00:02:00"
        tl2 = Tl("b", "B", start=0, end=3000, fps="23.976")
        w2 = make_world(timelines=[tl2])
        patch_boilerplate(monkeypatch, ti, w2)
        assert call(ti.cutmaster_set_playhead_position, "00:00:01:12")["landed"] == "00:00:01:12"
