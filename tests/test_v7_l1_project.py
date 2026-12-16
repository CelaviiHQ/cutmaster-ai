"""L1 Phase 2 repair: tools/project.py (R-003 to R-019), V1 against a stateful fake Resolve."""

from __future__ import annotations

import json

import pytest
from tests._l1_fakes import FakeProject, FakeResolve, FakeTimeline, install

from cutmaster_ai import context
from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    ResolveVersionTooOld,
    TrapRefused,
    WriteNotApplied,
)
from cutmaster_ai.tools import project as _project


class _Raw:
    """The module with each tool unwrapped, so a typed error is raised, not turned into text."""

    def __getattr__(self, name):
        obj = getattr(_project, name)
        return getattr(obj, "__wrapped__", obj)


P = _Raw()


@pytest.fixture
def world(monkeypatch):
    resolve = FakeResolve()
    install(monkeypatch, resolve, _project)
    # never read the real Resolve log from an offline test
    monkeypatch.setattr(_project, "fusion_page_loaded_this_session", lambda *a, **k: False)
    return resolve


def _out(text):
    return json.loads(text)


# --- R-003 restore ----------------------------------------------------------


def test_restore_reports_verified_when_the_project_appears(world, tmp_path):
    archive = tmp_path / "Shot.dra"
    archive.write_text("x")
    out = _out(P.cutmaster_restore_project(str(archive)))
    assert out == {"restored": True, "project": "Shot", "verified": True, "already_existed": False}


def test_restore_true_without_a_new_project_is_not_verified(world, tmp_path):
    world.pm.restore_adds = False
    archive = tmp_path / "Shot.dra"
    archive.write_text("x")
    out = _out(P.cutmaster_restore_project(str(archive)))
    assert out["restored"] is True and out["verified"] is False


def test_restore_false_and_nothing_added_raises_and_missing_file_is_refused(world, tmp_path):
    world.pm.restore_adds = False
    world.pm.restore_returns = False
    archive = tmp_path / "Shot.dra"
    archive.write_text("x")
    with pytest.raises(WriteNotApplied):
        P.cutmaster_restore_project(str(archive))
    with pytest.raises(AddressNotFound):
        P.cutmaster_restore_project(str(tmp_path / "nope.dra"))


# --- R-004 close ------------------------------------------------------------


def test_close_refuses_during_a_render_unless_stop_render(world):
    project = world.pm.current
    project.rendering = True
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_close_project()
    assert exc.value.code == "RENDER_IN_PROGRESS" and world.pm.current is project
    out = _out(P.cutmaster_close_project(stop_render=True))
    assert out["closed"] is True and project.rendering is False
    assert world.pm.current.name == "Untitled Project"  # Resolve opens an empty one after a close
    assert out["open_now"] == "Untitled Project"


def test_close_refuses_when_the_render_will_not_stop(world, monkeypatch):
    project = world.pm.current
    project.rendering = True
    monkeypatch.setattr(_project, "_stop_render_and_wait", lambda p: False)
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_close_project(stop_render=True)
    assert exc.value.code == "RENDER_WONT_STOP" and world.pm.current is project


def test_close_save_first_saves_and_untitled_leaves_the_project_open(world):
    out = _out(P.cutmaster_close_project(save_first=True))
    assert out["closed"] and out["saved"] and world.pm.saved == ["Main"]
    world.pm.current = FakeProject(world, "Untitled Project")
    world.pm.current.timelines.append(FakeTimeline())
    with pytest.raises(WriteNotApplied):
        P.cutmaster_close_project(save_first=True)
    assert world.pm.current is not None


def test_after_a_close_the_empty_untitled_project_does_not_block_anything(world):
    P.cutmaster_close_project()
    assert world.pm.current.name == "Untitled Project"
    again = _out(P.cutmaster_close_project())
    assert again["closed"] is False and "Untitled" in again["note"]
    assert _out(P.cutmaster_open_project("Other"))["opened"]  # no discard_unsaved needed
    P.cutmaster_close_project()
    assert _out(P.cutmaster_create_project("Fresh"))["created"]
    P.cutmaster_close_project()
    assert _out(P.cutmaster_switch_database("Local Database", close_current=True))["switched"]


def test_an_untitled_project_with_work_in_it_still_blocks(world):
    work = FakeProject(world, "Untitled Project")
    work.timelines.append(FakeTimeline())
    world.pm.current = work
    with pytest.raises(WriteNotApplied):
        P.cutmaster_open_project("Other")
    with pytest.raises(WriteNotApplied):
        P.cutmaster_create_project("Fresh")


def test_close_with_no_project(world):
    world.pm.current = None
    assert _out(P.cutmaster_close_project())["closed"] is False


# --- R-005 delete -----------------------------------------------------------


def test_delete_refuses_the_open_project_without_close_current(world):
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_delete_project("Main")
    assert exc.value.code == "PROJECT_OPEN" and "Main" in world.pm.names


def test_delete_open_project_with_close_current_saves_closes_deletes(world):
    out = _out(P.cutmaster_delete_project("Main", close_current=True))
    assert out["deleted"] and "Main" not in world.pm.names and world.pm.saved == ["Main"]


def test_delete_warns_when_the_save_fails_but_still_deletes(world, monkeypatch):
    monkeypatch.setattr(world.pm, "SaveProject", lambda: False)
    out = _out(P.cutmaster_delete_project("Main", close_current=True))
    assert out["deleted"] and out["warnings"]


def test_delete_retries_once_when_the_first_call_returns_false(world, monkeypatch):
    monkeypatch.setattr(_project.time, "sleep", lambda _s: None)
    world.pm.delete_fails_first = True
    assert _out(P.cutmaster_delete_project("Other"))["deleted"] is True
    assert world.pm._delete_calls == 2


def test_delete_unknown_and_stuck_projects_raise(world, monkeypatch):
    monkeypatch.setattr(_project.time, "sleep", lambda _s: None)
    with pytest.raises(AddressNotFound):
        P.cutmaster_delete_project("Ghost")
    monkeypatch.setattr(world.pm, "DeleteProject", lambda n: True)  # lies
    with pytest.raises(WriteNotApplied):
        P.cutmaster_delete_project("Other")


# --- R-006 create / open ----------------------------------------------------


def test_create_refuses_an_existing_name_before_calling_resolve(world):
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_create_project("Other")
    assert exc.value.code == "PROJECT_EXISTS" and not hasattr(world.pm, "created_with")


def test_create_saves_the_open_project_first_and_reads_the_name_back(world):
    out = _out(P.cutmaster_create_project("Fresh"))
    assert out["created"] and out["project"] == "Fresh" and world.pm.saved == ["Main"]
    assert world.pm.created_with == ("Fresh", None)


def test_create_passes_media_location_positionally_and_gates_on_20_2_2(world, tmp_path):
    P.cutmaster_create_project("Fresh", str(tmp_path))
    assert world.pm.created_with == ("Fresh", str(tmp_path))
    world.version = "20.1.0.5"
    with pytest.raises(ResolveVersionTooOld):
        P.cutmaster_create_project("Again", str(tmp_path))


def test_create_returning_none_explains_the_modal_and_untitled_blocks(world):
    world.pm.create_returns_none = True
    with pytest.raises(WriteNotApplied, match="modal"):
        P.cutmaster_create_project("Fresh")
    world.pm.create_returns_none = False
    world.pm.current = FakeProject(world, "Untitled Project")
    world.pm.current.timelines.append(FakeTimeline())
    with pytest.raises(WriteNotApplied):
        P.cutmaster_create_project("Fresh2")


def test_open_saves_first_reads_back_and_lists_names_on_a_miss(world):
    out = _out(P.cutmaster_open_project("Other"))
    assert out == {"opened": True, "project": "Other"} and world.pm.saved == ["Main"]
    with pytest.raises(AddressNotFound, match="Available"):
        P.cutmaster_open_project("Ghost")


def test_open_from_untitled_needs_discard_unsaved(world):
    world.pm.current = FakeProject(world, "Untitled Project")
    world.pm.current.timelines.append(FakeTimeline())
    with pytest.raises(WriteNotApplied):
        P.cutmaster_open_project("Other")
    assert _out(P.cutmaster_open_project("Other", discard_unsaved=True))["opened"]


# --- R-007 export -----------------------------------------------------------


def test_export_saves_the_open_project_and_verifies_the_file(world, tmp_path):
    target = tmp_path / "out" / "main.drp"
    out = _out(P.cutmaster_export_project("Main", str(target)))
    assert out["exported"] and out["size_bytes"] == 3 and world.pm.saved == ["Main"]


def test_export_needs_a_drp_extension_and_an_existing_project(world, tmp_path):
    with pytest.raises(ValueError, match=r"\.drp"):
        P.cutmaster_export_project("Main", str(tmp_path / "main.zip"))
    with pytest.raises(AddressNotFound):
        P.cutmaster_export_project("Ghost", str(tmp_path / "x.drp"))


def test_export_that_writes_no_file_raises(world, tmp_path, monkeypatch):
    monkeypatch.setattr(world.pm, "ExportProject", lambda *a: True)
    with pytest.raises(WriteNotApplied):
        P.cutmaster_export_project("Main", str(tmp_path / "x.drp"))


# --- R-008 switch page ------------------------------------------------------


def test_switch_page_reports_requested_and_actual(world):
    out = _out(P.cutmaster_switch_page("color"))
    assert out == {"requested": "color", "actual": "color", "previous": "edit"}


def test_switch_page_refuses_while_the_playhead_moves(world, monkeypatch):
    monkeypatch.setattr(context.time, "sleep", lambda _s: None)
    ticks = iter(range(100))
    world.pm.current.current_timeline.tc = lambda: f"01:00:00:{next(ticks):02d}"
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_switch_page("color")
    assert exc.value.code == "PLAYBACK_ACTIVE" and world.page == "edit"
    assert _out(P.cutmaster_switch_page("color", allow_during_playback=True))["actual"] == "color"


def test_switch_page_rejects_unknown_pages_and_unapplied_switches(world, monkeypatch):
    with pytest.raises(InvalidAddress):
        P.cutmaster_switch_page("photo")
    monkeypatch.setattr(world, "OpenPage", lambda p: True)  # lies
    with pytest.raises(WriteNotApplied):
        P.cutmaster_switch_page("color")


def test_switch_page_from_the_photo_page_is_not_a_mismatch(world):
    world.page = "photo"
    assert _out(P.cutmaster_switch_page("edit"))["previous"] == "photo"


# --- R-009 databases --------------------------------------------------------


def test_library_vocabulary_and_native_dicts(world):
    cur = _out(P.cutmaster_get_current_database())
    assert cur["vocabulary"] == "library" and cur["current"]["ProjectLibraryType"] == "Local"
    assert len(_out(P.cutmaster_list_databases())["libraries"]) == 2


def test_switch_refuses_cloud_bad_types_and_an_open_project(world):
    with pytest.raises(InvalidAddress, match="Cloud"):
        P.cutmaster_switch_database("X", "Cloud")
    with pytest.raises(InvalidAddress, match="Local, Network"):
        P.cutmaster_switch_database("X", "Disk")
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_switch_database("Net", "Network")
    assert exc.value.code == "PROJECT_OPEN"


def test_switch_with_close_current_saves_switches_and_reads_back(world):
    out = _out(
        P.cutmaster_switch_database("Net", "Network", ip_address="10.0.0.2", close_current=True)
    )
    assert out["switched"] and out["current"]["ProjectLibraryName"] == "Net"
    assert world.pm.saved == ["Main"]


def test_switch_on_an_old_build_uses_the_database_form(world):
    class OldPM(type(world.pm)):
        GetCurrentProjectLibrary = None
        GetProjectLibraryList = None
        SetCurrentProjectLibrary = None
        got = None

        def GetCurrentDatabase(self):
            return {"DbType": "Disk", "DbName": self.name}

        def SetCurrentDatabase(self, info):
            self.got = info
            self.name = info["DbName"]
            self.current = None
            return True

        name = "Local Database"

    world.pm.__class__ = OldPM
    world.pm.current = None
    assert _out(P.cutmaster_get_current_database())["vocabulary"] == "database"
    with pytest.raises(InvalidAddress, match="Disk, PostgreSQL"):
        P.cutmaster_switch_database("Other", "Local")
    out = _out(P.cutmaster_switch_database("Other"))
    assert out["switched"] and world.pm.got == {"DbType": "Disk", "DbName": "Other"}


# --- R-010 version ----------------------------------------------------------


def test_version_has_fields_edition_and_missing_methods(world):
    out = _out(P.cutmaster_get_version())
    assert out["version"] == "21.2.1.7" and out["version_fields"] == [21, 2, 1, 7, ""]
    assert out["edition"] == "Studio" and out["page"] == "edit" and out["product"]
    assert isinstance(out["unavailable_on_this_build"], list)
    assert any(
        s.startswith("Resolve.GetKeyboardPresetList") for s in out["unavailable_on_this_build"]
    )
    assert not any(
        s.startswith("ProjectManager.GetCurrentProjectLibrary")
        for s in out["unavailable_on_this_build"]
    )


# --- R-011 settings ---------------------------------------------------------


def test_set_setting_sends_text_and_reports_the_readback(world):
    out = _out(P.cutmaster_set_project_setting("timelineResolutionWidth", 3840))
    assert out == {
        "key": "timelineResolutionWidth",
        "requested": "3840",
        "readback": "3840",
        "verified": True,
    }
    assert world.pm.current.settings_log[-1] == {"timelineResolutionWidth": "3840"}


def test_set_setting_refused_raises_with_the_known_limitation(world):
    world.pm.current.frozen.add("timelineFrameRate")
    with pytest.raises(WriteNotApplied, match="cannot change once a timeline exists"):
        P.cutmaster_set_project_setting("timelineFrameRate", "25")


def test_playback_frame_rate_hint_depends_on_the_build(world):
    world.pm.current.frozen.add("timelinePlaybackFrameRate")
    with pytest.raises(WriteNotApplied, match="settable from 21.2"):
        P.cutmaster_set_project_setting("timelinePlaybackFrameRate", "30")
    world.version = "21.0.4.5"
    with pytest.raises(WriteNotApplied, match="refused every value"):
        P.cutmaster_set_project_setting("timelinePlaybackFrameRate", "30")


def test_unknown_and_replaced_keys(world):
    with pytest.raises(WriteNotApplied):
        P.cutmaster_set_project_setting("noSuchKey", "1")
    with pytest.raises(TrapRefused, match="perfProxyMediaMode"):
        P.cutmaster_set_project_setting("perfProxyMediaOn", "1")
    assert _out(P.cutmaster_get_project_setting("noSuchKey"))["unknown_key"] is True
    assert "replaced_key" in _out(P.cutmaster_get_project_setting("perfProxyMediaOn"))
    assert _out(P.cutmaster_get_project_setting("timelineFrameRate")) == {"timelineFrameRate": "24"}
    assert "timelineFrameRate" in _out(P.cutmaster_get_project_setting())


# --- R-012 timeline format --------------------------------------------------


def test_timeline_format_writes_documented_values_and_reads_back(world):
    out = _out(P.cutmaster_set_timeline_format(3840, 2160, 29.97, "16:9_anamorphic"))
    assert out["ok"] and out["keys"]["timelinePixelAspectRatio"]["readback"] == "16_9"
    assert out["keys"]["timelineFrameRate"]["requested"] == "29.97"
    log = [next(iter(entry)) for entry in world.pm.current.settings_log]
    assert log.index("timelineFrameRate") < log.index("timelinePixelAspectRatio")
    assert _out(P.cutmaster_set_timeline_format(1920, 1080, 24, "Cinemascope"))["ok"]


def test_timeline_format_drop_frame_must_agree_with_the_rate_string(world):
    with pytest.raises(ValueError, match="disagrees"):
        P.cutmaster_set_timeline_format(1920, 1080, "29.97", drop_frame=True)
    assert world.pm.current.settings_log == []  # nothing written
    out = _out(P.cutmaster_set_timeline_format(1920, 1080, "29.97 DF", drop_frame=True))
    assert out["keys"]["timelineDropFrameTimecode"]["readback"] == "1"


def test_timeline_format_output_resolution_and_playback_rate(world):
    out = _out(
        P.cutmaster_set_timeline_format(
            1920, 1080, 24, output_width=3840, output_height=2160, playback_frame_rate=24.0
        )
    )
    keys = [next(iter(e)) for e in world.pm.current.settings_log]
    assert keys.index("timelinePlaybackFrameRate") > keys.index("timelineFrameRate")
    assert out["keys"]["timelineOutputResolutionWidth"]["readback"] == "3840"
    world.version = "21.1.2.7"
    with pytest.raises(ResolveVersionTooOld):
        P.cutmaster_set_timeline_format(1920, 1080, 24, playback_frame_rate=24.0)


def test_timeline_format_says_the_rate_locks_when_it_does_not_take(world):
    world.pm.current.frozen.add("timelineFrameRate")
    out = _out(P.cutmaster_set_timeline_format(1920, 1080, 25))
    assert out["ok"] is False and "locks" in out["note"]


# --- R-013 / R-014 colour ---------------------------------------------------


def test_color_science_managed_means_v2_and_v1_by_full_name(world):
    world.pm.current.settings["colorScienceMode"] = "davinciYRGB"
    assert (
        _out(P.cutmaster_set_color_science_mode("managed"))["readback"]
        == "davinciYRGBColorManagedv2"
    )
    assert _out(P.cutmaster_set_color_science_mode("davinciYRGBColorManaged"))["verified"]
    with pytest.raises(WriteNotApplied):
        world.pm.current.frozen.add("colorScienceMode")
        P.cutmaster_set_color_science_mode("acescct")


def test_color_science_write_is_refused_after_the_fusion_page_loaded(world, monkeypatch):
    # measured 21.2.1.7: 4 of 9 writes after the first Fusion page load froze Resolve for good
    world.pm.current.settings["colorScienceMode"] = "davinciYRGB"
    monkeypatch.setattr(_project, "fusion_page_loaded_this_session", lambda *a, **k: True)
    with pytest.raises(TrapRefused, match="Fusion::FusionApp::SyncProjectSettings") as exc:
        P.cutmaster_set_color_science_mode("managed")
    assert exc.value.symbol == "Project.SetSettings(colorScienceMode)"
    assert "acknowledge_trap" in exc.value.remediation
    assert world.pm.current.settings["colorScienceMode"] == "davinciYRGB"
    # every other route to the key is refused the same way
    with pytest.raises(TrapRefused):
        P.cutmaster_set_project_setting("colorScienceMode", "acescct")
    with pytest.raises(TrapRefused):
        P.set_color_space_keys(world.pm.current, {"colorScienceMode": "acescct"})
    # the caller can accept the risk
    out = _out(P.cutmaster_set_color_science_mode("managed", acknowledge_trap=True))
    assert out["verified"] and out["readback"] == "davinciYRGBColorManagedv2"
    # and the Fusion page being open counts even when the log cannot be read
    monkeypatch.setattr(_project, "fusion_page_loaded_this_session", lambda *a, **k: None)
    world.page = "fusion"
    with pytest.raises(TrapRefused, match="is open now"):
        P.cutmaster_set_color_science_mode("yrgb")
    world.page = "edit"
    assert _out(P.cutmaster_set_color_science_mode("yrgb"))["verified"]


def test_fusion_page_loaded_this_session_reads_the_resolve_log(tmp_path):
    log = tmp_path / "davinci_resolve.log"
    start = "0x1f | Main                 | INFO  | 2026-12-15 22:18:21,464 | Running DaVinci Resolve Studio v21.2.1.0007\n"
    old_load = "0x1f | Fusion               | INFO  | 2026-12-15 21:54:19,966 | Started FusionAudio Worker thread\n"
    page = "0x1f | SyManager.Signals    | INFO  | 2026-12-15 22:19:29,777 | Main view page is changed to 16\n"
    other = "0x1f | SyManager.Signals    | INFO  | 2026-12-15 22:19:31,022 | Main view page is changed to 2\n"
    log.write_text(old_load + start + other)  # the load belongs to an earlier Resolve run
    assert _project.fusion_page_loaded_this_session(log) is False
    log.write_text(old_load + start + other + page + other)
    assert _project.fusion_page_loaded_this_session(log) is True
    log.write_text(page)  # no start line left in a rotated log: any load counts
    assert _project.fusion_page_loaded_this_session(log) is True
    assert _project.fusion_page_loaded_this_session(tmp_path / "missing.log") is None


def test_other_settings_are_not_page_gated(world):
    world.page = "fusion"
    assert _out(P.cutmaster_set_project_setting("timelineResolutionWidth", "1280"))["verified"]


def test_color_space_keys_are_written_in_order_one_per_call(world):
    out = _out(
        P.cutmaster_set_color_space(
            input_gamma="Linear", output_space="Rec.2020", input_space="DaVinci Wide Gamut"
        )
    )
    keys = [next(iter(e)) for e in world.pm.current.settings_log]
    assert keys == ["colorSpaceInput", "colorSpaceOutput", "colorSpaceInputGamma"]
    assert out["ok"] and out["keys"]["colorSpaceInput"]["readback"] == "DaVinci Wide Gamut"


def test_a_known_key_that_reads_empty_is_not_called_unknown(world):
    project = world.pm.current
    project.settings["colorSpaceInputGamma"] = ""
    out = _out(P.cutmaster_get_project_setting("colorSpaceInputGamma"))
    assert out == {"colorSpaceInputGamma": ""}
    project.frozen.add("colorSpaceInputGamma")
    out = _out(P.cutmaster_set_color_space(input_gamma="Linear", input_space="Rec.2020"))
    assert "unknown_key" not in out["keys"]["colorSpaceInputGamma"]


def test_color_space_reports_a_gamma_that_did_not_take(world):
    world.pm.current.frozen.add("colorSpaceInputGamma")
    out = _out(P.cutmaster_set_color_space(input_space="Rec.2020", input_gamma="Linear"))
    assert out["ok"] is False and out["failed"] == ["colorSpaceInputGamma"]
    assert out["separateColorSpaceAndGamma"] == "0"
    world.pm.current.frozen.add("colorSpaceOutput")
    with pytest.raises(WriteNotApplied):
        P.cutmaster_set_color_space(output_space="ACES AP1")


def test_set_color_space_keys_plain_function_orders_framework_first(world):
    result = P.set_color_space_keys(
        world.pm.current, {"colorSpaceOutputGamma": "2.2", "colorScienceMode": "acescct"}
    )
    assert list(result["keys"]) == ["colorScienceMode", "colorSpaceOutputGamma"]


# --- R-015 / R-016 / R-017 / R-018 -----------------------------------------


def test_proxy_mode_new_aliases_digits_and_the_old_names_refused(world):
    assert (
        _out(P.cutmaster_set_proxy_mode("use_proxies_when_available"))["keys"][
            "perfProxyMediaMode"
        ]["readback"]
        == "1"
    )
    assert (
        _out(P.cutmaster_set_proxy_mode("2", resolution_ratio="half"))["keys"][
            "perfProxyResolutionRatio"
        ]["readback"]
        == "half"
    )
    for old in ("prefer_proxies", "prefer_camera_originals"):
        with pytest.raises(ValueError, match="use_proxies_when_source_missing"):
            P.cutmaster_set_proxy_mode(old)


def test_optimized_media_writes_the_british_spelling(world):
    out = _out(P.cutmaster_set_optimized_media_mode(False, resolution_ratio="quarter"))
    assert out["keys"]["perfOptimisedMediaOn"]["readback"] == "0"
    assert out["keys"]["perfOptimizedResolutionRatio"]["readback"] == "quarter"
    world.pm.current.frozen.add("perfOptimisedMediaOn")
    with pytest.raises(WriteNotApplied):
        P.cutmaster_set_optimized_media_mode(True)


def test_cache_mode_writes_strings_to_the_real_key(world):
    assert _out(P.cutmaster_set_cache_mode("smart"))["readback"] == "smart"
    assert world.pm.current.settings_log[-1] == {"perfRenderCacheMode": "smart"}
    with pytest.raises(ValueError):
        P.cutmaster_set_cache_mode("1")


def test_superscale_accepts_auto_and_enhanced(world):
    assert _out(P.cutmaster_set_superscale_settings(0))["verified"]
    out = _out(P.cutmaster_set_superscale_settings(2, sharpness=0.5, noise_reduction=0.25))
    assert out["superScaleSharpnessStrength"] == "0.5"
    assert out["superScaleNoiseReductionStrength"] == "0.25"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 5},
        {"scale": 2, "sharpness": 0.5},
        {"scale": 3, "sharpness": 0.5, "noise_reduction": 0.5},
        {"scale": 2, "sharpness": 1.5, "noise_reduction": 0.5},
    ],
)
def test_superscale_rejects_bad_combinations(world, kwargs):
    with pytest.raises(ValueError):
        P.cutmaster_set_superscale_settings(**kwargs)
    assert world.pm.current.settings_log == []


# --- R-019 folders ----------------------------------------------------------


def test_list_project_folders_handles_strings_and_objects(world, monkeypatch):
    class Folder:
        def GetName(self):
            return "ObjFolder"

    monkeypatch.setattr(world.pm, "GetFolderListInCurrentFolder", lambda: ["Plain", Folder()])
    text = P.cutmaster_list_project_folders()
    assert "  - Plain" in text and "  - ObjFolder" in text


# --- misc -------------------------------------------------------------------


def test_timelines_import_is_used():
    assert FakeTimeline().GetName() == "T1"


def test_a_df_rate_that_leaves_drop_frame_off_is_reported(world):
    # Measured on 21.2.1.7: '23.976 DF' and '24 DF' are accepted but drop frame stays '0'.
    out = _out(P.cutmaster_set_timeline_format(1920, 1080, "23.976 DF"))
    assert "left drop frame off" in out["note"]
