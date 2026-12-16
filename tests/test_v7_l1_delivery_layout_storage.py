"""L1 Phase 2 repair: workflows/delivery.py, tools/layout.py, tools/media_storage.py (V1)."""

from __future__ import annotations

import json
import os

import pytest
from tests._l1_fakes import FakeProject, FakeResolve, FakeTimeline, install

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveBusy,
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
)
from cutmaster_ai.tools import layout as _layout
from cutmaster_ai.tools import media_storage as _storage
from cutmaster_ai.tools import render as _render
from cutmaster_ai.workflows import delivery as _delivery


class _Raw:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        obj = getattr(self._module, name)
        return getattr(obj, "__wrapped__", obj)


D, L, S = _Raw(_delivery), _Raw(_layout), _Raw(_storage)


@pytest.fixture
def world(monkeypatch):
    resolve = FakeResolve()
    install(monkeypatch, resolve, _render, _delivery, _layout, _storage)
    return resolve


@pytest.fixture
def project(world):
    return world.pm.current


def _out(text):
    return json.loads(text)


# --- delivery: quick_deliver ------------------------------------------------


def test_quick_deliver_pins_everything_and_restores_the_users_state(world, project, tmp_path):
    other = FakeTimeline("Other", "tl-2")
    project.timelines.append(other)
    project.mode = 0
    out = _out(D.cutmaster_quick_deliver("h264", str(tmp_path), "cut", "1280x720"))
    assert out["state"] == "rendering" and out["job_id"] == "job-1"
    assert out["output_dir"] == str(tmp_path) and out["expected_file"] == str(tmp_path / "cut.mp4")
    assert out["timeline"] == "T1" and out["next"] == "cutmaster_wait_for_render"
    assert project.started == ["job-1"]
    entry = project.jobs[0]
    assert entry["RenderMode"] == "Single clip" and (
        entry["FormatWidth"],
        entry["FormatHeight"],
    ) == (1280, 720)
    assert project.render_settings["FormatWidth"] == 1280 and isinstance(
        project.render_settings["FormatHeight"], int
    )
    assert (
        project.render_settings["ExportVideo"] is True
        and project.render_settings["SelectAllFrames"] is True
    )
    assert all(len(call) == 1 for call in project.render_log)
    assert world.page == "edit" and project.mode == 0 and project.current_timeline.name == "T1"


def test_quick_deliver_can_target_another_timeline_and_puts_the_current_one_back(
    world, project, tmp_path
):
    project.timelines.append(FakeTimeline("Other", "tl-2"))
    out = _out(D.cutmaster_quick_deliver("h264", str(tmp_path), timeline="Other"))
    assert out["timeline"] == "Other" and project.jobs[0]["TimelineName"] == "Other"
    assert project.current_timeline.name == "T1"
    project.rendering = False
    with pytest.raises(AddressNotFound):
        D.cutmaster_quick_deliver("h264", str(tmp_path), timeline="Nope")


def test_quick_deliver_a_named_preset_is_not_forced_to_export_video_and_audio(
    world, project, tmp_path
):
    D.cutmaster_quick_deliver("Preset A", str(tmp_path))
    assert (
        "ExportVideo" not in project.render_settings
        and "ExportAudio" not in project.render_settings
    )
    assert project.render_settings["CustomName"] == "T1"


def test_quick_deliver_refusals_queue_nothing(world, project, tmp_path):
    with pytest.raises(AddressNotFound, match="Built-in"):
        D.cutmaster_quick_deliver("nonsense", str(tmp_path))
    with pytest.raises(InvalidAddress, match="rejected"):
        D.cutmaster_quick_deliver("dnxhd", str(tmp_path))
    with pytest.raises(ValueError, match="1920x1080"):
        D.cutmaster_quick_deliver("h264", str(tmp_path), resolution="big")
    assert project.jobs == [] and world.page == "edit"
    project.rendering = True
    with pytest.raises(ResolveBusy):
        D.cutmaster_quick_deliver("h264", str(tmp_path))


def test_quick_deliver_aborts_when_a_render_setting_is_refused(world, project, tmp_path):
    project.render_refuse.add("FormatWidth")
    with pytest.raises(WriteNotApplied, match="FormatWidth"):
        D.cutmaster_quick_deliver("h264", str(tmp_path), resolution="1280x720")
    assert project.jobs == [] and world.page == "edit"


def test_quick_deliver_stops_when_render_mode_does_not_take_and_restores_it(
    world, project, tmp_path, monkeypatch
):
    monkeypatch.setattr(project, "SetCurrentRenderMode", lambda m: True)  # lies
    with pytest.raises(WriteNotApplied, match="Single clip"):
        D.cutmaster_quick_deliver("h264", str(tmp_path))
    assert project.jobs == []


def test_quick_deliver_deletes_a_job_whose_entry_disagrees(world, project, tmp_path, monkeypatch):
    real = project.AddRenderJob

    def add():
        job_id = real()
        project.jobs[-1]["TargetDir"] = "/somewhere/else"
        return job_id

    monkeypatch.setattr(project, "AddRenderJob", add)
    with pytest.raises(WriteNotApplied, match="TargetDir"):
        D.cutmaster_quick_deliver("h264", str(tmp_path))
    assert project.jobs == []


def test_quick_deliver_with_no_timeline_raises(world, project, tmp_path):
    project.current_timeline = None
    with pytest.raises(TimelineNotFound):
        D.cutmaster_quick_deliver("h264", str(tmp_path))


# --- delivery: batch_deliver ------------------------------------------------


def test_batch_deliver_queues_each_preset_with_its_own_format_and_folder(world, project, tmp_path):
    out = _out(D.cutmaster_batch_deliver(["h264", "prores422hq", "bogus"], str(tmp_path)))
    assert out["jobs_queued"] == 2 and len(out["errors"]) == 1 and "bogus" in out["errors"][0]
    dirs = [j["output_dir"] for j in out["jobs"]]
    assert dirs == [str(tmp_path / "h264"), str(tmp_path / "prores422hq")]
    assert [j["TargetDir"] for j in project.jobs] == dirs
    assert out["jobs"][1]["expected_file"].endswith(".mov")
    assert project.started == ["job-1", "job-2"] and world.page == "edit"
    assert all(j["state"] == "rendering" for j in out["jobs"])


def test_batch_deliver_with_nothing_queued_does_not_start(world, project, tmp_path):
    out = _out(D.cutmaster_batch_deliver(["bogus"], str(tmp_path)))
    assert out["jobs_queued"] == 0 and not hasattr(project, "started")


def test_batch_deliver_preset_names_become_safe_folder_names(world, project, tmp_path):
    out = _out(D.cutmaster_batch_deliver(["Preset A"], str(tmp_path)))
    assert out["jobs"][0]["output_dir"] == str(tmp_path / "preset_a")


# --- delivery: render_status ------------------------------------------------


def test_render_status_reports_state_error_output_and_workstation(world, project):
    project.render_settings.update({"TargetDir": "/out", "CustomName": "a"})
    a, b, c = (project.AddRenderJob() for _ in range(3))
    project.statuses[a] = {"JobStatus": "Concluso", "CompletionPercentage": 100}
    project.statuses[b] = {
        "JobStatus": "Failed",
        "CompletionPercentage": 40,
        "Error": "no disk",
        "EstimatedTimeRemainingInMs": 5,
    }
    project.statuses[c] = {}
    project.jobs[0]["RemoteWorkstation"] = "*"
    out = _out(D.cutmaster_render_status())
    by = {j["job_id"]: j for j in out["jobs"]}
    assert by[a]["state"] == "completed" and by[a]["remote_workstation"] == "*"
    assert (
        by[a]["output_file"] == os.path.join("/out", "a.mp4") and by[a]["job_status"] == "Concluso"
    )
    assert (
        by[b]["state"] == "failed" and by[b]["error"] == "no disk" and by[b]["time_remaining"] == 5
    )
    assert "status_error" in by[c] and "state" not in by[c]


# --- layout -----------------------------------------------------------------


def test_save_layout_preset_refuses_an_existing_name_without_calling_resolve(world, monkeypatch):
    monkeypatch.setattr(world, "SaveLayoutPreset", lambda n: pytest.fail("must not be called"))
    with pytest.raises(ResolveError, match="cutmaster_update_layout_preset"):
        L.cutmaster_save_layout_preset("Mine")


def test_save_layout_preset_reads_the_name_back_and_hints_on_old_builds(world, monkeypatch):
    assert "saved" in L.cutmaster_save_layout_preset("Fresh") and "Fresh" in world.layout_presets
    monkeypatch.setattr(_layout, "api_has", lambda obj, name: False)
    with pytest.raises(WriteNotApplied, match="false can mean the name already exists"):
        L.cutmaster_save_layout_preset("Mine")


def test_layout_delete_update_load_check_the_list(world):
    with pytest.raises(AddressNotFound):
        L.cutmaster_update_layout_preset("Ghost")
    with pytest.raises(AddressNotFound):
        L.cutmaster_load_layout_preset("Ghost")
    assert "deleted" in L.cutmaster_delete_layout_preset("Mine") and world.layout_presets == []


def test_layout_export_is_the_exact_file_and_the_parent_must_exist(world, tmp_path):
    out = _out(L.cutmaster_export_layout_preset("Mine", str(tmp_path / "mine.layout")))
    assert out["export_file"] == str(tmp_path / "mine.layout")
    with pytest.raises(AddressNotFound):
        L.cutmaster_export_layout_preset("Mine", str(tmp_path / "nope" / "mine.layout"))


def test_burn_in_export_is_a_folder_and_reports_the_real_file(world, tmp_path):
    out = _out(L.cutmaster_export_burn_in_preset("Burn", str(tmp_path / "x" / "burn.xml")))
    assert out["export_file"] == str(tmp_path / "x" / "Burn.xml") and "folder" in out["message"]


def test_layout_and_burn_in_imports_need_an_existing_file(world, tmp_path):
    with pytest.raises(AddressNotFound):
        L.cutmaster_import_layout_preset(str(tmp_path / "x.layout"))
    with pytest.raises(AddressNotFound):
        L.cutmaster_import_burn_in_preset(str(tmp_path / "x.xml"))


def test_keyframe_modes_accept_only_the_documented_three_and_treat_false_as_success(world):
    with pytest.raises(InvalidAddress, match="All, Color, Sizing"):
        L.cutmaster_set_keyframe_mode("Composite")
    assert "Sizing" in L.cutmaster_set_keyframe_mode("Sizing")
    assert world.keyframe_mode == 2
    assert "Sizing" in L.cutmaster_set_keyframe_mode("sizing")  # same value: Resolve returns False
    assert "Sizing (2)" in L.cutmaster_get_keyframe_mode()


def test_keyframe_getter_uses_the_color_page_before_21_1_2_and_restores_the_page(world):
    world.version = "21.0.4.5"
    world.keyframe_none_off_color = True
    world.keyframe_mode = 1
    assert "Color (1)" in L.cutmaster_get_keyframe_mode()
    assert world.page == "edit"
    world.version = "21.2.1.7"
    with pytest.raises(WriteNotApplied, match="Color page only"):
        L.cutmaster_get_keyframe_mode()


def test_keyframe_mode_numbers_come_from_the_live_handle_when_present(world):
    world.KEYFRAME_MODE_SIZING = 7
    L.cutmaster_set_keyframe_mode("Sizing")
    assert world.keyframe_mode == 7


# --- media storage ----------------------------------------------------------


def test_list_files_pages_and_says_when_more_follow(world):
    out = _out(S.cutmaster_list_files_in_storage("/media", limit=2, offset=1))
    assert (out["total"], out["shown"], out["offset"], out["truncated"]) == (5, 2, 1, True)
    assert out["files"] == ["/media/clip001.mov", "/media/clip002.mov"]
    assert _out(S.cutmaster_list_files_in_storage("/media"))["truncated"] is False
    with pytest.raises(InvalidAddress):
        S.cutmaster_list_files_in_storage("/media", limit=0)


def test_import_paths_use_the_canonical_form_and_report_names_and_folder(world):
    out = _out(S.cutmaster_import_from_storage(paths=["/m/a.mov", "/m/b.mov"]))
    assert world.storage.calls == [[{"media": "/m/a.mov"}, {"media": "/m/b.mov"}]]
    assert out == {"imported": 2, "requested": 2, "folder": "Master", "items": ["a.mov", "b.mov"]}


def test_import_item_infos_pass_frame_ranges_and_warn_on_a_short_count(world):
    out = _out(
        S.cutmaster_import_from_storage(
            item_infos=[
                {"media": "/m/a.mov", "startFrame": 10, "endFrame": 20},
                {"media": "/m/missing.mov"},
            ]
        )
    )
    assert world.storage.calls[0][0] == {"media": "/m/a.mov", "startFrame": 10, "endFrame": 20}
    assert out["imported"] == 1 and "warning" in out


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"paths": ["/a"], "item_infos": [{"media": "/a"}]},
        {"item_infos": [{"startFrame": 1}]},
        {"item_infos": [{"media": "/a", "startFrame": 9, "endFrame": 3}]},
        {"item_infos": [{"media": "/a", "startFrame": "1"}]},
        {"item_infos": [{"media": "/a", "bogus": 1}]},
    ],
)
def test_import_validates_before_calling_resolve(world, kwargs):
    with pytest.raises(InvalidAddress):
        S.cutmaster_import_from_storage(**kwargs)
    assert world.storage.calls == []


def test_import_that_creates_nothing_raises(world):
    with pytest.raises(WriteNotApplied):
        S.cutmaster_import_from_storage(paths=["/m/missing.mov"])


def test_reveal_failure_is_an_error(world):
    world.storage.revealed = False
    with pytest.raises(WriteNotApplied):
        S.cutmaster_reveal_in_storage("/m")


def test_unused_project_import():
    assert FakeProject is not None
