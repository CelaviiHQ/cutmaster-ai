"""L1 Phase 3 (parity): the L1-P-* tools, V1 against the stateful fake Resolve."""

from __future__ import annotations

import json
import os

import pytest
from tests._l1_fakes import FakeProject, FakeResolve, install
from tests.resolve_fakes import FakeClip

from cutmaster_ai import safety
from cutmaster_ai.errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveBusy,
    ResolveError,
    ResolveVersionTooOld,
    TimelineNotFound,
    WriteNotApplied,
)
from cutmaster_ai.safety import classes
from cutmaster_ai.tools import layout as _layout
from cutmaster_ai.tools import media_storage as _storage
from cutmaster_ai.tools import project as _project
from cutmaster_ai.tools import render as _render


class _Raw:
    """A module with each tool unwrapped, so a typed error is raised, not turned into text."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        obj = getattr(self._module, name)
        return getattr(obj, "__wrapped__", obj)


P, R, L, S = _Raw(_project), _Raw(_render), _Raw(_layout), _Raw(_storage)


@pytest.fixture
def world(monkeypatch):
    resolve = FakeResolve()
    install(monkeypatch, resolve, _project, _render, _layout, _storage)
    monkeypatch.setattr(_render, "_last_target_dir", None)
    monkeypatch.setattr(_render, "_WATCH", _render.RenderWatch())
    return resolve


@pytest.fixture
def project(world):
    return world.pm.current


def _out(text):
    return json.loads(text)


def _remove_method(monkeypatch, cls, name):
    """Make ``api_has`` false for a method the fake defines (an older build)."""
    monkeypatch.setattr(cls, name, None)


# --- L1-P-001 export_current_frame ------------------------------------------


def _fake_export(monkeypatch, tmp_path, **extra):
    calls = []

    def export(output_dir="", format="jpg", **kw):
        calls.append((output_dir, format, kw))
        path = tmp_path / f"frame.{format}"
        path.write_bytes(b"x" * 10)
        return {
            "path": str(path),
            "format": format,
            "route": "export_frame",
            "timecode": "01:00:00:00",
            "width": 1920,
            "height": 1080,
            "base64": "AAAA",  # must never reach the caller
            **extra,
        }

    monkeypatch.setattr(_project._media, "export_current_frame", export)
    return calls


def test_export_frame_passes_arguments_and_returns_no_base64(world, monkeypatch, tmp_path):
    calls = _fake_export(monkeypatch, tmp_path)
    out = _out(P.cutmaster_export_current_frame(str(tmp_path), "png"))
    assert calls == [(str(tmp_path), "png", {"frame": None})]
    assert out["size_bytes"] == 10 and out["page"] == "edit"
    assert out["width"] == 1920 and out["format"] == "png"
    assert "base64" not in out


def test_export_frame_with_timecode_passes_the_absolute_frame(world, monkeypatch, tmp_path):
    calls = _fake_export(monkeypatch, tmp_path)
    P.cutmaster_export_current_frame(str(tmp_path), "jpg", "01:00:01:12")
    assert calls[0][2] == {"frame": 86400 + 24 + 12}


def test_export_frame_bad_timecode_and_no_timeline(world, monkeypatch, tmp_path):
    _fake_export(monkeypatch, tmp_path)
    with pytest.raises(InvalidAddress):
        P.cutmaster_export_current_frame(str(tmp_path), "jpg", "not a timecode")
    world.pm.current.current_timeline = None
    with pytest.raises(TimelineNotFound):
        P.cutmaster_export_current_frame(str(tmp_path), "jpg", "01:00:00:00")


def test_export_frame_errors_from_the_helper_pass_through(world, monkeypatch):
    def boom(*a, **k):
        raise ResolveError("export failed", code="FRAME_EXPORT")

    monkeypatch.setattr(_project._media, "export_current_frame", boom)
    with pytest.raises(ResolveError):
        P.cutmaster_export_current_frame()


# --- L1-P-002 / P-003 folders and attributes --------------------------------


@pytest.mark.parametrize(
    ("raw", "name", "root"),
    [("", "", True), ("Ads", "Ads", False), ("Root Folder", "Root Folder", True), (None, "", True)],
)
def test_current_folder_normalises_strings(world, raw, name, root):
    world.pm.folder = raw
    assert _out(P.cutmaster_get_current_project_folder()) == {"name": name, "is_root": root}


def test_current_folder_normalises_a_folder_object(world):
    class Folder:
        def GetName(self):
            return "Shoots"

    world.pm.folder = Folder()
    assert _out(P.cutmaster_get_current_project_folder()) == {"name": "Shoots", "is_root": False}


def test_project_attributes_are_listed_and_gated(world, monkeypatch):
    out = _out(P.cutmaster_list_project_attributes())
    assert set(out) == {"Main", "Other"}
    assert out["Main"]["liveCollaborationMode"] == "single_user"
    _remove_method(monkeypatch, type(world.pm), "GetProjectAttributesInCurrentFolder")
    with pytest.raises(ResolveVersionTooOld):
        P.cutmaster_list_project_attributes()


# --- L1-P-004 rename ---------------------------------------------------------


def test_rename_reads_the_name_back(world):
    out = _out(P.cutmaster_rename_project("Renamed"))
    assert out == {"renamed": True, "old": "Main", "new": "Renamed", "in_folder_list": True}
    assert "Main" not in world.pm.names


def test_rename_refuses_collision_same_name_and_empty(world):
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_rename_project("Other")
    assert exc.value.code == "PROJECT_EXISTS"
    with pytest.raises(InvalidAddress):
        P.cutmaster_rename_project("Main")
    with pytest.raises(InvalidAddress):
        P.cutmaster_rename_project("  ")


def test_rename_refused_by_resolve_says_it_is_not_supported_open(world):
    world.pm.current.set_name_works = False
    with pytest.raises(WriteNotApplied, match="not supported on an open project"):
        P.cutmaster_rename_project("Renamed")
    assert world.pm.current.name == "Main"


# --- L1-P-005 project presets ------------------------------------------------


def test_project_presets_prefer_the_21_1_form_and_fall_back(world, monkeypatch):
    out = _out(P.cutmaster_list_project_presets())
    assert out["source"] == "GetProjectSettingsPresetList"
    assert out["presets"][0] == {"Name": "Current Project", "Width": 1920, "Height": 1080}
    _remove_method(monkeypatch, FakeProject, "GetProjectSettingsPresetList")
    assert _out(P.cutmaster_list_project_presets())["source"] == "GetPresetList"
    _remove_method(monkeypatch, FakeProject, "GetPresetList")
    with pytest.raises(ResolveVersionTooOld):
        P.cutmaster_list_project_presets()


def test_project_presets_wrap_bare_names(world, monkeypatch):
    monkeypatch.setattr(FakeProject, "GetProjectSettingsPresetList", lambda self: ["A", "B"])
    assert _out(P.cutmaster_list_project_presets())["presets"] == [{"Name": "A"}, {"Name": "B"}]


# --- L1-P-006 IntelliSearch reset --------------------------------------------


def test_reset_intellisearch_true_string_false(world, monkeypatch):
    assert _out(P.cutmaster_reset_intellisearch_analysis()) == {"reset": True}
    world.pm.current.intellisearch_returns = "AI IntelliSearch package is not installed"
    with pytest.raises(WriteNotApplied, match="not installed"):
        P.cutmaster_reset_intellisearch_analysis()
    world.pm.current.intellisearch_returns = False
    with pytest.raises(WriteNotApplied):
        P.cutmaster_reset_intellisearch_analysis()
    _remove_method(monkeypatch, FakeProject, "ResetIntellisearchAnalysis")
    with pytest.raises(ResolveVersionTooOld):
        P.cutmaster_reset_intellisearch_analysis()


# --- L1-P-007 version support -----------------------------------------------


def test_version_support_answers_from_the_ledger_for_another_build(world):
    old = _out(P.cutmaster_check_version_support("Project.UpdateRenderPreset", "21.0.0"))
    assert old["build"] == "21.0.0"
    assert old["results"][0]["verdict"] == "unavailable" and old["results"][0]["floor"] == "21.1"
    new = _out(P.cutmaster_check_version_support("Project.UpdateRenderPreset", "21.2.1"))
    assert new["results"][0]["verdict"] == "available"


def test_version_support_never_guesses(world):
    out = _out(P.cutmaster_check_version_support("Project.NoSuchThing", "21.0.0"))
    assert out["results"][0]["verdict"] == "unknown"


def test_version_support_bare_name_and_tool_name(world):
    bare = _out(P.cutmaster_check_version_support("UpdateRenderPreset", "21.0.0"))
    assert bare["results"][0]["symbol"] == "Project.UpdateRenderPreset"
    tool = _out(P.cutmaster_check_version_support("cutmaster_get_cdl", "19.1.3"))
    assert [r["symbol"] for r in tool["results"]] == ["TimelineItem.GetCDL"]
    assert tool["results"][0]["verdict"] == "unavailable"
    none = _out(P.cutmaster_check_version_support("cutmaster_list_projects", "19.1.3"))
    assert none["results"] == [] and "note" in none


def test_version_support_without_a_symbol_lists_what_is_unavailable(world):
    out = _out(P.cutmaster_check_version_support("", "19.1.3"))
    symbols = {r["symbol"] for r in out["unavailable"]}
    assert "Project.UpdateRenderPreset" in symbols and out["checked"] > 50
    assert all(r["verdict"] == "unavailable" for r in out["unavailable"])


# --- L1-P-008 runtime status ------------------------------------------------


def test_runtime_status_reports_every_field(world):
    out = _out(P.cutmaster_runtime_status())
    assert out["connected"] is True and out["edition"] == "Studio"
    assert out["version"] == "21.2.1.7" and out["version_fields"][:3] == [21, 2, 1]
    assert out["library"]["ProjectLibraryName"] == "Local Database"
    assert out["wedged"] is False
    assert out["project"] == "Main" and out["page"] == "edit" and out["rendering"] is False
    assert "errors" not in out


def test_runtime_status_flags_no_library_as_wedged(world):
    world.pm.GetCurrentProjectLibrary = lambda: None
    out = _out(P.cutmaster_runtime_status())
    assert out["library"] is None and out["wedged"] is True and "remedy" in out


def test_runtime_status_one_failing_field_does_not_hide_the_others(world):
    def boom():
        raise RuntimeError("page unreadable")

    world.GetCurrentPage = boom
    out = _out(P.cutmaster_runtime_status())
    assert out["page"] is None and "page" in out["errors"]
    assert out["project"] == "Main" and out["version"] == "21.2.1.7"


def test_runtime_status_when_resolve_is_unreachable(monkeypatch):
    monkeypatch.setattr(_project, "get_resolve", lambda: None)
    out = _out(P.cutmaster_runtime_status())
    assert out["connected"] is False


# --- L1-P-025 to P-027 Extras packages --------------------------------------


def test_extras_list_has_the_documented_fields(world):
    rows = _out(P.cutmaster_list_extras_packages())
    assert [r["name"] for r in rows] == ["AI Slate ID", "AI Speech Generator"]
    assert set(rows[0]) == {
        "name",
        "description",
        "status",
        "progress",
        "downloadSize",
        "installedSize",
    }


def test_extras_list_is_gated(world, monkeypatch):
    _remove_method(monkeypatch, FakeResolve, "GetExtrasPackages")
    with pytest.raises(ResolveVersionTooOld):
        P.cutmaster_list_extras_packages()


def test_install_needs_confirm_and_states_the_size(world):
    with pytest.raises(ConfirmationRequired, match="5.6 GB"):
        P.cutmaster_install_extras_package("AI Slate ID")
    assert world.extras[0]["status"] == "notInstalled"


def test_install_queues_and_does_not_wait(world):
    out = _out(P.cutmaster_install_extras_package("ai slate id", confirm=True))
    assert out["queued"] is True and out["status"] == "downloading"
    assert out["next"] == "cutmaster_list_extras_packages"


def test_install_refuses_unknown_and_already_installed(world):
    with pytest.raises(AddressNotFound):
        P.cutmaster_install_extras_package("Nope", confirm=True)
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_install_extras_package("AI Speech Generator", confirm=True)
    assert exc.value.code == "PACKAGE_NOT_INSTALLABLE"


def test_uninstall_needs_confirm_and_refuses_what_is_not_installed(world):
    with pytest.raises(ConfirmationRequired):
        P.cutmaster_uninstall_extras_package("AI Speech Generator")
    with pytest.raises(ResolveError) as exc:
        P.cutmaster_uninstall_extras_package("AI Slate ID", confirm=True)
    assert exc.value.code == "PACKAGE_NOT_INSTALLED"
    out = _out(P.cutmaster_uninstall_extras_package("AI Speech Generator", confirm=True))
    assert out["status"] == "notInstalled"


# --- L1-P-009 / P-010 render mode -------------------------------------------


def test_render_mode_get_and_set_restore_the_page(world):
    assert _out(R.cutmaster_get_render_mode()) == {"mode": 0, "name": "Individual clips"}
    assert world.page == "edit"
    assert _out(R.cutmaster_set_render_mode("single")) == {"mode": 1, "name": "Single clip"}
    assert _out(R.cutmaster_set_render_mode(0))["mode"] == 0
    assert _out(R.cutmaster_set_render_mode("Single Clip"))["mode"] == 1
    assert world.page == "edit"


@pytest.mark.parametrize("bad", ["fast", 2, True, None, "-1"])
def test_render_mode_refuses_unknown_values(world, bad):
    with pytest.raises(InvalidAddress):
        R.cutmaster_set_render_mode(bad)


def test_render_mode_readback_mismatch_raises(world, monkeypatch):
    monkeypatch.setattr(FakeProject, "SetCurrentRenderMode", lambda self, mode: True)
    with pytest.raises(WriteNotApplied):
        R.cutmaster_set_render_mode("single")


# --- L1-P-011 to P-014 presets ---------------------------------------------


def test_delete_render_preset_confirms_it_is_gone(world):
    project = world.pm.current
    project.presets.append("Throwaway")
    assert _out(R.cutmaster_delete_render_preset("Throwaway")) == {
        "deleted": True,
        "name": "Throwaway",
    }
    assert "Throwaway" not in project.presets


def test_delete_render_preset_refuses_unknown_and_reports_a_stuck_one(world, monkeypatch):
    with pytest.raises(AddressNotFound):
        R.cutmaster_delete_render_preset("Nope")
    monkeypatch.setattr(FakeProject, "DeleteRenderPreset", lambda self, name: True)
    with pytest.raises(WriteNotApplied):
        R.cutmaster_delete_render_preset("Preset A")


def test_update_render_preset(world, monkeypatch):
    assert _out(R.cutmaster_update_render_preset("Preset A"))["updated"] is True
    assert world.pm.current.updated == ["Preset A"]
    with pytest.raises(AddressNotFound):
        R.cutmaster_update_render_preset("Nope")
    _remove_method(monkeypatch, FakeProject, "UpdateRenderPreset")
    with pytest.raises(ResolveVersionTooOld):
        R.cutmaster_update_render_preset("Preset A")


def test_update_render_preset_false_return_raises(world, monkeypatch):
    monkeypatch.setattr(FakeProject, "UpdateRenderPreset", lambda self, name: False)
    with pytest.raises(WriteNotApplied):
        R.cutmaster_update_render_preset("Preset A")


def test_quick_export_toggle_reports_what_the_list_shows(world, monkeypatch):
    project = world.pm.current
    out = _out(R.cutmaster_set_quick_export_enabled("Preset A", False))
    assert out["verified"] is True and out["listed_in_quick_export"] is False
    out = _out(R.cutmaster_set_quick_export_enabled("Preset A", True))
    assert out["requested"] is True and out["verified"] is True
    assert _out(R.cutmaster_get_quick_export_presets()) == ["Preset A"]
    # 21.2.1.7: a True return that never shows in the list is reported as unverified
    project.quick_export_works = False
    out = _out(R.cutmaster_set_quick_export_enabled("Preset A", False))
    assert out["returned"] is True and out["verified"] is False


def test_quick_export_toggle_refusals(world, monkeypatch):
    with pytest.raises(AddressNotFound):
        R.cutmaster_set_quick_export_enabled("Nope", True)
    monkeypatch.setattr(
        FakeProject, "SetQuickExportEnabledForRenderPreset", lambda self, name, enabled: False
    )
    with pytest.raises(WriteNotApplied, match="built-in"):
        R.cutmaster_set_quick_export_enabled("Preset A", True)
    _remove_method(monkeypatch, FakeProject, "SetQuickExportEnabledForRenderPreset")
    with pytest.raises(ResolveVersionTooOld):
        R.cutmaster_set_quick_export_enabled("Preset A", True)


# --- L1-P-015 / P-016 audio formats -----------------------------------------


def test_audio_formats_and_codecs(world, monkeypatch):
    assert _out(R.cutmaster_get_audio_render_formats()) == {"Wave": "wav", "MP3": "mp3"}
    by_label = _out(R.cutmaster_get_audio_render_codecs("Wave"))
    by_id = _out(R.cutmaster_get_audio_render_codecs("WAV"))
    assert by_label == by_id == {"format": "wav", "codecs": {"Linear PCM": "lpcm"}}
    assert _out(R.cutmaster_get_audio_render_codecs("mp3"))["codecs"] == {}
    with pytest.raises(AddressNotFound, match="Wave"):
        R.cutmaster_get_audio_render_codecs("flac")
    _remove_method(monkeypatch, FakeProject, "GetAudioRenderFormats")
    with pytest.raises(ResolveVersionTooOld):
        R.cutmaster_get_audio_render_formats()


# --- L1-P-017 render progress -----------------------------------------------


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def _watch(clock):
    return _render.RenderWatch(clock=clock, sleep=clock.sleep)


def _queue(project, tmp_path, pct=10, error=""):
    project.render_settings["TargetDir"] = str(tmp_path)
    job_id = project.AddRenderJob()
    project.rendering = True
    project.statuses[job_id] = {"JobStatus": "Rendering", "CompletionPercentage": pct}
    if error:
        project.statuses[job_id]["Error"] = error
    return job_id


def test_watch_reports_not_rendering_and_missing_jobs(world, tmp_path):
    project = world.pm.current
    clock = Clock()
    watch = _watch(clock)
    assert watch.check(project, "k")["state"] == "not_rendering"
    assert watch.check(project, "k", job_id="ghost")["state"] == "job_not_found"


def test_watch_moves_from_quiet_to_stalled_and_back_to_progressing(world, tmp_path):
    project = world.pm.current
    job_id = _queue(project, tmp_path)
    clock = Clock()
    watch = _watch(clock)
    assert watch.check(project, "k")["state"] == "quiet"  # first sight
    clock.t += 30
    out = watch.check(project, "k", stall_seconds=120)
    assert out["state"] == "quiet" and out["seconds_without_progress"] == 30.0
    clock.t += 95
    assert watch.check(project, "k", stall_seconds=120)["state"] == "stalled"
    project.statuses[job_id]["CompletionPercentage"] = 11
    assert watch.check(project, "k", stall_seconds=120)["state"] == "progressing"
    (tmp_path / "frame.mov").write_bytes(b"x" * 100)  # a file change counts as movement
    clock.t += 40
    assert watch.check(project, "k", stall_seconds=120)["state"] == "progressing"
    assert watch.check(project, "k", stall_seconds=120)["state"] == "quiet"


def test_watch_job_states_use_percentage_and_error_never_the_status_text(world, tmp_path):
    project = world.pm.current
    job_id = _queue(project, tmp_path, pct=100)
    project.statuses[job_id]["JobStatus"] = "Concluso"  # localised
    watch = _watch(Clock())
    out = watch.check(project, "k", job_id=job_id)
    assert out["state"] == "completed" and out["jobs"][0]["state"] == "completed"
    project.statuses[job_id] = {"JobStatus": "x", "CompletionPercentage": 40, "Error": "disk full"}
    out = _watch(Clock()).check(project, "k", job_id=job_id)
    assert out["state"] == "failed" and out["jobs"][0]["error"] == "disk full"


def test_watch_waits_inside_the_call_while_quiet(world, tmp_path):
    project = world.pm.current
    job_id = _queue(project, tmp_path)
    clock = Clock()
    watch = _watch(clock)
    start = clock.t
    out = watch.check(project, "k", wait_seconds=5)
    assert out["state"] == "quiet" and clock.t - start >= 5

    def bump(seconds):
        clock.t += seconds
        project.statuses[job_id]["CompletionPercentage"] += 1

    watch._sleep = bump
    assert watch.check(project, "k", wait_seconds=5)["state"] == "progressing"


def test_watch_changing_the_key_starts_a_new_watch(world, tmp_path):
    project = world.pm.current
    _queue(project, tmp_path)
    clock = Clock()
    watch = _watch(clock)
    watch.check(project, "a")
    clock.t += 500
    assert watch.check(project, "b")["state"] == "quiet"  # "a"'s age does not carry over
    clock.t += 500
    assert watch.check(project, "b")["state"] == "stalled"


def test_watch_ignores_a_folder_this_machine_cannot_read(world, tmp_path):
    project = world.pm.current
    job_id = _queue(project, tmp_path)
    project.jobs[0]["TargetDir"] = "/nonexistent/remote/share"
    project.jobs[0]["RemoteWorkstation"] = "render-box"
    out = _watch(Clock()).check(project, "k", job_id=job_id)
    assert out["jobs"][0]["output_folder_bytes"] is None


def test_check_render_progress_tool_clamps_its_arguments(world, tmp_path, monkeypatch):
    seen = {}

    class Spy:
        def check(self, project, key, **kw):
            seen.update(kw)
            return {"state": "stalled", "jobs": []}

    monkeypatch.setattr(_render, "_WATCH", Spy())
    out = _out(R.cutmaster_check_render_progress("", wait_seconds=999, stall_seconds=1))
    assert seen["wait_seconds"] == 30.0 and seen["stall_seconds"] == 10.0
    assert out["state"] == "stalled" and "guidance" in out
    with pytest.raises(ValueError, match="index"):
        R.cutmaster_check_render_progress("1")


def test_output_signature_caps_and_reads_sizes(tmp_path):
    (tmp_path / "a.mov").write_bytes(b"x" * 10)
    (tmp_path / "b.mov").write_bytes(b"x" * 5)
    sig = _render._output_signature({"TargetDir": str(tmp_path)})
    assert sig is not None and sig[1] == 15
    assert _render._output_signature({"TargetDir": ""}) is None
    assert _render._output_signature({"TargetDir": str(tmp_path / "nope")}) is None


# --- L1-P-018 verify output --------------------------------------------------


def _completed_job(project, tmp_path, name="out.mp4", content=b"x" * 400_000, **entry):
    project.render_settings["TargetDir"] = str(tmp_path)
    job_id = project.AddRenderJob()
    project.jobs[0].update(
        {"OutputFilename": name, "FrameRate": "24", "MarkIn": 86400, "MarkOut": 86447, **entry}
    )
    project.statuses[job_id] = {"JobStatus": "Complete", "CompletionPercentage": 100}
    if content is not None:
        (tmp_path / name).write_bytes(content)
    return job_id


def _probe(monkeypatch, *, duration=2.0, kinds=("video", "audio")):
    streams = [{"codec_type": k, "codec_name": "x", "width": 1920, "height": 1080} for k in kinds]
    monkeypatch.setattr(
        _render,
        "_ffprobe",
        lambda path: ({"streams": streams, "format": {"duration": duration}}, None),
    )


def test_verify_accepts_a_good_render(world, tmp_path, monkeypatch):
    job_id = _completed_job(world.pm.current, tmp_path)
    _probe(monkeypatch)
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is True and out["problems"] == []
    assert out["file"] == str(tmp_path / "out.mp4") and out["size"] == 400_000
    assert out["duration"] == 2.0 and len(out["streams"]) == 2


def test_verify_refuses_unfinished_unknown_and_index_ids(world, tmp_path):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path)
    project.statuses[job_id] = {"JobStatus": "Rendering", "CompletionPercentage": 40}
    with pytest.raises(ResolveError) as exc:
        R.cutmaster_verify_render_output(job_id)
    assert exc.value.code == "JOB_NOT_COMPLETED"
    with pytest.raises(AddressNotFound):
        R.cutmaster_verify_render_output("ghost")
    with pytest.raises(ValueError, match="index"):
        R.cutmaster_verify_render_output("3")


def test_verify_flags_missing_and_empty_files(world, tmp_path):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path, content=None)
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False and "not found" in out["problems"][0]
    (tmp_path / "out.mp4").write_bytes(b"")
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False and "empty" in out["problems"][0]


def test_verify_flags_a_render_with_no_video_stream(world, tmp_path, monkeypatch):
    job_id = _completed_job(world.pm.current, tmp_path)
    _probe(monkeypatch, kinds=("audio",))
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False
    assert "no video stream" in out["problems"][0] and "preset" in out["problems"][0]


def test_verify_does_not_flag_missing_video_when_video_was_not_exported(
    world, tmp_path, monkeypatch
):
    job_id = _completed_job(world.pm.current, tmp_path, IsExportVideo=False)
    _probe(monkeypatch, kinds=("audio",))
    assert _out(R.cutmaster_verify_render_output(job_id))["ok"] is True


def test_verify_missing_audio_is_a_problem_unless_the_timeline_has_none(
    world, tmp_path, monkeypatch
):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path)
    _probe(monkeypatch, kinds=("video",))
    timeline = project.current_timeline
    timeline.items = {"video": [(86400, 86448)], "audio": [(86400, 86448)]}
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert "no audio stream" in out["problems"][0]
    timeline.items = {"video": [(86400, 86448)], "audio": []}
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is True and "no audio items" in out["warnings"][0]


def test_verify_flags_duration_mismatch_and_stub_sizes(world, tmp_path, monkeypatch):
    job_id = _completed_job(world.pm.current, tmp_path)
    _probe(monkeypatch, duration=0.04)  # one frame
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False and "duration" in out["problems"][0]
    _probe(monkeypatch, duration=2.0)
    (tmp_path / "out.mp4").write_bytes(b"x" * 1000)  # 500 B/s
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is True and "stub" in out["warnings"][0]
    out = _out(R.cutmaster_verify_render_output(job_id, expected_duration_seconds=10.0))
    assert out["ok"] is False


def test_verify_skips_stream_checks_without_ffprobe(world, tmp_path, monkeypatch):
    job_id = _completed_job(world.pm.current, tmp_path)
    monkeypatch.setattr(_render, "_ffprobe", lambda path: (None, "ffprobe was not found"))
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is True and "skipped" in out["warnings"][0]


def test_verify_flags_a_truncated_file_ffprobe_cannot_open(world, tmp_path, monkeypatch):
    # Measured 21.2.1.7: an mp4 cut to a third of its size (no moov atom) is non-empty and
    # ffprobe fails on it; that is a broken render, not a skipped check.
    job_id = _completed_job(world.pm.current, tmp_path, content=b"x" * 30_000)
    moov = "moov atom not found\nInvalid data found when processing input"
    monkeypatch.setattr(_render, "_ffprobe", lambda path: (None, moov))
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False
    assert "cannot read the output file" in out["problems"][0] and "moov" in out["problems"][0]


def test_verify_catches_content_before_the_timeline_start(world, tmp_path, monkeypatch):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path, MarkIn=86400, MarkOut=86400)
    project.current_timeline.items = {"video": [(86300, 86500)], "audio": []}
    _probe(monkeypatch, duration=0.04)
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False
    assert any("before the timeline start" in p for p in out["problems"])


def test_verify_catches_a_one_frame_range_on_a_longer_timeline(world, tmp_path, monkeypatch):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path, MarkIn=86400, MarkOut=86400)
    project.current_timeline.items = {"video": [(86400, 86500)], "audio": []}
    _probe(monkeypatch, duration=0.04)
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert any("span 1 frame" in p for p in out["problems"])


def test_verify_image_sequence(world, tmp_path):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path, name="shot_000000.dpx", content=None)
    for i in range(48):
        (tmp_path / f"shot_{i:06d}.dpx").write_bytes(b"x" * 100)
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is True and out["frames"] == 48 and out["kind"] == "image_sequence"
    (tmp_path / "shot_000047.dpx").unlink()
    (tmp_path / "shot_000000.dpx").write_bytes(b"")
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False
    assert any("expected 48 frames, found 47" in p for p in out["problems"])
    assert any("first frame" in p for p in out["problems"])


def test_verify_folder_output_and_subtitle_sidecar(world, tmp_path, monkeypatch):
    project = world.pm.current
    job_id = _completed_job(project, tmp_path, name="IMF", content=None)
    (tmp_path / "IMF").mkdir()
    out = _out(R.cutmaster_verify_render_output(job_id))
    assert out["ok"] is False and "empty" in out["problems"][0]
    (tmp_path / "IMF" / "a.mxf").write_bytes(b"x")
    assert _out(R.cutmaster_verify_render_output(job_id))["ok"] is True
    job2 = _completed_job(project, tmp_path)
    _probe(monkeypatch)
    out = _out(R.cutmaster_verify_render_output(job2, expect_subtitle_sidecar=True))
    assert any("sidecar" in p for p in out["problems"])
    (tmp_path / "out.srt").write_text("1")
    assert _out(R.cutmaster_verify_render_output(job2, expect_subtitle_sidecar=True))["ok"] is True


def test_locate_output_falls_back_to_the_custom_name(tmp_path):
    (tmp_path / "Ad_v2.mov").write_bytes(b"x")
    entry = {"TargetDir": str(tmp_path), "OutputFilename": "gone.mov", "CustomName": "Ad_v2"}
    assert _render._locate_output(entry) == str(tmp_path / "Ad_v2.mov")
    assert _render._locate_output({"TargetDir": ""}) is None


# --- L1-P-028 / P-029 workstations -----------------------------------------


def test_list_workstations_and_a_jobs_assignment(world, tmp_path):
    project = world.pm.current
    assert _out(R.cutmaster_list_render_workstations()) == {"workstations": []}
    project.render_settings["TargetDir"] = str(tmp_path)
    job_id = project.AddRenderJob()
    world.page = "edit"
    out = _out(R.cutmaster_list_render_workstations(job_id))
    assert out["job_id"] == job_id and out["workstation"] == ""
    assert world.page == "edit"
    with pytest.raises(AddressNotFound):
        R.cutmaster_list_render_workstations("ghost")


def test_workstations_are_gated(world, monkeypatch):
    _remove_method(monkeypatch, FakeProject, "GetRemoteRenderingWorkstations")
    with pytest.raises(ResolveVersionTooOld):
        R.cutmaster_list_render_workstations()
    _remove_method(monkeypatch, FakeProject, "SetRenderJobRemoteWorkstation")
    with pytest.raises(ResolveVersionTooOld):
        R.cutmaster_set_render_job_workstation("job-1", "")


def test_set_workstation_round_trip_and_page(world, tmp_path):
    project = world.pm.current
    project.workstations = ["render-box"]
    project.render_settings["TargetDir"] = str(tmp_path)
    job_id = project.AddRenderJob()
    world.page = "edit"
    for value in ("*", "render-box", ""):
        out = _out(R.cutmaster_set_render_job_workstation(job_id, value))
        assert out == {"job_id": job_id, "requested": value, "workstation": value}
    assert world.page == "edit"


def test_set_workstation_refusals(world, tmp_path):
    project = world.pm.current
    project.render_settings["TargetDir"] = str(tmp_path)
    job_id = project.AddRenderJob()
    with pytest.raises(AddressNotFound, match="render-box"):
        R.cutmaster_set_render_job_workstation(job_id, "render-box")
    with pytest.raises(AddressNotFound):
        R.cutmaster_set_render_job_workstation("ghost", "")
    with pytest.raises(InvalidAddress):
        R.cutmaster_set_render_job_workstation(job_id, None)
    project.statuses[job_id] = {"JobStatus": "Rendering", "CompletionPercentage": 30}
    with pytest.raises(ResolveBusy):
        R.cutmaster_set_render_job_workstation(job_id, "")
    assert job_id not in project.job_workstations


def test_set_workstation_readback_mismatch_raises(world, tmp_path, monkeypatch):
    project = world.pm.current
    project.render_settings["TargetDir"] = str(tmp_path)
    job_id = project.AddRenderJob()
    monkeypatch.setattr(FakeProject, "SetRenderJobRemoteWorkstation", lambda self, j, w: True)
    with pytest.raises(WriteNotApplied):
        R.cutmaster_set_render_job_workstation(job_id, "*")


# --- L1-P-019 to P-022 layout and burn-in -----------------------------------


def test_burn_in_list_load_and_delete(world, monkeypatch):
    assert _out(L.cutmaster_list_burn_in_presets()) == ["Burn A"]
    out = _out(L.cutmaster_load_burn_in_preset("Burn A"))
    assert out["loaded"] is True and out["validated_against_list"] is True
    assert out["verified"] is False and world.pm.current.loaded_burn_in == "Burn A"
    with pytest.raises(AddressNotFound):
        L.cutmaster_load_burn_in_preset("Nope")
    assert world.pm.current.loaded_burn_in == "Burn A"
    assert _out(L.cutmaster_delete_burn_in_preset("Burn A")) == {"deleted": True, "name": "Burn A"}
    assert world.burn_in_presets == []
    with pytest.raises(AddressNotFound):
        L.cutmaster_delete_burn_in_preset("Burn A")


def test_burn_in_load_without_a_list_is_not_validated(world, monkeypatch):
    _remove_method(monkeypatch, FakeResolve, "GetBurnInPresetList")
    out = _out(L.cutmaster_load_burn_in_preset("Anything"))
    assert out["validated_against_list"] is False
    with pytest.raises(ResolveVersionTooOld):
        L.cutmaster_list_burn_in_presets()


def test_burn_in_load_false_return_raises(world, monkeypatch):
    monkeypatch.setattr(FakeProject, "LoadBurnInPreset", lambda self, name: False)
    with pytest.raises(WriteNotApplied):
        L.cutmaster_load_burn_in_preset("Burn A")


def test_burn_in_delete_still_listed_raises(world, monkeypatch):
    monkeypatch.setattr(FakeResolve, "DeleteBurnInPreset", lambda self, name: True)
    with pytest.raises(WriteNotApplied):
        L.cutmaster_delete_burn_in_preset("Burn A")


def test_layout_preset_list(world, monkeypatch):
    assert _out(L.cutmaster_list_layout_presets()) == ["Mine"]
    _remove_method(monkeypatch, FakeResolve, "GetLayoutPresetList")
    with pytest.raises(ResolveVersionTooOld):
        L.cutmaster_list_layout_presets()


# --- L1-P-023 / P-024 mattes -------------------------------------------------


@pytest.fixture
def clip(world):
    c = FakeClip("clip-1", "shot.mov", "/media/shot.mov")
    root = world.pm.current.media_pool.GetRootFolder()
    root._clips.append(c)
    return c


def test_add_clip_mattes_reads_the_list_back(world, clip, tmp_path):
    matte = tmp_path / "shot_matte.png"
    matte.write_bytes(b"x")
    out = _out(S.cutmaster_add_clip_mattes("shot.mov", [str(matte)]))
    assert out["clip"] == "shot.mov" and out["attached"] is True
    assert out["mattes"] == [str(matte)]
    assert world.storage.calls[-1] == ("clip_mattes", "clip-1", [str(matte)], None)


def test_add_clip_mattes_passes_the_stereo_eye(world, clip, tmp_path):
    matte = tmp_path / "m.png"
    matte.write_bytes(b"x")
    S.cutmaster_add_clip_mattes("clip-1", [str(matte)], "Left")
    assert world.storage.calls[-1][3] == "left"
    with pytest.raises(InvalidAddress):
        S.cutmaster_add_clip_mattes("clip-1", [str(matte)], "middle")


def test_add_clip_mattes_validates_inputs(world, clip, tmp_path):
    with pytest.raises(AddressNotFound):
        S.cutmaster_add_clip_mattes("clip-1", [str(tmp_path / "missing.png")])
    with pytest.raises(InvalidAddress):
        S.cutmaster_add_clip_mattes("clip-1", [])
    with pytest.raises(InvalidAddress):
        S.cutmaster_add_clip_mattes("clip-1", "one.png")
    matte = tmp_path / "m.png"
    matte.write_bytes(b"x")
    with pytest.raises(AddressNotFound):
        S.cutmaster_add_clip_mattes("no such clip", [str(matte)])
    assert world.storage.calls == []


def test_add_clip_mattes_false_with_nothing_attached_raises(world, clip, tmp_path):
    matte = tmp_path / "m.png"
    matte.write_bytes(b"x")
    world.storage.matte_returns = False
    with pytest.raises(WriteNotApplied):
        S.cutmaster_add_clip_mattes("clip-1", [str(matte)])


def test_add_timeline_mattes_takes_paths_only(world, tmp_path):
    matte = tmp_path / "tl_matte.png"
    matte.write_bytes(b"x")
    out = _out(S.cutmaster_add_timeline_mattes([str(matte)]))
    assert out == {"created": ["tl_matte.png"], "requested": 1}
    assert world.storage.calls[-1] == ("timeline_mattes", [str(matte)])
    with pytest.raises(AddressNotFound):
        S.cutmaster_add_timeline_mattes([str(tmp_path / "missing.png")])


# --- safety classification ---------------------------------------------------

_READ = (
    "get_current_project_folder",
    "list_project_attributes",
    "list_project_presets",
    "check_version_support",
    "runtime_status",
    "list_extras_packages",
    "get_render_mode",
    "get_quick_export_presets",
    "get_audio_render_formats",
    "get_audio_render_codecs",
    "check_render_progress",
    "verify_render_output",
    "list_render_workstations",
    "list_burn_in_presets",
    "list_layout_presets",
)
_WRITE = (
    "export_current_frame",
    "rename_project",
    "install_extras_package",
    "set_render_mode",
    "set_quick_export_enabled",
    "set_render_job_workstation",
    "load_burn_in_preset",
    "add_clip_mattes",
    "add_timeline_mattes",
)
_DESTRUCTIVE = (
    "reset_intellisearch_analysis",
    "uninstall_extras_package",
    "delete_render_preset",
    "update_render_preset",
    "delete_burn_in_preset",
)


@pytest.mark.parametrize(
    ("names", "cls"),
    [(_READ, "read"), (_WRITE, "write"), (_DESTRUCTIVE, "destructive")],
)
def test_phase3_tools_have_the_intended_safety_class(names, cls):
    for name in names:
        assert classes.class_of(f"cutmaster_{name}") == cls, name


def test_destructive_phase3_tools_are_registered_and_installing_is_open_world():
    from cutmaster_ai.safety.destructive import REGISTRY

    for name in _DESTRUCTIVE:
        assert f"cutmaster_{name}" in REGISTRY, name
    assert classes.classify("cutmaster_install_extras_package").open_world is True
    assert safety is not None
    assert os.path.basename(__file__).startswith("test_v7_l1")
