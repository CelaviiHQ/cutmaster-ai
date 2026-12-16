"""L1 Phase 2 repair: tools/render.py (R-022 to R-030), V1 against a stateful fake Resolve."""

from __future__ import annotations

import json

import pytest
from tests._l1_fakes import FakeResolve, FakeTimeline, install

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    OutputPathRefused,
    RenderError,
    ResolveBusy,
    ResolveError,
    WriteNotApplied,
)
from cutmaster_ai.tools import render as _render


class _Raw:
    def __getattr__(self, name):
        obj = getattr(_render, name)
        return getattr(obj, "__wrapped__", obj)


R = _Raw()


@pytest.fixture
def world(monkeypatch):
    resolve = FakeResolve()
    install(monkeypatch, resolve, _render)
    monkeypatch.setattr(_render, "_last_target_dir", None)  # process-wide memory, reset per test
    return resolve


@pytest.fixture
def project(world):
    return world.pm.current


def _out(text):
    return json.loads(text)


# --- R-028 job state --------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "state"),
    [
        ({"JobStatus": "Concluso", "CompletionPercentage": 100}, "completed"),
        ({"JobStatus": "In corso", "CompletionPercentage": 40}, "rendering"),
        ({"JobStatus": "Pronto", "CompletionPercentage": 0}, "queued"),
        ({"JobStatus": "Cancelled", "CompletionPercentage": 0}, "queued"),
        ({"JobStatus": "Failed", "CompletionPercentage": 37, "Error": "disk full"}, "failed"),
        ({"CompletionPercentage": 100, "Error": "x"}, "failed"),
        ({}, "queued"),
        (None, "queued"),
    ],
)
def test_job_state_ignores_the_localised_status_text(status, state):
    assert _render._job_state(status) == state


def test_job_status_tool_adds_state_and_refuses_missing_and_index_ids(world, project):
    assert project.AddRenderJob() == ""  # no TargetDir yet
    project.render_settings["TargetDir"] = "/x"
    job_id = project.AddRenderJob()
    out = _out(R.cutmaster_get_render_job_status(job_id))
    assert out["state"] == "queued" and out["JobStatus"] == "Ready"
    with pytest.raises(AddressNotFound):
        R.cutmaster_get_render_job_status("ghost")
    with pytest.raises(ValueError, match="index"):
        R.cutmaster_get_render_job_status("1")


# --- R-027 stop -------------------------------------------------------------


def test_stop_render_and_wait_clears_after_n_polls_and_gives_up():
    class P:
        def __init__(self, clear_after):
            self.n, self.clear_after, self.stops = 0, clear_after, 0

        def IsRenderingInProgress(self):
            self.n += 1
            return self.clear_after is None or self.n <= self.clear_after

        def StopRendering(self):
            self.stops += 1

    now = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    p = P(3)
    assert _render._stop_render_and_wait(p, sleep=sleep, clock=lambda: now[0]) is True
    assert p.stops == 1 and sleeps
    never = P(None)
    assert (
        _render._stop_render_and_wait(never, timeout=2, sleep=sleep, clock=lambda: now[0]) is False
    )
    idle = P(0)
    assert _render._stop_render_and_wait(idle, sleep=sleep) is True and idle.stops == 0


def test_stop_render_tool_reports_stopped_or_names_the_hung_state(world, project, monkeypatch):
    project.rendering = True
    assert _out(R.cutmaster_stop_render()) == {"stopped": True, "was_rendering": True}
    monkeypatch.setattr(_render, "_stop_render_and_wait", lambda p: False)
    with pytest.raises(RenderError, match="may need to be restarted"):
        R.cutmaster_stop_render()


# --- R-024 formats and codecs ----------------------------------------------


def test_format_and_codec_resolve_display_names_to_ids(world, project):
    out = _out(R.cutmaster_set_render_format_and_codec("QuickTime", "Apple ProRes 422 HQ"))
    assert out == {"format": "mov", "codec": "ProRes422HQ", "verified": True}
    assert _out(R.cutmaster_set_render_format_and_codec("MP4", "h264"))["codec"] == "H264"
    assert project.fc == {"format": "mp4", "codec": "H264"}
    assert world.page == "edit"  # page restored


def test_rejected_pair_lists_valid_codec_ids(world):
    with pytest.raises(InvalidAddress) as exc:
        R.cutmaster_set_render_format_and_codec("mov", "NoSuchCodec")
    assert "ProRes422HQ" in str(exc.value) and "H264" in str(exc.value)
    with pytest.raises(InvalidAddress, match="exposes no codec list"):
        R.cutmaster_set_render_format_and_codec("mxf", "DNxHD")
    with pytest.raises(InvalidAddress, match="valid format ids"):
        R.cutmaster_set_render_format_and_codec("nope", "x")


def test_a_pair_that_reads_back_different_is_not_reported_as_set(world, project, monkeypatch):
    monkeypatch.setattr(
        project, "GetCurrentRenderFormatAndCodec", lambda: {"format": "mp4", "codec": "H264"}
    )
    with pytest.raises(WriteNotApplied):
        R.cutmaster_set_render_format_and_codec("mov", "ProRes422HQ")


def test_codecs_and_resolutions_accept_display_names(world):
    assert "Apple ProRes 422 HQ" in _out(R.cutmaster_get_render_codecs("QuickTime"))
    assert _out(R.cutmaster_get_render_resolutions("QuickTime", "Apple ProRes 422 HQ"))


# --- R-022 get_render_settings ---------------------------------------------


def test_get_render_settings_reads_a_queued_job_and_deletes_it(world, project, tmp_path):
    project.strict_target_dir = True
    project.render_settings.update({"CustomName": "cut"})
    project.mode = 1
    before = project.GetRenderJobList()
    out = _out(R.cutmaster_get_render_settings(target_dir=str(tmp_path)))
    assert out["source"] == "queue_readback" and out["job"]["TargetDir"] == str(tmp_path)
    assert out["render_mode"] == 1 and out["format"] == "mp4"
    assert "VideoQuality" in out["not_readable"] and "TargetDir" not in out["not_readable"]
    assert project.GetRenderJobList() == before and world.page == "edit"


def test_get_render_settings_without_an_output_folder_gives_format_codec_and_a_reason(
    world, project
):
    project.strict_target_dir = (
        True  # AddRenderJob here would be a modal dialog, so it is not called
    )
    out = _out(R.cutmaster_get_render_settings())
    assert out["job"] is None and "Render Path Inaccessible" in out["reason"]
    assert out["codec"] == "H264" and project.jobs == []


def test_get_render_settings_leaves_nothing_behind_when_listing_fails(
    world, project, monkeypatch, tmp_path
):
    project.render_settings["TargetDir"] = str(tmp_path)
    monkeypatch.setattr(
        project, "GetRenderJobList", lambda: (_ for _ in ()).throw(RuntimeError("x"))
    )
    with pytest.raises(RuntimeError):
        R.cutmaster_get_render_settings(target_dir=str(tmp_path))
    assert project.jobs == []


# --- R-023 set_render_settings ---------------------------------------------


def test_settings_are_whitelisted_coerced_and_sent_one_key_per_call(world, project, tmp_path):
    out = _out(
        R.cutmaster_set_render_settings(
            {
                "TargetDir": str(tmp_path),
                "CustomName": "cut",
                "FormatWidth": "3840",
                "FrameRate": "23.976",
                "ExportVideo": "true",
                "IsExportVideo": True,
                "Bogus": 1,
            },
            from_preset="Preset A",
        )
    )
    assert out["ok"] and out["applied"]["FormatWidth"] == 3840
    assert out["applied"]["FrameRate"] == 23.976 and out["applied"]["ExportVideo"] is True
    assert set(out["ignored_settings"]) == {"IsExportVideo", "Bogus"}
    assert any("ExportVideo" in w for w in out["warnings"])
    assert (
        all(len(call) == 1 for call in project.render_log)
        and project.render_settings["FormatWidth"] == 3840
    )
    assert world.page == "edit"


def test_json_string_settings_and_actionable_errors(world, project, tmp_path):
    out = _out(R.cutmaster_set_render_settings(json.dumps({"TargetDir": str(tmp_path)})))
    assert out["ok"]
    with pytest.raises(ValueError, match="not valid JSON"):
        R.cutmaster_set_render_settings("{nope")
    with pytest.raises(ValueError, match="object"):
        R.cutmaster_set_render_settings([1])


def test_target_dir_must_exist_unless_create_dir_and_empty_name_is_refused(
    world, project, tmp_path
):
    missing = tmp_path / "new" / "deep"
    with pytest.raises(ValueError, match="create_dir"):
        R.cutmaster_set_render_settings({"TargetDir": str(missing)})
    assert project.render_log == []
    out = _out(R.cutmaster_set_render_settings({"TargetDir": str(missing)}, create_dir=True))
    assert out["ok"] and missing.is_dir()
    with pytest.raises(ValueError, match="CustomName"):
        R.cutmaster_set_render_settings({"CustomName": "  "})


def test_marks_are_absolute_record_frames_or_relative_to_the_start(world, project):
    project.current_timeline = FakeTimeline(start=86400)
    out = _out(R.cutmaster_set_render_settings({"MarkIn": 100, "MarkOut": 200}))
    assert out["applied"]["MarkIn"] == 100 and "SelectAllFrames" not in out["applied"]
    assert {"SelectAllFrames": False} not in project.render_log  # a lone False is refused live
    assert any("below the timeline start" in w for w in out["warnings"])
    out = _out(
        R.cutmaster_set_render_settings(
            {"MarkIn": 100, "MarkOut": 200}, marks_relative_to_timeline_start=True
        )
    )
    assert out["applied"]["MarkIn"] == 86500 and out["applied"]["MarkOut"] == 86600
    assert not any("below" in w for w in out["warnings"])
    out = _out(R.cutmaster_set_render_settings({"FormatWidth": 1280}))
    assert out["applied"]["SelectAllFrames"] is True
    with pytest.raises(ValueError, match="after MarkOut"):
        R.cutmaster_set_render_settings({"MarkIn": 300, "MarkOut": 200})


@pytest.mark.parametrize(
    "settings",
    [
        {"UniqueFilenameStyle": 2},
        {"AlphaMode": 3},
        {"SubtitleFormat": "Sidecar"},
        {"PixelAspectRatio": "wide"},
        {"FormatWidth": "wide"},
        {"ExportVideo": "maybe"},
        {"VideoQuality": -5},
        {"FrameRate": "fast"},
    ],
)
def test_invalid_values_are_refused_before_anything_is_written(world, project, settings):
    with pytest.raises(ValueError):
        R.cutmaster_set_render_settings(settings)
    assert project.render_log == []


def test_a_refused_key_is_named_and_the_others_still_apply(world, project, tmp_path):
    project.render_refuse.add("FormatWidth")
    out = _out(R.cutmaster_set_render_settings({"TargetDir": str(tmp_path), "FormatWidth": 1280}))
    assert out["ok"] is False and out["refused"] == {"FormatWidth": 1280}
    assert "TargetDir" in out["applied"]
    project.render_refuse.update({"TargetDir", "SelectAllFrames"})
    with pytest.raises(WriteNotApplied):
        R.cutmaster_set_render_settings({"TargetDir": str(tmp_path), "FormatWidth": 1280})


def test_build_and_mode_warnings(world, project):
    world.version = "20.1.0.5"
    out = _out(
        R.cutmaster_set_render_settings(
            {
                "ExportSubtitle": True,
                "UseFullExtents": True,
                "AddFrameHandles": 5,
                "AudioFormat": "wav",
                "RenderAtSourceResolution": True,
                "ExportAlpha": False,
                "AlphaMode": 1,
            }
        )
    )
    text = " ".join(out["warnings"])
    for needle in (
        "ExportSubtitle needs Resolve 20.2",
        "UseFullExtents needs Resolve 21.0.4",
        "RenderAtSourceResolution needs Resolve 21.2.1",
        "sidecar",
        "extension id",
        "AddFrameHandles is ignored",
        "AlphaMode only has an effect",
        "Individual clips",
    ):
        assert needle in text, needle


def test_flat_pass_takes_the_live_constant(world, project):
    world.FLAT_PASS_ALWAYS_ON = 2
    out = _out(R.cutmaster_set_render_settings({"FlatPass": "always_on"}))
    assert out["applied"]["FlatPass"] == 2
    with pytest.raises(ValueError, match="FlatPass"):
        R.cutmaster_set_render_settings({"FlatPass": "off"})


def test_from_preset_is_validated_and_unpinned_export_video_warns(world, project):
    with pytest.raises(ValueError, match="Preset A"):
        R.cutmaster_set_render_settings({"ExportVideo": True}, from_preset="Nope")
    out = _out(R.cutmaster_set_render_settings({"ExportVideo": True}))
    assert any("without a pinned format" in w for w in out["warnings"])
    out = _out(R.cutmaster_set_render_settings({"ExportVideo": True}, from_preset="Preset A"))
    assert not any("without a pinned format" in w for w in out["warnings"])


def test_verify_reads_back_through_a_queued_job(world, project, tmp_path):
    out = _out(
        R.cutmaster_set_render_settings(
            {"TargetDir": str(tmp_path), "FormatWidth": 1280, "VideoQuality": "High"}, verify=True
        )
    )
    assert out["readback"]["mismatch"] == {} and "VideoQuality" in out["readback"]["not_readable"]
    assert project.jobs == []


# --- R-025 presets ----------------------------------------------------------


def test_export_preset_treats_the_path_as_a_folder_and_returns_the_real_file(
    world, project, tmp_path
):
    out = _out(R.cutmaster_export_render_preset("Preset A", str(tmp_path / "presets" / "mine.xml")))
    assert out["export_file"] == str(tmp_path / "presets" / "Preset A.xml")
    assert out["requested_path"].endswith("mine.xml") and "folder" in out["message"]
    folder_out = _out(R.cutmaster_export_render_preset("Preset A", str(tmp_path / "other")))
    assert folder_out["export_file"].endswith("other/Preset A.xml")


def test_export_preset_without_a_file_or_a_preset_raises(world, project, tmp_path):
    world.export_writes = False
    with pytest.raises(WriteNotApplied):
        R.cutmaster_export_render_preset("Preset A", str(tmp_path))
    with pytest.raises(AddressNotFound):
        R.cutmaster_export_render_preset("Ghost", str(tmp_path))


def test_export_preset_outside_the_allowed_roots_is_refused_under_enforce(
    world, project, monkeypatch
):
    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    monkeypatch.setattr(_render._paths, "default_output_roots", lambda: ["/nowhere-allowed"])
    with pytest.raises(OutputPathRefused):
        R.cutmaster_export_render_preset("Preset A", "/etc/cutmaster-test")


def test_import_preset_reports_the_new_name_and_the_selection_change(world, project, tmp_path):
    f = tmp_path / "Imported.xml"
    f.write_text("<p/>")
    out = _out(R.cutmaster_import_render_preset(str(f)))
    assert out["imported"] and out["new_presets"] == ["Imported"] and "selects" in out["note"]
    with pytest.raises(AddressNotFound):
        R.cutmaster_import_render_preset(str(tmp_path / "missing.xml"))


def test_load_and_save_preset_are_validated_and_read_back(world, project):
    assert "loaded" in R.cutmaster_load_render_preset("Preset A")
    with pytest.raises(AddressNotFound):
        R.cutmaster_load_render_preset("Nope")
    assert "saved" in R.cutmaster_save_render_preset("New")
    with pytest.raises(ResolveError, match="already exists"):
        R.cutmaster_save_render_preset("New")


# --- R-026 start ------------------------------------------------------------


def _queue(project, n=1):
    project.render_settings["TargetDir"] = "/out"
    return [project.AddRenderJob() for _ in range(n)]


def test_start_without_ids_starts_the_pending_jobs_and_reads_the_states(world, project):
    ids = _queue(project, 2)
    world.page = "edit"
    project.statuses[ids[0]] = {"JobStatus": "Complete", "CompletionPercentage": 100}
    out = _out(R.cutmaster_start_render())
    assert project.started == [ids[1]]
    assert out["started"] and out["jobs"] == [
        {"id": ids[1], "state": "rendering", "completion": 10}
    ]
    assert world.page == "edit"


def test_start_false_return_is_a_hint_not_the_verdict(world, project):
    (job,) = _queue(project)
    project.start_returns = False
    out = _out(R.cutmaster_start_render([job]))
    assert out["start_returned"] is False and out["started"] is True
    assert out["jobs"][0]["state"] == "rendering"


def test_start_refuses_when_busy_empty_missing_and_index_ids(world, project):
    with pytest.raises(AddressNotFound, match="no pending"):
        R.cutmaster_start_render()
    ids = _queue(project)
    with pytest.raises(AddressNotFound):
        R.cutmaster_start_render(["ghost"])
    with pytest.raises(ValueError, match="21.1.1"):
        R.cutmaster_start_render(["1"])
    project.rendering = True
    with pytest.raises(ResolveBusy):
        R.cutmaster_start_render(ids)


# --- R-029 / R-030 / queue --------------------------------------------------


def test_add_render_job_refuses_without_a_known_folder_then_queues_with_one(
    world, project, tmp_path
):
    project.strict_target_dir = True
    with pytest.raises(RenderError, match="Render Path Inaccessible"):
        R.cutmaster_add_render_job()
    project.render_settings["CustomName"] = "cut"
    out = _out(R.cutmaster_add_render_job(target_dir=str(tmp_path)))
    assert out["job"]["TargetDir"] == str(tmp_path) and out["job"]["OutputFilename"] == "cut.mp4"
    assert world.page == "edit"
    # a queued job's folder is known afterwards, so a second add needs no argument
    assert _out(R.cutmaster_add_render_job())["job"]["TargetDir"] == str(tmp_path)


@pytest.mark.parametrize(
    "entry",
    [
        {"IsExportVideo": True, "VideoFormat": "Wave", "OutputFilename": "a.wav"},
        {"IsExportVideo": False, "VideoFormat": "MP4", "OutputFilename": ""},
    ],
)
def test_a_job_resolve_would_hang_on_is_not_queued_or_started(world, project, tmp_path, entry):
    # Measured 21.2.1.7: both configurations start, never render and block the queue.
    project.render_settings["TargetDir"] = str(tmp_path)
    (job,) = _queue(project)
    project.jobs[0].update(entry)
    with pytest.raises(RenderError, match="not started"):
        R.cutmaster_start_render([job])
    assert not hasattr(project, "started")  # StartRendering was never called
    real_add = project.AddRenderJob

    def add_hanging():
        job_id = real_add()
        project.jobs[-1].update(entry)
        return job_id

    project.AddRenderJob = add_hanging
    count = len(project.jobs)
    with pytest.raises(RenderError, match="not queued"):
        R.cutmaster_add_render_job(target_dir=str(tmp_path))
    assert len(project.jobs) == count  # the refused job was deleted again


def test_a_normal_job_is_not_mistaken_for_a_hanging_one():
    assert _render._unrenderable_reason({"IsExportVideo": True, "VideoFormat": "MP4"}) is None
    audio = {"IsExportVideo": False, "VideoFormat": "Wave", "OutputFilename": "a.wav"}
    assert _render._unrenderable_reason(audio) is None
    assert _render._unrenderable_reason({"JobId": "x"}) is None
    assert _render._unrenderable_reason(None) is None


def test_an_audio_only_job_of_a_timeline_without_audio_is_refused():
    # Measured 2026-12-15 on T1 and L5-C: the job never renders and stalls every later job.
    class TL:
        def __init__(self, name, audio):
            self.name, self.audio = name, audio

        def GetName(self):
            return self.name

        def GetTrackCount(self, kind):
            return 1 if kind == "audio" else 0

        def GetItemListInTrack(self, kind, i):
            return self.audio

    class P:
        tls = [TL("silent", []), TL("talk", ["a1"])]

        def GetTimelineCount(self):
            return len(self.tls)

        def GetTimelineByIndex(self, i):
            return self.tls[i - 1]

    job = {"IsExportVideo": False, "VideoFormat": "Wave", "OutputFilename": "a.wav"}
    assert "no audio items" in _render._unrenderable_reason({**job, "TimelineName": "silent"}, P())
    assert _render._unrenderable_reason({**job, "TimelineName": "talk"}, P()) is None
    assert _render._unrenderable_reason({**job, "TimelineName": "gone"}, P()) is None


def test_delete_jobs_are_verified_and_refuse_index_ids(world, project):
    (job,) = _queue(project)
    with pytest.raises(ValueError, match="index"):
        R.cutmaster_delete_render_job("1")
    with pytest.raises(AddressNotFound):
        R.cutmaster_delete_render_job("ghost")
    assert "deleted" in R.cutmaster_delete_render_job(job)
    _queue(project, 2)
    assert "deleted" in R.cutmaster_delete_all_render_jobs()
    assert project.jobs == []


def test_a_folder_set_earlier_makes_a_later_readback_safe(world, project, tmp_path):
    project.strict_target_dir = True
    _out(R.cutmaster_set_render_settings({"TargetDir": str(tmp_path), "CustomName": "cut"}))
    out = _out(R.cutmaster_get_render_settings())  # no argument: the folder set above is known
    assert out["job"]["TargetDir"] == str(tmp_path) and project.jobs == []


def test_a_page_volatile_key_carries_a_warning(world, project):
    out = _out(R.cutmaster_set_render_settings({"FormatWidth": 1280, "CustomName": "cut"}))
    assert any("revert" in w and "FormatWidth" in w for w in out["warnings"])
    out = _out(R.cutmaster_set_render_settings({"CustomName": "cut"}))
    assert not any("revert" in w for w in out["warnings"])
