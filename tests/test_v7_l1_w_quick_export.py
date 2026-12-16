"""L1 Phase 4 (V1): cutmaster_quick_export and cutmaster_quick_export_status.

Models what was measured on 21.2.1.7: ``RenderWithQuickExport`` returns a status dict at once,
the export runs untracked (status Inactive, job list empty) and its file appears some seconds
later and grows.  The file is the verdict; the status is a signal.
"""

from __future__ import annotations

import json
import os

import pytest
from tests._l1w_fakes import make_world

from cutmaster_ai.errors import AddressNotFound, ResolveBusy, ResolveVersionTooOld
from cutmaster_ai.workflows import delivery as _delivery


class _Raw:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        obj = getattr(self._module, name)
        return getattr(obj, "__wrapped__", obj)


D = _Raw(_delivery)


def _out(text):
    return json.loads(text)


def _probe(duration=10.0, video=True):
    def probe(path):
        if os.path.getsize(path) < 8000:  # still growing: no moov atom yet
            return None, "moov atom not found"
        streams = [{"codec_type": "video"}] if video else [{"codec_type": "audio"}]
        return {"format": {"duration": str(duration)}, "streams": streams}, None

    return probe


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setattr(_delivery, "_probe_file", _probe())
    return make_world(monkeypatch, tmp_path)


def test_an_untracked_export_is_judged_by_its_file(world, tmp_path):
    resolve, project, clock = world
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=60))
    assert out["state"] == "completed" and out["status_tracking"] == "untracked"
    assert out["file"] == str(tmp_path / "qe" / "ad.mp4") and out["duration"] == 10.0
    assert out["new_files"] == [{"path": str(tmp_path / "qe" / "ad.mp4"), "size": 8000}]
    preset, settings = project.qe_calls[0]
    assert preset == "Preset A"
    assert settings == {
        "TargetDir": str(tmp_path / "qe"),
        "VideoQuality": 0,
        "EnableUpload": False,
        "CustomName": "ad",
    }
    assert resolve.page == "edit" and project.current_timeline.name == "T1"
    assert out["uploads_allowed"] is False and "next" not in out


def test_upload_is_off_unless_asked_for(world, tmp_path):
    _, project, _ = world
    D.cutmaster_quick_export("Preset A", str(tmp_path / "a"), "x", wait_seconds=0)
    assert project.qe_calls[-1][1]["EnableUpload"] is False
    project.qe_status_override = {"JobStatus": "Inactive"}
    project.qe_status_override = None
    D.cutmaster_quick_export(
        "Preset A", str(tmp_path / "b"), "x", allow_upload=True, wait_seconds=0, video_quality=5000
    )
    assert project.qe_calls[-1][1]["EnableUpload"] is True
    assert project.qe_calls[-1][1]["VideoQuality"] == 5000


def test_when_time_runs_out_first_it_says_where_to_continue(world, tmp_path):
    _, project, clock = world
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=0))
    assert out["state"] == "progressing" and out["next"] == "cutmaster_quick_export_status"
    clock.sleep(8)  # the file has appeared and is growing
    mid = _out(D.cutmaster_quick_export_status())
    assert mid["state"] == "progressing" and mid["new_files"][0]["size"] < 8000
    done = _out(D.cutmaster_quick_export_status(wait_seconds=30))
    assert done["state"] == "completed" and done["file"].endswith("ad.mp4")
    assert done["target_dir"] == str(tmp_path / "qe") and done["timeline"] == "T1"


def test_complete_status_without_a_file_is_failed(world, tmp_path):
    _, project, _ = world
    project.qe_mode = "complete_no_file"
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=10))
    assert out["state"] == "failed" and "no new non-empty file" in out["problems"][0]
    assert out["job_status"] == "Render Complete"


def test_complete_status_with_an_empty_file_is_failed(world, tmp_path):
    _, project, _ = world
    project.qe_mode = "complete_empty"
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=10))
    assert out["state"] == "failed"


def test_a_render_failed_status_is_failed_and_cleared_state_is_not_left_behind(world, tmp_path):
    _, project, _ = world
    project.qe_mode = "failed"
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=10))
    assert out["state"] == "failed" and "codec not available" in out["problems"][0]


def test_a_tracked_export_completes_on_status_and_file(world, tmp_path):
    _, project, _ = world
    project.qe_mode = "tracked"
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=60))
    assert out["state"] == "completed" and out["job_status"] == "Render Complete"
    assert out["status_agrees_with_file"] is True


def test_a_file_of_the_wrong_length_is_caught(monkeypatch, world, tmp_path):
    # Quick Export renders the current timeline: a render of another one has another length.
    monkeypatch.setattr(_delivery, "_probe_file", _probe(duration=3.0))
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=60))
    assert out["state"] == "failed" and "differs from the timeline's 10.00s" in out["problems"][0]


def test_a_file_with_no_video_stream_is_failed(monkeypatch, world, tmp_path):
    monkeypatch.setattr(_delivery, "_probe_file", _probe(video=False))
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=60))
    assert out["state"] == "failed" and "no video stream" in out["problems"][0]


def test_nothing_ever_appears_is_stalled_after_the_stall_time(world, tmp_path):
    _, project, clock = world
    project.qe_file_after = 10_000  # the file never shows
    _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "qe"), "ad", wait_seconds=0))
    clock.sleep(200)
    out = _out(D.cutmaster_quick_export_status(stall_seconds=120))
    assert out["state"] == "stalled" and out["next"] == "call again"


def test_refusals_unknown_preset_and_an_export_already_running(world, tmp_path):
    _, project, _ = world
    with pytest.raises(AddressNotFound, match="Available: Preset A"):
        D.cutmaster_quick_export("YouTube Nope", str(tmp_path), "x")
    project.qe_status_override = {"JobStatus": "Rendering", "CompletionPercentage": 40}
    with pytest.raises(ResolveBusy, match="already running"):
        D.cutmaster_quick_export("Preset A", str(tmp_path), "x")
    project.qe_status_override = None
    project.rendering = True
    with pytest.raises(ResolveBusy):
        D.cutmaster_quick_export("Preset A", str(tmp_path), "x")
    assert not hasattr(project, "qe_calls")


def test_another_timeline_is_exported_and_the_current_one_comes_back(monkeypatch, tmp_path):
    monkeypatch.setattr(_delivery, "_probe_file", _probe())
    resolve, project, _ = make_world(monkeypatch, tmp_path, timelines=2)
    out = _out(
        D.cutmaster_quick_export(
            "Preset A", str(tmp_path / "q"), "x", wait_seconds=0, timeline="Other"
        )
    )
    assert out["timeline"] == "Other" and project.current_timeline.name == "T1"


def test_a_build_before_21_1_1_blocks_and_the_file_is_the_only_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(_delivery, "_probe_file", _probe())
    resolve, project, _ = make_world(monkeypatch, tmp_path)
    project.GetRenderWithQuickExportStatus = None  # no status getter on this build
    project.qe_mode = "blocking"
    out = _out(D.cutmaster_quick_export("Preset A", str(tmp_path / "q"), "x", wait_seconds=5))
    assert out["state"] == "completed" and out["status_tracking"] == "blocking-build"
    with pytest.raises(ResolveVersionTooOld):
        D.cutmaster_quick_export_status()


def test_status_alone_when_nothing_is_recorded(world):
    _, project, _ = world
    project.qe_status_override = {"JobStatus": "Rendering", "CompletionPercentage": 30}
    out = _out(D.cutmaster_quick_export_status())
    assert out["state"] == "progressing" and out["job_status"] == "Rendering"
    assert "no export folder is recorded" in out["note"] and "target_dir" not in out
    project.qe_status_override = {"JobStatus": "Render Complete", "CompletionPercentage": 100}
    done = _out(D.cutmaster_quick_export_status())
    assert done["state"] == "completed" and "no file was checked" in done["note"]


def test_judge_table_over_canned_status_dicts(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    probe = _probe()

    def rec():
        return {
            "target_dir": str(folder),
            "custom_name": "",
            "before": {},
            "started_at": 0.0,
            "changed_at": 0.0,
            "expected_duration": None,
            "polls": 0,
            "sig": None,
        }

    judge = _delivery._qe_judge
    r = rec()
    assert judge({"JobStatus": "Inactive"}, r, now=1, stall_seconds=120, probe=probe)["state"] == (
        "progressing"
    )
    assert (
        judge(
            {"JobStatus": "Rendering", "CompletionPercentage": 10},
            r,
            now=2,
            stall_seconds=120,
            probe=probe,
        )["state"]
        == "progressing"
    )
    assert (
        judge(
            {"JobStatus": "Rendering", "CompletionPercentage": 10},
            r,
            now=400,
            stall_seconds=120,
            probe=probe,
        )["state"]
        == "stalled"
    )
    assert judge({"JobStatus": "Uploading"}, rec(), now=1, stall_seconds=120, probe=probe)[
        "state"
    ] == ("progressing")
    assert judge({"JobStatus": "Upload Failed"}, rec(), now=1, stall_seconds=120, probe=probe)[
        "state"
    ] == ("failed")
    assert (
        judge({"JobStatus": "Render Cancelled"}, rec(), now=1, stall_seconds=120, probe=probe)[
            "state"
        ]
        == "failed"
    )
    assert (
        judge({"JobStatus": "Inactive"}, {}, now=1, stall_seconds=120, probe=probe)["state"]
        == "idle"
    )
    (folder / "a.mp4").write_bytes(b"x" * 9000)
    r = rec()
    out = judge({"JobStatus": "Render Complete"}, r, now=1, stall_seconds=120, probe=probe)
    assert out["state"] == "completed" and out["file"].endswith("a.mp4")
    # an unreadable, stable file: truncated, not completed
    (folder / "a.mp4").write_bytes(b"x" * 100)
    r = rec()
    first = judge({"JobStatus": "Inactive"}, r, now=1, stall_seconds=120, probe=probe)
    soon = judge({"JobStatus": "Inactive"}, r, now=3, stall_seconds=120, probe=probe)
    second = judge({"JobStatus": "Inactive"}, r, now=10, stall_seconds=120, probe=probe)
    assert first["state"] == soon["state"] == "progressing" and second["state"] == "failed"
    assert "stopped growing" in second["problems"][0]
