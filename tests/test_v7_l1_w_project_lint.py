"""L1 Phase 4 (V1): cutmaster_project_lint, one rule at a time; the lint only reads."""

from __future__ import annotations

import json

import pytest
from tests._l1w_fakes import ClipTimeline, FakeMPI, make_world

from cutmaster_ai.tools import render as _render
from cutmaster_ai.workflows import conform as _conform
from cutmaster_ai.workflows import delivery as _delivery
from cutmaster_ai.workflows import project_setup as P


class _Raw:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        obj = getattr(self._module, name)
        return getattr(obj, "__wrapped__", obj)


L = _Raw(P)


def _lint(**kw):
    return json.loads(L.cutmaster_project_lint(**kw))


def _rules(out):
    return {f["rule"]: f for f in out["findings"]}


@pytest.fixture
def world(monkeypatch, tmp_path):
    resolve, project, clock = make_world(monkeypatch, tmp_path)
    project.GetCurrentRenderFormatAndCodec = lambda: {"format": "mp4", "codec": "H264"}
    monkeypatch.setattr(_render, "_last_target_dir", str(tmp_path))
    online = {
        "timeline": "T1",
        "total_clips": 2,
        "issues": 0,
        "all_online": True,
        "counts": {},
        "details": "All clips online",
    }
    monkeypatch.setattr(
        _conform, "cutmaster_verify_timeline_media", lambda timeline="": json.dumps(online)
    )
    return resolve, project, online


def test_a_ready_project_has_no_errors_and_the_lint_changed_nothing(world):
    resolve, project, _ = world
    out = _lint()
    assert out["ok"] is True and out["counts"]["error"] == 0 and out["counts"]["warning"] == 0
    assert out["findings"] == []
    assert project.render_log == [] and project.jobs == [] and project.settings_log == []
    assert resolve.page == "edit" and project.current_timeline.name == "T1"


def test_no_project(world):
    resolve, _, _ = world
    resolve.pm.current = None
    out = _lint()
    assert out["ok"] is False and out["findings"][0]["rule"] == "no_project"


def test_no_current_timeline(world):
    _, project, _ = world
    project.current_timeline = None
    out = _lint()
    assert _rules(out)["no_current_timeline"]["severity"] == "error" and not out["ok"]


def test_mixed_frame_rates_between_timelines_and_against_the_project(world):
    _, project, _ = world
    other = ClipTimeline("PAL", "tl-2", [FakeMPI("c9", "x")])
    other.GetSettings = lambda: {"timelineFrameRate": "25", "timelineDropFrameTimecode": "0"}
    project.timelines.append(other)
    finding = _rules(_lint())["mixed_frame_rates"]
    assert finding["severity"] == "warning" and "PAL 25" in finding["message"]
    project.timelines.remove(other)
    project.timelines[0].GetSettings = lambda: {"timelineFrameRate": "23.976"}
    finding = _rules(_lint())["mixed_frame_rates"]
    assert "Project frame rate is 24" in finding["message"] and "T1 23.976" in finding["message"]


def test_empty_timelines_are_errors_when_they_are_the_one_to_render(world):
    _, project, _ = world
    empty = ClipTimeline("Empty", "tl-3", [])
    project.timelines.append(empty)
    rules = [f for f in _lint()["findings"] if f["rule"] == "empty_timeline"]
    assert [f["severity"] for f in rules] == ["info"]
    project.current_timeline = empty
    out = _lint()
    row = _rules(out)["empty_timeline"]
    assert row["severity"] == "error" and not out["ok"]
    named = _lint(timeline="T1")  # judging T1 instead: the empty one is only noted
    assert _rules(named)["empty_timeline"]["severity"] == "info"


def test_no_render_format_is_a_warning(world):
    _, project, _ = world
    project.GetCurrentRenderFormatAndCodec = lambda: {}
    assert _rules(_lint())["no_render_format"]["severity"] == "warning"


def test_unmanaged_colour_is_noted_not_blamed(world):
    _, project, _ = world
    project.settings["colorScienceMode"] = "davinciYRGB"
    row = _rules(_lint())["unmanaged_color"]
    assert row["severity"] == "info"


def test_offline_media_is_an_error_with_counts_and_the_first_clips(world, monkeypatch):
    bad = {
        "timeline": "T1",
        "total_clips": 5,
        "issues": 2,
        "counts": {"online": 3, "missing": 2},
        "details": [{"clip": "a.mov", "issue": "missing"}, {"clip": "b.mov", "issue": "missing"}],
    }
    monkeypatch.setattr(
        _conform, "cutmaster_verify_timeline_media", lambda timeline="": json.dumps(bad)
    )
    out = _lint()
    row = _rules(out)["offline_media"]
    assert row["severity"] == "error" and "2 of 5" in row["message"] and not out["ok"]
    assert [c["clip"] for c in row["detail"]["first"]] == ["a.mov", "b.mov"]


def test_delivery_readiness_render_running_missing_job_folder_and_no_known_folder(
    world, tmp_path, monkeypatch
):
    _, project, _ = world
    project.rendering = True
    project.render_settings["TargetDir"] = str(tmp_path / "gone")
    project.jobs.append({"JobId": "job-9", "TargetDir": str(tmp_path / "gone")})
    rules = _rules(_lint())
    assert rules["render_in_progress"]["severity"] == "warning"
    assert (
        rules["job_target_missing"]["severity"] == "error"
        and "blocking dialog" in rules["job_target_missing"]["message"]
    )
    project.jobs.clear()
    project.rendering = False
    monkeypatch.setattr(_render, "_last_target_dir", None)
    assert _rules(_lint())["no_target_dir"]["severity"] == "info"


def test_magic_masks_warn_and_a_skipped_scan_says_so(world, monkeypatch):
    hit = {"checked": True, "masks": [{"name": "interview", "node_index": 2}]}
    monkeypatch.setattr(_delivery, "_scan_magic_masks", lambda p, t, allow_node_scan=False: hit)
    row = _rules(_lint())["magic_mask"]
    assert row["severity"] == "warning" and "interview" in row["message"]
    skipped = {"checked": False, "masks": [], "skipped": "skipped below Resolve 21"}
    monkeypatch.setattr(_delivery, "_scan_magic_masks", lambda p, t, allow_node_scan=False: skipped)
    assert _rules(_lint())["magic_mask"] == {
        "rule": "magic_mask",
        "severity": "info",
        "message": "skipped below Resolve 21",
    }


def test_findings_come_most_severe_first(world, monkeypatch):
    _, project, _ = world
    project.settings["colorScienceMode"] = "davinciYRGB"  # info
    project.GetCurrentRenderFormatAndCodec = lambda: {}  # warning
    project.timelines.append(ClipTimeline("Empty", "tl-3", []))  # info
    project.current_timeline = project.timelines[-1]  # error
    out = _lint()
    order = [f["severity"] for f in out["findings"]]
    assert order == sorted(order, key={"error": 0, "warning": 1, "info": 2}.get)
    assert order[0] == "error" and out["counts"] == {"error": 1, "warning": 1, "info": 1}
