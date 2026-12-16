"""L1 Phase 4 (V1): prepare_render_job, wait_for_render, deliver_outputs, restore_clip_overrides.

Fakes model what was measured on 21.2.1.7 (2026-12-12): job percentages move with time, a job
that stalls stays at its percentage, ``IsRenderingInProgress`` is not trusted, finished jobs write
their file, Super Scale is an int clip property.  The live checks are listed in the lane file.
"""

from __future__ import annotations

import json
import os

import pytest
from tests._l1w_fakes import FakeMPI, RenderScript, make_world

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveBusy,
    ResolveError,
)
from cutmaster_ai.workflows import delivery as _delivery

_REAL_SCAN = _delivery._scan_magic_masks


class _Raw:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        obj = getattr(self._module, name)
        return getattr(obj, "__wrapped__", obj)


D = _Raw(_delivery)


def _out(text):
    return json.loads(text)


def _ok_verify(monkeypatch, **extra):
    def verify(job_id, expected_frames, expected_duration_seconds):
        return {"ok": True, "problems": [], "warnings": [], "size": 4096, "duration": 10.0, **extra}

    monkeypatch.setattr(_delivery, "_verify_job", verify)


@pytest.fixture
def world(monkeypatch, tmp_path):
    _ok_verify(monkeypatch)
    return make_world(monkeypatch, tmp_path)


# --- W-001 prepare_render_job ------------------------------------------------


def test_dry_run_writes_nothing_and_returns_the_plan(world, tmp_path):
    resolve, project, _ = world
    out = _out(
        D.cutmaster_prepare_render_job(
            format="MP4",
            codec="H.264",
            settings={"TargetDir": str(tmp_path / "o"), "CustomName": "cut", "FormatWidth": 1280},
            dry_run=True,
        )
    )
    assert out["dry_run"] and out["ok"] and out["problems"] == []
    assert (out["format"], out["codec"]) == ("mp4", "H264")
    assert out["settings"] == {"FormatWidth": 1280}
    assert out["output_dir"] == str(tmp_path / "o") and out["output_dir_exists"] is False
    assert out["expected_file"] == str(tmp_path / "o" / "cut.mp4")
    assert project.render_log == [] and project.jobs == [] and resolve.page == "edit"
    assert project.fc == {"format": "mp4", "codec": "H264"}  # not even the format was pinned
    assert not (tmp_path / "o").exists()


def test_dry_run_reports_a_rejected_codec_and_a_bad_setting_as_problems(world):
    out = _out(D.cutmaster_prepare_render_job(format="mp4", codec="ProRes422HQ", dry_run=True))
    assert out["ok"] is False and "valid codec ids for 'mp4': H264, H265" in out["problems"][0]
    out = _out(
        D.cutmaster_prepare_render_job(
            format="mp4", codec="H264", settings={"VideoQuality": "Nope"}, dry_run=True
        )
    )
    assert out["ok"] is False and "VideoQuality" in out["problems"][0]


def test_queues_one_job_with_every_pin_and_does_not_start_it(world, tmp_path):
    resolve, project, _ = world
    project.mode = 0
    out = _out(
        D.cutmaster_prepare_render_job(
            format="mp4",
            codec="H264",
            settings={
                "TargetDir": str(tmp_path),
                "CustomName": "ad",
                "FormatWidth": 1920,
                "FormatHeight": 1080,
                "VideoQuality": 40000,
                "AudioCodec": "aac",
            },
        )
    )
    entry = project.jobs[0]
    assert out["job_id"] == entry["JobId"] and out["dry_run"] is False
    assert out["expected_file"] == str(tmp_path / "ad.mp4")
    assert (entry["RenderMode"], entry["FormatWidth"], entry["VideoQuality"]) == (
        "Single clip",
        1920,
        40000,
    )
    assert not hasattr(project, "started")  # queued, not started
    assert all(len(call) == 1 for call in project.render_log)  # one key per SetRenderSettings
    assert project.mode == 0 and resolve.page == "edit"
    assert out["next"][0] == "cutmaster_start_render"


def test_refuses_a_rejected_pair_before_queueing_and_lists_the_valid_ids(world, tmp_path):
    _, project, _ = world
    with pytest.raises(InvalidAddress, match="H264, H265"):
        D.cutmaster_prepare_render_job(
            format="mp4", codec="Nope", settings={"TargetDir": str(tmp_path)}
        )
    assert project.jobs == []


def test_unknown_or_bad_settings_are_refused_before_anything_is_written(world, tmp_path):
    _, project, _ = world
    with pytest.raises(ValueError, match="unknown render setting"):
        D.cutmaster_prepare_render_job(format="mp4", codec="H264", settings={"Bogus": 1})
    with pytest.raises(ValueError, match="SelectAllFrames"):
        D.cutmaster_prepare_render_job(
            format="mp4", codec="H264", settings={"SelectAllFrames": False}
        )
    with pytest.raises(ValueError, match="not both"):
        D.cutmaster_prepare_render_job(format="mp4", codec="H264", preset="h264")
    with pytest.raises(ValueError, match="give a preset"):
        D.cutmaster_prepare_render_job()
    assert project.render_log == [] and project.fc == {"format": "mp4", "codec": "H264"}


def test_from_preset_alone_loads_the_preset_and_pins_no_format(world, tmp_path):
    _, project, _ = world
    out = _out(
        D.cutmaster_prepare_render_job(
            from_preset="Preset A", settings={"TargetDir": str(tmp_path), "CustomName": "p"}
        )
    )
    assert out["job_id"] and out["format"] is None
    assert "ExportVideo" not in project.render_settings  # the preset decides
    with pytest.raises(AddressNotFound):
        D.cutmaster_prepare_render_job(from_preset="Nope")


def test_another_timeline_is_targeted_and_the_current_one_comes_back(monkeypatch, tmp_path):
    _ok_verify(monkeypatch)
    resolve, project, _ = make_world(monkeypatch, tmp_path, timelines=2)
    out = _out(
        D.cutmaster_prepare_render_job(
            format="mp4",
            codec="H264",
            timeline="Other",
            settings={"TargetDir": str(tmp_path)},
        )
    )
    assert out["timeline"] == "Other" and project.jobs[0]["TimelineName"] == "Other"
    assert project.current_timeline.name == "T1" and resolve.page == "edit"


# --- W-011 Magic Mask pre-check ---------------------------------------------


def test_a_magic_mask_hit_warns_and_never_blocks(monkeypatch, world, tmp_path):
    _, project, _ = world
    hit = {
        "checked": True,
        "masks": [{"name": "interview", "node_index": 3, "timeline_item_id": "i1"}],
    }
    monkeypatch.setattr(_delivery, "_scan_magic_masks", lambda p, t, allow_node_scan=False: hit)
    out = _out(
        D.cutmaster_prepare_render_job(
            format="mp4", codec="H264", settings={"TargetDir": str(tmp_path)}
        )
    )
    assert out["job_id"] and project.jobs  # queued anyway
    assert any("Magic Mask" in w and "interview" in w for w in out["warnings"])
    plan = _out(D.cutmaster_prepare_render_job(format="mp4", codec="H264", dry_run=True))
    assert any("Magic Mask" in w for w in plan["warnings"])


def _fake_find(payload):
    def find(timeline="", allow_node_scan=False):
        find.calls.append((timeline, allow_node_scan))
        return json.dumps(payload)

    find.calls = []
    return find


def test_scan_hit_miss_and_skipped_below_21(monkeypatch, world):
    from cutmaster_ai.tools import clip_ai

    _, project, _ = world
    tl = project.current_timeline
    find = _fake_find({"masks": [{"name": "a"}], "unreadable": 0})
    monkeypatch.setattr(clip_ai, "cutmaster_find_magic_masks", find)
    assert _REAL_SCAN(project, tl)["masks"] == [{"name": "a"}]
    assert find.calls == [("tl-1", False)]

    monkeypatch.setattr(clip_ai, "cutmaster_find_magic_masks", _fake_find({"masks": []}))
    assert _REAL_SCAN(project, tl) == {"checked": True, "masks": [], "unreadable": 0}

    skipper = _fake_find({"masks": []})
    monkeypatch.setattr(clip_ai, "cutmaster_find_magic_masks", skipper)
    monkeypatch.setattr(_delivery, "build_at_least", lambda floor: False)
    skipped = _REAL_SCAN(project, tl)
    assert skipped["checked"] is False and "below Resolve 21" in skipped["skipped"]
    assert skipper.calls == []  # GetToolsInNode crashed 19.1.3: not called
    assert _REAL_SCAN(project, tl, allow_node_scan=True)["checked"] is True


def test_a_scan_that_fails_is_reported_not_raised(monkeypatch, world):
    from cutmaster_ai.tools import clip_ai

    _, project, _ = world

    def broken(timeline="", allow_node_scan=False):
        raise ResolveError("graph unreadable")

    monkeypatch.setattr(clip_ai, "cutmaster_find_magic_masks", broken)
    out = _REAL_SCAN(project, project.current_timeline)
    assert out["checked"] is False and "graph unreadable" in out["skipped"]


def test_batch_deliver_scans_once_for_all_presets(monkeypatch, world, tmp_path):
    calls = []
    monkeypatch.setattr(
        _delivery,
        "_scan_magic_masks",
        lambda p, t, allow_node_scan=False: calls.append(1) or {"checked": True, "masks": []},
    )
    out = _out(D.cutmaster_batch_deliver(["h264", "prores422hq"], str(tmp_path)))
    assert out["jobs_queued"] == 2 and len(calls) == 1


# --- W-002 wait_for_render ---------------------------------------------------


def _start(tmp_path, name="a", **kw):
    out = _out(D.cutmaster_quick_deliver("h264", str(tmp_path), name, **kw))
    return out["job_id"]


def test_waits_for_a_progressing_job_and_verifies_the_file(world, tmp_path):
    _, project, clock = world
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=120))
    (rep,) = out["jobs"]
    assert out["done"] and out["next"] is None and rep["state"] == "completed"
    assert rep["verified"] is True and rep["completion"] == 100 and rep["size"] == 4096
    assert rep["output_file"] == str(tmp_path / "a.mp4") and rep["problems"] == []
    assert 18 <= out["waited_seconds"] <= 24  # the 20 s render, polled every 3 s


def test_a_long_render_is_a_series_of_short_calls_and_the_watch_remembers(world, tmp_path):
    _, project, clock = world
    job = _start(tmp_path)
    first = _out(D.cutmaster_wait_for_render([job], wait_seconds=7))
    assert first["done"] is False and first["next"] == "call again"
    assert first["jobs"][0]["state"] == "rendering" and 0 < first["jobs"][0]["completion"] < 100
    second = _out(D.cutmaster_wait_for_render([job], wait_seconds=30))
    assert second["done"] and second["jobs"][0]["state"] == "completed"


def test_a_stalled_job_is_called_stalled_with_guidance_and_the_wait_ends(world, tmp_path):
    _, project, clock = world
    project.default_script = RenderScript(duration=20, stall_at=40)
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=300, stall_seconds=30))
    rep = out["jobs"][0]
    assert out["stalled"] and out["done"] is False and rep["state"] == "stalled"
    assert "dialog" in rep["problems"][0] and "stalled" in out["next"]
    assert out["waited_seconds"] < 60  # ended at the stall, not at the 300 s limit


def test_a_failed_job_reports_its_error(world, tmp_path):
    _, project, _ = world
    project.default_script = RenderScript(duration=20, error="Disk full", error_at=30)
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=60))
    rep = out["jobs"][0]
    assert out["done"] and rep["state"] == "failed" and rep["error"] == "Disk full"
    assert rep["verified"] is None  # nothing to verify


def test_a_job_that_vanishes_is_job_not_found(world, tmp_path):
    _, project, _ = world
    job = _start(tmp_path)
    project.DeleteRenderJob(job)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=10))
    assert out["done"] and out["jobs"][0]["state"] == "job_not_found"
    assert "not in the render queue" in out["jobs"][0]["problems"][0]


def test_a_queued_job_nothing_renders_is_not_started(world, tmp_path):
    _, project, _ = world
    out = _out(
        D.cutmaster_prepare_render_job(
            format="mp4", codec="H264", settings={"TargetDir": str(tmp_path), "CustomName": "q"}
        )
    )
    res = _out(D.cutmaster_wait_for_render([out["job_id"]], wait_seconds=30))
    assert res["jobs"][0]["state"] == "not_started" and res["next"] == "cutmaster_start_render"
    assert res["done"] is False


def test_a_localised_status_text_does_not_matter(world, tmp_path):
    _, project, _ = world
    project.default_script = RenderScript(duration=10, status_text="Concluso")
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=60))
    assert out["jobs"][0]["state"] == "completed" and out["jobs"][0]["job_status"] == "Concluso"


def test_an_empty_job_list_waits_for_what_is_not_complete(world, tmp_path):
    _, project, _ = world
    assert _out(D.cutmaster_wait_for_render())["jobs"] == []
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render(wait_seconds=60))
    assert [j["job_id"] for j in out["jobs"]] == [job] and out["done"]
    assert _out(D.cutmaster_wait_for_render())["note"].startswith("no pending")


def test_an_index_style_job_id_is_refused(world):
    with pytest.raises(ValueError, match="21.1.1"):
        D.cutmaster_wait_for_render(["1"])


def test_a_completed_job_that_fails_its_file_check_is_unverified(monkeypatch, world, tmp_path):
    monkeypatch.setattr(
        _delivery,
        "_verify_job",
        lambda j, f, d: {"ok": False, "problems": ["no video stream"], "warnings": ["w"]},
    )
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=60))
    rep = out["jobs"][0]
    assert rep["state"] == "completed" and rep["verified"] is False
    assert rep["problems"] == ["no video stream"] and rep["warnings"] == ["w"]
    off = _out(D.cutmaster_wait_for_render([job], wait_seconds=0, verify=False))
    assert off["jobs"][0]["verified"] is None


def test_loudness_is_measured_by_l6_and_never_parsed_here(monkeypatch, world, tmp_path):
    from cutmaster_ai.tools import audio_qc

    seen = []

    def measure(path, **kw):
        seen.append((path, kw))
        return {
            "integrated_lufs": -19.0,
            "true_peak_dbtp": -2.0,
            "deviation_lu": -4.0,
            "within_tolerance": False,
            "true_peak_ok": True,
        }

    monkeypatch.setattr(audio_qc, "measure_loudness", measure, raising=False)
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=60, loudness_standard="web"))
    rep = out["jobs"][0]
    assert seen == [(str(tmp_path / "a.mp4"), {"standard": "web"})]
    assert rep["verified"] is False and "-19.0 LUFS is outside the target" in rep["problems"][0]
    assert rep["loudness"]["integrated_lufs"] == -19.0


def test_loudness_without_the_l6_function_is_a_warning(monkeypatch, world, tmp_path):
    from cutmaster_ai.tools import audio_qc

    monkeypatch.delattr(audio_qc, "measure_loudness", raising=False)
    job = _start(tmp_path)
    out = _out(D.cutmaster_wait_for_render([job], wait_seconds=60, target_lufs=-15))
    rep = out["jobs"][0]
    assert rep["verified"] is True and "not in this build" in rep["warnings"][0]


# --- W-003 deliver_outputs ---------------------------------------------------

OUTPUTS = [
    {"name": "master", "format": "mov", "codec": "ProRes422HQ", "width": 3840, "height": 2160},
    {
        "name": "web1080",
        "format": "mp4",
        "codec": "H264",
        "width": 1920,
        "height": 1080,
        "superscale": 2,
    },
    {
        "name": "web1440",
        "format": "mp4",
        "codec": "H264",
        "width": 2560,
        "height": 1440,
        "quality": 40000,
        "superscale": 2,
    },
]


@pytest.fixture
def clips_world(monkeypatch, tmp_path):
    _ok_verify(monkeypatch)
    mpis = [
        FakeMPI("c1", "lowres", 1280, scale=3),
        FakeMPI("c2", "hires", 3840, scale=1),
        FakeMPI("c3", "enhanced", 1280, scale=2, sharpness=0.8, noise_reduction=0.2),
    ]
    mpis[2].plain_write_resets_strengths = True
    resolve, project, clock = make_world(monkeypatch, tmp_path, mpis=mpis, timelines=2)
    return resolve, project, clock, mpis


def _scales(mpis):
    return {m.GetUniqueId(): m.props["Super Scale"] for m in mpis}


def test_three_outputs_render_in_sequence_with_their_own_super_scale_then_restore(
    clips_world, tmp_path
):
    resolve, project, _, mpis = clips_world
    out_dir = tmp_path / "deliver"
    out = _out(D.cutmaster_deliver_outputs(OUTPUTS, str(out_dir)))
    assert out["overrides_restored"] is True and "stopped" not in out
    assert [o["name"] for o in out["outputs"]] == ["master", "web1080", "web1440"]
    assert all(o["state"] == "completed" and o["verified"] for o in out["outputs"])
    assert out["pending_outputs"] == []
    # what each render saw when it started
    snaps = [s["scales"] for s in project.start_snapshots]
    assert snaps[0] == {"c1": 1, "c2": 1, "c3": 1}  # master: no upscaling asked
    assert snaps[1] == {"c1": 2, "c2": 1, "c3": 2}  # only the clips narrower than 1920
    assert snaps[2] == {"c1": 2, "c2": 1, "c3": 2}
    assert out["outputs"][1]["superscale_applied"] == {"scaled_clips": 2, "unscaled_clips": 1}
    # every clip is back, 2x Enhanced through the four-argument form
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2}
    assert mpis[2].writes[-1] == ("Super Scale", 2, 0.8, 0.2)
    assert mpis[2].props["SuperScale Sharpness"] == 0.8
    # jobs: one per output, pinned as asked
    by_name = {j["OutputFilename"]: j for j in project.jobs}
    assert set(by_name) == {"master.mov", "web1080.mp4", "web1440.mp4"}
    assert by_name["web1440.mp4"]["VideoQuality"] == 40000
    assert by_name["web1440.mp4"]["AudioCodec"] == "aac"  # the field default for mp4
    assert by_name["master.mov"]["AudioCodec"] is None
    assert (by_name["web1080.mp4"]["FormatWidth"], by_name["web1080.mp4"]["FormatHeight"]) == (
        1920,
        1080,
    )
    # the user's state and the project
    assert resolve.page == "edit" and project.current_timeline.name == "T1" and project.mode == 0
    assert "Main" in resolve.pm.saved
    assert not list(
        out_dir.glob(".cutmaster-overrides-*")
    )  # the ledger goes after a verified restore
    assert out["also_affects_timelines"] == ["Other"]
    assert out["clips"] == 3


def test_the_ledger_exists_before_the_first_write(clips_world, tmp_path):
    _, project, _, mpis = clips_world
    seen = {}

    def spy(job_ids):  # first render starts: the ledger must already hold the originals
        files = list((tmp_path / "d").glob(".cutmaster-overrides-*.json"))
        seen["ledger"] = json.loads(files[0].read_text()) if files else None

    project.on_start = spy
    D.cutmaster_deliver_outputs(OUTPUTS[:1], str(tmp_path / "d"))
    ledger = seen["ledger"]
    assert ledger["timeline"] == "T1" and ledger["project"] == "Main"
    assert ledger["clips"]["c1"]["super_scale"] == 3
    assert (
        ledger["clips"]["c3"]["sharpness"] == 0.8
        and ledger["clips"]["c3"]["noise_reduction"] == 0.2
    )


def test_a_failure_between_outputs_stops_restores_and_reports_what_finished(clips_world, tmp_path):
    resolve, project, _, mpis = clips_world
    bad = [OUTPUTS[1], {**OUTPUTS[2], "codec": "NoSuchCodec"}, OUTPUTS[0]]
    out = _out(D.cutmaster_deliver_outputs(bad, str(tmp_path / "d")))
    assert [o["state"] for o in out["outputs"]] == ["completed", "error"]
    assert "NoSuchCodec" in out["stopped"] and out["pending_outputs"] == ["master"]
    assert out["overrides_restored"] is True
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2}
    assert [j["OutputFilename"] for j in project.jobs] == [
        "web1080.mp4"
    ]  # nothing left half-queued
    assert resolve.page == "edit"


def test_a_stalled_render_stops_the_sequence_stops_resolve_and_restores(clips_world, tmp_path):
    resolve, project, _, mpis = clips_world
    project.scripts["job-2"] = RenderScript(duration=20, stall_at=40)
    out = _out(D.cutmaster_deliver_outputs(OUTPUTS, str(tmp_path / "d"), stall_seconds=30))
    assert [o["state"] for o in out["outputs"]] == ["completed", "stalled"]
    assert out["stopped"].startswith("web1080 stalled") and out["pending_outputs"] == ["web1440"]
    assert project.stop_calls == 1
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2} and out["overrides_restored"]
    assert [j["JobId"] for j in project.jobs] == ["job-1"]  # the stalled job was deleted


def test_the_deadline_ends_the_sequence_and_restores(clips_world, tmp_path):
    _, project, _, mpis = clips_world
    project.default_script = RenderScript(duration=500)
    out = _out(D.cutmaster_deliver_outputs(OUTPUTS[:2], str(tmp_path / "d"), deadline_seconds=40))
    assert out["outputs"][0]["state"] in ("rendering", "queued")
    assert "(deadline)" in out["stopped"] and out["overrides_restored"]
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2} and project.jobs == []


def test_an_unexpected_exception_still_restores_the_clips(monkeypatch, clips_world, tmp_path):
    resolve, project, _, mpis = clips_world

    def boom(*a, **k):
        raise RuntimeError("bridge died")

    monkeypatch.setattr(_delivery, "_start_and_report", boom)
    with pytest.raises(RuntimeError, match="bridge died"):
        D.cutmaster_deliver_outputs(OUTPUTS[1:2], str(tmp_path / "d"))
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2}
    assert project.jobs == [] and resolve.page == "edit" and project.current_timeline.name == "T1"
    assert not list((tmp_path / "d").glob(".cutmaster-overrides-*"))


def test_a_restore_that_does_not_take_keeps_the_ledger_and_says_how_to_recover(
    clips_world, tmp_path
):
    _, project, _, mpis = clips_world
    project.on_start = None
    original = mpis[0].SetClipProperty
    calls = {"n": 0}

    def refuse_after_first_output(name, value, *extra):
        calls["n"] += 1
        if getattr(project, "started", None):  # a render has started: the restore comes next
            return True  # lies: says True, changes nothing
        return original(name, value, *extra)

    mpis[0].SetClipProperty = refuse_after_first_output
    out = _out(D.cutmaster_deliver_outputs(OUTPUTS[1:2], str(tmp_path / "d")))
    assert out["overrides_restored"] is False and out["restore"]["failed"] == ["lowres"]
    assert out["next"] == "cutmaster_restore_clip_overrides"
    assert len(list((tmp_path / "d").glob(".cutmaster-overrides-*"))) == 1


def test_refusals_before_any_change(clips_world, tmp_path):
    resolve, project, _, mpis = clips_world
    d = tmp_path / "d"
    with pytest.raises(InvalidAddress, match="wait=False"):
        D.cutmaster_deliver_outputs(OUTPUTS, str(d), wait=False)
    for bad, text in (
        ([], "non-empty"),
        ([{"name": "a"}], "'format' is required"),
        ([{**OUTPUTS[0], "superscale": 5}], r"1 \(none\) to 4"),
        ([{**OUTPUTS[0], "bogus": 1}], "unknown key"),
        ([OUTPUTS[0], OUTPUTS[0]], "used twice"),
        ([{**OUTPUTS[0], "name": "a/b"}], "unsafe file name"),
        ([{**OUTPUTS[0], "quality": "Nope"}], "VideoQuality"),
    ):
        with pytest.raises((InvalidAddress, ValueError), match=text):
            D.cutmaster_deliver_outputs(bad, str(d))
    project.rendering = True
    with pytest.raises(ResolveBusy):
        D.cutmaster_deliver_outputs(OUTPUTS, str(d))
    project.rendering = False
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2} and project.jobs == []
    assert project.render_log == [] and resolve.page == "edit"


def test_an_existing_output_file_and_a_leftover_ledger_are_refused(clips_world, tmp_path):
    _, project, _, mpis = clips_world
    d = tmp_path / "d"
    d.mkdir()
    (d / "master.mov").write_bytes(b"x")
    with pytest.raises(ResolveError, match="already has a file"):
        D.cutmaster_deliver_outputs(OUTPUTS, str(d))
    (d / "master.mov").unlink()
    (d / ".cutmaster-overrides-tl-1.json").write_text("{}")
    with pytest.raises(ResolveError, match="cutmaster_restore_clip_overrides"):
        D.cutmaster_deliver_outputs(OUTPUTS, str(d))
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2}  # the leftover ledger was not overwritten
    assert json.loads((d / ".cutmaster-overrides-tl-1.json").read_text()) == {}


def test_overwrite_true_allows_an_existing_name(clips_world, tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "master.mov").write_bytes(b"x")
    out = _out(D.cutmaster_deliver_outputs(OUTPUTS[:1], str(d), overwrite=True))
    assert out["outputs"][0]["state"] == "completed"


def test_a_clip_that_will_not_take_the_override_stops_before_rendering(clips_world, tmp_path):
    _, project, _, mpis = clips_world
    mpis[0].refuse = True
    out = _out(D.cutmaster_deliver_outputs(OUTPUTS[1:2], str(tmp_path / "d")))
    assert out["outputs"][0]["state"] == "error" and "Super Scale on 'lowres'" in out["stopped"]
    assert project.jobs == [] and not hasattr(project, "started")


# --- W-004 restore_clip_overrides ----------------------------------------------


def _ledger(tmp_path, clips, project_id="proj-Main"):
    path = tmp_path / ".cutmaster-overrides-tl-1.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "project": "Main",
                "project_id": project_id,
                "timeline": "T1",
                "timeline_id": "tl-1",
                "clips": clips,
            }
        )
    )
    return path


def test_restore_puts_clips_back_saves_and_removes_the_ledger(clips_world, tmp_path):
    resolve, _, _, mpis = clips_world
    path = _ledger(
        tmp_path,
        {
            "c1": {"name": "lowres", "super_scale": 3, "sharpness": "", "noise_reduction": ""},
            "c3": {"name": "enhanced", "super_scale": 2, "sharpness": 0.8, "noise_reduction": 0.2},
        },
    )
    for m in mpis:  # as a killed delivery leaves them
        m.props["Super Scale"] = 1
        m.props["SuperScale Sharpness"] = ""
    out = _out(D.cutmaster_restore_clip_overrides(output_dir=str(tmp_path)))
    (rep,) = out["ledgers"]
    assert rep["restored"] == 2 and rep["failed"] == [] and rep["not_found"] == []
    assert rep["ledger_removed"] and not path.exists() and "Main" in resolve.pm.saved
    assert _scales(mpis) == {"c1": 3, "c2": 1, "c3": 2}
    assert mpis[2].props["SuperScale Sharpness"] == 0.8


def test_restore_finds_a_clip_by_path_and_reports_the_ones_that_are_gone(clips_world, tmp_path):
    _, _, _, mpis = clips_world
    path = _ledger(
        tmp_path,
        {
            "old-id": {"name": "lowres", "file_path": "/media/lowres.mov", "super_scale": 3},
            "gone": {"name": "deleted clip", "file_path": "/media/none.mov", "super_scale": 4},
        },
    )
    mpis[0].props["Super Scale"] = 1
    rep = _out(D.cutmaster_restore_clip_overrides(ledger_path=str(path)))["ledgers"][0]
    assert mpis[0].props["Super Scale"] == 3
    assert rep["restored"] == 1 and rep["not_found"] == ["deleted clip"] and rep["ledger_removed"]


def test_restore_keeps_the_ledger_when_a_clip_will_not_take_it(clips_world, tmp_path):
    _, _, _, mpis = clips_world
    path = _ledger(tmp_path, {"c1": {"name": "lowres", "super_scale": 3}})
    mpis[0].props["Super Scale"] = 1
    mpis[0].refuse = True
    rep = _out(D.cutmaster_restore_clip_overrides(ledger_path=str(path)))["ledgers"][0]
    assert rep["failed"] == ["lowres"] and not rep["ledger_removed"] and path.exists()


def test_restore_refuses_another_projects_ledger_and_bad_arguments(clips_world, tmp_path):
    path = _ledger(tmp_path, {"c1": {"name": "x", "super_scale": 1}}, project_id="proj-Other")
    with pytest.raises(ResolveError, match="belongs to project"):
        D.cutmaster_restore_clip_overrides(ledger_path=str(path))
    with pytest.raises(InvalidAddress, match="exactly one"):
        D.cutmaster_restore_clip_overrides()
    with pytest.raises(AddressNotFound):
        D.cutmaster_restore_clip_overrides(output_dir=str(tmp_path / "empty"))


def test_unrecorded_scale_restores_to_one_and_says_so(clips_world, tmp_path):
    _, _, _, mpis = clips_world
    path = _ledger(tmp_path, {"c1": {"name": "lowres", "super_scale": ""}})
    mpis[0].props["Super Scale"] = 4
    rep = _out(D.cutmaster_restore_clip_overrides(ledger_path=str(path)))["ledgers"][0]
    assert mpis[0].props["Super Scale"] == 1
    assert "restored to 1" in json.dumps(rep) or rep["restored"] == 1
    assert os.path.exists(str(path)) is False


def test_restore_puts_strengths_back_through_2x_when_the_recorded_scale_is_not_2():
    """Measured 2026-12-15 on 21.2.1.7: the strengths are written only while the scale is 2, and a
    plain write back to 1 keeps them, so a clip recorded at 1x with 0.5/0.5 and left at 0.8/0.1
    needs ``(2, 0.5, 0.5)`` and then a plain 1."""
    mpi = FakeMPI("c1", "clip", scale=1, sharpness="0.8", noise_reduction="0.1")
    rec = {"super_scale": 1, "sharpness": "0.5", "noise_reduction": "0.5"}
    out = D._restore_clip(mpi, rec)
    assert out["ok"] is True and out["strengths_match"] is True
    assert mpi.props["Super Scale"] == 1
    assert [w[:2] for w in mpi.writes] == [
        ("Super Scale", 1),
        ("Super Scale", 2),
        ("Super Scale", 1),
    ]
    assert mpi.writes[1] == ("Super Scale", 2, 0.5, 0.5)
