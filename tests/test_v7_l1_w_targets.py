"""L1 Phase 4 (V1): delivery targets (W-006 to W-008) and deliverable QC (W-009)."""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess

import pytest
from tests._l1w_fakes import make_world

from cutmaster_ai.constants import RENDER_PRESETS
from cutmaster_ai.errors import AddressNotFound, InvalidAddress, ResolveError
from cutmaster_ai.workflows import delivery_targets as T


class _Raw:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        obj = getattr(self._module, name)
        return getattr(obj, "__wrapped__", obj)


R = _Raw(T)


def _out(text):
    return json.loads(text)


@pytest.fixture
def world(monkeypatch, tmp_path):
    resolve, project, clock = make_world(monkeypatch, tmp_path)
    return resolve, project


# --- W-006 the table -----------------------------------------------------------


def test_the_table_has_about_two_dozen_unique_targets_with_what_a_render_needs():
    assert 22 <= len(T.TARGETS) <= 30
    for key, t in T.TARGETS.items():
        assert t["key"] == key and t["format_id"] and t["codecs"] and t["label"]
        assert t["qc"]["container"] == t["format_id"]
        assert (t["size"] is None) or len(t["size"]) == 2
    families = " ".join(T.TARGETS)
    for needed in (
        "prores_422_proxy",
        "prores_4444_xq",
        "dnxhr_lb",
        "dnxhr_444",
        "dnxhd_1080p_220",
    ):
        assert needed in T.TARGETS, needed
    for withdrawn in ("hls", "imf", "dcp", "gif", "webp", "atom"):
        assert withdrawn not in families


def test_every_alias_and_every_quick_deliver_shorthand_resolves_to_a_target():
    assert all(key in T.TARGETS for key in T.ALIASES.values())
    for shorthand in RENDER_PRESETS:
        assert T.find_target(shorthand)["key"] in T.TARGETS, shorthand
    for platform in (
        "youtube",
        "vimeo",
        "tiktok",
        "reels",
        "instagram_feed",
        "master",
        "vfx",
        "avid",
    ):
        assert T.find_target(platform)
    assert T.find_target("ProRes 422 HQ")["key"] == "prores_422_hq"  # spaces and case


def test_loudness_standards_are_names_in_l6s_table_and_no_numbers_live_here():
    from cutmaster_ai.tools import audio_qc

    standards = getattr(audio_qc, "LOUDNESS_STANDARDS", None)
    if standards is None:
        pytest.skip("L6's LOUDNESS_STANDARDS is not in this tree yet")
    keys = set(standards) if isinstance(standards, dict) else {e["key"] for e in standards}
    named = {t["loudness_standard"] for t in T.TARGETS.values() if t["loudness_standard"]}
    assert named and named <= keys, named - keys
    source = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    assert not re.search(r"-\d+(\.\d+)?\s*(LUFS|LKFS)", source) and "target_lufs" not in source


def test_codec_candidates_prefer_ids_and_survive_description_drift():
    codecs = {"Avid DNxHR HQ": "DNxHRHQ", "Avid DNxHR LB": "DNxHRLB"}
    assert T._match_codec(codecs, ["DNxHRHQ", "DNxHR HQ"]) == "DNxHRHQ"
    assert T._match_codec({"DNxHR HQ": "weird_id"}, ["DNxHRHQ", "DNxHR HQ"]) == "weird_id"
    assert T._match_codec({"Avid DNxHR HQ": "weird_id"}, ["DNxHRHQ", "DNxHR HQ"]) == "weird_id"
    assert T._match_codec({"Apple ProRes 422": "ProRes422"}, ["ProRes422HQ"]) is None
    first = T._match_codec({"b": "ProRes422HQ", "a": "ProRes422"}, ["ProRes422", "ProRes422HQ"])
    assert first == "ProRes422"  # candidate order, not dict order


def test_list_marks_each_target_against_this_builds_formats(world):
    _, project = world
    out = _out(R.cutmaster_list_delivery_targets())
    rows = {r["key"]: r for r in out["targets"]}
    assert (
        rows["prores_422_hq"]["available"] is True
        and rows["prores_422_hq"]["codec_id"] == "ProRes422HQ"
    )
    assert rows["h264_1080_web"]["available"] and rows["h265_2160"]["codec_id"] == "H265"
    assert (
        rows["dnxhr_hq"]["available"] is False and "offers no codec" in rows["dnxhr_hq"]["reason"]
    )
    assert (
        rows["png_sequence"]["available"] is False
        and "no render format" in rows["png_sequence"]["reason"]
    )
    assert "dnxhr_hq" in out["unavailable"] and "youtube" in rows["h264_1080_web"]["aliases"]


def test_list_without_live_says_nothing_about_availability(world):
    out = _out(R.cutmaster_list_delivery_targets(resolve_live=False))
    assert all("available" not in r for r in out["targets"])


def test_list_when_resolve_is_unreachable_says_so(monkeypatch, world):
    from cutmaster_ai import resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "get_resolve", lambda: None)
    out = _out(R.cutmaster_list_delivery_targets())
    assert "not reachable" in out["live_note"]
    assert all(r["available"] is None for r in out["targets"])


# --- W-007 resolve a target --------------------------------------------------------


def test_resolving_a_target_gives_settings_ready_for_prepare_and_deliver(world):
    out = _out(R.cutmaster_resolve_delivery_target("youtube"))
    assert out["key"] == "h264_1080_web" and (out["format_id"], out["codec_id"]) == ("mp4", "H264")
    assert out["settings"] == {
        "ExportVideo": True,
        "ExportAudio": True,
        "FormatWidth": 1920,
        "FormatHeight": 1080,
        "AudioCodec": "aac",
    }
    assert out["qc_spec"]["video"] == {"codec": "h264", "width": 1920, "height": 1080}
    assert out["loudness_standard"] == "web" and out["available"] is True
    seq = _out(R.cutmaster_resolve_delivery_target("dpx"))
    assert seq["settings"]["ExportAudio"] is False and seq["sequence"] is True


def test_an_unknown_target_lists_the_nearest_and_an_unavailable_one_says_why(world):
    with pytest.raises(AddressNotFound, match="h264_1080_web"):
        R.cutmaster_resolve_delivery_target("h264_1080_wbe")
    with pytest.raises(AddressNotFound, match="cutmaster_list_delivery_targets"):
        R.cutmaster_resolve_delivery_target("zzzz")
    with pytest.raises(InvalidAddress):
        R.cutmaster_resolve_delivery_target("")
    out = _out(R.cutmaster_resolve_delivery_target("avid"))
    assert out["available"] is False and "offers no codec" in out["why_unavailable"]


# --- W-008 prepare a delivery job ------------------------------------------------


def test_three_targets_queue_pinned_and_unstarted(world, tmp_path):
    resolve, project = world
    for name in ("prores_422_hq", "h264_1080_web", "vertical_1080x1920"):
        out = _out(
            R.cutmaster_prepare_delivery_job(name, output_dir=str(tmp_path), custom_name=name)
        )
        assert out["target"] == name and out["job_id"] and out["qc_spec"]["container"]
    jobs = {j["OutputFilename"]: j for j in project.jobs}
    assert set(jobs) == {"prores_422_hq.mov", "h264_1080_web.mp4", "vertical_1080x1920.mp4"}
    assert jobs["h264_1080_web.mp4"]["AudioCodec"] == "aac"
    assert (
        jobs["vertical_1080x1920.mp4"]["FormatWidth"],
        jobs["vertical_1080x1920.mp4"]["FormatHeight"],
    ) == (1080, 1920)
    assert jobs["prores_422_hq.mov"]["FormatWidth"] == 1920  # no size pinned: the timeline's own
    assert not hasattr(project, "started") and resolve.page == "edit"
    for job in list(project.jobs):
        assert project.DeleteRenderJob(job["JobId"])
    assert project.jobs == []


def test_an_unavailable_target_is_refused_before_anything_is_queued(world, tmp_path):
    _, project = world
    with pytest.raises(ResolveError, match="not available on this build") as err:
        R.cutmaster_prepare_delivery_job("dnxhr_hq", output_dir=str(tmp_path))
    assert (
        err.value.code == "TARGET_UNAVAILABLE" and project.jobs == [] and project.render_log == []
    )


def test_a_pair_the_matrix_lists_but_resolve_rejects_shows_the_codecs_offered(world, tmp_path):
    _, project = world
    project.reject_pairs = frozenset({("mp4", "H264")})
    from cutmaster_ai.errors import InvalidAddress as Rejected

    with pytest.raises(Rejected, match="valid codec ids for format 'mp4': H264, H265"):
        R.cutmaster_prepare_delivery_job("h264_1080_web", output_dir=str(tmp_path))
    assert project.jobs == []


# --- W-009 verify a deliverable ----------------------------------------------------

GOOD_PROBE = {
    "video": {"codec": "h264", "width": 1920, "height": 1080, "fps": 24.0, "pixFmt": "yuv420p"},
    "audio": [{"codec": "aac", "channels": 2, "sampleRate": 48000}],
    "format": {"container": "mp4", "duration": 10.02, "size": 99999},
}


@pytest.fixture
def media(monkeypatch, tmp_path):
    path = tmp_path / "ad.mp4"
    path.write_bytes(b"x" * 100)
    probes = {"value": GOOD_PROBE}
    monkeypatch.setattr(T, "probe_media", lambda p: probes["value"])
    return str(path), probes


def _fields(out):
    return {f["field"]: f for f in out["fields"]}


def test_a_matching_file_passes_every_pinned_field_and_is_review_gated(media):
    path, _ = media
    out = _out(R.cutmaster_verify_deliverable(path, target="h264_1080_web", check_loudness=False))
    assert out["pass"] and out["failed"] == [] and out["gate"] == "review"
    assert set(_fields(out)) == {
        "video.codec",
        "video.width",
        "video.height",
        "audio.codec",
        "container",
    }


def test_a_wrong_raster_codec_or_container_fails_that_field_only(media):
    path, probes = media
    probes["value"] = {
        **GOOD_PROBE,
        "video": {**GOOD_PROBE["video"], "width": 1280, "height": 720, "codec": "hevc"},
    }
    out = _out(R.cutmaster_verify_deliverable(path, target="youtube", check_loudness=False))
    assert not out["pass"]
    assert out["failed"] == ["video.codec", "video.width", "video.height"]
    assert _fields(out)["video.width"]["actual"] == 1280


def test_a_field_that_cannot_be_read_fails_with_no_value_instead_of_being_skipped(media):
    path, probes = media
    probes["value"] = {**GOOD_PROBE, "video": None, "audio": []}
    out = _out(R.cutmaster_verify_deliverable(path, target="h264_1080_web", check_loudness=False))
    assert "video.width" in out["failed"] and _fields(out)["video.width"]["actual"] is None
    assert _fields(out)["audio.codec"]["actual"] is None and not out["pass"]


def test_an_explicit_spec_overrides_the_target_and_checks_duration_fps_and_filename(media):
    path, _ = media
    spec = {
        "video": {"width": 1280, "fps": 24},
        "audio": {"channels": 2, "sampleRate": 48000, "streams": 1},
        "durationSeconds": 10,
        "durationTolSeconds": 0.1,
        "filenameRegex": r"^ad\.mp4$",
    }
    out = _out(
        R.cutmaster_verify_deliverable(
            path, target="h264_1080_web", spec=spec, check_loudness=False
        )
    )
    assert out["failed"] == ["video.width"]  # 1280 asked, 1920 is there
    assert _fields(out)["duration"]["pass"] and _fields(out)["filename"]["pass"]
    only = _out(R.cutmaster_verify_deliverable(path, spec=json.dumps({"container": "mp4"})))
    assert only["pass"] and set(_fields(only)) == {"container"}


def test_wildcards_match_audio_codec_families(media):
    path, probes = media
    probes["value"] = {
        **GOOD_PROBE,
        "audio": [{"codec": "pcm_s24le", "channels": 2, "sampleRate": 48000}],
    }
    out = _out(R.cutmaster_verify_deliverable(path, spec={"audio": {"codec": "pcm_*"}}))
    assert out["pass"]


def test_refusals(media, tmp_path):
    path, _ = media
    with pytest.raises(InvalidAddress, match="absolute"):
        R.cutmaster_verify_deliverable("ad.mp4", target="youtube")
    with pytest.raises(InvalidAddress, match="verify_render_output"):
        R.cutmaster_verify_deliverable(str(tmp_path), target="youtube")
    with pytest.raises(AddressNotFound):
        R.cutmaster_verify_deliverable(str(tmp_path / "nope.mp4"), target="youtube")
    with pytest.raises(InvalidAddress, match="at least one field"):
        R.cutmaster_verify_deliverable(path)
    with pytest.raises(InvalidAddress, match="image sequence"):
        R.cutmaster_verify_deliverable(path, target="dpx")
    with pytest.raises(InvalidAddress, match="valid JSON"):
        R.cutmaster_verify_deliverable(path, spec="{nope")
    with pytest.raises(AddressNotFound):
        R.cutmaster_verify_deliverable(path, target="not-a-target")


def _loud(monkeypatch, result):
    from cutmaster_ai.tools import audio_qc

    seen = []
    monkeypatch.setattr(
        audio_qc, "measure_loudness", lambda p, **kw: seen.append((p, kw)) or result, raising=False
    )
    return seen


def test_loudness_is_l6s_measurement_folded_into_the_result(monkeypatch, media):
    path, _ = media
    seen = _loud(
        monkeypatch,
        {
            "integrated_lufs": -16.1,
            "true_peak_dbtp": -1.5,
            "within_tolerance": True,
            "true_peak_ok": True,
        },
    )
    out = _out(R.cutmaster_verify_deliverable(path, target="h264_1080_web"))
    assert seen == [(path, {"standard": "web"})]  # default on: the target carries a standard
    assert out["pass"] and _fields(out)["loudness"]["actual"]["integrated_lufs"] == -16.1
    bad = _loud(
        monkeypatch,
        {
            "integrated_lufs": -9.0,
            "within_tolerance": False,
            "deviation_lu": 7.0,
            "true_peak_ok": True,
        },
    )
    out = _out(R.cutmaster_verify_deliverable(path, target="h264_1080_web"))
    assert not out["pass"] and "loudness" in out["failed"] and bad


def test_a_dialogue_gated_standard_is_measured_and_not_graded(monkeypatch, media):
    path, _ = media
    _loud(monkeypatch, {"integrated_lufs": -27.0, "within_tolerance": None, "true_peak_ok": None})
    out = _out(R.cutmaster_verify_deliverable(path, spec={"container": "mp4"}, check_loudness=True))
    row = _fields(out)["loudness"]
    assert row["pass"] is None and "not gradeable" in row["note"] and out["pass"]


def test_loudness_off_for_a_target_without_a_standard_and_missing_engine_warns(monkeypatch, media):
    from cutmaster_ai.tools import audio_qc

    path, _ = media
    seen = _loud(monkeypatch, {"within_tolerance": True})
    out = _out(
        R.cutmaster_verify_deliverable(path, target="prores_422_hq", spec={"container": "mp4"})
    )
    assert seen == [] and "loudness" not in _fields(out)
    monkeypatch.delattr(audio_qc, "measure_loudness", raising=False)
    out = _out(R.cutmaster_verify_deliverable(path, target="h264_1080_web"))
    assert "not in this build" in out["warnings"][0]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_against_a_real_file_ffprobe_decides(tmp_path):
    path = tmp_path / "real.mp4"
    subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=24:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    spec = {
        "video": {"codec": "h264", "width": 320, "height": 240, "fps": 24},
        "audio": {"codec": "aac", "channels": 1},
        "container": "mp4",
        "durationSeconds": 1.0,
    }
    ok = _out(R.cutmaster_verify_deliverable(str(path), spec=spec, check_loudness=False))
    assert ok["pass"], ok["fields"]
    web = _out(
        R.cutmaster_verify_deliverable(str(path), target="h264_1080_web", check_loudness=False)
    )
    assert web["failed"] == ["video.width", "video.height"]
    assert T.probe_media(str(path))["video"]["codec"] == "h264"
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(path.read_bytes()[:200])
    with pytest.raises(ResolveError, match="cannot read"):
        R.cutmaster_verify_deliverable(str(broken), target="youtube", check_loudness=False)


def test_dnxhr_hqx_and_444_match_the_bit_depth_ids_of_21_2_1_7():
    """Measured 2026-12-15 on 21.2.1.7: mxf offers DNxHRHQX_10/_12 and DNxHR444_10/_12, no bare id."""
    codecs = {
        "Avid DNxHR 444 10-bit": "DNxHR444_10",
        "Avid DNxHR 444 12-bit": "DNxHR444_12",
        "Avid DNxHR HQ 12-bit": "DNxHRHQ",
        "Avid DNxHR HQX 10-bit": "DNxHRHQX_10",
        "Avid DNxHR HQX 12-bit": "DNxHRHQX_12",
    }
    assert T._match_codec(codecs, T.TARGETS["dnxhr_hqx"]["codecs"]) == "DNxHRHQX_10"
    assert T._match_codec(codecs, T.TARGETS["dnxhr_444"]["codecs"]) == "DNxHR444_10"
    assert T._match_codec(codecs, T.TARGETS["dnxhr_hq"]["codecs"]) == "DNxHRHQ"
