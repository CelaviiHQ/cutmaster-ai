"""L6-W-001 to L6-W-005, L6-W-008, L6-W-009: loudness QC of files, with generated known media."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from tests._l6_media import (
    HAVE_FFMPEG,
    make,
    needs_ffmpeg,
    silence,
    sine,
    two_level,
)

from cutmaster_ai.errors import AddressNotFound, InvalidAddress
from cutmaster_ai.tools import audio_qc as qc

SUMMARY = """\
[Parsed_ebur128_0 @ 0xc64828900] Summary:

  Integrated loudness:
    I:         -21.1 LUFS
    Threshold: -31.1 LUFS

  Loudness range:
    LRA:         0.0 LU
    Threshold: -41.1 LUFS
    LRA low:   -21.1 LUFS
    LRA high:  -21.1 LUFS

  True peak:
    Peak:      -18.1 dBFS
[out#0/null @ 0xc64828180] video:0KiB audio:469KiB subtitle:0KiB other streams:0KiB
"""


# ---------------------------------------------------------------------------
# V1: parser on captured stderr
# ---------------------------------------------------------------------------


class TestParser:
    def test_normal_summary(self):
        p = qc.parse_ebur128_summary(SUMMARY)
        assert (p["integrated"], p["lra"], p["true_peak"]) == (-21.1, 0.0, -18.1)

    def test_per_frame_lines_before_the_summary_are_ignored(self):
        frames = "".join(
            f"[Parsed_ebur128_0 @ 0x1] t: {t / 10:g} TARGET:-23 LUFS M: -9.9 S: -9.9 I: -9.9 LUFS LRA: 0.0 LU\n"
            for t in range(5)
        )
        p = qc.parse_ebur128_summary(frames + SUMMARY)
        assert p["integrated"] == -21.1

    def test_progress_line_after_the_summary_is_ignored(self):
        tail = "size=N/A time=00:00:05.00 bitrate=N/A speed= 513x\n    I:  -5.0 LUFS\n"
        assert qc.parse_ebur128_summary(SUMMARY + tail)["integrated"] == -21.1

    def test_metadata_with_dpi_does_not_change_the_result(self):
        meta = "  Metadata:\n    comment         : DPI: 72\n    I:         -5.0 LUFS\n"
        assert qc.parse_ebur128_summary(meta + SUMMARY)["integrated"] == -21.1

    def test_forged_summary_in_a_tag_is_not_a_summary(self):
        forged = (
            "  Metadata:\n"
            "    title           : [Parsed_ebur128_0 @ 0xdead] Summary:\n"
            "  Integrated loudness:\n"
            "    I:         -1.0 LUFS\n"
        )
        assert qc.parse_ebur128_summary(forged) is None
        assert qc.parse_ebur128_summary(forged + SUMMARY)["integrated"] == -21.1

    def test_last_summary_wins(self):
        first = SUMMARY.replace("-21.1 LUFS\n    Threshold", "-9.0 LUFS\n    Threshold")
        assert qc.parse_ebur128_summary(first + SUMMARY)["integrated"] == -21.1

    def test_truncated_run_has_no_summary(self):
        assert qc.parse_ebur128_summary(SUMMARY[:60])["integrated"] is None
        loud = qc.loudness_from_stderr(SUMMARY[:60], 5.0)
        assert loud.integrated_lufs is None and loud.reason == "no_summary"

    def test_sample_peak_is_never_read_as_true_peak(self):
        sample = SUMMARY.replace("True peak:", "Sample peak:")
        p = qc.parse_ebur128_summary(sample)
        assert p["true_peak"] is None and p["integrated"] == -21.1

    def test_digital_silence_is_silent_not_minus_70(self):
        text = SUMMARY.replace(
            "-21.1 LUFS\n    Threshold: -31.1", "-70.0 LUFS\n    Threshold:   0.0"
        )
        text = text.replace("Peak:      -18.1", "Peak:       -inf")
        loud = qc.loudness_from_stderr(text, 3.0)
        assert loud.integrated_lufs is None and loud.silent and loud.reason == "silent"

    def test_a_window_under_400_ms_is_too_short(self):
        text = SUMMARY.replace(
            "-21.1 LUFS\n    Threshold: -31.1", "-70.0 LUFS\n    Threshold:   0.0"
        )
        loud = qc.loudness_from_stderr(text, 0.3)
        assert loud.integrated_lufs is None and not loud.silent and loud.reason == "too_short"
        assert loud.true_peak_dbtp == -18.1

    def test_astats_reads_the_overall_block_only(self):
        text = (
            "[Parsed_astats_0 @ 0x1] Channel: 1\n[Parsed_astats_0 @ 0x1] RMS level dB: -3.0\n"
            "[Parsed_astats_0 @ 0x1] Overall\n[Parsed_astats_0 @ 0x1] RMS level dB: -21.07\n"
        )
        assert qc.parse_astats_overall_rms(text) == -21.07
        assert qc.parse_astats_overall_rms(text.replace("-21.07", "-inf")) is None


# ---------------------------------------------------------------------------
# W-005 table
# ---------------------------------------------------------------------------


class TestStandards:
    def test_table_shape(self):
        assert set(qc.LOUDNESS_STANDARDS) == {
            "web",
            "podcast",
            "youtube",
            "ebu_r128",
            "atsc_a85",
            "ott_dialogue_gated",
        }
        for key, s in qc.LOUDNESS_STANDARDS.items():
            assert s["key"] == key
            assert {
                "name",
                "target_lufs",
                "tolerance_lu",
                "max_true_peak_dbtp",
                "gradeable",
                "note",
                "resolve_mode",
            } <= set(s)
        assert qc.LOUDNESS_STANDARDS["ott_dialogue_gated"]["gradeable"] is False
        assert (
            qc.LOUDNESS_STANDARDS["ebu_r128"]["target_lufs"],
            qc.LOUDNESS_STANDARDS["ebu_r128"]["tolerance_lu"],
        ) == (-23.0, 0.5)

    def test_resolve_modes_are_names_resolve_reports(self):
        assert len(qc.RESOLVE_NORMALIZE_MODES) == 14
        for s in qc.LOUDNESS_STANDARDS.values():
            assert s["resolve_mode"] is None or s["resolve_mode"] in qc.RESOLVE_NORMALIZE_MODES

    def test_fixed_modes_match_the_standards_target(self):
        fixed = {"EBU R128": -23.0, "ATSC A/85": -24.0, "Netflix": -27.0, "YouTube": -14.0}
        for s in qc.LOUDNESS_STANDARDS.values():
            if s["resolve_mode"] in fixed:
                assert not s["resolve_sends_target"]
                assert fixed[s["resolve_mode"]] == s["target_lufs"]
            elif s["resolve_mode"]:
                # Only the three modes that honour targetLoudness may be sent a target.
                assert s["resolve_mode"] in {"ITU-R BS.1770-1", "ITU-R BS.1770-4", "TencentVideo"}
                assert s["resolve_sends_target"]

    def test_list_returns_copies(self):
        rows = qc.list_loudness_standards()
        rows[0]["target_lufs"] = 99
        assert qc.LOUDNESS_STANDARDS["web"]["target_lufs"] == -16.0

    def test_tool_lists_them(self):
        out = json.loads(qc.cutmaster_list_loudness_standards.__wrapped__())
        assert [s["key"] for s in out["standards"]][0] == "web"


class TestTargets:
    def test_explicit_target_wins_and_keeps_the_standards_limits(self):
        t = qc.resolve_target("web", target_lufs=-15)
        assert (t["target_lufs"], t["tolerance_lu"], t["max_true_peak_dbtp"]) == (-15.0, 2.0, -1.0)

    def test_custom_target_gets_a_default_tolerance(self):
        t = qc.resolve_target(target_lufs=-15)
        assert t["tolerance_lu"] == qc.DEFAULT_TOLERANCE_LU and t["max_true_peak_dbtp"] is None

    def test_unknown_standard_names_the_known_ones(self):
        with pytest.raises(InvalidAddress, match="ebu_r128"):
            qc.resolve_target("nope")

    def test_no_target(self):
        assert qc.resolve_target() is None

    def test_bool_target_refused(self):
        with pytest.raises(InvalidAddress):
            qc.resolve_target(target_lufs=True)

    def test_limits_without_a_target_refused(self):
        with pytest.raises(InvalidAddress):
            qc.resolve_target(tolerance_lu=1.0)


class TestGrade:
    def _loud(self, i, tp=-3.0):
        return qc.Loudness(integrated_lufs=i, true_peak_dbtp=tp)

    def test_within_and_out(self):
        t = qc.resolve_target("ebu_r128")
        ok = qc.grade(self._loud(-23.3), t)
        assert ok["within_tolerance"] and ok["true_peak_ok"] and ok["flags"] == []
        bad = qc.grade(self._loud(-21.0, tp=-0.5), t)
        assert bad["flags"] == ["integrated_out_of_tolerance", "true_peak_over"]
        assert bad["deviation_lu"] == 2.0

    def test_the_edge_of_the_tolerance_is_inside(self):
        t = qc.resolve_target(target_lufs=-23, tolerance_lu=0.5)
        assert qc.grade(self._loud(-22.5), t)["within_tolerance"]

    def test_gated_standard_gives_no_verdict(self):
        g = qc.grade(self._loud(-20.0), qc.resolve_target("ott_dialogue_gated"))
        assert g["within_tolerance"] is None and g["true_peak_ok"] is None and g["flags"] == []
        assert g["notes"]

    def test_silent_is_flagged(self):
        g = qc.grade(qc.Loudness(silent=True, reason="silent"), qc.resolve_target("web"))
        assert g["flags"] == ["silent"] and g["within_tolerance"] is None


# ---------------------------------------------------------------------------
# V1 with generated media
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg not installed")
    root = tmp_path_factory.mktemp("l6media")
    stereo = make(
        root / "stereo.wav",
        "sine=f=1000:r=48000:d=5",
        filter_complex="[0:a]pan=stereo|c0=c0|c1=c0[o]",
    )
    two_streams = make(
        root / "two.mka",
        "sine=f=1000:r=48000:d=2,volume=-6dB:precision=float",
        "sine=f=500:r=48000:d=2",
        maps=("0:a", "1:a"),
    )
    return {
        "dir": root,
        "sine": sine(root / "sine.wav"),
        "two_level": two_level(root / "two_level.wav"),
        "silence": silence(root / "silence.wav"),
        "short": sine(root / "short.wav", seconds=0.3),
        "stereo": stereo,
        "two_streams": two_streams,
    }


@needs_ffmpeg
class TestMeasure:
    def test_sine_reads_the_known_values(self, media):
        r = qc.measure_loudness(media["sine"])
        assert r["integrated_lufs"] == -21.1
        assert r["true_peak_dbtp"] == -18.1
        assert r["silent"] is False and r["target"] is None
        assert r["audio_streams"][0]["channels"] == 1

    def test_dual_mono_stereo_is_3_lu_louder(self, media):
        assert qc.measure_loudness(media["stereo"])["integrated_lufs"] == -18.1

    def test_digital_silence(self, media):
        r = qc.measure_loudness(media["silence"], standard="web")
        assert r["integrated_lufs"] is None and r["silent"] is True
        assert r["flags"] == ["silent"] and r["within_tolerance"] is None

    def test_window_under_400_ms(self, media):
        r = qc.measure_loudness(media["short"])
        assert r["integrated_lufs"] is None and r["reason"] == "too_short" and not r["silent"]

    def test_window_selects_the_section(self, media):
        a = qc.measure_loudness(media["two_level"], start_seconds=0, end_seconds=3)
        b = qc.measure_loudness(media["two_level"], start_seconds=3, end_seconds=6)
        assert (a["integrated_lufs"], b["integrated_lufs"]) == (-21.1, -27.1)

    def test_verdict_against_a_standard(self, media):
        r = qc.measure_loudness(media["sine"], standard="web")
        assert r["deviation_lu"] == -5.1 and r["within_tolerance"] is False
        assert r["true_peak_ok"] is True
        assert r["flags"] == ["integrated_out_of_tolerance"]
        ok = qc.measure_loudness(media["sine"], standard="web", target_lufs=-21)
        assert ok["within_tolerance"] is True and ok["flags"] == []

    def test_gated_standard_returns_the_value_and_a_note(self, media):
        r = qc.measure_loudness(media["sine"], standard="ott_dialogue_gated")
        assert r["integrated_lufs"] == -21.1
        assert r["within_tolerance"] is None and r["true_peak_ok"] is None and r["flags"] == []
        assert r["notes"]

    def test_second_stream_and_merge(self, media):
        first = qc.measure_loudness(media["two_streams"])
        second = qc.measure_loudness(media["two_streams"], stream=1)
        merged = qc.measure_loudness(media["two_streams"], merge_streams=True)
        assert len(first["audio_streams"]) == 2
        assert any("2 audio streams" in n for n in first["notes"])
        assert second["integrated_lufs"] > first["integrated_lufs"]
        assert merged["integrated_lufs"] > second["integrated_lufs"]
        assert merged["notes"] == []

    def test_bad_stream(self, media):
        with pytest.raises(InvalidAddress, match="out of range"):
            qc.measure_loudness(media["sine"], stream=3)

    def test_bad_window(self, media):
        with pytest.raises(InvalidAddress):
            qc.measure_loudness(media["sine"], start_seconds=9)
        with pytest.raises(InvalidAddress):
            qc.measure_loudness(media["sine"], start_seconds=2, end_seconds=1)
        with pytest.raises(InvalidAddress):
            qc.measure_loudness(media["sine"], start_seconds=float("nan"))

    def test_path_rules(self, media, tmp_path):
        with pytest.raises(InvalidAddress, match="begins with '-'"):
            qc.measure_loudness("-i.wav")
        with pytest.raises(InvalidAddress, match="absolute"):
            qc.measure_loudness("relative.wav")
        with pytest.raises(AddressNotFound):
            qc.measure_loudness(str(tmp_path / "missing.wav"))

    def test_tilde_is_expanded(self, media, monkeypatch):
        monkeypatch.setenv("HOME", str(media["dir"]))
        assert qc.measure_loudness("~/sine.wav")["integrated_lufs"] == -21.1

    def test_file_without_audio_names_the_streams(self, media, tmp_path):
        png = tmp_path / "x.png"
        make_img = [
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=16x16:d=1",
            "-frames:v",
            "1",
            str(png),
        ]
        from cutmaster_ai.utils import proc

        assert proc.safe_run(proc.ffmpeg_cmd(*make_img), timeout=30).ok
        with pytest.raises(InvalidAddress, match="no audio stream.*video"):
            qc.measure_loudness(str(png))

    def test_tool_returns_json(self, media):
        out = json.loads(qc.cutmaster_measure_loudness.__wrapped__(media["sine"], standard="web"))
        assert out["integrated_lufs"] == -21.1 and out["target"]["standard"] == "web"


@needs_ffmpeg
class TestSections:
    SECTIONS = [
        {"name": "body", "start_seconds": 0, "end_seconds": 3},
        {"name": "close", "start_seconds": 3, "end_seconds": 6},
    ]

    def test_close_gap_is_flagged(self, media):
        r = qc.measure_sections(media["two_level"], self.SECTIONS, close="close")
        vals = {s["name"]: s["integrated_lufs"] for s in r["sections"]}
        assert vals == {"body": -21.1, "close": -27.1}
        assert r["close_flag"] == {"gap_lu": 6.0, "threshold": 2.0}
        assert r["whole_file"]["integrated_lufs"] is not None

    def test_a_wider_threshold_does_not_flag(self, media):
        r = qc.measure_sections(media["two_level"], self.SECTIONS, close="close", flag_lu=6.5)
        assert r["close_flag"] is None

    def test_no_close_no_flag(self, media):
        assert qc.measure_sections(media["two_level"], self.SECTIONS)["close_flag"] is None

    def test_a_louder_close_is_not_flagged(self, media):
        r = qc.measure_sections(media["two_level"], self.SECTIONS, close="body")
        assert r["close_flag"] is None

    def test_sections_as_json_string(self, media):
        r = qc.measure_sections(media["two_level"], json.dumps(self.SECTIONS), close="close")
        assert r["close_flag"]["gap_lu"] == 6.0

    def test_section_under_400_ms_is_not_measurable(self, media):
        rows = self.SECTIONS + [{"name": "blip", "start_seconds": 1.0, "end_seconds": 1.2}]
        r = qc.measure_sections(media["two_level"], rows, close="close")
        blip = next(s for s in r["sections"] if s["name"] == "blip")
        assert blip["integrated_lufs"] is None and blip["reason"] == "too_short"
        assert r["close_flag"]["gap_lu"] == 6.0

    def test_section_under_a_second_warns(self, media):
        rows = [{"name": "rough", "start_seconds": 0, "end_seconds": 0.8}]
        r = qc.measure_sections(media["two_level"], rows)
        assert r["sections"][0]["warnings"]

    def test_unmeasurable_close_gives_a_note_not_a_flag(self, media):
        rows = [self.SECTIONS[0], {"name": "close", "start_seconds": 1.0, "end_seconds": 1.2}]
        r = qc.measure_sections(media["two_level"], rows, close="close")
        assert r["close_flag"] is None and any("could not be measured" in n for n in r["notes"])

    def test_validation(self, media):
        p = media["two_level"]
        with pytest.raises(InvalidAddress, match="duplicate"):
            qc.measure_sections(p, [self.SECTIONS[0], self.SECTIONS[0]])
        with pytest.raises(InvalidAddress, match="past the end"):
            qc.measure_sections(p, [{"name": "x", "start_seconds": 0, "end_seconds": 60}])
        with pytest.raises(InvalidAddress, match="after start"):
            qc.measure_sections(p, [{"name": "x", "start_seconds": 2, "end_seconds": 1}])
        with pytest.raises(InvalidAddress, match="close"):
            qc.measure_sections(p, self.SECTIONS, close="nope")
        with pytest.raises(InvalidAddress):
            qc.measure_sections(p, [])

    def test_target_grades_each_section(self, media):
        r = qc.measure_sections(
            media["two_level"], self.SECTIONS, target_lufs=-21, tolerance_lu=0.5
        )
        assert [s["within_tolerance"] for s in r["sections"]] == [True, False]


@needs_ffmpeg
class TestUnderEvents:
    @pytest.fixture()
    def pair(self, tmp_path):
        # take: 1 s of silence, 1 s tone of amplitude 0.0125; stem: tone of amplitude 0.025
        take = make(
            tmp_path / "take.wav",
            "aevalsrc='0.0125*sin(2*PI*1000*t)*gte(t,1)':s=48000:d=2",
            codec="pcm_f32le",
        )
        stem = make(
            tmp_path / "stem.wav",
            "aevalsrc='0.025*sin(2*PI*1000*t)':s=48000:d=2",
            codec="pcm_f32le",
        )
        return take, stem

    def test_levels_match_the_generator(self, pair):
        take, stem = pair
        r = qc.measure_level_under_events(
            take, [{"name": "tone", "at_seconds": 1.2, "stem_path": stem}]
        )
        e = r["events"][0]
        # lavfi sine has amplitude 1/8; RMS of a sine of amplitude A is A/sqrt(2) = 20 log10(A) - 3.01
        assert e["take_db"] == pytest.approx(-41.1, abs=0.2)  # A = 0.1 / 8
        assert e["effect_db"] == pytest.approx(-35.1, abs=0.2)  # A = 0.2 / 8

    def test_flag_turns_on_at_the_threshold(self, pair):
        take, stem = pair
        ev = [{"name": "tone", "at_seconds": 1.2, "stem_path": stem, "signature": "thock"}]
        assert qc.measure_level_under_events(take, ev, flag_db=7.0)["events"][0]["flag"] is True
        off = qc.measure_level_under_events(take, ev, flag_db=5.0)["events"][0]
        assert off["flag"] is False and off["signature"] == "thock"

    def test_silent_take_is_null_and_never_flags(self, pair):
        take, stem = pair
        e = qc.measure_level_under_events(
            take, [{"name": "n", "at_seconds": 0.2, "stem_path": stem}]
        )["events"][0]
        assert e["take_db"] is None and e["flag"] is False

    def test_no_stem_means_no_flag(self, pair):
        take, _ = pair
        e = qc.measure_level_under_events(take, [{"name": "n", "at_seconds": 1.2}])["events"][0]
        assert e["effect_db"] is None and e["flag"] is False and e["take_db"] is not None

    def test_stereo_is_a_mono_mean(self, tmp_path):
        both = make(
            tmp_path / "s.wav",
            "aevalsrc='0.025*sin(2*PI*1000*t)':s=48000:d=1",
            filter_complex="[0:a]pan=stereo|c0=c0|c1=c0[o]",
            codec="pcm_f32le",
        )
        opposite = make(
            tmp_path / "o.wav",
            "aevalsrc='0.025*sin(2*PI*1000*t)':s=48000:d=1",
            filter_complex="[0:a]pan=stereo|c0=c0|c1=-1*c0[o]",
            codec="pcm_f32le",
        )
        ev = [{"name": "x", "at_seconds": 0.2}]
        assert qc.measure_level_under_events(both, ev)["events"][0]["take_db"] == pytest.approx(
            -35.1, abs=0.2
        )
        # a mono mean of opposite channels cancels, like a mono librosa load does
        assert qc.measure_level_under_events(opposite, ev)["events"][0]["take_db"] is None

    def test_window_past_the_file_refused(self, pair):
        take, stem = pair
        with pytest.raises(InvalidAddress, match="past the end of the take"):
            qc.measure_level_under_events(take, [{"name": "x", "at_seconds": 1.99}])
        with pytest.raises(InvalidAddress):
            qc.measure_level_under_events(take, [])


# ---------------------------------------------------------------------------
# W-008: classes and registration
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_classes_and_no_gate(self):
        from cutmaster_ai.safety import classes

        for name in (
            "cutmaster_measure_loudness",
            "cutmaster_measure_loudness_sections",
            "cutmaster_measure_level_under_events",
            "cutmaster_list_loudness_standards",
        ):
            c = classes.classify(name)
            assert c.read_only and not c.open_world, name

    def test_module_never_touches_resolve(self):
        src = Path(qc.__file__).read_text(encoding="utf-8")
        assert "_boilerplate" not in src and "get_resolve" not in src
        assert os.path.basename(qc.__file__) == "audio_qc.py"


# ---------------------------------------------------------------------------
# V4: the field media (L6-W-009). Skipped where the ad's files are not present.
# ---------------------------------------------------------------------------

REFERENCE_MIX = (
    Path.home()
    / "storemingle-media"
    / "ads"
    / "walk-the-show"
    / "edit-kit"
    / "07-finish-d5c"
    / "reference-mix.wav"
)


def _field_lufs(path, start=None, dur=None):
    """The field script's way (``adlib/audio.py lufs``): per-frame log on, last ``I:`` match."""
    import re

    from cutmaster_ai.utils import proc

    pre = (["-ss", str(start)] if start is not None else []) + (
        ["-t", str(dur)] if dur is not None else []
    )
    res = proc.safe_run(
        proc.ffmpeg_cmd("-nostats", *pre, "-i", str(path), "-af", "ebur128", "-f", "null", "-"),
        timeout=120,
    )
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", res.stderr)[-1])


@needs_ffmpeg
@pytest.mark.skipif(
    not REFERENCE_MIX.exists(), reason="the d5c reference mix is not on this machine"
)
class TestFieldReferenceMix:
    def test_the_ad_reference_mix(self):
        r = qc.measure_loudness(str(REFERENCE_MIX), standard="web")
        assert r["integrated_lufs"] == -15.3  # levels.json reference_lufs
        assert r["lra_lu"] == 5.7
        assert r["true_peak_dbtp"] == -0.9
        assert r["within_tolerance"] is True  # -16 +/- 2
        assert r["true_peak_ok"] is False and r["flags"] == ["true_peak_over"]  # ceiling -1 dBTP

    def test_custom_target_of_the_ad(self):
        r = qc.measure_loudness(str(REFERENCE_MIX), target_lufs=-15)
        assert r["within_tolerance"] is True and r["deviation_lu"] == -0.3

    def test_sections_equal_the_field_numbers(self):
        spans = {"open": (0.0, 8.0), "body": (8.0, 28.0), "close": (28.0, 34.0)}
        rows = [{"name": k, "start_seconds": a, "end_seconds": b} for k, (a, b) in spans.items()]
        r = qc.measure_sections(str(REFERENCE_MIX), rows, close="close")
        for row in r["sections"]:
            a, b = spans[row["name"]]
            assert row["integrated_lufs"] == round(_field_lufs(REFERENCE_MIX, a, b - a), 1)
        assert r["whole_file"]["integrated_lufs"] == round(_field_lufs(REFERENCE_MIX), 1)


# ---------------------------------------------------------------------------
# W-010: native versus ffmpeg comparison. The Resolve half runs when Elioth hands Resolve back
# (cutmaster_analyze_audio_levels per loudness mode on one unprocessed item); this is the row
# builder it feeds, so every mode lands in api_verification.md in one shape.
# ---------------------------------------------------------------------------


def native_vs_ffmpeg_row(mode: str, native: dict | None, measured: dict) -> dict:
    """One api_verification.md row: Resolve's ``AnalyzeAudioLevels`` of *mode* beside ffmpeg's value.

    ``native`` is ``{"Integrated": LUFS, "TruePeak": dBFS}`` as Resolve returns it, ``-100.0``
    meaning "no level measured" (recorded as not measured, never as a loudness) or None for a
    refused mode; ``measured`` is the dict ``measure_loudness`` returned for the exported file.
    No pass/fail: the differences are the data.
    """

    def read(key):
        value = (native or {}).get(key)
        return None if value is None or value <= -100.0 else value

    n_i, n_tp = read("Integrated"), read("TruePeak")
    f_i, f_tp = measured["integrated_lufs"], measured["true_peak_dbtp"]
    return {
        "mode": mode,
        "native_integrated": n_i,
        "ffmpeg_integrated_lufs": f_i,
        "diff_lu": None if n_i is None or f_i is None else round(n_i - f_i, 1),
        "native_true_peak": n_tp,
        "ffmpeg_true_peak_dbtp": f_tp,
        "diff_db": None if n_tp is None or f_tp is None else round(n_tp - f_tp, 1),
        "measured": n_i is not None,
    }


class TestNativeComparisonRow:
    MEASURED = {"integrated_lufs": -21.1, "true_peak_dbtp": -18.1}

    def test_difference_is_native_minus_ffmpeg(self):
        row = native_vs_ffmpeg_row(
            "EBU R128", {"Integrated": -21.4, "TruePeak": -17.9}, self.MEASURED
        )
        assert (row["diff_lu"], row["diff_db"], row["measured"]) == (-0.3, 0.2, True)

    def test_minus_100_is_not_measured(self):
        row = native_vs_ffmpeg_row(
            "OP-59", {"Integrated": -100.0, "TruePeak": -100.0}, self.MEASURED
        )
        assert (
            row["measured"] is False and row["native_integrated"] is None and row["diff_lu"] is None
        )

    def test_a_refused_mode(self):
        assert native_vs_ffmpeg_row("True Peak", None, self.MEASURED)["measured"] is False

    @needs_ffmpeg
    def test_ffmpeg_half_on_the_known_file(self, media):
        row = native_vs_ffmpeg_row(
            "x", {"Integrated": -21.1, "TruePeak": -18.1}, qc.measure_loudness(media["sine"])
        )
        assert row["diff_lu"] == 0.0 and row["diff_db"] == 0.0
