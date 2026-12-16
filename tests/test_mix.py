"""L6-W-006 to L6-W-009: the mix planner and its measured render, with generated stems."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from tests._l6_media import bursts, needs_ffmpeg, silence, sine

from cutmaster_ai.errors import InvalidAddress, ResolveError
from cutmaster_ai.tools import audio_qc as qc
from cutmaster_ai.workflows import mix

SILENCE_LOG = """\
[silencedetect @ 0x1] silence_start: 0
[silencedetect @ 0x1] silence_end: 0.5 | silence_duration: 0.5
[silencedetect @ 0x1] silence_start: 2.5
[silencedetect @ 0x1] silence_end: 5 | silence_duration: 2.5
[silencedetect @ 0x1] silence_start: 7
"""


class TestWindows:
    def test_parse_closes_an_open_silence_at_the_end(self):
        assert mix.parse_silencedetect(SILENCE_LOG, 10.0) == [(0.0, 0.5), (2.5, 5.0), (7.0, 10.0)]

    def test_parse_ignores_other_filters_and_negative_starts(self):
        log = "[x] silence_start: 1\n[silencedetect @ 0x1] silence_start: -0.01\n[silencedetect @ 0x1] silence_end: 1 | d\n"
        assert mix.parse_silencedetect(log, 5.0) == [(0.0, 1.0)]

    def test_speech_is_the_complement_padded_by_attack_and_release(self):
        w, why = mix.duck_windows([(0.0, 0.5), (2.5, 5.0), (7.0, 10.0)], 10.0, 0.04, 0.45)
        assert why is None
        assert w == [{"start": 0.46, "end": 2.95}, {"start": 4.96, "end": 7.45}]

    def test_windows_that_overlap_after_padding_merge(self):
        w, _ = mix.duck_windows([(0.0, 0.5), (1.0, 1.2), (2.0, 3.0)], 3.0, 0.04, 0.45)
        assert w == [{"start": 0.46, "end": 2.45}]

    def test_no_silence_means_no_windows_invented(self):
        assert mix.duck_windows([], 10.0, 0.04, 0.45) == ([], "no_silence_found")

    def test_silence_everywhere_means_no_windows_invented(self):
        assert mix.duck_windows([(0.0, 10.0)], 10.0, 0.04, 0.45) == ([], "silence_everywhere")


@pytest.fixture(scope="module")
def stems(tmp_path_factory):
    from tests._l6_media import HAVE_FFMPEG

    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg not installed")
    root = tmp_path_factory.mktemp("l6mix")
    return {
        "dir": root,
        "dialogue": bursts(root / "dialogue.wav", freq=300),
        "dialogue2": bursts(root / "dialogue2.wav", freq=500, volume_db=-3),
        "music": sine(root / "music.wav", seconds=10, freq=200),
        "silent": silence(root / "silent.wav", 10),
        "tone": sine(root / "tone.wav", seconds=10, freq=300),
    }


@needs_ffmpeg
class TestPlan:
    def test_gains_and_windows_match_the_generator(self, stems):
        p = mix.plan_mix([stems["dialogue"]], stems["music"], standard="ebu_r128")
        # the bursts read as loud as they are while they speak (silence is gated out); target -23
        direct = qc.measure_loudness(stems["dialogue"])["integrated_lufs"]
        assert p["dialogue_gain_db"] == pytest.approx(-23.0 - direct, abs=0.1)
        direct_music = qc.measure_loudness(stems["music"])["integrated_lufs"]
        assert p["music_gain_db"] == pytest.approx(-23.0 - 12.0 - direct_music, abs=0.1)
        w = p["duck"]["windows"]
        assert len(w) == 2 and p["duck"]["gate_unusable"] is None
        for got, want in zip(w, [(0.46, 2.95), (4.96, 7.45)], strict=True):
            assert got["start"] == pytest.approx(want[0], abs=0.05)
            assert got["end"] == pytest.approx(want[1], abs=0.05)
        assert p["total_seconds"] == pytest.approx(10.0, abs=0.01)
        assert p["programme_trim_basis"] == "estimate" and p["programme_trim_db"] < 0

    def test_two_dialogue_stems_share_one_gain(self, stems):
        p = mix.plan_mix([stems["dialogue"], stems["dialogue2"]], standard="web")
        assert p["dialogue_bus"]["stems"] == 2 and len(p["dialogue"]) == 2
        assert p["music"] is None and p["music_gain_db"] is None
        assert p["programme_trim_db"] == 0.0

    def test_dialogue_gated_standard_is_never_trimmed(self, stems):
        p = mix.plan_mix([stems["dialogue"]], stems["music"], standard="ott_dialogue_gated")
        assert p["gated"] is True and p["programme_trim_db"] is None
        assert p["programme_trim_basis"] == "gated_standard_never_trimmed"
        assert p["dialogue_gain_db"] is not None

    def test_an_unanalysable_stem_is_skipped_with_a_reason(self, stems, tmp_path):
        p = mix.plan_mix(
            [stems["dialogue"], stems["silent"], str(tmp_path / "missing.wav")], target_lufs=-15
        )
        reasons = {os.path.basename(s["path"]): s["reason"] for s in p["skipped"]}
        assert reasons["silent.wav"] == "silent" and "No file" in reasons["missing.wav"]
        assert len(p["dialogue"]) == 1

    def test_all_dialogue_unusable(self, stems):
        p = mix.plan_mix([stems["silent"]], stems["music"], target_lufs=-15)
        assert p["dialogue_gain_db"] is None and p["duck"]["gate_unusable"] == "no_dialogue"
        assert p["warnings"] and p["music_gain_db"] is not None

    def test_a_gate_that_finds_no_silence_invents_no_windows(self, stems):
        p = mix.plan_mix([stems["tone"]], standard="web")
        assert p["duck"]["windows"] == [] and p["duck"]["gate_unusable"] == "no_silence_found"
        assert any("unusable" in w for w in p["warnings"])

    def test_a_gate_above_the_signal_finds_silence_everywhere(self, stems):
        p = mix.plan_mix([stems["dialogue"]], standard="web", gate_db=-5.0)
        assert p["duck"]["windows"] == [] and p["duck"]["gate_unusable"] == "silence_everywhere"

    def test_needs_a_target(self, stems):
        with pytest.raises(InvalidAddress, match="standard or a target_lufs"):
            mix.plan_mix([stems["dialogue"]])

    def test_dialogue_as_json_string_and_validation(self, stems):
        p = mix.plan_mix(json.dumps([stems["dialogue"]]), standard="web")
        assert len(p["dialogue"]) == 1
        with pytest.raises(InvalidAddress):
            mix.plan_mix([], standard="web")
        with pytest.raises(InvalidAddress):
            mix.plan_mix([stems["dialogue"]], standard="web", duck_ratio=50)

    def test_tool_returns_json(self, stems):
        out = json.loads(
            mix.cutmaster_plan_mix.__wrapped__([stems["dialogue"]], stems["music"], standard="web")
        )
        assert out["target"]["standard"] == "web"


@needs_ffmpeg
class TestRender:
    @pytest.fixture(scope="class")
    def rendered(self, stems, tmp_path_factory):
        plan = mix.plan_mix([stems["dialogue"]], stems["music"], target_lufs=-16)
        out = tmp_path_factory.mktemp("l6render") / "v1"
        return plan, mix.render_mix(plan, str(out)), out

    def test_achieved_loudness_is_within_a_tenth_of_the_target(self, rendered):
        plan, result, out = rendered
        assert result["achieved"]["integrated_lufs"] == pytest.approx(-16.0, abs=0.1)
        assert result["verdict"]["status"] == "pass"
        # the number reported is the number the file measures
        again = qc.measure_loudness(str(out / "reference-mix.wav"))
        assert again["integrated_lufs"] == result["achieved"]["integrated_lufs"]
        assert again["true_peak_dbtp"] == result["achieved"]["true_peak_dbtp"]

    def test_files_and_levels_json(self, rendered):
        plan, result, out = rendered
        names = sorted(os.listdir(out))
        assert names == [
            "dialogue-01-dialogue.wav",
            "levels.json",
            "music-ducked.wav",
            "reference-mix.wav",
        ]
        levels = json.loads((out / "levels.json").read_text())
        assert levels["plan"]["target"]["target_lufs"] == -16.0
        assert levels["offset_db"] == result["offset_db"]
        assert levels["reference_lufs"] == result["achieved"]["integrated_lufs"]
        assert levels["verdict"]["status"] == "pass" and levels["music_ducked"] is True

    def test_music_is_ducked_under_the_dialogue(self, rendered):
        _, _, out = rendered
        music = str(out / "music-ducked.wav")
        speaking = qc.measure_loudness(music, start_seconds=1.0, end_seconds=2.0)["integrated_lufs"]
        pause = qc.measure_loudness(music, start_seconds=3.0, end_seconds=4.0)["integrated_lufs"]
        assert pause - speaking > 2.0

    def test_an_existing_folder_with_files_is_refused(self, rendered):
        plan, _, out = rendered
        with pytest.raises(InvalidAddress, match="already holds files") as exc:
            mix.render_mix(plan, str(out))
        assert "-v2" in exc.value.remediation

    def test_the_folder_of_a_source_stem_is_refused(self, rendered, stems):
        plan, _, _ = rendered
        with pytest.raises(InvalidAddress, match="beside source media"):
            mix.render_mix(plan, str(stems["dir"]))

    def test_gated_standard_gets_no_offset(self, stems, tmp_path):
        plan = mix.plan_mix([stems["dialogue"]], stems["music"], standard="ott_dialogue_gated")
        r = mix.render_mix(plan, str(tmp_path / "gated"))
        assert r["offset_db"] is None and r["verdict"]["status"] == "not_graded"
        assert r["achieved"]["integrated_lufs"] is not None

    def test_true_peak_over_the_ceiling_is_reported_not_hidden(self, stems, tmp_path):
        plan = mix.plan_mix([stems["dialogue"]], stems["music"], standard="web")
        plan["target"]["max_true_peak_dbtp"] = -40.0
        r = mix.render_mix(plan, str(tmp_path / "tp"))
        assert r["verdict"]["true_peak_ok"] is False and "true_peak_over" in r["verdict"]["flags"]
        assert r["verdict"]["status"] == "fail"

    def test_a_limiter_bound_mix_says_so(self, stems, tmp_path):
        plan = mix.plan_mix([stems["tone"]], target_lufs=-16.0)
        r = mix.render_mix(plan, str(tmp_path / "loud"), limiter_ceiling=0.1)
        assert r["achieved"]["integrated_lufs"] < -20.0  # the ceiling wins over the target
        assert r["limiter_bound"] is True
        assert any("caps the loudness" in n for n in r["verdict"]["notes"])
        assert r["verdict"]["status"] == "fail"

    def test_unusable_gate_renders_music_unducked(self, stems, tmp_path):
        plan = mix.plan_mix([stems["tone"]], stems["music"], standard="web")
        r = mix.render_mix(plan, str(tmp_path / "plain"))
        assert r["music_ducked"] is False
        assert os.path.exists(tmp_path / "plain" / "music.wav")

    def test_plan_as_json_string_and_tool(self, stems, tmp_path):
        plan = mix.plan_mix([stems["dialogue"]], standard="web")
        out = json.loads(
            mix.cutmaster_render_mix.__wrapped__(json.dumps(plan), str(tmp_path / "t"))
        )
        assert out["verdict"]["status"] in {"pass", "fail"} and not os.path.exists(
            tmp_path / "t" / "_tmp"
        )

    def test_failed_render_leaves_no_folder(self, stems, tmp_path):
        plan = mix.plan_mix([stems["dialogue"]], standard="web")
        plan["dialogue"][0]["path"] = stems["dir"].as_posix() + "/gone.wav"
        with pytest.raises(ResolveError):
            mix.render_mix(plan, str(tmp_path / "bad"))
        assert not os.path.exists(tmp_path / "bad")

    def test_bad_plans(self, tmp_path):
        with pytest.raises(InvalidAddress):
            mix.render_mix({"target": {"target_lufs": -16}}, str(tmp_path / "x"))
        with pytest.raises(InvalidAddress):
            mix.render_mix({}, str(tmp_path / "x"))
        with pytest.raises(InvalidAddress):
            mix.render_mix([], str(tmp_path / "x"))


class TestRegistration:
    def test_classes(self):
        from cutmaster_ai.safety import classes

        assert classes.classify("cutmaster_plan_mix").read_only
        c = classes.classify("cutmaster_render_mix")
        assert c.cls == classes.WRITE and not c.destructive

    def test_no_resolve_calls(self):
        src = Path(mix.__file__).read_text(encoding="utf-8")
        assert "_boilerplate" not in src and "get_resolve" not in src


# V4: the d5c stems of the Walk the Show ad (L6-W-006, L6-W-007). A record next to the field's
# levels.json, not a pass/fail on the rule: the field applies one offset (4.4 dB) to the whole mix.
D5C_TMP = (
    Path.home()
    / "storemingle-media"
    / "ads"
    / "walk-the-show"
    / "edit-kit"
    / "07-finish-d5c"
    / "_tmp"
)


@needs_ffmpeg
@pytest.mark.skipif(
    not (D5C_TMP / "a1-takes.wav").exists(), reason="the d5c stems are not on this machine"
)
def test_the_ad_stems_plan_and_render_land_near_the_field_numbers(tmp_path):
    dialogue = [
        str(D5C_TMP / n)
        for n in (
            "a1-takes.wav",
            "narr-store-mingle.wav",
            "narr-close.wav",
            "vo-ray-on-store-mingle.wav",
        )
    ]
    plan = mix.plan_mix(dialogue, str(D5C_TMP / "music-ducked.wav"), target_lufs=-15)
    assert plan["skipped"] == []
    assert plan["dialogue_gain_db"] == pytest.approx(4.4, abs=0.5)  # levels.json a1_gain_db 4.4
    r = mix.render_mix(plan, str(tmp_path / "d5c"))
    # levels.json reference_lufs is -15.3 (the hand mix). The refinement loop rewrites the mix
    # each pass and reaches the -15 target; an earlier version re-measured an unrewritten file
    # and reported the limiter as the cap.
    assert r["achieved"]["integrated_lufs"] == pytest.approx(-15.0, abs=0.3)
