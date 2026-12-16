"""L8-E-013. Measured first (24 provider trials, real speech spliced as sentence + pause +
sentence): no word over 1.2 s in Deepgram Nova-3 or Gemini 3.1 flash-lite, so the long-word
flag is not implemented; Gemini left the repeated sentence out of the transcript in 6 of 9
full repeats and Deepgram in 0 of 9. The detector here finds that: loud audio no word covers.
The fixture holds the recorded transcripts and the envelope of each spliced file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutmaster_ai.cutmaster.analysis.swallowed_retakes import find_unexplained_speech
from cutmaster_ai.cutmaster.core.cuts import CutRecord, Unverified
from cutmaster_ai.cutmaster.media.silence_gate import GateResult, calibrate_gate

FIXTURES = Path(__file__).parent / "fixtures" / "speech"
TRIALS = json.loads((FIXTURES / "spliced_retakes.json").read_text())["trials"]


def _words(rows):
    return [{"word": w, "start_time": s, "end_time": e} for w, s, e in rows]


def _check(name, provider):
    t = TRIALS[name]
    env = [tuple(x) for x in t["envelope"]]
    gate = calibrate_gate([db for _, db in env], "tight")
    return find_unexplained_speech(_words(t[provider]), env, gate)


@pytest.mark.parametrize("name", sorted(TRIALS))
def test_no_provider_returned_a_word_over_1_2_seconds(name):
    # The negative result that closes the Whisper-style artifact: recorded, not assumed.
    for provider in ("deepgram", "gemini"):
        assert max(e - s for _, s, e in TRIALS[name][provider]) < 1.2


@pytest.mark.parametrize("name", ["trial_a.wav", "trial_b.wav", "trial_c.wav"])
def test_a_repeat_the_transcript_dropped_is_found_in_the_audio(name):
    r = _check(name, "gemini")
    assert len(TRIALS[name]["gemini"]) < 2 * TRIALS[name]["sentence_words"]  # it did drop it
    assert len(r["spans"]) == 1
    a, b = r["spans"][0]
    assert b - a >= 1.0
    (u,) = r["unverified"]
    assert "swallowed retake" in u["why"] and "check by ear" in u["why"]
    Unverified(**u)
    (rec,) = [CutRecord.from_dict(x) for x in r["cut_records"]]
    assert rec.action == "flag" and rec.confidence == "low"  # never a cut point


@pytest.mark.parametrize("name", ["trial_a.wav", "trial_b.wav", "trial_c.wav"])
def test_a_transcript_that_kept_the_repeat_raises_nothing(name):
    r = _check(name, "deepgram")
    assert r["spans"] == [] and r["unverified"] == [] and r["cut_records"] == []


def test_unusable_gate_reports_the_check_did_not_run_rather_than_clean():
    gate = GateResult(None, None, None, False, "no audio envelope", False, 2, 4)
    r = find_unexplained_speech([], [(0.0, -20.0)], gate)
    assert r["spans"] == []
    (u,) = r["unverified"]
    assert u["what"] == "swallowed_retake_check" and "not run" in u["why"]
    assert find_unexplained_speech([], [], None)["unverified"]


def test_word_padding_keeps_loose_stt_edges_from_raising_flags():
    env = [(round(i * 0.1, 1), -20.0 if i < 20 else -70.0) for i in range(40)]
    gate = calibrate_gate([db for _, db in env], "tight")
    # words end at 1.9 s but the loud audio runs to 2.0 s: covered by the 0.15 s pad
    assert find_unexplained_speech(_words([("a", 0.0, 1.9)]), env, gate)["spans"] == []
    # a word that stops at 0.5 s leaves 1.5 s of loud audio unexplained
    r = find_unexplained_speech(_words([("a", 0.0, 0.5)]), env, gate)
    assert len(r["spans"]) == 1 and r["spans"][0][1] - r["spans"][0][0] >= 1.0
