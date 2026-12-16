"""L8-E-011: dead-space marker planner (pure)."""

from __future__ import annotations

import json
from pathlib import Path

from cutmaster_ai.cutmaster.analysis.dead_space import plan_dead_space_markers
from cutmaster_ai.cutmaster.analysis.marker_agent import MarkerSuggestion
from cutmaster_ai.cutmaster.core.cuts import CutRecord, Skipped
from cutmaster_ai.cutmaster.media.silence_gate import GateResult, calibrate_gate, spans_below_gate

FIXTURES = Path(__file__).parent / "fixtures" / "speech"


def _gate(marginal=False, usable=True, reason=""):
    return GateResult(-35.0 if usable else None, -60.0, -20.0, usable, reason, marginal, 2, 4)


def _w(w, s, e):
    return {"word": w, "start_time": s, "end_time": e}


WORDS = [_w("Hello", 0.0, 1.0), _w("there", 3.0, 3.5)]


def test_confident_gate_gives_a_red_marker_for_the_strippable_part():
    out = plan_dead_space_markers(WORDS, [(1.0, 3.0)], _gate(), "tight", fps=24)
    (m,) = out["markers"]
    assert m["color"] == "Red"
    # 4 frames after "Hello", 2 frames before "there": 1.1667 .. 2.9167 s
    assert m["at_s"] == round(1.0 + 4 / 24, 3)
    assert m["duration_frames"] == round((2.0 - 6 / 24) * 24)
    assert "between 'Hello' and 'there'" in m["note"]
    assert out["skipped"] == []


def test_marginal_gate_gives_yellow_and_says_to_confirm_by_ear():
    out = plan_dead_space_markers(WORDS, [(1.0, 3.0)], _gate(marginal=True), "tight")
    (m,) = out["markers"]
    assert m["color"] == "Yellow"
    assert "confirm by ear" in m["note"]
    assert out["cut_records"][0]["evidence"]["marginal"] is True
    assert out["cut_records"][0]["confidence"] == "low"


def test_unusable_or_missing_gate_marks_nothing_and_reports_it_not_clean():
    for gate in (_gate(usable=False, reason="room tone and speech are only 4.0 dB apart"), None):
        out = plan_dead_space_markers(WORDS, [(1.0, 3.0)], gate, "tight")
        assert out["markers"] == []
        (s,) = out["skipped"]
        assert s["why"].startswith("not marked clean")
        Skipped(**s)


def test_silence_shorter_than_the_strippable_minimum_is_not_marked():
    # 0.6 s silence minus guards (0.25 s) leaves 0.35 s: over tight's 0.3, under balanced's 0.4
    words = [_w("a", 0.0, 1.0), _w("b", 1.6, 2.0)]
    assert len(plan_dead_space_markers(words, [(1.0, 1.6)], _gate(), "tight")["markers"]) == 1
    assert plan_dead_space_markers(words, [(1.0, 1.6)], _gate(), "balanced")["markers"] == []


def test_silence_that_stt_covers_with_a_word_is_skipped_not_marked():
    words = [_w("long", 0.0, 3.0), _w("word", 3.0, 3.4)]
    out = plan_dead_space_markers(words, [(1.0, 2.8)], _gate(), "tight")
    assert out["markers"] == []
    assert "disagree" in out["skipped"][0]["why"]


def test_marker_stops_at_the_word_that_runs_into_a_silence():
    # STT: "tail" ends at 1.4 although the audio is quiet from 1.0: only 1.4+ is strippable
    words = [_w("a", 0.0, 1.0), _w("tail", 1.0, 1.4), _w("b", 3.0, 3.4)]
    out = plan_dead_space_markers(words, [(1.0, 3.0)], _gate(), "tight", fps=24)
    (m,) = out["markers"]
    assert m["at_s"] >= 1.4 + 4 / 24 - 0.001


def test_head_and_tail_silence_have_no_guard_on_the_open_side():
    words = [_w("x", 2.0, 2.5)]
    out = plan_dead_space_markers(words, [(0.0, 2.0)], _gate(), "tight", fps=24)
    (m,) = out["markers"]
    assert m["at_s"] == 0.0 and "head of the audio" in m["note"]
    out = plan_dead_space_markers(words, [(2.5, 5.0)], _gate(), "tight", fps=24)
    assert "tail of the audio" in out["markers"][0]["note"]


def test_marker_shape_is_a_marker_suggestion_and_records_are_typed():
    out = plan_dead_space_markers(WORDS, [(1.0, 3.0)], _gate(), "tight")
    for m in out["markers"]:
        MarkerSuggestion(**m)
    for r in out["cut_records"]:
        rec = CutRecord.from_dict(r)
        assert rec.kind == "silence" and rec.action == "flag"  # nothing is cut


def test_real_speech_markers_never_land_on_a_word():
    d = json.loads((FIXTURES / "rep_promo_d5.json").read_text())
    words = [_w(w, s, e) for w, s, e in d["words"]]
    env = [tuple(x) for x in d["envelope"]]
    gate = calibrate_gate([db for _, db in env], "tight")
    out = plan_dead_space_markers(words, spans_below_gate(env, gate.gate_db), gate, "tight")
    assert out["markers"]  # the file has pauses
    for m in out["markers"]:
        a, b = m["at_s"], m["at_s"] + m["duration_frames"] / 24
        assert not any(w["start_time"] < b - 1e-6 and w["end_time"] > a + 1e-6 for w in words)
    # and the planner is honest about the silences it declined
    assert out["skipped"]
