"""L8-E-012: deterministic cut-point scorer. Properties first: never inside a word, offsets
bounded by the gap and the guard bands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutmaster_ai.cutmaster.analysis.cut_snap import (
    score_cut_point,
    snap_boundary,
    snap_plan_boundaries,
)
from cutmaster_ai.cutmaster.core.cuts import CutRecord
from cutmaster_ai.cutmaster.media.silence_gate import calibrate_gate, spans_below_gate

FIXTURES = Path(__file__).parent / "fixtures" / "speech"
FPS = 24.0


def _w(w, s, e):
    return {"word": w, "start_time": s, "end_time": e}


WORDS = [_w("one", 0.0, 0.5), _w("two", 1.5, 2.0), _w("three", 2.05, 2.5)]


def test_score_grammar_values():
    s, why = score_cut_point(1.0, WORDS)
    assert s == 1.0 and why == ["between words"]
    s, why = score_cut_point(1.0, WORDS, silences=[(0.6, 0.9)])
    assert s == 1.0 and "inside a silence" not in why  # the span stops short of 1.0
    s, why = score_cut_point(1.0, WORDS, silences=[(0.6, 0.9), (0.9, 1.1)])
    assert s == 3.0 and "inside a silence" in why
    s, why = score_cut_point(1.7, WORDS)
    assert s == -3.0 and why == ["inside a word"]


class _Pros:
    def __init__(self, breath=(), voiced=()):
        self.breath, self.voiced = breath, voiced

    def breath_at(self, t):
        return any(a <= t <= b for a, b in self.breath)

    def voiced_at(self, t):
        return any(a <= t <= b for a, b in self.voiced)


def test_breath_and_voicing_subtract():
    p = _Pros(breath=[(0.9, 1.1)], voiced=[(0.95, 1.05)])
    s, why = score_cut_point(1.0, WORDS, prosody=p)
    assert s == 1.0 - 1.5 - 2.0
    assert "inside a breath" in why and "inside voiced speech" in why


def test_start_moves_earlier_into_the_gap_but_keeps_its_guard_before_the_head():
    r = snap_boundary(1.5, "start", WORDS, fps=FPS, tightness="tight")
    assert r.snapped
    assert r.new_s < 1.5
    assert r.new_s <= 1.5 - 2 / FPS + 1e-9  # at least the 2-frame guard before the head
    assert r.new_s >= 0.5 + 4 / FPS - 1e-9  # at least the 4-frame guard after the tail before it
    assert r.offset_frames == round(r.new_s * FPS) - round(1.5 * FPS) < 0


def test_end_moves_later_into_the_gap_and_keeps_its_release():
    r = snap_boundary(0.5, "end", WORDS, fps=FPS, tightness="tight")
    assert r.snapped
    assert r.new_s >= 0.5 + 4 / FPS - 1e-9
    assert r.new_s <= 1.5 - 2 / FPS + 1e-9
    assert r.offset_frames > 0


def test_a_gap_that_cannot_hold_the_guards_keeps_the_verbatim_edge():
    # 0.05 s between "two" and "three" is 1.2 frames
    r = snap_boundary(2.05, "start", WORDS, fps=FPS)
    assert not r.snapped and r.offset_frames == 0 and r.new_s == 2.05
    assert "cannot hold" in r.reasons[0]


def test_not_on_a_word_edge_is_left_alone():
    r = snap_boundary(1.0, "start", WORDS, fps=FPS)
    assert not r.snapped and "not on a word head" in r.reasons[0]


def test_quietest_point_wins_inside_a_silence():
    env = [(round(i * 0.1, 1), -50.0) for i in range(30)]
    env[8] = (0.8, -40.0)
    env[12] = (1.2, -62.0)  # the trough, inside the 0.35 s window before the head at 1.5
    spans = [(0.5, 1.5)]
    r = snap_boundary(1.5, "start", WORDS, fps=FPS, silences=spans, envelope=env, tightness="tight")
    assert 1.2 <= r.new_s < 1.3
    assert any(x.startswith("quiet point") for x in r.reasons)
    assert r.confidence == "high"


def test_ties_prefer_the_smallest_move():
    # flat scores everywhere in the gap: the candidate nearest the verbatim edge wins
    r = snap_boundary(1.5, "start", WORDS, fps=FPS, tightness="tight")
    assert r.new_s == pytest.approx(1.5 - 2 / FPS, abs=1e-6)


def test_window_bounds_the_move():
    words = [_w("a", 0.0, 0.5), _w("b", 5.0, 5.5)]
    r = snap_boundary(5.0, "start", words, fps=FPS, window_s=0.35)
    assert 5.0 - r.new_s <= 0.35 + 1e-9


def test_property_never_inside_a_word_on_real_speech():
    d = json.loads((FIXTURES / "rep_promo_d5.json").read_text())
    words = [_w(w, s, e) for w, s, e in d["words"]]
    env = [tuple(x) for x in d["envelope"]]
    gate = calibrate_gate([db for _, db in env], "tight")
    spans = spans_below_gate(env, gate.gate_db)
    for fps in (24.0, 25.0, 29.97, 30.0, 60.0):
        for tightness in ("tight", "balanced", "generous"):
            for i, w in enumerate(words):
                for side, t in (("start", w["start_time"]), ("end", w["end_time"])):
                    r = snap_boundary(
                        t, side, words, fps=fps, silences=spans, envelope=env, tightness=tightness
                    )
                    assert abs(r.new_s - t) <= 0.35 + 1 / fps  # bounded by the window
                    if r.snapped:  # an unmoved edge can itself sit in an overlapping word
                        assert not any(
                            x["start_time"] + 1e-6 < r.new_s < x["end_time"] - 1e-6 for x in words
                        ), (i, side, fps, tightness)
                    if r.snapped and side == "start" and i > 0:
                        assert r.new_s >= words[i - 1]["end_time"] - 1e-6
                    if r.snapped and side == "end" and i + 1 < len(words):
                        assert r.new_s <= words[i + 1]["start_time"] + 1e-6


def test_plan_snap_returns_offsets_records_and_flags_a_missing_gate():
    segs = [{"start_s": 1.5, "end_s": 2.0}]
    out = snap_plan_boundaries(segs, WORDS, fps=FPS)  # no gate at all
    assert out["unverified"] and out["unverified"][0]["what"] == "cut_snap"
    assert out["offsets"][0]["start"]["snapped"]
    for r in out["cut_records"]:
        rec = CutRecord.from_dict(r)
        assert rec.kind == "director" and rec.action == "trim"
        assert rec.evidence["reasons"] and rec.evidence["boundary"] in ("start", "end")


def test_plan_snap_with_a_usable_gate_has_nothing_unverified():
    d = json.loads((FIXTURES / "rep_promo_d5.json").read_text())
    words = [_w(w, s, e) for w, s, e in d["words"]]
    env = [tuple(x) for x in d["envelope"]]
    gate = calibrate_gate([db for _, db in env], "tight")
    spans = spans_below_gate(env, gate.gate_db)
    segs = [{"start_s": 0.32, "end_s": 3.12}, {"start_s": 24.215, "end_s": 29.335}]
    out = snap_plan_boundaries(segs, words, fps=24, silences=spans, envelope=env, gate=gate)
    assert out["unverified"] == []
    assert len(out["offsets"]) == 2
    assert out["cut_records"]


def test_prosody_breath_steers_the_cut_away():
    words = [_w("a", 0.0, 0.5), _w("b", 2.0, 2.5)]
    breath = _Pros(breath=[(1.8, 1.95)])
    plain = snap_boundary(2.0, "start", words, fps=FPS, tightness="tight")
    steered = snap_boundary(2.0, "start", words, fps=FPS, tightness="tight", prosody=breath)
    assert plain.new_s > 1.8  # nearest the head, which sits inside the breath
    assert steered.new_s < 1.8  # leaves the breath: there is room before it inside the window
