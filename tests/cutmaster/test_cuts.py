"""L8-E-006: typed cut records, unverified/skipped, and the Gemini contract they must not touch."""

from __future__ import annotations

import hashlib
import json

import pytest

from cutmaster_ai.cutmaster.analysis.scrubber import ScrubParams, scrub
from cutmaster_ai.cutmaster.core import cuts, state
from cutmaster_ai.cutmaster.core.director import CutSegment, DirectorPlan


def _w(word, start, end):
    return {"word": word, "start_time": start, "end_time": end, "speaker_id": "S1"}


def test_cutsegment_schema_is_what_gemini_was_asked_for_before_records_existed():
    """Extra fields on CutSegment would change the model's response_schema (E-006)."""
    schema = CutSegment.model_json_schema()
    assert set(schema["properties"]) == {"start_s", "end_s", "reason", "arc_role"}
    assert schema["required"] == ["start_s", "end_s"]
    canon = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest()[:16] == "e4780db7efd17dfd"
    assert set(DirectorPlan.model_fields) == {"hook_index", "selected_clips", "reasoning"}


def test_record_round_trips_through_to_dict_and_state_save_load(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    rec = cuts.CutRecord(
        kind="false_start",
        span=(1.25, 2.5),
        action="remove",
        confidence="medium",
        rationale="repeated 'we are going'",
        evidence={"n": 3, "gap_s": 0.4},
    )
    run = state.new_run("T")
    cuts.set_stage_records(run, "scrubber", [rec])
    cuts.add_unverified(run, [cuts.Unverified(what="silence gate", why="no audio extracted")])
    cuts.add_skipped(run, [cuts.Skipped(what="single-word repeat at 4.0s", why="flagged only")])
    state.save(run)
    loaded = state.load(run["run_id"])
    assert loaded["cut_records"][0]["span"] == [1.25, 2.5]
    back = cuts.CutRecord.from_dict(loaded["cut_records"][0])
    assert back.kind == "false_start" and back.span == (1.25, 2.5)
    assert back.evidence == {"n": 3, "gap_s": 0.4, "stage": "scrubber"}
    assert loaded["unverified"] == [{"what": "silence gate", "why": "no audio extracted"}]
    assert loaded["skipped"][0]["why"] == "flagged only"


def test_a_stage_that_runs_again_replaces_its_own_records_only():
    run = {}
    a = cuts.CutRecord(kind="filler", span=(0, 1), action="remove", confidence="high")
    b = cuts.CutRecord(kind="pause", span=(2, 3), action="remove", confidence="medium")
    cuts.set_stage_records(run, "scrubber", [a])
    cuts.set_stage_records(run, "tightener", [b])
    cuts.set_stage_records(run, "scrubber", [a, a])
    stages = [r["evidence"]["stage"] for r in run["cut_records"]]
    assert stages == ["tightener", "scrubber", "scrubber"]


def test_unverified_is_kept_once():
    run = {}
    u = cuts.Unverified(what="x", why="y")
    cuts.add_unverified(run, [u, u])
    cuts.add_unverified(run, [u])
    assert run["unverified"] == [{"what": "x", "why": "y"}]


def test_inverted_span_is_refused_and_actions_other_stages_use_are_accepted():
    with pytest.raises(ValueError):
        cuts.CutRecord(kind="pause", span=(3, 1), action="remove")
    for action in ("remove", "trim", "keep", "flag", "snap", "mark"):
        cuts.CutRecord(kind="pause", span=(1, 1), action=action)
    # the detectors build plain dicts (analysis/_records.py) that this class validates
    cuts.CutRecord(
        **{
            "kind": "silence",
            "span": [1.0, 2.0],
            "action": "remove",
            "confidence": "low",
            "rationale": "r",
            "evidence": {"reasons": ["a"]},
        }
    )


def test_scrub_removals_become_one_record_per_run_of_adjacent_words():
    words = [
        _w("so", 0.0, 0.3),
        _w("um", 0.4, 0.6),
        _w("we", 1.0, 1.2),
        _w("are", 1.2, 1.4),
        _w("going", 1.4, 1.7),
        _w("we", 1.8, 2.0),
        _w("are", 2.0, 2.2),
        _w("going", 2.2, 2.5),
        _w("home", 2.6, 3.0),
        _w("uh", 3.1, 3.2),
    ]
    result = scrub(words, ScrubParams())
    recs = cuts.records_from_scrub(result.removed, result.kept)
    by_kind = {r.kind: r for r in recs}
    assert [r.kind for r in recs] == ["filler", "restart", "filler"]
    restart = by_kind["restart"]
    assert restart.span == (1.0, 1.7) and restart.action == "remove"
    assert restart.confidence == "medium" and restart.evidence["words"] == ["we", "are", "going"]
    assert recs[0].confidence == "high" and recs[0].span == (0.4, 0.6)
    assert all(r.confidence for r in recs)


def test_a_kept_word_between_two_removed_words_keeps_them_apart():
    kept = [_w("keep", 1.0, 1.2)]
    removed = [
        {**_w("um", 0.5, 0.9), "_reason": "filler"},
        {**_w("uh", 1.3, 1.5), "_reason": "filler"},
    ]
    assert len(cuts.records_from_scrub(removed, kept)) == 2
    assert len(cuts.records_from_scrub(removed, [])) == 1  # without kept words they are adjacent


def test_director_picks_are_records_with_no_confidence():
    picks = cuts.records_from_director(
        [
            CutSegment(start_s=1, end_s=4, reason="the hook", arc_role="hook"),
            {"start_s": 5, "end_s": 6},
        ]
    )
    assert [p.kind for p in picks] == ["director", "director"]
    assert picks[0].action == "keep" and picks[0].confidence is None
    assert picks[0].rationale == "the hook" and picks[0].evidence == {"arc_role": "hook"}
    assert picks[1].span == (5.0, 6.0)


# --- wiring of what the detectors produce (E-007..E-015) -----------------------------


def test_false_starts_are_false_start_records_with_their_evidence():
    words = [
        _w("I", 0.0, 0.2),
        _w("was", 0.2, 0.4),
        _w("I", 0.5, 0.7),
        _w("was", 0.7, 0.9),
        _w("going", 0.9, 1.2),
    ]
    result = scrub(words, ScrubParams())
    (rec,) = cuts.records_from_scrub(result.removed, result.kept)
    assert rec.kind == "false_start" and rec.confidence == "medium" and rec.span == (0.0, 0.4)
    assert rec.evidence["n"] == 2 and rec.evidence["gap_s"] == 0.1


def test_single_word_repeats_are_flagged_records_not_removals():
    words = [_w("very", 0.0, 0.3), _w("very", 0.35, 0.6), _w("good", 0.7, 1.0)]
    result = scrub(words, ScrubParams())
    assert result.removed == [] and len(result.flagged) == 1
    recs = cuts.scrub_stage_records(result)
    assert [(r.kind, r.action, r.confidence) for r in recs] == [("false_start", "flag", "low")]
    # with removal switched on there is one removal record, not two
    result = scrub(words, ScrubParams(remove_single_word_repeats=True))
    recs = cuts.scrub_stage_records(result)
    assert [(r.kind, r.action, r.confidence) for r in recs] == [("false_start", "remove", "low")]


def test_snap_run_plan_stores_records_and_unverified_and_returns_offsets():
    words = [_w("hello", 1.0, 1.4), _w("there", 1.5, 1.9), _w("friend", 3.0, 3.4)]
    run = {"scrubbed": words}  # no gate, no envelope: scored on word gaps alone
    offsets = cuts.snap_run_plan(run, [CutSegment(start_s=1.0, end_s=1.95)], 24.0)
    assert offsets[0]["index"] == 0 and "offset_frames" in offsets[0]["start"]
    assert any(u["what"] == "cut_snap" for u in run["unverified"])
    for r in run.get("cut_records", []):
        assert r["evidence"]["stage"] == "cut_snap"
        cuts.CutRecord.from_dict(r)


def test_rebuild_drops_the_stage_notes_of_the_last_build_and_keeps_analyze_notes():
    # Live 2026-12-15: three /build-plan calls on one run at different tightness left the first
    # build's "kept as breathing room" lines on the later plans, because only cut_records were
    # replaced per stage.
    run: dict = {}
    cuts.add_unverified(run, [cuts.Unverified(what="silence gate", why="no audio extracted")])
    cuts.add_skipped(run, [cuts.Skipped(what="pause 1", why="0.3 s x 2.5", stage="tighten")])
    cuts.add_unverified(
        run, [cuts.Unverified(what="cut_snap", why="word gaps only", stage="cut_snap")]
    )
    for stage in ("director", "tighten", "cut_snap"):
        cuts.drop_stage_notes(run, stage)
    assert run["skipped"] == []
    assert run["unverified"] == [{"what": "silence gate", "why": "no audio extracted"}]
    cuts.add_skipped(run, [cuts.Skipped(what="pause 1", why="0.3 s x 1", stage="tighten")])
    assert run["skipped"] == [{"what": "pause 1", "why": "0.3 s x 1", "stage": "tighten"}]


def test_drop_stage_notes_is_a_no_op_on_a_run_without_notes():
    run: dict = {}
    cuts.drop_stage_notes(run, "tighten")
    assert run == {}
