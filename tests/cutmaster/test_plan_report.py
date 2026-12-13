"""L8-E-017: the plan and execution report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutmaster_ai.cutmaster.core import report, state

FIXTURES = Path(__file__).parent / "fixtures"


def _rec(kind, start, end, action="remove", confidence="high", why="", **evidence):
    return {
        "kind": kind,
        "span": [start, end],
        "action": action,
        "confidence": confidence,
        "rationale": why,
        "evidence": evidence,
    }


def fixture_run() -> dict:
    return {
        "run_id": "abcdef012345",
        "timeline_name": "Ep02",
        "cut_records": [
            _rec("filler", 4.0, 4.4, why="filler: um"),
            _rec("restart", 10.0, 12.5, confidence="medium", why="restart: we are going"),
            _rec(
                "silence",
                30.0,
                38.0,
                confidence="medium",
                why="dead space 8.0 s",
                marginal=True,
                marginal_reason="gate separated by 9 dB, under the 12 dB floor",
            ),
            _rec(
                "false_start", 50.0, 50.6, action="flag", confidence="low", why="single-word repeat"
            ),
            _rec("pause", 60.0, 61.0, confidence="low", why="long pause after a comma"),
            _rec("director", 0.0, 20.0, action="keep", confidence=None, why="the hook"),
            _rec(
                "pause", 70.0, 70.3, action="snap", confidence="high", why="cut moved into the gap"
            ),
        ],
        "unverified": [{"what": "silence gate calibration", "why": "no audio was extracted"}],
        "skipped": [{"what": "false start at 55.2 s", "why": "inside a quoted line"}],
        "execute": {
            "accounting": {
                "verified": False,
                "readback": True,
                "durable": "not_checked",
                "durable_note": "durability not checked: untitled project",
                "source_unchanged": True,
                "notes": ["PLACED COUNT DISAGREES WITH THE PLAN: video 1 planned 9, placed 8"],
                "warnings": ["source timeline changed since analysis"],
            },
            "handles": {
                "checked": 2,
                "findings": [
                    {
                        "index": 0,
                        "source_item_name": "A001",
                        "head_frames": 0,
                        "tail_frames": 500,
                        "floor": "picture",
                        "side": "head",
                    }
                ],
                "unverified": [
                    {
                        "what": "handles of segment 3 (B002)",
                        "why": "the source clip's length (Frames) could not be read",
                    }
                ],
            },
        },
    }


def test_markdown_snapshot():
    out = report.render_plan_report(fixture_run())
    path = FIXTURES / "plan_report_fixture.md"
    if not path.exists():  # first run writes it; review the file, then keep it
        path.write_text(out["markdown"])
    assert out["markdown"] == path.read_text()


def test_sections_say_what_changes_what_was_left_alone_and_what_needs_a_human():
    sec = report.render_plan_report(fixture_run())["sections"]
    assert [r["kind"] for r in sec["what_changes"]] == [
        "filler",
        "restart",
        "silence",
        "pause",
        "pause",
    ]
    assert sec["summary"]["lift_count"] == 4
    assert sec["summary"]["estimated_seconds_removed"] == pytest.approx(0.4 + 2.5 + 8.0 + 1.0)
    assert [x["kind"] for x in sec["summary"]["largest_lifts"]] == [
        "silence",
        "restart",
        "pause",
        "filler",
    ]
    assert sec["summary"]["source_unchanged"] is True
    assert "not modified" in sec["summary"]["note"]
    left = [x["what"] for x in sec["left_alone"]]
    assert "false start at 55.2 s" in left and any(w.startswith("false_start at") for w in left)
    needs = " | ".join(f"{x['what']}: {x['why']}" for x in sec["needs_human"])
    for expected in (
        "low-confidence pause",  # a low-confidence call
        "marginal gate for silence",  # E-010
        "handles of segment 0 (A001)",  # E-016
        "PLACED COUNT DISAGREES WITH THE PLAN",  # E-002
        "source timeline changed since analysis",  # E-005
    ):
        assert expected in needs, expected
    assert [x["what"] for x in sec["not_verified"]] == [
        "silence gate calibration",
        "handles of segment 3 (B002)",
        "that the placements survive a save",
    ]
    assert sec["verified"] is False


def test_not_analysed_is_never_folded_into_clean():
    sec = report.render_plan_report({"run_id": "abcdef012345"})["sections"]  # an old run
    assert sec["verified"] is False
    assert sec["not_verified"][0]["what"] == "cut records"
    md = report.render_plan_report({"run_id": "abcdef012345"})["markdown"]
    assert md.index("NOT VERIFIED") < md.index("## What changes")


def test_a_run_with_everything_checked_is_verified_true():
    run = {
        "cut_records": [_rec("filler", 1, 2)],
        "unverified": [],
        "execute": {
            "accounting": {
                "verified": True,
                "readback": True,
                "durable": True,
                "source_unchanged": True,
                "notes": [],
                "warnings": [],
            }
        },
    }
    out = report.render_plan_report(run)
    assert out["sections"]["verified"] is True
    assert "NOT VERIFIED" not in out["markdown"]
    assert "Every check this report knows about ran." in out["markdown"]


def test_no_execution_yet_is_unknown_not_verified():
    sec = report.render_plan_report({"cut_records": [_rec("filler", 1, 2)]})["sections"]
    assert sec["verified"] is None


def test_unreadable_placement_is_listed_as_not_verified_never_as_a_disagreement():
    run = {
        "cut_records": [],
        "execute": {
            "accounting": {
                "verified": False,
                "readback": False,
                "notes": ["placement not verified: boom"],
                "warnings": [],
            }
        },
    }
    sec = report.render_plan_report(run)["sections"]
    assert any(
        x["what"] == "placement on the new timeline" and "boom" in x["why"]
        for x in sec["not_verified"]
    )
    assert sec["needs_human"] == []


def test_overlapping_lifts_are_counted_once():
    run = {"cut_records": [_rec("filler", 1, 3), _rec("pause", 2, 4), _rec("filler", 10, 11)]}
    assert report.render_plan_report(run)["sections"]["summary"]["estimated_seconds_removed"] == 4.0


def test_the_abstention_lines_are_always_there():
    md = report.render_plan_report({"cut_records": []})["markdown"]
    assert "Fluency is not performance" in md and "Relevance was not re-scored" in md


def test_pure_inputs_are_not_mutated():
    run = fixture_run()
    before = json.dumps(run, sort_keys=True)
    report.render_plan_report(run)
    assert json.dumps(run, sort_keys=True) == before


def test_plan_report_for_run_reads_the_record_and_checks_the_id(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    run = state.new_run("Ep02")
    run["cut_records"] = [_rec("filler", 1, 2)]
    state.save(run)
    assert report.plan_report_for_run(run["run_id"]).startswith("# Plan report: Ep02")
    assert (
        json.loads(report.plan_report_for_run(run["run_id"], "json"))["summary"]["lift_count"] == 1
    )
    with pytest.raises(ValueError):
        report.plan_report_for_run("../etc/passwd")
    with pytest.raises(LookupError):
        report.plan_report_for_run("0" * 12)
    with pytest.raises(ValueError):
        report.plan_report_for_run(run["run_id"], "pdf")
