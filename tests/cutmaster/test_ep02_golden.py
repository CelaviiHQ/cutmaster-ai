"""L8-E-029: Ep02 regression gate, the offline half.

``fixtures/ep02_golden.json`` holds the executor input of two saved Ep02 runs (secondary-layer
toggle on and off), sanitised, with the summary ``execute_plan`` reported when they were
replayed against the fake world below. After each Phase 5 step the replay must either match
or differ in a way that step predicts; a deliberate change updates the file with
``CUTMASTER_UPDATE_GOLDEN=1 uv run pytest tests/cutmaster/test_ep02_golden.py``, and the diff
is the review.

What this does not cover, and stays pending (V4): a live Ep02 run on Resolve, which also gives
the ``cut_records`` summary and the marker list from a real analyze. ``scrub_counts`` in the
file is the baseline those counts are compared with.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from tests.cutmaster._l8_fakes import PlacingPool, Project, Tl, clip

from cutmaster_ai.cutmaster.core import execute
from cutmaster_ai.cutmaster.core.execute import execute_plan

GOLDEN = Path(__file__).parent / "fixtures" / "ep02_golden.json"


class Resolve:
    def GetVersionString(self):
        return "21.2.1.7"


def summarize(result: dict) -> dict:
    """The parts of an execute result a regression should pin (no ids, no timestamps)."""
    acc = result["accounting"]
    return {
        "appended": result["appended"],
        "markers_added": result["markers_added"],
        "markers_skipped": len(result["markers_skipped"]),
        "format_verified": result["format"]["verified"],
        "secondary": {
            "enabled": result["secondary_layers"]["enabled"],
            "appended": result["secondary_layers"]["appended"],
            "warnings": len(result["secondary_layers"]["warnings"]),
        },
        "accounting": {
            "verified": acc["verified"],
            "tracks": {
                kind: {k: acc["tracks"][kind][k] for k in ("planned", "placed", "delta")}
                for kind in ("video", "audio")
            },
            "duration": acc["duration"],
            "pieces_mismatched": acc["pieces"]["mismatched"],
            "gaps": acc["gaps"]["count"],
            "overlaps": acc["overlaps"]["count"],
            "audio_mirrored": acc["audio_mirrored"],
            "durable": acc["durable"],
            "source_unchanged": acc["source_unchanged"],
        },
        "handles": {
            "checked": result["handles"]["checked"],
            "findings": len(result["handles"]["findings"]),
            "unverified": len(result["handles"]["unverified"]),
        },
        "plan_fingerprint": result["plan_fingerprint"],
    }


def replay(case: dict, monkeypatch) -> dict:
    plan = case["plan"]
    top = max(s["source_out_frame"] for s in plan["resolved_segments"])
    clips = [
        clip(alias, FPS=case["timeline_fps"], Frames=str(top + 500)) for alias in case["sources"]
    ]
    src = Tl(uid="src", name="Timeline 2 - Audio Mixed", fps=case["timeline_fps"], start=107892)
    project = Project([src])
    pool = PlacingPool(project, clips, new_fps=case["timeline_fps"])
    monkeypatch.setattr(execute, "_boilerplate", lambda: (Resolve(), project, pool))
    monkeypatch.setattr(
        execute,
        "snapshot_project",
        lambda *a, **kw: {"path": "/tmp/x.drp", "size_kb": 1.0, "project": "P", "label": "l"},
    )
    run = {
        "run_id": case["run_id"],
        "timeline_name": "Timeline 2 - Audio Mixed",
        "audio_track": 1,
        "plan": plan,
    }
    return summarize(execute_plan(run))


def _golden() -> dict:
    return json.loads(GOLDEN.read_text())


@pytest.mark.parametrize("name", ["toggle_on", "toggle_off"])
def test_ep02_replay_matches_the_golden(name, monkeypatch):
    doc = _golden()
    got = replay(doc["cases"][name], monkeypatch)
    if os.environ.get("CUTMASTER_UPDATE_GOLDEN"):
        doc["cases"][name]["expected"] = got
        GOLDEN.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    assert got == _golden()["cases"][name]["expected"]


def test_the_golden_has_no_transcript_text_or_media_names():
    text = GOLDEN.read_text()
    for case in json.loads(text)["cases"].values():
        assert all(s["reason"] == "" for s in case["plan"]["resolved_segments"])
        assert all(m["note"] == "" for m in case["plan"]["markers"]["markers"])
        assert all(a.startswith("SRC") for a in case["sources"])
    assert ".MP4" not in text and "DJI" not in text


def test_the_two_cases_differ_where_the_toggle_says_they_should():
    cases = _golden()["cases"]
    assert cases["toggle_on"]["plan"]["user_settings"]["preserve_secondary_tracks"] is True
    assert cases["toggle_off"]["plan"]["user_settings"]["preserve_secondary_tracks"] is False
