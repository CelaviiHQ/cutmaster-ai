"""L8-E-029: the live baseline that replaces the Ep02 comparison.

``fixtures/live_dji_baseline.json`` is what a real analyze, build-plan and execute reported on
Resolve 21.2.1.7 for one real talking-head take (2026-12-16). It sits next to the offline Ep02
golden. The repo is public, so it holds counts, timings and fixed strings only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "live_dji_baseline.json"
_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]*$")


def _strings(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str):
        yield node


def _doc() -> dict:
    return json.loads(FIXTURE.read_text())


def test_the_baseline_holds_no_prose_or_media_names():
    doc = _doc()
    for part in ("source", "analyze", "cases"):
        for value in _strings(doc[part]):
            if part == "source" and " " in value:
                continue  # the one free-text field names the media kind, not a file
            assert _TOKEN.match(value), value


def test_the_baseline_adds_up():
    doc = _doc()
    counts = doc["analyze"]["scrub_counts"]
    assert (
        counts["kept"] + counts["restart"] + counts["filler"] + counts["dead_air"]
        == counts["original"]
    )
    for case in doc["cases"].values():
        ex = case["expected"]
        assert ex["accounting"]["verified"] is True
        assert ex["appended"] == case["segments"]
        assert ex["markers_added"] == len(case["markers"])
        assert case["cut_records"]["count"] == len(case["cut_records"]["spans"])
