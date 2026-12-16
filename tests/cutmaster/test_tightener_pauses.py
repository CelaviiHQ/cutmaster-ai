"""L8-E-007 and E-009: pause classification, handles, tightness and the dead-air threshold."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cutmaster_ai.cutmaster.analysis.scrubber import ScrubParams
from cutmaster_ai.cutmaster.analysis.tightener import (
    DEFAULT_BLOCK_GAP_S,
    build_tightener_segments,
    classify_pause,
    is_unpunctuated,
    pause_class,
    plan_tighten,
)
from cutmaster_ai.cutmaster.core.cuts import CutRecord, Skipped, Unverified

FIXTURES = Path(__file__).parent / "fixtures" / "speech"


def _take(words, idx=0):
    return {
        "item_index": idx,
        "source_name": "t.mov",
        "start_s": words[0][1],
        "end_s": words[-1][2],
        "transcript": [
            {"word": w, "start_time": s, "end_time": e, "speaker_id": "S1"} for w, s, e in words
        ],
    }


def _padded(words, n=30):
    """Pad a short fixture to ``n`` words so the punctuation share can be judged."""
    t = words[-1][2]
    extra = [(f"w{i}.", t + 0.05 + i * 0.2, t + 0.05 + i * 0.2 + 0.15) for i in range(n)]
    return [*words, *extra]


# --- classification -----------------------------------------------------------


def test_pause_class_reads_the_trailing_punctuation():
    assert pause_class("stores.") == "sentence"
    assert pause_class("hands?") == "sentence"
    assert pause_class('done."') == "sentence"
    assert pause_class("Maple,") == "clause"
    assert pause_class("so:") == "clause"
    assert pause_class("show") == "none"
    assert pause_class("") == "none"


def test_classify_pause_scales_by_tightness():
    assert classify_pause("stores.", "balanced") == 2.5
    assert classify_pause("Maple,", "balanced") == 1.5
    assert classify_pause("show", "balanced") == 1.0
    assert classify_pause("stores.", "tight") == 1.0  # tight is the legacy behaviour
    assert classify_pause("stores.", "generous") > classify_pause("stores.", "balanced")


def test_unpunctuated_transcript_detection_needs_enough_words():
    bare = [{"word": f"w{i}"} for i in range(40)]
    assert is_unpunctuated(bare)
    assert not is_unpunctuated(bare[:10])  # too few words to say
    bare[3]["word"] = "w3."
    bare[9]["word"] = "w9,"
    assert not is_unpunctuated(bare)  # 2 of 40 = 5%


# --- tightener behaviour --------------------------------------------------------


def test_sentence_final_pause_is_kept_longer_than_a_comma_pause():
    # Same 0.5 s gap: after a comma it is cut (0.3 x 1.5 = 0.45), after a period it stays (0.75).
    words = _padded(
        [
            ("Hello,", 0.0, 0.4),
            ("there", 0.9, 1.3),  # 0.5 s after a comma
            ("friend.", 1.35, 1.8),
            ("Next", 2.3, 2.6),  # 0.5 s after a period
            ("up.", 2.65, 3.0),
        ]
    )
    res = plan_tighten([_take(words)], tightness="balanced")
    starts = [round(s.start_s, 2) for s in res.segments]
    # Block 2 starts at "there" (0.9) less its handle; "Next" is not a block start.
    assert any(0.7 < s < 0.9 for s in starts)
    assert not any(2.0 < s < 2.3 for s in starts)
    assert len(res.cut_records) == 1
    rec = res.cut_records[0]
    assert rec["evidence"]["pause_class"] == "clause"
    # the kept breathing room is reported as skipped, with the reason
    assert any("kept as breathing room" in s["why"] for s in res.skipped)
    assert any("after 'friend.'" in s["what"] for s in res.skipped)


def test_unpunctuated_transcript_degrades_to_the_plain_gap_with_low_confidence():
    words = [(f"w{i}", i * 0.2, i * 0.2 + 0.15) for i in range(40)]
    words[20:] = [(w, s + 0.5, e + 0.5) for w, s, e in words[20:]]  # one 0.55 s gap
    res = plan_tighten([_take(words)], tightness="balanced")
    assert len(res.segments) == 2
    assert [r["confidence"] for r in res.cut_records] == ["low"]
    assert res.cut_records[0]["evidence"]["pause_class"] == "unknown"
    assert [u["what"] for u in res.unverified] == ["pause_classification"]
    # and nothing about it reads as clean: the unverified item says why
    assert "punctuation" in res.unverified[0]["why"]


def test_tight_without_punctuation_has_nothing_to_report_as_unverified():
    words = [(f"w{i}", i * 0.2, i * 0.2 + 0.15) for i in range(40)]
    res = plan_tighten([_take(words)], tightness="tight")
    assert res.unverified == []


def test_tight_reproduces_the_legacy_segmenter_exactly():
    words = [
        ("Hello,", 0.0, 0.4),
        ("world.", 0.45, 0.8),
        ("again", 1.3, 1.6),  # 0.5 s after a period
        ("now", 1.65, 1.9),
        ("go", 2.5, 2.8),
    ]
    take = _take(words)
    legacy = build_tightener_segments([take])
    new = plan_tighten([take]).segments
    assert [(s.start_s, s.end_s, s.reason) for s in new] == [
        (s.start_s, s.end_s, s.reason) for s in legacy
    ]
    assert len(legacy) == 3
    assert DEFAULT_BLOCK_GAP_S == 0.3


def test_handles_keep_silence_each_side_and_never_pass_the_neighbouring_word():
    words = _padded([("One.", 0.0, 0.4), ("Two", 1.4, 1.8), ("three", 1.85, 2.2)])
    res = plan_tighten([_take(words)], tightness="balanced", handle_s=0.15)
    first, second = res.segments[0], res.segments[1]
    assert first.end_s == pytest.approx(0.4 + 0.15)
    assert second.start_s == pytest.approx(1.4 - 0.15)
    # a gap that cannot hold two full handles gives each at most 40% of it
    tiny = _padded([("Go", 0.0, 0.4), ("on", 0.75, 1.0)])
    res = plan_tighten([_take(tiny)], tightness="balanced", gap_threshold_s=0.2, handle_s=0.5)
    a, b = res.segments[0], res.segments[1]
    assert a.end_s == pytest.approx(0.4 + 0.4 * 0.35)
    assert b.start_s == pytest.approx(0.75 - 0.4 * 0.35)
    assert a.end_s < b.start_s  # something is always removed
    assert a.end_s >= 0.4 and b.start_s <= 0.75  # never into a word


def test_take_edges_get_no_handle():
    words = [("Hi.", 1.0, 1.3), ("Bye.", 2.5, 2.9)]
    res = plan_tighten([_take(words)], tightness="balanced")
    assert res.segments[0].start_s == pytest.approx(1.0)
    assert res.segments[-1].end_s == pytest.approx(2.9)


def test_dead_air_threshold_now_changes_the_block_gap():
    words = [("a", 0.0, 0.3), ("b", 0.7, 1.0), ("c", 1.4, 1.7)]  # 0.4 s gaps
    take = _take(words)
    assert len(plan_tighten([take]).segments) == 3  # default 0.3 s gap splits on both
    p = ScrubParams(remove_dead_air=True, dead_air_threshold_s=1.5)
    assert len(plan_tighten([take], params=p).segments) == 1
    # with dead-air removal off the parameter stays inert, as documented
    p_off = ScrubParams(remove_dead_air=False, dead_air_threshold_s=1.5)
    assert len(plan_tighten([take], params=p_off).segments) == 3


def test_generous_cuts_less_than_tight_on_real_speech():
    d = json.loads((FIXTURES / "rep_promo_d5.json").read_text())
    take = _take([tuple(w) for w in d["words"]])
    n = {
        t: len(plan_tighten([take], tightness=t).segments)
        for t in ("tight", "balanced", "generous")
    }
    assert n["tight"] >= n["balanced"] >= n["generous"]
    assert n["tight"] > n["generous"]
    res = plan_tighten([take], tightness="balanced")
    assert not res.unverified  # Deepgram punctuates; the classes are trusted
    # sentence-final pauses (0.2-0.4 s here) are kept, so records are all clause or none pauses
    assert all(r["evidence"]["pause_class"] != "unknown" for r in res.cut_records)


def test_records_validate_as_typed_cut_records():
    words = _padded([("One.", 0.0, 0.4), ("Two", 2.4, 2.8), ("three", 2.85, 3.2)])
    res = plan_tighten([_take(words)], tightness="balanced")
    assert res.cut_records
    for raw in res.cut_records:
        rec = CutRecord.from_dict(raw)
        assert rec.kind == "pause" and rec.action == "remove"
        assert rec.confidence in ("high", "medium", "low")
        assert rec.evidence["reasons"]
        assert rec.span[0] < rec.span[1]
    for s in res.skipped:
        Skipped(**s)
    for u in plan_tighten(
        [_take([(f"w{i}", i * 0.2, i * 0.2 + 0.1) for i in range(40)])], tightness="balanced"
    ).unverified:
        Unverified(**u)


def test_gap_of_exactly_the_threshold_is_not_split():
    # "gap > threshold" is strict, as before
    words = [("a", 0.0, 0.3), ("b", 0.6, 0.9)]
    assert len(build_tightener_segments([_take(words)], gap_threshold_s=0.3 + 1e-9)) == 1
