"""L8-E-008: false-start detection by n-gram repeat in the scrubber."""

from __future__ import annotations

import json
from pathlib import Path

from cutmaster_ai.cutmaster.analysis.scrubber import ScrubParams, find_false_starts, scrub
from cutmaster_ai.cutmaster.core.cuts import CutRecord, records_from_scrub

FIXTURES = Path(__file__).parent / "fixtures" / "speech"


def _words(spec, step=0.25, gap=0.1):
    """``spec`` is a list of words, or ``(word, extra_gap_before)``; times run on a grid."""
    t, out = 0.0, []
    for item in spec:
        w, extra = (item, 0.0) if isinstance(item, str) else item
        t += extra
        out.append({"word": w, "start_time": round(t, 3), "end_time": round(t + step, 3)})
        t += step + gap
    return out


def _kept(r):
    return [w["word"] for w in r.kept]


def test_two_word_restart_is_removed():
    # "I was, I was going" had no run of 3 to match before.
    r = scrub(_words(["I", "was,", "I", "was", "going", "home"]))
    assert _kept(r) == ["I", "was", "going", "home"]
    assert r.counts["restart"] == 2
    gone = [w for w in r.removed if w["_reason"] == "restart"]
    assert [w["word"] for w in gone] == ["I", "was,"]
    assert gone[0]["_n"] == 2 and gone[0]["_confidence"] == "medium"
    assert 0 <= gone[0]["_gap_s"] < 0.6


def test_longest_run_wins_and_four_word_repeat_is_one_removal():
    r = scrub(_words(["we", "went", "to", "the", "we", "went", "to", "the", "shop"]))
    assert _kept(r) == ["we", "went", "to", "the", "shop"]
    assert r.counts["restart"] == 4


def test_a_run_of_three_within_the_window_is_still_removed():
    # the original detector's case (a 0.5 s gap, over the false-start limit, still collapses)
    words = _words(["I", "was", ("going", 0.0), ("I", 0.5), "was", "going", "on"])
    r = scrub(words)
    assert _kept(r) == ["I", "was", "going", "on"]
    assert r.counts["restart"] == 3


def test_repeat_after_a_long_gap_is_not_a_false_start():
    words = _words(["so", "it", ("so", 1.5), "it", "works"])
    r = scrub(words)
    assert r.counts["restart"] == 0
    assert _kept(r) == ["so", "it", "so", "it", "works"]


def test_gap_limit_is_a_parameter():
    words = _words(["so", "it", ("so", 0.7), "it", "works"], gap=0.0)
    assert scrub(words).counts["restart"] == 0  # 0.7 s > 0.6
    assert scrub(words, ScrubParams(false_start_max_gap_s=1.0)).counts["restart"] == 2


def test_single_repeated_word_is_flagged_and_kept():
    r = scrub(_words(["this", "is", "very", "very", "good"]))
    assert _kept(r) == ["this", "is", "very", "very", "good"]
    assert r.counts["restart"] == 0
    assert [w["word"] for w in r.flagged] == ["very"]
    assert r.flagged[0]["_reason"] == "repeat"
    (rec,) = r.records
    assert rec["kind"] == "false_start" and rec["action"] == "flag" and rec["confidence"] == "low"
    CutRecord.from_dict(rec)


def test_single_repeat_removed_only_when_asked():
    r = scrub(
        _words(["this", "is", "very", "very", "good"]),
        ScrubParams(remove_single_word_repeats=True),
    )
    assert _kept(r) == ["this", "is", "very", "good"]
    assert r.counts["restart"] == 1
    assert r.flagged == []
    assert r.records[0]["action"] == "remove" and r.records[0]["confidence"] == "low"


def test_filler_between_the_two_runs_does_not_hide_the_repeat():
    r = scrub(_words(["I", "was", "um", "I", "was", "going"]))
    assert _kept(r) == ["I", "was", "going"]
    assert r.counts == {"filler": 1, "dead_air": 0, "restart": 2}


def test_bare_punctuation_tokens_never_match_each_other():
    r = scrub(_words(["well", "-", "-", "yes"]), ScrubParams(remove_fillers=False))
    # the two "-" normalise to empty: removed by the existing empty-token rule, not as a repeat
    assert r.flagged == [] and r.records == []


def test_collapse_restarts_off_disables_the_new_detector_too():
    r = scrub(_words(["I", "was", "I", "was", "going"]), ScrubParams(collapse_restarts=False))
    assert r.counts["restart"] == 0 and r.flagged == []


def test_find_false_starts_is_pure_and_reports_kept_indices():
    (fs,) = find_false_starts(_words(["a", "b", "a", "b", "c"]))
    assert fs.drop == (0, 1) and fs.kept == (2, 3) and fs.n == 2
    assert fs.confidence == "medium"


def test_results_feed_the_typed_record_adapter():
    r = scrub(_words(["I", "was,", "I", "was", "going", "home"]))
    recs = records_from_scrub(r.removed, r.kept)
    # an n-gram false start carries ``_n`` / ``_confidence``: its record says so (E-006 wiring)
    assert [(x.kind, x.confidence, x.evidence["n"]) for x in recs] == [("false_start", "medium", 2)]


def test_tightness_defaults_to_tight_and_validates():
    assert ScrubParams().tightness == "tight"
    assert ScrubParams(tightness="generous").tightness == "generous"


def test_real_transcript_is_untouched_by_the_new_detector():
    # Deepgram's real output for a scripted promo has no false starts; nothing may be invented.
    d = json.loads((FIXTURES / "rep_promo_d5.json").read_text())
    words = [{"word": w, "start_time": s, "end_time": e} for w, s, e in d["words"]]
    r = scrub(words)
    assert r.counts["restart"] == 0
    assert r.kept_count == len(words)
