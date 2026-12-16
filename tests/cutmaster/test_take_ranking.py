"""L8-E-014: take fluency evidence and the Director prompt block that carries it."""

from __future__ import annotations

from cutmaster_ai.cutmaster.analysis.take_dedup import detect_take_groups
from cutmaster_ai.cutmaster.analysis.take_ranking import (
    CAVEAT,
    MIN_TAKE_S,
    rank_takes,
    render_take_evidence,
    score_take,
    take_evidence_for_groups,
)
from cutmaster_ai.cutmaster.core import director

LINE = [
    *[
        "so",
        "the",
        "mall",
        "is",
        "closing",
        "today",
        "and",
        "we",
        "are",
        "going",
        "to",
        "walk",
        "through",
        "every",
        "store",
        "on",
        "the",
    ],
    *[
        "second",
        "floor",
        "to",
        "see",
        "what",
        "is",
        "left",
        "on",
        "the",
        "shelves",
        "before",
        "the",
        "doors",
        "shut",
        "for",
        "good",
    ],
]


def _take(tokens, start=0.0, step=0.3, clip=None):
    out, t = [], start
    for tok in tokens:
        w = {"word": tok, "start_time": round(t, 3), "end_time": round(t + 0.25, 3)}
        if clip is not None:
            w["clip_index"] = clip
        out.append(w)
        t += step
    return out


CLEAN = _take(LINE)
STAMMER = _take(
    [
        "so",
        "so",
        "the",
        "um",
        "mall",
        "is",
        "uh",
        "closing",
        "closing",
        "today",
        "and",
        "we",
        "we",
        "are",
        "um",
        "going",
        "to",
        "um",
        "walk",
        "through",
        "every",
    ]  # fmt: skip
    + LINE[10:]
)


def test_clean_take_scores_above_a_stammering_one():
    clean, stammer = score_take(CLEAN), score_take(STAMMER)
    assert clean["score"] > stammer["score"]
    assert clean["fillers_per_min"] == 0 and clean["restarts"] == 0
    assert stammer["fillers_per_min"] > 10
    assert stammer["longest_clean_run_s"] < clean["longest_clean_run_s"]
    assert clean["longest_clean_run_s"] > 5
    assert clean["caveat"] == CAVEAT and "not performance" in CAVEAT


def test_false_starts_are_counted_from_the_scrubbers_detector():
    t = _take(["I", "was", "I", "was", "going", "to", "say", "that", "we", "came", "here", "today"])
    assert score_take(t)["restarts"] == 1


def test_a_short_take_ranks_last_and_is_not_dropped():
    short = _take(["hello", "there"])  # 0.55 s
    s = score_take(short)
    assert s["short"] and s["score"] == 0.0 and s["duration_s"] < MIN_TAKE_S
    ev = {1: score_take(STAMMER), 2: s, 3: score_take(CLEAN)}
    assert rank_takes(ev) == [3, 1, 2]
    assert set(rank_takes(ev)) == {1, 2, 3}  # everything is still there


def test_script_coverage_is_scored_and_missing_words_lower_it():
    script = " ".join(LINE)
    full = score_take(CLEAN, script)
    half = score_take(_take(LINE[:10]), script)
    assert full["coverage"] == 1.0
    assert 0.3 < half["coverage"] < 0.5
    assert score_take(CLEAN)["coverage"] is None


def test_empty_take():
    e = score_take([])
    assert e["short"] and e["score"] == 0.0


def test_scores_are_bounded():
    for t in (CLEAN, STAMMER, _take(["um"] * 30)):
        assert 0.0 <= score_take(t)["score"] <= 100.0


def _transcript():
    return [*_take(LINE, clip=0), *_take(LINE, start=40.0, clip=1)]


def test_evidence_attaches_to_each_dedup_group():
    transcript = _transcript()
    transcript[2]["word"] = "um"  # a filler in take 0 only
    groups = detect_take_groups(transcript)
    assert groups == [[0, 1]]
    (g,) = take_evidence_for_groups(transcript, groups)
    assert g["group"] == 1 and g["clip_indexes"] == [0, 1]
    assert set(g["takes"]) == {"0", "1"}
    assert g["takes"]["1"]["score"] > g["takes"]["0"]["score"]
    assert g["ranking"][0] == 1
    assert g["caveat"] == CAVEAT


def test_rendered_block_shows_one_line_per_take_and_the_caveat():
    transcript = _transcript()
    text = render_take_evidence(
        take_evidence_for_groups(transcript, detect_take_groups(transcript))
    )
    assert text.count("clip_index") == 2
    assert "fluency" in text and "fillers/min" in text
    assert text.rstrip().endswith(CAVEAT)
    assert render_take_evidence([]) == ""


def test_director_take_group_block_carries_the_evidence():
    block = director._take_groups_block(_transcript())
    assert block.startswith("### TAKE GROUPS")
    assert "Group 1: clip_index [0, 1]" in block
    assert "fluency evidence" in block and "Fluency is not performance" in block
    # evidence computed upstream from the raw transcript wins over what the block can see
    ev = take_evidence_for_groups(_transcript(), [[0, 1]])
    ev[0]["takes"]["0"]["score"] = 12.0
    block = director._take_groups_block(_transcript(), {"take_evidence": ev})
    assert "fluency 12/100" in block


def test_no_groups_no_block():
    assert director._take_groups_block(_take(LINE, clip=0)) == ""
