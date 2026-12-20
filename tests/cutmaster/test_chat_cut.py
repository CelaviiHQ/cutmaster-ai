"""Cutting from chat (L8-E-033 to 037): the digest, the plan validator, the report, the review page.

Pure checks on a made-up interview (``_chat_fakes``); the tools that touch Resolve and Deepgram
are in ``test_chat_cut_tools.py``.
"""

from __future__ import annotations

import json
import re

import pytest
from tests.cutmaster._chat_fakes import FPS, SCRIPT, item, make_digest, make_words

from cutmaster_ai.cutmaster.chat import digest as D
from cutmaster_ai.cutmaster.chat import guidance
from cutmaster_ai.cutmaster.chat.plan import HANDLE_FLOOR_FRAMES, plan_id_of, validate_plan
from cutmaster_ai.cutmaster.chat.report import build_cut_report, compact_report, lifts
from cutmaster_ai.cutmaster.chat.review import render_review_html, render_review_markdown
from cutmaster_ai.cutmaster.chat.schema import CUT_PLAN_SCHEMA, CUT_REPORT_SCHEMA, ISSUE_CODES

FRAME = 1 / FPS


def codes(result, level=None):
    return [i["code"] for i in result["issues"] if level is None or i["level"] == level]


def plan(**kw):
    base = {"fingerprint": "fp00000000000001", "segments": [{"words": [0, 66]}]}
    base.update(kw)
    return base


# ---------------------------------------------------------------------------
# Utterances and candidates
# ---------------------------------------------------------------------------


def test_utterances_cover_every_word_once_in_order():
    words = make_words()
    rows = D.build_utterances(words)
    assert rows[0][0] == 0 and rows[-1][1] == len(words) - 1
    for a, b in zip(rows, rows[1:], strict=False):
        assert b[0] == a[1] + 1
    assert all(len(r[5].split()) == r[1] - r[0] + 1 for r in rows)


def test_a_long_run_without_punctuation_is_split_under_the_cap():
    words = [
        {"word": f"w{i}", "speaker_id": "S1", "start_time": i * 0.35, "end_time": i * 0.35 + 0.3}
        for i in range(200)
    ]
    rows = D.build_utterances(words)
    assert max(r[1] - r[0] + 1 for r in rows) <= D.MAX_UTTERANCE_WORDS
    assert sum(r[1] - r[0] + 1 for r in rows) == 200


def test_candidates_name_fillers_restarts_and_pauses_with_evidence():
    dg, words = make_digest(pause_min_s=0.8)
    by_kind = {}
    for c in dg["candidates"]:
        by_kind.setdefault(c["kind"], []).append(c)
    filler = by_kind["filler"][0]
    assert words[filler["words"][0]]["word"] == "um" and filler["confidence"] == "high"
    restart = by_kind["restart"][0]
    assert restart["words"] == [19, 23] and restart["confidence"] == "medium"
    same_speaker = next(c for c in by_kind["pause"] if not c["evidence"]["speaker_change"])
    assert same_speaker["evidence"]["after"] == "sentence"
    assert same_speaker["confidence"] == "medium"  # high gap, one step down after a full stop
    turn = next(c for c in by_kind["pause"] if c["evidence"]["speaker_change"])
    assert turn["confidence"] == "low"  # the other person's cue is not dead air
    assert [c["id"] for c in dg["candidates"]] == [
        f"c{i}" for i in range(1, len(dg["candidates"]) + 1)
    ]


def test_pause_floor_and_preset_threshold():
    words = make_words()
    assert D.find_candidates(words, {}, 5.0)[0] == []
    short, _ = D.find_candidates(
        words, {}, 0.01
    )  # floored at 0.25 s: the 0.05 s word gaps are not pauses
    assert short and all(c["span"][1] - c["span"][0] >= D.PAUSE_FLOOR_S for c in short)


def test_unpunctuated_transcript_and_missing_cues_are_reported_not_hidden():
    words = [{**w, "word": w["word"].strip(".,?")} for w in make_words()]
    _, unverified = D.find_candidates(words, {}, 0.8, None)
    whats = " ".join(u["what"] for u in unverified)
    assert "pause kind" in whats and "silence under each pause" in whats


def test_audio_cues_add_silence_evidence():
    words = make_words()
    cues = [{"is_silence_tail": i == 32} for i in range(len(words))]
    cands, unverified = D.find_candidates(words, {}, 0.8, cues)
    pause = next(c for c in cands if c["words"] == [32, 33])
    assert pause["evidence"]["silent"] is True
    assert not any("silence under" in u["what"] for u in unverified)


def test_map_removed_follows_the_scrubbers_copies():
    from cutmaster_ai.cutmaster.analysis.scrubber import scrub

    words = make_words()
    res = scrub(words)
    removed = D.map_removed(words, res.removed)
    assert len(removed) == len(res.removed)
    assert all(words[i]["word"] in ("um",) or removed[i] == "restart" for i in removed)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def _all_pages(dg, **kw):
    start, pages = 0, []
    while start is not None:
        pg = D.digest_page(dg, start, **kw)
        pages.append(pg)
        start = pg["next_start_word"]
    return pages


def test_pages_tile_the_transcript_without_gaps_or_overlap():
    dg, words = make_digest()
    pages = _all_pages(dg, max_words=50)
    assert len(pages) > 1
    assert pages[0]["range"][0] == 0 and pages[-1]["range"][1] == len(words) - 1
    for a, b in zip(pages, pages[1:], strict=False):
        assert b["range"][0] == a["range"][1] + 1
    seen = [c[0] for p in pages for c in p["candidates"]]
    assert sorted(seen) == [c["id"] for c in dg["candidates"]] and len(seen) == len(set(seen))


def test_page_carries_takes_markers_and_column_names():
    dg, _ = make_digest(markers=[[5.0, "Blue", "mark"]])
    pg = D.digest_page(dg, 0, 1500)
    assert pg["utterance_columns"][0] == "first_word" and pg["takes"][0][1] == "clip1"
    assert pg["markers"] == [[5.0, "Blue", "mark"]]


def test_skim_is_shorter_and_keeps_the_addresses():
    long_words = make_words([("S1", " ".join(f"word{i}" for i in range(40)) + ".", 0.0)])
    dg, _ = make_digest(words=long_words)
    full, skim = D.digest_page(dg, 0, detail="full"), D.digest_page(dg, 0, detail="skim")
    assert len(D.compact(skim)) < len(D.compact(full))
    assert [r[:5] for r in skim["utterances"]] == [r[:5] for r in full["utterances"]]
    assert " … " in skim["utterances"][0][5]


def test_story_detail_is_text_only_and_about_half_the_tokens():
    """A story pass reads the whole transcript cheaply; the addresses are the same as in full."""
    long_words = make_words([("S1", " ".join(f"word{i}" for i in range(40)) + ".", 0.0)] * 4)
    dg, _ = make_digest(words=long_words)
    full, story = D.digest_page(dg, 0, detail="full"), D.digest_page(dg, 0, detail="story")
    assert story["utterance_columns"] == ["first_word", "last_word", "speaker", "text"]
    assert [r[:2] for r in story["utterances"]] == [r[:2] for r in full["utterances"]]
    assert [r[3] for r in story["utterances"]] == [r[5] for r in full["utterances"]]
    assert story["range"] == full["range"] and story["next_start_word"] == full["next_start_word"]
    assert set(story) == {"range", "next_start_word", "utterance_columns", "utterances"}
    assert len(D.compact(story)) < len(D.compact(full))  # the real ratio is measured in research/18


def test_story_pages_tile_the_transcript_like_full_pages():
    dg, words = make_digest()
    pages, start = [], 0
    while start is not None:
        pg = D.digest_page(dg, start, 50, detail="story")
        pages.append(pg)
        start = pg["next_start_word"]
    assert pages[0]["range"][0] == 0 and pages[-1]["range"][1] == len(words) - 1
    for a, b in zip(pages, pages[1:], strict=False):
        assert b["range"][0] == a["range"][1] + 1


def test_take_rows_carry_the_local_caption_when_there_is_one():
    dg, _ = make_digest()
    dg["items"][0]["caption"] = "a man at a shop counter"
    pg = D.digest_page(dg, 0, 1500)
    cols = pg["take_columns"]
    assert pg["takes"][0][cols.index("caption")] == "a man at a shop counter"
    assert cols[-1] == "flags" and pg["takes"][0][-1] == ""  # D2 appends; old positions keep
    dg["items"][0].pop("caption")
    assert D.digest_page(dg, 0, 1500)["takes"][0][-1] == ""


def test_unknown_detail_is_refused():
    dg, _ = make_digest()
    with pytest.raises(ValueError, match="detail"):
        D.digest_page(dg, 0, detail="everything")


def test_word_rows_are_bounded():
    words = make_words()
    out = D.word_rows(words, 0, 66, limit=10)
    assert len(out["words"]) == 10 and out["truncated"] and out["next_start_word"] == 10
    assert out["words"][0][:2] == [0, "So"]


def test_overview_is_small_and_says_how_to_read():
    dg, _ = make_digest()
    ov = D.overview(dg)
    assert ov["source_fingerprint"] == "fp00000000000001" and ov["words"] == 67
    assert "next_start_word" in ov["how_to_read"]
    assert len(D.compact(ov)) < 3500


def test_take_stats_count_fillers_and_restarts_per_clip():
    words = make_words()
    items = [item(1, 0.0, 12.0), item(2, 12.0, 40.0)]
    dg, _ = make_digest(words=words, items=items)
    one, two = dg["items"]
    assert one["fillers"] == 1 and one["restarts"] == 5 and two["fillers"] == 0
    assert one["first_word"] == 0 and two["last_word"] == len(words) - 1
    assert one["words"] + two["words"] == len(words)


# ---------------------------------------------------------------------------
# Plan: segments, handles, drops
# ---------------------------------------------------------------------------


def test_word_segment_gets_handles_never_past_half_a_gap():
    dg, words = make_digest()
    res = validate_plan(plan(segments=[{"words": [9, 18]}], handle_s=0.1), dg, words)
    seg = res["plan"]["segments"][0]
    gap_before = words[9]["start_time"] - words[8]["end_time"]  # 0.4 s
    assert seg["start_s"] == pytest.approx(words[9]["start_time"] - min(0.1, gap_before / 2))
    gap_after = words[19]["start_time"] - words[18]["end_time"]
    assert seg["end_s"] == pytest.approx(words[18]["end_time"] + min(0.1, gap_after / 2))
    # a tiny gap gives the handle away only by half
    inner = validate_plan(plan(segments=[{"words": [10, 12]}]), dg, words)["plan"]["segments"][0]
    assert inner["start_s"] == pytest.approx(words[10]["start_time"] - GAP_HALF)


GAP_HALF = 0.025


def test_contiguous_word_ranges_play_as_one_piece():
    dg, words = make_digest()
    res = validate_plan(
        plan(segments=[{"words": [0, 20]}, {"words": [21, 40], "reason": "next"}]), dg, words
    )
    assert [s["id"] for s in res["plan"]["segments"]] == ["s1"]
    assert res["plan"]["segments"][0]["last_word"] == 40


def test_drop_a_filler_candidate_splits_the_segment_around_it():
    dg, words = make_digest()
    filler = next(c for c in dg["candidates"] if c["kind"] == "filler")
    res = validate_plan(plan(segments=[{"words": [9, 18], "drop": [filler["id"]]}]), dg, words)
    a, b = res["plan"]["segments"]
    assert (a["first_word"], a["last_word"]) == (9, 9) and (b["first_word"], b["last_word"]) == (
        11,
        18,
    )
    assert "um" not in a["text"] + b["text"]
    assert b["start_s"] > a["end_s"]  # something was lifted out


def test_drop_a_pause_candidate_cuts_the_silence_and_keeps_a_handle_each_side():
    dg, words = make_digest(pause_min_s=0.8)
    pause = next(c for c in dg["candidates"] if c["kind"] == "pause" and c["words"] == [32, 33])
    res = validate_plan(
        plan(segments=[{"words": [19, 41], "drop": [pause["id"]]}], handle_s=0.1), dg, words
    )
    a, b = res["plan"]["segments"]
    assert a["last_word"] == 32 and b["first_word"] == 33
    assert b["start_s"] - a["end_s"] == pytest.approx(1.65 - 0.2, abs=1e-3)


def test_drop_by_filter_takes_every_matching_candidate_inside_the_segment():
    dg, words = make_digest(pause_min_s=0.8)
    res = validate_plan(
        plan(
            segments=[
                {
                    "words": [0, 66],
                    "drop": [{"kind": "pause", "min_confidence": "medium"}, {"kind": "filler"}],
                }
            ]
        ),
        dg,
        words,
    )
    assert res["ok"]
    texts = " ".join(s["text"] for s in res["plan"]["segments"])
    assert " um " not in f" {texts} "
    assert (
        len(res["plan"]["segments"]) == 3
    )  # one medium pause (32|33), the low turn pause stays, the filler


def test_drop_a_word_range_and_unknown_ids():
    dg, words = make_digest()
    ok = validate_plan(plan(segments=[{"words": [0, 30], "drop": [[19, 23]]}]), dg, words)
    assert [(s["first_word"], s["last_word"]) for s in ok["plan"]["segments"]] == [
        (0, 18),
        (24, 30),
    ]
    bad = validate_plan(
        plan(segments=[{"words": [0, 30], "drop": ["c99", [50, 90], "x"]}]), dg, words
    )
    assert codes(bad, "error").count("UNKNOWN_CANDIDATE") == 2 and "WORD_INDEX_RANGE" in codes(bad)


def test_drop_that_empties_a_segment_leaves_an_empty_plan_error():
    dg, words = make_digest()
    res = validate_plan(plan(segments=[{"words": [10, 10], "drop": [[10, 10]]}]), dg, words)
    assert not res["ok"] and "EMPTY_PLAN" in codes(res)


# ---------------------------------------------------------------------------
# Plan: refusals
# ---------------------------------------------------------------------------


def test_time_based_cut_inside_a_word_is_refused_with_the_nearest_edge():
    dg, words = make_digest()
    w = words[12]
    mid = (w["start_time"] + w["end_time"]) / 2
    res = validate_plan(
        plan(segments=[{"start_s": mid, "end_s": words[20]["end_time"]}]), dg, words
    )
    err = next(i for i in res["issues"] if i["code"] == "CUT_INSIDE_WORD")
    assert err["suggested_s"] in (w["start_time"], w["end_time"]) and not res["ok"]
    fine = validate_plan(
        plan(segments=[{"start_s": w["start_time"], "end_s": words[20]["end_time"]}]), dg, words
    )
    assert "CUT_INSIDE_WORD" not in codes(fine)


def test_bounds_spans_and_schema_errors():
    dg, words = make_digest()
    r = validate_plan(
        plan(
            segments=[
                {"words": [0, 999]},
                {"start_s": 5.0, "end_s": 999.0},
                {"start_s": 3.0, "end_s": 3.0},
                {"reason": "x"},
                "x",
            ]
        ),
        dg,
        words,
    )
    assert {"WORD_INDEX_RANGE", "OUT_OF_BOUNDS", "BAD_SPAN", "BAD_SEGMENT"} <= set(
        codes(r, "error")
    )
    assert validate_plan("not json", dg, words)["plan"] is None
    assert "SCHEMA" in codes(validate_plan([1], dg, words))
    assert "EMPTY_PLAN" in codes(validate_plan({"segments": []}, dg, words))
    assert "UNKNOWN_FORMAT" in codes(validate_plan(plan(format="imax"), dg, words), "error")
    assert "SCHEMA" in codes(validate_plan(plan(handle_s=3), dg, words), "error")
    assert "DROP_NEEDS_WORDS" in codes(
        validate_plan(plan(segments=[{"start_s": 1.0, "end_s": 4.0, "drop": ["c1"]}]), dg, words)
    )


def test_plan_may_be_given_as_json_text():
    dg, words = make_digest()
    res = validate_plan(json.dumps(plan()), dg, words)
    assert res["ok"] and res["plan"]["totals"]["segments"] == 1


def test_overlap_is_an_error_unless_reuse_is_allowed():
    dg, words = make_digest()
    segs = [{"words": [0, 30]}, {"words": [20, 40]}]
    bad = validate_plan(plan(segments=segs), dg, words)
    assert not bad["ok"] and "OVERLAP" in codes(bad, "error")
    ok = validate_plan(plan(segments=segs, allow_reuse=True), dg, words)
    assert ok["ok"] and "REUSED_SOURCE" in codes(ok, "warning")


def test_stale_fingerprint_blocks_and_a_missing_one_only_warns():
    dg, words = make_digest()
    assert "STALE_PLAN" in codes(validate_plan(plan(fingerprint="other"), dg, words), "error")
    missing = validate_plan({"segments": [{"words": [0, 10]}]}, dg, words)
    assert missing["ok"] and "FINGERPRINT_MISSING" in codes(missing, "warning")


def test_segment_over_no_clip_a_freeze_and_a_gap():
    words = make_words()
    items = [
        item(1, 0.0, 10.0),
        item(2, 10.0, 14.0, cuttable=False, reason="freeze, reverse or nested timeline", speed=0.0),
        item(3, 20.0, 40.0),  # a gap from 14 to 20
    ]
    dg, _ = make_digest(words=words, items=items)
    over_freeze = validate_plan(plan(segments=[{"start_s": 10.5, "end_s": 13.5}]), dg, words)
    assert "UNCUTTABLE_SOURCE" in codes(over_freeze, "error")
    over_gap = validate_plan(plan(segments=[{"start_s": 15.0, "end_s": 18.0}]), dg, words)
    assert "NO_SOURCE" in codes(over_gap, "error")
    straddle = validate_plan(
        plan(segments=[{"start_s": 7.0, "end_s": 9.5}, {"start_s": 12.0, "end_s": 12.5}]), dg, words
    )
    assert "UNCUTTABLE_SOURCE" in codes(straddle)
    part = validate_plan(plan(segments=[{"start_s": 17.0, "end_s": 24.0}]), dg, words)
    assert "PARTIAL_GAP" in codes(part, "warning") and part["ok"]


def test_retimed_source_and_handles():
    words = make_words()
    ends_at = 28.7
    items = [item(1, 0.0, 40.0, speed=2.0, source_total_frames=round(ends_at * FPS * 2) + 3)]
    dg, _ = make_digest(words=words, items=items)
    res = validate_plan(plan(segments=[{"words": [0, 66]}], handle_s=0.0), dg, words)
    assert "RETIMED_SOURCE" in codes(res, "warning")
    short = next(i for i in res["issues"] if i["code"] == "HANDLE_SHORT")
    # the head of the first word is at source frame 0: nothing before it
    assert any(e["edge"] == "head" and e["frames"] < HANDLE_FLOOR_FRAMES for e in short["examples"])


def test_unknown_source_length_is_info_and_unverified_not_clean():
    words = make_words()
    dg, _ = make_digest(words=words, items=[item(1, 0.0, 40.0, source_total_frames=None)])
    res = validate_plan(plan(segments=[{"words": [9, 40]}]), dg, words)
    assert "HANDLE_UNKNOWN" in codes(res, "info")
    assert any(u["what"] == "handles" for u in res["unverified"])


def test_take_groups_warn_when_two_takes_of_one_line_are_used():
    words = make_words()
    items = [item(1, 0.0, 12.0), item(2, 12.0, 40.0)]
    dg, _ = make_digest(words=words, items=items, take_groups=[[1, 2]])
    res = validate_plan(plan(segments=[{"words": [9, 18]}, {"words": [42, 49]}]), dg, words)
    assert "TAKE_DUPLICATE" in codes(res, "warning")
    one_take = validate_plan(plan(segments=[{"words": [9, 18]}]), dg, words)
    assert "TAKE_DUPLICATE" not in codes(one_take)


def test_markers_are_normalised_and_the_cut_out_ones_flagged():
    dg, words = make_digest()
    res = validate_plan(
        plan(
            segments=[{"words": [0, 20]}],
            markers=[
                {"at_s": 3.0, "name": "B-roll", "color": "blue", "duration_frames": 48},
                {"at_s": 25.0, "name": "later", "color": "Chartreuse"},
                {"at_s": 999},
                {"name": "no time"},
            ],
        ),
        dg,
        words,
    )
    m = res["plan"]["markers"]
    assert m[0]["color"] == "Blue" and m[0]["duration_frames"] == 48
    assert m[1]["cut_out"] and m[1]["color"] == "Blue"
    assert {"MARKER_CUT_OUT", "MARKER_BAD", "OUT_OF_BOUNDS"} <= set(codes(res))
    assert len(m) == 2


def test_format_cap_and_short_pieces_warn():
    words = make_words()
    dg, _ = make_digest(words=words, items=[item(1, 0.0, 200.0)])
    res = validate_plan(plan(segments=[{"words": [10, 10]}], format="vertical_short"), dg, words)
    assert "TOO_SHORT" in codes(res, "warning")
    long_words = make_words([("S1", " ".join(f"w{i}" for i in range(400)) + ".", 0.0)])
    dg2, _ = make_digest(words=long_words, items=[item(1, 0.0, 200.0)])
    capped = validate_plan(
        plan(segments=[{"words": [0, 399]}], format="vertical_short"), dg2, long_words
    )
    assert "OVER_MAX_DURATION" in codes(capped, "warning")


def test_words_with_disagreeing_times_warn_and_the_words_win():
    dg, words = make_digest()
    res = validate_plan(
        plan(segments=[{"words": [9, 20], "start_s": 0.0, "end_s": 99.0, "reason": "r"}]), dg, words
    )
    assert "TIME_MISMATCH" in codes(res, "warning") and res["ok"]
    seg = res["plan"]["segments"][0]
    assert abs(seg["start_s"] - words[9]["start_time"]) < 0.2 and seg["end_s"] < 99
    agree = validate_plan(
        plan(
            segments=[
                {
                    "words": [9, 20],
                    "start_s": words[9]["start_time"],
                    "end_s": words[20]["end_time"],
                    "reason": "r",
                }
            ]
        ),
        dg,
        words,
    )
    assert "TIME_MISMATCH" not in codes(agree)


def test_a_drop_outside_the_segment_warns_instead_of_silently_doing_nothing():
    dg, words = make_digest()
    cand = next(c for c in dg["candidates"] if c["kind"] != "pause")
    after = cand["words"][1] + 3
    res = validate_plan(
        plan(segments=[{"words": [after, len(words) - 1], "drop": [cand["id"]], "reason": "r"}]),
        dg,
        words,
    )
    assert "DROP_OUTSIDE" in codes(res, "warning")
    inside = validate_plan(
        plan(segments=[{"words": [0, len(words) - 1], "drop": [cand["id"]], "reason": "r"}]),
        dg,
        words,
    )
    assert "DROP_OUTSIDE" not in codes(inside)


def test_a_segment_without_a_reason_warns():
    dg, words = make_digest()
    res = validate_plan(plan(segments=[{"words": [0, 20]}]), dg, words)
    assert "NO_REASON" in codes(res, "warning") and res["ok"]
    with_reason = validate_plan(
        plan(segments=[{"words": [0, 20], "reason": "the hook"}]), dg, words
    )
    assert "NO_REASON" not in codes(with_reason)


def test_every_issue_code_is_documented():
    dg, words = make_digest()
    res = validate_plan(plan(segments=[{"words": [0, 999]}], format="x", markers=[{}]), dg, words)
    assert set(codes(res)) <= set(ISSUE_CODES)


def test_plan_id_is_stable_and_changes_with_what_would_be_built():
    dg, words = make_digest()
    a = validate_plan(plan(), dg, words)
    b = validate_plan(plan(), dg, words)
    assert a["plan_id"] == b["plan_id"] and re.fullmatch(r"[0-9a-f]{16}", a["plan_id"])
    assert validate_plan(plan(segments=[{"words": [0, 60]}]), dg, words)["plan_id"] != a["plan_id"]
    assert validate_plan(plan(captions=True), dg, words)["plan_id"] != a["plan_id"]
    assert (
        validate_plan(plan(segments=[{"words": [0, 66], "reason": "text only"}]), dg, words)[
            "plan_id"
        ]
        == a["plan_id"]
    )
    assert plan_id_of(a["plan"]) == a["plan_id"]


# ---------------------------------------------------------------------------
# Report and review
# ---------------------------------------------------------------------------


def _tight_plan(dg, words):
    return validate_plan(
        plan(
            name="Tight <b>cut</b>",
            segments=[
                {
                    "words": [0, 66],
                    "drop": [
                        {"kind": "filler"},
                        [19, 23],
                        {"kind": "pause", "min_confidence": "low"},
                    ],
                    "reason": "all of it, tightened",
                }
            ],
        ),
        dg,
        words,
    )


def test_lifts_are_classified_by_what_they_cover():
    dg, words = make_digest(pause_min_s=0.8)
    res = _tight_plan(dg, words)
    found = lifts(res["plan"], dg, words)
    kinds = {x["kind"] for x in found}
    assert {"filler", "restart", "pause"} <= kinds
    assert sum(x["seconds"] for x in found) > 3.0
    editorial = lifts(
        validate_plan(plan(segments=[{"words": [0, 8]}, {"words": [33, 41]}]), dg, words)["plan"],
        dg,
        words,
    )
    assert [x["kind"] for x in editorial] == ["editorial"] and editorial[0]["confidence"] is None


def test_report_has_the_four_sections_the_summary_and_the_abstentions():
    dg, words = make_digest(pause_min_s=0.8)
    res = _tight_plan(dg, words)
    rep = build_cut_report(res, dg, words, source_unchanged=True)
    assert set(rep["sections"]) >= {
        "what_changes",
        "kept",
        "left_alone",
        "not_verified",
        "needs_a_human",
    }
    s = rep["summary"]
    assert s["lift_count"] == len(rep["sections"]["what_changes"]) and s["source_unchanged"] is True
    assert "not modified" in s["note"] and len(s["largest_lifts"]) <= 5
    assert rep["abstentions"] and rep["schema"] == CUT_REPORT_SCHEMA["$id"]
    assert any(
        "silence under each pause" in u["what"] for u in rep["sections"]["not_verified"]
    )  # no cues were given


def test_report_surfaces_what_needs_a_human_from_warnings_and_the_execution():
    dg, words = make_digest()
    res = validate_plan(plan(segments=[{"words": [0, 66]}], markers=[{"at_s": 500}]), dg, words)
    execution = {
        "markers_skipped": [{"name": "m", "reason": "falls between"}],
        "append_errors": ["boom"],
        "captions": {"enabled": True, "path": "/x.srt", "subtitle_track": {"gated": True}},
    }
    rep = build_cut_report(res, dg, words, execution=execution)
    why = " ".join(n["what"] for n in rep["sections"]["needs_a_human"])
    assert "marker skipped" in why and "append error" in why and "captions" in why


def test_compact_report_bounds_the_rows():
    dg, words = make_digest(pause_min_s=0.8)
    rep = build_cut_report(_tight_plan(dg, words), dg, words)
    small = compact_report(rep, max_rows=2)
    assert (
        len(small["sections"]["what_changes"]) == 2
        and small["sections"]["what_changes_omitted"] >= 1
    )


def test_html_review_is_self_contained_escaped_and_themed():
    dg, words = make_digest(pause_min_s=0.8)
    words[3]["word"] = "<script>alert(1)</script>"
    res = _tight_plan(dg, words)
    rep = build_cut_report(res, dg, words)
    page = render_review_html(res, rep, dg, "abcdef012345")
    assert page.startswith("<!doctype html>") and "<title>Cut review</title>" in page
    assert "<script" not in page.lower() and "javascript:" not in page.lower()
    assert "&lt;script&gt;" in page and "&lt;b&gt;cut&lt;/b&gt;" in page
    assert not re.search(r"https?://|@import|src=|url\(", page)  # nothing is fetched
    assert "prefers-color-scheme:dark" in page and 'name="viewport"' in page
    assert res["plan_id"] in page and "not modified" in page
    assert page.count("<tr>") >= 4


def test_html_review_of_a_blocked_plan_says_so_and_lists_the_errors():
    dg, words = make_digest()
    res = validate_plan(plan(fingerprint="old"), dg, words)
    page = render_review_html(res, build_cut_report(res, dg, words), dg, "abcdef012345")
    assert "blocked" in page and "STALE_PLAN" in page


def test_html_review_after_a_build_shows_what_was_placed():
    dg, words = make_digest()
    res = validate_plan(plan(), dg, words)
    rep = build_cut_report(
        res,
        dg,
        words,
        execution={
            "new_timeline_name": "Cut <1>",
            "appended": 3,
            "markers_added": 0,
            "snapshot_path": "/s.drp",
        },
    )
    page = render_review_html(res, rep, dg, "abcdef012345")
    assert "Built" in page and "Cut &lt;1&gt;" in page


def test_markdown_review_reads_in_plain_chat():
    dg, words = make_digest(pause_min_s=0.8)
    res = _tight_plan(dg, words)
    md = render_review_markdown(res, build_cut_report(res, dg, words), dg, "abcdef012345")
    assert md.startswith("## Cut review") and "Largest cuts" in md and res["plan_id"] in md
    blocked = validate_plan(plan(fingerprint="old"), dg, words)
    assert "Blocked by" in render_review_markdown(
        blocked, build_cut_report(blocked, dg, words), dg, "abcdef012345"
    )


def test_review_page_stays_small_for_a_long_plan():
    # 400 one-second pieces: the page is capped, not a transcript dump
    n = 1200
    words = [
        {"word": f"w{i}.", "speaker_id": "S1", "start_time": i * 1.0, "end_time": i * 1.0 + 0.5}
        for i in range(n)
    ]
    dg, _ = make_digest(words=words, items=[item(1, 0.0, n + 5.0)])
    segs = [{"words": [i * 3, i * 3]} for i in range(400)]
    res = validate_plan(plan(segments=segs), dg, words)
    page = render_review_html(res, build_cut_report(res, dg, words), dg, "abcdef012345")
    assert len(page.encode()) < 250_000 and "more not shown" in page


# ---------------------------------------------------------------------------
# Guidance and schema
# ---------------------------------------------------------------------------


def test_every_preset_has_guidance_text_and_scrub_settings():
    for key in guidance.preset_keys():
        g = guidance.preset_guidance(key)
        assert (
            g["text"]
            and g["pause_min_s"] >= D.PAUSE_FLOOR_S - 1e-9
            and "remove_fillers" in g["scrub"]
        )
    assert guidance.preset_guidance("interview")["reorder_mode"] == "locked"
    assert "source order" in guidance.preset_guidance("interview")["text"]
    assert guidance.pause_min_for("tightener") == 0.3 and guidance.pause_min_for("interview") == 1.2
    assert len(guidance.list_presets()) == len(guidance.preset_keys())


def test_plan_schema_accepts_the_documented_example_shape():
    jsonschema = pytest.importorskip("jsonschema")
    from cutmaster_ai.cutmaster.chat.tools import _EXAMPLE_PLAN

    jsonschema.validate(
        {
            **_EXAMPLE_PLAN,
            "segments": [{"words": [0, 5], "drop": ["c1", [1, 2], {"kind": "pause"}]}],
        },
        CUT_PLAN_SCHEMA,
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"segments": []}, CUT_PLAN_SCHEMA)


def test_script_fixture_is_what_the_tests_assume():
    assert len(make_words()) == 67 and len(SCRIPT) == 7


def test_the_cut_skill_names_every_tool_the_schema_and_the_plan_keys():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "skills" / "cut" / "SKILL.md").read_text()
    head, _, body = text.partition("\n---\n")
    assert head.startswith("---") and "name: cut" in head and "description:" in head
    for tool in (
        "cutmaster_cut_prepare",
        "cutmaster_cut_digest",
        "cutmaster_cut_validate_plan",
        "cutmaster_cut_review",
        "cutmaster_cut_build",
        "cutmaster_review_cuts",
    ):
        assert tool in body, tool
    for key in CUT_PLAN_SCHEMA["properties"]:
        if key != "schema":
            assert f'"{key}"' in body or f"`{key}" in body or key in body, key
    for preset in guidance.preset_keys():
        assert f"| {preset} |" in body, preset
    for code in (
        "STT_NOT_CONFIGURED",
        "PLAN_CHANGED_SINCE_REVIEW",
        "SOURCE_TIMELINE_CHANGED",
        "VFR_SOURCE",
    ):
        assert code in body


def test_a_repeated_single_word_is_a_low_confidence_candidate_left_in():
    words = make_words([("S1", "This is a very very good shop and I like it a lot.", 0.0)])
    for w in words:  # a repeat is a repeat only when the gap is small
        w["start_time"] -= 0.0
    dg, _ = make_digest(words=words, items=[item(end_s=20.0)], preset="interview")
    flagged = [c for c in dg["candidates"] if c["evidence"].get("flagged")]
    assert flagged and flagged[0]["kind"] == "restart" and flagged[0]["confidence"] == "low"
    assert words[flagged[0]["words"][0]]["word"] == "very"
    res = validate_plan(
        plan(
            segments=[{"words": [0, 11], "drop": [{"kind": "restart", "min_confidence": "medium"}]}]
        ),
        dg,
        words,
    )
    assert len(res["plan"]["segments"]) == 1  # a low candidate is not matched by a medium filter


def test_false_start_evidence_reaches_the_candidate():
    words = make_words([("S2", "Well it was it was a tiny place on the corner.", 0.0)])
    dg, _ = make_digest(words=words, items=[item(end_s=20.0)], preset="interview")
    restart = next(c for c in dg["candidates"] if c["kind"] == "restart")
    assert restart["words"] == [1, 2] and restart["evidence"]["n"] == 2
    assert restart["evidence"]["gap_s"] < 0.6 and restart["confidence"] == "medium"


def test_a_merged_two_track_transcript_is_scrubbed_one_track_at_a_time():
    host = [{"word": "right", "speaker_id": "S1", "start_time": 0.0, "end_time": 0.3, "track": 1}]
    guest = [{"word": "right", "speaker_id": "S2", "start_time": 0.35, "end_time": 0.6, "track": 2}]
    words = sorted(host + guest, key=lambda w: w["start_time"])
    assert D.scrub_evidence(words, guidance.scrub_params_for("auto")).flagged == {}
    same_track = [{**w, "track": 1} for w in words]
    assert D.scrub_evidence(
        same_track, guidance.scrub_params_for("auto")
    ).flagged  # one speaker saying it twice
