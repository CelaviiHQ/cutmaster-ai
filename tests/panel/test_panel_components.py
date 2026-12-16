"""Render tests for the Phase 5 panel components (L9-E-001, E-002, E-005, E-006, E-007, E-011).

The panel has no JS test runner, so, as ``test_panel_axes_parity.py`` does for ``axes.ts``, this
runs node: ``apps/panel/scripts/render-fixtures.tsx`` is bundled with the esbuild that vite already
brings, takes fixtures on stdin and prints each component's server-rendered HTML. The assertions
are about what a person would be told: a placement mismatch is never rendered like success, a
"not analysed" item never shares the style of a clean one, and a run from before any of this
existed (empty or absent fields) renders without the new sections.

Skipped when node or the panel's ``node_modules`` is missing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_PANEL = Path(__file__).resolve().parents[2] / "apps" / "panel"
_ESBUILD = _PANEL / "node_modules" / ".bin" / "esbuild"
_SCRIPT = _PANEL / "scripts" / "render-fixtures.tsx"


@pytest.fixture(scope="module")
def render(tmp_path_factory):
    if shutil.which("node") is None or not _ESBUILD.exists() or not _SCRIPT.exists():
        pytest.skip("node and apps/panel/node_modules (esbuild) are needed for panel render tests")
    out = tmp_path_factory.mktemp("panel-render") / "render.cjs"
    built = subprocess.run(
        [
            str(_ESBUILD),
            str(_SCRIPT),
            "--bundle",
            "--platform=node",
            "--format=cjs",
            "--jsx=automatic",
            "--log-level=error",
            f"--outfile={out}",
        ],
        cwd=_PANEL,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr

    def run(*fixtures: dict) -> list[str]:
        proc = subprocess.run(
            ["node", str(out)],
            input=json.dumps(list(fixtures)),
            capture_output=True,
            text=True,
            cwd=_PANEL,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    return run


def _track(planned: int, placed: int) -> dict:
    return {
        "planned": planned,
        "placed": placed,
        "delta": placed - planned,
        "by_track": {"1": {"planned": planned, "placed": placed, "delta": placed - planned}},
    }


AGREES = {
    "verified": True,
    "readback": True,
    "durable": True,
    "tracks": {"video": _track(3, 3), "audio": _track(3, 3)},
    "duration": {"planned_frames": 240, "placed_frames": 240, "delta": 0, "within_tolerance": True},
    "notes": [],
}


# ---------------------------------------------------------------------------
# L9-E-001  accounting
# ---------------------------------------------------------------------------


def test_a_placement_mismatch_is_loud_and_not_success(render):
    mismatch = {
        **AGREES,
        "verified": False,
        "tracks": {"video": _track(3, 2), "audio": _track(3, 3)},
        "notes": ["PLACED COUNT DISAGREES WITH THE PLAN: video 1 planned 3, placed 2"],
    }
    (html,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": mismatch, "appended": 3},
        }
    )
    assert 'data-accounting="disagrees"' in html
    assert "PLACED COUNT DISAGREES WITH THE PLAN" in html
    assert 'role="alert"' in html
    assert "Placement verified" not in html
    # Resolve's own count is a footnote, not the headline.
    assert "Resolve reported 3 item(s) appended" in html
    # The per-track table carries planned, placed and the delta, and marks the row that is off.
    assert "<td>Video 1</td><td>3</td><td>2</td><td>-1</td>" in html
    assert 'class="is-off"' in html


def test_agreeing_counts_are_verified_success(render):
    (html,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": AGREES, "sourceUnchanged": True},
        }
    )
    assert 'data-accounting="verified"' in html
    assert "Placement verified" in html
    assert "DISAGREES" not in html and "NOT VERIFIED" not in html
    assert "The source timeline is untouched" in html


def test_a_readback_that_could_not_be_done_is_as_prominent_as_a_mismatch(render):
    unreadable = {
        "verified": False,
        "readback": False,
        "tracks": {},
        "notes": ["placement not verified: GetItemListInTrack returned nothing"],
    }
    (html,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": unreadable},
        }
    )
    assert 'data-accounting="unverified"' in html
    assert "PLACEMENT NOT VERIFIED" in html
    assert 'role="alert"' in html
    assert "Placement verified" not in html
    # A producer that does not say verified at all is not claimed as success either.
    (silent,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": {"tracks": {"video": _track(1, 1)}}},
        }
    )
    assert 'data-accounting="unverified"' in silent


def test_counts_that_agree_but_a_gap_or_lost_save_still_blocks_success(render):
    gappy = {
        **AGREES,
        "verified": False,
        "gaps": {"count": 2, "head": [{"track": "video 1", "start": 120, "end": 130}], "tail": []},
        "durable": False,
    }
    (html,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": gappy},
        }
    )
    assert 'data-accounting="problems"' in html
    assert "PLACEMENT DIFFERS FROM THE PLAN" in html
    assert "Gaps: 2" in html
    assert "gone after the project was saved" in html


def test_a_long_diff_shows_its_count_and_a_few_rows_not_all_of_them(render):
    head = [{"index": i, "status": "missing"} for i in range(5)]
    big = {
        **AGREES,
        "verified": False,
        "pieces": {"count": 130, "head": [], "tail": [], "mismatched": 40, "mismatches": head},
    }
    (html,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": big},
        }
    )
    assert "Pieces that differ: 40" in html
    assert html.count("status missing") == 5
    assert "and 35 more in the full record" in html
    assert "Show full record" in html


def test_an_older_server_with_no_accounting_renders_nothing(render):
    (html,) = render(
        {
            "component": "ExecuteAccountingCard",
            "props": {"runId": "abcdef012345", "accounting": None},
        }
    )
    assert html == ""


# ---------------------------------------------------------------------------
# L9-E-002  stale source card
# ---------------------------------------------------------------------------


def test_stale_source_card_offers_the_three_ways_on(render):
    (html,) = render(
        {"component": "StaleSourceCard", "props": {"message": "fingerprint differs", "busy": False}}
    )
    assert "The source timeline changed since analysis" in html
    for label in ("Re-analyze", "Start a new run", "Build anyway"):
        assert label in html
    assert "fingerprint differs" in html
    (busy,) = render({"component": "StaleSourceCard", "props": {"busy": True}})
    assert busy.count("disabled") >= 3


# ---------------------------------------------------------------------------
# L9-E-005  evidence, abstention
# ---------------------------------------------------------------------------

RECORDS = [
    {
        "kind": "filler",
        "span": [1.0, 1.4],
        "action": "remove",
        "confidence": "high",
        "rationale": "filler: um",
        "evidence": {"words": ["um"], "stage": "scrub"},
    },
    {
        "kind": "pause",
        "span": [5.0, 6.2],
        "action": "remove",
        "confidence": "low",
        "rationale": "pause 1.2 s",
        "evidence": {"marginal": True, "marginal_reason": "gate barely cleared"},
    },
    {
        "kind": "director",
        "span": [0.0, 30.0],
        "action": "keep",
        "confidence": None,
        "rationale": "hook",
        "evidence": {},
    },
]


def test_cuts_show_a_confidence_chip_and_low_confidence_goes_to_needs_a_human(render):
    (html,) = render(
        {
            "component": "CutRecordsCard",
            "props": {"records": RECORDS, "unverified": [], "skipped": []},
        }
    )
    assert "conf-chip--high" in html and "conf-chip--low" in html
    assert "2 cuts" in html  # the Director's keep is not a cut
    assert "Needs a human" in html and "marginal gate" in html
    assert "Not verified" not in html  # nothing to report: no empty alarm


def test_not_analysed_is_its_own_amber_box_never_the_style_of_clean(render):
    (html,) = render(
        {
            "component": "CutRecordsCard",
            "props": {
                "records": RECORDS[:1],
                "unverified": [{"what": "audio cues", "why": "no audio track on the timeline"}],
                "skipped": [
                    {"what": "speed-ramped piece", "why": "not carried to the new timeline"}
                ],
            },
        }
    )
    assert "notice--unverified" in html
    assert "Not verified" in html
    assert "not the same as clean" in html
    assert "audio cues" in html and "no audio track on the timeline" in html
    unverified_block = html[
        html.index("notice--unverified") : html.index("</ul>", html.index("notice--unverified"))
    ]
    assert (
        "conf-chip--high" not in unverified_block and "ok" not in unverified_block.split("<ul>")[0]
    )
    assert "Deliberately left alone (1)" in html


def test_an_old_run_with_no_evidence_renders_no_new_section(render):
    (html,) = render(
        {"component": "CutRecordsCard", "props": {"records": [], "unverified": [], "skipped": []}}
    )
    assert html == ""


def test_the_top_of_review_says_not_verified_when_anything_is(render):
    base_plan = {"preset": "vlog", "director": {"selected_clips": []}}
    clean, unverified, changed, bad_build = render(
        {"component": "PlanReportBar", "props": {"runId": "abcdef012345", "plan": base_plan}},
        {
            "component": "PlanReportBar",
            "props": {
                "runId": "abcdef012345",
                "plan": {**base_plan, "unverified": [{"what": "audio cues", "why": "x"}]},
            },
        },
        {
            "component": "PlanReportBar",
            "props": {
                "runId": "abcdef012345",
                "plan": {
                    **base_plan,
                    "source_unchanged": False,
                    "source_warning": "the source timeline changed",
                },
            },
        },
        {
            "component": "PlanReportBar",
            "props": {
                "runId": "abcdef012345",
                "plan": base_plan,
                "accounting": {"verified": False, "readback": False},
            },
        },
    )
    assert 'data-verified="false"' not in clean
    assert "Copy report" in clean  # the report is always one click away
    assert 'data-verified="false"' in unverified and "audio cues" in unverified
    assert "the source timeline changed" in changed
    assert "placement not verified in the last build" in bad_build


# ---------------------------------------------------------------------------
# L9-E-006  why this take
# ---------------------------------------------------------------------------

GROUP = {
    "group": 1,
    "clip_indexes": [3, 4],
    "takes": {
        "3": {
            "score": 61.0,
            "fillers_per_min": 6.0,
            "restarts": 2,
            "longest_clean_run_s": 4.0,
            "coverage": None,
            "duration_s": 12.0,
            "short": False,
        },
        "4": {
            "score": 88.0,
            "fillers_per_min": 1.2,
            "restarts": 0,
            "longest_clean_run_s": 11.0,
            "coverage": 0.82,
            "duration_s": 12.5,
            "short": False,
        },
    },
    "ranking": [4, 3],
    "caveat": "Fluency is not performance (text from the payload).",
}
WORDS = [
    {"start_time": 10.0, "end_time": 10.4, "clip_index": 4},
    {"start_time": 50.0, "end_time": 50.4, "clip_index": 3},
]


def test_why_this_take_shows_evidence_the_pick_and_the_payloads_caveat(render):
    (html,) = render(
        {
            "component": "TakeEvidenceCard",
            "props": {
                "groups": [GROUP],
                "segments": [{"start_s": 9.0, "end_s": 11.0}],
                "words": WORDS,
            },
        }
    )
    assert "Why this take" in html
    assert (
        "fluency 88/100" in html
        and "1.2 fillers/min" in html
        and "covers 82% of the script" in html
    )
    assert "longest clean run 11.0 s of 12.5 s" in html
    assert html.count("in the cut") == 1
    picked_li = html[html.index("is-picked") : html.index("</li>", html.index("is-picked"))]
    assert "Take 4" in picked_li
    # Best fluency first, and the caveat is whatever the server sent.
    assert html.index("Take 4") < html.index("Take 3")
    assert "Fluency is not performance (text from the payload)." in html


def test_a_short_take_is_ranked_last_not_dropped_and_no_group_renders_nothing(render):
    short_group = {
        **GROUP,
        "takes": {**GROUP["takes"], "3": {**GROUP["takes"]["3"], "short": True}},
    }
    html, empty = render(
        {
            "component": "TakeEvidenceCard",
            "props": {"groups": [short_group], "segments": [], "words": []},
        },
        {
            "component": "TakeEvidenceCard",
            "props": {"groups": [{**GROUP, "takes": {}}], "segments": [], "words": []},
        },
    )
    assert "under 3 s: ranked last, not dropped" in html
    assert "in the cut" not in html  # nothing to say which was used: no guess
    assert empty == ""


# ---------------------------------------------------------------------------
# L9-E-007 / E-011  busy banner, estimate confirm, usage text
# ---------------------------------------------------------------------------


def test_busy_banner_names_the_holder_and_is_absent_when_idle(render):
    idle, busy, hung = render(
        {"component": "ResolveBusyBanner", "busy": None},
        {
            "component": "ResolveBusyBanner",
            "busy": {
                "code": "RESOLVE_BUSY",
                "holder": "cutmaster_render",
                "since": None,
                "message": "busy",
                "retrying": True,
            },
        },
        {
            "component": "ResolveBusyBanner",
            "busy": {
                "code": "RESOLVE_HUNG",
                "holder": None,
                "since": None,
                "message": "Resolve did not answer",
                "retrying": False,
            },
        },
    )
    assert idle == ""
    assert "Resolve is busy with cutmaster_render" in busy and "retrying" in busy
    assert "Resolve is not answering" in hung and "resolve-busy--hung" in hung


def test_estimate_confirm_states_the_volume_and_the_assumptions(render):
    (html,) = render(
        {
            "component": "EstimateConfirm",
            "props": {
                "estimate": {
                    "frames": 120,
                    "calls": 6,
                    "tokens_estimate": 31000,
                    "cost_estimate": 0.0123,
                    "cost_complete": False,
                    "layers": [
                        {"name": "shot_tags", "frames": 120, "calls": 6},
                        {"name": "audio_cues", "frames": 0, "calls": 0},
                    ],
                    "assumptions": ["258 tokens per frame"],
                    "needs_confirm": True,
                },
                "onContinue": None,
                "onCancel": None,
            },
        }
    )
    assert "<strong>120 frames</strong>" in html and "<strong>6</strong> calls" in html
    assert "31.0k tokens" in html and "at least $0.01" in html
    assert (
        "shot tags: 120 frames" in html and "audio cues" not in html
    )  # a layer that sends nothing is not listed
    assert "258 tokens per frame" in html
    assert "Continue" in html and "Cancel" in html


def test_usage_text_is_an_estimate_and_leaves_out_an_unpriced_cost(render):
    priced, unpriced, tiny = render(
        {
            "usageLine": {
                "calls": 3,
                "input_tokens": 12000,
                "output_tokens": 300,
                "frames": 20,
                "cost_estimate": 0.04,
            }
        },
        {
            "usageLine": {
                "calls": 1,
                "input_tokens": 900,
                "output_tokens": 50,
                "frames": 0,
                "cost_estimate": None,
            }
        },
        {
            "usageLine": {
                "calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
                "frames": 1,
                "cost_estimate": 0.0004,
            }
        },
    )
    assert priced == "12.3k tokens, 20 frames, about $0.04"
    assert unpriced == "950 tokens"
    assert tiny == "15 tokens, 1 frame, about <$0.01"
