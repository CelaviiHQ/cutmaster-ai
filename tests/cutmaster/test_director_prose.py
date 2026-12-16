"""Tests for the prose-mode take renderer (Fix 1 of prompt-surface-v1).

The Director's assembled-mode prompt today dumps takes as compact JSON
(151k+ chars on a 258-take Ep02 build). The prose renderer emits the
same data with inline ``[W{i}]`` markers; the output schema (model
returns ``kept_word_spans``) is unchanged.
"""

from __future__ import annotations

import json
import os
from unittest import mock

from cutmaster_ai.cutmaster.core import director
from cutmaster_ai.cutmaster.core.director import _render_takes_prose
from cutmaster_ai.cutmaster.data.presets import get_preset


def _take(idx: int, words: list[tuple[str, float, float, str]], name: str = "clip.mov") -> dict:
    """Build a take with explicit speaker per word.

    ``words`` is a list of ``(word_text, start_s, end_s, speaker_id)``.
    """
    return {
        "item_index": idx,
        "source_name": name,
        "start_s": words[0][1] if words else 0.0,
        "end_s": words[-1][2] if words else 0.0,
        "transcript": [
            {"i": i, "word": w, "start_time": s, "end_time": e, "speaker_id": spk}
            for i, (w, s, e, spk) in enumerate(words)
        ],
    }


def test_renders_two_take_fixture_cleanly():
    takes = [
        _take(0, [("Hello", 0.0, 0.5, "S1"), ("world", 0.5, 1.0, "S1")], name="a.mov"),
        _take(1, [("Goodbye", 1.0, 1.5, "S1")], name="b.mov"),
    ]
    out = _render_takes_prose(takes)

    assert "TAKE 0 — a.mov — 0.0s–1.0s — Speaker S1" in out
    assert "TAKE 1 — b.mov — 1.0s–1.5s — Speaker S1" in out
    assert "Hello world" in out
    assert "Goodbye" in out


def test_marker_at_position_zero_of_every_take():
    takes = [
        _take(0, [("a", 0.0, 0.1, "S1")]),
        _take(1, [("b", 0.0, 0.1, "S1")]),
    ]
    out = _render_takes_prose(takes)
    # Each take's body starts with [W0]
    assert out.count("[W0]") == 2


def test_marker_every_15_words_for_long_take():
    # 40 words → expect [W0], [W15], [W30] at minimum (positions 0, 15, 30)
    words = [(f"w{i}", float(i) * 0.1, float(i) * 0.1 + 0.1, "S1") for i in range(40)]
    take = _take(0, words)
    out = _render_takes_prose([take])

    assert "[W0]" in out
    assert "[W15]" in out
    assert "[W30]" in out
    # No marker at position 14 (one short of the gap)
    assert "[W14]" not in out


def test_speaker_change_marker_inline():
    words = [
        ("Hi", 0.0, 0.2, "S1"),
        ("there", 0.2, 0.4, "S1"),
        ("Hey", 0.4, 0.6, "S2"),  # speaker change
        ("back", 0.6, 0.8, "S2"),
    ]
    take = _take(0, words)
    out = _render_takes_prose([take])
    assert "[Speaker S2]" in out
    # The header still names the take's first speaker
    assert "Speaker S1" in out.split("\n")[0]


def test_empty_takes_list_renders_to_empty_string():
    assert _render_takes_prose([]) == ""


def test_take_with_no_words_still_renders_header():
    take = {
        "item_index": 7,
        "source_name": "ghost.mov",
        "start_s": 5.0,
        "end_s": 6.0,
        "transcript": [],
    }
    out = _render_takes_prose([take])
    assert "TAKE 7 — ghost.mov — 5.0s–6.0s — Speaker ?" in out


def test_round_trip_word_indices_match_source():
    """The model emits kept_word_spans referencing the i values it sees.
    Prose markers must reference the same i values present in the input
    transcript — never invented or re-indexed.
    """
    take = _take(
        0,
        [
            ("alpha", 0.0, 0.1, "S1"),
            ("beta", 0.1, 0.2, "S1"),
            ("gamma", 0.2, 0.3, "S1"),
        ],
    )
    # Mutate i values to non-default to prove they're preserved
    take["transcript"][0]["i"] = 100
    take["transcript"][1]["i"] = 101
    take["transcript"][2]["i"] = 102
    out = _render_takes_prose([take])
    # First marker should be [W100], not [W0]
    assert "[W100]" in out
    assert "[W0]" not in out


def test_prose_smaller_than_json_for_realistic_take():
    """Spike replication — prose should be substantially smaller than
    compact JSON for the same takes. The Ep02 ratio is ~17%; we assert
    a much looser ceiling here to guard the principle, not the number.
    """
    # 5 takes × 20 words each
    takes = []
    for ti in range(5):
        words = [(f"w{i}", float(i) * 0.1, float(i) * 0.1 + 0.1, "S1") for i in range(20)]
        takes.append(_take(ti, words))

    json_size = len(json.dumps(takes, separators=(",", ":")))
    prose_size = len(_render_takes_prose(takes))
    assert prose_size < json_size * 0.6, (
        f"prose should be <60% of JSON size; got {prose_size / json_size:.0%}"
    )


def test_env_var_selects_prose_branch_in_assembled_prompt():
    """End-to-end: CUTMASTER_DIRECTOR_PROMPT_MODE=prose makes the
    assembled prompt render the prose header + body, not the JSON dump.
    """
    take = _take(0, [("hello", 0.0, 0.5, "S1")])
    preset = get_preset("vlog")

    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_PROMPT_MODE": "prose"}):
        prompt = director._assembled_prompt(preset, [take], user_settings={})
    assert "TAKES (prose with [W{i}] word-index markers):" in prompt
    assert "TAKE 0 — clip.mov" in prompt
    assert "TAKES (JSON array):" not in prompt


def test_env_var_default_is_json_branch():
    """Unset env var → JSON branch (preserves today's behavior)."""
    take = _take(0, [("hello", 0.0, 0.5, "S1")])
    preset = get_preset("vlog")

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CUTMASTER_DIRECTOR_PROMPT_MODE", None)
        prompt = director._assembled_prompt(preset, [take], user_settings={})
    assert "TAKES (JSON array):" in prompt
    assert "TAKE 0 — clip.mov" not in prompt
