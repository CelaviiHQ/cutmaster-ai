"""Tests for the few-shot example block (Fix 3 of prompt-surface-v1).

The validator-error inspection gate (see proposal) confirmed that 7 of 8
``validate_assembled_plan`` error types are pattern-shape issues that a
worked example would directly address. The example uses out-of-range
``item_index`` values (9001/9002/9003) so the validator catches any
accidental echo into the real plan as ``does not match any input take``.
"""

from __future__ import annotations

import os
from unittest import mock

from cutmaster_ai.cutmaster.core import director
from cutmaster_ai.cutmaster.core.director import (
    _ASSEMBLED_FEW_SHOT_EXAMPLE,
    _CLIP_HUNTER_FEW_SHOT_EXAMPLE,
    _SHORT_GENERATOR_FEW_SHOT_EXAMPLE,
    _few_shot_block_assembled,
    _few_shot_block_clip_hunter,
    _few_shot_block_short_generator,
)
from cutmaster_ai.cutmaster.data.presets import get_preset


def _take(idx: int) -> dict:
    return {
        "item_index": idx,
        "source_name": f"clip_{idx}.mov",
        "start_s": 0.0,
        "end_s": 1.0,
        "transcript": [
            {"i": 0, "word": "hi", "start_time": 0.0, "end_time": 0.5, "speaker_id": "S1"}
        ],
    }


# ---------------------------------------------------------------------------
# _few_shot_block_assembled — env-var gate
# ---------------------------------------------------------------------------


def test_few_shot_block_empty_when_flag_unset():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CUTMASTER_DIRECTOR_FEW_SHOT", None)
        assert _few_shot_block_assembled() == ""


def test_few_shot_block_empty_when_flag_zero():
    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": "0"}):
        assert _few_shot_block_assembled() == ""


def test_few_shot_block_renders_when_flag_one():
    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": "1"}):
        out = _few_shot_block_assembled()
    assert out == _ASSEMBLED_FEW_SHOT_EXAMPLE


def test_few_shot_block_accepts_truthy_variants():
    for value in ("true", "yes", "on", "TRUE", "On"):
        with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": value}):
            assert _few_shot_block_assembled() == _ASSEMBLED_FEW_SHOT_EXAMPLE


# ---------------------------------------------------------------------------
# Example content — safety properties
# ---------------------------------------------------------------------------


def test_example_uses_out_of_range_item_indices():
    """If the model accidentally echoes the example, the validator should
    catch it via 'item_index does not match any input take'. Out-of-range
    sentinel values are the defense.
    """
    for sentinel in ("9001", "9002", "9003"):
        assert sentinel in _ASSEMBLED_FEW_SHOT_EXAMPLE, f"sentinel {sentinel} missing from example"


def test_example_is_clearly_labelled_as_reference_only():
    assert "EXAMPLE OF GOOD OUTPUT" in _ASSEMBLED_FEW_SHOT_EXAMPLE
    assert "NOT data to cut" in _ASSEMBLED_FEW_SHOT_EXAMPLE
    # "deliberately out of range" spans a newline in the source string;
    # check the two halves separately.
    assert "deliberately" in _ASSEMBLED_FEW_SHOT_EXAMPLE
    assert "out of range" in _ASSEMBLED_FEW_SHOT_EXAMPLE
    assert "end of example" in _ASSEMBLED_FEW_SHOT_EXAMPLE


def test_example_demonstrates_reorder_and_drop():
    """The example's value is teaching three behaviors the model gets
    wrong: reordering takes, dropping takes entirely, picking hook_index.
    """
    # Reorder: 9002 appears before 9001 in selections
    pos_9002 = _ASSEMBLED_FEW_SHOT_EXAMPLE.find('"item_index": 9002')
    pos_9001 = _ASSEMBLED_FEW_SHOT_EXAMPLE.find('"item_index": 9001')
    assert 0 < pos_9002 < pos_9001, "example should show 9002 before 9001 (reorder)"

    # Drop: 9003 must NOT appear in the selections array (it does appear
    # in the reasoning string — that's intentional, the example teaches
    # the model to name dropped takes in reasoning).
    selections_start = _ASSEMBLED_FEW_SHOT_EXAMPLE.find('"selections": [')
    selections_end = _ASSEMBLED_FEW_SHOT_EXAMPLE.find("]", selections_start)
    selections_block = _ASSEMBLED_FEW_SHOT_EXAMPLE[selections_start:selections_end]
    assert "9003" not in selections_block, (
        "9003 should not appear in the selections array (it's the dropped take)"
    )


# ---------------------------------------------------------------------------
# _assembled_prompt — integration
# ---------------------------------------------------------------------------


def test_prompt_omits_example_when_flag_off():
    preset = get_preset("vlog")
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CUTMASTER_DIRECTOR_FEW_SHOT", None)
        prompt = director._assembled_prompt(preset, [_take(0)], user_settings={})
    assert "EXAMPLE OF GOOD OUTPUT" not in prompt


def test_prompt_includes_example_when_flag_on():
    preset = get_preset("vlog")
    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": "1"}):
        prompt = director._assembled_prompt(preset, [_take(0)], user_settings={})
    assert "EXAMPLE OF GOOD OUTPUT" in prompt
    # Example precedes the real TAKES block — order matters for the model
    assert prompt.index("EXAMPLE OF GOOD OUTPUT") < prompt.index("USER SETTINGS")
    assert prompt.index("USER SETTINGS") < prompt.index("TAKES (")


def test_prompt_with_flag_on_still_contains_real_takes_after():
    """Sanity: turning on the example must not displace the real takes
    block. The model needs to see both — example for shape, real takes
    for data.
    """
    preset = get_preset("vlog")
    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": "1"}):
        prompt = director._assembled_prompt(preset, [_take(0)], user_settings={})
    assert "TAKES (" in prompt
    # The real take's item_index (0) appears in the prompt — not echoed
    # from the example which uses 9001+
    assert '"item_index":0' in prompt or "TAKE 0" in prompt


# ---------------------------------------------------------------------------
# Clip Hunter few-shot
# ---------------------------------------------------------------------------


def test_clip_hunter_few_shot_gated_by_same_flag():
    """All few-shot blocks share CUTMASTER_DIRECTOR_FEW_SHOT."""
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CUTMASTER_DIRECTOR_FEW_SHOT", None)
        assert _few_shot_block_clip_hunter() == ""
    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": "1"}):
        assert _few_shot_block_clip_hunter() == _CLIP_HUNTER_FEW_SHOT_EXAMPLE


def test_clip_hunter_example_uses_out_of_range_sentinels():
    """Clip Hunter's validator will reject out-of-transcript-range timestamps,
    so echoing the example timestamps gets caught automatically.
    """
    for sentinel in ("9001.5", "9032.5", "9006.2"):
        assert sentinel in _CLIP_HUNTER_FEW_SHOT_EXAMPLE, (
            f"sentinel {sentinel} missing from clip_hunter example"
        )


def test_clip_hunter_example_clearly_labelled():
    assert "EXAMPLE OF GOOD OUTPUT" in _CLIP_HUNTER_FEW_SHOT_EXAMPLE
    assert "NOT data to score" in _CLIP_HUNTER_FEW_SHOT_EXAMPLE
    assert "end of example" in _CLIP_HUNTER_FEW_SHOT_EXAMPLE


def test_clip_hunter_example_demonstrates_schema_fields():
    """The example must exhibit all required ClipCandidate fields so the
    model learns the output shape from one read.
    """
    for field in (
        "start_s",
        "end_s",
        "quote",
        "engagement_score",
        "suggested_caption",
        "reasoning",
    ):
        assert f'"{field}"' in _CLIP_HUNTER_FEW_SHOT_EXAMPLE, (
            f"clip_hunter example missing field {field}"
        )


# ---------------------------------------------------------------------------
# Short Generator few-shot
# ---------------------------------------------------------------------------


def test_short_generator_few_shot_gated_by_same_flag():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CUTMASTER_DIRECTOR_FEW_SHOT", None)
        assert _few_shot_block_short_generator() == ""
    with mock.patch.dict(os.environ, {"CUTMASTER_DIRECTOR_FEW_SHOT": "1"}):
        assert _few_shot_block_short_generator() == _SHORT_GENERATOR_FEW_SHOT_EXAMPLE


def test_short_generator_example_uses_out_of_range_sentinels():
    for sentinel in ("9001.5", "9145.2", "9210.0"):
        assert sentinel in _SHORT_GENERATOR_FEW_SHOT_EXAMPLE, (
            f"sentinel {sentinel} missing from short_generator example"
        )


def test_short_generator_example_demonstrates_multi_span_shape():
    """Short Generator candidates have a `spans` array — the example must
    show one (and show jump-cut composition across non-adjacent timestamps).
    """
    assert '"spans"' in _SHORT_GENERATOR_FEW_SHOT_EXAMPLE
    # At least 3 distinct spans visible (per the rules: 3-8 spans per short)
    assert _SHORT_GENERATOR_FEW_SHOT_EXAMPLE.count('"start_s"') >= 3
    # Verbatim "total_s" field present
    assert '"total_s"' in _SHORT_GENERATOR_FEW_SHOT_EXAMPLE
