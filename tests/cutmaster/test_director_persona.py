"""Tests for the persona merge (Fix 2 of prompt-surface-v1).

The Director's prompts used to render only the cut intent's
``role_override`` when set, throwing away the content type's role
(e.g., a Vlog cut as Assembled Short would tell the model "you're a
TikTok editor" and never mention vlog). The merge keeps both visible.
"""

from __future__ import annotations

from types import SimpleNamespace

from cutmaster_ai.cutmaster.core.director import (
    _persona_text,
    _render_persona,
    _resolved_prompt_view,
)
from cutmaster_ai.cutmaster.data.content_profiles import CONTENT_PROFILES
from cutmaster_ai.cutmaster.data.cut_intents import CUT_INTENTS
from cutmaster_ai.cutmaster.data.presets import get_preset

# ---------------------------------------------------------------------------
# _render_persona
# ---------------------------------------------------------------------------


def test_narrative_intent_no_override_falls_back_to_single_sentence():
    """When the intent has no role_override (narrative), output is the
    legacy single-sentence form — byte-for-byte unchanged.
    """
    out = _render_persona("YouTube retention expert", None)
    assert out == "You are a YouTube retention expert."


def test_override_renders_two_sentence_merge():
    out = _render_persona("vlog editor", "TikTok editor")
    assert "You are a TikTok editor." in out
    assert "vlog editor" in out
    # Both axes visible
    assert out.count(".") == 2


def test_real_data_vlog_x_assembled_short_keeps_both_signals():
    """Spot-check the canonical motivating example from the proposal."""
    profile = CONTENT_PROFILES["vlog"]
    intent = CUT_INTENTS["assembled_short"]
    out = _render_persona(profile.role, intent.role_override)

    assert "TikTok / Reels editor" in out  # cut intent's role visible
    assert "YouTube retention expert" in out  # content type's role visible


# ---------------------------------------------------------------------------
# _resolved_prompt_view facade exposes _persona_text
# ---------------------------------------------------------------------------


def test_resolved_facade_carries_persona_text_attribute():
    """The flag-on facade computes and stores the merged persona."""
    from cutmaster_ai.cutmaster.data.axis_resolution import resolve_axes

    resolved = resolve_axes(
        content_type="vlog",
        cut_intent="assembled_short",
        timeline_mode="curated",
        duration_s=120,
        num_clips=1,
        takes_already_scrubbed=False,
    )
    view = _resolved_prompt_view(resolved)
    assert hasattr(view, "_persona_text")
    assert "TikTok / Reels editor" in view._persona_text
    assert "YouTube retention expert" in view._persona_text


def test_resolved_facade_role_attribute_still_single_phrase():
    """Other code paths still read ``role`` and expect a noun phrase, not
    a sentence. The merge lives in ``_persona_text``; ``role`` stays
    the cut intent's override (legacy override-wins behavior).
    """
    from cutmaster_ai.cutmaster.data.axis_resolution import resolve_axes

    resolved = resolve_axes(
        content_type="vlog",
        cut_intent="assembled_short",
        timeline_mode="curated",
        duration_s=120,
        num_clips=1,
        takes_already_scrubbed=False,
    )
    view = _resolved_prompt_view(resolved)
    assert "TikTok / Reels editor" in view.role
    # Sanity: not a full sentence
    assert not view.role.startswith("You are")


# ---------------------------------------------------------------------------
# _persona_text helper — dual-path
# ---------------------------------------------------------------------------


def test_persona_text_uses_explicit_attr_when_present():
    view = SimpleNamespace(role="ignored", _persona_text="You are X. Y.")
    assert _persona_text(view) == "You are X. Y."


def test_persona_text_falls_back_to_legacy_for_real_presetbundle():
    """Flag-off path: ``preset`` is a real PresetBundle with no
    ``_persona_text``. Must preserve the legacy 'You are a {role}.' form
    byte-for-byte so the flag-off prompt is unchanged.
    """
    preset = get_preset("vlog")
    out = _persona_text(preset)
    assert out == f"You are a {preset.role}."


# ---------------------------------------------------------------------------
# Matrix smoke test — every (content_type, cut_intent) pair renders
# ---------------------------------------------------------------------------


def test_matrix_renders_without_exception():
    """All 8 × 5 = 40 pairs must produce a string and contain both axes
    (when intent has an override) or the content role alone (narrative).
    """
    for ct_key, profile in CONTENT_PROFILES.items():
        for ci_key, intent in CUT_INTENTS.items():
            out = _render_persona(profile.role, intent.role_override)
            assert isinstance(out, str) and out, f"{ct_key} × {ci_key} empty"
            assert "You are a" in out, f"{ct_key} × {ci_key} missing 'You are a'"
            if intent.role_override:
                # Both axes must appear in the merged form
                assert intent.role_override in out, f"{ct_key} × {ci_key}: cut-intent role missing"
                assert profile.role in out, f"{ct_key} × {ci_key}: content-type role missing"
            else:
                # Narrative path: legacy single-sentence form, content role only
                assert profile.role in out
