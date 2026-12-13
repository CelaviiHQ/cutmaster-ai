"""Presets as guidance text for the chat model (L8-E-037).

``data/presets.py`` bundles what the panel's Director is told per content type.  From chat the
host's model plays the Director, so the same bundle is handed over as text and as the
deterministic settings the digest uses (which scrub rules, how long a pause must be to be a
candidate).  Nothing here calls a model.
"""

from __future__ import annotations

from ..analysis.scrubber import DEFAULT_DEAD_AIR_S, ScrubParams
from ..data.presets import PRESETS, get_preset

#: The preset used when none fits: the scrubber's own defaults and generic guidance.
AUTO = "auto"
_REORDER = {
    "locked": "keep the source order (the cold open may come first)",
    "preserve_macro": "reorder only inside a chapter, never across chapters",
    "free": "reorder freely if it serves the story",
}


def preset_keys() -> list[str]:
    return [AUTO, *PRESETS]


def scrub_params_for(key: str) -> ScrubParams:
    if key == AUTO:
        return ScrubParams()
    return ScrubParams(**get_preset(key).scrub_defaults)


def pause_min_for(key: str) -> float:
    """The silence, in seconds, from which a gap between two words is a pause candidate."""
    if key == AUTO:
        return DEFAULT_DEAD_AIR_S
    return float(get_preset(key).scrub_defaults.get("dead_air_threshold_s", DEFAULT_DEAD_AIR_S))


def preset_guidance(key: str) -> dict:
    """The preset as data plus a ``text`` paragraph the model can follow."""
    if key == AUTO:
        text = (
            "No preset: act as a documentary editor. Keep the strongest material in the order "
            "that tells the story, take out fillers, false starts and dead air, keep the "
            "speaker's pauses where they carry meaning."
        )
        return {
            "key": AUTO,
            "label": "Auto",
            "text": text,
            "pause_min_s": pause_min_for(AUTO),
            "scrub": scrub_params_for(AUTO).model_dump(exclude={"filler_vocabulary"}),
        }
    p = get_preset(key)
    lines = [
        f"Act as a {p.role}.",
        f"Opening: {p.hook_rule}.",
        f"Pacing: {p.pacing}.",
        f"Order: {_REORDER[p.reorder_mode]}.",
        f"Pieces of {p.min_segment_s:g} to {p.max_segment_s:g} s, about {p.target_segment_s:g} s "
        "when you are choosing moments rather than tightening.",
    ]
    if p.speaker_awareness:
        lines.append(p.speaker_awareness)
    if p.exclude_categories:
        lines.append(
            "Usually leave out: "
            + "; ".join(
                f"{c.label.lower()} ({c.description.rstrip('.')})"
                for c in p.exclude_categories
                if c.checked_by_default
            )
            + "."
        )
        extra = [c.label.lower() for c in p.exclude_categories if not c.checked_by_default]
        if extra:
            lines.append("Leave out only if asked: " + ", ".join(extra) + ".")
    if p.cue_vocabulary:
        lines.append(
            "Phrases that often open a visual beat: " + "; ".join(p.cue_vocabulary[:6]) + "."
        )
    if p.marker_vocabulary:
        lines.append("Marker names: " + "; ".join(p.marker_vocabulary) + ".")
    return {
        "key": p.key,
        "label": p.label,
        "role": p.role,
        "hook_rule": p.hook_rule,
        "pacing": p.pacing,
        "reorder_mode": p.reorder_mode,
        "min_segment_s": p.min_segment_s,
        "target_segment_s": p.target_segment_s,
        "max_segment_s": p.max_segment_s,
        "text": " ".join(lines),
        "pause_min_s": pause_min_for(key),
        "scrub": scrub_params_for(key).model_dump(exclude={"filler_vocabulary"}),
    }


def list_presets() -> list[dict]:
    """One line per preset for a chooser: key, label, what it is for."""
    rows = [{"key": AUTO, "label": "Auto", "for": "anything: generic documentary-editor guidance"}]
    rows += [{"key": p.key, "label": p.label, "for": p.pacing} for p in PRESETS.values()]
    return rows
