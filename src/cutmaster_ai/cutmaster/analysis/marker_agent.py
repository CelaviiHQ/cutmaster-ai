"""Marker agent — reads selected cuts and drops B-Roll / cutaway markers.

Markers are suggestions for the editor, not commands. Spec §3.1 marker
vocabulary templates come from the preset.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ...intelligence import llm
from ..stt.speakers import apply_speaker_labels, detect_speakers

if TYPE_CHECKING:
    from ..core.director import DirectorPlan
    from ..data.presets import PresetBundle


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------


class MarkerSuggestion(BaseModel):
    """A single marker suggestion.

    ``at_s`` is in the ORIGINAL timeline's time (seconds). The execute stage
    maps it to the new timeline's frame after segments are stitched.
    """

    at_s: float = Field(description="Time (s) in the original timeline where the cue occurs.")
    color: str = Field(default="Blue")
    name: str
    note: str = Field(default="")
    duration_frames: int = Field(default=1, ge=1)


class MarkerPlan(BaseModel):
    markers: list[MarkerSuggestion]


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------


def _prompt(
    preset: PresetBundle,
    plan: DirectorPlan,
    transcript: list[dict],
    user_settings: dict | None = None,
) -> str:
    # Extract just the words inside the selected_clips so the model sees
    # exactly what the final cut contains.
    selected_words: list[dict] = []
    for seg in plan.selected_clips:
        for w in transcript:
            if seg.start_s <= w["start_time"] and w["end_time"] <= seg.end_s + 1e-3:
                selected_words.append(w)

    # v2-5: honour user speaker labels so marker names can reference "Host"
    # / "Guest" directly instead of the STT's raw ``S1`` / ``S2`` tags.
    labels = (user_settings or {}).get("speaker_labels") or None
    selected_words = apply_speaker_labels(selected_words, labels)
    roster = detect_speakers(selected_words)
    speaker_hint = ""
    if len(roster) >= 2:
        speaker_hint = (
            "\n\nSPEAKER CONTEXT — each word carries a `speaker_id`; "
            f"speakers in this cut: {', '.join(roster)}. When a marker is "
            "speaker-specific (a visual referenced by one person only), "
            "include the speaker tag in the marker's `name` so the editor "
            'can tell them apart (e.g. "Cutaway — Guest: {subject}").'
        )

    cue_list = ", ".join(f'"{c}"' for c in preset.cue_vocabulary)
    mv_list = "\n".join(f"  - {m}" for m in preset.marker_vocabulary)

    return f"""You are a {preset.role}. Read the words below (already the final selected cut) and suggest B-Roll or cutaway markers wherever the speaker explicitly refers to something visual.

CUE VOCABULARY — look for these phrases or paraphrases:
{cue_list}

MARKER VOCABULARY — use these name templates:
{mv_list}

RULES:
1. Only suggest a marker when the text clearly references an external visual the viewer would benefit from seeing.
2. ``at_s`` must match the ``start_time`` of the cue word (the moment the cue begins).
3. Do not over-mark — quality over quantity. If nothing is worth marking, return an empty ``markers`` array.
4. Keep ``name`` short (< 60 chars). Put detail in ``note``.{speaker_hint}

SELECTED WORDS (JSON array):
{json.dumps(selected_words, separators=(",", ":"))}
"""


def suggest_markers(
    plan: DirectorPlan,
    transcript: list[dict],
    preset: PresetBundle,
    user_settings: dict | None = None,
) -> MarkerPlan:
    """Run the Marker agent over a Director plan."""
    return llm.call_structured(
        agent="marker",
        prompt=_prompt(preset, plan, transcript, user_settings),
        response_schema=MarkerPlan,
        temperature=0.3,
    )


# ---------------------------------------------------------------------------
# Window validation (L8-E-015)
# ---------------------------------------------------------------------------

#: A marker that asked for a window wider than a point keeps at least this much of it.
MARKER_MIN_WINDOW_S = 0.8
#: A window stops this far before the end of the piece that holds it (the next cut).
MARKER_END_INSET_S = 0.15
#: Markers closer than this on the cut timeline are one cue, not two.
MARKER_MIN_SPACING_S = 1.0


def validate_markers(
    markers: list,
    resolved: list[dict],
    *,
    fps: float,
    min_window_s: float = MARKER_MIN_WINDOW_S,
    end_inset_s: float = MARKER_END_INSET_S,
    min_spacing_s: float = MARKER_MIN_SPACING_S,
) -> dict:
    """Check B-roll marker windows against the pieces of the cut (pure).

    ``markers`` are ``MarkerSuggestion`` objects or dicts (``at_s`` in source-timeline time);
    ``resolved`` is the list ``execute_plan`` maps with (``{"start_s", "end_s", ...}`` per
    kept piece, in order). Rules: a window is clipped to the end of the piece that holds its
    start, less ``end_inset_s``; a window that asked for more than a point and keeps under
    ``min_window_s`` after clipping is dropped rather than placed poorly; a point marker
    (one frame) is kept unless it starts on the last frame of its piece; markers within
    ``min_spacing_s`` of the previous kept one on the cut timeline are dropped; a marker
    in a cut-out stretch is dropped. Returns ``{"kept", "adjusted", "dropped"}``: ``kept``
    are marker dicts (``duration_frames`` already clipped), ``adjusted`` and ``dropped``
    carry ``name``, ``original_at_s`` and ``reason`` (the shape of ``markers_skipped``).
    """
    kept: list[dict] = []
    adjusted: dict[int, dict] = {}  # id(marker dict) -> entry, kept only if the marker is
    dropped: list[dict] = []

    def drop(m: dict, reason: str) -> None:
        dropped.append({"name": m.get("name"), "original_at_s": m.get("at_s"), "reason": reason})

    placed: list[tuple[int, dict]] = []  # (new-timeline start frame, marker dict)
    for raw in markers:
        m = dict(raw.model_dump() if hasattr(raw, "model_dump") else raw)
        at_s = float(m.get("at_s", 0.0))
        running = 0.0
        piece = None
        for p in resolved:
            dur = p["end_s"] - p["start_s"]
            if p["start_s"] <= at_s <= p["end_s"]:
                piece = (running + (at_s - p["start_s"]), running + dur)
                break
            running += dur
        if piece is None:
            drop(m, "falls between selected segments (cut out)")
            continue
        pos_f = round(piece[0] * fps)
        end_f = round(piece[1] * fps)
        want = max(1, int(m.get("duration_frames") or 1))
        if want == 1:
            if pos_f >= end_f:
                drop(m, "starts on the last frame of its piece")
                continue
            placed.append((pos_f, m))
            continue
        limit_f = end_f - round(end_inset_s * fps)
        avail = limit_f - pos_f
        if avail >= want:
            placed.append((pos_f, m))
            continue
        if avail < min(want, round(min_window_s * fps)):
            drop(
                m,
                f"window of {max(avail, 0)} frame(s) before the end of its piece is under the "
                f"{min_window_s:g} s minimum (asked for {want})",
            )
            continue
        m["duration_frames"] = avail
        adjusted[id(m)] = {
            "name": m.get("name"),
            "original_at_s": at_s,
            "from_frames": want,
            "to_frames": avail,
            "reason": "clipped to the end of its piece",
        }
        placed.append((pos_f, m))

    last_pos: int | None = None
    last_name = None
    for pos_f, m in sorted(placed, key=lambda t: t[0]):
        if last_pos is not None and (pos_f - last_pos) < round(min_spacing_s * fps):
            drop(m, f"within {min_spacing_s:g} s of marker '{last_name}'")
            continue
        kept.append(m)
        last_pos, last_name = pos_f, m.get("name")
    return {
        "kept": kept,
        "adjusted": [adjusted[id(m)] for m in kept if id(m) in adjusted],
        "dropped": dropped,
    }
