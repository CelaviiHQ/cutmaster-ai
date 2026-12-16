"""Tightener mode — per-take word-block segmentation (no Director LLM).

v2-3 is a configuration of v2-2's assembled pipeline: `timeline_mode=assembled`
and `reorder_allowed=false` are forced, the transcript is aggressively scrubbed,
and this module directly converts the scrubbed words into CutSegments. No
Director call — the scrubber's output IS the edit.

Inside a take, the scrubber has already removed filler + dead-air words,
leaving time gaps where they used to live. We split the take into CutSegments
on any gap larger than ``gap_threshold_s``. This yields a tight, filler-free
playback that preserves the take's original order.

Pure — no Resolve, no LLM. Testable with plain word dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.director import CutSegment
from ..data.tightness import TightnessSettings, tightness_settings
from ._records import cut_record, skipped, unverified

DEFAULT_BLOCK_GAP_S = 0.3

#: Fewer words than this and "no punctuation" proves nothing.
MIN_WORDS_TO_JUDGE_PUNCTUATION = 20
#: A transcript where fewer than this share of words carry trailing punctuation is unpunctuated.
UNPUNCTUATED_SHARE = 0.02
#: A removed pause keeps at most this share of itself as handles, so something is always cut.
MAX_HANDLE_SHARE_OF_GAP = 0.4

_SENTENCE_END = ".?!\u2026"
_CLAUSE_END = ",;:"
_TRAILING_QUOTES = "\"')]}\u201d\u2019"


@dataclass
class TightenResult:
    """Segments plus the evidence for every pause that was removed or deliberately kept.

    ``cut_records`` / ``unverified`` / ``skipped`` are the L8-E-006 shapes (plain dicts, see
    ``_records.py``); the pipeline stores them in ``run["cut_records"]``,
    ``run["unverified"]`` and ``run["skipped"]``.
    """

    segments: list[CutSegment]
    cut_records: list[dict] = field(default_factory=list)
    unverified: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)


def pause_class(prev_word_text: str) -> str:
    """Where a pause sits: ``sentence`` (after ``. ? !``), ``clause`` (after ``, ; :``) or ``none``."""
    t = (prev_word_text or "").rstrip().rstrip(_TRAILING_QUOTES)
    if t and t[-1] in _SENTENCE_END:
        return "sentence"
    if t and t[-1] in _CLAUSE_END:
        return "clause"
    return "none"


def classify_pause(prev_word_text: str, tightness: str | None = "balanced") -> float:
    """Block-gap multiplier for a pause after ``prev_word_text`` (pure).

    A sentence-final pause is breathing room and is kept longer than a mid-clause one:
    after ``. ? !`` the threshold scales by the tightness row's sentence multiplier (2.5 on
    ``balanced``), after ``, ; :`` by its clause multiplier (1.5), otherwise 1.0. ``tight`` is
    1.0 everywhere. The gap itself does not enter: the multiplier is about where the pause is.
    """
    return _multiplier(pause_class(prev_word_text), tightness_settings(tightness))


def _multiplier(klass: str, s: TightnessSettings) -> float:
    return (
        s.sentence_multiplier
        if klass == "sentence"
        else s.clause_multiplier
        if klass == "clause"
        else 1.0
    )


def is_unpunctuated(words: list[dict]) -> bool:
    """True when too few words carry trailing punctuation for the pause classes to mean anything."""
    if len(words) < MIN_WORDS_TO_JUDGE_PUNCTUATION:
        return False
    marked = sum(1 for w in words if pause_class(str(w.get("word", ""))) != "none")
    return marked / len(words) < UNPUNCTUATED_SHARE


def _base_gap_s(
    settings: TightnessSettings,
    gap_threshold_s: float | None,
    remove_dead_air: bool,
    dead_air_threshold_s: float | None,
) -> float:
    if gap_threshold_s is not None:
        return float(gap_threshold_s)
    if remove_dead_air and dead_air_threshold_s:
        return max(settings.block_gap_s, float(dead_air_threshold_s))
    return settings.block_gap_s


def plan_tighten(
    takes: list[dict],
    *,
    params=None,
    tightness: str | None = None,
    remove_dead_air: bool | None = None,
    dead_air_threshold_s: float | None = None,
    gap_threshold_s: float | None = None,
    handle_s: float | None = None,
) -> TightenResult:
    """Split every take into kept-word blocks and say why each pause went or stayed.

    ``params`` is a ``ScrubParams`` (or anything with ``tightness``, ``remove_dead_air`` and
    ``dead_air_threshold_s``); the keyword arguments override it. The block gap is the
    tightness row's, raised to the preset's ``dead_air_threshold_s`` when ``remove_dead_air``
    is on (that parameter used to change nothing), or ``gap_threshold_s`` when given. A pause
    after a sentence end or a comma has to be longer to be cut (``classify_pause``) unless the
    transcript is unpunctuated, in which case the plain gap applies, the records say
    ``confidence="low"`` and one ``unverified`` item names why. A removed pause keeps
    ``handle_s`` of itself on each side, never more than 40% of it and never past a word.
    """
    if params is not None:
        tightness = tightness if tightness is not None else getattr(params, "tightness", None)
        if remove_dead_air is None:
            remove_dead_air = getattr(params, "remove_dead_air", False)
        if dead_air_threshold_s is None:
            dead_air_threshold_s = getattr(params, "dead_air_threshold_s", None)
    settings = tightness_settings(tightness)
    base_gap = _base_gap_s(settings, gap_threshold_s, bool(remove_dead_air), dead_air_threshold_s)
    handle = settings.handle_s if handle_s is None else float(handle_s)
    scaled = settings.sentence_multiplier != 1.0 or settings.clause_multiplier != 1.0

    all_words = [w for t in takes for w in (t.get("transcript") or [])]
    unpunct = scaled and is_unpunctuated(all_words)

    result = TightenResult(segments=[])
    if unpunct:
        result.unverified.append(
            unverified(
                "pause_classification",
                "fewer than 2% of the words carry punctuation, so sentence-final and mid-clause "
                f"pauses cannot be told apart; the plain {base_gap:g} s gap was used for every pause",
            )
        )

    for take in takes:
        _segment_take(take, base_gap, handle, settings, unpunct, result)
    return result


def _segment_take(
    take: dict,
    base_gap: float,
    handle: float,
    settings: TightnessSettings,
    unpunct: bool,
    result: TightenResult,
) -> None:
    words = take.get("transcript") or []
    if not words:
        return

    item_index = take.get("item_index", -1)
    source_name = take.get("source_name", "")

    # Each join between consecutive kept words: split or keep.
    splits: list[int] = []  # index i where a new block starts at words[i]
    decisions: dict[int, dict] = {}
    for i in range(1, len(words)):
        gap = float(words[i]["start_time"]) - float(words[i - 1]["end_time"])
        prev_text = str(words[i - 1].get("word", ""))
        klass = pause_class(prev_text)
        mult = 1.0 if unpunct else _multiplier(klass, settings)
        threshold = base_gap * mult
        decisions[i] = {"gap": gap, "class": klass, "mult": mult, "threshold": threshold}
        if gap > threshold:
            splits.append(i)
        elif gap > base_gap:
            result.skipped.append(
                skipped(
                    f"pause {words[i - 1]['end_time']:.2f}-{words[i]['start_time']:.2f} s "
                    f"after '{prev_text}'",
                    f"{gap:.2f} s is under the {threshold:.2f} s needed to cut a pause after a "
                    f"{klass} ({base_gap:g} s x {mult:g}); kept as breathing room",
                )
            )

    total_blocks = len(splits) + 1
    starts = [0, *splits]
    ends = [*(i - 1 for i in splits), len(words) - 1]
    for n, (si, ei) in enumerate(zip(starts, ends, strict=True), start=1):
        start_s = float(words[si]["start_time"])
        end_s = float(words[ei]["end_time"])
        if n > 1:
            d = decisions[si]
            start_s -= min(handle, MAX_HANDLE_SHARE_OF_GAP * d["gap"])
        if n < total_blocks:
            d = decisions[ei + 1]
            end_s += min(handle, MAX_HANDLE_SHARE_OF_GAP * d["gap"])
        reason = (
            f"take {item_index}: '{source_name}' block {n}/{total_blocks}"
            if total_blocks > 1
            else f"take {item_index}: '{source_name}'"
        )
        result.segments.append(CutSegment(start_s=start_s, end_s=end_s, reason=reason))

    for i in splits:
        d = decisions[i]
        prev, nxt = words[i - 1], words[i]
        h = min(handle, MAX_HANDLE_SHARE_OF_GAP * d["gap"])
        removed_start = float(prev["end_time"]) + h
        removed_end = float(nxt["start_time"]) - h
        if unpunct and (settings.sentence_multiplier != 1.0 or settings.clause_multiplier != 1.0):
            confidence = "low"
        elif d["gap"] >= 2 * d["threshold"]:
            confidence = "high"
        else:
            confidence = "medium"
        reasons = [f"{d['gap']:.2f} s gap is over the {d['threshold']:.2f} s threshold"]
        if d["class"] != "none" and not unpunct:
            reasons.append(f"after a {d['class']} (threshold x{d['mult']:g})")
        if h:
            reasons.append(f"{h:.2f} s kept on each side")
        result.cut_records.append(
            cut_record(
                "pause",
                removed_start,
                removed_end,
                action="remove",
                confidence=confidence,
                rationale=f"{d['gap']:.2f} s pause after '{prev.get('word', '')}' removed",
                evidence={
                    "gap_s": round(d["gap"], 3),
                    "threshold_s": round(d["threshold"], 3),
                    "multiplier": d["mult"],
                    "pause_class": "unknown" if unpunct else d["class"],
                    "handle_s": round(h, 3),
                    "prev_word": prev.get("word", ""),
                    "next_word": nxt.get("word", ""),
                    "item_index": item_index,
                    "reasons": reasons,
                },
            )
        )


def build_tightener_segments(
    takes: list[dict],
    gap_threshold_s: float = DEFAULT_BLOCK_GAP_S,
) -> list[CutSegment]:
    """Produce Tightener CutSegments for a list of takes.

    ``takes`` follows the same shape as
    :func:`assembled.build_take_entries` returns. Empty takes (no kept
    words) are skipped — they contribute nothing to the cut. Take order
    is preserved; cross-take reordering is out of scope for Tightener.
    """
    return plan_tighten(takes, tightness="tight", gap_threshold_s=gap_threshold_s).segments


def tightener_stats(
    original_transcript: list[dict],
    takes: list[dict],
    segments: list[CutSegment],
) -> dict:
    """Compute summary stats for the Review screen.

    Returns a dict with:
      - ``kept_words``: words surviving the scrubber (sum across takes)
      - ``original_words``: length of the raw transcript
      - ``percent_tighter``: 1 - (segment_total_duration / take_total_duration)
        — i.e. how much time was trimmed. Clamped to [0, 1]; 0 if there
        are no takes / segments.
    """
    kept_words = sum(len(t.get("transcript") or []) for t in takes)
    original_words = len(original_transcript)

    take_total = sum(float(t.get("end_s", 0.0)) - float(t.get("start_s", 0.0)) for t in takes)
    segment_total = sum(s.end_s - s.start_s for s in segments)

    if take_total <= 0:
        percent_tighter = 0.0
    else:
        percent_tighter = max(0.0, min(1.0, 1.0 - (segment_total / take_total)))

    return {
        "kept_words": kept_words,
        "original_words": original_words,
        "percent_tighter": percent_tighter,
        "take_total_s": take_total,
        "segment_total_s": segment_total,
    }
