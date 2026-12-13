"""Deterministic transcript scrubber — filler removal, dead air, restart collapse.

Runs before the Director LLM so the agent sees a clean transcript. Every
dropped word is logged with a reason so the UI can surface diffs.

No LLM in this module — all rule-based. Preset parameters (spec §3.1) get
threaded in via ``ScrubParams``.

What each rule removes:

- **filler**: words in the filler vocabulary (and bare punctuation tokens).
- **restart**: an earlier occurrence of a phrase the speaker then says again. Runs of
  ``restart_min_run`` words or more repeating within ``restart_window_s`` (the original
  detector), and false starts: an immediate repeat of 4, 3 or 2 words with a gap under
  ``false_start_max_gap_s``, longest first (L8-E-008). A repeated single word ("very very")
  can be emphasis, so it is flagged (``ScrubResult.flagged``) and only removed when
  ``remove_single_word_repeats`` is on.
- **dead_air**: this scrubber never removes a word for being near a pause (a gap is not a
  word), so its count stays 0. ``remove_dead_air`` / ``dead_air_threshold_s`` act in the
  tightener, which splits blocks on gaps (L8-E-009).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ._records import cut_record

# Sensible defaults — vlog-style.
DEFAULT_FILLERS = frozenset(
    {
        "um",
        "uh",
        "ah",
        "er",
        "erm",
        "uhh",
        "umm",
        "uhm",
        "hmm",
        "mhm",
        "mmm",
    }
)

DEFAULT_DEAD_AIR_S = 0.7


RemovalReason = Literal["filler", "dead_air", "restart"]


class ScrubParams(BaseModel):
    remove_fillers: bool = True
    filler_vocabulary: list[str] = Field(default_factory=lambda: sorted(DEFAULT_FILLERS))
    remove_dead_air: bool = True
    dead_air_threshold_s: float = DEFAULT_DEAD_AIR_S
    collapse_restarts: bool = True
    restart_min_run: int = 3  # min consecutive tokens to treat as a restart prefix
    restart_window_s: float = 3.0  # repeat must start within this much of the discarded end
    false_start_max_gap_s: float = 0.6  # immediate-repeat gap limit (n-gram false starts)
    remove_single_word_repeats: bool = False  # "very very": flagged by default, not removed
    #: How hard the tightener cuts pauses (generous / balanced / tight); ``tight`` is the
    #: numbers it always used. Read by ``analysis/tightener.py`` and the silence gate.
    tightness: Literal["generous", "balanced", "tight"] = "tight"


class ScrubResult(BaseModel):
    kept: list[dict]
    removed: list[dict]  # each removed word has _reason
    counts: dict[str, int]  # {"filler": n, "dead_air": n, "restart": n}
    original_count: int
    kept_count: int
    #: Single-word repeats noticed and not removed (each word carries ``_reason="repeat"``).
    flagged: list[dict] = Field(default_factory=list)
    #: L8-E-006 cut-record dicts for what ``removed`` cannot express (the flags above, or the
    #: removal when ``remove_single_word_repeats`` is on). Removals of fillers and restarts
    #: are records of ``core/cuts.records_from_scrub``; they are not repeated here.
    records: list[dict] = Field(default_factory=list)


def _normalize(tok: str) -> str:
    return tok.strip().strip(".,!?;:…—-\"'`").lower()


def _is_filler(word: dict, vocab: frozenset[str]) -> bool:
    return _normalize(word["word"]) in vocab


def _mark_dead_air(words: list[dict], threshold_s: float) -> set[int]:
    """Return indices of words preceded by a gap > threshold.

    The gap itself isn't a word — we don't remove anything here, we just
    track which words follow a long silence. The result is filler-only in
    effect (the filler branch in :func:`scrub` runs first), so the scrubber's
    ``dead_air`` count stays 0; the threshold is applied by the tightener
    (L8-E-009). Content words are never removed for following a gap.
    """
    flagged: set[int] = set()
    for i in range(1, len(words)):
        gap = words[i].get("start_time", 0.0) - words[i - 1].get("end_time", 0.0)
        if gap > threshold_s:
            flagged.add(i)
    return flagged


def _find_restart_runs(
    words: list[dict],
    min_run: int,
    window_s: float,
) -> set[int]:
    """Detect 'I was going, I was going to say...' style restarts.

    Scans for a run of ``min_run`` consecutive tokens that repeats verbatim
    within ``window_s`` after the run ends. Marks the FIRST occurrence for
    removal (keep the completed thought).

    Returns a set of indices to drop.
    """
    drop: set[int] = set()
    n = len(words)
    norm = [_normalize(w["word"]) for w in words]

    i = 0
    while i < n - min_run * 2 + 1:
        run_end = i + min_run
        run_tokens = norm[i:run_end]
        # Look for the next occurrence of this exact run
        # within the time window, after the run.
        run_end_time = words[run_end - 1].get("end_time", 0.0)
        for j in range(run_end, n - min_run + 1):
            if words[j].get("start_time", 0.0) - run_end_time > window_s:
                break
            if norm[j : j + min_run] == run_tokens:
                # Mark the early occurrence [i, run_end) for removal.
                # Extend through any further matched prefix between i..j.
                for k in range(i, j):
                    drop.add(k)
                i = j
                break
        i += 1
    return drop


@dataclass(frozen=True)
class FalseStart:
    """An immediate repeat: ``words[drop]`` is said again right after, as ``words[kept]``."""

    drop: tuple[int, ...]  # indices into the word list given to find_false_starts
    kept: tuple[int, ...]  # the repeat that stays
    n: int  # words in the repeated run
    gap_s: float  # silence between the first run's end and the repeat's start

    @property
    def confidence(self) -> str:
        return "low" if self.n == 1 else "medium"


FALSE_START_MAX_N = 4


def find_false_starts(
    words: list[dict],
    *,
    max_gap_s: float = 0.6,
    max_n: int = FALSE_START_MAX_N,
    skip: set[int] | None = None,
) -> list[FalseStart]:
    """Immediate repeats of ``max_n``..1 words with a gap under ``max_gap_s``, longest first.

    The first occurrence is the false start; the repeat is the take that stays. Pure; the
    same detector scores take fluency (``take_ranking``). ``skip`` holds indices the caller
    already removes (for example fillers); they are looked through, so "I was um I was" is
    one two-word repeat. Bare-punctuation tokens never match.
    """
    skip = skip or set()
    idx = [i for i in range(len(words)) if i not in skip]
    norm = [_normalize(words[i]["word"]) for i in idx]
    found: list[FalseStart] = []
    p = 0
    while p < len(idx):
        hit: FalseStart | None = None
        for n in range(max_n, 0, -1):
            if p + 2 * n > len(idx):
                continue
            run, again = norm[p : p + n], norm[p + n : p + 2 * n]
            if run != again or not all(run):
                continue
            end_first = float(words[idx[p + n - 1]].get("end_time", 0.0))
            start_again = float(words[idx[p + n]].get("start_time", 0.0))
            gap = start_again - end_first
            if gap >= max_gap_s:
                continue
            hit = FalseStart(
                drop=tuple(idx[p : p + n]),
                kept=tuple(idx[p + n : p + 2 * n]),
                n=n,
                gap_s=round(max(gap, 0.0), 3),
            )
            break
        if hit is None:
            p += 1
        else:
            found.append(hit)
            p += hit.n  # the repeat may itself be repeated; it is the next candidate first run
    return found


def scrub(words: list[dict], params: ScrubParams | None = None) -> ScrubResult:
    """Apply deterministic scrubbing rules.

    Input words are dicts with ``word``, ``start_time``, ``end_time``,
    and optionally ``speaker_id``.
    """
    p = params or ScrubParams()
    vocab = frozenset(w.lower() for w in p.filler_vocabulary)
    n0 = len(words)

    counts = {"filler": 0, "dead_air": 0, "restart": 0}

    dead_air_idx = _mark_dead_air(words, p.dead_air_threshold_s) if p.remove_dead_air else set()
    restart_idx = (
        _find_restart_runs(words, p.restart_min_run, p.restart_window_s)
        if p.collapse_restarts
        else set()
    )

    # False starts (L8-E-008): n-gram immediate repeats. Fillers are looked through so a filler
    # between the two runs does not hide the repeat; indices the runs detector took are skipped.
    filler_idx = (
        {i for i, w in enumerate(words) if _normalize(w["word"]) in vocab}
        if p.remove_fillers
        else set()
    )
    restart_meta: dict[int, dict] = {}
    flagged: list[dict] = []
    records: list[dict] = []
    if p.collapse_restarts:
        for fs in find_false_starts(
            words, max_gap_s=p.false_start_max_gap_s, skip=filler_idx | restart_idx
        ):
            text = " ".join(str(words[i]["word"]).strip() for i in fs.drop)
            first, last = words[fs.drop[0]], words[fs.drop[-1]]
            span = (float(first["start_time"]), float(last["end_time"]))
            if fs.n == 1 and not p.remove_single_word_repeats:
                flagged.append({**first, "_reason": "repeat", "_n": 1, "_gap_s": fs.gap_s})
                records.append(
                    cut_record(
                        "false_start",
                        *span,
                        action="flag",
                        confidence="low",
                        rationale=f"'{text}' repeated; may be emphasis, left in",
                        evidence={
                            "n": 1,
                            "gap_s": fs.gap_s,
                            "words": [text],
                            "reasons": ["single repeated word can be emphasis"],
                        },
                    )
                )
                continue
            for i in fs.drop:
                restart_idx.add(i)
                restart_meta[i] = {"_n": fs.n, "_gap_s": fs.gap_s, "_confidence": fs.confidence}
            if fs.n == 1:
                records.append(
                    cut_record(
                        "false_start",
                        *span,
                        action="remove",
                        confidence="low",
                        rationale=f"repeated word '{text}' removed (remove_single_word_repeats)",
                        evidence={"n": 1, "gap_s": fs.gap_s, "words": [text]},
                    )
                )

    kept: list[dict] = []
    removed: list[dict] = []

    for i, w in enumerate(words):
        reason: RemovalReason | None = None
        norm = _normalize(w["word"])

        if not norm:  # bare punctuation or empty
            reason = "filler"
        elif p.remove_fillers and norm in vocab:
            # Upgrade reason when filler happens during dead air — still "filler"
            reason = "filler"
        elif i in restart_idx:
            reason = "restart"
        elif i in dead_air_idx and norm in vocab:
            # redundant with the filler branch, kept for clarity
            reason = "dead_air"

        if reason:
            counts[reason] += 1
            removed.append({**w, "_reason": reason, **restart_meta.get(i, {})})
        else:
            kept.append(w)

    return ScrubResult(
        kept=kept,
        removed=removed,
        counts=counts,
        original_count=n0,
        kept_count=len(kept),
        flagged=flagged,
        records=records,
    )
