"""Take fluency evidence (L8-E-014). Pure; never picks a winner.

``take_dedup`` clusters near-duplicate takes and the Director picks one per group with no
evidence about which was cleaner. :func:`score_take` measures how clean the speech of one take
was: filler words per minute, false starts, the longest clean run, and (with a script) how much
of the script it covers. :func:`take_evidence_for_groups` attaches that to each dedup group for
the Director prompt block and for ``run["take_evidence"]`` (the Review screen's "why this take"
line, L9-E-006).

Fluency is not performance. Every result carries :data:`CAVEAT`, a take under
:data:`MIN_TAKE_S` seconds is ranked last (``short=True``, score 0) and never dropped, and
:func:`rank_takes` only orders: choosing stays with the Director and the editor. Words should be
the raw transcript, fillers included; on a scrubbed transcript the fillers are gone and every
take reads clean.
"""

from __future__ import annotations

from difflib import SequenceMatcher

from .scrubber import DEFAULT_FILLERS, _normalize, find_false_starts

CAVEAT = (
    "Fluency is not performance: this counts filler words, false starts and clean runs, "
    "not delivery, energy or which take reads better. Pick for content; use this only to "
    "break a tie."
)
MIN_TAKE_S = 3.0
#: A gap this long between words breaks a "clean run": the speaker stopped.
HESITATION_GAP_S = 0.8
FILLERS_PER_MIN_FLOOR = 20.0  # at or above this the filler term scores 0
RESTARTS_PER_MIN_FLOOR = 6.0


def _tokens(words: list[dict]) -> list[str]:
    return [_normalize(str(w.get("word", ""))) for w in words]


def score_take(
    words: list[dict],
    script: str | None = None,
    *,
    fillers: frozenset[str] | set[str] | None = None,
) -> dict:
    """Fluency evidence for one take.

    Returns ``{score, fillers_per_min, restarts, longest_clean_run_s, coverage, duration_s,
    short, caveat}``. ``score`` is 0-100: with no script, 50% clean-run share (longest clean
    run over duration), 25% filler term, 25% false-start term; with a script, 35 / 20 / 20 and
    25% script coverage. ``coverage`` is the share of the script's words the take says, in
    order (``None`` without a script). A take under 3 s scores 0 with ``short=True``: ranked
    last, not dropped.
    """
    vocab = frozenset(fillers) if fillers is not None else DEFAULT_FILLERS
    words = [w for w in words if str(w.get("word", "")).strip()]
    if not words:
        return _empty(script)
    start = float(words[0]["start_time"])
    end = float(words[-1]["end_time"])
    duration = max(end - start, 0.0)
    minutes = max(duration / 60.0, 1e-6)

    toks = _tokens(words)
    filler_idx = {i for i, t in enumerate(toks) if t in vocab}
    starts = [fs for fs in find_false_starts(words, skip=filler_idx) if fs.n >= 2]
    dropped = {i for fs in starts for i in fs.drop}
    bad = filler_idx | dropped

    longest = 0.0
    run_start: int | None = None
    prev_end = 0.0
    for i, w in enumerate(words):
        ws, we = float(w["start_time"]), float(w["end_time"])
        broken = i in bad or (run_start is not None and ws - prev_end > HESITATION_GAP_S)
        if broken and run_start is not None:
            longest = max(longest, prev_end - float(words[run_start]["start_time"]))
            run_start = None
        if i not in bad and run_start is None:
            run_start = i
        prev_end = we
    if run_start is not None:
        longest = max(longest, prev_end - float(words[run_start]["start_time"]))

    fillers_per_min = len(filler_idx) / minutes
    restarts = len(starts)
    coverage = _coverage(toks, script) if script else None

    short = duration < MIN_TAKE_S
    if short:
        score = 0.0
    else:
        clean = min(1.0, longest / duration) if duration else 0.0
        f_term = 1.0 - min(1.0, fillers_per_min / FILLERS_PER_MIN_FLOOR)
        r_term = 1.0 - min(1.0, (restarts / minutes) / RESTARTS_PER_MIN_FLOOR)
        if coverage is None:
            score = 100.0 * (0.5 * clean + 0.25 * f_term + 0.25 * r_term)
        else:
            score = 100.0 * (0.35 * clean + 0.2 * f_term + 0.2 * r_term + 0.25 * coverage)
    return {
        "score": round(score, 1),
        "fillers_per_min": round(fillers_per_min, 1),
        "restarts": restarts,
        "longest_clean_run_s": round(longest, 2),
        "coverage": None if coverage is None else round(coverage, 3),
        "duration_s": round(duration, 2),
        "short": short,
        "caveat": CAVEAT,
    }


def _empty(script: str | None) -> dict:
    return {
        "score": 0.0,
        "fillers_per_min": 0.0,
        "restarts": 0,
        "longest_clean_run_s": 0.0,
        "coverage": None if not script else 0.0,
        "duration_s": 0.0,
        "short": True,
        "caveat": CAVEAT,
    }


def _coverage(take_tokens: list[str], script: str) -> float:
    target = [_normalize(t) for t in script.split()]
    target = [t for t in target if t]
    if not target:
        return 0.0
    sm = SequenceMatcher(None, target, [t for t in take_tokens if t], autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return matched / len(target)


def rank_takes(evidence: dict[int, dict]) -> list[int]:
    """Clip indexes ordered best fluency first; short takes last. An ordering, not a pick."""
    return sorted(
        evidence,
        key=lambda ci: (evidence[ci]["short"], -evidence[ci]["score"], ci),
    )


def take_evidence_for_groups(
    transcript: list[dict],
    groups: list[list[int]],
    script: str | None = None,
) -> list[dict]:
    """Per dedup group, per take (``clip_index``) fluency evidence.

    ``groups`` is ``take_dedup.detect_take_groups(transcript)``. Returns
    ``[{"group": 1, "clip_indexes": [...], "takes": {"3": {...}}, "ranking": [...],
    "caveat": CAVEAT}]`` (JSON-safe, the shape stored as ``run["take_evidence"]``).
    """
    by_clip: dict[int, list[dict]] = {}
    for w in transcript:
        ci = w.get("clip_index")
        if ci is not None:
            by_clip.setdefault(int(ci), []).append(w)
    out = []
    for gi, group in enumerate(groups, start=1):
        ev = {ci: score_take(by_clip.get(ci, []), script) for ci in group}
        out.append(
            {
                "group": gi,
                "clip_indexes": list(group),
                "takes": {str(ci): ev[ci] for ci in group},
                "ranking": rank_takes(ev),
                "caveat": CAVEAT,
            }
        )
    return out


def render_take_evidence(groups_evidence: list[dict]) -> str:
    """Lines for the Director's TAKE GROUPS block: one per take, then the caveat."""
    lines: list[str] = []
    for g in groups_evidence:
        lines.append(f"  - Group {g['group']} fluency evidence:")
        for ci in g["clip_indexes"]:
            e = g["takes"][str(ci)]
            if e["short"]:
                lines.append(f"      clip_index {ci}: under {MIN_TAKE_S:g} s, ranked last")
                continue
            cov = "" if e["coverage"] is None else f", script coverage {e['coverage'] * 100:.0f}%"
            lines.append(
                f"      clip_index {ci}: fluency {e['score']:.0f}/100 "
                f"({e['fillers_per_min']:.1f} fillers/min, {e['restarts']} false start(s), "
                f"longest clean run {e['longest_clean_run_s']:.1f} s of {e['duration_s']:.1f} s"
                f"{cov})"
            )
    if lines:
        lines.append(f"  {CAVEAT}")
    return "\n".join(lines)
