"""Take fluency evidence (L8-E-014). Pure; never picks a winner.

``take_dedup`` clusters near-duplicate takes and the Director picks one per group with no
evidence about which was cleaner. :func:`score_take` measures how clean the speech of one take
was: filler words per minute, false starts, the longest clean run, and (with a script) how much
of the script it covers. :func:`take_evidence_for_groups` attaches that to each dedup group for
the Director prompt block and for ``run["take_evidence"]`` (the Review screen's "why this take"
line, L9-E-006).

:func:`delivery_evidence` adds how each take was delivered (pace, Deepgram confidence, level,
clipping, noise floor) and plain-sentence ``flags``; it never changes ``score`` or the ranking.

Fluency is not performance. Every result carries :data:`CAVEAT`, a take under
:data:`MIN_TAKE_S` seconds is ranked last (``short=True``, score 0) and never dropped, and
:func:`rank_takes` only orders: choosing stays with the Director and the editor. Words should be
the raw transcript, fillers included; on a scrubbed transcript the fillers are gone and every
take reads clean.
"""

from __future__ import annotations

import statistics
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

# Delivery evidence (D2). Flags only; none of this enters ``score`` or ``ranking``.
#: A word Deepgram heard with less confidence than this is "low confidence".
LOW_CONFIDENCE = 0.6
#: A pause longer than this is not part of the voiced time that pace is measured over.
PACE_PAUSE_S = 0.5
#: A take whose pace is this far from the group median is flagged.
PACE_OFF = 0.20
#: Speech level over noise floor under this many dB is flagged.
MIN_SNR_DB = 15.0
#: Share of low-confidence words over which a take is flagged.
LOW_CONFIDENCE_SHARE = 0.05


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


def delivery_evidence(words: list[dict], audio_stats: dict | None = None) -> dict:
    """How a take was delivered, as figures (D2). Never a pick.

    From the words: ``wpm`` (words per minute of voiced time, pauses over 0.5 s left out),
    ``mean_confidence`` and ``low_confidence_words`` (Deepgram confidence under 0.6),
    ``mean_speaker_confidence`` (diarizer v2, ``None`` when absent). From ``audio_stats``
    (:mod:`take_audio`, when measured): ``peak_dbfs``, ``clipped_ms`` (approximate),
    ``rms_dbfs``, ``noise_floor_dbfs``, ``snr_db``. Audio keys are absent when it was not measured.
    """
    words = [w for w in words if str(w.get("word", "")).strip()]
    out: dict = {
        "words": len(words),
        "wpm": None,
        "mean_confidence": None,
        "low_confidence_words": 0,
        "mean_speaker_confidence": None,
    }
    if words:
        voiced = 0.0
        prev_end: float | None = None
        for w in words:
            ws, we = float(w["start_time"]), float(w["end_time"])
            if prev_end is not None and ws - prev_end <= PACE_PAUSE_S:
                voiced += ws - prev_end
            voiced += max(we - ws, 0.0)
            prev_end = we
        if voiced > 0:
            out["wpm"] = round(len(words) / (voiced / 60.0), 1)
        conf = [float(w["confidence"]) for w in words if w.get("confidence") is not None]
        if conf:
            out["mean_confidence"] = round(sum(conf) / len(conf), 3)
            out["low_confidence_words"] = sum(1 for c in conf if c < LOW_CONFIDENCE)
        sconf = [
            float(w["speaker_confidence"]) for w in words if w.get("speaker_confidence") is not None
        ]
        if sconf:
            out["mean_speaker_confidence"] = round(sum(sconf) / len(sconf), 3)
    if audio_stats:
        out.update(audio_stats)
    return out


def _delivery_flags(d: dict, pace_ratio: float | None) -> list[str]:
    """Plain sentences for whatever in ``d`` is outside the thresholds."""
    flags: list[str] = []
    if d.get("noise_floor_basis") == "silent":
        flags.append("silent: no signal in the transcription audio")
    if d.get("clipped_ms"):
        # approximate and untimed on purpose: it is read off the merged 16 kHz transcription audio
        flags.append(
            f"may be clipped: about {d['clipped_ms']} ms at the rail in the transcription audio "
            f"(peak {d['peak_dbfs']:.1f} dBFS); listen to confirm"
        )
    if d.get("snr_db") is not None and d["snr_db"] < MIN_SNR_DB:
        flags.append(
            f"noisy: speech only {d['snr_db']:.0f} dB over a {d['noise_floor_dbfs']:.0f} dBFS floor"
        )
    if pace_ratio is not None and abs(pace_ratio - 1.0) > PACE_OFF:
        word = "faster" if pace_ratio > 1 else "slower"
        flags.append(f"{abs(pace_ratio - 1.0) * 100:.0f}% {word} than the other takes")
    n_low = d.get("low_confidence_words", 0)
    if d.get("words") and n_low / d["words"] > LOW_CONFIDENCE_SHARE:
        flags.append(
            f"Deepgram heard {n_low} low-confidence words ({n_low / d['words'] * 100:.0f}%)"
        )
    return flags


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
    audio_stats_by_clip: dict[int, dict] | None = None,
) -> list[dict]:
    """Per dedup group, per take (``clip_index``) fluency and delivery evidence.

    ``groups`` is ``take_dedup.detect_take_groups(transcript)``. Returns
    ``[{"group": 1, "clip_indexes": [...], "takes": {"3": {...}}, "ranking": [...],
    "caveat": CAVEAT}]`` (JSON-safe, the shape stored as ``run["take_evidence"]``).

    Each take also carries ``delivery`` (:func:`delivery_evidence`, with the take's audio
    figures from ``audio_stats_by_clip`` when given), ``pace_vs_group`` (its wpm over the group
    median) and ``flags`` (plain sentences, empty when nothing is outside the thresholds).
    ``score`` and ``ranking`` do not depend on any of these.
    """
    by_clip: dict[int, list[dict]] = {}
    for w in transcript:
        ci = w.get("clip_index")
        if ci is not None:
            by_clip.setdefault(int(ci), []).append(w)
    out = []
    for gi, group in enumerate(groups, start=1):
        ev = {ci: score_take(by_clip.get(ci, []), script) for ci in group}
        _attach_delivery(ev, group, by_clip, audio_stats_by_clip or {})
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


def _attach_delivery(
    ev: dict[int, dict],
    group: list[int],
    by_clip: dict[int, list[dict]],
    audio_stats: dict[int, dict],
) -> None:
    """Add ``delivery``, ``pace_vs_group`` and ``flags`` to every take of one group, in place."""
    delivery = {ci: delivery_evidence(by_clip.get(ci, []), audio_stats.get(ci)) for ci in group}
    paces = [d["wpm"] for ci, d in delivery.items() if d["wpm"] and not ev[ci]["short"]]
    median = statistics.median(paces) if len(paces) >= 2 else None
    for ci in group:
        d = delivery[ci]
        ratio = d["wpm"] / median if median and d["wpm"] and not ev[ci]["short"] else None
        ev[ci]["delivery"] = d
        ev[ci]["pace_vs_group"] = None if ratio is None else round(ratio, 2)
        ev[ci]["flags"] = _delivery_flags(d, ratio)


def render_take_evidence(groups_evidence: list[dict]) -> str:
    """Lines for the Director's TAKE GROUPS block: one per take, then the caveat."""
    lines: list[str] = []
    for g in groups_evidence:
        lines.append(f"  - Group {g['group']} fluency evidence:")
        for ci in g["clip_indexes"]:
            e = g["takes"][str(ci)]
            flags = f"; {'; '.join(e['flags'])}" if e.get("flags") else ""
            if e["short"]:
                lines.append(f"      clip_index {ci}: under {MIN_TAKE_S:g} s, ranked last{flags}")
                continue
            cov = "" if e["coverage"] is None else f", script coverage {e['coverage'] * 100:.0f}%"
            lines.append(
                f"      clip_index {ci}: fluency {e['score']:.0f}/100 "
                f"({e['fillers_per_min']:.1f} fillers/min, {e['restarts']} false start(s), "
                f"longest clean run {e['longest_clean_run_s']:.1f} s of {e['duration_s']:.1f} s"
                f"{cov}){flags}"
            )
    if lines:
        lines.append(f"  {CAVEAT}")
    return "\n".join(lines)
