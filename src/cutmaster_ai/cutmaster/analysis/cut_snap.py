"""Deterministic cut-point scorer (L8-E-012): "aim, never decide".

``boundary_validator`` pays a vision call per boundary and retries on "jarring". This module
scores every frame in the gap next to an intended joint on a small cut grammar and returns the
best one with its reasons, from data the pipeline already has (word gaps, the calibrated
silence spans, the RMS envelope; breath and voicing from ``prosody`` when numpy is present).

Grammar (score per candidate frame)::

    inside a word                    -3      (never offered: candidates stay in the gap)
    between words                    +1
    inside a silence span            +2      (or a word gap of >= 250 ms when no audio data)
    RMS trough                     0..+1     (quietest point of the candidates, scaled)
    inside a breath                 -1.5     (prosody tier only)
    inside voiced speech             -2      (prosody tier only)

Constraints, in order of importance:

1. The Director's ``start_s`` / ``end_s`` are verbatim word edges (``validate_plan`` checks
   them: "verbatim timestamps are sacred"), so the snap is not applied to the plan. It is
   returned as a frame offset for ``resolve_segments`` to apply at placement time, and it never
   leaves the gap between the two words the boundary sits between.
2. The guard bands of the tightness axis hold: a cut stays ``guard_pre_frames`` (>= 2) before
   the head that follows it and ``guard_post_frames`` (>= 4) after the tail that precedes it,
   because a gate crossing is not a word boundary and a cut on it clips the release or eats
   the onset.
3. Word lists passed in should be the raw transcript, fillers included: the neighbours of a
   boundary are the words actually spoken, so a snap cannot run into a filler the scrubber took
   out of the cut.

Offsets are in frames at ``fps`` relative to ``round(verbatim_s * fps)``: negative moves a
start earlier (more lead-in), positive moves an end later (more release).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from typing import Any

from ..data.tightness import tightness_settings
from ._records import cut_record, unverified

WINDOW_S = 0.35
SCORE_BETWEEN_WORDS = 1.0
SCORE_IN_PAUSE = 2.0
SCORE_IN_WORD = -3.0
SCORE_BREATH = -1.5
SCORE_VOICED = -2.0
TROUGH_MAX_BONUS = 1.0
#: With no silence spans, a word gap this long counts as a pause.
PAUSE_GAP_S = 0.25
#: A level spread under this across the candidates is noise, not a trough.
MIN_TROUGH_SPREAD_DB = 3.0
_EPS = 1e-6


@dataclass
class SnapResult:
    side: str  # "start" or "end"
    verbatim_s: float
    new_s: float
    offset_frames: int
    snapped: bool
    score: float
    confidence: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["verbatim_s"] = round(d["verbatim_s"], 4)
        d["new_s"] = round(d["new_s"], 4)
        d["score"] = round(d["score"], 2)
        return d


class _Envelope:
    """Level lookup over ``[(t_window_start, db), ...]`` (100 ms windows)."""

    def __init__(self, envelope: list[tuple[float, float]] | None):
        self.times = [t for t, _ in (envelope or [])]
        self.db = [d for _, d in (envelope or [])]

    def __bool__(self) -> bool:
        return bool(self.times)

    def at(self, t: float) -> float | None:
        if not self.times:
            return None
        i = bisect_right(self.times, t) - 1
        return self.db[max(0, i)]


def _in_spans(t: float, spans: list[tuple[float, float]]) -> bool:
    return any(a - _EPS <= t <= b + _EPS for a, b in spans)


def _inside_word(t: float, words: list[dict]) -> bool:
    return any(float(w["start_time"]) + _EPS < t < float(w["end_time"]) - _EPS for w in words)


def score_cut_point(
    t_s: float,
    words: list[dict],
    *,
    silences: list[tuple[float, float]] | None = None,
    envelope: list[tuple[float, float]] | None = None,
    prosody: Any = None,
) -> tuple[float, list[str]]:
    """Score one candidate cut time on the grammar; returns ``(score, reasons)``.

    The trough bonus needs the other candidates to compare against, so it is not part of this
    single-point score (see :func:`snap_boundary`).
    """
    if _inside_word(t_s, words):
        return SCORE_IN_WORD, ["inside a word"]
    score, reasons = SCORE_BETWEEN_WORDS, ["between words"]
    if silences is not None and _in_spans(t_s, silences):
        score += SCORE_IN_PAUSE
        reasons.append("inside a silence")
    if prosody is not None:
        if prosody.breath_at(t_s):
            score += SCORE_BREATH
            reasons.append("inside a breath")
        if prosody.voiced_at(t_s):
            score += SCORE_VOICED
            reasons.append("inside voiced speech")
    return score, reasons


def snap_boundary(
    t_s: float,
    side: str,
    words: list[dict],
    *,
    fps: float,
    silences: list[tuple[float, float]] | None = None,
    envelope: list[tuple[float, float]] | None = None,
    tightness: str | None = "tight",
    window_s: float = WINDOW_S,
    prosody: Any = None,
    guard_pre_frames: int | None = None,
    guard_post_frames: int | None = None,
) -> SnapResult:
    """Best frame inside the gap next to the word edge at ``t_s``.

    ``side="start"`` is a segment's first word's head (the cut moves earlier into the gap
    before it); ``side="end"`` a segment's last word's tail (the cut moves later). When ``t_s``
    is not a word edge, or the gap cannot hold both guard bands, nothing moves and the reasons
    say why.
    """
    if side not in ("start", "end"):
        raise ValueError("side must be 'start' or 'end'")
    t = tightness_settings(tightness)
    pre_f = guard_pre_frames if guard_pre_frames is not None else t.guard_pre_frames
    post_f = guard_post_frames if guard_post_frames is not None else t.guard_post_frames
    pre_s, post_s = pre_f / fps, post_f / fps
    ordered = sorted(words, key=lambda w: (float(w["start_time"]), float(w["end_time"])))
    f0 = round(t_s * fps)

    def no_snap(why: str, confidence: str = "low") -> SnapResult:
        return SnapResult(side, t_s, t_s, 0, False, 0.0, confidence, [why])

    if side == "start":
        edge = next((w for w in ordered if abs(float(w["start_time"]) - t_s) < 0.02), None)
        if edge is None:
            return no_snap("not on a word head; left where it is")
        before = [w for w in ordered if float(w["end_time"]) <= float(edge["start_time"]) + _EPS]
        neighbour_end = max((float(w["end_time"]) for w in before), default=None)
        lo = (neighbour_end + post_s) if neighbour_end is not None else t_s - window_s
        hi = t_s - pre_s
        lo = max(lo, t_s - window_s)
        gap_s = (t_s - neighbour_end) if neighbour_end is not None else None
    else:
        edge = next((w for w in ordered if abs(float(w["end_time"]) - t_s) < 0.02), None)
        if edge is None:
            return no_snap("not on a word tail; left where it is")
        after = [w for w in ordered if float(w["start_time"]) >= float(edge["end_time"]) - _EPS]
        neighbour_start = min((float(w["start_time"]) for w in after), default=None)
        lo = t_s + post_s
        hi = (neighbour_start - pre_s) if neighbour_start is not None else t_s + window_s
        hi = min(hi, t_s + window_s)
        gap_s = (neighbour_start - t_s) if neighbour_start is not None else None

    first = int(-(-lo * fps // 1))  # ceil
    last = int(hi * fps // 1)  # floor
    frames = [f for f in range(first, last + 1) if not _inside_word(f / fps, ordered)]
    if not frames:
        gap_txt = f"{gap_s * 1000:.0f} ms" if gap_s is not None else "no"
        return no_snap(
            f"the {gap_txt} gap cannot hold the {post_f}+{pre_f}-frame guard bands; verbatim edge kept"
        )

    env = _Envelope(envelope)
    levels = {f: env.at(f / fps) for f in frames} if env else {}
    spread_ok = False
    if levels:
        vals = [v for v in levels.values() if v is not None]
        if vals and max(vals) - min(vals) >= MIN_TROUGH_SPREAD_DB:
            spread_ok = True
            lo_db, hi_db = min(vals), max(vals)

    spans = silences
    best: tuple[float, float, int, list[str]] | None = None  # (score, -|offset|, frame, reasons)
    for f in frames:
        ts = f / fps
        score, reasons = score_cut_point(ts, ordered, silences=spans, prosody=prosody)
        if spans is None and gap_s is not None and gap_s >= PAUSE_GAP_S:
            score += SCORE_IN_PAUSE
            reasons.append(f"inside a {gap_s * 1000:.0f} ms word gap")
        if spread_ok and levels.get(f) is not None:
            bonus = TROUGH_MAX_BONUS * (hi_db - levels[f]) / (hi_db - lo_db)
            score += bonus
            if bonus >= 0.75:
                reasons.append(f"quiet point ({levels[f]:.0f} dB)")
        key = (score, -abs(f - f0))
        if best is None or key > (best[0], best[1]):
            best = (score, -abs(f - f0), f, reasons)
    assert best is not None
    score, _, frame, reasons = best
    new_s = frame / fps
    confidence = (
        "high"
        if "inside a silence" in reasons and any(r.startswith("quiet point") for r in reasons)
        else "medium"
        if "inside a silence" in reasons or any("word gap" in r for r in reasons)
        else "low"
    )
    reasons = [*reasons, f"{pre_f}/{post_f}-frame guards before the head / after the tail"]
    return SnapResult(side, t_s, new_s, frame - f0, frame != f0, score, confidence, reasons)


def _seg(seg: Any, name: str) -> float:
    return float(seg[name] if isinstance(seg, dict) else getattr(seg, name))


def snap_plan_boundaries(
    segments: list[Any],
    words: list[dict],
    *,
    fps: float,
    silences: list[tuple[float, float]] | None = None,
    envelope: list[tuple[float, float]] | None = None,
    gate: Any = None,
    tightness: str | None = "tight",
    prosody: Any = None,
    silence_method: str | None = None,
) -> dict:
    """Snap every boundary of a plan. Returns ``{"offsets", "cut_records", "unverified"}``.

    ``offsets[i]`` is ``{"index": i, "start": SnapResult-dict, "end": SnapResult-dict}`` for
    ``segments[i]`` (``CutSegment`` objects or dicts with ``start_s`` / ``end_s``). Apply
    ``start.offset_frames`` / ``end.offset_frames`` to the placed source range at
    ``resolve_segments`` time. A boundary that moved gets a ``kind="director"``,
    ``action="trim"`` record carrying the reasons. With no usable gate or no envelope, the
    result says so under ``unverified`` and boundaries are scored on word gaps alone.
    ``silence_method="vad"`` says ``silences`` came from the voice-activity model, which needs no
    usable RMS gate: the spans are used whatever the gate says (none found means the model heard
    no pause, which is not a missing gate); ``gate`` then only supplies the guard bands.
    """
    out: dict = {"offsets": [], "cut_records": [], "unverified": []}
    by_model = silence_method == "vad"
    if not by_model and (gate is None or not getattr(gate, "usable", False) or not envelope):
        why = getattr(gate, "reason", "") or "no audio envelope"
        out["unverified"].append(
            unverified(
                "cut_snap",
                f"no usable silence gate ({why}); cut points were scored on word gaps only",
            )
        )
    guard = {}
    if gate is not None:
        guard = {
            "guard_pre_frames": getattr(gate, "guard_pre_frames", None),
            "guard_post_frames": getattr(gate, "guard_post_frames", None),
        }
    spans = (
        silences if (by_model or (gate is not None and getattr(gate, "usable", False))) else None
    )
    for i, seg in enumerate(segments):
        row: dict = {"index": i}
        for side, key in (("start", "start_s"), ("end", "end_s")):
            r = snap_boundary(
                _seg(seg, key),
                side,
                words,
                fps=fps,
                silences=spans,
                envelope=envelope if spans is not None else None,
                tightness=tightness,
                prosody=prosody,
                **guard,
            )
            row[side] = r.to_dict()
            if r.snapped:
                a, b = sorted((r.verbatim_s, r.new_s))
                out["cut_records"].append(
                    cut_record(
                        "director",
                        a,
                        b,
                        action="trim",
                        confidence=r.confidence,
                        rationale=(
                            f"{side} of segment {i} moved {r.offset_frames:+d} frame(s) "
                            f"into the gap: {', '.join(r.reasons[:-1])}"
                        ),
                        evidence={
                            "boundary": side,
                            "segment_index": i,
                            "verbatim_s": round(r.verbatim_s, 4),
                            "new_s": round(r.new_s, 4),
                            "offset_frames": r.offset_frames,
                            "score": round(r.score, 2),
                            "marginal": bool(getattr(gate, "marginal", False)) and not by_model,
                            "reasons": r.reasons,
                        },
                    )
                )
        out["offsets"].append(row)
    return out
