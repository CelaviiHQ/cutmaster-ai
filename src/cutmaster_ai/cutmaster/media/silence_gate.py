"""Auto-calibrated silence gate (L8-E-010). Pure: no Resolve, no ffmpeg, no pipeline imports.

A fixed -40 dB gate fits no source: a noisy room never goes below it (nothing is "silent")
and a clean studio track puts room tone under -60 dB. This module measures the material's own
dynamics from the 100 ms RMS envelope and refuses to guess when the separation between room
tone and speech is not credible.

    gate = trough + 0.6 * (peak - trough)        clamped to [-60, -24] dB

``trough`` and ``peak`` are the 3rd and 97th percentile of the window levels rather than the
literal minimum and maximum: one zeroed window or one clipped click must not move the gate.
Padding is left out of both percentiles: runs of digital silence (``<= DIGITAL_SILENCE_DB``) that
touch the start or the end of the envelope, or last ``PAD_RUN_S`` or longer. The panel's
extracted WAV is padded with exact zeros wherever the timeline has a gap, and room tone is never
exactly zero: measured on a real 90 s recording, an 8 s tail pad (9% of the windows) moved the
trough from -82 to -100 dB and the gate from -52.8 to -59.9 dB; with it left out the gate stays
-52.8. Shorter zero runs inside the material stay: a mic hard-gated to exact zeros between
phrases has those zeros as its room tone, and dropping them would raise the gate into quiet
speech (a simulated 30-phrase gated mic went from -50.2 to -26.6 dB and called 47 s of quiet
speech silent). :func:`spans_below_gate` counts the padding as silence either way.

By design, a mic that is hard-gated to exact zeros for a second or more between phrases has those
long runs read as padding, which raises the gate: on the 90 s recording above with its pauses of
1 s or more zeroed, the gate went from -59.9 to -52.3 dB (+7.6 dB) and the share of speech time
called silent from 5.7% to 13.9%. Zero runs under a second keep the gate where it was.
The gate is an RMS level, so spans must be derived from the same RMS envelope
(:func:`spans_below_gate`); ffmpeg's ``silencedetect`` tests instantaneous amplitude, a
different quantity, and measured on real speech it finds one span where the RMS test finds
thirteen (``api_verification.md``, L8-E-031).

Public contract for ``cutmaster_plan_mix`` (L6, handoff H-022):
``calibrate_gate(envelope_db, tightness="balanced") -> GateResult``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from ..data.tightness import tightness_settings

GATE_MIN_DB = -60.0
GATE_MAX_DB = -24.0
GATE_FRACTION = 0.6
#: Separation (peak minus trough) below which the material has no credible silence.
MIN_SEPARATION_DB = 12.0
#: Separation that clears the floor by less than this is "marginal" (a Yellow marker).
MARGINAL_BAND_DB = 6.0
#: Fewer windows than this (1 s at 100 ms) cannot show what room tone is.
MIN_WINDOWS = 10
TROUGH_PERCENTILE = 0.03
PEAK_PERCENTILE = 0.97
#: A level at or below this is digital silence (ffmpeg ``-inf``, mapped to -100 upstream).
DIGITAL_SILENCE_DB = -90.0
#: A run of digital silence this long (or touching either end) is padding, not room tone.
PAD_RUN_S = 1.0
#: Hysteresis: a span ends only when the level rises this far above the gate.
HYSTERESIS_DB = 3.0


@dataclass(frozen=True)
class GateResult:
    gate_db: float | None
    trough_db: float | None
    peak_db: float | None
    usable: bool
    reason: str
    marginal: bool
    guard_pre_frames: int
    guard_post_frames: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GateResult:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _levels(envelope_db: Sequence) -> list[float]:
    """Accept ``[db, ...]`` or ``[(t, db), ...]``; drop NaN."""
    out: list[float] = []
    for e in envelope_db:
        v = e[1] if isinstance(e, tuple | list) else e
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(f):
            continue
        out.append(max(f, -100.0))  # -inf -> -100, as probe_rms_envelope does
    return out


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(q * (len(sorted_vals) - 1) + 0.5)))
    return sorted_vals[idx]


def _without_padding(levels: list[float], window_s: float = 0.1) -> list[float]:
    """``levels`` minus the digital-silence runs that touch either end or last ``PAD_RUN_S``."""
    min_run = max(1, round(PAD_RUN_S / window_s))
    out: list[float] = []
    i, n = 0, len(levels)
    while i < n:
        if levels[i] > DIGITAL_SILENCE_DB:
            out.append(levels[i])
            i += 1
            continue
        j = i
        while j < n and levels[j] <= DIGITAL_SILENCE_DB:
            j += 1
        if not (i == 0 or j == n or j - i >= min_run):
            out.extend(levels[i:j])
        i = j
    return out


def calibrate_gate(envelope_db: Sequence, tightness: str = "balanced") -> GateResult:
    """Calibrate the silence gate from an RMS envelope (dB per 100 ms window)."""
    t = tightness_settings(tightness)
    pre, post = t.guard_pre_frames, t.guard_post_frames

    def unusable(reason: str, trough=None, peak=None) -> GateResult:
        return GateResult(None, trough, peak, False, reason, False, pre, post)

    levels = _levels(envelope_db)
    if not levels:
        return unusable("no audio envelope")
    if all(v <= DIGITAL_SILENCE_DB for v in levels):
        return unusable("the audio is digital silence")
    if len(levels) < MIN_WINDOWS:
        return unusable(f"only {len(levels)} envelope windows; need {MIN_WINDOWS} to calibrate")

    kept = _without_padding(levels)
    s = sorted(kept if len(kept) >= MIN_WINDOWS else levels)
    trough = _percentile(s, TROUGH_PERCENTILE)
    peak = _percentile(s, PEAK_PERCENTILE)
    separation = peak - trough
    if separation < MIN_SEPARATION_DB:
        return unusable(
            f"room tone and speech are only {separation:.1f} dB apart "
            f"(need {MIN_SEPARATION_DB:g} dB); no credible silence level",
            round(trough, 1),
            round(peak, 1),
        )
    gate = min(GATE_MAX_DB, max(GATE_MIN_DB, trough + GATE_FRACTION * separation))
    marginal = separation < MIN_SEPARATION_DB + MARGINAL_BAND_DB
    return GateResult(
        round(gate, 1),
        round(trough, 1),
        round(peak, 1),
        True,
        "marginal separation" if marginal else "",
        marginal,
        pre,
        post,
    )


def spans_below_gate(
    envelope: Sequence[tuple[float, float]],
    gate_db: float,
    *,
    min_duration_s: float = 0.3,
    window_s: float = 0.1,
    hysteresis_db: float = HYSTERESIS_DB,
) -> list[tuple[float, float]]:
    """Silence spans ``[(start_s, end_s), ...]`` from an RMS envelope ``[(t, db), ...]``.

    A span opens at a window below ``gate_db`` and closes at the first window above
    ``gate_db + hysteresis_db``, so a level that hovers on the gate does not shred one pause
    into many. Boundaries are on window edges (``window_s``). Spans shorter than
    ``min_duration_s`` are dropped.
    """
    spans: list[tuple[float, float]] = []
    start: float | None = None
    last_t = 0.0
    for t, db in envelope:
        last_t = t
        if start is None:
            if db < gate_db:
                start = t
        elif db > gate_db + hysteresis_db:
            if t - start >= min_duration_s - 1e-6:
                spans.append((start, t))
            start = None
    if start is not None:
        end = last_t + window_s
        if end - start >= min_duration_s - 1e-6:
            spans.append((start, end))
    return spans
