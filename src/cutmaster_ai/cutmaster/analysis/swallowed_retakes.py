"""Swallowed-retake check (L8-E-013). Pure; a flag, never a cut point.

Upstream flags any word longer than 1.2 s because Whisper can absorb a pause and an immediate
re-read into one word (issue #125). Measured here on Deepgram Nova-3 and Gemini
3.1 flash-lite (24 provider trials of real speech spliced into a sentence, a pause and the
sentence again, ``api_verification.md`` L8-E-013): no word over 1.2 s in either provider, so that
flag is not implemented.

What the trials did show: Gemini returned the sentence once for six of nine full repeats,
leaving the second reading out of the transcript entirely; Deepgram kept all nine. A retake
missing from the transcript is invisible to every detector that reads words. It is visible to
the audio: a stretch above the calibrated silence gate that no word covers.
:func:`find_unexplained_speech` returns those stretches (6 of 6 dropped repeats flagged, none
of the 18 other provider-trials) as ``unverified`` items with ``confidence="low"``: the audio
may equally be music, laughter or room noise, so nothing is cut because of one.
"""

from __future__ import annotations

from ..media.silence_gate import GateResult
from ._records import cut_record, unverified

#: Shortest uncovered stretch worth reporting.
MIN_UNEXPLAINED_S = 1.0
#: Words are padded by this much before a window counts as covered (STT edges are loose).
WORD_PAD_S = 0.15


def find_unexplained_speech(
    words: list[dict],
    envelope: list[tuple[float, float]],
    gate: GateResult | None,
    *,
    min_s: float = MIN_UNEXPLAINED_S,
    window_s: float = 0.1,
    source_name: str = "timeline audio",
) -> dict:
    """Stretches of audio above the gate that no transcribed word covers.

    Returns ``{"spans": [(start_s, end_s)], "unverified": [...], "cut_records": [...]}``.
    With no usable gate nothing can be said and the result lists one ``unverified`` item
    saying the check did not run (not "clean"). The records are ``kind="restart"``,
    ``action="flag"``, ``confidence="low"``.
    """
    if gate is None or not gate.usable or not envelope:
        why = "no usable silence gate" if gate is None or not gate.usable else "no envelope"
        return {
            "spans": [],
            "unverified": [
                unverified(
                    "swallowed_retake_check",
                    f"not run on {source_name}: {why}; a retake the transcript left out "
                    "would not be found",
                )
            ],
            "cut_records": [],
        }
    covered = sorted(
        (float(w["start_time"]) - WORD_PAD_S, float(w["end_time"]) + WORD_PAD_S) for w in words
    )

    def is_covered(t: float) -> bool:
        mid = t + window_s / 2
        return any(a <= mid <= b for a, b in covered)

    spans: list[tuple[float, float]] = []
    run: list[float] | None = None
    for t, db in envelope:
        if db >= gate.gate_db and not is_covered(t):
            run = [t, t + window_s] if run is None else [run[0], t + window_s]
        elif run is not None:
            spans.append((run[0], run[1]))
            run = None
    if run is not None:
        spans.append((run[0], run[1]))
    spans = [(a, b) for a, b in spans if b - a >= min_s]

    out_unverified = []
    records = []
    for a, b in spans:
        out_unverified.append(
            unverified(
                f"audio {a:.1f}-{b:.1f} s of {source_name}",
                f"{b - a:.1f} s above the {gate.gate_db:g} dB gate with no transcribed word: "
                "the transcript may have left out speech (a swallowed retake) or this is "
                "music or noise; check by ear before cutting around it",
            )
        )
        records.append(
            cut_record(
                "restart",
                a,
                b,
                action="flag",
                confidence="low",
                rationale="loud audio the transcript does not account for",
                evidence={
                    "gate_db": gate.gate_db,
                    "duration_s": round(b - a, 2),
                    "marginal": gate.marginal,
                    "reasons": ["above the silence gate", "no word covers it"],
                },
            )
        )
    return {"spans": spans, "unverified": out_unverified, "cut_records": records}
