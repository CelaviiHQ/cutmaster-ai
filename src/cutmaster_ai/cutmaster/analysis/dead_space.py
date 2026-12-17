"""Dead-space marker planner (L8-E-011). Pure: writes nothing, touches no Resolve.

The review gate: the same calibrated detection as ``audio_cues`` (L8-E-010), emitted as
marker specs so an editor sees dead space before anything is cut. Red when the gate is
confident, Yellow when the room-tone/speech separation only just cleared its floor. What
could not be analysed is returned under ``skipped`` ("not marked clean"), never silently
dropped.

The tool that writes the markers is L3's; the panel can render the same payload. Each marker
is ``{at_s, duration_frames, color, name, note}``, the shape of ``MarkerSuggestion``
(``analysis/marker_agent.py``), so ``execute_plan`` and the marker validator take it as is.
"""

from __future__ import annotations

from ..data.tightness import tightness_settings
from ..media.silence_gate import GateResult
from ._records import cut_record, skipped

RED = "Red"
YELLOW = "Yellow"
#: Words and spans closer than this are the same edge (STT times are rounded).
_EPS = 1e-3


def plan_dead_space_markers(
    words: list[dict],
    silences: list[tuple[float, float]],
    gate: GateResult | None,
    tightness: str | None = "balanced",
    *,
    fps: float = 24.0,
    source_name: str = "timeline audio",
    silence_method: str | None = None,
) -> dict:
    """Marker specs for strippable silences.

    ``silences`` are the spans under the calibrated gate (``AudioCueResult.silences``).
    The marker covers the part of a span no word covers, minus the guard bands
    (``guard_post_frames`` after the word before it, ``guard_pre_frames`` before the word
    after it); it is dead space when at least the tightness row's ``min_strip_s`` is left.
    A span most of which STT puts a word over is skipped (the transcript and the audio
    disagree: Deepgram word ends often include the pause that follows, so this is common).
    Returns ``{"markers": [...], "skipped": [...], "cut_records": [...]}``; the records are
    ``kind="silence"``, ``action="flag"`` (nothing is cut), with ``evidence["marginal"]``
    set when the gate is marginal.

    ``silence_method="vad"`` (``AudioCueResult.method``) says the spans are the stretches the
    voice-activity model called not-speech: the RMS gate's usability and separation no longer
    matter, so an unusable or marginal ``gate`` does not stop or downgrade the markers; only its
    guard bands are read, and the tightness row's when ``gate`` is ``None``.
    """
    out: dict = {"markers": [], "skipped": [], "cut_records": []}
    if silence_method == "vad":
        t0 = tightness_settings(tightness)
        gate = GateResult(
            None,
            None,
            None,
            True,
            "",
            False,
            gate.guard_pre_frames if gate is not None else t0.guard_pre_frames,
            gate.guard_post_frames if gate is not None else t0.guard_post_frames,
        )
    if gate is None or not gate.usable:
        why = gate.reason if gate is not None else "no silence gate was calibrated"
        out["skipped"].append(skipped(source_name, f"not marked clean: {why}"))
        return out

    t = tightness_settings(tightness)
    pre_s = gate.guard_pre_frames / fps
    post_s = gate.guard_post_frames / fps
    color = YELLOW if gate.marginal else RED
    spoken = sorted(
        (float(w["start_time"]), float(w["end_time"]), str(w.get("word", ""))) for w in words
    )

    for s_start, s_end in sorted(silences):
        inside = [w for w in spoken if w[0] < s_end - _EPS and w[1] > s_start + _EPS]
        covered = sum(min(w[1], s_end) - max(w[0], s_start) for w in inside)
        if covered > 0.5 * (s_end - s_start):
            out["skipped"].append(
                skipped(
                    f"silence {s_start:.2f}-{s_end:.2f} s",
                    f"STT places '{inside[0][2]}' over most of it; the transcript and the "
                    "audio disagree, not marked as dead space",
                )
            )
            continue
        # The strippable parts are the stretches of the span that no word covers.
        free: list[tuple[float, float]] = []
        cursor = s_start
        for w in inside:
            if w[0] > cursor + _EPS:
                free.append((cursor, w[0]))
            cursor = max(cursor, w[1])
        if s_end > cursor + _EPS:
            free.append((cursor, s_end))
        for f_start, f_end in free:
            prev = next((w for w in reversed(spoken) if w[1] <= f_start + _EPS), None)
            nxt = next((w for w in spoken if w[0] >= f_end - _EPS), None)
            start = f_start + (post_s if prev is not None else 0.0)
            end = f_end - (pre_s if nxt is not None else 0.0)
            if end - start < t.min_strip_s:
                continue
            _emit(out, gate, fps, color, prev, nxt, s_start, s_end, start, end)
    return out


def _emit(out, gate, fps, color, prev, nxt, s_start, s_end, start, end) -> None:
    """Append one marker and its flag record for the strippable part ``start``-``end``."""
    frames = max(1, round((end - start) * fps))
    where = (
        "head of the audio"
        if prev is None
        else "tail of the audio"
        if nxt is None
        else f"between '{prev[2]}' and '{nxt[2]}'"
    )
    reasons = [
        f"{s_end - s_start:.2f} s under the {gate.gate_db:g} dB gate"
        if gate.gate_db is not None
        else f"{s_end - s_start:.2f} s with no speech (voice-activity model)",
        f"{end - start:.2f} s left after the {gate.guard_post_frames}/"
        f"{gate.guard_pre_frames}-frame guards",
    ]
    if gate.marginal:
        reasons.append("gate separation is marginal: confirm by ear")
    out["markers"].append(
        {
            "at_s": round(start, 3),
            "duration_frames": frames,
            "color": color,
            "name": f"Dead space {end - start:.1f}s",
            "note": f"{where}; " + "; ".join(reasons),
        }
    )
    out["cut_records"].append(
        cut_record(
            "silence",
            start,
            end,
            action="flag",
            confidence="low" if gate.marginal else "high",
            rationale=f"dead space {where}",
            evidence={
                "gate_db": gate.gate_db,
                "trough_db": gate.trough_db,
                "peak_db": gate.peak_db,
                "marginal": gate.marginal,
                "silence_s": [round(s_start, 3), round(s_end, 3)],
                "reasons": reasons,
            },
        )
    )
