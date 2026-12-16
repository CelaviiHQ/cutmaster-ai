"""L8-E-010: the auto-calibrated silence gate (pure) and the tightness axis it reads (E-009)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cutmaster_ai.cutmaster.data.tightness import (
    MIN_GUARD_POST_FRAMES,
    MIN_GUARD_PRE_FRAMES,
    TIGHTNESS_TABLE,
    tightness_settings,
)
from cutmaster_ai.cutmaster.media.silence_gate import (
    GATE_MAX_DB,
    GATE_MIN_DB,
    GateResult,
    calibrate_gate,
    spans_below_gate,
)

FIXTURES = Path(__file__).parent / "fixtures" / "speech"


def _speech_envelope(room_db: float, speech_db: float, n=200, pause_every=20, pause_len=5):
    """Alternating loud windows and pauses, with a little ripple so it is not flat."""
    out = []
    for i in range(n):
        in_pause = (i % pause_every) >= (pause_every - pause_len)
        base = room_db if in_pause else speech_db
        out.append(base + (i % 3) * 0.5)
    return out


def test_clean_studio_gate_sits_between_room_tone_and_speech():
    g = calibrate_gate(_speech_envelope(-70.0, -20.0))
    assert g.usable and not g.marginal
    assert -70 < g.gate_db < -20
    # trough + 0.6 * (peak - trough), clamped.
    assert g.gate_db == pytest.approx(
        -70 + 0.6 * (g.peak_db - g.trough_db) + (g.trough_db + 70), abs=1.5
    )
    assert GATE_MIN_DB <= g.gate_db <= GATE_MAX_DB


def test_noisy_room_gets_a_gate_above_minus_forty():
    g = calibrate_gate(_speech_envelope(-38.0, -12.0))
    assert g.usable
    assert g.gate_db > -40.0  # the fixed -40 dB gate would have found no silence here


def test_gate_is_clamped():
    low = calibrate_gate(_speech_envelope(-95.0, -80.0))
    assert low.usable and low.gate_db == GATE_MIN_DB
    high = calibrate_gate(_speech_envelope(-30.0, -3.0))
    assert high.usable and high.gate_db == GATE_MAX_DB


def test_flat_envelope_is_unusable_with_a_reason():
    g = calibrate_gate([-30.0 + (i % 2) * 0.3 for i in range(200)])
    assert not g.usable and g.gate_db is None
    assert "apart" in g.reason
    assert not g.marginal


def test_digital_silence_and_missing_audio_are_unusable():
    assert not calibrate_gate([]).usable
    assert calibrate_gate([]).reason == "no audio envelope"
    for silent in ([-100.0] * 50, [float("-inf")] * 50):
        g = calibrate_gate(silent)
        assert not g.usable and "digital silence" in g.reason


def test_too_few_windows_is_unusable():
    g = calibrate_gate([-60.0, -20.0, -60.0])
    assert not g.usable and "windows" in g.reason


def test_minus_inf_windows_do_not_break_calibration():
    env = _speech_envelope(-50.0, -20.0)
    env[3] = float("-inf")
    env[40] = float("nan")
    g = calibrate_gate(env)
    assert g.usable


def test_accepts_time_value_pairs():
    pairs = [(i * 0.1, v) for i, v in enumerate(_speech_envelope(-60.0, -18.0))]
    assert calibrate_gate(pairs) == calibrate_gate([v for _, v in pairs])


def test_marginal_when_separation_barely_clears_the_floor():
    # 15 dB apart: over the 12 dB floor by 3 dB, which is under the 6 dB marginal band.
    g = calibrate_gate(_speech_envelope(-35.0, -20.0))
    assert g.usable and g.marginal
    assert "marginal" in g.reason


def test_guard_bands_come_from_the_tightness_axis_and_never_below_the_floors():
    for name in TIGHTNESS_TABLE:
        s = tightness_settings(name)
        assert s.guard_pre_frames >= MIN_GUARD_PRE_FRAMES == 2
        assert s.guard_post_frames >= MIN_GUARD_POST_FRAMES == 4
    tight = calibrate_gate(_speech_envelope(-60.0, -20.0), "tight")
    generous = calibrate_gate(_speech_envelope(-60.0, -20.0), "generous")
    assert (tight.guard_pre_frames, tight.guard_post_frames) == (2, 4)
    assert generous.guard_pre_frames > tight.guard_pre_frames
    assert generous.guard_post_frames > tight.guard_post_frames
    # unusable results still carry the bands
    assert calibrate_gate([], "tight").guard_post_frames == 4


def test_unknown_tightness_raises():
    with pytest.raises(ValueError, match="unknown tightness"):
        calibrate_gate([-20.0] * 20, "brisk")


def test_gate_result_round_trips_through_json():
    g = calibrate_gate(_speech_envelope(-60.0, -20.0))
    assert GateResult.from_dict(json.loads(json.dumps(g.to_dict()))) == g


# ---------------------------------------------------------------------------
# spans_below_gate
# ---------------------------------------------------------------------------


def _env(levels):
    return [(round(i * 0.1, 1), v) for i, v in enumerate(levels)]


def test_spans_open_and_close_on_window_edges_and_respect_min_duration():
    env = _env([-20, -20, -60, -60, -60, -60, -20, -20, -60, -20])
    assert spans_below_gate(env, -40.0, min_duration_s=0.3) == [(0.2, 0.6)]
    # the single quiet window at 0.8 is under 0.3 s, dropped
    assert spans_below_gate(env, -40.0, min_duration_s=0.1) == [(0.2, 0.6), (0.8, 0.9)]


def test_hysteresis_keeps_a_level_hovering_on_the_gate_as_one_span():
    # dips just above the gate (-39) but not 3 dB above it: still one span
    env = _env([-20, -60, -60, -39, -60, -60, -39, -60, -60, -20])
    assert spans_below_gate(env, -40.0, min_duration_s=0.3) == [(0.1, 0.9)]


def test_trailing_silence_closes_at_the_last_window():
    env = _env([-20, -20, -60, -60, -60, -60])
    spans = spans_below_gate(env, -40.0, min_duration_s=0.3)
    assert spans == [(0.2, pytest.approx(0.6))]


# ---------------------------------------------------------------------------
# Real speech (recorded Deepgram words + the 100 ms envelope of the audio)
# ---------------------------------------------------------------------------


def test_real_speech_calibrates_and_finds_silence_the_fixed_gate_misses():
    d = json.loads((FIXTURES / "rep_promo_d5.json").read_text())
    env = [tuple(x) for x in d["envelope"]]
    g = calibrate_gate([db for _, db in env], "balanced")
    assert g.usable
    fixed = spans_below_gate(env, -40.0, min_duration_s=0.3)
    calibrated = spans_below_gate(env, g.gate_db, min_duration_s=0.3)
    # Measured on this file: -40 dB finds one span; the calibrated gate finds dozens.
    assert len(fixed) <= 2
    assert len(calibrated) >= 20
    assert all(math.isfinite(b) and b > a for a, b in calibrated)
