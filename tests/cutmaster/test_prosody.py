"""L8-E-028: optional numpy prosody tier, on synthetic tones and noise."""

from __future__ import annotations

import wave

import pytest

from cutmaster_ai.cutmaster.analysis import prosody

np = pytest.importorskip("numpy")

RATE = 16000


def _voiced(seconds, f0=200.0, amp=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3))
    return (amp * x / 1.8).astype(np.float32)


def _noise(seconds, amp, seed=0):
    return (np.random.default_rng(seed).uniform(-1, 1, int(seconds * RATE)) * amp).astype(
        np.float32
    )


def _signal():
    # voiced 0-1, room tone 1-2, voiced 2-3, breath-like noise 3-3.4, room tone 3.4-4.4, voiced 4.4-5.4
    return np.concatenate(
        [
            _voiced(1.0),
            _noise(1.0, 0.002, 1),
            _voiced(1.0, 150.0),
            _noise(0.4, 0.03, 2),
            _noise(1.0, 0.002, 3),
            _voiced(1.0),
        ]
    )


def test_pitch_is_tracked_and_unvoiced_stretches_are_not_voiced():
    tr = prosody.compute_prosody(_signal(), RATE)
    p = np.array(tr.pitch_hz)
    assert np.median(p[20:90][p[20:90] > 0]) == pytest.approx(200.0, rel=0.05)
    assert np.median(p[220:290][p[220:290] > 0]) == pytest.approx(150.0, rel=0.05)
    assert tr.voiced_at(0.5) and tr.voiced_at(2.5)
    assert not tr.voiced_at(1.5)  # room tone
    assert not tr.voiced_at(3.2)  # breath-like noise


def test_pauses_and_breaths_are_events():
    tr = prosody.compute_prosody(_signal(), RATE)
    assert tr.gate_db is not None
    assert tr.pause_at(1.5) and tr.pause_at(3.9)
    assert not tr.pause_at(0.5)
    assert tr.breath_at(3.2)
    assert not tr.breath_at(1.5) and not tr.breath_at(0.5)


def test_flat_signal_has_no_events_and_does_not_raise():
    tr = prosody.compute_prosody(_noise(3.0, 0.05), RATE)
    assert tr.pauses == [] and tr.breaths == []


def test_too_short_signal_is_empty():
    assert prosody.compute_prosody(np.zeros(100, dtype=np.float32), RATE).energy_db == []


def test_wav_round_trip(tmp_path):
    sig = _signal()
    path = tmp_path / "p.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((sig * 32767).astype("<i2").tobytes())
    tr = prosody.analyze_prosody(path)
    assert tr is not None and tr.voiced_at(0.5) and tr.pause_at(1.5)
    assert prosody.analyze_prosody(tmp_path / "missing.wav") is None


def test_feeds_the_cut_scorer():
    from cutmaster_ai.cutmaster.analysis.cut_snap import snap_boundary

    tr = prosody.compute_prosody(_signal(), RATE)
    words = [
        {"word": "a", "start_time": 0.0, "end_time": 1.0},
        {"word": "b", "start_time": 2.0, "end_time": 3.0},
        {"word": "c", "start_time": 4.4, "end_time": 5.4},
    ]
    # a start at "c" (4.4): the gap before it is room tone after a breath; the scorer must stay out
    # of the breath at 3.0-3.4 and of any voiced frame
    r = snap_boundary(4.4, "start", words, fps=24.0, prosody=tr)
    assert not tr.breath_at(r.new_s) and not tr.voiced_at(r.new_s)


def test_missing_numpy_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(prosody, "np", None)
    assert not prosody.prosody_available()
    assert prosody.analyze_prosody("whatever.wav") is None
    with pytest.raises(prosody.ProsodyUnavailable):
        prosody.compute_prosody([0.0], RATE)
