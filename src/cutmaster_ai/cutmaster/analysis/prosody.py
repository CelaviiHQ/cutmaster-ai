"""Prosody and event tracks for the cut grammar (L8-E-028). Optional numpy tier.

Energy, pitch, voicing and pause / breath events at 100 Hz, feeding ``cut_snap`` as extra
evidence: a candidate cut inside a breath scores -1.5, inside voiced speech -2. Everything
here needs numpy (the ``qc`` extra); without it :func:`prosody_available` is False,
:func:`analyze_prosody` returns ``None`` and ``cut_snap`` runs on the word-gap and RMS subset
it always had. ``audio_cues`` stays numpy-free.

Method, all of it deterministic signal processing on a 16-bit PCM WAV:

- energy: RMS of 32 ms frames at a 10 ms hop, in dB re full scale;
- pitch: normalised autocorrelation of each frame over 60-400 Hz lags; a frame is voiced when
  the peak is at least ``VOICING_GATE`` (0.30) and the frame is not near silence;
- pause: a run of frames under the silence gate (calibrated from this track, same rule as
  ``media/silence_gate``) lasting at least 150 ms;
- breath: a run of unvoiced, mid-energy (clear of room tone, well under speech), noisy
  (high zero-crossing rate) frames lasting 120-800 ms.

The thresholds are ported heuristics (evidence INF); whether they help is decided by the
listening test on Ep01/Ep02 that gates this step.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass, field
from pathlib import Path

from ..media.silence_gate import calibrate_gate

try:  # pragma: no cover - exercised by the environment
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

HOP_S = 0.01
FRAME_S = 0.032
PITCH_MIN_HZ = 60.0
PITCH_MAX_HZ = 400.0
VOICING_GATE = 0.30
PAUSE_MIN_S = 0.15
BREATH_MIN_S = 0.12
BREATH_MAX_S = 0.8
#: Zero-crossing share per sample above which an unvoiced frame is noise-like.
BREATH_MIN_ZCR = 0.12
#: A breath sits at least this far above room tone and this far under speech.
BREATH_ABOVE_TROUGH_DB = 6.0
BREATH_BELOW_PEAK_DB = 15.0
_NEAR_SILENCE_DB = -70.0


class ProsodyUnavailable(RuntimeError):
    """numpy is not installed (``pip install 'cutmaster-ai[qc]'``)."""


def prosody_available() -> bool:
    return np is not None


@dataclass
class ProsodyTracks:
    hop_s: float
    energy_db: list[float]
    pitch_hz: list[float]  # 0.0 where unvoiced
    pauses: list[tuple[float, float]] = field(default_factory=list)
    breaths: list[tuple[float, float]] = field(default_factory=list)
    gate_db: float | None = None

    def _frame(self, t_s: float) -> int:
        return int(t_s / self.hop_s)

    def voiced_at(self, t_s: float) -> bool:
        i = self._frame(t_s)
        return 0 <= i < len(self.pitch_hz) and self.pitch_hz[i] > 0.0

    def breath_at(self, t_s: float) -> bool:
        return any(a <= t_s <= b for a, b in self.breaths)

    def pause_at(self, t_s: float) -> bool:
        return any(a <= t_s <= b for a, b in self.pauses)


def load_wav_mono(path: str | Path):
    """``(samples float32 in [-1, 1], sample_rate)`` from a 16-bit PCM WAV (first channel)."""
    if np is None:
        raise ProsodyUnavailable("numpy is required for prosody tracks")
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("prosody reads 16-bit PCM WAV only")
        n_ch = w.getnchannels()
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        data = data[::n_ch]
    return data, rate


def _runs(mask, hop_s: float, min_s: float, max_s: float | None = None):
    out: list[tuple[float, float]] = []
    start = None
    for i, v in enumerate([*list(mask), False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            dur = (i - start) * hop_s
            if dur >= min_s and (max_s is None or dur <= max_s):
                out.append((round(start * hop_s, 3), round(i * hop_s, 3)))
            start = None
    return out


def compute_prosody(samples, rate: int) -> ProsodyTracks:
    """Compute the tracks from mono float samples."""
    if np is None:
        raise ProsodyUnavailable("numpy is required for prosody tracks")
    x = np.asarray(samples, dtype=np.float32)
    frame = int(FRAME_S * rate)
    hop = int(HOP_S * rate)
    if len(x) < frame:
        return ProsodyTracks(HOP_S, [], [])
    n = 1 + (len(x) - frame) // hop
    offsets = np.arange(frame)[None, :]
    min_lag = int(rate / PITCH_MAX_HZ)
    max_lag = min(int(rate / PITCH_MIN_HZ), frame - 1)

    energy = np.empty(n, dtype=np.float32)
    zcr = np.empty(n, dtype=np.float32)
    pitch = np.zeros(n, dtype=np.float32)
    window = np.hanning(frame).astype(np.float32)
    fft_n = 1 << (2 * frame - 1).bit_length()
    chunk = 2000
    for a in range(0, n, chunk):
        starts = hop * np.arange(a, min(a + chunk, n))[:, None]
        fr = x[starts + offsets]  # (m, frame)
        rms = np.sqrt(np.mean(fr * fr, axis=1))
        energy[a : a + chunk] = 20.0 * np.log10(np.maximum(rms, 1e-7))
        zcr[a : a + chunk] = np.mean(
            np.abs(np.diff(np.signbit(fr).astype(np.int8), axis=1)), axis=1
        )
        w = fr * window
        spec = np.fft.rfft(w, fft_n, axis=1)
        ac = np.fft.irfft(spec * np.conj(spec), fft_n, axis=1)[:, : max_lag + 1]
        r0 = np.maximum(ac[:, 0], 1e-12)
        band = ac[:, min_lag : max_lag + 1] / r0[:, None]
        peak = band.max(axis=1)
        lag = band.argmax(axis=1) + min_lag
        voiced = (peak >= VOICING_GATE) & (energy[a : a + chunk] > _NEAR_SILENCE_DB)
        pitch[a : a + chunk] = np.where(voiced, rate / lag, 0.0)

    # Gate from this track, by the same rule as the 100 ms silence gate.
    per_100ms = max(1, int(round(0.1 / HOP_S)))
    blocks = energy[: (n // per_100ms) * per_100ms].reshape(-1, per_100ms).mean(axis=1)
    gate = calibrate_gate(blocks.tolist(), "balanced")
    tracks = ProsodyTracks(HOP_S, energy.tolist(), pitch.tolist(), gate_db=gate.gate_db)
    if not gate.usable:
        return tracks
    quiet = energy < gate.gate_db
    tracks.pauses = _runs(quiet, HOP_S, PAUSE_MIN_S)
    breathy = (
        (pitch == 0.0)
        & (energy >= gate.trough_db + BREATH_ABOVE_TROUGH_DB)
        & (energy <= gate.peak_db - BREATH_BELOW_PEAK_DB)
        & (zcr >= BREATH_MIN_ZCR)
    )
    tracks.breaths = _runs(breathy, HOP_S, BREATH_MIN_S, BREATH_MAX_S)
    return tracks


def analyze_prosody(wav_path: str | Path) -> ProsodyTracks | None:
    """Tracks for a WAV, or ``None`` when numpy is missing or the file cannot be read."""
    if np is None:
        return None
    try:
        samples, rate = load_wav_mono(wav_path)
        return compute_prosody(samples, rate)
    except (OSError, ValueError, wave.Error):
        return None
