"""Audio helpers for the transcript-timing tests: WAVs with clicks at known times, and an
onset detector that reads the time back out of an extracted WAV."""

from __future__ import annotations

import math
import wave
from pathlib import Path

RATE = 16000


def write_wav(path, seconds: float, clicks=(), rate: int = RATE, freq: float = 1000.0) -> Path:
    """Mono 16-bit WAV of ``seconds`` of silence with a 40 ms tone burst starting at each click time."""
    path = Path(path)
    n = round(seconds * rate)
    samples = [0] * n
    burst = round(0.04 * rate)
    for t in clicks:
        start = round(t * rate)
        for k in range(burst):
            if start + k < n:
                samples[start + k] = int(20000 * math.sin(2 * math.pi * freq * k / rate))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples))
    return path


def write_silent_wav(path, seconds: float) -> None:
    write_wav(path, seconds)


def read_samples(path) -> tuple[list[int], int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
        return [
            int.from_bytes(raw[i : i + 2], "little", signed=True) for i in range(0, len(raw), 2)
        ], w.getframerate()


def onsets(path, *, threshold: int = 3000, min_gap_s: float = 0.2) -> list[float]:
    """Seconds at which a burst starts (first sample over ``threshold`` after >= ``min_gap_s`` quiet)."""
    samples, rate = read_samples(path)
    found: list[float] = []
    last = -(10**9)
    for i, s in enumerate(samples):
        if abs(s) >= threshold:
            if i - last >= min_gap_s * rate:
                found.append(i / rate)
            last = i
    return found


def duration_s(path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()
