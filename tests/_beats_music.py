"""Synthetic music with known beats and downbeats for the Beat This! tests (drums, bass, chords).

Generated at test time (nothing is committed): ``piece("change")`` is 4/4 with a 2 s near-silent
intro, 100 BPM for 20 bars then 128 BPM for 26; ``piece("waltz")`` is 3/4 at 150 BPM, 50 bars;
``piece("four")`` is 4/4 at 120 BPM, 60 s. Each returns ``(samples at 44.1 kHz, beat times,
downbeat times)``. The kick starts on the beat, so the times are where a listener taps.
"""

from __future__ import annotations

import numpy as np

SR = 44100
rng = np.random.default_rng(0)


def env(n, k):
    return np.exp(-np.linspace(0, k, n)).astype(np.float32)


def kick(n=int(0.25 * SR)):
    t = np.arange(n) / SR
    f = 50 + 90 * np.exp(-t * 30)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 6)).astype(np.float32)


def snare(n=int(0.18 * SR)):
    return (rng.standard_normal(n) * 0.5 * env(n, 9)).astype(np.float32)


def hat(n=int(0.05 * SR)):
    x = rng.standard_normal(n).astype(np.float32)
    x = np.diff(x, prepend=0)  # brighter
    return (x * 0.15 * env(n, 12)).astype(np.float32)


def tone(freq, n, k=3, amp=0.2):
    t = np.arange(n) / SR
    w = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
    return (amp * w * env(n, k)).astype(np.float32)


def add(buf, x, at):
    i = int(round(at * SR))
    j = min(len(buf), i + len(x))
    if i < len(buf):
        buf[i:j] += x[: j - i]


ROOTS = [55.0, 43.65, 49.0, 41.2]  # A, F, G, E (bass)
CHORDS = [(220, 261.6, 329.6), (174.6, 220, 261.6), (196, 246.9, 293.7), (164.8, 207.7, 246.9)]


def render(segments, total_s, intro_s=0.0):
    """segments: list of (bpm, beats_per_bar, n_bars). Returns audio, beats, downbeats."""
    buf = np.zeros(int(total_s * SR) + SR, np.float32)
    # quiet pad intro
    if intro_s:
        add(buf, tone(110, int(intro_s * SR), k=0.5, amp=0.02), 0.0)
    t = intro_s
    beats, downs = [], []
    bar_no = 0
    for bpm, bpb, nbars in segments:
        ibi = 60.0 / bpm
        for _ in range(nbars):
            downs.append(t)
            c = bar_no % 4
            add(buf, tone(ROOTS[c], int(ibi * bpb * SR), k=2, amp=0.35), t)
            for f in CHORDS[c]:
                add(buf, tone(f, int(ibi * bpb * SR), k=1.5, amp=0.06), t)
            if bar_no % 4 == 0:
                add(
                    buf,
                    (rng.standard_normal(int(0.8 * SR)) * 0.12 * env(int(0.8 * SR), 4)).astype(
                        np.float32
                    ),
                    t,
                )
            for b in range(bpb):
                bt = t + b * ibi
                beats.append(bt)
                if bpb == 3:
                    (add(buf, kick(), bt) if b == 0 else add(buf, snare() * 0.6, bt))
                else:
                    (add(buf, kick(), bt) if b % 2 == 0 else add(buf, snare(), bt))
                add(buf, hat(), bt)
                add(buf, hat() * 0.6, bt + ibi / 2)
            t += ibi * bpb
            bar_no += 1
    buf = buf[: int(t * SR) + SR // 2]
    buf /= max(1e-6, np.abs(buf).max()) * 1.1
    return buf, beats, downs


PIECES = {
    "change": ([(100, 4, 20), (128, 4, 26)], 120, 2.0),
    "waltz": ([(150, 3, 50)], 70, 0.0),
    "four": ([(120, 4, 30)], 62, 0.0),
}


def piece(name: str):
    """``(audio, beats, downbeats)`` of one of ``PIECES``; the same every time."""
    global rng
    rng = np.random.default_rng(0)
    segments, total, intro = PIECES[name]
    return render(segments, total, intro_s=intro)
