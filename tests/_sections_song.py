"""A synthetic pop-form song with known sections for the song-section tests (D1).

Generated at test time, nothing is committed and nothing is third-party: 120 BPM, 4/4, a bar is 2 s,
52 bars (104 s, plus a 2 s tail) in the form ``intro verse chorus verse chorus bridge chorus outro``.
``song()`` returns ``(mono float32 samples at SR, truth)``; ``truth`` lists ``(letter, start_s,
end_s, bars)`` where the letter is the part's name (intro and outro share one sound, as do the
verses and the choruses).
"""

from __future__ import annotations

import numpy as np

SR = 22050
BAR = 2.0
BEAT = 0.5
CHORDS = {
    "Am": [220, 261.6, 329.6],
    "F": [174.6, 220, 261.6],
    "C": [261.6, 329.6, 392],
    "G": [196, 246.9, 293.7],
    "Dm": [293.7, 349.2, 440],
    "Em": [329.6, 392, 493.9],
}
#: (name, bars, chord progression, energy)
FORM = [
    ("intro", 4, ["Am", "F"], 0),
    ("verse", 8, ["Am", "F", "C", "G"], 1),
    ("chorus", 8, ["C", "G", "Am", "F"], 2),
    ("verse", 8, ["Am", "F", "C", "G"], 1),
    ("chorus", 8, ["C", "G", "Am", "F"], 2),
    ("bridge", 4, ["Dm", "Em"], 1),
    ("chorus", 8, ["C", "G", "Am", "F"], 2),
    ("outro", 4, ["Am", "F"], 0),
]


def _env(n, k):
    return np.exp(-np.linspace(0, k, n)).astype(np.float32)


def song(sr: int = SR):
    rng = np.random.default_rng(1)

    def tone(f, n, k=2, a=0.15, h=(1, 0.3, 0.1)):
        t = np.arange(n) / sr
        wave = sum(c * np.sin(2 * np.pi * f * (i + 1) * t) for i, c in enumerate(h))
        return (a * wave * _env(n, k)).astype(np.float32)

    def kick():
        n = int(0.25 * sr)
        t = np.arange(n) / sr
        f = 50 + 90 * np.exp(-t * 30)
        return (np.sin(2 * np.pi * np.cumsum(f) / sr) * _env(n, 6)).astype(np.float32)

    def noise(n, a, k):
        return (rng.standard_normal(n) * a * _env(n, k)).astype(np.float32)

    total = sum(bars for _, bars, _, _ in FORM) * BAR
    y = np.zeros(int((total + 2) * sr), np.float32)

    def add(x, at):
        i = int(at * sr)
        y[i : i + len(x)] += x[: len(y) - i]

    t, truth = 0.0, []
    for name, bars, prog, energy in FORM:
        truth.append((name, t, t + bars * BAR, bars))
        for b in range(bars):
            chord = CHORDS[prog[b % len(prog)]]
            at = t + b * BAR
            for f in chord:
                add(
                    tone(
                        f,
                        int(BAR * sr),
                        k=1.5 if energy else 0.8,
                        a=0.08 if energy < 2 else 0.11,
                        h=(1, 0.5, 0.3) if energy == 2 else (1, 0.2),
                    ),
                    at,
                )
            if energy >= 1:
                for k in range(4):
                    if k % 2 == 0 or energy == 2:
                        add(kick(), at + k * BEAT)
                    else:
                        add(noise(int(0.18 * sr), 0.4, 9), at + k * BEAT)
                    add(
                        noise(int(0.05 * sr), 0.08 if energy == 2 else 0.04, 12),
                        at + k * BEAT + 0.25,
                    )
            add(tone(chord[0] / 2, int(BAR * sr), k=2, a=0.15), at)
            if energy == 2:
                for k, m in enumerate([2, 1, 0, 1]):
                    add(tone(chord[m] * 2, int(BEAT * sr), k=3, a=0.07, h=(1,)), at + k * BEAT)
        t += bars * BAR
    y /= np.abs(y).max() * 1.1
    return y, truth


def bar_starts(total_s: float = 104.0):
    return [i * BAR for i in range(int(total_s / BAR))]
