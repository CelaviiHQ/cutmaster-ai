"""Delivery audio measurements of a take (D2): peak, clipping, level, noise floor.

The WAVs this reads are the 16 kHz mono 16-bit files the pipeline already writes for speech to
text. numpy is used when it is installed and the standard library otherwise (same results).
Evidence only: nothing in this module ranks or picks a take.

What the audio is, and so what can be said about it: it is the *transcription* audio, merged from
the source's streams to mono and resampled to 16 kHz. That makes **clipping approximate**: a sum
of two streams can pass the rail that neither reached, and a resample smooths a clipped top, so a
real clip can be missed and a loud take can read as clipped. It is a prompt to listen, never a
verdict, and it carries no time (the flag says "about N ms"). Measuring the loudest source channel
at the source's own rate would need a second decode from the source and is not done here.

Definitions (all dBFS are relative to 16-bit full scale):

* ``peak_dbfs``: the loudest sample.
* ``clipped_ms``: the length of the *clipped regions*. A clipped run is three or more
  consecutive samples at or above -0.1 dBFS (a flat top); runs less than 10 ms apart are one
  region, so a hard-clipped burst reads as its whole length and a lone loud peak reads as zero.
* ``rms_dbfs``: RMS of the whole range.
* ``noise_floor_dbfs``: with the words' time ranges (``speech``): the median level of the 100 ms
  frames that lie wholly in the gaps between words (50 ms kept clear of each word), which is the
  room, not the take's quietest syllable. ``noise_floor_basis`` says ``gaps between words``.
  Without word times, or with under 0.3 s of gap, it falls back to the 10th percentile of the
  frame levels and says ``quietest tenth of the take``.
* ``snr_db``: the speech level (mean power of the frames that hold words; the 90th percentile
  frame without word times) minus the noise floor.

A take with no frame louder than -100 dBFS is digital silence: ``noise_floor_dbfs`` and ``snr_db``
are ``None`` and ``noise_floor_basis`` is ``silent``.
"""

from __future__ import annotations

import math
import wave
from array import array
from collections.abc import Sequence
from pathlib import Path

FRAME_MS = 100
#: -0.1 dBFS as a share of full scale: a sample at or above this counts as at the rail.
CLIP_LEVEL = 10 ** (-0.1 / 20)
#: Consecutive samples at the rail that make a clipped run (a flat top, not a crest).
MIN_CLIP_RUN = 3
#: Clipped runs closer than this are one region.
MERGE_GAP_MS = 10.0
#: Clear space kept either side of a word when a gap is read as room tone.
GUARD_S = 0.05
#: Least total gap (seconds) that makes a noise floor worth reading from the gaps.
MIN_GAP_S = 0.3
_FULL_SCALE = 32768.0
_FLOOR_DB = -120.0
SILENT_DBFS = -100.0  # no frame louder than this: the take holds no signal


def _numpy():
    try:
        import numpy

        return numpy
    except ImportError:
        return None


def _db(rms: float) -> float:
    return _FLOOR_DB if rms <= 0 else max(_FLOOR_DB, 20.0 * math.log10(rms / _FULL_SCALE))


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return _FLOOR_DB
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _group_runs(hot: Sequence[int], rate: int) -> list[tuple[float, float]]:
    """Clipped regions ``[(start_s, end_s)]`` from the indexes of the samples at the rail."""
    runs: list[list[int]] = []
    for i in hot:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    runs = [r for r in runs if r[1] - r[0] + 1 >= MIN_CLIP_RUN]
    gap = MERGE_GAP_MS / 1000.0 * rate
    regions: list[list[int]] = []
    for r in runs:
        if regions and r[0] - regions[-1][1] <= gap:
            regions[-1][1] = r[1]
        else:
            regions.append(list(r))
    return [(a / rate, (b + 1) / rate) for a, b in regions]


def clipped_regions(samples: array, rate: int) -> list[tuple[float, float]]:
    """``[(start_s, end_s)]`` of the clipped regions (see the module doc)."""
    limit = CLIP_LEVEL * _FULL_SCALE
    np = _numpy()
    if np is not None:
        arr = np.frombuffer(samples, dtype=np.int16).astype(np.float64)
        hot = np.flatnonzero(np.abs(arr) >= limit).tolist()
    else:
        hot = [i for i, x in enumerate(samples) if x >= limit or x <= -limit]
    return _group_runs(hot, rate)


def _frame_powers(samples: array, frame: int) -> tuple[list[float], float]:
    """Mean power of each whole ``frame``-sample block (one block of everything when shorter), and of all."""
    np = _numpy()
    n = len(samples)
    if np is not None:
        arr = np.frombuffer(samples, dtype=np.int16).astype(np.float64)
        whole = n // frame
        blocks = arr[: whole * frame].reshape(whole, frame) if whole else arr.reshape(1, n)
        return (blocks**2).mean(axis=1).tolist(), float((arr**2).mean())
    powers: list[float] = []
    for i in range(0, n - frame + 1, frame):
        chunk = samples[i : i + frame]
        powers.append(sum(x * x for x in chunk) / len(chunk))
    if not powers:
        powers = [sum(x * x for x in samples) / n]
    return powers, sum(x * x for x in samples) / n


def _gaps(speech: Sequence[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    """The stretches of ``[0, duration]`` between words, each kept ``GUARD_S`` clear of the words."""
    gaps, cursor = [], 0.0
    for a, b in sorted(speech):
        if a - cursor > 2 * GUARD_S:
            gaps.append((cursor + (GUARD_S if cursor else 0.0), a - GUARD_S))
        cursor = max(cursor, b)
    if duration - cursor > 2 * GUARD_S:
        gaps.append((cursor + (GUARD_S if cursor else 0.0), duration))
    return [(a, b) for a, b in gaps if b > a]


def measure_samples(
    samples: array, rate: int, speech: Sequence[tuple[float, float]] | None = None
) -> dict:
    """The measurements above for 16-bit mono ``samples``; raises ``ValueError`` when empty.

    ``speech`` is ``[(start_s, end_s)]`` of the words, in seconds from the start of ``samples``.
    """
    n = len(samples)
    if n == 0 or rate <= 0:
        raise ValueError("no audio to measure")
    frame = max(1, int(rate * FRAME_MS / 1000))
    powers, total_power = _frame_powers(samples, frame)
    frame_s = frame / rate
    frame_db = [_db(math.sqrt(p)) for p in powers]
    ordered = sorted(frame_db)
    duration = n / rate

    noise, basis, speech_level = _percentile(ordered, 0.10), "quietest tenth of the take", None
    if speech:
        gaps = _gaps(speech, duration)
        if sum(b - a for a, b in gaps) >= MIN_GAP_S:
            quiet = [
                db
                for k, db in enumerate(frame_db)
                if any(a <= k * frame_s and (k + 1) * frame_s <= b for a, b in gaps)
            ]
            loud = [
                p
                for k, p in enumerate(powers)
                if any(a <= (k + 0.5) * frame_s <= b for a, b in speech)
            ]
            if quiet and loud:
                noise = _percentile(sorted(quiet), 0.5)
                basis = "gaps between words"
                speech_level = _db(math.sqrt(sum(loud) / len(loud)))
    if speech_level is None:
        speech_level = _percentile(ordered, 0.90)

    arr_peak = _peak(samples)
    regions = clipped_regions(samples, rate)
    if max(frame_db) <= SILENT_DBFS:  # digital silence: a "floor" and an SNR would be made up
        return {
            "peak_dbfs": round(_db(arr_peak), 1),
            "clipped_ms": 0,
            "rms_dbfs": round(_db(math.sqrt(total_power)), 1),
            "noise_floor_dbfs": None,
            "noise_floor_basis": "silent",
            "snr_db": None,
        }
    return {
        "peak_dbfs": round(_db(arr_peak), 1),
        "clipped_ms": round(sum(b - a for a, b in regions) * 1000.0),
        "rms_dbfs": round(_db(math.sqrt(total_power)), 1),
        "noise_floor_dbfs": round(noise, 1),
        "noise_floor_basis": basis,
        "snr_db": round(speech_level - noise, 1),
    }


def _peak(samples: array) -> int:
    np = _numpy()
    if np is not None:
        arr = np.frombuffer(samples, dtype=np.int16).astype(np.int32)
        return int(np.abs(arr).max())
    return max(max(samples), -min(samples))


def measure_wav(
    path: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    speech: Sequence[tuple[float, float]] | None = None,
) -> dict:
    """Measure ``[start_s, end_s)`` of a 16-bit WAV (the first channel when it has several).

    ``speech`` is the words' ``[(start_s, end_s)]`` in seconds of the WAV (not of the range);
    they are shifted to the range here.
    """
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{Path(path).name}: not a 16-bit WAV")
        rate, channels = w.getframerate(), w.getnchannels()
        first = max(0, int(round(start_s * rate)))
        last = w.getnframes() if end_s is None else min(w.getnframes(), int(round(end_s * rate)))
        if last <= first:
            raise ValueError(f"{Path(path).name}: nothing between {start_s:.2f} s and {end_s} s")
        w.setpos(first)
        raw = w.readframes(last - first)
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    if channels > 1:
        samples = samples[::channels]
    shifted = None
    if speech:
        origin, span = first / rate, (last - first) / rate
        shifted = [
            (max(0.0, a - origin), min(span, b - origin))
            for a, b in speech
            if b > origin and a < origin + span
        ]
    return measure_samples(samples, rate, shifted)


def speech_ranges(words: Sequence[dict], origin_s: float = 0.0) -> list[tuple[float, float]]:
    """``[(start_s, end_s)]`` of transcript words, in seconds from ``origin_s``."""
    return [
        (float(w["start_time"]) - origin_s, float(w["end_time"]) - origin_s)
        for w in words
        if str(w.get("word", "")).strip()
    ]


def measure_ranges(
    jobs: dict[int, tuple],
) -> tuple[dict[int, dict], list[str]]:
    """``{key: (wav, start_s, end_s[, speech])}`` to ``({key: stats}, [why a key could not be measured])``.

    ``speech`` (optional) is the take's words as ``[(start_s, end_s)]`` in seconds of the WAV. A file
    that cannot be read costs that key its stats and nothing else.
    """
    stats: dict[int, dict] = {}
    problems: list[str] = []
    for key, job in jobs.items():
        path, start_s, end_s = job[0], job[1], job[2]
        speech = job[3] if len(job) > 3 else None
        try:
            stats[key] = measure_wav(path, start_s, end_s, speech)
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            problems.append(f"clip_index {key}: {exc}")
    return stats, problems
