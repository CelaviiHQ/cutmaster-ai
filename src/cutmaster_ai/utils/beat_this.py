"""Beats and downbeats with Beat This! (L7 swaps, #2): the default of ``cutmaster_detect_beats``.

Beat This! (Foscarin, Schlüter and Widmer, ISMIR 2024; MIT code and weights) is a transformer
that reads a log-mel spectrogram and says, 50 times a second, how likely a beat and a downbeat
are. ``utils.beat_this_model`` holds the network (vendored) and our own spectrogram; this module
holds everything around it:

* ``status`` / ``fetch``-less ``load``: the weights are one 81 MB file on the authors' university
  server, pinned by SHA-256 in the model register. ``cutmaster-ai models fetch beat-this-final0``
  downloads it (``utils.model_fetch``); nothing here downloads, so a tool call never waits on a
  slow host. ``load`` checks the hash before ``torch.load(weights_only=True)``.
* ``postprocess``: our own peak picking, not the package's. It picks local maxima of the two
  curves over a 7-frame window, refines each peak to a fraction of a frame by a parabola through
  the three logits around it (the model runs at 20 ms frames, which at 24 fps is half a frame of
  timeline), subtracts the latency measured on clicks, snaps each downbeat to the nearest beat,
  and drops the beats it invents in a quiet lead-in or tail.
* ``analyse``: the same result shape as ``utils.beats.analyse`` (``beats_s``, ``bar_starts_s``,
  ``tempo_bpm``, ``tempo_segments``, ``confidence``...), so ``workflows.beats`` reads either.

The optional madmom DBN (``dbn=True``) is the package's second postprocessor: an HMM over the
same curves that forces a steady grid in 3/4 or 4/4. madmom's code is BSD and the DBN loads none
of its CC BY-NC-SA model files; the PyPI release does not install on Python 3.12, so it is a
choice for a user who installed it from git, never the default.

``torch``, ``einops`` and ``rotary-embedding-torch`` come with ``pip install 'cutmaster-ai[beats]'``
except on an Intel Mac, where ``librosa`` (``utils.beats``) is the tracker.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import sys
import threading
from collections import Counter

from ..errors import InvalidAddress
from . import beats as _librosa_beats
from . import machine, model_fetch, model_register
from .beats import BeatsUnavailable
from .lazy_numpy import np

__all__ = [
    "BeatsModelMissing",
    "LATENCY_S",
    "MODEL_ID",
    "analyse",
    "load",
    "model_info",
    "postprocess",
    "status",
    "x_realtime",
]

MODEL_ID = "beat-this-final0"
SAMPLE_RATE = 22050
FPS = 50
#: The size of ``final0.ckpt``; the SHA-256 (in the register row) is the real check.
BYTES = 81_058_141
MODULES = ("torch", "einops", "rotary_embedding_torch")

#: Seconds the refined peak sits after the sound, subtracted from every beat. The median of the mean
#: biases measured on synthetic material with known beats: 1 kHz clicks 5.3 ms, kick drum 0.7 ms,
#: kick and snare 7.1 ms (each at 80 to 160 BPM, five start phases), and three music pieces with drums,
#: bass and chords 2.2, -1.4 and 11.0 ms. The spread around it is the model's, not ours: it was trained
#: with a +-3 frame tolerance, so a peak is about +-10 ms from the sound whatever the postprocessing
#: (a parabola on the logits, on the probabilities, or a centroid all measured within 1 ms of each other).
LATENCY_S = 0.004
#: A peak is the largest of the 7 frames around it (the package's max-pool window) with p > 0.5.
PEAK_HALF_WINDOW = 3
THRESHOLD_LOGIT = 0.0  # sigmoid 0.5
#: Leading and trailing beats are kept from the first (to the last) run of this many beats whose
#: audio is within ``TRIM_DB`` of the track's 95th percentile level.
TRIM_RUN = 8
TRIM_DB = -30.0
TRIM_WINDOW_S = 0.05
#: A quiet beat is only dropped at an edge when the model is also unsure of it (its peak under this).
#: Measured with the real weights: the three beats the model invents in a 2 s pad intro peak at 0.82,
#: 0.91 and 0.97, real beats at 0.999 or more even in a soft acoustic intro 40 dB under the rest.
KEEP_STRENGTH = 0.99
#: Beats where the audio under them (RMS over 100 ms) is under this, -60 dBFS, are beats in silence.
SILENCE_FLOOR = 1e-3
#: Least contrast (mean downbeat probability on the bar starts over the rest) to infer a metre.
METRE_CONTRAST = 0.2
#: What a CPU run costs besides the audio: reading the model, and importing torch the first time.
LOAD_S = 1.5
COLD_IMPORT_S = 4.0
MIN_X_REALTIME = 15.0

DBN_BEATS_PER_BAR = (3, 4)
MADMOM_INSTALL = "pip install git+https://github.com/CPJKU/madmom.git (the PyPI release 0.16.1 does not run on Python 3.12)"


class BeatsModelMissing(BeatsUnavailable):
    """The Beat This! weights are not on this machine (or are not the pinned file)."""

    code = "BEATS_MODEL_MISSING"
    remediation = (
        "Download the weights once (81 MB, about a minute on a normal connection, slower from the "
        f"authors' server): {model_fetch.fetch_command(MODEL_ID)}"
    )


def _spec() -> model_register.ModelSpec:
    spec = model_register.get_model(MODEL_ID)
    if spec is None:  # pragma: no cover - the register test pins the row
        raise RuntimeError(f"{MODEL_ID} is not in the model register")
    return spec


def model_info(postprocessing: str) -> dict:
    """The register facts a result carries to name the model it used."""
    spec = _spec()
    return {
        "id": spec.id,
        "label": spec.label,
        "licence": spec.licence,
        "postprocessing": postprocessing,
        "weights_sha256": spec.sha256,
    }


def x_realtime() -> float:
    """How many times faster than the audio the model runs on this CPU: the register's figure (an
    Apple M4 Pro, 12 cores) scaled by this machine's cores, never under ``MIN_X_REALTIME``."""
    speed = _spec().speed.get("cpu")
    base = speed.value if speed else 100.0
    return max(MIN_X_REALTIME, base * _librosa_beats.machine_scale(0.0))


def load_seconds() -> float:
    """Seconds before the first sample is analysed: the model read, and torch imported when it is not yet."""
    if _MODELS:
        return 0.2
    return LOAD_S + (0.0 if "torch" in sys.modules else COLD_IMPORT_S)


def _pinned(path) -> bool:
    """True when the file's SHA-256 is the pinned one (checked once per file version)."""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _VERIFIED:
        if model_fetch.file_sha256(path) != _spec().sha256:
            return False
        _VERIFIED.add(key)
    return True


def status(*, verify: bool = False) -> dict:
    """Whether Beat This! can run here, without importing torch.

    ``{available, modules_missing, weights_present, weights, fetch, reason}``: ``reason`` says why
    when it is not available (the missing modules, the fetch command, or a file that is not the
    pinned one). ``verify`` also hashes the file (about 0.2 s the first time).
    """
    missing = [m for m in MODULES if importlib.util.find_spec(m) is None]
    path = model_fetch.weights_path(_spec())
    present = bool(path and path.is_file() and path.stat().st_size == BYTES)
    reason = None
    if verify and present and not missing and not _pinned(path):
        present = False
        reason = (
            f"{machine.display_path(str(path))} is not the pinned Beat This! file (its SHA-256 "
            f"differs); run {model_fetch.fetch_command(MODEL_ID)} to replace it"
        )
    if reason:
        pass
    elif missing:
        reason = (
            f"{', '.join(m.replace('_', '-') for m in missing)} not installed "
            "(pip install 'cutmaster-ai[beats]'; there is no torch for an Intel Mac)"
        )
    elif not present and path and path.is_file():
        reason = (
            f"the weights file is incomplete or corrupt ({path.stat().st_size} of {BYTES} bytes); "
            f"run {model_fetch.fetch_command(MODEL_ID)} again"
        )
    elif not present:
        reason = f"the weights are not downloaded (run {model_fetch.fetch_command(MODEL_ID)})"
    return {
        "available": not missing and present,
        "modules_missing": missing,
        "weights_present": present,
        "weights": machine.display_path(str(path)) if path else None,
        "fetch": model_fetch.fetch_command(MODEL_ID),
        "reason": reason,
    }


def require(*, dbn: bool = False) -> None:
    """Raise unless Beat This! can run now: ``BeatsUnavailable`` or ``BeatsModelMissing`` (and, with
    ``dbn``, ``BeatsUnavailable`` when madmom is not installed). Nothing is decoded or downloaded."""
    st = status()
    if st["modules_missing"]:
        raise BeatsUnavailable(
            st["reason"],
            remediation="Install the optional extra: pip install 'cutmaster-ai[beats]'. "
            "model='librosa' needs no torch.",
        )
    if not st["weights_present"]:
        raise BeatsModelMissing(st["reason"])
    if dbn:
        require_madmom()


def require_madmom() -> None:
    """Import what the DBN mode needs, or raise ``BeatsUnavailable`` with the install line.

    The import is tried, not just looked for: madmom 0.16.1 from PyPI is found on Python 3.12 and
    then fails to import (``from collections import MutableSequence``).
    """
    try:
        importlib.import_module("madmom.features.downbeats")
    except Exception as exc:  # noqa: BLE001 - not installed, or installed and broken
        raise BeatsUnavailable(
            f"madmom cannot be imported ({type(exc).__name__}), so the DBN mode cannot run",
            remediation=f"Install it from git: {MADMOM_INSTALL}. model='beat_this' needs no madmom.",
        ) from None


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
_MODELS: dict[str, object] = {}
_VERIFIED: set[tuple] = set()


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"  # mps is 4x slower for this model


def load(device: str | None = None):
    """The model on ``device`` (CPU, or CUDA when there is one), loaded once per process.

    The file is read once; its SHA-256 is checked on those bytes before ``torch.load(weights_only=True)``
    gets them: a file that is not the pinned one is refused.
    """
    require()
    import torch

    from . import beat_this_model

    device = device or _device()
    with _LOCK:
        if device in _MODELS:
            return _MODELS[device]
        spec = _spec()
        path = model_fetch.weights_path(spec)
        data = (
            path.read_bytes()
        )  # one read: the bytes that are hashed are the bytes that are loaded
        if hashlib.sha256(data).hexdigest() != spec.sha256:
            raise BeatsModelMissing(
                f"{machine.display_path(str(path))} is not the pinned Beat This! file (its SHA-256 "
                f"differs), so it was not loaded; run {model_fetch.fetch_command(MODEL_ID)} to replace it"
            )
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        _MODELS[device] = beat_this_model.build_model(checkpoint, device)
        return _MODELS[device]


def activations(y, device: str | None = None):
    """``(beat_logits, downbeat_logits)``: one value per 20 ms frame of mono 22.05 kHz samples ``y``."""
    from . import beat_this_model

    model = load(device)
    where = next(model.parameters()).device
    return beat_this_model.predict(model, beat_this_model.log_mel(y, where))


# ---------------------------------------------------------------------------
# Postprocessing (ours)
# ---------------------------------------------------------------------------


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype="float64")))


def _peaks(logits) -> tuple:
    """``(frames, offsets, strengths)`` of the peaks of one logit curve.

    A peak is a frame at least as high as the three frames either side of it and above 0.5
    (logit 0); frames of one plateau, or next to each other, are one peak. ``offsets`` is the
    parabola's fractional frame (within half a frame either way) through the peak and its two
    neighbours, ``strengths`` the sigmoid at the peak.
    """
    x = np.asarray(logits, dtype="float64")
    n = len(x)
    if n < 3:
        return np.array([], dtype=int), np.array([]), np.array([])
    padded = np.pad(x, PEAK_HALF_WINDOW, constant_values=-1000.0)
    window = np.lib.stride_tricks.sliding_window_view(padded, 2 * PEAK_HALF_WINDOW + 1).max(axis=1)
    found = np.flatnonzero((x == window) & (x > THRESHOLD_LOGIT))
    frames, offsets = [], []
    group: list[int] = []
    for i in [*found.tolist(), None]:
        if group and (i is None or i - group[-1] > 1):
            top = group[int(np.argmax(x[group]))]
            lo, mid, hi = x[max(top - 1, 0)], x[top], x[min(top + 1, n - 1)]
            denom = lo - 2.0 * mid + hi
            delta = 0.0 if top in (0, n - 1) or denom >= -1e-12 else 0.5 * (lo - hi) / denom
            frames.append(top)
            offsets.append(float(np.clip(delta, -0.5, 0.5)))
            group = []
        if i is not None:
            group.append(i)
    frames_a = np.array(frames, dtype=int)
    return frames_a, np.array(offsets), _sigmoid(x[frames_a]) if len(frames_a) else np.array([])


def _picks(beat_logits, down_logits) -> dict:
    """Beats (frame + offset in seconds) and the beat each downbeat belongs to."""
    bf, bo, bs = _peaks(beat_logits)
    df, do, ds = _peaks(down_logits)
    beat_pos = bf + bo  # fractional frames
    snapped: dict[int, float] = {}
    if len(bf):
        for pos, strength in zip(df + do, ds, strict=True):
            i = int(np.argmin(np.abs(beat_pos - pos)))  # a downbeat is a beat: snap to the nearest
            snapped[i] = max(snapped.get(i, 0.0), float(strength))
    down_idx = sorted(snapped)
    down_str = [snapped[i] for i in down_idx]
    return {
        "beat_frames": beat_pos,
        "beat_strength": bs,
        "down_idx": np.array(down_idx, dtype=int),
        "down_strength": np.array(down_str),
    }


def _dbn(beat_logits, down_logits) -> dict:
    """The package's madmom DBN over the two curves: beats on a steady grid in 3/4 or 4/4."""
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    eps = 1e-5
    bp = _sigmoid(beat_logits) * (1 - eps) + eps / 2
    dp = _sigmoid(down_logits) * (1 - eps) + eps / 2
    act = np.vstack((np.maximum(bp - dp, eps / 2), dp)).T
    out = DBNDownBeatTrackingProcessor(
        beats_per_bar=list(DBN_BEATS_PER_BAR),
        min_bpm=55.0,
        max_bpm=215.0,
        fps=FPS,
        transition_lambda=100,
    )(act)
    frames = np.asarray(out)[:, 0] * FPS
    last = len(beat_logits) - 1
    at = np.clip(np.round(frames).astype(int), 0, last)
    is_down = np.asarray(out)[:, 1] == 1
    return {
        "beat_frames": frames,
        "beat_strength": _sigmoid(np.asarray(beat_logits)[at]),
        "down_idx": np.flatnonzero(is_down),
        "down_strength": _sigmoid(np.asarray(down_logits)[at])[is_down],
    }


def _levels(y, sr: int) -> tuple:
    """``rms_at(seconds)`` over a ±50 ms window, and the 95th percentile of that level over the track."""
    sq = np.concatenate([[0.0], np.cumsum(np.asarray(y, dtype="float64") ** 2)])
    half = int(TRIM_WINDOW_S * sr)

    def rms_at(seconds):
        centre = np.round(np.asarray(seconds) * sr).astype(int)
        lo = np.clip(centre - half, 0, len(y))
        hi = np.clip(centre + half, 0, len(y))
        return np.sqrt((sq[hi] - sq[lo]) / np.maximum(hi - lo, 1))

    grid = np.arange(0.0, len(y) / sr, 0.1)
    return rms_at, float(np.percentile(rms_at(grid), 95)) if len(grid) else 0.0


def _trim_range(y, sr: int, times, strength) -> tuple[int, int]:
    """``(first, last)``: keep ``times[first:last]``.

    Two rules, both only at the ends. Beats before the first (after the last) beat with audio under
    it are dropped whatever the model says (``SILENCE_FLOOR``: the model invents beats in digital
    silence, six of them in 2.5 s of a test file). Then beats before the first (after the last) run
    of ``TRIM_RUN`` beats that have sound under them, or that the model is sure of, are dropped
    (every beat is kept when no run exists).

    Loudness alone is not enough for the second rule: a whole-track level rule dropped 28 real beats
    of a soft intro (40 dB under the rest) in testing, as the equivalent librosa rule once dropped
    sixty on a real track. The model's confidence in the beat (``KEEP_STRENGTH``) keeps those.
    """
    n = len(times)
    if n == 0:
        return 0, 0
    rms_at, p95 = _levels(y, sr)
    level = rms_at(times)
    audible = level >= SILENCE_FLOOR
    if not audible.any():
        return n, n
    lo = int(np.argmax(audible))
    hi = n - int(np.argmax(audible[::-1]))
    if hi - lo < 2 * TRIM_RUN or p95 <= 0:
        return lo, hi
    db = 20.0 * np.log10(np.maximum(level[lo:hi], 1e-12) / p95)
    ok = (db >= TRIM_DB) | (np.asarray(strength)[lo:hi] >= KEEP_STRENGTH)
    count = hi - lo
    runs = np.array([ok[i : i + TRIM_RUN].all() for i in range(count - TRIM_RUN + 1)])
    if not runs.any():
        return lo, hi
    first = int(np.argmax(runs))
    last = len(runs) - int(np.argmax(runs[::-1])) - 1 + TRIM_RUN
    return lo + first, lo + last


def postprocess(
    beat_logits, down_logits, y=None, sr: int = SAMPLE_RATE, *, dbn: bool = False
) -> dict:
    """Beat and downbeat times from the two logit curves.

    Returns ``beats`` (seconds), ``beat_strength``, ``down_idx`` (indices into ``beats``),
    ``down_strength``, ``trimmed`` (beats dropped at the start, at the end) and ``postprocessing``.
    With the samples ``y``, beats before the first (after the last) run of eight that have sound
    under them or that the model is sure of are dropped; without, nothing is trimmed.
    """
    picks = _dbn(beat_logits, down_logits) if dbn else _picks(beat_logits, down_logits)
    times = np.maximum(picks["beat_frames"] / FPS - LATENCY_S, 0.0)
    strength, down_idx, down_str = picks["beat_strength"], picks["down_idx"], picks["down_strength"]
    first, last = (
        _trim_range(y, sr, times, strength) if y is not None and len(times) else (0, len(times))
    )
    if first or last < len(times):
        keep = (down_idx >= first) & (down_idx < last)
        down_idx, down_str = down_idx[keep] - first, down_str[keep]
    return {
        "beats": times[first:last],
        "beat_strength": strength[first:last],
        "down_idx": down_idx,
        "down_strength": down_str,
        "down_prob": _sigmoid(
            np.asarray(down_logits)[
                np.clip(np.round(picks["beat_frames"]).astype(int), 0, len(down_logits) - 1)
            ]
        )[first:last]
        if len(times)
        else np.array([]),
        "trimmed": (first, len(times) - last),
        "postprocessing": "madmom DBN" if dbn else "peak picking with sub-frame refinement",
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _empty(beats_per_bar: int | None, why: str, post: dict | None = None) -> dict:
    return {
        "tempo_bpm": None,
        "tempo_alternatives": {},
        "tempo_segments": [],
        "steady": None,
        "beats_s": [],
        "beats_per_bar": beats_per_bar or _librosa_beats.DEFAULT_BEATS_PER_BAR,
        "bar_starts_s": [],
        "downbeat_source": "none",
        "downbeat_confidence": 0.0,
        "confidence": 0.0,
        "confidence_parts": {"regularity": 0.0, "beat_strength": 0.0},
        "model": model_info(
            (post or {}).get("postprocessing", "peak picking with sub-frame refinement")
        ),
        "notes": [why],
    }


def _infer_metre(down_prob) -> tuple[int, int, float] | None:
    """``(beats per bar, phase, contrast)`` from the downbeat probability at each beat, or None.

    For each metre of 2 to 8 beats, the phase whose beats have the highest mean probability, scored by
    how far that mean sits above the other beats'. The metre with the largest contrast wins (a
    multiple of the true metre scores lower, because half of its "other" beats are downbeats).
    """
    p = np.asarray(down_prob, dtype="float64")
    best = None
    for b in range(2, 9):
        if len(p) < 3 * b:
            continue
        for phase in range(b):
            on = p[phase::b]
            mask = np.ones(len(p), dtype=bool)
            mask[phase::b] = False
            score = float(on.mean() - p[mask].mean())
            if best is None or score > best[2] + 0.02 or (b == best[0] and score > best[2]):
                best = (b, phase, score)
    return best if best and best[2] >= METRE_CONTRAST else None


def _edge_notes(y, sr: int, times, tempo: float) -> list[str]:
    """Say so when the first or last beat is far from where the audio starts or stops.

    The same check as ``utils.beats`` makes (``confidence`` scores the beats found, not the ones
    missing), from a numpy RMS: the audio is active where its level is within 40 dB of the 95th
    percentile, over 2048 samples every 512.
    """
    y = np.asarray(y, dtype="float64")
    sq = np.concatenate([[0.0], np.cumsum(y**2)])
    starts = np.arange(0, max(len(y) - 2048, 1), 512)
    rms = np.sqrt((sq[np.minimum(starts + 2048, len(y))] - sq[starts]) / 2048.0)
    active = np.flatnonzero(rms >= 0.01 * float(np.percentile(rms, 95)))
    if len(active) == 0 or len(times) == 0:
        return []
    start, end = active[0] * 512 / sr, (active[-1] * 512 + 2048) / sr
    slack = max(3.0, 4 * 60.0 / tempo)
    out = []
    if times[0] - start > slack:
        out.append(
            f"the first beat is at {times[0]:.1f} s but the audio is active from {start:.1f} s, "
            "so there is a quiet or beatless intro, or beats are missing; check the first beats by ear"
        )
    if end - times[-1] > max(4.0, 4 * 60.0 / tempo):
        out.append(
            f"the last beat is at {times[-1]:.1f} s but the audio is active until {end:.1f} s, "
            "so there is a tail without beats, or beats are missing; check the last beats by ear"
        )
    return out


def _octave_of(bpm: float, hint: float) -> float:
    """``bpm`` doubled or halved to the octave nearest ``hint``."""
    best = bpm
    for k in range(-3, 4):
        cand = bpm * 2.0**k
        if abs(np.log2(cand / hint)) < abs(np.log2(best / hint)):
            best = cand
    return best


def analyse(
    y,
    sr: int = SAMPLE_RATE,
    *,
    beats_per_bar: int | None = None,
    bpm_hint: float | None = None,
    min_bpm: float = _librosa_beats.DEFAULT_MIN_BPM,
    max_bpm: float = _librosa_beats.DEFAULT_MAX_BPM,
    downbeat_at_s: float | None = None,
    dbn: bool = False,
    activations_=None,
) -> dict:
    """Tempo, beats and bars of mono 22.05 kHz samples ``y``; the keys of ``utils.beats.analyse``.

    ``beats_per_bar=None`` takes the bars the model hears (the median beats between downbeats, so
    3/4 and 6/8 need no telling); a number re-derives bars as every Nth beat from the model's first
    downbeat and a note says so when the model heard another metre. ``downbeat_at_s`` re-phases the
    bars on the nearest beat. ``bpm_hint``, ``min_bpm`` and ``max_bpm`` only choose the octave of the
    reported tempo: Beat This! has no tempo prior, so the beats themselves do not move (use
    ``model="librosa"`` to force a grid at a tempo). ``activations_`` is for tests: precomputed
    ``(beat_logits, downbeat_logits)``, so no weights are needed.

    ``confidence_parts`` is ``{regularity, beat_strength}`` here (the mean peak probability) where
    the librosa engine reports ``{regularity, beat_clarity}`` (its onset-envelope contrast): the
    two are not comparable, and ``model.id`` in the result says which one it is.
    """
    if beats_per_bar is not None and not 2 <= beats_per_bar <= 12:
        raise InvalidAddress("beats_per_bar must be between 2 and 12")
    if min_bpm <= 0 or max_bpm < min_bpm * 1.5:
        raise InvalidAddress("min_bpm must be positive and max_bpm at least 1.5 times min_bpm")
    if bpm_hint is not None and not 20 <= float(bpm_hint) <= 400:
        raise InvalidAddress("bpm_hint must be between 20 and 400")
    if sr != SAMPLE_RATE:
        raise InvalidAddress(f"Beat This! reads {SAMPLE_RATE} Hz audio, not {sr} Hz")
    y = np.asarray(y, dtype="float32")
    if len(y) < 2 * sr:
        raise InvalidAddress("need at least two seconds of audio to find a beat")
    if float(np.abs(y).max()) < 1e-4:
        return _empty(beats_per_bar, "the audio is silent")
    if dbn:
        require_madmom()
    beat_logits, down_logits = activations_ if activations_ is not None else activations(y)
    post = postprocess(beat_logits, down_logits, y, sr, dbn=dbn)
    times, strength = post["beats"], post["beat_strength"]
    down_idx, down_str = post["down_idx"], post["down_strength"]
    notes: list[str] = []
    if len(times) < 4:
        return _empty(beats_per_bar, "fewer than four beats were found", post)
    if sum(post["trimmed"]) >= 2:  # one beat at a decaying end is not worth a note
        a, b = post["trimmed"]
        notes.append(
            f"dropped {a} beat(s) at the start and {b} at the end where the audio is silent or quiet "
            f"(under {abs(TRIM_DB):g} dB of the track's loud parts), a quiet or beatless intro or tail"
        )

    tempo = _librosa_beats._tempo_of(times)
    if bpm_hint is not None:
        reported = _octave_of(tempo, float(bpm_hint))
        notes.append(
            "bpm_hint only chooses the octave of tempo_bpm here, because Beat This! has no tempo prior; "
            "the beats are as heard, and model='librosa' forces a grid at a tempo"
        )
    else:
        reported = _librosa_beats._fold(tempo, min_bpm, max_bpm)
        if abs(reported - tempo) > 1e-9:
            notes.append(
                f"the beats run at {tempo:.1f} BPM, so tempo_bpm is folded into {min_bpm:g} to {max_bpm:g}"
            )
    notes.extend(_edge_notes(y, sr, times, tempo))
    segments = _librosa_beats._tempo_segments(times)
    regularity = _librosa_beats._regularity(times)
    mean_strength = float(np.mean(strength))

    heard, counted = None, None
    if len(down_idx) >= 2:
        counted = int(round(float(np.median(np.diff(down_idx)))))
        heard = counted if 2 <= counted <= 12 else None
    # downbeats a beat apart (or over 12) are not bars: infer the metre from the downbeat curve
    broken = beats_per_bar is None and len(down_idx) >= 2 and heard is None
    inferred = _infer_metre(post["down_prob"]) if broken else None
    bpb = (
        beats_per_bar
        or heard
        or (inferred[0] if inferred else _librosa_beats.DEFAULT_BEATS_PER_BAR)
    )
    if beats_per_bar is not None and heard is not None and heard != beats_per_bar:
        notes.append(
            f"the model hears {heard} beats to the bar; bars were set to every {beats_per_bar}th "
            "beat as asked"
        )
    bar_idx = np.array([], dtype=int)
    dconf, dsource = 0.0, "none"
    if downbeat_at_s is not None and len(times) >= 2 * bpb:
        anchor = int(np.argmin(np.abs(times - float(downbeat_at_s))))
        bar_idx = np.arange(anchor % bpb, len(times), bpb)
        dconf, dsource = 1.0, "user"
        if abs(times[anchor] - float(downbeat_at_s)) > 60.0 / tempo / 2:
            notes.append("downbeat_at_s is more than half a beat from the nearest beat")
    elif downbeat_at_s is not None:
        notes.append("too few beats to place bars; downbeat_at_s ignored")
    elif beats_per_bar is not None and len(times) >= 2 * bpb:
        # the phase most downbeats share, not the first one (a pickup bar or a stray first peak)
        phase = Counter((down_idx % bpb).tolist()).most_common(1)[0][0] if len(down_idx) else 0
        bar_idx = np.arange(phase, len(times), bpb)
        dsource = "model" if len(down_idx) else "heuristic"
        if not len(down_idx):
            notes.append(
                "the model heard no downbeat, so bars start at the first beat; pin one with downbeat_at_s"
            )
        dconf = float(np.mean(down_str)) if len(down_idx) else 0.0
    elif broken:
        why = f"the model's downbeats are {counted} beat(s) apart on average, which is not a bar"
        if inferred and len(times) >= 2 * bpb:
            bar_idx = np.arange(inferred[1], len(times), bpb)
            dsource, dconf = "heuristic", 0.5 * inferred[2]
            notes.append(
                f"{why}, so bars were inferred as every {bpb}th beat from where its downbeat "
                "probability is highest; treat them as a suggestion, or pass beats_per_bar and "
                "downbeat_at_s"
            )
        else:
            notes.append(f"{why}, and no metre fits its downbeat curve; pass beats_per_bar")
    elif beats_per_bar is None and len(down_idx) >= 2:
        bar_idx = down_idx
        dsource = "model"
        dconf = float(np.mean(down_str))
    if len(bar_idx) == 0 and downbeat_at_s is None and dsource == "none":
        notes.append("the model found fewer than two bars, so no bar starts are reported")

    return {
        "tempo_bpm": round(reported, 2),
        "tempo_alternatives": {"half": round(reported / 2, 2), "double": round(reported * 2, 2)},
        "tempo_segments": [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}
            for s in segments
        ],
        "steady": len(segments) <= 1,
        "beats_s": [round(float(t), 4) for t in times],
        "beats_per_bar": bpb,
        "bar_starts_s": [round(float(times[i]), 4) for i in bar_idx],
        "downbeat_source": dsource,
        "downbeat_confidence": round(dconf, 3),
        "confidence": round(regularity * mean_strength, 3),
        "confidence_parts": {
            "regularity": round(regularity, 3),
            "beat_strength": round(mean_strength, 3),
        },
        "model": model_info(post["postprocessing"]),
        "notes": notes,
    }
