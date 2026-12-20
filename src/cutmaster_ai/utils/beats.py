"""Tempo, beats and bar starts of a piece of music (L7-O-019).

Signal processing only: no model weights, nothing downloaded, nothing sent anywhere. The work is
done by librosa (ISC licence) on audio that ffmpeg decodes, so any file ffmpeg reads works.

What it does, and the choices that came out of measuring it on real music (docs/THIRD_PARTY.md):

* The onset envelope is taken from the percussive part of the signal (``librosa.effects.percussive``)
  at a hop of 128 samples (5.8 ms at 22.05 kHz). With librosa's defaults a 2 minute generated bed
  slipped half a beat for 40 s; on the percussive part it did not. A 256 sample hop quantised the
  tempo to about 1.2 per cent (120.2 BPM read for music that measures 121.0 by a fine comb search).
* Tempo is the median of eight-beat spans of the tracked beats, not librosa's own estimate, which is
  a bin of the autocorrelation. On four real tracks that hold one tempo it agrees with an
  independent comb search to 0.05 per cent; the fifth drifts between 94 and 97 BPM, so a window
  and the whole file differ by 1.6 per cent there (the L7-O-019 status in the lane file).
* The tempo estimate is folded into ``[min_bpm, max_bpm]`` before the final tracking pass, because a
  tracker may read double or half time. The alternatives are returned so the caller can see them.
* The beat times carry a fixed latency of the onset envelope (``LATENCY_S``), measured with impulse
  clicks, and are corrected for it.
* Eight trackers (two FFT sizes, mean and median flux, two tightness values) run on the same
  signal and the one the others agree with most is kept: one tracker slipped half a beat for
  20 s on a real bed in some settings and not others, and the majority does not.
* Downbeats are a heuristic: librosa has no downbeat tracker. The phase of the bar is chosen from
  beat-aligned accent and bar-to-bar change features, and ``downbeat_confidence`` says how clear the
  choice was. ``downbeat_at_s`` pins it when the caller knows one bar start. On the one real track
  with a known bar line (an approved loop) the heuristic was one beat off, so treat the phase as a
  suggestion; the beats and tempo are the dependable part.
* A tempo change is followed when it is clear: the tempo of overlapping 12 s windows is read
  from the onset envelope, and when two windows in a row sit 6 per cent from the run before them
  the beats are tracked again with a per-frame tempo curve (librosa takes one) and kept if more
  beats then sit on onsets. Measured on a 100 BPM then 130 BPM click track (30 s each) the two
  halves come out at 99.99 and 130.01 BPM with every beat on its click; the place of a change is
  only known to a few seconds before the first beat of the new tempo. When the windows disagree
  but one tempo explains the onsets as well, the result says so in ``notes``. A tempo change
  that is not clear (a short one, a gradual ritardando) is not followed: analyse each part with
  ``bpm_hint`` and a window. ``tempo_segments`` reports where the tempo moved.
* Leading and trailing beats are kept only from the first (to the last) run of eight beats in a
  row with real onsets under them: the tracker beats on through a pad or a bare tail, and
  librosa's own trim took sixty real beats off a quiet-intro track. A quiet or beatless intro
  therefore gets no beats, and ``notes`` says when the first or last beat is far from where the
  audio starts or stops. ``confidence`` scores the beats found, so it can be high with beats
  missing: read those notes before trusting the ends.
* A last (or first) beat that the tracker put on a weak frame is moved to the onset it belongs
  to, or a missing one is added, where the median interval lands on a clear onset.
* ``playback_offset`` reports how much later Resolve plays an MP3 that carries LAME encoder
  delay than ffmpeg decodes it (``start_time + 1152 / sample_rate``, 47.02 ms at 48 kHz, 51.18
  ms at 44.1 kHz; measured by rendering audio from Resolve, 47.06 and 51.2 ms). The analysis
  window moves by it for timeline items and clips and the result reports it. WAV, AAC and MP3
  without the header need none.

This is the librosa engine (``model="librosa"``): since L7 swaps #2 the default is Beat This!
(``utils/beat_this.py``), which has real downbeats and imports ``_tempo_of``, ``_tempo_segments`` and
``_regularity`` from here. madmom (BSD code, CC BY-NC-SA models, release 0.16.1 does not import on
Python 3.12) is only an optional DBN postprocessing of Beat This!'s output, never loaded by this module.

``numpy`` and ``librosa`` are imported on first use: ``pip install 'cutmaster-ai[beats]'``.
``require()`` checks the packages before any audio is decoded.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import tempfile
from pathlib import Path

from ..errors import InvalidAddress, ResolveError
from . import proc
from .lazy_numpy import np

__all__ = [
    "BeatsUnavailable",
    "cold_start_s",
    "require_decode",
    "machine_scale",
    "LATENCY_S",
    "LIBRARY",
    "analyse",
    "decode_mono",
    "require",
    "library_status",
    "playback_offset",
]

SAMPLE_RATE = 22050
HOP = 128
N_FFT = 1024

#: Seconds the onset envelope's peak sits after an impulse click (hop 128, n_fft 1024): measured at
#: 8.5 to 8.8 ms on clicks at 80 to 140 BPM, standard deviation 1.7 ms. Subtracted from every beat.
LATENCY_S = 0.0086
#: The same for each ``n_fft`` the candidate tracks use (hop 128; clicks at 80 to 140 BPM).
LATENCY_BY_NFFT = {1024: LATENCY_S, 2048: 0.0127}
NFFTS = (1024, 2048)
#: Beats of two tracks that are this close are the same beat.
AGREE_S = 0.05

DEFAULT_BEATS_PER_BAR = 4
DEFAULT_MIN_BPM = 70.0
DEFAULT_MAX_BPM = 160.0
#: librosa's dynamic programme penalises a beat interval that differs from the tempo's by
#: ``tightness * log(ratio)^2``. 100 follows steady music best; a tempo change needs less.
TIGHT = 100
LOOSE = 40
#: A pass whose intervals are this regular is kept without trying the looser pass.
REGULAR_ENOUGH = 0.9
#: The fraction of beat intervals within this of the local median counts as regular.
_REGULAR_TOL = 0.12
_SPAN = 8
MP3_FRAME_SAMPLES = 1152
MP3_HEADER_MIN_S = 0.0005
MOVING_GAIN = 0.15
TRIM_RUN = 8
TRIM_FLOOR = 0.3
WIN_S = 12.0
STRIDE_S = 3.0
#: Windows whose tempo is this far from the run before them (two in a row) are a tempo change.
CHANGE_TOL = 0.06
_SEGMENT_SHIFT = 0.06
_SEGMENT_RUN = 4

#: The cores of the machine the register's speeds were measured on (an Apple M4 Pro).
MEASURED_ON_CORES = 12
#: librosa's numba code compiles on the first analysis after an install (measured about 25 s).
COLD_COMPILE_S = 25.0
_WARM = False


def _cpu_count() -> int:
    return os.cpu_count() or 1


def machine_scale(floor: float) -> float:
    """How much of the measured speed this machine is expected to have: its cores over the
    measuring machine's, at most 1, at least ``floor``. A rough guess, only for refusing a run
    that would not finish in time."""
    return max(floor, min(1.0, _cpu_count() / MEASURED_ON_CORES))


def cold_start_s() -> float:
    """Seconds the first librosa analysis adds while numba compiles: 0 once this process has run
    one or when numba's cache files (``*.nbi``) are on disk, else ``COLD_COMPILE_S``."""
    if _WARM:
        return 0.0
    spec = importlib.util.find_spec("librosa")
    roots = list(spec.submodule_search_locations or []) if spec else []
    if os.environ.get("NUMBA_CACHE_DIR"):
        roots.append(os.environ["NUMBA_CACHE_DIR"])
    for root in roots:
        with contextlib.suppress(OSError):
            if next(Path(root).rglob("*.nbi"), None) is not None:
                return 0.0
    return COLD_COMPILE_S


LIBRARY = {
    "name": "librosa",
    "licence": "ISC",
    "models": "none (signal processing; no weights, no download)",
    "downbeats": "heuristic over librosa features (librosa has no downbeat tracker)",
}


class BeatsUnavailable(ResolveError):
    """librosa (or numpy) is not installed, so beats cannot be detected."""

    code = "BEATS_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[beats]' (librosa, ISC licence). "
        "Nothing downloads at run time."
    )


def library_status() -> dict:
    """Whether librosa is importable, and its version when it is (does not import it)."""
    have = importlib.util.find_spec("librosa") is not None
    out = dict(LIBRARY)
    out["available"] = have
    if have:
        with contextlib.suppress(Exception):
            from importlib.metadata import version

            out["version"] = version("librosa")
    return out


def require_decode() -> None:
    """Raise ``BeatsUnavailable`` unless numpy and soundfile (what the ffmpeg decode reads with) exist."""
    missing = [name for name in ("numpy", "soundfile") if importlib.util.find_spec(name) is None]
    if missing:
        raise BeatsUnavailable(f"{', '.join(missing)} not installed")


def require() -> None:
    """Raise ``BeatsUnavailable`` (with the install hint) unless librosa, soundfile and numpy exist.

    Called before anything is decoded, so a missing extra costs nothing.
    """
    missing = [
        name for name in ("numpy", "librosa", "soundfile") if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise BeatsUnavailable(f"{', '.join(missing)} not installed")


def _librosa():
    try:
        return importlib.import_module("librosa")
    except ImportError as exc:
        raise BeatsUnavailable(f"librosa could not be imported: {exc}") from exc


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------


def decode_mono(
    path: str, start_s: float = 0.0, duration_s: float | None = None, sr: int = SAMPLE_RATE
):
    """Mono float32 samples of ``[start_s, start_s + duration_s)`` of ``path``, through ffmpeg.

    A window that starts past the end of the file, or a file with no audio, raises.
    """
    if start_s < 0 or (duration_s is not None and duration_s <= 0):
        raise InvalidAddress("the window must start at 0 or later and have a positive length")
    require_decode()  # librosa is not needed to decode: the Beat This! engine runs without it
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise BeatsUnavailable("ffmpeg was not found on PATH; it decodes the audio")
    msg = proc.option_like_path_error(path)
    if msg:
        raise InvalidAddress(msg)
    args = ["-y", "-loglevel", "error"]
    if start_s:
        args += ["-ss", f"{start_s:.6f}"]
    if duration_s:
        args += ["-t", f"{duration_s:.6f}"]
    with tempfile.TemporaryDirectory(prefix="cm-beats-") as tmp:
        wav = os.path.join(tmp, "audio.wav")
        args += ["-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_f32le", wav]
        res = proc.safe_run(proc.ffmpeg_cmd(*args), timeout=proc.timeout_for(duration_s, floor=120))
        if not res.ok or not os.path.isfile(wav):
            raise InvalidAddress(
                f"ffmpeg could not decode audio from {os.path.basename(path)}: "
                f"{(res.stderr or res.error or '').strip()[-300:]}"
            )
        import soundfile  # a librosa dependency

        samples, _ = soundfile.read(wav, dtype="float32")
    if len(samples) < sr:
        raise InvalidAddress(
            f"fewer than one second of audio at {start_s:g} s in {os.path.basename(path)}"
        )
    return samples


def playback_offset(path: str) -> dict:
    """How much later Resolve plays an MP3 than ffmpeg decodes it: ``{offset_s, codec, note}``.

    An MP3 written by LAME carries its encoder delay in a header (ffprobe shows it as a stream
    start time of 1105 samples, 23.0 ms at 48 kHz, 25.1 ms at 44.1 kHz). ffmpeg drops those
    samples. Measured by rendering audio from Resolve 21.2.1.7 and comparing with the decode
    (two files, 48 kHz and 44.1 kHz): Resolve keeps them and adds one more 1152 sample frame, so
    the same sound is ``start_time + 1152 / sample_rate`` later (47.06 ms measured against 47.02
    ms from the rule at 48 kHz, 51.2 against 51.18 at 44.1 kHz). MP3s with no header (start time
    0), AAC and WAV matched to 0.02 ms and get no offset. Any other case reads 0 with a note.
    """
    out = {"offset_s": 0.0, "codec": None, "note": None}
    ffprobe = proc.which_tool("ffprobe")
    if not ffprobe or proc.option_like_path_error(path):
        return out
    res = proc.safe_run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,start_time,sample_rate",
            "-of",
            "json",
            path,
        ],
        timeout=60,
    )
    if not res.ok:
        return out
    import json

    try:
        stream = (json.loads(res.stdout).get("streams") or [{}])[0]
        codec = stream.get("codec_name")
        start = float(stream.get("start_time") or 0.0)
        rate = float(stream.get("sample_rate") or 0.0)
    except (ValueError, TypeError, IndexError):
        return out
    out["codec"] = codec
    if codec == "mp3" and start > MP3_HEADER_MIN_S and rate > 0:
        out["offset_s"] = start + MP3_FRAME_SAMPLES / rate
        out["note"] = (
            f"this MP3 carries encoder delay (start {start * 1000:.1f} ms): Resolve plays it "
            f"{out['offset_s'] * 1000:.1f} ms later than ffmpeg decodes it, and the beats of a "
            "timeline item or clip include that; a WAV or AAC copy has no such offset"
        )
    return out


# ---------------------------------------------------------------------------
# Beat tracking
# ---------------------------------------------------------------------------


def _fold(bpm: float, lo: float, hi: float) -> float:
    while bpm > hi:
        bpm /= 2.0
    while bpm < lo:
        bpm *= 2.0
    return bpm


def _track(lib, env, sr: int, bpm, tightness: int):
    """librosa's tracker without its own trim (see ``_trim_edges``); ``bpm`` may be a per-frame curve."""
    tempo, frames = lib.beat.beat_track(
        onset_envelope=env, sr=sr, hop_length=HOP, tightness=tightness, bpm=bpm, trim=False
    )
    return float(np.atleast_1d(tempo)[0]), _repair_tail(
        env, _trim_edges(env, np.asarray(frames, dtype=int))
    )


def _strength(env, frames):
    """The onset envelope's peak within two frames of each beat."""
    return np.array([env[max(0, f - 2) : f + 3].max() for f in frames])


def _trim_edges(env, frames):
    """Drop leading and trailing beats the tracker placed on nothing (silence, a pad, a bare tail).

    The tracker keeps beating at the tempo through an intro or outro with no drums, so a track
    that starts with a pad gets beats from 0 s. A beat run counts as music from the first (to
    the last) point where eight beats in a row have an onset at least 0.3 of the median beat's.
    librosa's own trim compares each edge beat with the rms of the whole track instead, and took
    sixty real beats off a 284 s track (the first beat at 66 s where the drums start near 33 s).
    """
    if len(frames) < 2 * TRIM_RUN:
        return frames
    s = _strength(env, frames)
    ok = s >= TRIM_FLOOR * float(np.median(s))
    runs = np.array([ok[i : i + TRIM_RUN].all() for i in range(len(ok) - TRIM_RUN + 1)])
    if not runs.any():
        return frames
    first = int(np.argmax(runs))
    last = len(runs) - int(np.argmax(runs[::-1])) - 1 + TRIM_RUN
    return frames[first:last]


def _repair_tail(env, frames):
    """Put the first and last beats on the onsets they belong to.

    The tracker's last beat can land on a weak frame well before the last click (106 ms early
    on a 60 s click file whose last click is 0.28 s from the end), and the trim above can then
    take that stray beat off and leave the real last click without one. For each end: a beat
    whose interval differs from the median by over 15 per cent moves to the onset peak where the
    median interval puts it (or goes, when there is none), and a beat is added after the last
    (before the first) where the median interval lands on a clear onset.
    """
    if len(frames) < 6:
        return frames
    frames = np.asarray(frames).copy()
    period = float(np.median(np.diff(frames)))
    reach = max(2, int(0.2 * period))
    floor = 0.3 * float(np.median(_strength(env, frames)))

    def peak_near(target):
        a, b = max(0, target - reach), min(len(env), target + reach + 1)
        if b <= a:
            return None
        peak = a + int(np.argmax(env[a:b]))
        return peak if env[peak] >= floor else None

    def fix(prev, cur, step):
        if abs(abs(cur - prev) - period) <= 0.15 * period:
            return cur
        return peak_near(int(round(prev + step * period)))

    last = fix(int(frames[-2]), int(frames[-1]), 1)
    frames = frames[:-1] if last is None else np.append(frames[:-1], last)
    first = fix(int(frames[1]), int(frames[0]), -1)
    frames = frames[1:] if first is None else np.insert(frames[1:], 0, first)
    for _ in range(4):
        nxt = peak_near(int(round(frames[-1] + period)))
        if nxt is None or nxt - frames[-1] < 0.85 * period:
            break
        frames = np.append(frames, nxt)
    for _ in range(4):
        prv = peak_near(int(round(frames[0] - period)))
        if prv is None or frames[0] - prv < 0.85 * period:
            break
        frames = np.insert(frames, 0, prv)
    return frames


def _frames_to_s(frames, sr: int):
    return np.asarray(frames, dtype=float) * HOP / sr


def _candidates(lib, yp, sr: int, bpm: float, tightnesses) -> list[dict]:
    """Beat tracks of one signal under several envelope settings (same tempo, same octave)."""
    out = []
    for nfft in NFFTS:
        for agg in (np.mean, np.median):
            env = lib.onset.onset_strength(y=yp, sr=sr, hop_length=HOP, n_fft=nfft, aggregate=agg)
            for tight in tightnesses:
                _, frames = _track(lib, env, sr, bpm, tight)
                if len(frames) >= 4:
                    times = np.maximum(_frames_to_s(frames, sr) - LATENCY_BY_NFFT[nfft], 0.0)
                    out.append({"env": env, "frames": frames, "times": times, "nfft": nfft})
    return out


def _agree(a, b) -> float:
    """Share of the beats in ``a`` that have a beat of ``b`` within ``AGREE_S``."""
    idx = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    near = np.minimum(np.abs(a - b[idx - 1]), np.abs(a - b[idx]))
    return float(np.mean(near < AGREE_S))


def _medoid(cands: list[dict]) -> dict:
    """The track the others agree with most. A tracker can lock onto the off-beat for twenty
    seconds (measured on a generated bed: a 0.3 s slip over beats 90 to 120 in some settings and
    not in others); a slip is rarely shared by most of the settings, so the majority wins."""
    if len(cands) == 1:
        return cands[0]
    scores = [sum(_agree(c["times"], o["times"]) for o in cands if o is not c) for c in cands]
    return cands[int(np.argmax(scores))]


def _local_tempos(lib, env, sr: int, ref_bpm: float, lo: float, hi: float):
    """Tempo of overlapping 12 s windows (every 3 s): ``(centre frames, bpm)``.

    Autocorrelation of the onset envelope, scored at the lag and twice the lag, within
    ``[lo, hi]`` and leaning (a log-normal prior, 0.35 octave) towards ``ref_bpm`` so the
    octave does not jump about. Needs about 20 s of audio; shorter gives empty arrays.
    """
    rate = sr / HOP
    width, stride = int(WIN_S * rate), int(STRIDE_S * rate)
    centres, bpms = [], []
    if len(env) < int(20 * rate):
        return np.array([]), np.array([])
    lags = np.arange(int(rate * 60 / hi), int(rate * 60 / lo) + 1)
    freq = rate * 60 / lags
    prior = np.exp(-0.5 * (np.log2(freq / ref_bpm) / 0.35) ** 2)
    for a in range(0, len(env) - width + 1, stride):
        seg = env[a : a + width] - env[a : a + width].mean()
        if float(seg.std()) < 1e-6:
            continue
        ac = lib.autocorrelate(seg, max_size=int(rate * 60 / lo * 2) + 2)
        ac = ac / ac[0]
        score = np.array([ac[k] + 0.5 * ac[min(2 * k, len(ac) - 1)] for k in lags]) * prior
        k = int(np.argmax(score))
        lag = float(lags[k])
        if 0 < k < len(lags) - 1:
            y0, y1, y2 = score[k - 1], score[k], score[k + 1]
            denom = y0 - 2 * y1 + y2
            lag += 0.5 * (y0 - y2) / denom if denom else 0.0
        centres.append(a + width // 2)
        bpms.append(rate * 60 / lag)
    return np.array(centres), np.array(bpms)


def _tempo_moves(bpms) -> bool:
    """True when two windows in a row sit more than 6 per cent from the run before them."""
    if len(bpms) < 4:
        return False
    ref = float(np.median(bpms[:2]))
    run = 0
    for i in range(2, len(bpms)):
        if abs(bpms[i] / ref - 1.0) > CHANGE_TOL:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
            ref = float(np.median(bpms[max(0, i - 2) : i + 1]))
    return False


def _support(env, frames) -> float:
    """Share of beats that sit on an onset peak (a local maximum of the envelope that is not small)."""
    if len(frames) == 0:
        return 0.0
    floor = 0.25 * float(np.percentile(env, 95))
    hits = 0
    for f in frames:
        a, b = max(0, f - 3), min(len(env), f + 4)
        if env[a:b].max() >= floor and int(np.argmax(env[a:b])) + a in range(f - 3, f + 4):
            hits += 1
    return hits / len(frames)


def _regularity(times) -> float:
    """Share of beat intervals within ``_REGULAR_TOL`` of the median of their neighbours."""
    if len(times) < 4:
        return 0.0
    iv = np.diff(times)
    half = 4
    ok = 0
    for i in range(len(iv)):
        local = np.median(iv[max(0, i - half) : i + half + 1])
        if abs(iv[i] / local - 1.0) <= _REGULAR_TOL:
            ok += 1
    return ok / len(iv)


def _tempo_of(times) -> float:
    """BPM from the median of eight-beat spans (the median of single intervals is a frame count)."""
    if len(times) < 2:
        return 0.0
    k = _SPAN if len(times) > _SPAN * 3 else 1
    spans = (times[k:] - times[:-k]) / k
    return float(60.0 / np.median(spans))


def _tempo_segments(times) -> list[dict]:
    """Runs of beats at one tempo: a new run starts after four beats off the run's by 6 per cent."""
    if len(times) < 2:
        return []
    iv = np.diff(times)
    if len(iv) >= 5:
        pad = np.pad(iv, 2, mode="edge")
        smooth = np.array([np.median(pad[i : i + 5]) for i in range(len(iv))])
    else:
        smooth = iv
    bounds = [0]
    ref = float(np.median(smooth[: max(4, _SEGMENT_RUN)]))
    run = 0
    for i in range(len(smooth)):
        if abs(smooth[i] / ref - 1.0) > _SEGMENT_SHIFT:
            run += 1
            if run >= _SEGMENT_RUN:
                cut = i - run + 1
                bounds.append(cut)
                ref = float(np.median(smooth[cut : i + 1]))
                run = 0
        else:
            run = 0
    bounds.append(len(times) - 1)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        if b <= a:
            continue
        out.append(
            {
                "start_s": float(times[a]),
                "end_s": float(times[b]),
                "bpm": _tempo_of(times[a : b + 1]),
                "beats": int(b - a + 1),
            }
        )
    return out


def _clarity(env, frames) -> float:
    """0 to 1: how much stronger the onset envelope is on the beats than on average."""
    if len(frames) == 0 or float(np.mean(env)) <= 1e-9:
        return 0.0
    f = np.clip(frames, 1, len(env) - 2)
    on = float(np.mean([env[max(0, i - 1) : i + 2].max() for i in f]))
    ratio = on / float(np.mean(env))
    return float(min(1.0, max(0.0, 1.0 - np.exp(-(ratio - 1.0)))))


# ---------------------------------------------------------------------------
# Downbeats
# ---------------------------------------------------------------------------


def _z(x):
    x = np.asarray(x, dtype=float)
    s = float(x.std())
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)


def _phase_features(lib, y, sr: int, times, bars: int):
    """Per-beat z-scored features: bass accent, onset accent, bar-to-bar mel and chroma change."""
    n = len(times)
    spec = np.abs(lib.stft(y, n_fft=2048, hop_length=HOP))
    freqs = lib.fft_frequencies(sr=sr, n_fft=2048)
    last = spec.shape[1] - 1
    idx = np.clip(np.round(times * sr / HOP).astype(int), 0, last)
    bass = spec[(freqs > 30) & (freqs < 150)].sum(axis=0)
    onset = lib.onset.onset_strength(y=y, sr=sr, hop_length=HOP, n_fft=N_FFT)

    def near(v, w=3):
        return np.array([v[max(0, i - w) : min(len(v), i + w + 1)].max() for i in idx])

    edges = np.concatenate([idx, [last + 1]])
    power = spec**2
    mel = lib.power_to_db(lib.feature.melspectrogram(S=power, sr=sr, n_mels=40))
    chroma = lib.feature.chroma_stft(S=power, sr=sr)

    def sync(f):
        return np.stack(
            [f[:, edges[i] : max(edges[i + 1], edges[i] + 1)].mean(axis=1) for i in range(n)],
            axis=1,
        )

    def change(f):
        out = np.zeros(n)
        for i in range(bars, n - bars):
            out[i] = np.linalg.norm(
                f[:, i - bars : i].mean(axis=1) - f[:, i : i + bars].mean(axis=1)
            )
        return out

    return [_z(near(bass)), _z(near(onset)), _z(change(sync(mel))), _z(change(sync(chroma)))]


def _downbeat_phase(lib, y, sr: int, times, bars: int):
    """``(phase, confidence)``: which beat index modulo ``bars`` starts a bar, and how clear it was."""
    total = np.zeros(bars)
    for feat in _phase_features(lib, y, sr, times, bars):
        total += np.array([feat[p::bars].mean() for p in range(bars)])
    order = np.argsort(-total)
    best, second, worst = total[order[0]], total[order[1]], total[order[-1]]
    spread = best - worst
    conf = 0.0 if spread <= 1e-9 else float((best - second) / spread)
    return int(order[0]), conf


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def analyse(
    y,
    sr: int = SAMPLE_RATE,
    *,
    beats_per_bar: int = DEFAULT_BEATS_PER_BAR,
    bpm_hint: float | None = None,
    min_bpm: float = DEFAULT_MIN_BPM,
    max_bpm: float = DEFAULT_MAX_BPM,
    downbeat_at_s: float | None = None,
    percussive: bool = True,
) -> dict:
    """Tempo, beats and bars of mono samples ``y``. Times are seconds from the first sample.

    Returns ``tempo_bpm``, ``tempo_alternatives``, ``tempo_segments``, ``steady``,
    ``beats_s``, ``bar_starts_s`` (empty when fewer than two bars of beats),
    ``downbeat_confidence``, ``downbeat_source`` and ``confidence`` with its parts. Raises
    ``InvalidAddress`` for a bad argument and ``BeatsUnavailable`` when librosa is missing.
    """
    if not 2 <= beats_per_bar <= 12:
        raise InvalidAddress("beats_per_bar must be between 2 and 12")
    if min_bpm <= 0 or max_bpm < min_bpm * 1.5:
        raise InvalidAddress("min_bpm must be positive and max_bpm at least 1.5 times min_bpm")
    if bpm_hint is not None and not 20 <= float(bpm_hint) <= 400:
        raise InvalidAddress("bpm_hint must be between 20 and 400")
    lib = _librosa()
    y = np.asarray(y, dtype="float32")
    if len(y) < 2 * sr:
        raise InvalidAddress("need at least two seconds of audio to find a beat")
    if float(np.abs(y).max()) < 1e-4:
        return _empty(beats_per_bar, "the audio is silent")
    yp = lib.effects.percussive(y, margin=3.0) if percussive else y
    env0 = lib.onset.onset_strength(y=yp, sr=sr, hop_length=HOP, n_fft=N_FFT)

    tempo0, _ = _track(lib, env0, sr, float(bpm_hint) if bpm_hint else None, TIGHT)
    notes: list[str] = []
    start_bpm = float(bpm_hint) if bpm_hint else tempo0
    if bpm_hint is None and not min_bpm <= tempo0 <= max_bpm:
        start_bpm = _fold(tempo0, min_bpm, max_bpm)
        notes.append(
            f"the tracker read {tempo0:.1f} BPM, outside {min_bpm:g} to {max_bpm:g}: "
            f"folded to {start_bpm:.1f}"
        )
    cands = _candidates(lib, yp, sr, start_bpm, (TIGHT, 2 * TIGHT))
    if not cands:
        return _empty(beats_per_bar, "fewer than four beats were found")
    best = _medoid(cands)
    reg = _regularity(best["times"])
    if reg < REGULAR_ENOUGH:
        loose = _candidates(lib, yp, sr, start_bpm, (LOOSE,))
        if loose:
            alt = _medoid(loose)
            reg1 = _regularity(alt["times"])
            if reg1 > reg + 0.03:
                best, reg = alt, reg1
                notes.append("the tempo moves: kept the looser tracking pass (more regular beats)")
    if bpm_hint is None:
        centres, local = _local_tempos(lib, env0, sr, start_bpm, min_bpm, max_bpm)
        if _tempo_moves(local):
            curve = np.interp(np.arange(len(env0)), centres, local)
            span = f"{float(np.min(local)):.0f} to {float(np.max(local)):.0f} BPM"
            moving = _candidates(lib, yp, sr, curve, (TIGHT,))
            mbest = _medoid(moving) if moving else None
            # beats that sit on an onset: a tracker that follows only one tempo gets fewer
            # (the other half is off the onsets, or trimmed away as having no beat)
            gain = 0.0
            if mbest:
                ours = _support(best["env"], best["frames"]) * len(best["frames"])
                theirs = _support(mbest["env"], mbest["frames"]) * len(mbest["frames"])
                gain = theirs / ours - 1.0 if ours else 1.0
            if mbest and gain >= MOVING_GAIN:
                best, reg = mbest, _regularity(mbest["times"])
                notes.append(
                    f"the tempo changes ({span} in 12 s windows): the beats follow a tempo curve; "
                    "the place of each change is approximate (to a few seconds before the first "
                    "beat there), so check them, or analyse each part with bpm_hint and a window"
                )
            elif mbest and _agree(best["times"], mbest["times"]) < 0.9:
                notes.append(
                    f"the local tempo seems to move ({span} in 12 s windows) but one tempo fits "
                    "the onsets about as well, so the beats were not re-tracked: if the music "
                    "does change tempo, analyse each part with bpm_hint and a window"
                )
    times = best["times"]
    tempo = _tempo_of(times)
    segments = _tempo_segments(times)
    clarity = _clarity(best["env"], best["frames"])
    confidence = round(reg * clarity, 3)
    notes.extend(_edge_notes(lib, y, sr, times, tempo))

    bar_starts: list[float] = []
    dconf = 0.0
    dsource = "none"
    if len(times) >= 2 * beats_per_bar:
        if downbeat_at_s is not None:
            anchor = int(np.argmin(np.abs(times - float(downbeat_at_s))))
            phase, dconf, dsource = anchor % beats_per_bar, 1.0, "user"
            if abs(times[anchor] - float(downbeat_at_s)) > 60.0 / tempo / 2:
                notes.append("downbeat_at_s is more than half a beat from the nearest beat")
        else:
            phase, dconf = _downbeat_phase(
                lib, y, sr, times + LATENCY_BY_NFFT[best["nfft"]], beats_per_bar
            )
            dsource = "heuristic"
        bar_starts = [float(t) for t in times[phase::beats_per_bar]]
    elif downbeat_at_s is not None:
        notes.append("too few beats to place bars; downbeat_at_s ignored")

    global _WARM
    _WARM = True
    return {
        "tempo_bpm": round(tempo, 2),
        "tempo_alternatives": {"half": round(tempo / 2, 2), "double": round(tempo * 2, 2)},
        "tempo_segments": [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}
            for s in segments
        ],
        "steady": len(segments) <= 1,
        "beats_s": [round(float(t), 4) for t in times],
        "beats_per_bar": beats_per_bar,
        "bar_starts_s": [round(t, 4) for t in bar_starts],
        "downbeat_source": dsource,
        "downbeat_confidence": round(dconf, 3),
        "confidence": confidence,
        "confidence_parts": {"regularity": round(reg, 3), "beat_clarity": round(clarity, 3)},
        "notes": notes,
    }


def _edge_notes(lib, y, sr: int, times, tempo: float) -> list[str]:
    """Say so when the first or last beat is far from where the audio starts or stops.

    ``confidence`` measures the beats found, not the beats missing: a quiet or beatless intro, or
    a tracker that skipped the start, leaves the first beat late and the score high.
    """
    rms = lib.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    active = np.flatnonzero(rms >= 0.01 * float(np.percentile(rms, 95)))
    if len(active) == 0 or len(times) == 0:
        return []
    start, end = active[0] * 512 / sr, (active[-1] + 1) * 512 / sr
    slack = max(3.0, 4 * 60.0 / tempo)
    tail_slack = max(4.0, 4 * 60.0 / tempo)
    out = []
    if times[0] - start > slack:
        out.append(
            f"the first beat is at {times[0]:.1f} s but the audio is active from {start:.1f} s: "
            "a quiet or beatless intro, or missing beats; check the first beats by ear"
        )
    if end - times[-1] > tail_slack:
        out.append(
            f"the last beat is at {times[-1]:.1f} s but the audio is active until {end:.1f} s: "
            "a tail without beats, or missing beats; check the last beats by ear"
        )
    return out


def _empty(beats_per_bar: int, why: str) -> dict:
    return {
        "tempo_bpm": None,
        "tempo_alternatives": {},
        "tempo_segments": [],
        "steady": None,
        "beats_s": [],
        "beats_per_bar": beats_per_bar,
        "bar_starts_s": [],
        "downbeat_source": "none",
        "downbeat_confidence": 0.0,
        "confidence": 0.0,
        "confidence_parts": {"regularity": 0.0, "beat_clarity": 0.0},
        "notes": [why],
    }
