"""Voice-activity detection: which stretches of a WAV hold speech (L8-E-010).

An RMS gate asks "is this loud?"; a voice-activity model asks "is this speech?". The first
cannot separate a quiet room from a noisy one without calibration and is wrong when the bed is
loud (a fan, a crowd, music under a voice); the second follows the voice, not the level, so a
noisy bed does not hide the pauses. It is not level-blind: speech far below normal level (a
recording scaled down 40 dB found 2 s of 55 s) is scored as not-speech, which
``analysis/audio_cues`` reports when the transcript's word time says otherwise. Transcription
stays with the STT provider: this module only decides speech or not-speech.

Backend: Silero VAD (MIT) through the ``pysilero-vad`` wheel. The official ``silero-vad`` package
declares ``torch`` as a hard dependency even for its ONNX path (about 600 MB installed on macOS);
``pysilero-vad`` is a 2-5 MB wheel with the model inside, no other dependency and no download.

Install the optional extra: ``pip install 'cutmaster-ai[vad]'``. Nothing here imports the backend
until a probability is asked for, so the rest of the package and the offline tests never need it.

Layout: the post-processing (:func:`probs_to_spans`, :func:`silences_between`) is pure Python and
is what the tests drive with a fake probability track; :func:`speech_probabilities` is the only
function that touches the model; :func:`detect_speech` decodes a file and joins the two.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..errors import ResolveError
from . import proc

__all__ = [
    "MODEL_NAME",
    "SAMPLE_RATE",
    "WINDOW_S",
    "WINDOW_SAMPLES",
    "SpeechSpans",
    "VadUnavailable",
    "detect_speech",
    "params_signature",
    "probs_to_spans",
    "silences_between",
    "speech_probabilities",
    "vad_status",
]

SAMPLE_RATE = 16000
#: Silero v5+ scores fixed windows of 512 samples (32 ms at 16 kHz).
WINDOW_SAMPLES = 512
WINDOW_S = WINDOW_SAMPLES / SAMPLE_RATE
MODEL_NAME = "silero-vad (pysilero-vad)"

#: A window at or above this is speech; a speech run ends when it falls under ``NEG_THRESHOLD``
#: (the gap between them stops a probability hovering on 0.5 from shredding one phrase).
THRESHOLD = 0.5
NEG_THRESHOLD = 0.35
#: Speech runs shorter than this are clicks, coughs, a chair: dropped.
MIN_SPEECH_S = 0.15
#: A not-speech gap shorter than this is inside a phrase, not between two: the runs are joined.
MIN_GAP_S = 0.10
#: Each speech span is widened by this on both sides, so a cut never clips an onset or a release.
SPEECH_PAD_S = 0.06


class VadUnavailable(ResolveError):
    """The voice-activity backend is not installed or could not run."""

    code = "VAD_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[vad]' (pysilero-vad, a few MB, "
        "the Silero VAD model is inside the wheel; wheels exist for macOS on Apple silicon, "
        "Linux and Windows; on macOS with an Intel chip pip falls back to the source "
        "distribution, which needs a compiler and has not been tried here). Without it the "
        "silence logic uses the calibrated RMS gate."
    )


@dataclass(frozen=True)
class SpeechSpans:
    """What :func:`detect_speech` found. ``spans`` are ``[(start_s, end_s), ...]`` of speech."""

    spans: list[tuple[float, float]]
    duration_s: float
    window_s: float = WINDOW_S
    model: str = MODEL_NAME
    mean_probability: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["spans"] = [[round(a, 3), round(b, 3)] for a, b in self.spans]
        return d


def _backend_version() -> str:
    try:
        return importlib.metadata.version("pysilero-vad")
    except importlib.metadata.PackageNotFoundError:
        return "none"


def params_signature() -> str:
    """Everything that changes what a VAD run returns (cache keys carry it), the backend's
    version included: a new ``pysilero-vad`` can ship a new model."""
    return (
        f"{MODEL_NAME} {_backend_version()}|{THRESHOLD}|{NEG_THRESHOLD}|{MIN_SPEECH_S}|"
        f"{MIN_GAP_S}|{SPEECH_PAD_S}"
    )


def vad_status() -> dict:
    """``{available, missing, model}`` without importing the backend."""
    missing = [] if importlib.util.find_spec("pysilero_vad") else ["pysilero-vad"]
    return {"available": not missing, "missing": missing, "model": MODEL_NAME}


# ---------------------------------------------------------------------------
# Pure post-processing
# ---------------------------------------------------------------------------


def probs_to_spans(
    probs: Sequence[float],
    *,
    window_s: float = WINDOW_S,
    threshold: float = THRESHOLD,
    neg_threshold: float = NEG_THRESHOLD,
    min_speech_s: float = MIN_SPEECH_S,
    min_gap_s: float = MIN_GAP_S,
    pad_s: float = SPEECH_PAD_S,
    duration_s: float | None = None,
) -> list[tuple[float, float]]:
    """Speech spans ``[(start_s, end_s), ...]`` from a per-window speech probability track.

    Hysteresis: a run opens at a window ``>= threshold`` and closes at the first window
    ``< neg_threshold``. Runs separated by less than ``min_gap_s`` are joined, runs shorter than
    ``min_speech_s`` are dropped, then each span is widened by ``pad_s`` (clamped to
    ``[0, duration_s]``; spans that touch after padding are merged).
    """
    runs: list[list[float]] = []
    start: int | None = None
    for i, p in enumerate(probs):
        if start is None:
            if p >= threshold:
                start = i
        elif p < neg_threshold:
            runs.append([start * window_s, i * window_s])
            start = None
    if start is not None:
        runs.append([start * window_s, len(probs) * window_s])

    joined: list[list[float]] = []
    for r in runs:
        if joined and r[0] - joined[-1][1] < min_gap_s - 1e-9:
            joined[-1][1] = r[1]
        else:
            joined.append(r)
    kept = [r for r in joined if r[1] - r[0] >= min_speech_s - 1e-9]

    end_limit = duration_s if duration_s is not None else len(probs) * window_s
    padded: list[list[float]] = []
    for a, b in kept:
        a, b = max(0.0, a - pad_s), min(end_limit, b + pad_s)
        if padded and a <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], b)
        else:
            padded.append([a, b])
    return [(a, b) for a, b in padded]


def silences_between(
    speech: Sequence[tuple[float, float]],
    duration_s: float,
    *,
    min_duration_s: float = 0.3,
) -> list[tuple[float, float]]:
    """The complement of ``speech`` over ``[0, duration_s]``, spans of at least ``min_duration_s``."""
    out: list[tuple[float, float]] = []
    cursor = 0.0
    for a, b in sorted(speech):
        if a - cursor >= min_duration_s - 1e-6:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if duration_s - cursor >= min_duration_s - 1e-6:
        out.append((cursor, duration_s))
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def speech_probabilities(pcm16: bytes) -> list[float]:
    """Speech probability per 32 ms window of 16 kHz mono 16-bit little-endian PCM.

    A last partial window is zero-padded. Raises :class:`VadUnavailable` when the backend is
    missing or fails to load.
    """
    try:
        from pysilero_vad import SileroVoiceActivityDetector
    except ImportError as exc:
        raise VadUnavailable(f"pysilero-vad is not installed ({exc})") from exc
    try:
        detector = SileroVoiceActivityDetector()
    except Exception as exc:  # the native library failed to load on this platform
        raise VadUnavailable(f"the Silero VAD model could not be loaded ({exc})") from exc
    step = WINDOW_SAMPLES * 2
    if len(pcm16) % step:
        pcm16 = pcm16 + b"\x00" * (step - len(pcm16) % step)
    try:
        return [detector.process_chunk(pcm16[i : i + step]) for i in range(0, len(pcm16), step)]
    except Exception as exc:  # the native backend failed mid-run
        raise VadUnavailable(f"the Silero VAD model failed ({exc})") from exc


def _tail(text: str, limit: int = 200) -> str:
    """The end of ``text`` (an error is at the end) cut at a line start, never mid-path."""
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    nl = cut.find("\n")
    return cut[nl + 1 :].strip() if 0 <= nl < len(cut) - 1 else cut


def _read_pcm16(wav_path: Path) -> tuple[bytes, float]:
    """16 kHz mono 16-bit PCM of ``wav_path`` (decoded with ffmpeg unless it already is that)."""
    try:
        with wave.open(str(wav_path), "rb") as fh:
            if (fh.getframerate(), fh.getnchannels(), fh.getsampwidth()) == (SAMPLE_RATE, 1, 2):
                return fh.readframes(fh.getnframes()), fh.getnframes() / SAMPLE_RATE
    except (wave.Error, EOFError):
        pass  # not plain PCM WAV: ffmpeg decodes it
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise VadUnavailable("ffmpeg was not found; install it (brew install ffmpeg)")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "vad16k.wav"
        res = proc.safe_run(
            [ffmpeg, "-v", "error", "-y", "-i", str(wav_path), "-vn", "-ac", "1", "-ar",
             str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out)],
            timeout=300.0,
        )  # fmt: skip
        if not res.ok or not out.exists():
            raise VadUnavailable(
                f"ffmpeg could not decode {wav_path.name}: {_tail(res.stderr or res.error or '')}"
            )
        with wave.open(str(out), "rb") as fh:
            return fh.readframes(fh.getnframes()), fh.getnframes() / SAMPLE_RATE


def detect_speech(
    wav_path: Path,
    *,
    probabilities: Callable[[bytes], Sequence[float]] | None = None,
) -> SpeechSpans:
    """Speech spans of a WAV. ``probabilities`` replaces the model (the offline tests' fake)."""
    pcm, duration_s = _read_pcm16(Path(wav_path))
    if len(pcm) < 2:
        return SpeechSpans([], 0.0)
    probs = list((probabilities or speech_probabilities)(pcm))
    spans = probs_to_spans(probs, duration_s=duration_s)
    mean = sum(probs) / len(probs) if probs else 0.0
    return SpeechSpans(spans, duration_s, mean_probability=round(mean, 3))
