"""Speech-to-text — provider-pluggable dispatch over a shared schema.

v1 validated Gemini (``gemini-3.1-flash-lite``) with a Pydantic
``response_schema`` to kill shape ambiguity and string-vs-float timestamp
regressions on ~8-minute audio. Beyond ~8 min the model's output token
budget truncates per-word timestamps, which is why we've added Deepgram
Nova-3 as an alternative backend — no token caps, word-level timestamps
+ diarization in one pass, and pro-grade accuracy on long-form audio.

Provider selection (in order of precedence):

  1. The ``provider`` argument to :func:`transcribe_audio` (caller override).
  2. ``CUTMASTER_STT_PROVIDER`` env var.
  3. Default: ``"gemini"``.

Keeping the old ``transcribe_audio`` signature working is intentional —
existing callers (``pipeline._transcribe``, ``per_clip_stt._default_transcribe``)
don't need to learn about providers.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from pydantic import BaseModel, Field

log = logging.getLogger("cutmaster-ai.cutmaster.stt")


def _resolve_default_provider() -> str:
    """Pick the default STT provider.

    Order:
      1. ``CUTMASTER_STT_PROVIDER`` env var (explicit opt-in wins).
      2. Deepgram if ``DEEPGRAM_API_KEY`` is set — empirically gives
         better long-form transcripts than Gemini STT.
      3. Gemini as the universal fallback.
    """
    explicit = os.environ.get("CUTMASTER_STT_PROVIDER")
    if explicit:
        return explicit.lower()
    if os.environ.get("DEEPGRAM_API_KEY"):
        return "deepgram"
    return "gemini"


DEFAULT_PROVIDER = _resolve_default_provider()


# ---------------------------------------------------------------------------
# Shared schema — every provider lands here.
# ---------------------------------------------------------------------------


class TranscriptWord(BaseModel):
    word: str
    speaker_id: str = Field(default="S1")
    start_time: float
    end_time: float
    # Per-word confidence in the 0.0–1.0 range when the provider reports
    # it (Deepgram Nova-3 always does; Gemini STT does not surface a
    # usable per-word confidence so it stays ``None``). Downstream
    # validators gate cut boundaries on this field when present and
    # skip the check otherwise — graceful degradation for Gemini runs.
    confidence: float | None = Field(default=None)
    # How sure the diarizer is that ``speaker_id`` is right for this word (Deepgram diarize_model
    # v2 only). ``None`` for older cached transcripts and for providers that do not report it.
    speaker_confidence: float | None = Field(default=None)


class TranscriptResponse(BaseModel):
    words: list[TranscriptWord]


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def transcribe_audio(
    audio_path: Path,
    model: str | None = None,
    provider: str | None = None,
    language: str | None = None,
) -> TranscriptResponse:
    """Transcribe ``audio_path`` through the chosen provider.

    Args:
        audio_path: Path to a local audio file.
        model: Optional provider-specific model override. Each backend
            documents its own default.
        provider: Optional override. Falls back to ``CUTMASTER_STT_PROVIDER``
            env var, then to Gemini.
        language: Optional language code for providers that take one (Deepgram);
            others ignore it.

    Every successful call is recorded (provider, model, audio seconds, bytes, estimated
    cost) through :mod:`stt.usage`.

    Raises:
        FileNotFoundError: the audio file is missing.
        ValueError: unknown provider, or the provider is missing its API
            key / SDK (:class:`registry.ProviderUnavailable`, also a ``ValueError``).
        RuntimeError: the provider responded but the payload didn't match
            the ``TranscriptResponse`` schema.
    """
    from . import registry
    from .usage import record_stt_usage

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(str(audio_path))

    chosen = (provider or DEFAULT_PROVIDER).lower()
    spec = registry.get(chosen)
    response = spec.transcribe(audio_path, model, language)
    record_stt_usage(chosen, model or registry.default_model(chosen), audio_path, response)
    return response


def available_providers() -> dict[str, bool]:
    """Report which providers are configured. Surfaces in the UI / logs.

    Each provider self-reports through the registry (``stt.registry``), so no optional
    dependency is imported at module-load time. Return type: ``{name: configured}``;
    :func:`provider_info` carries the labels and reasons.
    """
    from . import registry

    return registry.available()


def provider_info() -> dict[str, dict]:
    """Per provider ``label``, ``available``, ``reason``, ``install_hint``, ``offline``."""
    from . import registry

    return registry.provider_info()
