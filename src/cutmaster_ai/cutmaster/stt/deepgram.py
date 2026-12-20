"""Deepgram STT backend — Nova-3 with word-level timestamps + diarization.

Why Deepgram exists here: Gemini Flash-Lite truncates word-level output
past ~8-minute audio because the per-call output token budget caps at
~8k tokens. 9 000 words of verbose JSON doesn't fit. Deepgram's
streaming pre-recorded endpoint has no such cap — it returns the full
word array regardless of source length, and bundles speaker diarization
in the same response so we skip a whole reconciliation step on
interview-style content.

This module intentionally uses raw :mod:`httpx` instead of the
``deepgram-sdk`` package — one less optional dep, the REST surface is
tiny, and we already ship httpx via FastAPI's test client.

Configuration (env vars):

- ``DEEPGRAM_API_KEY`` — required.
- ``CUTMASTER_DEEPGRAM_MODEL`` — optional, defaults to ``"nova-3"``.
- ``CUTMASTER_DEEPGRAM_LANGUAGE`` — optional, defaults to ``"en"``.
- ``CUTMASTER_DEEPGRAM_DIARIZE_MODEL`` — optional, defaults to ``"v2"`` (``latest`` and ``v1``
  also exist). Pinned rather than ``latest`` so a vendor flip cannot change speaker labels
  under a cached run. Sent as ``diarize_model``; the deprecated ``diarize=true`` is never sent.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .base import TranscriptResponse, TranscriptWord
from .registry import ProviderUnavailable

log = logging.getLogger("cutmaster-ai.cutmaster.stt_deepgram")


DEFAULT_MODEL = os.environ.get("CUTMASTER_DEEPGRAM_MODEL", "nova-3")
DEFAULT_LANGUAGE = os.environ.get("CUTMASTER_DEEPGRAM_LANGUAGE", "en")
DEFAULT_DIARIZE_MODEL = "v2"
DIARIZE_MODELS = ("v1", "v2", "latest")
API_URL = "https://api.deepgram.com/v1/listen"
# Pre-recorded endpoints are compute-bound; 45-min interviews settle
# well under a minute in practice, but Deepgram occasionally queues —
# give the request room without hanging a run forever.
REQUEST_TIMEOUT_S = 300.0
#: HTTP statuses that mean "this engine cannot be used right now" rather than "this audio
#: failed": bad key, payment, forbidden, rate limit (5xx is handled with them).
_UNAVAILABLE_STATUS = frozenset({401, 402, 403, 429})


DIARIZE_MODEL_ENV = "CUTMASTER_DEEPGRAM_DIARIZE_MODEL"


def diarize_model_of(raw: str | None) -> str:
    """The diarizer for the env value ``raw`` (empty or None is the default); ``ValueError`` if unknown."""
    value = (raw or "").strip() or DEFAULT_DIARIZE_MODEL
    if value not in DIARIZE_MODELS:
        raise ValueError(
            f"{DIARIZE_MODEL_ENV} must be one of {', '.join(DIARIZE_MODELS)}, got {value!r}"
        )
    return value


def diarize_model() -> str:
    """The diarizer Deepgram is asked for (read at call time, so a cache key and a request agree)."""
    return diarize_model_of(os.environ.get(DIARIZE_MODEL_ENV))


def diarize_model_pinned() -> bool:
    """True when the user chose a diarize model explicitly (the env var is set)."""
    return bool(os.environ.get(DIARIZE_MODEL_ENV, "").strip())


def is_configured() -> bool:
    """``True`` when ``DEEPGRAM_API_KEY`` is set (SDK not required)."""
    return bool(os.environ.get("DEEPGRAM_API_KEY"))


def transcribe(
    audio_path: Path,
    model: str | None = None,
    *,
    language: str | None = None,
    diarize: bool = True,
    smart_format: bool = True,
    filler_words: bool = True,
) -> TranscriptResponse:
    """Deepgram-backed implementation of :func:`stt.transcribe_audio`."""
    api_key = os.environ.get("DEEPGRAM_API_KEY")
    if not api_key:
        raise ProviderUnavailable(
            "DEEPGRAM_API_KEY not set. Add it to the environment or a .env file."
        )

    import httpx  # deferred — kept out of module import for lightweight CLI use

    used_model = model or DEFAULT_MODEL
    used_language = language or DEFAULT_LANGUAGE
    log.info(
        "Sending %s to Deepgram (%s, lang=%s, diarize=%s)",
        audio_path.name,
        used_model,
        used_language,
        diarize,
    )

    params: dict[str, str] = {
        "model": used_model,
        "language": used_language,
        "punctuate": "true",
        "smart_format": "true" if smart_format else "false",
        # Without this Deepgram drops "um" and "uh" from the word list (none in 8,574 words of a
        # 47-minute run), so the scrubber's filler removal and the digest's filler candidates
        # never see them.
        "filler_words": "true" if filler_words else "false",
    }
    if diarize:
        # ``diarize`` is deprecated and Deepgram rejects a request that carries both.
        params["diarize_model"] = diarize_model()
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
    }

    with open(audio_path, "rb") as f:
        body = f.read()

    try:
        response = httpx.post(
            API_URL,
            params=params,
            headers=headers,
            content=body,
            timeout=REQUEST_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        raise ProviderUnavailable(f"Deepgram request failed: {exc}") from exc

    if response.status_code >= 400:
        # Deepgram returns JSON error bodies that are concise and user-
        # facing — surface the message verbatim.
        message = f"Deepgram {response.status_code}: {response.text.strip()[:500]}"
        if response.status_code in _UNAVAILABLE_STATUS or response.status_code >= 500:
            raise ProviderUnavailable(message)  # key rejected, out of credit, rate limited, down
        raise RuntimeError(message)

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Deepgram returned non-JSON: {exc}") from exc

    words = _map_deepgram_words(payload)
    if not words:
        raise RuntimeError(
            "Deepgram response carried no word-level timestamps; check the "
            "audio file and language setting."
        )
    return TranscriptResponse(words=words)


def _as_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _map_deepgram_words(payload: dict) -> list[TranscriptWord]:
    """Extract the first-channel alternative's word list into our schema.

    Deepgram payload shape (simplified)::

        {
          "results": {
            "channels": [
              {
                "alternatives": [
                  {
                    "words": [
                      {"word": "hi", "start": 0.1, "end": 0.4,
                       "punctuated_word": "Hi,", "speaker": 0, ...},
                      ...
                    ]
                  }
                ]
              }
            ]
          }
        }

    Notes:
    - Prefer ``punctuated_word`` when ``smart_format=true`` so casing /
      punctuation land on the stored transcript (the Director prompt
      renders these verbatim).
    - ``speaker_confidence`` (diarizer v2) is kept when present, else ``None``.
    - ``speaker`` is 0-indexed; we surface it as ``"S{n+1}"`` so rosters
      align with Gemini's ``S1`` / ``S2`` convention.
    """
    results = payload.get("results") or {}
    channels = results.get("channels") or []
    if not channels:
        return []

    alternatives = channels[0].get("alternatives") or []
    if not alternatives:
        return []

    raw_words = alternatives[0].get("words") or []
    out: list[TranscriptWord] = []
    for w in raw_words:
        spoken = w.get("punctuated_word") or w.get("word") or ""
        if not spoken:
            continue
        speaker = w.get("speaker")
        if speaker is None:
            speaker_id = "S1"
        else:
            try:
                speaker_id = f"S{int(speaker) + 1}"
            except (TypeError, ValueError):
                speaker_id = "S1"
        try:
            start = float(w["start"])
            end = float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        confidence = _as_float(w.get("confidence"))
        speaker_confidence = _as_float(w.get("speaker_confidence"))
        out.append(
            TranscriptWord(
                word=spoken,
                speaker_id=speaker_id,
                start_time=start,
                end_time=end,
                confidence=confidence,
                speaker_confidence=speaker_confidence,
            )
        )
    return out
