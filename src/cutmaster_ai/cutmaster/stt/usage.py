"""Speech-to-text usage recording (L8-E-023).

:func:`record_stt_usage` runs after every successful provider call in
``base.transcribe_audio``. It reports into the same meter and sink as the model calls
(``intelligence.llm.report_usage``), so whatever persists the Gemini usage (the panel's
``ai_usage`` table through ``llm.set_usage_sink``) receives this one too, and it keeps its own
running totals for a run summary.

The record passed to the sink::

    {"ts", "agent": "stt", "provider", "model", "tokens_in": 0, "tokens_out": 0, "images": 0,
     "scope": <budget_scope job id or None>,
     "units": {"kind": "stt", "audio_seconds", "bytes", "est_cost_usd", "words",
               "audio_seconds_source": "wav_header" | "last_word"}}

``units["est_cost_usd"]`` is None for a provider with no price row. A cached per-clip result
makes no provider call and records nothing.
"""

from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path
from typing import Any

from .pricing import stt_cost_usd

log = logging.getLogger("cutmaster-ai.cutmaster.stt.usage")

_lock = threading.Lock()
_totals: dict[str, Any] = {"calls": 0, "audio_seconds": 0.0, "bytes": 0, "est_cost_usd": 0.0}
_by_provider: dict[str, dict[str, Any]] = {}


def _audio_seconds(path: Path, words: list | None) -> tuple[float, str]:
    """Length of the audio sent: the WAV header when it is a WAV, else the last word's end."""
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            if rate > 0:
                return w.getnframes() / rate, "wav_header"
    except (wave.Error, EOFError, OSError):
        pass
    last = 0.0
    for word in words or []:
        end = getattr(word, "end_time", None)
        if end is None and isinstance(word, dict):
            end = word.get("end_time")
        try:
            last = max(last, float(end))
        except (TypeError, ValueError):
            continue
    return last, "last_word"


def record_stt_usage(
    provider: str, model: str | None, audio_path: Path, response: Any = None
) -> dict | None:
    """Record one finished transcription; returns the ``units`` dict, or None if recording failed.

    Never raises: a metering problem must not fail a transcript the user already paid for.
    """
    try:
        path = Path(audio_path)
        words = list(getattr(response, "words", None) or [])
        seconds, source = _audio_seconds(path, words)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        cost = stt_cost_usd(provider, model, seconds)
        units = {
            "kind": "stt",
            "audio_seconds": round(seconds, 3),
            "bytes": size,
            "est_cost_usd": cost,
            "words": len(words),
            "audio_seconds_source": source,
        }
        with _lock:
            for bucket in (_totals, _by_provider.setdefault(provider, _blank())):
                bucket["calls"] += 1
                bucket["audio_seconds"] += seconds
                bucket["bytes"] += size
                bucket["est_cost_usd"] += cost or 0.0
        from ...intelligence import llm  # lazy: the meter lives with the model calls

        llm.report_usage("stt", provider, model or "", units=units)
        log.info(
            "stt usage",
            extra={"stage": "stt", "provider": provider, "model": model, **units},
        )
        return units
    except Exception as exc:  # noqa: BLE001
        log.warning("stt usage not recorded: %s: %s", type(exc).__name__, exc)
        return None


def _blank() -> dict[str, Any]:
    return {"calls": 0, "audio_seconds": 0.0, "bytes": 0, "est_cost_usd": 0.0}


def stt_usage_snapshot() -> dict:
    """Totals for this process: ``{"total": {...}, "by_provider": {name: {...}}}`` (copies)."""
    with _lock:
        return {
            "total": dict(_totals),
            "by_provider": {p: dict(v) for p, v in _by_provider.items()},
        }


def reset_stt_usage() -> None:
    """Zero the totals (tests, or a panel that starts a new session)."""
    with _lock:
        _totals.update(_blank())
        _by_provider.clear()
