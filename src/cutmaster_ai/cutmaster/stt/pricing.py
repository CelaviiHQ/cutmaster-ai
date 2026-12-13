"""What speech-to-text costs, in one place (L8-E-023).

Deepgram bills by audio length, so the figure is exact for it. Gemini bills tokens; the
per-minute figure for it is an estimate (audio input tokens plus the word-timestamp JSON it
writes back) and is marked ``estimated``.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Date the figures below were last checked against the vendors' pricing pages.
PRICING_LAST_VERIFIED = "2026-12-12"


@dataclass(frozen=True)
class SttPrice:
    usd_per_audio_min: float
    #: True when the figure is derived (token prices) rather than a published per-minute rate.
    estimated: bool
    source: str


#: ``(provider, model)`` -> price; ``(provider, "*")`` is the provider's fallback.
STT_PRICES: dict[tuple[str, str], SttPrice] = {
    # deepgram.com/pricing, pay as you go, pre-recorded, monolingual: $0.0043 per minute
    # (growth plan $0.0036; multilingual $0.0052). Diarization is included for pre-recorded
    # audio. The $0.0048 on the same page is the *streaming* monolingual rate: this module
    # posts files to /v1/listen, which is the pre-recorded product.
    ("deepgram", "nova-3"): SttPrice(0.0043, False, "deepgram.com/pricing: Nova-3 pre-recorded"),
    ("deepgram", "*"): SttPrice(0.0043, True, "deepgram.com/pricing: Nova-3 rate applied"),
    # Gemini 3.1 Flash-Lite: audio in at $0.50 per 1M tokens (25 tokens per second of audio =
    # $0.00075 per minute) and about 4500 output tokens per minute of speech (150 words, about
    # 30 tokens each as timestamped JSON) at $1.50 per 1M = $0.00675 per minute.
    ("gemini", "*"): SttPrice(
        0.0075, True, "aistudio.google.com/docs/pricing: audio in + JSON out"
    ),
}


def price_for(provider: str, model: str | None) -> SttPrice | None:
    """The price entry for ``provider``/``model``, falling back to the provider's ``"*"`` row."""
    provider = (provider or "").lower()
    return STT_PRICES.get((provider, (model or "").lower())) or STT_PRICES.get((provider, "*"))


def stt_cost_usd(provider: str, model: str | None, audio_seconds: float) -> float | None:
    """Estimated cost in US dollars for ``audio_seconds`` of audio, or None for an unpriced engine
    (a local one costs nothing: register it with a 0.0 row)."""
    price = price_for(provider, model)
    if price is None:
        return None
    return round(price.usd_per_audio_min * max(0.0, float(audio_seconds)) / 60.0, 6)
