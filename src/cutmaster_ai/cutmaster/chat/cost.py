"""What a transcription costs, before it is bought (L8-E-032 / L8-E-023, chat side).

Deepgram bills by audio minute and the audio length is known before the request, so unlike an
LLM call the estimate is a product, not a guess.  The price comes from ``stt/pricing.py``, the
one table (L8-E-023); this only shapes it for the chat tools.
"""

from __future__ import annotations

from ..stt.pricing import PRICING_LAST_VERIFIED, price_for, stt_cost_usd


def estimate_transcription(
    audio_s: float, provider: str, model: str | None, tracks: int = 1
) -> dict:
    """``{provider, model, audio_s, tracks, est_cost_usd, assumptions}``.

    ``audio_s`` is the audio of one track; each track's WAV runs the length of the timeline's
    audio, silence included, and is billed in full.
    """
    price = price_for(provider, model)
    total = max(0.0, float(audio_s)) * max(1, int(tracks))
    out = {
        "provider": provider,
        "model": model,
        "audio_s": round(float(audio_s), 1),
        "tracks": int(tracks),
        "est_cost_usd": stt_cost_usd(provider, model, total),
        "assumptions": [],
    }
    if price is None:
        out["assumptions"].append(f"no price on file for {provider}/{model}: cost unknown")
        return out
    kind = "estimated" if price.estimated else "published"
    out["assumptions"] += [
        f"${price.usd_per_audio_min}/audio minute ({kind}; {price.source}; table checked "
        f"{PRICING_LAST_VERIFIED}); a search of deepgram.com on that date also showed $0.0048",
        "each track is billed for its whole length, silence included",
        "a transcript served from the local cache costs nothing",
    ]
    return out
