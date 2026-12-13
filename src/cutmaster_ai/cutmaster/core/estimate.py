"""Cost preview for an analyze run (L8-E-032).

Turning on the sensory layers sends up to 20 frames per shot-tag call, and transcription bills
by the minute of audio. :func:`estimate_analysis` says how much that is *before* anything is
sent, from counts the run already has, with no model call and no Resolve call. The panel's
confirm dialog and the chat tools show it.

The sampling plan is not re-derived here: frame counts come from ``shot_tagger.plan_samples``
and the per-call chunking mirrors ``shot_tagger._tag_item_sync``, so the estimate and the run
agree on frames and calls. Token and dollar figures are estimates; ``assumptions`` lists each
figure used and where it came from.

Shape (``estimate_analysis`` returns it, ``estimate_for_run`` adds nothing to it)::

    {
      "layers": [  # always the four layers below, in this order; a layer that is off is all zeros
        {"name": "stt" | "shot_tags" | "audio_cues" | "boundary_validation",
         "enabled": bool, "frames": int, "calls": int,
         "input_tokens_est": int, "output_tokens_est": int,
         "audio_seconds": float, "est_cost_usd": float | None, ...extras},
      ],
      "totals": {"frames", "calls", "input_tokens_est", "output_tokens_est", "audio_seconds",
                 "est_cost_usd", "cost_complete"},
      "assumptions": [str, ...],
    }

``frames`` is what will be *sent* (already-cached frames are not counted; ``frames_sampled`` and
``frames_cached`` on the shot-tag layer give the full picture). ``est_cost_usd`` is None when no
price is known for the model, and ``totals.cost_complete`` is then False.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

log = logging.getLogger("cutmaster-ai.cutmaster.estimate")

#: Date the model prices below were last checked (aistudio.google.com/docs/pricing).
PRICES_LAST_VERIFIED = "2026-12-12"

#: Standard paid-tier prices, US dollars per 1M tokens: (text/image input, output).
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
}
_FALLBACK_MODEL = "gemini-3.1-flash-lite"

#: One 640 px frame at Gemini 3's default image resolution. Replaced by the measured
#: tokens-per-image once this process has made shot-tag calls.
IMAGE_TOKENS_PER_FRAME = 1120
#: Tokens of JSON the model writes per frame tag / per boundary verdict.
SHOT_TAG_OUTPUT_TOKENS = 45
BOUNDARY_PROMPT_TOKENS = 700
BOUNDARY_OUTPUT_TOKENS = 60

LAYER_ORDER = ("stt", "shot_tags", "audio_cues", "boundary_validation")


def _price(model: str) -> tuple[tuple[float, float] | None, bool]:
    """``(price or None, is_fallback)``; a model with no row is not guessed at."""
    if model in MODEL_PRICES:
        return MODEL_PRICES[model], False
    return None, True


def _llm_cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    price, _ = _price(model)
    if price is None:
        return None
    return round(tokens_in / 1e6 * price[0] + tokens_out / 1e6 * price[1], 6)


def _blank(name: str, enabled: bool = False, **extra: Any) -> dict:
    return {
        "name": name,
        "enabled": enabled,
        "frames": 0,
        "calls": 0,
        "input_tokens_est": 0,
        "output_tokens_est": 0,
        "audio_seconds": 0.0,
        "est_cost_usd": 0.0,
        **extra,
    }


def _flag(settings: dict, *names: str) -> bool:
    for name in names:
        if name in settings and settings[name] is not None:
            return bool(settings[name])
    return False


def _default_cached(sample: Any) -> bool:
    """True when the shot-tag cache already holds a current tag for this frame."""
    from ..analysis import shot_tagger

    return shot_tagger._is_current(sample.source_path, sample.source_ts_s)


def _synthetic_specs(item_count: int, duration_s: float):
    """Equal-length items standing in for a timeline that has not been read item by item."""
    from ..analysis.shot_tagger import VideoItemSpec

    n = max(0, int(item_count))
    each = duration_s / n if n else 0.0
    return [
        VideoItemSpec(i, f"item_{i}", i * each, each, [(f"synthetic-{i}", 0.0, each)])
        for i in range(n)
    ]


def _observed_tokens_per_frame() -> float | None:
    from ...intelligence import llm

    row = llm.usage_snapshot()["by_agent"].get("shot_tagger") or {}
    if row.get("images", 0) > 0 and row.get("tokens_in", 0) > 0:
        return row["tokens_in"] / row["images"]
    return None


def _shot_tag_layer(
    stats: dict,
    cached: Callable[[Any], bool] | None,
    assumptions: list[str],
    use_observed: bool,
) -> dict:
    from ...intelligence import llm
    from ..analysis import shot_tagger

    specs = stats.get("specs")
    synthetic = specs is None
    if synthetic:
        specs = _synthetic_specs(stats.get("item_count", 0), float(stats.get("duration_s") or 0.0))
        assumptions.append(
            "shot tags: the video items were not read individually, so "
            f"{len(specs)} equal-length items stand in for them"
        )
    is_cached = cached if cached is not None else (None if synthetic else _default_cached)

    sampled = hits = calls = 0
    for spec in specs:
        samples = shot_tagger.plan_samples(spec)
        sampled += len(samples)
        missing = [s for s in samples if not (is_cached and is_cached(s))]
        hits += len(samples) - len(missing)
        by_source: dict[str, int] = {}
        for s in missing:
            by_source[s.source_path] = by_source.get(s.source_path, 0) + 1
        calls += sum(math.ceil(n / shot_tagger.MAX_FRAMES_PER_CALL) for n in by_source.values())
    frames = sampled - hits

    model = llm.model_for("shot_tagger")
    observed = _observed_tokens_per_frame() if use_observed else None
    per_frame = observed if observed is not None else IMAGE_TOKENS_PER_FRAME
    prompt_tokens = len(shot_tagger._PROMPT) // 4 + 40
    tokens_in = int(round(frames * per_frame + calls * prompt_tokens))
    tokens_out = frames * SHOT_TAG_OUTPUT_TOKENS

    if observed is not None:
        assumptions.append(
            f"shot tags: {per_frame:.0f} input tokens per frame, measured in this process"
        )
    else:
        assumptions.append(
            f"shot tags: {IMAGE_TOKENS_PER_FRAME} input tokens per 640 px frame (Gemini 3 default "
            "image resolution; not measured on this install yet), "
            f"{prompt_tokens} prompt tokens per call, {SHOT_TAG_OUTPUT_TOKENS} output tokens per frame"
        )
    assumptions.append(
        f"shot tags: at most {shot_tagger.MAX_FRAMES_PER_CALL} frames per call, one source file "
        "per call; frames already in the cache are not sent"
    )
    price, _ = _price(model)
    if price is None:
        assumptions.append(f"shot tags: no price known for model '{model}', cost left out")
    return _blank(
        "shot_tags",
        True,
        frames=frames,
        calls=calls,
        input_tokens_est=tokens_in,
        output_tokens_est=tokens_out,
        est_cost_usd=_llm_cost(model, tokens_in, tokens_out),
        frames_sampled=sampled,
        frames_cached=hits,
        model=model,
    )


def _stt_layer(stats: dict, settings: dict, assumptions: list[str]) -> dict:
    from ..stt import base, registry
    from ..stt.pricing import PRICING_LAST_VERIFIED, price_for, stt_cost_usd

    provider = str(settings.get("stt_provider") or base.DEFAULT_PROVIDER).lower()
    model = settings.get("stt_model") or registry.default_model(provider)
    per_clip = bool(settings.get("per_clip_stt"))
    seconds = float(
        (stats.get("audio_clip_seconds") if per_clip else None) or stats.get("audio_seconds") or 0.0
    )
    clips = int(stats.get("audio_clip_count") or 0) if per_clip else 1
    price = price_for(provider, model)
    if price is None:
        assumptions.append(f"stt: no price known for provider '{provider}', cost left out")
    else:
        kind = "estimated" if price.estimated else "published"
        assumptions.append(
            f"stt: {provider} {model or ''} at ${price.usd_per_audio_min}/audio minute "
            f"({kind}; {price.source}; checked {PRICING_LAST_VERIFIED})".replace("  ", " ")
        )
    if per_clip:
        assumptions.append("stt: per-clip transcripts already in the cache are billed again here")
    return _blank(
        "stt",
        True,
        calls=clips if seconds else 0,
        audio_seconds=round(seconds, 3),
        est_cost_usd=stt_cost_usd(provider, model, seconds),
        provider=provider,
        model=model,
    )


def _boundary_layer(stats: dict, assumptions: list[str]) -> dict:
    from ...intelligence import llm

    cuts = int(stats.get("boundary_cuts") or 0)
    attempts = max(1, int(stats.get("boundary_attempts") or 1))
    model = llm.model_for("boundary_validator")
    frames = 2 * cuts * attempts
    calls = attempts if cuts else 0
    per_frame = _observed_tokens_per_frame() or IMAGE_TOKENS_PER_FRAME
    tokens_in = int(round(frames * per_frame + calls * BOUNDARY_PROMPT_TOKENS))
    tokens_out = cuts * attempts * BOUNDARY_OUTPUT_TOKENS
    assumptions.append(
        "boundary validation: two frames per Director cut, one batched call per Director "
        f"attempt ({attempts} assumed); the cut count is known only after the Director runs"
    )
    return _blank(
        "boundary_validation",
        True,
        frames=frames,
        calls=calls,
        input_tokens_est=tokens_in,
        output_tokens_est=tokens_out,
        est_cost_usd=_llm_cost(model, tokens_in, tokens_out),
        model=model,
    )


def estimate_analysis(
    timeline_stats: dict,
    settings: dict,
    *,
    cached: Callable[[Any], bool] | None = None,
    use_observed: bool = True,
) -> dict:
    """What an analyze run would send and cost.

    ``timeline_stats`` (all optional, zero when absent):
      ``specs``                 list of ``shot_tagger.VideoItemSpec`` for the picked video track
                                (from :func:`read_timeline_stats`); without it ``item_count`` and
                                ``duration_s`` are used to size equal stand-in items.
      ``audio_seconds``         seconds of audio the concatenated path sends to speech-to-text.
      ``audio_clip_seconds`` / ``audio_clip_count``   the same for the per-clip path.
      ``boundary_cuts`` / ``boundary_attempts``       Director cuts to validate, and how many
                                Director attempts validate them (default 1).

    ``settings`` (the run's analyze settings): ``layer_c_enabled`` (shot tags),
    ``layer_audio_enabled`` (audio cues), ``boundary_validation_enabled``, ``stt_enabled``
    (default True), ``stt_provider``, ``stt_model``, ``per_clip_stt``.

    ``cached(sample) -> bool`` says whether a shot-tag frame is already cached (default: the real
    cache; pass ``lambda s: False`` for a cold run). Nothing is sent and Resolve is not touched.
    """
    settings = settings or {}
    assumptions: list[str] = []

    layers: dict[str, dict] = {name: _blank(name) for name in LAYER_ORDER}
    if settings.get("stt_enabled", True):
        layers["stt"] = _stt_layer(timeline_stats, settings, assumptions)
    if _flag(settings, "layer_c_enabled", "shot_tags"):
        layers["shot_tags"] = _shot_tag_layer(timeline_stats, cached, assumptions, use_observed)
    if _flag(settings, "layer_audio_enabled", "audio_cues"):
        layers["audio_cues"] = _blank("audio_cues", True)
        assumptions.append("audio cues: ffmpeg only, no model cost")
    if _flag(settings, "boundary_validation_enabled", "layer_a_enabled", "boundary_validation"):
        layers["boundary_validation"] = _boundary_layer(timeline_stats, assumptions)

    rows = [layers[n] for n in LAYER_ORDER]
    costs = [r["est_cost_usd"] for r in rows if r["enabled"]]
    totals = {
        "frames": sum(r["frames"] for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "input_tokens_est": sum(r["input_tokens_est"] for r in rows),
        "output_tokens_est": sum(r["output_tokens_est"] for r in rows),
        "audio_seconds": round(sum(r["audio_seconds"] for r in rows), 3),
        "est_cost_usd": round(sum(c for c in costs if c is not None), 6),
        "cost_complete": all(c is not None for c in costs),
    }
    assumptions.append(
        f"token prices as of {PRICES_LAST_VERIFIED}; figures are estimates, not a quote"
    )
    return {"layers": rows, "totals": totals, "assumptions": assumptions}


# ---------------------------------------------------------------------------
# Reading a timeline (Resolve-facing) and the entry point for a run
# ---------------------------------------------------------------------------


def read_timeline_stats(
    tl,
    project=None,
    *,
    video_track: int | None = None,
    audio_track: int | None = None,
) -> dict:
    """Counts for :func:`estimate_analysis` from a Resolve timeline (item lists only).

    A Resolve section: hold the gate around it. Video items are resolved to source segments the
    way the shot tagger does (compounds walked), audio seconds are the track's span from the
    timeline start (the concatenated WAV's length) and the sum of its items (per-clip).
    """
    from ..analysis import shot_tagger
    from ..media.frame_math import _timeline_fps, _timeline_start_frame
    from ..resolve_ops.track_picker import NoDialogueTrackError, pick_audio_tracks

    specs = shot_tagger.build_video_item_specs(tl, project, video_track=video_track)
    fps = _timeline_fps(tl)
    start = _timeline_start_frame(tl)
    try:
        track = audio_track or pick_audio_tracks(tl)[0]
        items = tl.GetItemListInTrack("audio", track) or []
    except NoDialogueTrackError:
        items = []
    span = max((int(i.GetEnd()) for i in items), default=start) - start
    clip_frames = sum(int(i.GetDuration()) for i in items)
    return {
        "specs": specs,
        "item_count": len(specs),
        "duration_s": sum(s.duration_s for s in specs),
        "audio_seconds": span / fps,
        "audio_clip_seconds": clip_frames / fps,
        "audio_clip_count": len(items),
    }


def estimate_for_run(
    run: dict,
    tl=None,
    settings: dict | None = None,
    **kwargs: Any,
) -> dict:
    """The estimate for a run record, for the route and the chat tools.

    Settings come from ``settings``, else ``run["analyze_settings"]``, else the run's own
    ``layer_c_enabled`` / ``layer_audio_enabled`` / ``stt_provider`` / ``per_clip_stt`` keys.
    Counts come from ``run["estimate_stats"]`` when the caller stored them; otherwise the
    timeline is read once (``tl``, or the run's ``timeline_name`` looked up in the open project,
    under the Resolve gate).
    """
    if settings is None:
        settings = run.get("analyze_settings") or {
            k: run[k]
            for k in (
                "layer_c_enabled",
                "layer_audio_enabled",
                "boundary_validation_enabled",
                "stt_provider",
                "stt_model",
                "per_clip_stt",
            )
            if k in run
        }
    stats = run.get("estimate_stats")
    if stats is None:
        from ... import resolve_gate

        with resolve_gate.hold("estimate_analysis"):
            if tl is None:
                from ...resolve import _boilerplate
                from .pipeline import _find_timeline_by_name

                _, project, _ = _boilerplate()
                tl = _find_timeline_by_name(project, run["timeline_name"])
                if tl is None:
                    raise ValueError(f"Timeline '{run['timeline_name']}' not found")
            else:
                project = None
            stats = read_timeline_stats(
                tl,
                project,
                video_track=run.get("video_track"),
                audio_track=run.get("audio_track"),
            )
    return estimate_analysis(stats, settings, **kwargs)
