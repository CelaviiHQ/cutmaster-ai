"""Preset + format + STT provider listing endpoints (Configure screen fodder)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException

from ....cutmaster.analysis import auto_detect as auto_detect_mod
from ....cutmaster.analysis import themes as themes_mod
from ....cutmaster.core import state
from ....cutmaster.data.presets import PRESETS, all_presets, get_preset
from ....cutmaster.media.formats import all_formats
from ._helpers import _require_scrubbed
from ._models import AnalyzeThemesRequest, DetectPresetRequest, RunId

router = APIRouter()


@router.get("/presets")
async def list_presets() -> dict:
    """List all preset bundles (metadata only — useful for the panel's picker)."""
    return {"presets": [p.model_dump() for p in all_presets()]}


@router.get("/formats")
async def list_formats() -> dict:
    """List all output-format specs (horizontal / vertical_short / square)."""
    return {"formats": [f.model_dump() for f in all_formats()]}


@router.get("/stt-providers")
async def list_stt_providers() -> dict:
    """Report which STT backends exist, which are usable and which is the default.

    The list comes from the provider registry (``stt.provider_info``), so a provider added
    there appears here with no change to this route. ``default`` and ``providers[].key`` /
    ``label`` / ``configured`` are the shape CutMaster Studio reads; ``available`` (same as
    ``configured``), ``reason`` (why not, empty when usable), ``install_hint`` and ``offline``
    are additions. An unavailable provider is listed, never hidden, so the picker can grey it
    out with its install guidance (detect, never install).
    """
    from ....cutmaster.stt import DEFAULT_PROVIDER, provider_info

    return {
        "default": DEFAULT_PROVIDER,
        "providers": [
            {
                "key": name,
                "label": info.get("label") or name,
                "configured": bool(info.get("available")),
                "available": bool(info.get("available")),
                "reason": info.get("reason") or "",
                "install_hint": info.get("install_hint") or "",
                "offline": bool(info.get("offline")),
            }
            for name, info in provider_info().items()
        ],
    }


@router.post("/detect-preset")
async def detect_preset(body: DetectPresetRequest) -> dict:
    """Classify the scrubbed transcript into a preset recommendation."""
    run, scrubbed = _require_scrubbed(body.run_id)
    rec = await asyncio.to_thread(auto_detect_mod.detect_preset, scrubbed, run)
    return rec.model_dump()


@router.post("/analyze-themes")
async def analyze_themes(body: AnalyzeThemesRequest) -> dict:
    """Produce chapters + hook candidates + theme axes for the Configure screen.

    Caches the analysis on the run's state keyed by preset — re-visiting
    Configure for the same preset returns the cached result in < 50ms
    instead of paying ~5–10s of Gemini latency. Swapping preset evicts.
    """
    run, scrubbed = _require_scrubbed(body.run_id)
    if body.preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"unknown preset '{body.preset}'")

    cached = run.get("story_analysis")
    if cached and cached.get("preset") == body.preset:
        return cached["analysis"]

    preset = get_preset(body.preset)
    analysis = await asyncio.to_thread(themes_mod.analyze_themes, scrubbed, preset)
    payload = analysis.model_dump()
    run["story_analysis"] = {"preset": body.preset, "analysis": payload}
    state.save(run)
    return payload


@router.get("/themes-cache/{run_id}")
async def themes_cache(run_id: RunId) -> dict:
    """Return the last-cached StoryAnalysis for this run, or 404 if none.

    Used by the Review screen's Regenerate panel to render hook candidates
    without re-running the theme agent. Payload shape is
    ``{"preset": "vlog", "analysis": {...}}``.
    """
    run = state.load(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    cached = run.get("story_analysis")
    if not cached:
        raise HTTPException(
            status_code=404,
            detail=f"no cached StoryAnalysis for run {run_id} — visit Configure first",
        )
    return cached
