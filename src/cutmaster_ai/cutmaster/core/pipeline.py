"""CutMaster analyze pipeline — VFR check → audio extract → STT → scrub.

Runs as an asyncio background task. Each stage emits an event to the run's
queue (for live SSE) and persists to disk (for restart-tolerant state).

Phase 3 scope: analyze only. Director + Marker agents arrive in Phase 4.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from ... import compat
from ..analysis.scrubber import ScrubParams, scrub
from . import cuts, state
from .timeouts import MARKER_TIMEOUT_S, STT_TIMEOUT_S, with_timeout

log = logging.getLogger("cutmaster-ai.cutmaster.pipeline")


def stash_resolved_axes(
    run: dict,
    *,
    content_type: str,
    cut_intent: str | None,
    duration_s: float,
    timeline_mode: str,
    num_clips: int = 1,
    reorder_allowed: bool = True,
    takes_already_scrubbed: bool = False,
):
    """Cache the resolved three-axis recipe on the run state.

    Called once per analyze or per build invocation. Subsequent stages
    read ``run["resolved_axes"]`` (the dict form, for JSON persistence)
    or take the returned ``ResolvedAxes`` object directly — keeps every
    stage looking at the same pacing / reorder / prompt-builder
    decision.

    Returns the resolved :class:`ResolvedAxes` (also persisted as a dict
    on ``run["resolved_axes"]``). Returns ``None`` when resolution
    fails — the caller can fall back to the legacy preset path.
    """
    # Lazy import so pipeline.py stays importable when the three-axis
    # modules aren't built yet (edge-case CI test envs).
    from ..data.axis_resolution import IncompatibleAxesError, resolve_axes

    try:
        axes = resolve_axes(
            content_type,
            cut_intent=cut_intent,
            duration_s=duration_s,
            timeline_mode=timeline_mode,
            num_clips=num_clips,
            reorder_allowed=reorder_allowed,
            takes_already_scrubbed=takes_already_scrubbed,
        )
    except (KeyError, IncompatibleAxesError) as exc:
        log.warning("stash_resolved_axes: failed to resolve axes — %s", exc)
        return None

    run["resolved_axes"] = axes.model_dump()
    state.save(run)
    return axes


def _find_timeline_by_name(project, name: str):
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            return t
    return None


def _find_timeline(project, timeline_id: str | None, name: str | None):
    """The run's source timeline: by unique id when recorded, else by name (L8-E-005).

    Prefers the id (``Project.GetTimelineFromUniqueId`` where callable, else a walk), falls
    back to the name, and raises ``AmbiguousAddress`` listing the ids when the name matches
    more than one timeline instead of picking the first. ``None`` when nothing matches.
    """
    from ..resolve_ops.timeline_fingerprint import find_timeline  # noqa: PLC0415

    return find_timeline(project, timeline_id, name)


def _record_source_identity(run: dict, tl) -> None:
    """Store the source timeline's id and cut-structure fingerprint on the run (L8-E-005).

    Execute recomputes both. A failed read stores nothing (the run then reports the check as
    not recorded rather than failing the analyze).
    """
    from ..resolve_ops.timeline_fingerprint import source_fingerprint  # noqa: PLC0415

    try:
        run["source_timeline_id"] = tl.GetUniqueId()
        run["source_fingerprint"] = source_fingerprint(tl)
    except Exception as exc:
        log.warning("analyze: could not record the source timeline identity (%s)", exc)


def _record_estimate(run: dict, tl, settings: dict) -> None:
    """Store the analyze cost estimate on the run (``run["estimate"]``, L8-E-032).

    Priced from the timeline's own counts (one read of its items) before any paid stage
    starts. A failure stores nothing: the estimate is information, never a gate here.
    """
    from .estimate import estimate_for_run  # noqa: PLC0415

    try:
        run["estimate"] = estimate_for_run(run, tl, settings)
    except Exception as exc:
        log.warning("analyze: could not estimate the cost (%s)", exc)


def _read_int_setting(obj, key: str) -> int:
    try:
        v = compat.get_setting(obj, key)
    except Exception:
        return 0
    try:
        return int(v) if v else 0
    except (TypeError, ValueError):
        return 0


def _read_float_setting(obj, key: str) -> float:
    try:
        v = compat.get_setting(obj, key)
    except Exception:
        return 0.0
    try:
        return float(v) if v else 0.0
    except (TypeError, ValueError):
        return 0.0


def _read_source_meta(tl, items: list) -> dict:
    """Snapshot source characteristics at the start of analyze.

    Read once so downstream consumers (auto-detect Tier 0, the
    source-aspect endpoint) don't need to keep a Resolve handle.
    """
    w = _read_int_setting(tl, "timelineResolutionWidth")
    h = _read_int_setting(tl, "timelineResolutionHeight")
    fps = _read_float_setting(tl, "timelineFrameRate")
    aspect = (w / h) if (w > 0 and h > 0) else 0.0
    return {
        "clip_count": len(items),
        "fps": fps,
        "width": w,
        "height": h,
        "aspect": aspect,
    }


def _read_vfr_sources(tl, run: dict, video_track: int) -> list[str]:
    """Resolve section of the VFR check: read the track, return unique source paths.

    Transitions are dropped from the item list so ``clip_count`` counts clips
    (one interview clip with a fade-in is a raw capture, not an assembled
    timeline). Persists ``run["source_meta"]`` so auto-detect Tier 0 and the
    ``/source-aspect`` endpoint can read it without re-querying Resolve. ffprobe
    runs afterwards, outside this function, and holds no Resolve handle.
    """
    from ..resolve_ops.track_items import non_transition_items

    items = non_transition_items(tl, "video", video_track)
    run["source_meta"] = _read_source_meta(tl, items)
    state.save(run)

    seen: list[str] = []
    for item in items:
        mp_item = item.GetMediaPoolItem()
        if not mp_item:
            continue
        src = compat.get_clip_property(mp_item, "File Path")
        if src and src not in seen:
            seen.append(src)
    return seen


async def _vfr_check(tl, run, emit, *, video_track: int = 1) -> bool:
    """Scan source files on ``video_track`` for VFR. Returns True on pass.

    Resolve section: ``_read_vfr_sources`` only. The ffprobe loop below holds no
    Resolve handle.
    """
    await emit(
        run,
        stage="vfr_check",
        status="started",
        message=f"Checking V{video_track} source media for variable frame rate",
    )

    from ..media.vfr import detect_vfr  # lazy — avoids ffprobe requirement at import

    paths = _read_vfr_sources(tl, run, video_track)

    seen: set[str] = set(paths)
    problems: list[dict] = []
    for src in paths:
        try:
            result = await asyncio.to_thread(detect_vfr, Path(src))
        except Exception as exc:
            log.warning("VFR probe failed for %s: %s", src, exc)
            continue
        if result.get("is_vfr"):
            problems.append(result)

    if problems:
        await emit(
            run,
            stage="vfr_check",
            status="failed",
            message=f"{len(problems)} VFR file(s) detected — transcode to CFR first",
            data={"files": problems},
        )
        return False

    await emit(
        run,
        stage="vfr_check",
        status="complete",
        message=f"Checked {len(seen)} unique source file(s), all CFR",
        data={"checked": len(seen)},
    )
    return True


async def _extract_audio(
    tl, run, emit, *, audio_track: int | None = None
) -> tuple[Path, float] | None:
    await emit(
        run,
        stage="audio_extract",
        status="started",
        message=(
            f"Reassembling A{audio_track} audio via ffmpeg"
            if audio_track is not None
            else "Reassembling timeline audio via ffmpeg"
        ),
    )
    from ..media.ffmpeg_audio import extract_timeline_audio  # lazy

    wav_path = state.audio_path_for(run["run_id"])
    try:
        result = await asyncio.to_thread(extract_timeline_audio, tl, wav_path, audio_track)
    except Exception as exc:
        await emit(
            run, stage="audio_extract", status="failed", message=f"ffmpeg extraction failed: {exc}"
        )
        return None

    await emit(
        run,
        stage="audio_extract",
        status="complete",
        message=f"Wrote {result['duration_s']:.1f}s WAV ({result['segments']} segment(s))",
        data=result,
    )
    return wav_path, float(result["duration_s"])


async def _transcribe_per_clip(
    tl,
    run,
    emit,
    stt_provider: str | None = None,
    *,
    audio_track: int | None = None,
    stt_model: str | None = None,
    stt_language: str | None = None,
    stt_refresh: bool = False,
) -> list[dict] | None:
    """v2-6: run STT per timeline audio item, stitch the results.

    ``stt_refresh`` transcribes every clip again instead of reading the cache (the explicit way to
    get ``speaker_confidence`` into a transcript cached before the diarize model was recorded; it
    is billed, and this path has no cost cap of its own).

    Falls back cleanly if any take has no media-pool backing — each skipped
    item surfaces in the event payload so the user can diagnose.
    """
    from ..stt.per_clip import (  # lazy — avoids ffmpeg / Gemini at import
        build_clip_audio_specs,
        extract_per_clip_audio,
        transcribe_per_clip,
    )

    # Per-clip mode still does audio extraction — emit the stage event so the
    # Analyze UI shows a green check instead of a perpetual pending spinner.
    await emit(
        run,
        stage="audio_extract",
        status="started",
        message="Extracting audio per timeline item (ffmpeg)",
    )

    specs = build_clip_audio_specs(tl, track_index=audio_track)
    if not specs:
        await emit(
            run,
            stage="audio_extract",
            status="failed",
            message="no audio items with source backing for per-clip STT",
        )
        return None

    extract_dir = state.audio_path_for(run["run_id"]).parent / run["run_id"]
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        specs = await asyncio.to_thread(extract_per_clip_audio, specs, extract_dir)
    except Exception as exc:
        await emit(
            run,
            stage="audio_extract",
            status="failed",
            message=f"per-clip ffmpeg extract failed: {exc}",
        )
        return None

    total_duration = sum(s.duration_s for s in specs)
    await emit(
        run,
        stage="audio_extract",
        status="complete",
        message=(f"Extracted {len(specs)} per-clip WAV(s) — {total_duration:.1f}s total"),
        data={"clips": len(specs), "duration_s": total_duration, "mode": "per_clip"},
    )

    # Resolve the effective provider up front so cache isolation + the
    # event label both reflect what we're actually about to run.
    from ..stt import DEFAULT_PROVIDER

    effective_provider = (stt_provider or DEFAULT_PROVIDER).lower()
    # The model and language the provider will use, named: they are part of each clip's cache
    # signature, so an env change (``CUTMASTER_DEEPGRAM_LANGUAGE``) must change the key.
    model, language = _effective_stt(effective_provider, stt_model, stt_language)
    await emit(
        run,
        stage="stt",
        status="started",
        message=f"Transcribing per clip in parallel ({effective_provider})",
        data={"provider": effective_provider},
    )

    try:
        stitched, stats = await with_timeout(
            transcribe_per_clip(
                specs,
                provider=effective_provider,
                model=model,
                language=language,
                refresh=stt_refresh,
            ),
            STT_TIMEOUT_S,
            f"per-clip STT ({effective_provider})",
        )
    except Exception as exc:
        await emit(run, stage="stt", status="failed", message=f"per-clip STT failed: {exc}")
        return None

    run["transcript"] = stitched
    state.save(run)

    await emit(
        run,
        stage="stt",
        status="complete",
        message=(
            f"Transcribed {len(stitched)} words across {len(specs)} clips "
            f"via {effective_provider} "
            f"(cache: {stats['cache_hits']} hits / {stats['cache_misses']} misses)"
            + (
                f"; {stats['legacy_cache_hits']} cached before the diarizer was recorded, "
                "without speaker_confidence (stt_refresh=True transcribes them again)"
                if stats.get("legacy_cache_hits")
                else ""
            )
        ),
        data={
            "word_count": len(stitched),
            "clips": len(specs),
            "cache_hits": stats["cache_hits"],
            "cache_misses": stats["cache_misses"],
            "dropped_out_of_range": stats["dropped"],
            "legacy_cache_hits": stats.get("legacy_cache_hits", 0),
            "provider": effective_provider,
        },
    )
    return stitched


def _effective_stt(
    provider: str, model: str | None, language: str | None
) -> tuple[str | None, str | None]:
    """``(model, language)`` the provider would use: the caller's choice, else its default."""
    from ..stt import registry  # lazy

    return (
        model or registry.default_model(provider),
        language or registry.default_language(provider),
    )


async def _transcribe_multitrack(
    tl,
    run,
    emit,
    tracks: list[int],
    *,
    per_clip: bool = False,
    mix: bool = False,
    stt_provider: str | None = None,
    stt_model: str | None = None,
    stt_language: str | None = None,
) -> list[dict] | None:
    """L8-E-038: transcribe several dialogue tracks and merge them by timeline time.

    One call into ``stt.multitrack.transcribe_timeline_tracks`` (Resolve is read once at its
    start, ffmpeg and speech-to-text hold no handle). Each word carries its ``track`` and the
    speaker is the track's place in ``tracks`` (``S1`` for the first), not a diarization
    guess; ``mix`` mixes the tracks down and transcribes once. Word times stay timeline times.
    A track that had nothing to read is reported ``unverified``, never dropped silently.
    """
    from ..stt import DEFAULT_PROVIDER  # lazy
    from ..stt.multitrack import transcribe_timeline_tracks

    effective_provider = (stt_provider or DEFAULT_PROVIDER).lower()
    model, language = _effective_stt(effective_provider, stt_model, stt_language)
    names = ", ".join(f"A{t}" for t in tracks)
    await emit(
        run,
        stage="audio_extract",
        status="started",
        message=f"Reading {len(tracks)} audio tracks ({names}) via ffmpeg",
    )
    await emit(
        run,
        stage="stt",
        status="started",
        message=f"Transcribing {len(tracks)} tracks ({effective_provider})",
        data={"provider": effective_provider, "tracks": tracks},
    )
    try:
        result = await with_timeout(
            asyncio.to_thread(
                transcribe_timeline_tracks,
                tl,
                tracks,
                None,
                mode="mix" if mix else "separate",
                per_clip=per_clip,
                provider=effective_provider,
                model=model,
                language=language,
            ),
            STT_TIMEOUT_S,
            f"multi-track STT ({effective_provider})",
        )
    except Exception as exc:
        await emit(run, stage="audio_extract", status="failed", message=f"track read failed: {exc}")
        await emit(run, stage="stt", status="failed", message=f"multi-track STT failed: {exc}")
        return None

    words = result["words"]
    left_out = {int(t): why for t, why in (result.get("left_out") or {}).items()}
    stats = result.get("stats") or {}
    run["transcript"] = words
    run["multitrack"] = {
        "mode": result["mode"],
        "per_clip": result["per_clip"],
        "tracks": [
            {k: row.get(k) for k in ("track", "name", "speaker_id", "words")}
            for row in result["tracks"]
        ],
        "left_out": {str(t): why for t, why in left_out.items()},
        "cross_track_duplicates": stats.get("cross_track_duplicates", 0),
    }
    cuts.add_unverified(
        run,
        [
            cuts.Unverified(what=f"audio track A{t}", why=f"not transcribed: {why}")
            for t, why in left_out.items()
        ],
    )
    state.save(run)
    await emit(
        run,
        stage="audio_extract",
        status="complete",
        message=f"Read {len(result['tracks'])} track(s)"
        + (f"; {len(left_out)} left out (see unverified)" if left_out else ""),
        data={"tracks": tracks, "left_out": run["multitrack"]["left_out"]},
    )
    await emit(
        run,
        stage="stt",
        status="complete",
        message=f"Transcribed {len(words)} words across {len(result['tracks'])} track(s) "
        f"via {effective_provider}",
        data={
            "word_count": len(words),
            "provider": effective_provider,
            "tracks": tracks,
            "cross_track_duplicates": run["multitrack"]["cross_track_duplicates"],
        },
    )
    return words


async def _reconcile_speakers(
    transcript: list[dict],
    expected_speakers: int,
    run,
    emit,
) -> list[dict]:
    """Apply the user's speaker-count hint to the transcript.

    Two transcript flavours show up here:

    - **Per-clip STT** (``v2-6``) — words carry ``clip_index`` so each
      clip's speaker IDs are local and need cross-clip reconciliation.
    - **Concat STT** (v1 default) — one big WAV → Gemini already assigns
      global IDs. Reconciliation across clips is unnecessary; only the
      solo-collapse hint is worth acting on.

    Behaviour:

    - ``expected_speakers == 1`` → always collapse every ``speaker_id`` to
      ``"S1"`` regardless of transcript flavour (useful on vlog-to-camera
      shoots where Gemini occasionally invents a second speaker).
    - ``expected_speakers >= 2`` + per-clip transcript → one cheap
      Flash-Lite call that remaps clip-local IDs onto a global roster.
    - ``expected_speakers >= 2`` + concat transcript → no-op; Gemini's
      global IDs already satisfy the count. Emit a "kept as-is" event.
    - anything else → no-op (caller shouldn't have invoked us).

    Errors are surfaced as stage events but never halt the pipeline —
    a failed reconciliation leaves the original transcript in place so
    downstream stages keep working.
    """
    from ..stt.reconcile import (  # lazy — avoids Gemini client at import
        collapse_to_solo,
        reconcile_with_llm,
    )

    if expected_speakers == 1:
        await emit(
            run, stage="speakers", status="started", message="Collapsing to single-speaker mode"
        )
        new_transcript = collapse_to_solo(transcript)
        run["transcript"] = new_transcript
        run["speaker_reconciliation"] = {
            "expected_speakers": 1,
            "detected_speakers": 1,
            "strategy": "collapse",
            "roster": ["S1"],
        }
        state.save(run)
        await emit(
            run,
            stage="speakers",
            status="complete",
            message="Collapsed to a single speaker (S1)",
            data={"detected": 1, "roster": ["S1"]},
        )
        return new_transcript

    if expected_speakers < 2:
        return transcript

    has_clip_index = any("clip_index" in w for w in transcript)
    if not has_clip_index:
        # Concat STT — Gemini already produced cross-clip-consistent IDs.
        # Record the user's hint in state but skip the LLM reconciler
        # (nothing to reconcile).
        run["speaker_reconciliation"] = {
            "expected_speakers": expected_speakers,
            "strategy": "skip_concat",
            "reasoning": (
                "Concat STT already produced global speaker IDs; "
                "cross-clip reconciliation not needed."
            ),
        }
        state.save(run)
        await emit(
            run,
            stage="speakers",
            status="complete",
            message=(
                f"Concat STT: keeping Gemini's global IDs for up to {expected_speakers} speaker(s)"
            ),
            data={"strategy": "skip_concat"},
        )
        return transcript

    await emit(
        run,
        stage="speakers",
        status="started",
        message=(f"Reconciling cross-clip speaker IDs (target: {expected_speakers})"),
    )
    try:
        new_transcript, summary = await with_timeout(
            asyncio.to_thread(
                reconcile_with_llm,
                transcript,
                expected_speakers,
            ),
            MARKER_TIMEOUT_S,
            "speaker reconciliation",
        )
    except Exception as exc:
        log.exception("Speaker reconciliation failed")
        await emit(
            run,
            stage="speakers",
            status="failed",
            message=(f"reconciliation failed — keeping raw per-clip IDs: {exc}"),
        )
        return transcript

    run["transcript"] = new_transcript
    run["speaker_reconciliation"] = {
        "expected_speakers": expected_speakers,
        "strategy": "llm",
        **summary,
    }
    state.save(run)
    await emit(
        run,
        stage="speakers",
        status="complete",
        message=(
            f"Reconciled to {summary['detected_speakers']} speaker(s): "
            f"{', '.join(summary['roster'])}"
        ),
        data={
            "detected": summary["detected_speakers"],
            "roster": summary["roster"],
        },
    )
    return new_transcript


async def _transcribe(
    wav_path: Path,
    audio_duration_s: float,
    run,
    emit,
    stt_provider: str | None = None,
    stt_model: str | None = None,
    stt_language: str | None = None,
) -> list[dict] | None:
    from ..stt import DEFAULT_PROVIDER, transcribe_audio  # lazy

    effective_provider = (stt_provider or DEFAULT_PROVIDER).lower()
    await emit(
        run,
        stage="stt",
        status="started",
        message=f"Transcribing with word-level timestamps ({effective_provider})",
        data={"provider": effective_provider},
    )

    try:
        transcript = await with_timeout(
            asyncio.to_thread(
                transcribe_audio,
                wav_path,
                stt_model,
                effective_provider,
                # only when the caller chose one: the provider's own default applies otherwise
                **({"language": stt_language} if stt_language else {}),
            ),
            STT_TIMEOUT_S,
            f"STT ({effective_provider})",
        )
    except Exception as exc:
        await emit(run, stage="stt", status="failed", message=f"STT failed: {exc}")
        return None

    raw_words = [w.model_dump() for w in transcript.words]
    # Guard: LLM STT occasionally extrapolates timestamps past the end of
    # the audio. Drop any word whose end_time exceeds the actual WAV
    # duration, plus a 0.25s grace for rounding. (Not hit by Deepgram in
    # practice but the clamp is cheap and provider-agnostic.)
    limit = audio_duration_s + 0.25
    words = [w for w in raw_words if w["end_time"] <= limit]
    dropped = len(raw_words) - len(words)

    run["transcript"] = words
    state.save(run)

    msg = f"Transcribed {len(words)} words via {effective_provider}"
    if dropped:
        msg += f" (dropped {dropped} with timestamps past audio end of {audio_duration_s:.1f}s)"
    await emit(
        run,
        stage="stt",
        status="complete",
        message=msg,
        data={
            "word_count": len(words),
            "dropped_out_of_range": dropped,
            "provider": effective_provider,
        },
    )
    return words


async def _scrub_stage(words: list[dict], params: ScrubParams, run, emit) -> list[dict]:
    await emit(
        run, stage="scrub", status="started", message="Removing fillers, dead air, and restarts"
    )

    result = await asyncio.to_thread(scrub, words, params)
    run["scrubbed"] = result.kept
    # Typed record of what the scrubber took out (E-006), with the stage that wrote it so a
    # re-run replaces rather than duplicates.
    cuts.set_stage_records(run, "scrubber", cuts.scrub_stage_records(result))
    run["tightness"] = params.tightness  # read by the audio-cue gate and the cut snapper
    # Persist the scrubber counts so auto-detect Tier 1 (structure scorer)
    # can read filler / restart / dead-air rates without re-running the
    # scrubber. Also used by future telemetry on scrub aggressiveness.
    run["scrub_counts"] = {
        **dict(result.counts),
        "kept": result.kept_count,
        "original": result.original_count,
    }
    state.save(run)

    await emit(
        run,
        stage="scrub",
        status="complete",
        message=(
            f"Kept {result.kept_count}/{result.original_count} words "
            f"(removed {result.counts['filler']} filler, "
            f"{result.counts['restart']} restart)"
        ),
        data=result.model_dump(exclude={"kept", "removed"}),
    )
    return result.kept


async def _shot_tag_collect(tl, run, emit, *, video_track: int | None = None):
    """v4 Layer C — vision-tag every video item, return raw frames.

    Split off from the merge step so the collect phase can run in
    parallel with the audio_extract → STT → speakers → scrub chain.
    Returns ``(tagged_all, stats)`` on success, or ``None`` when the
    stage emits ``failed`` / ``complete`` without producing tags (no
    items, enumerate failure, vision crash). Callers that get ``None``
    must skip the attach step and keep their pre-shot-tag transcript.
    """
    from ..analysis.shot_tagger import (
        TaggedFrame,
        build_video_item_specs,
        tag_video_items,
    )

    await emit(
        run,
        stage="shot_tag",
        status="started",
        message="Tagging shots via Gemini vision",
    )

    try:
        specs = await asyncio.to_thread(build_video_item_specs, tl, None, video_track=video_track)
    except Exception as exc:
        log.warning("shot_tag build_video_item_specs failed: %s", exc)
        await emit(
            run,
            stage="shot_tag",
            status="failed",
            message=f"could not enumerate video items: {exc}",
        )
        return None

    if not specs:
        await emit(
            run,
            stage="shot_tag",
            status="complete",
            message="no taggable video items on V1 — skipping",
            data={"items_total": 0},
        )
        return None

    async def _on_item(idx: int, spec, tagged: list[TaggedFrame]) -> None:
        # Intermediate progress event — lets the panel tick per item
        # instead of waiting for the whole batch to finish.
        await emit(
            run,
            stage="shot_tag",
            status="progress",
            message=f"tagged item {idx + 1}/{len(specs)} ({spec.source_name})",
            data={
                "item_index": spec.item_index,
                "frames": len(tagged),
                "items_done": idx + 1,
                "items_total": len(specs),
            },
        )

    try:
        tagged_all, stats = await tag_video_items(specs, on_item_done=_on_item)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.exception("shot_tag stage crashed")
        await emit(
            run,
            stage="shot_tag",
            status="failed",
            message=f"shot tagging failed: {exc}",
        )
        return None

    return tagged_all, stats


async def _shot_tag_attach(
    tagged_all,
    stats: dict,
    scrubbed_words: list[dict],
    run,
    emit,
) -> list[dict]:
    """Merge collected tags into transcript + scrubbed, persist, emit.

    Pure follow-up to :func:`_shot_tag_collect`. Runs after the STT
    chain so the freshly-scrubbed words are the source of truth for the
    annotated copy. Single owner of ``run["shot_tags"]``,
    ``run["transcript"]`` (when re-annotated), and ``run["scrubbed"]``
    for the duration of the call so the parallel STT branch can't race
    on those keys.
    """
    from ..analysis.shot_tagger import attach_tags_to_transcript

    # Persist raw tagged frames — small, useful for Review + debugging.
    run["shot_tags"] = [
        {
            "item_index": t.item_index,
            "source_path": t.source_path,
            "source_ts_s": round(t.source_ts_s, 3),
            "timeline_ts_s": round(t.timeline_ts_s, 3),
            **t.tag.model_dump(),
        }
        for t in tagged_all
    ]

    # Attach tags to BOTH the raw transcript and the scrubbed copy so the
    # Director prompt and any downstream consumer sees them.
    if run.get("transcript"):
        run["transcript"] = attach_tags_to_transcript(run["transcript"], tagged_all)
    annotated_scrubbed = attach_tags_to_transcript(scrubbed_words, tagged_all)
    run["scrubbed"] = annotated_scrubbed
    state.save(run)

    await emit(
        run,
        stage="shot_tag",
        status="complete",
        message=(
            f"Tagged {stats['frames_total']} frame(s) across "
            f"{stats['items_tagged']}/{stats['items_total']} item(s) "
            f"(cache: {stats['frames_cache_hits']} hit(s))"
        ),
        data=stats,
    )
    # Structured stage-metric line. The SSE ``emit`` payload already
    # carries data for the UI; this duplicate goes to logs with
    # allowlisted keys so aggregators can trend frame cost + cache-hit
    # ratio across runs without scraping event JSON.
    log.info(
        "shot_tag stage complete",
        extra={
            "stage": "shot_tag",
            "frame_count": stats["frames_total"],
            "cache_hits": stats["frames_cache_hits"],
        },
    )
    return annotated_scrubbed


async def _take_evidence_stage(words: list[dict], run: dict) -> None:
    """Fluency and delivery evidence per take group (L8-E-014, D2), from the RAW transcript.

    On scrubbed words every take reads clean (fillers and false starts are already gone), so
    this runs on ``words`` before scrub's output replaces them. Stored as ``run["take_evidence"]``
    (``[]`` when there are no near-duplicate takes); the build-plan route passes it to the
    Director as ``user_settings["take_evidence"]``. Evidence informs, it never picks, and a
    failure here costs nothing but the evidence. Delivery audio figures (level, clipping, noise
    floor) come from each grouped take's per-clip WAV when it is on disk; when they cannot be
    measured the take keeps its word-based figures and an ``unverified`` item says so.
    """
    from ..analysis.take_audio import measure_ranges, speech_ranges
    from ..analysis.take_dedup import detect_take_groups
    from ..analysis.take_ranking import take_evidence_for_groups

    def compute() -> tuple[list[dict], list[str]]:
        groups = detect_take_groups(words)
        if not groups:
            return [], []
        stats: dict[int, dict] = {}
        problems: list[str] = []
        try:
            clip_dir = state.audio_path_for(run["run_id"]).parent / run["run_id"]
            jobs: dict[int, tuple] = {}
            for ci in sorted({ci for g in groups for ci in g}):
                found = sorted(clip_dir.glob(f"clip_{ci:03d}_*.wav"))
                if found:
                    mine = [w for w in words if w.get("clip_index") == ci]
                    # the clip's WAV starts at the clip's place on the timeline, which its words carry
                    origin = (
                        float(
                            ((mine[0].get("clip_metadata") or {}).get("timeline_offset_s")) or 0.0
                        )
                        if mine
                        else 0.0
                    )
                    jobs[ci] = (found[0], 0.0, None, speech_ranges(mine, origin))
                else:
                    problems.append(f"clip_index {ci}: no extracted audio on disk")
            stats, more = measure_ranges(jobs)
            problems += more
        except Exception as exc:  # the audio part never fails the run
            problems.append(str(exc))
        return take_evidence_for_groups(words, groups, audio_stats_by_clip=stats), problems

    try:
        run["take_evidence"], audio_problems = await asyncio.to_thread(compute)
        if audio_problems:
            cuts.add_unverified(
                run,
                [
                    cuts.Unverified(
                        what="take audio evidence (level, clipping, noise floor)",
                        why="not measured for " + "; ".join(audio_problems[:3]),
                    )
                ],
            )
    except Exception as exc:
        log.warning("take evidence failed: %s", exc)
        cuts.add_unverified(
            run,
            [cuts.Unverified(what="take fluency evidence", why=f"could not be computed: {exc}")],
        )
    state.save(run)


async def _audio_cues_stage(
    tl, scrubbed_words: list[dict], run, emit, *, audio_track: int | None = None
) -> list[dict]:
    """v4 Layer Audio — deterministic DSP cues (pauses + RMS + silence).

    Runs post-scrub (and post-shot_tag when both are active). Annotates
    every scrubbed word with an ``audio_cue`` dict the Director prompt
    (Phase 4.3.3) renders as a compact block of significant cues.

    Works off whichever audio source the STT stage produced. Concat STT
    writes a single WAV at ``state.audio_path_for(run_id)``; per-clip
    STT leaves per-clip WAVs under ``<run_id>/`` but no concat — in
    that case we reassemble timeline audio on the fly via
    ``ffmpeg_audio.extract_timeline_audio``.

    Best-effort: if ffmpeg fails, the stage emits ``failed`` but
    returns the unmodified scrubbed words so the pipeline continues.
    """
    from ..analysis.audio_cues import (
        analyze_audio_cues,
        attach_cues_to_transcript,
        summarise_cues,
    )

    await emit(
        run,
        stage="audio_cues",
        status="started",
        message="Computing pause / silence / RMS cues from timeline audio",
    )

    wav_path = state.audio_path_for(run["run_id"])
    if not wav_path.exists():
        # per-clip STT path doesn't produce a concat WAV — build one for
        # cue computation. Small enough that doing it here beats adding
        # a second up-front branch to the analyze pipeline.
        try:
            from ..media.ffmpeg_audio import extract_timeline_audio

            await asyncio.to_thread(extract_timeline_audio, tl, wav_path, audio_track)
        except Exception as exc:
            log.warning("audio_cues: timeline audio extract failed: %s", exc)
            await emit(
                run,
                stage="audio_cues",
                status="failed",
                message=f"could not prepare audio for cues: {exc}",
            )
            return scrubbed_words

    try:
        cue_result = await asyncio.to_thread(
            analyze_audio_cues,
            wav_path,
            scrubbed_words,
            tightness=run.get("tightness"),
            gate="auto",
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.exception("audio_cues stage crashed")
        await emit(
            run,
            stage="audio_cues",
            status="failed",
            message=f"audio cue computation failed: {exc}",
        )
        return scrubbed_words

    # Persist the raw cue list separately for Review-screen consumption,
    # mirroring how shot_tag stores shot_tags alongside the annotated
    # transcript. Keeps the full signal accessible without scanning
    # every transcript word.
    cues = cue_result.cues
    run["audio_cues"] = list(cues)
    # The evidence the cues came from (E-010): the cut snapper and the report read it. An
    # unusable gate leaves ``is_silence_tail`` off every cue and says why under ``unverified``.
    run["audio_gate"] = cue_result.gate.to_dict() if cue_result.gate else None
    run["silences"] = [[round(a, 3), round(b, 3)] for a, b in cue_result.silences]
    run["silence_method"] = cue_result.method  # "vad", "rms_gate" or "fixed" (L8-E-010)
    run["envelope"] = [[round(t, 2), round(db, 1)] for t, db in cue_result.envelope]
    cuts.add_unverified(run, [cuts.Unverified(**u) for u in cue_result.unverified])

    # Attach to BOTH transcript + scrubbed so downstream consumers see
    # them regardless of which word list they read. Attach is a pure
    # function — input lists are not mutated. Parallel cues for the
    # raw transcript only make sense when lengths match (they won't
    # after scrub), so guard on that — scrubbed is what the Director
    # sees anyway.
    if run.get("transcript") and len(run["transcript"]) == len(cues):
        run["transcript"] = attach_cues_to_transcript(run["transcript"], cues)

    annotated = attach_cues_to_transcript(scrubbed_words, cues)
    run["scrubbed"] = annotated
    state.save(run)

    stats = summarise_cues(cues)
    await emit(
        run,
        stage="audio_cues",
        status="complete",
        message=(
            f"Attached audio cues to {stats['words_total']} word(s) "
            f"({stats['silence_tail_hits']} silence tails, "
            f"{stats['significant_pause_hits']} significant pauses)"
        ),
        data=stats,
    )
    # v4 Phase 4.5.4 — structured stage metrics for log aggregators.
    log.info(
        "audio_cues stage complete",
        extra={
            "stage": "audio_cues",
            "word_count": stats["words_total"],
        },
    )
    return annotated


async def run_analyze(
    run_id: str,
    timeline_name: str,
    preset: str = "auto",
    scrub_params: ScrubParams | None = None,
    per_clip_stt: bool = False,
    expected_speakers: int | None = None,
    stt_provider: str | None = None,
    layer_c_enabled: bool = False,
    layer_audio_enabled: bool = False,
    video_track: int | None = None,
    audio_track: int | None = None,
    audio_tracks: list[int] | None = None,
    mix_tracks: bool = False,
    stt_model: str | None = None,
    stt_language: str | None = None,
    stt_refresh: bool = False,
) -> None:
    """Top-level analyze orchestrator.

    Loads state by run_id, runs stages in sequence, emits events. Exceptions
    are caught and converted to a final ``error`` event so the SSE stream
    always terminates cleanly.

    Resolve sections (the only places a Resolve handle is touched; transcription,
    Director, shot-frame extraction, audio cues and boundary validation hold none):
    ``_boilerplate()`` + ``_find_timeline_by_name`` + ``_record_source_identity`` (the
    timeline's id and fingerprint) + ``_record_estimate`` (its item counts) + ``pick_video_track`` / ``pick_audio_tracks``; ``_read_vfr_sources``; the item listing inside
    ``extract_timeline_audio`` (``read_audio_sources``); and
    ``shot_tagger.build_video_item_specs``; with ``audio_tracks`` the track and item reads at
    the start of ``stt.multitrack.transcribe_timeline_tracks`` (``read_audio_tracks``,
    ``build_clip_audio_specs``, ``_track_name``).

    ``audio_tracks`` (two or more 1-based audio tracks, L8-E-038): each is transcribed on its
    own and the words are merged by timeline time with a ``track`` label and the track's speaker
    id (``mix_tracks`` mixes them down and transcribes once). One entry is the same as
    ``audio_track``. ``stt_model`` / ``stt_language`` override the provider's defaults.
    """
    run = state.load(run_id)
    if run is None:
        log.error("run_analyze: run_id %s not found", run_id)
        return
    run["status"] = "running"
    state.save(run)

    # Hoisted out of the try so the cancel/exception handlers can reach
    # it even if cancellation fires before the parallel kick-off line.
    shot_tag_task: asyncio.Task | None = None

    try:
        # Lazy import Resolve bridge — avoids import-time Resolve dependency for tests
        from ...resolve import _boilerplate  # noqa: PLC0415

        _, project, _ = _boilerplate()
        tl = _find_timeline_by_name(project, timeline_name)
        if tl is None:
            await state.emit(
                run,
                stage="error",
                status="failed",
                message=f"Timeline '{timeline_name}' not found in project",
            )
            run["status"] = "failed"
            run["error"] = f"timeline '{timeline_name}' not found"
            state.save(run)
            return

        _record_source_identity(run, tl)
        state.raise_if_cancelled(run_id)

        # Auto-pick source tracks from the timeline, or honour explicit
        # overrides from AnalyzeRequest. The resolved indices are
        # persisted on the run state so build-plan reads them without
        # re-detecting.
        from ..resolve_ops.track_picker import (
            NoDialogueTrackError,
            NoSourceTrackError,
            pick_audio_tracks,
            pick_video_track,
        )

        try:
            picked_video = video_track or pick_video_track(tl)
        except NoSourceTrackError as exc:
            await state.emit(
                run,
                stage="vfr_check",
                status="failed",
                message=f"No source video: {exc}",
            )
            run["status"] = "failed"
            run["error"] = "no_video_track"
            state.save(run)
            await state.emit(run, stage="done", status="failed", message="halted")
            return

        tracks = list(dict.fromkeys(int(t) for t in audio_tracks or []))
        multitrack = len(tracks) >= 2
        if len(tracks) == 1 and not audio_track:
            audio_track = tracks[0]
        try:
            picked_audio = tracks[0] if multitrack else audio_track or pick_audio_tracks(tl)[0]
        except NoDialogueTrackError as exc:
            await state.emit(
                run,
                stage="vfr_check",
                status="failed",
                message=(
                    f"No dialogue track: {exc} Put the dialogue on an audio track, "
                    "or pick one on the Preset screen."
                ),
            )
            run["status"] = "failed"
            run["error"] = "no_audio_track"
            state.save(run)
            await state.emit(run, stage="done", status="failed", message="halted")
            return

        run["video_track"] = int(picked_video)
        run["audio_track"] = int(picked_audio)
        if multitrack:
            run["audio_tracks"] = tracks
        _record_estimate(
            run,
            tl,
            {
                "layer_c_enabled": layer_c_enabled,
                "layer_audio_enabled": layer_audio_enabled,
                "stt_provider": stt_provider,
                "stt_model": stt_model,
                "per_clip_stt": per_clip_stt,
            },
        )
        if multitrack and isinstance(run.get("estimate"), dict):
            run["estimate"].setdefault("assumptions", []).append(
                f"stt: priced for one audio track; {len(tracks)} tracks are transcribed, "
                f"so about {len(tracks)}x that audio is billed"
            )
        state.save(run)
        log.info(
            "run_analyze: using V%d + A%d for run %s",
            picked_video,
            picked_audio,
            run_id,
        )

        if not await _vfr_check(tl, run, state.emit, video_track=picked_video):
            run["status"] = "failed"
            run["error"] = "vfr_detected"
            state.save(run)
            await state.emit(run, stage="done", status="failed", message="halted on VFR")
            return

        state.raise_if_cancelled(run_id)

        # Phase A — kick shot_tag off in the background the moment VFR
        # passes so its 13-call vision batch overlaps with audio_extract
        # → STT → speakers → scrub. Collect-only here; the merge into
        # transcript/scrubbed happens after scrub finishes so the
        # annotated arrays are built off the post-scrub words.
        if layer_c_enabled:
            shot_tag_task = asyncio.create_task(
                _shot_tag_collect(tl, run, state.emit, video_track=picked_video),
                name=f"shot_tag:{run_id}",
            )

        # Helper closure — bail out cleanly when the STT chain fails, and
        # cancel the parallel shot_tag task so it doesn't keep burning
        # Gemini calls on a doomed run.
        async def _abort_chain(error_key: str, msg: str) -> None:
            run["status"] = "failed"
            run["error"] = error_key
            state.save(run)
            if shot_tag_task is not None and not shot_tag_task.done():
                shot_tag_task.cancel()
            await state.emit(run, stage="done", status="failed", message=msg)

        if multitrack:
            # L8-E-038: one transcript from several dialogue tracks. The speaker is the track
            # (the mic), so the speaker-count reconciliation does not apply.
            words = await _transcribe_multitrack(
                tl,
                run,
                state.emit,
                tracks,
                per_clip=per_clip_stt,
                mix=mix_tracks,
                stt_provider=stt_provider,
                stt_model=stt_model,
                stt_language=stt_language,
            )
            if words is None:
                await _abort_chain("multitrack_stt_failed", "halted on multi-track STT")
                return
            if expected_speakers:
                run["speaker_reconciliation"] = {
                    "expected_speakers": expected_speakers,
                    "strategy": "by_track",
                    "reasoning": "multi-track transcript: each track is one speaker (S1, S2, ...)",
                }
                state.save(run)
        elif per_clip_stt:
            # v2-6: skip the global concat, run STT per timeline item, and
            # attach clip_index + clip_metadata to every word.
            words = await _transcribe_per_clip(
                tl,
                run,
                state.emit,
                stt_provider=stt_provider,
                audio_track=picked_audio,
                stt_model=stt_model,
                stt_language=stt_language,
                stt_refresh=stt_refresh,
            )
            if words is None:
                await _abort_chain("per_clip_stt_failed", "halted on per-clip STT")
                return
            state.raise_if_cancelled(run_id)
            # Cross-clip speaker reconciliation — only runs when the user
            # supplied a count, so v2-6 legacy behaviour (raw per-clip IDs)
            # stays the default.
            if expected_speakers:
                words = await _reconcile_speakers(
                    words,
                    expected_speakers,
                    run,
                    state.emit,
                )
        else:
            audio_result = await _extract_audio(tl, run, state.emit, audio_track=picked_audio)
            if audio_result is None:
                await _abort_chain("audio_extract_failed", "halted on audio extract")
                return
            wav_path, audio_duration_s = audio_result

            state.raise_if_cancelled(run_id)

            words = await _transcribe(
                wav_path,
                audio_duration_s,
                run,
                state.emit,
                stt_provider=stt_provider,
                stt_model=stt_model,
                stt_language=stt_language,
            )
            if words is None:
                await _abort_chain("stt_failed", "halted on STT")
                return
            # Solo-speaker collapse works for concat STT too: Gemini
            # sometimes invents S2/S3 on single-speaker content. Multi-
            # speaker hints are a no-op on concat STT (global IDs already).
            if expected_speakers:
                words = await _reconcile_speakers(
                    words,
                    expected_speakers,
                    run,
                    state.emit,
                )

        state.raise_if_cancelled(run_id)

        scrubbed = await _scrub_stage(words, scrub_params or ScrubParams(), run, state.emit)
        await _take_evidence_stage(words, run)

        # Phase A — join the parallel shot_tag work. ``_shot_tag_collect``
        # already emitted started/progress/failed events; we only need to
        # await the result and run the merge synchronously so the
        # transcript / scrubbed mutations don't race anything.
        if shot_tag_task is not None:
            state.raise_if_cancelled(run_id)
            try:
                collected = await shot_tag_task
            except asyncio.CancelledError:
                # Outer cancel is propagating — let it through the same
                # except block as before.
                raise
            if collected is not None:
                tagged_all, stats = collected
                scrubbed = await _shot_tag_attach(tagged_all, stats, scrubbed, run, state.emit)

        if layer_audio_enabled and multitrack:
            # The silence gate and the cue envelope are measured on one track's audio; words
            # spoken on another track would read as silence. Say so instead of guessing.
            cuts.add_unverified(
                run,
                [
                    cuts.Unverified(
                        what="audio cues",
                        why="not computed for a multi-track transcript (the gate is measured "
                        "on one track)",
                    )
                ],
            )
            state.save(run)
        elif layer_audio_enabled:
            state.raise_if_cancelled(run_id)
            await _audio_cues_stage(tl, scrubbed, run, state.emit, audio_track=picked_audio)

        run["status"] = "done"
        state.save(run)
        await state.emit(
            run,
            stage="done",
            status="complete",
            message="Analyze complete — ready for configure step",
        )

    except asyncio.CancelledError:
        # User cancelled via /cancel. The endpoint already pushed a
        # `cancelled` event and wrote status=cancelled. Emit one more
        # terminal event here so SSE clients that resume mid-run get a
        # clean stage=cancelled terminator even if the endpoint's
        # queue.put raced with their subscribe. emit() is idempotent
        # enough — it appends to events and persists under the lock.
        log.info("Pipeline cancelled for run %s", run_id)
        if shot_tag_task is not None and not shot_tag_task.done():
            shot_tag_task.cancel()
        try:
            await state.emit(
                run,
                stage="cancelled",
                status="cancelled",
                message="pipeline exited on cancel",
            )
        except Exception:  # pragma: no cover — best-effort
            log.exception("Failed to emit terminal cancelled event for %s", run_id)
        raise
    except Exception as exc:
        log.exception("Pipeline crashed")
        if shot_tag_task is not None and not shot_tag_task.done():
            shot_tag_task.cancel()
        run["status"] = "failed"
        run["error"] = str(exc)
        state.save(run)
        await state.emit(run, stage="error", status="failed", message=str(exc))
        await state.emit(run, stage="done", status="failed", message="crashed")
