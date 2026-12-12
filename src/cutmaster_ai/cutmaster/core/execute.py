"""Execute a build-plan against Resolve — snapshot, build timeline, drop markers.

This is the only mutating step in the pipeline. Before running it the caller
must have a completed ``run["plan"]`` produced by the Director + Marker +
resolve_segments chain (Phase 4).

Safeguards:
  - Pre-flight: verify the source timeline still exists and fps matches the
    timeline that will be created.
  - Snapshot: export the project to a ``.drp`` before any mutation
    (restorable through Resolve's Project Manager if the user hates the cut).
  - New timeline only: never edit the source timeline in place.
  - Unique name: if ``<timeline>_AI_Cut`` already exists, append a suffix.

Reads ``run["plan"]["resolved_segments"]`` as the append order. Maps marker
timestamps from the ORIGINAL timeline's time domain to the NEW timeline's
time domain (since selected segments are concatenated, identical content
lands at different clock times).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ... import compat, readback
from ...addressing import walk_clips
from ...errors import ResolveError, TimelineSwitchFailed
from ...resolve import _boilerplate
from ..analysis import captions
from ..media.formats import FormatSpec, get_format
from ..media.time_mapping import map_source_to_new_timeline, remap_words_to_new_timeline
from ..resolve_ops.secondary_tracks import collect_secondary_track_overlaps
from ..resolve_ops.segments import ResolvedCutSegment
from ..resolve_ops.subclips import append_subclips_with_ranges
from .pipeline import _find_timeline_by_name
from .snapshot import SnapshotUnavailable, snapshot_project

log = logging.getLogger("cutmaster-ai.cutmaster.execute")


class ExecuteError(RuntimeError):
    """Raised when execute fails pre-flight or mid-build."""


class ExecuteCancelled(RuntimeError):
    """Raised when the user cancelled mid-build via /cancel.

    The partially-assembled timeline (if any) has already been deleted by
    ``execute_plan`` before this is raised; the snapshot is preserved.
    """


def _check_cancel(cancel_check: Callable[[], bool] | None, stage: str) -> None:
    """Raise :class:`ExecuteCancelled` if the caller's flag is set."""
    if cancel_check is not None and cancel_check():
        raise ExecuteCancelled(f"execute cancelled during {stage}")


def _unique_timeline_name(project, base: str) -> str:
    """Return ``base`` (or ``base_N``) that doesn't collide with an existing timeline."""
    existing: set[str] = set()
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t:
            existing.add(t.GetName())
    if base not in existing:
        return base
    n = 2
    while f"{base}_{n}" in existing:
        n += 1
    return f"{base}_{n}"


def _set_current_checked(project, tl) -> None:
    """Make ``tl`` current and prove it by reading the current timeline's id back.

    ``SetCurrentTimeline`` can answer True and stay put (or False and stay put);
    appending after that would write the cut into the user's source timeline.
    """
    try:
        readback.set_current_timeline_checked(project, tl)
    except TimelineSwitchFailed as exc:
        raise ExecuteError(str(exc)) from exc


def _discard_failed_build(project, media_pool, new_tl, starting) -> None:
    """Delete a half-built timeline and put the user back on the one they started on.

    Resolve picks "another" current timeline after a delete (in practice the last
    in the list), so the starting timeline is restored explicitly. Failures here
    are logged, never raised: the caller is already unwinding a real error.
    """
    try:
        deleted = media_pool.DeleteTimelines([new_tl])
        if not deleted:
            log.warning("execute: DeleteTimelines returned %r for the failed build", deleted)
    except Exception as exc:
        log.warning("execute: could not delete the failed build (%s)", exc)
    if starting is None:
        return
    try:
        current = project.GetCurrentTimeline()
        if not current or current.GetUniqueId() != starting.GetUniqueId():
            _set_current_checked(project, starting)
    except Exception as exc:
        log.warning("execute: could not restore the starting timeline (%s)", exc)


def _apply_format(new_tl, spec: FormatSpec) -> dict[str, Any]:
    """Set the cut timeline's resolution to the target format and read it back.

    Timelines inherit resolution from the project by default; we flip
    ``useCustomSettings`` first so our width/height take effect without
    touching project-wide settings (which would affect the source
    timeline too). ``SetSettings`` reports failure by returning False, so the
    width and height are read back: the result carries
    ``{requested, readback, verified}`` and a mismatch sets
    ``resolution_warning`` instead of passing a 16:9 cut off as ``vertical_short``.
    """
    result: dict[str, Any] = {
        "format": spec.key,
        "width": spec.width,
        "height": spec.height,
    }
    custom = {
        "useCustomSettings": "1",
        "timelineResolutionWidth": str(spec.width),
        "timelineResolutionHeight": str(spec.height),
    }
    problem: str | None = None
    try:
        written = compat.set_settings(new_tl, custom)
        if not written:
            # Some builds want the custom-settings switch applied before the size keys.
            written = compat.set_settings(new_tl, {"useCustomSettings": "1"})
            if written:
                written = compat.set_settings(
                    new_tl,
                    {k: v for k, v in custom.items() if k != "useCustomSettings"},
                )
        if not written:
            problem = f"SetSettings refused {written.failed_key!r}"
    except Exception as exc:  # pragma: no cover — Resolve edge case
        log.warning("execute: could not set timeline resolution (%s)", exc)
        problem = str(exc)

    def _read() -> dict | None:
        settings = compat.get_settings(new_tl)
        got = {
            "width": settings.get("timelineResolutionWidth"),
            "height": settings.get("timelineResolutionHeight"),
        }
        return None if all(v is None for v in got.values()) else got

    check = readback.verify_by_readback(None, _read, {"width": spec.width, "height": spec.height})
    result.update(
        requested=check["requested"], readback=check["readback"], verified=check["verified"]
    )
    if problem:
        result["resolution_warning"] = problem
    elif check["verified"] is False:
        result["resolution_warning"] = (
            f"timeline reads {check['readback']} after the write, not {spec.width}x{spec.height}"
        )
    return result


def _timeline_fps_or_raise(tl, what: str) -> float:
    raw = compat.get_setting(tl, "timelineFrameRate")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ExecuteError(f"{what}: frame rate is unreadable ({raw!r})") from exc


def _write_captions_file(
    kept_words: list[dict],
    snapshot_path: str,
) -> dict[str, Any]:
    """Build caption lines from kept (already-remapped) words and write an SRT."""
    if not kept_words:
        return {"lines": 0, "path": None}
    lines = captions.build_caption_lines(kept_words)
    if not lines:
        return {"lines": 0, "path": None}
    srt_path = Path(snapshot_path).with_suffix(".srt")
    captions.write_srt(lines, srt_path)
    return {"lines": len(lines), "path": str(srt_path)}


def _subtitle_append_blocked(resolve) -> str | None:
    """Return a non-empty reason (the version text) when SRT append must be skipped, else None.

    Appending a subtitle-type MediaPoolItem aborts the Resolve process on 21.x
    (assertion ``Sm2MpObject.cpp:546``); ``try/except`` cannot catch that. Blocked
    when the major version is >= 21 or the version cannot be read.
    """
    try:
        raw = resolve.GetVersionString()
    except Exception:
        raw = None
    text = str(raw).strip() if raw is not None else ""
    match = re.match(r"(\d+)", text)
    if match is None:
        return text or "unknown"
    if int(match.group(1)) >= 21:
        return text
    return None


def _ensure_tracks(new_tl, track_type: str, wanted: int) -> tuple[bool, str | None]:
    """Add tracks until ``wanted`` exist, bounded by the number missing.

    Reads the count back after every ``AddTrack`` and stops with a reason when
    a call returns False or the count does not move, instead of looping forever.
    """
    have = int(new_tl.GetTrackCount(track_type) or 0)
    for _ in range(max(0, wanted - have)):
        if track_type == "audio":
            added = new_tl.AddTrack("audio", "stereo")
        else:
            added = new_tl.AddTrack(track_type)
        now = int(new_tl.GetTrackCount(track_type) or 0)
        if not added or now <= have:
            return (
                False,
                f"AddTrack({track_type!r}) did not add a track (have {now}, wanted {wanted})",
            )
        have = now
    return True, None


def _append_secondary_layers(
    project, media_pool, source_tl, new_tl, resolved: list[dict], build: str | None
) -> tuple[int, list[str]]:
    """v6 secondary pass: carry V2+/A2+ items into the cut. Never raises for Resolve refusals.

    The V1+A1 cut is already in place, so every problem here is a warning.
    Returns ``(appended, warnings)``.
    """
    resolved_models = [ResolvedCutSegment(**piece) for piece in resolved]
    segments, warnings = collect_secondary_track_overlaps(source_tl, new_tl, resolved_models)
    if not segments:
        return 0, warnings

    def skip(reason: str) -> tuple[int, list[str]]:
        warnings.append(f"secondary-track pass skipped: {reason}")
        return 0, warnings

    # AppendToTimeline writes to the current timeline; a refused switch skips this
    # pass rather than appending into whatever timeline is current.
    try:
        _set_current_checked(project, new_tl)
    except ExecuteError as exc:
        return skip(str(exc))

    # CreateEmptyTimeline defaults to 1V/1A. AppendToTimeline with a trackIndex
    # pointing at a non-existent track lands on track 1, so add tracks up to the
    # highest index the helper requested before appending.
    max_v = max((s["track_index"] for s in segments if s["media_type"] == "video"), default=1)
    max_a = max((s["track_index"] for s in segments if s["media_type"] == "audio"), default=1)
    tracks_ok, reason = _ensure_tracks(new_tl, "video", max_v)
    if tracks_ok:
        tracks_ok, reason = _ensure_tracks(new_tl, "audio", max_a)
    if not tracks_ok:
        return skip(str(reason))

    try:
        result = append_subclips_with_ranges(
            project, media_pool, segments, timeline=new_tl, build=build
        )
    except Exception as exc:
        return skip(str(exc))
    warnings.extend(result.get("errors", []))
    warnings.extend(result.get("warnings", []))
    return int(result.get("appended", 0)), warnings


def _populate_subtitle_track(resolve, media_pool, new_tl, srt_path: str) -> dict[str, Any]:
    """Best-effort: import the SRT and drop it onto a new subtitle track.

    Resolve 21's scripting README exposes no ``Timeline.ImportSubtitles*``
    method, so we route through the MediaPool: ``ImportMedia`` accepts .srt
    paths (Resolve treats them as subtitle-typed MediaPoolItems) and
    ``AppendToTimeline`` with an explicit ``trackIndex`` drops the clip onto
    the subtitle track we just added. Older builds occasionally exposed
    ``ImportSubtitlesFromFile`` on the Timeline — we probe for those too,
    just in case.

    A missing subtitle track doesn't fail the whole run: the SRT on disk
    remains the authoritative artefact.

    Gated off on Resolve 21+ (and when the version is unreadable): the append
    can abort the Resolve process, so the SRT is left beside the timeline.
    """
    blocked = _subtitle_append_blocked(resolve)
    if blocked is not None:
        return {
            "ok": False,
            "gated": True,
            "resolve_version": blocked,
            "reason": (
                "Subtitle-track import is disabled on Resolve 21.0+ (appending an SRT "
                f"clip can abort Resolve). The SRT is at {srt_path}; import it in the "
                "Media Pool and drag it onto a subtitle track (style the subtitle "
                "track once in the UI first)."
            ),
        }
    try:
        added = new_tl.AddTrack("subtitle")
    except Exception as exc:  # pragma: no cover — API quirk
        return {"ok": False, "reason": f"AddTrack('subtitle') raised: {exc}"}
    if not added:
        return {"ok": False, "reason": "AddTrack('subtitle') returned False"}

    # Legacy Timeline-level probe first — if a build happens to expose it,
    # it's the cleanest path.
    for method_name in ("ImportSubtitlesFromFile", "ImportSubtitles"):
        method = getattr(new_tl, method_name, None)
        if callable(method):
            try:
                ok = method(srt_path)
                if ok:
                    return {"ok": True, "method": method_name}
            except Exception as exc:  # pragma: no cover — API quirk
                log.info("execute: %s raised (%s); falling back", method_name, exc)

    # MediaPool path (the documented Resolve 21 route).
    try:
        items = compat.import_media(media_pool, [srt_path]) or []
    except Exception as exc:  # pragma: no cover — API quirk
        return {"ok": False, "reason": f"ImportMedia(srt) raised: {exc}"}
    if not items:
        return {"ok": False, "reason": "ImportMedia returned no MediaPoolItems for SRT"}

    sub_idx = 0
    try:
        sub_idx = int(new_tl.GetTrackCount("subtitle") or 0)
    except Exception:  # pragma: no cover
        sub_idx = 0

    clip_info: dict[str, Any] = {"mediaPoolItem": items[0]}
    if sub_idx:
        clip_info["trackIndex"] = sub_idx
    try:
        appended = compat.append_to_timeline(media_pool, clip_info) or []
    except Exception as exc:  # pragma: no cover — API quirk
        return {"ok": False, "reason": f"AppendToTimeline(srt) raised: {exc}"}
    if not appended:
        return {
            "ok": False,
            "reason": "AppendToTimeline returned no items for SRT MediaPoolItem",
        }
    return {"ok": True, "method": "MediaPool.ImportMedia+AppendToTimeline"}


def _drop_safe_zones(new_tl, spec: FormatSpec) -> dict[str, Any]:
    """Drop platform-UI safe-zone guides. Best-effort, non-fatal.

    Resolve's scripting API for inserting generators at specific positions
    is version-dependent; we attempt ``InsertGeneratorIntoTimeline`` and
    fall back to reporting skipped if the API doesn't cooperate. Full
    implementation slated for the v2-10 manual spike once the correct
    method signatures are confirmed against a live Resolve install.
    """
    zones = spec.safe_zones
    if all(
        pct <= 0
        for pct in (
            zones.top_pct,
            zones.bottom_pct,
            zones.left_pct,
            zones.right_pct,
        )
    ):
        return {"added": 0, "reason": "format declares no safe zones"}
    insert = getattr(new_tl, "InsertGeneratorIntoTimeline", None)
    if not callable(insert):
        return {
            "added": 0,
            "reason": "InsertGeneratorIntoTimeline unavailable — manual spike pending",
        }
    # Placeholder: we know which zones to cover but the generator needs
    # explicit size + position parameters that are not uniformly exposed
    # across Resolve versions. Track as v2-10 follow-up.
    return {
        "added": 0,
        "reason": "safe-zone generator placement requires Resolve-version spike",
    }


def execute_plan(
    run: dict,
    name_suffix: str = "_AI_Cut",
    custom_name: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict:
    """Build the cut timeline in Resolve. Returns a summary dict.

    ``name_suffix`` drives the new timeline's name (``<source><suffix>``).
    v2-4 Clip Hunter passes ``_AI_Clip_N`` so each candidate lands on a
    distinct timeline instead of colliding with the v1 default.

    ``custom_name`` — when provided (and non-empty), the new timeline uses
    this name directly, ignoring ``name_suffix``. Still uniqueified so a
    name collision with an existing timeline gets a numeric suffix instead
    of failing.

    ``cancel_check`` — optional zero-arg callable returning True when the
    caller has requested cancellation. Polled between major steps. On
    True, any partially-assembled timeline is deleted and
    :class:`ExecuteCancelled` is raised. The .drp snapshot is preserved
    either way.

    Raises :class:`ExecuteError` on any pre-flight or build failure, or
    :class:`ExecuteCancelled` if ``cancel_check`` returned True. When the build
    fails after the new timeline exists, it is deleted and the timeline the user
    started on is made current again.

    Resolve section: everything from ``_boilerplate()`` to the return. See the
    comment at its start for what is and is not Resolve work.
    """
    plan = run.get("plan")
    if not plan:
        raise ExecuteError("run has no plan — call /cutmaster/build-plan first")

    resolved: list[dict] = plan.get("resolved_segments") or []
    if not resolved:
        raise ExecuteError("plan has no resolved_segments")

    markers: list[dict] = (plan.get("markers") or {}).get("markers") or []
    user_settings: dict = plan.get("user_settings") or {}

    # v2-10 fields, all optional — fall back to v1 defaults.
    try:
        fmt_spec = get_format(user_settings.get("format") or "horizontal")
    except KeyError:
        fmt_spec = get_format("horizontal")
    captions_enabled = bool(user_settings.get("captions_enabled"))
    safe_zones_enabled = bool(user_settings.get("safe_zones_enabled"))

    # ---- Resolve section: everything from here to the return touches Resolve
    # (snapshot, timeline create, appends, markers, caption import, restores).
    # The route runs it as one ``asyncio.to_thread``, so one gate hold covers it
    # (L9-E-007). Plan validation above and the SRT file write are the only
    # non-Resolve work in this function.
    resolve, project, media_pool = _boilerplate()

    # 1. Pre-flight
    source_tl = _find_timeline_by_name(project, run["timeline_name"])
    if source_tl is None:
        raise ExecuteError(
            f"Source timeline '{run['timeline_name']}' not found (renamed or deleted since analyze)"
        )

    source_fps = _timeline_fps_or_raise(source_tl, "source timeline")

    # Every planned segment must still resolve to a media pool item. Checking
    # now means a missing source costs no timeline create/delete, and the cut
    # is never silently shortened (every later marker, caption and secondary
    # layer position assumes the planned cursor).
    segments_payload: list[dict] = [
        {
            "source_item_id": piece["source_item_id"],
            "start_frame": piece["source_in_frame"],
            "end_frame": piece["source_out_frame"],
            "track_index": 1,
            "media_type": "both",
        }
        for piece in resolved
    ]
    pool_ids = {clip.GetUniqueId() for _, clip in walk_clips(media_pool.GetRootFolder())}
    unresolved = sorted(
        {str(seg["source_item_id"]) for seg in segments_payload} - {str(i) for i in pool_ids}
    )
    if unresolved:
        raise ExecuteError(
            "segments not placed: source media pool item(s) not found: " + ", ".join(unresolved)
        )

    _check_cancel(cancel_check, "pre-snapshot")

    # 2. Snapshot (before any mutation)
    log.info("execute: snapshotting project before build")
    try:
        snap = snapshot_project(resolve, project, label=f"pre_cutmaster_{run['run_id']}")
    except SnapshotUnavailable as exc:
        raise ExecuteError(str(exc)) from exc

    _check_cancel(cancel_check, "post-snapshot")

    # 3. Create new timeline. CreateEmptyTimeline switches the current timeline,
    # so note where the user started and put them back if the build fails.
    starting = project.GetCurrentTimeline()
    base_name = (
        custom_name.strip()
        if custom_name and custom_name.strip()
        else f"{run['timeline_name']}{name_suffix}"
    )
    new_name = _unique_timeline_name(project, base_name)
    new_tl = media_pool.CreateEmptyTimeline(new_name)
    if not new_tl:
        raise ExecuteError(f"CreateEmptyTimeline('{new_name}') returned None")

    try:
        new_fps = _timeline_fps_or_raise(new_tl, "new timeline")
        if abs(new_fps - source_fps) > 0.01:
            raise ExecuteError(
                f"New timeline fps {new_fps} does not match source {source_fps}. "
                "Set Project Settings → Timeline frame rate to match and retry."
            )

        # 3a. Format-specific sizing (v2-10). Applied before append so clips
        # land into a frame of the intended aspect.
        format_info = _apply_format(new_tl, fmt_spec)
        _set_current_checked(project, new_tl)

        _check_cancel(cancel_check, "pre-append")

        # 4. Append segments in order — linked audio follows by default. The
        # target timeline is passed explicitly: the append helper re-checks the
        # current timeline immediately before the call.
        build = resolve.GetVersionString()
        build = build if isinstance(build, str) else None
        append_result = append_subclips_with_ranges(
            project, media_pool, segments_payload, timeline=new_tl, build=build
        )
        if append_result["errors"]:
            raise ExecuteError("segments not placed: " + "; ".join(append_result["errors"]))
        if append_result["appended"] == 0:
            raise ExecuteError(
                f"AppendToTimeline returned 0 items. errors={append_result.get('errors')}"
            )

        # v6 — Layer preservation: carry V2+/A2+ items overlapping picked ranges.
        # Opt-in via user_settings.preserve_secondary_tracks (default off).
        # Failures here are non-fatal — the V1+A1 cut is already in place, so
        # log + continue rather than rolling back. Phase 1 scope: skip
        # speed-ramped segments (deferred). See Implementation/cutmaster_ai/v6/.
        secondary_appended = 0
        secondary_warnings: list[str] = []
        if user_settings.get("preserve_secondary_tracks"):
            secondary_appended, secondary_warnings = _append_secondary_layers(
                project, media_pool, source_tl, new_tl, resolved, build
            )

        _check_cancel(cancel_check, "post-append")
    except ResolveError as exc:
        _discard_failed_build(project, media_pool, new_tl, starting)
        # A typed Resolve refusal (bad clip info, a write that did not take) reaches the
        # panel as a 400 with its reason, like every other build failure.
        raise ExecuteError(str(exc)) from exc
    except Exception:
        _discard_failed_build(project, media_pool, new_tl, starting)
        raise

    # 5. Drop markers mapped to the new timeline's time domain.
    #
    # NOTE: Timeline.AddMarker(frameId, ...) takes a frame RELATIVE to the
    # timeline's start (0-based within the timeline), NOT an absolute
    # timeline frame. GetMarkers() returns the same relative keys. Passing
    # the absolute frame (86400 + offset) parks markers an hour past the
    # end of the timeline where Resolve's UI doesn't render them.
    markers_added = 0
    markers_skipped: list[dict[str, Any]] = []

    for marker in markers:
        at_s = float(marker.get("at_s", 0.0))
        new_pos_s = map_source_to_new_timeline(resolved, at_s)
        if new_pos_s is None:
            markers_skipped.append(
                {
                    "name": marker.get("name"),
                    "original_at_s": at_s,
                    "reason": "falls between selected segments (cut out)",
                }
            )
            continue

        new_frame = round(new_pos_s * new_fps)  # relative, not absolute
        ok = new_tl.AddMarker(
            new_frame,
            marker.get("color") or "Blue",
            marker.get("name") or "",
            marker.get("note") or "",
            int(marker.get("duration_frames") or 1),
        )
        if ok:
            markers_added += 1
        else:
            markers_skipped.append(
                {
                    "name": marker.get("name"),
                    "original_at_s": at_s,
                    "new_frame": new_frame,
                    "reason": "AddMarker returned False (duplicate frame?)",
                }
            )

    # 6. Captions (v2-10). Build caption lines from the transcript the
    # Director saw, restricted to words that survived the cut, then write
    # an SRT next to the snapshot and best-effort populate a subtitle
    # track. The basis switch matters in assembled + takes_already_scrubbed
    # mode: the Director picked spans on the raw transcript, so captions
    # must come from raw — otherwise they'd show a polished subset that
    # doesn't match the word-indices the plan referenced.
    caption_info: dict[str, Any] = {"enabled": captions_enabled}
    if captions_enabled:
        transcript_basis = (
            run.get("transcript")
            if user_settings.get("takes_already_scrubbed")
            else run.get("scrubbed")
        ) or []
        kept_words = remap_words_to_new_timeline(transcript_basis, resolved)
        caption_info["basis"] = "raw" if user_settings.get("takes_already_scrubbed") else "scrubbed"
        caption_info.update(_write_captions_file(kept_words, snap["path"]))
        if caption_info.get("path"):
            caption_info["subtitle_track"] = _populate_subtitle_track(
                resolve, media_pool, new_tl, caption_info["path"]
            )

    # 7. Safe-zone guides (v2-10). Opt-in; no-ops on horizontal format.
    safe_zone_info: dict[str, Any] = {"enabled": safe_zones_enabled}
    if safe_zones_enabled:
        safe_zone_info.update(_drop_safe_zones(new_tl, fmt_spec))

    return {
        "new_timeline_name": new_name,
        "appended": append_result["appended"],
        "append_errors": append_result.get("errors") or [],
        "markers_added": markers_added,
        "markers_skipped": markers_skipped,
        "snapshot_path": snap["path"],
        "snapshot_size_kb": snap["size_kb"],
        "format": format_info,
        "captions": caption_info,
        "safe_zones": safe_zone_info,
        "secondary_layers": {
            "enabled": bool(user_settings.get("preserve_secondary_tracks")),
            "appended": secondary_appended,
            "warnings": secondary_warnings,
        },
    }
