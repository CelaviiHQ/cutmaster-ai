"""Stamp shot metadata on a cut timeline (markers + smart-bin metadata).

Resolve's TimelineItem has no per-item Description/Keywords field —
``hasattr(item, "SetMetadata")`` lies (the attribute exists but raises
on call) and ``item.GetProperty()`` is transform-only. The only two
viable persistence surfaces are:

1. **TimelineItem.AddMarker(frame, color, name, note, duration, customData)**
   — per-item, scoped to this cut, queryable via ``GetMarkers()``,
   removable via ``DeleteMarkerByCustomData()``. We use this for the
   structured per-cut record. The ``customData`` payload is a JSON
   blob namespaced under ``CM_NAMESPACE`` so re-stamping locates and
   removes prior CutMaster markers without touching editor markers.

2. **MediaPoolItem.SetMetadata({"Keywords": ..., "Description": ...})** — the
   only surface that powers Resolve's smart-bin search ("Keyword
   contains closeup"). The catch: it propagates to every timeline
   instance of that source clip. Editors who don't want their source
   metadata touched can pass ``touch_media_pool=False``.

Both reuse the cached tags written by analyze (no new vision calls).
Idempotent: re-running cleans up prior CutMaster markers first and
rewrites only its own text: the keyword tokens it recorded last time
(``cutmaster.owned_keywords`` third-party metadata) and the ``[CutMaster]``
line of the Description. Editor-set keywords, description lines and
Comments are kept.

Resolve itself records what was stamped: ``cutmaster.analysis_signature`` (a hash of the
cached tags' signatures and the summary written, :mod:`core.cache_sig`) and
``cutmaster.analysed_at`` go into third-party metadata in the same call as the owned
keywords. A later run compares the signature it would write with the recorded one and skips an
item whose stamp is already current (``action="skipped_current"``), so "these tags are
current" is read from Resolve, not from a side cache.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ... import compat
from ..core import cache_sig
from . import shot_tagger

log = logging.getLogger("cutmaster-ai.cutmaster.shot_metadata_stamper")


# Marker payloads land under this namespace in ``customData`` so re-stamps
# can locate prior CutMaster markers without disturbing editor markers.
CM_NAMESPACE = "cutmaster.shot.v1"

# Marker color used for shot-tag stamps. Lavender is rarely used by
# editors for narrative work, so collisions with manual markers are
# unlikely — and the customData namespace is the actual idempotency key.
MARKER_COLOR = "Lavender"

# Description prefix lets editors recognise CutMaster-stamped clips at
# a glance and lets us idempotently rewrite our own line without
# touching anything an editor wrote before / after.
DESCRIPTION_PREFIX = "[CutMaster]"


@dataclass
class StampResult:
    """One row per timeline item examined."""

    item_index: int  # 0-based on the cut timeline's video track
    action: str  # "stamped" | "skipped_no_tags" | "skipped_unknown" | "skipped_current"
    shot_type: str | None = None
    framing: str | None = None
    gesture_intensity: str | None = None
    notable: str | None = None
    marker_added: bool = False
    media_pool_updated: bool = False
    media_pool_clip_name: str | None = None
    #: A cached tag was made by another model, prompt or source file than a tag made now.
    tags_stale: bool = False


def _summarise_tags(tags: list[shot_tagger.ShotTag]) -> dict[str, Any] | None:
    """Pick the modal tag set across cached samples.

    Returns the modal `shot_type`, `framing`, `gesture_intensity`, mean
    `visual_energy`, and the most common non-empty `notable` (or None).
    """
    if not tags:
        return None
    types = [t.shot_type for t in tags]
    framings = [t.framing for t in tags]
    gestures = [t.gesture_intensity for t in tags]
    energies = [t.visual_energy for t in tags]
    notables = [t.notable for t in tags if t.notable]

    modal_type, _ = Counter(types).most_common(1)[0]
    modal_framing, _ = Counter(framings).most_common(1)[0]
    modal_gesture, _ = Counter(gestures).most_common(1)[0]
    notable = Counter(notables).most_common(1)[0][0] if notables else None
    avg_energy = round(sum(energies) / len(energies)) if energies else 0

    return {
        "shot_type": modal_type,
        "framing": modal_framing,
        "gesture_intensity": modal_gesture,
        "visual_energy": avg_energy,
        "notable": notable,
    }


def _format_human(summary: dict[str, Any]) -> str:
    """Compact human line for marker name + Description."""
    parts = [summary["shot_type"]]
    if summary["framing"] != "unknown":
        parts.append(summary["framing"])
    if summary["gesture_intensity"] != "unknown":
        parts.append(summary["gesture_intensity"])
    parts.append(f"energy {summary['visual_energy']}")
    out = " · ".join(parts)
    if summary["notable"]:
        out = f"{out} · {summary['notable']}"
    return out


def _format_keywords(summary: dict[str, Any]) -> str:
    """Comma-separated keywords for smart-bin search."""
    bits = [summary["shot_type"]]
    if summary["framing"] != "unknown":
        bits.append(summary["framing"])
    if summary["gesture_intensity"] != "unknown":
        bits.append(summary["gesture_intensity"])
    return ", ".join(bits)


def _list_cm_marker_frames(item: Any) -> list[int]:
    """Return the frame indices of every CutMaster marker on ``item``.

    Reads ``GetMarkers()`` (``{frame: {color, name, note, customData,
    duration}}``) and filters by ``customData`` namespace prefix.
    """
    try:
        markers = item.GetMarkers() or {}
    except Exception as exc:
        log.debug("GetMarkers failed: %s", exc)
        return []
    out: list[int] = []
    for frame, payload in markers.items():
        cd = (payload or {}).get("customData") or ""
        if isinstance(cd, str) and cd.startswith(CM_NAMESPACE):
            out.append(int(frame))
    return out


def _clean_prior_markers(item: Any) -> int:
    """Delete every prior CutMaster marker on this item.

    Resolve's ``DeleteMarkerAtFrame`` is observed to return falsy values
    even on successful deletion in some Studio builds, so we ignore the
    return and verify removal via a fresh ``GetMarkers()`` read.
    """
    before = _list_cm_marker_frames(item)
    if not before:
        return 0
    for frame in before:
        try:
            item.DeleteMarkerAtFrame(frame)
        except Exception as exc:
            log.debug("DeleteMarkerAtFrame(%s) failed: %s", frame, exc)
    after = set(_list_cm_marker_frames(item))
    return sum(1 for f in before if f not in after)


#: Third-party metadata key holding the keyword tokens CutMaster wrote last time (JSON list),
#: so a re-stamp removes exactly those and nothing an editor typed.
OWNED_KEYWORDS_KEY = "cutmaster.owned_keywords"

#: Third-party metadata keys that say what the last stamp was made from, and when.
ANALYSIS_SIGNATURE_KEY = "cutmaster.analysis_signature"
ANALYSED_AT_KEY = "cutmaster.analysed_at"


def _analysis_signature(pairs: list, summary: dict[str, Any]) -> str:
    """Hash of the cached tags' own signatures and the summary a stamp would write.

    A tag cached without a signature (an entry from before signatures) is represented by its
    content, so the value is still stable.
    """
    parts = []
    for sample, tag in pairs:
        sig = shot_tagger._cached_signature(sample.source_path, sample.source_ts_s)
        parts.append(sig or cache_sig.signature("shot_tag_content", tag=tag.model_dump()))
    return cache_sig.signature("shot_stamp", tags=sorted(parts), summary=summary)


def _tags_stale(pairs: list) -> bool:
    """True when some cached tag carries a signature that a tag made now would not."""
    return any(
        shot_tagger._cached_signature(s.source_path, s.source_ts_s) is not None
        and not shot_tagger._is_current(s.source_path, s.source_ts_s)
        for s, _tag in pairs
    )


def _read_recorded_signature(mp_item: Any) -> str | None:
    """The ``cutmaster.analysis_signature`` Resolve holds for this clip, or None."""
    if mp_item is None:
        return None
    try:
        meta = mp_item.GetThirdPartyMetadata()
    except Exception:
        return None
    value = meta.get(ANALYSIS_SIGNATURE_KEY) if isinstance(meta, dict) else None
    return str(value) if value else None


def _marker_is_current(item: Any, summary: dict[str, Any]) -> bool:
    """True when the item already has a CutMaster marker at frame 0 carrying this summary."""
    try:
        marker = (item.GetMarkers() or {}).get(0) or {}
    except Exception:
        return False
    return marker.get("customData") == f"{CM_NAMESPACE}:" + json.dumps(summary, default=str)


def _split_keywords(text: Any) -> list[str]:
    return [t.strip() for t in str(text or "").split(",") if t.strip()]


def _read_owned_keywords(mp_item: Any) -> list[str]:
    """Tokens recorded as CutMaster-owned by the previous stamp (empty when none or unreadable)."""
    try:
        meta = mp_item.GetThirdPartyMetadata()
    except Exception:
        return []
    raw = meta.get(OWNED_KEYWORDS_KEY) if isinstance(meta, dict) else None
    try:
        tokens = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        return []
    return [str(t) for t in tokens] if isinstance(tokens, list) else []


def _merge_keywords(
    existing: str, previously_owned: list[str], new: list[str]
) -> tuple[str, list[str]]:
    """Editor tokens first, then ours. Returns ``(keywords, tokens we now own)``.

    The previous stamp's tokens are dropped, the rest dedupe case-insensitively. A
    new token the editor already had is theirs: it is kept but not recorded as ours,
    so a later re-stamp cannot delete it.
    """
    dropped = {t.lower() for t in previously_owned}
    editor = [t for t in _split_keywords(existing) if t.lower() not in dropped]
    seen = {t.lower() for t in editor}
    owned: list[str] = []
    for token in new:
        if token.lower() not in seen:
            seen.add(token.lower())
            owned.append(token)
    return ", ".join([*editor, *owned]), owned


def _merge_description(existing: str, line: str) -> str:
    """Replace the line starting with ``DESCRIPTION_PREFIX``; keep every other line."""
    kept = [ln for ln in str(existing or "").splitlines() if not ln.startswith(DESCRIPTION_PREFIX)]
    return "\n".join([*kept, line])


def _stamp_media_pool(
    mp_item: Any,
    summary: dict[str, Any],
    analysis_signature: str | None = None,
) -> tuple[bool, str | None]:
    """Write Keywords + Description on the source MediaPoolItem, keeping the editor's text.

    Only CutMaster-owned text is rewritten: the previous stamp's keyword tokens
    (recorded in third-party metadata under :data:`OWNED_KEYWORDS_KEY`) and the
    ``[CutMaster]`` line of the Description. Everything else an editor wrote stays.
    Both keys go in one ``SetMetadata({...})`` call and are read back. With
    ``analysis_signature`` the third-party record (owned keywords, signature, time) goes in one
    ``SetThirdPartyMetadata({...})`` call.

    Returns ``(updated, clip_name)``. ``updated`` is True iff a written key reads
    back as written (or, where the metadata cannot be read back, the write was
    accepted).
    """
    if mp_item is None:
        return False, None

    clip_name: str | None = None
    try:
        clip_name = str(mp_item.GetName() or "") or None
    except Exception:
        pass

    try:
        existing = compat.get_metadata(mp_item)
        owned_before = _read_owned_keywords(mp_item)
        keywords, owned_now = _merge_keywords(
            existing.get("Keywords", ""), owned_before, _split_keywords(_format_keywords(summary))
        )
        description = _merge_description(
            existing.get("Description", ""), f"{DESCRIPTION_PREFIX} {_format_human(summary)}"
        )
        written = compat.set_metadata(mp_item, {"Keywords": keywords, "Description": description})
        back = compat.get_metadata(mp_item)
    except Exception as exc:
        log.warning("metadata stamp failed on '%s': %s", clip_name, exc)
        return False, clip_name

    if back:
        updated = back.get("Keywords") == keywords or back.get("Description") == description
    else:
        updated = bool(written)  # nothing to read back with: trust the accepted write
    if not updated:
        log.warning("metadata stamp on '%s' did not read back (%r)", clip_name, written)
        return False, clip_name

    try:
        record: dict[str, str] = {OWNED_KEYWORDS_KEY: json.dumps(owned_now)}
        if analysis_signature:
            record[ANALYSIS_SIGNATURE_KEY] = analysis_signature
            record[ANALYSED_AT_KEY] = datetime.now().isoformat(timespec="seconds")
        recorded = compat.set_third_party_metadata(mp_item, record)
        if not recorded:
            log.warning("could not record the stamp record on '%s' (%r)", clip_name, recorded)
    except Exception as exc:
        log.warning("could not record the stamp record on '%s': %s", clip_name, exc)
    return True, clip_name


def stamp_shot_metadata_on_timeline(
    timeline_name: str,
    *,
    add_markers: bool = True,
    touch_media_pool: bool = True,
    video_track: int = 1,
) -> dict[str, Any]:
    """Stamp shot metadata on each video item of ``timeline_name``.

    Args:
        timeline_name: The cut timeline (typically
            ``buildResult.new_timeline_name``).
        add_markers: When True (default), add a CutMaster marker at
            frame 0 of each item carrying the structured shot record
            in ``customData``. Idempotent — prior CutMaster markers are
            removed first.
        touch_media_pool: When True (default), write Keywords +
            Description on each item's source MediaPoolItem so smart
            bins can search by shot type. NB: this propagates to every
            timeline instance of that source. Editors who want
            per-cut-only stamping should pass ``False``.
        video_track: 1-based track index. Default V1.

    Returns:
        Aggregate counts + per-row :class:`StampResult` list serialised
        as dicts so the HTTP layer can pass it to the panel directly.

    Raises:
        ValueError: timeline not found.
    """
    from ...resolve import _boilerplate
    from ..core.pipeline import _find_timeline_by_name

    _, project, _ = _boilerplate()
    tl = _find_timeline_by_name(project, timeline_name)
    if tl is None:
        raise ValueError(f"Timeline '{timeline_name}' not found")

    specs = shot_tagger.build_video_item_specs(tl, project, video_track=video_track)
    items = tl.GetItemListInTrack("video", video_track) or []
    spec_by_idx = {s.item_index: s for s in specs}

    rows: list[StampResult] = []
    stamped = 0
    skipped_no_tags = 0
    skipped_unknown = 0
    skipped_current = 0
    markers_removed_total = 0
    media_pool_writes = 0

    for idx, item in enumerate(items):
        spec = spec_by_idx.get(idx)
        if spec is None:
            continue

        # See shot_tagger.plan_canonical_read_samples — the reader must
        # walk the writer's grid (origin 0), not the cut item's offset
        # grid, otherwise non-zero-``in_s`` cuts miss every cached tag.
        pairs = shot_tagger.iter_cached_tags_for_cut_item(spec)
        tags: list[shot_tagger.ShotTag] = [tag for _sample, tag in pairs]

        if not tags:
            rows.append(StampResult(item_index=idx, action="skipped_no_tags"))
            skipped_no_tags += 1
            continue

        summary = _summarise_tags(tags)
        if summary is None or summary["shot_type"] == "unknown":
            rows.append(
                StampResult(
                    item_index=idx,
                    action="skipped_unknown",
                    shot_type=summary["shot_type"] if summary else None,
                )
            )
            skipped_unknown += 1
            continue

        # What this stamp would write, against what Resolve already holds: an item whose
        # marker and media pool record are both current is left alone.
        stale = _tags_stale(pairs)
        analysis_signature = _analysis_signature(pairs, summary)
        try:
            mp_for_check = item.GetMediaPoolItem() if touch_media_pool else None
        except Exception:
            mp_for_check = None
        pool_current = (
            not touch_media_pool or _read_recorded_signature(mp_for_check) == analysis_signature
        )
        marker_current = not add_markers or _marker_is_current(item, summary)
        if pool_current and marker_current and (touch_media_pool or add_markers):
            rows.append(
                StampResult(
                    item_index=idx,
                    action="skipped_current",
                    shot_type=summary["shot_type"],
                    framing=summary["framing"],
                    gesture_intensity=summary["gesture_intensity"],
                    notable=summary["notable"],
                    tags_stale=stale,
                )
            )
            skipped_current += 1
            continue

        # Always purge prior CutMaster markers on this item, even when
        # add_markers=False — leaving stale stamps behind would lie
        # about the current state of the cut.
        markers_removed_total += _clean_prior_markers(item)

        marker_added = False
        if add_markers:
            # customData format: ``<namespace>:<json>`` so a simple
            # ``startswith(CM_NAMESPACE)`` reliably identifies our
            # markers regardless of the JSON payload shape. Editors'
            # customData (raw JSON, plain strings) won't false-match.
            payload = f"{CM_NAMESPACE}:" + json.dumps(summary, default=str)
            try:
                answered = item.AddMarker(
                    0,  # relative frame within the item
                    MARKER_COLOR,
                    summary["shot_type"],
                    _format_human(summary),
                    1,
                    payload,
                )
                log.debug("AddMarker on item %d answered %r (checked by readback)", idx, answered)
            except Exception as exc:
                log.warning("AddMarker failed on item %d: %s", idx, exc)
            # AddMarker returns falsy in some Studio builds even on
            # success — verify via GetMarkers() rather than trust the
            # return value. A CM-namespaced marker at frame 0 means
            # the call landed.
            try:
                markers_now = item.GetMarkers() or {}
                m = markers_now.get(0) or {}
                cd = m.get("customData") or ""
                marker_added = isinstance(cd, str) and cd.startswith(CM_NAMESPACE)
            except Exception as exc:
                log.debug("post-AddMarker GetMarkers failed: %s", exc)

        media_pool_updated = False
        media_pool_clip_name: str | None = None
        if touch_media_pool and not pool_current:
            try:
                mp_item = item.GetMediaPoolItem()
            except Exception:
                mp_item = None
            media_pool_updated, media_pool_clip_name = _stamp_media_pool(
                mp_item, summary, analysis_signature
            )
            if media_pool_updated:
                media_pool_writes += 1

        rows.append(
            StampResult(
                item_index=idx,
                action="stamped",
                shot_type=summary["shot_type"],
                framing=summary["framing"],
                gesture_intensity=summary["gesture_intensity"],
                notable=summary["notable"],
                marker_added=marker_added,
                media_pool_updated=media_pool_updated,
                media_pool_clip_name=media_pool_clip_name,
                tags_stale=stale,
            )
        )
        stamped += 1

    return {
        "timeline_name": timeline_name,
        "total_items": len(items),
        "stamped": stamped,
        "skipped_no_tags": skipped_no_tags,
        "skipped_unknown": skipped_unknown,
        "skipped_current": skipped_current,
        "markers_removed": markers_removed_total,
        "media_pool_writes": media_pool_writes,
        "rows": [r.__dict__ for r in rows],
        "namespace": CM_NAMESPACE,
        "marker_color": MARKER_COLOR,
        "options": {
            "add_markers": add_markers,
            "touch_media_pool": touch_media_pool,
        },
    }


def clear_shot_metadata_on_timeline(
    timeline_name: str,
    *,
    video_track: int = 1,
) -> dict[str, Any]:
    """Remove every CutMaster marker on ``timeline_name``.

    Editor's manual markers (any color/customData not under
    :data:`CM_NAMESPACE`) are left untouched. MediaPoolItem metadata
    is *not* cleared — clearing source metadata would affect every
    timeline instance and isn't reversible without the editor's
    knowledge of what was there before.
    """
    from ...resolve import _boilerplate
    from ..core.pipeline import _find_timeline_by_name

    _, project, _ = _boilerplate()
    tl = _find_timeline_by_name(project, timeline_name)
    if tl is None:
        raise ValueError(f"Timeline '{timeline_name}' not found")

    items = tl.GetItemListInTrack("video", video_track) or []
    removed = 0
    for item in items:
        removed += _clean_prior_markers(item)

    return {
        "timeline_name": timeline_name,
        "markers_removed": removed,
        "namespace": CM_NAMESPACE,
    }
