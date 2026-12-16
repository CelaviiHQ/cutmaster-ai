"""Conform workflow — import EDL/XML, relink media, lint and verify.

Compound tools for conform and round-trip editorial workflows.  ``lint_timeline`` (L3-W-003)
is a pure function over the dict ``assembly.snapshot_timeline_data`` returns, so it runs on a
snapshot captured earlier as well as on a live timeline.

Media state of a timeline item or pool clip (``_path_state``):

* ``online``: the file (or, for an image sequence, its first or last frame) exists;
* ``missing``: a path is set but the file is absent;
* ``foreign_os_path``: the path is another OS's (``E:\\DCIM\\x.MOV`` on macOS), so
  the volume is not "unmounted", the project came from another machine;
* ``unlinked``: a timeline item with no media pool item (an AAF imported with
  ``importSourceClips=False`` gives these);
* ``unreadable``: Resolve raised while reading the item.
"""

import contextlib
import glob
import json
import os
import re

from .. import addressing, compat, context
from ..config import mcp
from ..errors import InvalidAddress, api_has, safe_resolve_call
from ..resolve import _boilerplate
from ..tools.interchange import import_timeline_checked
from ..tools.timeline_edit import _timeline_scope
from .assembly import _READ_CALLS, snapshot_timeline_data, track_gaps_and_overlaps

_RANGE = re.compile(r"\[(\d+)-(\d+)\]")
_PRINTF = re.compile(r"%0?(\d*)d")
_HASHES = re.compile(r"#+")
_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_foreign_os_path(path: str) -> bool:
    """A path from another OS: a drive letter or backslashes on POSIX, and the reverse."""
    if os.name == "nt":
        return path.startswith("/") and not path.startswith("//")
    return bool(_DRIVE.match(path)) or path.startswith("\\\\") or "\\" in path


def _sequence_exists(path: str) -> bool | None:
    """True/False for an image-sequence path, None when ``path`` is not one.

    ``name.[0000-8999].jpeg`` checks the first and last frame (either is enough);
    printf (``%04d``) and ``####`` patterns match any file.
    """
    m = _RANGE.search(path)
    if m:
        first, last = m.group(1), m.group(2)
        width = len(first)
        for n in (first, str(int(last)).zfill(width)):
            if os.path.isfile(path[: m.start()] + n + path[m.end() :]):
                return True
        return False
    for pattern in (_PRINTF, _HASHES):
        if pattern.search(path):
            return bool(glob.glob(pattern.sub("*", path, count=1)))
    return None


def _path_state(path: str | None) -> str:
    """``online``, ``missing`` or ``foreign_os_path`` for a media file path."""
    if not path:
        return "missing"
    if _is_foreign_os_path(path):
        return "foreign_os_path"
    seq = _sequence_exists(path)
    if seq is not None:
        return "online" if seq else "missing"
    return "online" if os.path.isfile(path) else "missing"


def _item_state(item) -> tuple[str, str | None]:
    """``(state, file_path)`` of a timeline item."""
    try:
        pool = item.GetMediaPoolItem()
        if not pool:
            return "unlinked", None
        path = compat.get_clip_property(pool, "File Path")
        if not path:
            return "missing", None
        return _path_state(path), path
    except (AttributeError, TypeError, ValueError):
        return "unreadable", None


def _walk_timeline_items(tl):
    for track_type in ("video", "audio"):
        for ti in range(1, int(tl.GetTrackCount(track_type) or 0) + 1):
            for pos, item in enumerate(tl.GetItemListInTrack(track_type, ti) or [], 1):
                yield track_type, ti, pos, item


def _declared_not_media(item) -> bool:
    """True when the item itself says (``GetType`` 21.1+) it is a generator or title.

    The geometry guess in ``addressing.classify_item`` calls any item without a pool item a
    generator, which would hide an offline clip (``GetType`` ``'video'``, no pool item), so only
    the declared type counts here.
    """
    if not api_has(item, "GetType"):
        return False
    try:
        declared = item.GetType()
    except Exception:  # noqa: BLE001 - an unreadable type means "not declared"
        return False
    low = declared.lower() if isinstance(declared, str) else ""
    return "generator" in low or "title" in low or "transition" in low


def _walk_media_items(tl):
    """``(rows, not_media)``: ``(track_type, track, position, item)`` of the clip items, and
    the count of generators, titles and transitions, which have no media pool item by design
    (measured 21.2.1.7: ``GetMediaPoolItem()`` is None for Solid Color, Text and Cross Dissolve)
    and so are never ``unlinked``."""
    rows, not_media = [], 0
    for track_type in ("video", "audio"):
        for ti in range(1, int(tl.GetTrackCount(track_type) or 0) + 1):
            listed = tl.GetItemListInTrack(track_type, ti) or []
            kinds = addressing.classify_items(listed, track_type)
            for pos, (item, kind) in enumerate(zip(listed, kinds, strict=True), 1):
                if kind == "transition" or _declared_not_media(item):
                    not_media += 1
                else:  # a clip, or an item with no pool item that GetType does not call a generator
                    rows.append((track_type, ti, pos, item))
    return rows, not_media


def _identity_suspects(tl, limit: int = 20) -> list[dict]:
    """Items whose name matches neither the pool clip's file name nor its clip name.

    Resolve merges media pool entries across imports by a coarse identity, so the
    second file's clips can silently play the first file's picture.  Names are
    compared as they are (no trailing numbers stripped).
    """
    out = []
    for track_type, ti, pos, item in _walk_timeline_items(tl):
        try:
            pool = item.GetMediaPoolItem()
            if not pool:
                continue
            name = item.GetName() or ""
            props = compat.get_clip_property(pool) or {}
            candidates = {
                str(props.get("File Name") or ""),
                str(props.get("Clip Name") or ""),
                os.path.splitext(str(props.get("File Name") or ""))[0],
            }
            if name and name not in candidates:
                out.append(
                    {
                        "item": name,
                        "track": f"{track_type} {ti}",
                        "index": pos,
                        "pool_file": props.get("File Name"),
                    }
                )
        except (AttributeError, TypeError, ValueError):
            continue
        if len(out) >= limit:
            break
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_conform_timeline(
    timeline_path: str,
    media_path: str = "",
    relink: bool = True,
    import_source_clips: bool = True,
    source_clips_folders: list[str] | None = None,
    set_project_settings: bool = False,
    make_current: bool = False,
    sanitize_xml: bool = False,
    lint: bool = True,
    allow_blocking: bool = False,
) -> str:
    """Import a timeline file, report its conform status and lint it.

    This workflow:
    1. Imports a timeline from EDL/XML/AAF/FCPXML/DRT/OTIO (``media_path`` is passed to
       Resolve as ``sourceClipsPath``; ``relink`` is accepted for compatibility and
       relinking is done by ``cutmaster_relink_offline_clips``).  An FCP7 XML or FCPXML goes
       through the checked import (``cutmaster_import_timeline_checked``): clip items with
       missing media and generators are removed from the imported copy and listed under
       ``removed_clipitems``, and a file Resolve cannot import is refused up front
    2. Counts the items by media state (see below)
    3. Flags items whose name matches neither their pool clip's file name nor clip
       name, because Resolve merges media across imports by a coarse identity
    4. Lints the imported timeline (``cutmaster_conform_lint``): findings by severity, and
       ``not_checked`` for every rule that had no data

    Buckets: ``online``; ``missing`` (path set, file absent); ``unlinked`` (no media
    pool item; an AAF imported with ``import_source_clips=False`` gives these);
    ``foreign_os_path``; ``unreadable``.  On Resolve 21.2.1 an import changes the
    project's frame rate and resolution unless told otherwise: ``set_project_settings``
    is False here.  The caller's current timeline is restored unless ``make_current``.

    Args:
        timeline_path: Path to the timeline file.
        media_path: Folder searched for source media (``sourceClipsPath``).
        relink: Kept for compatibility; see above.
        import_source_clips: Import the sequence's source clips (retry with False when the
            import fails because source paths do not resolve).
        source_clips_folders: Media pool bins (names or ids) searched for source clips when
            ``import_source_clips`` is False.
        set_project_settings: Let Resolve change project settings to match the file (21.2.1+).
        make_current: Leave the imported timeline current.
        sanitize_xml: For XML and FCPXML, import a cleaned copy (missing-media items and generators removed). Off by default.
        lint: Run the conform lint on the imported timeline.
        allow_blocking: Import an XML even when it has a problem the cleaner cannot repair.
    """
    resolve, project, mp = _boilerplate()
    if not os.path.exists(timeline_path):
        raise InvalidAddress(f"Timeline file '{timeline_path}' not found.")

    guard = contextlib.nullcontext() if make_current else context.restoring_timeline(project)
    with guard:
        imported = import_timeline_checked(
            timeline_path,
            source_clips_path=media_path,
            import_source_clips=import_source_clips,
            source_clips_folders=source_clips_folders,
            sanitize=sanitize_xml,
            allow_blocking=allow_blocking,
            make_current=True,  # inspect the imported timeline while it is current
            set_project_settings=set_project_settings,
            strict=False,  # an XML we cannot read still goes to Resolve, as before
        )
        tl = addressing.resolve_timeline(project, imported["unique_id"])
        counts = {"online": 0, "missing": 0, "unlinked": 0, "foreign_os_path": 0, "unreadable": 0}
        total = 0
        rows, not_media = _walk_media_items(tl)
        for _t, _i, _p, item in rows:
            total += 1
            counts[_item_state(item)[0]] += 1
        suspects = _identity_suspects(tl)
        findings = None
        if lint:
            snap = snapshot_timeline_data(tl)
            findings = lint_timeline(snap)
    result = {
        "imported_timelines": [imported["timeline"]],
        "unique_id": imported["unique_id"],
        "total_clips": total,
        "online": counts["online"],
        "offline": total - counts["online"],
        "missing": counts["missing"],
        "unlinked": counts["unlinked"],
        "foreign_os_path": counts["foreign_os_path"],
        "unreadable": counts["unreadable"],
        "identity_suspects": suspects,
        "source_file": timeline_path,
        "format": imported.get("format"),
        "removed_clipitems": imported.get("removed_clipitems", []),
        "warnings": imported["warnings"],
        "is_current": make_current,
    }
    if "path_check" in imported:
        result["path_check"] = imported["path_check"]
    if findings is not None:
        result["lint"] = findings
        result["not_checked"] = findings["not_checked"]
    if "project_settings_diff" in imported:
        result["project_settings_diff"] = imported["project_settings_diff"]
    if media_path:
        result["media_path"] = media_path
    return json.dumps(result, indent=2)


def _offline_pool_clips(folder) -> list[dict]:
    """Pool clips whose file is not online, with their state (clips with no path skipped)."""
    seen = set()
    out = []
    for _bin, clip in addressing.walk_clips(folder):
        uid = clip.GetUniqueId()
        if uid in seen:
            continue
        seen.add(uid)
        try:
            path = compat.get_clip_property(clip, "File Path")
        except (AttributeError, TypeError):
            path = None
        if not path:
            continue  # timelines, generators and compound clips have no file path
        state = _path_state(path)
        if state != "online":
            out.append(
                {
                    "clip": clip,
                    "name": clip.GetName(),
                    "unique_id": uid,
                    "path": path,
                    "state": state,
                }
            )
    return out


def _find_candidate(media_path: str, basename: str) -> str | None:
    """First file called ``basename`` (either OS's separators) under ``media_path``."""
    wanted = re.split(r"[\\/]", basename)[-1]
    for root, _dirs, files in os.walk(media_path):
        if wanted in files:
            return os.path.join(root, wanted)
    return None


@mcp.tool
@safe_resolve_call
def cutmaster_relink_offline_clips(
    media_path: str,
    bin_path: str = "",
    dry_run: bool = True,
) -> str:
    """Relink offline clips in a bin to media at a new path.

    Scans the media pool for clips whose file is not online and, with
    ``dry_run=False``, relinks them to files in ``media_path``.  The default is a
    preview: it lists each offline clip's current path and where it would relink.  A
    relink changes which file every use of the clip points at and Resolve keeps no
    record of the old path, so the result carries before and after per clip.  Paths
    are split on both ``/`` and ``\\`` (a project moved between macOS and Windows
    keeps the other OS's paths: ``foreign_os_path``, not an unmounted volume).
    Image-sequence paths are not missing when their first or last frame exists.  Clips
    with no file path (timelines, generators, compound clips) are skipped.

    Args:
        media_path: Directory containing source media files.
        bin_path: Bin to scan (path, name or id). Scans the entire pool if empty.
        dry_run: True (default) lists what would change; False relinks.
    """
    _, _, mp = _boilerplate()
    if not os.path.isdir(media_path):
        raise InvalidAddress(f"Media path '{media_path}' is not a directory.")
    folder = (
        addressing.resolve_bin(mp, bin_path, allow_root=True) if bin_path else mp.GetRootFolder()
    )
    offline = _offline_pool_clips(folder)
    if not offline:
        return json.dumps({"offline": 0, "dry_run": dry_run, "message": "all clips are online"})
    rows = []
    for entry in offline:
        candidate = _find_candidate(media_path, entry["path"])
        rows.append(
            {
                "name": entry["name"],
                "unique_id": entry["unique_id"],
                "current_path": entry["path"],
                "state": entry["state"],
                "would_relink_to": candidate,
            }
        )
    if dry_run:
        return json.dumps(
            {"offline": len(rows), "dry_run": True, "clips": rows, "media_path": media_path},
            indent=2,
        )
    ok = mp.RelinkClips([e["clip"] for e in offline], media_path)
    remaining = {e["unique_id"]: e for e in _offline_pool_clips(folder)}
    for entry, row in zip(offline, rows, strict=True):
        after = None
        try:
            after = compat.get_clip_property(entry["clip"], "File Path")
        except (AttributeError, TypeError):
            pass
        row["before"] = row.pop("current_path")
        row["after"] = after
        row["still_offline"] = entry["unique_id"] in remaining
    return json.dumps(
        {
            "attempted": len(offline),
            "relink_returned": bool(ok),
            "still_offline": len(remaining),
            "relinked": len(offline) - len(remaining),
            "dry_run": False,
            "clips": rows,
            "media_path": media_path,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_verify_timeline_media(timeline: str = "") -> str:
    """Verify that all clips in a timeline are online.

    Reports each issue with the item's ``unique_id`` and a 1-based ``index`` on its
    track.  ``unlinked`` (no media pool item) is kept apart from ``missing`` (file
    absent); a foreign-OS path (``E:\\`` on macOS) is ``foreign_os_path``, not an
    unmounted volume; an image-sequence path (``name.[0000-8999].jpeg``) is online
    when its first or last frame exists.  Generators, titles and transitions have no media
    pool item by design: they are counted under ``not_media``, not as ``unlinked``.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(
        project, timeline, ("GetItemListInTrack", "GetTrackCount", "GetName")
    ) as tl:
        issues = []
        counts = {"online": 0, "missing": 0, "unlinked": 0, "foreign_os_path": 0, "unreadable": 0}
        total = 0
        rows, not_media = _walk_media_items(tl)
        for track_type, ti, pos, item in rows:
            total += 1
            state, path = _item_state(item)
            counts[state] += 1
            if state != "online":
                issues.append(
                    {
                        "clip": item.GetName(),
                        "unique_id": item.GetUniqueId(),
                        "track": f"{track_type} {ti}",
                        "index": pos,
                        "issue": state,
                        "path": path,
                    }
                )
        name = tl.GetName()
    return json.dumps(
        {
            "timeline": name,
            "total_clips": total,
            "issues": len(issues),
            "all_online": len(issues) == 0,
            "counts": counts,
            "not_media": not_media,
            "details": issues if issues else "All clips online",
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Conform lint (L3-W-003)
# ---------------------------------------------------------------------------
#
# Reimplemented after the ``lint_timeline`` of upstream ``samuelgursky/davinci-resolve-mcp``
# v5.14.48 (``src/utils/conform_lint.py``, MIT; the rules and severities follow it, the code and
# the snapshot shape are this package's).  It reports and never fixes: most findings are right
# some of the time (a shot can run to the end of its media, a stack can be a composite).

BLOCKER, WARNING, INFO = "blocker", "warning", "info"
_RANK = {BLOCKER: 0, WARNING: 1, INFO: 2}
FPS_EPSILON = 0.01
MAX_EXPECTED_VIDEO_TRACKS = 3
#: Effects that do not survive XML or AAF interchange (lowercase substrings).
FRAGILE_EFFECTS = (
    "scale to frame size",
    "set to frame size",
    "warp stabilizer",
    "morph cut",
    "lumetri",
    "neat video",
    "sapphire",
    "red giant",
    "magic bullet",
)
_OFFLINE_STATES = ("missing", "foreign_os_path", "unlinked", "unreadable")


def _has(row: dict, field: str) -> bool:
    return row.get(field) is not None and row.get(field) != ""


def _label(row: dict) -> str:
    return str(row.get("name") or row.get("item_id") or "(unnamed)")


def _finding(code: str, severity: str, summary: str, detail: str, items: list) -> dict:
    return {
        "code": code,
        "severity": severity,
        "summary": summary,
        "detail": detail,
        "items": items,
    }


def _rule_fps(snap, clips):
    fps = snap["timeline_fps"]
    bad = [
        {"item": _label(r), "item_id": r.get("item_id"), "clip_fps": round(r["clip_fps"], 3)}
        for r in clips
        if abs(r["clip_fps"] - fps) > FPS_EPSILON
    ]
    if not bad:
        return []
    return [
        _finding(
            "FPS_MISMATCH",
            BLOCKER,
            f"{len(bad)} clip(s) do not match the timeline rate ({fps:g})",
            "23.976 and 24 are different rates: over a long programme the 0.1% difference drifts "
            "several seconds against the mix, and a mixed-rate placement is floored to whole frames.",
            bad,
        )
    ]


def _rule_offline(snap, clips):
    bad = [
        {
            "item": _label(r),
            "item_id": r.get("item_id"),
            "state": r.get("media_state"),
            "path": r.get("media_path"),
        }
        for r in clips
        if r.get("media_state") in _OFFLINE_STATES
    ]
    if not bad:
        return []
    return [
        _finding(
            "OFFLINE_MEDIA",
            BLOCKER,
            f"{len(bad)} clip(s) are offline",
            "Missing file, another OS's path, no media pool item, or an unreadable item: nothing "
            "to relink to until the media is found.",
            bad,
        )
    ]


def _rule_duplicate_tc(snap, clips):
    groups: dict[tuple, set] = {}
    for r in clips:
        groups.setdefault((r.get("reel_name"), r["source_start_timecode"]), set()).add(
            _norm(r.get("media_path"))
        )
    clashes = [
        {"reel": reel, "source_timecode": tc, "files": sorted(files)}
        for (reel, tc), files in sorted(groups.items(), key=lambda kv: str(kv[0]))
        if len(files) > 1
    ]
    if not clashes:
        return []
    return [
        _finding(
            "DUPLICATE_SOURCE_TC",
            BLOCKER,
            f"{len(clashes)} reel and source-timecode pair(s) belong to more than one file",
            "Two files with the same reel name claim the same timecode: a misnamed card or a reset "
            "camera clock. A timecode relink cannot choose between them and picks wrong, silently.",
            clashes,
        )
    ]


def _rule_reels(snap, clips):
    out = []
    missing = [
        {"item": _label(r), "item_id": r.get("item_id")} for r in clips if not r.get("reel_name")
    ]
    if missing:
        out.append(
            _finding(
                "MISSING_REEL_NAME",
                WARNING,
                f"{len(missing)} clip(s) carry no reel name",
                "An EDL conform matches on reel name and timecode only. XML and AAF can fall back "
                "to file names, until someone downstream needs an EDL.",
                missing,
            )
        )
    long_ = [
        {"item": _label(r), "reel_name": r.get("reel_name")}
        for r in clips
        if r.get("reel_name") and len(str(r.get("reel_name"))) > 8
    ]
    if long_:
        out.append(
            _finding(
                "REEL_NAME_TOO_LONG",
                INFO,
                f"{len(long_)} reel name(s) exceed the 8 characters of a CMX 3600 EDL",
                "Fine for XML and AAF; an EDL truncates them, and truncation can collide.",
                long_,
            )
        )
    return out


def _rule_stacks(snap, clips):
    out = []
    used = sorted(
        {
            r["track_index"]
            for r in snap["items"]
            if r["track_type"] == "video" and r["kind"] != "transition"
        }
    )
    if len(used) > MAX_EXPECTED_VIDEO_TRACKS:
        out.append(
            _finding(
                "MANY_VIDEO_TRACKS",
                INFO,
                f"{len(used)} video tracks hold items",
                "Every layer is media the conform must carry; confirm each is meant to be there.",
                [{"track_index": t} for t in used],
            )
        )
    video = [r for r in clips if r["track_type"] == "video" and r["start"] is not None]
    buried = []
    for r in video:
        for other in video:
            if other["track_index"] <= r["track_index"] or other.get("enabled") is False:
                continue
            if other["opacity"] is None or float(other["opacity"]) < 100:
                continue
            if other["start"] <= r["start"] and other["end"] >= r["end"]:
                buried.append(
                    {
                        "item": _label(r),
                        "item_id": r.get("item_id"),
                        "track_index": r["track_index"],
                        "covered_by": _label(other),
                        "covering_track": other["track_index"],
                    }
                )
                break
    if buried:
        out.append(
            _finding(
                "BURIED_ITEM",
                WARNING,
                f"{len(buried)} clip(s) are fully covered by an opaque layer above",
                "Invisible in the cut but still conformed and carried through every turnover. "
                "Composite mode is not read, so a blend mode on the layer above would hide this.",
                buried,
            )
        )
    return out


def _union_video_gaps(snap) -> list[dict]:
    """Spans, from the timeline start, where no enabled video track holds an item."""
    enabled = {
        t.get("index")
        for t in snap["tracks"]
        if t.get("track_type") == "video" and t.get("enabled") is not False
    }
    spans = sorted(
        (r["start"], r["end"])
        for r in snap["items"]
        if r["track_type"] == "video"
        and r["track_index"] in enabled
        and r["kind"] != "transition"
        and r["start"] is not None
        and r["end"] is not None
    )
    if not spans:
        return []
    gaps, cursor = [], snap["start_frame"]
    for lo, hi in spans:
        if lo > cursor:
            gaps.append((cursor, lo))
        cursor = max(cursor, hi)
    base = snap["start_frame"]
    return [
        {"start": a - base, "end": b - base, "frames": b - a, "lead": a == base} for a, b in gaps
    ]


def _rule_gaps(snap, clips):
    out = []
    gaps = _union_video_gaps(snap)
    if gaps:
        out.append(
            _finding(
                "VIDEO_GAP",
                WARNING,
                f"{len(gaps)} span(s) where no video track has an item",
                "Black frames in the cut, including a lead gap before the first clip "
                "(measured: DeleteGaps closes these spans on 21.2.1.7).",
                gaps,
            )
        )
    _, overlaps = track_gaps_and_overlaps(snap)
    if overlaps:
        out.append(
            _finding(
                "TRACK_OVERLAP",
                WARNING,
                f"{len(overlaps)} overlapping item(s) on one track",
                "Resolve does not hold two clips on one track, so this snapshot came from "
                "elsewhere or from a bad edit; either way one of the two is not what plays.",
                overlaps,
            )
        )
    return out


def _rule_effects(snap, clips):
    bad = []
    for r in clips:
        for fx in r.get("effects") or []:
            low = str(fx).lower()
            if any(h in low for h in FRAGILE_EFFECTS):
                bad.append({"item": _label(r), "item_id": r.get("item_id"), "effect": str(fx)})
    if not bad:
        return []
    return [
        _finding(
            "FRAGILE_EFFECT",
            WARNING,
            f"{len(bad)} effect(s) may not survive interchange",
            "NLE-specific effects and plug-ins do not travel through XML or AAF; Premiere's Scale to "
            "Frame Size sizing data does not reach Resolve at all. Bake or hand over a note.",
            bad,
        )
    ]


def _rule_head_handle(snap, clips):
    bad = [{"item": _label(r), "item_id": r.get("item_id")} for r in clips if r["left_offset"] == 0]
    if not bad:
        return []
    return [
        _finding(
            "NO_HEAD_HANDLE",
            INFO,
            f"{len(bad)} clip(s) start on the first frame of their source",
            "No media before the cut: it cannot be dissolved or slipped and audio has nothing to "
            "crossfade with. Often unavoidable, but know it before turnover.",
            bad,
        )
    ]


def _rule_duplicate_usage(snap, clips):
    by_file: dict[str, list] = {}
    for r in clips:
        if r["start"] is not None and r["end"] is not None:
            by_file.setdefault(_norm(r.get("media_path")), []).append(r)
    dupes = []
    for path, rows in sorted(by_file.items()):
        spans = sorted(
            ((r["left_offset"], r["left_offset"] + (r["end"] - r["start"]), r) for r in rows),
            key=lambda span: (span[0], span[1]),
        )
        furthest = spans[0]
        for cur in spans[1:]:
            if cur[0] < furthest[1]:
                dupes.append(
                    {
                        "file": path,
                        "first": _label(furthest[2]),
                        "second": _label(cur[2]),
                        "overlap_frames": min(furthest[1], cur[1]) - cur[0],
                    }
                )
            if cur[1] > furthest[1]:
                furthest = cur
    if not dupes:
        return []
    return [
        _finding(
            "DUPLICATE_USAGE",
            INFO,
            f"{len(dupes)} source range(s) are used more than once",
            "Awareness, not an error: reuse is legitimate for a motif or a callback. Source ranges "
            "are compared in frames of the clip, so a mixed-rate pair can be a frame or two off.",
            dupes,
        )
    ]


def _norm(path) -> str:
    return os.path.normpath(str(path)) if path else ""


#: ``(rule function, snapshot fields the rule needs on a clip, label)``.
_RULES = (
    (_rule_fps, ("clip_fps",), "frame-rate mismatch"),
    (_rule_offline, ("media_state",), "offline media"),
    (
        _rule_duplicate_tc,
        ("reel_name", "source_start_timecode", "media_path"),
        "duplicate source timecode",
    ),
    (_rule_reels, ("media_path",), "reel names"),
    (_rule_stacks, ("opacity",), "stacked and buried layers"),
    (_rule_gaps, ("start", "end"), "gaps and overlaps"),
    (_rule_effects, ("effects",), "fragile effects"),
    (_rule_head_handle, ("left_offset",), "source start at zero"),
    (_rule_duplicate_usage, ("left_offset", "media_path"), "duplicate usage"),
)


def lint_timeline(snapshot: dict) -> dict:
    """Run every conform rule over a timeline snapshot; report, never fix.

    ``snapshot`` is the dict ``assembly.snapshot_timeline_data`` returns (or a stored copy).  A
    rule runs only when at least one clip carries every field it needs (and, for the
    frame-rate rule, the snapshot has the timeline rate); otherwise it is listed under
    ``not_checked`` with the missing fields, and ``clean`` is False while anything is
    unchecked: a lint never says "clean" for rules it skipped.  Items on tracks are read as
    given: transitions are not clips, generators carry no media and are not linted for media.
    """
    items = list(snapshot.get("items") or [])
    snap = {
        "timeline_name": snapshot.get("timeline_name"),
        "timeline_fps": snapshot.get("timeline_fps"),
        "start_frame": snapshot.get("start_frame") or 0,
        "tracks": list(snapshot.get("tracks") or []),
        "items": items,
    }
    clips = [r for r in items if r.get("kind") == "clip"]
    findings: list[dict] = []
    not_checked: list[dict] = []
    if not items:
        not_checked.append({"rule": "every rule", "reason": "the snapshot contains no items"})
    else:
        for fn, needs, label in _RULES:
            usable = [r for r in clips if all(_has(r, f) for f in needs)]
            if label == "gaps and overlaps":
                usable = [r for r in items if r.get("kind") != "transition" and _has(r, "start")]
            if label == "frame-rate mismatch" and not snap["timeline_fps"]:
                not_checked.append(
                    {"rule": label, "reason": "no timeline frame rate in the snapshot"}
                )
                continue
            if not usable:
                not_checked.append({"rule": label, "reason": f"no clip carries {', '.join(needs)}"})
                continue
            findings.extend(fn(snap, usable))
    findings.sort(key=lambda f: (_RANK[f["severity"]], f["code"]))
    counts = {sev: sum(1 for f in findings if f["severity"] == sev) for sev in _RANK}
    return {
        "timeline_name": snap["timeline_name"],
        "item_count": len(items),
        "finding_count": len(findings),
        "counts": counts,
        "findings": findings,
        "not_checked": not_checked,
        "clean": not findings and not not_checked,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_conform_lint(timeline: str = "", snapshot: dict | str | None = None) -> str:
    """Lint a timeline for what an online editor finds the hard way, changing nothing.

    Rules: frame-rate mismatch, offline media, one reel and timecode on two files (misnamed
    cards), missing or overlong reel names, many or buried video layers, video gaps (the lead gap
    included) and overlaps, effects that do not survive XML or AAF (Scale to Frame Size, Warp
    Stabilizer, Lumetri...), clips that start on their source's first frame, and reused source
    ranges.  Findings are ``blocker``, ``warning`` or ``info``.  ``not_checked`` lists every rule that
    had no data on this build or timeline, and ``clean`` is false while any rule was skipped.
    Pass a stored ``snapshot`` (from ``cutmaster_snapshot_timeline``) to lint without Resolve.

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
        snapshot: A snapshot object or its JSON text; when given, ``timeline`` is ignored.
    """
    if snapshot is not None:
        if isinstance(snapshot, str):
            try:
                snapshot = json.loads(snapshot)
            except ValueError as exc:
                raise InvalidAddress(f"snapshot is not valid JSON: {exc}") from exc
        if not isinstance(snapshot, dict) or "items" not in snapshot:
            raise InvalidAddress("snapshot must be an object with an 'items' list")
    else:
        _, project, _ = _boilerplate()
        with _timeline_scope(project, timeline, _READ_CALLS) as tl:
            snapshot = snapshot_timeline_data(tl)
    return json.dumps(lint_timeline(snapshot), indent=2)
