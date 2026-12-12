"""Timeline archive: one routine for every caller (L0-F-046).

``archive_timeline`` duplicates a timeline into an ``Archive`` bin as
``<name>_archived_vNN`` and puts the user's current timeline and media-pool
folder back.  It returns a dict instead of raising so each caller decides what
a failure means.

All Resolve calls use positional arguments only.
"""

from __future__ import annotations

import logging
import re

from ..context import restoring_folder, restoring_timeline

log = logging.getLogger("cutmaster-ai")

ARCHIVE_BIN = "Archive"
TRACK_TYPES = ("video", "audio", "subtitle")


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------


def _timelines(project):
    out = []
    n = project.GetTimelineCount() or 0
    for i in range(1, n + 1):
        tl = project.GetTimelineByIndex(i)
        if tl:
            out.append(tl)
    return out


def _suffix_re(name: str) -> re.Pattern:
    return re.compile(re.escape(name) + r"_archived_v(\d+)$")


def next_archive_name(project, name: str) -> str:
    """``<name>_archived_vNN`` with NN past every existing suffix.

    Scanned on every build: below 21.2.1 a colliding name opens a blocking
    modal; on 21.2.1 it does not, but the scan still picks the next number.
    """
    pat = _suffix_re(name)
    top = 0
    for tl in _timelines(project):
        m = pat.match(tl.GetName() or "")
        if m:
            top = max(top, int(m.group(1)))
    return f"{name}_archived_v{top + 1:02d}"


def _find_or_make_bin(media_pool, root, name: str):
    for sub in root.GetSubFolderList() or []:
        if sub.GetName() == name:
            return sub
    return media_pool.AddSubFolder(root, name)


def archive_timeline(project, media_pool, timeline, note: str | None = None) -> dict:
    """Duplicate ``timeline`` into the Archive bin.

    Returns ``{archived, name, id, reason, note}``.  Never raises on a Resolve
    failure; the current timeline and folder are restored either way.
    """
    result = {"archived": False, "name": None, "id": None, "reason": "", "note": note}
    try:
        name = timeline.GetName()
        new_name = next_archive_name(project, name)
        with restoring_timeline(project), restoring_folder(media_pool):
            root = media_pool.GetRootFolder()
            archive_bin = _find_or_make_bin(media_pool, root, ARCHIVE_BIN)
            if not archive_bin:
                result["reason"] = "could not create the Archive bin"
                return result
            dup = timeline.DuplicateTimeline(new_name)
            if not dup:
                result["reason"] = "DuplicateTimeline returned nothing"
                return result
            item = dup.GetMediaPoolItem()
            moved = bool(item) and bool(media_pool.MoveClips([item], archive_bin))
            result.update(archived=True, name=dup.GetName(), id=dup.GetUniqueId())
            if not moved:
                result["reason"] = "duplicated but left outside the Archive bin"
    except Exception as exc:  # noqa: BLE001 - callers decide; see module docstring
        log.exception("archive_timeline failed")
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def list_archives(project, name: str) -> list[dict]:
    """Archives of ``name``, oldest first: ``{version, name, id}``."""
    pat = _suffix_re(name)
    found = []
    for tl in _timelines(project):
        m = pat.match(tl.GetName() or "")
        if m:
            found.append({"version": int(m.group(1)), "name": tl.GetName(), "id": tl.GetUniqueId()})
    return sorted(found, key=lambda r: r["version"])


def rollback(project, archive_id: str) -> dict:
    """Make an archive the current timeline (not deleted, not renamed)."""
    for tl in _timelines(project):
        if tl.GetUniqueId() == archive_id:
            ok = bool(project.SetCurrentTimeline(tl))
            now = project.GetCurrentTimeline()
            ok = ok and bool(now) and now.GetUniqueId() == archive_id
            return {
                "rolled_back": ok,
                "name": tl.GetName(),
                "id": archive_id,
                "reason": "" if ok else "SetCurrentTimeline did not take",
            }
    return {
        "rolled_back": False,
        "name": None,
        "id": archive_id,
        "reason": "no timeline with that id",
    }


# ---------------------------------------------------------------------------
# Item snapshots and diffs
# ---------------------------------------------------------------------------


def snapshot_items(timeline) -> dict[str, dict]:
    """Fingerprint every item by unique id.

    ``left`` is ``GetLeftOffset`` where it succeeds; on 21.2.1 it fails for
    Fusion comps, generators and adjustment clips, which keep ``left=None`` and
    are compared by start and end only.
    """
    snap: dict[str, dict] = {}
    for ttype in TRACK_TYPES:
        for idx in range(1, (timeline.GetTrackCount(ttype) or 0) + 1):
            for item in timeline.GetItemListInTrack(ttype, idx) or []:
                try:
                    left = item.GetLeftOffset()
                except Exception:  # noqa: BLE001
                    left = None
                snap[item.GetUniqueId()] = {
                    "track": f"{ttype}:{idx}",
                    "start": item.GetStart(),
                    "end": item.GetEnd(),
                    "left": left if isinstance(left, int | float) else None,
                }
    return snap


def diff_snapshots(a: dict[str, dict], b: dict[str, dict]) -> dict[str, list]:
    """Items ``added``, ``removed``, ``moved`` (same length, new place) or ``trimmed``."""
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    moved: list[str] = []
    trimmed: list[str] = []
    for key in sorted(set(a) & set(b)):
        x, y = a[key], b[key]
        same_len = (x["end"] - x["start"]) == (y["end"] - y["start"])
        left_changed = x["left"] is not None and y["left"] is not None and x["left"] != y["left"]
        if not same_len or left_changed:
            trimmed.append(key)
        elif x["track"] != y["track"] or x["start"] != y["start"]:
            moved.append(key)
    return {"added": added, "removed": removed, "moved": moved, "trimmed": trimmed}
