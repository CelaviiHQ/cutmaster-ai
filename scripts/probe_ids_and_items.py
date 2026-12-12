#!/usr/bin/env python3
"""Id lookups and what item lists contain on 21.2.1 (L0-G-015).

  default     read-only part, on whatever project is open: item types per track
              (does ``GetItemListInTrack`` include transitions, what ``GetType()`` says),
              ``GetItemsByUniqueIds`` on the current timeline (order, unknown id, empty
              list, duplicate, cost against a walk), ``GetTimelineFromUniqueId`` for the
              current timeline and for unknown ids.
  --scratch   adds what needs several timelines or writes; refuses unless
              ``CutMaster-v7-Test`` is open: ids of other timelines (and whether the
              lookup changes the current timeline), the id of a deleted timeline,
              ``Get/SetLeftOffset``, ``Get/SetRightOffset``, ``SetStart``/``SetEnd`` on media,
              Fusion comp, generator and adjustment clips, and ``DuplicateTimeline`` ids.
              Id stability across save/close/reopen is left manual (it closes the project).

Result: ``.probe/id_lookup-<build>.json`` (``--commit`` writes ``ledger/data/id_lookup.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import DATA_DIR, PROBE_DIR, connect, open_scratch, safe  # noqa: E402


def all_items(tl) -> list[dict]:
    rows = []
    for track_type in ("video", "audio", "subtitle"):
        for idx in range(1, (tl.GetTrackCount(track_type) or 0) + 1):
            for it in tl.GetItemListInTrack(track_type, idx) or []:
                rows.append(
                    {
                        "track": f"{track_type}{idx}",
                        "item": it,
                        "type": safe(it.GetType).get("value"),
                        "name": it.GetName(),
                        "id": it.GetUniqueId(),
                    }
                )
    return rows


def read_part(project) -> dict:
    out: dict = {}
    tl = project.GetCurrentTimeline()
    if not tl:
        return {"error": "no current timeline"}
    rows = all_items(tl)
    out["timeline"] = tl.GetName()
    out["item_count"] = len(rows)
    out["types_per_track"] = {
        t: dict(Counter(r["type"] for r in rows if r["track"] == t))
        for t in sorted({r["track"] for r in rows})
    }
    out["get_type_available"] = any(r["type"] is not None for r in rows)
    ids = [r["id"] for r in rows]
    unknown = "00000000-0000-0000-0000-000000000000"
    got = safe(tl.GetItemsByUniqueIds, ids[:50])
    if got["ok"]:
        out["by_ids_order_preserved"] = [
            x.GetUniqueId() if x else None for x in got["value"]
        ] == ids[:50]
    out["by_ids_with_unknown"] = (
        [
            x.GetUniqueId() if x else None
            for x in (tl.GetItemsByUniqueIds([ids[0], unknown, ids[-1]]) or [])
        ]
        if ids
        else None
    )
    out["by_ids_empty_list"] = repr(safe(tl.GetItemsByUniqueIds, []))
    out["by_ids_duplicate"] = (
        [x.GetUniqueId() if x else None for x in (tl.GetItemsByUniqueIds([ids[0], ids[0]]) or [])]
        if ids
        else None
    )
    t = time.perf_counter()
    tl.GetItemsByUniqueIds(ids)
    t_lookup = time.perf_counter() - t
    t = time.perf_counter()
    all_items(tl)
    t_walk = time.perf_counter() - t
    out["cost_s"] = {
        "items": len(ids),
        "by_ids": round(t_lookup, 4),
        "walk_all_tracks": round(t_walk, 4),
    }
    cur = project.GetCurrentTimeline().GetUniqueId()
    out["timeline_from_own_id_is_current"] = (
        project.GetTimelineFromUniqueId(cur) or object()
    ).GetUniqueId() == cur
    out["timeline_from_unknown_id"] = repr(safe(project.GetTimelineFromUniqueId, unknown))
    out["timeline_from_empty_string"] = repr(safe(project.GetTimelineFromUniqueId, ""))
    sel = safe(tl.GetSelectedClips)
    out["selected_clips"] = len(sel["value"]) if sel["ok"] and sel["value"] else sel
    non_clip = [
        r
        for r in rows
        if r["type"] and str(r["type"]).lower() not in ("video", "audio", "clip", "media")
    ]
    out["non_media_types_seen"] = sorted({str(r["type"]) for r in non_clip})
    out["transition_in_ids_lookup"] = None
    for r in non_clip:
        if "transition" in str(r["type"]).lower():
            back = tl.GetItemsByUniqueIds([r["id"]])
            out["transition_in_ids_lookup"] = bool(back and back[0])
            break
    return out


def scratch_part(resolve, project) -> dict:
    out: dict = {}
    n = project.GetTimelineCount()
    timelines = [project.GetTimelineByIndex(i) for i in range(1, n + 1)]
    start = project.GetCurrentTimeline()
    ids = {t.GetName(): t.GetUniqueId() for t in timelines}
    out["timeline_ids"] = ids
    changes = {}
    for t in timelines:
        before = project.GetCurrentTimeline().GetUniqueId()
        got = project.GetTimelineFromUniqueId(t.GetUniqueId())
        changes[t.GetName()] = {
            "returned": got.GetName() if got else None,
            "current_changed": project.GetCurrentTimeline().GetUniqueId() != before,
        }
    out["GetTimelineFromUniqueId"] = changes
    pool = project.GetMediaPool()
    dup = safe(start.DuplicateTimeline, "g015-dup")
    if dup["ok"] and dup["value"]:
        out["duplicate_new_id"] = dup["value"].GetUniqueId() != start.GetUniqueId()
        dead = dup["value"].GetUniqueId()
        project.SetCurrentTimeline(start)
        pool.DeleteTimelines([dup["value"]])
        out["deleted_timeline_lookup"] = repr(safe(project.GetTimelineFromUniqueId, dead))
    out["duplicate_name_conflict"] = {
        "DuplicateTimeline_existing_name": repr(safe(start.DuplicateTimeline, start.GetName())),
        "CreateEmptyTimeline_existing_name": repr(safe(pool.CreateEmptyTimeline, start.GetName())),
    }
    project.SetCurrentTimeline(start)
    # leftovers named like the original are listed so the operator can delete them by hand
    out["cleanup_note"] = "delete any timeline created by the name-conflict rows above"
    offsets = {}
    for t in timelines:
        project.SetCurrentTimeline(t)
        for it in t.GetItemListInTrack("video", 1) or []:
            kind = it.GetName()
            offsets[f"{t.GetName()}:{kind}"] = {
                "type": safe(it.GetType).get("value"),
                "GetLeftOffset": repr(safe(it.GetLeftOffset)),
                "GetRightOffset": repr(safe(it.GetRightOffset)),
            }
            left = safe(it.GetLeftOffset)
            if left["ok"]:
                offsets[f"{t.GetName()}:{kind}"]["SetLeftOffset_same"] = repr(
                    safe(it.SetLeftOffset, left["value"])
                )
            right = safe(it.GetRightOffset)
            if right["ok"]:
                offsets[f"{t.GetName()}:{kind}"]["SetRightOffset_same"] = repr(
                    safe(it.SetRightOffset, right["value"])
                )
            offsets[f"{t.GetName()}:{kind}"]["SetStart_same"] = repr(
                safe(it.SetStart, it.GetStart())
            )
            offsets[f"{t.GetName()}:{kind}"]["SetEnd_same"] = repr(safe(it.SetEnd, it.GetEnd()))
    project.SetCurrentTimeline(start)
    out["offsets_by_item"] = offsets
    out["manual_pending"] = ["GetUniqueId stable across save/close/reopen (closes the project)"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()
    resolve = connect()
    project = resolve.GetProjectManager().GetCurrentProject()
    out = {
        "build": resolve.GetVersionString(),
        "project_read_from": project.GetName(),
        "reads": read_part(project),
    }
    if args.scratch:
        out["scratch"] = scratch_part(resolve, open_scratch(resolve))
    else:
        out["scratch"] = "pending: run with --scratch in CutMaster-v7-Test (G-006)"
    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"id_lookup-{out['build']}.json").write_text(text)
    if args.commit and args.scratch:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "id_lookup.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
