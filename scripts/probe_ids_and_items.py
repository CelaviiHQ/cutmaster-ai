#!/usr/bin/env python3
"""Id lookups and what item lists contain on 21.2.1 (L0-G-015).

Runs in ``CutMaster-v7-Test`` under the Resolve gate, on timelines of its own
(``L0-G015-*``, deleted at the end): the shared ``T1``..``T3`` are not touched.

Measured:

* ``GetTimelineFromUniqueId`` for every timeline, an unknown id, an empty string,
  the id of a deleted timeline, and whether it changes ``GetCurrentTimeline()``;
* ``GetItemsByUniqueIds`` for video, audio and transition ids, a mix with an unknown
  id, an empty list, a duplicate id, an id from another timeline, order, and its cost
  against a walk of ``GetItemListInTrack`` on a timeline of several hundred items;
* whether ``GetItemListInTrack`` includes transitions and what ``GetType()`` says;
* ``Get/SetLeftOffset``, ``Get/SetRightOffset``, ``SetStart``/``SetEnd`` on a media
  clip, a Fusion composition clip, a generator and an adjustment clip;
* ``DuplicateTimeline`` gives the copy a new id;
* ids across ``SaveProject`` and close/reopen (``--reopen``; it closes the project).

``Timeline.GetSelectedClips()`` returning selected transitions cannot be scripted
(selection is a UI state) and is recorded as manual.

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
from _resolve_conn import (  # noqa: E402
    DATA_DIR,
    PROBE_DIR,
    SCRATCH_PROJECT,
    delete_timelines_named,
    find_clip,
    lane_session,
    safe,
    timelines_by_name,
)

PREFIX = "L0-G015"
UNKNOWN = "00000000-0000-0000-0000-000000000000"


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


def lookup(tl, ids) -> list:
    got = tl.GetItemsByUniqueIds(ids)
    return [x.GetUniqueId() if x else None for x in got] if got is not None else None


def build(project, pool, resolve):
    red = find_clip(pool, "Footage", "red_24.mov")
    blue = find_clip(pool, "Footage", "blue_24.mov")
    tone = find_clip(pool, "Audio", "tone_997.wav")
    if not (red and blue and tone):
        sys.exit("scratch fixtures missing: run make_scratch_project.py --confirm-switch")
    small = pool.CreateTimelineFromClips(
        f"{PREFIX}-small", [{"mediaPoolItem": c} for c in (red, blue)]
    )
    project.SetCurrentTimeline(small)
    pool.AppendToTimeline([{"mediaPoolItem": tone, "mediaType": 2}])
    extras = {
        "generator": safe(small.InsertGeneratorIntoTimeline, "Solid Color"),
        "title": safe(small.InsertTitleIntoTimeline, "Text"),
        "adjustment": safe(small.InsertGeneratorIntoTimeline, "Adjustment Clip"),
        "fusion_comp_clip": safe(small.InsertFusionCompositionIntoTimeline),
    }
    items = small.GetItemListInTrack("video", 1) or []
    transition = None
    if items:
        transition = safe(
            items[0].AddTransition,
            {
                "type": "Cross Dissolve",
                "category": "simple",
                "position": "end",
                "alignment": "center",
                "duration": 12,
            },
        )
    return small, {k: v["ok"] and bool(v["value"]) for k, v in extras.items()}, transition


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--reopen", action="store_true", help="also close and reopen the project")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    out: dict = {}
    with lane_session("G-015") as (resolve, project, pool):
        out["build"] = resolve.GetVersionString()
        delete_timelines_named(project, pool, PREFIX)
        small, extras, transition = build(project, pool, resolve)
        out["built"] = {"extras": extras, "transition": repr(transition)[:80]}
        rows = all_items(small)
        out["item_types"] = {
            "count": len(rows),
            "by_track_and_type": {
                t: dict(Counter(str(r["type"]) for r in rows if r["track"] == t))
                for t in sorted({r["track"] for r in rows})
            },
            "names": [(r["track"], r["name"], str(r["type"])) for r in rows],
        }
        ids = [r["id"] for r in rows]
        video_ids = [r["id"] for r in rows if r["track"].startswith("video")]
        audio_ids = [r["id"] for r in rows if r["track"].startswith("audio")]
        trans_ids = [r["id"] for r in rows if "transition" in str(r["type"]).lower()]
        by = {}
        by["all_ids_order_preserved"] = lookup(small, ids) == ids
        by["video_ids"] = lookup(small, video_ids) == video_ids
        by["audio_ids"] = lookup(small, audio_ids) == audio_ids
        by["transition_ids_resolve"] = (
            (lookup(small, trans_ids) == trans_ids) if trans_ids else None
        )
        by["mixed_with_unknown"] = lookup(small, [ids[0], UNKNOWN, ids[-1]]) == [
            ids[0],
            None,
            ids[-1],
        ]
        by["unknown_only_returns"] = repr(safe(small.GetItemsByUniqueIds, [UNKNOWN]))
        by["empty_list_returns"] = repr(safe(small.GetItemsByUniqueIds, []))
        by["duplicate_id"] = lookup(small, [ids[0], ids[0]])
        by["empty_string_id"] = repr(safe(small.GetItemsByUniqueIds, [""]))
        other = pool.CreateTimelineFromClips(
            f"{PREFIX}-other", [{"mediaPoolItem": find_clip(pool, "Footage", "film_23976.mov")}]
        )
        other_ids = [i.GetUniqueId() for i in other.GetItemListInTrack("video", 1) or []]
        by["id_from_another_timeline"] = lookup(small, other_ids)
        project.SetCurrentTimeline(small)
        out["GetItemsByUniqueIds"] = by

        # cost against a walk, on a timeline of several hundred items
        red = find_clip(pool, "Footage", "red_24.mov")
        big = pool.CreateEmptyTimeline(f"{PREFIX}-big")
        project.SetCurrentTimeline(big)
        infos = [
            {"mediaPoolItem": red, "startFrame": i % 100, "endFrame": (i % 100) + 4}
            for i in range(300)
        ]
        appended = pool.AppendToTimeline(infos)
        big_ids = [r["id"] for r in all_items(big)]
        t = time.perf_counter()
        got = big.GetItemsByUniqueIds(big_ids)
        t_lookup = time.perf_counter() - t
        t = time.perf_counter()
        all_items(big)
        t_walk = time.perf_counter() - t
        out["cost_s"] = {
            "items_appended": len(appended or []),
            "items": len(big_ids),
            "by_ids": round(t_lookup, 4),
            "walk_all_tracks": round(t_walk, 4),
            "lookup_complete": bool(got) and all(got),
        }
        project.SetCurrentTimeline(small)

        # Timeline lookups
        cur_before = project.GetCurrentTimeline().GetUniqueId()
        tl_rows = {}
        for name, tl in timelines_by_name(project).items():
            got_tl = project.GetTimelineFromUniqueId(tl.GetUniqueId())
            tl_rows[name] = {
                "returned": got_tl.GetName() if got_tl else None,
                "current_changed": project.GetCurrentTimeline().GetUniqueId() != cur_before,
            }
        out["GetTimelineFromUniqueId"] = {
            "per_timeline": tl_rows,
            "unknown_id": repr(safe(project.GetTimelineFromUniqueId, UNKNOWN)),
            "empty_string": repr(safe(project.GetTimelineFromUniqueId, "")),
        }
        dup = safe(small.DuplicateTimeline, f"{PREFIX}-dup")
        if dup["ok"] and dup["value"]:
            d = dup["value"]
            out["DuplicateTimeline"] = {
                "new_timeline_id": d.GetUniqueId() != small.GetUniqueId(),
                "item_ids_differ_from_original": not (
                    set(i["id"] for i in all_items(d)) & set(ids)
                ),
            }
            dead = d.GetUniqueId()
            project.SetCurrentTimeline(small)
            pool.DeleteTimelines([d])
            out["GetTimelineFromUniqueId"]["deleted_timeline"] = repr(
                safe(project.GetTimelineFromUniqueId, dead)
            )

        # offsets and SetStart/SetEnd per clip kind
        offsets = {}
        project.SetCurrentTimeline(small)
        for it in all_items(small):
            if it["track"].startswith("audio") and "tone" not in it["name"].lower():
                continue
            item = it["item"]
            kind = f"{it['track']}:{it['name']}"
            row = {"type": str(it["type"])}
            left, right = safe(item.GetLeftOffset), safe(item.GetRightOffset)
            row["GetLeftOffset"] = repr(left.get("value", left.get("error")))
            row["GetRightOffset"] = repr(right.get("value", right.get("error")))
            if left["ok"]:
                row["SetLeftOffset_same"] = repr(safe(item.SetLeftOffset, left["value"]))
            if right["ok"]:
                row["SetRightOffset_same"] = repr(safe(item.SetRightOffset, right["value"]))
            start, end = item.GetStart(), item.GetEnd()
            row["SetStart_same"] = repr(safe(item.SetStart, start))
            row["SetEnd_same"] = repr(safe(item.SetEnd, end))
            row["unchanged_after"] = (item.GetStart(), item.GetEnd()) == (start, end)
            offsets[kind] = row
        out["offsets_by_item"] = offsets
        out["GetSelectedClips"] = {
            "value": repr(safe(small.GetSelectedClips)),
            "manual": "whether selected transitions are returned needs a UI selection",
        }

        # ids across save and (optionally) close/reopen
        before = {n: t.GetUniqueId() for n, t in timelines_by_name(project).items()}
        item_before = ids
        pm = resolve.GetProjectManager()
        out["ids_after_save"] = {
            "saved": bool(pm.SaveProject()),
            "timeline_ids_same": {n: t.GetUniqueId() for n, t in timelines_by_name(project).items()}
            == before,
        }
        if args.reopen:
            pm.SaveProject()
            closed = pm.CloseProject(project)
            reopened = pm.LoadProject(SCRATCH_PROJECT)
            after_project = pm.GetCurrentProject()
            ok = bool(reopened) and after_project and after_project.GetName() == SCRATCH_PROJECT
            if ok:
                after = {n: t.GetUniqueId() for n, t in timelines_by_name(after_project).items()}
                tl2 = timelines_by_name(after_project).get(f"{PREFIX}-small")
                out["ids_after_reopen"] = {
                    "closed": bool(closed),
                    "timeline_ids_same": after == before,
                    "item_ids_same": [r["id"] for r in all_items(tl2)] == item_before
                    if tl2
                    else None,
                }
            else:
                out["ids_after_reopen"] = {"error": "could not reopen the scratch project"}
            project = after_project or project
            pool = project.GetMediaPool()
        if not args.keep:
            delete_timelines_named(project, pool, PREFIX)

    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"id_lookup-{out['build']}.json").write_text(text)
    if args.commit:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "id_lookup.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
