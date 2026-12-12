#!/usr/bin/env python3
"""Which calls act on the handle you pass and which on the current timeline? (L0-G-005)

Needs ``CutMaster-v7-Test`` open with two timelines. Current = A, handle = B; for each
call record which timeline it affected and whether ``GetCurrentTimeline()`` changed,
then restore. The result sets ``FOLLOWS_CURRENT`` and ``MOVES_CURRENT`` that
``addressing.use_timeline()`` (F-016) reads.

  python scripts/probe_current_timeline.py --a T1 --b T2 [--commit]

Result: ``.probe/current_timeline-<build>.json``; ``--commit`` writes
``src/cutmaster_ai/ledger/data/current_timeline.json``. Every call is undone by a
marker/track/timeline cleanup in the same row; exports go to a temp dir.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import DATA_DIR, PROBE_DIR, connect, open_scratch, safe  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--a", default="T1")
    ap.add_argument("--b", default="T2")
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()
    resolve = connect()
    project = open_scratch(resolve)
    pool = project.GetMediaPool()
    by_name = {
        project.GetTimelineByIndex(i).GetName(): project.GetTimelineByIndex(i)
        for i in range(1, project.GetTimelineCount() + 1)
    }
    if args.a not in by_name or args.b not in by_name:
        sys.exit(
            f"scratch project needs timelines {args.a!r} and {args.b!r}; found {sorted(by_name)}"
        )
    A, B = by_name[args.a], by_name[args.b]
    tmp = Path(tempfile.mkdtemp(prefix="cm-g005-"))

    def cur() -> str:
        return project.GetCurrentTimeline().GetName()

    def count_items(tl):
        return sum(
            len(tl.GetItemListInTrack("video", i) or [])
            for i in range(1, tl.GetTrackCount("video") + 1)
        )

    def markers(tl):
        return len(tl.GetMarkers() or {})

    rows = []

    def probe(name, call, effect):
        """effect(tl) -> comparable snapshot of the thing the call changes; affected = which timeline's snapshot moved."""
        project.SetCurrentTimeline(A)
        before = {"A": effect(A), "B": effect(B)}
        r = safe(call)
        after = {"A": effect(A), "B": effect(B)}
        affected = [k for k in ("A", "B") if before[k] != after[k]]
        rows.append(
            {
                "call": name,
                "result": repr(r.get("value", r.get("error")))[:120],
                "affected": affected,
                "current_after": cur(),
                "current_moved": cur() != args.a,
            }
        )
        project.SetCurrentTimeline(A)

    probe("Timeline.AddMarker(B)", lambda: B.AddMarker(5, "Blue", "g005", "", 1), markers)
    B.DeleteMarkerAtFrame(5)
    probe("Timeline.GetMarkers(B)", B.GetMarkers, lambda t: 0)
    probe("Timeline.AddTrack(B)", lambda: B.AddTrack("video"), lambda t: t.GetTrackCount("video"))
    probe("Timeline.GetItemListInTrack(B)", lambda: B.GetItemListInTrack("video", 1), lambda t: 0)
    probe(
        "Timeline.SetCurrentTimecode(B)",
        lambda: B.SetCurrentTimecode("01:00:00:05"),
        lambda t: t.GetCurrentTimecode(),
    )
    probe("Timeline.GetStartFrame(B)", B.GetStartFrame, lambda t: 0)
    probe(
        "Timeline.Export(B) FCPXML",
        lambda: B.Export(str(tmp / "b.fcpxml"), resolve.EXPORT_FCPXML_1_10, resolve.EXPORT_NONE),
        lambda t: 0,
    )
    first = (B.GetItemListInTrack("video", 1) or [None])[0]
    if first:
        probe("Timeline.SetClipsLinked(B)", lambda: B.SetClipsLinked([first], False), lambda t: 0)
        probe("Timeline.DeleteClips(B)", lambda: B.DeleteClips([first]), count_items)
    probe("Timeline.GrabStill(B)", B.GrabStill, lambda t: 0)
    clip = None
    for f in pool.GetRootFolder().GetSubFolderList() or []:
        if f.GetName() == "Footage" and f.GetClipList():
            clip = f.GetClipList()[0]
    if clip:
        probe(
            "MediaPool.AppendToTimeline",
            lambda: pool.AppendToTimeline([{"mediaPoolItem": clip}]),
            count_items,
        )
        probe(
            "MediaPool.InsertTitleIntoTimeline family",
            lambda: A.InsertTitleIntoTimeline("Text"),
            count_items,
        )
        probe(
            "MediaPool.CreateTimelineFromClips",
            lambda: pool.CreateTimelineFromClips("g005-new", [{"mediaPoolItem": clip}]),
            lambda t: 0,
        )
    dup = {}
    probe(
        "Timeline.DuplicateTimeline(B)",
        lambda: dup.setdefault("t", B.DuplicateTimeline("g005-dup")),
        lambda t: 0,
    )
    extra = [
        project.GetTimelineByIndex(i)
        for i in range(1, project.GetTimelineCount() + 1)
        if project.GetTimelineByIndex(i).GetName().startswith("g005-")
    ]
    if extra:
        project.SetCurrentTimeline(extra[0])
        r = safe(pool.DeleteTimelines, extra[:1])
        rows.append(
            {
                "call": "MediaPool.DeleteTimelines(current)",
                "result": repr(r.get("value")),
                "current_after": cur(),
                "note": "which timeline becomes current after deleting the current one",
            }
        )
        pool.DeleteTimelines([t for t in extra[1:]])
    project.SetCurrentTimeline(A)
    rows.append(
        {
            "call": "Project.SetCurrentTimeline(B)",
            "result": repr(project.SetCurrentTimeline(B)),
            "readback": cur(),
        }
    )
    project.SetCurrentTimeline(A)
    out = {
        "build": resolve.GetVersionString(),
        "a": args.a,
        "b": args.b,
        "rows": rows,
        "FOLLOWS_CURRENT": sorted(
            r["call"]
            for r in rows
            if "B" not in r.get("affected", ["B"])
            and r.get("affected") is not None
            and "A" in r.get("affected", [])
        ),
        "MOVES_CURRENT": sorted(r["call"] for r in rows if r.get("current_moved")),
        "not_run_here": [
            "ImportIntoTimeline",
            "ImportTimelineFromFile (needs a file with known structure)",
        ],
        "name_conflict_and_id_rows": "see probe_ids_and_items.py --scratch",
    }
    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"current_timeline-{out['build']}.json").write_text(text)
    if args.commit:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "current_timeline.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
