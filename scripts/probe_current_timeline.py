#!/usr/bin/env python3
"""Which calls act on the handle you pass and which on the current timeline? (L0-G-005)

Builds two disposable timelines of its own in ``CutMaster-v7-Test`` (``L0-G005-A`` with
current = A, ``L0-G005-B`` as the handle), makes them differ in every way a call could
show (markers, items, tracks, playhead, start timecode), and for each call records:

* reads: whether the value the handle returns is B's or A's (compared with the value
  read after making each one current in turn);
* writes: which timeline's state moved (state is read after making each current); a call
  that was refused and changed nothing is repeated with B current as a control;
* whether ``GetCurrentTimeline()`` or the page moved because of the call.

  python scripts/probe_current_timeline.py [--commit]

Holds the Resolve gate for the whole run and restores the starting timeline, folder
and page. Result: ``.probe/current_timeline-<build>.json``; ``--commit`` writes
``src/cutmaster_ai/ledger/data/current_timeline.json``, which
``ledger/current_timeline.py`` is pinned to by a test.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import (  # noqa: E402
    DATA_DIR,
    PROBE_DIR,
    delete_timelines_named,
    find_clip,
    lane_session,
    safe,
    timelines_by_name,
)

PREFIX = "L0-G005"


def ids(items) -> list:
    return [i.GetUniqueId() if i else None for i in (items or [])]


def state(tl) -> dict:
    """Everything a probed call could change, read through ``tl`` (which must be current)."""
    first_v = (tl.GetItemListInTrack("video", 1) or [None])[0]
    return {
        "name": tl.GetName(),
        "markers": {k: v.get("name") for k, v in (tl.GetMarkers() or {}).items()},
        "v1": ids(tl.GetItemListInTrack("video", 1)),
        "v2": ids(tl.GetItemListInTrack("video", 2)),
        "a1": ids(tl.GetItemListInTrack("audio", 1)),
        "tracks": [tl.GetTrackCount("video"), tl.GetTrackCount("audio")],
        "track_name_v1": tl.GetTrackName("video", 1),
        "track_enabled_v1": tl.GetIsTrackEnabled("video", 1),
        "track_locked_v1": tl.GetIsTrackLocked("video", 1),
        "timecode": tl.GetCurrentTimecode(),
        "start_tc": tl.GetStartTimecode(),
        "mark_in_out": repr(tl.GetMarkInOut()),
        "linked_first_v": ids(first_v.GetLinkedItems()) if first_v else None,
        "setting_width": tl.GetSetting("timelineOutputResolutionWidth"),
        "enabled": tl.GetIsEnabled(),
        "v1_starts": [i.GetStart() for i in tl.GetItemListInTrack("video", 1) or []],
        "v2_starts": [i.GetStart() for i in tl.GetItemListInTrack("video", 2) or []],
    }


class Probe:
    def __init__(self, resolve, project, pool, a, b):
        self.resolve, self.project, self.pool, self.A, self.B = resolve, project, pool, a, b
        self.rows: list[dict] = []

    def cur_id(self):
        cur = self.project.GetCurrentTimeline()
        return cur.GetUniqueId() if cur else None

    def make_current(self, tl) -> None:
        self.project.SetCurrentTimeline(tl)
        assert self.cur_id() == tl.GetUniqueId(), "could not switch the current timeline"

    def snap_both(self) -> dict:
        out = {}
        for key, tl in (("A", self.A), ("B", self.B)):
            self.make_current(tl)
            out[key] = state(tl)
        self.make_current(self.A)
        return out

    # -- reads ---------------------------------------------------------------
    def read(self, label: str, getter) -> None:
        """``getter(tl)`` -> comparable value. Run on B while A is current."""
        self.make_current(self.B)
        truth_b = safe(lambda: getter(self.B))
        self.make_current(self.A)
        truth_a = safe(lambda: getter(self.A))
        got = safe(lambda: getter(self.B))
        moved = self.cur_id() != self.A.GetUniqueId()
        if got["ok"] and truth_a["ok"] and truth_b["ok"]:
            if truth_a["value"] == truth_b["value"]:
                verdict = "undetermined"
            elif got["value"] == truth_b["value"]:
                verdict = "handle"
            elif got["value"] == truth_a["value"]:
                verdict = "follows_current"
            else:
                verdict = "neither"
        else:
            verdict = "error"
        self.rows.append(
            {
                "call": label,
                "kind": "read",
                "verdict": verdict,
                "current_moved": moved,
                "value": repr(got.get("value", got.get("error")))[:100],
                "truth_a": repr(truth_a.get("value", truth_a.get("error")))[:80],
                "truth_b": repr(truth_b.get("value", truth_b.get("error")))[:80],
            }
        )
        self.make_current(self.A)

    # -- writes --------------------------------------------------------------
    def write(self, label: str, call, *, undo=None, note: str = "") -> None:
        """Run ``call()`` with current = A; report which timeline's state changed.

        A call that changed nothing and was refused is run again with B current as a control:
        if the control takes effect, the call needs its target to be the current timeline.
        """
        page0 = self.resolve.GetCurrentPage()
        self.make_current(self.A)
        before = self.snap_both()
        res = safe(call)
        moved_to = self.cur_id()
        page_after = self.resolve.GetCurrentPage()
        after = self.snap_both()
        affected = [k for k in ("A", "B") if before[k] != after[k]]
        row = {
            "call": label,
            "kind": "write",
            "returned": repr(res.get("value", res.get("error")))[:100],
            "affected": affected,
            "diff": {
                k: sorted(f for f in before[k] if before[k][f] != after[k][f]) for k in affected
            },
            "current_moved": moved_to != self.A.GetUniqueId(),
            "current_after": next(
                (
                    n
                    for n, t in timelines_by_name(self.project).items()
                    if t.GetUniqueId() == moved_to
                ),
                moved_to,
            ),
            "page_changed_to": page_after if page_after != page0 else None,
            "folder_after": self.pool.GetCurrentFolder().GetName(),
            "note": note,
        }
        if undo:
            self.make_current(self.B)
            safe(undo)
        if not affected and not row["current_moved"] and not res.get("value"):
            self.make_current(self.B)
            state_b = state(self.B)
            ctrl = safe(call)
            row["control_with_target_current"] = {
                "returned": repr(ctrl.get("value", ctrl.get("error")))[:60],
                "changed_state": state(self.B) != state_b,
            }
            if undo:
                safe(undo)
        if affected == ["B"]:
            row["verdict"] = "handle"
        elif affected == ["A"]:
            row["verdict"] = "follows_current"
        elif row.get("control_with_target_current", {}).get("changed_state"):
            row["verdict"] = "requires_current"
        elif row["current_moved"]:
            row["verdict"] = "moves_current"
        else:
            row["verdict"] = "inconclusive"
        self.rows.append(row)
        self.make_current(self.A)
        if self.resolve.GetCurrentPage() != page0:
            self.resolve.OpenPage(page0)


def build(resolve, project, pool):
    red = find_clip(pool, "Footage", "red_24.mov")
    blue = find_clip(pool, "Footage", "blue_24.mov")
    film = find_clip(pool, "Footage", "film_23976.mov")
    tone = find_clip(pool, "Audio", "tone_997.wav")
    if not all((red, blue, film, tone)):
        sys.exit("scratch fixtures missing: run make_scratch_project.py --confirm-switch")
    a = pool.CreateTimelineFromClips(f"{PREFIX}-A", [{"mediaPoolItem": c} for c in (red, blue)])
    b = pool.CreateTimelineFromClips(
        f"{PREFIX}-B", [{"mediaPoolItem": c} for c in (blue, red, film)]
    )
    if not (a and b):
        sys.exit("could not create the two probe timelines")
    for tl, start_tc, play in (
        (a, "01:00:00:00", "01:00:01:00"),
        (b, "02:00:00:00", "02:00:07:00"),
    ):
        project.SetCurrentTimeline(tl)
        tl.SetStartTimecode(start_tc)
        pool.AppendToTimeline([{"mediaPoolItem": tone, "mediaType": 2}])
        tl.SetCurrentTimecode(play)
    project.SetCurrentTimeline(a)
    a.AddMarker(10, "Blue", "a-marker", "", 1)
    project.SetCurrentTimeline(b)
    b.AddMarker(12, "Red", "b-marker-1", "", 1)
    b.AddMarker(40, "Green", "b-marker-2", "", 1)
    b.AddTrack("video")
    b.SetTrackName("video", 1, "B-main")
    b.SetMarkInOut(100, 200, "all")
    project.SetCurrentTimeline(a)
    return a, b


def run_reads(p, resolve, b, outdir) -> None:
    p.read(
        "Timeline.GetMarkers",
        lambda t: {k: v["name"] for k, v in (t.GetMarkers() or {}).items()},
    )
    p.read("Timeline.GetItemListInTrack(video,1)", lambda t: ids(t.GetItemListInTrack("video", 1)))
    p.read("Timeline.GetItemListInTrack(audio,1)", lambda t: ids(t.GetItemListInTrack("audio", 1)))
    p.read("Timeline.GetTrackCount(video)", lambda t: t.GetTrackCount("video"))
    p.read("Timeline.GetTrackName(video,1)", lambda t: t.GetTrackName("video", 1))
    p.read("Timeline.GetIsTrackEnabled(video,1)", lambda t: t.GetIsTrackEnabled("video", 1))
    p.read("Timeline.GetCurrentTimecode", lambda t: t.GetCurrentTimecode())
    p.read("Timeline.GetStartTimecode", lambda t: t.GetStartTimecode())
    p.read("Timeline.GetStartFrame", lambda t: t.GetStartFrame())
    p.read("Timeline.GetEndFrame", lambda t: t.GetEndFrame())
    p.read("Timeline.GetName", lambda t: t.GetName())
    p.read("Timeline.GetUniqueId", lambda t: t.GetUniqueId())
    p.read("Timeline.GetMarkInOut", lambda t: repr(t.GetMarkInOut()))
    p.read(
        "Timeline.GetCurrentVideoItem",
        lambda t: (lambda i: i.GetUniqueId() if i else None)(t.GetCurrentVideoItem()),
    )
    p.read(
        "Timeline.GetMediaPoolItem",
        lambda t: (lambda i: i.GetUniqueId() if i else None)(t.GetMediaPoolItem()),
    )
    b_ids = ids(b.GetItemListInTrack("video", 1))
    p.read("Timeline.GetItemsByUniqueIds(B ids)", lambda t: ids(t.GetItemsByUniqueIds(b_ids)))
    p.read("Timeline.GetSelectedClips", lambda t: ids(t.GetSelectedClips()))

    def export_names(t):
        path = outdir / f"l0-g005-{t.GetUniqueId()[:8]}.edl"
        ok = t.Export(str(path), resolve.EXPORT_EDL, resolve.EXPORT_NONE)
        text = path.read_text(errors="ignore") if ok and path.is_file() else ""
        path.unlink(missing_ok=True)
        return sorted(n for n in ("film_23976", "red_24", "blue_24") if n in text)

    p.read("Timeline.Export (EDL content)", export_names)


def run_writes(p, resolve, project, pool, a, b, outdir) -> dict:
    W = p.write
    W(
        "Timeline.AddMarker",
        lambda: b.AddMarker(60, "Cyan", "w", "", 1),
        undo=lambda: b.DeleteMarkerAtFrame(60),
    )
    W(
        "Timeline.DeleteMarkerAtFrame",
        lambda: b.DeleteMarkerAtFrame(12),
        undo=lambda: b.AddMarker(12, "Red", "b-marker-1", "", 1),
    )
    W(
        "Timeline.SetCurrentTimecode",
        lambda: b.SetCurrentTimecode("02:00:09:00"),
        undo=lambda: b.SetCurrentTimecode("02:00:07:00"),
    )
    W(
        "Timeline.AddTrack(video)",
        lambda: b.AddTrack("video"),
        undo=lambda: b.DeleteTrack("video", 3),
    )
    W(
        "Timeline.DeleteTrack(video,2)",
        lambda: b.DeleteTrack("video", 2),
        undo=lambda: b.AddTrack("video"),
    )
    W(
        "Timeline.SetTrackName",
        lambda: b.SetTrackName("video", 1, "renamed"),
        undo=lambda: b.SetTrackName("video", 1, "B-main"),
    )
    W(
        "Timeline.SetTrackEnable",
        lambda: b.SetTrackEnable("video", 1, False),
        undo=lambda: b.SetTrackEnable("video", 1, True),
    )
    W(
        "Timeline.SetTrackLock",
        lambda: b.SetTrackLock("video", 1, True),
        undo=lambda: b.SetTrackLock("video", 1, False),
    )
    W(
        "Timeline.SetName",
        lambda: b.SetName(f"{PREFIX}-B2"),
        undo=lambda: b.SetName(f"{PREFIX}-B"),
    )
    W(
        "Timeline.SetSetting",
        lambda: (
            b.SetSetting("useCustomSettings", "1"),
            b.SetSetting("timelineOutputResolutionWidth", "1280"),
        )[-1],
        undo=lambda: b.SetSetting("useCustomSettings", "0"),
    )
    W(
        "Timeline.SetMarkInOut",
        lambda: b.SetMarkInOut(300, 400, "all"),
        undo=lambda: b.SetMarkInOut(100, 200, "all"),
    )
    W(
        "Timeline.ClearMarkInOut",
        lambda: b.ClearMarkInOut("all"),
        undo=lambda: b.SetMarkInOut(100, 200, "all"),
    )
    # A disabled timeline cannot be made current (SetCurrentTimeline leaves the current one), so
    # the generic before/after snapshot (which makes each timeline current) cannot run on it.
    p.make_current(a)
    set_ret = safe(lambda: b.SetIsEnabled(False))
    flags = {"A": a.GetIsEnabled(), "B": b.GetIsEnabled()}
    switch_ret = safe(lambda: project.SetCurrentTimeline(b))
    switched = p.cur_id() == b.GetUniqueId()
    safe(lambda: b.SetIsEnabled(True))
    p.make_current(a)
    p.rows.append(
        {
            "call": "Timeline.GetIsEnabled",
            "kind": "read",
            "verdict": "handle" if flags == {"A": True, "B": False} else "inconclusive",
            "current_moved": False,
            "value": repr(flags["B"]),
            "truth_a": repr(flags["A"]),
            "truth_b": repr(flags["B"]),
            "note": "B disabled, A current: the handle's own flag came back",
        }
    )
    p.rows.append(
        {
            "call": "Timeline.SetIsEnabled",
            "kind": "write",
            "returned": repr(set_ret.get("value", set_ret.get("error")))[:100],
            "affected": [k for k, v in flags.items() if v is False],
            "current_moved": False,
            "verdict": "handle" if flags == {"A": True, "B": False} else "inconclusive",
            "note": "SetCurrentTimeline(disabled timeline) returned "
            f"{switch_ret.get('value')!r} and the current timeline "
            f"{'moved' if switched else 'did not move'}",
        }
    )
    W(
        "Timeline.SetStartTimecode",
        lambda: b.SetStartTimecode("03:00:00:00"),
        undo=lambda: b.SetStartTimecode("02:00:00:00"),
    )
    b_items, b_audio = b.GetItemListInTrack("video", 1), b.GetItemListInTrack("audio", 1)
    if b_items and b_audio:
        W(
            "Timeline.SetClipsLinked",
            lambda: b.SetClipsLinked([b_items[0], b_audio[0]], True),
            undo=lambda: b.SetClipsLinked([b_items[0], b_audio[0]], False),
        )
    # DeleteGaps needs a gap that closes: a V2 item placed past the end of V1 on both timelines.
    red_clip = find_clip(pool, "Footage", "red_24.mov")
    for tl in (a, b):
        p.make_current(tl)
        pool.AppendToTimeline(
            [
                {
                    "mediaPoolItem": red_clip,
                    "trackIndex": 2,
                    "recordFrame": tl.GetEndFrame() + 100,
                    "mediaType": 1,
                }
            ]
        )
    p.make_current(a)
    W("Timeline.DeleteGaps", lambda: b.DeleteGaps(), note="a V2 item sits 100 frames past V1's end")
    W("Timeline.InsertTitleIntoTimeline", lambda: b.InsertTitleIntoTimeline("Text"))
    W("Timeline.InsertGeneratorIntoTimeline", lambda: b.InsertGeneratorIntoTimeline("Solid Color"))
    W(
        "Timeline.DeleteClips",
        lambda: b.DeleteClips(b.GetItemListInTrack("video", 1)[-1:]),
        note="removes B's last V1 item",
    )
    gallery = project.GetGallery()
    album = gallery.GetCurrentStillAlbum() if gallery else None
    stills_before = len(album.GetStills() or []) if album else 0
    W("Timeline.GrabStill", lambda: b.GrabStill())
    if album:
        extra = (album.GetStills() or [])[stills_before:]
        p.rows[-1]["stills_added"] = len(extra)
        if extra:
            album.DeleteStills(extra)
    if album:
        stills_before = len(album.GetStills() or [])
        W("Timeline.GrabAllStills", lambda: b.GrabAllStills(1))
        extra = (album.GetStills() or [])[stills_before:]
        p.rows[-1]["stills_added"] = len(extra)
        if extra:
            album.DeleteStills(extra)
    if gallery is not None and album is not None:
        others = [x for x in gallery.GetGalleryStillAlbums() or [] if x != album]
        if others:
            W(
                "Gallery.SetCurrentStillAlbum",
                lambda: gallery.SetCurrentStillAlbum(others[0]),
                undo=lambda: gallery.SetCurrentStillAlbum(album),
                note="album switch from the Edit page",
            )
    W(
        "Timeline.CreateCompoundClip",
        lambda: b.CreateCompoundClip(b.GetItemListInTrack("video", 1)[:1], {"name": "L0-G005-cc"}),
    )

    # MediaPool and Timeline calls that make or land on timelines
    red = find_clip(pool, "Footage", "red_24.mov")
    W(
        "MediaPool.AppendToTimeline",
        lambda: pool.AppendToTimeline([{"mediaPoolItem": red}]),
        note="lands on the current timeline by construction",
    )
    W("MediaPool.CreateEmptyTimeline", lambda: pool.CreateEmptyTimeline(f"{PREFIX}-empty"))
    W(
        "MediaPool.CreateTimelineFromClips",
        lambda: pool.CreateTimelineFromClips(f"{PREFIX}-tfc", [{"mediaPoolItem": red}]),
    )
    W("Timeline.DuplicateTimeline", lambda: b.DuplicateTimeline(f"{PREFIX}-dup"))
    # FCPXML 1.10 exports a bundle *directory* named as given, which ImportTimelineFromFile
    # refuses (None); FCP7 XML is a plain file and imports.
    # Exported from a plain two-clip timeline: B by now holds a compound clip, a generator and a
    # title, and its own export does not import back.
    fcp = outdir / "l0-g005-import.xml"
    plain = pool.CreateTimelineFromClips(
        f"{PREFIX}-src",
        [{"mediaPoolItem": c} for c in (red, find_clip(pool, "Footage", "blue_24.mov"))],
    )
    p.make_current(plain)
    export_ok = plain.Export(str(fcp), resolve.EXPORT_FCP_7_XML, resolve.EXPORT_NONE)
    p.make_current(a)
    produced = sorted(outdir.glob("l0-g005-import*"))
    export_note = {"Export returned": repr(export_ok), "files": [x.name for x in produced]}
    if produced:
        real = produced[0]
        W(
            "MediaPool.ImportTimelineFromFile",
            lambda: pool.ImportTimelineFromFile(str(real), {"timelineName": f"{PREFIX}-imp"}),
            note=f"file {real.name}",
        )
        W(
            "Timeline.ImportIntoTimeline",
            lambda: b.ImportIntoTimeline(str(real), {"importSourceClips": True}),
            note=f"file {real.name}",
        )
    for x in outdir.glob("l0-g005-import*"):
        shutil.rmtree(x) if x.is_dir() else x.unlink()
    return export_note


def run_lifecycle(p, project, pool, a, b) -> tuple[dict, dict]:
    def names():
        return [
            project.GetTimelineByIndex(i).GetName()
            for i in range(1, project.GetTimelineCount() + 1)
        ]

    conflict = {}
    r = safe(lambda: b.DuplicateTimeline(f"{PREFIX}-A"))
    conflict["DuplicateTimeline_existing_name"] = {
        "returned": repr(r.get("value", r.get("error")))[:60],
        "timelines_with_that_name": names().count(f"{PREFIX}-A"),
    }
    r = safe(lambda: pool.CreateEmptyTimeline(f"{PREFIX}-A"))
    conflict["CreateEmptyTimeline_existing_name"] = {
        "returned": repr(r.get("value", r.get("error")))[:60],
        "timelines_with_that_name": names().count(f"{PREFIX}-A"),
    }
    dele = {}
    victims = [t for n, t in timelines_by_name(project).items() if n == f"{PREFIX}-empty"]
    if victims:
        p.make_current(victims[0])
        r = safe(lambda: pool.DeleteTimelines(victims[:1]))
        cur = project.GetCurrentTimeline()
        dele["delete_current_timeline"] = {
            "returned": repr(r.get("value", r.get("error"))),
            "current_after": cur.GetName() if cur else None,
        }
    victims = [t for n, t in timelines_by_name(project).items() if n == f"{PREFIX}-tfc"]
    if victims:
        p.make_current(a)
        r = safe(lambda: pool.DeleteTimelines(victims[:1]))
        dele["delete_other_timeline"] = {
            "returned": repr(r.get("value", r.get("error"))),
            "current_after": project.GetCurrentTimeline().GetName(),
        }
    p.make_current(a)
    sct = project.SetCurrentTimeline(b)
    dele["SetCurrentTimeline"] = {
        "returned": repr(sct),
        "readback": project.GetCurrentTimeline().GetName(),
    }
    p.make_current(a)
    gt = project.GetTimelineFromUniqueId(b.GetUniqueId())
    dele["GetTimelineFromUniqueId"] = {
        "returned": gt.GetName() if gt else None,
        "current_moved": p.cur_id() != a.GetUniqueId(),
    }
    return conflict, dele


def summarise(rows: list[dict]) -> dict:
    """The method-name sets ``ledger/current_timeline.py`` carries."""

    def method(r):
        return r["call"].split(".", 1)[1].split("(")[0].split(" ")[0]

    tl = [r for r in rows if r["call"].startswith("Timeline.")]
    follows = {method(r) for r in tl if r.get("verdict") in ("follows_current", "requires_current")}
    handle = {method(r) for r in tl if r.get("verdict") == "handle"}
    moves = {r["call"] for r in rows if r.get("current_moved")}
    inconclusive = sorted(
        r["call"]
        for r in rows
        if r.get("verdict") in ("inconclusive", "neither", "error", "undetermined")
    )
    moves_page = {r["call"]: r["page_changed_to"] for r in rows if r.get("page_changed_to")}
    return {
        "moves_page": moves_page,
        "follows_current_timeline_methods": sorted(follows),
        "handle_bound_timeline_methods": sorted(handle - follows),
        "moves_current": sorted(moves),
        "inconclusive": inconclusive,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--keep", action="store_true", help="leave the probe timelines in place")
    args = ap.parse_args()
    with lane_session("G-005") as (resolve, project, pool):
        from cutmaster_ai.resolve import resolve_safe_dir_ex

        outdir = Path(resolve_safe_dir_ex(str(Path.home() / "Documents" / "resolve-exports"))[0])
        outdir.mkdir(parents=True, exist_ok=True)
        delete_timelines_named(project, pool, PREFIX)
        a, b = build(resolve, project, pool)
        p = Probe(resolve, project, pool, a, b)
        first_state = p.snap_both()
        run_reads(p, resolve, b, outdir)
        export_note = run_writes(p, resolve, project, pool, a, b, outdir)
        conflict, dele = run_lifecycle(p, project, pool, a, b)
        build_id = resolve.GetVersionString()
        if not args.keep:
            delete_timelines_named(project, pool, PREFIX)
            # CreateCompoundClip leaves a media pool item per run
            for _, folder in [("", pool.GetRootFolder())] + [
                (f.GetName(), f) for f in pool.GetRootFolder().GetSubFolderList() or []
            ]:
                stale = [c for c in folder.GetClipList() or [] if c.GetName() == f"{PREFIX}-cc"]
                if stale:
                    pool.DeleteClips(stale)

    out = {
        "build": build_id,
        "initial_state": first_state,
        "rows": p.rows,
        "export_fcpxml": export_note,
        "name_conflicts": conflict,
        "delete_and_lookup": dele,
        **summarise(p.rows),
    }
    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"current_timeline-{build_id}.json").write_text(text)
    if args.commit:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "current_timeline.json").write_text(text)
    shown = {k: v for k, v in out.items() if k not in ("rows", "initial_state")}
    print(json.dumps(shown, indent=1, default=repr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
