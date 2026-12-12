"""L0 Phase 1 and repair checks that need the scratch project (V3), run on Resolve 21.2.1.7.

Every test holds the Resolve gate (the ``scratch`` fixture), works on timelines named
``L0-live-*`` and puts the current timeline, folder and page back.  Each records a row for
``api_verification.md`` through ``evidence``.
"""

from __future__ import annotations

import pytest

from cutmaster_ai import addressing, compat, readback
from cutmaster_ai.errors import AmbiguousAddress

pytestmark = pytest.mark.live


def _clip(pool, folder, name):
    import _resolve_conn as rc

    return rc.find_clip(pool, folder, name)


def _make(pool, name, *clips):
    tl = pool.CreateTimelineFromClips(name, [{"mediaPoolItem": c} for c in clips])
    assert tl, f"CreateTimelineFromClips({name!r}) returned {tl!r}"
    return tl


# --- L0-F-016 / L0-R-016: addressing -----------------------------------------------------------


def test_clip_name_collision_is_ambiguous_and_ids_and_paths_are_exact(scratch, evidence):
    _, project, pool = scratch
    with pytest.raises(AmbiguousAddress) as ei:
        addressing.resolve_clip(pool, "A001.mov")
    ids = {
        c.GetUniqueId()
        for _, c in addressing.walk_clips(pool.GetRootFolder())
        if c.GetName() == "A001.mov"
    }
    assert len(ids) == 2
    for uid in ids:
        assert addressing.resolve_clip(pool, uid).GetUniqueId() == uid
    paths = {
        compat.get_clip_property(c, "File Path")
        for _, c in addressing.walk_clips(pool.GetRootFolder())
        if c.GetName() == "A001.mov"
    }
    assert len(paths) == 2
    for p in paths:
        assert compat.get_clip_property(addressing.resolve_clip(pool, p), "File Path") == p
    # the wav with the same stem is not confused with the movie
    assert addressing.resolve_clip(pool, "A001.wav").GetName() == "A001.wav"
    a, b = addressing.resolve_bin(pool, "CollideA"), addressing.resolve_bin(pool, "Master/CollideA")
    assert a.GetUniqueId() == b.GetUniqueId()
    evidence(
        "L0-F-016",
        ambiguous_candidates=len(ei.value.candidates or []),
        same_name_clips=len(ids),
        bin_ref_forms_agree=True,
    )


def test_use_timeline_switches_only_for_calls_that_follow_current(scratch, evidence):
    _, project, pool = scratch
    red, blue = _clip(pool, "Footage", "red_24.mov"), _clip(pool, "Footage", "blue_24.mov")
    a, b = _make(pool, "L0-live-a", red), _make(pool, "L0-live-b", red, blue)
    project.SetCurrentTimeline(a)

    with addressing.use_timeline(project, "L0-live-b", ["GetMarkers"]) as tl:
        assert tl.GetUniqueId() == b.GetUniqueId()
        assert project.GetCurrentTimeline().GetUniqueId() == a.GetUniqueId()  # no switch

    with addressing.use_timeline(project, b.GetUniqueId(), ["DeleteClips"]) as tl:
        assert project.GetCurrentTimeline().GetUniqueId() == b.GetUniqueId()  # switched
        assert tl.DeleteClips(tl.GetItemListInTrack("video", 1)[-1:]) is True
    assert project.GetCurrentTimeline().GetUniqueId() == a.GetUniqueId()  # restored
    assert len(b.GetItemListInTrack("video", 1)) == 1

    with (
        pytest.raises(RuntimeError),
        addressing.use_timeline(project, "L0-live-b", ["SetTrackLock"]),
    ):
        assert project.GetCurrentTimeline().GetUniqueId() == b.GetUniqueId()
        raise RuntimeError("body failed")
    assert project.GetCurrentTimeline().GetUniqueId() == a.GetUniqueId()  # restored on error
    evidence(
        "L0-F-016",
        use_timeline="no switch for GetMarkers; switch+restore for DeleteClips, restored after an exception",
    )


def test_transition_items_are_listed_typed_and_resolvable(scratch, evidence):
    _, project, pool = scratch
    red, blue = _clip(pool, "Footage", "red_24.mov"), _clip(pool, "Footage", "blue_24.mov")
    # a transition needs handles: use the middle of each 6 s clip
    tl = pool.CreateTimelineFromClips(
        "L0-live-tr",
        [{"mediaPoolItem": c, "startFrame": 24, "endFrame": 71} for c in (red, blue)],
    )
    assert tl
    project.SetCurrentTimeline(tl)
    first = tl.GetItemListInTrack("video", 1)[0]
    added = first.AddTransition(
        {
            "type": "Cross Dissolve",
            "category": "simple",
            "position": "end",
            "alignment": "center",
            "duration": 12,
        }
    )
    assert added
    items = tl.GetItemListInTrack("video", 1)
    kinds = addressing.classify_items(items, "video")
    assert kinds.count("transition") == 1 and kinds.count("clip") == 2
    trans = items[kinds.index("transition")]
    assert addressing.resolve_item(tl, trans.GetUniqueId()).GetUniqueId() == trans.GetUniqueId()
    evidence("L0-F-016", item_kinds=kinds, transition_type=trans.GetType())


# --- L0-F-041: playhead --------------------------------------------------------------------------


def test_seek_verified_and_restoring_playhead(scratch, evidence):
    from cutmaster_ai import context

    _, project, pool = scratch
    tl = _make(pool, "L0-live-seek", _clip(pool, "Footage", "red_24.mov"))
    project.SetCurrentTimeline(tl)
    start = tl.GetStartFrame()
    landed = readback.seek_verified(tl, "01:00:03:00")
    assert landed == "01:00:03:00"
    assert readback.seek_verified(tl, start + 30) == "01:00:01:06"  # 30 frames = 1 s 6 f
    with context.restoring_playhead(tl):
        readback.seek_verified(tl, "01:00:05:00")
    assert tl.GetCurrentTimecode() == "01:00:01:06"
    evidence("L0-F-041", seek="timecode and absolute frame verified by readback; playhead restored")


def test_drop_frame_helpers_match_resolve_on_a_29_97_timeline(scratch, evidence):
    _, project, _ = scratch
    tl = next(
        (
            t
            for n, t in __import__("_resolve_conn").timelines_by_name(project).items()
            if "2997" in n
        ),
        None,
    )
    if tl is None:
        pytest.skip("no 29.97 timeline in the scratch project")
    fps, drop = addressing.timeline_frame_rate(tl), addressing.timeline_drop_frame(tl)
    start = tl.GetStartFrame()
    assert drop is True
    assert addressing.frames_to_timecode(start, fps, drop) == tl.GetStartTimecode()
    assert addressing.timecode_to_frames(tl.GetStartTimecode(), fps, drop=drop) == start
    evidence(
        "L0-F-041", drop_frame=f"{tl.GetName()}: start {tl.GetStartTimecode()} = frame {start}"
    )


# --- L0-F-049: clip-info rules against what Resolve does -----------------------------------------


def test_clipinfo_rules_agree_with_resolve(scratch, evidence):
    import _resolve_conn as rc

    from cutmaster_ai import clipinfo
    from cutmaster_ai.errors import InvalidClipInfo

    resolve, project, pool = scratch
    red = _clip(pool, "Footage", "red_24.mov")
    tl = _make(pool, "L0-live-ci", red)
    project.SetCurrentTimeline(tl)
    assert tl.GetTrackCount("video") == 1

    with pytest.raises(InvalidClipInfo) as ei:
        clipinfo.validate_clip_infos(tl, [{"mediaPoolItem": red, "trackIndex": 5}])
    assert ei.value.code == "TRACK_INDEX_OUT_OF_RANGE"
    # what Resolve really does with the row the validator refuses
    placed = pool.AppendToTimeline([{"mediaPoolItem": red, "trackIndex": 5}])
    where = [(i.GetTrackTypeAndIndex(), tl.GetTrackCount("video")) for i in (placed or []) if i]

    # two rows on one span: the validator refuses; Resolve's behaviour is recorded
    rows = [
        {
            "mediaPoolItem": red,
            "recordFrame": tl.GetEndFrame() + 100,
            "startFrame": 0,
            "endFrame": 24,
        },
        {
            "mediaPoolItem": red,
            "recordFrame": tl.GetEndFrame() + 110,
            "startFrame": 0,
            "endFrame": 24,
        },
    ]
    with pytest.raises(InvalidClipInfo) as ei2:
        clipinfo.validate_clip_infos(tl, rows)
    assert ei2.value.code == "OVERLAP"
    n_before = len(tl.GetItemListInTrack("video", 1))
    got = pool.AppendToTimeline(rows)
    overlap = {
        "returned": len(got or []),
        "items_added": len(tl.GetItemListInTrack("video", 1)) - n_before,
    }

    # CreateTimelineFromClips does NOT need the clips in the current bin (research said it did;
    # the first failures seen were Resolve's state right after a relaunch, not the bin)
    pool.SetCurrentFolder(pool.GetRootFolder())
    warns = []
    clipinfo.validate_clip_infos(
        None, [{"mediaPoolItem": red}], kind="create", media_pool=pool, warnings=warns
    )
    assert warns and "not in the current media-pool folder" in warns[0]
    created = pool.CreateTimelineFromClips("L0-live-ci2", [{"mediaPoolItem": red}])
    assert created and len(created.GetItemListInTrack("video", 1)) == 1
    evidence(
        "L0-F-049",
        raw_trackIndex_5_on_one_track_timeline={
            "returned": len(placed or []),
            "landed_on(track type/index, video tracks after)": where,
        },
        overlapping_rows=overlap,
        create_from_a_clip_outside_the_current_bin="built a one-item timeline",
    )
    assert rc  # keep the helper import used


def test_append_forms_through_compat_place_what_was_asked(scratch, evidence):
    _, project, pool = scratch
    red, blue = _clip(pool, "Footage", "red_24.mov"), _clip(pool, "Footage", "blue_24.mov")
    tl = _make(pool, "L0-live-ap", red)
    project.SetCurrentTimeline(tl)
    n0 = len(tl.GetItemListInTrack("video", 1))
    placed = compat.append_to_timeline(pool, [red, blue])
    assert len(placed) == 2 and len(tl.GetItemListInTrack("video", 1)) == n0 + 2
    one = compat.append_to_timeline(pool, blue)
    assert len(one) == 1
    made = compat.create_timeline_from_clips(pool, "L0-live-ap2", [red, blue])
    assert made and len(made.GetItemListInTrack("video", 1)) == 2
    evidence(
        "L0-F-048", append_and_create_forms="list, single and bare forms placed 2, 1 and 2 items"
    )


# --- L0-F-015: pre-operation archive -------------------------------------------------------------


def test_archive_timeline_leaves_original_current_and_bin_unchanged(scratch, evidence):
    from cutmaster_ai.safety import versioning

    _, project, pool = scratch
    red, blue = _clip(pool, "Footage", "red_24.mov"), _clip(pool, "Footage", "blue_24.mov")
    tl = _make(pool, "L0-live-arch", red, blue)
    project.SetCurrentTimeline(tl)
    folder_before = pool.GetCurrentFolder().GetUniqueId()
    root = pool.GetRootFolder()
    had_archive = any(f.GetName() == versioning.ARCHIVE_BIN for f in root.GetSubFolderList() or [])
    res = versioning.archive_timeline(project, pool, tl, note="live test")
    assert res["archived"], res
    assert project.GetCurrentTimeline().GetUniqueId() == tl.GetUniqueId()
    assert pool.GetCurrentFolder().GetUniqueId() == folder_before
    assert res["name"] == "L0-live-arch_archived_v01"
    archive_bin = next(f for f in root.GetSubFolderList() if f.GetName() == versioning.ARCHIVE_BIN)
    assert any(c.GetName() == res["name"] for c in archive_bin.GetClipList() or [])
    assert len(tl.GetItemListInTrack("video", 1)) == 2  # original untouched
    again = versioning.archive_timeline(project, pool, tl)
    assert again["name"].endswith("_archived_v02")
    # clean up what the test made (the bin only when it did not exist before)
    import _resolve_conn as rc

    rc.delete_timelines_named(project, pool, "L0-live-arch")
    clips = [c for c in archive_bin.GetClipList() or [] if c.GetName().startswith("L0-live-arch")]
    if clips:
        pool.DeleteClips(clips)
    if not had_archive and not (archive_bin.GetClipList() or []):
        pool.DeleteFolders([archive_bin])
    evidence(
        "L0-F-015",
        archive=res["name"],
        second=again["name"],
        original_still_current=True,
        folder_unchanged=True,
        bin_created_by_test=not had_archive,
    )


# --- L0-F-025: Resolve's exporters and temp folders ----------------------------------------------


def test_export_to_tmp_versus_the_redirected_directory(scratch, evidence):
    import os

    from cutmaster_ai.resolve import resolve_safe_dir_ex

    resolve, project, pool = scratch
    tl = _make(pool, "L0-live-exp", _clip(pool, "Footage", "red_24.mov"))
    project.SetCurrentTimeline(tl)
    direct = "/tmp/l0-live-f025.edl"
    for p in (direct, "/private/tmp/l0-live-f025.edl"):
        if os.path.exists(p):
            os.remove(p)
    ret_direct = tl.Export(direct, resolve.EXPORT_EDL, resolve.EXPORT_NONE)
    direct_exists = os.path.exists(direct)
    safe_dir, note = resolve_safe_dir_ex("/tmp")
    assert note and "redirected" in note and "/tmp" not in safe_dir
    target = os.path.join(safe_dir, "l0-live-f025.edl")
    ret_safe = tl.Export(target, resolve.EXPORT_EDL, resolve.EXPORT_NONE)
    assert ret_safe is True and os.path.getsize(target) > 0
    os.remove(target)
    if direct_exists:
        os.remove(direct)
    evidence(
        "L0-F-025",
        export_to_tmp={"returned": ret_direct, "file_exists": direct_exists},
        export_to_redirected_dir={"returned": ret_safe, "dir": safe_dir},
    )


# --- safety: the pre-delete snapshot covers the project named in the call ----------------------


def test_named_project_snapshot_exports_that_project_not_the_open_one(scratch, evidence):
    import os
    import zipfile

    from cutmaster_ai.safety import versioning

    resolve, project, _ = scratch
    pm = resolve.GetProjectManager()
    others = [n for n in pm.GetProjectListInCurrentFolder() or [] if n != project.GetName()]
    target = next((n for n in others if n.startswith("New Project")), None) or others[0]
    res = versioning.snapshot_named_project(resolve, target, "pre_l0_live_test")
    assert res["archived"] and res["project"] == target, res
    assert target in os.path.basename(res["path"]) and os.path.getsize(res["path"]) > 0
    names = []
    if zipfile.is_zipfile(res["path"]):
        with zipfile.ZipFile(res["path"]) as z:
            names = z.namelist()[:5]
    assert pm.GetCurrentProject().GetName() == project.GetName()  # nothing was opened or switched
    missing = versioning.snapshot_named_project(resolve, "no-such-project-l0", "x")
    assert not missing["archived"] and "not in the current project folder" in missing["reason"]
    size = os.path.getsize(res["path"])
    os.remove(res["path"])
    evidence(
        "L0-safety",
        exported=target,
        open_project_untouched=project.GetName(),
        bytes=size,
        archive_entries=names,
    )


# --- L0-R-016: the old media-pool lookups on the name-collision set -----------------------------


def test_old_lookup_helpers_on_the_collision_set(scratch, evidence, caplog):
    import logging

    from cutmaster_ai import resolve as r

    _, _, pool = scratch
    root = pool.GetRootFolder()
    with caplog.at_level(logging.WARNING, logger="cutmaster-ai"):
        first = r._find_clip_by_name(pool, "A001.mov")
    assert first is not None and first.GetName() == "A001.mov"
    assert "matches 2 clips" in caplog.text  # the other match is named, not silently dropped
    uid = first.GetUniqueId()
    assert r._find_clip(root, uid).GetUniqueId() == uid
    assert r._find_bin(root, "Master/CollideA").GetName() == "CollideA"
    assert (
        r._find_bin(root, "CollideA").GetUniqueId()
        == r._find_bin(root, "Master/CollideA").GetUniqueId()
    )
    assert r._find_bin(root, "Master") is None  # the bare root is refused
    bins = {e["path"]: e["clip_count"] for e in r._enumerate_bins(root)}
    assert bins.get("Master/CollideA") == 2 and bins.get("Master/CollideB") == 1
    evidence(
        "L0-R-016", name_collision="first match wins with a warning naming the other", bins=bins
    )
