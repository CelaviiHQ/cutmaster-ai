"""L3 Phase 4: archive-before-mutate on the destructive edit tools (L3-W-007).

``archive=True`` duplicates the timeline into the ``Archive`` bin as ``<name>_archived_vNN``
(L0's ``safety.versioning.archive_timeline``), puts the caller's timeline and bin back, and
stops the call before anything is written when the copy fails.  The live check (V3: delete a
clip, confirm the archive exists and the working timeline is current) is pending.
"""

import json

import pytest
from l3w_fakes import PItem, WTl, build_world, patch_boilerplate, raw

from cutmaster_ai.cutmaster.core import snapshot as snap_mod
from cutmaster_ai.errors import WriteNotApplied
from cutmaster_ai.tools import timeline_edit as te
from cutmaster_ai.tools import timeline_native_ai as na


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


def clip(uid, start, end, idx=1):
    return PItem(uid, uid, start, end, track=("video", idx), src_start=10, media_len=400)


@pytest.fixture
def env(monkeypatch):
    tl = WTl("work", "Work", start=0, end=300, video=2, audio=1)
    w = build_world(timelines=[tl])
    for it in (clip("a", 0, 100), clip("b", 100, 200), clip("c", 250, 300)):
        tl.put(it)
    for mod in (te, na):
        patch_boilerplate(monkeypatch, mod, w)
    monkeypatch.setattr(na, "_require_studio", lambda *_a, **_k: None)
    monkeypatch.setattr(snap_mod, "snapshot_project", lambda *a, **k: {"path": "/snap"})
    return w, tl


def archive_names(project):
    return sorted(t.GetName() for t in project.timelines if "_archived_v" in t.GetName())


class TestDeleteClips:
    def test_the_archive_is_taken_before_the_delete(self, env):
        (_, project, pool), tl = env
        r = call(te.cutmaster_delete_timeline_clips, ["a"], archive=True)
        assert r["archive"]["archived"] is True and r["archive"]["name"] == "Work_archived_v01"
        copy = next(t for t in project.timelines if t.GetName() == "Work_archived_v01")
        assert [i.GetUniqueId() for i in copy.GetItemListInTrack("video", 1)] == ["a", "b", "c"]
        assert [i.GetUniqueId() for i in tl.GetItemListInTrack("video", 1)] == ["b", "c"]

    def test_the_copy_is_filed_in_the_archive_bin_and_the_caller_is_put_back(self, env):
        (_, project, pool), _ = env
        before_folder = pool.GetCurrentFolder().GetUniqueId()
        call(te.cutmaster_delete_timeline_clips, ["a"], archive=True)
        archive_bin = next(f for f in pool.root.subs if f.GetName() == "Archive")
        assert [c.GetName() for c in archive_bin.clips] == ["Work_archived_v01"]
        assert project.GetCurrentTimeline().GetUniqueId() == "work"
        assert pool.GetCurrentFolder().GetUniqueId() == before_folder

    def test_the_next_archive_gets_the_next_number(self, env):
        (_, project, _), _ = env
        call(te.cutmaster_delete_timeline_clips, ["a"], archive=True)
        r = call(te.cutmaster_delete_timeline_clips, ["b"], archive=True)
        assert r["archive"]["name"] == "Work_archived_v02"
        assert archive_names(project) == ["Work_archived_v01", "Work_archived_v02"]

    def test_no_archive_unless_asked(self, env):
        (_, project, _), _ = env
        r = call(te.cutmaster_delete_timeline_clips, ["a"])
        assert "archive" not in r and archive_names(project) == []

    def test_a_failed_archive_stops_before_anything_is_deleted(self, env):
        (_, project, pool), tl = env
        tl.DuplicateTimeline = lambda name: None
        with pytest.raises(WriteNotApplied, match="nothing was changed") as e:
            raw(te.cutmaster_delete_timeline_clips)(["a"], archive=True)
        assert e.value.code == "ARCHIVE_FAILED"
        assert [i.GetUniqueId() for i in tl.GetItemListInTrack("video", 1)] == ["a", "b", "c"]

    def test_a_refusal_comes_before_the_archive(self, env):
        (_, project, _), tl = env
        tl.tracks["video"][0].locked = True
        with pytest.raises(Exception, match="locked"):
            raw(te.cutmaster_delete_timeline_clips)(["a"], archive=True)
        assert archive_names(project) == []

    def test_a_named_timeline_is_the_one_archived(self, env):
        (_, project, _), _ = env
        other = WTl("other", "Other", start=0, end=100)
        other.project = project
        project.timelines.append(other)
        other.put(clip("z", 0, 50))
        call(te.cutmaster_delete_timeline_clips, ["z"], archive=True, timeline="Other")
        assert archive_names(project) == ["Other_archived_v01"]
        assert project.GetCurrentTimeline().GetUniqueId() == "work"


class TestDeleteGaps:
    def test_archives_only_when_there_is_a_gap_to_close(self, env):
        (_, project, _), tl = env
        r = call(te.cutmaster_delete_gaps, archive=True)  # 200-250 is open
        assert r["archive"]["name"] == "Work_archived_v01" and r["verified"]
        r = call(te.cutmaster_delete_gaps, archive=True)  # nothing left to close
        assert "archive" not in r and archive_names(project) == ["Work_archived_v01"]

    def test_failed_archive_leaves_the_gap_open(self, env):
        (_, _, _), tl = env
        tl.DuplicateTimeline = lambda name: None
        with pytest.raises(WriteNotApplied):
            raw(te.cutmaster_delete_gaps)(archive=True)
        assert tl.GetItemListInTrack("video", 1)[-1]._start == 250


class TestCompoundClip:
    def test_archive_then_compound(self, env):
        (_, project, _), tl = env
        r = call(te.cutmaster_create_compound_clip, item_ids=["a", "b"], archive=True)
        assert r["archive"]["name"] == "Work_archived_v01" and r["source_items"] == 2
        assert archive_names(project) == ["Work_archived_v01"]

    def test_default_changes_no_archive(self, env):
        (_, project, _), _ = env
        call(te.cutmaster_create_compound_clip, item_ids=["a", "b"])
        assert archive_names(project) == []


class TestSceneCuts:
    def test_archive_runs_before_the_detector(self, env):
        (_, project, _), tl = env
        order = []
        orig = tl.DuplicateTimeline

        def dup(name):
            order.append("archive")
            return orig(name)

        tl.DuplicateTimeline = dup
        tl.DetectSceneCuts = lambda: order.append("detect") or True
        project.status_script["scene_cuts"] = [{"JobStatus": "Inactive"}, {"JobStatus": "Complete"}]
        r = call(na.cutmaster_detect_scene_cuts, wait_seconds=10, archive=True)
        assert order == ["archive", "detect"] and r["archive"]["name"] == "Work_archived_v01"
        assert project.GetCurrentTimeline().GetUniqueId() == "work"

    def test_a_failed_archive_means_no_detection(self, env):
        (_, project, _), tl = env
        tl.DuplicateTimeline = lambda name: None
        ran = []
        tl.DetectSceneCuts = lambda: ran.append(1) or True
        with pytest.raises(WriteNotApplied):
            raw(na.cutmaster_detect_scene_cuts)(wait_seconds=0, archive=True)
        assert ran == []
