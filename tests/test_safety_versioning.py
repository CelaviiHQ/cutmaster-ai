"""L0-F-046: archive_timeline, snapshots and diffs against fake Resolve objects."""

from cutmaster_ai.safety import versioning as v


class Item:
    def __init__(self, uid, start, end, left=0, fail_left=False):
        self.uid, self.start, self.end, self.left, self.fail_left = uid, start, end, left, fail_left

    def GetUniqueId(self):
        return self.uid

    def GetStart(self):
        return self.start

    def GetEnd(self):
        return self.end

    def GetLeftOffset(self):
        if self.fail_left:
            raise RuntimeError("no left offset")
        return self.left


class Timeline:
    def __init__(self, project, name, uid, tracks=None):
        self.project, self.name, self.uid, self.tracks = project, name, uid, tracks or {}
        self.item = None

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return self.uid

    def GetMediaPoolItem(self):
        return self

    def GetTrackCount(self, t):
        return len(self.tracks.get(t, []))

    def GetItemListInTrack(self, t, i):
        return self.tracks[t][i - 1]

    def DuplicateTimeline(self, name):
        if self.project.fail_dup:
            return None
        dup = Timeline(self.project, name, f"id-{name}")
        self.project.timelines.append(dup)
        self.project.current = dup  # duplication makes the copy current
        self.project.pool.current = self.project.pool.archive or self.project.pool.current
        return dup


class Folder:
    def __init__(self, name):
        self.name, self.subs = name, []

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return f"folder-{self.name}"

    def GetSubFolderList(self):
        return self.subs


class Pool:
    def __init__(self):
        self.root = Folder("Master")
        self.current = self.root
        self.archive = None
        self.moved = []

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.current

    def SetCurrentFolder(self, f):
        self.current = f
        return True

    def AddSubFolder(self, parent, name):
        f = Folder(name)
        parent.subs.append(f)
        self.archive = f
        return f

    def MoveClips(self, items, folder):
        self.moved.append((items, folder))
        return True


class Project:
    def __init__(self, names=("Cut",)):
        self.pool = Pool()
        self.fail_dup = False
        self.timelines = [Timeline(self, n, f"id-{n}") for n in names]
        self.current = self.timelines[0]

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1]

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, t):
        self.current = t
        return True


def test_archive_creates_bin_names_and_restores_state():
    p = Project()
    tl = p.timelines[0]
    r = v.archive_timeline(p, p.pool, tl, note="before delete")
    assert r["archived"] and r["name"] == "Cut_archived_v01" and r["note"] == "before delete"
    assert [f.name for f in p.pool.root.subs] == ["Archive"]
    assert p.current is tl, "current timeline restored"
    assert p.pool.current is p.pool.root, "current folder restored"
    assert p.pool.moved and p.pool.moved[0][1] is p.pool.archive


def test_archive_suffix_scan_goes_past_existing():
    p = Project(("Cut", "Cut_archived_v01", "Cut_archived_v07", "Other_archived_v99"))
    r = v.archive_timeline(p, p.pool, p.timelines[0])
    assert r["name"] == "Cut_archived_v08"
    assert [a["version"] for a in v.list_archives(p, "Cut")] == [1, 7, 8]


def test_archive_reuses_existing_bin():
    p = Project()
    p.pool.root.subs.append(Folder("Archive"))
    v.archive_timeline(p, p.pool, p.timelines[0])
    assert len(p.pool.root.subs) == 1


def test_archive_failure_returns_reason_and_restores():
    p = Project()
    p.fail_dup = True
    r = v.archive_timeline(p, p.pool, p.timelines[0])
    assert not r["archived"] and "DuplicateTimeline" in r["reason"]
    assert p.current is p.timelines[0]


def test_archive_exception_is_returned_not_raised():
    p = Project()
    p.pool.GetRootFolder = lambda: (_ for _ in ()).throw(RuntimeError("gone"))
    r = v.archive_timeline(p, p.pool, p.timelines[0])
    assert not r["archived"] and "gone" in r["reason"]


def test_rollback_makes_archive_current_without_deleting():
    p = Project()
    r = v.archive_timeline(p, p.pool, p.timelines[0])
    out = v.rollback(p, r["id"])
    assert out["rolled_back"] and p.current.GetUniqueId() == r["id"] and len(p.timelines) == 2
    assert not v.rollback(p, "nope")["rolled_back"]


def _tl(items_by_track):
    p = Project()
    return Timeline(p, "T", "t", {"video": items_by_track})


def test_snapshot_handles_failed_left_offset():
    snap = v.snapshot_items(_tl([[Item("a", 0, 10, 5), Item("fx", 10, 20, fail_left=True)]]))
    assert snap["a"] == {"track": "video:1", "start": 0, "end": 10, "left": 5}
    assert snap["fx"]["left"] is None


def test_diff_added_removed_moved_trimmed():
    a = v.snapshot_items(
        _tl(
            [
                [
                    Item("keep", 0, 10, 0),
                    Item("gone", 10, 20, 0),
                    Item("mv", 20, 30, 0),
                    Item("tr", 30, 40, 0),
                ]
            ]
        )
    )
    b = v.snapshot_items(
        _tl(
            [
                [
                    Item("keep", 0, 10, 0),
                    Item("mv", 25, 35, 0),
                    Item("tr", 30, 38, 0),
                    Item("new", 40, 50, 0),
                ]
            ]
        )
    )
    assert v.diff_snapshots(a, b) == {
        "added": ["new"],
        "removed": ["gone"],
        "moved": ["mv"],
        "trimmed": ["tr"],
    }


def test_diff_left_offset_change_is_a_trim_and_none_is_ignored():
    a = {
        "x": {"track": "video:1", "start": 0, "end": 10, "left": 0},
        "y": {"track": "video:1", "start": 10, "end": 20, "left": None},
    }
    b = {
        "x": {"track": "video:1", "start": 0, "end": 10, "left": 4},
        "y": {"track": "video:1", "start": 10, "end": 20, "left": 3},
    }
    assert v.diff_snapshots(a, b)["trimmed"] == ["x"]
