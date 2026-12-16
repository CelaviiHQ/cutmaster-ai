"""Small fake Resolve objects for the v7 foundation tests (no Resolve needed).

Fakes expose only the methods they define, so ``api_has`` and the deprecated /
canonical fallbacks behave as on a real build.
"""

from __future__ import annotations


class FakeItem:
    def __init__(self, uid, name="clip", start=0, end=10, pool=True, typ=None):
        self._uid, self._name, self._start, self._end = uid, name, start, end
        self._pool = object() if pool else None
        if typ is not None:
            self.GetType = lambda: typ
        self.color = ""

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetStart(self):
        return self._start

    def GetEnd(self):
        return self._end

    def GetMediaPoolItem(self):
        return self._pool

    def SetClipColor(self, c):
        self.color = c
        return True

    def GetClipColor(self):
        return self.color


class FakeTimeline:
    def __init__(self, uid="tl1", name="T1", start=0, end=1000, fps="24", tracks=None, locked=()):
        self._uid, self._name, self._start, self._end = uid, name, start, end
        self.settings = {"timelineFrameRate": fps}
        self.tracks = tracks or {"video": [[]], "audio": [[]], "subtitle": []}
        self.locked = set(locked)
        self.tc = "00:00:00:00"

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetStartFrame(self):
        return self._start

    def GetEndFrame(self):
        return self._end

    def GetSettings(self):
        return dict(self.settings)

    def GetTrackCount(self, t):
        return len(self.tracks.get(t, []))

    def GetItemListInTrack(self, t, i):
        try:
            return list(self.tracks[t][i - 1])
        except (KeyError, IndexError):
            return []

    def GetIsTrackLocked(self, t, i):
        return (t, i) in self.locked

    def GetCurrentTimecode(self):
        return self.tc

    def SetCurrentTimecode(self, tc):
        self.tc = tc
        return True


class FakeProject:
    def __init__(self, timelines=(), current=0, name="Proj"):
        self.timelines = list(timelines)
        self.current = self.timelines[current] if self.timelines else None
        self.name = name
        self.switch_refused = False

    def GetName(self):
        return self.name

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1] if 1 <= i <= len(self.timelines) else None

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, tl):
        if self.switch_refused:
            return True  # lies: says True, does nothing
        self.current = tl
        return True


class FakeFolder:
    def __init__(self, name, clips=(), subs=(), uid=None):
        self._name, self._clips, self._subs = name, list(clips), list(subs)
        self._uid = uid or f"folder-{name}"

    def GetName(self):
        return self._name

    def GetUniqueId(self):
        return self._uid

    def GetClipList(self):
        return list(self._clips)

    def GetSubFolderList(self):
        return list(self._subs)


class FakeClip:
    def __init__(self, uid, name, path=None, props=None):
        self._uid, self._name = uid, name
        self.props = {"File Path": path or "", **(props or {})}

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetClipProperty(self, name=None):
        return dict(self.props) if name is None else self.props.get(name)


class FakeMediaPool:
    def __init__(self, root):
        self.root = root
        self.current = root

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.current

    def SetCurrentFolder(self, f):
        self.current = f
        return True
