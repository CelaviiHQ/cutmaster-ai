"""A fake Resolve that models what 21.2.1.7 measured about titles (L5-W-001, W-002).

* Every ``Insert*IntoTimeline`` lands on the project's *current* timeline whatever handle it is
  called on, at that timeline's playhead, on V1; it splits the V1 item under the playhead and
  ripples everything after it; a locked V1 makes it return None.
* A built-in generator has no Fusion comp; a Fusion title has one (``Template``, a Text+ tool).
* ``MediaPool.AppendToTimeline`` also lands on the current timeline; ``trackIndex`` out of
  range lands on track 1; overlapping placements of one pool item are silently rejected.
* ``CreateEmptyTimeline`` returns None for an empty or repeated name, and makes the new
  timeline current.
* ``SetEnd`` extends a generator or title freely and overwrites a neighbour silently.
* An item placed from a timeline's pool item has no Fusion comp of its own.

Switches that make it lie: ``Project.switch_refused`` (``SetCurrentTimeline`` returns True and
does nothing), ``Tl.playhead_lies`` (``SetCurrentTimecode`` returns True and does not move),
``Pool.append_ripples`` (an append ripples what follows it on its track), ``Pool.append_returns``
(the value returned without placing), ``Pool.create_returns_none``.
"""

from __future__ import annotations

from l5_anim_fakes import text_comp

from cutmaster_ai.addressing import frames_to_timecode, timecode_to_frames

FPS = 24
START = 86400
TEMPLATE_FRAMES = 120  # 5 s at 24 fps: what an inserted title or generator runs


class Pm:
    def __init__(self):
        self.saves = 0

    def SaveProject(self):
        self.saves += 1
        return True


class Res:
    def __init__(self, version="21.2.1.7"):
        self.version, self.pm, self.page = version, Pm(), "edit"

    def GetVersionString(self):
        return self.version

    def GetProjectManager(self):
        return self.pm

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.page = page
        return True


class PoolItem:
    """The media pool item of a timeline."""

    def __init__(self, tl):
        self.tl = tl

    def GetUniqueId(self):
        return f"pool-{self.tl.GetUniqueId()}"

    def GetName(self):
        return self.tl.GetName()

    def GetTimeline(self):
        return self.tl

    def GetClipProperty(self, name=None):
        props = {"Type": "Timeline", "File Path": ""}
        return dict(props) if name is None else props.get(name)


class Media:
    """The pool item of an ordinary clip."""

    def __init__(self, uid):
        self.uid = uid

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.uid

    def GetClipProperty(self, name=None):
        return {"Type": "Video"}.get(name) if name else {"Type": "Video"}


class CompoundPoolItem:
    """A compound clip's pool item: ``GetTimeline()`` is None."""

    def GetUniqueId(self):
        return "pool-compound"

    def GetName(self):
        return "Compound Clip 1"

    def GetTimeline(self):
        return None

    def GetClipProperty(self, name=None):
        return {"Type": "Compound Clip"}.get(name) if name else {"Type": "Compound Clip"}


class Item:
    def __init__(self, tl, uid, name, start, end, track, *, comps=None, pool=None, typ="video"):
        self.tl, self._uid, self._name = tl, uid, name
        self._start, self._end, self.track = start, end, track
        self.comps = dict(comps or {})
        self.pool, self.typ = pool, typ

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetStart(self):
        return self._start

    def GetEnd(self):
        return self._end

    def GetDuration(self):
        return self._end - self._start

    def GetType(self):
        return self.typ

    def GetTrackTypeAndIndex(self):
        return ["video", self.track]

    def GetMediaPoolItem(self):
        return self.pool

    def GetFusionCompCount(self):
        return len(self.comps)

    def GetFusionCompNameList(self):
        return list(self.comps)

    def GetFusionCompByIndex(self, i):
        names = list(self.comps)
        return self.comps[names[i - 1]] if 1 <= i <= len(names) else None

    def GetLinkedItems(self):
        return []

    def SetEnd(self, frame, *flags):
        """Extends or trims freely; whatever it lands on is overwritten, silently."""
        if self.pool is not None and self.typ == "video":
            return False  # a media-backed item cannot pass its source
        for other in self.tl.items_on(self.track):
            if other is not self and other._start >= self._end and other._start < frame:
                other._start = frame  # the neighbour's head is overwritten
        self._end = int(frame)
        return True


class Track:
    def __init__(self, locked=False):
        self.locked = locked


class Tl:
    def __init__(self, project, uid, name, *, start=START, video=1, audio=1, fps=FPS):
        self.project, self._uid, self._name, self._start = project, uid, name, start
        self.fps = fps
        self.video = [Track() for _ in range(video)]
        self.audio = [Track() for _ in range(audio)]
        self.items: list[Item] = []
        self.playhead = start
        self.playhead_lies = False
        self._ids = 0
        self.inserted: list[tuple] = []

    # identity and geometry ------------------------------------------------------
    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetStartFrame(self):
        return self._start

    def GetEndFrame(self):
        ends = [i._end for i in self.items]
        return max(ends) if ends else self._start

    def GetSettings(self, key=None):
        settings = {
            "timelineFrameRate": str(self.fps),
            "timelineDropFrameTimecode": "0",
            "timelineResolutionWidth": "1920",
            "timelineResolutionHeight": "1080",
        }
        return settings if key is None else settings.get(key)

    def GetMediaPoolItem(self):
        return PoolItem(self)

    # tracks and items -----------------------------------------------------------
    def GetTrackCount(self, kind):
        return len({"video": self.video, "audio": self.audio}.get(kind, []))

    def GetIsTrackLocked(self, kind, index):
        return {"video": self.video, "audio": self.audio}[kind][index - 1].locked

    def SetTrackLock(self, kind, index, value):
        {"video": self.video, "audio": self.audio}[kind][index - 1].locked = bool(value)
        return True

    def AddTrack(self, kind, *a):
        {"video": self.video, "audio": self.audio}[kind].append(Track())
        return True

    def items_on(self, track):
        return sorted((i for i in self.items if i.track == track), key=lambda i: i._start)

    def GetItemListInTrack(self, kind, index):
        return self.items_on(index) if kind == "video" else []

    def GetItemsByUniqueIds(self, ids):
        by_id = {i.GetUniqueId(): i for i in self.items}
        return [by_id.get(i) for i in ids]

    def new_item(self, name, start, end, track, **kw):
        self._ids += 1
        item = Item(self, f"{self._uid}-i{self._ids}", name, start, end, track, **kw)
        self.items.append(item)
        return item

    # playhead -------------------------------------------------------------------
    def GetCurrentTimecode(self):
        return frames_to_timecode(self.playhead, self.fps)

    def SetCurrentTimecode(self, tc):
        if not self.playhead_lies:
            self.playhead = timecode_to_frames(tc, self.fps)
        return True

    # inserts: the CURRENT timeline, at ITS playhead, on V1 -----------------------
    def _insert(self, kind, name):
        target = self.project.current
        if target is None or target.video[0].locked:
            return None
        p = target.playhead
        for item in target.items_on(1):
            if item._start < p < item._end:  # split the item under the playhead
                tail = target.new_item(
                    item._name, p, item._end, 1, comps=item.comps, pool=item.pool, typ=item.typ
                )
                item._end = p
                tail.split_from = item._uid
        length = TEMPLATE_FRAMES
        for item in target.items_on(1):
            if item._start >= p:
                item._start += length  # ripple
                item._end += length
        comps = {"Composition 1": text_comp()} if kind == "fusion title" else {}
        typ = "generator" if kind == "generator" else "video"
        target.inserted.append((kind, name))
        return target.new_item(name, p, p + length, 1, comps=comps, typ=typ)

    def InsertFusionTitleIntoTimeline(self, name):
        return self._insert("fusion title", name)

    def InsertFusionGeneratorIntoTimeline(self, name):
        return self._insert("fusion generator", name)

    def InsertTitleIntoTimeline(self, name):
        return self._insert("title", name)

    def InsertGeneratorIntoTimeline(self, name):
        return self._insert("generator", name)


class Pool:
    def __init__(self, project):
        self.project = project
        self.append_ripples = False
        self.append_returns = "real"
        self.create_returns_none = False
        self.append_calls: list = []
        self.deleted: list[str] = []
        self.delete_refused = False

    def CreateEmptyTimeline(self, name):
        names = {t.GetName() for t in self.project.timelines}
        if self.create_returns_none or not name or name in names:
            return None
        tl = Tl(self.project, f"tl-{name}", name)
        self.project.timelines.append(tl)
        if not self.project.switch_refused:
            self.project.current = tl
        return tl

    def DeleteTimelines(self, tls):
        if self.delete_refused:
            return False
        ids = {t.GetUniqueId() for t in tls}
        self.deleted += sorted(ids)
        self.project.timelines = [t for t in self.project.timelines if t.GetUniqueId() not in ids]
        if self.project.current is not None and self.project.current.GetUniqueId() in ids:
            self.project.current = self.project.timelines[0] if self.project.timelines else None
        return True

    def AppendToTimeline(self, rows):
        self.append_calls.append(rows)
        if self.append_returns != "real":
            return self.append_returns
        tl = self.project.current  # the current timeline, whatever the caller thought
        placed = []
        for row in rows:
            pool = row["mediaPoolItem"]
            count = len(tl.video)
            track = row.get("trackIndex", 1)
            track = track if 1 <= track <= count else 1  # out of range lands on track 1
            start = row.get("recordFrame", tl.GetEndFrame())
            length = row["endFrame"] - row.get("startFrame", 0)
            end = start + length
            clash = [
                i
                for i in tl.items
                if i.pool is not None
                and i.pool.GetUniqueId() == pool.GetUniqueId()
                and start < i._end
                and i._start < end
            ]
            if clash:
                continue  # silently rejected
            if self.append_ripples:
                for i in tl.items_on(track):
                    if i._start >= start:
                        i._start += length
                        i._end += length
            placed.append(tl.new_item(pool.GetName(), start, end, track, pool=pool))
        if placed:  # measured 21.2.1.7: the playhead is left at the end of what was appended
            tl.playhead = max(i._end for i in placed)
        return placed


class Project:
    def __init__(self, name="Proj"):
        self.name = name
        self.timelines: list[Tl] = []
        self.current: Tl | None = None
        self.switch_refused = False
        self.pool = Pool(self)

    def GetName(self):
        return self.name

    def GetMediaPool(self):
        return self.pool

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1] if 1 <= i <= len(self.timelines) else None

    def GetTimelineFromUniqueId(self, uid):
        return next((t for t in self.timelines if t.GetUniqueId() == uid), None)

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, tl):
        if not self.switch_refused:
            self.current = tl
        return True


def world(*, video=3, v1_clips=()):
    """``(resolve, project, pool, timeline)``: a current timeline T1 with ``video`` tracks.

    ``v1_clips`` are ``(name, start_relative, end_relative)`` triples placed on V1.
    """
    project = Project()
    tl = Tl(project, "tl-T1", "T1", video=video)
    project.timelines.append(tl)
    project.current = tl
    for name, s, e in v1_clips:
        tl.new_item(name, START + s, START + e, 1, pool=Media(f"media-{name}"), typ="video")
    return Res(), project, project.pool, tl
