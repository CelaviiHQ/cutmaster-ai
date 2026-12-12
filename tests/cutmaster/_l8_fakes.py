"""Fakes for the L8 pipeline repair tests: a project, timelines and a media pool that behave
like Resolve where the repair steps depend on it (the current-timeline pointer, AddTrack
refusing, settings writes that are ignored, DeleteTimelines moving the pointer)."""

from __future__ import annotations

from tests.resolve_fakes import (
    FakeClip,
    FakeFolder,
    FakeItem,
    FakeMediaPool,
    FakeProject,
    FakeTimeline,
)


class Tl(FakeTimeline):
    """A timeline with ``AddTrack``, settings writes and markers."""

    def __init__(self, uid="tl1", name="T1", start=86400, fps="24", **kw):
        super().__init__(uid=uid, name=name, start=start, fps=fps, **kw)
        self.add_track_ok = True
        self.ignore_settings_writes = False
        self.settings_writes: list[dict] = []
        self.markers: list[tuple] = []

    def AddTrack(self, kind, *sub):
        if not self.add_track_ok:
            return False
        self.tracks.setdefault(kind, []).append([])
        return True

    def SetSettings(self, mapping):
        self.settings_writes.append(dict(mapping))
        if not self.ignore_settings_writes:
            self.settings.update(mapping)
        return True

    def AddMarker(self, frame, color, name, note, duration):
        self.markers.append((frame, color, name, note, duration))
        return True

    def GetSetting(self, name):  # deprecated form: used by code that has not moved yet
        return self.settings.get(name)


class Project(FakeProject):
    def __init__(self, timelines=(), current=0, name="Proj"):
        super().__init__(timelines, current, name)
        self.set_current_calls = 0

    def SetCurrentTimeline(self, tl):
        self.set_current_calls += 1
        return super().SetCurrentTimeline(tl)

    def GetSetting(self, name):
        return None


class Pool(FakeMediaPool):
    """Media pool bound to a project: creates and deletes timelines, records appends."""

    def __init__(self, project: Project, clips=(), *, new_fps="24"):
        super().__init__(FakeFolder("Master", clips))
        self.project = project
        self.new_fps = new_fps
        self.created: list[Tl] = []
        self.deleted: list[str] = []
        self.appends: list[tuple[str, list[dict]]] = []
        self.append_return = None  # None = one item per row; a list overrides
        self.delete_moves_to_last = True
        self.create_makes_current = True

    def CreateEmptyTimeline(self, name):
        tl = Tl(uid=f"new{len(self.created) + 1}", name=name, fps=self.new_fps)
        self.created.append(tl)
        self.project.timelines.append(tl)
        if self.create_makes_current:
            self.project.current = tl  # creating a timeline makes it current, like Resolve
        return tl

    def DeleteTimelines(self, tls):
        for tl in tls:
            self.deleted.append(tl.GetUniqueId())
            self.project.timelines.remove(tl)
        if self.delete_moves_to_last and self.project.timelines:
            self.project.current = self.project.timelines[-1]
        return True

    def AppendToTimeline(self, rows):
        target = self.project.current
        self.appends.append((target.GetUniqueId(), list(rows)))
        if self.append_return is not None:
            return self.append_return
        items = []
        for n, row in enumerate(rows):
            rec = row.get("recordFrame", target.GetStartFrame())
            span = row["endFrame"] - row["startFrame"]
            items.append(FakeItem(f"{target.GetUniqueId()}-{n}", start=rec, end=rec + span))
        return items


def clip(uid, name=None, **props) -> FakeClip:
    return FakeClip(uid, name or uid, props={"FPS": "24", **props})
