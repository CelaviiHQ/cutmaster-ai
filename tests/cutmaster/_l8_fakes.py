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


class PlacedItem(FakeItem):
    """An item on a timeline track, as ``GetItemListInTrack`` returns it after an append."""

    def __init__(self, uid, clip, start, end, source_in=0, name=None, track=("video", 1)):
        super().__init__(uid, name=name or clip.GetName(), start=start, end=end)
        self._pool = clip
        self._source_in = source_in
        self._track = track

    def GetSourceStartFrame(self):
        return self._source_in

    def GetTrackTypeAndIndex(self):
        return list(self._track)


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
            # One item per row, on the row's track, so a readback of the target finds it
            # (the linked audio of a 'both' row is PlacingPool's business).
            kind = "audio" if row.get("mediaType") == 2 else "video"
            index = int(row.get("trackIndex", 1))
            tracks = target.tracks.setdefault(kind, [])
            while len(tracks) < index:
                tracks.append([])
            track = tracks[index - 1]
            rec = row.get("recordFrame")
            if rec is None:
                rec = max((i.GetEnd() for i in track), default=target.GetStartFrame())
            span = row["endFrame"] - row["startFrame"]
            item = PlacedItem(
                f"{target.GetUniqueId()}-{n}",
                row["mediaPoolItem"],
                rec,
                rec + span,
                source_in=row["startFrame"],
                track=(kind, index),
            )
            track.append(item)
            items.append(item)
        return items


class PlacingPool(Pool):
    """A pool whose appends really land on the target timeline's tracks (for readback tests)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.drop_placements: set = set()  # row indexes, or (row, kind), dropped without an error

    def AppendToTimeline(self, rows):
        """Place each row on the current timeline the way Resolve does (when not overridden).

        A row without ``recordFrame`` goes after the last item of its track; the placed
        length is ``floor(N * tl_fps / src_fps)``; a row with no ``mediaType`` also puts the
        linked audio on the same track index unless the clip reports ``Audio Ch`` 0.
        ``drop_placements`` names rows (or ``(row, 'audio')`` halves) of the first append that
        Resolve silently drops.
        """
        target = self.project.current
        self.appends.append((target.GetUniqueId(), list(rows)))
        if self.append_return is not None:
            return self.append_return
        tl_fps = float(target.GetSettings()["timelineFrameRate"])
        items = []
        drops = self.drop_placements if len(self.appends) == 1 else set()  # the main append only
        for n, row in enumerate(rows):
            if n in drops:
                continue  # the whole row (picture and linked audio)
            clip = row["mediaPoolItem"]
            src_fps = float(clip.GetClipProperty("FPS") or tl_fps)
            count = row["endFrame"] - row["startFrame"]
            span = int(count * tl_fps / src_fps + 1e-9)
            index = int(row.get("trackIndex", 1))
            kinds = {1: ["video"], 2: ["audio"]}.get(row.get("mediaType"), ["video", "audio"])
            if "audio" in kinds and str(clip.GetClipProperty("Audio Ch")) == "0":
                kinds.remove("audio")
            for kind in kinds:
                if (n, kind) in drops:
                    continue  # one half of the row
                tracks = target.tracks.setdefault(kind, [])
                while len(tracks) < index:
                    tracks.append([])
                track = tracks[index - 1]
                rec = row.get("recordFrame")
                if rec is None:
                    rec = max((i.GetEnd() for i in track), default=target.GetStartFrame())
                item = PlacedItem(
                    f"{target.GetUniqueId()}-{kind[0]}{index}-{len(track)}",
                    clip,
                    rec,
                    rec + span,
                    source_in=row["startFrame"],
                    track=(kind, index),
                )
                track.append(item)
                items.append(item)
        return items


def clip(uid, name=None, **props) -> FakeClip:
    return FakeClip(uid, name or uid, props={"FPS": "24", **props})
