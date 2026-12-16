"""Behavioural fakes for the L3 Phase 4 tests (plan build, snapshot, lint, checked import).

Extends ``l3p_fakes`` with what a build-from-a-plan touches, modelled on what Resolve 21.2.1.7
was measured to do (``api_verification.md``; the Phase 3 and Phase 4 briefs):

* ``MediaPool.ImportMedia([path, ...])`` returns the items (the existing item for a path already
  in the pool); ``ImportMedia([{"FilePath": p}])`` returns ``None`` for an ordinary file.
* ``CreateEmptyTimeline(name, tc)`` returns ``None`` for a used name, makes the new timeline
  current and files its pool item (``Type`` ``Timeline``) in the media pool's current bin.
* ``AppendToTimeline`` writes to the *current* timeline; a ranged video clip is
  ``floor(N * timeline_fps / source_fps)`` frames long; a clip overlapping an earlier one on a
  video track is silently dropped; overlapping audio is pushed later; a clip with no
  ``mediaType`` brings its linked audio.
* ``DuplicateTimeline`` makes the copy current and files its pool item in the current bin.
* ``SaveProject`` can lose placements (``WPm.on_save``), as a save after an errored chunk did.
* A disabled timeline cannot be made current (``SetCurrentTimeline`` returns False).
"""

from __future__ import annotations

import os

from l3_fakes import Folder, Pm, Pool, Project
from l3p_fakes import PClip, PItem, PRes, PTl, make_world, patch_boilerplate, raw  # noqa: F401

from cutmaster_ai import addressing

TL_START_1H = 86400


class WPm(Pm):
    def __init__(self):
        super().__init__()
        self.on_save = None

    def SaveProject(self):
        super().SaveProject()
        if self.on_save:
            self.on_save()
        return True


class WTl(PTl):
    """A timeline that duplicates itself with a pool item, like Resolve's."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.next_item = 1
        self.pool_item = None

    def GetMediaPoolItem(self):
        return self.pool_item

    def DuplicateTimeline(self, name):
        pool = self.project.pool
        if any(t.GetName() == name for t in self.project.timelines):
            return None
        dup = WTl(
            f"{self._uid}-dup-{name}",
            name,
            self._start,
            self._end,
            video=0,
            audio=0,
            fps=self.settings["timelineFrameRate"],
        )
        dup.project = self.project
        for kind in ("video", "audio"):
            for trk in self.tracks[kind]:
                dup.tracks[kind].append(type(trk)(list(trk.items), trk.name))
        self.project.timelines.append(dup)
        self.project.current = dup
        dup.pool_item = PClip(f"pool-{dup._uid}", name, "", {"Type": "Timeline"})
        pool.current.clips.append(dup.pool_item)
        return dup


class WPool(Pool):
    """The media pool as the plan builder uses it: bins, imports, timelines, appends."""

    def __init__(self, project, root):
        super().__init__(project, root)
        self.disk: dict[str, dict] = {}  # per-path overrides: {"fps": 24.0, "frames": 240}
        self.default_fps = 24.0
        self.default_frames = 240
        self.media_import_calls: list = []
        self.move_calls: list = []
        self.blank_ids = False
        self.uid_counter = 0

    # --- bins
    def AddSubFolder(self, parent, name):
        if any(f.GetName() == name for f in parent.subs):
            return None
        folder = Folder(name)
        parent.subs.append(folder)
        return folder

    def MoveClips(self, clips, folder):
        self.move_calls.append(([c.GetUniqueId() for c in clips], folder.GetName()))
        for c in clips:
            for f in self._all_folders():
                if c in f.clips:
                    f.clips.remove(c)
            folder.clips.append(c)
        return True

    def _all_folders(self):
        out, stack = [], [self.root]
        while stack:
            f = stack.pop()
            out.append(f)
            stack.extend(f.subs)
        return out

    def find_clip(self, path):
        for f in self._all_folders():
            for c in f.clips:
                if c.props.get("File Path") == path:
                    return c
        return None

    # --- import
    def ImportMedia(self, paths):
        self.media_import_calls.append(paths)
        if not isinstance(paths, list):
            raise TypeError("ImportMedia takes a list")
        if paths and isinstance(paths[0], dict):
            return None  # measured: the dict form imports nothing for an ordinary file
        out = []
        for p in paths:
            clip = self.find_clip(p)
            if clip is None:
                info = self.disk.get(p, {})
                audio = p.lower().endswith(".wav")
                fps = info.get("fps", self.default_fps)
                self.uid_counter += 1
                clip = PClip(
                    f"imp{self.uid_counter}",
                    os.path.basename(p),
                    p,
                    {
                        "Type": "Audio" if audio else "Video",
                        "FPS": "" if audio else str(fps),
                        "Frames": str(info.get("frames", self.default_frames)),
                        **{k: v for k, v in info.items() if k not in ("fps", "frames")},
                    },
                )
                self.current.clips.append(clip)
            out.append(clip)
        return out

    # --- timelines
    def CreateEmptyTimeline(self, name, timecode=None):
        if not name or any(t.GetName() == name for t in self.project.timelines):
            return None
        start = TL_START_1H if timecode == "01:00:00:00" else 0
        tl = WTl(
            f"tl-{name}",
            name,
            start,
            start,
            fps=self.project.settings["timelineFrameRate"],
            video=1,
            audio=1,
        )
        tl.project = self.project
        tl.pool_item = PClip(f"pool-{tl._uid}", name, "", {"Type": "Timeline"})
        self.current.clips.append(tl.pool_item)
        self.project.timelines.append(tl)
        if not self.project.switch_refused:
            self.project.current = tl
        return tl

    # --- append
    def AppendToTimeline(self, rows):
        self.append_calls.append(rows)
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise TypeError("clipInfos must be a list of dicts")
        if self.append_returns != "real":  # a return that places nothing (switch to lie)
            return self.append_returns
        tl = self.project.current
        fps = float(tl.settings["timelineFrameRate"])
        placed = []
        for row in rows:
            clip = row["mediaPoolItem"]
            frames = int(float(clip.props.get("Frames") or 0))
            src_in = row.get("startFrame", 0)
            src_out = row.get("endFrame", frames)
            media_type = row.get("mediaType")
            kinds = {1: ["video"], 2: ["audio"], None: ["video", "audio"]}[media_type]
            made = []
            for kind in kinds:
                tracks = tl.tracks[kind]
                idx = row.get("trackIndex", 1)
                idx = idx if 1 <= idx <= len(tracks) else 1  # measured: out of range lands on 1
                src_fps = float(clip.props.get("FPS") or 0)
                n = src_out - src_in
                if kind == "video" and src_fps and abs(src_fps - fps) > 0.01:
                    n = addressing.source_frames_to_timeline(src_fps, fps, n)
                left = src_in
                if kind == "video" and src_fps and abs(src_fps - fps) > 0.01:
                    # measured 21.2.1.7: GetLeftOffset is in timeline frames, floored
                    left = addressing.source_frames_to_timeline(src_fps, fps, src_in)
                trk = tracks[idx - 1]
                end_of_track = max([i._end for i in trk.items], default=tl._start)
                rec = row.get("recordFrame", end_of_track)
                clash = [i for i in trk.items if rec < i._end and i._start < rec + n]
                if clash and kind == "video":
                    continue  # the earlier item wins; the later one is silently dropped
                if clash:
                    rec = max(i._end for i in clash)  # audio is pushed later
                tl.next_item += 1
                it = PItem(
                    "" if self.blank_ids else f"it{tl.next_item}",
                    clip.GetName(),
                    rec,
                    rec + n,
                    kind=kind,
                    track=(kind, idx),
                    src_start=left,
                    media_len=frames,
                    pool=clip,
                )
                tl.put(it)
                made.append(it)
            if len(made) == 2:
                tl.link(*made)
            if made:
                placed.append(made[0])
        tl._end = max([i._end for i in tl._all()], default=tl._start)
        return placed


def build_world(
    tmp_path=None,
    *,
    tl_fps="24",
    clips=(),
    timelines=(),
    project_name="Proj",
    existing_current=True,
):
    """``(resolve, project, pool)``: a project with an optional current timeline and a WPool."""
    tls = list(timelines)
    project = Project(tls, name=project_name, clips=clips)
    project.settings["timelineFrameRate"] = tl_fps
    project.pool = WPool(project, project.pool.root)
    resolve = PRes()
    resolve.pm = WPm()
    return resolve, project, project.pool


def video_file(tmp_path, name, *, fps=24.0, frames=240, **props):
    """A real (empty) file on disk and its registry entry on ``pool.disk``."""
    path = tmp_path / name
    path.write_bytes(b"x")
    return str(path), {"fps": fps, "frames": frames, **props}
