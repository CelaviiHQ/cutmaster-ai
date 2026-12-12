"""Fake Resolve objects for the L3 (timeline, edit) tests.

Richer than ``resolve_fakes.py``: writes change state, so a test can prove a tool
reads back instead of trusting a return value.  Every fake exposes only the methods
it defines (``api_has`` and the canonical/deprecated fallbacks behave as on a build).

Switches that make a fake lie, the failures L3 guards against:

* ``Project.switch_refused``: ``SetCurrentTimeline`` returns True and does nothing.
* ``Pool.append_returns``: ``AppendToTimeline`` returns that value without placing.
* ``Pool.append_drop``: that many rows are silently not placed.
* ``Item.refuse``: set of property keys ``SetProperties`` rejects.
"""

from __future__ import annotations

import os

CONSTANTS = {
    "EXPORT_AAF": 0.0,
    "EXPORT_AAF_NEW": 0.0,
    "EXPORT_AAF_EXISTING": 1.0,
    "EXPORT_DRT": 1.0,
    "EXPORT_EDL": 2.0,
    "EXPORT_CDL": 2.0,
    "EXPORT_SDL": 3.0,
    "EXPORT_MISSING_CLIPS": 4.0,
    "EXPORT_FCP_7_XML": 3.0,
    "EXPORT_FCPXML_1_8": 4.0,
    "EXPORT_FCPXML_1_9": 5.0,
    "EXPORT_FCPXML_1_10": 6.0,
    "EXPORT_HDR_10_PROFILE_A": 8.0,
    "EXPORT_HDR_10_PROFILE_B": 9.0,
    "EXPORT_TEXT_CSV": 10.0,
    "EXPORT_TEXT_TAB": 11.0,
    "EXPORT_OTIO": 15.0,
    "EXPORT_ALE": 16.0,
    "EXPORT_ALE_CDL": 17.0,
    "EXPORT_DOLBY_VISION_VER_2_9": 12.0,
    "EXPORT_DOLBY_VISION_VER_4_0": 13.0,
    "EXPORT_DOLBY_VISION_VER_5_1": 14.0,
    "EXPORT_NONE": -1.0,
    "COMPOSITE_NORMAL": 0.0,
    "COMPOSITE_MULTIPLY": 4.0,
    "COMPOSITE_COLORIZE": 16.0,
    "COMPOSITE_HARDLIGHT": 7.0,
    "COMPOSITE_DIFF": 3.0,
    "RETIME_USE_PROJECT": 0.0,
    "RETIME_NEAREST": 1.0,
    "RETIME_FRAME_BLEND": 2.0,
    "RETIME_OPTICAL_FLOW": 3.0,
    "MOTION_EST_STANDARD_BETTER": 2.0,
    "MOTION_EST_USE_PROJECT": 0.0,
    "SCALE_FIT": 2.0,
    "SCALE_FILL": 3.0,
    "SUBTITLE_LANGUAGE": 0.0,
    "SUBTITLE_CAPTION_PRESET": 1.0,
    "SUBTITLE_CHARS_PER_LINE": 2.0,
    "SUBTITLE_LINE_BREAK": 3.0,
    "SUBTITLE_GAP": 4.0,
    "AUTO_CAPTION_AUTO": 0.0,
    "AUTO_CAPTION_ENGLISH": 1.0,
    "AUTO_CAPTION_SUBTITLE_DEFAULT": 0.0,
    "AUTO_CAPTION_LINE_SINGLE": 0.0,
}


class Pm:
    def __init__(self):
        self.saves = 0

    def SaveProject(self):
        self.saves += 1
        return True


class Res:
    """The Resolve handle: constants, version, page."""

    def __init__(self, version="21.2.1.7", constants=None):
        self.version = version
        self.pm = Pm()
        self.page = "edit"
        for k, v in (CONSTANTS if constants is None else constants).items():
            setattr(self, k, v)

    def GetVersionString(self):
        return self.version

    def GetProductName(self):
        return "DaVinci Resolve Studio"

    def GetProjectManager(self):
        return self.pm

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.page = page
        return True


class Clip:
    def __init__(self, uid, name, path="", props=None):
        self._uid, self._name = uid, name
        self.props = {"File Path": path, "File Name": os.path.basename(path), **(props or {})}
        self.markers = {}

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetClipProperty(self, name=None):
        return dict(self.props) if name is None else self.props.get(name)

    def AddMarker(self, frame, color, name, note, duration, custom=""):
        if frame in self.markers:
            return False
        self.markers[frame] = {
            "color": color,
            "name": name,
            "note": note,
            "duration": duration,
            "customData": custom,
        }
        return True

    def GetMarkers(self):
        return dict(self.markers)


class Folder:
    def __init__(self, name, clips=(), subs=(), uid=None):
        self._name, self.clips, self.subs = name, list(clips), list(subs)
        self._uid = uid or f"folder-{name}"

    def GetName(self):
        return self._name

    def GetUniqueId(self):
        return self._uid

    def GetClipList(self):
        return list(self.clips)

    def GetSubFolderList(self):
        return list(self.subs)


class Item:
    VALID = {
        "Pan",
        "Tilt",
        "ZoomX",
        "ZoomY",
        "ZoomGang",
        "RotationAngle",
        "AnchorPointX",
        "AnchorPointY",
        "Pitch",
        "Yaw",
        "FlipX",
        "FlipY",
        "CropLeft",
        "CropRight",
        "CropTop",
        "CropBottom",
        "CropSoftness",
        "CropRetain",
        "CompositeMode",
        "Opacity",
        "RetimeProcess",
        "MotionEstimation",
        "Scaling",
        "TransformEnabled",
        "TransitionDuration",
        "TransitionAlignment",
        "TransitionType",
        "TransitionCategory",
        "AudioVoiceIsolationEnabled",
    }

    def __init__(self, uid, name="clip", start=0, end=10, pool=None, typ=None):
        self._uid, self._name, self._start, self._end = uid, name, start, end
        self.pool = pool
        if typ is not None:
            self.GetType = lambda: typ
        self.props = {"Opacity": 100.0, "Pan": 0.0, "CompositeMode": 0.0}
        self.refuse: set = set()
        self.enabled = True
        self.refuse_enable = False
        self.color = ""
        self.keeps_color = True
        self.flags: list[str] = []
        self.markers: dict = {}
        self.takes = 0
        self.selected_take = 1
        self.versions = {0: ["Version 1"], 1: []}
        self.current_version = "Version 1"
        self.group = None
        self.track = ("video", 1)
        self.speed = {"Percentage": 100.0}
        self.calls: list = []

    # identity / geometry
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

    def GetMediaPoolItem(self):
        return self.pool

    def GetTrackTypeAndIndex(self):
        return list(self.track)

    # canonical properties
    def GetProperties(self):
        return dict(self.props)

    def SetProperties(self, mapping):
        self.calls.append(("SetProperties", dict(mapping)))
        if any(k not in self.VALID or k in self.refuse for k in mapping):
            return False
        for k, v in mapping.items():
            if k == "Opacity":
                v = max(0.0, min(100.0, float(v)))
            self.props[k] = v
        return True

    # enable
    def SetClipEnabled(self, flag):
        if self.refuse_enable:
            return True  # lies
        self.enabled = bool(flag)
        return True

    def GetClipEnabled(self):
        return self.enabled

    # colour
    def SetClipColor(self, c):
        if self.keeps_color:
            self.color = c
        return True

    def GetClipColor(self):
        return self.color

    # flags
    def AddFlag(self, c):
        self.flags.append(c)
        return True

    def GetFlagList(self):
        return list(self.flags)

    def ClearFlags(self, c):
        if c == "All":
            self.flags = []
        else:
            self.flags = [f for f in self.flags if f != c]
        return True

    # markers
    def AddMarker(self, frame, color, name, note, duration, custom=""):
        clip_frames = getattr(self, "clip_frames", None)
        if clip_frames is not None and frame >= clip_frames:
            frame = (
                clip_frames - 1
            )  # measured on 21.2.1.7: clamped to the last frame, True returned
        if frame in self.markers:
            return False
        self.markers[frame] = {"color": color, "name": name, "customData": custom}
        return True

    def GetMarkers(self):
        return dict(self.markers)

    def DeleteMarkerAtFrame(self, frame):
        return self.markers.pop(frame, None) is not None

    def DeleteMarkersByColor(self, color):
        before = len(self.markers)
        self.markers = {
            f: m for f, m in self.markers.items() if color != "All" and m["color"] != color
        }
        return len(self.markers) != before

    # versions (int version types only, like the real API)
    def GetVersionNameList(self, vtype):
        if not isinstance(vtype, int):
            return None
        return list(self.versions[vtype])

    def GetCurrentVersion(self):
        return {"versionName": self.current_version, "versionType": 0}

    def AddVersion(self, name, vtype):
        if not isinstance(vtype, int) or name in self.versions[vtype]:
            return False
        self.versions[vtype].append(name)
        self.current_version = name
        return True

    def LoadVersionByName(self, name, vtype):
        if not isinstance(vtype, int) or name not in self.versions[vtype]:
            return False
        self.current_version = name
        return True

    def DeleteVersionByName(self, name, vtype):
        if not isinstance(vtype, int) or name not in self.versions[vtype]:
            return False
        if name == self.current_version:
            return False  # measured on 21.2.1.7: the active version cannot be deleted
        self.versions[vtype].remove(name)
        return True

    def RenameVersionByName(self, old, new, vtype):
        if not isinstance(vtype, int) or old not in self.versions[vtype]:
            return False
        self.versions[vtype][self.versions[vtype].index(old)] = new
        return True

    # takes
    def GetTakesCount(self):
        return self.takes

    def GetSelectedTakeIndex(self):
        return self.selected_take

    def GetTakeByIndex(self, i):
        return {"startFrame": 0}

    def SelectTakeByIndex(self, i):
        if not 1 <= i <= self.takes:
            return False
        self.selected_take = i
        return True

    def FinalizeTake(self):
        self.takes = 0
        return True

    def AssignToColorGroup(self, g):
        self.group = g
        return True

    def GetColorGroup(self):
        return self.group

    # speed (21.1)
    def SetSpeed(self, opts):
        self.calls.append(("SetSpeed", dict(opts)))
        self.speed = {**self.speed, **opts}
        return True

    def GetSpeed(self):
        return dict(self.speed)

    def GetSourceStartFrame(self):
        return 0

    def GetSourceEndFrame(self):
        return 100


class LegacyItem(Item):
    """An item with only the deprecated property calls (an old build)."""

    GetProperties = None  # type: ignore[assignment]
    SetProperties = None  # type: ignore[assignment]
    SetSpeed = None  # type: ignore[assignment]
    GetSpeed = None  # type: ignore[assignment]

    def GetProperty(self, key=None):
        return dict(self.props) if key is None else self.props.get(key)

    def SetProperty(self, key, value):
        if key not in self.VALID or key in self.refuse:
            return False
        self.props[key] = value
        return True


class Track:
    def __init__(self, items=(), name="", enabled=True, locked=False):
        self.items = list(items)
        self.name, self.enabled, self.locked = name, enabled, locked


class Tl:
    def __init__(self, uid="tl1", name="T1", start=0, end=240, fps="24", video=1, audio=1):
        self._uid, self._name, self._start, self._end = uid, name, start, end
        self.settings = {
            "timelineFrameRate": fps,
            "timelineDropFrameTimecode": "0",
            "timelineResolutionWidth": "1920",
            "timelineResolutionHeight": "1080",
        }
        self.tracks = {
            "video": [Track(name=f"Video {i + 1}") for i in range(video)],
            "audio": [Track(name=f"Audio {i + 1}") for i in range(audio)],
            "subtitle": [],
        }
        self.markers: dict = {}
        self.tc = "00:00:00:00"
        self.project = None
        self.rename_active_refused = False
        self.export_ok = True
        self.export_writes = True
        self.export_calls: list = []
        self.inserted: list = []
        self.insert_returns = True
        self.add_track_dict_supported = False
        self.status_calls: list = []

    # identity
    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def SetName(self, name):
        if self.rename_active_refused and self.project.current is self:
            return False
        if any(t._name == name for t in self.project.timelines):
            return False
        self._name = name
        return True

    def GetStartFrame(self):
        return self._start

    def GetEndFrame(self):
        return self._end

    def GetStartTimecode(self):
        return "01:00:00:00" if self._start else "00:00:00:00"

    # settings
    def GetSettings(self):
        return dict(self.settings)

    # tracks
    def GetTrackCount(self, t):
        return len(self.tracks.get(t, []))

    def GetTrackName(self, t, i):
        return self.tracks[t][i - 1].name

    def SetTrackName(self, t, i, name):
        self.tracks[t][i - 1].name = name
        return True

    def GetIsTrackEnabled(self, t, i):
        return self.tracks[t][i - 1].enabled

    def SetTrackEnable(self, t, i, flag):
        self.tracks[t][i - 1].enabled = bool(flag)
        return True

    def GetIsTrackLocked(self, t, i):
        return self.tracks[t][i - 1].locked

    def SetTrackLock(self, t, i, flag):
        self.tracks[t][i - 1].locked = bool(flag)
        return True

    def AddTrack(self, t, sub=None):
        n = len(self.tracks[t])
        if isinstance(sub, dict):
            if not self.add_track_dict_supported:
                self.tracks[t].append(Track(name=f"{t} {n + 1}"))  # appended, ignores index
                return True
            idx = sub.get("index", n + 1)
            self.tracks[t].insert(idx - 1, Track(name=f"{t} new"))
            return True
        self.tracks[t].append(Track(name=f"{t} {n + 1}"))
        return True

    def DeleteTrack(self, t, i):
        del self.tracks[t][i - 1]
        return True

    def GetItemListInTrack(self, t, i):
        try:
            return list(self.tracks[t][i - 1].items)
        except IndexError:
            return []

    def GetItemsByUniqueIds(self, ids):
        found = {it.GetUniqueId(): it for tr in self.tracks.values() for t in tr for it in t.items}
        return [found.get(i) for i in ids]

    # markers
    def AddMarker(self, frame, color, name, note, duration, custom=""):
        if frame in self.markers:
            return False
        self.markers[frame] = {
            "color": color,
            "name": name,
            "note": note,
            "duration": duration,
            "customData": custom,
        }
        return True

    def GetMarkers(self):
        return dict(self.markers)

    def DeleteMarkerAtFrame(self, frame):
        return self.markers.pop(frame, None) is not None

    def DeleteMarkersByColor(self, color):
        before = len(self.markers)
        self.markers = {
            f: m for f, m in self.markers.items() if color != "All" and m["color"] != color
        }
        return len(self.markers) != before

    def UpdateMarkerCustomData(self, frame, data):
        if frame not in self.markers:
            return False
        self.markers[frame]["customData"] = data
        return True

    # playhead
    def GetCurrentTimecode(self):
        return self.tc

    def SetCurrentTimecode(self, tc):
        self.tc = tc
        return True

    # export
    def Export(self, path, kind, sub):
        self.export_calls.append((path, kind, sub))
        if not self.export_ok:
            return False
        if self.export_writes:
            if str(path).endswith(".fcpxml") and kind == 6.0:
                os.makedirs(str(path) + "d", exist_ok=True)
                with open(os.path.join(str(path) + "d", "Info.fcpxml"), "w") as fh:
                    fh.write("<fcpxml/>")
            else:
                with open(path, "w") as fh:
                    fh.write("x" * 12)
        return True

    # duplicate
    def DuplicateTimeline(self, name):
        dup = Tl(uid=f"{self._uid}-dup", name=name, start=self._start, end=self._end)
        dup.project = self.project
        for kind in ("video", "audio"):
            dup.tracks[kind] = [Track(t.items, t.name) for t in self.tracks[kind]]
        self.project.timelines.append(dup)
        self.project.current = dup
        return dup

    # inserts: land on V1
    def _insert(self, kind, name):
        if self.tracks["video"][0].locked or not self.insert_returns:
            return None
        it = Item(f"ins{len(self.inserted) + 1}", name, 0, 24)
        it.track = ("video", 1)
        self.tracks["video"][0].items.append(it)
        self.inserted.append((kind, name))
        return it

    def InsertGeneratorIntoTimeline(self, name):
        return self._insert("generator", name)

    def InsertTitleIntoTimeline(self, name):
        return self._insert("title", name)

    def InsertFusionTitleIntoTimeline(self, name):
        return self._insert("fusion title", name)

    def InsertFusionGeneratorIntoTimeline(self, name):
        return self._insert("fusion generator", name)

    # compound
    def CreateCompoundClip(self, items, opts=None):
        self.compound_args = (list(items), opts)
        new = Item("compound1", (opts or {}).get("name", "Compound Clip 1"), 0, 10)
        return new

    def CreateFusionClip(self, items):
        return Item("fusion1", "Fusion Clip 1", 0, 10)

    # AI
    def CreateSubtitlesFromAudio(self, settings):
        self.subtitle_settings = settings
        if self.subtitles_return is True:
            self.tracks["subtitle"].append(Track(name="Subtitle 1"))
        return self.subtitles_return

    subtitles_return: object = True

    def DetectSceneCuts(self):
        return self.cuts_return

    cuts_return: object = True


class Pool:
    def __init__(self, project, root):
        self.project, self.root = project, root
        self.current = root
        self.append_returns = "real"  # anything else is returned without placing
        self.append_drop = 0
        self.append_calls: list = []
        self.created: list = []
        self.import_return = "unset"
        self.import_calls: list = []
        self.deleted: list = []
        self.relink_calls: list = []
        self.relink_fn = None

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.current

    def SetCurrentFolder(self, f):
        self.current = f
        return True

    def AppendToTimeline(self, rows):
        self.append_calls.append(rows)
        if self.append_returns != "real":
            return self.append_returns
        tl = self.project.current
        placed = []
        for row in rows[: len(rows) - self.append_drop]:
            track = row.get("trackIndex", 1)
            kind = "audio" if row.get("mediaType") == 2 else "video"
            tracks = tl.tracks[kind]
            tr = tracks[min(max(track, 1), len(tracks)) - 1]
            start = row.get("recordFrame", tl._start + sum(i.GetDuration() for i in tr.items))
            n = (row.get("endFrame", 24) or 24) - row.get("startFrame", 0)
            it = Item(
                f"it{len(tr.items) + 1}-{kind}{track}",
                row["mediaPoolItem"].GetName(),
                start,
                start + n,
                row["mediaPoolItem"],
            )
            it.track = (kind, track)
            tr.items.append(it)
            placed.append(it)
        return placed

    def CreateEmptyTimeline(self, name, timecode=None):
        if not name or any(t.GetName() == name for t in self.project.timelines):
            return None
        tl = Tl(uid=f"new-{name}", name=name, start=86400 if timecode else 0)
        tl.project = self.project
        self.project.timelines.append(tl)
        if not self.project.switch_refused:
            self.project.current = tl
        return tl

    def CreateTimelineFromClips(self, name, rows):
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise TypeError("clipInfos must be a list of dicts")
        tl = self.CreateEmptyTimeline(name)
        if tl is None:
            return None
        for i, row in enumerate(rows, 1):
            it = Item(f"c{i}", row["mediaPoolItem"].GetName(), 0, 24, row["mediaPoolItem"])
            tl.tracks["video"][0].items.append(it)
        self.created.append((name, rows, self.current))
        return tl

    def ImportTimelineFromFile(self, path, opts=None):
        self.import_calls.append((path, opts))
        if self.import_return == "unset":
            tl = Tl(uid=f"imp-{len(self.import_calls)}", name="Imported", end=240)
            tl.project = self.project
            it = Item("imp-item", "Imported clip", 0, 24, Clip("p1", "a.mov", "/nope/a.mov"))
            tl.tracks["video"][0].items.append(it)
            self.project.timelines.append(tl)
            self.project.current = tl
            return tl
        ret = self.import_return
        if ret is not None and ret not in self.project.timelines and not isinstance(ret, list):
            ret.project = self.project
            self.project.timelines.append(ret)
            self.project.current = ret
        return ret

    def DeleteTimelines(self, tls):
        self.deleted.extend(t.GetUniqueId() for t in tls)
        ids = {t.GetUniqueId() for t in tls}
        self.project.timelines = [t for t in self.project.timelines if t.GetUniqueId() not in ids]
        if self.project.current is not None and self.project.current.GetUniqueId() in ids:
            self.project.current = self.project.timelines[0] if self.project.timelines else None
        return True

    def RelinkClips(self, clips, folder):
        self.relink_calls.append((list(clips), folder))
        if self.relink_fn:
            self.relink_fn(clips, folder)
        return True


class Project:
    def __init__(self, timelines=(), name="Proj", clips=()):
        self.timelines = list(timelines)
        for t in self.timelines:
            t.project = self
        self.current = self.timelines[0] if self.timelines else None
        self.name = name
        self.switch_refused = False
        self.settings = {
            "timelineFrameRate": "24",
            "timelineResolutionWidth": "1920",
            "timelineResolutionHeight": "1080",
        }
        self.pool = Pool(self, Folder("Master", clips))
        self.status_script: dict[str, list] = {}
        self.status_calls: dict[str, int] = {}
        self.groups: list = []

    def GetName(self):
        return self.name

    def GetSettings(self):
        return dict(self.settings)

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
        if self.switch_refused:
            return True
        self.current = tl
        return True

    def GetColorGroupsList(self):
        return list(self.groups)

    def _status(self, kind):
        seq = self.status_script.get(kind) or [{"JobStatus": "Inactive"}]
        n = self.status_calls.get(kind, 0)
        self.status_calls[kind] = n + 1
        return dict(seq[min(n, len(seq) - 1)])

    def GetCreateSubtitlesFromAudioStatus(self):
        return self._status("subtitles")

    def GetDetectSceneCutsStatus(self):
        return self._status("scene_cuts")


def make_world(timelines=None, clips=(), video=1, audio=1, **kw):
    """``(resolve, project, pool)`` with one current timeline unless ``timelines`` is given."""
    tls = timelines if timelines is not None else [Tl(video=video, audio=audio, **kw)]
    project = Project(tls, clips=clips)
    resolve = Res()
    return resolve, project, project.pool


def patch_boilerplate(monkeypatch, module, world):
    """Make ``module._boilerplate()`` return ``world`` (a ``make_world`` tuple)."""
    monkeypatch.setattr(module, "_boilerplate", lambda: world)


def raw(tool):
    """The tool function without ``safe_resolve_call``: errors raise instead of becoming text."""
    return getattr(tool, "__wrapped__", tool)
