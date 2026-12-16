"""Stateful fake Resolve for the L1 (project, render, delivery) tests.

One ``FakeResolve`` owns a ``FakeProjectManager`` and one ``FakeProject``; every
render call moves ``resolve.page`` to ``"deliver"`` the way Resolve does, so a
test can prove the page is restored.  Methods are defined explicitly (no
MagicMock), so ``api_has`` and the canonical/deprecated fallbacks behave as on a
real build.  Knobs are plain attributes a test sets before the call.
"""

from __future__ import annotations

import os


class FakeTimeline:
    def __init__(self, name="T1", uid="tl-1", start=86400):
        self.name, self.uid, self.start = name, uid, start
        self.tc = "01:00:00:00"
        self.items = {"video": [], "audio": []}  # per type: list of (start, end) on track 1

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return self.uid

    def GetStartFrame(self):
        return self.start

    def GetCurrentTimecode(self):
        if callable(self.tc):
            return self.tc()
        return self.tc

    def GetSettings(self):
        return {"timelineFrameRate": "24", "timelineDropFrameTimecode": "0"}

    def GetTrackCount(self, track_type):
        return 1 if self.items.get(track_type) else 0

    def GetItemListInTrack(self, track_type, index):
        return [_RangeItem(a, b) for a, b in self.items.get(track_type, [])] if index == 1 else []


class _RangeItem:
    def __init__(self, start, end):
        self._s, self._e = start, end

    def GetStart(self):
        return self._s

    def GetEnd(self):
        return self._e


class _MatteMediaPool:
    """``FakeMediaPool`` that also answers ``GetClipMatteList`` (mattes added through storage)."""

    def __new__(cls, root):
        from tests.resolve_fakes import FakeMediaPool

        class Pool(FakeMediaPool):
            mattes: dict = {}

            def GetClipMatteList(self, clip):
                return list(self.mattes.get(clip.GetUniqueId(), []))

        pool = Pool(root)
        pool.mattes = {}
        return pool


class FakeProject:
    """Project with settings, render formats/codecs, a job queue and presets."""

    def __init__(self, resolve, name="Main", timelines=None):
        self.resolve = resolve
        self.name = name
        self.settings = {
            "timelineResolutionWidth": "1920",
            "timelineFrameRate": "24",
            "timelinePixelAspectRatio": "square",
            "colorScienceMode": "davinciYRGB",
            "perfRenderCacheMode": "none",
            "perfOptimisedMediaOn": "1",
            "perfProxyMediaMode": "0",
            "superScale": 1,
            "superScaleSharpnessStrength": "0",
            "superScaleNoiseReductionStrength": "0",
            "separateColorSpaceAndGamma": "0",
            "timelineResolutionHeight": "1080",
            "timelineDropFrameTimecode": "0",
            "timelineOutputResolutionWidth": "1920",
            "timelineOutputResolutionHeight": "1080",
            "timelinePlaybackFrameRate": "24",
            "perfProxyResolutionRatio": "original",
            "perfOptimizedResolutionRatio": "auto",
            "rcmPresetMode": "Custom",
            "colorSpaceInput": "Rec.709",
            "colorSpaceTimeline": "Rec.709",
            "colorSpaceOutput": "Rec.709",
            "colorSpaceInputGamma": "2.4",
            "colorSpaceTimelineGamma": "2.4",
            "colorSpaceOutputGamma": "2.4",
        }
        self.frozen: set[str] = set()  # SetSettings refuses these keys
        self.settings_log: list[dict] = []
        from tests.resolve_fakes import FakeFolder

        self.media_pool = _MatteMediaPool(FakeFolder("Master"))
        self.timelines = timelines or [FakeTimeline()]
        self.current_timeline = self.timelines[0]
        # render
        self.formats = {"QuickTime": "mov", "MP4": "mp4", "MXF": "mxf"}
        self.codecs = {
            "mov": {"Apple ProRes 422 HQ": "ProRes422HQ", "H.264": "H264"},
            "mp4": {"H.264": "H264"},
            "mxf": {},
        }
        self.fc = {"format": "mp4", "codec": "H264"}
        self.render_settings: dict = {}
        self.render_refuse: set[str] = set()
        self.render_log: list[dict] = []
        self.jobs: list[dict] = []
        self.statuses: dict[str, dict] = {}
        self.presets = ["Preset A"]
        self.mode = 0
        self.rendering = False
        self.stop_clears_after: int | None = 0  # polls after StopRendering; None: never clears
        self._stop_called = False
        self._polls_since_stop = 0
        self.start_returns = True
        self.no_target_dir_returns_empty = True
        self.deleted_ids: list[str] = []
        # Phase 3
        self.quick_export = ["Preset A"]
        self.updated: list[str] = []
        self.intellisearch_returns: object = True
        self.set_name_works = True
        self.workstations: list[str] = []
        self.job_workstations: dict[str, str] = {}
        self.loaded_burn_in: str | None = None
        self.audio_formats = {"Wave": "wav", "MP3": "mp3"}
        self.audio_codecs = {"wav": {"Linear PCM": "lpcm"}, "mp3": {}}
        self.quick_export_works = True

    # --- identity / settings -------------------------------------------------
    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return "proj-" + self.name

    def GetMediaPool(self):
        return self.media_pool

    def GetCurrentTimeline(self):
        return self.current_timeline

    def SetCurrentTimeline(self, tl):
        self.current_timeline = tl
        return True

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1] if 1 <= i <= len(self.timelines) else None

    def GetSettings(self):
        return dict(self.settings)

    def SetSettings(self, mapping):
        self.settings_log.append(dict(mapping))
        for key, value in mapping.items():
            # Measured on 21.2.1.7: superScale takes a number and refuses text; every other key
            # takes text and refuses a number.
            wanted = int if key == "superScale" else str
            if key in self.frozen or key not in self.settings or type(value) is not wanted:
                return False
            if key == "timelineFrameRate" and value.upper().endswith(" DF"):
                # Measured on 21.2.1.7: the rate is stored without the suffix and drop frame turns
                # on only for 29.97, 30 and 59.94.
                rate = value.split()[0]
                self.settings[key] = rate
                self.settings["timelineDropFrameTimecode"] = (
                    "1" if rate in ("29.97", "30", "59.94") else "0"
                )
                continue
            self.settings[key] = value
        return True

    def SetSetting(self, key, value, *extra):
        if extra:  # superScale 4-argument form
            self.settings[key] = str(value)
            self.settings["superScaleSharpnessStrength"] = str(extra[0])
            self.settings["superScaleNoiseReductionStrength"] = str(extra[1])
            return True
        return self.SetSettings({key: value})

    # --- rendering -----------------------------------------------------------
    def _deliver(self):
        self.resolve.page = "deliver"

    def GetRenderFormats(self):
        return dict(self.formats)

    def GetRenderCodecs(self, fmt):
        return dict(self.codecs.get(fmt, {}))

    def GetRenderResolutions(self, fmt, codec):
        return [{"Width": 1920, "Height": 1080}]

    def SetCurrentRenderFormatAndCodec(self, fmt, codec):
        self._deliver()
        if codec not in self.codecs.get(fmt, {}).values():
            return False
        self.fc = {"format": fmt, "codec": codec}
        return True

    def GetCurrentRenderFormatAndCodec(self):
        return dict(self.fc)

    def GetCurrentRenderMode(self):
        self._deliver()
        return self.mode

    def SetCurrentRenderMode(self, mode):
        self._deliver()
        self.mode = mode
        return True

    def SetRenderSettings(self, mapping):
        self._deliver()
        self.render_log.append(dict(mapping))
        if any(k in self.render_refuse for k in mapping):
            return False
        if mapping == {"SelectAllFrames": False}:  # refused alone on 21.2.1.7; marks are the switch
            return False
        self.render_settings.update(mapping)
        return True

    strict_target_dir = False  # True: AddRenderJob with no existing TargetDir is a test failure

    def AddRenderJob(self):
        self._deliver()
        if self.strict_target_dir and not os.path.isdir(
            self.render_settings.get("TargetDir") or ""
        ):
            # Measured on 21.2.1.7: Resolve opens a modal "Render Path Inaccessible" dialog and
            # the scripting call blocks until a person clicks OK.
            raise AssertionError("AddRenderJob without a valid TargetDir would block Resolve")
        if self.no_target_dir_returns_empty and not self.render_settings.get("TargetDir"):
            return ""
        job_id = f"job-{len(self.jobs) + len(self.deleted_ids) + 1}"
        rs = self.render_settings
        self.jobs.append(
            {
                "JobId": job_id,
                "TimelineName": self.current_timeline.name,
                "TargetDir": rs.get("TargetDir", ""),
                "OutputFilename": f"{rs.get('CustomName', 'out')}.{self.fc['format']}",
                "RenderMode": "Single clip" if self.mode == 1 else "Individual clips",
                "FormatWidth": rs.get("FormatWidth", 1920),
                "FormatHeight": rs.get("FormatHeight", 1080),
                "IsExportVideo": rs.get("ExportVideo", True),
                "RemoteWorkstation": "",
            }
        )
        self.statuses[job_id] = {"JobStatus": "Ready", "CompletionPercentage": 0}
        return job_id

    def GetRenderJobList(self):
        return [dict(j) for j in self.jobs]

    def DeleteRenderJob(self, job_id):
        before = len(self.jobs)
        self.jobs = [j for j in self.jobs if j["JobId"] != job_id]
        if len(self.jobs) < before:
            self.deleted_ids.append(job_id)
            return True
        return False

    def DeleteAllRenderJobs(self):
        self.jobs = []
        return True

    def GetRenderJobStatus(self, job_id):
        return dict(self.statuses.get(job_id, {}))

    def StartRendering(self, ids, interactive=False):
        self._deliver()
        self.started = list(ids)
        for job_id in ids:
            self.statuses[job_id] = {"JobStatus": "Rendering", "CompletionPercentage": 10}
        self.rendering = bool(self.start_returns)
        return self.start_returns

    def IsRenderingInProgress(self):
        if self.rendering and self._stop_called and self.stop_clears_after is not None:
            if self._polls_since_stop >= self.stop_clears_after:
                self.rendering = False
            else:
                self._polls_since_stop += 1
        return self.rendering

    def StopRendering(self):
        self._stop_called = True
        self._polls_since_stop = 0

    def GetRenderPresetList(self):
        return list(self.presets)

    def LoadRenderPreset(self, name):
        self._deliver()
        return name in self.presets

    def SaveAsNewRenderPreset(self, name):
        if name in self.presets:
            return False
        self.presets.append(name)
        return True

    # --- Phase 3 ---------------------------------------------------------------
    def GetProjectSettingsPresetList(self):
        return [{"Name": "Current Project", "Width": 1920, "Height": 1080}]

    def GetPresetList(self):  # legacy form
        return [{"Name": "Legacy", "Width": 1280, "Height": 720}]

    def ResetIntellisearchAnalysis(self):
        return self.intellisearch_returns

    def SetName(self, name):
        if not self.set_name_works:
            return False
        names = self.resolve.pm.names
        if self.name in names:
            names[names.index(self.name)] = name
        self.name = name
        return True

    def DeleteRenderPreset(self, name):
        self._deliver()
        if name not in self.presets:
            return False
        self.presets.remove(name)
        if name in self.quick_export:
            self.quick_export.remove(name)
        return True

    def UpdateRenderPreset(self, name):
        self.updated.append(name)
        return name in self.presets

    def SetQuickExportEnabledForRenderPreset(self, name, enabled):
        if not self.quick_export_works:
            return True
        if enabled and name not in self.quick_export:
            self.quick_export.append(name)
        if not enabled and name in self.quick_export:
            self.quick_export.remove(name)
        return True

    def GetQuickExportRenderPresets(self):
        return list(self.quick_export)

    def GetAudioRenderFormats(self):
        return dict(self.audio_formats)

    def GetAudioRenderCodecs(self, fmt):
        return dict(self.audio_codecs.get(fmt, {}))

    def LoadBurnInPreset(self, name):
        self.loaded_burn_in = name
        return True

    def GetRemoteRenderingWorkstations(self):
        self._deliver()
        return list(self.workstations)

    def GetRenderJobRemoteWorkstation(self, job_id):
        self._deliver()
        return self.job_workstations.get(job_id, "")

    def SetRenderJobRemoteWorkstation(self, job_id, workstation):
        self._deliver()
        self.job_workstations[job_id] = workstation
        return True


class FakeProjectManager:
    def __init__(self, resolve):
        self.resolve = resolve
        self.names = ["Main", "Other"]
        self.current: FakeProject | None = FakeProject(resolve, "Main")
        self.saved: list[str] = []
        self.delete_fails_first = False
        self._delete_calls = 0
        self.library = {"ProjectLibraryType": "Local", "ProjectLibraryName": "Local Database"}
        self.libraries = [
            dict(self.library),
            {"ProjectLibraryType": "Network", "ProjectLibraryName": "Net"},
        ]
        self.exports: list[tuple] = []
        self.create_returns_none = False
        self.restore_adds = True
        self.restore_returns = True

    def GetProjectListInCurrentFolder(self):
        return list(self.names)

    def GetCurrentProject(self):
        return self.current

    def SaveProject(self):
        self.saved.append(self.current.name)
        return True

    def CloseProject(self, project):
        # Measured on 21.2.1.7: Resolve opens a fresh, empty "Untitled Project" after a close.
        fresh = FakeProject(self.resolve, "Untitled Project")
        fresh.timelines, fresh.current_timeline = [], None
        self.current = fresh
        return True

    def LoadProject(self, name):
        if name not in self.names:
            return None
        self.current = FakeProject(self.resolve, name)
        return self.current

    def CreateProject(self, name, path=None):
        self.created_with = (name, path)
        if self.create_returns_none:
            return None
        self.names.append(name)
        self.current = FakeProject(self.resolve, name)
        return self.current

    def DeleteProject(self, name):
        self._delete_calls += 1
        if self.delete_fails_first and self._delete_calls == 1:
            return False
        if name in self.names and not (self.current and self.current.name == name):
            self.names.remove(name)
            return True
        return False

    def ExportProject(self, name, path, with_stills=True):
        self.exports.append((name, path, with_stills))
        with open(path, "wb") as fh:
            fh.write(b"drp")
        return True

    def ImportProject(self, path, name=None):
        self.names.append(name or os.path.splitext(os.path.basename(path))[0])
        return True

    def RestoreProject(self, path, name=None):
        if self.restore_adds:
            self.names.append(name or os.path.splitext(os.path.basename(path))[0])
        return self.restore_returns

    def ArchiveProject(self, *a):
        return True

    def GetFolderListInCurrentFolder(self):
        return ["F1"]

    folder = ""  # the Project Manager folder; "" is the root (measured on 21.2.1.7)

    def GetCurrentFolder(self):
        return self.folder

    def GetProjectAttributesInCurrentFolder(self):
        return {
            n: {
                "lastModifiedDate": "2026-12-12T18:32:44-05:00",
                "creationDate": "2026-12-12T17:28:49-05:00",
                "notes": "",
                "liveCollaborationMode": "single_user",
            }
            for n in self.names
        }

    # project library (21.2.1)
    def GetCurrentProjectLibrary(self):
        return dict(self.library)

    def GetProjectLibraryList(self):
        return [dict(d) for d in self.libraries]

    def SetCurrentProjectLibrary(self, info):
        self.current = None
        self.library = {
            "ProjectLibraryType": info["ProjectLibraryType"],
            "ProjectLibraryName": info["ProjectLibraryName"],
        }
        return True


class FakeItem:
    def __init__(self, name):
        self.name = name

    def GetName(self):
        return self.name


class FakeStorage:
    def __init__(self):
        self.files = [f"/media/clip{i:03d}.mov" for i in range(5)]
        self.calls: list = []
        self.revealed = True
        self.matte_returns: object = True
        self.pool = None  # set by FakeResolve to the project's media pool

    def GetMountedVolumeList(self):
        return ["/Volumes/A"]

    def GetSubFolderList(self, path):
        return []

    def GetFileList(self, path):
        return list(self.files)

    def AddItemListToMediaPool(self, infos):
        self.calls.append(infos)
        return [
            FakeItem(i["media"].rsplit("/", 1)[-1]) for i in infos if "missing" not in i["media"]
        ]

    def RevealInStorage(self, path):
        return self.revealed

    def AddClipMattesToMediaPool(self, item, paths, eye=None):
        self.calls.append(("clip_mattes", item.GetUniqueId(), list(paths), eye))
        if self.matte_returns is False:
            return False
        self.pool.mattes.setdefault(item.GetUniqueId(), []).extend(paths)
        return True

    def AddTimelineMattesToMediaPool(self, paths):
        self.calls.append(("timeline_mattes", list(paths)))
        return [FakeItem(p.rsplit("/", 1)[-1]) for p in paths]


class FakeResolve:
    def __init__(self, version="21.2.1.7"):
        self.page = "edit"
        self.version = version
        self.pm = FakeProjectManager(self)
        self.layout_presets = ["Mine"]
        self.export_writes = True
        self.keyframe_mode = 0
        self.keyframe_none_off_color = False
        self.storage = FakeStorage()
        self.storage.pool = self.pm.current.media_pool
        self.burn_in_presets = ["Burn A"]
        self.extras = [
            {
                "name": "AI Slate ID",
                "description": "AI Slate ID",
                "status": "notInstalled",
                "progress": 0.0,
                "downloadSize": 5_643_811_969,
                "installedSize": 5_643_683_348,
            },
            {
                "name": "AI Speech Generator",
                "description": "AI Speech Generator",
                "status": "installed",
                "progress": 1.0,
                "downloadSize": 1_000,
                "installedSize": 2_000,
            },
        ]

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.page = page
        return True

    def GetProjectManager(self):
        return self.pm

    def GetVersionString(self):
        return self.version

    def GetVersion(self):
        return [int(p) for p in self.version.split(".")[:4]] + [""]

    def GetProductName(self):
        return "DaVinci Resolve Studio"

    def GetMediaStorage(self):
        return self.storage

    # presets
    def ExportRenderPreset(self, name, folder):
        if self.export_writes:
            with open(os.path.join(folder, f"{name}.xml"), "w") as fh:
                fh.write("<preset/>")
        return True

    def ImportRenderPreset(self, path):
        self.pm.current.presets.append(os.path.splitext(os.path.basename(path))[0])
        return True

    def ExportBurnInPreset(self, name, folder):
        with open(os.path.join(folder, f"{name}.xml"), "w") as fh:
            fh.write("<burn/>")
        return True

    def GetLayoutPresetList(self):
        return list(self.layout_presets)

    def SaveLayoutPreset(self, name):
        if name in self.layout_presets:
            return False
        self.layout_presets.append(name)
        return True

    def DeleteLayoutPreset(self, name):
        if name in self.layout_presets:
            self.layout_presets.remove(name)
            return True
        return False

    def ExportLayoutPreset(self, name, path):
        with open(path, "w") as fh:
            fh.write("<layout/>")
        return True

    def GetBurnInPresetList(self):
        return list(self.burn_in_presets)

    def DeleteBurnInPreset(self, name):
        if name in self.burn_in_presets:
            self.burn_in_presets.remove(name)
            return True
        return False

    def GetExtrasPackages(self):
        return [dict(e) for e in self.extras]

    def InstallExtrasPackage(self, name):
        for e in self.extras:
            if e["name"] == name:
                e["status"], e["progress"] = "downloading", 0.01
        return True

    def UninstallExtrasPackage(self, name):
        for e in self.extras:
            if e["name"] == name:
                e["status"], e["progress"] = "notInstalled", 0.0
        return True

    def GetKeyframeMode(self):
        if self.keyframe_none_off_color and self.page != "color":
            return None
        return self.keyframe_mode

    def SetKeyframeMode(self, mode):
        changed = mode != self.keyframe_mode
        self.keyframe_mode = mode
        return changed  # False when set to the current value, as on Resolve


def install(monkeypatch, resolve, *modules):
    """Point ``get_resolve`` at ``resolve`` in ``cutmaster_ai.resolve`` and the given modules."""
    from cutmaster_ai import resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "get_resolve", lambda: resolve)
    # Resolve cannot write under temp folders, so the real helper redirects tmp_path into
    # ~/Documents/resolve-exports: a test must never touch that folder.
    for module in (resolve_mod, *modules):
        if hasattr(module, "resolve_safe_dir_ex"):
            monkeypatch.setattr(module, "resolve_safe_dir_ex", lambda p: (p, None))
    for module in modules:
        if hasattr(module, "get_resolve"):
            monkeypatch.setattr(module, "get_resolve", lambda: resolve)
