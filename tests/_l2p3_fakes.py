"""Fakes for the L2 Phase 3 tests: the L2 pool fakes plus the Resolve 21.1 to 21.2.1 methods.

Like ``_l2_fakes`` they define only the methods Resolve has, so ``api_has`` behaves as on a build.
Behaviours here are the ones measured on 21.2.1.7 (``api_verification.md``): ``SetSelectedClip``
makes the clip's bin current, ``Folder.Export`` exports the CURRENT bin, ``ImportFolderFromFile``
returns a bool and imports into the current bin, ``SetTranscription`` rebuilds each segment's text
from its words, ``SetMarkInOut`` keeps any range.
"""

from __future__ import annotations

import json

from _l2_fakes import FClip, FFolder, FPool, all_clips

__all__ = ["PClip", "PFolder", "PPool", "all_clips", "p3_pool"]


class Hideable:
    """``hide("Name")`` makes the fake look like a build that lacks the method (``api_has`` is False)."""

    def hide(self, *names):
        self.__dict__.setdefault("_hidden", set()).update(names)

    def __getattribute__(self, name):
        if name in object.__getattribute__(self, "__dict__").get("_hidden", ()):
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def __dir__(self):
        hidden = self.__dict__.get("_hidden", set())
        return [n for n in super().__dir__() if n not in hidden]


class PClip(Hideable, FClip):
    def __init__(self, uid, name, path="", ctype="Video", props=None, folder=None):
        super().__init__(uid, name, path, ctype, props, folder)
        self.props.setdefault("Frames", "100")
        self.props.setdefault("Start", "0")
        self.props.setdefault("End", "99")
        self.props.setdefault("Resolution", "1920x1080")
        self.props.setdefault("Category", "")
        self.third_party: dict = {}
        self.marks: dict = {}
        self.audio_mapping = json.dumps(
            {
                "embedded_audio_channels": 2,
                "linked_audio": {},
                "track_mapping": {"1": {"channel_idx": [1, 2], "mute": False, "type": "stereo"}},
            }
        )
        self.markers: dict = {}
        self.frame_result = {"success": True, "width": 1920, "height": 1080}
        self.thumb_result = {"success": True, "width": 800, "height": 600, "columns": 2, "rows": 1}
        self.classify_result = True
        self.analyze_result = True
        self.blur_result = None
        self.set_transcription_result = True

    # third-party metadata, name
    def GetThirdPartyMetadata(self, key=None):
        return dict(self.third_party) if key is None else self.third_party.get(key)

    def SetThirdPartyMetadata(self, arg, value=None):
        pairs = arg if isinstance(arg, dict) else {arg: value}
        for k, v in pairs.items():
            if k not in self.drop_keys:
                self.third_party[k] = v
        return True

    def SetName(self, name):
        self._name = name
        return bool(name)

    # marks: Resolve keeps in > out and out of range (measured 21.2.1.7)
    def GetMarkInOut(self):
        return {"video": {}, **self.marks} if not self.marks else dict(self.marks)

    def SetMarkInOut(self, a, b, kind="all"):
        # the file's own streams decide what a range can be set on (measured 21.2.1.7)
        present = [k for k in ("video", "audio") if k.capitalize() in self.props["Type"]]
        kinds = present if kind == "all" else [kind]
        if not kinds or any(k not in present for k in kinds):
            return False
        for k in kinds:
            self.marks[k] = {"in": a, "out": b}
        return True

    def ClearMarkInOut(self, kind="all"):
        for k in ("video", "audio") if kind == "all" else (kind,):
            self.marks.pop(k, None)
        return True

    def GetAudioMapping(self):
        return self.audio_mapping

    # relink variants
    def LinkFullResolutionMedia(self, path):
        if path.endswith("nomatch.mov"):
            return False
        self.props["Proxy Media Path"] = self.props["File Path"]
        self.props["File Path"] = path
        return True

    def ReplaceClipPreserveSubClip(self, path):
        self.props["File Path"] = path
        return True

    def MonitorGrowingFile(self):
        self.calls.append(("MonitorGrowingFile", ()))
        return True

    # images
    def ExportFrame(self, offset, options):
        self.calls.append(("ExportFrame", offset, dict(options)))
        res = dict(self.frame_result)
        if res.get("success") and options.get("outputType") == "file":
            with open(options["filePath"], "wb") as fh:
                fh.write(b"img")
        elif res.get("success"):
            res["data"] = "QUJD"
        return res

    def ExportThumbnails(self, frames, options):
        self.calls.append(("ExportThumbnails", list(frames), dict(options)))
        res = dict(self.thumb_result)
        if res.get("success") and options.get("outputType") == "file":
            with open(options["filePath"], "wb") as fh:
                fh.write(b"sheet")
        elif res.get("success"):
            res["data"] = "QUJD"
        return res

    # AI
    def PerformAudioClassification(self):
        if self.classify_result is True:
            self.props["Category"] = "Dialogue"
        return self.classify_result

    def ClearAudioClassification(self):
        self.props["Category"] = "Uncategorized"
        return True

    def AnalyzeForIntellisearch(self, faces, better):
        self.calls.append(("AnalyzeForIntellisearch", faces, better))
        return self.analyze_result

    def AnalyzeForSlate(self, color):
        self.calls.append(("AnalyzeForSlate", color))
        return self.analyze_result

    def RemoveMotionBlur(self, options=None):
        self.calls.append(("RemoveMotionBlur", options))
        return self.blur_result

    def GetMarkers(self):
        return dict(self.markers)

    # transcription
    def GetTranscription(self, nested=False):
        self.calls.append(("GetTranscription", nested))
        return self.transcript

    def SetTranscription(self, data):
        self.calls.append(("SetTranscription", data))
        if not self.set_transcription_result:
            return False
        segs = []
        for seg in data["segments"]:
            words = [w for w in seg["words"] if w.get("text") != "(...)"]
            segs.append(
                {
                    "start": seg.get("start") or words[0].get("start"),
                    "end": seg.get("end") or words[-1].get("end"),
                    "words": words,
                    "text": "".join(w["text"] for w in words),
                    "speaker": seg.get("speaker"),
                }
            )
        self.transcript = {"language": data.get("language", "English"), "segments": segs}
        self.props["Transcription Status"] = "Transcribed"
        return True


class PFolder(Hideable, FFolder):
    def __init__(self, name, uid=None, parent=None):
        super().__init__(name, uid, parent)
        self.pool = None
        self.export_result = True

    def SetName(self, name):
        if not name:
            return False
        self._name = name
        return True

    def Export(self, path):
        # measured 21.2.1.7: the CURRENT bin is exported, whatever bin the call is made on
        target = self.pool.current if self.pool is not None else self
        self.calls.append(("Export", path, target.GetUniqueId()))
        if not self.export_result:
            return False
        with open(path, "wb") as fh:
            fh.write(b"drb:" + target.GetUniqueId().encode())
        return True

    def ClearTranscription(self):
        self.calls.append(("ClearTranscription", ()))
        for c in all_clips(self):
            c.props["Transcription Status"] = ""
            c.transcript = None
        return True

    def PerformAudioClassification(self):
        for c in all_clips(self):
            if c.props["Type"] != "Video":
                c.props["Category"] = "Dialogue"
        return True


class PPool(Hideable, FPool):
    def __init__(self, root):
        super().__init__(root)
        self.selected: list = []
        self.import_bin_result = True
        self.imported_bins: list = []
        self.multicam_calls: list = []
        self.multicam_type = "Multicam"

    def GetSelectedClips(self):
        return list(self.selected) or None

    def SetSelectedClip(self, clip):
        self.selected = [clip]
        self.current = clip.folder  # measured 21.2.1.7
        return True

    def SetCurrentFolder(self, folder):
        if folder is not self.current:
            self.selected = []  # measured 21.2.1.7: changing the bin clears the selection
        return super().SetCurrentFolder(folder)

    def ImportFolderFromFile(self, path, source=None):
        self.imported_bins.append((path, source))
        if not self.import_bin_result:
            return False
        self._n += 1
        new = self.current.add(PFolder(f"imported-{self._n}", uid=f"imp-bin-{self._n}"))
        new.pool = self
        return True

    def CreateMulticamClip(self, clips, options):
        self.multicam_calls.append((list(clips), dict(options)))
        self._n += 1
        item = PClip(f"mc-{self._n}", options.get("name", "Multicam 1"), ctype=self.multicam_type)
        self.current.put(item)
        return [item]


class _FakeResolve:
    """Constants the way 21.2.1.7 exposes them: readable by ``getattr``, absent from ``dir``."""

    MULTICAM_ANGLE_SYNC_TIMECODE = 2.0
    MULTICAM_ANGLE_SYNC_AUDIO = 3.0
    MULTICAM_AUDIO_ADAPTIVE = 0.0
    MULTICAM_ANGLE_NAME_FILE = 4.0
    MULTICAM_DETECT_NONE = 5.0
    MARKER_BLUE = 1.0
    MARKER_RED = 5.0
    AUDIO_SYNC_IN = 2.0

    def __init__(self, extras=None):
        self._extras = extras

    def GetExtrasPackages(self):
        if self._extras is None:
            raise AttributeError("GetExtrasPackages")
        return self._extras

    def __dir__(self):
        base = ["GetExtrasPackages"] if self._extras is not None else []
        return base

    def __getattribute__(self, name):
        if name == "GetExtrasPackages" and object.__getattribute__(self, "_extras") is None:
            raise AttributeError(name)
        return object.__getattribute__(self, name)


def p3_pool():
    """``sample_pool`` rebuilt from the Phase 3 fakes: (pool, root, footage, day1, audio)."""
    root = PFolder("Master", uid="root")
    footage = root.add(PFolder("Footage", uid="f-footage"))
    day1 = footage.add(PFolder("Day1", uid="f-day1"))
    audio = root.add(PFolder("Audio", uid="f-audio"))
    day1.put(PClip("c-mov", "A001.mov", "/media/day1/A001.mov", "Video"))
    day1.put(PClip("c-take1", "take.mov", "/media/day1/take.mov", "Video + Audio"))
    audio.put(PClip("c-wav", "A001.wav", "/media/audio/A001.wav", "Audio"))
    audio.put(PClip("c-take2", "take.mov", "/media/audio/take.mov", "Video"))
    pool = PPool(root)
    for folder in (root, footage, day1, audio):
        folder.pool = pool
    return pool, root, footage, day1, audio
