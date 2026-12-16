"""Fake media pool for the L2 tests: folders, clips, a pool that behaves like Resolve's.

Fakes define only the methods they implement, so ``api_has`` and the compat
fall-backs behave as on a real build.  Switches simulate Resolve's known lies:
``drop_keys`` (a metadata write that returns True and keeps nothing), ``fail_add``
(``AddSubFolder`` returning None), ``lie_delete`` (a delete that returns True and
does nothing).
"""

from __future__ import annotations

import os


class FClip:
    def __init__(self, uid, name, path="", ctype="Video", props=None, folder=None):
        self._uid, self._name = uid, name
        self.props = {
            "File Path": path,
            "Type": ctype,
            "FPS": 24.0,
            "Start TC": "01:00:00:00",
            "Sample Rate": "48000",
            "Proxy Media Path": "",
            "Online Status": "Online",
            "Synced Audio": "",
            "Transcription Status": "",
            **(props or {}),
        }
        self.metadata: dict = {}
        self.color = ""
        self.folder = folder
        self.drop_keys: set = set()
        self.ignore_color = False
        self.transcript = None
        self.calls: list = []

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetMediaId(self):
        return "media-" + self._uid

    def GetClipProperty(self, name=None):
        return dict(self.props) if name is None else self.props.get(name)

    def SetClipProperty(self, key, value):
        self.props[key] = value
        return True

    def GetMetadata(self, key=None):
        return dict(self.metadata) if key is None else self.metadata.get(key)

    def SetMetadata(self, arg, value=None):
        pairs = arg if isinstance(arg, dict) else {arg: value}
        for k, v in pairs.items():
            if k not in self.drop_keys:
                self.metadata[k] = v
        return True

    def GetClipColor(self):
        return self.color

    def SetClipColor(self, color):
        if not self.ignore_color:
            self.color = color
        return True

    def ClearClipColor(self):
        self.color = ""
        return True

    def GetParentFolder(self):
        return self.folder

    def LinkProxyMedia(self, path):
        self.props["Proxy Media Path"] = path
        return True

    def UnlinkProxyMedia(self):
        self.props["Proxy Media Path"] = ""
        return True

    def ReplaceClip(self, path):
        self.props["File Path"] = path
        return True

    def TranscribeAudio(self, *args):
        self.calls.append(("TranscribeAudio", args))
        return True

    def ClearTranscription(self, *args):
        self.calls.append(("ClearTranscription", args))
        self.props["Transcription Status"] = ""
        self.transcript = None
        return True

    def GetTranscription(self):
        return self.transcript


class FFolder:
    def __init__(self, name, uid=None, parent=None):
        self._name = name
        self._uid = uid or f"f-{name}"
        self.clips: list[FClip] = []
        self.subs: list[FFolder] = []
        self.parent = parent
        self.calls: list = []

    def add(self, sub):
        sub.parent = self
        self.subs.append(sub)
        return sub

    def put(self, clip):
        clip.folder = self
        self.clips.append(clip)
        return clip

    def GetName(self):
        return self._name

    def GetUniqueId(self):
        return self._uid

    def GetClipList(self):
        return list(self.clips)

    def GetSubFolderList(self):
        return list(self.subs)

    def GetParentFolder(self):
        return self.parent

    def GetIsFolderStale(self):
        return False

    def TranscribeAudio(self, *args):
        self.calls.append(("TranscribeAudio", args))
        return True


class FPool:
    def __init__(self, root):
        self.root = root
        self.current = root
        self.fail_add = False
        self.lie_delete = False
        self.refuse: set = set()  # base names Resolve will not import (an unreadable file)
        self.refresh_result = False
        self.calls: list = []
        self.import_forms: list = []
        self.exported: list = []
        self._n = 0

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.current

    def SetCurrentFolder(self, folder):
        self.current = folder
        return True

    def AddSubFolder(self, parent, name):
        if self.fail_add:
            return None
        self._n += 1
        new = parent.add(FFolder(name, uid=f"new-{self._n}-{name}"))
        self.current = new  # measured 21.2.1.7: AddSubFolder makes the new bin current
        return new

    def DeleteFolders(self, folders):
        self.calls.append(("DeleteFolders", folders))
        if not self.lie_delete:
            for f in folders:
                f.parent.subs.remove(f)
        if folders:
            # measured 21.2.1.7: DeleteFolders makes the deleted bin's parent current
            self.current = folders[-1].parent
        return True

    def MoveFolders(self, folders, target):
        self.calls.append(("MoveFolders", folders, target))
        for f in folders:
            f.parent.subs.remove(f)
            target.add(f)
        return True

    def DeleteClips(self, clips):
        self.calls.append(("DeleteClips", clips))
        if not self.lie_delete:
            for c in clips:
                c.folder.clips.remove(c)
        return True

    def MoveClips(self, clips, target):
        self.calls.append(("MoveClips", clips, target))
        for c in clips:
            c.folder.clips.remove(c)
            target.put(c)
        return True

    def RelinkClips(self, clips, folder_path):
        self.calls.append(("RelinkClips", clips, folder_path))
        for c in clips:
            c.props["File Path"] = os.path.join(folder_path, os.path.basename(c.props["File Path"]))
        return True

    def UnlinkClips(self, clips):
        self.calls.append(("UnlinkClips", clips))
        for c in clips:
            c.props["File Path"] = ""
            c.props["Online Status"] = "Offline"
        return True

    def ImportMedia(self, arg):
        self.import_forms.append(arg)
        items = []
        for entry in arg:
            path = entry["FilePath"] if isinstance(entry, dict) else entry
            if os.path.basename(path) in self.refuse:
                continue
            self._n += 1
            clip = FClip(f"imp-{self._n}", os.path.basename(path), path=path)
            self.current.put(clip)
            items.append(clip)
        return items

    def ExportMetadata(self, path, clips=None):
        self.exported.append((path, clips))
        names = [c.GetName() for c in (clips if clips is not None else all_clips(self.root))]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("Clip Name\n" + "\n".join(names) + "\n")
        return True

    def RefreshFolders(self):
        return self.refresh_result

    def AutoSyncAudio(self, clips, settings):
        self.calls.append(("AutoSyncAudio", clips, settings))
        for c in clips:
            c.props["Synced Audio"] = "linked"
        return True


def all_clips(folder):
    out = list(folder.clips)
    for sub in folder.subs:
        out.extend(all_clips(sub))
    return out


def sample_pool():
    """Master > Footage > Day1 (A001.mov, take.mov) and Master > Audio (A001.wav, take.mov)."""
    root = FFolder("Master", uid="root")
    footage = root.add(FFolder("Footage", uid="f-footage"))
    day1 = footage.add(FFolder("Day1", uid="f-day1"))
    audio = root.add(FFolder("Audio", uid="f-audio"))
    day1.put(FClip("c-mov", "A001.mov", "/media/day1/A001.mov", "Video"))
    day1.put(FClip("c-take1", "take.mov", "/media/day1/take.mov", "Video + Audio"))
    audio.put(FClip("c-wav", "A001.wav", "/media/audio/A001.wav", "Audio"))
    audio.put(FClip("c-take2", "take.mov", "/media/audio/take.mov", "Video"))
    return FPool(root), root, footage, day1, audio
