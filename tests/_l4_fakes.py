"""Fakes for the colour and gallery lane (L4).

``FakeGraph`` models the documented 21.2.1 behaviour: after a successful
``ApplyGradeFromDRX`` the Graph the call was made on answers None to everything except another
apply.  ``OldGraph`` models a build without ``GetNodeEnabled``, ``GetNodeColor`` and
``SetNodeLabel`` (21.0).
"""

from __future__ import annotations

import os

TEMPLATE_LABELS = ["WB", "EXP", "SAT", "CURVES", "CST", "LUT"]
NODE_COLORS = [
    "Orange",
    "Apricot",
    "Yellow",
    "Lime",
    "Olive",
    "Green",
    "Teal",
    "Navy",
    "Blue",
    "Purple",
    "Violet",
    "Pink",
    "Tan",
    "Beige",
    "Brown",
    "Chocolate",
]


class GState:
    """The content of one node graph, shared by every Graph object fetched for it."""

    def __init__(self, labels=("Node 1",), drx_labels=None, drx_ok=True):
        self.labels = list(labels)
        self.luts = [""] * len(self.labels)
        self.cache = [0] * len(self.labels)
        self.enabled = [True] * len(self.labels)
        self.colors = [""] * len(self.labels)
        self.drx_labels = drx_labels
        self.drx_ok = drx_ok
        self.apply_noop = False  # a DRX that moves only the primaries: structure is unchanged
        self.on_apply = None
        self.apply_calls: list[tuple] = []
        self.reset_ok = True
        self.set_lut_accepts = lambda node, path: True
        self.lut_calls: list[tuple] = []
        self.tool_map: dict | None = None  # node index -> tool names; None: every node has one
        self.arri_ok = True
        self.arri_changes_luts = True
        self.arri_calls = 0

    def resize(self, labels):
        n = len(labels)
        self.labels = list(labels)
        self.luts = [""] * n
        self.cache = [0] * n
        self.enabled = [True] * n
        self.colors = [""] * n


class FakeGraph:
    def __init__(self, state: GState):
        self.s = state
        self.valid = True

    def _ok(self):
        return self.valid

    def GetNumNodes(self):
        return len(self.s.labels) if self.valid else None

    def GetNodeLabel(self, i):
        return self.s.labels[i - 1] if self.valid else None

    def SetNodeLabel(self, i, label):
        if not self.valid:
            return None
        self.s.labels[i - 1] = label
        return True

    def GetLUT(self, i):
        return self.s.luts[i - 1] if self.valid else None

    def SetLUT(self, i, path):
        if not self.valid:
            return None
        self.s.lut_calls.append((i, path))
        if self.s.set_lut_accepts(i, path):
            self.s.luts[i - 1] = path
            return True
        return False

    def GetNodeCacheMode(self, i):
        return self.s.cache[i - 1] if self.valid else None

    def SetNodeCacheMode(self, i, mode):
        if not self.valid:
            return None
        self.s.cache[i - 1] = mode
        return True

    def GetNodeEnabled(self, i):
        return self.s.enabled[i - 1] if self.valid else None

    def SetNodeEnabled(self, i, value):
        if not self.valid:
            return None
        self.s.enabled[i - 1] = value
        return True

    def GetNodeColor(self, i):
        return self.s.colors[i - 1] if self.valid else None

    def SetNodeColor(self, i, color):
        if not self.valid:
            return None
        if color != "" and color not in NODE_COLORS:  # Resolve is case sensitive
            return False
        self.s.colors[i - 1] = color
        return True

    def GetToolsInNode(self, i):
        if not self.valid:
            return None
        if self.s.tool_map is None:
            return ["tool"]
        return self.s.tool_map.get(i, [])

    def ApplyArriCdlLut(self):
        if not self.valid:
            return None
        self.s.arri_calls += 1
        if self.s.arri_ok and self.s.arri_changes_luts:
            self.s.luts = ["ARRI/arri.cube"] * len(self.s.labels)
        return self.s.arri_ok

    def ResetAllGrades(self):
        if not self.valid:
            return None
        if not self.s.reset_ok:
            return False
        self.s.labels = [""] * len(self.s.labels)  # the 21.2.1 stub: labels are cleared
        self.s.luts = [""] * len(self.s.labels)
        self.s.cache = [-1] * len(
            self.s.labels
        )  # measured 21.2.1.7: reset returns CACHE_AUTO_ENABLED
        return True

    def ApplyGradeFromDRX(self, *args):
        self.s.apply_calls.append(args)
        if not self.s.drx_ok:
            return False
        if self.s.on_apply:
            self.s.on_apply()
        if self.s.apply_noop:
            pass
        elif self.s.drx_labels is not None:
            self.s.resize(self.s.drx_labels)
        else:  # same structure, new LUT so a fingerprint sees a change
            self.s.luts = [args[0]] * len(self.s.labels)
        self.valid = False
        return True


class OldGraph(FakeGraph):
    """21.0: no GetNodeEnabled, GetNodeColor or SetNodeLabel."""

    GetNodeEnabled = None
    GetNodeColor = None
    SetNodeColor = None
    SetNodeLabel = None


class Version:
    def __init__(self):
        self.names = ["Version 1"]
        self.current = "Version 1"


class FakeItem:
    def __init__(self, uid, name=None, state=None, kind="clip", graph_cls=FakeGraph, cdl_api=True):
        self.uid = uid
        self.name = name or uid
        self.state = state or GState()
        self.kind = kind
        self.graph_cls = graph_cls
        self.v = Version()
        self.cdl = None
        self.set_cdl_ok = True
        self.set_cdl_calls: list[dict] = []
        self.copy_calls: list[list] = []
        self.add_version_works = True
        self.group = None
        self.layer_calls: list = []
        self.color_cache = 0
        self.fusion_cache = -1
        self.auto = None  # GetAutoColorEnabled: None, True or False
        self.auto_ok = True
        self.export_calls: list[tuple] = []
        self.export_ok = True
        self.export_zeros = False  # a stale buffer: 17-point data in a 33-point file
        self.start, self.end = 0, 100
        if not cdl_api:
            self.GetCDL = None

    def GetStart(self):
        return self.start

    def GetEnd(self):
        return self.end

    # cache getters and setters: Resolve 21.2.1.7 uses ints, and refuses bools and strings
    def GetIsColorOutputCacheEnabled(self):
        return self.color_cache

    def GetIsFusionOutputCacheEnabled(self):
        return self.fusion_cache

    def SetColorOutputCache(self, value):
        if isinstance(value, bool) or value not in (0, 1):
            return False
        self.color_cache = int(value)
        return True

    def SetFusionOutputCache(self, value):
        if isinstance(value, bool | str) or value not in (-1, 0, 1):
            return False
        self.fusion_cache = int(value)
        return True

    def ApplyAutoColor(self):
        if self.auto_ok:
            self.auto = True
        return self.auto_ok

    def GetAutoColorEnabled(self):
        return self.auto

    def SetAutoColorEnabled(self, enabled):
        if self.auto is None:
            return False
        self.auto = bool(enabled)
        return True

    def ClearAutoColor(self):
        self.auto = None
        return True

    def ResetAllNodeColors(self):
        self.state.colors = [""] * len(self.state.colors)
        return True

    def ExportLUT(self, kind, path):
        self.export_calls.append((kind, path))
        if not self.export_ok:
            return False
        if kind == 4.0:  # Panasonic VLUT: Resolve writes <stem>.vlt
            target, body = os.path.splitext(path)[0] + ".vlt", "vlut"
        else:
            size = {1.0: 17, 2.0: 33, 3.0: 65}[kind]
            target = path if path.lower().endswith(".cube") else path + ".cube"
            last = size - 1
            rows = "\n".join(
                "0 0 0"
                if self.export_zeros
                else f"{i % size / last:.6f} {i // size % size / last:.6f} {i // size**2 / last:.6f}"
                for i in range(size**3)
            )
            body = f"LUT_3D_SIZE {size}\n{rows}\n"
        with open(target, "w") as fh:
            fh.write(body)
        return True

    def RemoveFromColorGroup(self):
        self.group = None
        return True

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.name

    def GetMediaPoolItem(self):
        return object() if self.kind == "clip" else None

    def GetNodeGraph(self, layer=None):
        self.layer_calls.append(layer)
        if isinstance(layer, bool) or layer is None or layer < 1:
            return False
        if self.kind != "clip":
            return None
        return self.graph_cls(self.state)

    def SetCDL(self, d):
        self.set_cdl_calls.append(dict(d))
        if self.set_cdl_ok:
            self.cdl = dict(d)
        return self.set_cdl_ok

    def GetCDL(self, node):
        if self.cdl is None:
            return None
        return {
            "NodeIndex": int(node),
            "Slope": self.cdl["Slope"],
            "Offset": self.cdl["Offset"],
            "Power": self.cdl["Power"],
            "Saturation": float(self.cdl["Saturation"]),
        }

    def AddVersion(self, name, kind):
        if not self.add_version_works:
            return False
        self.v.names.append(name)
        self.v.current = name
        return True

    def GetCurrentVersion(self):
        return {"versionName": self.v.current, "versionType": 0}

    def CopyGrades(self, targets):
        self.copy_calls.append(list(targets))
        return True

    def GetColorGroup(self):
        return self.group


class FakeTimeline:
    def __init__(self, items=(), uid="tl-1", name="Timeline 1"):
        self.items = list(items)
        self.uid = uid
        self.name = name
        self.tl_state = GState(("Node 1",))
        self.still_album = None
        self.grab_ok = True

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.name

    def GetTrackCount(self, kind):
        return 1 if kind == "video" else 0

    def GetItemListInTrack(self, kind, idx):
        return list(self.items) if (kind, idx) == ("video", 1) else []

    def GetNodeGraph(self, layer=None):
        return FakeGraph(self.tl_state)

    def GetCurrentTimecode(self):
        return "01:00:00:00"

    def GrabStill(self):
        if not self.grab_ok:
            return None
        if self.still_album is not None:
            return self.still_album.add("", front=True)  # sorted in by clip, not appended
        return object()

    def GrabAllStills(self, source):
        if not self.grab_ok or self.still_album is None:
            return False
        return [self.still_album.add("", front=True) for _ in self.items]


class FakeResolve:
    CACHE_AUTO_ENABLED = -1
    CACHE_DISABLED = 0
    CACHE_ENABLED = 1
    KEYFRAME_MODE_ALL = 0
    KEYFRAME_MODE_COLOR = 1
    KEYFRAME_MODE_SIZING = 2
    EXPORT_LUT_17PTCUBE = 1.0
    EXPORT_LUT_33PTCUBE = 2.0
    EXPORT_LUT_65PTCUBE = 3.0
    EXPORT_LUT_PANASONICVLUT = 4.0

    def __init__(self, page="edit"):
        self.page = page

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.page = page
        return True

    def GetVersionString(self):
        return "21.2.1.7"


class FakeGroup:
    def __init__(self, name, items=()):
        self.name = name
        self.items = list(items)
        self.pre = FakeGraph(GState(("Pre 1",)))
        self.post = FakeGraph(GState(("Post 1",)))
        self.pre_state = self.pre.s
        self.post_state = self.post.s
        self.taken: set[str] = set()  # names SetName refuses (Resolve refuses a duplicate)

    def GetName(self):
        return self.name

    def SetName(self, name):
        if name in self.taken:
            return False
        self.name = name
        return True

    def GetClipsInTimeline(self, tl=None):
        self.last_timeline = tl
        return list(self.items)

    def GetPreClipNodeGraph(self):
        return FakeGraph(self.pre_state)

    def GetPostClipNodeGraph(self):
        return FakeGraph(self.post_state)


class FakeStill:
    def __init__(self, label=""):
        self.label = label


class FakeAlbum:
    def __init__(self, name="Stills 1", labels=()):
        self.name = name
        self.stills = [FakeStill(lbl) for lbl in labels]
        self.export_writes = True
        self.export_result = True
        self.exports: list[tuple] = []
        self.import_ok_paths = None  # None: import every path
        self.sidecar = False  # Resolve writes a .drx next to every image format

    def add(self, label="s", front=False):
        still = FakeStill(label)
        self.stills.insert(0, still) if front else self.stills.append(still)
        return still

    def GetStills(self):
        return list(self.stills)

    def GetLabel(self, still):
        return still.label

    def SetLabel(self, still, label):
        still.label = label
        return True

    def DeleteStills(self, stills):
        self.stills = [s for s in self.stills if s not in stills]
        return True

    def ImportStills(self, paths):
        ok = [p for p in paths if self.import_ok_paths is None or p in self.import_ok_paths]
        for p in ok:
            self.add(p)
        return bool(ok)

    def ExportStills(self, stills, folder, prefix, fmt):
        import os

        self.exports.append((list(stills), folder, prefix, fmt))
        if not self.export_writes:
            return False
        for i, _ in enumerate(stills):
            with open(os.path.join(folder, f"{prefix}_{i}.{fmt}"), "wb") as fh:
                fh.write(b"x")
            if self.sidecar and fmt != "drx":
                with open(os.path.join(folder, f"{prefix}_{i}.drx"), "wb") as fh:
                    fh.write(b"x")
        return self.export_result


class FakeGallery:
    def __init__(self, albums, power=()):
        self.albums = list(albums)
        self.power = list(power)
        self.current = self.albums[0] if self.albums else None
        self.set_current_works = True
        self.create_works = True
        self.rename_works = True
        self.page_owner = None  # a FakeResolve whose page SetCurrentStillAlbum moves

    def GetAlbumName(self, album):
        return album.name

    def GetGalleryStillAlbums(self):
        return list(self.albums)

    def GetGalleryPowerGradeAlbums(self):
        return list(self.power)

    def GetCurrentStillAlbum(self):
        return self.current

    def SetCurrentStillAlbum(self, album):
        if self.page_owner is not None:  # measured 21.2.1.7: Resolve moves to the Color page
            self.page_owner.page = "color"
        if self.set_current_works:
            self.current = album
        return True

    def CreateGalleryStillAlbum(self):
        if not self.create_works:
            return None
        album = FakeAlbum(f"Stills {len(self.albums) + 1}")
        self.albums.append(album)
        self.current = album  # measured 21.2.1.7: the new album becomes current
        return album

    def CreateGalleryPowerGradeAlbum(self):
        if not self.create_works:
            return None
        album = FakeAlbum(f"PowerGrade {len(self.power) + 1}")
        self.power.append(album)
        return album

    def SetAlbumName(self, album, name):
        if self.rename_works:
            album.name = name
        return True


class FakeProject:
    def __init__(self, timeline=None, settings=None):
        self.tl = timeline
        self.settings = {"nodeStackLayers": "1", **(settings or {})}
        self.groups: list[FakeGroup] = []
        self.gallery = None
        self.refresh_calls = 0
        self.refresh_ok = True
        self.add_group_works = True

    def GetCurrentTimeline(self):
        return self.tl

    def GetSettings(self):
        return dict(self.settings)

    def SetSettings(self, mapping):
        self.settings.update(mapping)
        return True

    def GetColorGroupsList(self):
        return list(self.groups)

    def AddColorGroup(self, name):
        if not self.add_group_works:
            return None
        g = FakeGroup(name)
        self.groups.append(g)
        return g

    def DeleteColorGroup(self, group):
        self.groups = [g for g in self.groups if g is not group]
        return True

    def GetGallery(self):
        return self.gallery

    def RefreshLUTList(self):
        self.refresh_calls += 1
        return self.refresh_ok

    def GetTimelineCount(self):
        return 1 if self.tl else 0

    def GetTimelineByIndex(self, i):
        return self.tl
