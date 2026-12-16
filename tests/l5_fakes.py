"""Fake Fusion objects for the L5 tests (no Resolve needed).

They behave like the real bridge where it matters: an unknown input id is
silent, a wrong-typed value reads back ``None``, and a missing attribute is not
an attribute (``getattr(obj, name, None)`` is None).
"""

from __future__ import annotations

from resolve_fakes import FakeProject, FakeTimeline


class FakeOutput:
    def __init__(self, tool):
        self._tool = tool

    def GetTool(self):
        return self._tool


class FakeInput:
    def __init__(self, tool, iid, dtype="Number", value=None):
        self.tool, self.iid, self.dtype, self.value = tool, iid, dtype, value
        self.source = None  # FakeTool or None
        self.expression = ""

    def GetAttrs(self):
        return {"INPS_ID": self.iid, "INPS_DataType": self.dtype}

    def GetConnectedOutput(self):
        return FakeOutput(self.source) if self.source is not None else None

    def GetExpression(self):
        return self.expression


class FakeTool:
    def __init__(self, reg_id, name, inputs=None, comp=None):
        self.reg_id, self.name, self.comp = reg_id, name, comp
        self.inputs: dict[str, FakeInput] = {}
        for iid, (dtype, value) in (inputs or {}).items():
            self.inputs[iid] = FakeInput(self, iid, dtype, value)
        self.deleted = False
        self.set_log: list[tuple] = []
        self.pending_reads = 0  # first N GetInput calls return the previous value
        self._previous: dict[str, object] = {}

    # attrs ---------------------------------------------------------------
    def GetAttrs(self):
        return {"TOOLS_Name": self.name, "TOOLS_RegID": self.reg_id}

    def SetAttrs(self, d):
        if "TOOLS_Name" in d:
            self.name = (
                self.comp.unique_name(d["TOOLS_Name"], exclude=self)
                if self.comp
                else d["TOOLS_Name"]
            )

    # inputs --------------------------------------------------------------
    def GetInputList(self):
        return {i + 1: inp for i, inp in enumerate(self.inputs.values())}

    def GetInput(self, name, time=None):
        inp = self.inputs.get(name)
        if inp is None:
            return None
        if self.pending_reads > 0:
            self.pending_reads -= 1
            return self._previous.get(name, inp.value)
        return inp.value

    def SetInput(self, name, value, time=None):
        self.set_log.append((name, value, self.comp.locked if self.comp else False))
        inp = self.inputs.get(name)
        if inp is None:
            return None  # silent for a misspelled id
        self._previous[name] = inp.value
        ok = (
            isinstance(value, int | float)
            if inp.dtype == "Number"
            else isinstance(value, str)
            if inp.dtype in ("Text", "FuID")
            else isinstance(value, dict | list)
            if inp.dtype == "Point"
            else True
        )
        if not ok:
            inp.value = None  # a wrong type leaves the input empty
        elif inp.dtype == "Point" and isinstance(value, list):
            inp.value = {1: value[0], 2: value[1], 3: 0.0}
        elif inp.dtype == "Point":
            inp.value = {**value, 3: 0.0}
        else:
            inp.value = value
        return True

    def __getitem__(self, name):
        return self.inputs[name]

    def ConnectInput(self, name, source):
        inp = self.inputs.get(name)
        if inp is None:
            return None
        if source is None:
            inp.source = None
        elif isinstance(source, FakeOutput):
            inp.source = source._tool
        else:
            inp.source = source
        return True

    def Delete(self):
        self.deleted = True
        self.comp.tools.remove(self)

    @property
    def Output(self):
        return FakeOutput(self)


DELTA_KEYER_INPUTS = {
    "Input": ("Image", None),
    "EffectMask": ("Mask", None),
    "BackgroundRed": ("Number", 0.5),
    "BackgroundGreen": ("Number", 0.5),
    "BackgroundBlue": ("Number", 0.5),
    "Gain": ("Number", 1.0),
    "Balance": ("Number", 0.5),
    "CleanForeground": ("Number", 0.0),
    "CleanBackground": ("Number", 0.0),
    "ErodeDilate": ("Number", 0.0),
    "Blur": ("Number", 0.0),
    "SpillMethod": ("FuID", "None"),
    "SpillSuppression": ("Number", 1.0),
}


def image_inputs():
    return {"Input": ("Image", None), "EffectMask": ("Mask", None)}


class FakeComp:
    def __init__(self):
        self.tools: list[FakeTool] = []
        self.locked = False
        self.undo_depth = 0
        self.undo_log: list[str] = []
        self.calls: list[tuple] = []
        self.CurrentTime = 0
        self.render_result = True
        self.refuse_add = False
        self.autoconnect_to_selected = False
        self.selected = None
        self.attrs = {"COMPN_RenderStart": 0, "COMPN_RenderEnd": 100}
        self.specs = {"DeltaKeyer": DELTA_KEYER_INPUTS}

    def unique_name(self, name, exclude=None):
        taken = {t.name for t in self.tools if t is not exclude}
        if name not in taken:
            return name
        i = 1
        while f"{name}{i}" in taken:
            i += 1
        return f"{name}{i}"

    def add(self, reg_id, name=None, inputs=None):
        tool = FakeTool(reg_id, self.unique_name(name or reg_id + "1"), inputs, self)
        self.tools.append(tool)
        return tool

    def GetAttrs(self):
        return dict(self.attrs)

    def FindTool(self, name):
        return next((t for t in self.tools if t.name == name), None)

    def GetToolList(self):
        return {i + 1: t for i, t in enumerate(self.tools)}

    def AddTool(self, reg_id, *args):
        self.calls.append(("AddTool", reg_id, args, self.locked))
        if self.refuse_add:
            return None
        inputs = self.specs.get(
            reg_id,
            {"Input": ("Image", None), "EffectMask": ("Mask", None), "Blend": ("Number", 1.0)},
        )
        tool = self.add(reg_id, reg_id + "1", inputs)
        if (
            self.autoconnect_to_selected
            and self.selected is not None
            and args[1:3] != (False, False)
        ):
            tool.inputs["Input"].source = self.selected
        self.selected = tool
        return tool

    def SetActiveTool(self, tool=None):
        self.calls.append(("SetActiveTool", tool))
        self.selected = tool

    def StartUndo(self, name):
        self.undo_depth += 1
        self.undo_log.append("start:" + name)

    def EndUndo(self, keep):
        self.undo_depth -= 1
        self.undo_log.append("end")

    def Lock(self):
        self.locked = True

    def Unlock(self):
        self.locked = False

    def Render(self, wait=True):
        self.calls.append(("Render", wait))
        return self.render_result


class FakeFusionItem:
    """A timeline item with Fusion comps."""

    def __init__(self, uid="item1", name="Clip", comps=None, media=True, start=0, end=100):
        self._uid, self._name = uid, name
        self.comps: dict[str, FakeComp] = dict(comps or {})
        self._media = object() if media else None
        self._start, self._end = start, end

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def GetMediaPoolItem(self):
        return self._media

    def GetStart(self):
        return self._start

    def GetEnd(self):
        return self._end

    def GetDuration(self):
        return self._end - self._start

    def GetTrackTypeAndIndex(self):
        return ["video", 1]

    def GetFusionCompCount(self):
        return len(self.comps)

    def GetFusionCompNameList(self):
        return list(self.comps)

    def GetFusionCompByIndex(self, i):
        names = list(self.comps)
        return self.comps[names[i - 1]] if 1 <= i <= len(names) else None

    def AddFusionComp(self):
        comp = FakeComp()
        self.comps[f"Composition {len(self.comps) + 1}"] = comp
        return comp

    def ImportFusionComp(self, path):
        if getattr(self, "import_replaces_active", False) and self.comps:
            # Measured on 21.2.1.7: the file replaces the active comp, nothing is added.
            return next(iter(self.comps.values()))
        comp = FakeComp()
        self.comps[f"Imported {len(self.comps) + 1}"] = comp
        return comp

    def ExportFusionComp(self, path, index):
        with open(path, "w") as fh:
            fh.write("{}")
        return True

    def DeleteFusionCompByName(self, name):
        if getattr(self, "active", None) == name:
            return False  # Measured on 21.2.1.7: the active comp cannot be deleted
        return self.comps.pop(name, None) is not None

    def LoadFusionCompByName(self, name):
        return self.comps.get(name)

    def RenameFusionCompByName(self, old, new):
        if old not in self.comps:
            return False
        self.comps = {(new if k == old else k): v for k, v in self.comps.items()}
        return True


def rooted_clip_comp():
    """MediaIn1 -> Blur1 -> MediaOut1 on a clip comp."""
    comp = FakeComp()
    mi = comp.add("MediaIn", "MediaIn1")
    blur = comp.add("Blur", "Blur1", {"Input": ("Image", None), "XBlurSize": ("Number", 1.0)})
    mo = comp.add("MediaOut", "MediaOut1", {"Input": ("Image", None)})
    blur.inputs["Input"].source = mi
    mo.inputs["Input"].source = blur
    return comp


def project_with(item, timeline_name="T1"):
    tl = FakeTimeline(
        uid="tl1", name=timeline_name, tracks={"video": [[item]], "audio": [[]], "subtitle": []}
    )
    return FakeProject([tl]), tl


def patch_project(monkeypatch, project):
    """Point ``_boilerplate`` in every L5 module at ``project``."""
    from cutmaster_ai.tools import fusion, fusion_inspect

    for mod in (fusion, fusion_inspect):
        if hasattr(mod, "_boilerplate"):
            monkeypatch.setattr(mod, "_boilerplate", lambda: (None, project, None))
    try:
        from cutmaster_ai.workflows import chroma_key

        monkeypatch.setattr(chroma_key, "_boilerplate", lambda: (FakeResolveApp(), project, None))
    except ImportError:
        pass


class FakeResolveApp:
    def __init__(self):
        self.page = "edit"
        self.calls = []

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.calls.append(page)
        self.page = page
        return True
