"""Fake Fusion objects with modifiers, splines and keys for the L5 Phase 3 tests.

They follow what 21.2.1.7 was measured to do: ``AddModifier`` answers False for a
bad id but can leave an orphan tool behind, a fresh spline holds one key at the comp's
current time, ``SetInput(id, None, frame)`` removes a key, ``DeleteKeyFrames`` ignores
a frame with no key and the only key and does not exist on a ``PolyPath``, a plain write
to an animated input changes nothing, and an expression cleared with ``''`` reads back ``''``.
"""

from __future__ import annotations

import ast

from l5_fakes import FakeComp, FakeFusionItem, FakeInput, FakeTool

BEZIER_IDS = {"BezierSpline", "NURBSpline", "CubicSpline", "NaturalCubicSpline"}
PATH_IDS = {"PolyPath", "XYPath", "BSplinePath"}
GOOD_MODIFIERS = BEZIER_IDS | PATH_IDS | {"StyledTextFollower", "KeyStretcherMod", "PerturbPoint"}


class AnimInput(FakeInput):
    def __init__(self, tool, iid, dtype="Number", value=None, extra=None):
        super().__init__(tool, iid, dtype, value)
        self.extra = extra or {}

    def GetAttrs(self):
        return {
            "INPS_ID": self.iid,
            "INPS_DataType": self.dtype,
            "INPS_Name": self.iid,
            **self.extra,
        }

    def GetTool(self):
        return self.tool

    def SetExpression(self, expr):
        self.expression = expr

    def GetExpression(self):
        return self.expression

    def ConnectTo(self, source):
        if source is None and self.source is not None:
            if isinstance(self.source, FakeSpline) and self.source in self.tool.comp.tools:
                self.tool.comp.tools.remove(self.source)
            self.source = None
        return True

    def GetKeyFrames(self):
        spl = self.source
        if isinstance(spl, FakeSpline):
            return {i + 1: f for i, f in enumerate(sorted(spl.keys))}
        return None


class FakeOutputA:
    def __init__(self, tool, oid="Output", dtype="Image"):
        self._tool, self.oid, self.dtype = tool, oid, dtype

    def GetTool(self):
        return self._tool

    def GetAttrs(self):
        return {"OUTS_ID": self.oid, "OUTS_Name": self.oid, "OUTS_DataType": self.dtype}

    def GetConnectedInputs(self):
        comp = self._tool.comp
        found = [
            inp
            for t in comp.tools
            for inp in t.inputs.values()
            if inp.source is self._tool and t is not self._tool
        ]
        return {i + 1: inp for i, inp in enumerate(found)}


class FakeSpline(FakeTool):
    """A spline or path modifier tool owning keys ``{frame: value}``."""

    def __init__(self, reg_id, name, comp, owner_input):
        super().__init__(reg_id, name, {}, comp)
        self.owner_input = owner_input
        self.keys: dict[float, object] = {float(comp.CurrentTime): owner_input.value}
        if reg_id in PATH_IDS:
            self.DeleteKeyFrames = None  # the bridge answers None for a missing method

    def GetKeyFrames(self):
        if self.reg_id in PATH_IDS:
            return {i + 1: f for i, f in enumerate(sorted(self.keys))}
        return {f: {1: v} for f, v in sorted(self.keys.items())}

    def DeleteKeyFrames(self, frame):  # noqa: F811 - replaced by None on paths in __init__
        if float(frame) in self.keys and len(self.keys) > 1:
            del self.keys[float(frame)]

    def GetOutputList(self):
        return {1: FakeOutputA(self)}


class AnimTool(FakeTool):
    def __init__(self, reg_id, name, inputs=None, comp=None, input_extra=None):
        super().__init__(reg_id, name, {}, comp)
        for iid, (dtype, value) in (inputs or {}).items():
            self.inputs[iid] = AnimInput(self, iid, dtype, value, (input_extra or {}).get(iid))
        self.saved: dict[str, object] = {}

    # -- modifiers ----------------------------------------------------------
    def AddModifier(self, input_name, modifier_id):
        inp = self.inputs.get(input_name)
        if inp is None:
            return False
        extra = inp.extra
        if extra.get("INPID_InputControl") == "NestControl" or modifier_id not in GOOD_MODIFIERS:
            self.comp.add(modifier_id, self.comp.unique_name(modifier_id + "1"))  # the orphan
            return False
        spl = FakeSpline(modifier_id, self.comp.unique_name(self.name + input_name), self.comp, inp)
        self.comp.tools.append(spl)
        inp.source = spl
        return True

    def _spline(self, name):
        inp = self.inputs.get(name)
        return inp.source if inp is not None and isinstance(inp.source, FakeSpline) else None

    # -- values -------------------------------------------------------------
    def SetInput(self, name, value, time=None):
        spl = self._spline(name)
        if spl is not None:
            if time is None:
                return True  # a plain write to an animated input changes nothing
            if value is None:
                spl.keys.pop(float(time), None)
                return True
            if self.inputs[name].dtype == "Point" and isinstance(value, list):
                value = {1: value[0], 2: value[1], 3: 0.0}
            spl.keys[float(time)] = value
            return True
        return super().SetInput(name, value)

    def GetInput(self, name, time=None):
        spl = self._spline(name)
        if spl is not None:
            t = float(self.comp.CurrentTime if time is None else time)
            if t in spl.keys:
                return spl.keys[t]
            lo = [f for f in spl.keys if f < t]
            hi = [f for f in spl.keys if f > t]
            if not lo:
                return spl.keys[min(hi)]
            if not hi:
                return spl.keys[max(lo)]
            a, b = max(lo), min(hi)
            va, vb = spl.keys[a], spl.keys[b]
            if isinstance(va, dict):
                return {k: va[k] + (vb[k] - va[k]) * (t - a) / (b - a) for k in va}
            return va + (vb - va) * (t - a) / (b - a)
        return super().GetInput(name)

    # -- misc ---------------------------------------------------------------
    def GetOutputList(self):
        return {1: FakeOutputA(self)}

    def SaveSettings(self, path=None):
        data = {n: i.value for n, i in self.inputs.items() if i.source is None}
        if path is None:
            return {"Tools": {self.name: {"Inputs": data}}}
        with open(path, "w") as fh:
            fh.write(repr(data))
        return True

    def LoadSettings(self, path):
        with open(path) as fh:
            data = ast.literal_eval(fh.read())
        for n, v in data.items():
            if n in self.inputs:
                self.inputs[n].value = v
        return True

    def SetAttrs(self, d):
        super().SetAttrs(d)
        for k, v in d.items():
            if k.startswith("TOOLB_") and k != "TOOLB_NameSet":
                self.attrs_extra = getattr(self, "attrs_extra", {})
                self.attrs_extra[k] = v

    def GetAttrs(self):
        return {**super().GetAttrs(), **getattr(self, "attrs_extra", {})}

    def __getitem__(self, name):
        return self.inputs[name]


class AnimComp(FakeComp):
    def __init__(self):
        super().__init__()
        self.nest_extra: dict[str, dict[str, dict]] = {}
        mask = {
            "Center": ("Point", {1: 0.5, 2: 0.5, 3: 0.0}),
            "Width": ("Number", 0.5),
            "Height": ("Number", 0.5),
            "SoftEdge": ("Number", 0.0),
            "Invert": ("Number", 0.0),
        }
        self.specs.update({"RectangleMask": mask, "EllipseMask": dict(mask)})

    def add(self, reg_id, name=None, inputs=None):
        tool = AnimTool(
            reg_id,
            self.unique_name(name or reg_id + "1"),
            inputs,
            self,
            self.nest_extra.get(reg_id),
        )
        self.tools.append(tool)
        return tool

    def SetAttrs(self, d):
        self.attrs.update({k: float(v) for k, v in d.items() if k in self.attrs})

    def AddTool(self, reg_id, *args):
        self.calls.append(("AddTool", reg_id, args, self.locked))
        if self.refuse_add:
            return None
        inputs = self.specs.get(
            reg_id,
            {"Input": ("Image", None), "EffectMask": ("Mask", None), "Blend": ("Number", 1.0)},
        )
        tool = self.add(reg_id, reg_id + "1", inputs)
        self.selected = tool
        return tool


def text_comp() -> AnimComp:
    """A title comp: ``Template`` (TextPlus) -> ``MediaOut1``."""
    comp = AnimComp()
    comp.nest_extra["TextPlus"] = {
        "Softness1": {"INPID_InputControl": "NestControl", "INPI_LabelControl_NumInputs": 2},
    }
    comp.specs["TextPlus"] = {
        "StyledText": ("Text", "Hello"),
        "Size": ("Number", 0.5),
        "Center": ("Point", {1: 0.5, 2: 0.5, 3: 0.0}),
        "Softness1": ("Number", 0.0),
        "SoftnessX1": ("Number", 0.0),
        "SoftnessY1": ("Number", 0.0),
        "EffectMask": ("Mask", None),
        "Red1": ("Number", 1.0),
    }
    tpl = comp.add("TextPlus", "Template", comp.specs["TextPlus"])
    mo = comp.add("MediaOut", "MediaOut1", {"Input": ("Image", None)})
    mo.inputs["Input"].source = tpl
    return comp


class FakeEffect:
    def __init__(self, info, comp):
        self._info, self._comp = info, comp

    def GetInfo(self):
        return self._info

    def GetFusionComp(self):
        return self._comp


class EffectItem(FakeFusionItem):
    """A Fusion item that also answers ``GetFusionCompByName`` and ``GetEffects``."""

    def __init__(self, *a, effects=None, **k):
        super().__init__(*a, **k)
        self.effects = effects or {}

    def GetFusionCompByName(self, name):
        return self.comps.get(name)

    def GetEffects(self, category):
        return list(self.effects.get(category, []))
