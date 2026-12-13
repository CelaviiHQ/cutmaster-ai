"""Fusion tools — composition lifecycle and node graph.

Rules every mutating tool here follows:

* Structural edits (``AddTool``, ``ConnectInput``) may sit inside ``comp.Lock()``.
  Value writes and keyframes never do: a locked write reads back correctly and is
  ignored at render (Resolve 19.1 to 21.0 measured upstream).
* One call is one undo step (``StartUndo`` / ``EndUndo`` in ``try/finally``).
* Fusion objects return ``None`` for an unknown attribute instead of raising, so
  they are probed with ``callable(getattr(obj, name, None))``, never ``hasattr``
  or ``dir()``. A misspelled input id, a wrong value type or an invalid FuID
  raise nothing either; the readback is the only error channel.
* From 21.2.1 Fusion calls are deferred while a save transaction is running, so
  a readback that differs is read again a few times before it counts.

The helpers below (``resolve_comp``, ``tools_iter``, ``write_input``, ...) are
shared with ``fusion_inspect.py``, ``fusion_anim.py`` and
``workflows/chroma_key.py``.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager

from ..addressing import resolve_item, resolve_timeline
from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..readback import verify_by_readback
from ..resolve import _boilerplate, _ser, get_resolve
from ..utils.paths import confine_output_path
from .scripting import CodeExecutionDisabled, code_execution_enabled

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Tool ids that can start a graph.
INPUT_TOOL_IDS: frozenset[str] = frozenset(
    {"MediaIn", "Background", "FastNoise", "PlasmaNoise", "Text", "TextPlus", "Loader"}
)
OUTPUT_TOOL_IDS: frozenset[str] = frozenset({"MediaOut", "Saver"})

#: Inputs that hold Lua which Resolve runs around rendering (Settings tab).
SCRIPT_INPUT_IDS: frozenset[str] = frozenset(
    {"framerenderscript", "startrenderscript", "endrenderscript"}
)

#: Re-reads of a value that did not match at once, and the pause between them
#: (21.2.1 defers Fusion calls during a save; three reads of 0.4 s stay under 2 s).
READBACK_RETRIES = 3
READBACK_INTERVAL = 0.4

_NON_VALUE_TYPES = {"Image", "Mask", "Gradient", "Polyline", "LookUpTable"}


# ---------------------------------------------------------------------------
# Fusion object helpers
# ---------------------------------------------------------------------------


def attrs_of(obj) -> dict:
    """``obj.GetAttrs()`` as a dict, ``{}`` when the object has none."""
    fn = getattr(obj, "GetAttrs", None)
    if not callable(fn):
        return {}
    try:
        return fn() or {}
    except Exception:
        return {}


def tools_iter(comp) -> Iterator:
    """The tools of ``comp.GetToolList()``, in order (Resolve keys the dict 1..N)."""
    tools = comp.GetToolList() or {}
    if isinstance(tools, dict):
        for k in sorted(tools, key=lambda x: (not isinstance(x, int), x)):
            yield tools[k]
    else:
        yield from tools


def tool_name(tool) -> str:
    attrs = attrs_of(tool)
    return str(attrs.get("TOOLS_Name") or attrs.get("TOOLS_RegID") or "?")


def tool_id(tool) -> str:
    return str(attrs_of(tool).get("TOOLS_RegID") or "?")


def tool_summary(tool) -> dict:
    """Name, id and whether the tool is a graph source or output."""
    attrs = attrs_of(tool)
    tid = attrs.get("TOOLS_RegID", attrs.get("TOOLS_Name", "?"))
    return {
        "name": attrs.get("TOOLS_Name", tid),
        "id": tid,
        "is_input": tid in INPUT_TOOL_IDS,
        "is_output": tid in OUTPUT_TOOL_IDS,
    }


def inputs_of(tool) -> dict:
    """``{input id: input}`` for a tool (``GetInputList`` is keyed 1..N, not by id)."""
    fn = getattr(tool, "GetInputList", None)
    raw = (fn() if callable(fn) else None) or {}
    values = raw.values() if isinstance(raw, dict) else raw
    out: dict = {}
    for inp in values:
        iid = attrs_of(inp).get("INPS_ID")
        if iid:
            out[str(iid)] = inp
    return out


def outputs_of(tool) -> dict:
    fn = getattr(tool, "GetOutputList", None)
    raw = (fn() if callable(fn) else None) or {}
    values = raw.values() if isinstance(raw, dict) else raw
    out: dict = {}
    for outp in values:
        oid = attrs_of(outp).get("OUTS_ID") or attrs_of(outp).get("INPS_ID")
        if oid:
            out[str(oid)] = outp
    return out


def connected_tool(inp):
    """The tool owning the output connected to ``inp``, or None."""
    fn = getattr(inp, "GetConnectedOutput", None)
    conn = fn() if callable(fn) else None
    if not conn:
        return None
    gt = getattr(conn, "GetTool", None)
    return gt() if callable(gt) else None


def find_tool(comp, name: str):
    tool = comp.FindTool(name)
    if not tool:
        raise AddressNotFound(f"Tool '{name}' not found in the composition.", unresolved=[name])
    return tool


@contextmanager
def undo_group(comp, name: str):
    """One undo step around a mutating call; the group always closes."""
    comp.StartUndo(name)
    try:
        yield
    finally:
        comp.EndUndo(True)


# ---------------------------------------------------------------------------
# Addressing
# ---------------------------------------------------------------------------


def timeline_for(project, timeline: str = ""):
    if timeline:
        return resolve_timeline(project, timeline)
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")
    return tl


def locate_item(
    project,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    *,
    timeline_item_id: str = "",
    timeline: str = "",
):
    """The timeline item named by ``timeline_item_id``, else by track and 1-based position."""
    tl = timeline_for(project, timeline)
    if timeline_item_id:
        return resolve_item(tl, timeline_item_id)
    return resolve_item(tl, (track_type, track_index, item_index))


def _page_comp():
    """The comp open on the Fusion page, ``Fusion.GetCurrentComp()``."""
    resolve = get_resolve()
    fu = resolve.Fusion() if resolve else None
    comp = fu.GetCurrentComp() if fu else None
    if not comp:
        raise AddressNotFound(
            "No composition is open on the Fusion page: open the Fusion page on a clip first "
            "(or address the comp through its timeline item)."
        )
    return comp


def _effect_comp(item, effect_index: int, effect_id: str):
    """The comp of one Fusion effect on ``item`` (``GetEffects("fusion")``, 1-based)."""
    _requires_method(item, "GetEffects", "21.1.2")
    effects = list(item.GetEffects("fusion") or [])
    listing = []
    for i, eff in enumerate(effects, start=1):
        info = (eff.GetInfo() or {}) if callable(getattr(eff, "GetInfo", None)) else {}
        listing.append({"index": i, "name": info.get("name"), "id": info.get("id")})
    label = item.GetName()
    if not effects:
        raise AddressNotFound(
            f"Item '{label}' has no Fusion effects (GetEffects('fusion') is empty)."
        )
    if effect_id:
        picked = [i for i, row in enumerate(listing) if row["id"] == effect_id]
        if not picked:
            raise AddressNotFound(
                f"No Fusion effect with id '{effect_id}' on '{label}'. Effects: {listing}",
                unresolved=[effect_id],
            )
        pos = picked[0]
    elif effect_index:
        if not 1 <= effect_index <= len(effects):
            raise AddressNotFound(
                f"effect_index {effect_index} out of range (1..{len(effects)}) on '{label}'. "
                f"Effects: {listing}"
            )
        pos = effect_index - 1
    elif len(effects) == 1:
        pos = 0
    else:
        raise AddressNotFound(
            f"'{label}' has {len(effects)} Fusion effects: pass effect_index. Effects: {listing}"
        )
    comp = effects[pos].GetFusionComp()
    if comp is None:
        raise AddressNotFound(
            f"Effect {listing[pos]} on '{label}' has no Fusion comp (GetFusionComp() is None: "
            "not a Fusion effect)."
        )
    return comp


def resolve_comp(
    project,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    comp_index: int = 1,
    *,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
    effect_id: str = "",
):
    """``(item, comp)``; raises when the item has no comps or the index is out of range.

    ``scope`` is ``"item"`` (a comp of the timeline item, by ``comp_index`` or
    ``comp_name``), ``"page"`` (the comp open on the Fusion page; ``item`` is None)
    or ``"effect"`` (the comp of the item's Fusion effect ``effect_index`` /
    ``effect_id``, 21.1.2+).
    """
    scope = (scope or "item").strip().lower()
    if scope not in ("item", "page", "effect"):
        raise InvalidAddress(f"scope '{scope}' is not one of 'item', 'page', 'effect'.")
    if scope == "page":
        return None, _page_comp()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    if scope == "effect":
        return item, _effect_comp(item, effect_index, effect_id)
    count = int(item.GetFusionCompCount() or 0)
    if count <= 0:
        raise AddressNotFound(f"Item '{item.GetName()}' has no Fusion comps.")
    if comp_name:
        names = list(item.GetFusionCompNameList() or [])
        if comp_name not in names:
            raise AddressNotFound(
                f"No Fusion comp named '{comp_name}' on '{item.GetName()}' (has: {names}).",
                unresolved=[comp_name],
            )
        comp = item.GetFusionCompByName(comp_name)
        if comp is None:
            raise AddressNotFound(f"Comp '{comp_name}' on '{item.GetName()}' could not be loaded.")
        return item, comp
    if comp_index < 1 or comp_index > count:
        raise AddressNotFound(
            f"comp_index {comp_index} out of range (1..{count}) on '{item.GetName()}'."
        )
    comp = item.GetFusionCompByIndex(comp_index)
    if comp is None:
        raise AddressNotFound(
            f"Comp at index {comp_index} on '{item.GetName()}' could not be loaded."
        )
    return item, comp


# ---------------------------------------------------------------------------
# Structural check: is MediaOut fed from a source?
# ---------------------------------------------------------------------------


def _upstream_roots(tool, seen: set[str]) -> set[str]:
    """Ids of the source tools reachable by walking ``tool``'s connected inputs upstream."""
    name = tool_name(tool)
    if name in seen:
        return set()
    seen.add(name)
    roots: set[str] = set()
    for inp in inputs_of(tool).values():
        owner = connected_tool(inp)
        if owner is None:
            continue
        oid = tool_id(owner)
        if oid in INPUT_TOOL_IDS:
            roots.add(oid)
        roots |= _upstream_roots(owner, seen)
    return roots


def render_safety(comp, item=None) -> dict:
    """``{"safe", "reasons", "tool_count"}``: structural reasons a render would fail.

    Walks upstream from every output tool to a source. A comp on a media clip must
    descend from ``MediaIn``; a title or generator comp may start at ``TextPlus`` or
    ``Background``.
    """
    tools = list(tools_iter(comp))
    summaries = [tool_summary(t) for t in tools]
    reasons: list[str] = []
    if not tools:
        reasons.append("Comp has no tools.")
    if not any(s["is_input"] for s in summaries):
        reasons.append("Comp has no input tools (MediaIn / Background / etc.).")
    outputs = [t for t, s in zip(tools, summaries, strict=True) if s["is_output"]]
    if not outputs:
        reasons.append("Comp has no output tools (MediaOut / Saver).")
    clip_comp = False
    if item is not None:
        gm = getattr(item, "GetMediaPoolItem", None)
        clip_comp = bool(callable(gm) and gm())
    for out in outputs:
        roots = _upstream_roots(out, set())
        label = tool_name(out)
        if not roots:
            reasons.append(f"Output tool '{label}' has no connected path from a source.")
        elif clip_comp and "MediaIn" not in roots:
            reasons.append(
                f"Output tool '{label}' on a media clip does not descend from MediaIn "
                f"(sources reached: {sorted(roots)})."
            )
    return {"safe": not reasons, "reasons": reasons, "tool_count": len(tools)}


# ---------------------------------------------------------------------------
# Typed input writes with readback
# ---------------------------------------------------------------------------

_SCRIPT_NOTE = (
    "This input holds Lua that Resolve runs when the comp renders; Resolve's own "
    "'Automatic scripted actions' preference (Preferences > System > General) decides "
    "whether embedded scripts run."
)

_EMBEDDED_BODY = re.compile(
    r"\b(FrameRenderScript|StartRenderScript|EndRenderScript)\b\s*=\s*Input\s*\{(.{0,4000}?)\}",
    re.S,
)
_VALUE = re.compile(r'Value\s*=\s*"((?:[^"\\]|\\.)*)"')


def scan_embedded_scripts(text: str) -> list[str]:
    """Ids of the render-script inputs that carry a non-empty value in ``.comp`` / ``.setting`` text.

    A text scan: lint, not a sandbox.
    """
    found: list[str] = []
    for m in _EMBEDDED_BODY.finditer(text):
        v = _VALUE.search(m.group(2))
        if v and v.group(1).strip() and m.group(1) not in found:
            found.append(m.group(1))
    return found


def check_script_input(input_name: str) -> str | None:
    """Gate a write to a Lua-carrying input; returns the docstring note when allowed."""
    if input_name.lower() not in SCRIPT_INPUT_IDS:
        return None
    if not code_execution_enabled():
        raise CodeExecutionDisabled(
            f"Writing '{input_name}' is refused: it holds Lua that Resolve runs when the "
            "comp renders and code execution is disabled."
        )
    return _SCRIPT_NOTE


def require_input(tool, input_name: str) -> dict:
    """``inputs_of(tool)`` after checking ``input_name`` is one of them (Fusion says nothing otherwise)."""
    ids = inputs_of(tool)
    if ids and input_name not in ids:
        near = difflib.get_close_matches(input_name, list(ids), n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(near)}?" if near else ""
        raise AddressNotFound(
            f"Tool '{tool_name(tool)}' has no input '{input_name}'.{hint}", unresolved=[input_name]
        )
    return ids


def _finite(raw: str) -> float:
    try:
        v = float(str(raw).strip())
    except ValueError:
        raise InvalidAddress(f"'{raw}' is not a number.") from None
    if not math.isfinite(v):
        raise InvalidAddress(f"'{raw}' is not a finite number.")
    return v


def _parse_point(raw) -> dict:
    val = raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
        except ValueError:
            val = [p for p in raw.replace(";", ",").split(",") if p.strip()]
    if isinstance(val, dict):
        try:
            x, y = val.get(1, val.get("1")), val.get(2, val.get("2"))
        except AttributeError:
            x = y = None
    elif isinstance(val, list | tuple) and len(val) >= 2:
        x, y = val[0], val[1]
    else:
        x = y = None
    if x is None or y is None:
        raise InvalidAddress(f'\'{raw}\' is not a point: use [x, y] or {{"1": x, "2": y}}.')
    return {1: _finite(x), 2: _finite(y)}


def parse_value(raw, data_type: str | None, current=None):
    """Convert the string ``raw`` to the type the input holds (not guessed from the string)."""
    if not isinstance(raw, str):
        raw = str(raw)
    if data_type == "Number":
        return _finite(raw)
    if data_type in ("Text", "FuID"):
        return raw
    if data_type == "Point":
        return _parse_point(raw)
    if data_type in _NON_VALUE_TYPES or data_type in ("Image", "Mask"):
        raise ResolveError(
            f"Inputs of type {data_type} cannot be written from a string.",
            code="UNSUPPORTED_INPUT_TYPE",
            category="unsupported",
        )
    if data_type:
        raise ResolveError(
            f"Inputs of type {data_type} are not written by this tool.",
            code="UNSUPPORTED_INPUT_TYPE",
            category="unsupported",
        )
    # Type unknown: follow the type the input holds now.
    if isinstance(current, int | float) and not isinstance(current, bool):
        return _finite(raw)
    return raw


def _close(a, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6)
    except (TypeError, ValueError):
        return False


def values_match(expected, actual) -> bool | None:
    """Comparison used by input readback (numbers within float32 noise; points by x, y)."""
    if actual is None:
        return None
    if isinstance(expected, dict):
        if not isinstance(actual, dict | list | tuple):
            return False
        get = actual.get if isinstance(actual, dict) else (lambda k, d=None: _seq(actual, k, d))
        return all(_close(expected[k], get(k, get(str(k)))) for k in expected)
    if isinstance(expected, int | float) and not isinstance(expected, bool):
        return _close(expected, actual)
    return expected == actual


def _seq(seq, key, default=None):
    try:
        return seq[int(key) - 1]
    except (IndexError, ValueError, TypeError):
        return default


def input_value(tool, input_name: str):
    fn = getattr(tool, "GetInput", None)
    return fn(input_name) if callable(fn) else None


def confirm_write(write, read, expected, compare=values_match) -> dict:
    """``write`` then read back; a mismatch is read again before it counts.

    Returns ``{requested, readback, verified, deferred}``. ``verified`` is a bool
    (None, no evidence, counts as False). ``deferred`` is True when a later read
    matched and the first did not.
    """
    first = verify_by_readback(write, read, expected, compare=compare)
    if first["verified"] is True:
        return {
            "requested": expected,
            "readback": first["readback"],
            "verified": True,
            "deferred": False,
        }
    again = verify_by_readback(
        None,
        read,
        expected,
        compare=compare,
        retries=READBACK_RETRIES,
        interval=READBACK_INTERVAL,
    )
    ok = again["verified"] is True
    return {
        "requested": expected,
        "readback": again["readback"],
        "verified": ok,
        "deferred": ok,
    }


def write_input(tool, input_name: str, raw_value) -> dict:
    """Write one input from a string and read it back. Never under ``comp.Lock()``.

    Raises for an unknown input id, an unsupported type, an input that is animated,
    and a Lua-carrying input while code execution is disabled. A write that does
    not read back returns ``verified: false`` naming the id and the type found.
    """
    note = check_script_input(input_name)
    ids = require_input(tool, input_name)
    inp = ids.get(input_name)
    data_type = attrs_of(inp).get("INPS_DataType") if inp is not None else None
    value = parse_value(raw_value, data_type, input_value(tool, input_name))
    if inp is not None:
        expr = getattr(inp, "GetExpression", None)
        if connected_tool(inp) is not None or (callable(expr) and expr()):
            raise ResolveError(
                f"Input '{input_name}' on '{tool_name(tool)}' is animated (a modifier or "
                "expression is connected); a plain write would not change it. Disconnect it "
                "or key it instead.",
                code="INPUT_ANIMATED",
                category="refused",
            )
    result = confirm_write(
        lambda: tool.SetInput(input_name, value),
        lambda: input_value(tool, input_name),
        value,
    )
    result.update(
        {
            "tool": tool_name(tool),
            "input": input_name,
            "data_type": data_type,
            "animated": False,
        }
    )
    if not result["verified"]:
        result["warning"] = (
            f"'{input_name}' ({data_type or 'type unknown'}) did not read back as written; "
            "a wrong type, an invalid FuID or a misspelled id is silent in Fusion."
        )
    if note:
        result["note"] = note
    return result


# ---------------------------------------------------------------------------
# Fusion composition lifecycle
# ---------------------------------------------------------------------------


def _comp_names(item) -> list[str]:
    return list(item.GetFusionCompNameList() or [])


def _lifecycle_result(item, name: str | None, **extra) -> dict:
    names = _comp_names(item)
    index = names.index(name) + 1 if name in names else None
    return {"comp_index": index, "comp_name": name, "comp_count": len(names), **extra}


@mcp.tool
@safe_resolve_call
def cutmaster_get_fusion_comp_count(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get the number of Fusion compositions on a timeline item.

    Address the item by ``timeline_item_id`` (preferred), or by ``track_type`` /
    ``track_index`` (1-based) / ``item_index`` (1-based).

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    count = item.GetFusionCompCount() or 0
    names = item.GetFusionCompNameList() or []
    return json.dumps({"count": count, "names": names}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_add_fusion_comp(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add a new Fusion composition to a timeline item.

    Returns ``{comp_index, comp_name, comp_count, rooted, reasons}``. A new comp
    whose MediaOut has no path from a source can fail the render job, so
    ``rooted`` says whether it is fed. Resolve before 20.0 could return the wrong
    comp object; the comp is identified by name here.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    before = _comp_names(item)
    comp = item.AddFusionComp()
    if not comp:
        raise WriteNotApplied(f"AddFusionComp returned nothing for '{item.GetName()}'.")
    after = _comp_names(item)
    added = [n for n in after if n not in before] or after[-1:]
    name = added[0] if added else None
    checked = None
    if name in after:
        loaded = item.GetFusionCompByIndex(after.index(name) + 1)
        checked = render_safety(loaded, item) if loaded else None
    return json.dumps(
        _lifecycle_result(
            item,
            name,
            rooted=None if checked is None else checked["safe"],
            reasons=[] if checked is None else checked["reasons"],
        ),
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_import_fusion_comp(
    path: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Import a Fusion composition from a .comp file.

    On an item that already has a composition, Resolve 21.2.1.7 puts the file's
    tools into the item's active composition, replacing what it held, and adds no
    new comp (``replaced_active_comp: true``); the stub says it adds one. Only an
    item with no composition gets a new one.

    A comp file can carry Lua that Resolve runs when it renders (the
    ``FrameRenderScript``, ``StartRenderScript`` and ``EndRenderScript`` inputs).
    The file is scanned for those first: with ``CUTMASTER_DISABLE_CODE_EXECUTION``
    set an import that has them is refused; otherwise they are listed in
    ``embedded_scripts``. The scan is a text check, not a sandbox, and Resolve's
    "Automatic scripted actions" preference decides whether they run. An imported
    comp renders black on Resolve 19.x (it renders from a disk cache); 21 renders
    it live.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        path: Path to the .comp file.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            embedded = scan_embedded_scripts(fh.read())
    except OSError as exc:
        raise InvalidAddress(f"Cannot read '{path}': {exc}") from exc
    if embedded and not code_execution_enabled():
        raise CodeExecutionDisabled(
            f"'{path}' carries Lua in {embedded}; import refused while code execution is disabled."
        )
    before = _comp_names(item)
    comp = item.ImportFusionComp(path)
    if not comp:
        raise WriteNotApplied(f"ImportFusionComp returned nothing for '{path}'.")
    after = _comp_names(item)
    added = [n for n in after if n not in before]
    extra: dict = {}
    if added:
        name = added[0]
    else:
        # Measured on 21.2.1.7: with a comp already on the item, the file replaces the
        # contents of the item's active composition and no new comp is created.
        name = None
        extra = {
            "replaced_active_comp": True,
            "note": "The item already had a composition: its active composition now holds "
            "the imported file's tools and nothing was added.",
        }
    return json.dumps(
        _lifecycle_result(item, name, imported_from=path, embedded_scripts=embedded, **extra),
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_export_fusion_comp(
    path: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Export a Fusion composition to a .comp file.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        path: Output file path.
        comp_index: 1-based composition index.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    names = _comp_names(item)
    out = confine_output_path(path)
    if not item.ExportFusionComp(out, comp_index):
        raise WriteNotApplied(f"ExportFusionComp failed for comp {comp_index} to '{out}'.")
    name = names[comp_index - 1] if 0 < comp_index <= len(names) else None
    return json.dumps(_lifecycle_result(item, name, exported_to=out), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_fusion_comp(
    comp_name: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Delete a Fusion composition by name. Destructive: the comp's nodes are lost.

    The item's active composition cannot be deleted (Resolve returns False): load
    another composition first with ``cutmaster_load_fusion_comp``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        comp_name: Name of the composition to delete.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    if comp_name not in _comp_names(item):
        raise AddressNotFound(f"No Fusion comp named '{comp_name}'.", unresolved=[comp_name])
    deleted = item.DeleteFusionCompByName(comp_name)
    if comp_name in _comp_names(item):
        raise WriteNotApplied(
            f"Fusion comp '{comp_name}' is still present after DeleteFusionCompByName "
            f"(returned {deleted!r}). Resolve 21.2.1.7 refuses to delete the item's active "
            "composition: load another one first with cutmaster_load_fusion_comp."
        )
    return json.dumps(_lifecycle_result(item, None, deleted=comp_name), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_load_fusion_comp(
    comp_name: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Load the named composition as the item's active composition.

    The reply names the comp that is now active and its 1-based index.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        comp_name: Name of the composition to load.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    if comp_name not in _comp_names(item):
        raise AddressNotFound(f"No Fusion comp named '{comp_name}'.", unresolved=[comp_name])
    if not item.LoadFusionCompByName(comp_name):
        raise WriteNotApplied(f"LoadFusionCompByName('{comp_name}') returned nothing.")
    return json.dumps(_lifecycle_result(item, comp_name, active=comp_name), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_rename_fusion_comp(
    old_name: str,
    new_name: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Rename a Fusion composition.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        old_name: Current composition name.
        new_name: New composition name.
    """
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    if old_name not in _comp_names(item):
        raise AddressNotFound(f"No Fusion comp named '{old_name}'.", unresolved=[old_name])
    item.RenameFusionCompByName(old_name, new_name)
    if new_name not in _comp_names(item):
        raise WriteNotApplied(f"Fusion comp '{old_name}' did not take the name '{new_name}'.")
    return json.dumps(_lifecycle_result(item, new_name, renamed_from=old_name), indent=2)


# ---------------------------------------------------------------------------
# Fusion node graph (via FusionComp object)
# ---------------------------------------------------------------------------


def add_tool_to_comp(comp, tool_type: str, name: str = "") -> dict:
    """Add ``tool_type`` unconnected and return ``{tool, id, requested_name[, renamed]}``.

    Structural: a ``Loader`` is added with the comp locked (a Loader with no clip
    opens a modal file browser), nothing else is. Call inside the caller's undo group.
    """
    locked = tool_type == "Loader"
    if locked:
        comp.Lock()
    try:
        if callable(getattr(comp, "SetActiveTool", None)):
            comp.SetActiveTool()  # nothing selected, so nothing auto-connects
        tool = comp.AddTool(tool_type, True, False, False) or comp.AddTool(tool_type)
        if tool and name:
            tool.SetAttrs({"TOOLB_NameSet": True, "TOOLS_Name": name})
    finally:
        if locked:
            comp.Unlock()
    if not tool:
        raise WriteNotApplied(f"AddTool('{tool_type}') returned nothing (unknown tool id?).")
    attrs = attrs_of(tool)
    actual = attrs.get("TOOLS_Name")
    result = {"tool": actual, "id": attrs.get("TOOLS_RegID"), "requested_name": name or None}
    if name and actual != name:
        result["renamed"] = f"Fusion named it '{actual}' because '{name}' was taken or invalid."
    return result


def connect_tools(
    comp, output_tool: str, input_tool: str, input_name: str = "Input", output_name: str = ""
) -> dict:
    """Connect ``output_tool`` to ``input_tool.input_name`` and read the connection back.

    Passes the tool (its main output) unless ``output_name`` is given; raises when
    a name or id does not exist or the connection does not read back. Call inside
    the caller's undo group.
    """
    out_tool = find_tool(comp, output_tool)
    in_tool = find_tool(comp, input_tool)
    require_input(in_tool, input_name)
    source = out_tool
    if output_name:
        outs = outputs_of(out_tool)
        if outs and output_name not in outs:
            raise AddressNotFound(
                f"Tool '{output_tool}' has no output '{output_name}' (has: {sorted(outs)}).",
                unresolved=[output_name],
            )
        source = out_tool[output_name]
    expected = tool_name(out_tool)
    in_tool.ConnectInput(input_name, source)

    def read():
        owner = connected_tool(in_tool[input_name])
        return tool_name(owner) if owner is not None else None

    res = confirm_write(None, read, expected, compare=lambda e, a: None if a is None else e == a)
    if not res["verified"]:
        raise WriteNotApplied(
            f"{output_tool} -> {input_tool}.{input_name} did not read back "
            f"(connected to: {res['readback']!r})."
        )
    return {
        "connected": f"{output_tool}{'.' + output_name if output_name else ''} -> "
        f"{input_tool}.{input_name}",
        "readback": res["readback"],
        "verified": True,
        "deferred": res["deferred"],
    }


def comp_target(
    project,
    track_type,
    track_index,
    item_index,
    comp_index,
    timeline_item_id,
    timeline,
    *,
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
    effect_id: str = "",
):
    return resolve_comp(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
        effect_id=effect_id,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_add_tool(
    tool_type: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    name: str = "",
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Add a tool/node to a Fusion composition, unconnected.

    The tool is added without Fusion's auto-connect and auto-merge, so the next
    ``cutmaster_fusion_connect`` decides where it goes. Fusion renames on a
    collision (``Blur1``): the reply gives the name it actually has and its id.
    A ``Loader`` is added with the comp locked, because a Loader with no clip
    opens a modal file browser otherwise. Structural edit: no value is written
    here, and values are never written under a lock.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_type: Fusion tool ID (e.g. 'Blur', 'ColorCorrector', 'Transform',
                   'Background', 'TextPlus', 'Merge', 'MediaIn', 'MediaOut'); an installed
                   Fuse is 'Fuse.<registered id>' (``tool_id`` of ``cutmaster_install_fuse``).
        comp_index: 1-based composition index.
        name: Optional name for the tool.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    with undo_group(comp, "CutMaster add tool"):
        result = add_tool_to_comp(comp, tool_type, name)
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_find_tool(
    tool_name: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Find a tool in a Fusion composition by name.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Name of the tool to find.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    return json.dumps({"name": tool_name, "found": True, "attrs": _ser(attrs_of(tool))}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_delete_tool(
    tool_name: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Delete a tool from a Fusion composition. Destructive; one undo step.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Name of the tool to delete.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    with undo_group(comp, "CutMaster delete tool"):
        tool.Delete()
    if comp.FindTool(tool_name):
        raise WriteNotApplied(f"Tool '{tool_name}' is still in the composition after Delete().")
    return json.dumps({"deleted": tool_name}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_connect(
    output_tool: str,
    input_tool: str,
    input_name: str = "Input",
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    output_name: str = "",
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Connect two tools in a Fusion composition and read the connection back.

    The receiving input is connected to the providing tool itself (its main
    output) unless ``output_name`` names another output. Passing the tool, not
    ``tool.Output``, matters: mask tools output ``Mask``, so ``mask.Output`` is
    None and connecting it silently disconnects.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        output_tool: Name of the tool providing output.
        input_tool: Name of the tool receiving input.
        input_name: Input id on the receiving tool (default 'Input').
        output_name: Optional output id on the providing tool (e.g. 'Mask',
            'Image2'); empty uses the tool's main output.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    with undo_group(comp, "CutMaster connect"):
        result = connect_tools(comp, output_tool, input_tool, input_name, output_name)
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_set_input(
    tool_name: str,
    input_name: str,
    value: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Set a static value on a Fusion tool input and read it back.

    The type comes from the input, not from the string: ``"2024"`` written to a
    Text+ ``StyledText`` is the text "2024". Number inputs take a finite number
    (checkboxes 0/1; Combo and Multi-button inputs the 0-based option index); text
    and ID-combo inputs take the string as it is (a FuID exactly as listed, e.g.
    Merge ``ApplyMode`` "LinearBurn"); a Point takes ``[x, y]``. Colours are
    separate Number inputs (``Red1`` ... ``Alpha1``, 0 to 1). Gradients,
    polylines, images and lookup tables are not written from a string.

    Fusion raises nothing for a misspelled id, a wrong type or an invalid FuID, so
    the id is checked against the tool's inputs and the reply is
    ``{requested, readback, verified, deferred, data_type, animated}``; a value
    that did not read back is ``verified: false`` with a warning naming the input
    and its type. An animated input is refused. Values are never written under a
    comp lock; one call is one undo step. ``FrameRenderScript``,
    ``StartRenderScript`` and ``EndRenderScript`` hold Lua that Resolve runs when
    the comp renders: they are refused when ``CUTMASTER_DISABLE_CODE_EXECUTION`` is
    set.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool name.
        input_name: Input id (the ``ID`` column of the tool reference).
        value: Value as a string.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    with undo_group(comp, "CutMaster set input"):
        result = write_input(tool, input_name, value)
    return json.dumps(_ser(result), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_get_input(
    tool_name: str,
    input_name: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Get the current value of an input on a Fusion tool.

    Returns ``{tool, input, value, data_type, animated}``. An id that does not
    exist is an error (Fusion would answer None).

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool name.
        input_name: Input id.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    ids = require_input(tool, input_name)
    inp = ids.get(input_name)
    return json.dumps(
        _ser(
            {
                "tool": tool_name,
                "input": input_name,
                "value": input_value(tool, input_name),
                "data_type": attrs_of(inp).get("INPS_DataType") if inp is not None else None,
                "animated": inp is not None and connected_tool(inp) is not None,
            }
        ),
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_get_tool_list(
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """List all tools in a Fusion composition as ``{index, name, id}``.

    Every ``name`` works with ``cutmaster_fusion_find_tool``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool_list = []
    for i, tool in enumerate(tools_iter(comp), start=1):
        attrs = attrs_of(tool)
        tool_list.append(
            {"index": i, "name": attrs.get("TOOLS_Name"), "id": attrs.get("TOOLS_RegID")}
        )
    return json.dumps({"tools": tool_list, "count": len(tool_list)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_get_comp_info(
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Get information about a Fusion composition (frame range, current time).

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    attrs = attrs_of(comp)
    info = {
        "start": attrs.get("COMPN_RenderStart"),
        "end": attrs.get("COMPN_RenderEnd"),
        "global_start": attrs.get("COMPN_GlobalStart"),
        "global_end": attrs.get("COMPN_GlobalEnd"),
        "current_time": getattr(comp, "CurrentTime", None),
    }
    return json.dumps(_ser(info), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_render(
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    wait: bool = True,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Render a Fusion composition.

    A comp whose MediaOut has no path from a source fails to render, so that is
    checked first and refused with the reasons. ``render_returned`` is what
    ``comp.Render`` returned, not proof that pixels were produced: an invalid
    value (misspelled FuID, missing font) renders nothing without an error, so
    check a captured frame, and read back recent writes with
    ``cutmaster_fusion_get_input``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        comp_index: 1-based composition index.
        wait: If True, wait for render to complete.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    item, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    safety = render_safety(comp, item)
    if not safety["safe"]:
        raise ResolveError(
            "Composition is not renderable: " + " ".join(safety["reasons"]),
            code="COMP_NOT_RENDERABLE",
            category="refused",
        )
    result = comp.Render(wait)
    return json.dumps(
        {
            "render_returned": bool(result),
            "waited": wait,
            "note": "The boolean is what Render returned; confirm with a captured frame.",
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Title text (Text+ and Fusion titles)
# ---------------------------------------------------------------------------


def find_title_tool(comp, tool_name: str = ""):
    """The Text+ tool of a title comp: ``tool_name``, else ``Template`` (inserted titles), else the first ``TextPlus``."""
    if tool_name:
        return find_tool(comp, tool_name)
    tool = comp.FindTool("Template")
    if tool is not None and tool_id(tool) == "TextPlus":
        return tool
    for t in tools_iter(comp):
        if tool_id(t) == "TextPlus":
            return t
    raise AddressNotFound(
        "No Text+ tool in this composition (looked for 'Template' and any TextPlus). "
        "Name the tool with tool_name."
    )


def _title_state(tool) -> dict:
    inp = inputs_of(tool).get("StyledText")
    if inp is None:
        raise AddressNotFound(
            f"Tool '{tool_name(tool)}' has no StyledText input: it is not a Text+ tool.",
            unresolved=["StyledText"],
        )
    owner = connected_tool(inp)
    return {
        "tool": tool_name(tool),
        "text": input_value(tool, "StyledText"),
        "animated": owner is not None,
        "modifier": tool_id(owner) if owner is not None else None,
    }


SHARED_TEXT_NOTE = (
    "This item is a nested-timeline placement (cutmaster_place_title_on_track): its title lives "
    "in the inner timeline, so the text is shared by every placement of that media pool item."
)


def nested_title_comp(item):
    """The first title comp inside the inner timeline of a nested-timeline placement.

    A placement made through a nested timeline has no Fusion comp of its own
    (``GetFusionCompCount()`` is 0); its media pool item is a Timeline and
    ``MediaPoolItem.GetTimeline()`` (21.0.4+) returns that inner timeline.  A compound clip's
    pool item gives None: its titles cannot be reached.
    """
    mp = item.GetMediaPoolItem()
    inner = mp.GetTimeline() if mp is not None and api_has(mp, "GetTimeline") else None
    if inner is None:
        raise ResolveError(
            f"Item '{item.GetName()}' has no Fusion comps of its own, and text cannot be edited "
            "through a compound clip (a nested timeline placement is editable; a compound clip "
            "hides its titles from scripting).",
            code="TEXT_NOT_REACHABLE",
            category="refused",
        )
    for inner_item in inner.GetItemListInTrack("video", 1) or []:
        if int(inner_item.GetFusionCompCount() or 0) > 0:
            comp = inner_item.GetFusionCompByIndex(1)
            if comp is not None:
                return comp
    raise AddressNotFound(
        f"The inner timeline of '{item.GetName()}' holds no title with a Fusion comp on V1."
    )


def title_target(
    project,
    track_type,
    track_index,
    item_index,
    comp_index,
    timeline_item_id,
    timeline,
    *,
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
):
    """``(comp, shared)`` for the title tools.

    The item's own comp (a title placed by route A, or inserted on V1), else the inner
    timeline's comp of a nested placement (``shared`` is then True: one text for every
    placement of that pool item, L5-W-002).
    """
    if (scope or "item").strip().lower() == "item":
        item = locate_item(
            project,
            track_type,
            track_index,
            item_index,
            timeline_item_id=timeline_item_id,
            timeline=timeline,
        )
        if int(item.GetFusionCompCount() or 0) <= 0:
            return nested_title_comp(item), True
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    return comp, False


@mcp.tool
@safe_resolve_call
def cutmaster_set_title_text(
    text: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    tool_name: str = "",
    comp_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Set the text of a title or Text+ clip through its Fusion comp, and read it back.

    Finds the Text+ tool (``Template`` on inserted titles, else the first
    ``TextPlus``) and writes ``StyledText`` (``\\n`` is a new line). ``SetProperty``
    cannot do this: Text+ rejects every key. Refused when the text is animated
    (Follower or keyed): it is not disconnected. Never under a lock; one undo
    step. Built-in generators have no comp and cannot be set this way. A title placed by
    ``cutmaster_place_title_on_track`` has no comp of its own: its text is written in the
    inner timeline and is shared by every placement of that media pool item.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        text: The new text.
        tool_name: Text+ tool name; empty finds it.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    comp, shared = title_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_title_tool(comp, tool_name)
    state = _title_state(tool)
    if state["animated"]:
        raise ResolveError(
            f"The text of '{state['tool']}' is animated ({state['modifier']}); it was not changed. "
            "Remove the modifier first (cutmaster_fusion_disconnect).",
            code="INPUT_ANIMATED",
            category="refused",
        )
    with undo_group(comp, "CutMaster set title text"):
        result = write_input(tool, "StyledText", text)
    extra = {"shared": True, "note": SHARED_TEXT_NOTE} if shared else {}
    return json.dumps(_ser({**result, "previous": state["text"], **extra}), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_title_text(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    tool_name: str = "",
    comp_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Read the text of a title or Text+ clip: ``{tool, text, animated, modifier}``.

    A title placed by ``cutmaster_place_title_on_track`` is read from its inner timeline
    (``shared: true``: one text for every placement of that pool item).

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Text+ tool name; empty finds it.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    comp, shared = title_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    state = _title_state(find_title_tool(comp, tool_name))
    if shared:
        state = {**state, "shared": True, "note": SHARED_TEXT_NOTE}
    return json.dumps(_ser(state), indent=2)


# One entry per comp for which cutmaster_fusion_undo opened a group.
_OPEN_UNDO: dict[tuple, int] = {}


def _undo_key(
    item, comp_index: int, comp_name: str = "", scope: str = "item", effect_index: int = 0
):
    return (
        item.GetUniqueId() if item is not None else "page",
        scope,
        comp_name or comp_index,
        effect_index,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_undo(
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Start an undo group in a Fusion composition (the name is historical).

    Every mutating tool here is already one undo step; use this only to group
    several calls, and close it with ``cutmaster_fusion_end_undo``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    item, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    comp.StartUndo("CutMaster Edit")
    key = _undo_key(item, comp_index, comp_name, scope, effect_index)
    _OPEN_UNDO[key] = _OPEN_UNDO.get(key, 0) + 1
    return json.dumps({"undo_group": "started", "open_groups": _OPEN_UNDO[key]}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_end_undo(
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """End an undo group started by ``cutmaster_fusion_undo``; safe with none open.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    item, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    key = _undo_key(item, comp_index, comp_name, scope, effect_index)
    if not _OPEN_UNDO.get(key):
        return json.dumps(
            {"undo_group": "none open", "note": "No group was started by cutmaster_fusion_undo."},
            indent=2,
        )
    comp.EndUndo(True)
    _OPEN_UNDO[key] -= 1
    return json.dumps({"undo_group": "ended", "open_groups": _OPEN_UNDO[key]}, indent=2)


# ---------------------------------------------------------------------------
# Insert Fusion composition into timeline
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_insert_fusion_comp_into_timeline() -> str:
    """Insert a new Fusion composition clip into the current timeline.

    The ``Insert*IntoTimeline`` calls take no track: the clip lands on the video
    source-patch track (V1) at the playhead (an item under the playhead is split
    and later items ripple; the playhead moves to the end of the new clip), and
    nothing is returned when V1 is locked. Returns the item's name, track and
    timeline frames (``GetStart`` / ``GetEnd`` / ``GetDuration``; from 21.2.1
    ``GetLeftOffset`` / ``GetRightOffset`` fail for Fusion compositions).
    """
    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")
    item = tl.InsertFusionCompositionIntoTimeline()
    if not item:
        raise WriteNotApplied(
            "InsertFusionCompositionIntoTimeline returned nothing. Video track 1 may be locked "
            "(the call cannot target another track); cutmaster_place_title_on_track places on "
            "other tracks."
        )
    track = (
        item.GetTrackTypeAndIndex()
        if callable(getattr(item, "GetTrackTypeAndIndex", None))
        else None
    )
    return json.dumps(
        _ser(
            {
                "item": item.GetName(),
                "timeline_item_id": item.GetUniqueId(),
                "track": track,
                "start": item.GetStart(),
                "end": item.GetEnd(),
                "duration": item.GetDuration(),
            }
        ),
        indent=2,
    )
