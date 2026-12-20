"""The tool surface: what ``tools/list`` carries (L0-S-003 to L0-S-006).

471 flat ``cutmaster_*`` tools cost about 134k tokens for a client that loads every
definition (``research/16``).  The registered tools do not change: every name stays,
every docstring stays, every call goes through the same middleware.  What changes is
what the *list* says, chosen once at start-up by ``CUTMASTER_SURFACE``:

``full``
    Today's wire format, byte for byte, for every registered tool (the five catalogue and run
    tools are registered too, so ``full`` lists them).
``slim`` (default)
    Layer A and B.  No output schema for ``str`` tools, no ``title``, no fastmcp tag
    block, no ``additionalProperties:false``, empty defaults or null wrappers in the
    parameter schemas; the description is its first paragraph and each parameter text is
    cut to one short clause.  The long text is served by ``cutmaster_describe_tool``.
``search``
    Layer D.  The list is the core set plus ``cutmaster_search_tools``,
    ``cutmaster_describe_tool`` and three run tools split by safety class.  Every other
    tool is still registered and callable; a run tool re-enters the server's own
    ``call_tool``, so the safety middleware sees the real tool name.

``CUTMASTER_TOOLSETS=core,color,fusion`` (layer C) narrows the universe to those groups
by hiding the rest at start-up, the way ``CUTMASTER_SAFE_MODE=readonly`` hides writes.

Nothing here switches while the process runs: the 2026-07-28 MCP spec forbids a tool set
that varies with other requests on a connection, and some clients ignore ``list_changed``.

This module imports ``fastmcp`` and the safety classes only; it does not import ``config``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Sequence
from typing import Any

from fastmcp.server.middleware import Middleware
from fastmcp.tools.base import Tool

from .safety.classes import DESTRUCTIVE, PREFIX, READ, UnclassifiedTool, class_of, classify

log = logging.getLogger("cutmaster-ai")

SURFACES = ("full", "slim", "search")
DEFAULT_SURFACE = "slim"
SURFACE_ENV = "CUTMASTER_SURFACE"
TOOLSETS_ENV = "CUTMASTER_TOOLSETS"

#: Listed on every surface: the catalogue tools.
CATALOG_TOOLS = frozenset({"cutmaster_search_tools", "cutmaster_describe_tool"})
#: Listed on the ``search`` surface only (callable on every surface).
RUN_TOOLS = frozenset({"cutmaster_run_read", "cutmaster_run_write", "cutmaster_run_destructive"})
META_TOOLS = CATALOG_TOOLS | RUN_TOOLS

#: The everyday set: orientation, project and timeline basics, import, render start.  It is
#: the ``core`` toolset and the always-listed tools of the ``search`` surface.  Elioth picks
#: the final contents; ``tests/test_surface.py`` checks every name is registered.
CORE_TOOLS = (
    "cutmaster_runtime_status",
    "cutmaster_get_current_project",
    "cutmaster_get_current_timeline",
    "cutmaster_list_projects",
    "cutmaster_list_timelines",
    "cutmaster_list_bins",
    "cutmaster_list_clips",
    "cutmaster_list_timeline_items",
    "cutmaster_get_clip_info",
    "cutmaster_open_project",
    "cutmaster_create_project",
    "cutmaster_save_project",
    "cutmaster_switch_page",
    "cutmaster_set_current_timeline",
    "cutmaster_import_media",
    "cutmaster_create_bin",
    "cutmaster_create_timeline",
    "cutmaster_create_timeline_from_clips",
    "cutmaster_append_clips_to_timeline",
    "cutmaster_add_timeline_marker",
    "cutmaster_get_timeline_markers",
    "cutmaster_get_playhead_position",
    "cutmaster_set_playhead_position",
    "cutmaster_list_render_presets",
    "cutmaster_load_render_preset",
    "cutmaster_set_render_settings",
    "cutmaster_add_render_job",
    "cutmaster_start_render",
    "cutmaster_check_render_progress",
    "cutmaster_get_render_jobs",
    # Missed by the search surface when not listed: the model took a visible near-match instead
    # (research/17, 2026-12-16).
    "cutmaster_list_delivery_targets",
    "cutmaster_search_clips",
)

# ---------------------------------------------------------------------------
# Domains (toolsets), derived from the module that registers the tool
# ---------------------------------------------------------------------------

#: Longest matching prefix of the module path (without ``cutmaster_ai.``) wins.
DOMAIN_MODULES: dict[str, str] = {
    "tools.project": "project",
    "cutmaster.core.snapshot": "project",
    "cutmaster.core.report_tool": "timeline",
    "cutmaster.chat": "timeline",
    "tools.media_pool": "media",
    "tools.media_storage": "media",
    "tools.lut_registry": "color",
    "tools.lut_files": "color",
    "tools.color": "color",
    "tools.graph": "color",
    "tools.gallery": "color",
    "tools.dctl": "color",
    "workflows.grade": "color",
    "workflows.grade_qc": "color",
    "workflows.look_match": "color",
    "intelligence.color_assist": "color",
    "intelligence.look_reference": "color",
    "workflows.ingest": "media",
    "workflows.local_search": "media",
    "cutmaster.media": "media",
    "cutmaster.resolve_ops": "media",
    "tools.timeline_edit": "timeline",
    "tools.timeline_items": "timeline",
    "tools.timeline_mgmt": "timeline",
    "tools.markers": "timeline",
    "tools.interchange": "timeline",
    "workflows.assembly": "timeline",
    "workflows.conform": "timeline",
    "workflows.titles": "timeline",
    "workflows.matting": "timeline",
    "workflows.beats": "audio",
    "workflows.stems": "audio",
    "workflows.shots": "timeline",
    "workflows.reframe": "timeline",
    "workflows.body_track": "timeline",
    "workflows.speaker_switch": "timeline",
    "tools.fusion": "fusion",
    "tools.fusion_anim": "fusion",
    "tools.fusion_inspect": "fusion",
    "tools.fusion_group": "fusion",
    "tools.fuse_plugins": "fusion",
    "workflows.chroma_key": "fusion",
    "tools.render": "deliver",
    "workflows.delivery": "deliver",
    "workflows.delivery_targets": "deliver",
    "tools.fairlight": "audio",
    "tools.audio_qc": "audio",
    "workflows.multicam": "audio",
    "workflows.mix": "audio",
    "tools.clip_ai": "ai",
    "tools.timeline_native_ai": "ai",
    "tools.native_transcription": "ai",
    "intelligence": "ai",
    "tools.layout": "system",
    "tools.scripting": "system",
    "tools.script_plugins": "system",
    "tools.jobs": "system",
    "tools.knowledge": "system",
    "tools.catalog": "system",
    "workflows.project_setup": "project",
}
DOMAINS = ("project", "media", "timeline", "color", "fusion", "deliver", "audio", "ai", "system")
OTHER_DOMAIN = "other"  # a module the table does not know (third-party plugins)

#: tool name -> module path, filled by ``config._ClassifiedFastMCP.tool`` as tools register.
_MODULE_OF: dict[str, str] = {}


def record_tool(name: str, module: str | None) -> None:
    if module:
        _MODULE_OF[name] = module


def domain_of_module(module: str | None) -> str:
    path = (module or "").removeprefix("cutmaster_ai.")
    best, best_len = OTHER_DOMAIN, -1
    for prefix, domain in DOMAIN_MODULES.items():
        if (path == prefix or path.startswith(prefix + ".")) and len(prefix) > best_len:
            best, best_len = domain, len(prefix)
    return best


def domain_of(name: str) -> str:
    return domain_of_module(_MODULE_OF.get(name))


def registered_names() -> frozenset[str]:
    return frozenset(_MODULE_OF)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def surface_mode(env: dict[str, str] | None = None) -> str:
    """The surface chosen by ``CUTMASTER_SURFACE``; an unknown value logs and uses the default."""
    raw = ((env if env is not None else os.environ).get(SURFACE_ENV) or "").strip().lower()
    if not raw:
        return DEFAULT_SURFACE
    if raw not in SURFACES:
        log.warning("%s=%r is not one of %s; using %s", SURFACE_ENV, raw, SURFACES, DEFAULT_SURFACE)
        return DEFAULT_SURFACE
    return raw


def env_problem(env: dict[str, str] | None = None) -> str | None:
    """A sentence naming a bad ``CUTMASTER_SURFACE`` / ``CUTMASTER_TOOLSETS`` value, else None."""
    e = env if env is not None else os.environ
    raw = (e.get(SURFACE_ENV) or "").strip().lower()
    if raw and raw not in SURFACES:
        return f"{SURFACE_ENV}={raw!r} is not one of {', '.join(SURFACES)}; the default {DEFAULT_SURFACE} is used"
    names = _split(e.get(TOOLSETS_ENV))
    bad = [n for n in names if n != "core" and n not in DOMAINS]
    if bad and not [n for n in names if n not in bad]:
        return f"{TOOLSETS_ENV} names no known toolset ({', '.join(bad)}); every tool is offered"
    if bad:
        return f"{TOOLSETS_ENV} has unknown toolsets that are ignored: {', '.join(bad)}"
    return None


def _split(value: str | None) -> list[str]:
    return [p.strip().lower() for p in re.split(r"[,\s]+", value or "") if p.strip()]


def toolsets(env: dict[str, str] | None = None) -> tuple[str, ...] | None:
    """The valid toolset names in ``CUTMASTER_TOOLSETS``, or None when every tool is offered."""
    names = _split((env if env is not None else os.environ).get(TOOLSETS_ENV))
    good = tuple(dict.fromkeys(n for n in names if n == "core" or n in DOMAINS))
    return good or None


def toolset_names(selected: Iterable[str] | None, known: Iterable[str]) -> frozenset[str]:
    """Registered tool names a toolset selection offers (all of them when ``selected`` is None)."""
    known = frozenset(known)
    if not selected:
        return known
    chosen = set(selected)
    keep = {n for n in known if domain_of(n) in chosen}
    if "core" in chosen:
        keep |= set(CORE_TOOLS) & known
    return frozenset(keep | (META_TOOLS & known))


# ---------------------------------------------------------------------------
# Wire slimming (layer A) and short text (layer B): pure functions on dicts
# ---------------------------------------------------------------------------

PARAM_CAP = 90  # characters of a parameter description on the slim wire
_EMPTY_DEFAULTS = (None, "", 0, False, [], {})


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("``", "`")).strip()


def short_param(text: str, cap: int = PARAM_CAP) -> str:
    """One short clause: whitespace collapsed, cut at a word boundary under ``cap`` characters."""
    t = _collapse(text)
    if len(t) <= cap:
        return t
    cut = t[:cap].rsplit(" ", 1)[0].rstrip(" ,;:-(")
    return cut + "…"


def first_paragraph(description: str) -> str:
    """The docstring up to its first blank line, on one line."""
    return _collapse(re.split(r"\n\s*\n", (description or "").strip(), maxsplit=1)[0])


def short_description(name: str, description: str) -> str:
    """First paragraph plus a marker when the tool changes things the client may not see."""
    text = first_paragraph(description)
    try:
        tc = classify(name)
    except UnclassifiedTool:
        return text
    marks = []
    if tc.cls == DESTRUCTIVE:
        marks.append("destructive")
    if tc.code_exec:
        marks.append("runs code")
    return f"{text} [{', '.join(marks)}]" if marks else text


def _unwrap_null(prop: dict) -> dict:
    """``anyOf [X, null]`` becomes ``X``; more than one non-null branch keeps ``anyOf``."""
    options = prop.get("anyOf")
    if not isinstance(options, list):
        return prop
    rest = [o for o in options if not (isinstance(o, dict) and o.get("type") == "null")]
    if len(rest) == len(options):
        return prop
    out = {k: v for k, v in prop.items() if k != "anyOf"}
    if len(rest) == 1 and isinstance(rest[0], dict):
        for k, v in rest[0].items():
            out.setdefault(k, v)
    elif rest:
        out["anyOf"] = rest
    return out


def slim_schema(schema: dict[str, Any] | None, *, short: bool = True) -> dict[str, Any]:
    """Parameter schema without ``additionalProperties:false``, empty defaults or null wrappers.

    With ``short`` the property descriptions are cut to one clause.  The server still applies
    every default and accepts ``null`` for an optional parameter; only the advertisement shrinks.
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    out = {k: v for k, v in schema.items() if k != "properties"}
    if out.get("additionalProperties") is False:
        del out["additionalProperties"]
    props = schema.get("properties")
    if isinstance(props, dict):
        slim: dict[str, Any] = {}
        for key, prop in props.items():
            if not isinstance(prop, dict):
                slim[key] = prop
                continue
            p = _unwrap_null(prop)
            # 0 == 0.0 == False in Python, so one membership test covers all the zero forms
            p = {k: v for k, v in p.items() if not (k == "default" and v in _EMPTY_DEFAULTS)}
            if short and isinstance(p.get("description"), str):
                p["description"] = short_param(p["description"])
            slim[key] = p
        out["properties"] = slim
    return out


def is_str_wrapper(output_schema: dict[str, Any] | None) -> bool:
    """True for the ``{result: string}`` wrapper FastMCP adds for a tool that returns ``str``."""
    if not isinstance(output_schema, dict) or not output_schema.get("x-fastmcp-wrap-result"):
        return False
    result = (output_schema.get("properties") or {}).get("result")
    return isinstance(result, dict) and result.get("type") == "string"


class _WireTool(Tool):
    """Display-only copy of a tool for ``tools/list``.  ``get_meta`` has no fastmcp tag block."""

    def get_meta(self) -> dict[str, Any]:  # type: ignore[override]
        return dict(self.meta) if self.meta else None  # type: ignore[return-value]

    async def run(self, arguments: dict[str, Any]):  # pragma: no cover - never executed
        raise RuntimeError("a wire copy is for listing only")


def slim_tool(tool: Tool, *, short: bool = True) -> Tool:
    """The ``slim`` wire form of one registered tool."""
    description = (
        short_description(tool.name, tool.description or "")
        if short
        else (tool.description or "").strip()
    )
    meta = {k: v for k, v in (tool.meta or {}).items() if k != "fastmcp"} or None
    return _WireTool(
        name=tool.name,
        description=description,
        parameters=slim_schema(tool.parameters, short=short),
        output_schema=None if is_str_wrapper(tool.output_schema) else tool.output_schema,
        annotations=tool.annotations,
        meta=meta,
        tags=set(),
        version=tool.version,
    )


def apply_surface(
    tools: Sequence[Tool],
    mode: str,
    *,
    core: Iterable[str] = CORE_TOOLS,
) -> list[Tool]:
    """The tools a client of ``mode`` sees, in the form it sees them.  Pure; used by tests and measuring."""
    if mode == "full":
        return list(tools)
    if mode == "slim":
        return [slim_tool(t) for t in tools if t.name not in RUN_TOOLS]
    if mode == "search":
        keep = set(core) | META_TOOLS
        return [slim_tool(t) for t in tools if t.name in keep]
    raise ValueError(f"surface must be one of {SURFACES}, got {mode!r}")


class SurfaceMiddleware(Middleware):
    """Serve the chosen surface in ``tools/list`` and keep call results consistent with it."""

    def __init__(self, mode: str = DEFAULT_SURFACE, core: Iterable[str] = CORE_TOOLS):
        if mode not in SURFACES:
            raise ValueError(f"surface must be one of {SURFACES}, got {mode!r}")
        self.mode = mode
        self.core = tuple(core)

    async def on_list_tools(self, context, call_next):
        return apply_surface(await call_next(context), self.mode, core=self.core)

    async def on_call_tool(self, context, call_next):
        result = await call_next(context)
        if self.mode == "full":
            return result
        sc = getattr(result, "structured_content", None)
        if isinstance(sc, dict) and set(sc) == {"result"} and isinstance(sc["result"], str):
            # the list no longer advertises an output schema for this tool, so send text only
            from fastmcp.tools.base import ToolResult

            return ToolResult(content=result.content, meta=result.meta, is_error=result.is_error)
        return result


_active: dict[str, Any] = {"mode": DEFAULT_SURFACE, "toolsets": None, "hidden": 0}


def active() -> dict[str, Any]:
    """What ``install`` applied: ``mode``, ``toolsets`` (tuple or None), ``hidden`` (tool count)."""
    return dict(_active)


def install(
    mcp, mode: str | None = None, selected: Iterable[str] | None = None
) -> SurfaceMiddleware:
    """Apply the surface once, after every tool module is imported.  Never called again."""
    mode = mode or surface_mode()
    chosen = tuple(selected) if selected is not None else toolsets()
    problem = env_problem()
    if problem:
        log.warning(problem)
    known = registered_names()
    keep = toolset_names(chosen, known)
    hidden = sorted(known - keep)
    if hidden:
        mcp.disable(names=set(hidden))
    mw = SurfaceMiddleware(mode)
    mcp.add_middleware(mw)
    _active.update(mode=mode, toolsets=chosen, hidden=len(hidden))
    return mw


def tool_class_name(name: str) -> str:
    """``read``, ``write`` or ``destructive``; a name the tables cannot place counts as destructive."""
    try:
        return class_of(name)
    except UnclassifiedTool:
        return DESTRUCTIVE


__all__ = [
    "CATALOG_TOOLS",
    "CORE_TOOLS",
    "DEFAULT_SURFACE",
    "DOMAINS",
    "META_TOOLS",
    "PREFIX",
    "READ",
    "RUN_TOOLS",
    "SURFACES",
    "SurfaceMiddleware",
    "active",
    "apply_surface",
    "domain_of",
    "install",
    "slim_schema",
    "slim_tool",
    "surface_mode",
    "toolsets",
]
