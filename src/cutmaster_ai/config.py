"""FastMCP server instance and shared configuration."""

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

from . import __version__

# Load the repo-root .env regardless of cwd so MCP clients (Claude Code /
# Desktop / Cursor) that spawn the server from a foreign working directory
# still pick up API keys. cwd-based `.env` still wins via the default call.
load_dotenv()
_REPO_ENV = Path(__file__).resolve().parents[2] / ".env"
if _REPO_ENV.is_file():
    load_dotenv(_REPO_ENV, override=False)

log = logging.getLogger("cutmaster-ai")

# ---------------------------------------------------------------------------
# Optional AI client (Gemini) — lazy init to avoid crash on bad key
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY") or None
_gemini_client = None


def get_gemini_client():
    """Return a google-genai Client, creating it on first call.

    Returns None when GEMINI_API_KEY is not set.
    """
    global _gemini_client
    if GEMINI_API_KEY is None:
        return None
    if _gemini_client is None:
        from google import genai  # deferred import — package is optional

        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


# ---------------------------------------------------------------------------
# FastMCP server singleton — tools register via @mcp.tool in other modules
# ---------------------------------------------------------------------------
class _ClassifiedFastMCP(FastMCP):
    """FastMCP whose ``tool`` fills in annotations, title and tags (L0-F-011).

    Lane files keep writing a plain ``@mcp.tool``.  The class of each tool comes
    from ``safety/classes.py``; values a lane passes on the decorator win (see
    ``safety.annotations.merge_kwargs``).  A name the table cannot classify is
    logged and registered unannotated, so one new tool never stops the server
    importing; ``tests/test_annotations.py`` fails on it by name.
    """

    def tool(self, name_or_fn=None, **kwargs):
        if name_or_fn is None and kwargs.get("name") is None:
            return lambda fn: self.tool(fn, **kwargs)  # name comes from the function
        if isinstance(name_or_fn, str):
            name = name_or_fn
        else:
            name = kwargs.get("name") or name_or_fn.__name__
        from .safety.annotations import merge_kwargs
        from .safety.classes import UnclassifiedTool

        try:
            kwargs = merge_kwargs(name, kwargs)
        except UnclassifiedTool as exc:
            log.warning("tool registered without annotations: %s", exc)
        from .surface import record_tool

        record_tool(name, getattr(name_or_fn, "__module__", None))  # toolset by module (L0-S-005)
        return super().tool(name_or_fn, **kwargs)


_INSTRUCTIONS = (
    "CutMaster AI: control DaVinci Resolve Studio 21.x from MCP. Tools are named "
    "cutmaster_<verb>_<noun>; search by the task words below.\n\n"
    "TASKS\n"
    "  - Project and database: open, create, save, archive, settings, project folders\n"
    "  - Ingest and media pool: import media, bins, clips, metadata, proxy, relink, transcribe\n"
    "  - Timeline and edit: timelines, tracks, clips, markers, flags, transitions, titles, retime\n"
    "  - Color and grade: nodes, CDL, LUT, versions, color groups, stills, DCTL, magic mask\n"
    "  - Fusion: comps, tools, inputs, fuses, animation\n"
    "  - Fairlight and audio: tracks, volume, presets, voice isolation, loudness\n"
    "  - Render and deliver: render settings and jobs, presets, quick export, stills\n"
    "  - Interchange: EDL, AAF, FCPXML, OTIO, CSV\n"
    "  - AI and vision: frame analysis, shot description, color assist, timeline critique, "
    "scene cuts, subtitles, smart reframe\n"
    "  - Workflows: assembly, conform, ingest with bins, quick deliver, quick grade, "
    "CutMaster AI rough cut\n\n"
    "TOOL LISTS\n"
    "  - Descriptions in the list are one line; cutmaster_describe_tool(name) returns the full "
    "text, parameters and limits, and cutmaster_search_tools(query) finds a tool from plain words\n"
    "  - If no listed tool fits the request exactly, search before substituting a near match\n\n"
    "PREREQUISITES\n"
    "  - DaVinci Resolve Studio must be running with External scripting set to Local "
    "(Python scripting is Studio-only from 21.1; the free edition cannot be scripted)\n"
    "  - Run `cutmaster-ai doctor` for a read-only diagnosis of the setup\n\n"
    "CONVENTIONS\n"
    "  - All indices are 1-based (timeline, track, node); address clips, bins and "
    "timeline items by unique id when a name could repeat\n"
    "  - Track types: 'video', 'audio', 'subtitle'\n"
    "  - Marker colors: Blue, Cyan, Green, Yellow, Red, Pink, Purple, "
    "Fuchsia, Rose, Lavender, Sky, Mint, Lemon, Sand, Cocoa, Cream\n"
    "  - Clip colors: Orange, Apricot, Yellow, Lime, Olive, Green, Teal, "
    "Navy, Blue, Purple, Violet, Pink, Tan, Beige, Brown, Chocolate\n"
    "  - Pages: media, cut, edit, fusion, color, fairlight, deliver\n\n"
    "SAFETY\n"
    "  - Every tool declares read-only, write or destructive. CUTMASTER_SAFE_MODE=readonly "
    "hides every write; =confirm makes high-risk destructive tools refuse until retried "
    "with the confirm_token they return\n"
    "  - CUTMASTER_DISABLE_CODE_EXECUTION=1 hides tools that run or install code (execute_python, "
    "execute_lua, fusion_bulk_set_expressions, install_fuse, install_dctl, install_script)\n"
)

mcp = _ClassifiedFastMCP(
    "cutmaster-ai",
    version=__version__,
    instructions=_INSTRUCTIONS,
    # Tool failure text must reach the client (L0-F-001 b): never mask it.
    mask_error_details=False,
)


# ---------------------------------------------------------------------------
# Middleware (L0-F-026)
# ---------------------------------------------------------------------------


def _schema_types(schema: dict) -> set[str]:
    """JSON-schema type names a property accepts (looks through anyOf/oneOf)."""
    types: set[str] = set()
    t = schema.get("type")
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        types.update(x for x in t if isinstance(x, str))
    for key in ("anyOf", "oneOf"):
        for sub in schema.get(key, []) or []:
            if isinstance(sub, dict):
                types |= _schema_types(sub)
    return types


class JsonStringArguments(Middleware):
    """Parse a JSON-string argument whose schema type is object or array.

    Some clients serialise nested objects to strings; FastMCP then rejects them
    with a generic 'Input should be a valid dictionary'.  A string is replaced
    only when it parses as JSON of the type the schema wants and the schema does
    not also accept a string; otherwise it is left so pydantic names the bad key.
    """

    async def on_call_tool(self, context, call_next):
        args = getattr(context.message, "arguments", None)
        if args and any(isinstance(v, str) for v in args.values()):
            try:
                tool = await context.fastmcp_context.fastmcp.get_tool(context.message.name)
                props = (getattr(tool, "parameters", None) or {}).get("properties", {})
            except Exception:
                props = {}
            fixed = dict(args)
            for key, value in args.items():
                if not isinstance(value, str) or key not in props:
                    continue
                want = _schema_types(props[key])
                if "string" in want or not want & {"object", "array"}:
                    continue
                try:
                    parsed = json.loads(value)
                except ValueError:
                    continue
                if (isinstance(parsed, dict) and "object" in want) or (
                    isinstance(parsed, list) and "array" in want
                ):
                    fixed[key] = parsed
            if fixed != args:
                context.message.arguments = fixed
        return await call_next(context)


class SortedToolList(Middleware):
    """Return ``tools/list`` sorted by name so clients can cache it (spec 2026-07-28)."""

    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        return sorted(tools, key=lambda t: t.name)


mcp.add_middleware(JsonStringArguments())
mcp.add_middleware(SortedToolList())

if os.getenv("CUTMASTER_ERROR_EXPERIMENT") == "1":  # L0-F-005 one-tool experiment
    from ._error_experiment import register as _register_error_experiment

    _register_error_experiment(mcp)

# ---------------------------------------------------------------------------
# Media constants
# ---------------------------------------------------------------------------
VIDEO_EXTS = frozenset(
    {
        ".mp4",
        ".mov",
        ".mxf",
        ".avi",
        ".webm",
        ".mkv",
        ".r3d",
        ".braw",
        ".ari",
        ".dpx",
        ".exr",
        ".tif",
        ".tiff",
    }
)
AUDIO_EXTS = frozenset(
    {
        ".mp3",
        ".wav",
        ".aac",
        ".flac",
        ".ogg",
        ".m4a",
        ".aif",
        ".aiff",
    }
)
IMAGE_EXTS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".bmp",
        ".dpx",
        ".exr",
    }
)
SAFE_CODECS = frozenset({"h264", "avc", "avc1", "hevc", "h265", "hev1"})
GEMINI_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB ceiling for Files API
