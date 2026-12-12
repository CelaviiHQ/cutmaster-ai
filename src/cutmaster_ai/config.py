"""FastMCP server instance and shared configuration."""

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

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
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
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
mcp = FastMCP(
    "cutmaster-ai",
    instructions=(
        "MCP server for DaVinci Resolve Studio (v18.5+). Provides ~280 tools "
        "covering the complete Resolve Scripting API plus AI-enhanced tools.\n\n"
        "PREREQUISITES:\n"
        "  - DaVinci Resolve Studio must be running (free edition has no scripting API)\n"
        "  - External scripting must be enabled in Resolve Preferences\n\n"
        "CONVENTIONS:\n"
        "  - All indices are 1-based (timeline, track, node indices)\n"
        "  - Track types: 'video', 'audio', 'subtitle'\n"
        "  - Marker colors: Blue, Cyan, Green, Yellow, Red, Pink, Purple, "
        "Fuchsia, Rose, Lavender, Sky, Mint, Lemon, Sand, Cocoa, Cream\n"
        "  - Clip colors: Orange, Apricot, Yellow, Lime, Olive, Green, Teal, "
        "Navy, Blue, Purple, Violet, Pink, Tan, Beige, Brown, Chocolate\n"
        "  - Pages: media, cut, edit, fusion, color, fairlight, deliver\n"
    ),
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
