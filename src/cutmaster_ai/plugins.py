"""Plugin discovery via Python entry points.

Two groups are advertised to plugin authors. A plugin may register into one,
the other, or both:

- ``cutmaster_ai.tools`` — ``register_tools(mcp: FastMCP) -> None``
  Exposes the plugin's capabilities as MCP tools on the FastMCP server.
  Consumed by MCP clients (Claude Desktop, Claude Code, Cursor…).

- ``cutmaster_ai.panel_routes`` — ``register_routes(app: FastAPI) -> None``
  Adds FastAPI routes onto the Panel HTTP server. Consumed by the React
  panel and native shells that talk to the Panel over HTTP.

Registration is best-effort: a plugin that raises at load or register time
is logged and skipped — it must never break the host.

Each group maintains a module-level list of successfully-registered plugin
names, consumed by ``GET /pro/status`` and ``licensing.current_tier()``.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastmcp import FastMCP

log = logging.getLogger("cutmaster-ai.plugins")

TOOLS_GROUP = "cutmaster_ai.tools"
PANEL_ROUTES_GROUP = "cutmaster_ai.panel_routes"

# Populated by discover_* below. Read by /pro/status and licensing.current_tier.
# Keyed by group name → list of entry-point names that registered without error.
_registered: dict[str, list[str]] = {
    TOOLS_GROUP: [],
    PANEL_ROUTES_GROUP: [],
}


def _load_group(group: str) -> list[tuple[str, object]]:
    """Return ``[(name, loaded_callable), ...]`` for a group, skipping failures."""
    loaded: list[tuple[str, object]] = []
    try:
        eps = entry_points(group=group)
    except Exception:
        log.exception("entry_points(group=%r) failed", group)
        return loaded
    for ep in eps:
        try:
            loaded.append((ep.name, ep.load()))
        except Exception:
            log.exception("Failed to load plugin %s from group %s", ep.name, group)
    return loaded


def _tool_annotations(mcp) -> dict | None:
    """``{tool name: annotations}`` for the server, or ``None`` when it cannot be listed."""
    try:
        coro = mcp.list_tools()
        if not asyncio.iscoroutine(coro):
            return None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            tools = asyncio.run(coro)
        else:  # called from inside a loop: run the listing on its own thread
            with ThreadPoolExecutor(max_workers=1) as pool:
                tools = pool.submit(asyncio.run, coro).result()
        return {t.name: t.annotations for t in tools}
    except Exception:
        log.debug("could not list tools to check plugin annotations", exc_info=True)
        return None


def _warn_unannotated(plugin: str, before: dict | None, after: dict | None) -> None:
    """One warning per plugin naming the tools it registered without annotations.

    An unannotated MCP tool is treated by clients as destructive and open-world.
    The OSS completeness test cannot see plugin tools.  A plugin opts out of the
    warning by passing ``annotations=`` itself, or by naming its tools so
    ``safety/classes.py`` classifies them (the registration wrapper then annotates).
    """
    if before is None or after is None:
        return
    from .safety.annotations import is_annotated

    bare = sorted(n for n, a in after.items() if n not in before and not is_annotated(a))
    if bare:
        log.warning(
            "plugin %s registered %d tool(s) without annotations (clients treat them as "
            "destructive and open-world): %s",
            plugin,
            len(bare),
            ", ".join(bare),
        )


def discover_tools(mcp: FastMCP) -> list[str]:
    """Discover and register MCP tool plugins.

    Each entry point must resolve to a callable with signature
    ``register_tools(mcp: FastMCP) -> None``. Returns the names of plugins
    that registered successfully.
    """
    names: list[str] = []
    for name, register in _load_group(TOOLS_GROUP):
        before = _tool_annotations(mcp)
        try:
            register(mcp)  # type: ignore[operator]
            names.append(name)
            _warn_unannotated(name, before, _tool_annotations(mcp))
            log.info("Registered MCP tool plugin: %s", name)
        except Exception:
            log.exception("Plugin %s failed during register_tools()", name)
    _registered[TOOLS_GROUP] = names
    return names


def discover_panel_routes(app: FastAPI) -> list[str]:
    """Discover and register Panel HTTP route plugins.

    Each entry point must resolve to a callable with signature
    ``register_routes(app: FastAPI) -> None``. Returns the names of plugins
    that registered successfully.
    """
    names: list[str] = []
    for name, register in _load_group(PANEL_ROUTES_GROUP):
        try:
            register(app)  # type: ignore[operator]
            names.append(name)
            log.info("Registered panel-routes plugin: %s", name)
        except Exception:
            log.exception("Plugin %s failed during register_routes()", name)
    _registered[PANEL_ROUTES_GROUP] = names
    return names


def registered_plugins() -> dict[str, list[str]]:
    """Snapshot of the per-group plugin name lists. Used by /pro/status."""
    return {
        "tools": list(_registered[TOOLS_GROUP]),
        "panel_routes": list(_registered[PANEL_ROUTES_GROUP]),
    }


def any_plugin_registered() -> bool:
    """True when at least one plugin registered into either group."""
    return bool(_registered[TOOLS_GROUP] or _registered[PANEL_ROUTES_GROUP])
