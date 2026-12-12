"""MCP annotations, title, tags and meta for a tool, derived from its class.

This is the only module that builds ``ToolAnnotations`` / annotation dicts, so a
framework rename is a one-file change.

How a lane agent uses it
------------------------
Most tools need nothing: the registration wrapper in ``config.py`` (L0-F-011)
calls :func:`tool_kwargs` for every ``@mcp.tool`` and lane files keep writing a
plain ``@mcp.tool``.  A tool whose class is wrong is fixed in
``safety/classes.py``.  A lane that must set its own values passes them on the
decorator; :func:`merge_kwargs` keeps the lane's values and fills the rest.

Everything here is plain data; ``fastmcp`` is not imported.
"""

from __future__ import annotations

from typing import Any

from .classes import READ, ToolClass, classify

REQUIRES_USER_INTERACTION = "anthropic/requiresUserInteraction"


def annotations_for(tc: ToolClass) -> dict[str, Any]:
    """The four MCP hints.  ``destructiveHint`` is set only when not read-only."""
    ann: dict[str, Any] = {
        "readOnlyHint": tc.cls == READ,
        "idempotentHint": tc.idempotent,
        "openWorldHint": tc.open_world,
    }
    if tc.cls != READ:
        ann["destructiveHint"] = tc.destructive
    return ann


def tags_for(tc: ToolClass) -> set[str]:
    tags = {f"safety:{tc.cls}"}
    if tc.code_exec:
        tags.add("code-exec")
    return tags


def meta_for(tc: ToolClass) -> dict[str, Any] | None:
    return {REQUIRES_USER_INTERACTION: True} if tc.critical else None


def tool_kwargs(name: str) -> dict[str, Any]:
    """Keyword arguments for ``mcp.tool(fn, **kwargs)``; raises if unclassified."""
    tc = classify(name)
    kw: dict[str, Any] = {
        "annotations": annotations_for(tc),
        "title": tc.title,
        "tags": tags_for(tc),
    }
    meta = meta_for(tc)
    if meta:
        kw["meta"] = meta
    return kw


def merge_kwargs(name: str, supplied: dict[str, Any]) -> dict[str, Any]:
    """Fill in what the lane did not supply; the lane's own values win.

    ``annotations`` and ``meta`` merge key by key, ``tags`` unions.
    """
    base = tool_kwargs(name)
    out = dict(supplied)
    for key in ("annotations", "meta"):
        if key in base:
            merged = dict(base[key])
            merged.update(supplied.get(key) or {})
            out[key] = merged
    out["tags"] = set(base["tags"]) | set(supplied.get("tags") or ())
    out.setdefault("title", base["title"])
    return out


def is_annotated(annotations: Any) -> bool:
    """True when a registered tool carries the explicit hints this module sets.

    ``readOnlyHint`` and ``openWorldHint`` must both be present: the MCP default
    for an unannotated tool is destructive and open-world, so an explicit
    ``False`` is information.
    """
    if annotations is None:
        return False
    get = (
        annotations.get
        if isinstance(annotations, dict)
        else lambda k: getattr(annotations, k, None)
    )
    return get("readOnlyHint") is not None and get("openWorldHint") is not None
