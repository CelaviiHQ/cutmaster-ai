"""Registered-tool structure checks (L0-F-028 items 8-10, L0-F-044)."""

from __future__ import annotations

import ast
import asyncio
import inspect
import typing

import pytest
from _static_scan import SRC, parse, source_files

import cutmaster_ai  # noqa: F401  triggers tool registration
from cutmaster_ai.config import mcp

# Tools allowed to return something other than ``str`` (L7's image tools), by name.
NON_STR_RETURN_ALLOWLIST = {
    "cutmaster_capture_frame",
    "cutmaster_contact_sheet",
    "cutmaster_cut_build",  # L8-E-035: returns the report and the cut sheet image
    "cutmaster_generate_look_reference",  # L7-O-011: returns the raw frame and the reference
    "cutmaster_review_cuts",
    "cutmaster_run_destructive",  # L0-S-006: the proxies return the target's own ToolResult
    "cutmaster_run_read",
    "cutmaster_run_write",
}
NAME_LIMIT = 64
COMPOSED_PREFIX = "mcp__plugin_cutmaster-ai_cutmaster-ai__"  # 39 characters


def _tools():
    return asyncio.run(mcp.list_tools())


def _is_tool_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "mcp"
        and target.attr == "tool"
    )


def test_ast_tool_count_equals_registered_count():
    """A decorator landing on a helper (or a duplicate name) cannot silently drop a tool."""
    declared: set[str] = set()
    for path in source_files():
        tree = parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and any(
                _is_tool_decorator(d) for d in node.decorator_list
            ):
                declared.add(node.name)
    registered = {t.name for t in _tools()}
    # plugins (entry points) may add tools; only the in-tree names are compared
    missing = declared - registered
    assert not missing, f"@mcp.tool functions that never registered: {sorted(missing)}"


def test_tool_names_fit_the_name_limit():
    too_long = [t.name for t in _tools() if len(t.name) > NAME_LIMIT]
    assert not too_long, f"tool names over {NAME_LIMIT} characters: {too_long}"


def test_composed_tool_names_reported_against_limit():
    """Warning only until Claude Code's behaviour on over-long composed names is verified."""
    over = [t.name for t in _tools() if len(COMPOSED_PREFIX) + len(t.name) > NAME_LIMIT]
    if over:
        pytest.skip(f"{len(over)} composed names exceed {NAME_LIMIT} (warning only): {over[:5]}")


def _null_ok(schema: dict) -> bool:
    if schema.get("type") == "null":
        return True
    t = schema.get("type")
    if isinstance(t, list) and "null" in t:
        return True
    for key in ("anyOf", "oneOf"):
        if any(_null_ok(s) for s in schema.get(key, []) if isinstance(s, dict)):
            return True
    return False


def test_parameter_with_null_default_accepts_null():
    bad = []
    for tool in _tools():
        props = (tool.parameters or {}).get("properties", {})
        for pname, schema in props.items():
            if "default" in schema and schema["default"] is None and not _null_ok(schema):
                bad.append(f"{tool.name}.{pname}")
    assert not bad, f"null default but schema rejects null: {bad}"


def _return_is_str(fn) -> bool:
    try:
        ann = typing.get_type_hints(fn).get("return", inspect.Signature.empty)
    except Exception:  # unresolved forward refs in third-party modules
        ann = inspect.signature(fn).return_annotation
    return ann is str or ann == "str" or ann is inspect.Signature.empty


def test_non_str_returns_only_on_the_image_tools():
    offenders = []
    for tool in _tools():
        fn = getattr(tool, "fn", None)
        if fn is None or tool.name in NON_STR_RETURN_ALLOWLIST:
            continue
        if not _return_is_str(fn):
            offenders.append(tool.name)
    assert not offenders, f"tools returning something other than str: {offenders}"


def test_allowlisted_image_tools_use_output_schema_none():
    """L7 measured that ``structured_output=`` is rejected; ``output_schema=None`` is the form."""
    for path in SRC.rglob("*.py"):
        text = path.read_text()
        assert "structured_output=" not in text or "tests" in str(path), path
    for tool in _tools():
        if tool.name in NON_STR_RETURN_ALLOWLIST:
            assert getattr(tool, "output_schema", None) is None, tool.name
