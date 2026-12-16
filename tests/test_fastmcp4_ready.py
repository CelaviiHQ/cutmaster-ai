"""Ban, today, the FastMCP APIs that 4.0 removes (L0-F-002; D5: stay on 3.4.x until 4 is planned).

Only ``from fastmcp import FastMCP``, ``@mcp.tool`` and ``@mcp.resource`` are used now. Also
asserts that annotation dicts are built only in ``safety/annotations.py`` and ``ToolError`` is
imported only in ``errors.py``, so a rename is a one-file change.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = [ROOT / "src", ROOT / "tests"]
SELF = {Path(__file__).resolve(), Path(__file__).resolve().with_name("test_fastmcp_contract.py")}

BANNED = [
    "add_tool_transformation",
    "remove_tool_transformation",
    "as_proxy",
    "import_server",
    "mount(prefix=",
    "FASTMCP_DECORATOR_MODE",
    "remove_tool(",
    "fastmcp.server.proxy",
    "ctx.sample",
    "ctx.list_roots",
    "ctx.elicit",
    "sampling_handler",
    "from mcp.server.fastmcp",
]
BANNED_RE = [
    (r"\bserializer\s*=", "tool serializer="),
    (r"\bexclude_args\s*=", "tool exclude_args="),
    (r"""Client\(\s*["'][^"']*\.(py|json)["']""", "Client(<str path>)"),
]


def _files():
    for base in SCAN_DIRS:
        for p in base.rglob("*.py"):
            if "__pycache__" in p.parts or p.resolve() in SELF:
                continue
            yield p


def find_violations(text: str) -> list[str]:
    found = [tok for tok in BANNED if tok in text]
    found += [label for pat, label in BANNED_RE if re.search(pat, text)]
    return found


def test_tree_uses_no_api_that_fastmcp_4_removes():
    bad = {}
    for p in _files():
        v = find_violations(p.read_text())
        if v:
            bad[str(p.relative_to(ROOT))] = v
    assert not bad, bad


@pytest.mark.parametrize("token", [*BANNED, "serializer=str", "Client('server.py')"])
def test_each_banned_token_fails_when_planted(token):
    assert find_violations(f"x = 1\n{token}\n"), token


def _tool_error_importers():
    for p in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and "fastmcp.exceptions" in node.module
                and any(a.name == "ToolError" for a in node.names)
            ):
                yield p.relative_to(ROOT / "src" / "cutmaster_ai").as_posix()


def test_tool_error_is_imported_only_in_errors_py():
    # a lazy import inside a function counts too
    assert set(_tool_error_importers()) <= {"errors.py", "_error_experiment.py"}


def test_annotation_dicts_are_built_only_in_safety_annotations():
    offenders = []
    for p in (ROOT / "src").rglob("*.py"):
        rel = p.relative_to(ROOT / "src" / "cutmaster_ai").as_posix()
        if rel == "safety/annotations.py":
            continue
        text = p.read_text()
        if re.search(r"\bToolAnnotations\b|\bannotations\s*=\s*\{", text):
            offenders.append(rel)
    assert not offenders, offenders
