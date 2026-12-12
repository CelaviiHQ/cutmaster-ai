"""L5-R-014: a value write never sits inside a ``comp.Lock()`` region.

A locked write reads back correctly and is ignored at render (Resolve 19.1 to 21.0,
measured upstream). Structural edits (``AddTool``, ``ConnectInput``) may lock.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "cutmaster_ai"

#: Calls that write a value, an expression, a modifier or a keyframe.
VALUE_WRITE_CALLS = {
    "SetInput",
    "SetExpression",
    "AddModifier",
    "SetKeyFrames",
    "write_input",
    "confirm_write",
    "set_keyframe",
}


def _modules() -> list[Path]:
    files = sorted((SRC / "tools").glob("fusion*.py"))
    for rel in ("workflows/chroma_key.py", "workflows/titles.py", "tools/script_plugins.py"):
        if (SRC / rel).exists():
            files.append(SRC / rel)
    return files


def _call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def violations(source: str, filename: str = "<src>") -> list[str]:
    """Value writes between a ``.Lock()`` and the next ``.Unlock()`` in the same function."""
    out: list[str] = []
    tree = ast.parse(source, filename)
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        events: list[tuple[int, int, str]] = []
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                name = _call_name(n)
                if name == "Lock":
                    events.append((n.lineno, n.col_offset, "lock"))
                elif name == "Unlock":
                    events.append((n.lineno, n.col_offset, "unlock"))
                elif name in VALUE_WRITE_CALLS:
                    events.append((n.lineno, n.col_offset, f"write:{name}"))
            elif isinstance(n, ast.Assign | ast.AugAssign):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(t, ast.Subscript) for t in targets):
                    events.append((n.lineno, n.col_offset, "write:subscript"))
        locked = False
        for line, _col, kind in sorted(events):
            if kind == "lock":
                locked = True
            elif kind == "unlock":
                locked = False
            elif locked:
                out.append(f"{filename}:{line} {kind} inside Lock() in {fn.name}")
    return out


def test_guard_catches_a_locked_value_write():
    bad = (
        "def f(comp, tool):\n"
        "    comp.Lock()\n"
        "    try:\n"
        "        tool.SetInput('XBlurSize', 5)\n"
        "    finally:\n"
        "        comp.Unlock()\n"
    )
    assert violations(bad)
    bad2 = "def f(comp, tool):\n    comp.Lock()\n    tool['Size'] = 1\n    comp.Unlock()\n"
    assert violations(bad2)


def test_guard_allows_structural_edits_and_unlocked_writes():
    ok = (
        "def f(comp, tool):\n"
        "    comp.Lock()\n"
        "    tool = comp.AddTool('Blur')\n"
        "    tool.ConnectInput('Input', None)\n"
        "    comp.Unlock()\n"
        "    tool.SetInput('XBlurSize', 5)\n"
    )
    assert violations(ok) == []


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_no_value_write_under_lock(path):
    assert violations(path.read_text(), path.name) == []


def test_module_list_is_not_empty():
    names = {p.name for p in _modules()}
    assert {"fusion.py", "fusion_inspect.py", "chroma_key.py"} <= names
