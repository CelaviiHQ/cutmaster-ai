"""L10-F-009: the "Adding a New Tool" snippet in CLAUDE.md must itself be a valid tool."""

import ast
import asyncio
import json
import re
from pathlib import Path

import cutmaster_ai  # noqa: F401  (loads the foundations)
from cutmaster_ai import addressing, config, errors, readback, resolve
from cutmaster_ai.safety import classes

CLAUDE_MD = Path(__file__).resolve().parent.parent / "CLAUDE.md"


def _snippet() -> str:
    text = CLAUDE_MD.read_text()
    section = text.split("## Adding a New Tool", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.S)
    assert len(blocks) == 1, "expected one python block under 'Adding a New Tool'"
    return blocks[0]


def test_snippet_registers_as_a_conforming_annotated_tool():
    src = _snippet()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
    assert fn.name.startswith("cutmaster_") and ast.get_docstring(fn)
    assert [ast.unparse(d) for d in fn.decorator_list] == ["mcp.tool", "safe_resolve_call"]
    assert ast.unparse(fn.returns) == "str"

    scratch = config._ClassifiedFastMCP("scratch")
    ns = {
        "mcp": scratch,
        "json": json,
        "safe_resolve_call": errors.safe_resolve_call,
        "_requires_method": errors._requires_method,
        "_boilerplate": resolve._boilerplate,
        "resolve_item": addressing.resolve_item,
        "verify_by_readback": readback.verify_by_readback,
    }
    exec(compile(src, "<CLAUDE.md snippet>", "exec"), ns)  # noqa: S102
    (tool,) = asyncio.run(scratch.list_tools())
    assert tool.name == fn.name
    assert tool.annotations is not None and tool.annotations.readOnlyHint is False
    assert tool.title and tool.tags == {"safety:" + classes.class_of(fn.name)}
