"""L0-F-045: the committed classes.json equals a fresh export."""

import asyncio
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location(
        "export_safety_classes", ROOT / "scripts" / "export_safety_classes.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_classes_json_is_current():
    mod = _script()
    fresh = mod.render(mod.registered_names())
    assert mod.OUT.read_text() == fresh, "run: python scripts/export_safety_classes.py"


def test_classes_json_lists_every_tool_with_the_keys_the_hooks_read():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    data = json.loads(_script().OUT.read_text())
    assert set(data) == names
    assert set(next(iter(data.values()))) == {
        "class",
        "destructive",
        "open_world",
        "code_exec",
        "snapshot",
        "confirm",
    }
    assert data["cutmaster_copy_grades"]["confirm"] is True
    assert data["cutmaster_execute_python"]["code_exec"] is True
