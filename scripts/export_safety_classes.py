#!/usr/bin/env python
"""Write src/cutmaster_ai/safety/classes.json for the hook generator (L0-F-045).

Usage: python scripts/export_safety_classes.py [--check]
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src" / "cutmaster_ai" / "safety" / "classes.json"


def build(names) -> dict:
    from cutmaster_ai.safety.classes import classify_all
    from cutmaster_ai.safety.destructive import REGISTRY

    out = {}
    for name, tc in classify_all(names).items():
        entry = REGISTRY.get(name)
        out[name] = {
            "class": tc.cls,
            "destructive": tc.destructive,
            "open_world": tc.open_world,
            "code_exec": tc.code_exec,
            "snapshot": entry.snapshot if entry else "none",
            "confirm": bool(entry and entry.confirm),
        }
    return out


def registered_names() -> list[str]:
    import asyncio

    import cutmaster_ai  # noqa: F401  (imports every tool module)
    from cutmaster_ai.config import mcp

    return [t.name for t in asyncio.run(mcp.list_tools(run_middleware=False))]


def render(names) -> str:
    return json.dumps(build(names), indent=2, sort_keys=True) + "\n"


def main(argv) -> int:
    text = render(registered_names())
    if "--check" in argv:
        return 0 if OUT.exists() and OUT.read_text() == text else 1
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
