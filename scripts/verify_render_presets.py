#!/usr/bin/env python3
"""Check every ``constants.RENDER_PRESETS`` entry against the connected Resolve (read-only).

Calls ``Project.GetRenderFormats()`` and ``GetRenderCodecs(format)`` only; both
return ``{description: id}``.  Prints a markdown table (for ``api_verification.md``)
and exits 1 when a preset's format or codec id is absent on this build.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _resolve_conn import connect  # noqa: E402

from cutmaster_ai.constants import RENDER_PRESETS  # noqa: E402


def check(project) -> list[tuple[str, str, str, str]]:
    formats = project.GetRenderFormats() or {}
    format_ids = {str(v).lower(): k for k, v in formats.items()}
    rows = []
    for name, spec in sorted(RENDER_PRESETS.items()):
        fmt, codec = spec["format"], spec["codec"]
        if fmt.lower() not in format_ids:
            rows.append((name, fmt, codec, "format id absent"))
            continue
        codecs = project.GetRenderCodecs(fmt) or {}
        if not codecs:
            rows.append((name, fmt, codec, "format exposes no codec list"))
        elif codec not in {str(v) for v in codecs.values()}:
            rows.append(
                (name, fmt, codec, f"codec id absent (has: {', '.join(map(str, codecs.values()))})")
            )
        else:
            rows.append((name, fmt, codec, "ok"))
    return rows


def main() -> int:
    resolve = connect()
    project = resolve.GetProjectManager().GetCurrentProject()
    if not project:
        sys.exit("no project open")
    print(f"Resolve {resolve.GetVersionString()}")
    print("| preset | format | codec | verdict |\n|---|---|---|---|")
    rows = check(project)
    for r in rows:
        print("| " + " | ".join(r) + " |")
    return 0 if all(r[3] == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
