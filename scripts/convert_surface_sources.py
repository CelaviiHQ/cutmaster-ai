#!/usr/bin/env python3
"""Convert the research captures to the ledger surface schema (L0-G-002, G-012).

  21.0.0b.20.json   from research/work/probe.json + constants_live.json (LIVE b.20)
  21.2.1.doc.json   from research/resolve-surface-21.2.1-stub.json (DOC 21.2.1)

Names only (Q3): no signatures, docstrings or README text. The inputs live under
the git-ignored ``Implementation/`` tree; the outputs are tracked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import ROOT, SURFACES_DIR  # noqa: E402

RESEARCH = ROOT / "Implementation" / "cutmaster_ai" / "v7" / "research"
PHOTO_CLASSES = ["PhotoAlbum", "PhotoAlbumItem"]  # ruling 14


def photo_methods(classes: dict) -> list[str]:
    return sorted(
        f"{c}.{n}"
        for c, ns in classes.items()
        if c not in PHOTO_CLASSES
        for n in ns
        if "Photo" in n
    )


def write(name: str, data: dict) -> None:
    SURFACES_DIR.mkdir(parents=True, exist_ok=True)
    (SURFACES_DIR / name).write_text(json.dumps(data, indent=1) + "\n")
    print(
        f"wrote {name}: {sum(len(v) for v in data['classes'].values())} names in {len(data['classes'])} classes"
    )


def baseline() -> None:
    probe = json.loads((RESEARCH / "work" / "probe.json").read_text())
    consts = json.loads((RESEARCH / "work" / "constants_live.json").read_text())
    classes = {k: v for k, v in probe.items() if isinstance(v, list)}
    # probe.json calls the timeline graph "Graph_timeline"; the item graph is "Graph".
    classes["Graph_timeline"] = classes.pop("Graph_timeline", [])
    write(
        "21.0.0b.20.json",
        {
            "schema": 1,
            "build": "21.0.0b.20",
            "source": "live",
            "evidence": "LIVE 21.0.0b.20",
            "captured_utc": "2026-12-12",
            "note": "Read-only capture by research agents. No colour group existed, so ColorGroup and group graphs are absent; "
            "Graph_timeline is the Timeline.GetNodeGraph() object, Graph the item graph.",
            "classes": dict(sorted(classes.items())),
            "constants": {k: v for k, v in sorted(consts.items()) if v is not None},
            "constants_absent": sorted(k for k, v in consts.items() if v is None),
            "scope": {
                "out_of_scope_classes": PHOTO_CLASSES,
                "out_of_scope_methods": photo_methods(classes),
            },
        },
    )


def doc_2121() -> None:
    stub = json.loads((RESEARCH / "resolve-surface-21.2.1-stub.json").read_text())
    classes = {k: sorted(v) for k, v in stub["methods"].items()}
    write(
        "21.2.1.doc.json",
        {
            "schema": 1,
            "build": "21.2.1",
            "source": "doc",
            "evidence": "DOC 21.2.1",
            "note": "Names derived from Blackmagic's 21.2.1 scripting stub (build 21.2.10007). Never LIVE evidence.",
            "classes": dict(sorted(classes.items())),
            "since": {
                "added_since_21.1_stub": sorted(stub["added_since_21.1_stub"]),
                "removed_since_21.1_stub": sorted(stub["removed_since_21.1_stub"]),
            },
            "scope": {
                "out_of_scope_classes": PHOTO_CLASSES,
                "out_of_scope_methods": photo_methods(classes),
            },
        },
    )


if __name__ == "__main__":
    baseline()
    doc_2121()
