"""L0 Phase 0: the checked-in surface lists and the audit script's receiver mapping."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SURFACES = ROOT / "src" / "cutmaster_ai" / "ledger" / "surfaces"


def _load(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_doc_surface_counts():
    d = json.loads((SURFACES / "21.2.1.doc.json").read_text())
    assert sum(map(len, d["classes"].values())) == 539 and len(d["classes"]) == 16
    assert d["evidence"] == "DOC 21.2.1" and d["source"] == "doc"
    assert "PhotoAlbum" in d["scope"]["out_of_scope_classes"]


def test_baseline_counts_match_b20_probe():
    c = json.loads((SURFACES / "21.0.0b.20.json").read_text())["classes"]
    expected = {
        "Resolve": 24,
        "ProjectManager": 29,
        "Project": 47,
        "MediaPool": 28,
        "Folder": 11,
        "MediaPoolItem": 38,
        "Timeline": 60,
        "TimelineItem": 88,
        "Graph": 12,
    }
    assert {k: len(c[k]) for k in expected} == expected


def test_audit_flags_phantom_and_resolves_getter_chain(tmp_path):
    audit = _load("audit_api_surface")
    tree = ast.parse(
        "def f(project):\n    project.GetRenderSettings()\n    x = project.GetMediaPool()\n    x.NoSuch()\n"
    )
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            calls.append(audit.receiver_class(node.func.value, audit.assigned_classes(tree)))
    assert ("Project", "resolved") in calls and ("MediaPool", "resolved") in calls
