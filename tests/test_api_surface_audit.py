"""Phantom-call audit as a blocking check, plus the coverage report (L0-F-027).

Uses the AST scanner in ``scripts/audit_api_surface.py`` against the committed 21.2.1 documented
surface. Four things fail the build:

1. a call to a method absent from its (resolved) class that is not a known phantom, a deprecated
   form routed through ``compat``, or in ``api_audit_allowlist.json``;
2. a surface method that is neither wrapped by any call in ``src/`` nor in the allowlist's
   ``unwrapped`` list (the allowlist is the in-scope unwrapped remainder and may only shrink);
3. a gated method (``GetCDL``, ``GetNodeEnabled``, ``SetNodeLabel``) called with no ``api_has`` /
   ``_requires_method`` reference to it in the same file, unless listed under ``gated_pending``;
4. a ``known_phantoms`` entry at the Phase 2 gate (xfail until then).

Unresolved-receiver calls are counted and reported, never failed. Report coverage with
``python tests/test_api_surface_audit.py --coverage``.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import audit_api_surface as audit  # noqa: E402

ALLOWLIST_PATH = Path(__file__).resolve().parent / "api_audit_allowlist.json"
BUILD = "21.2.1.doc"
OUT_OF_SCOPE_CLASSES = {"PhotoAlbum", "PhotoAlbumItem"}
# Names absent on every build that our source still calls (D7). Blocks the Phase 2 gate.
KNOWN_PHANTOMS = {
    "Project.GetRenderSettings",
    "Graph.AddNode",
    "Graph.SetNodeKeyOutputGain",
    "Timeline.ApplyGradeFromDRX",
}
# Exist from a floor: calls must sit behind an api_has / floor check (F-006).
GATED = {"TimelineItem.GetCDL", "Graph.GetNodeEnabled", "Graph.SetNodeLabel"}
GATE_FUNCS = {"api_has", "_requires_method", "availability"}


def _surface() -> dict:
    return json.loads((audit.SURFACES_DIR / f"{BUILD}.json").read_text())


def _deprecated_symbols() -> set[str]:
    from cutmaster_ai.ledger import traps

    return {t.api_symbol for t in traps.all_traps() if t.status == "deprecated" and t.api_symbol}


def _in_scope_names(data: dict) -> dict[str, set[str]]:
    out = {c: set(m) for c, m in data["classes"].items() if c not in OUT_OF_SCOPE_CLASSES}
    for sym in data.get("scope", {}).get("out_of_scope_methods", []):
        cls, _, name = sym.partition(".")
        out.get(cls, set()).discard(name)
    return out


def _load_allowlist() -> dict:
    return json.loads(ALLOWLIST_PATH.read_text())


def _findings():
    calls = audit.scan()
    classes = _surface()["classes"]
    report = audit.audit(calls, classes)
    return calls, report["absent_on_class"], report


def _key(f: dict) -> str:
    return f"{f['file'].removeprefix('src/cutmaster_ai/')}::{f['class']}.{f['method']}"


def unwrapped(calls: list[dict] | None = None) -> list[str]:
    calls = calls if calls is not None else audit.scan()
    called = {c["method"] for c in calls if c["kind"] not in ("skip",)}
    out = []
    for cls, names in _in_scope_names(_surface()).items():
        out += [f"{cls}.{n}" for n in sorted(names) if n not in called]
    return sorted(out)


def coverage() -> dict:
    calls = audit.scan()
    scope = _in_scope_names(_surface())
    distinct = {n for names in scope.values() for n in names}
    called = {c["method"] for c in calls}
    per_class = {
        cls: (sum(1 for n in names if n in called), len(names))
        for cls, names in sorted(scope.items())
    }
    return {
        "distinct_names": len(distinct),
        "wrapped_names": len(distinct & called),
        "per_class": per_class,
        "unresolved_receiver_calls": sum(1 for c in calls if c["kind"] == "unresolved"),
    }


def test_no_unlisted_phantom_calls():
    _, findings, _ = _findings()
    allow = set(_load_allowlist()["absent_calls"])
    deprecated = _deprecated_symbols()
    bad = []
    for f in findings:
        sym = f"{f['class']}.{f['method']}"
        if f["file"].endswith("/compat.py") or sym in deprecated or sym in KNOWN_PHANTOMS:
            continue
        if _key(f) not in allow:
            bad.append(f"{f['site']}: {sym}")
    assert not bad, f"calls to methods absent from the 21.2.1 surface: {bad}"


def test_known_phantoms_are_still_present_in_the_tree_or_removed_from_the_list():
    """The list may only shrink: a repaired phantom must leave KNOWN_PHANTOMS."""
    _, findings, _ = _findings()
    present = {f"{f['class']}.{f['method']}" for f in findings}
    stale = KNOWN_PHANTOMS - present
    assert not stale, f"repaired; remove from KNOWN_PHANTOMS: {sorted(stale)}"


@pytest.mark.xfail(
    reason="blocks the Phase 2 gate (D7); flips to a plain pass when repaired", strict=False
)
def test_phase2_gate_no_known_phantoms_remain():
    _, findings, _ = _findings()
    present = {f"{f['class']}.{f['method']}" for f in findings}
    assert not (KNOWN_PHANTOMS & present), sorted(KNOWN_PHANTOMS & present)


def test_every_unwrapped_surface_method_is_allowlisted():
    new = sorted(set(unwrapped()) - set(_load_allowlist()["unwrapped"]))
    assert not new, f"surface methods that are neither wrapped nor allowlisted: {new}"


def test_planted_phantom_is_caught(tmp_path):
    src = tmp_path / "x.py"
    src.write_text("def f(project):\n    project.NoSuchMethodAnywhere()\n")
    tree = ast.parse(src.read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call))
    cls, kind = audit.receiver_class(call.func.value)
    assert (cls, kind) == ("Project", "resolved")
    classes = _surface()["classes"]
    assert call.func.attr not in classes["Project"]


def _gate_refs(tree: ast.AST) -> set[str]:
    refs = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            fname = n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
            if fname in GATE_FUNCS:
                refs |= {
                    a.value
                    for a in n.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                }
    return refs


def test_gated_methods_are_called_behind_a_capability_check():
    pending = set(_load_allowlist()["gated_pending"])
    bad = []
    src_root = ROOT / "src" / "cutmaster_ai"
    for path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        refs = _gate_refs(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                for sym in GATED:
                    cls, _, name = sym.partition(".")
                    if n.func.attr == name and name not in refs:
                        rel = path.relative_to(src_root).as_posix()
                        key = f"{rel}::{name}"
                        if key not in pending:
                            bad.append(f"{rel}:{n.lineno} {sym}")
    assert not bad, f"gated method called with no api_has/_requires_method in the file: {bad}"


def test_coverage_report_is_consistent():
    cov = coverage()
    assert cov["distinct_names"] > 300
    assert 0 < cov["wrapped_names"] <= cov["distinct_names"]
    assert "Photo" not in " ".join(cov["per_class"])


def _write_allowlist() -> None:
    calls = audit.scan()
    _, findings, _ = _findings()
    deprecated = _deprecated_symbols()
    absent = sorted(
        {
            _key(f)
            for f in findings
            if not f["file"].endswith("/compat.py")
            and f"{f['class']}.{f['method']}" not in deprecated | KNOWN_PHANTOMS
        }
    )
    pending = sorted(
        {
            f"{f['file'].removeprefix('src/cutmaster_ai/')}::{f['method']}"
            for f in [
                c
                for c in calls
                if f"{c['class']}.{c['method']}" in GATED
                or c["method"] in {s.split(".")[1] for s in GATED}
            ]
        }
    )
    data = {
        "_comment": "Shrink-only baselines for tests/test_api_surface_audit.py (L0-F-027). "
        "absent_calls: resolved-receiver calls absent from their class that are neither known "
        "phantoms nor deprecated forms (receiver mis-resolution). unwrapped: in-scope 21.2.1 "
        "methods no call in src/ wraps yet. gated_pending: gated calls not yet behind api_has.",
        "absent_calls": absent,
        "unwrapped": unwrapped(calls),
        "gated_pending": pending,
    }
    ALLOWLIST_PATH.write_text(json.dumps(data, indent=1) + "\n")
    print(
        f"wrote {ALLOWLIST_PATH}: {len(absent)} absent, {len(data['unwrapped'])} unwrapped, {len(pending)} gated"
    )


if __name__ == "__main__":
    if "--write-allowlist" in sys.argv:
        _write_allowlist()
    else:
        cov = coverage()
        print(f"wrapped {cov['wrapped_names']} of {cov['distinct_names']} in-scope method names")
        for cls, (n, total) in cov["per_class"].items():
            print(f"  {cls}: {n}/{total}")
        print(
            f"unresolved-receiver calls (reported, not failed): {cov['unresolved_receiver_calls']}"
        )
