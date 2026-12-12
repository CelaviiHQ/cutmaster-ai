#!/usr/bin/env python3
"""Phantom-call audit: Resolve method calls in src/ against the recorded surface (L0-G-004).

AST-scans ``src/cutmaster_ai/**/*.py`` for ``<receiver>.<CamelCase>(...)`` and
``getattr(x, "CamelCase")``, maps the receiver to a Resolve class by variable
name (and by the getter that produced it), and checks the method against a
ledger surface file. Diagnostic only: always exits 0 (the blocking CI mode is F-027).

  python scripts/audit_api_surface.py                       # both builds, markdown
  python scripts/audit_api_surface.py --build 21.2.1.7      # one surface file
  python scripts/audit_api_surface.py --json
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import ROOT, SURFACES_DIR  # noqa: E402

SRC = ROOT / "src" / "cutmaster_ai"

VAR_CLASS = {
    "resolve": "Resolve",
    "_resolve": "Resolve",
    "pm": "ProjectManager",
    "project_manager": "ProjectManager",
    "project": "Project",
    "proj": "Project",
    "ms": "MediaStorage",
    "storage": "MediaStorage",
    "mp": "MediaPool",
    "media_pool": "MediaPool",
    "mediaPool": "MediaPool",
    "pool": "MediaPool",
    "folder": "Folder",
    "root": "Folder",
    "sub": "Folder",
    "clip": "MediaPoolItem",
    "mp_item": "MediaPoolItem",
    "mpi": "MediaPoolItem",
    "mediaPoolItem": "MediaPoolItem",
    "tl": "Timeline",
    "timeline": "Timeline",
    "new_tl": "Timeline",
    "source_tl": "Timeline",
    "inner_tl": "Timeline",
    "dup": "Timeline",
    "item": "TimelineItem",
    "inner_item": "TimelineItem",
    "tl_item": "TimelineItem",
    "graph": "Graph",
    "gallery": "Gallery",
    "album": "GalleryStillAlbum",
    "group": "ColorGroup",
}
GETTER_CLASS = {
    "GetProjectManager": "ProjectManager",
    "GetCurrentProject": "Project",
    "GetMediaPool": "MediaPool",
    "GetMediaStorage": "MediaStorage",
    "GetCurrentTimeline": "Timeline",
    "GetRootFolder": "Folder",
    "GetCurrentFolder": "Folder",
    "GetGallery": "Gallery",
    "GetNodeGraph": "Graph",
    "GetCurrentVideoItem": "TimelineItem",
    "GetPreClipNodeGraph": "Graph",
    "GetPostClipNodeGraph": "Graph",
    "GetCurrentStillAlbum": "GalleryStillAlbum",
    "GetMediaPoolItem": "MediaPoolItem",
}
# Helpers that take (receiver, "MethodName", ...) and make the call (compat.py).
COMPAT_CALLERS = {"_try", "_set_metadata_like"}
FUSION_RECEIVERS = {
    "comp",
    "tool",
    "inp",
    "fusion",
    "keyer",
    "Comp",
    "Tool",
    "c",
    "t",
    "s",
    "obj",
    "current",
    "candidate",
    "a",
}
SKIP_RECEIVERS = {
    "asyncio",
    "subprocess",
    "types",
    "threading",
    "tempfile",
    "ast",
    "zipfile",
    "logging",
    "contextvars",
    "genai",
    "np",
    "os",
    "json",
    "re",
    "sys",
    "shutil",
}

# Names the plan tracks, with the 21.2.1 DOC verdict (ground-truth §2); the live column is measured.
KNOWN = {
    "Project.GetRenderSettings": "absent on every build",
    "Graph.AddNode": "absent on every build",
    "Graph.SetNodeKeyOutputGain": "absent on every build",
    "TimelineItem.GetCDL": "exists from 21.2: gate by floor, do not remove",
    "Graph.GetNodeEnabled": "exists from 21.2: gate by floor, do not remove",
    "Graph.SetNodeLabel": "exists from 21.1.2: gate by floor, do not remove",
    "Project.SaveProject": "wrong object: ProjectManager.SaveProject is the real one",
    "Timeline.ApplyGradeFromDRX": "absent from the stub",
    "TimelineItem.AddKeyframe": "absent from the stub",
    "TimelineItem.GetKeyframes": "absent from the stub",
    "TimelineItem.EnableVoiceIsolationState": "absent from the stub (SetVoiceIsolationState, 20.1)",
}


def assigned_classes(scope: ast.AST) -> dict[str, str]:
    """``x = <...>.GetMediaPoolItem()`` style assignments inside one function: x -> class."""
    out: dict[str, str] = {}
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr in GETTER_CLASS
        ):
            out[node.targets[0].id] = GETTER_CLASS[node.value.func.attr]
    return out


def receiver_class(node: ast.expr, local: dict[str, str] | None = None) -> tuple[str | None, str]:
    """Return (class or None, kind). kind: resolved | fusion | skip | unresolved."""
    if isinstance(node, ast.Name):
        n = node.id
        if local and n in local:
            return local[n], "resolved"
        if n in SKIP_RECEIVERS:
            return None, "skip"
        if n in FUSION_RECEIVERS and n not in VAR_CLASS:
            return None, "fusion"
        if n in VAR_CLASS:
            return VAR_CLASS[n], "resolved"
        if n in {
            "Timeline",
            "TimelineItem",
            "MediaPool",
            "MediaPoolItem",
            "ProjectManager",
            "Graph",
        }:
            return n, "resolved"
        return None, "unresolved"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in GETTER_CLASS
    ):
        return GETTER_CLASS[node.func.attr], "resolved"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"get_resolve", "_get_resolve"}
    ):
        return "Resolve", "resolved"
    return None, "unresolved"


def scan() -> list[dict]:
    calls = []
    for path in sorted(SRC.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError:
            continue
        rel = str(path.relative_to(ROOT))
        scope_of: dict[int, dict[str, str]] = {}
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                loc = assigned_classes(fn)
                for sub in ast.walk(fn):
                    scope_of[id(sub)] = loc
        call_funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for node in ast.walk(tree):
            local = scope_of.get(id(node))
            if (
                isinstance(node, ast.Attribute)
                and id(node) not in call_funcs
                and isinstance(node.ctx, ast.Load)
                and node.attr[:1].isupper()
                and not node.attr.isupper()
            ):
                # a bound method used as a value (`fn = resolve.ExportRenderPreset`,
                # `a if x else b`): the call happens elsewhere, but it is still wrapped
                cls, kind = receiver_class(node.value, local)
                if kind == "resolved":
                    calls.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "method": node.attr,
                            "receiver": ast.unparse(node.value)[:40],
                            "class": cls,
                            "kind": kind,
                            "via": "ref",
                        }
                    )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in COMPAT_CALLERS
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and node.args[1].value[:1].isupper()
                and not node.args[1].value.isupper()
            ):
                # compat.py reaches Resolve through `_try(obj, "Method", ...)`
                cls, kind = receiver_class(node.args[0], local)
                calls.append(
                    {
                        "file": rel,
                        "line": node.lineno,
                        "method": node.args[1].value,
                        "receiver": ast.unparse(node.args[0])[:40],
                        "class": cls,
                        "kind": kind,
                        "via": node.func.id,
                    }
                )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr[:1].isupper()
                and not node.func.attr.isupper()
            ):
                cls, kind = receiver_class(node.func.value, local)
                recv = ast.unparse(node.func.value)[:40]
                calls.append(
                    {
                        "file": rel,
                        "line": node.lineno,
                        "method": node.func.attr,
                        "receiver": recv,
                        "class": cls,
                        "kind": kind,
                    }
                )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and node.args[1].value[:1].isupper()
                and not node.args[1].value.isupper()
            ):
                cls, kind = receiver_class(node.args[0], local)
                calls.append(
                    {
                        "file": rel,
                        "line": node.lineno,
                        "method": node.args[1].value,
                        "receiver": ast.unparse(node.args[0])[:40],
                        "class": cls,
                        "kind": kind,
                        "via": "getattr",
                    }
                )
    return calls


def load_surface(build: str) -> dict:
    return json.loads((SURFACES_DIR / f"{build}.json").read_text())["classes"]


def audit(calls: list[dict], classes: dict) -> dict:
    all_names = {n for ns in classes.values() for n in ns}
    findings, unresolved, unknown_names = [], defaultdict(list), defaultdict(list)
    for c in calls:
        if c["kind"] in ("fusion", "skip"):
            continue
        site = f"{c['file']}:{c['line']}"
        if c["kind"] == "resolved":
            cls = c["class"]
            cls_names = classes.get(cls) or classes.get(
                "Graph_timeline" if cls == "Graph" else cls, []
            )
            if cls in classes and c["method"] not in cls_names:
                findings.append({**c, "site": site})
        else:
            unresolved[c["method"]].append(site)
            if c["method"] not in all_names:
                unknown_names[c["method"]].append(site)
    return {
        "absent_on_class": findings,
        "unresolved_count": sum(len(v) for v in unresolved.values()),
        "unresolved_unknown_name": {k: v for k, v in sorted(unknown_names.items())},
    }


def known_rows(classes: dict) -> list[tuple[str, bool, str]]:
    rows = []
    for key, verdict in KNOWN.items():
        cls, name = key.split(".")
        rows.append((key, name in classes.get(cls, []), verdict))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--build",
        action="append",
        help="surface file stem; default: 21.0.0b.20 and the newest live 21.2.1.*",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    builds = args.build
    if not builds:
        live = sorted(p.stem for p in SURFACES_DIR.glob("21.2.1.*.json") if p.stem != "21.2.1.doc")
        builds = ["21.0.0b.20", live[-1] if live else "21.2.1.doc"]
    calls = scan()
    report = {"calls_scanned": len(calls), "builds": {}}
    for b in builds:
        classes = load_surface(b)
        r = audit(calls, classes)
        r["known"] = [{"name": k, "present": p, "documented": v} for k, p, v in known_rows(classes)]
        report["builds"][b] = r
    if args.json:
        print(json.dumps(report, indent=1))
        return 0
    print(f"# Phantom-call audit: {len(calls)} CamelCase calls scanned\n")
    for b, r in report["builds"].items():
        print(f"## {b}\n")
        print("| Name | In surface | Documented verdict (DOC 21.2.1) |\n|---|---|---|")
        for k in r["known"]:
            print(
                f"| `{k['name']}` | {'present' if k['present'] else 'absent'} | {k['documented']} |"
            )
        print(f"\nResolved-receiver calls absent from their class: {len(r['absent_on_class'])}")
        for f in r["absent_on_class"]:
            print(f"- `{f['class']}.{f['method']}` at {f['site']} (receiver `{f['receiver']}`)")
        print(
            f"\nUnresolved receivers: {r['unresolved_count']} calls; names in no class of this build:"
        )
        for n, sites in r["unresolved_unknown_name"].items():
            print(f"- `{n}`: {', '.join(sites[:4])}{' ...' if len(sites) > 4 else ''}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
