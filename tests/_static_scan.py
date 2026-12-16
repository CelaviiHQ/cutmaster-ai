"""AST scanners shared by the static-analysis tests (L0-F-028).

Each scanner returns {relative_path: count} over ``src/cutmaster_ai``. The shrink-only
baselines live in ``tests/ratchets.json``; ``python tests/_static_scan.py --write``
regenerates them from the current tree (only do that when counts have fallen).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "cutmaster_ai"
RATCHETS = Path(__file__).resolve().parent / "ratchets.json"

# Files that are the one allowed home of a banned pattern.
COMPAT_FILES = {"compat.py"}
JOBWAIT_FILES = {"utils/jobwait.py"}

DISCARDED_RETURN_METHODS = {
    "SetCurrentTimeline",
    "OpenPage",
    "SetClipColor",
    "SaveProject",
    "AddVersion",
    "SetCDL",
    "CopyGrades",
    "AppendToTimeline",
    "AddTrack",
    "SetSetting",
    "SetSettings",
    "SetProperty",
    "SetProperties",
    "SetMetadata",
    "ApplyGradeFromDRX",
    "SetLUT",
    "ImportMedia",
    "CreateTimelineFromClips",
    "AddMarker",
    "DeleteClips",
    "SetCurrentTimecode",
}
SUBPROCESS_FUNCS = {"run", "Popen", "check_output", "check_call", "call"}
ERROR_LITERAL = re.compile(r"^(Error|Failed)\b")
CAMEL = re.compile(r"^[A-Z][A-Za-z0-9]+$")
# Deprecated calling conventions (ground-truth §3): method name -> predicate on the Call.
DEPRECATED_ANY = {
    "GetSetting",
    "GetProperty",
    "SetProperty",
    "SetThirdPartyMetadata",
    "AppendToTimeline",
    "CreateTimelineFromClips",
    "ImportMedia",
    "AddItemListToMediaPool",
    "GetCurrentDatabase",
    "GetDatabaseList",
    "SetCurrentDatabase",
}


def source_files() -> list[Path]:
    out = []
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        if "__pycache__" in rel or rel.startswith("ledger/surfaces"):
            continue
        out.append(p)
    return out


def rel(p: Path) -> str:
    return p.relative_to(SRC).as_posix()


def parse(p: Path) -> ast.AST | None:
    try:
        return ast.parse(p.read_text(encoding="utf-8"))
    except SyntaxError:
        return None  # another agent mid-edit; the import tests will report it


def _method_name(call: ast.Call) -> str | None:
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def _tally(visit) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for p in source_files():
        tree = parse(p)
        if tree is None:
            continue
        n = visit(tree, rel(p))
        if n:
            counts[rel(p)] = n
    return dict(sorted(counts.items()))


# ---- scanners -------------------------------------------------------------------------


def visit_discarded_returns(tree, _r):
    return sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and _method_name(n.value) in DISCARDED_RETURN_METHODS
    )


def visit_subprocess_without_stdin(tree, _r):
    c = 0
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        is_sp = (
            isinstance(f, ast.Attribute)
            and f.attr in SUBPROCESS_FUNCS
            and isinstance(f.value, ast.Name)
            and f.value.id == "subprocess"
        )
        if is_sp and not {"stdin", "input"} & {k.arg for k in n.keywords}:
            c += 1
    return c


def visit_ffmpeg_without_nostdin(tree, _r):
    """List literals whose first element is "ffmpeg" (or ends in ffmpeg) and lack -nostdin."""
    c = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.List) and n.elts:
            first = n.elts[0]
            if isinstance(first, ast.Constant) and first.value == "ffmpeg":
                flags = [e.value for e in n.elts if isinstance(e, ast.Constant)]
                if "-nostdin" not in flags:
                    c += 1
    return c


def visit_bare_hasattr_on_resolve(tree, r):
    if r == "tools/fusion_inspect.py":  # Fusion objects: dir() omits real methods (F-006)
        return 0
    c = 0
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "hasattr"
            and len(n.args) == 2
            and isinstance(n.args[1], ast.Constant)
            and isinstance(n.args[1].value, str)
            and CAMEL.match(n.args[1].value)
        ):
            c += 1
    return c


def visit_stdout_prints(tree, r):
    if r == "doctor.py":  # CLI command, never the stdio server path
        return 0
    return sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        and "file" not in {k.arg for k in n.keywords}
    )


def visit_error_literal_returns(tree, r):
    """``return "Error..."`` / ``return "Failed..."`` (plain or f-string) in tool modules."""
    if not r.startswith(("tools/", "workflows/", "intelligence/", "cutmaster/")):
        return 0
    c = 0
    for n in ast.walk(tree):
        if not isinstance(n, ast.Return) or n.value is None:
            continue
        v = n.value
        text = None
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            text = v.value
        elif isinstance(v, ast.JoinedStr) and v.values:
            head = v.values[0]
            if isinstance(head, ast.Constant) and isinstance(head.value, str):
                text = head.value
        if text and ERROR_LITERAL.match(text):
            c += 1
    return c


def visit_jobstatus_string_compares(tree, r):
    if r in JOBWAIT_FILES:
        return 0
    c = 0
    for n in ast.walk(tree):
        if not isinstance(n, ast.Compare):
            continue
        nodes = [n.left, *n.comparators]
        has_str = any(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in nodes)
        src = ast.dump(n)
        if has_str and "JobStatus" in src:
            c += 1
    return c


def visit_keyword_args_on_resolve_calls(tree, _r):
    """CamelCase method called with keyword arguments (Resolve methods are positional-only).

    Receivers that are imported modules (``types.GenerateContentConfig(...)``) are skipped.
    """
    modules = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            modules.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            modules.update(a.asname or a.name for a in n.names)
    return sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (m := _method_name(n)) is not None
        and CAMEL.match(m)
        and n.keywords
        and not (isinstance(n.func.value, ast.Name) and n.func.value.id in modules)
    )


def visit_deprecated_conventions(tree, r):
    if r in COMPAT_FILES:
        return 0
    c = 0
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        m = _method_name(n)
        if m is None:
            continue
        nargs = len(n.args)
        if (
            m in DEPRECATED_ANY
            or m == "SetSetting"
            and nargs != 4
            or m in {"GetClipProperty", "GetMetadata"}
            and nargs >= 1
            or m == "SetMetadata"
            and nargs == 2
        ):
            c += 1
    return c


def visit_unsupported_index_forms(tree, _r):
    """Always-fail forms: no baseline allowed."""
    c = 0
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        m = _method_name(n)
        if m == "DeleteRenderJobByIndex":
            c += 1
        elif m in {"StartRendering", "GetRenderJobStatus"}:
            for a in n.args:
                if (
                    isinstance(a, ast.Constant)
                    and isinstance(a.value, int)
                    or isinstance(a, ast.Name)
                    and re.search(r"idx|index", a.id, re.I)
                ):
                    c += 1
    return c


SCANNERS = {
    "discarded_returns": lambda: _tally(visit_discarded_returns),
    "subprocess_without_stdin": lambda: _tally(visit_subprocess_without_stdin),
    "ffmpeg_without_nostdin": lambda: _tally(visit_ffmpeg_without_nostdin),
    "bare_hasattr_on_resolve": lambda: _tally(visit_bare_hasattr_on_resolve),
    "stdout_prints": lambda: _tally(visit_stdout_prints),
    "error_literal_returns": lambda: _tally(visit_error_literal_returns),
    "jobstatus_string_compares": lambda: _tally(visit_jobstatus_string_compares),
    "keyword_args_on_resolve_calls": lambda: _tally(visit_keyword_args_on_resolve_calls),
    "deprecated_conventions": lambda: _tally(visit_deprecated_conventions),
}


VISITORS = {n: globals()[f"visit_{n}"] for n in [*SCANNERS, "unsupported_index_forms"]}


def load_ratchets() -> dict:
    return json.loads(RATCHETS.read_text())


if __name__ == "__main__":
    data = {name: fn() for name, fn in SCANNERS.items()}
    if "--write" in sys.argv:
        RATCHETS.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print(f"wrote {RATCHETS}")
    for name, per_file in data.items():
        print(f"{name}: {sum(per_file.values())} in {len(per_file)} files")
    print("unsupported_index_forms:", _tally(visit_unsupported_index_forms))
