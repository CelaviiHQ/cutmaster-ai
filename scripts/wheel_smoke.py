#!/usr/bin/env python3
"""Install the built wheel in a clean venv and prove it works (L0-F-033).

Catches 'present for a developer, absent for a user' packaging bugs:

1. build the wheel (``uv build --wheel`` or ``python -m build --wheel``);
2. check the wheel holds the package data (surfaces, ledger data, templates, migrations, the
   built panel directory);
3. create a venv, install the wheel, ``import cutmaster_ai`` with no Resolve;
4. the registered tool count equals ``tests/surface_snapshot.json``;
5. ``python -m cutmaster_ai.doctor --json`` runs offline and prints JSON.

The plugin ZIPs at the repo root are lane L10's; the check that a built plugin ZIP holds
``agents/``, ``hooks/`` and ``skills/`` is L0-S-001 (they are not in the wheel).

    python scripts/wheel_smoke.py [--keep]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "tests" / "surface_snapshot.json"

# (label, predicate on the wheel member names)
REQUIRED = [
    ("ledger surfaces", lambda n: "/ledger/surfaces/" in n and n.endswith(".json")),
    ("ledger data", lambda n: "/ledger/data/" in n and n.endswith(".json")),
    ("dctl templates", lambda n: "/tools/_dctl_templates/" in n),
    ("fuse templates", lambda n: "/tools/_fuse_templates/" in n),
    ("migrations", lambda n: "/migrations/" in n and n.endswith(".sql")),
    ("panel static directory", lambda n: "/http/static/" in n and n.endswith("index.html")),
]
# Present only once the lane that owns them has landed; checked when the source dir exists.
OPTIONAL = [
    ("grade templates", "tools/_grade_templates", lambda n: "/tools/_grade_templates/" in n),
]


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(
        cmd, check=True, text=True, capture_output=True, stdin=subprocess.DEVNULL, **kw
    )


def build_wheel(out: Path) -> Path:
    if shutil.which("uv"):
        run(["uv", "build", "--wheel", "--out-dir", str(out)], cwd=ROOT)
    else:
        run([sys.executable, "-m", "build", "--wheel", "--outdir", str(out)], cwd=ROOT)
    wheels = sorted(out.glob("*.whl"))
    if not wheels:
        raise SystemExit("no wheel was built")
    return wheels[-1]


def check_contents(wheel: Path) -> list[str]:
    names = zipfile.ZipFile(wheel).namelist()
    problems = []
    for label, pred in REQUIRED:
        if not any(pred(n) for n in names):
            problems.append(f"wheel is missing {label}")
    for label, src_rel, pred in OPTIONAL:
        src = ROOT / "src" / "cutmaster_ai" / src_rel
        if (
            src.is_dir()
            and any(p.is_file() for p in src.iterdir())
            and not any(pred(n) for n in names)
        ):
            problems.append(f"wheel is missing {label}")
    return problems


def main(argv: list[str]) -> int:
    work = Path(tempfile.mkdtemp(prefix="cutmaster-wheel-smoke-"))
    try:
        wheel = build_wheel(work / "dist")
        print(f"built {wheel.name}")
        problems = check_contents(wheel)

        venv = work / "venv"
        if shutil.which("uv"):
            run(["uv", "venv", str(venv)])
            py = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
            run(["uv", "pip", "install", "--python", str(py), str(wheel)])
        else:
            run([sys.executable, "-m", "venv", str(venv)])
            py = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
            run([str(py), "-m", "pip", "install", str(wheel)])

        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["CUTMASTER_OFFLINE"] = "1"
        code = (
            "import asyncio, cutmaster_ai\n"
            "from cutmaster_ai.config import mcp\n"
            "print(len(asyncio.run(mcp.list_tools(run_middleware=False))))\n"
        )
        # run from an empty directory so the source tree cannot shadow the installed package
        res = run([str(py), "-c", code], cwd=work, env=env)
        count = int(res.stdout.strip().splitlines()[-1])
        expected = len(json.loads(SNAPSHOT.read_text())["tools"])
        if count != expected:
            problems.append(
                f"installed wheel registers {count} tools, tests/surface_snapshot.json has {expected}"
            )

        doc = subprocess.run(
            [str(py), "-m", "cutmaster_ai.doctor", "--json"],
            cwd=work,
            env=env,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )
        try:
            json.loads(doc.stdout)
        except ValueError:
            problems.append(
                f"doctor --json printed no JSON (exit {doc.returncode}): {doc.stderr[-300:]}"
            )
        if doc.returncode not in (0, 1):
            problems.append(f"doctor --json crashed (exit {doc.returncode})")
    except subprocess.CalledProcessError as exc:
        print(exc.stdout, exc.stderr, sep="\n", file=sys.stderr)
        return 1
    finally:
        if "--keep" not in argv:
            shutil.rmtree(work, ignore_errors=True)
    if problems:
        for p in problems:
            print(f"::error::{p}", file=sys.stderr)
        return 1
    print("wheel smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
