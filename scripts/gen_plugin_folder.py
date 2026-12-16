#!/usr/bin/env python3
"""Generate the committed plugin folder ``plugins/cutmaster-ai/`` (L10-S-003, L10-S-061).

The Claude plugin directory reads and scans one folder, and a relative-path marketplace source
copies one folder. Pointing both at the repository root would ship 700+ files, a dev
``.mcp.json`` and ``CLAUDE.md``; pointing them at this folder ships about forty.

    python3 scripts/gen_plugin_folder.py            # write plugins/cutmaster-ai/
    python3 scripts/gen_plugin_folder.py --check    # exit 1 when the committed folder differs
    python3 scripts/gen_plugin_folder.py --out DIR  # write the complete folder to DIR instead

Derived from the repository (never edit these inside the folder):

    .claude-plugin/plugin.json   the root manifest with the server launched from a lockfile and
                                 the icon path the directory expects
    .claude-plugin/icon.png, skills/, agents/, hooks/, LICENSE
                                 byte copies; ``hooks/guard.py`` loses the dev-only
                                 ``--post-format`` branch (it runs ruff through ``subprocess``)

Maintained by hand inside the folder (kept as they are; ``--check`` verifies them elsewhere):

    README.md        what the plugin needs and what leaves the machine
    pyproject.toml   the one dependency, pinned to the release in the repo ``pyproject.toml``
    uv.lock          ``uv lock`` run in the folder; ``scripts/bump_version.py`` re-locks it
    server.py        starts the locked release's server

Symlinks are not an option (the directory blocks them), hence copies. Standard library only.
"""

from __future__ import annotations

import argparse
import difflib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "plugins" / "cutmaster-ai"
SOURCE_MANIFEST = ROOT / ".claude-plugin" / "plugin.json"

DIRECTORIES = ("skills", "agents", "hooks")
HAND_FILES = ("README.md", "pyproject.toml", "uv.lock", "server.py")
SKIP_NAMES = {".DS_Store"}
SKIP_DIRS = {"__pycache__"}

SERVER_KEY = "cutmaster-ai"
ICON = "./.claude-plugin/icon.png"
# The documented directory entry for a Python server (pre-submission checklist): the lock is the
# only source of the code that runs, nothing is built, no config or Python is fetched.
LAUNCH_ARGS = [
    "run",
    "--directory",
    "${CLAUDE_PLUGIN_ROOT}",
    "--project",
    "${CLAUDE_PLUGIN_ROOT}",
    "--frozen",
    "--isolated",
    "--no-dev",
    "--no-build",
    "--no-config",
    "--no-python-downloads",
    "${CLAUDE_PLUGIN_ROOT}/server.py",
]

# guard.py text removed from the shipped copy. Each piece must match exactly once, so a change to
# hooks/guard.py that moves them fails loudly here (and in tests/test_plugin_folder.py).
GUARD_CUTS = (
    ("import shutil\nimport subprocess\n", ""),
    (
        "protects this repository's own keys, not a user's project.  `--post-format` is the ruff\n"
        "formatter for dev sessions.  The source-media and frame-evidence checks live in\n"
        "`hooks/_media.py` and `hooks/_frames.py`.\n",
        "protects this repository's own keys, not a user's project.  The source-media and\n"
        "frame-evidence checks live in `hooks/_media.py` and `hooks/_frames.py`.\n",
    ),
    (
        "def post_format(event: dict) -> int:\n"
        '    args = event.get("tool_input") or {}\n'
        '    path = args.get("file_path") if isinstance(args, dict) else None\n'
        '    ruff = shutil.which("ruff")\n'
        '    if isinstance(path, str) and path.endswith(".py") and os.path.isfile(path) and ruff:\n'
        '        subprocess.run([ruff, "format", "--quiet", path], capture_output=True)\n'
        "        out = subprocess.run(\n"
        '            [ruff, "check", "--fix", "--quiet", path], capture_output=True, text=True\n'
        "        )\n"
        "        if out.stdout.strip():\n"
        "            print(out.stdout.strip()[-800:], file=sys.stderr)\n"
        "    return 0\n"
        "\n"
        "\n",
        "",
    ),
    (
        '        if "--post-format" in argv:\n            return post_format(event)\n',
        "",
    ),
)


def shipped_manifest(source: dict) -> dict:
    """The root manifest with the lockfile launcher and the directory icon path."""
    data = json.loads(json.dumps(source))
    data["icon"] = ICON
    server = data["mcpServers"][SERVER_KEY]
    server["command"] = "uv"
    server["args"] = list(LAUNCH_ARGS)
    return data


def manifest_text(data: dict) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def shipped_guard(text: str) -> str:
    for old, new in GUARD_CUTS:
        if text.count(old) != 1:
            raise SystemExit(
                "hooks/guard.py changed: scripts/gen_plugin_folder.py cannot cut its "
                f"dev-only --post-format branch (no unique match for {old[:48]!r}...)"
            )
        text = text.replace(old, new)
    compile(text, "guard.py", "exec")
    return text


def _copy_tree(src: Path, dst: Path) -> None:
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_dir() or SKIP_NAMES & set(rel.parts) or SKIP_DIRS & set(rel.parts):
            continue
        if path.suffix == ".pyc":
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def build(dest: Path, hand_from: Path = FOLDER) -> None:
    """Write the complete folder to ``dest``; hand-maintained files come from ``hand_from``."""
    dest.mkdir(parents=True, exist_ok=True)
    manifest = shipped_manifest(json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8")))
    (dest / ".claude-plugin").mkdir(exist_ok=True)
    (dest / ".claude-plugin" / "plugin.json").write_text(manifest_text(manifest), encoding="utf-8")
    shutil.copyfile(ROOT / ".claude-plugin" / "icon.png", dest / ".claude-plugin" / "icon.png")
    for name in DIRECTORIES:
        _copy_tree(ROOT / name, dest / name)
    guard = dest / "hooks" / "guard.py"
    guard.write_text(shipped_guard(guard.read_text(encoding="utf-8")), encoding="utf-8")
    if (ROOT / "LICENSE").is_file():
        shutil.copyfile(ROOT / "LICENSE", dest / "LICENSE")
    for name in HAND_FILES:
        src = hand_from / name
        if src.is_file() and src.resolve() != (dest / name).resolve():
            shutil.copyfile(src, dest / name)


def _files(base: Path) -> dict[str, bytes]:
    return {
        p.relative_to(base).as_posix(): p.read_bytes()
        for p in sorted(base.rglob("*"))
        if p.is_file() and p.name not in SKIP_NAMES and "__pycache__" not in p.parts
    }


def differences(folder: Path = FOLDER) -> list[str]:
    """What the committed folder differs in from a fresh build, one line per file."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh_dir = Path(tmp) / "fresh"
        build(fresh_dir, hand_from=folder)
        fresh, have = _files(fresh_dir), _files(folder) if folder.is_dir() else {}
    out = []
    for name in sorted(set(fresh) | set(have)):
        if name not in have:
            out.append(f"missing: {name}")
        elif name not in fresh:
            out.append(f"unexpected: {name}")
        elif fresh[name] != have[name]:
            diff = difflib.unified_diff(
                have[name].decode("utf-8", "replace").splitlines(),
                fresh[name].decode("utf-8", "replace").splitlines(),
                "committed",
                "generated",
                lineterm="",
                n=0,
            )
            out.append(f"differs: {name}\n" + "\n".join(list(diff)[:12]))
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when the folder is stale")
    parser.add_argument("--out", type=Path, help="write the complete folder here instead")
    args = parser.parse_args(argv)
    if args.out:
        build(args.out.resolve())
        return 0
    if args.check:
        diffs = differences()
        if diffs:
            print("plugins/cutmaster-ai is out of date; run: python3 scripts/gen_plugin_folder.py")
            print("\n".join(diffs))
            return 1
        print("plugins/cutmaster-ai is up to date")
        return 0
    stale = set(_files(FOLDER)) - set(_files_for_build())
    for name in sorted(stale):
        (FOLDER / name).unlink()
    build(FOLDER)
    return 0


def _files_for_build() -> dict[str, bytes]:
    with tempfile.TemporaryDirectory() as tmp:
        fresh_dir = Path(tmp) / "fresh"
        build(fresh_dir)
        return _files(fresh_dir)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
