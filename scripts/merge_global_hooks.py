#!/usr/bin/env python3
"""Merge CutMaster AI's hooks into a Claude Code settings file (L0-S-002).

``scripts/setup.sh --global`` runs this.  The shipped ``hooks/hooks.json`` refers to
``${CLAUDE_PLUGIN_ROOT}``, which only a plugin defines, so the guard scripts are copied to a
stable folder (``~/.claude/cutmaster-ai/hooks`` by default) and the merged commands name that
copy.  The merge is by event name and, inside an event, by matcher; running it twice changes
nothing.  The settings file is backed up to ``<name>.backup`` and replaced atomically; a file
that is not valid JSON, or whose ``hooks`` is not an object, is left untouched and reported.

Usage:
    python scripts/merge_global_hooks.py [--settings PATH] [--dest DIR] [--hooks-json PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = '"${CLAUDE_PLUGIN_ROOT}/hooks/guard.py"'


class MergeError(Exception):
    pass


def copy_guard_files(src: Path, dest: Path) -> list[str]:
    """Copy the guard scripts and the lists they read; hooks.json itself stays behind."""
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in sorted(src.iterdir()):
        if path.is_file() and path.suffix in (".py", ".json") and path.name != "hooks.json":
            shutil.copy2(path, dest / path.name)
            copied.append(path.name)
    if "guard.py" not in copied:
        raise MergeError(f"{src}/guard.py not found")
    return copied


def rewrite_commands(hooks: dict, dest: Path) -> dict:
    """Swap the plugin-root variable for the copied guard's absolute path."""
    guard = f'"{dest / "guard.py"}"'
    out = json.loads(json.dumps(hooks))
    for entries in out.values():
        for entry in entries:
            for hook in entry.get("hooks", []):
                cmd = hook.get("command", "")
                if "${CLAUDE_PLUGIN_ROOT}" in cmd:
                    hook["command"] = cmd.replace(PLACEHOLDER, guard)
                if "${CLAUDE_PLUGIN_ROOT}" in hook["command"]:
                    raise MergeError(f"unresolved plugin variable in: {hook['command']}")
    return out


def merge_hooks(existing, new: dict) -> tuple[dict, bool]:
    """Merge event -> [ {matcher, hooks: [...]} ] without duplicating anything; (merged, changed)."""
    if existing is None:
        existing = {}
    if not isinstance(existing, dict):
        raise MergeError("settings 'hooks' is not an object; leaving the file alone")
    merged = json.loads(json.dumps(existing))
    changed = False
    for event, entries in new.items():
        have = merged.setdefault(event, [])
        if not isinstance(have, list):
            raise MergeError(f"settings hooks.{event} is not a list; leaving the file alone")
        for entry in entries:
            matcher = entry.get("matcher")
            target = next(
                (e for e in have if isinstance(e, dict) and e.get("matcher") == matcher), None
            )
            if target is None:
                have.append(entry)
                changed = True
                continue
            commands = {h.get("command") for h in target.get("hooks", []) if isinstance(h, dict)}
            for hook in entry.get("hooks", []):
                if hook.get("command") not in commands:
                    target.setdefault("hooks", []).append(hook)
                    changed = True
    return merged, changed


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def run(settings: Path, dest: Path, hooks_json: Path) -> str:
    hooks_dir = hooks_json.parent
    new = rewrite_commands(json.loads(hooks_json.read_text(encoding="utf-8"))["hooks"], dest)
    if settings.exists():
        try:
            current = json.loads(settings.read_text(encoding="utf-8") or "{}")
        except ValueError as exc:
            raise MergeError(f"{settings} is not valid JSON ({exc}); leaving it alone") from exc
        if not isinstance(current, dict):
            raise MergeError(f"{settings} is not a JSON object; leaving it alone")
    else:
        current = {}
    merged, changed = merge_hooks(current.get("hooks"), new)
    copy_guard_files(hooks_dir, dest)
    if not changed and settings.exists():
        return f"hooks already merged in {settings}"
    if settings.exists():
        shutil.copy2(settings, settings.with_name(settings.name + ".backup"))
    current["hooks"] = merged
    write_atomic(settings, current)
    return f"hooks merged into {settings} (guard scripts copied to {dest})"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--settings", type=Path, default=Path.home() / ".claude" / "settings.json")
    ap.add_argument("--dest", type=Path, default=Path.home() / ".claude" / "cutmaster-ai" / "hooks")
    ap.add_argument("--hooks-json", type=Path, default=ROOT / "hooks" / "hooks.json")
    args = ap.parse_args(argv)
    try:
        print(run(args.settings.expanduser(), args.dest.expanduser().resolve(), args.hooks_json))
    except (MergeError, OSError) as exc:
        print(f"could not merge hooks: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
