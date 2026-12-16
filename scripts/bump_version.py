#!/usr/bin/env python3
"""Write one version into every file that carries it (L0-F-032).

    python scripts/bump_version.py 0.7.0
    python scripts/bump_version.py --show

Files: ``pyproject.toml``, ``src/cutmaster_ai/__init__.py``, ``.claude-plugin/plugin.json`` (its
``version`` and the ``cutmaster-ai[...]==X`` pin its MCP server is launched with) and
``.claude-plugin/marketplace.json`` (when it exists). The plugin files belong to lane L10; this
script edits them only when run by the release skill. ``tests/test_release_surface_drift.py``
fails when the four disagree.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
INIT = ROOT / "src" / "cutmaster_ai" / "__init__.py"
PLUGIN = ROOT / ".claude-plugin" / "plugin.json"
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
PIN = re.compile(r"^(cutmaster-ai(?:\[[^\]]*\])?==)(.+)$")
SEMVER = re.compile(r"^\d+\.\d+\.\d+([ab]\d+|rc\d+|\.dev\d+)?$")


def read_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    m = re.search(r'^version\s*=\s*"([^"]+)"', PYPROJECT.read_text(), re.M)
    out["pyproject.toml"] = m.group(1) if m else None
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', INIT.read_text(), re.M)
    out["src/cutmaster_ai/__init__.py"] = m.group(1) if m else None
    if PLUGIN.exists():
        plugin = json.loads(PLUGIN.read_text())
        out[".claude-plugin/plugin.json"] = plugin.get("version")
        for server in (plugin.get("mcpServers") or {}).values():
            for arg in server.get("args", []):
                m = PIN.match(arg)
                if m:
                    out[".claude-plugin/plugin.json (server pin)"] = m.group(2)
    if MARKETPLACE.exists():
        data = json.loads(MARKETPLACE.read_text())
        plugins = data.get("plugins") or []
        out[".claude-plugin/marketplace.json"] = (
            plugins[0].get("version") if plugins else data.get("version")
        )
    return out


def _sub_once(path: Path, pattern: str, repl: str) -> None:
    text = path.read_text()
    new, n = re.subn(pattern, repl, text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"{path}: version line not found")
    path.write_text(new)


def _set_json(path: Path, version: str) -> None:
    data = json.loads(path.read_text())
    if path == MARKETPLACE and data.get("plugins"):
        for plugin in data["plugins"]:
            plugin["version"] = version
    else:
        data["version"] = version
        if path == PLUGIN:  # the release the plugin's server is launched from
            for server in (data.get("mcpServers") or {}).values():
                server["args"] = [PIN.sub(rf"\g<1>{version}", a) for a in server.get("args", [])]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def bump(version: str) -> None:
    if not SEMVER.match(version):
        raise SystemExit(f"not a version: {version!r}")
    _sub_once(PYPROJECT, r'^(version\s*=\s*)"[^"]+"', rf'\g<1>"{version}"')
    _sub_once(INIT, r'^(__version__\s*=\s*)"[^"]+"', rf'\g<1>"{version}"')
    for path in (PLUGIN, MARKETPLACE):
        if path.exists():
            _set_json(path, version)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "--show":
        for name, version in read_versions().items():
            print(f"{name}: {version}")
        return 0
    bump(argv[0])
    for name, version in read_versions().items():
        print(f"{name}: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
