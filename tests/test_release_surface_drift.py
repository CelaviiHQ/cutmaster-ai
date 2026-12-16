"""One version everywhere, and no stale tool counts (L0-F-032).

The package pair is strict. The plugin files and the count strings belong to lane L10; those two
checks are ``xfail(strict=False)`` until L10 fixes its files, then they flip to plain passes.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bump_version  # noqa: E402

COUNT_FILES = ["pyproject.toml", "README.md", "SURFACE.md", ".claude-plugin/plugin.json"]
COUNT_RE = re.compile(r"(\d{3})\+?\s+(?:granular\s+)?(?:MCP\s+)?tools\b", re.I)


def test_package_versions_agree():
    v = bump_version.read_versions()
    assert v["pyproject.toml"] == v["src/cutmaster_ai/__init__.py"], v


@pytest.mark.xfail(
    reason="plugin.json / marketplace.json are lane L10's; strict after L10", strict=False
)
def test_plugin_versions_match_the_package():
    v = bump_version.read_versions()
    package = v["pyproject.toml"]
    assert all(version == package for version in v.values()), v


@pytest.mark.xfail(reason="README / SURFACE / plugin.json counts are lane L10's", strict=False)
def test_tool_count_strings_match_the_registered_count():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp

    registered = len(asyncio.run(mcp.list_tools()))
    stale = []
    for name in COUNT_FILES:
        path = ROOT / name
        if not path.exists():
            continue
        for m in COUNT_RE.finditer(path.read_text()):
            if int(m.group(1)) != registered:
                stale.append(f"{name}: {m.group(0)!r} (registered {registered})")
    assert not stale, stale


def test_bump_writes_every_file(tmp_path, monkeypatch):
    for attr, rel in (
        ("PYPROJECT", "pyproject.toml"),
        ("INIT", "__init__.py"),
        ("PLUGIN", "plugin.json"),
        ("MARKETPLACE", "marketplace.json"),
    ):
        src = getattr(bump_version, attr)
        dst = tmp_path / rel
        if src.exists():
            dst.write_text(src.read_text())
        monkeypatch.setattr(bump_version, attr, dst)
    (tmp_path / "marketplace.json").write_text('{"plugins": [{"name": "x", "version": "0.0.1"}]}')
    folder = tmp_path / "folder"
    (folder / ".claude-plugin").mkdir(parents=True)
    for attr, rel in (
        ("FOLDER_PLUGIN", ".claude-plugin/plugin.json"),
        ("FOLDER_PYPROJECT", "pyproject.toml"),
    ):
        src = getattr(bump_version, attr)
        (folder / rel).write_text(src.read_text())
        monkeypatch.setattr(bump_version, attr, folder / rel)
    # the lock needs uv and PyPI: not written here, so it is not read either
    monkeypatch.setattr(bump_version, "FOLDER_LOCK", folder / "uv.lock")
    bump_version.bump("9.8.7")
    versions = bump_version.read_versions()
    assert set(versions.values()) == {"9.8.7"}
    assert "plugins/cutmaster-ai pyproject.toml (pin)" in versions
    assert "plugins/cutmaster-ai plugin.json" in versions


def test_bump_rejects_a_bad_version():
    with pytest.raises(SystemExit):
        bump_version.bump("not-a-version")
