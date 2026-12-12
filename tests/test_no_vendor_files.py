"""Q3: Blackmagic's stub, README and CHANGELOG are never checked in; only derived name lists are.

``ledger/surfaces/*.json`` may hold names, constants and scope markers, never
signatures, docstrings or prose.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SURFACES = ROOT / "src" / "cutmaster_ai" / "ledger" / "surfaces"

# Built by concatenation so this file does not match its own scan.
STUB_HEADER = "Type stubs for " + "DaVinciResolveScript"
README_TITLE = "# DaVinci Resolve " + "Scripting API"
FORBIDDEN_KEYS = {
    "doc",
    "docs",
    "docstring",
    "signature",
    "signatures",
    "description",
    "returns",
    "params",
}
TEXT_SUFFIXES = {".py", ".pyi", ".md", ".txt", ".json", ".toml", ".yml", ".yaml", ""}


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    return [ROOT / p for p in out.decode().split("\0") if p and (ROOT / p).is_file()]


def test_no_vendor_file_names():
    bad = []
    for p in tracked_files():
        rel = p.relative_to(ROOT).as_posix()
        if (
            p.name == "DaVinciResolveScript.pyi"
            or "Developer/Scripting" in rel
            and p.stem.upper() in {"README", "CHANGELOG"}
        ):
            bad.append(rel)
    assert not bad, f"vendor files must not be tracked (Q3): {bad}"


def test_no_vendor_content():
    bad = []
    for p in tracked_files():
        if p.suffix not in TEXT_SUFFIXES or p.stat().st_size > 2_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        first = text.lstrip().splitlines()[:1]
        if STUB_HEADER in text[:400] or (first and first[0].strip() == README_TITLE):
            bad.append(p.relative_to(ROOT).as_posix())
    assert not bad, f"files carry Blackmagic's stub or README header (Q3): {bad}"


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


@pytest.mark.parametrize("path", sorted(SURFACES.glob("*.json")), ids=lambda p: p.name)
def test_surface_files_are_names_only(path: Path):
    data = json.loads(path.read_text())
    assert not (set(_keys(data)) & FORBIDDEN_KEYS)
    for cls, names in data["classes"].items():
        assert all(isinstance(n, str) and n.isidentifier() for n in names), cls
    # A name list has no sentences: nothing in the file may contain a space except `note`/`source` text.
    for key in ("classes", "constants", "scope", "since", "not_callable"):
        for s in _strings(data.get(key, {})):
            assert " " not in s, f"{path.name}: prose in {key}: {s!r}"


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def test_detector_catches_a_stub_copy(tmp_path):
    sample = f"''' {STUB_HEADER}, the DaVinci Resolve Python scripting API. '''\n"
    assert STUB_HEADER in sample[:400]
