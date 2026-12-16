#!/usr/bin/env python3
"""Fold ``changelog.d/<lane>-<slug>.md`` fragments into ``## [Unreleased]`` (L0-F-036).

Each lane writes its own fragment so parallel work never edits ``CHANGELOG.md``. A fragment is
Keep-a-Changelog text: ``### BREAKING`` / ``### Added`` / ``### Changed`` / ``### Deprecated`` /
``### Removed`` / ``### Fixed`` / ``### Security`` headings with bullets under them (text before
the first heading counts as ``### Changed``). L0 runs this at each phase gate.

    python scripts/assemble_changelog.py              # print the assembled [Unreleased] section
    python scripts/assemble_changelog.py --write      # update CHANGELOG.md and delete the fragments
    python scripts/assemble_changelog.py --write --keep   # update CHANGELOG.md, keep the fragments
"""

from __future__ import annotations

import re
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRAGMENTS = ROOT / "changelog.d"
CHANGELOG = ROOT / "CHANGELOG.md"
ORDER = ["BREAKING", "Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"]
HEADING = re.compile(r"^###\s+(.+?)\s*$", re.M)
UNRELEASED = re.compile(r"(^## \[Unreleased\][^\n]*\n)(.*?)(?=^## \[|\Z)", re.S | re.M)


def parse_sections(text: str) -> OrderedDict[str, list[str]]:
    """``{heading: [block, ...]}``; text before the first heading goes under ``Changed``."""
    out: OrderedDict[str, list[str]] = OrderedDict()
    marks = list(HEADING.finditer(text))
    head = text[: marks[0].start()] if marks else text
    if head.strip():
        out.setdefault("Changed", []).append(head.strip())
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end() : end].strip()
        if body:
            out.setdefault(m.group(1), []).append(body)
    return out


def merge(*parts: OrderedDict[str, list[str]]) -> OrderedDict[str, list[str]]:
    merged: OrderedDict[str, list[str]] = OrderedDict()
    for part in parts:
        for heading, blocks in part.items():
            merged.setdefault(heading, []).extend(blocks)
    ordered: OrderedDict[str, list[str]] = OrderedDict()
    for key in ORDER:
        if key in merged:
            ordered[key] = merged.pop(key)
    ordered.update(merged)
    return ordered


def render(sections: OrderedDict[str, list[str]]) -> str:
    chunks = []
    for heading, blocks in sections.items():
        chunks.append(f"### {heading}\n\n" + "\n\n".join(blocks))
    return "\n\n".join(chunks)


def fragment_files() -> list[Path]:
    if not FRAGMENTS.is_dir():
        return []
    return sorted(p for p in FRAGMENTS.glob("*.md") if p.name.lower() != "readme.md")


def assemble(changelog_text: str, fragments: list[tuple[str, str]]) -> str:
    m = UNRELEASED.search(changelog_text)
    if not m:
        raise SystemExit("CHANGELOG.md has no '## [Unreleased]' section")
    existing = parse_sections(m.group(2))
    new = merge(existing, *(parse_sections(text) for _, text in fragments))
    body = render(new)
    section = m.group(1) + ("\n" + body + "\n\n" if body else "\n")
    return changelog_text[: m.start()] + section + changelog_text[m.end() :]


def main(argv: list[str]) -> int:
    files = fragment_files()
    fragments = [(p.name, p.read_text(encoding="utf-8")) for p in files]
    result = assemble(CHANGELOG.read_text(encoding="utf-8"), fragments)
    if "--write" not in argv:
        m = UNRELEASED.search(result)
        print(m.group(0) if m else "")
        print(f"[{len(files)} fragment(s); nothing written]", file=sys.stderr)
        return 0
    CHANGELOG.write_text(result, encoding="utf-8")
    if "--keep" not in argv:
        for p in files:
            p.unlink()
    print(f"assembled {len(files)} fragment(s) into CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
