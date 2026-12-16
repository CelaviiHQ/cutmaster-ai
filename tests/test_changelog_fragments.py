"""changelog.d fragments assemble into [Unreleased] and satisfy the surface check (L0-F-036)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import assemble_changelog as ac  # noqa: E402
import check_changelog_surface_entry as chk  # noqa: E402

CHANGELOG = """# Changelog

## [Unreleased]

### Added

- existing bullet

## [0.6.0] — 2026-05-26

### Added

- old
"""


def test_fragments_merge_under_unreleased_and_leave_releases_alone():
    out = ac.assemble(
        CHANGELOG,
        [
            ("L1-a.md", "### BREAKING\n\n- breaking one\n\n### Added\n\n- from L1\n"),
            ("L3-b.md", "### Fixed\n\n- fixed three\n"),
            ("L4-c.md", "- loose text counts as Changed\n"),
        ],
    )
    unreleased = out.split("## [0.6.0]")[0]
    assert (
        unreleased.index("### BREAKING")
        < unreleased.index("### Added")
        < unreleased.index("### Changed")
    )
    assert unreleased.index("### Changed") < unreleased.index("### Fixed")
    for text in ("existing bullet", "from L1", "breaking one", "fixed three", "loose text"):
        assert text in unreleased
    assert out.endswith("- old\n")


def test_assembly_is_idempotent_for_an_empty_fragment_set():
    assert ac.assemble(CHANGELOG, []).count("existing bullet") == 1


def test_surface_check_accepts_a_fragment(tmp_path, monkeypatch):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("# Changelog\n\n## [Unreleased]\n\n## [0.6.0]\n")
    frags = tmp_path / "changelog.d"
    frags.mkdir()
    monkeypatch.setattr(chk, "CHANGELOG", changelog)
    monkeypatch.setattr(chk, "FRAGMENTS", frags)
    assert chk.main() == 1
    (frags / "L2-x.md").write_text("### Added\n\n- a tool\n")
    assert chk.main() == 0


def test_workflow_accepts_fragments():
    text = (ROOT / ".github" / "workflows" / "changelog-check.yml").read_text()
    assert "changelog.d" in text
