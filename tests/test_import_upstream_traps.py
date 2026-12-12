"""The upstream ledger importer maps evidence the way F-008 specifies."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import import_upstream_traps as imp  # noqa: E402


def _entry(**kw):
    base = {
        "symbol": "MediaPool.X",
        "object": "MediaPool",
        "reality": "r",
        "recommended": "w",
        "tags": [],
    }
    base.update(kw)
    return base


def test_plain_measurement_is_up_m_with_its_build():
    row = imp.convert(_entry(verified_on="DaVinci Resolve Studio 21.1.0.14"))
    assert (row["evidence"], row["build"], row["withdrawn"]) == (
        "UP-M 21.1.0.14",
        "21.1.0.14",
        False,
    )


def test_reported_and_narrowed_are_up_r():
    for text in (
        "Reported on Studio 21.1.2.10 (Windows); not re-measured here",
        "Narrowed on the reporter's re-measurement, Studio 21.2.0.6",
    ):
        row = imp.convert(_entry(verified_on=text))
        assert row["evidence"] == "UP-R" and not row["withdrawn"]


def test_withdrawn_is_flagged_and_never_up_m():
    row = imp.convert(
        _entry(verified_on="Withdrawn on the reporter's re-measurement, Studio 21.1.2.10")
    )
    assert row["withdrawn"] and row["evidence"] == "UP-R"


def test_no_verified_on_defaults_to_up_r_unspecified():
    row = imp.convert(_entry())
    assert (row["evidence"], row["build"]) == ("UP-R", "unspecified")


def test_offline_format_entries_are_scoped_and_unguarded():
    row = imp.convert(_entry(symbol="Timeline.Export EXPORT_DRT (drops markers)", tags=["drt"]))
    assert row["scope"] == "offline-format" and row["guard"] == "doc"


def test_bare_missing_method_is_absent():
    row = imp.convert(
        _entry(symbol="Timeline.GetTimelineByName", tags=["missing-method"], submit="missing")
    )
    assert row["status"] == "absent" and row["api_symbol"] == "Timeline.GetTimelineByName"
    prose = imp.convert(_entry(symbol="Razor / blade", tags=["missing-method"], submit="missing"))
    assert prose["status"] == "limitation" and prose["api_symbol"] is None


def test_pin_is_read_from_the_sha_line():
    assert imp.pinned_sha() and len(imp.pinned_sha()) == 40
