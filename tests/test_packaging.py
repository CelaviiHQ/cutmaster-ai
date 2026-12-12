"""Packaging promises of the foundations (L0-F-003)."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_base_import_does_not_pull_numpy():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUTMASTER_OFFLINE": "1"}
    code = "import sys, cutmaster_ai; sys.exit(1 if 'numpy' in sys.modules else 0)"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    assert proc.returncode == 0, (
        "import cutmaster_ai imported numpy: import it lazily inside the function"
    )


def test_qc_extra_exists_and_is_in_all():
    extras = PYPROJECT["project"]["optional-dependencies"]
    assert any(d.startswith("numpy") for d in extras["qc"])
    assert "qc" in extras["all"][0]


def test_fastmcp_is_pinned_to_the_3_4_series():
    dep = next(d for d in PYPROJECT["project"]["dependencies"] if d.startswith("fastmcp"))
    assert "3.4" in dep and "<4" in dep


def test_description_has_no_tool_count():
    desc = PYPROJECT["project"]["description"]
    assert not any(ch.isdigit() for ch in desc), desc


def test_dev_extra_has_pip_audit():
    assert any(
        d.startswith("pip-audit") for d in PYPROJECT["project"]["optional-dependencies"]["dev"]
    )


def test_live_marker_is_deselected_by_default():
    ini = PYPROJECT["tool"]["pytest"]["ini_options"]
    assert "not live" in ini["addopts"]
    assert any(m.startswith("live:") for m in ini["markers"])


def test_ledger_data_files_are_package_files():
    """Hatch ships everything inside the package directory; this guards the layout."""
    pkg = ROOT / "src" / "cutmaster_ai" / "ledger"
    assert (pkg / "data" / "doc_21_2_1.json").is_file()
    assert (pkg / "data" / "our_traps.json").is_file()
    assert (pkg / "data" / "upstream_traps.json").is_file()
    assert list((pkg / "surfaces").glob("*.json"))
