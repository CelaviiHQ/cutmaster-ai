"""Static AST ratchets (L0-F-028).

Each check counts a class of silent-bug pattern per source file and compares it with the
shrink-only baseline in ``tests/ratchets.json``. A count may fall; it may not rise. When a
count falls, lower the baseline (``python tests/_static_scan.py --write``).
Every visitor is also proven against a planted example so a check cannot rot into a no-op.
"""

from __future__ import annotations

import ast

import pytest
from _static_scan import SCANNERS, VISITORS, load_ratchets

RATCHETS = load_ratchets()


@pytest.mark.parametrize("name", sorted(SCANNERS))
def test_ratchet_does_not_grow(name):
    baseline = RATCHETS.get(name, {})
    current = SCANNERS[name]()
    grew = {f: (baseline.get(f, 0), n) for f, n in current.items() if n > baseline.get(f, 0)}
    assert not grew, (
        f"{name}: count rose (file: baseline -> now) {grew}. Fix the new call sites; "
        "ratchets in tests/ratchets.json may only shrink."
    )


def test_unsupported_index_forms_never_allowed():
    found = SCANNERS_UNSUPPORTED()
    assert not found, f"Index forms removed in 21.1.1: {found}"


def SCANNERS_UNSUPPORTED():  # noqa: N802 - kept next to its test for readability
    from _static_scan import _tally, visit_unsupported_index_forms

    return _tally(visit_unsupported_index_forms)


PLANTED = {
    "discarded_returns": "def f(tl):\n    tl.SetCurrentTimeline(x)\n",
    "subprocess_without_stdin": "import subprocess\nsubprocess.run(['ls'])\n",
    "ffmpeg_without_nostdin": "cmd = ['ffmpeg', '-i', 'a']\n",
    "bare_hasattr_on_resolve": "hasattr(obj, 'GetCDL')\n",
    "stdout_prints": "print('hi')\n",
    "error_literal_returns": "def f():\n    return 'Error: nope'\n",
    "jobstatus_string_compares": "if st['JobStatus'] == 'Complete':\n    pass\n",
    "keyword_args_on_resolve_calls": "x.GetClipProperty(name='a')\n",
    "deprecated_conventions": "p.GetSetting('a')\n",
    "unsupported_index_forms": "p.DeleteRenderJobByIndex(1)\n",
}


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_visitor_catches_planted_example(name):
    tree = ast.parse(PLANTED[name])
    # error_literal_returns only looks at tool-module paths.
    rel = "tools/x.py" if name == "error_literal_returns" else "x.py"
    assert VISITORS[name](tree, rel) >= 1


def test_clean_code_passes_every_visitor():
    clean = (
        "import subprocess\n"
        "def f(tl, p):\n"
        "    ok = tl.SetCurrentTimeline(x)\n"
        "    subprocess.run(['ffmpeg', '-nostdin'], stdin=subprocess.DEVNULL)\n"
        "    return p.GetSettings()\n"
    )
    tree = ast.parse(clean)
    for name, visit in VISITORS.items():
        assert visit(tree, "tools/x.py") == 0, name


def test_jobwait_is_the_one_jobstatus_exemption():
    tree = ast.parse(PLANTED["jobstatus_string_compares"])
    assert VISITORS["jobstatus_string_compares"](tree, "utils/jobwait.py") == 0
    assert VISITORS["deprecated_conventions"](ast.parse("p.GetSetting('a')"), "compat.py") == 0
