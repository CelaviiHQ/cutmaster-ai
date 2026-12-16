"""Live: measure the ``callable(getattr())`` / ``dir()`` truth table (G-001, F-006). Touches nothing.

For names that exist and names that were invented, record whether the capability test passes. The
only assertion is the one the foundations rely on: an invented name never passes both tests.
"""

import pytest

pytestmark = pytest.mark.live

REAL = ["GetProjectManager", "OpenPage", "GetVersionString"]
INVENTED = ["DefinitelyNotAMethod", "GetRenderSettingsXYZ", "EnableVoiceIsolationStateXYZ"]


def _row(obj, name):
    callable_get = callable(getattr(obj, name, None))
    return {"name": name, "callable_getattr": callable_get, "in_dir": name in dir(obj)}


def test_truth_table(resolve_handle):
    from cutmaster_ai.errors import api_has

    table = [_row(resolve_handle, n) for n in REAL + INVENTED]
    print(table)
    for row in table[: len(REAL)]:
        assert row["callable_getattr"] and row["in_dir"], row
    for name in INVENTED:
        assert not api_has(resolve_handle, name), f"{name} passed the capability test"
