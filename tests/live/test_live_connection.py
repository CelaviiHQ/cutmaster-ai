"""Live: connect, read the product and version. Touches nothing."""

import pytest

pytestmark = pytest.mark.live


def test_connection_and_version(resolve_handle):
    from cutmaster_ai.errors import parse_build

    assert resolve_handle.GetProductName()
    version = resolve_handle.GetVersionString()
    assert isinstance(version, str) and version
    assert parse_build(version)[0] >= 18
