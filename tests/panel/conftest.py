"""Fixtures for the panel tests (L9-F-014)."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _panel_client import make_client  # noqa: E402


@pytest.fixture
def gated_client():
    """TestClient that passes the request gate (loopback Host, bearer token)."""
    return make_client()
