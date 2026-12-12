"""Smoke test for the FastAPI panel app. Does not touch Resolve."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _panel_client import make_client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cutmaster_ai import __version__  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    return make_client()


def test_ping_returns_ok(client: TestClient) -> None:
    response = client.get("/ping")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["service"] == "cutmaster-ai-panel"
    assert body["version"] == __version__


def test_no_cors_headers_when_auth_on(client: TestClient) -> None:
    response = client.options(
        "/ping",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in {k.lower() for k in response.headers}
    ok = client.get("/ping", headers={"Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" not in {k.lower() for k in ok.headers}


def test_cors_headers_present_when_auth_off() -> None:
    off = make_client(CUTMASTER_PANEL_AUTH="off")
    response = off.options(
        "/ping", headers={"Origin": "null", "Access-Control-Request-Method": "GET"}
    )
    assert "access-control-allow-origin" in {k.lower() for k in response.headers}


def test_docs_exposed_at_custom_path(client: TestClient) -> None:
    # Confirms we moved Swagger to /_docs (away from the React app's root)
    assert client.get("/_docs").status_code == 200


def test_mcp_entry_point_still_works() -> None:
    """Phase 2 must not break the existing stdio MCP entry point."""
    import cutmaster_ai

    assert hasattr(cutmaster_ai, "main")
    assert hasattr(cutmaster_ai, "mcp")
