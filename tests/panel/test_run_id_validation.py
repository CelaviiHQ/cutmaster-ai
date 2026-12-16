"""L9-F-006: run ids that are not 12 lowercase hex characters are refused with 422.

The panel builds file names from ``run_id`` (``state.run_path``), so a
traversal id must be stopped at the HTTP layer before any file access.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _panel_client import make_client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cutmaster_ai.cutmaster.core import state  # noqa: E402

BAD_IDS = ["../../x", "..", "abc", "ABCDEF012345", "0123456789ab0", "a b c d e f ", "0123456789a/"]

POST_ROUTES = [
    "/cutmaster/delete-run",
    "/cutmaster/clone-run",
    "/cutmaster/execute",
    "/cutmaster/delete-cut",
    "/cutmaster/delete-all-cuts",
    "/cutmaster/build-plan",
    "/cutmaster/analyze-themes",
    "/cutmaster/detect-preset",
]


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
    return make_client()


@pytest.mark.parametrize("route", POST_ROUTES)
@pytest.mark.parametrize("bad", BAD_IDS)
def test_post_body_rejects_bad_run_id(client: TestClient, route: str, bad: str) -> None:
    r = client.post(route, json={"run_id": bad})
    assert r.status_code == 422, (route, bad, r.text)


def test_delete_run_does_not_touch_files_outside_run_root(client: TestClient, tmp_path) -> None:
    victim = tmp_path / "x.json"
    victim.write_text("{}")
    r = client.post("/cutmaster/delete-run", json={"run_id": "../x"})
    assert r.status_code == 422
    assert victim.exists()


@pytest.mark.parametrize(
    "path",
    [
        "/cutmaster/state/..%2f..%2fx",
        "/cutmaster/state/not-a-run",
        "/cutmaster/events/not-a-run",
        "/cutmaster/speakers/not-a-run",
        "/cutmaster/source-aspect/not-a-run",
        "/cutmaster/director-prompt/not-a-run",
        "/cutmaster/themes-cache/not-a-run",
        "/cutmaster/debug/prompt/not-a-run",
    ],
)
def test_get_path_param_rejects_bad_run_id(client: TestClient, path: str) -> None:
    assert client.get(path).status_code in (404, 422)
    if "not-a-run" in path:
        assert client.get(path).status_code == 422


@pytest.mark.parametrize("path", ["/cutmaster/cancel/not-a-run", "/cutmaster/critique/not-a-run"])
def test_post_path_param_rejects_bad_run_id(client: TestClient, path: str) -> None:
    assert client.post(path).status_code == 422


def test_valid_unknown_run_id_still_404(client: TestClient) -> None:
    assert client.get("/cutmaster/state/0123456789ab").status_code == 404
