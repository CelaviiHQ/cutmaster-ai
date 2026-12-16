"""Shared helper: a TestClient that passes the panel request gate (L9-F-014).

``TestClient`` sends ``Host: testserver`` and no token, which the gate refuses.
``make_client()`` builds the app with a known token in the environment (restored
afterwards, so it is safe in module-scoped fixtures) and returns a client with
a loopback base URL and the bearer header. Import with
``from _panel_client import make_client`` (``tests/`` is on ``sys.path``).
"""

from __future__ import annotations

import os
from unittest import mock

from fastapi.testclient import TestClient

TEST_TOKEN = "test-token"


def make_client(**env: str) -> TestClient:
    from cutmaster_ai.http.app import create_app

    with mock.patch.dict(os.environ, {"CUTMASTER_PANEL_TOKEN": TEST_TOKEN, **env}):
        if "CUTMASTER_PANEL_AUTH" not in env:
            os.environ.pop("CUTMASTER_PANEL_AUTH", None)
        app = create_app()
    return TestClient(
        app,
        base_url="http://127.0.0.1",
        # Body-less POSTs still need a JSON Content-Type (gate layer 4), as the panel's api.ts sends.
        headers={"Authorization": f"Bearer {TEST_TOKEN}", "Content-Type": "application/json"},
    )
