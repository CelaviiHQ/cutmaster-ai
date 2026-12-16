"""L9-F-014: the panel request gate (Host, Origin, Sec-Fetch-Site, JSON-only, bearer token)."""

import asyncio
import logging
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _panel_client import TEST_TOKEN, make_client  # noqa: E402

from cutmaster_ai.http.security import (  # noqa: E402
    GateConfig,
    PanelGate,
    check_bind_policy,
    parse_authority,
)

TOKEN = TEST_TOKEN.encode()
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
GOOD_AUTH = (b"authorization", b"Bearer " + TOKEN)
GOOD_HOST = (b"host", b"127.0.0.1:8765")
JSON_CT = (b"content-type", b"application/json")


async def _inner(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _gate(tmp_path=None, mode="on", allowed=LOOPBACK, static_dir=None):
    return PanelGate(
        _inner,
        GateConfig(token=TOKEN, mode=mode, allowed_hosts=frozenset(allowed), static_dir=static_dir),
    )


def call(gate, method="GET", path="/cutmaster/runs", headers=()):
    """Drive the ASGI gate with raw header bytes; return (status, response headers, body)."""
    sent = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [(k.lower(), v) for k, v in headers],
    }
    asyncio.run(gate(scope, receive, send))
    start = sent[0]
    return start["status"], dict(start["headers"]), b"".join(m.get("body", b"") for m in sent[1:])


def get(headers, **kw):
    return call(_gate(), "GET", headers=[GOOD_AUTH, *headers], **kw)[0]


# --- Host -------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        b"127.0.0.1",
        b"127.0.0.1:8765",
        b"localhost",
        b"localhost:5173",
        b"LOCALHOST",
        b"[::1]",
        b"[::1]:8765",
    ],
)
def test_host_accepted(host):
    assert get([(b"host", host)]) == 200


@pytest.mark.parametrize(
    "host",
    [
        b"testserver",
        b"evil.com",
        b"127.0.0.1.evil.com",
        b"localhost:80@evil.com",
        b"[::1].evil.com",
        b"evil.com\\@localhost",
        b"localhost/evil",
        b"localhost evil",
        b"localhost:",
        b"localhost:abc",
        b"",
        "löcalhost".encode(),
        b"::1",
    ],
)
def test_host_rejected_421(host):
    assert get([(b"host", host)]) == 421


def test_duplicate_host_header_rejected():
    assert get([GOOD_HOST, (b"host", b"localhost")]) == 421


def test_missing_host_rejected():
    assert get([]) == 421


def test_extra_allowed_host_and_bound_host():
    gate = _gate(allowed=LOOPBACK | {"panel.example", "192.168.1.5"})
    for h in (b"panel.example", b"192.168.1.5:9000"):
        assert call(gate, headers=[GOOD_AUTH, (b"host", h)])[0] == 200
    assert call(gate, headers=[GOOD_AUTH, (b"host", b"other.example")])[0] == 421


def test_port_is_never_compared():
    assert get([(b"host", b"127.0.0.1:1")]) == 200
    assert get([(b"host", b"127.0.0.1:65535")]) == 200


@pytest.mark.parametrize(
    "value,expected",
    [
        ("[::1]", "::1"),
        ("[::1]:80", "::1"),
        ("a.b:5", "a.b"),
        ("[::1", None),
        ("a:b:c", None),
        ("u@h", None),
    ],
)
def test_parse_authority(value, expected):
    assert parse_authority(value) == expected


# --- Origin / Sec-Fetch-Site ------------------------------------------------


@pytest.mark.parametrize(
    "origin",
    [
        b"http://localhost:5173",
        b"http://127.0.0.1:8765",
        b"http://[::1]:8765",
        b"https://localhost",
    ],
)
def test_origin_accepted(origin):
    assert get([GOOD_HOST, (b"origin", origin)]) == 200


@pytest.mark.parametrize(
    "origin",
    [
        b"http://evil.com",
        b"http://evil.com@localhost",
        b"http://localhost@evil.com",
        b"http://localhost.evil.com",
        b"file://",
        b"ftp://localhost",
        b"http://localhost/path",
        b"localhost",
        b"",
    ],
)
def test_origin_rejected_403(origin):
    assert get([GOOD_HOST, (b"origin", origin)]) == 403


def test_duplicate_origin_rejected():
    assert (
        get([GOOD_HOST, (b"origin", b"http://localhost"), (b"origin", b"http://localhost")]) == 403
    )


def test_origin_null_needs_a_valid_token():
    gate = _gate()
    assert call(gate, headers=[GOOD_HOST, (b"origin", b"null")])[0] in (401, 403)
    assert (
        call(gate, headers=[GOOD_HOST, (b"origin", b"null"), (b"authorization", b"Bearer nope")])[0]
        == 403
    )
    assert call(gate, headers=[GOOD_HOST, GOOD_AUTH, (b"origin", b"null")])[0] == 200
    # An open path is not enough: null without a token is refused there too.
    assert call(gate, path="/ping", headers=[GOOD_HOST, (b"origin", b"null")])[0] == 403


@pytest.mark.parametrize(
    "site,method,expected",
    [
        (b"same-origin", "GET", 200),
        (b"none", "GET", 200),
        (b"cross-site", "GET", 403),
        (b"cross-site", "POST", 403),
        (b"same-site", "GET", 200),
        (b"same-site", "POST", 403),
    ],
)
def test_sec_fetch_site(site, method, expected):
    headers = [GOOD_AUTH, GOOD_HOST, (b"sec-fetch-site", site), JSON_CT]
    assert call(_gate(), method, headers=headers)[0] == expected


# --- JSON-only mutations ----------------------------------------------------


@pytest.mark.parametrize(
    "ctype,expected",
    [
        (b"application/json", 200),
        (b"application/json; charset=utf-8", 200),
        (b"Application/JSON", 200),
        (b"text/plain", 415),
        (b"application/x-www-form-urlencoded", 415),
        (b"multipart/form-data; boundary=x", 415),
        (b"application/jsonx", 415),
        (None, 415),
    ],
)
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_mutations_need_json_content_type(method, ctype, expected):
    headers = [GOOD_AUTH, GOOD_HOST] + ([(b"content-type", ctype)] if ctype else [])
    assert call(_gate(), method, headers=headers)[0] == expected


def test_get_does_not_need_content_type():
    assert get([GOOD_HOST]) == 200


# --- Token ------------------------------------------------------------------


@pytest.mark.parametrize(
    "auth,expected",
    [
        (b"Bearer " + TOKEN, 200),
        (b"bearer " + TOKEN, 200),
        (None, 401),
        (b"Bearer wrong", 401),
        (b"Bearer " + TOKEN + b"x", 401),
        (b"Bearer ", 401),
        (b"Bearer \xc3\xa9\xff", 401),
        (b"Basic " + TOKEN, 401),
        (TOKEN, 401),
    ],
)
def test_token(auth, expected):
    headers = [GOOD_HOST] + ([(b"authorization", auth)] if auth is not None else [])
    status, resp_headers, body = call(_gate(), headers=headers)
    assert status == expected
    if expected == 401:
        assert resp_headers[b"www-authenticate"] == b"Bearer"
        assert TOKEN not in body


def test_two_authorization_headers_rejected():
    assert get([GOOD_HOST, GOOD_AUTH]) == 401  # get() already adds one


@pytest.mark.parametrize("path", ["/ping", "/pro/status"])
def test_open_get_paths_need_no_token(path):
    assert call(_gate(), path=path, headers=[GOOD_HOST])[0] == 200


@pytest.mark.parametrize("method", ["POST", "DELETE", "OPTIONS"])
def test_open_paths_are_get_only(method):
    assert call(_gate(), method, path="/ping", headers=[GOOD_HOST, JSON_CT])[0] == 401


@pytest.mark.parametrize(
    "path", ["/_docs", "/openapi.json", "/cutmaster/runs", "/plugins/x/y", "/ping/", "/PING"]
)
def test_everything_else_denied_without_token(path):
    assert call(_gate(), path=path, headers=[GOOD_HOST])[0] == 401


def test_open_paths_still_pass_layer_one():
    assert call(_gate(), path="/ping", headers=[(b"host", b"evil.com")])[0] == 421


def test_static_files_are_open_and_traversal_is_not(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>")
    (tmp_path / "assets" / "a.js").write_text("x")
    secret = tmp_path.parent / "secret.txt"
    secret.write_text("s")
    gate = _gate(static_dir=str(tmp_path))
    for path in ("/", "/index.html", "/assets/a.js"):
        assert call(gate, path=path, headers=[GOOD_HOST])[0] == 200, path
        assert call(gate, "HEAD", path=path, headers=[GOOD_HOST])[0] == 200, path
    for path in ("/missing.js", "/../secret.txt", "/assets/../../secret.txt", "/cutmaster/runs"):
        assert call(gate, path=path, headers=[GOOD_HOST])[0] == 401, path
    assert call(gate, "POST", path="/assets/a.js", headers=[GOOD_HOST, JSON_CT])[0] == 401


def test_denial_bodies_never_echo_input():
    status, _, body = call(
        _gate(),
        headers=[(b"host", b"evil-marker.example"), (b"origin", b"http://origin-marker.example")],
    )
    assert status == 421
    assert b"marker" not in body


def test_gate_repr_hides_the_token():
    cfg = GateConfig(token=b"super-secret-token")
    assert "super-secret-token" not in repr(cfg)
    client = make_client()
    assert TEST_TOKEN not in repr(client.app.user_middleware)


def test_websocket_scope_is_refused():
    sent = []

    async def send(msg):
        sent.append(msg)

    asyncio.run(_gate()({"type": "websocket", "headers": []}, None, send))
    assert sent[0]["type"] == "websocket.close"


# --- Modes ------------------------------------------------------------------


def test_report_mode_logs_and_allows(caplog):
    gate = _gate(mode="report")
    with caplog.at_level(logging.WARNING, logger="cutmaster-ai.http.security"):
        status = call(
            gate,
            "POST",
            headers=[
                (b"host", b"evil.example"),
                (b"origin", b"http://evil.example"),
                (b"user-agent", b"probe/1"),
                (b"authorization", b"Bearer secret-presented-token"),
            ],
        )[0]
    assert status == 200
    text = caplog.text
    assert "host" in text and "origin" in text and "content-type" not in text.split("rules=")[0]
    assert "evil.example" in text and "probe/1" in text
    assert "secret-presented-token" not in text


def test_off_mode_has_no_gate_and_allows_cors():
    off = make_client(CUTMASTER_PANEL_AUTH="off")
    bare = type(off)(off.app, base_url="http://testserver")  # wrong Host, no token
    assert bare.get("/cutmaster/runs").status_code == 200
    r = bare.get("/ping", headers={"Origin": "http://evil.example"})
    assert r.headers["access-control-allow-origin"] == "*"


def test_report_mode_through_the_app():
    client = make_client(CUTMASTER_PANEL_AUTH="report")
    bare = type(client)(client.app, base_url="http://testserver")
    assert bare.get("/cutmaster/runs").status_code == 200


def test_invalid_auth_mode_fails_closed(monkeypatch):
    from cutmaster_ai.http.app import create_app

    monkeypatch.setenv("CUTMASTER_PANEL_AUTH", "maybe")
    with pytest.raises(ValueError):
        create_app()


def test_no_token_configured_generates_an_ephemeral_one(monkeypatch):
    from fastapi.testclient import TestClient

    from cutmaster_ai.http.app import create_app

    monkeypatch.delenv("CUTMASTER_PANEL_TOKEN", raising=False)
    monkeypatch.delenv("CUTMASTER_PANEL_AUTH", raising=False)
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    assert client.get("/ping").status_code == 200
    assert client.get("/cutmaster/runs", headers={"Authorization": "Bearer "}).status_code == 401
    assert client.get("/cutmaster/runs").status_code == 401


# --- Through the real app ---------------------------------------------------


def test_app_requires_token_and_loopback_host():
    client = make_client()
    assert client.get("/cutmaster/runs").status_code == 200
    anon = type(client)(client.app, base_url="http://127.0.0.1")
    assert anon.get("/cutmaster/runs").status_code == 401
    assert anon.get("/ping").status_code == 200
    assert anon.get("/ping", headers={"Host": "evil.com"}).status_code == 421
    assert anon.get("/_docs").status_code == 401
    assert client.get("/_docs").status_code == 200


def test_tokenless_routes_do_not_leak_the_token():
    client = make_client()
    for path in ("/ping", "/pro/status", "/cutmaster/runs"):
        assert TEST_TOKEN not in client.get(path).text
    assert TEST_TOKEN not in client.get("/openapi.json").text


def test_token_not_in_logs(caplog):
    client = make_client()
    with caplog.at_level(logging.DEBUG):
        client.get("/cutmaster/runs")
        client.get("/cutmaster/runs", headers={"Authorization": "Bearer wrong-token-xyz"})
        client.post("/cutmaster/delete-run", content=b"{}", headers={"Content-Type": "text/plain"})
    assert TEST_TOKEN not in caplog.text
    assert "wrong-token-xyz" not in caplog.text


def test_denied_request_is_access_logged(caplog):
    client = make_client()
    anon = type(client)(client.app, base_url="http://127.0.0.1")
    with caplog.at_level(logging.INFO, logger="cutmaster-ai.http.access"):
        anon.get("/cutmaster/runs")
    assert any("401" in r.getMessage() for r in caplog.records)


def test_post_with_text_plain_is_415_and_json_passes():
    client = make_client()
    r = client.post("/cutmaster/delete-run", content=b"{}", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    r = client.post("/cutmaster/delete-run", content=b"{}")  # client default is application/json
    assert r.status_code == 422  # reached the route: run_id missing
    r = client.post(
        "/cutmaster/delete-run",
        content=b'{"run_id": "000000000000"}',
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert r.status_code == 404


def test_sse_stream_passes_through_the_gate(tmp_path, monkeypatch):
    from cutmaster_ai.cutmaster.core import state

    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
    state._QUEUES.clear()
    client = make_client()
    run = state.new_run("T1")
    state.save(run)
    q = state.get_queue(run["run_id"]) if hasattr(state, "get_queue") else None
    if q is None:
        pytest.skip("state has no queue accessor")
    q.put_nowait({"stage": "done", "status": "complete", "message": "x"})
    anon = type(client)(client.app, base_url="http://127.0.0.1")
    assert anon.get(f"/cutmaster/events/{run['run_id']}").status_code == 401
    with client.stream("GET", f"/cutmaster/events/{run['run_id']}") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert "done" in "".join(resp.iter_text())


# --- Bind policy ------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"])
def test_loopback_binds_need_nothing(host):
    assert check_bind_policy(host, False, "on") is None


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "panel.lan"])
def test_non_loopback_without_token_refused(host, monkeypatch):
    monkeypatch.delenv("CUTMASTER_PANEL_ALLOWED_HOSTS", raising=False)
    assert check_bind_policy(host, False, "on")
    assert check_bind_policy(host, False, "report")


def test_non_loopback_with_token_allowed_but_wildcard_needs_names(monkeypatch):
    monkeypatch.delenv("CUTMASTER_PANEL_ALLOWED_HOSTS", raising=False)
    assert check_bind_policy("192.168.1.5", True, "on") is None
    assert check_bind_policy("0.0.0.0", True, "on")
    monkeypatch.setenv("CUTMASTER_PANEL_ALLOWED_HOSTS", "panel.lan")
    assert check_bind_policy("0.0.0.0", True, "on") is None
    assert check_bind_policy("192.168.1.5", True, "off")


def test_bound_host_is_added_to_the_allowlist(monkeypatch):
    monkeypatch.setenv("CUTMASTER_PANEL_HOST", "192.168.1.5")
    monkeypatch.setenv("CUTMASTER_PANEL_ALLOWED_HOSTS", "panel.lan")
    client = make_client()
    for host in ("192.168.1.5:8765", "panel.lan", "127.0.0.1"):
        assert client.get("/cutmaster/runs", headers={"Host": host}).status_code == 200, host
    assert client.get("/cutmaster/runs", headers={"Host": "evil.com"}).status_code == 421


# --- Launch contract (subprocess) -------------------------------------------


def _spawn(module, tmp_path, extra_env=None):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "CUTMASTER_PANEL_PORT": "0",
        "CUTMASTER_PANEL_DB": str(tmp_path / "state.db"),
        "PYTHONUNBUFFERED": "1",
    }
    env.pop("CUTMASTER_PANEL_TOKEN", None)
    env.pop("CUTMASTER_PANEL_AUTH", None)
    env.pop("CUTMASTER_PANEL_HOST", None)
    env.update(extra_env or {})
    proc = subprocess.Popen(
        [sys.executable, "-m", module],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    stderr_lines: list[str] = []
    stdout_lines: list[str] = []
    threading.Thread(target=lambda: stderr_lines.extend(proc.stderr), daemon=True).start()
    first = proc.stdout.readline().strip()
    threading.Thread(target=lambda: stdout_lines.extend(proc.stdout), daemon=True).start()
    return proc, first, stdout_lines, stderr_lines


def _wait(predicate, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _http(url, token=None, timeout=5):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except urllib.error.URLError:
        return 0  # server not accepting yet


@pytest.mark.parametrize("module", ["cutmaster_ai.http", "cutmaster_ai.http.app"])
def test_launch_contract(module, tmp_path):
    proc, first, stdout_lines, stderr_lines = _spawn(module, tmp_path)
    try:
        assert first.startswith("PANEL_READY http://127.0.0.1:"), first
        url = first.split()[1]
        assert _wait(lambda: any("#token=" in line for line in stderr_lines))
        token = next(line for line in stderr_lines if "#token=" in line).split("#token=")[1].strip()
        assert token and f"{url}/#token=" in next(
            line for line in stderr_lines if "#token=" in line
        )
        assert _wait(lambda: _http(url + "/ping") == 200)
        assert _http(url + "/cutmaster/runs") == 401
        assert _http(url + "/cutmaster/runs", token) == 200

        token_file = tmp_path / ".cutmaster" / "panel" / "token"
        assert token_file.read_text() == token
        assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(token_file.parent.stat().st_mode) == 0o700

        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        assert not token_file.exists()
        assert first.count("\n") == 0
        assert all(token not in line for line in stdout_lines)
        assert stdout_lines == []  # PANEL_READY is the only stdout line
    finally:
        if proc.poll() is None:
            proc.kill()


def test_launcher_supplied_token_is_used_and_not_published(tmp_path):
    proc, first, stdout_lines, stderr_lines = _spawn(
        "cutmaster_ai.http.app", tmp_path, {"CUTMASTER_PANEL_TOKEN": "from-studio"}
    )
    try:
        assert first.startswith("PANEL_READY ")
        url = first.split()[1]
        assert _wait(lambda: _http(url + "/ping") == 200)
        assert _http(url + "/cutmaster/runs", "from-studio") == 200
        assert _http(url + "/cutmaster/runs", "other") == 401
        assert not (tmp_path / ".cutmaster" / "panel" / "token").exists()
        assert not any("from-studio" in line for line in stderr_lines)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    assert stdout_lines == []


def test_non_loopback_bind_without_token_exits_nonzero(tmp_path):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "CUTMASTER_PANEL_HOST": "0.0.0.0",
        "CUTMASTER_PANEL_PORT": "0",
    }
    env.pop("CUTMASTER_PANEL_TOKEN", None)
    env.pop("CUTMASTER_PANEL_ALLOWED_HOSTS", None)
    done = subprocess.run(
        [sys.executable, "-m", "cutmaster_ai.http"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode != 0
    assert "PANEL_READY" not in done.stdout
    assert "CUTMASTER_PANEL_HOST" in done.stderr
