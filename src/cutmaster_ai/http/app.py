"""FastAPI app for the CutMaster panel.

Binds to ``127.0.0.1`` by default. The React panel (running inside Resolve's
Workflow Integration webview, or the system browser) fetches from this server.

Every request passes the gate in :mod:`.security`: Host and Origin checks, a
JSON-only rule for mutating methods, and a bearer token
(``CUTMASTER_PANEL_TOKEN``) on everything except ``/ping``, ``/pro/status``
and the static bundle. There is no CORS: the panel is served same-origin.
"""

from __future__ import annotations

import atexit
import logging
import os
import secrets
import signal
import socket
import sys
import time
from pathlib import Path

try:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware  # only for CUTMASTER_PANEL_AUTH=off
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as exc:
    raise ImportError(
        "cutmaster-ai-panel requires FastAPI. Install with: pip install 'cutmaster-ai[panel]'"
    ) from exc

from .. import __version__
from ..errors import ResolveBusy, ResolveHung
from ..licensing import current_tier
from ..logging_setup import configure_logging
from ..migrations import default_db_path
from ..migrations.runner import apply_migrations
from ..migrations.usage import install_usage_sink
from ..plugins import discover_panel_routes, registered_plugins
from .routes import cutmaster as cutmaster_routes
from .routes.cutmaster._gate import gate_detail
from .security import (
    LOOPBACK_HOSTS,
    GateConfig,
    PanelGate,
    allowed_hosts_from_env,
    auth_mode_from_env,
    check_bind_policy,
    normalise_host,
)

log = logging.getLogger("cutmaster-ai-panel")

# Directory for the built React bundle (copied in by the panel build step).
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def create_app() -> FastAPI:
    """Build the FastAPI app. Factory form so tests can instantiate it directly.

    Reads ``CUTMASTER_PANEL_AUTH`` (``on`` default, ``report``, ``off``),
    ``CUTMASTER_PANEL_TOKEN``, ``CUTMASTER_PANEL_HOST`` and
    ``CUTMASTER_PANEL_ALLOWED_HOSTS`` once, here. With the gate on and no
    token configured, an ephemeral token nobody holds is generated, so every
    protected route stays locked (fail closed).
    """
    mode = auth_mode_from_env()
    app = FastAPI(
        title="cutmaster-ai panel",
        version=__version__,
        docs_url="/_docs",
        redoc_url=None,
    )

    if mode == "off":
        log.warning(
            "CUTMASTER_PANEL_AUTH=off: the panel request gate is disabled and CORS allows "
            "every origin. This restores the pre-0.8.0 behaviour and will be removed in the "
            "next release."
        )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            allow_credentials=False,
        )
    else:
        token = os.environ.get("CUTMASTER_PANEL_TOKEN", "")
        if not token:
            token = secrets.token_urlsafe(32)
            log.warning(
                "CUTMASTER_PANEL_TOKEN is not set; generated an ephemeral token nobody holds, "
                "so protected routes are unreachable. Start via cutmaster-ai-panel or set the variable."
            )
        allowed = set(LOOPBACK_HOSTS) | allowed_hosts_from_env()
        bound = normalise_host(os.environ.get("CUTMASTER_PANEL_HOST", "127.0.0.1"))
        if bound and bound not in ("0.0.0.0", "::", "*"):
            allowed.add(bound)
        app.add_middleware(
            PanelGate,
            config=GateConfig(
                token=token.encode("utf-8"),
                mode=mode,
                allowed_hosts=frozenset(allowed),
                static_dir=STATIC_DIR,
            ),
        )

    # A gate wait that ran out anywhere in a route (L9-E-007): 503 with the holder, so the
    # panel can say "Resolve is busy with <holder>" and retry the read routes.
    @app.exception_handler(ResolveBusy)
    @app.exception_handler(ResolveHung)
    async def _resolve_unavailable(_request: Request, exc: ResolveBusy | ResolveHung):
        return JSONResponse(status_code=503, content={"detail": gate_detail(exc)})

    # Registered after the gate, so it wraps it: a denied request is still access-logged.
    access_log = logging.getLogger("cutmaster-ai.http.access")

    @app.middleware("http")
    async def access_log_middleware(request: Request, call_next):
        """Emit one structured record per HTTP request.

        Stays lightweight: method, path, status, duration_ms. The run_id
        ContextVar (if set by the route handler) is attached by the
        logging filter automatically.
        """
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = int((time.perf_counter() - start) * 1000)
        access_log.info(
            "%s %s → %d",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.get("/ping")
    def ping() -> dict:
        return {"ok": True, "service": "cutmaster-ai-panel", "version": __version__}

    @app.get("/pro/status")
    def pro_status() -> dict:
        return {"tier": current_tier(), "plugins": registered_plugins()}

    app.include_router(cutmaster_routes.router)

    # Panel-route plugins register last so they can include_router their
    # own prefixed routers without colliding with OSS endpoints.
    discover_panel_routes(app)

    # Serve the React bundle if it's been built. Panel build step copies
    # apps/panel/dist/ → src/cutmaster_ai/http/static/.
    if os.path.isdir(STATIC_DIR) and os.listdir(STATIC_DIR):
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="panel")

    return app


def _pick_free_port() -> int:
    """Ask the kernel for a free ephemeral port and release it immediately."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _default_state_db_path() -> str:
    """Default Panel SQLite location. Overridden by ``CUTMASTER_PANEL_DB``.

    One helper for the panel and the MCP side (``migrations.default_db_path``), because both
    write ``ai_usage`` into the same file.
    """
    return default_db_path()


def token_file_path() -> Path:
    """Where the generated panel token is published for local launchers (the Resolve plugin)."""
    return Path(os.path.expanduser("~")) / ".cutmaster" / "panel" / "token"


def _publish_token_file(token: str) -> None:
    """Write the token at mode 0600 (directory 0700); remove it on exit or SIGTERM."""
    path = token_file_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path.parent, 0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(token)
        os.chmod(path, 0o600)
    except OSError:
        log.exception("Could not write panel token file %s", path)
        return

    def _cleanup() -> None:
        # Only remove our own file; a later panel instance may have replaced it.
        try:
            if path.read_text() == token:
                path.unlink()
        except OSError:
            pass

    atexit.register(_cleanup)

    def _on_sigterm(signum, _frame) -> None:
        _cleanup()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:  # not the main thread
        pass


def main() -> None:
    """Entry point for the ``cutmaster-ai-panel`` console script.

    Prints ``PANEL_READY http://host:port`` as the first stdout line so
    supervisors (e.g. the Studio Swift shell) can discover a randomly
    assigned port. Set ``CUTMASTER_PANEL_PORT=0`` to force random allocation.
    """
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "cutmaster-ai-panel requires uvicorn. Install with: pip install 'cutmaster-ai[panel]'"
        ) from exc

    host = os.environ.get("CUTMASTER_PANEL_HOST", "127.0.0.1")
    port = int(os.environ.get("CUTMASTER_PANEL_PORT", "8765"))
    if port == 0:
        port = _pick_free_port()

    try:
        mode = auth_mode_from_env()
    except ValueError as exc:
        print(f"cutmaster-ai-panel: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    problem = check_bind_policy(host, bool(os.environ.get("CUTMASTER_PANEL_TOKEN")), mode)
    if problem:
        print(f"cutmaster-ai-panel: {problem}", file=sys.stderr)
        raise SystemExit(2)

    # A launcher (CutMaster Studio) supplies its own token through the
    # environment. Otherwise generate one; the URL with the token fragment goes
    # to stderr and the token file, never to stdout.
    generated_token = None
    if mode != "off" and not os.environ.get("CUTMASTER_PANEL_TOKEN"):
        generated_token = secrets.token_urlsafe(32)
        os.environ["CUTMASTER_PANEL_TOKEN"] = generated_token

    # Stdout must lead with PANEL_READY so a supervisor parsing line-by-line
    # can capture the URL before any other output. Configure logging after.
    print(f"PANEL_READY http://{host}:{port}", flush=True)
    sys.stdout.flush()

    if generated_token:
        shown = f"[{normalise_host(host)}]" if ":" in normalise_host(host) else host
        print(
            f"cutmaster-ai-panel: open http://{shown}:{port}/#token={generated_token}",
            file=sys.stderr,
            flush=True,
        )
        _publish_token_file(generated_token)

    configure_logging()
    log.info("Starting cutmaster-ai-panel on http://%s:%d", host, port)

    db_path = _default_state_db_path()
    try:
        applied = apply_migrations(db_path)
        if applied:
            log.info("Applied %d migration(s): %s", len(applied), ", ".join(applied))
        # Count this process's model and speech-to-text calls (L9-E-009). A migration failure
        # above is logged and does not stop the panel; without the table the sink stays quiet.
        install_usage_sink(db_path, source="panel")
    except Exception:
        log.exception("Panel state migrations failed at %s", db_path)

    uvicorn.run(
        "cutmaster_ai.http.app:create_app",
        factory=True,
        host=host,
        port=port,
        log_level="info",
        # uvicorn writes access lines to stdout, which must carry PANEL_READY only;
        # the app logs every request itself (access_log_middleware).
        access_log=False,
    )


if __name__ == "__main__":
    main()
