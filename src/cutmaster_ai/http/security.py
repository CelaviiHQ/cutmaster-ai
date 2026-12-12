"""Request gate for the CutMaster panel (L9-F-001, F-002, F-005).

A pure ASGI middleware (not ``BaseHTTPMiddleware``, which buffers and has
broken streaming responses; ``/cutmaster/events/{run_id}`` is an SSE stream).
Layers, in the order a request meets them:

1. ``Host`` must name a loopback host, the bound host, or an entry of
   ``CUTMASTER_PANEL_ALLOWED_HOSTS`` (defeats DNS rebinding). 421.
2. ``Origin``, if present, must name the same set (defeats cross-site pages).
   ``null`` passes only together with a valid token. ``Sec-Fetch-Site:
   cross-site`` is refused on every method, ``same-site`` on non-GET. 403.
3. ``Authorization: Bearer <token>`` on everything except ``GET /ping``,
   ``GET /pro/status`` and static bundle files. 401.
4. POST/PUT/PATCH/DELETE must carry ``Content-Type: application/json``, even
   with an empty body, because a body-less ``fetch`` with no custom header is a
   CORS "simple request" (defeats form-post CSRF). 415.

Modes (``CUTMASTER_PANEL_AUTH``): ``on`` enforces, ``report`` logs every
request that would be denied and lets it through, ``off`` is the pre-0.8.0
behaviour (no gate, allow-all CORS) and is removed one release later.

Error bodies are fixed strings: no header value is ever echoed, and the token
is never logged, returned by a route or shown in a ``repr``.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import re
from dataclasses import dataclass, field

log = logging.getLogger("cutmaster-ai.http.security")

MODES = ("on", "report", "off")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::", "*"})
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
OPEN_GET_PATHS = frozenset({"/ping", "/pro/status"})

_BAD_HOST_CHARS = re.compile(r"[@/\\\s\x00-\x1f\x7f]")
_ORIGIN = re.compile(r"^https?://([^/?#]+)$", re.IGNORECASE)


def auth_mode_from_env() -> str:
    """Return the validated ``CUTMASTER_PANEL_AUTH`` value (default ``on``)."""
    mode = os.environ.get("CUTMASTER_PANEL_AUTH", "on").strip().lower() or "on"
    if mode not in MODES:
        raise ValueError(f"CUTMASTER_PANEL_AUTH must be one of {', '.join(MODES)}, got {mode!r}")
    return mode


def normalise_host(host: str) -> str:
    """Lowercase a bind host and drop IPv6 brackets."""
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    return h


def is_loopback_host(host: str) -> bool:
    h = normalise_host(host)
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def allowed_hosts_from_env() -> frozenset[str]:
    raw = os.environ.get("CUTMASTER_PANEL_ALLOWED_HOSTS", "")
    return frozenset(normalise_host(p) for p in raw.split(",") if p.strip())


def check_bind_policy(host: str, token_configured: bool, mode: str) -> str | None:
    """Return an error message if this bind is not allowed, else ``None`` (F-005)."""
    if is_loopback_host(host):
        return None
    if normalise_host(host) in WILDCARD_HOSTS and not allowed_hosts_from_env():
        return (
            f"CUTMASTER_PANEL_HOST={host!r} is a wildcard bind. Bind a specific address, "
            "or list the names clients will use in CUTMASTER_PANEL_ALLOWED_HOSTS."
        )
    if mode == "off":
        return (
            f"CUTMASTER_PANEL_HOST={host!r} is not loopback, which needs the request gate. "
            "Unset CUTMASTER_PANEL_AUTH=off."
        )
    if not token_configured:
        return (
            f"CUTMASTER_PANEL_HOST={host!r} is not loopback. Set CUTMASTER_PANEL_TOKEN "
            "(clients send it as 'Authorization: Bearer <token>') or bind 127.0.0.1."
        )
    return None


def parse_authority(value: str) -> str | None:
    """Return the lowercase hostname of a ``host[:port]`` authority, or ``None``.

    The port is validated but never compared (Studio binds a random port and
    the Vite dev server runs on :5173). Userinfo, slashes, backslashes and
    whitespace are rejected outright.
    """
    if not value or not value.isascii() or _BAD_HOST_CHARS.search(value):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return None
        host, rest = value[1:end], value[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return None
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            return None
        return host.lower()
    if value.count(":") > 1:
        return None
    host, sep, port = value.partition(":")
    if sep and not port.isdigit():
        return None
    if not host or "[" in host or "]" in host:
        return None
    return host.lower()


@dataclass(frozen=True)
class GateConfig:
    """Immutable gate settings. The token never appears in ``repr``."""

    token: bytes = field(repr=False)
    mode: str = "on"
    allowed_hosts: frozenset[str] = LOOPBACK_HOSTS
    static_dir: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("on", "report"):
            raise ValueError("GateConfig.mode must be 'on' or 'report'")


@dataclass
class _Violation:
    rule: str
    status: int
    message: str


class PanelGate:
    """ASGI middleware applying the four layers above."""

    def __init__(self, app, config: GateConfig) -> None:
        self.app = app
        self.config = config
        self._static_root = os.path.realpath(config.static_dir) if config.static_dir else None

    # -- evaluation -------------------------------------------------------

    def _static_file(self, path: str) -> bool:
        """True if ``path`` resolves to a file (or a directory index) inside the bundle."""
        root = self._static_root
        if root is None:
            return False
        target = os.path.realpath(os.path.join(root, path.lstrip("/")))
        if target != root and not target.startswith(root + os.sep):
            return False
        if os.path.isdir(target):
            target = os.path.join(target, "index.html")
        return os.path.isfile(target)

    def _token_ok(self, headers: dict[bytes, list[bytes]]) -> bool:
        values = headers.get(b"authorization", [])
        if len(values) != 1:
            return False
        scheme, _, presented = values[0].partition(b" ")
        if scheme.lower() != b"bearer":
            return False
        # Bytes, never str: compare_digest raises TypeError on non-ASCII str.
        return hmac.compare_digest(presented, self.config.token)

    def evaluate(self, method: str, path: str, raw_headers) -> list[_Violation]:
        headers: dict[bytes, list[bytes]] = {}
        for k, v in raw_headers:
            headers.setdefault(k.lower(), []).append(v)
        out: list[_Violation] = []
        token_ok = self._token_ok(headers)

        # 1. Host
        hosts = headers.get(b"host", [])
        host_name = None
        if len(hosts) == 1:
            try:
                host_name = parse_authority(hosts[0].decode("ascii"))
            except UnicodeDecodeError:
                host_name = None
        if host_name is None or host_name not in self.config.allowed_hosts:
            out.append(_Violation("host", 421, "Host not allowed"))

        # 2. Origin and Sec-Fetch-Site
        origins = headers.get(b"origin", [])
        if origins:
            origin_ok = False
            if len(origins) == 1:
                try:
                    origin = origins[0].decode("ascii")
                except UnicodeDecodeError:
                    origin = ""
                if origin == "null":
                    origin_ok = token_ok
                else:
                    m = _ORIGIN.match(origin)
                    name = parse_authority(m.group(1)) if m else None
                    origin_ok = name is not None and name in self.config.allowed_hosts
            if not origin_ok:
                out.append(_Violation("origin", 403, "Origin not allowed"))
        sfs = headers.get(b"sec-fetch-site", [])
        if sfs:
            site = sfs[0].strip().lower()
            if site == b"cross-site" or (site == b"same-site" and method != "GET"):
                out.append(_Violation("sec-fetch-site", 403, "Cross-site request refused"))

        # 3. Token
        if not token_ok:
            public = method in ("GET", "HEAD") and (
                (path in OPEN_GET_PATHS and method == "GET") or self._static_file(path)
            )
            if not public:
                out.append(_Violation("token", 401, "Unauthorized"))

        # 4. JSON-only mutations
        if method in MUTATING_METHODS:
            ctype = (headers.get(b"content-type") or [b""])[0]
            media = ctype.split(b";", 1)[0].strip().lower()
            if media != b"application/json":
                out.append(_Violation("content-type", 415, "Content-Type must be application/json"))
        return out

    # -- ASGI -------------------------------------------------------------

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            # The panel has no websocket routes; refuse rather than skip the gate.
            await send({"type": "websocket.close", "code": 1008})
            return

        method = scope["method"]
        violations = self.evaluate(method, scope["path"], scope["headers"])
        if not violations:
            await self.app(scope, receive, send)
            return

        first = violations[0]
        if self.config.mode == "report":
            self._report(scope, violations)
            await self.app(scope, receive, send)
            return

        log.warning("panel gate denied %s %s: rule=%s", method, scope["path"], first.rule)
        await self._deny(send, first)

    def _report(self, scope, violations: list[_Violation]) -> None:
        def hdr(name: bytes) -> str:
            for k, v in scope["headers"]:
                if k.lower() == name:
                    return v.decode("latin-1")[:200]
            return ""

        log.warning(
            "panel gate (report mode) would deny %s %s: rules=%s host=%r origin=%r "
            "sec-fetch-site=%r user-agent=%r",
            scope["method"],
            scope["path"],
            ",".join(v.rule for v in violations),
            hdr(b"host"),
            hdr(b"origin"),
            hdr(b"sec-fetch-site"),
            hdr(b"user-agent"),
        )

    @staticmethod
    async def _deny(send, violation: _Violation) -> None:
        body = json.dumps({"detail": violation.message}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if violation.status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": violation.status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
