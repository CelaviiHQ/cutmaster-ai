"""Registry of destructive tools, safe mode, confirm tokens, audit log, archive.

Public API
----------
Registering a destructive tool (a lane agent does this next to the tool)::

    from cutmaster_ai.safety.destructive import register_destructive

    register_destructive(
        "cutmaster_delete_gaps",
        rating="high",          # medium | high | critical
        snapshot="timeline",    # none | timeline | project
        confirm=True,           # safe mode ``confirm`` asks for a token first
        trap=None,              # ledger symbol, e.g. "TimelineItem.CopyGrades"
        preview=lambda args: ["track V1: 3 gaps"],   # optional, lists targets
    )

A name already in the registry can only be made stricter; weakening raises.

Server start-up (called once, after the tool modules are imported)::

    from cutmaster_ai.safety.destructive import install
    install(mcp)

``install`` reads ``CUTMASTER_SAFE_MODE`` (``off`` default | ``confirm`` |
``readonly``), hides tools by tag for ``readonly`` and for a disabled code
execution switch, and adds :class:`SafetyMiddleware`.

Environment: ``CUTMASTER_SAFE_MODE``, ``CUTMASTER_AUTO_ARCHIVE`` (truthy),
``CUTMASTER_AUDIT_LOG`` (the only way to move the audit log),
``CUTMASTER_DISABLE_CODE_EXECUTION`` (defined and read by L5's
``tools/scripting.py``; this module only refers to it).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp.server.middleware import Middleware

from ..errors import ConfirmationRequired, DestructiveBlocked, TrapRefused
from .classes import DESTRUCTIVE, PREFIX, bare, class_of

log = logging.getLogger("cutmaster-ai")

RATINGS = ("medium", "high", "critical")
SNAPSHOTS = ("none", "timeline", "project")
MODES = ("off", "confirm", "readonly")

CODE_EXEC_ENV = "CUTMASTER_DISABLE_CODE_EXECUTION"  # ruling 1; defined by L5
TOKEN_TTL_SECONDS = 300
ACK_ARG = "acknowledge_trap"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DestructiveEntry:
    rating: str
    snapshot: str = "none"
    confirm: bool = False
    trap: str | None = None
    preview: Callable[[dict], list] | None = field(default=None, compare=False)
    secret_args: tuple[str, ...] = ()

    def __post_init__(self):
        if self.rating not in RATINGS:
            raise ValueError(f"rating must be one of {RATINGS}, got {self.rating!r}")
        if self.snapshot not in SNAPSHOTS:
            raise ValueError(f"snapshot must be one of {SNAPSHOTS}, got {self.snapshot!r}")


def _full(name: str) -> str:
    return name if name.startswith(PREFIX) else PREFIX + name


def _e(rating, snapshot="none", confirm=False, trap=None):
    return DestructiveEntry(rating, snapshot, confirm, trap)


_COPY_TRAP = "TimelineItem.CopyGrades"  # replaces the target graph, returns True, no version

# First-pass seed (L0-F-012).  Phase 2 lane agents correct the entries of the
# tools in their files.  Keys are bare names; they are stored with the prefix.
_SEED: dict[str, DestructiveEntry] = {
    # lane corrections, Phase 2
    "import_fusion_comp": _e("medium", "timeline"),  # replaces the active comp
    "apply_fairlight_preset": _e("high", "timeline"),
    "auto_sync_audio": _e("high", "project"),
    "update_layout_preset": _e("medium"),
    "batch_apply_lut": _e("medium", "timeline"),
    "setup_log_grade": _e("high", "timeline"),
    "create_compound_clip": _e("medium", "timeline"),
    "create_fusion_clip": _e("medium", "timeline"),
    # critical
    "execute_python": _e("critical", "none", True),  # a snapshot cannot undo arbitrary code
    "execute_lua": _e("critical", "none", True),
    "delete_project": _e("critical", "none", True),
    "archive_project": _e("critical", "none", True, "ProjectManager.ArchiveProject"),
    "restore_project": _e("critical", "none", True),
    "switch_database": _e("critical", "none", False),
    # proxy (L0-S-006): the target's own entry does the gating; this one only audits the proxy call
    "run_destructive": _e("critical"),
    # high, confirm
    "delete_all_render_jobs": _e("high", "none", True),
    "copy_grades": _e("high", "timeline", True, _COPY_TRAP),
    "copy_grade_to_all": _e("high", "timeline", True, _COPY_TRAP),
    "replace_clip": _e("high", "project", True),
    "delete_timelines": _e("high", "project", True),
    # high
    "apply_grade_from_drx": _e("high", "timeline"),
    "conform_timeline": _e("high", "project"),
    "delete_bins": _e("high", "project"),
    "delete_clips": _e("high", "project"),
    "delete_color_group": _e("high", "timeline"),
    "delete_fusion_comp": _e("high", "timeline"),
    "delete_project_folder": _e("high"),
    "delete_stills": _e("high"),
    "delete_track": _e("high", "timeline"),
    "delete_version": _e("high", "timeline"),
    "finalize_take": _e("high", "timeline"),
    "fusion_delete_tool": _e("high", "timeline"),
    "fusion_delete_keyframe": _e("medium"),  # L5-P-005: one key, one undo step
    "import_project": _e("high"),
    "relink_clips": _e("high", "project"),
    "relink_offline_clips": _e("high", "project"),
    "reset_clip_grade": _e("high", "timeline"),
    "unlink_clips": _e("high", "project"),
    # medium
    "clear_clip_transcription": _e("medium"),
    "clear_item_flags": _e("medium"),
    "close_project": _e("medium"),
    "delete_item_marker_at_frame": _e("medium"),
    "delete_item_markers_by_color": _e("medium"),
    "delete_layout_preset": _e("medium"),
    "delete_render_job": _e("medium"),
    "delete_timeline_marker_at_frame": _e("medium"),
    "delete_timeline_markers_by_color": _e("medium"),
    "load_version": _e("medium"),
    "remove_dctl": _e("medium"),
    "remove_fuse": _e("medium"),
    "remove_script": _e("medium"),
    "stop_render": _e("medium"),
    "unlink_proxy_media": _e("medium"),
    # L3 Phase 3
    "delete_timeline_clips": _e("high", "timeline", True),
    "delete_gaps": _e("high", "timeline", True),
    "copy_item_attributes": _e("high", "timeline"),
    "ripple_delete_silence": _e("high", "timeline"),
    "decompose_compound_clip": _e("medium", "timeline"),
    "flatten_multicam": _e("medium", "timeline"),
    "delete_effects": _e("medium", "timeline"),
    "delete_take": _e("medium"),
    "delete_timeline_marker_by_custom_data": _e("medium"),
    "delete_item_marker_by_custom_data": _e("medium"),
    "delete_clip_marker_at_frame": _e("medium"),
    "delete_clip_markers_by_color": _e("medium"),
    "delete_clip_marker_by_custom_data": _e("medium"),
}

# Registry names whose tools are not registered yet (other lanes add them in
# Phase 2).  The test fails when a name is both planned and registered, so this
# set only shrinks.
PLANNED: frozenset[str] = frozenset()  # L3's two (delete_timeline_clips, delete_gaps) landed
_SEED_PLANNED: dict[str, DestructiveEntry] = {}

REGISTRY: dict[str, DestructiveEntry] = {_full(k): v for k, v in {**_SEED, **_SEED_PLANNED}.items()}


def _strictness(e: DestructiveEntry) -> tuple[int, int, bool, bool]:
    return (RATINGS.index(e.rating), SNAPSHOTS.index(e.snapshot), e.confirm, e.trap is not None)


def register_destructive(
    name: str,
    *,
    rating: str,
    snapshot: str = "none",
    confirm: bool = False,
    trap: str | None = None,
    preview: Callable[[dict], list] | None = None,
    secret_args: tuple[str, ...] = (),
) -> DestructiveEntry:
    """Add or tighten a registry entry.  Weakening an existing entry raises."""
    full = _full(name)
    new = DestructiveEntry(rating, snapshot, confirm, trap, preview, tuple(secret_args))
    old = REGISTRY.get(full)
    if old is not None:
        if any(n < o for n, o in zip(_strictness(new), _strictness(old), strict=True)):
            raise ValueError(
                f"{full}: the registry may only grow stricter "
                f"(have {old.rating}/{old.snapshot}/confirm={old.confirm}/trap={old.trap}, "
                f"got {rating}/{snapshot}/confirm={confirm}/trap={trap})"
            )
        if new.preview is None:
            new = DestructiveEntry(rating, snapshot, confirm, trap, old.preview, tuple(secret_args))
    REGISTRY[full] = new
    return new


def missing_from_registry(names, exempt=frozenset()) -> list[str]:
    """Names classified destructive that are neither in the registry nor exempt."""
    return sorted(
        n
        for n in names
        if class_of(n) == DESTRUCTIVE and _full(n) not in REGISTRY and _full(n) not in exempt
    )


# ---------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def safe_mode() -> str:
    raw = os.environ.get("CUTMASTER_SAFE_MODE", "off").strip().lower() or "off"
    if raw not in MODES:
        raise ValueError(f"CUTMASTER_SAFE_MODE must be one of {MODES}, got {raw!r}")
    return raw


def auto_archive_enabled() -> bool:
    return _truthy(os.environ.get("CUTMASTER_AUTO_ARCHIVE"))


def code_execution_enabled() -> bool:
    """L5's reader when it exists; otherwise the same variable read directly."""
    try:
        from ..tools.scripting import code_execution_enabled as reader  # type: ignore

        return bool(reader())
    except (ImportError, AttributeError):
        return not _truthy(os.environ.get(CODE_EXEC_ENV))


def apply_startup_rules(mcp, mode: str | None = None, code_exec: bool | None = None) -> None:
    """Hide tools by tag: writes in ``readonly``, ``code-exec`` when disabled."""
    mode = mode or safe_mode()
    if mode == "readonly":
        mcp.disable(tags={"safety:write", "safety:destructive"})
    if code_exec is None:
        code_exec = code_execution_enabled()
    if not code_exec:
        mcp.disable(tags={"code-exec"})


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

_SECRET_KEY = re.compile(r"(key|token|secret|password|authorization|credential)", re.I)
_LOG_SUFFIXES = (".jsonl", ".log")
_MAX_VALUE = 2000


def default_audit_path() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "cutmaster-ai" / "audit.jsonl"
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "cutmaster-ai" / "audit.jsonl"


def audit_path() -> Path:
    """``CUTMASTER_AUDIT_LOG`` when it is a plain log file path, else the default.

    The path can be set only by the environment, never by a tool argument or a
    preference file.  A path that is not a ``.jsonl`` / ``.log`` file, or whose
    name is a dotfile (``~/.zshrc``), is refused and the default is used.
    """
    raw = os.environ.get("CUTMASTER_AUDIT_LOG")
    if raw:
        p = Path(raw).expanduser()
        if p.is_absolute() and p.suffix.lower() in _LOG_SUFFIXES and not p.name.startswith("."):
            return p
        log.warning("CUTMASTER_AUDIT_LOG=%r refused (needs an absolute .jsonl/.log path)", raw)
    return default_audit_path()


def redact(args: dict, secret_args=()) -> dict:
    out = {}
    for k, v in args.items():
        if k in secret_args or _SECRET_KEY.search(k):
            out[k] = "[redacted]"
        elif isinstance(v, str) and len(v) > _MAX_VALUE:
            out[k] = v[:_MAX_VALUE] + f"...[{len(v) - _MAX_VALUE} more chars]"
        else:
            out[k] = v
    return out


class AuditLog:
    """Append-only JSONL, file mode 0600.  Never raises into a tool call."""

    def __init__(self, path: Path | None = None):
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path or audit_path()

    def write(self, event: str, tool: str, **fields: Any) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, "tool": tool}
        row.update(fields)
        try:
            p = self.path
            p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            line = json.dumps(row, default=str, ensure_ascii=False) + "\n"
            with self._lock:
                fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                try:
                    os.write(fd, line.encode("utf-8"))
                finally:
                    os.close(fd)
        except Exception:  # noqa: BLE001 - an audit failure must not fail the call
            log.exception("audit log write failed")


# ---------------------------------------------------------------------------
# Confirm tokens
# ---------------------------------------------------------------------------


def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z]", "", k.lower())


_TOKEN_KEYS = {"confirmtoken"}
_FINGERPRINT_SKIP = _TOKEN_KEYS | {"acknowledgetrap"}


def fingerprint(tool: str, args: dict) -> str:
    """Stable hash of the arguments, ignoring every spelling of the token key."""
    kept = {k: v for k, v in args.items() if _norm_key(k) not in _FINGERPRINT_SKIP}
    blob = json.dumps([tool, kept], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class TokenStore:
    def __init__(self, ttl: float = TOKEN_TTL_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl
        self._clock = clock
        self._items: dict[str, tuple[float, tuple]] = {}
        self._lock = threading.Lock()

    def mint(self, binding: tuple) -> str:
        token = secrets.token_urlsafe(16)
        with self._lock:
            self._purge()
            self._items[token] = (self._clock() + self._ttl, binding)
        return token

    def redeem(self, token: str, binding: tuple) -> bool:
        """Single use: a token is consumed whether or not the binding matches."""
        with self._lock:
            self._purge()
            item = self._items.pop(token, None)
        return item is not None and item[1] == binding

    def _purge(self) -> None:
        now = self._clock()
        for t in [t for t, (exp, _) in self._items.items() if exp <= now]:
            del self._items[t]


def resolve_state() -> tuple[str, str]:
    """(project id, current timeline id); empty strings when unavailable."""
    try:
        from ..resolve import _boilerplate

        _, project, _ = _boilerplate()
        tl = project.GetCurrentTimeline()
        return (str(project.GetUniqueId() or ""), str(tl.GetUniqueId() or "") if tl else "")
    except Exception:  # noqa: BLE001
        return ("", "")


#: Tools whose ``snapshot="project"`` must cover the project *named in the call*, not the open
#: one: full tool name -> the argument that holds the project name.  Lanes add a row when a
#: destructive tool takes a project name.
PROJECT_NAME_ARGS: dict[str, str] = {"cutmaster_delete_project": "name"}


def archive_before(entry: DestructiveEntry, tool: str, args: dict | None = None) -> dict:
    """Opt-in pre-operation archive; returns ``{archived, reason, ...}``."""
    name_arg = PROJECT_NAME_ARGS.get(_full(tool))
    if entry.snapshot == "project" and name_arg:
        from ..resolve import get_resolve
        from .versioning import snapshot_named_project

        name = (args or {}).get(name_arg)
        if not isinstance(name, str) or not name:
            return {"archived": False, "reason": f"no project name in the call ({name_arg!r})"}
        resolve = get_resolve()
        if not resolve:
            return {"archived": False, "reason": "Resolve is not reachable"}
        return snapshot_named_project(resolve, name, f"pre_{bare(tool)}")

    from ..resolve import _boilerplate

    resolve, project, media_pool = _boilerplate()
    if entry.snapshot == "timeline":
        from .versioning import archive_timeline

        tl = project.GetCurrentTimeline()
        if not tl:
            return {"archived": False, "reason": "no current timeline"}
        return archive_timeline(project, media_pool, tl, note=f"before {tool}")
    from ..cutmaster.core.snapshot import snapshot_project

    try:
        info = snapshot_project(resolve, project, None, f"pre_{bare(tool)}")
    except Exception as exc:  # noqa: BLE001
        return {"archived": False, "reason": str(exc)}
    return {"archived": True, "path": info["path"], "reason": ""}


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


def _accepts_args(fn) -> bool:
    """True when the archive callable takes the call's arguments as a third parameter."""
    import inspect

    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    return len(params) >= 3 or any(p.kind is p.VAR_POSITIONAL for p in params)


class SafetyMiddleware(Middleware):
    """Gate registry tools: confirm tokens, trap acknowledgement, archive, audit."""

    def __init__(
        self,
        mode: str = "off",
        *,
        registry: dict[str, DestructiveEntry] | None = None,
        tokens: TokenStore | None = None,
        audit: AuditLog | None = None,
        state: Callable[[], tuple[str, str]] = resolve_state,
        auto_archive: bool | None = None,
        archive: Callable[[DestructiveEntry, str], dict] = archive_before,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.registry = REGISTRY if registry is None else registry
        self.tokens = tokens or TokenStore()
        self.audit = audit or AuditLog()
        self._state = state
        self._auto_archive = auto_archive
        self._archive = archive

    async def on_call_tool(self, context, call_next):
        name = context.message.name
        entry = self.registry.get(name)
        if entry is None:
            return await call_next(context)

        args = dict(context.message.arguments or {})
        token = None
        for k in list(args):
            if _norm_key(k) in _TOKEN_KEYS:
                token = args.pop(k)
        redacted = redact(args, entry.secret_args)

        if self.mode == "readonly":
            self.audit.write("blocked", name, mode=self.mode, reason="readonly", args=redacted)
            raise DestructiveBlocked(
                f"{name} is blocked: CUTMASTER_SAFE_MODE=readonly.",
                remediation="Unset CUTMASTER_SAFE_MODE (or set it to 'off' or 'confirm') and restart the server.",
            )

        if self.mode == "confirm":
            await self._gate(context, name, entry, args, token, redacted)

        archive_on = (
            self._auto_archive if self._auto_archive is not None else auto_archive_enabled()
        )
        if archive_on and entry.snapshot != "none":
            res = await asyncio.to_thread(self._archive_safely, entry, name, args)
            if not res.get("archived"):
                self.audit.write("blocked", name, reason="archive_failed", detail=res.get("reason"))
                raise DestructiveBlocked(
                    f"{name} not run: the pre-operation archive failed ({res.get('reason')}).",
                    remediation="Fix the cause or unset CUTMASTER_AUTO_ARCHIVE.",
                )

        self.audit.write("allowed", name, mode=self.mode, args=redacted)
        new_msg = context.message.model_copy(update={"arguments": args})
        try:
            return await call_next(context.copy(message=new_msg))
        except Exception as exc:
            self.audit.write("failed", name, error=f"{type(exc).__name__}: {exc}")
            raise

    def _archive_safely(self, entry, name, args=None):
        try:
            if _accepts_args(self._archive):
                return self._archive(entry, name, args)
            return self._archive(entry, name)
        except Exception as exc:  # noqa: BLE001
            return {"archived": False, "reason": f"{type(exc).__name__}: {exc}"}

    async def _gate(self, context, name, entry, args, token, redacted) -> None:
        if entry.trap and not args.get(ACK_ARG):
            self.audit.write("blocked", name, reason="trap", trap=entry.trap, args=redacted)
            raise TrapRefused(
                f"{name} hits a known Resolve trap ({entry.trap}).",
                symbol=entry.trap,
                remediation=f"Call again with {ACK_ARG}=true after reading the ledger row for {entry.trap}.",
            )
        if entry.trap and not await self._accepts(context, name, ACK_ARG):
            args.pop(ACK_ARG, None)
        if not entry.confirm:
            return
        binding = (name, fingerprint(name, args), *self._state())
        if token and self.tokens.redeem(str(token), binding):
            return
        fresh = self.tokens.mint(binding)
        targets = None
        if entry.preview is not None:
            try:
                targets = entry.preview(args)
            except Exception:  # noqa: BLE001
                log.exception("preview failed for %s", name)
        reason = "invalid or expired confirm_token" if token else "confirmation required"
        self.audit.write(
            "pending_confirmation", name, reason=reason, rating=entry.rating, args=redacted
        )
        shown = f" Targets: {targets}." if targets else ""
        err = ConfirmationRequired(
            f"{name} is {entry.rating}-risk ({reason}).{shown} To proceed, call it again with "
            f"the same arguments and confirm_token='{fresh}' (valid {int(self.tokens._ttl // 60)} min, single use).",
            remediation="Show the user what will change, then retry with confirm_token.",
        )
        err.token = fresh  # type: ignore[attr-defined]
        raise err

    @staticmethod
    async def _accepts(context, name: str, arg: str) -> bool:
        """True when the tool's schema has ``arg`` (so it is not stripped)."""
        try:
            tool = await context.fastmcp_context.fastmcp.get_tool(name)
            return arg in (tool.parameters or {}).get("properties", {})
        except Exception:  # noqa: BLE001
            return True


def install(mcp, mode: str | None = None, **middleware_kwargs) -> SafetyMiddleware:
    """Apply start-up visibility rules and add the middleware."""
    mode = mode or safe_mode()
    apply_startup_rules(mcp, mode)
    mw = SafetyMiddleware(mode, **middleware_kwargs)
    mcp.add_middleware(mw)
    return mw
