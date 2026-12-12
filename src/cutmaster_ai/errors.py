"""Exception hierarchy and @safe_resolve_call decorator.

All Resolve tool functions should be decorated with @safe_resolve_call so that
Python exceptions are converted into MCP-friendly failures.  The LLM receives
actionable feedback instead of a traceback.

Two failure shapes exist (L0-F-005):

* legacy (the default until L0-R-001): the tool returns a string that starts
  with ``Error:``;
* MCP error: the decorator raises ``fastmcp.exceptions.ToolError`` so the
  client sees ``isError``.  First line ``CODE: message``, second line the
  remediation, then any ledger note for the tool.

``ToolError`` is imported only in this file so a framework rename is a
one-file change.
"""

import functools
import logging
import os

log = logging.getLogger("cutmaster-ai")


# ---------------------------------------------------------------------------
# Exception hierarchy (L0-F-004)
# ---------------------------------------------------------------------------

#: Allowed values of ``ResolveError.category``.
CATEGORIES = (
    "not_connected",
    "bad_address",
    "unsupported",
    "busy",
    "refused",
    "not_applied",
)


class ResolveError(Exception):
    """Base error for Resolve API failures.

    Class attributes give the defaults; any of them can be overridden per
    instance through keyword arguments::

        raise AddressNotFound("no such clip", unresolved=["x"])
        raise InvalidClipInfo("row 2: ...", code="TRACK_LOCKED")
    """

    code: str = "RESOLVE_ERROR"
    category: str = "not_applied"
    retryable: bool = False
    remediation: str = ""

    def __init__(
        self,
        *args,
        code: str | None = None,
        category: str | None = None,
        retryable: bool | None = None,
        remediation: str | None = None,
    ):
        super().__init__(*args)
        if code is not None:
            self.code = code
        if category is not None:
            self.category = category
        if retryable is not None:
            self.retryable = retryable
        if remediation is not None:
            self.remediation = remediation


class ResolveNotRunning(ResolveError, ValueError):
    """Resolve is not running or the scripting API is unreachable.

    Also a ``ValueError``: ``_boilerplate`` used to raise ``ValueError`` and
    panel/route code still catches it.
    """

    code = "RESOLVE_NOT_RUNNING"
    category = "not_connected"
    remediation = "Start DaVinci Resolve Studio, open a project, and retry."


class ResolveLaunchStalled(ResolveNotRunning):
    """We launched Resolve and it had not answered inside the window."""

    code = "RESOLVE_LAUNCH_STALLED"
    category = "busy"
    retryable = True
    remediation = "Resolve is still starting; wait for the project manager window and retry."


class ScriptingUnavailable(ResolveError, ValueError):
    """Resolve is running but answers nothing over the scripting API."""

    code = "SCRIPTING_UNAVAILABLE"
    category = "not_connected"
    remediation = (
        "Resolve > Preferences > System > General > External scripting using: Local. "
        "If it already says Local, quit and relaunch Resolve."
    )


class NoDatabaseAttached(ResolveError):
    """Resolve is up but attached to no project library (database)."""

    code = "NO_DATABASE_ATTACHED"
    category = "not_connected"
    remediation = "In Resolve open the Project Manager and attach or select a project library."


class ProjectNotOpen(ResolveError, ValueError):
    """No project is currently open in Resolve."""

    code = "PROJECT_NOT_OPEN"
    category = "not_connected"
    remediation = "Open a project in Resolve (or call cutmaster_open_project) and retry."


class TimelineNotFound(ResolveError):
    """The requested timeline does not exist or no timeline is active."""

    code = "TIMELINE_NOT_FOUND"
    category = "bad_address"


class BinNotFound(ResolveError):
    """The requested media pool bin does not exist."""

    code = "BIN_NOT_FOUND"
    category = "bad_address"


class ClipNotFound(ResolveError):
    """The requested clip does not exist in the media pool."""

    code = "CLIP_NOT_FOUND"
    category = "bad_address"


class ItemNotFound(ResolveError):
    """The timeline item at the given track/index does not exist."""

    code = "ITEM_NOT_FOUND"
    category = "bad_address"


class StudioRequired(ResolveError):
    """The feature requires DaVinci Resolve Studio."""

    code = "STUDIO_REQUIRED"
    category = "unsupported"
    remediation = "This needs DaVinci Resolve Studio; the free edition has no such feature."


class ResolveVersionTooOld(ResolveError):
    """The required Resolve scripting method is missing on this Resolve build.

    ``build`` is the connected build string and ``floor`` the lowest build
    that has the method, when known.
    """

    code = "VERSION_TOO_OLD"
    category = "unsupported"

    def __init__(self, *args, build: str | None = None, floor: str | None = None, **kw):
        super().__init__(*args, **kw)
        self.build = build
        self.floor = floor


class RenderError(ResolveError):
    """A render operation failed."""

    code = "RENDER_ERROR"
    category = "not_applied"


class ResolveBusy(ResolveError):
    """The Resolve call gate is held by another tool or process."""

    code = "RESOLVE_BUSY"
    category = "busy"
    retryable = True
    remediation = "Another call is using Resolve; wait for it to finish and retry."

    def __init__(self, *args, holder: dict | None = None, since: float | None = None, **kw):
        super().__init__(*args, **kw)
        self.holder = holder
        self.since = since


class ResolveHung(ResolveError):
    """Resolve is running but a scripting call never returns (modal dialog or lock deadlock).

    Raised by the gate when the holder has kept it past ``CUTMASTER_GATE_HUNG_AFTER`` seconds
    and a child-process probe (``resolve.probe_responsive``) got no answer either, and by
    ``get_resolve`` when the connect probe times out.  Not retryable: waiting does not help.
    A legitimate multi-minute call (an export) also makes a probe wait, so the message says
    what was observed and does not claim certainty.
    """

    code = "RESOLVE_HUNG"
    category = "busy"
    retryable = False
    remediation = (
        "Resolve is running but not answering scripting calls. If a dialog or progress bar is "
        "showing, finish or dismiss it. Otherwise force-quit Resolve, relaunch it and reopen the "
        "project; the stuck call cannot be cancelled from a script."
    )

    def __init__(self, *args, holder: dict | None = None, since: float | None = None, **kw):
        super().__init__(*args, **kw)
        self.holder = holder
        self.since = since


class PlaybackActive(ResolveError):
    """The playhead is moving; switching pages or seeking would hang Resolve."""

    code = "PLAYBACK_ACTIVE"
    category = "busy"
    retryable = True
    remediation = "Stop playback in Resolve (or pass allow_during_playback) and retry."


class TimelineSwitchFailed(ResolveError):
    """``SetCurrentTimeline`` returned but the current timeline did not change."""

    code = "TIMELINE_SWITCH_FAILED"
    category = "not_applied"


class AddressNotFound(ResolveError):
    """One or more addressed objects do not exist; ``unresolved`` lists them."""

    code = "ADDRESS_NOT_FOUND"
    category = "bad_address"

    def __init__(self, *args, unresolved: list | None = None, **kw):
        super().__init__(*args, **kw)
        self.unresolved = list(unresolved or [])


class AmbiguousAddress(ResolveError):
    """A name matched more than one object; ``candidates`` lists them."""

    code = "AMBIGUOUS_ADDRESS"
    category = "bad_address"

    def __init__(self, *args, candidates: list | None = None, **kw):
        super().__init__(*args, **kw)
        self.candidates = list(candidates or [])


class InvalidAddress(ResolveError):
    """The reference is malformed (empty list, bare string, bad index)."""

    code = "INVALID_ADDRESS"
    category = "bad_address"


class InvalidClipInfo(ResolveError):
    """A clip-info row failed validation; ``code`` names the rule."""

    code = "INVALID_CLIP_INFO"
    category = "bad_address"

    def __init__(self, *args, row: int | None = None, **kw):
        super().__init__(*args, **kw)
        self.row = row


class WriteNotApplied(ResolveError):
    """Resolve accepted a write but a read-back disagrees."""

    code = "WRITE_NOT_APPLIED"
    category = "not_applied"


class ConfirmationRequired(ResolveError):
    """A destructive tool was called without its confirmation."""

    code = "CONFIRMATION_REQUIRED"
    category = "refused"


class DestructiveBlocked(ResolveError):
    """Safe mode refused a destructive tool."""

    code = "DESTRUCTIVE_BLOCKED"
    category = "refused"


class OutputPathRefused(ResolveError):
    """An output path is outside the allowed roots."""

    code = "OUTPUT_PATH_REFUSED"
    category = "refused"


class TrapRefused(ResolveError):
    """The call would hit a known Resolve trap; ``symbol`` names the ledger row."""

    code = "TRAP_REFUSED"
    category = "refused"

    def __init__(self, *args, symbol: str | None = None, **kw):
        super().__init__(*args, **kw)
        self.symbol = symbol


# ---------------------------------------------------------------------------
# Version + capability gates (L0-F-006)
# ---------------------------------------------------------------------------


def _parse_version(version: str) -> tuple[int, ...]:
    """Parse a dotted version string like ``"20.2.2"`` into a tuple.

    Non-numeric trailing fragments (e.g. build suffixes) are dropped.
    """
    parts: list[int] = []
    for chunk in version.split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def parse_build(version: str | None) -> tuple:
    """Parse a Resolve version string into a sortable key.

    ``"21.2.1.7"`` -> ``(21, 2, 1, 7, 1, 0)``; a beta such as ``"21.0.0b.20"``
    -> ``(21, 0, 0, 0, 0, 20)`` so a beta orders below the release of the same
    number.  Unparseable or empty input gives ``(0,)``-based keys that sort
    lowest.  The key is always ``(major, minor, patch, build, is_release, beta_n)``.
    """
    if not version:
        return (0, 0, 0, 0, 0, 0)
    text = str(version).strip().split()[-1] if str(version).strip() else ""
    beta = 0
    is_release = 1
    lower = text.lower()
    if "b" in lower and any(ch.isdigit() for ch in lower.split("b")[0]):
        head, _, tail = lower.partition("b")
        is_release = 0
        digits = "".join(ch for ch in tail if ch.isdigit())
        beta = int(digits) if digits else 0
        text = head
    nums = list(_parse_version(text))[:4]
    nums += [0] * (4 - len(nums))
    return (*nums, is_release, beta)


def compare_builds(a: str | None, b: str | None) -> int:
    """Return -1, 0 or 1 as build ``a`` is below, equal to or above ``b``."""
    ka, kb = parse_build(a), parse_build(b)
    return (ka > kb) - (ka < kb)


def _is_fusion_object(obj) -> bool:
    """True for Fusion Tool/Composition handles, where ``dir()`` omits real methods."""
    for klass in type(obj).__mro__:
        name = klass.__name__.lower()
        if name in {"tool", "composition", "fusiontool", "fusioncomp"}:
            return True
    return False


def api_has(obj, name: str) -> bool:
    """Capability test: does ``obj`` really have a callable ``name``?

    ``callable(getattr(obj, name, None))`` and, except on Fusion objects,
    ``name in dir(obj)``.  On the direct bridge an unknown method reads as
    ``None`` (not AttributeError), and some builds fabricate callables, so
    both parts are required.
    """
    if obj is None:
        return False
    try:
        if not callable(getattr(obj, name, None)):
            return False
        if _is_fusion_object(obj):
            return True
        return name in dir(obj)
    except Exception:
        return False


def _requires_method(obj, method_name: str, min_version: str, build: str | None = None) -> None:
    """Raise ``ResolveVersionTooOld`` if ``obj`` lacks ``method_name``.

    Thin alias over :func:`api_has` kept for ``tools/fairlight.py``.  When
    ``build`` (the connected build string) is given the message says
    'requires Resolve >= X, this build is Y' using a real comparison.
    """
    if api_has(obj, method_name):
        return
    _parse_version(min_version)  # validate format eagerly
    if build is None:
        build = _known_build()
    if build and compare_builds(build, min_version) >= 0:
        detail = (
            f"{method_name}() is not available on this Resolve build ({build}) even though "
            f"the documented floor is {min_version}."
        )
    elif build:
        detail = (
            f"{method_name}() is missing on this Resolve build — requires Resolve "
            f"≥{min_version}, this build is {build}."
        )
    else:
        detail = (
            f"{method_name}() is missing on this Resolve build — requires Resolve ≥{min_version}."
        )
    raise ResolveVersionTooOld(detail, build=build, floor=min_version)


def _known_build() -> str | None:
    """Connected build string if we already know it; never connects."""
    try:
        from . import resolve as _r

        return _r.known_build_string()
    except Exception:
        return None


# Studio-edition gate lives in ``resolve._require_studio(feature_name)`` —
# Wave 2 wrappers import it from there. No second helper here.


# ---------------------------------------------------------------------------
# Failure formatting
# ---------------------------------------------------------------------------


def _truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def mcp_errors_default() -> bool:
    """Whether failures are MCP errors by default.

    Off until L0-R-001 flips it.  ``CUTMASTER_MCP_ERRORS=1`` turns it on now;
    ``CUTMASTER_LEGACY_ERRORS=1`` is the one-release escape hatch that wins
    over everything.
    """
    if _truthy("CUTMASTER_LEGACY_ERRORS"):
        return False
    return _truthy("CUTMASTER_MCP_ERRORS")


def gate_default() -> bool:
    """Whether ``safe_resolve_call`` holds the Resolve call gate by default.

    Opt-in (``CUTMASTER_GATE=1``) until the lanes have marked file-only and
    long-running tools; ``@safe_resolve_call(gate=True)`` opts one tool in.
    """
    return _truthy("CUTMASTER_GATE")


def _ledger_note(tool_name: str) -> str:
    """Ledger note for ``tool_name`` (F-009 ``tool_map``), empty when unavailable."""
    try:
        from .ledger import tool_map  # type: ignore[attr-defined]

        fn = getattr(tool_map, "note_for", None)
        return str(fn(tool_name) or "") if callable(fn) else ""
    except Exception:
        return ""


def format_tool_error(exc: ResolveError, tool_name: str = "") -> str:
    """``CODE: message`` / remediation / ledger note, as the MCP error text."""
    lines = [f"{exc.code}: {exc}"]
    if exc.remediation:
        lines.append(exc.remediation)
    note = _ledger_note(tool_name) if tool_name else ""
    if note:
        lines.append(note)
    return "\n".join(lines)


def _is_none_not_callable(exc: BaseException) -> bool:
    return isinstance(exc, TypeError) and "'NoneType' object is not callable" in str(exc)


# ---------------------------------------------------------------------------
# Decorator (L0-F-005, L0-F-022)
# ---------------------------------------------------------------------------


def _legacy_text(exc: BaseException, name: str) -> str:
    """The pre-v7 error string for ``exc`` (kept byte-for-byte)."""
    if isinstance(exc, ResolveError):
        return f"Error: {exc}"
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, AttributeError | TypeError):
        return (
            f"Error: Resolve API returned an unexpected result in "
            f"{name}. This may indicate an API version mismatch "
            f"or that the required object is not available. Detail: {exc}"
        )
    return f"Error: Unexpected failure in {name}: {exc}"


def _as_resolve_error(exc: BaseException, name: str) -> ResolveError | None:
    """Map a non-ResolveError exception to a typed one, or None for 'pass text through'."""
    if isinstance(exc, ValueError):
        return None
    if _is_none_not_callable(exc):
        build = _known_build()
        where = f" (build {build})" if build else ""
        return ResolveVersionTooOld(
            f"{name} called a Resolve method that does not exist on this build{where}.",
            build=build,
            remediation="Update Resolve, or use a tool that supports this build.",
        )
    if isinstance(exc, AttributeError | TypeError):
        return ResolveError(
            f"Resolve API returned an unexpected result in {name}: {exc}",
            code="UNEXPECTED_RESULT",
            category="unsupported",
            remediation="This may be an API version mismatch or a missing object.",
        )
    return ResolveError(
        f"Unexpected failure in {name}: {exc}",
        code="UNEXPECTED_FAILURE",
        category="not_applied",
    )


def safe_resolve_call(func=None, *, gate: bool | None = None, mcp_errors: bool | None = None):
    """Turn exceptions from Resolve API calls into tool failures.

    Usable bare (``@safe_resolve_call``) or with options
    (``@safe_resolve_call(gate=False)``).

    * ``mcp_errors`` — True raises ``ToolError`` (an ``isError`` result), False
      returns the legacy ``"Error: ..."`` string, None (default) follows
      :func:`mcp_errors_default` at call time.
    * ``gate`` — True holds the Resolve call gate for the body, False never,
      None (default) follows :func:`gate_default` at call time.

    ``ValueError`` raised by ``_boilerplate()`` is passed through as-is because
    it already contains a clean, human-readable message.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            use_mcp = mcp_errors_default() if mcp_errors is None else mcp_errors
            use_gate = gate_default() if gate is None else gate
            try:
                if use_gate:
                    from . import resolve_gate

                    with resolve_gate.hold(fn.__name__):
                        return fn(*args, **kwargs)
                return fn(*args, **kwargs)
            except Exception as exc:
                if _is_tool_error(exc):
                    raise
                if isinstance(exc, ResolveError):
                    typed: ResolveError | None = exc
                else:
                    typed = _as_resolve_error(exc, fn.__name__)
                if isinstance(exc, ResolveError):
                    log.warning("Resolve error in %s: %s", fn.__name__, exc)
                elif isinstance(exc, AttributeError | TypeError):
                    log.warning("Resolve API error in %s: %s", fn.__name__, exc)
                elif not isinstance(exc, ValueError):
                    log.exception("Unexpected error in %s", fn.__name__)
                if use_mcp:
                    raise _tool_error(
                        format_tool_error(typed, fn.__name__) if typed is not None else str(exc)
                    ) from exc
                return _legacy_text(exc, fn.__name__)

        return wrapper

    if func is not None and callable(func):
        return decorate(func)
    return decorate


def _tool_error(text: str):
    from fastmcp.exceptions import ToolError

    return ToolError(text)


def _is_tool_error(exc: BaseException) -> bool:
    try:
        from fastmcp.exceptions import ToolError
    except Exception:  # pragma: no cover - fastmcp is a hard dependency
        return False
    return isinstance(exc, ToolError)
