"""``cutmaster-ai <group> <command> [--flag value ...] [--json]``: the shell entry point (L0-S-008).

The same tools the MCP server lists, called from a shell by an agent that would rather not load
tool schemas (measured on Claude: ``search`` 6.8k, ``slim`` 123.8k, ``full`` 197k tokens).

Nothing here is a second copy of a tool.  The command table, the argument flags and the help are
derived at run time from the server's own registry: a group is a toolset (``surface.DOMAINS``), a
command is the tool name without ``cutmaster_`` (underscores become hyphens), a flag is a
parameter from the tool's schema.  A call is ``server.call_tool`` with the whole middleware chain
on, exactly as a client's ``tools/call`` is, so ``CUTMASTER_SAFE_MODE``, the destructive
registry, trap acknowledgement, the audit log, ``CUTMASTER_DISABLE_CODE_EXECUTION`` and
``CUTMASTER_TOOLSETS`` apply unchanged.  A tool hidden by those switches is "unknown command".

Differences from MCP that follow from being a process per call:

* confirm tokens (``CUTMASTER_SAFE_MODE=confirm``) live in a file beside the audit log instead
  of in memory, so the token a first call prints redeems on the second call's process;
* images and other non-text results are reported by type and size, not carried (use MCP);
* failures are typed (``errors.py``) and map to a JSON error body and an exit code.

Exit codes: 0 ok; 1 the call did not take effect or failed unexpectedly; 2 usage (unknown
group, command or flag, bad value); 3 Resolve not connected or no project open; 4 an address
did not resolve; 5 not supported by this Resolve build; 6 Resolve busy (retry); 7 refused by the
safety layer (safe mode, confirmation required, trap, path).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import inspect
import json
import logging
import os
import re
import secrets
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .safety.classes import PREFIX
from .surface import DOMAINS, META_TOOLS, OTHER_DOMAIN, domain_of, first_paragraph, short_param

#: First words that belong to the CLI, not to the stdio server.
COMMANDS = ("tools", "search", "describe")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_BY_CATEGORY = {
    "not_applied": EXIT_FAILED,
    "not_connected": 3,
    "bad_address": 4,
    "unsupported": 5,
    "busy": 6,
    "refused": 7,
}

TOKEN_FILE = "cli-confirm-tokens.json"
LIST_SUMMARY = 100  # characters of a summary in a command listing

_TYPES = {"string": "string", "integer": "integer", "number": "number", "boolean": "boolean"}


def is_command(word: str) -> bool:
    """True when ``word`` starts a CLI invocation rather than the stdio server."""
    return word in (*COMMANDS, "help", *DOMAINS, OTHER_DOMAIN)


class UsageError(Exception):
    """A bad command line; carries a message, becomes exit code 2."""

    code = "USAGE"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # type: ignore[override]
        raise UsageError(message)


# ---------------------------------------------------------------------------
# The command table, read from the registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Command:
    tool: str  # cutmaster_list_timelines
    group: str  # timeline
    name: str  # list-timelines
    cls: str  # read | write | destructive
    summary: str
    schema: dict[str, Any]
    description: str
    obj: Any = None  # the registered tool, for the catalogue's full text

    @property
    def line(self) -> str:
        return f"{self.group} {self.name}"


def command_name(tool: str) -> str:
    return tool.removeprefix(PREFIX).replace("_", "-")


def _norm(word: str) -> str:
    return word.strip().lower().removeprefix(PREFIX).replace("_", "-")


async def load_commands(server) -> list[Command]:
    """Every tool this process may call (hidden tools are absent), minus the catalogue tools."""
    from .surface import tool_class_name

    tools = await server.list_tools(run_middleware=False)
    out = [
        Command(
            tool=t.name,
            group=domain_of(t.name),
            name=command_name(t.name),
            cls=tool_class_name(t.name),
            summary=first_paragraph(t.description or ""),
            schema=t.parameters or {},
            description=inspect.cleandoc(t.description or ""),
            obj=t,
        )
        for t in tools
        if t.name not in META_TOOLS
    ]
    return sorted(out, key=lambda c: (c.group, c.name))


def groups_of(commands: list[Command]) -> dict[str, list[Command]]:
    found: dict[str, list[Command]] = {}
    for c in commands:
        found.setdefault(c.group, []).append(c)
    order = (*DOMAINS, OTHER_DOMAIN)
    return {g: found[g] for g in order if g in found}


# ---------------------------------------------------------------------------
# Parameters: JSON schema -> flags
# ---------------------------------------------------------------------------


def flag_of(param: str) -> str:
    return "--" + param.replace("_", "-")


def param_kind(prop: dict[str, Any]) -> tuple[str, list[str] | None]:
    """``(kind, choices)``: kind is string, integer, number, boolean or json."""
    options = prop.get("anyOf") or prop.get("oneOf")
    if options:
        rest = [o for o in options if isinstance(o, dict) and o.get("type") != "null"]
        if len(rest) == 1:
            return param_kind(
                {k: v for k, v in prop.items() if k not in ("anyOf", "oneOf")} | rest[0]
            )
        kinds = {o.get("type") for o in rest}
        if kinds and kinds <= {"integer", "number"}:
            return "number", None
        return "json", None
    kind = prop.get("type")
    if isinstance(kind, list):
        kind = (
            next((k for k in kind if k != "null"), None) if len(set(kind) - {"null"}) == 1 else None
        )
    choices = prop.get("enum")
    if choices and all(isinstance(v, str) for v in choices):
        return "string", list(choices)
    return _TYPES.get(kind, "json"), None


def _json_arg(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw  # a schema that also accepts a string takes the raw text


def _json_only(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expects a JSON value, got {raw!r}") from exc


def command_parser(cmd: Command) -> _Parser:
    from .safety import destructive

    parser = _Parser(prog=f"cutmaster-ai {cmd.line}", add_help=False)
    props = cmd.schema.get("properties", {}) or {}
    for key, prop in props.items():
        kind, choices = param_kind(prop)
        opts: dict[str, Any] = {"dest": key, "default": argparse.SUPPRESS, "help": ""}
        if kind == "boolean":
            parser.add_argument(flag_of(key), action=argparse.BooleanOptionalAction, **opts)
            continue
        if kind == "json":
            types = {o.get("type") for o in (prop.get("anyOf") or prop.get("oneOf") or [prop])}
            only_json = "string" not in types and None not in types
            opts["type"] = _json_only if only_json else _json_arg
        elif kind in ("integer", "number"):
            opts["type"] = int if kind == "integer" else float
        if choices:
            opts["choices"] = choices
        parser.add_argument(flag_of(key), **opts)
    entry = destructive.REGISTRY.get(cmd.tool)
    if entry is not None and "confirm_token" not in props:
        parser.add_argument("--confirm-token", dest="confirm_token", default=argparse.SUPPRESS)
    if entry is not None and entry.trap and "acknowledge_trap" not in props:
        parser.add_argument(
            "--acknowledge-trap",
            dest="acknowledge_trap",
            action=argparse.BooleanOptionalAction,
            default=argparse.SUPPRESS,
        )
    parser.add_argument("--args-json", dest="_args_json", default=None)
    parser.add_argument("--json", dest="_json", action="store_true")
    return parser


def parameters_of(cmd: Command) -> list[dict[str, Any]]:
    from .safety import destructive

    props = cmd.schema.get("properties", {}) or {}
    required = set(cmd.schema.get("required", []) or [])
    rows = []
    for key, prop in props.items():
        kind, choices = param_kind(prop)
        row: dict[str, Any] = {
            "name": key,
            "flag": flag_of(key)
            if kind != "boolean"
            else f"{flag_of(key)} / --no-{key.replace('_', '-')}",
            "type": "JSON" if kind == "json" else kind,
            "required": key in required,
        }
        if "default" in prop:
            row["default"] = prop["default"]
        if choices:
            row["choices"] = choices
        text = inspect.cleandoc(str(prop.get("description") or ""))
        if text:
            row["description"] = text
        rows.append(row)
    entry = destructive.REGISTRY.get(cmd.tool)
    if entry is not None and "confirm_token" not in props:
        rows.append(
            {
                "name": "confirm_token",
                "flag": "--confirm-token",
                "type": "string",
                "required": False,
                "description": "Only in CUTMASTER_SAFE_MODE=confirm: the token the refused first call returned.",
            }
        )
    return rows


def merge_arguments(cmd: Command, ns: argparse.Namespace, stdin=None) -> dict[str, Any]:
    """Flags over ``--args-json``; unknown names and missing required parameters are usage errors."""
    flags = {k: v for k, v in vars(ns).items() if not k.startswith("_")}
    raw = getattr(ns, "_args_json", None)
    base: dict[str, Any] = {}
    if raw is not None:
        text = (stdin or sys.stdin).read() if raw == "-" else raw
        try:
            base = json.loads(text)
        except ValueError as exc:
            raise UsageError(f"--args-json is not valid JSON: {exc}") from exc
        if not isinstance(base, dict):
            raise UsageError("--args-json must be a JSON object of parameter names and values")
    args = {**base, **flags}
    props = cmd.schema.get("properties", {}) or {}
    extra = {"confirm_token", "acknowledge_trap"}
    unknown = sorted(k for k in args if k not in props and k not in extra)
    if unknown:
        raise UsageError(
            f"{cmd.line} has no parameter {', '.join(unknown)}; "
            f"it takes: {', '.join(props) or 'nothing'}"
        )
    missing = [k for k in cmd.schema.get("required", []) or [] if k not in args]
    if missing:
        raise UsageError("missing required: " + ", ".join(flag_of(k) for k in missing))
    return args


# ---------------------------------------------------------------------------
# Errors: typed -> JSON body and exit code
# ---------------------------------------------------------------------------


def _error_classes() -> dict[str, type]:
    from .errors import ResolveError

    found: dict[str, type] = {}
    stack = [ResolveError]
    while stack:
        cls = stack.pop()
        found.setdefault(cls.code, cls)
        stack.extend(cls.__subclasses__())
    return found


_CODE_LINE = re.compile(r"^(?:Error calling tool '[^']*': )?([A-Z][A-Z0-9_]{2,}): ")
_PREFIX = re.compile(r"^Error calling tool '[^']*': ")
_TOKEN = re.compile(r"confirm_token='([^']+)'")


def _typed(exc: BaseException):
    from .errors import ResolveError

    cur: BaseException | None = exc
    for _ in range(6):
        if cur is None:
            return None
        if isinstance(cur, ResolveError):
            return cur
        cur = cur.__cause__
    return None


def error_body(exc: BaseException) -> tuple[dict[str, Any], int]:
    """The ``error`` object and the exit code for an exception raised by a call."""
    from fastmcp.exceptions import NotFoundError, ValidationError

    if isinstance(exc, UsageError):
        return {"code": exc.code, "category": "usage", "message": str(exc)}, EXIT_USAGE
    if isinstance(exc, NotFoundError):
        return {
            "code": "UNKNOWN_COMMAND",
            "category": "usage",
            "message": _PREFIX.sub("", str(exc)),
        }, EXIT_USAGE
    if isinstance(exc, ValidationError):
        lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
        return {
            "code": "INVALID_ARGUMENTS",
            "category": "usage",
            "message": " ".join(lines[:3]),
        }, EXIT_USAGE
    typed = _typed(exc)
    if typed is not None:
        body = {
            "code": typed.code,
            "category": typed.category,
            "message": str(typed),
            "retryable": typed.retryable,
        }
        if typed.remediation:
            body["remediation"] = typed.remediation
        token = getattr(typed, "token", None) or (_TOKEN.search(str(typed)) or [None, None])[1]
        if token:
            body["confirm_token"] = token
        return body, EXIT_BY_CATEGORY.get(typed.category, EXIT_FAILED)
    text = _PREFIX.sub("", str(exc)).strip() or type(exc).__name__
    match = _CODE_LINE.match(text)
    code = match.group(1) if match else "TOOL_ERROR"
    cls = _error_classes().get(code)
    category = getattr(cls, "category", "not_applied")
    head, _, rest = text.partition("\n")
    body = {"code": code, "category": category, "message": head[match.end() :] if match else head}
    if rest.strip():
        body["remediation"] = rest.strip()
    return body, EXIT_BY_CATEGORY.get(category, EXIT_FAILED)


# ---------------------------------------------------------------------------
# Confirm tokens that survive the process
# ---------------------------------------------------------------------------


def _file_token_store():
    from .safety.destructive import TOKEN_TTL_SECONDS, TokenStore

    class FileTokenStore(TokenStore):
        """``TokenStore`` whose tokens live in a 0600 file, so a second process can redeem them."""

        def __init__(self, path: Path, ttl: float = TOKEN_TTL_SECONDS):
            super().__init__(ttl, clock=time.time)
            self.path = path

        @contextlib.contextmanager
        def _locked(self):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                import fcntl
            except ImportError:  # pragma: no cover - Windows: single process at a time
                yield
                return
            with open(self.path.with_suffix(".lock"), "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)

        def _read(self) -> dict[str, Any]:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            now = self._clock()
            return {t: v for t, v in data.items() if isinstance(v, dict) and v.get("exp", 0) > now}

        def _write(self, items: dict[str, Any]) -> None:
            tmp = self.path.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(items, f)
            os.replace(tmp, self.path)

        def mint(self, binding: tuple) -> str:
            token = secrets.token_urlsafe(16)
            try:
                with self._locked():
                    items = self._read()
                    items[token] = {"exp": self._clock() + self._ttl, "binding": list(binding)}
                    self._write(items)
            except OSError:  # no writable state directory: fall back to this process only
                return super().mint(binding)
            return token

        def redeem(self, token: str, binding: tuple) -> bool:
            try:
                with self._locked():
                    items = self._read()
                    item = items.pop(token, None)
                    self._write(items)
            except OSError:
                return super().redeem(token, binding)
            return item is not None and item["binding"] == list(binding)

    return FileTokenStore


def persist_confirm_tokens(server) -> None:
    """Swap the safety middleware's in-memory token store for the file-backed one."""
    from .safety import destructive

    mw = next((m for m in server.middleware if isinstance(m, destructive.SafetyMiddleware)), None)
    if mw is not None:
        mw.tokens = _file_token_store()(destructive.audit_path().parent / TOKEN_FILE)


_LOGGERS = ("fastmcp", "FastMCP", "cutmaster-ai", "mcp")


@contextlib.contextmanager
def _process_setup(server):
    """What a CLI process changes about itself, undone on exit so ``main`` can run in-process.

    Failures are raised, not returned as ``Error:`` strings (``CUTMASTER_MCP_ERRORS``); tool
    logging goes to stderr and below ERROR it stays silent, since stdout is the result; confirm
    tokens live in a file, since the next call is another process.
    """
    from .safety import destructive

    env_before = os.environ.get("CUTMASTER_MCP_ERRORS")
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    levels = {n: logging.getLogger(n).level for n in _LOGGERS}
    mw = next((m for m in server.middleware if isinstance(m, destructive.SafetyMiddleware)), None)
    tokens = mw.tokens if mw is not None else None
    os.environ.setdefault("CUTMASTER_MCP_ERRORS", "1")
    logging.basicConfig(stream=sys.stderr, level=logging.ERROR, force=True)
    for name in _LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    persist_confirm_tokens(server)
    try:
        yield
    finally:
        if env_before is None:
            os.environ.pop("CUTMASTER_MCP_ERRORS", None)
        else:
            os.environ["CUTMASTER_MCP_ERRORS"] = env_before
        root.handlers[:] = handlers
        root.setLevel(level)
        for name, lvl in levels.items():
            logging.getLogger(name).setLevel(lvl)
        if mw is not None:
            mw.tokens = tokens


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def _unpack(result) -> tuple[Any, list[dict[str, Any]]]:
    """A tool result as (value, non-text attachments).  JSON text is parsed."""
    texts, extras = [], []
    for block in getattr(result, "content", None) or []:
        if getattr(block, "type", "") == "text":
            texts.append(block.text)
        else:
            data = getattr(block, "data", None) or ""
            extras.append(
                {
                    "type": getattr(block, "type", "unknown"),
                    "mimeType": getattr(block, "mimeType", None),
                    "size": len(data),
                    "note": "not carried by the CLI; use the MCP server for image results",
                }
            )
    text = "\n".join(texts)
    if not texts and getattr(result, "structured_content", None) is not None:
        return result.structured_content, extras
    if text.lstrip().startswith(("{", "[")):
        with contextlib.suppress(ValueError):
            return json.loads(text), extras
    return text, extras


class Out:
    """Where a command writes: ``--json`` bodies and results to stdout, plain errors to stderr."""

    def __init__(self, as_json: bool, stdout=None, stderr=None):
        self.as_json = as_json
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr

    def ok(self, body: dict[str, Any], text: str) -> int:
        print(_dump({"ok": True, **body}) if self.as_json else text, file=self.stdout)
        return EXIT_OK

    def fail(self, exc: BaseException, tool: str | None = None) -> int:
        body, code = error_body(exc)
        if self.as_json:
            out: dict[str, Any] = {"ok": False}
            if tool:
                out["tool"] = tool
            print(_dump({**out, "error": body}), file=self.stdout)
        else:
            lines = [f"{body['code']}: {body['message']}"]
            if body.get("remediation"):
                lines.append(body["remediation"])
            if body.get("confirm_token"):
                lines.append(f"confirm_token: {body['confirm_token']}")
            print("\n".join(lines), file=self.stderr)
        return code


# ---------------------------------------------------------------------------
# Help, listing and search
# ---------------------------------------------------------------------------


def _row(c: Command) -> dict[str, str]:
    return {"command": c.line, "tool": c.tool, "safety": c.cls, "summary": c.summary}


def _listing(c: Command) -> str:
    return f"  {c.name}  [{c.cls}]  {short_param(c.summary, LIST_SUMMARY)}"


def top_help(commands: list[Command], out: Out) -> int:
    groups = groups_of(commands)
    body = {
        "usage": "cutmaster-ai <group> <command> [--flag value ...] [--json]",
        "groups": [{"group": g, "commands": len(cs)} for g, cs in groups.items()],
        "find": "cutmaster-ai tools <plain words>",
    }
    text = "\n".join(
        [
            "usage: cutmaster-ai <group> <command> [--flag value ...] [--json]",
            "       cutmaster-ai tools <plain words> [--group G] [--safety read|write|destructive]",
            "       cutmaster-ai <group> --help        list a group's commands",
            "       cutmaster-ai <group> <command> --help",
            "       cutmaster-ai doctor | --version    (no argument starts the MCP server on stdio)",
            "",
            "groups:",
            *(f"  {g:<9} {len(cs)} commands" for g, cs in groups.items()),
        ]
    )
    return out.ok(body, text)


def group_help(group: str, commands: list[Command], out: Out) -> int:
    members = groups_of(commands).get(group, [])
    text = "\n".join([f"cutmaster-ai {group} <command>", "", *map(_listing, members)])
    return out.ok({"group": group, "commands": [_row(c) for c in members]}, text)


def _facts(cmd: Command) -> str:
    """Safety class, domain, version floor and known limits: the head of ``describe_tool``."""
    from .tools.catalog import describe_text

    text = describe_text(cmd.obj)
    head = text.split(cmd.description, 1)[0] if cmd.description in text else ""
    return head.strip().split("\n", 1)[-1].strip()


def command_help(cmd: Command, out: Out) -> int:
    params = parameters_of(cmd)
    facts = _facts(cmd)
    body = {
        "command": cmd.line,
        "tool": cmd.tool,
        "safety": cmd.cls,
        "facts": facts,
        "description": cmd.description,
        "parameters": params,
        "also": ["--json", "--args-json '{...}'  (or - for stdin; flags win over it)"],
    }
    lines = [f"cutmaster-ai {cmd.line}  [{cmd.cls}]", facts, "", cmd.description, ""]
    if params:
        lines.append("flags (a value that starts with - needs --flag=value):")
        for p in params:
            bits = [p["type"], "required" if p["required"] else "optional"]
            if "default" in p:
                bits.append(f"default {json.dumps(p['default'])}")
            if p.get("choices"):
                bits.append("one of " + ", ".join(p["choices"]))
            lines.append(f"  {p['flag']} ({', '.join(bits)})")
            if p.get("description"):
                lines.append("      " + p["description"].replace("\n", "\n      "))
    else:
        lines.append("no flags")
    lines += ["", '  --json            wrap the result in {"ok": ..., "result": ...}']
    lines.append("  --args-json JSON  all parameters as one JSON object ('-' reads stdin)")
    return out.ok(body, "\n".join(lines))


async def _search(
    server, commands: list[Command], query: str, limit, group, safety, out: Out
) -> int:
    from .safety.classes import CLASSES
    from .tools.catalog import ToolIndex

    if group and group not in groups_of(commands):
        raise UsageError(f"--group must be one of {', '.join(groups_of(commands))}")
    if safety and safety not in CLASSES:
        raise UsageError("--safety must be read, write or destructive")
    by_tool = {c.tool: c for c in commands}
    if query:
        index = ToolIndex(list(await server.list_tools(run_middleware=False)))
        hits = [by_tool[index.tools[i].name] for i in index.search(query, limit, group, safety)]
        hits = [c for c in hits if c.tool in by_tool]
    else:
        hits = [
            c
            for c in commands
            if (not group or c.group == group) and (not safety or c.cls == safety)
        ]
        if not group and not safety:
            return top_help(commands, out)
    text = "\n".join(f"{c.line}  [{c.cls}]  {c.summary}" for c in hits) or (
        "No command matched. Try other words, or drop --group / --safety."
    )
    return out.ok({"query": query, "matches": [_row(c) for c in hits]}, text)


def _tools_command(argv: list[str], server, commands: list[Command], out: Out) -> int:
    p = _Parser(prog="cutmaster-ai tools", add_help=False)
    p.add_argument("words", nargs="*")
    p.add_argument("--group", "--domain", default="")
    p.add_argument("--safety", default="")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--json", dest="_json", action="store_true")
    ns = p.parse_args(argv)
    limit = max(1, min(ns.limit, 25))
    return asyncio.run(
        _search(server, commands, " ".join(ns.words), limit, ns.group, ns.safety, out)
    )


# ---------------------------------------------------------------------------
# Running a command
# ---------------------------------------------------------------------------


def _find(commands: list[Command], group: str, name: str) -> Command | None:
    return next((c for c in commands if c.group == group and c.name == name), None)


def _unknown(commands: list[Command], group: str, word: str) -> UsageError:
    elsewhere = [c.group for c in commands if c.name == word]
    if elsewhere:
        return UsageError(
            f"{word!r} is in group {elsewhere[0]!r}: cutmaster-ai {elsewhere[0]} {word}"
        )
    names = [c.name for c in commands if c.group == group]
    close = difflib.get_close_matches(word, names, n=3)
    tail = f" Did you mean: {', '.join(close)}?" if close else ""
    return UsageError(
        f"no command {word!r} in group {group!r} (or the tool is hidden by safe mode, "
        f"the toolsets or the code-execution switch).{tail} List them: cutmaster-ai {group} --help"
    )


async def _invoke(server, cmd: Command, arguments: dict[str, Any]):
    return await server.call_tool(cmd.tool, arguments)


def run_command(cmd: Command, argv: list[str], server, out: Out) -> int:
    ns = command_parser(cmd).parse_args(argv)
    arguments = merge_arguments(cmd, ns)
    with contextlib.redirect_stdout(sys.stderr):  # a tool that prints must not corrupt the result
        result = asyncio.run(_invoke(server, cmd, arguments))
    value, attachments = _unpack(result)
    if isinstance(value, str) and value.startswith("Error: "):  # CUTMASTER_LEGACY_ERRORS=1
        raise RuntimeError(value)
    body: dict[str, Any] = {"tool": cmd.tool, "command": cmd.line, "result": value}
    if attachments:
        body["attachments"] = attachments
    text = value if isinstance(value, str) else _dump(value)
    if attachments:
        text += "\n" + _dump({"attachments": attachments})
    return out.ok(body, text)


def _dispatch(argv: list[str], server, out: Out, wants_help: bool, state: dict[str, Any]) -> int:
    commands = asyncio.run(load_commands(server))
    head = _norm(argv[0]) if argv and not argv[0].startswith("-") else ""
    if not argv or head in ("", "help") or (argv[0] in ("-h", "--help")):
        return top_help(commands, out)
    if head in ("tools", "search"):
        if wants_help:
            return top_help(commands, out)
        return _tools_command(argv[1:], server, commands, out)
    if head == "describe":
        words = [_norm(a) for a in argv[1:] if not a.startswith("-")]
        cmd = (
            _find(commands, *words[:2])
            if len(words) >= 2
            else next((c for c in commands if c.name == (words[0] if words else "")), None)
        )
        if cmd is None:
            raise UsageError(
                "usage: cutmaster-ai describe <group> <command>  (or just the command)"
            )
        return command_help(cmd, out)
    groups = groups_of(commands)
    if head not in groups:
        close = difflib.get_close_matches(head, [*groups, *COMMANDS, "doctor"], n=3)
        tail = f" Did you mean: {', '.join(close)}?" if close else ""
        raise UsageError(f"unknown group {argv[0]!r}.{tail} Groups: {', '.join(groups)}")
    rest = [a for a in argv[1:]]
    if not rest or rest[0].startswith("-"):
        return group_help(head, commands, out)
    cmd = _find(commands, head, _norm(rest[0]))
    if cmd is None:
        raise _unknown(commands, head, _norm(rest[0]))
    state["tool"] = cmd.tool
    if wants_help:
        return command_help(cmd, out)
    return run_command(cmd, rest[1:], server, out)


def main(argv: list[str], server=None) -> int:
    """Run one CLI invocation; returns the exit code."""
    out = Out("--json" in argv)
    wants_help = any(a in ("-h", "--help") for a in argv)
    state: dict[str, Any] = {"tool": None}
    try:
        if server is None:
            from .config import mcp as server  # noqa: PLC0415 - the registry, once imported
        with _process_setup(server):
            return _dispatch(argv, server, out, wants_help, state)
    except KeyboardInterrupt:
        return 130
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - every failure becomes a JSON body and an exit code
        return out.fail(exc, state["tool"])
