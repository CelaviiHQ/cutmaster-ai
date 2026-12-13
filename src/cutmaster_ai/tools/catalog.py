"""Tool catalogue: search the tools, describe one, run one by name (L0-S-004, L0-S-006).

``cutmaster_describe_tool`` serves the long text the ``slim`` and ``search`` surfaces leave
out of ``tools/list``.  ``cutmaster_search_tools`` finds a tool from plain words.  The three
run tools call any other tool by name, split by safety class so a client's read-only hints
and per-class permissions still apply; they are listed only on the ``search`` surface
(``CUTMASTER_SURFACE=search``) but callable on every surface.

A run tool does not execute the target itself: it re-enters the server's own ``call_tool``
with the middleware chain on, so ``SafetyMiddleware`` (confirm tokens, trap acknowledgement,
safe mode, audit log), the code-execution switch and the JSON-argument repair see the real
tool name exactly as they do for a direct call.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from typing import Any

from fastmcp import Context

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, ResolveError
from ..safety.classes import DESTRUCTIVE, PREFIX, READ, WRITE
from ..surface import (
    CORE_TOOLS,
    DOMAINS,
    META_TOOLS,
    domain_of,
    first_paragraph,
    tool_class_name,
)

# ---------------------------------------------------------------------------
# Search: a small BM25 over name, description and parameter names
# ---------------------------------------------------------------------------

# Phrases and shapes a user types that carry a tool word the plain words do not.
_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"\b(get rid of|take out|throw away|take away|clean out)\b", ("delete", "clear")),
    (r"\bhow (many|much)\b", ("count", "get", "list")),
    (r"\bhow (far|long)\b", ("progress", "status")),
    (r"\b(right now|currently|am i on|am i in|do i have open|is open)\b", ("current", "status")),
    (r"\bbring in\b", ("import",)),
    (r"\b[av]\d{1,2}\b", ("track",)),  # A2, V1
    (r"\ba\d{1,2}\b", ("audio", "fairlight")),
    (r"\bv\d{1,2}\b", ("video",)),
    (r"\b\d{3,4} ?x ?\d{3,4}\b", ("resolution", "render", "format")),
    (r"-?\d+(\.\d+)? ?db\b", ("volume", "level", "audio")),
    (r"\b[a-z]{1,2}\d{3,}\b", ("clip",)),  # camera clip names such as C0045
    (r"\b(red|green|blue|yellow|pink|purple|cyan|orange|teal|violet)\b", ("color",)),
)
_QUESTION = re.compile(
    r"^\s*(what|which|how|is|are|does|do|did|where|who|show|tell|list|whats|what's)\b"
)
_PATH = re.compile(r"(?:/[\w.\- ]+){2,}|[A-Za-z]:\\\S+")

_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "from",
        "with",
        "and",
        "or",
        "is",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "my",
        "me",
        "i",
        "we",
        "you",
        "your",
        "please",
        "can",
        "could",
        "would",
        "should",
        "how",
        "do",
        "does",
        "did",
        "what",
        "which",
        "where",
        "when",
        "who",
        "all",
        "any",
        "some",
        "everything",
        "anything",
        "something",
        "stuff",
        "thing",
        "things",
        "want",
        "need",
        "like",
        "just",
        "then",
        "also",
        "be",
        "are",
        "was",
        "were",
        "been",
        "into",
        "onto",
        "as",
        "by",
        "about",
        "up",
        "out",
        "so",
        "there",
        "their",
        "them",
        "they",
        "us",
        "our",
    ]
)

# Words a person uses that the tool names do not: each maps to the words the names use.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "change": ("set", "update"),
    "modify": ("set", "update"),
    "edit": ("set", "update"),
    "adjust": ("set",),
    "turn": ("set", "enabled"),
    "switch": ("set", "switch"),
    "toggle": ("set", "enabled"),
    "show": ("get", "list"),
    "display": ("get", "list"),
    "see": ("get", "list"),
    "view": ("get", "list"),
    "tell": ("get",),
    "find": ("search", "list", "get"),
    "lookup": ("get",),
    "check": ("get", "verify", "status"),
    "read": ("get",),
    "fetch": ("get",),
    "retrieve": ("get",),
    "remove": ("delete", "clear"),
    "erase": ("delete", "clear"),
    "trash": ("delete",),
    "discard": ("delete",),
    "wipe": ("clear", "delete"),
    "reset": ("reset", "clear"),
    "disable": ("set", "enabled"),
    "enable": ("set", "enabled"),
    "off": ("enabled",),
    "mute": ("set", "enabled", "volume", "track"),
    "make": ("create",),
    "new": ("create",),
    "build": ("create",),
    "generate": ("create", "generate"),
    "start": ("start", "create"),
    "begin": ("start",),
    "put": ("add", "insert", "append"),
    "place": ("add", "insert"),
    "attach": ("add",),
    "drop": ("add", "insert"),
    "bring": ("import",),
    "ingest": ("import",),
    "load": ("import", "load", "open"),
    "open": ("open", "load"),
    "output": ("render", "export"),
    "deliver": ("render", "export"),
    "encode": ("render", "codec", "format"),
    "publish": ("render", "export"),
    "rename": ("rename", "set", "name"),
    "label": ("set", "name", "label"),
    "copy": ("copy", "duplicate"),
    "clone": ("duplicate", "copy"),
    "split": ("cut", "split"),
    "cut": ("cut", "split"),
    "trim": ("set", "item", "start", "end"),
    "footage": ("clip", "media"),
    "video": ("clip", "video"),
    "shot": ("clip", "item"),
    "picture": ("frame", "still", "video"),
    "photo": ("still", "frame"),
    "screenshot": ("still", "frame", "grab"),
    "colour": ("color",),
    "grade": ("color", "grade"),
    "grading": ("color", "grade"),
    "correct": ("color", "grade"),
    "look": ("color", "lut", "look"),
    "subtitle": ("caption", "subtitle"),
    "caption": ("subtitle", "caption"),
    "transcript": ("transcribe", "transcription"),
    "speech": ("transcribe", "voice"),
    "retime": ("speed",),
    "slow": ("speed",),
    "fast": ("speed",),
    "volume": ("volume", "level", "audio"),
    "loudness": ("audio", "level"),
    "sound": ("audio",),
    "music": ("audio",),
    "fps": ("frame", "rate"),
    "framerate": ("frame", "rate"),
    "resolution": ("resolution", "format", "setting"),
    "jump": ("set", "current", "switch"),
    "go": ("set", "current", "switch"),
    "end": ("append",),
    "stick": ("add", "append", "insert"),
    "append": ("add",),
    "count": ("count", "get"),
    "progress": ("progress", "status", "check"),
    "continue": ("continuity",),
    "continuity": ("continuity", "visual"),
    "mark": ("set", "marker", "color"),
    "markers": ("marker",),
    "preset": ("preset",),
    "tracks": ("track",),
    "layer": ("track",),
    "frames": ("frame",),
    "timecode": ("timecode", "frame", "playhead"),
    "playhead": ("playhead", "position"),
    "script": ("execute", "script"),
    "run": ("execute", "start", "run"),
    "python": ("execute", "python"),
}


def _stem(token: str) -> str:
    t = token
    if len(t) >= 5 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) >= 4 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) >= 6 and t.endswith("ly"):
        t = t[:-2]
    for suf in ("ing", "ed"):
        if len(t) >= len(suf) + 3 and t.endswith(suf):
            t = t[: -len(suf)]
            if len(t) >= 3 and t[-1] == t[-2] and t[-1] not in "aeiou":
                t = t[:-1]
            break
    return t


def _norm(text: str) -> str:
    """Lower case; ``H.265`` and ``h-265`` read as ``h265``, so a typed codec matches its tool."""
    return re.sub(r"(?<=[a-z])[.\-](?=\d)", "", text.lower())


def _tokens(text: str) -> list[str]:
    out = []
    for raw in re.split(r"[^a-z0-9]+", _norm(text)):
        if len(raw) > 1 and raw not in _STOP:
            out.append(_stem(raw))
    return out


def _doc_tokens(tool, domain: str, cls: str) -> list[str]:
    name_words = [_stem(w) for w in tool.name.removeprefix(PREFIX).split("_") if len(w) > 1]
    desc = (tool.description or "").strip()
    head = first_paragraph(desc)
    props = (tool.parameters or {}).get("properties", {}) or {}
    params = _tokens(" ".join(props))
    param_text = _tokens(" ".join(str(p.get("description") or "") for p in props.values()))
    return (
        name_words * 4
        + _tokens(head) * 2
        + _tokens(desc[len(head) :])
        + params
        + param_text
        + _tokens(f"{domain} {cls}")
    )


class ToolIndex:
    """BM25 Okapi over the registered tools, built once per set of tool names."""

    def __init__(self, tools, k1: float = 1.4, b: float = 0.6):
        self.k1, self.b = k1, b
        self.tools = [t for t in tools if t.name not in META_TOOLS]
        self.domains = [domain_of(t.name) for t in self.tools]
        self.classes = [tool_class_name(t.name) for t in self.tools]
        docs = [
            _doc_tokens(t, d, c)
            for t, d, c in zip(self.tools, self.domains, self.classes, strict=True)
        ]
        self.tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        for tokens in docs:
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self.tf.append(tf)
            for tok in tf:
                self.df[tok] = self.df.get(tok, 0) + 1
        self.lengths = [len(d) for d in docs]
        self.avg = (sum(self.lengths) / len(docs)) if docs else 1.0

    def query_terms(self, query: str) -> dict[str, float]:
        terms: dict[str, float] = {}

        def put(word: str, weight: float) -> None:
            w = _stem(word)
            terms[w] = max(terms.get(w, 0.0), weight)

        text = _PATH.sub(" ", query)  # a path names a place, not an operation
        low = _norm(text)
        for pattern, words in _PHRASES:
            if re.search(pattern, low):
                for w in words:
                    put(w, 0.5)
        if _QUESTION.match(low):
            put("get", 0.5)
            put("list", 0.4)
        for raw in re.split(r"[^a-z0-9]+", low):
            if len(raw) < 2 or raw in _STOP or raw.isdigit():
                continue
            put(raw, 1.0)
            for syn in _SYNONYMS.get(raw, ()):
                put(syn, 0.5)
        return terms

    def search(self, query: str, limit: int = 8, domain: str = "", safety: str = "") -> list[int]:
        terms = self.query_terms(query)
        n = len(self.tools)
        scored: list[tuple[float, str, int]] = []
        for i, tf in enumerate(self.tf):
            if domain and self.domains[i] != domain:
                continue
            if safety and self.classes[i] != safety:
                continue
            score = 0.0
            for term, weight in terms.items():
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = math.log((n - self.df[term] + 0.5) / (self.df[term] + 0.5) + 1.0)
                norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                score += weight * idf * f * (self.k1 + 1) / norm
            if score > 0:
                scored.append((-score, self.tools[i].name, i))
        scored.sort()
        return [i for _, _, i in scored[:limit]]


_INDEX: dict[str, Any] = {"key": None, "index": None}


async def _index(ctx: Context) -> ToolIndex:
    tools = list(await ctx.fastmcp.list_tools(run_middleware=False))
    key = frozenset(t.name for t in tools)
    if _INDEX["key"] != key:
        _INDEX["index"], _INDEX["key"] = ToolIndex(tools), key
    return _INDEX["index"]


def format_result(index: ToolIndex, i: int) -> str:
    t = index.tools[i]
    line = first_paragraph(t.description or "")
    return f"{t.name} [{index.classes[i]}, {index.domains[i]}] {line}"


# ---------------------------------------------------------------------------
# Describe
# ---------------------------------------------------------------------------


def _type_of(prop: dict) -> str:
    if isinstance(prop.get("type"), str):
        base = prop["type"]
        if base == "array" and isinstance(prop.get("items"), dict) and prop["items"].get("type"):
            base = f"array of {prop['items']['type']}"
        return base
    options = [o for o in prop.get("anyOf", []) if isinstance(o, dict) and o.get("type") != "null"]
    return " or ".join(dict.fromkeys(_type_of(o) for o in options)) or "any"


def describe_text(tool) -> str:
    """Full docstring, parameters, safety class, domain, floor and known traps of one tool."""
    from ..ledger import floors, tool_map
    from ..safety import destructive
    from ..safety.classes import classify

    name = tool.name
    lines = [name]
    try:
        tc = classify(name)
        facts = [tc.cls]
        if tc.code_exec:
            facts.append("runs code")
        if tc.open_world:
            facts.append("calls a cloud service")
        if tc.idempotent and tc.cls != READ:
            facts.append("idempotent")
        entry = destructive.REGISTRY.get(name)
        if entry is not None:
            more = [f"rating {entry.rating}", f"snapshot {entry.snapshot}"]
            if entry.confirm:
                more.append("asks for a confirm_token in safe mode 'confirm'")
            if entry.trap:
                more.append(f"known trap {entry.trap}")
            facts.append("; ".join(more))
        lines.append("Safety: " + ", ".join(facts))
    except Exception:  # noqa: BLE001 - an unclassified third-party tool still gets described
        lines.append("Safety: unclassified (treated as destructive by the run tools)")
    lines.append(f"Domain: {domain_of(name)}" + ("; core tool" if name in CORE_TOOLS else ""))
    symbols = tool_map.symbols_for(name)
    for symbol in symbols:
        fl = floors.floor_for(symbol)
        if fl is not None and getattr(fl, "floor", None):
            lines.append(f"Floor: {symbol} needs Resolve {fl.floor} or later")
    note = tool_map.note_for(name)
    if note:
        lines.append("Known limitations:\n" + note)
    lines.append("")
    lines.append(inspect.cleandoc(tool.description or "(no description)"))
    props = (tool.parameters or {}).get("properties", {}) or {}
    required = set((tool.parameters or {}).get("required", []) or [])
    if props:
        lines += ["", "Parameters:"]
        for key, prop in props.items():
            bits = [_type_of(prop), "required" if key in required else "optional"]
            if "default" in prop:
                bits.append(f"default {json.dumps(prop['default'])}")
            if prop.get("enum"):
                bits.append("one of " + ", ".join(json.dumps(v) for v in prop["enum"]))
            text = inspect.cleandoc(str(prop.get("description") or ""))
            lines.append(f"  {key} ({', '.join(bits)}): {text}".rstrip(": "))
    else:
        lines += ["", "Parameters: none"]
    return "\n".join(lines)


def _unknown(full: str) -> AddressNotFound:
    return AddressNotFound(
        f"No available tool named {full!r}. Use cutmaster_search_tools to find the name "
        "(a tool hidden by CUTMASTER_SAFE_MODE, CUTMASTER_TOOLSETS or the code-execution "
        "switch is not available).",
        unresolved=[full],
    )


@mcp.tool
async def cutmaster_describe_tool(name: str, ctx: Context) -> str:
    """Full description, parameters, safety class and known limits of one cutmaster_ tool.

    Tool lists carry a short description; call this before using a tool whose parameters,
    units or return shape you are unsure about.  ``name`` is the tool name, with or without
    the ``cutmaster_`` prefix.
    """
    full = name if name.startswith(PREFIX) else PREFIX + name
    tool = await ctx.fastmcp.get_tool(full)
    if tool is None:
        raise _unknown(full)
    return describe_text(tool)


@mcp.tool
async def cutmaster_search_tools(
    query: str, ctx: Context, domain: str = "", safety: str = "", limit: int = 8
) -> str:
    """Find cutmaster_ tools for a task in plain words (not the Resolve scripting API: use cutmaster_search_api).

    Returns up to ``limit`` lines of ``name [safety class, domain] summary``, best first.
    Filter with ``domain`` (project, media, timeline, color, fusion, deliver, audio, ai,
    system) or ``safety`` (read, write, destructive).  Then call the tool directly, or
    through cutmaster_run_read / cutmaster_run_write / cutmaster_run_destructive when the
    list does not carry it.
    """
    if domain and domain not in DOMAINS:
        raise InvalidAddress(f"domain must be one of {', '.join(DOMAINS)}")
    if safety and safety not in (READ, WRITE, DESTRUCTIVE):
        raise InvalidAddress("safety must be read, write or destructive")
    index = await _index(ctx)
    hits = index.search(query, max(1, min(int(limit), 25)), domain, safety)
    if not hits:
        return "No tool matched. Try other words, or drop the domain / safety filter."
    return "\n".join(format_result(index, i) for i in hits)


# ---------------------------------------------------------------------------
# Run: call a tool by name through the server's own middleware chain
# ---------------------------------------------------------------------------


async def _run(expected: str, name: str, arguments: dict[str, Any] | None, ctx: Context):
    full = name if name.startswith(PREFIX) else PREFIX + name
    if full in META_TOOLS:
        raise InvalidAddress(f"{full} is a catalogue tool; call it directly.")
    tool = await ctx.fastmcp.get_tool(full)
    if tool is None:
        raise _unknown(full)
    actual = tool_class_name(full)
    if actual != expected:
        raise ResolveError(
            f"{full} is a {actual} tool; call it with cutmaster_run_{actual}, not "
            f"cutmaster_run_{expected}.",
            code="WRONG_RUN_TOOL",
            category="refused",
            remediation=f"Use cutmaster_run_{actual}.",
        )
    # run_middleware stays True: the target passes through SafetyMiddleware, the code-execution
    # switch and the argument repair exactly as a direct tools/call would.
    return await ctx.fastmcp.call_tool(full, dict(arguments or {}))


@mcp.tool(output_schema=None)
async def cutmaster_run_read(
    name: str, ctx: Context, arguments: dict[str, Any] | None = None
) -> Any:
    """Run a cutmaster_ tool that only reads (list, get, search, analyze) by name.

    Use it for tools the list does not carry; ``name`` comes from cutmaster_search_tools and
    ``arguments`` are the tool's own (see cutmaster_describe_tool). Refuses a tool that writes.
    """
    return await _run(READ, name, arguments, ctx)


@mcp.tool(output_schema=None)
async def cutmaster_run_write(
    name: str, ctx: Context, arguments: dict[str, Any] | None = None
) -> Any:
    """Run a cutmaster_ tool that changes the project but is not destructive, by name.

    ``name`` comes from cutmaster_search_tools and ``arguments`` are the tool's own (see
    cutmaster_describe_tool). Refuses a read-only or a destructive tool.
    """
    return await _run(WRITE, name, arguments, ctx)


@mcp.tool(output_schema=None)
async def cutmaster_run_destructive(
    name: str, ctx: Context, arguments: dict[str, Any] | None = None
) -> Any:
    """Run a destructive cutmaster_ tool (delete, replace, overwrite, run code) by name.

    Destructive tools ask for a confirm_token in safe mode 'confirm'; pass the token the first
    reply returns inside ``arguments`` on the retry. Refuses a read-only or a write tool.
    """
    return await _run(DESTRUCTIVE, name, arguments, ctx)
