# CLAUDE.md — CutMaster AI Developer Guide

## Project Overview

CutMaster AI is a maximum-control MCP server for DaVinci Resolve Studio.
Its tools wrap the Resolve scripting API for the Media, Cut, Edit, Fusion, Color,
Fairlight and Deliver pages (the Photo page is not covered), plus compound workflow
tools, AI-enhanced features, the CutMaster cutting pipeline and Claude Code skills/agents.

- **Tool list and counts:** [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md), generated from the registry with
  `uv run python scripts/gen_tool_docs.py` (CI runs `--check`). Do not type a tool count anywhere else.
- **Target:** Resolve Studio, primary verified build **21.2.1**. Older builds work through version gates;
  every tool states its floor (the `ledger/`, and the Floor column of `docs/MCP_TOOLS.md`). What each build cannot do:
  [docs/api-limitations.md](docs/api-limitations.md) (generated from the ledger). Supported builds: [docs/RESOLVE_COMPAT.md](docs/RESOLVE_COMPAT.md).
- **What the server serves:** three tool surfaces (`full`, `slim` default, `search`), see [docs/tool-surface.md](docs/tool-surface.md).
- **Where data goes:** [docs/PRIVACY.md](docs/PRIVACY.md). **Port record and third-party notices:** [docs/v7-port-notes.md](docs/v7-port-notes.md), [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
- **The v7 plan** (principles, lanes, ground truth for 21.2.1) lives in `Implementation/cutmaster_ai/v7/` (`proposal.md`, `lanes/`). It is gitignored, so it exists only in maintainers' checkouts.

## Architecture

```
src/cutmaster_ai/
├── config.py         FastMCP singleton, constants, optional AI clients
├── resolve.py        Connection management, _boilerplate(), media pool helpers
├── errors.py         Typed exception hierarchy, @safe_resolve_call decorator
├── addressing.py     Unique-id addressing, frame and timecode math
├── readback.py       verify_by_readback: prove a write took
├── context.py, compat.py, clipinfo.py   Restore page/timeline, canonical call forms, clipInfo checks
├── safety/           Safety classes, annotations, safe mode, confirm tokens, audit log
├── ledger/           Which Resolve build has which method; the known traps
├── surface.py        The full / slim / search tool surfaces
├── doctor.py         `cutmaster-ai doctor` (read-only setup diagnosis)
├── constants.py      Marker colors, clip colors, track types, pages, codecs
├── resources.py      MCP Resources (resolve://, project://, timeline://)
├── tools/            Modular tool files — one per domain
├── workflows/        Compound workflow tools (multi-step operations)
├── intelligence/     Stateless LLM tools (Gemini vision, color assist, timeline critique) + shared llm.py dispatch
├── cutmaster/        CutMaster AI product — subpackages:
│   ├── core/            pipeline, director, execute, state, snapshot
│   ├── chat/            the cutmaster_cut_* tools: digest, plan validation, review, build (the `cut` skill)
│   ├── stt/             provider registry, deepgram + gemini providers, speakers, per-clip; the cutmaster-ai-transcribe command
│   ├── analysis/        auto_detect (cascade), marker_agent, scrubber, tightener, captions, themes
│   ├── media/           frame_math, time_mapping, vfr, ffmpeg_audio, formats
│   ├── resolve_ops/     source_mapper, subclips, assembled, segments
│   └── data/            presets, excludes
├── http/             FastAPI backend for the CutMaster React panel (optional; bearer-token gate)
├── migrations/       Panel SQLite migrations, including the ai_usage table
└── utils/            Platform detection, path safety, subprocess and job helpers, serialisation
```

## Claude Code integration: `.claude/` vs top-level

Two distinct roles, by design:

| Location | Role | Consumer |
|---|---|---|
| `.claude/skills/`, `.claude/settings.json` | **Dev-only** — loaded when you open this repo in Claude Code to work on it | Contributors |
| `agents/`, `skills/`, `hooks/` (top-level) | **Plugin distribution** — shipped when users install the Claude Code plugin (see `.claude-plugin/plugin.json`) | End users |
| Hooks: `.claude/settings.json` (dev) vs `hooks/hooks.json` (shipped) | Both run `hooks/guard.py`. The shipped file passes `--no-env-guard`: it prompts on destructive and code-running tools, on Bash that would touch source media, and on a grade written with no frame looked at. The dev file also matches file tools, to block `.env` access, and formats edited Python | Contributors / End users |

`.claude/agents/` holds only dev-facing agents (today `reviewer.md`). The colorist/editor/etc. agents are for end-user video work, not Python development: they live in the top-level `agents/`.

## Three consumers, one codebase

| Consumer | Transport | Entry point | Install |
|---|---|---|---|
| **MCP clients** (Claude Code / Desktop, Cursor) | MCP stdio | `cutmaster-ai` (`cutmaster-ai doctor` diagnoses the setup) | `pip install cutmaster-ai`, `uvx cutmaster-ai`, or the Claude Code plugin; the wheel holds the server only, not skills, agents or hooks |
| **Resolve Workflow Integration panel** (React UI, in-Resolve webview) | HTTP on `127.0.0.1:8765` | `cutmaster-ai-panel` | `pip install 'cutmaster-ai[panel]'` |
| **CutMaster Studio** (closed-source native macOS app — separate repo) | HTTP via bundled Python | `cutmaster-ai-panel` embedded | Web download from celavii.com |

`cutmaster-ai-transcribe` (word-timed transcript as JSON) is a fourth entry point that other repositories call; it is part of the contract in SURFACE.md.

Studio doesn't fork or patch this repo — it **pins a PyPI release** of `cutmaster-ai` and ships it alongside a private `cutmaster_studio_pro` wheel that registers extra capabilities via **entry points**. The OSS package keeps running exactly as it does today for everyone else; Studio just happens to be the most demanding consumer. See [SURFACE.md](SURFACE.md) for the versioned contract and [`src/cutmaster_ai/plugins.py`](src/cutmaster_ai/plugins.py) for discovery.

All three consumers call the same underlying Resolve logic. Every tool function under `cutmaster/` exposes a **plain Python function** (callable from `http/`) and a thin `@mcp.tool` wrapper (callable over MCP). When adding a new primitive that both consumers need, keep the business logic in the plain function and make the `@mcp.tool` a thin adapter.

## Responsibility model (pick the right bucket)

Every new feature fits into exactly one of these four. If it doesn't, it's two features.

| Bucket | Rule | Location |
|---|---|---|
| **Atomic Resolve op** | One function = one Resolve SDK call = one MCP tool. No logic. | `tools/` |
| **Deterministic compound** | Chains multiple `tools/` ops. No LLM. | `workflows/` |
| **Stateless LLM tool** | One MCP call → one LLM roundtrip → one answer. Exposed as `@mcp.tool`. | `intelligence/` |
| **Stateful AI product** | Owns state, multi-stage pipeline, optionally its own transport. | `cutmaster/` (and future products) |

## Adding a New Tool

The foundations every tool builds on (v7 plan, principles in `Implementation/cutmaster_ai/v7/proposal.md` §3) are plain modules; import them, don't re-implement:

| Need | Module |
|---|---|
| Typed failures (`.code`, `.category`, `.retryable`, `.remediation`), `safe_resolve_call`, version floors | `errors.py` |
| Connection, build (`resolve_build()`, `build_at_least()`), safe output dir | `resolve.py` |
| Address a timeline, bin, clip or item by unique id; frame and timecode math | `addressing.py` |
| Prove a write took (`verify_by_readback`) | `readback.py` |
| Put the page, current timeline, folder or playhead back (`restoring_page`, `restoring_timeline`, ...) | `context.py` |
| Canonical calling forms for calls Resolve deprecated (`GetSettings`, `SetProperties`, dict clip lists) | `compat.py` |
| `clipInfo` normalisation and checks for `AppendToTimeline` and friends | `clipinfo.py` |
| Subprocesses, output-path confinement, long-running Resolve jobs | `utils/proc.py`, `utils/paths.py`, `utils/jobwait.py` |
| Safety class, destructive registry, safe mode | `safety/classes.py`, `safety/destructive.py` |
| Which Resolve build has which method, and the known traps | `ledger/` |

Steps:

1. Choose or create the appropriate file in `tools/` (or `workflows/`, `intelligence/`; see the responsibility model).
2. Import `mcp` from `..config`, `safe_resolve_call` from `..errors`, and the foundations above that the tool needs.
3. Use this pattern:

```python
@mcp.tool
@safe_resolve_call
def cutmaster_set_item_thing(item: str, value: int = 1) -> str:
    """Set the thing on a timeline item. Needs Resolve >= 21.1."""
    resolve, project, media_pool = _boilerplate()
    clip = resolve_item(project.GetCurrentTimeline(), item)  # unique id, not name or index
    _requires_method(clip, "SetThing", "21.1")  # floor comes from the ledger
    result = verify_by_readback(
        write=lambda: clip.SetThing(value), read=clip.GetThing, expected=value
    )
    return json.dumps(result)  # reports what was read back, not what Resolve returned
```

4. Classify the tool: its safety class, title and annotations come from `safety/classes.py` (verb prefix, plus an explicit override table). `config.py` applies them when the decorator runs, so write a plain `@mcp.tool`. A tool whose class the verb prefix gets wrong gets a row in `classes.py`; a destructive tool also gets an entry in `safety.destructive.register_destructive(...)`. `tests/test_annotations.py` fails on an unclassified or unannotated tool.
5. Register a new module file in `src/cutmaster_ai/__init__.py` (L0 owns it: ask for the import line, don't edit it). A helper module under `cutmaster/` that registers no tool needs no entry; every module under `tools/`, `workflows/` and `intelligence/` does (`tests/test_conventions.py` checks).
6. Put a new module in a toolset: add its path to `DOMAIN_MODULES` in `src/cutmaster_ai/surface.py` (`tests/test_surface.py` fails on a tool whose module has none). The tests run with `CUTMASTER_SURFACE=full` (the registry as registered); the default served list is the slimmed `slim` surface, see `docs/tool-surface.md`.
7. Run `uv run pytest tests/test_conventions.py tests/test_annotations.py tests/test_surface.py -q`. Regenerate `tests/surface_snapshot.json` with `uv run python scripts/dump_surface.py > tests/surface_snapshot.json` (never hand-edit), regenerate `docs/MCP_TOOLS.md` with `uv run python scripts/gen_tool_docs.py` (CI fails on drift), and add a `changelog.d/<lane>-<slug>.md` fragment.

## Coding Conventions

- Python 3.11+ (no type stubs needed). FastMCP is pinned `>=3.4,<4` in `pyproject.toml` (decision D5: stay on 3.4.x for v7; the safety and surface layers use FastMCP middleware and tool-transform APIs, so run the full suite before widening the pin)
- No tool counts in prose or comments: link `docs/MCP_TOOLS.md`
- All tools prefixed with `cutmaster_` (namespace)
- Tools return `str` (a success message or JSON). Failures are **raised** as typed errors from `errors.py` (`AddressNotFound`, `InvalidAddress`, `ResolveVersionTooOld`, ...), never returned as `"Error: ..."` strings; `@safe_resolve_call` turns them into MCP errors (`CUTMASTER_MCP_ERRORS=1` while the default is being flipped)
- Every tool declares a safety class (read, write, destructive) through `safety/classes.py`; destructive tools are also registered in `safety/destructive.py`
- Resolve returns True for writes that did not take and False for some that did: **read back** what a write changed (`readback.verify_by_readback`) and report the readback
- **Address by unique id** (`addressing.py`); names and indexes are accepted as conveniences. Clip names collide, and on 21.1+ item lists include transitions, so list indexes shift
- A tool that must change the page, current timeline, folder or playhead restores it (`context.py`); several Resolve calls move the current timeline as a side effect
- Use the canonical calling forms through `compat.py` (`GetSettings()` and `SetSettings({...})`, `GetProperties()` and `SetProperties({...})`, dict forms for `AppendToTimeline`, `CreateTimelineFromClips` and `ImportMedia`), not the deprecated singular forms
- Call a Resolve method only after the ledger gives its floor (`ledger/floors.py`) and state the floor in the docstring; probe with `callable(getattr(obj, name, None))` or `errors.api_has`, never bare `hasattr` (True for every name on Resolve objects)
- One Resolve call at a time (the scripting bridge is single-threaded); long calls that Resolve runs asynchronously go through `utils/jobwait.py`
- Private helpers prefixed with `_` (e.g. `_boilerplate`, `_find_bin`)
- Guard Resolve's None returns: `items = thing.GetClipList() or []`
- All indices are 1-based (Resolve convention)
- Never use `tempfile.gettempdir()` for paths Resolve writes to: use `resolve.resolve_safe_dir_ex()`
- Formatter: `ruff format`; Linter: `ruff check` (pre-commit runs ruff 0.9.0, which also enforces UP038: `isinstance(x, A | B)`)

## Commit Messages

Use conventional format:
- `feat:` — new feature or tool
- `fix:` — bug fix
- `docs:` — documentation only
- `refactor:` — code restructure, no behaviour change
- `test:` — add or update tests
- `chore:` — maintenance, dependency updates

## Running

```bash
# MCP stdio server (Claude Code / Desktop)
uv run python -m cutmaster_ai

# Panel HTTP server (React Workflow Integration)
uv run cutmaster-ai-panel
# → http://127.0.0.1:8765/ping
# Override via CUTMASTER_PANEL_HOST / CUTMASTER_PANEL_PORT

# Tests
uv run pytest tests/ -v

# Lint + format
uv run ruff check src/ --fix
uv run ruff format src/
```

## Key Gotchas (DaVinci Resolve API)

- All indices are **1-based** (timeline, track, node indices)
- Resolve returns **None** for empty lists — always `or []`
- `AddMarker` returns **False** silently on duplicate frame
- Clip markers use **frame offsets**; timeline markers use **seconds**
- **Studio is required; the free edition is untested.** External scripting was always Studio-only, and Blackmagic's release notes put Python scripting inside Resolve in Studio from 21.1; their scripting README states neither. Do not claim free-edition behaviour either way
- Python: Blackmagic says external scripts need Python 3.6+ (64-bit) and the built-in interpreter in 21.1+ is 3.14; this package needs 3.11+ (`pyproject.toml`). Blackmagic documents no upper bound. Measured on 21.2.1.7 (arm64 macOS), `fusionscript` imported under Python 3.9, 3.11, 3.12, 3.13 and 3.14 (`scripts/probe_resolve_surface.py --python-matrix`), so there is no known ABI limit on that build
- Preference: Preferences > System > General > External scripting (None, Local, Network); Local is what the server needs. Fallback variables for an external interpreter: `RESOLVE_SCRIPT_API`, `RESOLVE_SCRIPT_LIB`, `PYTHONPATH`; `cutmaster-ai doctor` normally finds them
- The scripting API is not complete and is not wrapped completely. Check `docs/api-limitations.md` and the ledger before assuming a method exists on a build
- Code execution (`cutmaster_execute_python`, `cutmaster_execute_lua`, and the tools that install code Resolve later runs) is on for the pip and checkout installs and off in the plugin build (`CUTMASTER_DISABLE_CODE_EXECUTION=1`)
- The pipeline's SRT is always written; the subtitle-track import is gated off on Resolve 21+ because appending a subtitle clip can abort Resolve (`cutmaster/core/execute.py`)
