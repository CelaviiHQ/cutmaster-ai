# Architecture Overview

CutMaster AI is a maximum-control MCP server for **DaVinci Resolve Studio**. Its tools wrap the Resolve scripting API for the Media, Cut, Edit, Fusion, Color, Fairlight and Deliver pages (the Photo page is not covered). On top of those atomic tools sit compound workflow tools, AI-enhanced tools, the CutMaster cutting pipeline, and an optional React panel that ships alongside the Python package.

The tool list, with each tool's safety class and Resolve floor, is generated: [`MCP_TOOLS.md`](MCP_TOOLS.md). Do not type a tool count into prose. Which Resolve builds are supported: [`RESOLVE_COMPAT.md`](RESOLVE_COMPAT.md).

## Deliverables, one repo

| Deliverable | What | Consumer |
|---|---|---|
| **`cutmaster-ai`** | MCP stdio server | Claude Code / Desktop / Cursor / any MCP client |
| **`cutmaster-ai-panel`** | HTTP/SSE server on `127.0.0.1:8765`, bearer-token gated | React panel inside DaVinci Resolve (or a browser tab) |
| **`cutmaster-ai-transcribe`** | Command that prints a word-timed transcript as JSON | Other repositories (stable entry, see `SURFACE.md`) |
| **Claude Code plugin** | Skills, agents, hooks and a server entry (`skills/`, `agents/`, `hooks/`, `.claude-plugin/`) | Claude Code users; the wheel holds the server only |
| **Resolve plugin** | Workflow Integration wrapper around the panel | DaVinci Resolve Studio |

The MCP server and the panel backend **share one Python package**. A feature written once is available through both.

## Layer model

```
┌───────────────────────────────────────────────────────────────────┐
│ Consumers                                                          │
│  Claude Code (stdio MCP)   React panel (HTTP+SSE)   Resolve plugin │
└─────────┬──────────────────────────┬────────────────────┬──────────┘
          ▼                          ▼                    ▼
┌───────────────────────────────────────────────────────────────────┐
│ src/cutmaster_ai/                                                  │
│                                                                    │
│ Foundations   errors  addressing  readback  context  compat        │
│               clipinfo  safety/  ledger/  surface  resolve_gate    │
│                                                                    │
│ tools/ (atomic)   workflows/ (compound)   intelligence/ (one LLM   │
│                                            call per tool)          │
│                       │                          │                 │
│                       └──────────┬───────────────┘                 │
│                                  ▼                                 │
│              cutmaster/  (the AI product: pipeline, chat, stt)     │
│                                  │                                 │
│                                  ▼                                 │
│              http/  FastAPI panel backend, migrations/             │
└──────────────────────────────────┬────────────────────────────────┘
                                   ▼
                        DaVinci Resolve scripting API
```

## Four-bucket responsibility model

Every feature fits exactly one bucket. This is the rule for where new code goes.

| Bucket | Rule | Location | Example |
|---|---|---|---|
| **Atomic Resolve op** | One function, one Resolve call (plus its checks and readback), one MCP tool | `tools/` | `cutmaster_set_cdl`, `cutmaster_add_transition` |
| **Deterministic compound** | Chains `tools/` operations. No LLM | `workflows/` | `cutmaster_quick_assembly`, multi-output delivery |
| **Stateless LLM tool** | One MCP call, one model round trip, one answer | `intelligence/` | `cutmaster_analyze_frame`, `cutmaster_color_assist` |
| **Stateful AI product** | Owns state, a multi-stage pipeline, optionally its own transport | `cutmaster/` | The CutMaster cutting pipeline and the cut-from-chat tools |

## Foundations

Plain modules every tool builds on. Import them; do not re-implement them. The principles behind them are in [`v7-port-notes.md`](v7-port-notes.md).

| Module | What it gives a tool |
|---|---|
| `errors.py` | Typed failures with `.code`, `.category`, `.retryable` and `.remediation`; `@safe_resolve_call` raises them as MCP errors; version floors (`ResolveVersionTooOld`); `api_has` for capability probes |
| `resolve.py` | The connection, `_boilerplate()`, the Resolve build (`resolve_build()`, `build_at_least()`), the Studio check, the safe output folder |
| `resolve_gate.py` | One Resolve call at a time, across threads and across processes (the server and the panel are separate processes) |
| `addressing.py` | Find a timeline, bin, clip or item by unique id, path, name or index; ambiguity is an error that lists candidates; frame and timecode math, drop-frame included |
| `readback.py` | `verify_by_readback`: write, read, and report `{requested, readback, verified}`. Resolve returns True for writes that did not take |
| `context.py` | Put the page, current timeline, bin or playhead back after a tool moved it |
| `compat.py` | Canonical calling forms for what Resolve 21.2.1 deprecated (`GetSettings`, `SetProperties`, dict clip lists); the old form only when the new one is missing |
| `clipinfo.py` | Normalise and check clip-info rows before `AppendToTimeline` and `CreateTimelineFromClips`; one bad row refuses the batch |
| `safety/` | `classes.py` (read, write or destructive per tool, with annotations), `destructive.py` (registry, safe mode, single-use confirm tokens, audit log), `annotations.py` |
| `ledger/` | The API-truth table: which build has which method (`floors.py`), the known traps (`traps.py`), the per-build method lists, and a tool-to-symbol map. [`api-limitations.md`](api-limitations.md) is generated from it |
| `surface.py` | The three served tool lists, `full`, `slim` (default) and `search`, chosen by `CUTMASTER_SURFACE` ([`tool-surface.md`](tool-surface.md)) |
| `doctor.py` | `cutmaster-ai doctor`: a read-only diagnosis of why Resolve will not connect |
| `utils/` | `proc.py` (subprocesses with stdin closed and a deadline), `paths.py` (output confined to allowed roots), `jobwait.py` (start a job, poll its status until done or timed out), media helpers |

## Package layout

```
src/cutmaster_ai/
├── config.py           FastMCP singleton, Gemini client factory, server instructions
├── resolve.py          Connection, build detection, _boilerplate()
├── errors.py addressing.py readback.py context.py compat.py clipinfo.py resolve_gate.py
├── constants.py        Marker and clip colours, track types, pages, codecs
├── resources.py        MCP resources (resolve://, project://, timeline://)
├── surface.py doctor.py plugins.py licensing.py
│
├── safety/             Safety classes, annotations, destructive registry, versioning
├── ledger/             Floors, traps, per-build surfaces, data/
│
├── tools/              Atomic wrappers, one module per domain (project, render, media pool,
│                       timeline edit/items/management, markers, color, graph, gallery, LUT
│                       and DCTL files, fusion and its animation/inspect/group helpers,
│                       fuse and script plugins, fairlight, audio QC, interchange, layout,
│                       native transcription, clip AI, timeline native AI, jobs, catalog,
│                       scripting)
├── workflows/          Compound tools: assembly, conform, delivery and delivery targets,
│                       grade and grade QC, ingest, multicam, look match, mix, titles,
│                       project setup, chroma key
├── intelligence/       Stateless LLM tools and the one dispatcher
│   ├── llm.py          Single LLM chokepoint: structured calls, usage meter, caps, timeouts
│   ├── vision.py       Frame analysis, capture, contact sheets, review of cuts
│   ├── color_assist.py, look_reference.py, timeline_critique.py, story_critic.py
│   └── transcription.py  Transcribe a timeline through the provider registry
│
├── cutmaster/          The AI product
│   ├── core/           pipeline, director, execute, state, snapshot, report, cuts,
│   │                   cache_sig, estimate, validator_loop, timeouts, safe_zones
│   ├── chat/           Cut from chat: digest, plan validation, review page, build tools
│   ├── stt/            registry, base, gemini, deepgram, multitrack, per_clip, speakers,
│   │                   reconcile, usage, pricing, cli (cutmaster-ai-transcribe)
│   ├── analysis/       scrubber, tightener, captions, themes, marker_agent, auto_detect,
│   │                   audio_cues, dead_space, cut_snap, prosody, take_dedup, take_ranking,
│   │                   shot_tagger, boundary_validator, shot metadata stamper and painter
│   ├── media/          frame_math, time_mapping, vfr, ffmpeg_audio, ffmpeg_frames, formats,
│   │                   silence_gate, source_resolver
│   ├── resolve_ops/    segments, source_mapper, subclips, assembled, readback,
│   │                   timeline_fingerprint, audio_mirror, track helpers, handles
│   └── data/           presets, excludes, axis resolution, content profiles, tightness
│
├── http/               FastAPI backend for the panel
│   ├── app.py          App factory, static mount, launcher (PANEL_READY, token file)
│   ├── security.py     The request gate: Host and Origin checks, bearer token, JSON-only writes
│   └── routes/cutmaster/   Feature routes (analyze, build, execute, report, usage,
│                           diagnostics, runs, presets, info, critique, debug)
├── migrations/         Panel SQLite migrations (0001_init, 0002_ai_usage) and the usage writer
└── utils/              Shared helpers
```

Beside the package: `hooks/` (the Claude Code guard hook), `skills/` and `agents/` (what the plugin ships), `apps/panel` (the React panel) and `apps/resolve-plugin`.

## Dual-consumer pattern

Every CutMaster feature has **two entry points** backed by one implementation: a plain Python function, and a thin adapter for each transport.

```python
# cutmaster/core/execute.py
def execute_plan(run: dict, name_suffix: str, ...) -> dict:
    """Plain Python function. All the real work lives here."""

# http/routes/cutmaster/execute.py
@router.post("/execute")
async def execute(body: ExecuteRequest) -> dict:
    result = await asyncio.to_thread(execute_plan, run, name_suffix)
    return result
```

The MCP server exposes the same function through an `@mcp.tool` adapter. A new feature means writing the plain function once.

## Safety and state

- **Every tool declares its class.** `safety/classes.py` decides read-only, write or destructive and the open-world hint; `config.py` applies it when the tool registers; `tests/test_annotations.py` fails on an unclassified tool.
- **Destructive tools** are registered with a rating and a snapshot rule. `CUTMASTER_SAFE_MODE` is `off`, `confirm` (a high-risk tool refuses until retried with its single-use `confirm_token`) or `readonly` (writes are hidden). Every call to a registered tool goes to a local audit log.
- **Code-running tools** (`cutmaster_execute_python`, `cutmaster_execute_lua`, the Fuse and script installs) are hidden and refuse when `CUTMASTER_DISABLE_CODE_EXECUTION=1`. See [`../SECURITY.md`](../SECURITY.md).
- **Source media is never modified.** Edits land on a new or duplicated timeline; a project snapshot is taken before a build.
- **What leaves the machine** is listed in [`PRIVACY.md`](PRIVACY.md).

## Where to go next

- **New feature?** [CONTRIBUTING.md](CONTRIBUTING.md), then pick a bucket.
- **CutMaster internals?** [CUTMASTER_ARCHITECTURE.md](CUTMASTER_ARCHITECTURE.md)
- **Tool catalogue?** [MCP_TOOLS.md](MCP_TOOLS.md)
- **Which Resolve build, and the known traps?** [RESOLVE_COMPAT.md](RESOLVE_COMPAT.md), [api-limitations.md](api-limitations.md)
- **Setup for a new machine?** [SETUP.md](SETUP.md)
