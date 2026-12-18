# CutMaster AI

CutMaster AI lets an AI assistant, or an editor, drive DaVinci Resolve Studio. It has two faces: an **MCP server** (for AI clients like Claude Code and Claude Desktop) that exposes Resolve's scripting API as typed, annotated tools, and a **CutMaster AI panel** (a React UI that runs next to Resolve, or inside it as a Workflow Integration) that cuts a transcript-driven timeline from a preset. Every tool declares whether it reads, writes or destroys, writes are checked by reading the result back, and no tool modifies your source media. MIT licensed.

> **DaVinci Resolve Studio is required.** The primary verified build is **Resolve Studio 21.2.1**; older builds work through per-tool version gates. The free edition is untested and not supported. Blackmagic's release notes report that Python scripting moved to Studio in 21.1; their scripting README does not say so. Verify the edition under `DaVinci Resolve → About DaVinci Resolve`. Details: [docs/RESOLVE_COMPAT.md](docs/RESOLVE_COMPAT.md).

---

## Which path fits you?

| If you want to… | Start here |
|---|---|
| **Use CutMaster AI inside Resolve** (editors, one-click podcast → YouTube/Shorts cuts) | [docs/CUTMASTER_SETUP.md](docs/CUTMASTER_SETUP.md) |
| **Use MCP tools in Claude Code / Desktop** (chat-driven Resolve automation) | [docs/SETUP.md](docs/SETUP.md) |
| **Cut a timeline from chat** (Claude reads the transcript and writes the cut) | the `/cut` skill, see [Cutting from chat](#cutting-from-chat) |
| **Contribute code** (Python server, React panel, Resolve plugin, or skills) | [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) |

### What ships in this repo

| Artifact | What it does | Who consumes it |
|---|---|---|
| **MCP server** (`cutmaster-ai`) | Stdio tools wrapping the Resolve API; the full list is [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md) | Claude Code, Claude Desktop, Cursor, any MCP client |
| **Panel backend** (`cutmaster-ai-panel`) | FastAPI HTTP server on `127.0.0.1:8765` that drives CutMaster AI | The React panel |
| **Transcription command** (`cutmaster-ai-transcribe`) | Word-timed transcript of an audio file as JSON on stdout; see [SURFACE.md](SURFACE.md) | Scripts and other repositories |
| **React panel** ([apps/panel/](apps/panel/)) | The CutMaster UI | A browser, or Resolve's Workflow Integration webview |
| **Resolve Workflow Integration plugin** ([apps/resolve-plugin/](apps/resolve-plugin/)) | Thin Electron wrapper that opens the panel inside Resolve's docked webview | DaVinci Resolve Studio |
| **Claude Code plugin** ([.claude-plugin/](.claude-plugin/) + `skills/` + `agents/` + `hooks/`) | Packaged skills (`/deliver`, `/cut`, `/grade-log` etc.), domain agents, safety hooks | Claude Code CLI |

> The **Resolve Workflow Integration plugin** and the **Claude Code plugin** are two entirely separate artifacts. They share no files and follow different install paths. See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md#two-plugins-one-repo) for the disambiguation.

### Three products that depend on this repo

| # | Name | Audience | Source | Distribution |
|---|---|---|---|---|
| 1 | **CutMaster MCP** | AI engineers, Claude Code users | This repo | The `cutmaster-ai` Python package, and the Claude Code plugin |
| 2 | **CutMaster Resolve Workflow plugin** | Resolve Studio users | This repo | Copy into Resolve's plugin folder |
| 3 | **CutMaster Studio** (paid macOS app) | Colorists, editors, designers | Separate private repo | Notarized DMG from [celavii.com](https://celavii.com); pins a PyPI version of this package |

Studio extends the OSS core via two **entry-point groups** (`cutmaster_ai.tools` and `cutmaster_ai.panel_routes`); third-party plugins can register the same way. See [SURFACE.md](SURFACE.md) for the contract and [`src/cutmaster_ai/plugins.py`](src/cutmaster_ai/plugins.py) for the discovery code.

---

## Features

- **Tools for the Media, Cut, Edit, Fusion, Color, Fairlight and Deliver pages.** They wrap Resolve's scripting API; the Photo page is not covered. The generated catalogue, with each tool's safety class and the Resolve build it needs, is [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md). What the API cannot do on a given build is in [docs/api-limitations.md](docs/api-limitations.md).
- **Addressing and readback.** Clips, bins, timelines and timeline items are addressed by unique id (names and indexes still work). A write is confirmed by reading the value back, and the tool reports what it read.
- **Safety classes.** Every tool is read, write or destructive, and carries the matching MCP annotations. See [Safety](#safety).
- **Workflow tools.** Compound operations for ingest, assembly, delivery, conform, grading, loudness and QC.
- **AI tools.** Gemini-powered frame analysis, OCR, color assist, editorial critique, and look matching. See [Your data](#what-leaves-your-machine) for what each sends.
- **Cutting from chat.** The `cutmaster_cut_*` tools and the `/cut` skill.
- **Skills and agents** for Claude Code, and **safety hooks**.
- **LUT library.** Registry and installer for camera-brand LUTs (DJI, Insta360, GoPro, Canon, Nikon, Fujifilm, and others).
- **Auto-launch.** If Resolve is not running, the first tool call starts it and waits for it; it never launches over a running Resolve.
- **Cross-platform.** macOS, Windows, Linux.

## Tool surfaces

The server registers a few hundred flat `cutmaster_*` tools. A client that sends every definition on every turn pays for all of them, so the server serves one of three **surfaces**, chosen once at start-up with `CUTMASTER_SURFACE`:

| Surface | What the client receives | Claude tokens (measured) |
|---|---|---|
| `slim` (default, every client) | Every tool, with a lean wire format and one-line descriptions | about 124k |
| `search` | A short core list plus `cutmaster_search_tools`, `cutmaster_describe_tool` and three run tools | about 7k |
| `full` | Every tool exactly as registered, with long descriptions | about 197k |

The tools, their names and their safety rules are the same on every surface. Claude Code, Cursor and VS Code defer or search tool definitions themselves, so they should stay on `slim`. For clients that send every definition on every turn (Claude Desktop, Windsurf, Cline, Zed and others), `python3 scripts/install.py` writes `CUTMASTER_SURFACE=search` (add `--slim-surface` to keep `slim`). `CUTMASTER_TOOLSETS=core,color` narrows any surface to some groups. See [docs/tool-surface.md](docs/tool-surface.md) for the measurements and how the run tools keep the safety rules.

An agent with a shell can skip the schemas entirely: `cutmaster-ai <group> <command> --json` calls the same tools, with the same safety rules. See [docs/CLI.md](docs/CLI.md).

## Quick Start

There are two routes. Pick one.

### Route 1: register the server with your MCP client

This gives you the tools in any MCP client. It does **not** install skills, agents or hooks; those are Claude Code features and come with the plugin (Route 2) or `scripts/setup.sh --global`. The `pip install` wheel contains `src/cutmaster_ai` only.

**From a checkout, with the installer** (creates a venv, finds Resolve's scripting module, writes the client config):

```bash
git clone https://github.com/CelaviiHQ/cutmaster-ai.git
cd cutmaster-ai
python3 scripts/install.py                       # interactive
python3 scripts/install.py --clients claude-desktop,cursor
python3 scripts/install.py --clients claude-desktop
python3 scripts/install.py --verify              # only check the Resolve connection
```

On macOS, `bash scripts/setup.sh` does the same and also configures Claude Desktop; add `--global` for skills and hooks in `~/.claude`, and `--launchagent` for start-on-login.

**Without a checkout**, from the published package:

```bash
uvx cutmaster-ai          # starts the stdio server; point the client's "command" at uvx with args ["cutmaster-ai"]
```

**Manual**, in a Claude Desktop-style config (Claude Desktop: `~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "cutmaster-ai": {
      "command": "/path/to/cutmaster-ai/.venv/bin/python3",
      "args": ["-m", "cutmaster_ai"],
      "cwd": "/path/to/cutmaster-ai"
    }
  }
}
```

Claude Code opens the repo's own `.mcp.json` automatically (`cd cutmaster-ai && claude`); for use from any directory see [docs/SETUP.md](docs/SETUP.md#32-claude-code-cli).

### Route 2: the Claude Code plugin

```
/plugin install cutmaster-ai --marketplace CelaviiHQ/cutmaster-ai
```

The plugin bundles the server, the skills, the agents and the safety hooks. It needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/) on your machine (it starts the server with `uv run --frozen --no-python-downloads` and downloads no Python). It installs from the generated `plugins/cutmaster-ai/` folder, not the whole repository. In the plugin build, **code execution is off** (`CUTMASTER_DISABLE_CODE_EXECUTION=1`, see [Safety](#safety)). Install and local-testing steps are in [docs/SETUP.md](docs/SETUP.md#5-claude-code-plugin). Skills appear namespaced, for example `/cutmaster-ai:deliver` and `/cutmaster-ai:cut`.

### Check the setup

```bash
cutmaster-ai doctor            # read-only; add --json for a machine-readable report
```

`doctor` diagnoses why Resolve will not connect: whether Resolve is running, the scripting module and library, the External scripting preference, the Python version and optional packages, which API keys are set (never their values), ffmpeg, and the active tool surface. It also reports this machine's tier and which of the optional local models (`[sam]`, `[depth]`, `[cutout]`, `[search]`, `[shots]`, `[vad]`, `[beats]`) it runs comfortably, with the install line for the ones that are missing. It connects to nothing, launches nothing and installs nothing.

## Requirements

- **DaVinci Resolve Studio**, primary verified build 21.2.1 ([purchase](https://www.blackmagicdesign.com/products/davinciresolve/studio)). Builds from 21.1 ship a built-in Python 3.14 that Blackmagic's README says needs no environment variables; that interpreter is for scripts run inside Resolve, not for this server. Per-build capabilities: [docs/RESOLVE_COMPAT.md](docs/RESOLVE_COMPAT.md).
- **External scripting enabled**: Preferences > System > General > External scripting (labelled "External scripting using" in some builds) set to **Local**, then restart Resolve.
- **Python 3.11+** for this package (`pyproject.toml`). Blackmagic documents no upper bound for external interpreters.
- **[uv](https://docs.astral.sh/uv/)**: the committed `.mcp.json` invokes the server via `uv run`, so Claude Code won't connect from a checkout without it.
  ```bash
  brew install uv                                              # macOS
  curl -LsSf https://astral.sh/uv/install.sh | sh              # Linux
  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
  ```
- **Optional keys:** `GEMINI_API_KEY` (AI tools and the panel's Director), `DEEPGRAM_API_KEY` (speech to text; required for `cutmaster_cut_prepare`). **Optional programs you install yourself:** `ffmpeg`, and any local speech models. CutMaster never downloads them.

If the connection fails, run `cutmaster-ai doctor` first. The manual fallback is Blackmagic's `RESOLVE_SCRIPT_API`, `RESOLVE_SCRIPT_LIB` and `PYTHONPATH` variables (paths are in the Developer/Scripting README that ships with Resolve); CutMaster normally finds them itself. See [Troubleshooting](docs/SETUP.md#9-troubleshooting).

## Safety

- **Every tool has a safety class.** Read, write or destructive. The class sets the MCP annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) that clients use to decide when to prompt. A tool nobody classified fails the test suite.
- **Safe mode.** `CUTMASTER_SAFE_MODE=readonly` hides every write tool. `CUTMASTER_SAFE_MODE=confirm` makes high-risk destructive tools refuse until retried with the `confirm_token` they return, which is bound to that tool and those arguments. `CUTMASTER_AUTO_ARCHIVE=1` makes an archive before a destructive call and refuses the call if the archive fails. Allowed, blocked and failed destructive calls are written to an audit log (macOS: `~/Library/Logs/cutmaster-ai/audit.jsonl`; `CUTMASTER_AUDIT_LOG` moves it).
- **Source media is not modified.** No tool writes to your source files. Cuts build into a new timeline, and the pipeline snapshots the project first.
- **Code execution.** `cutmaster_execute_python` and `cutmaster_execute_lua` run code you give them with Resolve's API objects in scope; the installers for code Resolve later runs (`cutmaster_install_fuse`, `cutmaster_install_dctl`, `cutmaster_install_script`) write files Resolve loads. They are **on** for the `pip` or checkout install and **off** in the Claude Code plugin build. `CUTMASTER_DISABLE_CODE_EXECUTION=1` turns them off anywhere (they are hidden from the tool list and refuse if called). `cutmaster_execute_python` returns `{ok, result, result_type, stdout, stderr, truncated}` and raises on failure.
- **Hooks.** The plugin ships a hook script, `hooks/guard.py`, that asks before destructive CutMaster tools, before any tool that runs or installs code (showing the first part of the code), before a Bash command that would write, move or delete source media, and before a grade is written when no frame has been looked at. It is a tripwire, not a sandbox. In this repo's own dev sessions the same script also blocks reads and edits of `.env` files.
- **Panel.** The panel's HTTP server binds to loopback and requires a bearer token; see [docs/CUTMASTER_SETUP.md](docs/CUTMASTER_SETUP.md).

Report a vulnerability through [SECURITY.md](SECURITY.md).

## What leaves your machine

CutMaster AI has no telemetry. It writes structured logs locally ([docs/TELEMETRY.md](docs/TELEMETRY.md)). Data goes out only when you use a feature that needs a cloud model:

| Feature | Sent | To |
|---|---|---|
| Vision and grading tools: `cutmaster_analyze_frame`, `ocr_frame`, `describe_shot`, `compare_frames`, `color_assist`, `match_to_reference`, `generate_look_reference`, `visual_continuity_check`, `timeline_critique`, `suggest_markers` | Frames from the timeline (and timeline data for critique); each reply carries a `data_sent` field saying what | Google (Gemini), key `GEMINI_API_KEY` |
| Speech to text (`cutmaster_transcribe_*`, `cutmaster_cut_prepare`, the panel's Analyze) | The audio | Deepgram when `DEEPGRAM_API_KEY` is set (always for `cutmaster_cut_prepare`), otherwise Google (Gemini) |
| The panel's Director and other model steps | Transcript text and, for the vision layers, frames | Google (Gemini) |

`cutmaster_capture_frame`, `cutmaster_contact_sheet`, `cutmaster_review_cuts` and `cutmaster_frame_info` send nothing. In chat cutting the model that reads the transcript is the assistant you already run; CutMaster itself makes no call to any Anthropic API. Every model and speech-to-text call is counted in a local table (`ai_usage`) so the panel can show "today: N tokens, about $X". Full data flow: [docs/PRIVACY.md](docs/PRIVACY.md).

## Cutting from chat

`/cut` (the `cut` skill) is the way to cut with CutMaster: from a folder of raw clips or an existing timeline to a reviewed rough cut, with the assistant you already run making the editorial calls the panel's Director made with API keys. It needs only `DEEPGRAM_API_KEY`:

1. The skill gets raw clips onto one source timeline and, optionally, indexes their pictures locally (`cutmaster_index_clips`) so the digest can say what each take shows.
2. `cutmaster_cut_prepare` transcribes the timeline (cached, priced before it runs) and returns a paged digest with cut-point evidence; `cutmaster_cut_digest(detail="story")` reads the whole transcript at about half the tokens before the kept stretches are read in full.
3. The assistant picks the story and writes a cut plan; `cutmaster_cut_validate_plan` names every problem (a cut inside a word, overlaps, short handles, a stale fingerprint).
4. `cutmaster_cut_review` renders the plan as a review page (HTML, which a client can publish as an artifact you can comment on, or Markdown) and lists the run's earlier builds, so you approve before anything changes.
5. `cutmaster_cut_build` builds the approved plan into a **new** timeline and returns a report with a cut sheet; cutaways and a music bed are second passes on that timeline, and a revision is a new plan and a new timeline.

The panel's Review screen shows the same evidence per cut: confidence, "Needs a human", "Not verified", and why a take was chosen.

## Tool areas

The generated [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md) lists every tool by module with its safety class and version floor. In outline: project and database, media pool and storage, timelines and items, markers, color and gallery, Fusion (comps, fuses, templates), Fairlight and loudness, render and delivery, interchange (EDL, AAF, FCPXML, OTIO, CSV), vision and AI, script and plugin installation, and the CutMaster pipeline and chat-cut tools. Ask the server itself with `cutmaster_search_tools` and `cutmaster_describe_tool`.

## Skills (Claude Code)

| Command | Description |
|---------|-------------|
| `/cut` | Cut a timeline from chat: transcript, plan, review, build |
| `/deliver` | Quick render with preset shorthands |
| `/preflight` | Pre-render verification checklist |
| `/color-assist` | AI color grading assistant |
| `/grade-log` | 6-node Log footage grading (WB → EXP → SAT → CURVES → CST → LUT) |
| `/conform` | Timeline conform from EDL/XML |
| `/ingest` | Media import with organisation |
| `/assembly` | Build rough cut from clips |
| `/review` | AI editorial feedback |
| `/export-stills` | Gallery still batch export |

The `skills/` directory is the authoritative list. Some skills depend on the Resolve build; each says what it cannot do on yours.

## Agents

| Agent | Role |
|-------|------|
| Editor | Timeline assembly, clip arrangement, tracks |
| Colorist | Node trees, LUTs, CDL, grades, stills |
| VFX | Fusion compositions, node graphs |
| Sound | Fairlight audio, voice isolation |
| Conform | EDL/XML import, relinking, round-trip |
| Delivery | Render config, format selection, QC |
| Producer | Project admin, status reports, databases |

## The panel

```bash
pip install -e ".[panel,ai]"        # in the repo's venv
cutmaster-ai-panel                  # serves http://127.0.0.1:8765
```

The panel generates a token at start and prints `cutmaster-ai-panel: open http://127.0.0.1:8765/#token=...` on stderr. Open that URL: the page reads the token from the fragment and removes it, and the fragment is never sent to the server. A supervisor can supply the token itself in `CUTMASTER_PANEL_TOKEN`. Full steps and troubleshooting: [docs/CUTMASTER_SETUP.md](docs/CUTMASTER_SETUP.md).

Captions: a pipeline run always writes the SRT. On Resolve 21 and later it does **not** add a subtitle track, because appending the SRT clip can abort Resolve; the run reports why and where the SRT is, and you drag it onto a subtitle track yourself. The subtitle-track import is kept only for builds below 21.

## Running next to Blackmagic's built-in server

Resolve 21.1 and later can register Blackmagic's own AI assistant server (File > Setup AI Assistants). Both servers can be registered at once; they sit on the same scripting API, and their calls are not serialised against each other, so do not let two agents write at the same time. Ours is typed, annotated and individually described, for repeatable operations; theirs is a script runner. See [docs/RESOLVE_COMPAT.md](docs/RESOLVE_COMPAT.md).

## Development

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[all,dev]"

uv run pytest tests -q -m 'not live'   # no Resolve needed
uv run ruff check src tests scripts hooks
uv run python scripts/gen_tool_docs.py --check   # docs/MCP_TOOLS.md is generated
python -m cutmaster_ai                 # run the server
```

How the package is laid out, how to add a tool and the conventions: [CLAUDE.md](CLAUDE.md) and [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md). Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/CUTMASTER_ARCHITECTURE.md](docs/CUTMASTER_ARCHITECTURE.md). The embedding contract for plugin authors and CutMaster Studio is [SURFACE.md](SURFACE.md). The v7 port record: [docs/v7-port-notes.md](docs/v7-port-notes.md); third-party notices: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Project Structure

```
cutmaster-ai/
├── src/cutmaster_ai/
│   ├── config.py          # FastMCP server, constants
│   ├── resolve.py         # Connection management, helpers
│   ├── errors.py          # Typed errors, @safe_resolve_call
│   ├── addressing.py      # Unique-id addressing, frame and timecode math
│   ├── readback.py        # Prove a write took
│   ├── safety/            # Safety classes, annotations, safe mode, audit log
│   ├── ledger/            # Which Resolve build has which method; known traps
│   ├── surface.py         # The full, slim and search tool surfaces
│   ├── doctor.py          # `cutmaster-ai doctor`
│   ├── tools/             # Granular tools, one module per domain
│   ├── workflows/         # Compound workflow tools
│   ├── intelligence/      # Single-shot LLM tools (vision, color-assist, critique) + shared llm.py
│   ├── cutmaster/         # CutMaster AI product (core/, chat/, stt/, analysis/, media/, resolve_ops/, data/)
│   ├── http/              # FastAPI backend for the panel
│   ├── migrations/        # Panel SQLite migrations, including ai_usage
│   └── utils/             # Platform, media, path, subprocess helpers
├── .claude-plugin/        # Claude Code plugin manifest
├── skills/                # Claude Code skills (plugin distribution)
├── agents/                # Domain agents (plugin distribution)
├── hooks/                 # Safety hooks (plugin distribution)
├── plugins/cutmaster-ai/  # The generated plugin folder the marketplace installs (scripts/gen_plugin_folder.py)
├── apps/
│   ├── panel/             # React panel (Vite, talks to cutmaster-ai-panel)
│   └── resolve-plugin/    # DaVinci Resolve Workflow Integration manifest
├── scripts/               # Installer, setup, plugin build, generators, probes
├── docs/                  # Guides; MCP_TOOLS.md and api-limitations.md are generated
├── tests/
├── .mcp.json              # Claude Code project config
└── pyproject.toml         # Package config
```

## License

MIT
