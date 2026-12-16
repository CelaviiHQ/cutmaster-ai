# Contributing to CutMaster AI

Welcome — and thanks for the interest. This guide gets you from clone to first PR.

## First-time setup

```bash
git clone https://github.com/CelaviiHQ/cutmaster-ai.git
cd cutmaster-ai

# 0. Install uv (REQUIRED — the committed .mcp.json uses `uv run`)
brew install uv                                        # macOS
# OR: curl -LsSf https://astral.sh/uv/install.sh | sh  # Linux
# OR: irm https://astral.sh/uv/install.ps1 | iex       # Windows (PowerShell)

# 1. Python side
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11 or newer
pip install -e ".[all,dev]"
cutmaster-ai doctor                                      # read-only check of Resolve, scripting and keys

# 2. Pre-commit hooks (MANDATORY — blocks /Users/ paths + secrets)
pre-commit install
pre-commit run --all-files   # baseline check

# 3. Optional: frontend panel
cd apps/panel && npm install && cd -
```

## Two plugins, one repo

This repo ships **two entirely separate "plugins"** that share no files and follow different install paths. Confusing them is the #1 documentation bug we've hit — call them by their full names in commits and PRs.

| # | Name | Where source lives | Built by | Installs to |
|---|---|---|---|---|
| 1 | **Claude Code plugin** | [.claude-plugin/plugin.json](../.claude-plugin/plugin.json) + top-level `skills/` / `agents/` / `hooks/` + `.mcp.json` | [scripts/build-plugin.sh](../scripts/build-plugin.sh) → `.zip` | `claude plugin install` (Claude Code CLI); see [SETUP.md](SETUP.md#5-claude-code-plugin) |
| 2 | **Resolve Workflow Integration plugin** | [apps/resolve-plugin/](../apps/resolve-plugin/) (placeholder — being rebuilt in v3-6) | Future `scripts/package-resolve-plugin.sh` | `/Library/Application Support/Blackmagic Design/DaVinci Resolve/Workflow Integration Plugins/` (macOS, sudo) |

When you say "plugin" in a commit, PR title, or doc, prefix it: `Claude Code plugin:` or `Resolve plugin:`.

## Working on the React panel (`apps/panel/`)

The panel is a Vite/React app that lives in [apps/panel/](../apps/panel/) and is served by the FastAPI backend at `cutmaster-ai-panel` on port 8765.

```bash
# First run — install Node deps
cd apps/panel && npm install

# Dev server with HMR (proxies /cutmaster/* and /ping to the backend)
npm run dev                       # → http://localhost:5173

# Production build + ship dist/ into the Python package's static dir
npm run build                     # writes apps/panel/dist/
# postbuild script then copies dist → src/cutmaster_ai/http/static/
```

**Architecture:**
- Entry: [apps/panel/src/main.tsx](../apps/panel/src/main.tsx) → [App.tsx](../apps/panel/src/App.tsx)
- Screens: [apps/panel/src/screens/](../apps/panel/src/screens/) — one file per step (Preset / Analyze / Configure / Review) + `TokensGate.tsx` (v3-0 gate)
- Styles: [apps/panel/src/design-tokens.css](../apps/panel/src/design-tokens.css) (v3 tokens) + [styles.css](../apps/panel/src/styles.css) (base)
- SSE hook: [apps/panel/src/useSSE.ts](../apps/panel/src/useSSE.ts)
- HTTP client: [apps/panel/src/api.ts](../apps/panel/src/api.ts)

To smoke-test the design tokens and capability checks, browse to `http://127.0.0.1:8765/?gate=tokens`. That's the v3-0 go/no-go page.

## Working on the Resolve Workflow Integration plugin (`apps/resolve-plugin/`)

Being rebuilt in v3-6. Don't install the current files — they will not load inside Resolve. See [apps/resolve-plugin/README.md](../apps/resolve-plugin/README.md) for the real format and the reference sample plugin path.

When v3-6 lands, the plugin will be a thin Electron app: `manifest.xml` + `package.json` + a ~25-line `main.js` that opens a `BrowserWindow` at `http://127.0.0.1:8765/`. No Resolve API calls from the plugin itself — all Resolve interaction goes through the Python backend.

> **Why uv?** The committed `.mcp.json` invokes the MCP server as `uv run python -m cutmaster_ai`. Without `uv` on PATH, Claude Code / Desktop can't start the server. This is intentional — `uv run` handles virtual-env activation automatically so contributors don't have to edit `.mcp.json` with machine-specific paths.

## Responsibility model — where does your feature go?

Every new feature fits exactly one bucket. If it doesn't, it's two features.

| Bucket | Rule | Location |
|---|---|---|
| **Atomic Resolve op** | One function = one Resolve SDK call = one MCP tool. No logic. | `src/cutmaster_ai/tools/` |
| **Deterministic compound** | Chains multiple `tools/` ops. No LLM. | `src/cutmaster_ai/workflows/` |
| **Stateless LLM tool** | One MCP call → one LLM roundtrip → one answer. | `src/cutmaster_ai/intelligence/` |
| **Stateful AI product** | Owns state, multi-stage pipeline, optionally its own transport. | `src/cutmaster_ai/cutmaster/` |

## Adding a new tool

1. Pick the bucket (see above).
2. Follow **"Adding a New Tool" in [CLAUDE.md](../CLAUDE.md)**. It is the maintained recipe: the foundation modules to import (`addressing`, `readback`, `context`, `compat`, `errors`, the `ledger`), the safety class every tool needs, registering the module in `src/cutmaster_ai/__init__.py` and in `DOMAIN_MODULES` in `src/cutmaster_ai/surface.py`, and the tests that enforce all of it.
3. Add a test next to the module (`tests/test_my_area.py`). The convention, annotation and surface tests fail on an unclassified tool, an unregistered module or a tool outside every toolset.
4. Regenerate the committed artifacts, never by hand:

```bash
uv run python scripts/dump_surface.py > tests/surface_snapshot.json   # the tool surface snapshot
uv run python scripts/gen_tool_docs.py                                # docs/MCP_TOOLS.md
uv run python scripts/gen_api_limitations.py                          # docs/api-limitations.md, from the ledger
```

5. Add a `changelog.d/<lane>-<slug>.md` fragment under Keep-a-Changelog headings (`### Added`, `### Changed`, `### BREAKING`). Do not edit `CHANGELOG.md`; the release assembles it.

**Do not write tool counts in prose.** The number of tools changes with every release and is already in the generated [MCP_TOOLS.md](MCP_TOOLS.md). Link to it instead.

## Coding conventions

The full list is in [CLAUDE.md](../CLAUDE.md#coding-conventions). The ones people trip on:

- **Python 3.11+.** Use `X | Y` instead of `Union[X, Y]`.
- **Namespace every tool** with the `cutmaster_` prefix.
- **Every tool has a safety class** (read, write, destructive) and a stated Resolve version floor. Failures are raised as typed errors from `errors.py`, not returned as `"Error: ..."` strings.
- **Read back what you write.** Resolve returns `True` for writes that did not take. Use `readback.verify_by_readback` and report the readback.
- **Address by unique id** (`addressing.py`); names and indexes are conveniences.
- **Private helpers prefix with `_`** (e.g. `_boilerplate`, `_find_bin`).
- **Guard None returns from Resolve:** `items = thing.GetClipList() or []`.
- **1-based indices** (Resolve convention) everywhere.
- **Don't use `tempfile.gettempdir()` for Resolve writes**: use `resolve.resolve_safe_dir_ex()`.
- **Never type a tool count** in docs or comments; see above.

## Local-override pattern (never edit committed configs)

If you need a local variant of any committed config (e.g. `.mcp.json`), create a `.local.<ext>` sibling:

```
.mcp.json           ← committed, portable (uses ${CLAUDE_PROJECT_ROOT})
.mcp.local.json     ← gitignored, per-dev overrides
```

The pre-commit hook blocks `/Users/` and `/home/` paths from being committed — if you catch yourself editing a committed file to hardcode a path, stop and make a `.local.*` instead.

## Development in the open

This repo is public. Most work should be public from day one — that's the point of open source. For genuinely unannounced strategic work, use a private second remote:

```bash
git remote add private git@github.com:CelaviiHQ/cutmaster-ai-private.git
git push private feature/unannounced-thing
# When ready, rebase onto public main
```

Scratch space lives in `Implementation/`, `docs/internal/`, `notes/`, `scratch/` — all gitignored.

## Running + testing

```bash
# MCP stdio server (Claude Code / Desktop)
python -m cutmaster_ai

# Diagnose the setup (read-only)
cutmaster-ai doctor

# Panel HTTP server (React Workflow Integration)
cutmaster-ai-panel
# → stdout: PANEL_READY http://127.0.0.1:8765
# → stderr: the URL with #token=..., which the panel needs (see CUTMASTER_SETUP.md);
#   for the Vite dev server run the backend with CUTMASTER_PANEL_TOKEN=dev and open
#   http://localhost:5173/#token=dev

# Test suite (no Resolve needed; 'live' tests need a running Studio)
uv run pytest tests -q -m 'not live'

# Lint + format
uv run ruff check src tests scripts hooks
uv run ruff format src tests

# The generated docs must be current
uv run python scripts/gen_tool_docs.py --check
```

Most tests run with the whole registry registered (`CUTMASTER_SURFACE=full`); the server's default served list is the slimmed `slim` surface, see [tool-surface.md](tool-surface.md).

## Commit message format

Conventional commits:

- `feat:` — new feature or tool
- `fix:` — bug fix
- `docs:` — documentation only
- `refactor:` — code restructure, no behaviour change
- `test:` — add or update tests
- `chore:` — maintenance, dependency updates
- `style:` — formatting only (ruff-format sweeps)

## Pull request flow

1. Branch from `main` — `git checkout -b feat/short-description`
2. Commit with conventional messages
3. `pre-commit run --all-files` locally
4. `uv run pytest tests -q -m 'not live'` green, and `uv run python scripts/gen_tool_docs.py --check` passes
5. Open PR, CODEOWNERS auto-assigns review

## Key gotchas (DaVinci Resolve API)

- All indices are **1-based** (timeline, track, node indices)
- Resolve returns **None** for empty lists — always `or []`
- `AddMarker` returns **False** silently on duplicate frame
- Clip markers use **frame offsets**; timeline markers use **seconds**
- **Studio is required**; the free edition is untested. The primary verified build is 21.2.1 and every tool states its version floor
- Resolve returns `True` for writes that did not take and `False` for some that did: **read back**
- Resolve's scripting API is not complete. The tools cover the Media, Cut, Edit, Fusion, Color, Fairlight and Deliver pages; the Photo page is not covered. What each build cannot do is in [api-limitations.md](api-limitations.md) (generated from the ledger)
- Never probe a Resolve object with bare `hasattr`; it is `True` for every name. Use `callable(getattr(obj, name, None))`

## Questions?

- Architecture questions: start at [ARCHITECTURE.md](ARCHITECTURE.md)
- Which Resolve builds are supported: [RESOLVE_COMPAT.md](RESOLVE_COMPAT.md)
- What the v7 port changed and why: [v7-port-notes.md](v7-port-notes.md); third-party notices: [THIRD_PARTY.md](THIRD_PARTY.md)
- CutMaster specifics: [CUTMASTER_ARCHITECTURE.md](CUTMASTER_ARCHITECTURE.md)
- Security concerns: [SECURITY.md](../SECURITY.md)
