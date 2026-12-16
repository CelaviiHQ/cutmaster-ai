# Plugin & Embedding Surface

This document enumerates the **stable** contract that external consumers — most notably the CutMaster Studio bundle and any third-party plugin author — depend on. Anything listed here is covered by semantic versioning: breaking changes require a **major** version bump and a changelog entry under `## [Unreleased]`. Everything else in `src/cutmaster_ai/` is internal and may be restructured without notice.

> **Scope:** this file describes consumption patterns, not the full tool catalogue. For the MCP tool list see [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md) (generated; it carries each tool's safety class and Resolve version floor).

---

## 1. Entry-point groups

The package advertises **two** entry-point groups. A plugin may register into one, the other, or both.

### `cutmaster_ai.tools`

Register signature:

```python
def register_tools(mcp: fastmcp.FastMCP) -> None:
    """Decorate plugin functions with @mcp.tool directly."""
```

Declared in `pyproject.toml`:

```toml
[project.entry-points."cutmaster_ai.tools"]
my_plugin = "my_plugin:register_tools"
```

Consumed by: MCP clients (Claude Desktop, Claude Code, Cursor, any FastMCP host). Called once during `cutmaster_ai.__init__` after OSS tools have registered.

### `cutmaster_ai.panel_routes`

Register signature:

```python
def register_routes(app: fastapi.FastAPI) -> None:
    """Include your APIRouter(s) onto the Panel app."""
```

Declared in `pyproject.toml`:

```toml
[project.entry-points."cutmaster_ai.panel_routes"]
my_plugin = "my_plugin:register_routes"
```

Consumed by: the Panel HTTP server (CutMaster Studio bundle, React panel inside Resolve's Workflow Integration webview). Called once inside `cutmaster_ai.http.app.create_app()` **after** OSS routes register, so plugins cannot shadow built-in paths.

### Contract guarantees

- Registration is best-effort. A plugin that raises during load or register is **logged and skipped** — it will never prevent OSS from starting.
- The list of successfully-registered names is exposed at `GET /pro/status` and via `cutmaster_ai.plugins.registered_plugins()`.
- Existence of any registered plugin flips `cutmaster_ai.licensing.current_tier()` from `"oss"` to `"standard"`.
- OSS has **no hardcoded references** to specific plugin module names. Discovery is entry-point-only.
- **Plugin tools should carry MCP annotations.** `mcp.tool` fills in `readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint` and a title from OSS's safety table, which knows only OSS tool names. A plugin tool the table cannot classify is logged and registered **unannotated**. Pass `annotations=` on the decorator (values passed there win) so clients can prompt correctly. See section 6a for the rest of the tool contract.

---

## 2. Route conventions

### Prefix your routes under `/plugins/<name>/`

Every plugin-registered router **must** live under a unique prefix to avoid collisions. The recommended convention:

```python
router = APIRouter(prefix="/plugins/my_plugin", tags=["my-plugin"])
```

Plugins shipped by CutMaster Studio itself may use the shorter `/pro/<feature>` prefix — this is reserved for the signed bundle. Third-party plugins should use `/plugins/<your-name>/` so two plugins can coexist without collision.

OSS reserves the following top-level path prefixes and plugins **must not** register there:

- `/ping`
- `/pro/status`
- `/cutmaster/*`
- `/_docs`

### Stable HTTP endpoints

Every route under `/cutmaster/**` and every plugin route requires the panel token (section 3). Only `GET /ping`, `GET /pro/status` and the static bundle are open.

| Method | Path | Contract |
|---|---|---|
| `GET` | `/ping` | `{ok: bool, service: str, version: str}` — health check |
| `GET` | `/pro/status` | `{tier: "oss" \| "standard", plugins: {tools: [str], panel_routes: [str]}}` |
| `GET` / `POST` | `/cutmaster/**` | CutMaster panel API — see `http/routes/cutmaster/` for per-route shapes |

Breaking any of these requires a major bump.

#### `/cutmaster/**` additions in the editorial-pipeline release (all additive; nothing Studio calls today changes shape)

| Route | Contract |
|---|---|
| `GET /cutmaster/plan-report/{run_id}?format=md\|json` | Markdown (default) or `{run_id, markdown, sections}`. 501 `{code: "REPORT_UNAVAILABLE"}` on a build without it. |
| `GET /cutmaster/usage?day=&run_id=` and `GET /cutmaster/usage/runs` | Sums from the `ai_usage` table; `cost_estimate` is an estimate and `null` when nothing was priced. |
| `POST /cutmaster/analyze/estimate` | Same body as `/analyze`; `{frames, calls, tokens_estimate, cost_estimate, cost_complete, layers, assumptions, needs_confirm}`. 501 `{code: "ESTIMATE_UNAVAILABLE"}`. |
| `GET /cutmaster/diagnostics` | `{checks: [{name, status: ok\|warn\|fail\|info, detail, fix}], summary}`. Read-only; never returns a secret. |
| `GET /cutmaster/stt-providers` | `default` and `providers[].key\|label\|configured` as before; new per provider: `available`, `reason`, `install_hint`, `offline`. `key` is any registered provider, not only `gemini` and `deepgram`. |
| `GET /cutmaster/project-info` | New `capabilities: {subtitle_track: bool\|null}`. |
| `POST /cutmaster/build-plan` | The plan gains `plan_fingerprint` and, when present on the run, `cut_records`, `unverified`, `skipped`, `take_evidence`, `source_unchanged`, `source_warning`. |
| `POST /cutmaster/execute` | New optional request fields `plan_fingerprint` and `acknowledge_stale`; the result carries the executor's `accounting`. New refusals: `409 {detail: {code: "PLAN_CHANGED"}}` (only when `plan_fingerprint` was sent) and `409 {detail: {code: "SOURCE_TIMELINE_CHANGED"}}` (a run that recorded a source fingerprint at analyze). |
| any route that calls Resolve | `503 {detail: {code: "RESOLVE_BUSY" \| "RESOLVE_HUNG", message, holder, since, retryable}}` when another caller holds the Resolve gate. Retry `RESOLVE_BUSY`; do not retry `RESOLVE_HUNG`. |

`ai_usage` (migration `0002`) is an un-prefixed OSS table (section 5); the MCP server and the panel both write it, so open the file with WAL and a busy timeout (`migrations.runner.connect`).

---

## 3. Stdout protocol

`python -m cutmaster_ai.http` (equivalently, the `cutmaster-ai-panel` console script) emits the following **as the first stdout line** at startup:

```
PANEL_READY http://<host>:<port>
```

Supervisors parse this line to discover the bound URL — particularly important when `CUTMASTER_PANEL_PORT=0` is set to request a random free port. It is the **only** stdout line; no log lines, banners or tokens are written to stdout (logging goes to stderr after the line is flushed). `python -m cutmaster_ai.http.app` is equivalent.

The panel requires `Authorization: Bearer <token>` on every request except `GET /ping`, `GET /pro/status` and the static bundle. A supervisor supplies the token in the `CUTMASTER_PANEL_TOKEN` environment variable of the spawned process. If the variable is unset, the panel generates one, prints `http://<host>:<port>/#token=<token>` on stderr and writes the token to `~/.cutmaster/panel/token` (mode `0600`, removed on exit). Browsers load the panel with the token as a URL fragment (`/#token=<token>`).

Environment:

- `CUTMASTER_PANEL_HOST` — bind host, default `127.0.0.1`.
- `CUTMASTER_PANEL_PORT` — bind port; default `8765`. Set to `0` for random.
- `CUTMASTER_PANEL_DB` — SQLite path for the panel state database. Default `~/.cutmaster/panel/state.db`.
- `CUTMASTER_PANEL_TOKEN` — bearer token (see above). Required for a non-loopback `CUTMASTER_PANEL_HOST`.
- `CUTMASTER_PANEL_AUTH` — `on` (default), `report` (log what the gate would deny, allow it), `off` (pre-0.8.0 behaviour with allow-all CORS; removed one release after 0.8.0).
- `CUTMASTER_PANEL_ALLOWED_HOSTS` — comma-separated extra `Host` names (reverse proxies). Loopback names and the bound host are always accepted; ports are not compared.

Requests that fail the gate get `421` (Host), `403` (Origin, `Sec-Fetch-Site`), `401` (token) or `415` (POST/PUT/PATCH/DELETE without `Content-Type: application/json`, even with an empty body).

---

## 3a. Console scripts

The package installs three commands. Their names, flags and output shapes are part of this contract.

| Command | Purpose |
|---|---|
| `cutmaster-ai` | The MCP stdio server. `cutmaster-ai doctor [--json]` is a read-only setup diagnosis (it connects to nothing and never prints a secret); `--version` prints the package version. |
| `cutmaster-ai-panel` | The panel HTTP server (section 3). |
| `cutmaster-ai-transcribe` | Word-timed speech to text, for other repositories to call. |

### `cutmaster-ai-transcribe`

```
cutmaster-ai-transcribe AUDIO [-o OUT.json] [--provider NAME] [--model M] [--language L] [--full]
cutmaster-ai-transcribe --timeline [NAME] [-o OUT.json] ...      # a Resolve timeline instead of a file; Resolve must be running
python -m cutmaster_ai.cutmaster.stt AUDIO ...                   # the same command without the console script
```

- **Input:** an audio file (a 16 kHz mono WAV is the intended shape).
- **Output, default (compact):** `{"provider": "deepgram", "words": [[word, start, end], ...]}`, times in seconds rounded to milliseconds.
- **Output, `--full`:** `{"provider": ..., "words": [{"word", "speaker_id", "start_time", "end_time", "confidence"}, ...]}`.
- **Streams:** without `-o` the JSON is on stdout and **nothing else is**; logs and messages go to stderr. With `-o` the file is written atomically and stdout stays empty.
- **Provider:** `--provider`, else `CUTMASTER_STT_PROVIDER`, else `deepgram`. It does not fall back to Gemini when the Deepgram key is missing; it exits 2.
- **Keys:** the process environment, then a `.env` file in the working directory. An installed package does not read the repository's own `.env`.
- **Exit codes:** `0` ok; `1` usage error or unexpected failure; `2` the provider is unavailable (key or SDK missing, service unreachable or rejecting the key), so a caller can fall back to the video's captions.

Breaking changes to any of this follow section 7.

---

## 4. Stable Python imports

Third-party code **must** import Pydantic request/response models from `cutmaster_ai.http.models`, not from the private `cutmaster_ai.http.routes.*._models` modules. The re-export list is versioned; additions are non-breaking, removals or shape changes are breaking.

Current re-exports include (non-exhaustive — check `http/models.py` for the full `__all__`):

- `AnalyzeRequest`, `AnalyzeResponse`
- `BuildPlanRequest`, `ExecuteRequest`
- `UserSettings`, `RunListResponse`, `RunSummary`
- `ProjectInfoResponse`, `TimelineInfo`, `SourceAspectResponse`
- `SpeakerRosterResponse`, `SpeakerRosterEntry`
- `DetectPresetRequest`, `AnalyzeThemesRequest`
- `DeleteCutRequest`, `DeleteAllCutsRequest`, `DeleteRunRequest`, `CloneRunRequest`

Other stable top-level imports:

- `cutmaster_ai.__version__` — package version string.
- `cutmaster_ai.plugins.discover_tools(mcp)` / `.discover_panel_routes(app)` — manual re-invocation (rare).
- `cutmaster_ai.plugins.registered_plugins()` — snapshot dict.
- `cutmaster_ai.licensing.current_tier()` — returns `"oss"` or `"standard"`.

---

## 5. Migrations

The Panel boots with an idempotent SQLite migration runner at `cutmaster_ai.migrations.runner.apply_migrations(db_path)`. It applies every file in `cutmaster_ai/migrations/` matching the pattern `NNNN_*.sql`, in numeric order, tracking applied files in `_cutmaster_schema_migrations`.

OSS owns the un-prefixed tables (`recent_projects`, `custom_presets`, `cutmaster_sessions`, `panel_state`, …). The `studio_` table prefix is **reserved for the CutMaster Studio bundle**. Third-party plugins that need their own tables should use a namespaced prefix matching their package, e.g. `myplugin_recent_items`.

Breaking changes to any OSS table require a new forward-only migration and a major bump.

---

## 6. What is **not** in this contract

Anything not listed above or in section 6a is internal and may change between minor versions. Notably:

- Module paths under `cutmaster_ai.cutmaster.*`, `cutmaster_ai.tools.*`, `cutmaster_ai.workflows.*`, `cutmaster_ai.intelligence.*` — all free to move.
- Private request/response models under `http.routes.*._models` — use `cutmaster_ai.http.models` instead.
- FastMCP registry internals — tools are the product, not the specific `_tools` dict shape.
- Filesystem cache locations under `~/.cutmaster/` — treated as implementation detail.
- Logging format and logger names.

If you find yourself importing something that isn't documented here, file an issue requesting promotion to the stable surface rather than depending on it silently.

---

## 6a. Tool contract

What a client of the MCP server can rely on.

- **Safety annotation.** Every OSS tool is classed read, write or destructive and carries the matching MCP annotations. `CUTMASTER_SAFE_MODE=readonly` hides write tools; `confirm` makes high-risk destructive tools refuse until retried with the `confirm_token` they return (bound to that tool and those arguments).
- **Version floor.** Every tool that depends on the Resolve build states the lowest build it needs (the Floor column of `docs/MCP_TOOLS.md`, from `src/cutmaster_ai/ledger/`). The primary verified build is Resolve Studio 21.2.1.
- **Errors.** A failure is raised as a typed error with a code, a category, whether it is retryable and a remediation. `CUTMASTER_MCP_ERRORS=1` reports every failure to the client as an MCP error (`isError`); the legacy text form is selected with `CUTMASTER_LEGACY_ERRORS=1`. The default flips to MCP errors in a release that lists it under BREAKING, because it changes what clients display. A tool can also declare it for itself.
- **Tool surfaces.** `CUTMASTER_SURFACE` chooses what `tools/list` carries: `slim` (default), `search` or `full`; see [docs/tool-surface.md](docs/tool-surface.md). Names, arguments and annotations are the same on every surface. A client that reads `outputSchema`, `structuredContent` or tool titles needs `CUTMASTER_SURFACE=full`.
- **Code execution.** `cutmaster_execute_python` returns JSON `{ok, result, result_type, stdout, stderr, truncated}` and raises on a script error. `cutmaster_execute_lua` returns `{ok, route, result, stdout, stderr, truncated}`. These two tools, and the tools that install code Resolve later runs (`cutmaster_install_fuse`, `cutmaster_install_dctl`, `cutmaster_install_script`), are hidden and refuse when `CUTMASTER_DISABLE_CODE_EXECUTION` is set to a true value. They are on for the PyPI and checkout installs and off in the Claude Code plugin build.
- **Deprecation.** A tool whose Resolve method does not exist on any supported build is repaired through another route if one exists; otherwise it is kept for one release returning "not supported by the Resolve API", then removed. Renames and removals are breaking (section 7).
- **Not in this contract:** the opt-in sidecar, if one is shipped, and the Claude Code skills, agents and hooks, which change with the product.

### Behaviour changes in v7

Each has a fragment under `changelog.d/` and is listed in the changelog. No tool was removed.

- The default tool list is the `slim` surface (about half the size). Set `CUTMASTER_SURFACE=full` for the old list.
- FastMCP is pinned `>=3.4,<4`.
- The panel requires a bearer token (section 3).
- `cutmaster_archive_project` no longer archives source media by default.
- `cutmaster_set_color_science_mode` `managed` now means `davinciYRGBColorManagedv2`; the v1 mode keeps its own name.
- `cutmaster_set_render_settings` ignores unknown keys and returns `{ok, applied, ignored_settings, refused, warnings}`.
- `cutmaster_execute_python` and `cutmaster_execute_lua` return JSON; several Fusion and render tools return structured fields (requested, readback, verified) instead of sentences.
- `cutmaster_set_audio_track_volume` is kept for one release and reports that Resolve's API does not support it.

---

## 7. Snapshot enforcement

The tool surface is machine-verified on every PR. [`tests/surface_snapshot.json`](tests/surface_snapshot.json) is a deterministic dump of every registered `@mcp.tool` — name, description, input parameter schema, and output schema — and the `surface` job in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) **fails** (it does not warn) if the live surface diverges from the snapshot without a matching CHANGELOG entry. The same CI run fails when `docs/MCP_TOOLS.md` or `docs/api-limitations.md` differs from what their generators produce. The snapshot dumps the registry as registered, whatever `CUTMASTER_SURFACE` says.

If you intentionally changed a tool signature or added a tool:

```bash
uv run python scripts/dump_surface.py > tests/surface_snapshot.json
```

Then add a bullet under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) — `### BREAKING` for removals, renames, or required-param additions; `### Added` for new tools or new optional parameters. CI accepts either heading; the point is that surface changes are never silent.
