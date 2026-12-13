### BREAKING

- **The tool list a client receives is about half the size by default.** (A client that read `outputSchema`, `structuredContent` or tool titles from this server sees none of them unless `CUTMASTER_SURFACE=full`.) The server now serves the `slim` surface: the 471-plus tools keep their names, arguments and safety hints, but the list drops `outputSchema` for tools that return text, titles, fastmcp's tag block, `additionalProperties:false`, empty defaults and `null` wrappers, and each description is its first paragraph with parameter notes cut to one short clause. For a client that loads every definition this is about 137k tokens down to about 75k (bytes divided by 4; 133k to 71k by the o200k tokenizer; the figures for Claude's own tokenizer need `ANTHROPIC_API_KEY`, see `docs/tool-surface.md`). Claude Code defers tool definitions itself and sees the same names as before. A tool that returns text now answers with text only (no duplicate `structuredContent`).
- **Get the old list back:** set `CUTMASTER_SURFACE=full` in the server's environment (`"env": {"CUTMASTER_SURFACE": "full"}` in the MCP client config) and restart. Nothing else changes: the registered tools, docstrings and safety rules are the same on every surface.

### Changed

- `scripts/install.py --search-surface` writes `CUTMASTER_SURFACE=search` for clients that send every tool up front (Claude Desktop, Windsurf, Cline, Roo Code, Zed, Continue, JetBrains) and nothing for Claude Code, Cursor and VS Code. Without the flag every client gets the default `slim` list; the short list is opt-in because tool search misses about one request in six.
- `cutmaster-ai doctor` reports the active surface, the toolsets and the size of `tools/list`.
- `scripts/measure_tool_surface.py` prints `full`, `slim`, `search` and `core` sizes (`--breakdown`, `--domains`, `--tokens`, `--payload`), and `tests/surface_budget.json` has a budget per surface. `scripts/dump_surface.py` always dumps the registry as registered; `--surface slim|search` dumps what a client of that surface sees.

### Added

- `CUTMASTER_SURFACE=full|slim|search` (default `slim`), read once at start-up. `search` lists the 30 core tools plus `cutmaster_search_tools`, `cutmaster_describe_tool` and three run tools (about 15.8 KB, under 4k tokens). Every other tool stays registered and callable.
- `cutmaster_describe_tool(name)`: the full docstring, parameters, safety class, domain, ledger floor and known traps of one tool, for the text the slim list leaves out. `cutmaster_search_tools(query, domain, safety, limit)`: find a tool from plain words (BM25 over names, descriptions and parameter text, with a synonym table); not the Resolve API search (`cutmaster_search_api`).
- `cutmaster_run_read`, `cutmaster_run_write` and `cutmaster_run_destructive`: call any tool by name, split by safety class so a client's per-class permissions and read-only hints survive. A run tool re-enters the server's own `call_tool`, so safe mode, confirm tokens, trap acknowledgement, the audit log and the code-execution switch apply to the real tool exactly as for a direct call; a tool of another class, or one that is hidden, is refused. Listed only on the `search` surface, callable on all.
- `CUTMASTER_TOOLSETS=core,color,fusion,...` (toolsets: `core`, `project`, `media`, `timeline`, `color`, `fusion`, `deliver`, `audio`, `ai`, `system`): hides every tool outside the chosen groups at start-up, like `CUTMASTER_SAFE_MODE=readonly` hides writes. A hidden tool is not callable. Fixed for the life of the process.
- `hooks/guard.py` understands the run tools: `cutmaster_run_destructive` always asks, naming the target and showing the code of `execute_python` / `execute_lua`; `run_write` of a code-installing tool asks as a direct call does.
- Tests: `tests/test_surface.py`.

### Fixed

- `scripts/export_safety_classes.py`, `scripts/gen_tool_docs.py` and `scripts/wheel_smoke.py` read the registry directly, so they give the same output whichever surface the environment selects.
