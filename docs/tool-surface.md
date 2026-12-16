# Tool surface: what `tools/list` carries

CutMaster AI registers about 480 flat `cutmaster_*` tools. A client that sends every tool definition to the model on every turn pays for all of them. The server therefore serves one of three *surfaces*, chosen once at start-up. The tools, their names, their docstrings and their safety rules are the same on every surface; only the list a client receives changes.

| `CUTMASTER_SURFACE` | What the list carries | When to use it |
|---|---|---|
| `slim` (default) | Every tool, with a lean wire format and one-line descriptions | Clients that defer or search tool definitions themselves (Claude Code, Cursor, VS Code), and anything not listed below |
| `search` | 30 core tools, `cutmaster_search_tools`, `cutmaster_describe_tool` and three run tools | Clients that send every definition on every turn (Claude Desktop, Windsurf, Cline, Roo Code, Zed, Continue, JetBrains). `scripts/install.py` writes it for these (`--slim-surface` opts out) |
| `full` | Every tool exactly as registered: long descriptions, titles, output schemas, tag block | Get the old behaviour back; contract tests |

`CUTMASTER_TOOLSETS=core,color,fusion` narrows any surface to those groups (`core`, `project`, `media`, `timeline`, `color`, `fusion`, `deliver`, `audio`, `ai`, `system`) by hiding the rest, the way `CUTMASTER_SAFE_MODE=readonly` hides writes. A hidden tool is not callable. Neither variable changes while the server runs: the 2026-07-28 MCP specification does not allow a tool set that varies with other requests on a connection, and several clients ignore `list_changed`.

To restore the previous list: `CUTMASTER_SURFACE=full` in the server's `env` block of the MCP client config, then restart the client. `cutmaster-ai doctor` prints the active surface, the toolsets and the size.

## What `slim` removes

Layer A (no loss of information the model or the server uses): `outputSchema` for tools that return text (the `{result: string}` wrapper), `title`, fastmcp's `_meta.fastmcp.tags` block, `additionalProperties:false`, empty or zero `default` values, and the `anyOf [X, null]` wrapper on optional parameters. The server still applies every default and still accepts `null` for an optional parameter. The safety annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) and `anthropic/requiresUserInteraction` stay.

Layer B (lossy, served back on demand): the description becomes its first paragraph (a destructive tool gets `[destructive]`, a code tool `[runs code]` appended), and each parameter description is cut at a word boundary under 90 characters. `cutmaster_describe_tool(name)` returns the full docstring, every parameter with its full text, the safety class and registry rating, the domain, the ledger floor and the known traps.

## Sizes

Measured with `python scripts/measure_tool_surface.py --tokens --breakdown --domains` on branch `v7/phase-0-1` (478 registered tools, including the five catalogue and run tools and two tools another lane was adding). Bytes are the compact JSON of `tools/list`. Tokens are bytes divided by 4, the repo's convention, and two real tokenizers that are *not* Claude's. Claude's own count needs `ANTHROPIC_API_KEY` (the script calls `messages.count_tokens`, which runs no model); it had not been run when this was written. Measured another way on 2026-12-15 with `claude -p --output-format json` (input tokens with the server connected minus 5,273 without it, no tool search): `search` 6.8k, `slim` 123.8k, `full` 197.0k, that is 74%, 65% and 44% above bytes/4 (the figure includes the `mcp__<server>__` name prefix, the server instructions and Claude Code's own wrapping of each definition).

| Surface | Tools | Bytes | bytes/4 | o200k (tiktoken) | Gemini |
|---|---|---|---|---|---|
| `full` | 478 | 547,977 | 137.0k | 133.0k | 139.8k |
| `slim` | 475 | 300,555 | 75.1k | 70.9k | 74.7k |
| `search` | 35 | 15,779 | 3.9k | 3.7k | 3.8k |
| `core` toolset (`CUTMASTER_TOOLSETS=core`, slim wire) | 32 | 14,592 | 3.6k | 3.4k | 3.5k |

Where the bytes go (`slim`): parameter schemas 187.6 KB, annotations 38.7 KB, descriptions 33.8 KB, names 14.0 KB, JSON structure 26.2 KB. Layer A alone takes `full` to 422,164 B (-23.0%, 31.4k tokens by bytes/4); layer B takes it to 300,555 B (-22.2% more of the original, 30.4k tokens).

Sizes of the slim wire by toolset, for choosing `CUTMASTER_TOOLSETS`:

| Toolset | Tools | Bytes | bytes/4 | `core` plus this toolset: bytes |
|---|---|---|---|---|
| project | 43 | 18,614 | 4.7k | 30,760 |
| media | 57 | 32,380 | 8.1k | 44,221 |
| timeline | 137 | 101,305 | 25.3k | 110,536 |
| color | 77 | 50,718 | 12.7k | 65,309 |
| fusion | 48 | 40,743 | 10.2k | 55,334 |
| deliver | 35 | 14,844 | 3.7k | 26,130 |
| audio | 19 | 10,831 | 2.7k | 25,422 |
| ai | 32 | 21,170 | 5.3k | 35,761 |
| system | 30 | 9,958 | 2.5k | 23,818 |

`tests/surface_budget.json` holds a size budget per surface; `python scripts/measure_tool_surface.py --check` fails when one is exceeded.

## The `search` surface and the run tools

`cutmaster_search_tools(query, domain, safety, limit)` ranks tools by BM25 over the name, description and parameter text, with a table of everyday synonyms ("remove" for delete, "bring in" for import). It returns lines of `name [safety class, domain] summary`. `cutmaster_describe_tool` gives the detail. To call a tool the list does not carry, use the run tool for its safety class:

| Run tool | Accepts | Hints sent to the client |
|---|---|---|
| `cutmaster_run_read` | read-only tools | `readOnlyHint: true` |
| `cutmaster_run_write` | write tools that are not destructive | `readOnlyHint: false`, `destructiveHint: false` |
| `cutmaster_run_destructive` | destructive tools, tools nobody classified, and tools that run code | `destructiveHint: true` and `anthropic/requiresUserInteraction` (it can reach the critical tools, and a client cannot tell which target a call has) |

All three declare `openWorldHint: true` because they can reach the cloud tools. A run tool refuses a tool of another class (the error names the right run tool), an unknown or hidden tool, and the catalogue tools. They are listed only on the `search` surface but callable on every surface, and they are hidden by `CUTMASTER_SAFE_MODE=readonly` like any other write.

### Safety applies to the real tool

A run tool does not execute the target. It calls the server's own `call_tool` with the whole middleware chain on, so for the target:

- `SafetyMiddleware` runs: the destructive registry, confirm tokens (`CUTMASTER_SAFE_MODE=confirm`), trap acknowledgement (`acknowledge_trap`), `readonly` blocking, the pre-operation archive and the audit log, which records the real tool name.
- A confirm token is bound to the real tool name and arguments, so a token minted by a direct call redeems through the run tool and the reverse (`tests/test_surface.py`).
- `CUTMASTER_DISABLE_CODE_EXECUTION=1` and `CUTMASTER_SAFE_MODE=readonly` hide tools at start-up; a hidden target is "No available tool" through the run tool.
- A client sees the run tool's name in its own permission prompts and logs. Per-tool allow and deny rules (`mcp__cutmaster-ai__cutmaster_delete_clips`) do not match a call made through `cutmaster_run_destructive`; use class-level rules on the run tools instead.
- The one visible difference in an error: the tool runner prefixes `Error calling tool 'cutmaster_run_destructive': ` to a refusal raised by the target's gate.

### The PreToolUse hook

`hooks/guard.py` matches MCP tool names. A call through a run tool arrives under the run tool's name, with the target in `tool_input.name` and the target's arguments in `tool_input.arguments`. The guard now reads them: `cutmaster_run_destructive` **always asks**, whether or not the target is in `hooks/destructive_tools.json` (the server only lets a destructive-class tool through that run tool, and the seed list is shorter than the registry), naming the target and showing the code for `execute_python` and `execute_lua`; `cutmaster_run_write` of `install_fuse` or `install_dctl` asks as a direct call does; `run_read` and ordinary `run_write` calls do not ask.

## Accuracy, measured blind

Three query sets (240 requests) were written by sub-agents that were told not to read the repository and were given only the product's task areas, never a tool name; a second sub-agent labelled which catalogue tools would satisfy each request (reading the full descriptions); two more sub-agents then each chose tools from the full or the slim catalogue without seeing the labels. Set A+B (140 requests) was used while tuning the search words; set C (100 requests, 50 of them written to distinguish near-identical tools) was written afterwards and not used for tuning.

| | A+B (n=139) | C (n=100) |
|---|---|---|
| Tool chosen first, from the full catalogue | 100% | 100% |
| Tool chosen first, from the slim catalogue | 100% | 100% |
| `cutmaster_search_tools`: an accepted tool in the top 5 / 8 / 10 | 82.7% / 87.1% / 89.2% | 77.0% / 83.0% / 86.0% |
| FastMCP's stock BM25, top 5 / 8 | 74.8% / 81.3% | 76.0% / 82.0% |

Limits: the labels and the choices come from the same model family reading the same catalogue, so the 100% only says the slim text did not lose a distinction that the full text kept for a model reading both lists (the first picks differed on 8 of 140 and 1 of 100 requests, always between tools the key accepts); it does not measure a model that must fill in arguments from the short parameter text, nor a live session. The search gain over the stock transform did not carry over to the untuned set C (about one point). Roughly one request in six misses the top 8 with lexical search; the model has to rephrase or use `domain` and `safety`.

## Measured in Claude Code (2026-12-16)

Twelve read-only tasks per surface, one `claude -p` session each, `CUTMASTER_SAFE_MODE=readonly` (`scripts/eval_surface.py`). Claude Code defers MCP tool definitions and finds them with its own tool search, so `slim` and `full` cost about the same at session start there.

| Surface | Session start over a no-MCP baseline | Mean tokens per task | Right tool reached | Mean turns |
|---|---|---|---|---|
| `slim` | 15.9k | 33.5k | 12/12 | 3.0 |
| `full` | 16.0k | 36.1k | 12/12 | 3.2 |
| `search` | 2.9k | 34.1k | 10/12 | 4.6 |

With deferral switched off (`ENABLE_TOOL_SEARCH=false`, standing in for clients that send every definition) session start was 127.1k for `slim`, 201.0k for `full` and 7.0k for `search`. Claude Desktop, Cursor and the other clients were not run themselves.

Hence the defaults: `slim` for Claude Code and other clients that defer tools; `search` for clients that do not. The two `search` misses were a substituted near match (render presets for delivery targets) and a long `list_clips` loop; `cutmaster_list_delivery_targets` and `cutmaster_search_clips` are now in the core list, and the server instructions say to search before substituting.
