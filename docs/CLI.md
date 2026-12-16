# The `cutmaster-ai` command line

`cutmaster-ai <group> <command> [--flag value ...] [--json]` calls the same tools the MCP server lists, from a shell. It is for agents that have a shell (Claude Code, skills, scripts): they need no tool schemas in context. Measured on Claude, the tool list costs about 6.8k tokens on the `search` surface, 123.8k on `slim` and 197k on `full` ([tool-surface.md](tool-surface.md)); the CLI costs a `tools` search and a `--help` page when a command is new. Clients without a shell (Claude Desktop chat, ChatGPT) and image results still need MCP.

Nothing here is a second copy of a tool. The command table, flags and help are read from the server's registry at run time, and a call is the server's own `call_tool` with every middleware on.

## Shape

| Part | Comes from |
|---|---|
| group | the tool's toolset (`DOMAIN_MODULES` in `src/cutmaster_ai/surface.py`): `project`, `media`, `timeline`, `color`, `fusion`, `deliver`, `audio`, `ai`, `system`, and `other` for third-party plugin tools |
| command | the tool name without `cutmaster_`, underscores as hyphens (`cutmaster_list_timelines` is `timeline list-timelines`); underscores and the full tool name are accepted too |
| flag | a parameter of the tool's schema (`--clip-id`); booleans take `--flag` and `--no-flag`; arrays, objects and mixed types take JSON (`--names '["A","B"]'`); a value that starts with `-` needs `--flag=value` |
| `--args-json` | all parameters as one JSON object (`-` reads stdin); flags win over it |
| `--json` | wraps the result: `{"ok": true, "tool", "command", "result"}`; a JSON result is parsed, text stays text |

The catalogue tools (`cutmaster_search_tools`, `cutmaster_describe_tool`, the run tools) have no group; the CLI replaces them.

```
cutmaster-ai help                              groups and their sizes
cutmaster-ai tools delete a render job         find a command from plain words
cutmaster-ai tools marker --group timeline --safety read --limit 5
cutmaster-ai deliver --help                    a group's commands
cutmaster-ai deliver delete-render-job --help  flags, safety class, floor, known limits (also: describe)
cutmaster-ai timeline list-timelines --json
cutmaster-ai system search-api --query Timeline.GetName --json
```

`tools` ranks with the same index as `cutmaster_search_tools` and answers in `group command [class] summary` lines (`--json` adds the tool name). With no words it lists the groups; with only `--group` or `--safety` it lists commands.

## Safety is the server's

A call goes through `SafetyMiddleware` like any `tools/call`.

- `CUTMASTER_SAFE_MODE=readonly` hides every write command: it is "unknown", not refused. `=confirm` makes the high-risk destructive commands refuse (exit 7) and print a `confirm_token`; repeat the command with `--confirm-token TOKEN`. The token is bound to the tool and its arguments, lasts five minutes and works once. Because each call is a new process, the CLI keeps tokens in `cli-confirm-tokens.json` (mode 0600) next to the audit log instead of in memory.
- `CUTMASTER_DISABLE_CODE_EXECUTION=1` hides the code-running commands (`system execute-python`, `execute-lua`, the install commands). `CUTMASTER_TOOLSETS` hides the groups it leaves out. `CUTMASTER_AUTO_ARCHIVE` and the audit log work as on the server.
- `--acknowledge-trap` is the same switch as `acknowledge_trap` on the tool.
- The Claude Code plugin's Bash hook (`hooks/guard.py`) reads `cutmaster-ai <group> <command>` in a Bash command and asks before a command in `hooks/destructive_tools.json` or one that writes code. Like every Bash rule it reads command text and is a tripwire: a command built from variables escapes it, and the grade-without-a-frame check is MCP-only.

## Output and exit codes

Without `--json` the result is printed as the tool returns it and errors go to stderr. With `--json` both go to stdout, an error as `{"ok": false, "tool", "error": {"code", "category", "message", "remediation", "retryable", "confirm_token"}}`. Anything a tool prints is sent to stderr, so stdout is only the result. Logging below ERROR is silent.

| Exit | Meaning |
|---|---|
| 0 | ok |
| 1 | the call took no effect, or failed unexpectedly |
| 2 | usage: unknown group, command or flag, bad value, missing required flag |
| 3 | Resolve not connected, no project open |
| 4 | an address (clip, timeline, bin) did not resolve |
| 5 | not supported by this Resolve build |
| 6 | Resolve busy; retry |
| 7 | refused by the safety layer (safe mode, confirmation, trap, path) |

`code` is the typed error from `errors.py` (`RESOLVE_NOT_RUNNING`, `ADDRESS_NOT_FOUND`, `CONFIRMATION_REQUIRED`, ...).

## Limits

- A result that is an image or other non-text block is reported by type and size, not carried.
- Each call starts a process: importing the package takes about a second, and Resolve is attached per call. The gate that serialises Resolve calls applies as on the server (`CUTMASTER_GATE=1` makes every tool hold it); running a CLI command while the MCP server is mid-call has not been measured (E10 in `research/16`).
- Existing entry points are unchanged: no argument starts the stdio server, `cutmaster-ai doctor`, `cutmaster-ai --version`, `cutmaster-ai-transcribe`, `cutmaster-ai-panel`.
