# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in CutMaster AI, please report it responsibly.

**Do not open a public GitHub issue.** Instead, email: **security@celavii.com**

Include:
- A description of the vulnerability
- Steps to reproduce
- The version/commit affected
- Potential impact

We aim to acknowledge reports within 48 hours and provide an initial assessment within 5 business days.

## Supported Versions

CutMaster AI is pre-1.0. Only the latest `main` branch receives security updates.

| Version | Supported |
|---------|-----------|
| `main`  | ✅ |
| < latest release | ❌ |

## Scope

**In scope:**
- The Python MCP server (`cutmaster_ai` package), including the code-execution, destructive-tool and safe-mode behaviour above
- The HTTP panel backend (`cutmaster-ai-panel`) and its token gate
- The Claude Code plugin's hooks, skills and agents
- The installer (`scripts/install.py`)
- Build and packaging scripts

**Out of scope:**
- Vulnerabilities in DaVinci Resolve itself (report to Blackmagic Design)
- Third-party dependencies (report upstream; we will update on disclosure)
- Local-only exploits requiring pre-existing access to the user's machine

## What the server can do

CutMaster AI is a maximum-control server for DaVinci Resolve Studio. Read this before you give an AI client access to it. Where your data goes is in [`docs/PRIVACY.md`](docs/PRIVACY.md).

**Code execution.** These tools run or install code:

- `cutmaster_execute_python` and `cutmaster_execute_lua` run arbitrary code you pass in, as you, with Resolve's objects in reach. They are classed destructive, open-world and "always ask the user" (`src/cutmaster_ai/safety/classes.py`).
- `cutmaster_install_fuse` and `cutmaster_install_script` write code that Resolve later compiles or runs. Writing expressions or render scripts into Fusion inputs is refused for the same reason (a text scan; not a sandbox).
- DCTL files are GPU compute code without operating-system access, so the DCTL installers are not part of this group.

`CUTMASTER_DISABLE_CODE_EXECUTION=1` (also `true`, `yes`, `on`) hides and refuses all of the above (`tools/scripting.py`, `safety/destructive.py`). Code execution is enabled by default for the `pip` and `uvx` install, and **disabled in the Claude Code plugin build**, which sets the switch for the server it starts. Blackmagic's own MCP server, if you register it too, has its own script tools that this switch does not cover ([`docs/RESOLVE_COMPAT.md`](docs/RESOLVE_COMPAT.md)).

**Destructive tools.** Every tool declares read-only, write or destructive. Destructive tools are in a registry (`safety/destructive.py`) with a risk rating and a snapshot rule. `CUTMASTER_SAFE_MODE` sets how it is enforced:

| Value | Effect |
|---|---|
| `off` (default) | Destructive tools run; each call is written to the audit log |
| `confirm` | A high-risk tool refuses with a `confirm_token` bound to the tool, its exact arguments, the open project and the current timeline. The token is single use and lasts 5 minutes; retry with the same arguments and the token |
| `readonly` | Every write and destructive tool is hidden and refuses |

`CUTMASTER_AUTO_ARCHIVE=1` makes the registry archive the project before a tool that asks for a snapshot, and refuse to run if the archive fails. The audit log is append-only JSON lines, mode 0600, in `~/Library/Logs/cutmaster-ai/` on macOS; arguments named like a key, token, secret, password or credential are replaced by `[redacted]`.

**Source media.** No tool modifies source media files. Edits land on a new or duplicated timeline. `cutmaster_archive_project` leaves source media out unless you ask for it and acknowledge the trap (measured to crash Resolve 21.1.0.14 by upstream).

**Claude Code hooks are a tripwire, not a sandbox.** The plugin's hook (`hooks/guard.py`) asks before a destructive tool and before a tool that runs or installs code, showing the first part of the code. (The hook in this repository's own `.claude/settings.json` also blocks reading or editing a `.env` file.) It matches CutMaster tool names only: it cannot stop code you approved, another MCP server such as Blackmagic's, or a client that does not run hooks. Treat it as a speed bump, and use `CUTMASTER_SAFE_MODE` and the code-execution switch for enforcement.

**The panel.** `cutmaster-ai-panel` (`src/cutmaster_ai/http/`) serves the editing panel over HTTP on `127.0.0.1:8765` by default.

- Every route except `GET /ping`, `GET /pro/status` and the static page needs `Authorization: Bearer <token>`. The token is `CUTMASTER_PANEL_TOKEN` when a launcher supplies it, else 32 random bytes generated at start. A generated token is printed once as `http://host:port/#token=...` on standard error and written to `~/.cutmaster/panel/token` (mode 0600, removed on exit); standard output carries only `PANEL_READY http://host:port`.
- `Host` must be a loopback name, the bound host, or listed in `CUTMASTER_PANEL_ALLOWED_HOSTS` (defeats DNS rebinding). `Origin` and `Sec-Fetch-Site` are checked, no CORS headers are sent, and a request that changes state must send `Content-Type: application/json` (defeats cross-site form posts).
- A bind to anything but loopback is refused unless `CUTMASTER_PANEL_TOKEN` is set; a wildcard bind (`0.0.0.0`) also needs `CUTMASTER_PANEL_ALLOWED_HOSTS`.
- Run ids must be 12 lowercase hex characters, so a request cannot reach files outside the runs folder.
- `CUTMASTER_PANEL_AUTH=report` logs what the gate would refuse and lets it through; `off` restores the old open behaviour, is deprecated, and is refused with a non-loopback bind. Do not use either on a shared machine.

**Resolve scripting.** The server reaches Resolve through its scripting interface, set to Preferences > System > General > External scripting = Local. Local means any program on your computer that can reach Resolve's scripting library can control Resolve, with or without CutMaster AI. Do not set it to Network on an untrusted network; Resolve then listens on port 1144.

**Data.** What is sent to Deepgram and Google, and what is kept on disk, is in [`docs/PRIVACY.md`](docs/PRIVACY.md). Nothing is sent without a key you supplied.

## Credentials & API Keys

This project uses several third-party APIs (Gemini and Deepgram). Credentials are loaded from environment variables or `.env` files — **never commit keys**.

If a key is accidentally committed:
1. Rotate the credential immediately at the provider
2. Notify the team via `security@celavii.com`
3. Do not rely on `git filter-repo` alone — assume the key is compromised the moment it hits a public commit

## Development Practices

- Pre-commit hooks scan for common secret formats and hardcoded local paths
- GitHub secret scanning + push protection are enabled on the public repo
- Dependabot monitors dependencies for known vulnerabilities
