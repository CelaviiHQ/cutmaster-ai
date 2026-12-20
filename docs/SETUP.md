# CutMaster AI — Complete Setup Guide

This guide covers the **MCP server**: the stdio server that exposes DaVinci Resolve tools to AI clients (Claude Code, Claude Desktop, Cursor, etc.). The tool list is generated from the code: see [MCP_TOOLS.md](MCP_TOOLS.md).

> **Looking for CutMaster AI?** The UI panel for editors is a separate artifact with its own install path. See [CUTMASTER_SETUP.md](CUTMASTER_SETUP.md).

This guide covers everything from first clone to a fully working MCP server with skills, agents, hooks, and auto-start.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation](#2-installation)
3. [MCP Server Configuration](#3-mcp-server-configuration)
   - [Claude Desktop](#31-claude-desktop)
   - [Claude Code (CLI)](#32-claude-code-cli)
   - [Cursor / VS Code / Other Editors](#33-cursor--vs-code--other-editors)
4. [Skills, Agents & Hooks (Claude Code)](#4-skills-agents--hooks-claude-code)
   - [How Skills Work](#41-how-skills-work)
   - [How Agents Work](#42-how-agents-work)
   - [How Hooks Work](#43-how-hooks-work)
   - [Installing for Global Access](#44-installing-for-global-access)
5. [Claude Code Plugin](#5-claude-code-plugin)
   - [Building the Plugin](#51-building-the-plugin)
   - [Installing the Plugin](#52-installing-the-plugin)
   - [Testing Locally](#53-testing-locally)
6. [Auto-Start with LaunchAgent (macOS)](#6-auto-start-with-launchagent-macos)
7. [Creating a Distributable Package](#7-creating-a-distributable-package)
8. [Verification & Testing](#8-verification--testing)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

| Requirement | Details |
|-------------|---------|
| **DaVinci Resolve Studio** | The primary verified build is **21.2.1**; older builds work through per-tool version gates (every tool in [MCP_TOOLS.md](MCP_TOOLS.md) states its floor). Studio is required; the free edition is untested. What each build gives you: [RESOLVE_COMPAT.md](RESOLVE_COMPAT.md). |
| **External scripting** | Resolve > Preferences > System > General > **External scripting** (shown as "External scripting using" in some builds) set to **Local**. The other values are None and Network; Network opens port 1144 and is not needed. |
| **Python** | 3.11 or newer for this package (`pyproject.toml`). Blackmagic documents "Python >= 3.6, 64-bit" for external scripts and no upper bound. Resolve 21.1 and later also ship their own Python 3.14 for scripts that run inside Resolve; this server does not use it. |
| **uv** (**required for the checkout**) | Fast Python package manager. The committed `.mcp.json` uses `uv run` to invoke the server, so Claude Code from a checkout won't start the MCP without it. Install: `brew install uv` (macOS) / `curl -LsSf https://astral.sh/uv/install.sh \| sh` (Linux). |
| **API keys** (optional) | `GEMINI_API_KEY` for the AI tools ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)); `DEEPGRAM_API_KEY` for speech to text and chat cutting. What each key sends: [PRIVACY.md](PRIVACY.md). |
| **ffmpeg** (optional) | Used for audio extraction and loudness checks. You install it; CutMaster never downloads it. |

### Verify Resolve Studio

Open DaVinci Resolve > **DaVinci Resolve** menu > **About DaVinci Resolve**.
It must say **"DaVinci Resolve Studio"** (not just "DaVinci Resolve").

### Enable External Scripting

1. Open DaVinci Resolve Studio
2. Go to **DaVinci Resolve** > **Preferences** > **System** > **General**
3. Set **External scripting** to **Local**
4. Click **Save** and restart Resolve

"Automatic scripted actions" in the same pane governs scripts embedded in projects, not this server.

### Check it worked

```bash
cutmaster-ai doctor            # or: uv run cutmaster-ai doctor
```

`doctor` is read-only. It reports whether Resolve is running, whether the scripting module and library are found, the External scripting preference, the Python version, which API keys are set (never their values), ffmpeg, and the active tool surface. Each failing line carries a fix. `--json` prints the same as JSON.

It also prints a **Machine** section (your tier, `light`, `standard` or `heavy`, from the chip, memory and graphics card) and a **Models** section: which optional local-model extras are installed, which features this machine runs comfortably, which only with a warning, which it should not run (and where a remote run would suit it better), and the `pip install 'cutmaster-ai[...]'` line for the extras that are missing. Install the extras it recommends rather than all of them: they are large (`sam`, `depth` and `search` bring torch) and the heavy ones need memory the machine may not have. The same data is in the `resolve://doctor` resource and, as a one-line `machine` field, in `cutmaster_runtime_status`.

### Optional local models

The extras (`sam`, `depth`, `cutout`, `search`, `describe`, `shots`, `vad`, `beats`) go into the environment the server runs from, and `doctor` words the install line for how this copy was installed. `sam`, `depth`, `search`, `describe` and `shots` bring PyTorch, so they are large.

- **pip or a checkout:** `pip install 'cutmaster-ai[sam,search]'` in the same virtualenv (in a checkout, `uv sync --extra sam --extra search`).
- **uv tool:** `uv tool install --force 'cutmaster-ai[sam,search]'`.
- **uvx:** put the extras in the `--from` spec, keeping `ai,interchange,qc` that the plugin pins. In a client config:

  ```json
  "command": "uvx",
  "args": ["--from", "cutmaster-ai[ai,interchange,qc,sam,search]", "cutmaster-ai"]
  ```

  To run doctor in that environment: `uvx --from 'cutmaster-ai[ai,interchange,qc,sam,search]' cutmaster-ai doctor`.
- **Claude Code plugin:** the plugin starts the server in a locked, isolated environment (`uv run --frozen --isolated`, see `plugins/cutmaster-ai/pyproject.toml`), so it cannot take extras. To use local models, register the server yourself from an environment that has them (the `uvx` form above) and turn the plugin's own server off, so one `cutmaster-ai` server runs. `doctor` run from a different pip install describes that install, not the plugin's; the `resolve://doctor` resource describes the server it is read from.

The `reframe` extra (`cutmaster_auto_reframe`: RF-DETR, ByteTrack, OpenCV; about 1.1 GB with PyTorch) needs its weights fetched once, on purpose: `cutmaster-ai models fetch rfdetr-nano` (or `rfdetr-small` on a 16 GB or larger machine) and `cutmaster-ai models fetch yunet`. Each file is checked against a pinned SHA-256, and a tool call never downloads.

Some extras cannot be installed on some machines: PyTorch publishes no macOS Intel build at the versions needed (and an x86_64 Python under Rosetta on an Apple silicon Mac is the same), so `sam`, `depth`, `search`, `describe` and `shots` are marked unavailable there and left out of the install line, and `doctor` says when an installed extra is too old (for example `[search]` needs `transformers` 5.19 or newer). On Windows PyPI's torch is a CPU build; `doctor` shows when it found a GPU that the installed torch cannot use.

`uv sync` in a checkout is not supported on an Intel Mac: the lockfile covers every platform except that one (the `[stems]` extra's demucs pin cannot be resolved with the others there, and the AI extras have no torch build for it anyway). Intel Mac contributors use `pip install -e '.[dev]'` in a virtualenv, or `uv pip install -e '.[dev]'`; installing `cutmaster-ai` from PyPI is not affected.

---

## 2. Installation

### Quick Install (recommended)

```bash
# Clone the repo
git clone https://github.com/CelaviiHQ/cutmaster-ai.git
cd cutmaster-ai

# Run the universal installer (interactive)
python3 scripts/install.py

# Or non-interactive for specific clients
python3 scripts/install.py --clients claude-desktop
python3 scripts/install.py --clients claude-desktop,claude-code,cursor
python3 scripts/install.py --clients all

# Print config snippets for every client instead of writing files
python3 scripts/install.py --clients manual

# Other flags: --dry-run (preview), --no-venv, --verify (only test the Resolve connection)
```

Clients that defer or search tool definitions themselves (Claude Code, Cursor, VS Code) get the default `slim` surface. For a client that sends every tool definition on every turn (Claude Desktop, Windsurf, Cline and similar) the installer writes `CUTMASTER_SURFACE=search`: a short tool list plus tool search, about 7k tokens at session start against about 127k. Add `--slim-surface` to keep those clients on `slim`. See [tool-surface.md](tool-surface.md).

### One-Command Setup (macOS)

```bash
git clone https://github.com/CelaviiHQ/cutmaster-ai.git
cd cutmaster-ai
bash scripts/setup.sh
```

This script will:
- Create a Python virtual environment and install the dependencies
- Configure Claude Desktop and the project's Claude Code config
- Verify the Resolve connection

Add `--global` to install skills and hooks into `~/.claude`, `--launchagent` to start the server on login, or `--all` for both.

### No checkout (`uvx`)

```bash
uvx cutmaster-ai        # runs the stdio server from the published package
```

In a client config this is `"command": "uvx", "args": ["cutmaster-ai"]`. The package contains the server only: no skills, agents or hooks (use the plugin, section 5, or `scripts/setup.sh --global` for those).

### Manual Install

```bash
git clone https://github.com/CelaviiHQ/cutmaster-ai.git
cd cutmaster-ai

# Create venv and install
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: AI dependencies (Gemini), panel, interchange, QC
pip install -e ".[ai]"          # or ".[all]"

# Set up your Gemini API key (optional, for AI tools only)
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

---

## 3. MCP Server Configuration

The MCP server is what connects CutMaster AI's tools to your AI client. Each client has its own configuration file.

### 3.1 Claude Desktop

Claude Desktop reads its MCP server config from a JSON file. This gives you the tools directly in Claude Desktop conversations.

**Config file location:**

| OS | Path |
|----|------|
| macOS | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |
| Linux | `~/.config/Claude/claude_desktop_config.json` |

**Option A — Automatic (via installer):**

```bash
python3 scripts/install.py --clients claude-desktop
```

**Option B — Manual configuration:**

Open the config file (create it if it doesn't exist) and add:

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

Replace `/path/to/cutmaster-ai` with the actual path where you cloned the repo.

**Option C — Using uv (no venv needed):**

```json
{
  "mcpServers": {
    "cutmaster-ai": {
      "command": "uv",
      "args": [
        "run",
        "--directory", "/path/to/cutmaster-ai",
        "python", "-m", "cutmaster_ai"
      ]
    }
  }
}
```

**After configuring:**

1. Restart Claude Desktop completely (Cmd+Q on macOS, not just close the window)
2. Open a new conversation
3. You should see the MCP tools icon in the input bar
4. Test with: *"Use cutmaster_get_version to check the Resolve connection"*

### 3.2 Claude Code (CLI)

Claude Code uses a project-level `.mcp.json` file. This is **already included** in the repository.

```bash
# Navigate to the project directory
cd cutmaster-ai

# The .mcp.json is already configured — just start Claude Code
claude
```

The included `.mcp.json`:

```json
{
  "mcpServers": {
    "cutmaster-ai": {
      "command": "uv",
      "args": [
        "run",
        "--directory", "${CLAUDE_PROJECT_ROOT}",
        "python", "-m", "cutmaster_ai"
      ]
    }
  }
}
```

**For global access** (use CutMaster AI from any directory), register it at user scope:

```bash
claude mcp add --scope user cutmaster-ai -- /path/to/cutmaster-ai/.venv/bin/python3 -m cutmaster_ai
```

Add `-e CUTMASTER_SURFACE=search` (and so on) to set an environment variable for the server. Claude Code defers and searches tool definitions itself, so the default `slim` surface is the right one for it.

**Next to Blackmagic's server.** Resolve 21.1 and later can register Blackmagic's own AI assistant server (File > Setup AI Assistants). Both servers can be registered at once; after using the menu item, check which server keys exist in your config. They share Resolve's scripting backend and are not serialised against each other, so do not let two agents write at the same time. See [RESOLVE_COMPAT.md](RESOLVE_COMPAT.md).

### 3.3 Cursor / VS Code / Other Editors

**Cursor** (`~/.cursor/mcp.json`):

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

**VS Code Copilot** (`.vscode/mcp.json` in the project, or workspace settings):

```json
{
  "servers": {
    "cutmaster-ai": {
      "command": "/path/to/cutmaster-ai/.venv/bin/python3",
      "args": ["-m", "cutmaster_ai"],
      "cwd": "/path/to/cutmaster-ai"
    }
  }
}
```

**Windsurf** (`~/.codeium/windsurf/mcp_config.json`):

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

**Zed** (`~/.config/zed/settings.json`):

```json
{
  "context_servers": {
    "cutmaster-ai": {
      "command": {
        "path": "/path/to/cutmaster-ai/.venv/bin/python3",
        "args": ["-m", "cutmaster_ai"],
        "env": {
          "PYTHONPATH": "/path/to/cutmaster-ai/src"
        }
      },
      "settings": {}
    }
  }
}
```

---

## 4. Skills, Agents & Hooks (Claude Code)

Skills, agents, and hooks are **Claude Code features** (not available in Claude Desktop). They extend Claude Code's behavior with domain-specific knowledge, slash commands, and safety guardrails.

### 4.1 How Skills Work

Skills are Claude Code slash commands defined in `skills/*/SKILL.md` files. When you're in the CutMaster AI project directory, Claude Code auto-discovers them. The `skills/` directory is the authoritative list.

**Available skills:**

| Command | What it does |
|---------|-------------|
| `/cut` | Cut a timeline from chat: Claude reads a transcript digest, writes a plan, shows a review, builds a new timeline once you approve (needs `DEEPGRAM_API_KEY`) |
| `/deliver` | Quick render with preset shorthands |
| `/preflight` | Pre-render verification checklist |
| `/color-assist` | AI color grading assistant |
| `/grade-log` | 6-node log footage grading workflow |
| `/conform` | Timeline conform from EDL/XML |
| `/ingest` | Media import with organisation |
| `/assembly` | Build rough cut from clips |
| `/review` | AI editorial feedback |
| `/export-stills` | Gallery still batch export |

**Usage in Claude Code:**

```
> /grade-log camera=sony-slog3
> /deliver h264 1080p
> /preflight
```

**Skills are project-level by default.** They work when Claude Code is running inside the `cutmaster-ai` directory. To use them from any directory, see [Installing for Global Access](#44-installing-for-global-access).

### 4.2 How Agents Work

Agents are domain-specific roles defined in `agents/*.md` files. Each agent has a YAML frontmatter header defining its name, tools, and behavior. Claude Code can adopt these roles for specialized tasks.

**Available agents:**

| Agent | Role |
|-------|------|
| `editor` | Timeline assembly, clip arrangement, track management |
| `colorist` | Color grading, node trees, LUTs, CDL, gallery stills |
| `vfx` | Fusion compositions, node graphs, visual effects |
| `sound` | Audio tracks, voice isolation, audio insertion |
| `conform` | EDL/XML/AAF import, relinking, round-trip workflows |
| `delivery` | Render configuration, format selection, quality control |
| `producer` | Project overview, status reporting, database management |

### 4.3 How Hooks Work

Hooks are guardrails defined in `hooks/hooks.json`. The plugin runs one script, `hooks/guard.py`, before CutMaster tool calls and Bash commands (`PreToolUse`) and after frame tools and image reads (`PostToolUse`, to remember which frames were looked at):

| Case | What happens |
|------|-------------|
| A destructive CutMaster tool (delete project, clips, bins, and so on) | The client asks you first. The list is `hooks/destructive_tools.json`. |
| A tool that runs or installs code (`cutmaster_execute_python`, `cutmaster_execute_lua`, `cutmaster_install_fuse`, `cutmaster_install_dctl`, `cutmaster_install_script`) | The client asks you first and shows the first part of the code. |
| A Bash command that would write, move or delete source media | The client asks you first. |
| A tool that writes a grade when no frame has been looked at in the session | The client asks you first. |
| A call made through the `search` surface's run tools | The hook reads the real tool name from the call; `cutmaster_run_destructive` always asks. |
| Anything else, or any internal error in the hook | Nothing happens. |

The hook is a tripwire, not a sandbox. In this repository's own dev sessions (`.claude/settings.json`), the same script also blocks reads and edits of `.env` files and formats edited Python files with ruff; the plugin passes `--no-env-guard` and does not format files.

### 4.4 Installing for Global Access

To use CutMaster AI skills/agents/hooks from **any directory** in Claude Code (not just when inside the project folder), run the install script:

```bash
bash scripts/setup.sh --global
```

Or manually:

**Global Skills** — Copy to `~/.claude/commands/`:

```bash
# Create the global commands directory
mkdir -p ~/.claude/commands

# Copy each skill as a global slash command
for skill_dir in skills/*/; do
  skill_name=$(basename "$skill_dir")
  cp "$skill_dir/SKILL.md" "$HOME/.claude/commands/${skill_name}.md"
done
```

**Global Hooks** — Merge into `~/.claude/settings.json` (the hook command uses `${CLAUDE_PLUGIN_ROOT}`; point it at your checkout's `hooks/guard.py` when installing by hand):

```bash
# If you don't have settings.json yet:
mkdir -p ~/.claude
cp hooks/hooks.json ~/.claude/settings.json

# If you already have settings.json, manually merge the hooks arrays
```

**Global MCP Server** — register it at user scope:

```bash
claude mcp add --scope user cutmaster-ai -- /path/to/cutmaster-ai/.venv/bin/python3 -m cutmaster_ai
```

---

## 5. Claude Code Plugin

CutMaster AI is also a **Claude Code plugin**: the skills, the domain agents, the safety hook and the server configuration in one package. The plugin is the route that gives Claude Code the skills, agents and hooks; `pip install cutmaster-ai` and `uvx cutmaster-ai` install the server only.

**Code execution is off in the plugin build.** The plugin starts the server with `CUTMASTER_DISABLE_CODE_EXECUTION=1`, so `cutmaster_execute_python`, `cutmaster_execute_lua` and the tools that install code Resolve later runs (`cutmaster_install_fuse`, `cutmaster_install_dctl`, `cutmaster_install_script`) are hidden and refuse if called. The `pip` and checkout installs leave them on, and the hook asks before each use. If you need code execution, register the server from the package or a checkout (section 3) instead of the plugin.

**What the plugin needs on your machine.** Python 3.11 or later and [uv](https://docs.astral.sh/uv/). The plugin starts its server with `uv run --frozen --no-python-downloads` from a lock file, so it uses the Python you already have and never downloads one. macOS ships an older Python: install a current one first (for example `brew install python@3.12`).

**What gets installed.** The plugin is the committed folder `plugins/cutmaster-ai/`, which `.claude-plugin/marketplace.json` points at (`./plugins/cutmaster-ai`). It holds the manifest, `skills/`, `agents/`, `hooks/`, a README and the locked server release (`pyproject.toml`, `uv.lock`, `server.py`), about forty files. Everything except those four hand-written files is generated from the repository root by `scripts/gen_plugin_folder.py`; `tests/test_plugin_folder.py` and CI fail when it drifts.

### 5.1 Building the Plugin

After you change `skills/`, `agents/`, `hooks/` or `.claude-plugin/plugin.json`, regenerate and check the folder, then commit it:

```bash
python3 scripts/gen_plugin_folder.py           # rewrite plugins/cutmaster-ai/
python3 scripts/gen_plugin_folder.py --check   # exit 1 when it differs (CI runs this)
```

To build a ZIP of the same folder:

```bash
# Full plugin with MCP server + skills
bash scripts/build-plugin.sh

# Skills-only (no MCP server, no hooks: useful for sharing with a team)
bash scripts/build-plugin.sh --skills-only

# Choose the output directory
bash scripts/build-plugin.sh --output ~/Desktop
```

The script writes `cutmaster-ai-plugin-v<version>.zip` (the version comes from `pyproject.toml`) and runs `claude plugin validate --profile directory` on it when the `claude` CLI is installed. Run `bash scripts/build-plugin.sh --help` for what the current build contains.

The server release the plugin starts is the `cutmaster-ai[...]==X` pin in `plugins/cutmaster-ai/pyproject.toml`, with `uv.lock` beside it. `python scripts/bump_version.py X` moves the pin, the manifest version and the lock together (the lock needs X on PyPI: release first, or pass `--no-lock` and run `uv lock` in the folder afterwards).

### 5.2 Installing the Plugin

From this repository's marketplace:

```bash
claude plugin marketplace add CelaviiHQ/cutmaster-ai
claude plugin install cutmaster-ai@cutmaster-ai
```

`claude plugin install` takes marketplace plugins only. A locally built ZIP loads for one session with:

```bash
claude --plugin-dir ./cutmaster-ai-plugin-v<version>.zip
```

Once installed, skills are namespaced slash commands:

```
/cutmaster-ai:deliver
/cutmaster-ai:grade-log
/cutmaster-ai:cut
...
```

### 5.3 Testing Locally

During development, test the plugin without building a ZIP:

```bash
claude --plugin-dir ./plugins/cutmaster-ai
claude plugin validate --profile directory --strict ./plugins/cutmaster-ai
```

This loads the generated folder, the same one a marketplace install copies. `claude --plugin-dir .` also works from a checkout: it loads the repository's own `.claude-plugin/plugin.json` and the dev `.mcp.json`, which is not what users get.

---

## 6. Auto-Start with LaunchAgent (macOS)

The LaunchAgent starts the CutMaster AI MCP server automatically when you log in, so it's always available when DaVinci Resolve is open.

### Automatic Setup

```bash
bash scripts/setup.sh --launchagent
```

### Manual Setup

1. **Copy the plist template:**

```bash
cp scripts/launchd/ai.cutmaster.mcp.plist ~/Library/LaunchAgents/
```

2. **Edit the plist** to set your actual paths:

```bash
nano ~/Library/LaunchAgents/ai.cutmaster.mcp.plist
```

Replace the placeholder paths with your actual install location. The template uses `__VENV_PYTHON__` and `__PROJECT_DIR__` as placeholders.

3. **Load the LaunchAgent:**

```bash
launchctl load ~/Library/LaunchAgents/ai.cutmaster.mcp.plist
```

4. **Verify it's running:**

```bash
launchctl list | grep cutmaster
```

### Managing the LaunchAgent

```bash
# Start
launchctl load ~/Library/LaunchAgents/ai.cutmaster.mcp.plist

# Stop
launchctl unload ~/Library/LaunchAgents/ai.cutmaster.mcp.plist

# Check status
launchctl list | grep cutmaster

# View logs
cat /tmp/cutmaster-ai-mcp.out.log
cat /tmp/cutmaster-ai-mcp.err.log

# Remove completely
launchctl unload ~/Library/LaunchAgents/ai.cutmaster.mcp.plist
rm ~/Library/LaunchAgents/ai.cutmaster.mcp.plist
```

---

## 7. Creating a Distributable Package

To share CutMaster AI with others (e.g. team members, clients), create a distributable archive:

```bash
bash scripts/package.sh
```

This creates `cutmaster-ai-v<version>.zip` containing the source, the skills, agents and hooks, the installer and setup scripts, the LaunchAgent template and the documentation. Read `scripts/package.sh` for the exact list.

The recipient can then:

```bash
unzip cutmaster-ai-v<version>.zip
cd cutmaster-ai
bash scripts/setup.sh
```

### What's NOT included (and shouldn't be)

- `.env` (contains your API keys)
- `.venv/` (virtual environment — recreated on install)
- `__pycache__/` (Python cache)
- `.git/` (git history)

---

## 8. Verification & Testing

After setup, verify everything works:

### Check Resolve Connection

```bash
cd cutmaster-ai
source .venv/bin/activate
python -c "
import sys; sys.path.insert(0, 'src')
from cutmaster_ai.resolve import get_resolve
r = get_resolve()
print(f'Connected: {r.GetProductName()} {r.GetVersionString()}')
"
```

Expected output: `Connected: DaVinci Resolve Studio 21.x.x.x` (or whichever Studio build you run).

If it does not connect, run `cutmaster-ai doctor`: it shows which of Resolve running, the scripting module, the External scripting preference and the Python version is wrong, and the fix for each.

### Check MCP Server Starts

```bash
source .venv/bin/activate
python -m cutmaster_ai
# Should start without errors. Ctrl+C to stop.
```

### Run the Test Suite

```bash
source .venv/bin/activate
pytest tests -q -m 'not live'
# No Resolve needed; the 'live' tests need a running Studio and are skipped
```

### Test in Claude Desktop

Open Claude Desktop, start a new conversation, and try:

> "Use the cutmaster_get_version tool to check the Resolve connection"

You should see the tool being called and returning the Resolve version.

### Test in Claude Code

```bash
cd cutmaster-ai
claude
```

Then type:

```
> /grade-log
> Use cutmaster_get_version to check the connection
```

---

## 9. Troubleshooting

### "MCP tools not showing up in Claude Desktop"

1. Verify the config file exists and is valid JSON:
   ```bash
   cat ~/Library/Application\ Support/Claude/claude_desktop_config.json | python3 -m json.tool
   ```
2. Check the Python path is correct — it must be the **absolute** path to the venv Python:
   ```bash
   ls -la /path/to/cutmaster-ai/.venv/bin/python3
   ```
3. Restart Claude Desktop completely (Cmd+Q, not just close window)
4. Check Claude Desktop's developer console for errors

### "scriptapp returned None" or "Resolve not found"

Run `cutmaster-ai doctor` first; it names the failing check. The usual causes:

- You're running the free edition of DaVinci Resolve. Studio is required; the free edition is untested.
- External scripting is not enabled. Go to Preferences > System > General > External scripting: **Local**, save, restart Resolve.
- Resolve is not running. The server starts Resolve if it is not running, but only if it can find the application.
- Another process holds the scripting port. A clash with other software that uses Blackmagic's fuscript port range has been reported.
- Resolve's scripting module is not found. CutMaster searches the standard locations itself. As a manual fallback, set Blackmagic's three variables (the exact paths for each OS are in the README in Resolve's `Developer/Scripting` folder):
  `RESOLVE_SCRIPT_API` (the `Developer/Scripting` folder), `RESOLVE_SCRIPT_LIB` (the `fusionscript` library) and `PYTHONPATH` (add `$RESOLVE_SCRIPT_API/Modules/`). Resolve 21.1 and later need none of them for their built-in Python.

### "Module not found" errors

```bash
cd cutmaster-ai
source .venv/bin/activate
pip install -e ".[dev]"
```

### "Permission denied" for LaunchAgent

```bash
chmod 644 ~/Library/LaunchAgents/ai.cutmaster.mcp.plist
```

### Skills not appearing in Claude Code

- Make sure you're running Claude Code **from inside the project directory**:
  ```bash
  cd cutmaster-ai
  claude
  ```
- Or install globally: `bash scripts/setup.sh --global`

### AI tools not working

- Set your Gemini API key:
  ```bash
  cp .env.example .env
  # Edit .env and add: GEMINI_API_KEY=your-key-here
  ```
- Install AI dependencies:
  ```bash
  pip install -e ".[ai]"
  ```

### "cutmaster_execute_python is missing" or "code execution is disabled"

`CUTMASTER_DISABLE_CODE_EXECUTION` is set to a true value. The Claude Code plugin sets it on purpose; see section 5. For a server you registered yourself, remove it from the server's `env` block and restart the client.

### Fewer tools than expected

The default `slim` surface lists every tool. If a client shows a short list with `cutmaster_search_tools`, the server is on the `search` surface (`CUTMASTER_SURFACE=search`, which `install.py` writes for clients that load every tool up front). `CUTMASTER_TOOLSETS` and `CUTMASTER_SAFE_MODE=readonly` also hide tools. `cutmaster-ai doctor` prints the active surface; see [tool-surface.md](tool-surface.md).
