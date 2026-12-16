# CutMaster AI for Claude Code

Control DaVinci Resolve Studio from Claude Code. The plugin starts the CutMaster AI MCP server and adds skills for common jobs (assembly, conform, grade, review, deliver and more), specialist agents (colorist, editor, conform, delivery, sound, VFX, producer and two read-only reviewers) and safety hooks.

## Install

```
/plugin install cutmaster-ai --marketplace CelaviiHQ/cutmaster-ai
```

## Requirements

- **DaVinci Resolve Studio** 21.x, running, with Preferences > System > General > External scripting set to **Local** (restart Resolve after changing it). The free edition cannot be scripted.
- **Python 3.11 or later installed on your machine.** The plugin starts its server with `uv run --frozen --no-python-downloads`, so it uses the Python you already have and never downloads one. macOS ships an older Python: install a current one first (for example `brew install python@3.12`).
- **[uv](https://docs.astral.sh/uv/)** on your `PATH` (`brew install uv`, or the installer on the uv site).

Run `cutmaster-ai doctor` (from `pip install cutmaster-ai`) for a read-only diagnosis if Resolve will not connect.

## What the plugin starts

The server comes from this folder's `pyproject.toml` and `uv.lock`: one dependency, `cutmaster-ai`, pinned to an exact release, installed from PyPI wheels the lock lists. `server.py` is the whole launcher. Nothing else is downloaded or built, and the plugin does not read your project files unless you ask Claude to work on them.

## Safety

- Every tool declares read-only, write or destructive. The hook in `hooks/guard.py` asks before destructive tools, before a Bash command that would write, move or delete source media, and before a grade is written when no frame has been looked at. It is a tripwire, not a sandbox.
- **Code execution is off.** The tools that run Python or Lua inside Resolve and install Fuses, DCTLs and scripts are hidden. The plugin setting "Disable code execution" (default 1) turns them back on when set to 0; every call then asks first.
- Source media is never modified. Cuts build into a new timeline.

## What leaves your machine

No telemetry. Data goes out only when you add a key and use a feature that needs it:

- `GEMINI_API_KEY` (optional): the AI vision tools send one frame, or timeline metadata, to Google Gemini.
- `DEEPGRAM_API_KEY` (optional): cutting from chat sends the timeline's dialogue audio to Deepgram for transcription, after showing the cost.
- Starting the server downloads its locked packages from `pypi.org` and `files.pythonhosted.org` the first time.

Full list: [Privacy](https://github.com/CelaviiHQ/cutmaster-ai/blob/main/docs/PRIVACY.md).

## More

Source, issues and documentation: https://github.com/CelaviiHQ/cutmaster-ai. Licence: MIT.

This folder is generated from the repository: edit `skills/`, `agents/` and `hooks/` there and run `python3 scripts/gen_plugin_folder.py`. Only this README, `pyproject.toml`, `uv.lock` and `server.py` are edited by hand.
