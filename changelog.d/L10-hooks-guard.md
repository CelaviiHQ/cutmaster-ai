### Fixed
- Claude Code hooks now read the event from stdin (the old hooks read `$CLAUDE_TOOL_INPUT`, which Claude Code does not set, and exited 1, which does not block). Destructive tools and code-writing tools (`execute_python`, `execute_lua`, `install_fuse`, `install_dctl`) now raise a permission prompt via `hooks/guard.py`; the destructive list is `hooks/destructive_tools.json` (41 tools, up from 13).
### Changed
- The shipped plugin no longer carries the `.env` guard or the ruff `PostToolUse` hook (dev-only; the `.env` guard stays in `.claude/settings.json`).
