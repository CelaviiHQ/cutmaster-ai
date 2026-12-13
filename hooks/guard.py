#!/usr/bin/env python3
"""PreToolUse guard for CutMaster AI (stdlib only). A tripwire, not a sandbox.

Reads the hook event from stdin and dispatches on tool_name:
  * Read/Edit/Write/MultiEdit/NotebookEdit on a .env file -> exit 2 (blocks)
  * a Bash command that names a .env file            -> exit 2 (blocks)
  * a destructive cutmaster tool                    -> permission prompt ("ask")
  * a tool that runs or installs code               -> permission prompt with an excerpt
  * anything else, or any internal error            -> no output, exit 0

`guard.py --post-format` is the PostToolUse ruff formatter for dev sessions.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _runtime import CODE_EXECUTION_SWITCH, decision, load_event, normalise_tool  # noqa: E402

_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "destructive_tools.json")
_FILE_TOOLS = {"Read", "Edit", "Write", "MultiEdit", "NotebookEdit"}
# The `search` surface (CUTMASTER_SURFACE=search) calls most tools through these three proxies,
# so the hook sees the proxy's name; the real tool is in tool_input["name"].
_RUN_TOOLS = {"cutmaster_run_read", "cutmaster_run_write", "cutmaster_run_destructive"}
_ENV_OK = {".env.example", ".env.sample"}
# A .env path as a shell word: `.env`, `dir/.env`, `.env.local`.
_ENV_WORD = re.compile(r"(?:^|[\s/'\"=<>|;&(])(\.env(?:\.[\w-]+)?)(?=$|[\s'\";|&)<>])")


def _lists() -> tuple[set, set]:
    try:
        with open(_LIST, encoding="utf-8") as f:
            data = json.load(f)
        return set(data.get("destructive", [])), set(data.get("writes_code", []))
    except (OSError, ValueError):
        return set(), set()


def _is_env_file(path: str) -> bool:
    base = os.path.basename(path)
    return (base == ".env" or base.startswith(".env.")) and base not in _ENV_OK


def _args_line(args: dict, limit: int = 160) -> str:
    parts = [f"{k}={v!r}" for k, v in list(args.items())[:3]]
    return ", ".join(parts)[:limit]


def pre(event: dict) -> int:
    name = event.get("tool_name", "")
    args = event.get("tool_input") or {}
    if not isinstance(args, dict):
        args = {}

    if name in _FILE_TOOLS:
        path = args.get("file_path") or args.get("notebook_path") or args.get("path") or ""
        if isinstance(path, str) and _is_env_file(path):
            print(
                f"BLOCKED: {os.path.basename(path)} holds API keys; open it yourself, not through Claude.",
                file=sys.stderr,
            )
            return 2
        return 0

    if name == "Bash":
        hits = [m for m in _ENV_WORD.findall(str(args.get("command") or "")) if m not in _ENV_OK]
        if hits:
            print(
                f"BLOCKED: this command names {hits[0]}, which holds API keys; run it yourself.",
                file=sys.stderr,
            )
            return 2
        return 0

    tool = normalise_tool(name)
    if tool is None:
        return 0
    destructive, writes_code = _lists()
    via = ""
    always_ask = False
    if tool in _RUN_TOOLS:
        # Judge the target, not the proxy.  cutmaster_run_destructive asks every time, whether or
        # not the target is in the list: the server only lets a destructive tool through it.
        target = args.get("name")
        inner = args.get("arguments")
        args = inner if isinstance(inner, dict) else {}
        always_ask = tool == "cutmaster_run_destructive"
        via = f" (through {tool})"
        if isinstance(target, str) and target:
            tool = target if target.startswith("cutmaster_") else f"cutmaster_{target}"
    if tool in writes_code:
        if tool in ("cutmaster_execute_python", "cutmaster_execute_lua"):
            code = str(args.get("code") or args.get("script") or "")
            reason = (
                f"{tool}{via} runs this code inside DaVinci Resolve (set {CODE_EXECUTION_SWITCH}=1 "
                f"to disable it): {code[:400]}"
            )
        else:
            reason = (
                f"{tool}{via} writes code Resolve will run later: {_args_line(args)} "
                f"(set {CODE_EXECUTION_SWITCH}=1 to disable)"
            )
        print(decision("ask", reason))
    elif tool in destructive or always_ask:
        print(
            decision(
                "ask",
                f"{tool}{via} is destructive and cannot be undone in Resolve: {_args_line(args)}",
            )
        )
    return 0


def post_format(event: dict) -> int:
    args = event.get("tool_input") or {}
    path = args.get("file_path") if isinstance(args, dict) else None
    ruff = shutil.which("ruff")
    if isinstance(path, str) and path.endswith(".py") and os.path.isfile(path) and ruff:
        subprocess.run([ruff, "format", "--quiet", path], capture_output=True)
        out = subprocess.run(
            [ruff, "check", "--fix", "--quiet", path], capture_output=True, text=True
        )
        if out.stdout.strip():
            print(out.stdout.strip()[-800:], file=sys.stderr)
    return 0


def main(argv: list[str]) -> int:
    try:
        event = load_event()
        return post_format(event) if "--post-format" in argv else pre(event)
    except Exception:  # a hook bug must never block the user
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
