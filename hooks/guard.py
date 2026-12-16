#!/usr/bin/env python3
"""Claude Code hook guard for CutMaster AI (stdlib only). A tripwire, not a sandbox.

Reads the hook event from stdin and dispatches on the event and the tool name.

PreToolUse
  * Read/Edit/Write/MultiEdit/NotebookEdit on a dotenv file -> exit 2 (blocks)   [dev sessions]
  * a Bash command that names a dotenv file                 -> exit 2 (blocks)   [dev sessions]
  * a Bash command that would write, move or delete source media -> permission prompt
  * a destructive cutmaster tool                            -> permission prompt
  * a Bash `cutmaster-ai <group> <command>` that names one   -> permission prompt (the CLI)
  * a tool that runs or installs code                       -> permission prompt with an excerpt
  * a tool that writes a grade with no frame looked at      -> permission prompt (frame evidence)
  * anything else, or any internal error                    -> no output, exit 0
PostToolUse
  * a frame tool, or a Read of an image                     -> records frame evidence for the session

`--no-env-guard` leaves the dotenv checks out; the shipped plugin passes it, because that guard
protects this repository's own keys, not a user's project.  `--post-format` is the ruff
formatter for dev sessions.  The source-media and frame-evidence checks live in
`hooks/_media.py` and `hooks/_frames.py`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _frames  # noqa: E402
import _media  # noqa: E402
from _runtime import CODE_EXECUTION_SWITCH, decision, load_event, normalise_tool  # noqa: E402

_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "destructive_tools.json")
_FILE_TOOLS = {"Read", "Edit", "Write", "MultiEdit", "NotebookEdit"}
# The `search` surface (CUTMASTER_SURFACE=search) calls most tools through these three proxies,
# so the hook sees the proxy's name; the real tool is in tool_input["name"].
_RUN_TOOLS = {"cutmaster_run_read", "cutmaster_run_write", "cutmaster_run_destructive"}
_ENV_OK = {".env.example", ".env.sample"}
# A dotenv path as a shell word: `.env`, `dir/.env`, `.env.local`.
_ENV_WORD = re.compile(r"(?:^|[\s/'\"=<>|;&(])(\.env(?:\.[\w-]+)?)(?=$|[\s'\";|&)<>])")


def _lists() -> tuple[set, set, set]:
    try:
        with open(_LIST, encoding="utf-8") as f:
            data = json.load(f)
        return (
            set(data.get("destructive", [])),
            set(data.get("writes_code", [])),
            set(data.get("ungated", [])),
        )
    except (OSError, ValueError):
        return set(), set(), set()


def _is_env_file(path: str) -> bool:
    base = os.path.basename(path)
    return (base == ".env" or base.startswith(".env.")) and base not in _ENV_OK


def _args_line(args: dict, limit: int = 160) -> str:
    parts = [f"{k}={v!r}" for k, v in list(args.items())[:3]]
    return ", ".join(parts)[:limit]


def _target(tool: str, args: dict) -> tuple[str, dict, str, bool]:
    """Resolve a run-tool proxy to the tool it calls: (tool, arguments, ' (through X)', always_ask).

    ``cutmaster_run_destructive`` asks every time, whether or not the target is in the list: the
    server only lets a destructive-class tool through it.
    """
    if tool not in _RUN_TOOLS:
        return tool, args, "", False
    target = args.get("name")
    inner = args.get("arguments")
    args = inner if isinstance(inner, dict) else {}
    real = tool
    if isinstance(target, str) and target:
        real = target if target.startswith("cutmaster_") else f"cutmaster_{target}"
    return real, args, f" (through {tool})", tool == "cutmaster_run_destructive"


def _tool_args(event: dict) -> dict:
    args = event.get("tool_input") or {}
    return args if isinstance(args, dict) else {}


# `cutmaster-ai <group> <command>` (also `uvx cutmaster-ai ...`, `python -m cutmaster_ai ...`): the
# groups are `surface.DOMAINS` plus `other`; tests/test_cli.py keeps the two lists equal.
_CLI_GROUPS = "project|media|timeline|color|fusion|deliver|audio|ai|system|other"
_CLI_CALL = re.compile(rf"(?<![\w-])cutmaster[-_]ai\s+({_CLI_GROUPS})\s+([A-Za-z][\w-]*)")


def _cli_reason(command: str) -> str:
    """Why a `cutmaster-ai <group> <command>` in this Bash command needs a prompt, else ''.

    The command names the tool (`cutmaster_` plus the command with hyphens as underscores), so the
    same lists as for an MCP call apply.  Reads the text only: a tripwire, not a sandbox.
    """
    destructive, writes_code, _ = _lists()
    reasons = []
    for group, word in _CLI_CALL.findall(command):
        tool = "cutmaster_" + word.replace("-", "_")
        if tool in writes_code:
            reasons.append(
                f"`cutmaster-ai {group} {word}` runs or installs code Resolve will run "
                f"(set {CODE_EXECUTION_SWITCH}=1 to disable)"
            )
        elif tool in destructive:
            reasons.append(
                f"`cutmaster-ai {group} {word}` is destructive and cannot be undone in Resolve"
            )
    return "; ".join(reasons)


def _pre_bash(event: dict, args: dict, env_guard: bool) -> int:
    command = str(args.get("command") or "")
    if env_guard:
        hits = [m for m in _ENV_WORD.findall(command) if m not in _ENV_OK]
        if hits:
            print(
                f"BLOCKED: this command names {hits[0]}, which holds API keys; run it yourself.",
                file=sys.stderr,
            )
            return 2
    reasons = []
    cli = _cli_reason(command)
    if cli:
        reasons.append(cli + ".")
    targets = _media.endangered_targets(command, event.get("cwd") or None)
    if targets:
        reasons.append(
            "This command writes to, moves or deletes source media outside a scratch folder: "
            f"{', '.join(targets[:5])}. Source media is never modified unless you asked for "
            "this exact operation. This check reads the command text only; it is a tripwire, "
            "not a sandbox."
        )
    if reasons:
        print(decision("ask", " ".join(reasons)))
    return 0


def _frame_reason(tool: str, args: dict, session_id: str) -> str:
    if _frames.blind_grade() or not _frames.writes_grade(tool, args):
        return ""
    if _frames.is_bulk(tool, args):
        return (
            "it writes a grade across many clips and can overwrite hand-graded work "
            "(take cutmaster_grade_version_snapshot first so the old grade comes back)"
        )
    if not _frames.has_evidence(session_id):
        return (
            "it writes a grade and no frame has been captured or viewed in this session "
            "(use cutmaster_capture_frame or cutmaster_contact_sheet and look at the image first; "
            f"set {_frames.BLIND_SWITCH}=1 to turn this check off)"
        )
    return ""


def pre(event: dict, env_guard: bool = True) -> int:
    name = event.get("tool_name", "")
    args = _tool_args(event)

    if name in _FILE_TOOLS:
        path = args.get("file_path") or args.get("notebook_path") or args.get("path") or ""
        if env_guard and isinstance(path, str) and _is_env_file(path):
            print(
                f"BLOCKED: {os.path.basename(path)} holds API keys; open it yourself, not through Claude.",
                file=sys.stderr,
            )
            return 2
        return 0

    if name == "Bash":
        return _pre_bash(event, args, env_guard)

    tool = normalise_tool(name)
    if tool is None:
        return 0
    destructive, writes_code, ungated = _lists()
    tool, args, via, always_ask = _target(tool, args)
    frame = _frame_reason(tool, args, str(event.get("session_id") or ""))

    if tool in writes_code:
        if tool in ("cutmaster_execute_python", "cutmaster_execute_lua"):
            code = str(args.get("code") or args.get("script") or "")
            reason = (
                f"{tool}{via} runs this code inside DaVinci Resolve (set {CODE_EXECUTION_SWITCH}=1 "
                f"to disable it): {code[:400]}"
            )
        else:
            reason = f"{tool}{via} writes code Resolve will run later: {_args_line(args)}"
            if tool not in ungated:  # a DCTL install is not behind the switch
                reason += f" (set {CODE_EXECUTION_SWITCH}=1 to disable)"
    elif tool in destructive or always_ask:
        reason = f"{tool}{via} is destructive and cannot be undone in Resolve: {_args_line(args)}"
    elif frame:
        reason = f"{tool}{via}: {frame}"
        frame = ""
    else:
        return 0
    if frame:
        reason += f". Also, {frame}"
    print(decision("ask", reason))
    return 0


def post(event: dict) -> int:
    """PostToolUse: remember that a frame was produced in this session."""
    name = event.get("tool_name", "")
    args = _tool_args(event)
    tool = normalise_tool(name)
    if tool is not None:
        tool, args, _, _ = _target(tool, args)
    if _frames.is_evidence(tool, name, args):
        _frames.record(str(event.get("session_id") or ""), tool or name)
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
        if "--post-format" in argv:
            return post_format(event)
        if event.get("hook_event_name") == "PostToolUse":
            return post(event)
        return pre(event, env_guard="--no-env-guard" not in argv)
    except Exception:  # a hook bug must never block the user
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
