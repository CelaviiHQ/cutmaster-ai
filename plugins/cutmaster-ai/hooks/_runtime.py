"""Shared runtime for the Claude Code hook scripts (stdlib only).

Claude Code delivers the hook event as JSON on stdin. A hook bug must never
block a user, so every read tolerates empty or malformed input.
"""

from __future__ import annotations

import json
import re
import sys

# Quoted in hook reasons, README and the privacy page. Defined and honoured by
# tools/scripting.py (ruling 1); the hook only quotes it.
CODE_EXECUTION_SWITCH = "CUTMASTER_DISABLE_CODE_EXECUTION"

_PLUGIN_RE = re.compile(r"^mcp__plugin_.*?cutmaster.*?__(cutmaster_\w+)$")
_USER_RE = re.compile(r"^mcp__.*?cutmaster.*?__(cutmaster_\w+)$")


def load_event() -> dict:
    """Return the stdin event, or {} if stdin is empty, malformed or not an object."""
    try:
        raw = sys.stdin.read()
        event = json.loads(raw) if raw.strip() else {}
    except (OSError, ValueError):
        return {}
    return event if isinstance(event, dict) else {}


def normalise_tool(tool_name: str) -> str | None:
    """Map mcp__cutmaster-ai__X and mcp__plugin_*_cutmaster*__X to X; else None."""
    if not isinstance(tool_name, str):
        return None
    m = _PLUGIN_RE.match(tool_name) or _USER_RE.match(tool_name)
    return m.group(1) if m else None


def decision(kind: str, reason: str) -> str:
    """The PreToolUse permission-decision JSON for kind 'ask' or 'deny'."""
    assert kind in ("ask", "deny")
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": kind,
                "permissionDecisionReason": reason,
            }
        }
    )
