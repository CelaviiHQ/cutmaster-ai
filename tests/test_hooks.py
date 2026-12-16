"""Hook scripts, run the way Claude Code runs them: event JSON on stdin (L10-F-007)."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "hooks" / "guard.py"
HOOKS_JSON = ROOT / "hooks" / "hooks.json"
SETTINGS = ROOT / ".claude" / "settings.json"
LIST = json.loads((ROOT / "hooks" / "destructive_tools.json").read_text())
P = "mcp__cutmaster-ai__"
PLUGIN_P = "mcp__plugin_cutmaster-ai_cutmaster-ai__"


def run(event, *args, stdin=None):
    text = stdin if stdin is not None else json.dumps(event)
    r = subprocess.run(
        [sys.executable, str(GUARD), *args], input=text, capture_output=True, text=True, timeout=30
    )
    return r.returncode, r.stdout, r.stderr


def pre(tool, **tool_input):
    return {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}


@pytest.mark.parametrize("path", [".env", "/x/.env", "/x/.env.local", "/x/.env.production"])
@pytest.mark.parametrize("tool", ["Read", "Edit", "Write", "MultiEdit"])
def test_env_blocked(tool, path):
    code, out, err = run(pre(tool, file_path=path))
    assert code == 2 and "BLOCKED" in err and out == ""


def test_env_notebook_path_blocked():
    assert run(pre("NotebookEdit", notebook_path="/x/.env"))[0] == 2


@pytest.mark.parametrize(
    "path", ["/x/.env.example", "/x/.env.sample", "src/x.py", "/x/environment.md"]
)
def test_env_allowed(path):
    assert run(pre("Edit", file_path=path)) == (0, "", "")


@pytest.mark.parametrize(
    "command", ["cat .env", "grep KEY /x/.env | head", "source ./.env.local", "cp .env /tmp/e"]
)
def test_env_bash_blocked(command):
    code, out, err = run(pre("Bash", command=command))
    assert code == 2 and "BLOCKED" in err and out == ""


@pytest.mark.parametrize(
    "command", ["cat .env.example", "ls src", "echo $HOME.environment", "cat docs/env.md"]
)
def test_env_bash_allowed(command):
    assert run(pre("Bash", command=command)) == (0, "", "")


def test_destructive_asks():
    code, out, _ = run(pre(P + "cutmaster_delete_timelines", names=["A"]))
    hso = json.loads(out)["hookSpecificOutput"]
    assert code == 0 and hso["hookEventName"] == "PreToolUse" and hso["permissionDecision"] == "ask"
    assert (
        "cutmaster_delete_timelines" in hso["permissionDecisionReason"]
        and "'A'" in hso["permissionDecisionReason"]
    )


def test_plugin_prefixed_name_asks():
    code, out, _ = run(pre(PLUGIN_P + "cutmaster_delete_clips"))
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_read_only_silent():
    assert run(pre(P + "cutmaster_list_clips")) == (0, "", "")


def test_execute_python_shows_code_excerpt():
    code, out, _ = run(pre(P + "cutmaster_execute_python", code="print(1)\n" + "x" * 600))
    reason = json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]
    assert "print(1)" in reason and "CUTMASTER_DISABLE_CODE_EXECUTION" in reason
    assert "x" * 400 not in reason  # excerpt is capped at 400 chars


def test_execute_lua_uses_script_arg():
    _, out, _ = run(pre(P + "cutmaster_execute_lua", script="comp:Lock()"))
    assert "comp:Lock()" in out


def test_install_fuse_asks_writes_code():
    _, out, _ = run(pre(P + "cutmaster_install_fuse", source_path="/a/b.fuse"))
    assert "writes code Resolve will run" in out


@pytest.mark.parametrize("stdin", ["", "   ", "not json", "[1,2]", "null", '{"tool_name": 5}'])
def test_bad_input_fails_open(stdin):
    assert run(None, stdin=stdin) == (0, "", "")


def test_other_tools_ignored():
    assert run(pre("Bash", command="rm -rf /")) == (0, "", "")


def test_runtime_normalise():
    sys.path.insert(0, str(ROOT / "hooks"))
    from _runtime import normalise_tool

    assert normalise_tool(P + "cutmaster_x") == "cutmaster_x"
    assert normalise_tool(PLUGIN_P + "cutmaster_x") == "cutmaster_x"
    assert normalise_tool("mcp__other__thing") is None
    assert normalise_tool("Edit") is None


# --- configuration -------------------------------------------------------------


def _commands(cfg):
    for entries in cfg["hooks"].values():
        for e in entries:
            for h in e["hooks"]:
                yield h["command"]


def test_hooks_json_shape_and_no_stale_variable():
    cfg = json.loads(HOOKS_JSON.read_text())
    assert {"PreToolUse", "PostToolUse"} <= set(cfg["hooks"])
    cmds = list(_commands(cfg))
    assert cmds and all("CLAUDE_TOOL_INPUT" not in c for c in cmds)
    # the quoted form, and the shipped plugin leaves the dotenv guard to dev sessions
    assert all('"${CLAUDE_PLUGIN_ROOT}/hooks/guard.py" --no-env-guard' in c for c in cmds)
    assert (ROOT / "hooks" / "guard.py").is_file()


def test_settings_uses_same_guard_and_no_stale_pretool_variable():
    cfg = json.loads(SETTINGS.read_text())
    pre_cmds = [h["command"] for e in cfg["hooks"]["PreToolUse"] for h in e["hooks"]]
    assert pre_cmds and all("hooks/guard.py" in c for c in pre_cmds)
    assert all("CLAUDE_TOOL_INPUT" not in c for c in pre_cmds)


def _mcp_matchers(cfg, event):
    return {e["matcher"] for e in cfg["hooks"][event] if "cutmaster" in e["matcher"]}


@pytest.mark.parametrize("event", ["PreToolUse", "PostToolUse"])
def test_same_mcp_matcher_in_both(event):
    a = _mcp_matchers(json.loads(HOOKS_JSON.read_text()), event)
    b = _mcp_matchers(json.loads(SETTINGS.read_text()), event)
    assert a and a == b
    for m in a:
        assert re.search(m, P + "cutmaster_delete_clips") and re.search(
            m, PLUGIN_P + "cutmaster_delete_clips"
        )


def test_shipped_hooks_cover_bash_and_image_reads():
    cfg = json.loads(HOOKS_JSON.read_text())["hooks"]
    assert "Bash" in {e["matcher"] for e in cfg["PreToolUse"]}
    assert "Read" in {e["matcher"] for e in cfg["PostToolUse"]}


def test_destructive_names_are_live_tools():
    src = "".join(p.read_text() for p in (ROOT / "src" / "cutmaster_ai").rglob("*.py"))
    live = set(re.findall(r"def (cutmaster_\w+)\(", src))
    for n in LIST["destructive"] + LIST["writes_code"]:
        assert n in live, f"{n} is not a defined tool"
    assert len(LIST["destructive"]) == len(set(LIST["destructive"]))
