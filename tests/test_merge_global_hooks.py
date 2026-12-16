"""`setup.sh --global` hooks merge: existing hooks survive, a second run changes nothing (L0-S-002)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "merge_global_hooks.py"


def merge(settings, dest):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--settings", str(settings), "--dest", str(dest)],
        capture_output=True,
        text=True,
        timeout=30,
    )


def commands(cfg):
    return [h["command"] for es in cfg["hooks"].values() for e in es for h in e["hooks"]]


def test_merges_into_existing_hooks_and_is_idempotent(tmp_path):
    settings = tmp_path / "settings.json"
    mine = {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo mine"}]}
    settings.write_text(
        json.dumps({"model": "x", "hooks": {"PreToolUse": [mine], "Stop": [{"hooks": []}]}})
    )
    dest = tmp_path / "stable"
    first = merge(settings, dest)
    assert first.returncode == 0, first.stderr
    cfg = json.loads(settings.read_text())
    assert cfg["model"] == "x" and "Stop" in cfg["hooks"]
    assert (tmp_path / "settings.json.backup").exists()
    # the user's own Bash entry kept, ours added to it
    bash = [e for e in cfg["hooks"]["PreToolUse"] if e["matcher"] == "Bash"]
    assert len(bash) == 1 and len(bash[0]["hooks"]) == 2
    assert "PostToolUse" in cfg["hooks"]
    after_first = settings.read_text()

    second = merge(settings, dest)
    assert second.returncode == 0 and "already merged" in second.stdout
    assert settings.read_text() == after_first


def test_commands_name_the_copied_guard_not_the_plugin_variable(tmp_path):
    settings = tmp_path / "settings.json"
    dest = tmp_path / "stable"
    assert merge(settings, dest).returncode == 0
    cfg = json.loads(settings.read_text())
    cmds = commands(cfg)
    assert cmds and all("CLAUDE_PLUGIN_ROOT" not in c for c in cmds)
    assert all(str(dest.resolve() / "guard.py") in c for c in cmds)
    for name in ("guard.py", "_runtime.py", "_frames.py", "_media.py", "destructive_tools.json"):
        assert (dest / name).is_file(), name
    assert not (dest / "hooks.json").exists()


def test_the_copied_guard_runs_from_its_new_home(tmp_path):
    settings = tmp_path / "settings.json"
    dest = tmp_path / "stable"
    merge(settings, dest)
    event = {
        "hook_event_name": "PreToolUse",
        "tool_name": "mcp__cutmaster-ai__cutmaster_delete_timelines",
        "tool_input": {"names": ["A"]},
    }
    r = subprocess.run(
        [sys.executable, str(dest / "guard.py"), "--no-env-guard"],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"] == "ask"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "not a JSON object"),
        (json.dumps({"hooks": []}), "not an object"),
        (json.dumps({"hooks": {"PreToolUse": "x"}}), "not a list"),
    ],
)
def test_unusable_settings_are_left_alone_and_the_error_is_shown(tmp_path, content, message):
    settings = tmp_path / "settings.json"
    settings.write_text(content)
    r = merge(settings, tmp_path / "stable")
    assert r.returncode == 1 and message in r.stderr
    assert settings.read_text() == content
    assert not (tmp_path / "settings.json.backup").exists()
