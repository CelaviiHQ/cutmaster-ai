"""L0-S-008: ``cutmaster-ai <group> <command> --json``, generated from the registry.

The in-process tests run against the real server object, with Resolve unreachable (the suite's
offline guard).  The switches that act at start-up (safe mode ``readonly``, the code-execution
switch, toolsets) are tested in child processes, started the way a shell starts the command.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import cutmaster_ai
from cutmaster_ai import cli, surface
from cutmaster_ai.config import mcp
from cutmaster_ai.safety import destructive as d

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "hooks" / "guard.py"


def commands():
    return asyncio.run(cli.load_commands(mcp))


def by_tool(name):
    return next(c for c in commands() if c.tool == name)


def invoke(capsys, *argv):
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def invoke_json(capsys, *argv):
    code, out, _ = invoke(capsys, *argv, "--json")
    return code, json.loads(out)


def child(*argv, env=None):
    full = {k: v for k, v in os.environ.items() if not k.startswith("CUTMASTER_")}
    full.update({"CUTMASTER_OFFLINE": "1", "CUTMASTER_SURFACE": "full"})
    full.update(env or {})
    r = subprocess.run(
        [sys.executable, "-m", "cutmaster_ai", *argv],
        capture_output=True,
        text=True,
        timeout=120,
        env=full,
        cwd=ROOT,
    )
    return r.returncode, r.stdout, r.stderr


# --- the table is the registry -------------------------------------------------


def test_every_listed_tool_is_one_command_in_one_group():
    cmds = commands()
    tools = asyncio.run(mcp.list_tools(run_middleware=False))
    assert {c.tool for c in cmds} == {t.name for t in tools} - surface.META_TOOLS
    assert len({(c.group, c.name) for c in cmds}) == len(cmds)
    assert len({c.name for c in cmds}) == len(cmds), "a command name is unique across groups"
    assert {c.group for c in cmds} <= {*surface.DOMAINS, surface.OTHER_DOMAIN}
    for c in cmds:
        assert c.tool == "cutmaster_" + c.name.replace("-", "_")
        assert c.group == surface.domain_of(c.tool)


def test_every_command_builds_a_parser_and_no_flag_is_ambiguous():
    reserved = {"--json", "--args-json", "--help"}
    for c in commands():
        parser = cli.command_parser(c)
        flags = [o for a in parser._actions for o in a.option_strings]
        assert len(flags) == len(set(flags)), c.tool
        for key in c.schema.get("properties", {}):
            assert cli.flag_of(key) in flags, (c.tool, key)
            assert cli.flag_of(key) not in reserved, (c.tool, key)


@pytest.mark.parametrize(
    "prop, want",
    [
        ({"type": "string"}, ("string", None)),
        ({"type": "integer"}, ("integer", None)),
        ({"type": "boolean"}, ("boolean", None)),
        ({"type": "string", "enum": ["a", "b"]}, ("string", ["a", "b"])),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, ("integer", None)),
        ({"anyOf": [{"type": "number"}, {"type": "integer"}]}, ("number", None)),
        ({"anyOf": [{"type": "array", "items": {}}, {"type": "null"}]}, ("json", None)),
        ({"anyOf": [{"type": "object"}, {"type": "string"}]}, ("json", None)),
        ({"type": "array", "items": {"type": "string"}}, ("json", None)),
        ({}, ("json", None)),
    ],
)
def test_param_kind(prop, want):
    assert cli.param_kind(prop) == want


def test_the_groups_the_hook_knows_are_the_toolsets():
    text = (ROOT / "hooks" / "guard.py").read_text()
    line = next(ln for ln in text.splitlines() if ln.startswith("_CLI_GROUPS"))
    assert line.split('"')[1].split("|") == [*surface.DOMAINS, surface.OTHER_DOMAIN]


# --- running -------------------------------------------------------------------


def test_a_command_returns_the_tools_result_as_json(capsys):
    code, body = invoke_json(capsys, "system", "search-api", "--query", "Timeline.GetName")
    assert code == 0 and body["ok"] is True
    assert body["tool"] == "cutmaster_search_api" and body["command"] == "system search-api"
    assert body["result"]["query"] == "Timeline.GetName"  # a JSON result arrives parsed


def test_without_json_the_result_is_printed_as_the_tool_returns_it(capsys):
    code, out, err = invoke(capsys, "system", "search-api", "--query", "Timeline.GetName")
    assert code == 0 and err == ""
    assert json.loads(out)["query"] == "Timeline.GetName"


def test_args_json_and_flags_merge_and_flags_win(capsys):
    code, body = invoke_json(
        capsys,
        "system",
        "search-api",
        "--args-json",
        '{"query": "Nope", "limit": 1}',
        "--query",
        "GetName",
    )
    assert code == 0 and body["result"]["query"] == "GetName"
    assert body["result"]["shown"] <= 1


def test_args_json_reads_stdin(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"query": "Timeline.GetName"}'))
    code, body = invoke_json(capsys, "system", "search-api", "--args-json", "-")
    assert code == 0 and body["result"]["query"] == "Timeline.GetName"


def test_underscores_and_the_full_tool_name_are_accepted(capsys):
    code, body = invoke_json(capsys, "system", "search_api", "--query", "GetName")
    assert code == 0 and body["tool"] == "cutmaster_search_api"
    code, body = invoke_json(capsys, "system", "cutmaster_search_api", "--query", "GetName")
    assert code == 0


@pytest.mark.parametrize(
    "argv, fragment",
    [
        (("system", "search-api"), "--query"),  # missing required
        (("system", "search-api", "--query", "x", "--limit", "many"), "invalid int"),
        (("system", "search-api", "--args-json", '{"nope": 1, "query": "x"}'), "no parameter nope"),
        (("system", "search-api", "--args-json", "[1]"), "JSON object"),
        (("system", "search-api", "--args-json", "{bad"), "not valid JSON"),
    ],
)
def test_bad_arguments_are_usage_errors(capsys, argv, fragment):
    code, body = invoke_json(capsys, *argv)
    assert code == 2 and body["ok"] is False
    assert body["error"]["code"] == "USAGE" and fragment in body["error"]["message"]


def test_unknown_group_and_command_are_usage_errors_with_a_hint(capsys):
    code, body = invoke_json(capsys, "timelin", "list-timelines")
    assert code == 2 and "Did you mean: timeline" in body["error"]["message"]
    code, body = invoke_json(capsys, "timeline", "list-timelinez")
    assert code == 2 and "list-timelines" in body["error"]["message"]
    code, body = invoke_json(capsys, "color", "list-timelines")  # right command, wrong group
    assert code == 2 and "group 'timeline'" in body["error"]["message"]


def test_plain_errors_go_to_stderr_not_stdout(capsys):
    code, out, err = invoke(capsys, "timeline", "list-timelinez")
    assert code == 2 and out == "" and err.startswith("USAGE:")


def test_a_tool_that_prints_does_not_corrupt_stdout(capsys, monkeypatch):
    monkeypatch.setattr(cli, "_invoke", lambda server, cmd, args: _noisy())
    code, out, err = invoke(capsys, "system", "search-api", "--query", "x", "--json")
    assert code == 0 and json.loads(out)["result"] == "done"
    assert "noise from a tool" in err


async def _noisy():
    from fastmcp.tools.base import ToolResult

    print("noise from a tool")
    return ToolResult(content="done")


def test_a_typed_failure_is_a_json_body_and_its_exit_code(capsys):
    code, body = invoke_json(capsys, "project", "get-current-project")
    assert body["ok"] is False and body["tool"] == "cutmaster_get_current_project"
    err = body["error"]
    assert err["code"] == "RESOLVE_NOT_RUNNING" and err["category"] == "not_connected"
    assert code == cli.EXIT_BY_CATEGORY["not_connected"] == 3
    assert err["message"] and err["remediation"]


@pytest.mark.parametrize(
    "exc, code, exit_code",
    [
        ("AddressNotFound", "ADDRESS_NOT_FOUND", 4),
        ("ResolveVersionTooOld", "VERSION_TOO_OLD", 5),
        ("ResolveBusy", "RESOLVE_BUSY", 6),
        ("DestructiveBlocked", "DESTRUCTIVE_BLOCKED", 7),
        ("WriteNotApplied", "WRITE_NOT_APPLIED", 1),
    ],
)
def test_error_body_maps_each_category(exc, code, exit_code):
    from cutmaster_ai import errors

    err = getattr(errors, exc)("it failed")
    body, got = cli.error_body(err)
    assert body["code"] == code and got == exit_code
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = err  # a ToolError raised `from` the typed error keeps its type
    assert cli.error_body(wrapped)[1] == exit_code


def test_a_tool_error_with_only_text_still_gets_its_code():
    from fastmcp.exceptions import ToolError

    body, code = cli.error_body(ToolError("PROJECT_NOT_OPEN: no project\nOpen one."))
    assert body["code"] == "PROJECT_NOT_OPEN" and body["category"] == "not_connected"
    assert body["message"] == "no project" and body["remediation"] == "Open one."
    assert code == 3


# --- find and describe ---------------------------------------------------------


def test_tools_finds_a_command_from_plain_words(capsys):
    code, body = invoke_json(capsys, "tools", "delete", "a", "render", "job", "--limit", "5")
    assert code == 0
    lines = [m["command"] for m in body["matches"]]
    assert "deliver delete-render-job" in lines
    row = next(m for m in body["matches"] if m["command"] == "deliver delete-render-job")
    assert row["safety"] == "destructive" and row["tool"] == "cutmaster_delete_render_job"


def test_tools_is_the_same_ranking_as_cutmaster_search_tools(capsys):
    from cutmaster_ai.tools import catalog

    idx = catalog.ToolIndex(asyncio.run(mcp.list_tools(run_middleware=False)))
    want = [idx.tools[i].name for i in idx.search("change the render output to H.265", 8)]
    _, body = invoke_json(capsys, "tools", "change", "the", "render", "output", "to", "H.265")
    assert [m["tool"] for m in body["matches"]] == want


def test_tools_filters_and_validates(capsys):
    _, body = invoke_json(capsys, "tools", "marker", "--group", "timeline", "--safety", "read")
    assert body["matches"] and all(m["safety"] == "read" for m in body["matches"])
    assert all(m["command"].startswith("timeline ") for m in body["matches"])
    code, body = invoke_json(capsys, "tools", "marker", "--safety", "loud")
    assert code == 2
    code, body = invoke_json(capsys, "tools", "marker", "--group", "nope")
    assert code == 2


def test_tools_without_words_lists_groups_and_a_group_lists_commands(capsys):
    code, body = invoke_json(capsys, "tools")
    assert code == 0 and {g["group"] for g in body["groups"]} <= {*surface.DOMAINS, "other"}
    code, body = invoke_json(capsys, "tools", "--group", "audio")
    assert body["matches"] and all(m["command"].startswith("audio ") for m in body["matches"])


def test_group_help_and_command_help(capsys):
    code, body = invoke_json(capsys, "deliver", "--help")
    assert code == 0 and body["group"] == "deliver"
    assert any(c["command"] == "deliver start-render" for c in body["commands"])
    code, body = invoke_json(capsys, "deliver", "delete-render-job", "--help")
    assert code == 0 and body["safety"] == "destructive"
    names = {p["name"]: p for p in body["parameters"]}
    assert names["job_id"]["flag"] == "--job-id" and names["job_id"]["required"] is True
    assert "confirm_token" in names  # a registry tool takes the token in safe mode confirm
    code, out, _ = invoke(capsys, "deliver", "delete-render-job", "--help")
    assert code == 0 and "--job-id" in out and "[destructive]" in out


def test_describe_matches_help(capsys):
    _, a = invoke_json(capsys, "describe", "deliver", "delete-render-job")
    _, b = invoke_json(capsys, "deliver", "delete-render-job", "--help")
    assert a == b
    _, c = invoke_json(capsys, "describe", "delete-render-job")
    assert c == a
    code, _ = invoke_json(capsys, "describe", "nothing-like-it")
    assert code == 2


def test_boolean_flags_take_no_form_and_json_flags_take_json():
    cmd = by_tool("cutmaster_add_timeline_markers")
    ns = cli.command_parser(cmd).parse_args(["--markers", '[{"frame": 1}]'])
    assert ns.markers == [{"frame": 1}]
    bool_cmd = next(
        c
        for c in commands()
        if any(cli.param_kind(p)[0] == "boolean" for p in c.schema.get("properties", {}).values())
    )
    key = next(
        k for k, p in bool_cmd.schema["properties"].items() if cli.param_kind(p)[0] == "boolean"
    )
    parser = cli.command_parser(bool_cmd)
    assert getattr(parser.parse_args([f"--no-{key.replace('_', '-')}"]), key) is False
    assert getattr(parser.parse_args([cli.flag_of(key)]), key) is True
    assert not hasattr(parser.parse_args([]), key)  # omitted: the server applies its own default


# --- safety is the server's -----------------------------------------------------

TARGET = (
    "cutmaster_delete_all_render_jobs"  # high risk, confirm required, needs no Resolve to be gated
)


@pytest.fixture
def confirm_mode(monkeypatch, tmp_path):
    mw = next(m for m in mcp.middleware if isinstance(m, d.SafetyMiddleware))
    monkeypatch.setenv("CUTMASTER_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setattr(mw, "audit", d.AuditLog(tmp_path / "audit.jsonl"))
    monkeypatch.setattr(mw, "tokens", d.TokenStore())
    monkeypatch.setattr(mw, "_auto_archive", False)
    monkeypatch.setattr(mw, "mode", "confirm")
    return mw


def test_confirm_mode_refuses_then_a_second_process_redeems_the_token(
    confirm_mode, capsys, tmp_path
):
    cmd = by_tool(TARGET)
    argv = [cmd.group, cmd.name, "--json"]
    code, body = invoke_json(capsys, cmd.group, cmd.name)
    assert code == 7 and body["error"]["code"] == "CONFIRMATION_REQUIRED"
    token = body["error"]["confirm_token"]
    assert token and (tmp_path / cli.TOKEN_FILE).stat().st_mode & 0o777 == 0o600

    # main() installs a fresh file-backed store each call, which is what a new process does.
    code, body = invoke_json(capsys, cmd.group, cmd.name, "--confirm-token", token)
    assert body["error"]["code"] != "CONFIRMATION_REQUIRED", "the gate let it through"
    assert code == 3  # past the gate the tool needs Resolve, which the suite does not have

    code, body = invoke_json(capsys, cmd.group, cmd.name, "--confirm-token", token)  # single use
    assert code == 7 and "invalid or expired" in body["error"]["message"]
    assert argv  # the same words a shell would use


def test_a_token_is_bound_to_the_arguments(confirm_mode, capsys):
    cmd = by_tool("cutmaster_delete_timelines")
    code, body = invoke_json(capsys, cmd.group, cmd.name, "--names", '["A"]')
    assert code == 7
    token = body["error"]["confirm_token"]
    code, body = invoke_json(
        capsys, cmd.group, cmd.name, "--names", '["B"]', "--confirm-token", token
    )
    assert code == 7 and body["error"]["code"] == "CONFIRMATION_REQUIRED"


def test_file_token_store_expires_and_survives_a_new_instance(tmp_path):
    clock = {"now": 1000.0}
    cls = cli._file_token_store()
    path = tmp_path / "t.json"
    a = cls(path, ttl=10)
    a._clock = lambda: clock["now"]
    token = a.mint(("tool", "fp", "p", "t"))
    b = cls(path, ttl=10)
    b._clock = a._clock
    assert b.redeem(token, ("tool", "fp", "p", "t")) is True
    assert b.redeem(token, ("tool", "fp", "p", "t")) is False
    stale = a.mint(("x",))
    clock["now"] += 11
    assert b.redeem(stale, ("x",)) is False


def test_readonly_safe_mode_hides_every_write_command():
    code, out, _ = child("deliver", "--help", "--json", env={"CUTMASTER_SAFE_MODE": "readonly"})
    assert code == 0
    rows = json.loads(out)["commands"]
    assert rows and {r["safety"] for r in rows} == {"read"}
    # --help never runs the command; it only says whether the command exists
    code, out, _ = child(
        "deliver", "start-render", "--help", "--json", env={"CUTMASTER_SAFE_MODE": "readonly"}
    )
    assert code == 2 and json.loads(out)["error"]["code"] == "USAGE"
    code, out, _ = child("deliver", "start-render", "--help", "--json")
    assert code == 0


def test_the_code_execution_switch_hides_code_tools():
    code, out, _ = child("system", "execute-python", "--help", "--json")
    assert code == 0 and json.loads(out)["safety"] == "destructive"
    switch = {"CUTMASTER_DISABLE_CODE_EXECUTION": "1"}
    code, out, _ = child("system", "execute-python", "--help", "--json", env=switch)
    assert code == 2 and json.loads(out)["error"]["code"] == "USAGE"
    code, out, _ = child("tools", "run python code", "--json", env=switch)
    assert "execute-python" not in out


def test_toolsets_narrow_the_groups():
    code, out, _ = child("tools", "--json", env={"CUTMASTER_TOOLSETS": "audio"})
    assert {g["group"] for g in json.loads(out)["groups"]} == {"audio"}


# --- dispatch --------------------------------------------------------------------


def test_main_hands_cli_words_to_the_cli_and_leaves_the_rest(monkeypatch):
    started = []
    monkeypatch.setattr(mcp, "run", lambda *a, **k: started.append(1))
    monkeypatch.setattr(sys, "argv", ["cutmaster-ai", "tools", "render"])
    with pytest.raises(SystemExit) as exc:
        cutmaster_ai.main()
    assert exc.value.code == 0 and started == []
    monkeypatch.setattr(sys, "argv", ["cutmaster-ai"])
    cutmaster_ai.main()
    assert started == [1], "no argument still starts the stdio server"


def test_doctor_and_version_are_still_handled_before_the_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cutmaster-ai", "--version"])
    cutmaster_ai.main()
    assert capsys.readouterr().out.strip() == cutmaster_ai.__version__
    seen = []
    import cutmaster_ai.doctor as doctor

    monkeypatch.setattr(doctor, "main", lambda a: seen.append(a) or 0)
    monkeypatch.setattr(sys, "argv", ["cutmaster-ai", "doctor", "--json"])
    with pytest.raises(SystemExit):
        cutmaster_ai.main()
    assert seen == [["--json"]]


def test_the_transcribe_command_is_untouched():
    scripts = (ROOT / "pyproject.toml").read_text()
    assert 'cutmaster-ai = "cutmaster_ai:main"' in scripts
    assert 'cutmaster-ai-transcribe = "cutmaster_ai.cutmaster.stt.cli:main"' in scripts


def test_end_to_end_as_a_shell_runs_it():
    code, out, err = child("tools", "delete", "render", "job", "--json")
    assert code == 0 and err.strip() == ""
    assert "deliver delete-render-job" in [m["command"] for m in json.loads(out)["matches"]]
    code, out, _ = child("system", "search-api", "--query", "Timeline.GetName", "--json")
    assert code == 0 and json.loads(out)["result"]["count"] >= 1


# --- the PreToolUse guard parses the command ---------------------------------------


def guard(command):
    event = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    r = subprocess.run(
        [sys.executable, str(GUARD), "--no-env-guard"],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"] if r.stdout.strip() else None


@pytest.mark.parametrize(
    "command",
    [
        "cutmaster-ai deliver delete-render-job --job-id A --json",
        "uvx cutmaster-ai timeline delete-clips --json",
        "cd /tmp && cutmaster-ai deliver delete-all-render-jobs",
        "python -m cutmaster_ai media delete-bins --json",
        "cutmaster-ai system execute-python --code 'print(1)'",
    ],
)
def test_guard_asks_for_a_destructive_or_code_command(command):
    out = guard(command)
    assert out and out["permissionDecision"] == "ask"
    assert "cutmaster-ai" in out["permissionDecisionReason"]


@pytest.mark.parametrize(
    "command",
    [
        "cutmaster-ai timeline list-timelines --json",
        "cutmaster-ai tools delete render job",
        "cutmaster-ai deliver start-render --json",
        "cutmaster-ai-transcribe a.wav",
        "echo cutmaster-ai-deliver delete-render-job",
        "cutmaster-ai doctor",
    ],
)
def test_guard_is_quiet_for_reads_writes_and_other_commands(command):
    assert guard(command) is None


def test_guard_names_every_destructive_command_in_the_hook_list():
    names = json.loads((ROOT / "hooks" / "destructive_tools.json").read_text())["destructive"]
    by_name = {c.tool: c for c in commands()}
    for tool in names:
        if tool not in by_name:
            continue
        c = by_name[tool]
        assert guard(f"cutmaster-ai {c.group} {c.name}"), tool


def test_main_leaves_the_process_as_it_found_it(capsys, monkeypatch):
    import logging

    monkeypatch.delenv("CUTMASTER_MCP_ERRORS", raising=False)
    mw = next(m for m in mcp.middleware if isinstance(m, d.SafetyMiddleware))
    tokens, handlers, level = (
        mw.tokens,
        list(logging.getLogger().handlers),
        logging.getLogger().level,
    )
    assert cli.main(["tools", "render", "--json"]) == 0
    capsys.readouterr()
    assert "CUTMASTER_MCP_ERRORS" not in os.environ
    assert mw.tokens is tokens
    assert logging.getLogger().handlers == handlers and logging.getLogger().level == level
