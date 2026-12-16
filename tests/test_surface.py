"""L0-S-003 to L0-S-006: the tool surface (slim wire, short text, toolsets, search / describe / run).

The suite runs with ``CUTMASTER_SURFACE=full`` (``tests/conftest.py``) so every other test sees the
registry as registered.  The surfaces are tested here two ways: through ``apply_surface`` and an
extra ``SurfaceMiddleware`` on the real server, and in child processes started the way a client
starts the server (environment variables set before import).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client

import cutmaster_ai  # noqa: F401  (registers every tool)
from cutmaster_ai import doctor, surface
from cutmaster_ai.config import mcp
from cutmaster_ai.safety import destructive as d
from cutmaster_ai.tools import catalog

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "hooks" / "guard.py"
sys.path.insert(0, str(ROOT / "scripts"))

import install  # noqa: E402
import measure_tool_surface as mts  # noqa: E402


def registered():
    return list(asyncio.run(mcp.list_tools(run_middleware=False)))


def wire(tools):
    return [
        t.to_mcp_tool(name=t.name).model_dump(mode="json", exclude_none=True, by_alias=True)
        for t in tools
    ]


def size(tools):
    return len(json.dumps(wire(tools), separators=(",", ":"), ensure_ascii=False).encode())


@pytest.fixture(scope="module")
def tools():
    return registered()


# --- pure functions ----------------------------------------------------------


def test_slim_schema_drops_what_the_server_re_applies():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["a"],
        "properties": {
            "a": {"type": "string", "description": "The   thing.\n  Second line."},
            "b": {"type": "integer", "default": 0},
            "c": {"type": "boolean", "default": False},
            "d": {"type": "string", "default": ""},
            "e": {"type": "integer", "default": 1},
            "f": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            "g": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]},
            "h": {"type": "number", "default": 0.5},
        },
    }
    out = surface.slim_schema(schema)
    assert "additionalProperties" not in out and out["required"] == ["a"]
    p = out["properties"]
    assert p["a"]["description"] == "The thing. Second line."
    assert all("default" not in p[k] for k in "bcd")
    assert p["e"]["default"] == 1 and p["h"]["default"] == 0.5  # a real default stays
    assert p["f"] == {"type": "string"}  # null wrapper gone, optional still not required
    assert p["g"] == {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert schema["properties"]["b"]["default"] == 0  # the input is not changed


def test_short_param_cuts_at_a_word_and_marks_it():
    text = "Tracking direction. ``F`` forward, ``B`` backward or ``BI`` both, " + "word " * 30
    out = surface.short_param(text)
    assert len(out) <= surface.PARAM_CAP + 1 and out.endswith("…")
    assert "`F` forward" in out and "  " not in out
    assert surface.short_param("Frame offset.") == "Frame offset."


def test_short_description_is_the_first_paragraph_and_marks_the_risky():
    long = "Delete clips from the pool.\n\nDetail that only the describe tool serves.\nMore."
    assert (
        surface.short_description("cutmaster_get_clip_info", long) == "Delete clips from the pool."
    )
    assert surface.short_description("cutmaster_delete_clips", long).endswith("[destructive]")
    assert surface.short_description("cutmaster_execute_python", "Run code.").endswith(
        "[destructive, runs code]"
    )
    assert surface.short_description("cutmaster_not_a_known_verb_zz", "x.\n\ny") == "x."


def test_str_wrapper_detection():
    assert surface.is_str_wrapper(
        {
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "x-fastmcp-wrap-result": True,
        }
    )
    assert not surface.is_str_wrapper(None)
    assert not surface.is_str_wrapper({"type": "object", "properties": {"a": {"type": "string"}}})


def test_surface_environment_defaults_and_bad_values():
    assert surface.surface_mode({}) == "slim"
    assert surface.surface_mode({"CUTMASTER_SURFACE": " Search "}) == "search"
    assert surface.surface_mode({"CUTMASTER_SURFACE": "nope"}) == "slim"
    assert surface.env_problem({"CUTMASTER_SURFACE": "nope"})
    assert surface.env_problem({}) is None
    assert surface.toolsets({}) is None
    assert surface.toolsets({"CUTMASTER_TOOLSETS": "core, Color fusion,bogus"}) == (
        "core",
        "color",
        "fusion",
    )
    assert surface.toolsets({"CUTMASTER_TOOLSETS": "bogus"}) is None
    assert "unknown" in (surface.env_problem({"CUTMASTER_TOOLSETS": "core,bogus"}) or "")


# --- the real registry -------------------------------------------------------


def test_core_set_is_registered_and_small(tools):
    names = {t.name for t in tools}
    assert len(set(surface.CORE_TOOLS)) == len(surface.CORE_TOOLS)
    assert not set(surface.CORE_TOOLS) - names
    assert 20 <= len(surface.CORE_TOOLS) <= 40


def test_every_tool_belongs_to_a_domain(tools):
    other = sorted(t.name for t in tools if surface.domain_of(t.name) == surface.OTHER_DOMAIN)
    assert not other, f"add the module of these tools to surface.DOMAIN_MODULES: {other}"
    assert {surface.domain_of(t.name) for t in tools} <= set(surface.DOMAINS)


def _types(prop):
    found = set()
    if isinstance(prop.get("type"), str):
        found.add(prop["type"])
    for sub in prop.get("anyOf", []):
        found |= _types(sub)
    return found - {"null"}


def test_slim_keeps_every_name_argument_and_hint(tools):
    full = {t.name: t for t in tools}
    slim = {t.name: t for t in surface.apply_surface(tools, "slim")}
    assert set(slim) == {n for n in full if n not in surface.RUN_TOOLS}
    for name, s in slim.items():
        f = full[name]
        fp, sp = f.parameters.get("properties", {}), s.parameters.get("properties", {})
        assert list(sp) == list(fp), name
        assert s.parameters.get("required") == f.parameters.get("required"), name
        for key in fp:
            assert _types(sp[key]) == _types(fp[key]), (name, key)
        assert s.annotations == f.annotations, name
        want = {k: v for k, v in (f.meta or {}).items() if k != "fastmcp"}
        assert (s.meta or {}) == want, name


def test_slim_wire_has_none_of_what_layer_a_removes(tools):
    for t, w in zip(
        surface.apply_surface(tools, "slim"),
        wire(surface.apply_surface(tools, "slim")),
        strict=True,
    ):
        assert "title" not in w and "outputSchema" not in w, t.name
        assert "fastmcp" not in (w.get("_meta") or {}), t.name
        assert w["inputSchema"].get("additionalProperties") is not False, t.name
        for prop in w["inputSchema"].get("properties", {}).values():
            assert not any(o.get("type") == "null" for o in prop.get("anyOf", [])), t.name
            assert "default" not in prop or prop["default"] not in (None, "", 0, False), t.name
        assert "\n" not in w["description"] and len(w["description"]) <= 160, t.name


def test_slim_keeps_the_hint_that_asks_the_client_for_the_user(tools):
    by_name = {w["name"]: w for w in wire(surface.apply_surface(tools, "slim"))}
    assert by_name["cutmaster_delete_project"]["_meta"] == {
        "anthropic/requiresUserInteraction": True
    }


def test_image_tools_keep_their_content_and_no_output_schema(tools):
    full = {t.name: t for t in tools}
    for t in surface.apply_surface(tools, "slim"):
        assert (t.output_schema is None) == (
            full[t.name].output_schema is None or surface.is_str_wrapper(full[t.name].output_schema)
        )


def test_surfaces_shrink_as_designed(tools):
    sizes = {n: size(surface.apply_surface(tools, n)) for n in ("full", "slim", "search")}
    assert sizes["slim"] < sizes["full"] * 0.6
    assert sizes["search"] < sizes["slim"] * 0.1
    assert sizes["search"] < 20_000


def test_search_surface_lists_core_plus_catalogue_and_run_tools(tools):
    listed = {t.name for t in surface.apply_surface(tools, "search")}
    assert listed == set(surface.CORE_TOOLS) | surface.META_TOOLS


def test_slim_and_full_list_the_catalogue_but_only_search_lists_the_run_tools(tools):
    slim = {t.name for t in surface.apply_surface(tools, "slim")}
    assert slim >= surface.CATALOG_TOOLS and not surface.RUN_TOOLS & slim
    assert {t.name for t in surface.apply_surface(tools, "full")} >= surface.META_TOOLS


def test_the_measuring_script_reports_every_surface_and_the_budget_has_each():
    budget = json.loads((ROOT / "tests" / "surface_budget.json").read_text())
    assert set(budget["surfaces"]) >= {"slim", "search", "core"}
    for name in ("full", "slim", "search", "core"):
        m = mts.measure(name)
        assert m["tools"] > 0 and m["bytes"] > 0


# --- the middleware on the real server ----------------------------------------


@contextlib.contextmanager
def surface_as(mode):
    mw = surface.SurfaceMiddleware(mode)
    mcp.add_middleware(mw)
    try:
        yield mw
    finally:
        mcp.middleware.remove(mw)


def run(coro):
    return asyncio.run(coro)


def test_list_through_the_middleware_matches_apply_surface(tools):
    async def go(mode):
        with surface_as(mode):
            async with Client(mcp) as c:
                return await c.list_tools()

    slim = run(go("slim"))
    assert {t.name for t in slim} == {t.name for t in surface.apply_surface(tools, "slim")}
    assert all(t.outputSchema is None and t.title is None for t in slim)
    search = run(go("search"))
    assert {t.name for t in search} == set(surface.CORE_TOOLS) | surface.META_TOOLS


def test_a_str_tool_called_on_slim_answers_with_text_only():
    async def go(mode):
        with surface_as(mode):
            async with Client(mcp) as c:
                return await c.call_tool(
                    "cutmaster_describe_api", {"symbol": "TimelineItem.AddKeyframe"}
                )

    slim, full = run(go("slim")), run(go("full"))
    assert slim.content[0].text == full.content[0].text
    assert slim.structured_content is None and full.structured_content == {
        "result": full.content[0].text
    }


def test_describe_tool_serves_the_full_text_and_the_parameters(tools):
    async def go(name):
        async with Client(mcp) as c:
            return await c.call_tool(
                "cutmaster_describe_tool", {"name": name}, raise_on_error=False
            )

    r = run(go("set_render_format_and_codec"))
    text = r.content[0].text
    f = next(t for t in tools if t.name == "cutmaster_set_render_format_and_codec")
    assert "Safety: write" in text and "Domain: deliver" in text
    assert f.description.strip().splitlines()[0] in text
    assert "Parameters:" in text and "format_name (string, required)" in text
    bad = run(go("no_such_tool"))
    assert bad.is_error and "cutmaster_search_tools" in bad.content[0].text


def test_describe_tool_names_the_ledger_floor_and_traps_where_the_ledger_has_them(tools):
    t = next(t for t in tools if t.name == "cutmaster_copy_grades")
    text = catalog.describe_text(t)
    assert "rating high" in text and "TimelineItem.CopyGrades" in text


def test_search_finds_the_obvious_tool_and_filters():
    idx = catalog.ToolIndex(registered())
    names = [idx.tools[i].name for i in idx.search("delete a render job", 5)]
    assert "cutmaster_delete_render_job" in names
    reads = [idx.tools[i].name for i in idx.search("render job", 8, safety="read")]
    assert reads and all(
        idx.classes[idx.tools.index(next(t for t in idx.tools if t.name == n))] == "read"
        for n in reads
    )
    colour = idx.search("node", 8, domain="color")
    assert colour and all(idx.domains[i] == "color" for i in colour)
    assert not set(catalog.META_TOOLS) & {
        idx.tools[i].name for i in idx.search("search tools describe run", 25)
    }


def test_search_handles_a_codec_typed_with_a_dot():
    idx = catalog.ToolIndex(registered())
    names = [idx.tools[i].name for i in idx.search("change the render output to H.265 MP4", 8)]
    assert "cutmaster_set_render_format_and_codec" in names


# --- a call through a run tool is a direct call (E7) --------------------------


@pytest.fixture
def safety(monkeypatch, tmp_path):
    mw = next(m for m in mcp.middleware if isinstance(m, d.SafetyMiddleware))
    monkeypatch.setattr(mw, "audit", d.AuditLog(tmp_path / "audit.jsonl"))
    monkeypatch.setattr(mw, "tokens", d.TokenStore())
    monkeypatch.setattr(mw, "_auto_archive", False)
    return mw


async def _call(name, args, *, expect_error: bool | None = True):
    async with Client(mcp) as c:
        r = await c.call_tool(name, args, raise_on_error=False)
    assert expect_error is None or r.is_error is expect_error, r.content[0].text
    return r.content[0].text


def _token(text):
    return text.split("confirm_token='", 1)[1].split("'", 1)[0]


TARGET = (
    "cutmaster_delete_all_render_jobs"  # high risk, confirm required, needs no Resolve to be gated
)


def test_confirm_flow_is_the_same_direct_and_through_run_destructive(safety, monkeypatch):
    monkeypatch.setattr(safety, "mode", "confirm")
    direct = run(_call(TARGET, {}))
    proxied = run(_call("cutmaster_run_destructive", {"name": TARGET, "arguments": {}}))
    assert "confirmation required" in direct and "confirmation required" in proxied
    # the tool runner adds an "Error calling tool 'cutmaster_run_destructive': " prefix; the rest is the same
    assert proxied.endswith(direct.replace(_token(direct), _token(proxied)))
    # a token minted through the proxy redeems on a direct call, and the reverse: one binding
    after = run(_call(TARGET, {"confirm_token": _token(proxied)}, expect_error=None))
    assert "confirm_token" not in after and "confirmation" not in after  # the gate let it run
    again = run(
        _call(
            "cutmaster_run_destructive",
            {"name": TARGET, "arguments": {"confirm_token": _token(direct)}},
            expect_error=None,
        )
    )
    assert "confirm_token" not in again and "confirmation" not in again
    # single use, and a wrong token asks again
    reused = run(
        _call(
            "cutmaster_run_destructive",
            {"name": TARGET, "arguments": {"confirm_token": _token(direct)}},
        )
    )
    assert "invalid or expired confirm_token" in reused


def test_trap_acknowledgement_is_required_through_the_proxy_too(safety, monkeypatch):
    monkeypatch.setattr(safety, "mode", "confirm")
    direct = run(_call("cutmaster_copy_grades", {}))
    proxied = run(_call("cutmaster_run_destructive", {"name": "copy_grades", "arguments": {}}))
    assert "known Resolve trap" in direct and "known Resolve trap" in proxied


def test_readonly_safe_mode_blocks_a_registry_tool_through_the_proxy_too(safety, monkeypatch):
    monkeypatch.setattr(safety, "mode", "readonly")
    direct = run(_call(TARGET, {}))
    proxied = run(_call("cutmaster_run_destructive", {"name": TARGET, "arguments": {}}))
    assert "CUTMASTER_SAFE_MODE=readonly" in direct and "CUTMASTER_SAFE_MODE=readonly" in proxied


def test_the_audit_log_names_the_real_tool(safety, monkeypatch, tmp_path):
    monkeypatch.setattr(safety, "mode", "confirm")
    run(_call("cutmaster_run_destructive", {"name": TARGET, "arguments": {}}))
    rows = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert any(r["tool"] == TARGET and r["event"] == "pending_confirmation" for r in rows)


def test_critical_code_tool_asks_for_confirmation_through_the_proxy(safety, monkeypatch):
    monkeypatch.setattr(safety, "mode", "confirm")
    out = run(
        _call(
            "cutmaster_run_destructive", {"name": "execute_python", "arguments": {"code": "x = 1"}}
        )
    )
    assert "confirmation required" in out and "cutmaster_execute_python" in out


def test_each_run_tool_refuses_a_tool_of_another_class_and_an_unknown_name(safety):
    out = run(_call("cutmaster_run_read", {"name": TARGET}))
    assert "cutmaster_run_destructive" in out
    out = run(_call("cutmaster_run_write", {"name": "cutmaster_get_current_project"}))
    assert "cutmaster_run_read" in out
    out = run(_call("cutmaster_run_destructive", {"name": "cutmaster_set_clip_color"}))
    assert "cutmaster_run_write" in out
    assert "cutmaster_search_tools" in run(_call("cutmaster_run_read", {"name": "cutmaster_nope"}))
    assert "catalogue tool" in run(_call("cutmaster_run_read", {"name": "cutmaster_run_read"}))


def test_a_read_tool_runs_through_run_read_and_its_arguments_may_arrive_as_a_json_string():
    direct = run(
        _call("cutmaster_describe_api", {"symbol": "TimelineItem.AddKeyframe"}, expect_error=False)
    )
    via = run(
        _call(
            "cutmaster_run_read",
            {"name": "describe_api", "arguments": '{"symbol": "TimelineItem.AddKeyframe"}'},
            expect_error=False,
        )
    )
    assert via == direct


def test_run_destructive_asks_the_client_for_the_user_because_it_can_reach_critical_tools(tools):
    by = {t.name: t for t in tools}
    assert by["cutmaster_run_destructive"].meta == {"anthropic/requiresUserInteraction": True}
    assert not by["cutmaster_run_write"].meta and not by["cutmaster_run_read"].meta


def test_the_run_tools_carry_honest_hints(tools):
    by = {t.name: t.annotations for t in tools}
    assert by["cutmaster_run_read"].readOnlyHint is True
    assert (
        by["cutmaster_run_write"].readOnlyHint is False
        and by["cutmaster_run_write"].destructiveHint is False
    )
    assert by["cutmaster_run_destructive"].destructiveHint is True
    assert all(by[n].openWorldHint for n in surface.RUN_TOOLS)  # they can reach the cloud tools


# --- start-up: environment variables before import ----------------------------

CHILD = r"""
import asyncio, json, sys
import cutmaster_ai
from cutmaster_ai.config import mcp
from fastmcp import Client

async def main():
    out = {}
    async with Client(mcp) as c:
        tools = await c.list_tools()
        out["names"] = sorted(t.name for t in tools)
        out["with_output_schema"] = sum(1 for t in tools if t.outputSchema)
        out["with_title"] = sum(1 for t in tools if t.title)
        for label, name, args in json.loads(sys.argv[1]):
            r = await c.call_tool(name, args, raise_on_error=False)
            out[label] = [r.is_error, r.content[0].text[:300]]
    print("RESULT" + json.dumps(out))

asyncio.run(main())
"""


def child(tmp_path, env_extra, calls=()):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUTMASTER_")}
    env.update({"CUTMASTER_OFFLINE": "1", "CUTMASTER_AUDIT_LOG": str(tmp_path / "audit.jsonl")})
    env.update(env_extra)
    r = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(list(calls))],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=120,
    )
    line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT")), None)
    assert line, r.stdout[-500:] + r.stderr[-1500:]
    return json.loads(line[6:])


def test_started_with_no_environment_the_server_lists_the_slim_surface(tmp_path):
    out = child(tmp_path, {})
    assert "cutmaster_describe_tool" in out["names"] and "cutmaster_run_read" not in out["names"]
    assert out["with_output_schema"] == 0 and out["with_title"] == 0
    assert len(out["names"]) > 400


def test_started_on_the_search_surface_the_list_is_small_and_run_tools_work(tmp_path):
    out = child(
        tmp_path,
        {"CUTMASTER_SURFACE": "search"},
        [
            (
                "via",
                "cutmaster_run_read",
                {"name": "describe_api", "arguments": {"symbol": "TimelineItem.AddKeyframe"}},
            )
        ],
    )
    assert set(out["names"]) == set(surface.CORE_TOOLS) | surface.META_TOOLS
    assert out["via"][0] is False and "AddKeyframe" in out["via"][1]


def test_toolsets_hide_the_rest_for_the_life_of_the_process(tmp_path):
    out = child(
        tmp_path,
        {"CUTMASTER_TOOLSETS": "core,deliver"},
        [
            ("color", "cutmaster_set_cdl", {}),
            ("deliver", "cutmaster_run_read", {"name": "get_render_formats"}),
        ],
    )
    names = set(out["names"])
    assert set(surface.CORE_TOOLS) <= names and "cutmaster_get_render_formats" in names
    assert "cutmaster_set_cdl" not in names and "cutmaster_set_clip_color" not in names
    assert out["color"][0] is True and "Unknown tool" in out["color"][1]
    assert (
        "No available tool" not in out["deliver"][1]
    )  # the run tool found it and the call went on


def test_a_hidden_tool_cannot_be_reached_through_a_run_tool(tmp_path):
    out = child(
        tmp_path,
        {"CUTMASTER_SURFACE": "search", "CUTMASTER_SAFE_MODE": "readonly"},
        [
            ("write", "cutmaster_run_write", {"name": "set_clip_color", "arguments": {}}),
            ("destroy", "cutmaster_run_destructive", {"name": "delete_clips", "arguments": {}}),
        ],
    )
    assert (
        "cutmaster_run_write" not in out["names"]
        and "cutmaster_run_destructive" not in out["names"]
    )
    assert out["write"][0] and out["destroy"][0]


def test_the_code_execution_switch_holds_through_run_destructive(tmp_path):
    out = child(
        tmp_path,
        {"CUTMASTER_SURFACE": "search", "CUTMASTER_DISABLE_CODE_EXECUTION": "1"},
        [
            (
                "code",
                "cutmaster_run_destructive",
                {"name": "execute_python", "arguments": {"code": "1"}},
            )
        ],
    )
    assert out["code"][0] is True and "No available tool" in out["code"][1]


# --- what the PreToolUse hook sees ---------------------------------------------


def guard(tool, **tool_input):
    event = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}
    r = subprocess.run(
        [sys.executable, str(GUARD)],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"] if r.stdout.strip() else None


P = "mcp__cutmaster-ai__"
PLUGIN = "mcp__plugin_cutmaster-ai_cutmaster-ai__"


@pytest.mark.parametrize("prefix", [P, PLUGIN])
def test_run_destructive_asks_and_names_the_target(prefix):
    out = guard(
        prefix + "cutmaster_run_destructive",
        name="cutmaster_delete_clips",
        arguments={"clips": ["a"]},
    )
    assert out["permissionDecision"] == "ask"
    assert "cutmaster_delete_clips" in out["permissionDecisionReason"]
    assert "cutmaster_run_destructive" in out["permissionDecisionReason"]


def test_run_destructive_asks_even_for_a_target_the_seed_list_does_not_know():
    out = guard(P + "cutmaster_run_destructive", name="ripple_delete_silence", arguments={})
    assert (
        out["permissionDecision"] == "ask"
        and "cutmaster_ripple_delete_silence" in out["permissionDecisionReason"]
    )
    assert guard(P + "cutmaster_run_destructive")["permissionDecision"] == "ask"  # no target at all


def test_run_destructive_shows_the_code_the_way_a_direct_call_does():
    out = guard(
        P + "cutmaster_run_destructive", name="execute_python", arguments={"code": "print(42)"}
    )
    assert out["permissionDecision"] == "ask" and "print(42)" in out["permissionDecisionReason"]


def test_run_write_to_a_code_installing_tool_asks():
    out = guard(P + "cutmaster_run_write", name="install_fuse", arguments={"name": "x"})
    assert out["permissionDecision"] == "ask" and "writes code" in out["permissionDecisionReason"]


def test_run_read_and_run_write_of_ordinary_tools_do_not_ask():
    assert guard(P + "cutmaster_run_read", name="get_render_jobs", arguments={}) is None
    assert (
        guard(P + "cutmaster_run_write", name="set_clip_color", arguments={"color": "Blue"}) is None
    )
    assert guard(P + "cutmaster_run_read") is None


def test_the_hook_matcher_matches_the_run_tools():
    import re

    hooks = json.loads((ROOT / "hooks" / "hooks.json").read_text())["hooks"]["PreToolUse"]
    matcher = hooks[0]["matcher"]
    for prefix in (P, PLUGIN):
        for name in sorted(surface.RUN_TOOLS):
            assert re.search(matcher, prefix + name), (prefix, name)


def test_a_direct_destructive_call_still_asks():
    assert guard(P + "cutmaster_delete_clips", clips=["a"])["permissionDecision"] == "ask"


# --- installer and doctor ------------------------------------------------------


def test_installer_marks_clients_that_load_every_tool_and_nothing_on_the_rest():
    by_id = {c["id"]: c for c in install.MCP_CLIENTS}
    for cid in ("claude-desktop", "windsurf", "cline", "roo-code", "zed", "continue", "jetbrains"):
        assert by_id[cid]["surface"] == "search", cid
    for cid in ("claude-code", "cursor", "vscode"):
        assert "surface" not in by_id[cid], cid
    assert "env" not in install.build_server_entry("/py", "/dir")
    assert install.build_server_entry("/py", "/dir", "search")["env"] == {
        "CUTMASTER_SURFACE": "search"
    }
    zed = install.build_zed_entry("/py", "/dir", "search")["command"]["env"]
    assert zed["CUTMASTER_SURFACE"] == "search" and "PYTHONPATH" in zed
    assert "CUTMASTER_SURFACE" not in install.build_zed_entry("/py", "/dir")["command"]["env"]


def test_configure_client_writes_the_search_surface_unless_slim_is_asked(tmp_path):
    cfg = tmp_path / "claude_desktop_config.json"
    client = {
        **next(c for c in install.MCP_CLIENTS if c["id"] == "claude-desktop"),
        "get_path": lambda: cfg,
    }
    ok, _ = install.configure_client(client, "/py", dry_run=False)
    assert ok
    entry = json.loads(cfg.read_text())["mcpServers"]["cutmaster-ai"]
    assert entry["env"] == {"CUTMASTER_SURFACE": "search"}
    ok, _ = install.configure_client(client, "/py", dry_run=False, search_surface=False)
    assert ok
    assert "env" not in json.loads(cfg.read_text())["mcpServers"]["cutmaster-ai"]


def test_clients_that_defer_tools_stay_on_slim(tmp_path):
    for cid in ("claude-code", "cursor"):
        client = next((c for c in install.MCP_CLIENTS if c["id"] == cid), None)
        if client is not None:
            assert "surface" not in client, cid


class _Probes(doctor.Probes):
    def __init__(self, env):
        self._env = env

    def environ(self):
        return self._env

    def surface_size(self, mode, selected):
        return {"tools": 35, "bytes": 15728}


def test_doctor_reports_the_active_surface_and_its_size():
    (c,) = doctor._check_surface(_Probes({}), {})
    assert c.status == doctor.INFO and "slim (default)" in c.detail and "15,728 bytes" in c.detail
    (c,) = doctor._check_surface(
        _Probes({}), {"CUTMASTER_SURFACE": "search", "CUTMASTER_TOOLSETS": "core,color"}
    )
    assert "search (set)" in c.detail and "toolsets core, color" in c.detail
    rows = doctor._check_surface(_Probes({}), {"CUTMASTER_SURFACE": "nope"})
    assert rows[0].status == doctor.WARN and "nope" in rows[0].detail
    assert any(
        r.name == "tool surface advice"
        for r in doctor._check_surface(_Probes({}), {"CUTMASTER_SURFACE": "full"})
    )


def test_doctor_measures_the_real_surface():
    m = doctor.Probes().surface_size("search", None)
    assert m and 20 < m["tools"] < 60 and m["bytes"] < 30_000
