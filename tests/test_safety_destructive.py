"""L0-F-012/013/014/015: registry ratchets, safe mode, confirm tokens, audit log."""

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP

import cutmaster_ai  # noqa: F401
from cutmaster_ai.config import mcp as real_mcp
from cutmaster_ai.safety import classes as sc
from cutmaster_ai.safety import destructive as d
from cutmaster_ai.safety.annotations import tool_kwargs

FLOOR = Path(__file__).parent / "safety_registry_floor.json"


@pytest.fixture(scope="module")
def names():
    return [t.name for t in asyncio.run(real_mcp.list_tools())]


# --- drift and ratchets ----------------------------------------------------


def test_registry_keys_are_registered_or_planned(names):
    unknown = sorted(set(d.REGISTRY) - set(names) - d.PLANNED)
    assert not unknown, unknown


def test_planned_names_shrink(names):
    done = sorted(d.PLANNED & set(names))
    assert not done, f"now registered, remove from PLANNED: {done}"
    assert set(d.REGISTRY) >= d.PLANNED


def test_every_destructive_tool_is_in_the_registry(names):
    assert d.missing_from_registry(names) == []


def test_registry_entries_are_destructive_class():
    for n in d.REGISTRY:
        assert sc.class_of(n) == "destructive", n


def test_critical_tools_are_rated_critical():
    for n in sc.CRITICAL:
        assert d.REGISTRY[sc.PREFIX + n].rating == "critical", n


def test_code_exec_destructive_tools_do_not_snapshot():
    for n in ("execute_python", "execute_lua"):
        assert d.REGISTRY[sc.PREFIX + n].snapshot == "none"


def test_registry_never_weaker_than_floor():
    floor = json.loads(FLOOR.read_text())
    for name, f in floor.items():
        e = d.REGISTRY[name]
        assert d.RATINGS.index(e.rating) >= d.RATINGS.index(f["rating"]), name
        assert d.SNAPSHOTS.index(e.snapshot) >= d.SNAPSHOTS.index(f["snapshot"]), name
        assert e.confirm >= f["confirm"], name
        assert (e.trap is not None) >= (f["trap"] is not None), name


def test_register_cannot_weaken(monkeypatch):
    monkeypatch.setattr(d, "REGISTRY", dict(d.REGISTRY))
    with pytest.raises(ValueError, match="only grow stricter"):
        d.register_destructive("cutmaster_delete_project", rating="high", confirm=True)
    d.register_destructive(
        "cutmaster_delete_project", rating="critical", confirm=True, snapshot="project"
    )
    assert d.REGISTRY["cutmaster_delete_project"].snapshot == "project"


def test_register_new(monkeypatch):
    monkeypatch.setattr(d, "REGISTRY", dict(d.REGISTRY))
    e = d.register_destructive("brand_new", rating="high", preview=lambda a: ["x"])
    assert d.REGISTRY["cutmaster_brand_new"] is e


# --- middleware through an in-memory client --------------------------------


def make_server(mode, tmp_path, state=("p1", "t1"), **kw):
    s = FastMCP("t")
    calls = []

    for tool_name in (
        "cutmaster_get_version",
        "cutmaster_add_track",
        "cutmaster_delete_project",
        "cutmaster_copy_grades",
        "cutmaster_execute_python",
        "cutmaster_delete_render_job",
    ):

        def make(n):
            def fn(name: str = "", acknowledge_trap: bool = False) -> str:
                calls.append((n, name))
                if n == "cutmaster_delete_render_job":
                    raise RuntimeError("boom")
                return "ok"

            fn.__name__ = n
            return fn

        s.tool(make(tool_name), **tool_kwargs(tool_name))

    audit = d.AuditLog(tmp_path / "audit.jsonl")
    box = {"state": state}
    d.apply_startup_rules(s, mode, code_exec=kw.pop("code_exec", True))
    mw = d.SafetyMiddleware(mode, audit=audit, state=lambda: box["state"], **kw)
    s.add_middleware(mw)
    return s, mw, calls, audit, box


def rows(audit):
    return [json.loads(x) for x in audit.path.read_text().splitlines()]


async def call(s, name, args, ok=True):
    async with Client(s) as c:
        return await c.call_tool(name, args, raise_on_error=ok)


async def test_off_mode_passes_and_audits(tmp_path):
    s, _, calls, audit, _ = make_server("off", tmp_path)
    await call(s, "cutmaster_delete_project", {"name": "x"})
    assert calls == [("cutmaster_delete_project", "x")]
    assert [x["event"] for x in rows(audit)] == ["allowed"]
    assert stat.S_IMODE(os.stat(audit.path).st_mode) == 0o600


async def test_readonly_hides_all_non_read_tools(tmp_path):
    s, *_ = make_server("readonly", tmp_path)
    async with Client(s) as c:
        listed = {t.name for t in await c.list_tools()}
    assert listed == {"cutmaster_get_version"}


async def test_code_exec_switch_hides_tagged_tools(tmp_path):
    s, *_ = make_server("off", tmp_path, code_exec=False)
    async with Client(s) as c:
        listed = {t.name for t in await c.list_tools()}
    assert "cutmaster_execute_python" not in listed and "cutmaster_add_track" in listed


async def test_confirm_mints_redeems_once(tmp_path):
    s, _, calls, audit, _ = make_server("confirm", tmp_path)
    r = await call(s, "cutmaster_delete_project", {"name": "x"}, ok=False)
    assert r.is_error and "confirm_token" in r.content[0].text
    assert calls == []
    token = r.content[0].text.split("confirm_token='")[1].split("'")[0]
    r2 = await call(s, "cutmaster_delete_project", {"name": "x", "confirm_token": token})
    assert not r2.is_error and calls == [("cutmaster_delete_project", "x")]
    # replay is refused
    r3 = await call(s, "cutmaster_delete_project", {"name": "x", "confirm_token": token}, ok=False)
    assert r3.is_error and len(calls) == 1
    assert [x["event"] for x in rows(audit)] == [
        "pending_confirmation",
        "allowed",
        "pending_confirmation",
    ]


@pytest.mark.parametrize("spelling", ["confirm_token", "confirmToken", "confirm-token"])
async def test_every_token_spelling_redeems(tmp_path, spelling):
    s, _, calls, _, _ = make_server("confirm", tmp_path)
    r = await call(s, "cutmaster_delete_project", {"name": "x"}, ok=False)
    token = r.content[0].text.split("confirm_token='")[1].split("'")[0]
    r2 = await call(s, "cutmaster_delete_project", {"name": "x", spelling: token})
    assert not r2.is_error and len(calls) == 1


async def test_changed_arguments_project_or_timeline_refuse(tmp_path):
    s, _, calls, _, box = make_server("confirm", tmp_path)

    async def mint(args):
        r = await call(s, "cutmaster_delete_project", args, ok=False)
        return r.content[0].text.split("confirm_token='")[1].split("'")[0]

    t = await mint({"name": "x"})
    assert (
        await call(s, "cutmaster_delete_project", {"name": "y", "confirm_token": t}, ok=False)
    ).is_error
    t = await mint({"name": "x"})
    box["state"] = ("p2", "t1")
    assert (
        await call(s, "cutmaster_delete_project", {"name": "x", "confirm_token": t}, ok=False)
    ).is_error
    t = await mint({"name": "x"})
    box["state"] = ("p2", "t9")
    assert (
        await call(s, "cutmaster_delete_project", {"name": "x", "confirm_token": t}, ok=False)
    ).is_error
    assert calls == []


async def test_token_expires(tmp_path):
    now = [0.0]
    store = d.TokenStore(ttl=300, clock=lambda: now[0])
    s, _, calls, _, _ = make_server("confirm", tmp_path, tokens=store)
    r = await call(s, "cutmaster_delete_project", {"name": "x"}, ok=False)
    token = r.content[0].text.split("confirm_token='")[1].split("'")[0]
    now[0] = 301
    assert (
        await call(s, "cutmaster_delete_project", {"name": "x", "confirm_token": token}, ok=False)
    ).is_error
    assert calls == []


async def test_trap_needs_acknowledgement_then_confirm(tmp_path):
    s, _, calls, _, _ = make_server("confirm", tmp_path)
    r = await call(s, "cutmaster_copy_grades", {"name": "x"}, ok=False)
    assert r.is_error and "TimelineItem.CopyGrades" in r.content[0].text
    r = await call(s, "cutmaster_copy_grades", {"name": "x", "acknowledge_trap": True}, ok=False)
    assert "confirm_token" in r.content[0].text


async def test_non_confirm_registry_tool_runs_in_confirm_mode(tmp_path):
    s, _, calls, _, _ = make_server("confirm", tmp_path)
    await call(s, "cutmaster_delete_render_job", {"name": "z"}, ok=False)
    assert calls == [("cutmaster_delete_render_job", "z")]


async def test_exception_writes_failed_row(tmp_path):
    s, _, _, audit, _ = make_server("off", tmp_path)
    r = await call(s, "cutmaster_delete_render_job", {"name": "z"}, ok=False)
    assert r.is_error
    assert [x["event"] for x in rows(audit)] == ["allowed", "failed"]


async def test_unregistered_tool_is_not_gated_or_audited(tmp_path):
    s, _, calls, audit, _ = make_server("confirm", tmp_path)
    await call(s, "cutmaster_add_track", {"name": "a"})
    assert calls and not audit.path.exists()


async def test_auto_archive_runs_and_blocks_on_failure(tmp_path):
    seen = []
    s, _, calls, audit, _ = make_server(
        "off",
        tmp_path,
        auto_archive=True,
        archive=lambda e, n: seen.append(n) or {"archived": True},
    )
    await call(s, "cutmaster_copy_grades", {"name": "x"})
    assert seen == ["cutmaster_copy_grades"] and len(calls) == 1
    s, _, calls, audit, _ = make_server(
        "off",
        tmp_path / "b",
        auto_archive=True,
        archive=lambda e, n: {"archived": False, "reason": "no timeline"},
    )
    r = await call(s, "cutmaster_copy_grades", {"name": "x"}, ok=False)
    assert r.is_error and "archive failed" in r.content[0].text and calls == []
    # snapshot none: the archive hook is not called
    seen.clear()
    s, _, calls, _, _ = make_server(
        "off",
        tmp_path / "c",
        auto_archive=True,
        archive=lambda e, n: seen.append(n) or {"archived": True},
    )
    await call(s, "cutmaster_delete_project", {"name": "x"})
    assert seen == []


# --- audit log -------------------------------------------------------------


def test_audit_refuses_dotfile_and_non_log_paths(monkeypatch, tmp_path):
    for bad in (
        str(Path.home() / ".zshrc"),
        str(tmp_path / ".bashrc.log"),
        str(tmp_path / "x.sh"),
        "rel.jsonl",
    ):
        monkeypatch.setenv("CUTMASTER_AUDIT_LOG", bad)
        assert d.audit_path() == d.default_audit_path(), bad
    monkeypatch.setenv("CUTMASTER_AUDIT_LOG", str(tmp_path / "ok.jsonl"))
    assert d.audit_path() == tmp_path / "ok.jsonl"


def test_audit_redacts_secrets_and_truncates():
    out = d.redact({"api_key": "s", "code": "x" * 5000, "name": "n", "custom": "v"}, ("custom",))
    assert out["api_key"] == "[redacted]" and out["custom"] == "[redacted]" and out["name"] == "n"
    assert len(out["code"]) < 2100


def test_audit_write_failure_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    d.AuditLog(blocker / "sub" / "a.jsonl").write("allowed", "t")


def test_safe_mode_env(monkeypatch):
    monkeypatch.delenv("CUTMASTER_SAFE_MODE", raising=False)
    assert d.safe_mode() == "off"
    monkeypatch.setenv("CUTMASTER_SAFE_MODE", " ReadOnly ")
    assert d.safe_mode() == "readonly"
    monkeypatch.setenv("CUTMASTER_SAFE_MODE", "paranoid")
    with pytest.raises(ValueError):
        d.safe_mode()


def test_code_execution_env_fallback(monkeypatch):
    monkeypatch.delenv(d.CODE_EXEC_ENV, raising=False)
    assert d.code_execution_enabled() is True
    monkeypatch.setenv(d.CODE_EXEC_ENV, "1")
    assert d.code_execution_enabled() is False
