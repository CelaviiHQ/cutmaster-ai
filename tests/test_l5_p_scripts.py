"""L5-P-035..P-039: script plugins (install, list, read, remove, scaffold), offline."""

from __future__ import annotations

import json

import pytest

from cutmaster_ai.errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    WriteNotApplied,
)
from cutmaster_ai.tools import script_plugins as sp
from cutmaster_ai.tools import scripting

LUA = 'print("hi")\n'
PY = 'print("hi")\n'
NO_CHECKER = {"checker": "unavailable", "tool": None, "ok": None, "error": None, "line": None}


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


@pytest.fixture(autouse=True)
def scripts_dir(monkeypatch, tmp_path):
    d = tmp_path / "Scripts"
    d.mkdir()
    monkeypatch.setenv("CUTMASTER_SCRIPTS_DIR", str(d))
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)
    monkeypatch.setattr(sp, "check_lua_syntax", lambda s, timeout=15.0: dict(NO_CHECKER))
    monkeypatch.setattr(sp, "_python_runtime", lambda: None)
    return d


def src(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_install_from_file_content_and_list(tmp_path, scripts_dir):
    out = call(sp.cutmaster_install_script, "Utility", source_path=src(tmp_path, "a.lua", LUA))
    assert out["installed"] and out["lifecycle"] == "restart_resolve" and out["documented"] is True
    assert (scripts_dir / "Utility" / "a.lua").read_text() == LUA
    call(sp.cutmaster_install_script, "edit", name="b", content=PY, language="py")
    assert (scripts_dir / "Edit" / "b.py").read_text() == PY
    listed = call(sp.cutmaster_list_scripts)
    assert listed["count"] == 2
    assert {(s["category"], s["name"], s["language"]) for s in listed["scripts"]} == {
        ("Utility", "a", "lua"),
        ("Edit", "b", "python"),
    }
    assert call(sp.cutmaster_list_scripts, "Edit")["count"] == 1
    with pytest.raises(InvalidAddress):
        sp.cutmaster_list_scripts.__wrapped__("Nope")


def test_python_install_reports_the_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "_python_runtime", lambda: "bundled Python 3.14 (Resolve 21.1+)")
    out = call(sp.cutmaster_install_script, "Utility", name="p", content=PY, language="python")
    assert out["python_runtime"].startswith("bundled")
    lua = call(sp.cutmaster_install_script, "Utility", name="l", content=LUA, language="lua")
    assert "python_runtime" not in lua


def test_views_is_accepted_but_undocumented():
    out = call(sp.cutmaster_install_script, "Views", name="v", content=LUA, language="lua")
    assert out["documented"] is False


def test_overwrite_refused_then_replaced(tmp_path):
    f = src(tmp_path, "a.lua", LUA)
    call(sp.cutmaster_install_script, "Utility", source_path=f)
    with pytest.raises(WriteNotApplied, match="overwrite"):
        sp.cutmaster_install_script.__wrapped__("Utility", source_path=f)
    out = call(sp.cutmaster_install_script, "Utility", source_path=f, overwrite=True)
    assert out["overwritten"] is True


def test_exactly_one_source_and_required_name(tmp_path):
    f = src(tmp_path, "a.lua", LUA)
    for kwargs in (
        {},
        {"source_path": f, "content": LUA},
        {"content": LUA, "template": "scaffold", "name": "x"},
    ):
        with pytest.raises(InvalidAddress, match="exactly one"):
            sp.cutmaster_install_script.__wrapped__("Utility", **kwargs)
    with pytest.raises(InvalidAddress, match="name is required"):
        sp.cutmaster_install_script.__wrapped__("Utility", content=LUA, language="lua")
    with pytest.raises(InvalidAddress, match="language"):
        sp.cutmaster_install_script.__wrapped__("Utility", name="x", content=LUA)
    with pytest.raises(InvalidAddress, match=r"\.lua or \.py"):
        sp.cutmaster_install_script.__wrapped__("Utility", source_path=src(tmp_path, "a.sh", "x"))


def test_names_and_categories_cannot_escape(scripts_dir):
    for name in ("../x", "a/../../x", ".hidden", "/etc/x", "a:b"):
        with pytest.raises(InvalidAddress):
            sp.cutmaster_install_script.__wrapped__(
                "Utility", name=name, content=LUA, language="lua"
            )
    with pytest.raises(InvalidAddress):
        sp.cutmaster_install_script.__wrapped__("../Fuses", name="x", content=LUA, language="lua")
    assert list(scripts_dir.rglob("*.lua")) == []


def test_switch_refuses_install_but_not_list_or_read(monkeypatch, tmp_path):
    call(sp.cutmaster_install_script, "Utility", name="a", content=LUA, language="lua")
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    with pytest.raises(scripting.CodeExecutionDisabled):
        sp.cutmaster_install_script.__wrapped__("Utility", name="b", content=LUA, language="lua")
    assert call(sp.cutmaster_list_scripts)["count"] == 1
    assert sp.cutmaster_read_script("Utility", "a") == LUA


def test_syntax_errors_are_refused_before_anything_is_written(monkeypatch, scripts_dir):
    with pytest.raises(InvalidAddress, match="Python syntax error"):
        sp.cutmaster_install_script.__wrapped__(
            "Utility", name="bad", content="def (:\n", language="py"
        )
    bad = {"checker": "fuscript", "tool": "fuscript", "ok": False, "error": "line 1: boom"}
    monkeypatch.setattr(sp, "check_lua_syntax", lambda s, timeout=15.0: bad)
    with pytest.raises(InvalidAddress, match="Lua syntax error: line 1: boom"):
        sp.cutmaster_install_script.__wrapped__(
            "Utility", name="bad", content="local =", language="lua"
        )
    assert list(scripts_dir.rglob("bad*")) == []


def test_size_cap():
    with pytest.raises(InvalidAddress, match="larger"):
        sp.cutmaster_install_script.__wrapped__(
            "Utility", name="big", content="-- " + "x" * sp.MAX_BYTES, language="lua"
        )


def test_read_with_and_without_extension_and_ambiguity(scripts_dir):
    call(sp.cutmaster_install_script, "Utility", name="a", content=LUA, language="lua")
    call(sp.cutmaster_install_script, "Utility", name="only_py", content=PY, language="py")
    assert sp.cutmaster_read_script("Utility", "a") == LUA
    assert sp.cutmaster_read_script("utility", "a.lua") == LUA
    assert sp.cutmaster_read_script("Utility", "only_py") == PY
    call(sp.cutmaster_install_script, "Utility", name="a", content=PY, language="py")
    with pytest.raises(AmbiguousAddress):
        sp.cutmaster_read_script.__wrapped__("Utility", "a")
    assert sp.cutmaster_read_script("Utility", "a.py") == PY


def test_read_and_remove_cannot_escape(tmp_path, scripts_dir):
    outside = tmp_path / "secret.lua"
    outside.write_text("SECRET")
    (scripts_dir / "Utility").mkdir()
    for name in ("../secret", "../../secret.lua", str(outside), "/etc/passwd", "a/../../b"):
        for fn in (sp.cutmaster_read_script, sp.cutmaster_remove_script):
            with pytest.raises((InvalidAddress, AddressNotFound)):
                fn.__wrapped__("Utility", name)
    assert outside.exists()


def test_symlink_pointing_out_is_not_readable(tmp_path, scripts_dir):
    outside = tmp_path / "secret.lua"
    outside.write_text("SECRET")
    folder = scripts_dir / "Utility"
    folder.mkdir()
    (folder / "link.lua").symlink_to(outside)
    with pytest.raises(AddressNotFound):
        sp.cutmaster_read_script.__wrapped__("Utility", "link")


def test_remove(scripts_dir):
    call(sp.cutmaster_install_script, "Comp", name="r", content=LUA, language="lua")
    out = call(sp.cutmaster_remove_script, "Comp", "r")
    assert out["removed"] and out["lifecycle"] == "restart_resolve"
    assert not (scripts_dir / "Comp" / "r.lua").exists()
    with pytest.raises(AddressNotFound):
        sp.cutmaster_remove_script.__wrapped__("Comp", "r")


def test_scaffold_lua_and_python_render_and_compile(scripts_dir):
    call(sp.cutmaster_install_script, "Utility", name="My Tool", template="scaffold")
    lua = (scripts_dir / "Utility" / "My Tool.lua").read_text()
    assert "[My Tool]" in lua and "{{" not in lua
    assert "local function main()" in lua and "GetVersionString" in lua
    call(
        sp.cutmaster_install_script,
        "Utility",
        name="My Tool",
        template="scaffold",
        language="python",
    )
    py = (scripts_dir / "Utility" / "My Tool.py").read_text()
    compile(py, "scaffold.py", "exec")
    # the guard obtains `resolve` only when it is missing, and nothing outside the stdlib is imported
    assert 'if "resolve" not in globals() or not hasattr(resolve, "GetVersion")' in py
    assert "import DaVinciResolveScript as dvr_script" in py
    assert "{{" not in py and "[My Tool]" in py
    imports = [ln for ln in py.splitlines() if ln.strip().startswith(("import ", "from "))]
    assert imports == ["    import DaVinciResolveScript as dvr_script"]  # nothing else


@pytest.mark.parametrize("name", ['a"b', "a'b", "x\\y", "a\nb", "a{b"])
def test_scaffold_names_cannot_inject_code(name):
    with pytest.raises(InvalidAddress):
        sp.cutmaster_install_script.__wrapped__("Utility", name=name, template="scaffold")


def test_scaffold_unknown_template():
    with pytest.raises(InvalidAddress, match="template"):
        sp.cutmaster_install_script.__wrapped__("Utility", name="x", template="media_rules")


def test_scaffold_python_runs_with_resolve_in_globals():
    """Run the rendered Python scaffold against a fake ``resolve`` (the in-Resolve case)."""
    text = sp._read_template("scaffold", "python", "Demo").decode()
    printed: list[str] = []

    class Proj:
        def GetName(self):
            return "P"

    class Res:
        def GetVersion(self):
            return [21, 2, 1, 7, ""]

        def GetVersionString(self):
            return "21.2.1.7"

        def GetProjectManager(self):
            return type("PM", (), {"GetCurrentProject": lambda s: Proj()})()

    ns = {"resolve": Res(), "print": printed.append}
    exec(compile(text, "scaffold.py", "exec"), ns)
    assert printed == ["[Demo] Resolve 21.2.1.7, project P"]


def test_python_runtime_unknown_when_resolve_is_not_running(monkeypatch):
    monkeypatch.undo()
    from cutmaster_ai import resolve as r

    monkeypatch.setattr(sp, "resolve_process_state", lambda: r.ProcessState(False, None))
    assert sp._python_runtime() is None


def test_default_dirs(monkeypatch):
    monkeypatch.delenv("CUTMASTER_SCRIPTS_DIR")
    monkeypatch.setattr(sp.sys, "platform", "darwin")
    assert str(sp._scripts_dir()).endswith(
        "Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts"
    )
    monkeypatch.setattr(sp.sys, "platform", "linux")
    assert str(sp._scripts_dir()).endswith(".local/share/DaVinciResolve/Fusion/Scripts")
