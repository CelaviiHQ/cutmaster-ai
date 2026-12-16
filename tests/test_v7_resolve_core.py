"""L0-F-023/024/025 and R-014/R-029: connection liveness, process state, safe dirs."""

import os

import pytest

from cutmaster_ai import resolve
from cutmaster_ai.errors import (
    NoDatabaseAttached,
    ProjectNotOpen,
    ResolveNotRunning,
    ScriptingUnavailable,
)

COMM = (
    "  101 /usr/sbin/cfprefsd\n"
    "  6222 /Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/MacOS/Resolve\n"
    "  6300 /Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/XPCServices/IOXPC\n"
)


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(resolve, "_resolve", None)
    monkeypatch.setattr(resolve, "_live_at", 0.0)
    monkeypatch.setattr(resolve, "_version_cache", None)
    monkeypatch.setattr(resolve, "_last_failure", None)
    monkeypatch.setattr(resolve, "_dvr_script", object())  # module "loaded"
    monkeypatch.setattr(resolve, "_system", lambda: "darwin")


class FakeResolve:
    def __init__(self, version="21.2.1.7", library=True):
        self.version, self.alive, self.library = version, True, library
        self.version_calls = 0

    def GetVersionString(self):
        self.version_calls += 1
        if not self.alive:
            raise RuntimeError("bridge gone")
        return self.version

    def GetProductName(self):
        return "DaVinci Resolve Studio"

    def GetProjectManager(self):
        lib = self.library

        class PM:
            def GetCurrentProjectLibrary(self):
                return {"ProjectLibraryName": "Local"} if lib else None

        return PM()


# --- process state ----------------------------------------------------------


def _ps_factory(comm, args=None):
    def fake(fields):
        if fields == "pid=,comm=":
            return comm
        return args

    return fake


def test_process_state_running_matches_comm_not_helpers(monkeypatch):
    monkeypatch.setattr(
        resolve,
        "_ps",
        _ps_factory(
            COMM,
            "  6222 /Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/MacOS/Resolve\n",
        ),
    )
    st = resolve.resolve_process_state()
    assert st.running is True and st.pids == (6222,) and st.headless is False


def test_process_state_headless_and_unreadable_argv(monkeypatch):
    monkeypatch.setattr(
        resolve, "_ps", _ps_factory(COMM, "  6222 /x/Contents/MacOS/Resolve -nogui\n")
    )
    assert resolve.resolve_process_state().headless is True
    monkeypatch.setattr(resolve, "_ps", _ps_factory(COMM, "  999 other\n"))
    assert resolve.resolve_process_state().headless is None  # unreadable, never False
    monkeypatch.setattr(resolve, "_ps", _ps_factory(COMM, None))
    assert resolve.resolve_process_state().headless is None


def test_process_state_absent_and_cannot_tell(monkeypatch):
    monkeypatch.setattr(resolve, "_ps", _ps_factory("  101 /usr/sbin/cfprefsd\n"))
    assert resolve.resolve_process_state().running is False
    monkeypatch.setattr(resolve, "_ps", _ps_factory(None))
    assert resolve.resolve_process_state().running is None


def test_scripting_preference(monkeypatch, tmp_path):
    monkeypatch.setenv("BMD_RESOLVE_CONFIG_DIR", str(tmp_path))
    assert resolve.scripting_preference() is None  # no file: unknown
    (tmp_path / "config.dat").write_text("A = 1\nSystem.Scripting.Mode = 1\n")
    assert resolve.scripting_preference() == 1
    (tmp_path / "config.dat").write_text("A = 1\n")
    assert resolve.scripting_preference() is None  # no key: unknown, not False


# --- get_resolve ------------------------------------------------------------


def _connector(monkeypatch, handle):
    calls = []

    def connect():
        calls.append(1)
        resolve._resolve = handle
        resolve._live_at = resolve.time.monotonic() if handle else 0.0
        return handle

    monkeypatch.setattr(resolve, "_try_connect", connect)
    return calls


def test_connects_and_reuses_handle_within_ttl(monkeypatch):
    h = FakeResolve()
    calls = _connector(monkeypatch, h)
    assert resolve.get_resolve() is h
    assert resolve.get_resolve() is h
    assert len(calls) == 1 and h.version_calls == 0  # TTL hit: no probe


def test_dead_handle_dropped_and_reconnected(monkeypatch):
    old, new = FakeResolve(), FakeResolve("21.2.1.8")
    resolve._resolve = old
    old.alive = False
    calls = _connector(monkeypatch, new)
    assert resolve.get_resolve() is new
    assert len(calls) == 1


def test_probe_after_ttl_keeps_live_handle(monkeypatch):
    h = FakeResolve()
    resolve._resolve = h
    resolve._live_at = resolve.time.monotonic() - 10
    _connector(monkeypatch, None)  # would fail if it reconnected
    assert resolve.get_resolve() is h and h.version_calls == 1


def test_no_second_launch_over_running_resolve(monkeypatch):
    _connector(monkeypatch, None)
    launched = []
    monkeypatch.setattr(resolve, "_launch_resolve", lambda: launched.append(1) or True)
    monkeypatch.setattr(resolve, "_ps", _ps_factory(COMM, "  6222 x/Contents/MacOS/Resolve\n"))
    monkeypatch.setenv("BMD_RESOLVE_CONFIG_DIR", "/nonexistent")
    assert resolve.get_resolve() is None
    assert launched == []
    assert isinstance(resolve.last_failure(), ScriptingUnavailable)


def test_mode_1_refusal_says_relaunch(monkeypatch, tmp_path):
    _connector(monkeypatch, None)
    monkeypatch.setattr(resolve, "_ps", _ps_factory(COMM, "  6222 x/Contents/MacOS/Resolve\n"))
    (tmp_path / "config.dat").write_text("System.Scripting.Mode = 1\n")
    monkeypatch.setenv("BMD_RESOLVE_CONFIG_DIR", str(tmp_path))
    resolve.get_resolve()
    assert "relaunch" in resolve.last_failure().remediation.lower()


def test_cannot_tell_never_launches(monkeypatch):
    _connector(monkeypatch, None)
    launched = []
    monkeypatch.setattr(resolve, "_launch_resolve", lambda: launched.append(1) or True)
    monkeypatch.setattr(resolve, "_ps", _ps_factory(None))
    assert resolve.get_resolve() is None and launched == []


def test_launches_only_when_no_process(monkeypatch):
    h = FakeResolve()
    _connector(monkeypatch, None)
    monkeypatch.setattr(resolve, "_ps", _ps_factory("  101 /usr/sbin/cfprefsd\n"))

    def launch():
        resolve._resolve = h
        return True

    monkeypatch.setattr(resolve, "_launch_resolve", launch)
    assert resolve.get_resolve() is h


def test_no_database_attached_is_unhealthy(monkeypatch):
    _connector(monkeypatch, FakeResolve(library=False))
    with pytest.raises(NoDatabaseAttached):
        resolve.get_resolve()


def test_boilerplate_typed_errors(monkeypatch):
    monkeypatch.setattr(resolve, "get_resolve", lambda: None)
    monkeypatch.setattr(resolve, "_last_failure", None)
    with pytest.raises(ResolveNotRunning, match="not running or not reachable"):
        resolve._boilerplate()
    monkeypatch.setattr(resolve, "_last_failure", ScriptingUnavailable("refused"))
    with pytest.raises(ScriptingUnavailable):
        resolve._boilerplate()

    class R:
        def GetProjectManager(self):
            class PM:
                def GetCurrentProject(self):
                    return None

            return PM()

    monkeypatch.setattr(resolve, "get_resolve", lambda: R())
    with pytest.raises(ProjectNotOpen):
        resolve._boilerplate()


def test_boilerplate_legacy_text_is_unchanged(monkeypatch):
    from cutmaster_ai.errors import safe_resolve_call

    monkeypatch.setattr(resolve, "get_resolve", lambda: None)
    monkeypatch.setattr(resolve, "_last_failure", None)

    @safe_resolve_call
    def tool():
        resolve._boilerplate()

    assert tool() == "Error: DaVinci Resolve is not running or not reachable."


def test_resolve_build_and_floor(monkeypatch):
    monkeypatch.setattr(resolve, "get_resolve", lambda: FakeResolve("21.2.1.7"))
    b = resolve.resolve_build()
    assert b.version == "21.2.1.7" and b.studio is True
    assert resolve.build_at_least("21.2") is True
    assert resolve.build_at_least("21.3") is False
    monkeypatch.setattr(resolve, "get_resolve", lambda: None)
    assert resolve.build_at_least("21.2") is None


# --- safe dir and path validation -------------------------------------------


@pytest.mark.parametrize(
    "path,redirected",
    [
        ("/tmp/x.edl", True),
        ("/private/tmp/x.edl", True),
        ("/var/folders/ab/T/out", True),
        ("/private/var/folders/ab/T/out", True),
        ("/tmpdata/x", False),
        ("/tmp", True),
        ("/Users/someone/Documents/exports", False),
        ("/Volumes/RAID/out", False),
    ],
)
def test_safe_dir_darwin_table(path, redirected, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CUTMASTER_SAFE_EXPORT_DIR", raising=False)
    out, note = resolve.resolve_safe_dir_ex(path)
    if redirected:
        assert out == os.path.join(str(tmp_path), "Documents", "resolve-exports")
        assert "redirected from" in note and path in note
    else:
        assert out == path and note is None
    assert resolve._resolve_safe_dir(path) == out


def test_validate_path_within_root_and_siblings(tmp_path):
    assert resolve._validate_path_within("/etc/hosts", "/")  # root no longer rejects all
    a = tmp_path / "RAID"
    b = tmp_path / "RAID2"
    a.mkdir()
    b.mkdir()
    assert not resolve._validate_path_within(str(b / "x"), str(a))
    assert resolve._validate_path_within(str(a / "x"), str(a))
    assert resolve._validate_path_within(str(a), str(a))
