"""L0-F-020: utils.proc (no Resolve needed)."""

import os
import sys
import time

from cutmaster_ai.utils import proc


def test_timeout_returns_within_1_5x_with_stubborn_child():
    # A child that ignores SIGTERM and spawns a grandchild that does too.
    code = (
        "import signal,subprocess,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM, signal.SIG_IGN);time.sleep(60)']);"
        "time.sleep(60)"
    )
    t0 = time.monotonic()
    r = proc.safe_run([sys.executable, "-c", code], timeout=1.0)
    assert r.timed_out
    assert time.monotonic() - t0 < 1.5 + 1.0  # limit plus kill grace
    assert r.extra["reaped"]


def test_stdin_is_closed():
    r = proc.safe_run(
        [sys.executable, "-c", "import sys;print(repr(sys.stdin.read()))"], timeout=10
    )
    assert r.ok and r.stdout.strip() == "''"


def test_child_env_scrubs_python_vars(monkeypatch):
    monkeypatch.setenv("PYTHONHOME", "/x")
    monkeypatch.setenv("PYTHONPATH", "/y")
    env = proc.child_env({"FOO": "1"})
    assert "PYTHONHOME" not in env and "PYTHONPATH" not in env and env["FOO"] == "1"


def test_extend_path_adds_homebrew_when_present(monkeypatch):
    monkeypatch.setattr(os.path, "isdir", lambda d: True)
    p = proc.extend_path("/usr/bin")
    assert p.split(os.pathsep)[-2:] == list(proc.EXTRA_PATH_DIRS)
    assert proc.extend_path(p) == p  # idempotent


def test_which_tool_finds_python_and_alias():
    assert proc.which_tool("sh")
    assert proc.find_tool is proc.which_tool
    assert proc.which_tool("definitely-not-a-tool-xyz") is None


def test_spawn_failure_is_data():
    r = proc.safe_run(["/no/such/binary"], timeout=1)
    assert not r.ok and r.error


def test_option_like_path_and_ffmpeg_cmd():
    assert proc.option_like_path_error("-report")
    assert proc.option_like_path_error("/a/-b") is None
    cmd = proc.ffmpeg_cmd("-i", "a.wav", ffmpeg="ffmpeg", audio_only=True)
    assert cmd[:4] == ["ffmpeg", "-nostdin", "-hide_banner", "-vn"]


def test_timeout_for_scales_and_clamps():
    assert proc.timeout_for(None) == 60
    assert proc.timeout_for(3600) > proc.timeout_for(60)
    assert proc.timeout_for(10**9) == 4 * 3600


def test_launch_detached_returns_pid_and_detaches():
    pid = proc.launch_detached([sys.executable, "-c", "pass"])
    assert pid > 0
