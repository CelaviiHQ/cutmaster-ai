"""L0-F-022: the Resolve call gate."""

import multiprocessing
import threading
import time

import pytest

from cutmaster_ai import resolve_gate as gate
from cutmaster_ai.errors import ResolveBusy


def test_reentrant_and_released_on_exit():
    with gate.hold("a"), gate.hold("b"):
        assert gate._depth == 2
    assert gate._depth == 0 and gate._owner is None


def test_second_thread_gets_busy_naming_the_holder(monkeypatch):
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.2")
    started, release = threading.Event(), threading.Event()

    def holder():
        with gate.hold("transcribe"):
            started.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    started.wait(2)
    try:
        with pytest.raises(ResolveBusy) as ei, gate.hold("other"):
            pass
        assert "transcribe" in str(ei.value)
        assert ei.value.holder["tool"] == "transcribe"
        assert ei.value.since is not None
    finally:
        release.set()
        t.join()
    with gate.hold("after"):  # free again
        pass


def test_released_lets_another_thread_in_then_reacquires():
    got = threading.Event()

    def other():
        with gate.hold("other", timeout=2):
            got.set()

    with gate.hold("outer"):
        with gate.released():
            t = threading.Thread(target=other)
            t.start()
            assert got.wait(2)
            t.join()
        assert gate._depth == 1 and gate._owner == threading.get_ident()
    assert gate._depth == 0


class _Squatter:
    """A thread that takes the gate as soon as it is free and keeps it until ``let_go()``."""

    def __init__(self):
        self.has_it, self._go = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run)

    def _run(self):
        with gate.hold("squatter", timeout=5):
            self.has_it.set()
            self._go.wait(10)

    def start(self):
        self.thread.start()
        assert self.has_it.wait(5)

    def let_go(self):
        self._go.set()
        self.thread.join()


def test_failed_reacquire_raises_busy_and_the_outer_hold_still_exits_cleanly(monkeypatch):
    # L0 defect: the outer hold's exit raised ``RuntimeError: cannot release un-acquired lock``.
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.2")
    squatter = _Squatter()
    try:
        with pytest.raises(ResolveBusy), gate.hold("outer"), gate.released():
            squatter.start()
    finally:
        squatter.let_go()
    assert gate._depth == 0 and gate._owner is None and gate._tl.orphans == 0
    with gate.hold("after", timeout=2):  # the thread is usable again
        assert gate._depth == 1


def test_released_strict_false_keeps_the_finished_result(monkeypatch):
    # L0 defect: a tool that released the gate for file work lost its result to ResolveBusy.
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.2")
    squatter = _Squatter()

    def tool():
        with gate.hold("tool"):
            with gate.released(strict=False):
                squatter.start()
                result = "finished"
            return result

    try:
        assert tool() == "finished"
    finally:
        squatter.let_go()
    assert gate._depth == 0 and gate._tl.orphans == 0


def test_released_never_replaces_the_bodys_own_exception(monkeypatch):
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.2")
    squatter = _Squatter()
    try:
        with pytest.raises(KeyError), gate.hold("tool"), gate.released():
            squatter.start()
            raise KeyError("the real failure")
    finally:
        squatter.let_go()
    assert gate._depth == 0 and gate._tl.orphans == 0


def test_exclusive_hold_is_not_given_up_by_released():
    got = threading.Event()

    def other():
        try:
            with gate.hold("other", timeout=0.3):
                got.set()
        except ResolveBusy:
            pass

    with gate.hold("outer", exclusive=True), gate.released():  # jobwait polls through this
        t = threading.Thread(target=other)
        t.start()
        t.join()
        assert not got.is_set() and gate._depth == 1
    assert gate._tl.exclusive == 0
    with gate.released():  # not exclusive any more: a no-op only because nothing is held
        pass


def test_released_is_noop_without_the_gate():
    with gate.released():
        pass


def test_decorator_use():
    @gate.hold("deco")
    def f():
        return gate._label

    assert f() == "deco"


def _proc_hold(lock, ready, release):
    import os

    os.environ["CUTMASTER_GATE_LOCK"] = lock
    from cutmaster_ai import resolve_gate

    with resolve_gate.hold("render"):
        ready.set()
        release.wait(10)


def test_cross_process_busy(tmp_path, monkeypatch):
    lock = str(tmp_path / "x.lock")
    monkeypatch.setenv("CUTMASTER_GATE_LOCK", lock)
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.3")
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_proc_hold, args=(lock, ready, release))
    p.start()
    try:
        assert ready.wait(30)
        with pytest.raises(ResolveBusy) as ei, gate.hold("panel"):
            pass
        assert ei.value.holder["tool"] == "render"
        assert ei.value.holder["pid"] == p.pid
    finally:
        release.set()
        p.join(10)
    with gate.hold("later", timeout=2):  # lock freed when the process exits
        pass


def test_long_resolve_op_registered_while_gate_is_free():
    started, release = threading.Event(), threading.Event()

    def holder():
        with gate.long_resolve_op("transcribe"):
            started.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    started.wait(2)
    try:
        assert "transcribe" in gate.active_long_ops()
        with gate.hold("poll"):  # the gate itself is free between polls
            pass
    finally:
        release.set()
        t.join()
    assert gate.active_long_ops() == {}


def test_lock_dir_unwritable_degrades_to_in_process(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("CUTMASTER_GATE_LOCK", str(blocker / "sub" / "g.lock"))
    t0 = time.time()
    with gate.hold("x"):
        pass
    assert time.time() - t0 < 2
