"""``utils.hf_offline``: the Hub switch is reference counted and safe across threads."""

from __future__ import annotations

import threading
import time

import pytest

constants = pytest.importorskip("huggingface_hub.constants")

from cutmaster_ai.utils.hf_offline import hf_offline, hf_online  # noqa: E402


@pytest.fixture(autouse=True)
def _start_online(monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    yield
    assert constants.HF_HUB_OFFLINE is False  # nothing left it switched on


def test_the_switch_is_on_inside_and_put_back_after():
    with hf_offline():
        assert constants.HF_HUB_OFFLINE is True
    assert constants.HF_HUB_OFFLINE is False


def test_a_value_that_was_already_on_stays_on(monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with hf_offline():
        assert constants.HF_HUB_OFFLINE is True
    assert constants.HF_HUB_OFFLINE is True
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)


def test_nested_and_overlapping_sections_restore_only_when_the_last_one_leaves():
    a, b = hf_offline(), hf_offline()
    a.__enter__()
    b.__enter__()
    a.__exit__(None, None, None)  # the first in leaves first: still on for the second
    assert constants.HF_HUB_OFFLINE is True
    b.__exit__(None, None, None)
    assert constants.HF_HUB_OFFLINE is False
    with hf_offline(), hf_offline():
        assert constants.HF_HUB_OFFLINE is True
    assert constants.HF_HUB_OFFLINE is False


def test_an_exception_still_puts_the_value_back():
    with pytest.raises(RuntimeError), hf_offline():
        raise RuntimeError("load failed")
    assert constants.HF_HUB_OFFLINE is False


def test_many_threads_entering_and_leaving_in_any_order_never_leave_it_stuck():
    errors: list[str] = []
    start = threading.Barrier(16)

    def work(i: int) -> None:
        start.wait()
        for k in range(40):
            with hf_offline():
                if constants.HF_HUB_OFFLINE is not True:
                    errors.append(f"thread {i} saw it off inside a block")
                time.sleep(0.0005 * ((i + k) % 3))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert not errors and constants.HF_HUB_OFFLINE is False


def test_an_online_load_waits_for_offline_blocks_and_keeps_new_ones_out():
    seen = {}
    inside = threading.Event()
    leave = threading.Event()

    def offline_holder():
        with hf_offline():
            inside.set()
            leave.wait(5)

    holder = threading.Thread(target=offline_holder)
    holder.start()
    assert inside.wait(5)

    def online_load():
        with hf_online():
            seen["online_flag"] = constants.HF_HUB_OFFLINE  # a download must see it off
            time.sleep(0.2)

    loader = threading.Thread(target=online_load)
    loader.start()
    time.sleep(0.1)
    assert "online_flag" not in seen  # still waiting for the offline block to end
    leave.set()
    holder.join(5)
    deadline = time.time() + 5
    while "online_flag" not in seen and time.time() < deadline:
        time.sleep(0.01)
    assert seen["online_flag"] is False
    # while the online load runs, a new offline block cannot start (and says so after its timeout)
    entered = threading.Event()

    def late_offline():
        with pytest.raises(TimeoutError), hf_offline(timeout=0.05):
            entered.set()

    t = threading.Thread(target=late_offline)
    with hf_online():
        t.start()
        t.join(5)
    assert not entered.is_set()
    loader.join(5)
    assert constants.HF_HUB_OFFLINE is False


def test_without_huggingface_hub_it_is_a_no_op(monkeypatch):
    from cutmaster_ai.utils import hf_offline as mod

    monkeypatch.setattr(mod, "_constants", lambda: None)
    with hf_offline():
        pass
