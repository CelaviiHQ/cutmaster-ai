"""One place that switches Hugging Face off for a model load, safely across threads.

``HF_HUB_OFFLINE`` read from the environment only counts when ``huggingface_hub`` is first imported,
so a load that must make no request sets ``huggingface_hub.constants.HF_HUB_OFFLINE`` itself, which
the library reads on every call. That constant is global: two threads each saving and restoring it
can leave it stuck on, or off in the middle of the other's load. ``hf_offline()`` is reference
counted: the first one in sets it and remembers the value it found, the last one out puts that value
back, whatever order they leave in. ``os.environ`` is not touched.

A load that may download (an index run fetching weights) wraps itself in ``hf_online()``: it waits
until no ``hf_offline()`` section is open and keeps new ones out while it runs, so the switch is
never on under a download. ``hf_offline(timeout=...)`` then raises ``TimeoutError`` instead of
waiting out a long download.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator

__all__ = ["hf_offline", "hf_online"]

_cv = threading.Condition()
_offline = 0  # open hf_offline() sections
_online = 0  # open hf_online() sections
_kept: bool | None = None  # the value of the constant before the first section set it


def _constants():
    try:
        import huggingface_hub.constants as constants
    except ImportError:
        return None
    return constants


@contextlib.contextmanager
def hf_offline(timeout: float | None = None) -> Iterator[None]:
    """No Hub request inside the block. Re-entrant and safe across threads (see the module doc)."""
    global _offline, _kept
    with _cv:
        if not _cv.wait_for(lambda: _online == 0, timeout):
            raise TimeoutError("a model is being downloaded; Hub access cannot be switched off now")
        if _offline == 0:
            constants = _constants()
            if constants is not None:
                _kept = constants.HF_HUB_OFFLINE
                constants.HF_HUB_OFFLINE = True
        _offline += 1
    try:
        yield
    finally:
        with _cv:
            _offline -= 1
            if _offline == 0:
                constants = _constants()
                if constants is not None and _kept is not None:
                    constants.HF_HUB_OFFLINE = _kept
                _kept = None
                _cv.notify_all()


@contextlib.contextmanager
def hf_online() -> Iterator[None]:
    """A load that may download: waits for every ``hf_offline()`` block to end, and holds new ones off."""
    global _online
    with _cv:
        _cv.wait_for(lambda: _offline == 0)
        _online += 1
    try:
        yield
    finally:
        with _cv:
            _online -= 1
            _cv.notify_all()
