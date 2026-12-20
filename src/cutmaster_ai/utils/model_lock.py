"""One heavy local model run at a time.

SAM 3 and the BiRefNet cutout each want the whole GPU (or every core) and several GB of memory, so a
second job started while one runs waits its turn rather than slowing both down and risking an
out-of-memory failure. ``RUN_LOCK`` is the one lock they share: take it around the model's load and
run, and report how long the wait was (``waited_for_another_model``).
"""

from __future__ import annotations

import threading

__all__ = ["RUN_LOCK"]

RUN_LOCK = threading.Lock()
