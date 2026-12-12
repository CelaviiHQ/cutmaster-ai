"""Our API-truth table (L0-F-007): known Resolve traps, the guard each points to, version floors.

Offline and pure data: nothing here imports Resolve. Entry points:

* :func:`availability` -- ``available`` / ``unavailable`` / ``unknown`` for a ``Class.method``
  on a build, with the evidence tag (a ``str`` subclass carrying ``.evidence``).
* :mod:`.traps` -- the ``Trap`` records and their loaders.
* :mod:`.floors` -- the version-floor table seeded from Blackmagic's 21.2.1 changelog.
* :mod:`.surface` -- per-build method-name lists (``surfaces/*.json``).
* :mod:`.tool_map` -- tool name to ledger symbols, so a failing tool can append the known limitation.
* :mod:`.current_timeline` -- which calls follow or move the project's current timeline.
"""

from .floors import Verdict, availability
from .traps import Trap, all_traps, effective_traps, traps_for

__all__ = ["Trap", "Verdict", "all_traps", "availability", "effective_traps", "traps_for"]
