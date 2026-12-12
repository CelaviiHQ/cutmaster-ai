"""The ``Trap`` record and its loaders (L0-F-007, F-008, F-042, F-051).

Data files (``ledger/data/``), applied in this order so a later source outranks an earlier one:

1. ``upstream_traps.json`` -- imported from upstream's ledger (``scripts/import_upstream_traps.py``).
2. ``our_traps.json`` -- rows our own lanes found (F-042).
3. ``doc_21_2_1.json`` -- Blackmagic's documented 21.2.1 verdicts (F-051). Ruling 15: DOC outranks
   upstream (UP-M, UP-R), WEB, STUB and INF; LIVE outranks DOC. A DOC row names the upstream rows it
   contradicts in ``supersedes``; those rows stay in the table with ``superseded_by`` set.

``guards.json`` then maps a trap's ``api_symbol`` to our guard function or the lane step that adds it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

# First token of an evidence string ("UP-M 19.1.3.7", "DOC 21.2.1", "LIVE 21.0.0b.20").
EVIDENCE_TAGS = frozenset({"LIVE", "DOC", "UP-M", "UP-R", "STUB", "WEB", "CODE", "INF"})
# Higher outranks lower (ruling 15).
EVIDENCE_RANK = {
    "LIVE": 7,
    "DOC": 6,
    "CODE": 5,
    "UP-M": 4,
    "UP-R": 3,
    "STUB": 3,
    "WEB": 2,
    "INF": 1,
}
SCOPES = frozenset({"api", "offline-format"})
STATUSES = frozenset(
    {"absent", "gated", "behavior", "limitation", "deprecated", "phantom", "unsupported"}
)


@dataclass(frozen=True)
class Trap:
    """One known Resolve trap.

    ``guard`` is the dotted path of our function that handles it, ``"doc"`` for a trap that is
    documented only, or ``None`` when no guard exists yet (``lane_step`` then names the step that
    adds one). ``api_symbol`` is the ``Class.method`` the row is about, when there is one.
    """

    symbol: str
    reality: str
    recommended: str
    evidence: str
    build: str
    object: str = ""
    api_symbol: str | None = None
    scope: str = "api"
    status: str = "behavior"
    guard: str | None = None
    lane_step: tuple[str, ...] = ()
    floor: str | None = None
    withdrawn: bool = False
    superseded_by: str | None = None
    source: str = "ours"
    submit: str | None = None

    @property
    def evidence_tag(self) -> str:
        return self.evidence.split()[0] if self.evidence else ""

    @property
    def active(self) -> bool:
        """A row that may drive a guard: not retracted, not superseded, not offline-format."""
        return not self.withdrawn and self.superseded_by is None and self.scope == "api"


def _read(name: str):
    path = DATA_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _make(raw: dict) -> Trap:
    return Trap(
        symbol=raw["symbol"],
        reality=raw.get("reality", ""),
        recommended=raw.get("recommended", ""),
        evidence=raw.get("evidence", ""),
        build=raw.get("build", ""),
        object=raw.get("object", ""),
        api_symbol=raw.get("api_symbol"),
        scope=raw.get("scope", "api"),
        status=raw.get("status", "behavior"),
        guard=raw.get("guard"),
        lane_step=tuple(raw.get("lane_step") or ()),
        floor=raw.get("floor"),
        withdrawn=bool(raw.get("withdrawn", False)),
        superseded_by=raw.get("superseded_by"),
        source=raw.get("source", "ours"),
        submit=raw.get("submit"),
    )


@lru_cache(maxsize=1)
def all_traps() -> tuple[Trap, ...]:
    """Every row, in source order, with guards applied and superseded rows marked."""
    rows: list[Trap] = []
    for name in ("upstream_traps.json", "our_traps.json"):
        rows.extend(_make(r) for r in _read(name) or [])
    superseded: dict[str, str] = {}
    for raw in _read("doc_21_2_1.json") or []:
        for sym in raw.get("supersedes", []):
            superseded[sym] = raw.get("evidence", "DOC 21.2.1")
        rows.append(_make(raw))

    guards = _read("guards.json") or {}
    out: list[Trap] = []
    for row in rows:
        if row.symbol in superseded and row.source != "doc":
            row = replace(row, superseded_by=superseded[row.symbol])
        wireable = row.source == "upstream" and row.scope == "api" and not row.withdrawn
        g = guards.get(row.api_symbol or "") if wireable else None
        if g is not None:
            row = replace(
                row, guard=g.get("guard"), lane_step=tuple(g.get("lane_step") or row.lane_step)
            )
        out.append(row)
    return tuple(out)


def traps_for(symbol: str) -> list[Trap]:
    """Every row whose ``symbol`` or ``api_symbol`` is ``symbol`` (``Class.method``)."""
    return [t for t in all_traps() if symbol in (t.symbol, t.api_symbol)]


def effective_traps(symbol: str) -> list[Trap]:
    """The rows for ``symbol`` that may drive a guard, highest evidence first."""
    rows = [t for t in traps_for(symbol) if t.active]
    return sorted(rows, key=lambda t: -EVIDENCE_RANK.get(t.evidence_tag, 0))
