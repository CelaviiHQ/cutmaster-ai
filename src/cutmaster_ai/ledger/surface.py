"""Per-build surface files (names only) and the search over them (L0-F-007).

Files in ``surfaces/`` are ``<build>.json`` (a live capture: ``evidence: "LIVE <build>"``) or
``<major.minor.patch>.doc.json`` (derived from Blackmagic's stub: ``evidence: "DOC 21.2.1"``, never
LIVE). Both list ``classes: {Class: [method, ...]}``. Blackmagic's stub itself is not shipped (Q3).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

SURFACES_DIR = Path(__file__).resolve().parent / "surfaces"


@cache
def _read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def available_builds() -> list[str]:
    """File stems found in ``surfaces/`` (``21.2.1.7``, ``21.2.1.doc``, ...)."""
    return sorted(p.stem for p in SURFACES_DIR.glob("*.json"))


def _candidates(build: str) -> tuple[list[Path], list[Path]]:
    live, doc = [], []
    for p in sorted(SURFACES_DIR.glob("*.json")):
        stem = p.stem
        if stem.endswith(".doc"):
            base = stem[: -len(".doc")]
            if build == base or build.startswith(base + "."):
                doc.append(p)
        elif stem == build:
            live.append(p)
    return live, doc


def load(build: str | None) -> dict | None:
    """The surface for ``build``: an exact live capture first, else the documented list."""
    if not build:
        return None
    live, doc = _candidates(build)
    for p in [*live, *doc]:
        data = dict(_read(str(p)))
        data["file"] = p.name
        return data
    return None


def has_doc_listing(symbol: str, build: str) -> bool:
    """Is ``Class.method`` listed in the documented surface for ``build``?"""
    _, doc = _candidates(build)
    cls, _, method = symbol.partition(".")
    return any(method in _read(str(p)).get("classes", {}).get(cls, []) for p in doc)


def live_listing(symbol: str, build: str) -> tuple[bool, str] | None:
    """What a live ``dir()`` capture for exactly ``build`` says about ``Class.method``.

    Returns ``(listed, evidence)``, or ``None`` when there is no live file for the build or the
    capture never reached the class (a name cannot be called absent from a class nobody looked at).
    """
    live, _ = _candidates(build)
    cls, _, method = symbol.partition(".")
    for p in live:
        data = _read(str(p))
        if cls in data.get("classes_not_reached", []) or cls not in data.get("classes", {}):
            return None
        return method in data["classes"][cls], data.get("evidence", f"LIVE {build}")
    return None


def search(query: str, build: str | None = None, limit: int = 50) -> list[dict]:
    """Case-insensitive substring search over ``Class.method`` names.

    Each hit carries the surface's evidence tag and, where the floor table has it, the floor.
    With no ``build`` the newest documented surface is used.
    """
    from .floors import FLOORS

    if build:
        data = load(build)
    else:
        docs = [b for b in available_builds() if b.endswith(".doc")]
        data = load(docs[-1][: -len(".doc")]) if docs else None
    if data is None:
        return []
    needle = query.strip().lower()
    out: list[dict] = []
    for cls, methods in sorted(data.get("classes", {}).items()):
        for m in methods:
            sym = f"{cls}.{m}"
            if needle in sym.lower():
                fl = FLOORS.get(sym)
                out.append(
                    {
                        "symbol": sym,
                        "evidence": data.get("evidence", ""),
                        "floor": fl.floor if fl else None,
                    }
                )
                if len(out) >= limit:
                    return out
    return out
