"""Cache signatures (L8-E-024): what a cached answer depends on, stored beside it.

A cache keyed on the source path and timestamp alone serves a stale answer after the model,
the prompt, the response schema, the speech-to-text language or the source file changes. Each
cache entry now carries ``meta``, the parts it was made from plus their ``signature`` (a sha1
of the canonical JSON of the parts). A read computes the current meta; if the signatures
differ it is a miss, and :func:`miss_reasons` names why (``prompt_changed``, ``model_changed``,
``source_modified``, ``gate_changed``, ...), which the caller logs.

Parts that do not apply to a cache are left out (a frame cache has no ``language``). The
model, prompt and schema parts for a model call come from ``intelligence.llm.request_meta``
(:func:`llm_parts`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("cutmaster-ai.cutmaster.cache_sig")

#: Bump to invalidate every cache kind at once.
SCHEMA_VERSION = 2

#: part name -> reason reported when it differs. A part starting with ``gate`` is ``gate_changed``.
_REASONS = {
    "schema_version": "version_changed",
    "model": "model_changed",
    "prompt_hash": "prompt_changed",
    "schema_hash": "schema_changed",
    "extra_hash": "extra_changed",
    "provider": "provider_changed",
    "language": "language_changed",
    "diarize_model": "diarize_model_changed",
    "source_size": "source_modified",
    "source_mtime_ns": "source_modified",
}


def _digest(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    """sha1 of a prompt template or any text."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def source_parts(*paths: str | os.PathLike) -> dict[str, Any]:
    """``source_size`` and ``source_mtime_ns`` of the file(s); ``{}`` when a file cannot be read.

    Several paths (a compound item) are combined: sizes and mtimes join as lists, in order.
    A missing file contributes nothing, so a cache for a moved file simply keeps its old entry
    until the file reappears (and then compares equal or not on its real stat).
    """
    sizes: list[int] = []
    mtimes: list[int] = []
    for p in paths:
        try:
            st = Path(p).stat()
        except OSError:
            continue
        sizes.append(st.st_size)
        mtimes.append(st.st_mtime_ns)
    if not sizes:
        return {}
    if len(sizes) == 1:
        return {"source_size": sizes[0], "source_mtime_ns": mtimes[0]}
    return {"source_size": sizes, "source_mtime_ns": mtimes}


def llm_parts(agent: str, prompt_template: str, response_schema=None, **extra: Any) -> dict:
    """``model``, ``prompt_hash``, ``schema_hash`` (and ``extra_hash`` when ``extra`` is given)
    for a model call, from ``llm.request_meta``."""
    from ...intelligence import llm

    meta = llm.request_meta(agent, prompt_template, response_schema, **extra)
    parts = {k: meta[k] for k in ("model", "prompt_hash", "schema_hash")}
    if extra:
        parts["extra_hash"] = meta["extra_hash"]
    return parts


def build_meta(kind: str, **parts: Any) -> dict:
    """The meta stored beside a cache entry: ``{"kind", "schema_version", **parts, "signature"}``.

    ``None`` parts are dropped, so a part that does not apply can be passed as None.
    """
    body = {k: v for k, v in parts.items() if v is not None}
    body = {"kind": kind, "schema_version": SCHEMA_VERSION, **body}
    return {**body, "signature": _digest(body)}


def without(meta: dict, *parts: str) -> dict:
    """``meta`` as it would read had it been built without ``parts`` (signature recomputed).

    Lets a cache accept an entry written before a part existed (a legacy hit) while a different
    value of that part is still a miss.
    """
    body = {k: v for k, v in meta.items() if k != "signature" and k not in parts}
    return {**body, "signature": _digest(body)}


def signature(kind: str, **parts: Any) -> str:
    """Just the signature of :func:`build_meta`."""
    return build_meta(kind, **parts)["signature"]


def miss_reasons(stored: Any, current: dict) -> list[str]:
    """Why an entry made with ``stored`` meta cannot answer a request with ``current`` meta.

    Empty when the signatures match (a hit). An entry with no meta at all (written before
    signatures existed) is ``["no_signature"]``.
    """
    if not isinstance(stored, dict) or "signature" not in stored:
        return ["no_signature"]
    if stored["signature"] == current["signature"]:
        return []
    reasons: list[str] = []
    for key in sorted(set(stored) | set(current)):
        if key in ("signature", "kind") or stored.get(key) == current.get(key):
            continue
        reason = "gate_changed" if key.startswith("gate") else _REASONS.get(key, f"{key}_changed")
        if reason not in reasons:
            reasons.append(reason)
    return reasons or ["signature_changed"]


def check(stored: Any, current: dict, what: str = "") -> list[str]:
    """:func:`miss_reasons`, logging a miss at info level. ``[]`` means use the entry."""
    reasons = miss_reasons(stored, current)
    if reasons:
        log.info("cache miss%s: %s", f" ({what})" if what else "", ", ".join(reasons))
    return reasons
