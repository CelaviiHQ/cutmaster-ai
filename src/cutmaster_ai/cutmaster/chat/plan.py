"""Validate and normalise a cut plan against a digest (L8-E-034).  Pure: no Resolve, no model.

:func:`validate_plan` takes the plan the chat model wrote (see :mod:`schema`), the digest's
record and the transcript words, and returns the plan normalised (a flat, ordered list of
segments with times, handles applied) together with every problem found, each as
``{level, code, segment, message, ...}``.  The same checks ``execute_plan`` depends on are made
up front so a build does not discover them half way: a segment must lie over a clip that can be
cut (``resolve_segments`` drops a freeze, a reverse or a nested timeline without a word),
nothing may be placed twice by accident, a cut may not land inside a word.

``handle_s`` is how much room is kept either side of a cut: never more than half the silence
next to the word, so two cuts never cross.  Handle shortfalls (the source file runs out within
eight frames of a cut) are reported, not refused: the check is the report-only one of L8-E-016.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ...constants import MARKER_COLORS
from ..media.formats import FORMATS as FORMAT_SPECS
from .digest import confidence_at_least
from .schema import FORMATS, PLAN_SCHEMA_ID

#: Frames of picture a cut should leave before and after it in the source (L8-E-016).
HANDLE_FLOOR_FRAMES = 8
DEFAULT_HANDLE_S = 0.1
MIN_SEGMENT_S = 0.5
_COLORS = {c.lower(): c for c in MARKER_COLORS}


def _issue(level: str, code: str, message: str, segment: str | None = None, **extra) -> dict:
    out = {"level": level, "code": code, "segment": segment, "message": message}
    out.update(extra)
    return out


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _pair(x: Any) -> bool:
    return isinstance(x, list | tuple) and len(x) == 2 and all(_is_int(v) for v in x)


class _Ctx:
    """What the checks share: the words, the digest and the issue list."""

    def __init__(self, digest: dict, words: list[dict]):
        self.words = words
        self.digest = digest
        self.fps = float(digest["timeline"]["fps"] or 24.0)
        self.frame = 1.0 / self.fps
        self.duration = float(digest["duration_s"])
        self.n = len(words)
        self.cands = {c["id"]: c for c in digest["candidates"]}
        self.items = digest["items"]
        self.issues: list[dict] = []
        self.unverified: list[dict] = list(digest.get("unverified") or [])

    def add(self, level: str, code: str, message: str, segment: str | None = None, **extra):
        self.issues.append(_issue(level, code, message, segment, **extra))

    # --- handles -----------------------------------------------------------

    def gap_before(self, i: int) -> float:
        if i <= 0:
            return float(self.words[0]["start_time"]) if self.words else 0.0
        return float(self.words[i]["start_time"]) - float(self.words[i - 1]["end_time"])

    def gap_after(self, i: int) -> float:
        if i >= self.n - 1:
            return max(0.0, self.duration - float(self.words[i]["end_time"]))
        return float(self.words[i + 1]["start_time"]) - float(self.words[i]["end_time"])


# ---------------------------------------------------------------------------
# Segments to word runs
# ---------------------------------------------------------------------------


def _expand_drops(ctx: _Ctx, sid: str, a: int, b: int, drops: Any) -> tuple[set[int], set[int]]:
    """``(dropped word indexes, indexes after which the segment is split)`` inside ``a..b``."""
    dropped: set[int] = set()
    split_after: set[int] = set()
    if drops is None:
        return dropped, split_after
    if not isinstance(drops, list):
        ctx.add("error", "SCHEMA", "drop must be a list", sid)
        return dropped, split_after

    def apply(c: dict) -> bool:
        """Apply a candidate inside ``a..b``; False when it lies wholly outside."""
        x, y = c["words"]
        if c["kind"] == "pause":
            if a <= x < b:
                split_after.add(x)
                return True
            return False
        lo, hi = max(x, a), min(y, b)
        if lo > hi:
            return False
        dropped.update(range(lo, hi + 1))
        return True

    for d in drops:
        if isinstance(d, str):
            c = ctx.cands.get(d)
            if c is None:
                ctx.add("error", "UNKNOWN_CANDIDATE", f"no candidate {d!r} in the digest", sid)
            elif not apply(c):
                ctx.add(
                    "warning",
                    "DROP_OUTSIDE",
                    f"candidate {d} (words {c['words']}) lies outside this segment's words "
                    f"[{a}, {b}] and changes nothing",
                    sid,
                )
        elif _pair(d):
            x, y = int(d[0]), int(d[1])
            if not (0 <= x <= y < ctx.n):
                ctx.add(
                    "error", "WORD_INDEX_RANGE", f"drop range {d} is outside 0..{ctx.n - 1}", sid
                )
            else:
                dropped.update(range(max(x, a), min(y, b) + 1))
        elif isinstance(d, dict) and isinstance(d.get("kind"), str):
            floor = str(d.get("min_confidence") or "low")
            for c in ctx.digest["candidates"]:
                if c["kind"] == d["kind"] and confidence_at_least(c, floor):
                    apply(c)
        else:
            ctx.add(
                "error",
                "SCHEMA",
                f"drop entry {d!r} is not a candidate id, a [first,last] word range or a "
                "{kind, min_confidence} filter",
                sid,
            )
    return dropped, split_after


def _runs(a: int, b: int, dropped: set[int], split_after: set[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(a, b + 1):
        if i in dropped:
            if start is not None:
                runs.append((start, i - 1))
                start = None
            continue
        if start is None:
            start = i
        if i in split_after and i < b:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, b))
    return runs


def _run_times(ctx: _Ctx, a: int, b: int, handle: float) -> tuple[float, float]:
    h0 = min(handle, max(0.0, ctx.gap_before(a)) / 2)
    h1 = min(handle, max(0.0, ctx.gap_after(b)) / 2)
    return (
        max(0.0, float(ctx.words[a]["start_time"]) - h0),
        min(ctx.duration, float(ctx.words[b]["end_time"]) + h1),
    )


def _text(words: list[dict], a: int, b: int, cap: int = 220) -> str:
    t = " ".join(str(w["word"]) for w in words[a : b + 1])
    return t if len(t) <= cap else t[: cap - 1].rstrip() + "…"


def _speaker(words: list[dict], a: int, b: int) -> str:
    counts: dict[str, int] = {}
    for w in words[a : b + 1]:
        k = str(w.get("speaker_id") or "S1")
        counts[k] = counts.get(k, 0) + 1
    return max(counts, key=counts.get) if counts else "S1"


def _time_segment(ctx: _Ctx, sid: str, s: float, e: float) -> tuple[int | None, int | None]:
    """Word span of a time-based segment; flags a cut inside a word."""
    tol = max(ctx.frame, 0.02)
    for label, t in (("start_s", s), ("end_s", e)):
        for w in ctx.words:
            ws, we = float(w["start_time"]), float(w["end_time"])
            if ws + tol < t < we - tol:
                near = ws if t - ws < we - t else we
                ctx.add(
                    "error",
                    "CUT_INSIDE_WORD",
                    f"{label}={t:.3f} is inside the word {w['word']!r} ({ws:.3f}-{we:.3f}); "
                    f"use {near:.3f} or give the segment as word indexes",
                    sid,
                    suggested_s=round(near, 3),
                )
                break
            if ws > t + tol:
                break
    inside = [
        i
        for i, w in enumerate(ctx.words)
        if s <= (float(w["start_time"]) + float(w["end_time"])) / 2 <= e
    ]
    return (inside[0], inside[-1]) if inside else (None, None)


# ---------------------------------------------------------------------------
# Source checks
# ---------------------------------------------------------------------------


def _item_overlaps(ctx: _Ctx, s: float, e: float) -> list[tuple[dict, float, float]]:
    """``[(item, overlap_start_s, overlap_end_s)]`` of the picked video track under ``s..e``."""
    out = []
    for it in ctx.items:
        lo, hi = max(s, float(it["start_s"])), min(e, float(it["end_s"]))
        if hi - lo >= ctx.frame * 0.5:
            out.append((it, lo, hi))
    return out


def _piece_source_frames(ctx: _Ctx, it: dict, lo: float, hi: float) -> tuple[int, int]:
    ratio = float(it["source_fps"] or ctx.fps) / ctx.fps
    speed = float(it.get("speed") or 1.0)
    base = float(it["start_s"]) * ctx.fps
    src_in = int(it["source_in_frame"]) + round((lo * ctx.fps - base) * ratio * speed)
    src_out = int(it["source_in_frame"]) + round((hi * ctx.fps - base) * ratio * speed)
    return src_in, src_out


def _check_sources(ctx: _Ctx, segs: list[dict]) -> None:
    short: list[dict] = []
    unknown: set[str] = set()
    retimed: set[str] = set()
    for seg in segs:
        sid, s, e = seg["id"], seg["start_s"], seg["end_s"]
        over = _item_overlaps(ctx, s, e)
        seg["takes"] = sorted({int(it["index"]) for it, _, _ in over})
        if not over:
            ctx.add(
                "error",
                "NO_SOURCE",
                f"{s:.2f}-{e:.2f}s lies over no clip on the picked video track",
                sid,
            )
            continue
        bad = [
            it for it, lo, hi in over if not it.get("cuttable", True) and hi - lo >= 2 * ctx.frame
        ]
        if bad:
            names = ", ".join(
                sorted({f"{b.get('name')!r} ({b.get('reason') or 'not cuttable'})" for b in bad})
            )
            ctx.add(
                "error",
                "UNCUTTABLE_SOURCE",
                f"{s:.2f}-{e:.2f}s lies over a source that cannot be cut as a forward range: {names}",
                sid,
            )
            continue
        covered = sum(hi - lo for it, lo, hi in over if it.get("cuttable", True))
        if (e - s) - covered > 2 * ctx.frame:
            ctx.add(
                "warning",
                "PARTIAL_GAP",
                f"{(e - s) - covered:.2f}s of {s:.2f}-{e:.2f}s lies over a gap and will be dropped",
                sid,
            )
        for it, _, _ in over:
            if abs(float(it.get("speed") or 1.0) - 1.0) > 1e-3:
                retimed.add(str(it.get("name")))
        # handles at the two edges of the segment
        for edge, (it, lo, hi) in (("head", over[0]), ("tail", over[-1])):
            total = it.get("source_total_frames")
            if total is None:
                unknown.add(str(it.get("name")))
                continue
            src_in, src_out = _piece_source_frames(ctx, it, lo, hi)
            frames = src_in if edge == "head" else int(total) - src_out
            if frames < HANDLE_FLOOR_FRAMES:
                short.append(
                    {"segment": sid, "edge": edge, "frames": int(frames), "clip": it.get("name")}
                )
    if retimed:
        ctx.add(
            "warning",
            "RETIMED_SOURCE",
            f"retimed clip(s) {sorted(retimed)}: pieces are placed at real time; check the joins by eye",
        )
    if short:
        ctx.add(
            "warning",
            "HANDLE_SHORT",
            f"{len(short)} cut edge(s) leave under {HANDLE_FLOOR_FRAMES} frames of source: there is "
            "no room to extend them or to cross-fade",
            count=len(short),
            examples=short[:12],
        )
    if unknown:
        ctx.add(
            "info",
            "HANDLE_UNKNOWN",
            f"source length unknown for {sorted(unknown)}: handles were not checked",
        )
        ctx.unverified.append(
            {"what": "handles", "why": f"source length unknown for {sorted(unknown)}"}
        )


def _check_overlaps(ctx: _Ctx, segs: list[dict], allow_reuse: bool) -> None:
    order = sorted(segs, key=lambda s: (s["start_s"], s["end_s"]))
    reach = None  # the segment with the furthest end so far
    pairs: list[tuple[str, str, float]] = []
    for seg in order:
        if reach is not None and seg["start_s"] < reach["end_s"] - ctx.frame:
            pairs.append((reach["id"], seg["id"], reach["end_s"] - seg["start_s"]))
        if reach is None or seg["end_s"] > reach["end_s"]:
            reach = seg
    for a, b, secs in pairs[:20]:
        ctx.add(
            "warning" if allow_reuse else "error",
            "REUSED_SOURCE" if allow_reuse else "OVERLAP",
            f"{a} and {b} both play {secs:.2f}s of the same source"
            + ("" if allow_reuse else "; set allow_reuse for a deliberate repeat"),
            b,
        )


def _check_take_groups(ctx: _Ctx, segs: list[dict]) -> None:
    for group in ctx.digest.get("take_groups") or []:
        used = {t for seg in segs for t in seg.get("takes", []) if t in group}
        if len(used) > 1:
            ctx.add(
                "warning",
                "TAKE_DUPLICATE",
                f"the plan uses takes {sorted(used)}, which are near-duplicate takes of one line "
                f"(group {group}): keep one unless the repeat is deliberate",
            )


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------


def _markers(ctx: _Ctx, raw: Any, segs: list[dict]) -> list[dict]:
    if raw in (None, []):
        return []
    if not isinstance(raw, list):
        ctx.add("error", "SCHEMA", "markers must be a list")
        return []
    out = []
    for k, m in enumerate(raw, 1):
        if not isinstance(m, dict) or not _is_num(m.get("at_s")):
            ctx.add("error", "MARKER_BAD", f"marker {k} needs a numeric at_s")
            continue
        at = float(m["at_s"])
        if not 0 <= at <= ctx.duration:
            ctx.add("error", "OUT_OF_BOUNDS", f"marker {k} at {at}s is outside 0..{ctx.duration}s")
            continue
        color = _COLORS.get(str(m.get("color") or "Blue").lower())
        if color is None:
            ctx.add(
                "warning",
                "MARKER_BAD",
                f"marker {k}: colour {m.get('color')!r} is not a Resolve marker colour; using Blue",
            )
            color = "Blue"
        dur = m.get("duration_frames", 1)
        if not _is_int(dur) or dur < 1:
            dur = 1
        row = {
            "at_s": round(at, 3),
            "name": str(m.get("name") or "")[:80],
            "color": color,
            "note": str(m.get("note") or "")[:400],
            "duration_frames": int(dur),
        }
        if not any(s["start_s"] <= at <= s["end_s"] for s in segs):
            ctx.add(
                "warning",
                "MARKER_CUT_OUT",
                f"marker {k} ({row['name']!r}) at {at}s falls where the cut removes the picture; it will be skipped",
            )
            row["cut_out"] = True
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def plan_id_of(plan: dict) -> str:
    """The id a user's approval is bound to: a hash of what would be built."""
    essentials = {
        "fingerprint": plan.get("fingerprint"),
        "format": plan.get("format"),
        "name": plan.get("name"),
        "captions": plan.get("captions"),
        "segments": [[s["start_s"], s["end_s"]] for s in plan.get("segments", [])],
        "markers": [
            [m["at_s"], m["name"], m["color"], m["duration_frames"]]
            for m in plan.get("markers", [])
            if not m.get("cut_out")
        ],
    }
    blob = json.dumps(essentials, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def validate_plan(plan: Any, digest: dict, words: list[dict]) -> dict:
    """Normalise ``plan`` and name every problem: ``{ok, plan, issues, unverified, plan_id}``.

    ``ok`` is True when there is no ``error``.  ``plan`` is ``None`` when the plan could not be
    read at all; otherwise it is the normalised plan (flat ``segments`` with times) even when
    errors are present, so the caller can show what was understood.
    """
    ctx = _Ctx(digest, words)
    if isinstance(plan, str):
        try:
            plan = json.loads(plan)
        except ValueError as exc:
            ctx.add("error", "SCHEMA", f"the plan is not valid JSON: {exc}")
            return _result(ctx, None)
    if not isinstance(plan, dict):
        ctx.add("error", "SCHEMA", "the plan must be an object with a segments list")
        return _result(ctx, None)

    known = {
        "schema",
        "run_id",
        "fingerprint",
        "preset",
        "format",
        "name",
        "handle_s",
        "captions",
        "allow_reuse",
        "segments",
        "markers",
        "notes",
    }
    extra = sorted(set(plan) - known)
    if extra:
        ctx.add("warning", "SCHEMA", f"unknown field(s) ignored: {extra}")
    if plan.get("schema") not in (None, PLAN_SCHEMA_ID):
        ctx.add("warning", "SCHEMA", f"schema {plan.get('schema')!r} is not {PLAN_SCHEMA_ID!r}")

    fmt = plan.get("format") or "horizontal"
    if fmt not in FORMATS:
        ctx.add("error", "UNKNOWN_FORMAT", f"format {fmt!r}: expected one of {list(FORMATS)}")
        fmt = "horizontal"
    handle = plan.get("handle_s", DEFAULT_HANDLE_S)
    if not _is_num(handle) or not 0 <= handle <= 0.5:
        ctx.add("error", "SCHEMA", "handle_s must be a number from 0 to 0.5")
        handle = DEFAULT_HANDLE_S
    allow_reuse = bool(plan.get("allow_reuse", False))

    fp = plan.get("fingerprint")
    if fp is None:
        ctx.add(
            "warning",
            "FINGERPRINT_MISSING",
            "the plan carries no fingerprint; copy source_fingerprint from the digest overview",
        )
    elif fp != digest["source_fingerprint"]:
        ctx.add(
            "error",
            "STALE_PLAN",
            f"the plan's fingerprint {fp!r} is not the digest's {digest['source_fingerprint']!r}: "
            "the timeline was re-cut or the plan is for another run; prepare again",
        )

    raw_segments = plan.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        ctx.add("error", "EMPTY_PLAN", "segments must be a non-empty list")
        return _result(ctx, _shell(plan, fmt, handle, allow_reuse, [], []))

    flat: list[dict] = []
    for k, seg in enumerate(raw_segments, 1):
        sid = f"s{k}"
        if not isinstance(seg, dict):
            ctx.add("error", "BAD_SEGMENT", "a segment must be an object", sid)
            continue
        reason = str(seg.get("reason") or "")[:300]
        if not reason.strip():
            ctx.add(
                "warning",
                "NO_REASON",
                "the segment gives no reason; a piece kept for no reason is a piece to drop",
                sid,
            )
        role = seg.get("role")
        runs: list[tuple[float, float, int | None, int | None]] = []
        if "words" in seg:
            w = seg["words"]
            if not _pair(w):
                ctx.add("error", "BAD_SEGMENT", "words must be [first, last] word indexes", sid)
                continue
            a, b = int(w[0]), int(w[1])
            if not (0 <= a <= b < ctx.n):
                ctx.add(
                    "error",
                    "WORD_INDEX_RANGE",
                    f"words {w} must satisfy 0 <= first <= last <= {ctx.n - 1}",
                    sid,
                )
                continue
            if _is_num(seg.get("start_s")) or _is_num(seg.get("end_s")):
                want_s = float(ctx.words[a]["start_time"])
                want_e = float(ctx.words[b]["end_time"])
                got_s = seg.get("start_s", want_s)
                got_e = seg.get("end_s", want_e)
                if (
                    not _is_num(got_s)
                    or not _is_num(got_e)
                    or abs(float(got_s) - want_s) > ctx.frame
                    or abs(float(got_e) - want_e) > ctx.frame
                ):
                    ctx.add(
                        "warning",
                        "TIME_MISMATCH",
                        f"start_s/end_s {got_s}-{got_e} do not match words {w} "
                        f"({want_s:.2f}-{want_e:.2f}s); the words win",
                        sid,
                    )
            dropped, split_after = _expand_drops(ctx, sid, a, b, seg.get("drop"))
            for x, y in _runs(a, b, dropped, split_after):
                s, e = _run_times(ctx, x, y, float(handle))
                runs.append((s, e, x, y))
            if not runs:
                ctx.add("warning", "BAD_SEGMENT", "every word of the segment was dropped", sid)
        elif _is_num(seg.get("start_s")) and _is_num(seg.get("end_s")):
            if seg.get("drop"):
                ctx.add("error", "DROP_NEEDS_WORDS", "give the segment as words to use drop", sid)
            s, e = float(seg["start_s"]), float(seg["end_s"])
            if not (s >= 0 and e <= ctx.duration + ctx.frame):
                ctx.add("error", "OUT_OF_BOUNDS", f"{s}-{e}s is outside 0..{ctx.duration}s", sid)
                continue
            if e - s < ctx.frame:
                ctx.add("error", "BAD_SPAN", f"{s}-{e}s is shorter than one frame", sid)
                continue
            x, y = _time_segment(ctx, sid, s, e)
            runs.append((s, min(e, ctx.duration), x, y))
        else:
            ctx.add(
                "error",
                "BAD_SEGMENT",
                "a segment needs words [first,last] or start_s and end_s",
                sid,
            )
            continue
        for s, e, x, y in runs:
            flat.append(
                {
                    "from": k,
                    "start_s": round(s, 4),
                    "end_s": round(e, 4),
                    "first_word": x,
                    "last_word": y,
                    "reason": reason,
                    "role": role if isinstance(role, str) else None,
                    "speaker": _speaker(ctx.words, x, y) if x is not None else None,
                    "text": _text(ctx.words, x, y) if x is not None else "",
                }
            )

    # contiguous pieces in playback order are one piece (a join that is not a cut)
    merged: list[dict] = []
    for seg in flat:
        prev = merged[-1] if merged else None
        if prev is not None and abs(seg["start_s"] - prev["end_s"]) <= ctx.frame:
            prev["end_s"] = seg["end_s"]
            prev["last_word"] = seg["last_word"]
            if seg["reason"] and seg["reason"] != prev["reason"]:
                prev["reason"] = (
                    f"{prev['reason']} / {seg['reason']}" if prev["reason"] else seg["reason"]
                )
            prev["text"] = (
                _text(ctx.words, prev["first_word"], prev["last_word"])
                if prev["first_word"] is not None
                else prev["text"]
            )
        else:
            merged.append(dict(seg))
    for k, seg in enumerate(merged, 1):
        seg["id"] = f"s{k}"
        seg["duration_s"] = round(seg["end_s"] - seg["start_s"], 4)
        if seg["duration_s"] < MIN_SEGMENT_S:
            ctx.add(
                "warning", "TOO_SHORT", f"{seg['duration_s']:.2f}s is a very short piece", seg["id"]
            )

    if not merged and not any(i["level"] == "error" for i in ctx.issues):
        ctx.add("error", "EMPTY_PLAN", "no segment survived")
    if merged:
        _check_sources(ctx, merged)
        _check_overlaps(ctx, merged, allow_reuse)
        _check_take_groups(ctx, merged)
    markers = _markers(ctx, plan.get("markers"), merged)

    spec = FORMAT_SPECS.get(fmt)
    kept = round(sum(s["duration_s"] for s in merged), 3)
    if spec is not None and spec.max_duration_s and kept > spec.max_duration_s:
        ctx.add(
            "warning",
            "OVER_MAX_DURATION",
            f"the cut is {kept:.1f}s; {fmt} is capped at {spec.max_duration_s:.0f}s",
        )

    normalised = _shell(plan, fmt, handle, allow_reuse, merged, markers)
    normalised["totals"] = {
        "segments": len(merged),
        "kept_s": kept,
        "source_s": digest["duration_s"],
        "kept_words": sum(
            (s["last_word"] - s["first_word"] + 1) for s in merged if s["first_word"] is not None
        ),
    }
    normalised["plan_id"] = plan_id_of(normalised)
    return _result(ctx, normalised)


def _shell(plan, fmt, handle, allow_reuse, segments, markers) -> dict:
    return {
        "schema": PLAN_SCHEMA_ID,
        "fingerprint": plan.get("fingerprint"),
        "preset": plan.get("preset"),
        "format": fmt,
        "name": (str(plan["name"])[:120] if plan.get("name") else None),
        "handle_s": float(handle),
        "captions": bool(plan.get("captions", False)),
        "allow_reuse": allow_reuse,
        "segments": segments,
        "markers": markers,
        "notes": plan.get("notes") if isinstance(plan.get("notes"), str) else None,
    }


def _result(ctx: _Ctx, plan: dict | None) -> dict:
    errors = [i for i in ctx.issues if i["level"] == "error"]
    return {
        "ok": not errors,
        "plan": plan,
        "plan_id": (plan or {}).get("plan_id"),
        "issues": ctx.issues,
        "counts": {
            "error": len(errors),
            "warning": sum(1 for i in ctx.issues if i["level"] == "warning"),
            "info": sum(1 for i in ctx.issues if i["level"] == "info"),
        },
        "unverified": ctx.unverified,
    }
