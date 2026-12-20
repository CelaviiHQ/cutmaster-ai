"""The transcript digest a chat model reads (L8-E-033).  Pure: words and item rows in, JSON out.

A long interview is tens of thousands of words, so the digest is compact and paged by word
cursor instead of dumping one transcript:

* ``utterances``: sentences merged to a readable size, one row each
  ``[first_word, last_word, start_s, end_s, speaker, text]``; word indexes are the addresses a
  plan uses (the transcript's own order), times are for orientation (0.1 s).
* ``candidates``: cut points with their evidence, one row each
  ``[id, kind, word_a, word_b, start_s, end_s, confidence, note]``.  ``filler`` and ``restart``
  name the words to remove (``word_a``..``word_b``); ``pause`` names the two words either side
  of a gap (``word_b == word_a + 1``) whose silence can be taken out.
* ``takes``: the clips on the picked video track, ``[index, name, start_s, end_s, first_word,
  last_word, words, fillers, restarts, caption, flags]``, so a multi-take timeline shows where
  its joins are; ``flags`` is what the take's delivery evidence found outside its thresholds
  (clipping, noise, pace, low-confidence words), at most 120 characters, ``""`` when nothing.

Nothing here calls a model.  The candidates are deterministic evidence; whether to act on one is
the chat model's call.  Each candidate carries the E-006 field names (``kind``, ``span``,
``confidence``, ``rationale``, ``evidence``) so the detection agent's cut records can replace
:func:`find_candidates` without a change to the rows (seam, see the L8-E-033 report).
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from typing import Any

from ..analysis._sentences import has_reliable_punctuation, sentence_spans
from ..analysis.scrubber import ScrubParams, scrub
from .schema import DIGEST_SCHEMA_ID

#: Words per utterance row: shorter sentences are merged up to MIN, longer ones split at MAX.
MIN_UTTERANCE_WORDS = 7
MAX_UTTERANCE_WORDS = 60
#: Default page size, in words.
PAGE_WORDS = 1500
#: A pause shorter than this is never a candidate, whatever the preset says.
PAUSE_FLOOR_S = 0.25
_CLAUSE_END = (",", ";", ":", "-", "—")
_SENTENCE_END = (".", "?", "!", "…")
_RANK = {"low": 0, "medium": 1, "high": 2}


def compact(obj: Any) -> str:
    """Compact JSON text: no spaces, UTF-8 as is (the digest's size is what a model pays for)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _norm(word: str) -> str:
    return word.strip().strip(".,!?;:…—-\"'`").lower()


def _r(x: float, n: int = 2) -> float:
    return round(float(x), n)


# ---------------------------------------------------------------------------
# Utterances
# ---------------------------------------------------------------------------


def _split_long(words: list[dict], a: int, b: int) -> list[tuple[int, int]]:
    """Split ``a..b`` (inclusive) into runs of at most MAX words, at a comma or the widest gap."""
    out: list[tuple[int, int]] = []
    while b - a + 1 > MAX_UTTERANCE_WORDS:
        lo, hi = a + MAX_UTTERANCE_WORDS // 2, a + MAX_UTTERANCE_WORDS - 1
        cut = None
        for i in range(hi, lo - 1, -1):
            if str(words[i]["word"]).endswith(_CLAUSE_END):
                cut = i
                break
        if cut is None:
            cut = max(
                range(lo, hi + 1),
                key=lambda i: float(words[i + 1]["start_time"]) - float(words[i]["end_time"]),
            )
        out.append((a, cut))
        a = cut + 1
    out.append((a, b))
    return out


def build_utterances(words: list[dict]) -> list[list]:
    """Rows ``[first, last, start_s, end_s, speaker, text]`` covering every word once, in order."""
    if not words:
        return []
    spans = sentence_spans(words)
    merged: list[tuple[int, int]] = []
    for a, b in spans:
        if (
            merged
            and merged[-1][1] - merged[-1][0] + 1 < MIN_UTTERANCE_WORDS
            and words[merged[-1][0]].get("speaker_id") == words[a].get("speaker_id")
        ):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    # A short last row folds back into the one before it.
    if (
        len(merged) > 1
        and merged[-1][1] - merged[-1][0] + 1 < MIN_UTTERANCE_WORDS
        and words[merged[-2][0]].get("speaker_id") == words[merged[-1][0]].get("speaker_id")
    ):
        merged[-2:] = [(merged[-2][0], merged[-1][1])]
    rows: list[list] = []
    for a, b in merged:
        for x, y in _split_long(words, a, b):
            rows.append(
                [
                    x,
                    y,
                    _r(words[x]["start_time"], 1),
                    _r(words[y]["end_time"], 1),
                    str(words[x].get("speaker_id") or "S1"),
                    " ".join(str(w["word"]) for w in words[x : y + 1]),
                ]
            )
    return rows


def skim_text(text: str, head: int = 8, tail: int = 3) -> str:
    """First and last words of a long utterance with an ellipsis between; short ones unchanged."""
    parts = text.split()
    if len(parts) <= head + tail + 2:
        return text
    return " ".join(parts[:head]) + " … " + " ".join(parts[-tail:])


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def _match(words: list[dict], found: list[dict]) -> dict[int, dict]:
    """``{word index: the scrubber's copy}``: it returns copies of the words, in order."""
    out: dict[int, dict] = {}
    j = 0
    for i, w in enumerate(words):
        if j >= len(found):
            break
        r = found[j]
        if r.get("start_time") == w.get("start_time") and r.get("word") == w.get("word"):
            out[i] = r
            j += 1
    return out


def map_removed(words: list[dict], removed: list[dict]) -> dict[int, str]:
    """``{word index: reason}`` for the scrubber's removed words."""
    return {i: str(r.get("_reason") or "filler") for i, r in _match(words, removed).items()}


@dataclass
class ScrubEvidence:
    """What the scrubber found, by word index.

    ``removed`` maps an index to its reason (``filler`` or ``restart``), ``meta`` carries what a
    false start knows about itself (``_n`` words repeated, ``_gap_s``, ``_confidence``), and
    ``flagged`` holds single repeated words noticed and left in ("very very" can be emphasis).
    """

    removed: dict[int, str] = field(default_factory=dict)
    meta: dict[int, dict] = field(default_factory=dict)
    flagged: dict[int, dict] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    kept: list[dict] = field(default_factory=list)


def scrub_evidence(words: list[dict], params: ScrubParams) -> ScrubEvidence:
    """Run the scrubber and map its output to word indexes.

    A transcript merged from several dialogue tracks (words carry ``track``) is scrubbed one
    track at a time: one speaker's "right" over another's is not a repeat.
    """
    tracks = {w.get("track") for w in words}
    groups = (
        [[i for i, w in enumerate(words) if w.get("track") == t] for t in sorted(tracks, key=str)]
        if len(tracks) > 1
        else [list(range(len(words)))]
    )
    ev = ScrubEvidence()
    for idx in groups:
        sub = [words[i] for i in idx]
        res = scrub(sub, params)
        for k, r in _match(sub, res.removed).items():
            ev.removed[idx[k]] = str(r.get("_reason") or "filler")
            ev.meta[idx[k]] = {key: r[key] for key in ("_n", "_gap_s", "_confidence") if key in r}
        for k, r in _match(sub, res.flagged).items():
            ev.flagged[idx[k]] = {key: r[key] for key in ("_n", "_gap_s") if key in r}
        for key, n in res.counts.items():
            ev.counts[key] = ev.counts.get(key, 0) + n
        ev.kept += res.kept
    ev.kept.sort(key=lambda w: float(w["start_time"]))
    return ev


def _down(level: str) -> str:
    return {"high": "medium", "medium": "low"}.get(level, "low")


def find_candidates(
    words: list[dict],
    removed: dict[int, str],
    pause_min_s: float,
    cues: list[dict] | None = None,
    meta: dict[int, dict] | None = None,
    flagged: dict[int, dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Candidate cut points in word order and what could not be judged: ``(candidates, unverified)``.

    ``removed`` is :func:`map_removed` of the scrubber's output (fillers and restarts), ``meta``
    and ``flagged`` come from :func:`scrub_evidence`; ``cues`` are the per-word audio cues when
    ffmpeg ran (``is_silence_tail`` says the gap after a word is really silent, not breath or
    noise; it is absent where the silence gate could not be calibrated).
    """
    meta = meta or {}
    pause_min_s = max(PAUSE_FLOOR_S, float(pause_min_s))
    unverified: list[dict] = []
    punctuated = has_reliable_punctuation(words)
    if not punctuated:
        unverified.append(
            {
                "what": "pause kind (sentence end or mid-phrase)",
                "why": "the transcript is not reliably punctuated, so a pause after a full "
                "stop cannot be told from one mid-phrase; all pauses are unclassified",
            }
        )
    if cues is None:
        unverified.append(
            {
                "what": "silence under each pause",
                "why": "audio cues were not computed (ffmpeg unavailable or failed); pauses "
                "rest on word timing alone",
            }
        )
    found: list[tuple[int, int, dict]] = []  # (word_a, order, candidate)

    # fillers and restarts: runs of consecutive removed words with the same reason
    i = 0
    n = len(words)
    while i < n:
        reason = removed.get(i)
        if reason is None:
            i += 1
            continue
        j = i
        while j + 1 < n and removed.get(j + 1) == reason:
            j += 1
        text = " ".join(str(w["word"]) for w in words[i : j + 1])
        kind = "restart" if reason == "restart" else "filler"
        evidence: dict[str, Any] = {"text": text}
        confidence = "medium" if kind == "restart" else "high"
        if kind == "restart":
            first = meta.get(i, {})
            if "_n" in first:
                evidence.update(n=first["_n"], gap_s=first.get("_gap_s"))
            if any(meta.get(k, {}).get("_confidence") == "low" for k in range(i, j + 1)):
                confidence = "low"  # a single repeated word that the caller chose to remove
        found.append(
            (
                i,
                0,
                {
                    "kind": kind,
                    "words": [i, j],
                    "span": [float(words[i]["start_time"]), float(words[j]["end_time"])],
                    "confidence": confidence,
                    "rationale": (
                        f"words repeated straight away: {text!r}"
                        if kind == "restart"
                        else f"filler {text!r}"
                    ),
                    "evidence": evidence,
                },
            )
        )
        i = j + 1

    for i, info in sorted((flagged or {}).items()):
        text = str(words[i]["word"])
        found.append(
            (
                i,
                0,
                {
                    "kind": "restart",
                    "words": [i, i],
                    "span": [float(words[i]["start_time"]), float(words[i]["end_time"])],
                    "confidence": "low",
                    "rationale": f"{text!r} said twice running; may be emphasis, left in",
                    "evidence": {
                        "text": text,
                        "n": 1,
                        "gap_s": info.get("_gap_s"),
                        "flagged": True,
                    },
                },
            )
        )

    for i in range(n - 1):
        gap = float(words[i + 1]["start_time"]) - float(words[i]["end_time"])
        if gap < pause_min_s:
            continue
        prev = str(words[i]["word"])
        after = (
            "unknown"
            if not punctuated
            else "sentence"
            if prev.endswith(_SENTENCE_END)
            else "clause"
            if prev.endswith(_CLAUSE_END)
            else "word"
        )
        turn = words[i].get("speaker_id") != words[i + 1].get("speaker_id")
        level = "high" if gap >= 2 * pause_min_s else "medium"
        if after == "sentence":
            level = _down(level)  # breathing room after a full stop
        if turn:
            level = "low"  # a turn change is the other person's cue, not dead air
        evidence: dict[str, Any] = {"gap_s": _r(gap), "after": after, "speaker_change": turn}
        if cues is not None and i < len(cues):
            evidence["silent"] = bool(cues[i].get("is_silence_tail"))
        found.append(
            (
                i,
                1,
                {
                    "kind": "pause",
                    "words": [i, i + 1],
                    "span": [float(words[i]["end_time"]), float(words[i + 1]["start_time"])],
                    "confidence": level,
                    "rationale": f"{gap:.2f} s pause"
                    + (" after a sentence end" if after == "sentence" else "")
                    + (" between speakers" if turn else ""),
                    "evidence": evidence,
                },
            )
        )
    found.sort(key=lambda t: (t[0], t[1]))
    out = []
    for k, (_, _, cand) in enumerate(found, 1):
        out.append({"id": f"c{k}", **cand})
    return out, unverified


def candidate_row(c: dict) -> list:
    """The page row of a candidate: ``[id, kind, word_a, word_b, start_s, end_s, confidence, note]``."""
    return [
        c["id"],
        c["kind"],
        c["words"][0],
        c["words"][1],
        _r(c["span"][0]),
        _r(c["span"][1]),
        c["confidence"],
        c["rationale"],
    ]


def confidence_at_least(c: dict, floor: str) -> bool:
    return _RANK.get(c.get("confidence") or "low", 0) >= _RANK.get(floor, 0)


# ---------------------------------------------------------------------------
# Takes (the clips on the picked video track)
# ---------------------------------------------------------------------------


def word_item_indexes(words: list[dict], items: list[dict]) -> list[int | None]:
    """The index of the item each word sits in (by its start time), ``None`` over a gap."""
    starts = [float(it["start_s"]) for it in items]
    out: list[int | None] = []
    for w in words:
        t = float(w["start_time"])
        k = bisect.bisect_right(starts, t + 1e-6) - 1
        if k >= 0 and t < float(items[k]["end_s"]) - 1e-6:
            out.append(int(items[k]["index"]))
        else:
            out.append(None)
    return out


def with_take_stats(items: list[dict], words: list[dict], removed: dict[int, str]) -> list[dict]:
    """Copies of the item rows with ``first_word``, ``last_word``, ``words``, ``fillers``, ``restarts``."""
    where = word_item_indexes(words, items) if items else []
    by_item: dict[int, list[int]] = {}
    for wi, it in enumerate(where):
        if it is not None:
            by_item.setdefault(it, []).append(wi)
    out = []
    for it in items:
        idx = by_item.get(int(it["index"]), [])
        row = dict(it)
        row["first_word"] = idx[0] if idx else None
        row["last_word"] = idx[-1] if idx else None
        row["words"] = len(idx)
        row["fillers"] = sum(1 for i in idx if removed.get(i) == "filler")
        row["restarts"] = sum(1 for i in idx if removed.get(i) == "restart")
        out.append(row)
    return out


def take_row(it: dict) -> list:
    return [
        it["index"],
        it.get("name") or "",
        _r(it["start_s"], 1),
        _r(it["end_s"], 1),
        it.get("first_word"),
        it.get("last_word"),
        it.get("words", 0),
        it.get("fillers", 0),
        it.get("restarts", 0),
        it.get("caption") or "",
        it.get("flags") or "",
    ]


# ---------------------------------------------------------------------------
# Digest, pages
# ---------------------------------------------------------------------------

UTTERANCE_COLUMNS = ["first_word", "last_word", "start_s", "end_s", "speaker", "text"]
CANDIDATE_COLUMNS = ["id", "kind", "word_a", "word_b", "start_s", "end_s", "confidence", "note"]
TAKE_COLUMNS = [
    "index",
    "name",
    "start_s",
    "end_s",
    "first_word",
    "last_word",
    "words",
    "fillers",
    "restarts",
    "caption",
    "flags",
]
STORY_COLUMNS = ["first_word", "last_word", "speaker", "text"]


def build_digest(
    *,
    run_id: str,
    words: list[dict],
    items: list[dict],
    candidates: list[dict],
    unverified: list[dict],
    timeline: dict,
    source_fingerprint: str,
    pause_min_s: float,
    removed: dict[int, str],
    markers: list[list] | None = None,
    take_groups: list[list[int]] | None = None,
    take_evidence: list[dict] | None = None,
    preset: dict | None = None,
    stt: dict | None = None,
) -> dict:
    """The digest record stored on the run (the words stay in ``run["transcript"]``)."""
    speakers: dict[str, int] = {}
    for w in words:
        key = str(w.get("speaker_id") or "S1")
        speakers[key] = speakers.get(key, 0) + 1
    by_kind: dict[str, dict] = {}
    for c in candidates:
        slot = by_kind.setdefault(c["kind"], {"count": 0, "seconds": 0.0, "high": 0})
        slot["count"] += 1
        slot["seconds"] += max(0.0, c["span"][1] - c["span"][0])
        slot["high"] += 1 if c["confidence"] == "high" else 0
    for slot in by_kind.values():
        slot["seconds"] = _r(slot["seconds"], 1)
    duration = float(timeline.get("duration_s") or (words[-1]["end_time"] if words else 0.0))
    return {
        "schema": DIGEST_SCHEMA_ID,
        "run_id": run_id,
        "timeline": {k: timeline.get(k) for k in ("name", "id", "fps", "start_frame")},
        "duration_s": _r(duration, 1),
        "source_fingerprint": source_fingerprint,
        "video_track": timeline.get("video_track"),
        "audio_track": timeline.get("audio_track"),
        "word_count": len(words),
        "speakers": speakers,
        "pause_min_s": _r(pause_min_s),
        "utterances": build_utterances(words),
        "candidates": candidates,
        "candidate_summary": by_kind,
        "items": _with_take_flags(with_take_stats(items, words, removed), take_evidence or []),
        "take_groups": take_groups or [],
        "take_evidence": take_evidence or [],
        "markers": markers or [],
        "unverified": unverified,
        "preset": preset or {},
        "stt": stt or {},
    }


#: Longest ``flags`` text on a take row.
FLAGS_MAX_CHARS = 120


def _with_take_flags(items: list[dict], evidence: list[dict]) -> list[dict]:
    """The item rows with ``flags``: what each take's delivery evidence found, one short string."""
    by_index: dict[int, str] = {}
    for g in evidence:
        for ci, t in (g.get("takes") or {}).items():
            text = "; ".join(t.get("flags") or [])
            if text:
                by_index[int(ci)] = (
                    text if len(text) <= FLAGS_MAX_CHARS else text[: FLAGS_MAX_CHARS - 1] + "…"
                )
    return [{**it, "flags": by_index.get(int(it["index"]), "")} for it in items]


def _take_evidence_view(groups: list[dict]) -> list[dict]:
    """The fluency figures per take in a group, small: an ordering and a caveat, never a pick.

    A take with delivery ``flags`` (clipping, noise, pace, low-confidence words) carries them.
    """
    keep = ("score", "fillers_per_min", "restarts", "longest_clean_run_s", "short", "flags")
    return [
        {
            "clip_indexes": g["clip_indexes"],
            "ranking": g["ranking"],
            "takes": {
                ci: {k: t[k] for k in keep if k in t and (k != "flags" or t[k])}
                for ci, t in g["takes"].items()
            },
            "caveat": g.get("caveat"),
        }
        for g in groups
    ]


def overview(digest: dict, page_words: int = PAGE_WORDS) -> dict:
    """The small head of a digest: what the timeline is, what was found, how to read the pages."""
    n = int(digest["word_count"])
    return {
        "schema": digest["schema"],
        "run_id": digest["run_id"],
        "timeline": digest["timeline"],
        "duration_s": digest["duration_s"],
        "source_fingerprint": digest["source_fingerprint"],
        "words": n,
        "speakers": digest["speakers"],
        "takes": len(digest["items"]),
        "take_groups": digest["take_groups"],
        "take_evidence": _take_evidence_view(digest.get("take_evidence") or []),
        "candidates": digest["candidate_summary"],
        "pause_min_s": digest["pause_min_s"],
        "preset": digest["preset"],
        "unverified": digest["unverified"],
        "stt": digest["stt"],
        "pages_at_default_size": max(1, -(-n // page_words)) if n else 1,
        "how_to_read": (
            "Each page lists utterances [first_word,last_word,start_s,end_s,speaker,text]; a plan "
            "addresses words by those indexes. candidates are cut points with evidence "
            "[id,kind,word_a,word_b,start_s,end_s,confidence,note]: filler/restart name words to "
            "remove, pause names the two words either side of a gap. Call cutmaster_cut_digest "
            "with start_word=next_start_word for the next page; detail='story' gives the text "
            "alone (half the tokens: read the whole story that way first, then the stretches you "
            "keep in full), detail='skim' shortens each utterance, detail='words' gives per-word "
            "times for a range. takes carry a caption when the local index "
            "(cutmaster_index_clips caption=true) has described the clip, and flags for clipping, noise, off pace."
        ),
    }


def digest_page(
    digest: dict,
    start_word: int = 0,
    max_words: int = PAGE_WORDS,
    detail: str = "full",
) -> dict:
    """One page of utterances (whole utterances, at least ``max_words`` words unless the end) from the cursor.

    ``detail``: ``full`` (utterances, candidates, takes, markers), ``skim`` (long utterances
    shortened), ``story`` (utterance rows ``[first_word, last_word, speaker, text]`` only: no
    times, candidates, takes or markers; about half the tokens of ``full``, for reading the
    whole transcript once before choosing which stretches to read in full).
    """
    if detail not in ("full", "skim", "story"):
        raise ValueError(
            "detail must be 'full', 'skim' or 'story' (use cutmaster_cut_digest detail='words' for words)"
        )
    uts = digest["utterances"]
    n = int(digest["word_count"])
    if n == 0:
        return {"range": None, "next_start_word": None, "utterances": []}
    start_word = max(0, min(int(start_word), n - 1))
    max_words = max(50, int(max_words))
    first = next(k for k, u in enumerate(uts) if u[1] >= start_word)
    taken: list[list] = []
    count = 0
    k = first
    while k < len(uts) and (not taken or count < max_words):
        taken.append(uts[k])
        count += uts[k][1] - uts[k][0] + 1
        k += 1
    lo, hi = taken[0][0], taken[-1][1]
    t_lo = 0.0 if first == 0 else float(taken[0][2])
    t_hi = float(uts[k][2]) if k < len(uts) else float("inf")
    rows = [list(u) for u in taken]
    if detail == "story":
        return {
            "range": [lo, hi],
            "next_start_word": hi + 1 if hi + 1 < n else None,
            "utterance_columns": STORY_COLUMNS,
            "utterances": [[r[0], r[1], r[4], r[5]] for r in rows],
        }
    if detail == "skim":
        for r in rows:
            r[5] = skim_text(r[5])
    cands = [candidate_row(c) for c in digest["candidates"] if lo <= c["words"][0] <= hi]
    takes = [take_row(it) for it in digest["items"] if t_lo <= float(it["start_s"]) < t_hi]
    marks = [m for m in digest["markers"] if t_lo <= float(m[0]) < t_hi]
    return {
        "range": [lo, hi],
        "next_start_word": hi + 1 if hi + 1 < n else None,
        "utterance_columns": UTTERANCE_COLUMNS,
        "utterances": rows,
        "candidate_columns": CANDIDATE_COLUMNS,
        "candidates": cands,
        "take_columns": TAKE_COLUMNS,
        "takes": takes,
        "markers": marks,
    }


def word_rows(words: list[dict], first: int, last: int, limit: int = 400) -> dict:
    """Per-word rows ``[index, word, start_s, end_s, speaker]`` for an inclusive range (at most ``limit``)."""
    n = len(words)
    if n == 0:
        return {"range": None, "words": []}
    first = max(0, min(int(first), n - 1))
    last = max(first, min(int(last), n - 1))
    truncated = last - first + 1 > limit
    if truncated:
        last = first + limit - 1
    return {
        "range": [first, last],
        "next_start_word": last + 1 if last + 1 < n else None,
        "columns": ["index", "word", "start_s", "end_s", "speaker"],
        "words": [
            [
                i,
                str(words[i]["word"]),
                _r(words[i]["start_time"], 3),
                _r(words[i]["end_time"], 3),
                str(words[i].get("speaker_id") or "S1"),
            ]
            for i in range(first, last + 1)
        ],
        "truncated": truncated,
    }
