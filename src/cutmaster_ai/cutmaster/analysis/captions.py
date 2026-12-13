"""Caption generation — scrubbed words → caption lines → SRT / WebVTT, plus chapter text.

Two rule sets, chosen by output format (:func:`profile_for_format`):

``VERTICAL_SHORT`` (today's behaviour, and the default when no profile is given)
  - One line of ``≤ MAX_CHARS`` characters and ``≤ MAX_DURATION_S`` seconds of speech;
    whichever limit hits first ends the line.
  - Break points, in order: sentence punctuation (``. ? !``), clause punctuation
    (``, ; :`` once the line is 70% full), any inter-word gap longer than ``MAX_GAP_S``.

``HORIZONTAL`` (broadcast rules)
  - Blocks of up to 2 lines x 42 characters, at most 7 s, at least 0.833 s (extended into the
    following gap, or merged with a neighbour), at least 0.084 s between blocks.
  - A full block is cut at the best break in its back half: sentence end, then a pause of
    0.6 s or more, then clause punctuation, then the last word that fits. Wrapping never
    truncates text.
  - One-word and too-short blocks are merged into a neighbour or given a word from the
    previous block (orphan rebalance).

Both: a single word longer than a line is hard-wrapped into line-sized pieces, and an
angle-bracket run in the text is written with square brackets (``<laughs>`` becomes
``[laughs]``) because Resolve reads such runs in subtitle text as markup and strips them.

The algorithm is deterministic and pure — given the same words it always yields the same
lines. Integration callers are responsible for:
  - filtering the scrubbed transcript down to words that survived the cut
  - remapping each word's source-timeline timestamp to the NEW-timeline
    time domain (see ``execute._map_marker_to_new_timeline``) before
    calling :func:`build_caption_lines`.

The writers emit UTF-8 without a BOM and LF line endings, the format most platforms expect.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# Tunables — keep these as module-level constants so tests + configure-screen
# UI can read them without duplicating the numbers. They are the vertical_short profile.
MAX_CHARS = 32
MAX_DURATION_S = 4.0
MAX_GAP_S = 0.20  # 200 ms

SENTENCE_PUNCT = frozenset(".?!")
CLAUSE_PUNCT = frozenset(",;:")

_ANGLE_RUN = re.compile(r"<([^<>]*)>")


@dataclass(frozen=True)
class CaptionLine:
    """One rendered caption line in the NEW-timeline time domain."""

    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class CaptionProfile:
    """The numbers one output format captions by."""

    name: str
    max_chars: int  # per line
    max_lines: int
    max_duration_s: float
    max_gap_s: float  # a pause longer than this always ends the block
    min_duration_s: float = 0.0  # 0 = no minimum
    min_gap_s: float = 0.0  # 0 = blocks may touch
    pause_break_s: float = 0.6  # a pause this long is a preferred break (scored profiles)
    scored: bool = False  # cut a full block at its best break, not the last word that fits


VERTICAL_SHORT = CaptionProfile(
    name="vertical_short",
    max_chars=MAX_CHARS,
    max_lines=1,
    max_duration_s=MAX_DURATION_S,
    max_gap_s=MAX_GAP_S,
)

HORIZONTAL = CaptionProfile(
    name="horizontal",
    max_chars=42,
    max_lines=2,
    max_duration_s=7.0,
    max_gap_s=1.5,
    min_duration_s=0.833,
    min_gap_s=0.084,
    pause_break_s=0.6,
    scored=True,
)

PROFILES: dict[str, CaptionProfile] = {
    HORIZONTAL.name: HORIZONTAL,
    VERTICAL_SHORT.name: VERTICAL_SHORT,
    "square": replace(VERTICAL_SHORT, name="square"),
}


def profile_for_format(fmt: Any) -> CaptionProfile:
    """The profile for a ``FormatSpec`` (or its key): horizontal gets the broadcast rules,
    vertical and square keep the short-form rules. An unknown key falls back to vertical."""
    key = getattr(fmt, "key", fmt)
    return PROFILES.get(str(key), VERTICAL_SHORT)


# ---------------------------------------------------------------------------
# Words → tokens
# ---------------------------------------------------------------------------


@dataclass
class _Tok:
    text: str
    start: float
    end: float
    hard: bool = False  # a piece of a hard-wrapped word: always its own block


def _neutralise(text: str) -> str:
    """``<laughs>`` → ``[laughs]``: Resolve reads angle-bracket runs as markup and strips them."""
    return _ANGLE_RUN.sub(r"[\1]", text)


def _word_text(word: dict) -> str:
    return _neutralise(str(word.get("word", "")).strip())


def _tokens(words: list[dict], profile: CaptionProfile) -> list[_Tok]:
    out: list[_Tok] = []
    for w in words:
        text = _word_text(w)
        if not text:
            continue
        start = float(w["start_time"])
        end = float(w["end_time"])
        if len(text) <= profile.max_chars:
            out.append(_Tok(text, start, end))
            continue
        # Longer than a line: cut into line-sized pieces, the word's time shared by length.
        pieces = [text[i : i + profile.max_chars] for i in range(0, len(text), profile.max_chars)]
        total = len(text)
        done = 0
        for piece in pieces:
            a = start + (end - start) * done / total
            done += len(piece)
            b = start + (end - start) * done / total
            out.append(_Tok(piece, a, b, hard=True))
    return out


def _ends_with(text: str, punct: frozenset[str]) -> bool:
    if not text:
        return False
    # Handle trailing quote/close-paren: peek past them.
    for ch in reversed(text):
        if ch.isalnum():
            return False
        if ch in punct:
            return True
    return False


def _joined_length(current: str, next_word: str) -> int:
    if not current:
        return len(next_word)
    return len(current) + 1 + len(next_word)  # +1 for the joining space


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def _chunk_legacy(tokens: list[_Tok], profile: CaptionProfile) -> list[list[_Tok]]:
    """The original single-line chunker (kept byte-for-byte in behaviour)."""
    blocks: list[list[_Tok]] = []
    buffer: list[_Tok] = []
    line_start_s: float | None = None
    prev_end_s: float | None = None
    current_text = ""

    def flush() -> None:
        nonlocal buffer, line_start_s, current_text
        if buffer:
            blocks.append(buffer)
        buffer = []
        line_start_s = None
        current_text = ""

    for t in tokens:
        # A piece of a hard-wrapped word is a block of its own.
        if t.hard:
            flush()
            blocks.append([t])
            prev_end_s = None
            continue

        # Gap-break: if the incoming word sits past MAX_GAP_S from the
        # buffer's last word, close the current line before appending.
        if prev_end_s is not None and buffer and (t.start - prev_end_s) > profile.max_gap_s:
            flush()

        candidate_len = _joined_length(current_text, t.text)
        would_overflow_chars = candidate_len > profile.max_chars
        would_overflow_time = (
            line_start_s is not None and (t.end - line_start_s) > profile.max_duration_s
        )

        if buffer and (would_overflow_chars or would_overflow_time):
            flush()

        if not buffer:
            line_start_s = t.start
            current_text = t.text
        else:
            current_text = f"{current_text} {t.text}"

        buffer.append(t)
        prev_end_s = t.end

        # Preferred break: sentence punctuation ends the line aggressively.
        if _ends_with(t.text, SENTENCE_PUNCT):
            flush()
            prev_end_s = None
            continue

        # Secondary break: clause punctuation flushes if we're already past
        # the soft char budget. Avoids over-aggressive commas.
        if _ends_with(t.text, CLAUSE_PUNCT) and len(current_text) >= int(profile.max_chars * 0.7):
            flush()
            prev_end_s = None

    flush()
    return blocks


def _wrap(texts: list[str], profile: CaptionProfile) -> list[str] | None:
    """Wrap words into at most ``max_lines`` lines of at most ``max_chars``; None if they do not fit."""
    joined = " ".join(texts)
    if len(joined) <= profile.max_chars:
        return [joined]
    if profile.max_lines < 2:
        return None
    if profile.max_lines == 2:
        best: tuple[tuple[int, int], int] | None = None
        for i in range(1, len(texts)):
            a, b = " ".join(texts[:i]), " ".join(texts[i:])
            if len(a) > profile.max_chars or len(b) > profile.max_chars:
                continue
            punct = 1 if _ends_with(texts[i - 1], SENTENCE_PUNCT | CLAUSE_PUNCT) else 0
            key = (punct, -abs(len(a) - len(b)))
            if best is None or key > best[0]:
                best = (key, i)
        if best is None:
            return None
        i = best[1]
        return [" ".join(texts[:i]), " ".join(texts[i:])]
    lines: list[str] = []
    cur = ""
    for text in texts:
        if cur and len(cur) + 1 + len(text) > profile.max_chars:
            lines.append(cur)
            cur = text
        else:
            cur = f"{cur} {text}".strip()
    lines.append(cur)
    return lines if len(lines) <= profile.max_lines else None


def _fits(block: list[_Tok], profile: CaptionProfile) -> bool:
    if block[-1].end - block[0].start > profile.max_duration_s:
        return False
    return _wrap([t.text for t in block], profile) is not None


def _break_score(left: _Tok, right: _Tok | None, profile: CaptionProfile) -> int:
    if _ends_with(left.text, SENTENCE_PUNCT):
        return 3
    if right is not None and right.start - left.end >= profile.pause_break_s:
        return 2
    if _ends_with(left.text, CLAUSE_PUNCT):
        return 1
    return 0


def _best_cut(cur: list[_Tok], nxt: _Tok, profile: CaptionProfile) -> int:
    """How many words of the full block ``cur`` stay in it: the best-scored break in its back half
    (ties go to the later one, so with no punctuation or pause it is the last word that fits)."""
    lo = max(1, math.ceil(len(cur) * 0.5))
    best_k, best_score = len(cur), -1
    for k in range(lo, len(cur) + 1):
        right = cur[k] if k < len(cur) else nxt
        score = _break_score(cur[k - 1], right, profile)
        if score >= best_score:
            best_k, best_score = k, score
    return best_k


def _chunk_scored(tokens: list[_Tok], profile: CaptionProfile) -> list[list[_Tok]]:
    blocks: list[list[_Tok]] = []
    cur: list[_Tok] = []
    for t in tokens:
        if cur and (t.hard or cur[-1].hard or t.start - cur[-1].end > profile.max_gap_s):
            blocks.append(cur)
            cur = []
        while cur and not _fits([*cur, t], profile):
            k = _best_cut(cur, t, profile)
            blocks.append(cur[:k])
            cur = cur[k:]
        cur.append(t)
        if _ends_with(t.text, SENTENCE_PUNCT) or t.hard:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def _short(block: list[_Tok], profile: CaptionProfile) -> bool:
    return len(block) == 1 or (block[-1].end - block[0].start) < profile.min_duration_s


def _mergeable(a: list[_Tok], b: list[_Tok], profile: CaptionProfile) -> bool:
    return (
        not a[-1].hard
        and not b[0].hard
        and b[0].start - a[-1].end <= profile.max_gap_s
        and _fits([*a, *b], profile)
    )


def _rebalance(blocks: list[list[_Tok]], profile: CaptionProfile) -> list[list[_Tok]]:
    """Merge one-word and too-short blocks into the nearer neighbour; failing that, give a
    lone word the last word of the block before it."""
    blocks = [list(b) for b in blocks]
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if not _short(b, profile) or b[0].hard:
            i += 1
            continue
        prev = blocks[i - 1] if i > 0 else None
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        options = []
        if prev is not None and _mergeable(prev, b, profile):
            options.append((b[0].start - prev[-1].end, 0))
        if nxt is not None and _mergeable(b, nxt, profile):
            options.append((nxt[0].start - b[-1].end, 1))
        if options:
            _, side = min(options)
            if side == 0:
                blocks[i - 1] = [*prev, *b]  # type: ignore[misc]
                del blocks[i]
                i = max(i - 1, 0)
            else:
                blocks[i] = [*b, *nxt]  # type: ignore[misc]
                del blocks[i + 1]
            continue
        if (
            len(b) == 1
            and prev is not None
            and len(prev) >= 3
            and not prev[-1].hard
            and _fits([prev[-1], *b], profile)
        ):
            blocks[i - 1] = prev[:-1]
            blocks[i] = [prev[-1], *b]
        i += 1
    return blocks


# ---------------------------------------------------------------------------
# Blocks → lines
# ---------------------------------------------------------------------------


def _to_line(block: list[_Tok], profile: CaptionProfile) -> CaptionLine | None:
    texts = [t.text for t in block if t.text]
    if not texts:
        return None
    wrapped = _wrap(texts, profile)
    text = "\n".join(wrapped) if wrapped is not None else " ".join(texts)
    return CaptionLine(start_s=block[0].start, end_s=block[-1].end, text=text)


def _apply_timing(lines: list[CaptionLine], profile: CaptionProfile) -> list[CaptionLine]:
    """Keep ``min_gap_s`` between blocks, then stretch a short block into the gap after it."""
    out = list(lines)
    if profile.min_gap_s > 0:
        for i in range(len(out) - 1):
            limit = out[i + 1].start_s - profile.min_gap_s
            if out[i].end_s > limit and limit > out[i].start_s:
                out[i] = replace(out[i], end_s=limit)
    if profile.min_duration_s > 0:
        for i, line in enumerate(out):
            if line.end_s - line.start_s >= profile.min_duration_s:
                continue
            room = out[i + 1].start_s - profile.min_gap_s if i + 1 < len(out) else math.inf
            end = min(line.start_s + profile.min_duration_s, max(room, line.end_s))
            out[i] = replace(line, end_s=end)
    return out


def build_caption_lines(
    words: list[dict], profile: CaptionProfile | None = None
) -> list[CaptionLine]:
    """Group timestamped words into readable caption lines.

    ``words`` must be a list of dicts shaped like the STT output
    (``{"word": str, "start_time": float, "end_time": float, ...}``).
    Timestamps should already be in the target (new-timeline) domain.
    The function itself does not remap times.

    ``profile`` picks the rules (:func:`profile_for_format`); ``None`` is ``VERTICAL_SHORT``,
    the behaviour before profiles existed.
    """
    profile = profile or VERTICAL_SHORT
    tokens = _tokens(words, profile)
    if not tokens:
        return []

    if profile.scored:
        blocks = _chunk_scored(tokens, profile)
        if profile.min_duration_s > 0:
            blocks = _rebalance(blocks, profile)
    else:
        blocks = _chunk_legacy(tokens, profile)

    lines = [ln for ln in (_to_line(b, profile) for b in blocks) if ln is not None]
    return _apply_timing(lines, profile)


# ---------------------------------------------------------------------------
# SRT / WebVTT emitters
# ---------------------------------------------------------------------------


def _clock(seconds: float, sep: str) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))  # carry first: 59.9996 s is 01:00,000, not 00:60,000
    hours, rem_ms = divmod(total_ms, 3600 * 1000)
    minutes, rem_ms = divmod(rem_ms, 60 * 1000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def _format_srt_timestamp(seconds: float) -> str:
    """``1.234`` → ``00:00:01,234`` (SRT-style, comma decimal)."""
    return _clock(seconds, ",")


def _format_vtt_timestamp(seconds: float) -> str:
    """``1.234`` → ``00:00:01.234`` (WebVTT, period decimal)."""
    return _clock(seconds, ".")


def render_srt(lines: list[CaptionLine]) -> str:
    """Render caption lines into an SRT-formatted string.

    Output uses LF line endings and no BOM. Empty ``lines`` yields an
    empty string (callers can decide whether to write the file).
    """
    out: list[str] = []
    for i, line in enumerate(lines, start=1):
        out.append(str(i))
        out.append(f"{_format_srt_timestamp(line.start_s)} --> {_format_srt_timestamp(line.end_s)}")
        out.append(line.text)
        out.append("")
    return "\n".join(out)


def _vtt_text(text: str) -> str:
    """Cue text: ``&`` and ``<`` are markup in WebVTT; a blank line would end the cue."""
    text = text.replace("&", "&amp;").replace("<", "&lt;")
    return "\n".join(part for part in text.split("\n") if part.strip())


def render_vtt(lines: list[CaptionLine]) -> str:
    """Render caption lines into WebVTT (``WEBVTT`` header, ``.`` decimals, LF, no BOM).

    Empty ``lines`` yields an empty string, like :func:`render_srt`.
    """
    if not lines:
        return ""
    out: list[str] = ["WEBVTT", ""]
    for line in lines:
        out.append(f"{_format_vtt_timestamp(line.start_s)} --> {_format_vtt_timestamp(line.end_s)}")
        out.append(_vtt_text(line.text))
        out.append("")
    return "\n".join(out)


def _write(text: str, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_srt(lines: list[CaptionLine], path: Path | str) -> Path:
    """Write an SRT file. Returns the resolved path.

    Parent directories are created on demand. File is written UTF-8
    without a BOM. Overwrites existing files.
    """
    return _write(render_srt(lines), path)


def write_vtt(lines: list[CaptionLine], path: Path | str) -> Path:
    """Write a WebVTT file. Same rules as :func:`write_srt`."""
    return _write(render_vtt(lines), path)


# ---------------------------------------------------------------------------
# YouTube chapter text
# ---------------------------------------------------------------------------

#: YouTube ignores a chapter list whose entries sit closer together than this.
MIN_CHAPTER_GAP_S = 30.0


def _chapter_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _chapter_field(chapter: Any, name: str) -> Any:
    return chapter.get(name) if isinstance(chapter, dict) else getattr(chapter, name, None)


def format_youtube_chapters(
    chapters: list[Any],
    *,
    min_gap_s: float = MIN_CHAPTER_GAP_S,
    title_for: Callable[[int], str] = lambda n: f"Chapter {n}",
) -> str:
    """``MM:SS Title`` lines for a video description, from the theme analysis's chapters.

    ``chapters`` are ``themes.Chapter`` objects or dicts with ``start_s`` and ``title``
    (times in the final video's clock). They are sorted by start; the first line is forced to
    ``00:00`` (YouTube requires it); a chapter closer than ``min_gap_s`` (30 s) to the one
    before it is dropped. Times of an hour or more read ``H:MM:SS``. No model call is made.
    Returns ``""`` for no chapters.
    """
    rows: list[tuple[float, str]] = []
    for ch in chapters or []:
        start = _chapter_field(ch, "start_s")
        if start is None:
            continue
        title = " ".join(str(_chapter_field(ch, "title") or "").split())
        rows.append((float(start), title))
    rows.sort(key=lambda r: r[0])

    kept: list[tuple[float, str]] = []
    for start, title in rows:
        if not kept:
            kept.append((0.0, title or title_for(1)))
            continue
        if start - kept[-1][0] < min_gap_s:
            continue
        kept.append((start, title or title_for(len(kept) + 1)))
    return "\n".join(f"{_chapter_clock(start)} {title}" for start, title in kept)
