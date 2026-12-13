"""The tightness axis (L8-E-009): how hard a cut tightens pauses.

One table maps ``generous`` / ``balanced`` / ``tight`` to the numbers the tightener, the
silence gate and the cut-point scorer share. Pure data, no imports from the pipeline, so
``media/silence_gate.py`` can use it without reaching into ``analysis/``.

``tight`` is the numbers the tightener always used (0.3 s block gap, no handle, no
punctuation scaling), so a preset that does not name a tightness produces the same cut as
before. ``generous`` is upstream's "first cuts run long" setting. The values for
``balanced`` and ``generous`` are ported heuristics (evidence INF) until they are listened to
on Ep01/Ep02.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Tightness = Literal["generous", "balanced", "tight"]

DEFAULT_TIGHTNESS: Tightness = "tight"

#: Floors from research/13 v2.69.0: a gate crossing is not a word boundary, so a cut on the
#: crossing clips the release of the word before it and eats the onset of the word after it.
MIN_GUARD_PRE_FRAMES = 2  # kept in front of a head (the onset of the next word)
MIN_GUARD_POST_FRAMES = 4  # kept after a tail (the release of the previous word)


@dataclass(frozen=True)
class TightnessSettings:
    #: Smallest inter-word gap that starts a new block in the tightener.
    block_gap_s: float
    #: Silence kept on each side of a removed pause.
    handle_s: float
    #: Block-gap multiplier when the pause follows ``. ? !`` (breathing room).
    sentence_multiplier: float
    #: Block-gap multiplier when the pause follows ``, ; :``.
    clause_multiplier: float
    #: Frames kept between a cut and the head (onset) that follows it.
    guard_pre_frames: int
    #: Frames kept between a tail (release) and the cut that follows it.
    guard_post_frames: int
    #: Shortest silence worth stripping, seconds.
    min_strip_s: float


TIGHTNESS_TABLE: dict[str, TightnessSettings] = {
    "tight": TightnessSettings(0.3, 0.0, 1.0, 1.0, 2, 4, 0.3),
    "balanced": TightnessSettings(0.3, 0.15, 2.5, 1.5, 3, 6, 0.4),
    "generous": TightnessSettings(0.45, 0.2, 3.0, 2.0, 4, 8, 0.6),
}


def tightness_settings(tightness: str | None) -> TightnessSettings:
    """Settings for ``tightness``; ``None`` is the default (``tight``); an unknown name raises."""
    name = tightness or DEFAULT_TIGHTNESS
    try:
        s = TIGHTNESS_TABLE[name]
    except KeyError:
        raise ValueError(
            f"unknown tightness {name!r}; expected one of {sorted(TIGHTNESS_TABLE)}"
        ) from None
    # The floors apply to every row, so a table edit cannot go below them.
    return TightnessSettings(
        s.block_gap_s,
        s.handle_s,
        s.sentence_multiplier,
        s.clause_multiplier,
        max(s.guard_pre_frames, MIN_GUARD_PRE_FRAMES),
        max(s.guard_post_frames, MIN_GUARD_POST_FRAMES),
        s.min_strip_s,
    )
