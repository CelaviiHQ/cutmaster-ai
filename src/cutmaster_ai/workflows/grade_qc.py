"""Grade QC and colour planning from decoded frames (L4-W-002 .. W-005, W-007).

Numbers instead of opinions: ``assess_grade`` flags damage in a graded frame (flat, washed out,
milky, noisy, clipped, crushed, posterized, banded), ``grade_loop`` backs a look LUT off toward
identity until the assessment is clean, ``measure_frame`` reads colour numbers off one frame, and
``plan_prebalance`` / ``plan_reference_match`` propose neutral or reference-matched lift and gain
per clip.  The two planners only plan: nothing here writes a grade, and the apply step is the
caller's (L4-O-005).

Plain functions (``assess_grade``, ``grade_loop``, ``measure_frame``, ``plan_prebalance``,
``plan_reference_match``) are what other lanes import; the ``cutmaster_*`` tools are thin wrappers.
The pixel work is in ``utils/image_qc.py`` and needs the optional ``[qc]`` extra (numpy); the flag
logic, the planners and their guardrails do not.

The pre-balance and reference-match planners are ported from ``samuelgursky/davinci-resolve-mcp``
v5.14.48 (``src/utils/prebalance.py`` and ``reference_match.py``, MIT License, Copyright (c) Samuel
Gursky), with the same guardrail: only ``ALLOWED_OPERATIONS`` may appear in a plan, and
``FORBIDDEN_OPERATIONS`` names why the rest may not.  The reference-match planner calls the same
``validate_plan``, so it cannot permit what the pre-balance one forbids.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
from collections.abc import Mapping, Sequence

from ..config import mcp
from ..errors import InvalidAddress, ResolveError, safe_resolve_call
from ..resolve import _boilerplate
from ..tools.color import is_gradeable, pick_gradeable_item, resolve_graph
from ..tools.lut_files import LutFormatError, attenuate_cube, install_lut_checked
from ..tools.lut_registry import require_lut_applied, set_lut_staged
from ..utils import image_qc, media, paths

DEFAULT_QC_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports", "grade-qc")

# ---------------------------------------------------------------------------
# W-002 assess, W-007 measure: plain functions over utils/image_qc
# ---------------------------------------------------------------------------


def assess_grade(
    *,
    graded_path: str = "",
    source_path: str = "",
    lut_path: str = "",
    working_space: str = "rec709",
) -> dict:
    """Damage report for a graded frame: ``{acceptable, flags, ...}``; see ``cutmaster_assess_grade``.

    ``graded_path`` + ``source_path`` compares a result with its source; ``source_path`` +
    ``lut_path`` pushes the source through the LUT by ffmpeg and compares; ``graded_path`` alone
    runs the checks that need no source.  Raises ``ImageQcError`` for a non-display-referred
    ``working_space`` or when numpy or ffmpeg is missing.
    """
    return image_qc.assess(
        graded_path=graded_path,
        source_path=source_path,
        lut_path=lut_path,
        working_space=working_space,
    )


def measure_frame(image_path: str, *, mask_path: str = "", working_space: str = "rec709") -> dict:
    """Colour numbers of one decoded frame (and inside a mask); see ``cutmaster_measure_frame``."""
    return image_qc.measure(image_path, mask_path=mask_path, working_space=working_space)


@mcp.tool
@safe_resolve_call
def cutmaster_assess_grade(
    graded_path: str = "",
    source_path: str = "",
    lut_path: str = "",
    working_space: str = "rec709",
) -> str:
    """Check a graded frame for damage: flat, washed out, milky, noisy, clipped, crushed, posterized or banded.

    Measured on a decoded frame (a viewer or render export), never on a simulated transform. Give
    ``graded_path`` with ``source_path`` (the same frame before the grade) to compare them, or
    ``source_path`` with ``lut_path`` to push the source through the LUT with ffmpeg and compare;
    a graded frame alone runs only the clipped, crushed and milky checks. Every flag carries a
    remedy; ``acceptable`` means no flags, not that the look is good. Thresholds are advisory and
    the raw measurements are returned. Display-referred frames only: a log frame is refused.
    Needs the ``[qc]`` extra (numpy) and ffmpeg.

    Args:
        graded_path: Image of the graded result.
        source_path: Image of the ungraded frame.
        lut_path: LUT file (absolute) applied to ``source_path`` instead of ``graded_path``.
        working_space: Declared encoding of the frame(s): rec709, srgb, bt709, display_p3 or rec1886.
    """
    return json.dumps(
        assess_grade(
            graded_path=graded_path,
            source_path=source_path,
            lut_path=lut_path,
            working_space=working_space,
        ),
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_measure_frame(
    image_path: str, mask_path: str = "", working_space: str = "rec709"
) -> str:
    """Read mean R, G, B, R minus B, mean luma and the shadow and highlight ends off one frame, optionally inside a mask.

    For checking a colour change with numbers: measure a frame before and after a grade change.
    Means are 0..1 and 0..255; luma uses Rec.709 weights on code values; the shadow and highlight
    ends are the 1st and 99th luma percentile. With ``mask_path`` (an image, non-zero pixels are
    inside) the mask's pixel count and the same numbers inside it are added. Display-referred
    frames only: a log frame is refused. Needs the ``[qc]`` extra (numpy) and ffmpeg.

    Args:
        image_path: Image to measure.
        mask_path: Optional mask image; one of another size is resampled to the frame's.
        working_space: Declared encoding of the frame: rec709, srgb, bt709, display_p3 or rec1886.
    """
    return json.dumps(
        measure_frame(image_path, mask_path=mask_path, working_space=working_space), indent=2
    )


# ---------------------------------------------------------------------------
# W-003 grade loop
# ---------------------------------------------------------------------------


def _attempt_file(lut_path: str, strength: float, out_dir: str) -> str:
    """The LUT file for one attempt: the original at 1.0, else an attenuated copy in ``out_dir``."""
    if strength >= 1.0:
        return lut_path
    if os.path.splitext(lut_path)[1].lower() != ".cube":
        raise LutFormatError(lut_path, None, "format", "only a .cube LUT can be attenuated")
    text, _ = attenuate_cube(lut_path, strength)
    stem = os.path.splitext(os.path.basename(lut_path))[0]
    name = f"{stem}-att{round(strength * 100):03d}.cube"
    return paths.write_atomically(os.path.join(out_dir, name), text)


def grade_loop(
    source_path: str,
    lut_path: str,
    *,
    working_space: str = "rec709",
    max_tries: int = 3,
    decay: float = 0.8,
    floor: float = 0.5,
    out_dir: str = "",
) -> dict:
    """Assess a look LUT on a source frame and back it off toward identity until it passes.

    Strength starts at 1.0 and is multiplied by ``decay`` after each flagged attempt, never below
    ``floor``, for at most ``max_tries`` attempts; a strength below 1 is a ``.cube`` blended toward
    identity (``attenuate_cube``) and written to ``out_dir``.  Returns ``status`` ``accepted`` with
    the first clean attempt as ``chosen``, or ``needs_human`` with ``chosen`` null and the attempt
    with the fewest flags as ``closest``: a flagged result is never reported as acceptable.
    Nothing is written to Resolve.
    """
    if not isinstance(max_tries, int) or isinstance(max_tries, bool) or not 1 <= max_tries <= 10:
        raise InvalidAddress("max_tries must be an integer from 1 to 10")
    if not 0.0 < decay < 1.0:
        raise InvalidAddress("decay must be above 0 and below 1")
    if not 0.0 < floor <= 1.0:
        raise InvalidAddress("floor must be above 0 and at most 1")
    lut_path = os.path.expanduser(lut_path)
    out_dir = out_dir or os.path.join(
        DEFAULT_QC_DIR, "loop-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    attempts: list[dict] = []
    stopped = f"{max_tries} attempts used"
    strength = 1.0
    chosen = None
    for number in range(1, max_tries + 1):
        if strength < 1.0:
            os.makedirs(out_dir, exist_ok=True)
        try:
            attempt_lut = _attempt_file(lut_path, strength, out_dir)
        except LutFormatError as exc:
            stopped = f"the LUT cannot be attenuated: {exc}"
            break
        report = assess_grade(
            source_path=source_path, lut_path=attempt_lut, working_space=working_space
        )
        row = {
            "try": number,
            "strength": round(strength, 4),
            "lut_file": attempt_lut,
            "acceptable": bool(report["acceptable"]),
            "flags": [f["id"] for f in report["flags"]],
            "flag_detail": report["flags"],
            "grade_shift_delta_e2000": report.get("grade_shift_delta_e2000"),
        }
        attempts.append(row)
        if row["acceptable"]:
            chosen = row
            break
        lower = max(floor, strength * decay)
        if lower >= strength - 1e-9:
            stopped = f"strength is at the floor ({floor})"
            break
        strength = lower
    status = "accepted" if chosen else "needs_human"
    closest = None
    if not chosen and attempts:
        closest = min(attempts, key=lambda a: (len(a["flags"]), -a["strength"]))
    result = {
        "status": status,
        "chosen": chosen,
        "closest": closest,
        "attempts": attempts,
        "stopped": None if chosen else stopped,
        "settings": {"max_tries": max_tries, "decay": decay, "floor": floor},
        "source_path": source_path,
        "lut_path": lut_path,
        "out_dir": out_dir if os.path.isdir(out_dir) else None,
    }
    if chosen:
        result["manifest"] = {
            "action": "set_lut",
            "lut_file": chosen["lut_file"],
            "strength": chosen["strength"],
            "how": "cutmaster_install_lut then cutmaster_set_lut, or run again with dry_run=False",
        }
    else:
        result["note"] = (
            "Every attempt was flagged. Nothing is recommended for applying; "
            "`closest` is the attempt with the fewest flags, for a person to judge."
        )
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_grade_loop(
    source_path: str,
    lut_path: str,
    working_space: str = "rec709",
    max_tries: int = 3,
    decay: float = 0.8,
    floor: float = 0.5,
    dry_run: bool = True,
    out_dir: str = "",
    node_index: int = 1,
    timeline_item_id: str = "",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
) -> str:
    """Try a look LUT on a source frame, check it for damage, and back it off toward identity until it is clean.

    Pushes ``source_path`` through the LUT with ffmpeg and runs ``cutmaster_assess_grade`` on it;
    on a flag, blends the LUT toward identity (strength x ``decay``, never below ``floor``) and
    tries again, up to ``max_tries``. Returns ``accepted`` with the first clean attempt, or
    ``needs_human``: a flagged result is never called acceptable. By default it only returns the
    manifest. With ``dry_run=False`` an accepted LUT is installed under ``<master>/MCP/`` and
    set on ``node_index`` of the clip, read back, and the node's previous LUT is returned. A
    strength below 1 needs a 3D .cube with a 0 to 1 input range. Needs the ``[qc]`` extra and ffmpeg.

    Args:
        source_path: Image of the ungraded frame the look will be seen on.
        lut_path: The look LUT (absolute path).
        working_space: Declared encoding of the frame: rec709, srgb, bt709, display_p3 or rec1886.
        max_tries: Attempts, 1 to 10.
        decay: Strength multiplier after a flagged attempt (0 to 1, exclusive).
        floor: Lowest strength to try.
        dry_run: True (default) writes nothing to Resolve.
        out_dir: Where attenuated copies go (default a dated folder under resolve-exports/grade-qc).
        node_index: 1-based node that receives the LUT (dry_run=False only).
        timeline_item_id: Unique id of the clip (dry_run=False only; wins over track/index).
        track_type: Track type (dry_run=False only).
        track_index: 1-based track index (dry_run=False only).
        item_index: 1-based item position on the track (dry_run=False only).
    """
    result = grade_loop(
        source_path,
        lut_path,
        working_space=working_space,
        max_tries=max_tries,
        decay=decay,
        floor=floor,
        out_dir=paths.confine_output_path(out_dir) if out_dir else "",
    )
    result["dry_run"] = dry_run
    result["applied"] = None
    if not dry_run:
        if result["status"] != "accepted":
            result["apply_note"] = "nothing applied: no attempt passed"
        else:
            _, project, _ = _boilerplate()
            _, item, _ = pick_gradeable_item(
                project, track_type, track_index, item_index, timeline_item_id
            )
            graph = resolve_graph(project, item, False, 1)
            previous = graph.GetLUT(node_index) or ""
            installed = install_lut_checked(
                result["chosen"]["lut_file"], overwrite=True, project=project
            )
            outcome = require_lut_applied(
                set_lut_staged(
                    resolve_graph(project, item, False, 1),
                    node_index,
                    installed["set_lut_path"],
                    project=project,
                )
            )
            result["applied"] = {
                "item_id": item.GetUniqueId(),
                "node_index": node_index,
                "set_lut_path": installed["set_lut_path"],
                "readback": outcome["readback"],
                "verified": outcome["verified"],
                "previous_lut": previous,
            }
    return json.dumps(result, indent=2, default=str)


# ---------------------------------------------------------------------------
# W-004, W-005 planners: neutral balance and reference match (pure)
# ---------------------------------------------------------------------------

#: The only operations a plan may contain; anything else is creative and belongs to the colorist.
ALLOWED_OPERATIONS = frozenset({"lift", "gain", "gamma_master", "legal_limit"})
FORBIDDEN_OPERATIONS = {
    "curves": "curves are look development, not balance",
    "vignette": "a vignette is a creative choice about where the eye goes",
    "saturation": "saturation is taste; balance does not touch it",
    "qualifier": "secondaries are beyond an assistant's technical scope",
    "power_window": "windows are creative isolation, not correction",
    "hue_shift": "shifting hue is grading",
    "midtone_neutralize": (
        "skin is warm and belongs near 11 o'clock on the vectorscope; "
        "neutralizing midtones makes everyone grey"
    ),
}
#: Broadcast-legal limits, 0..1 (Rec.709 10-bit 64..940).
LEGAL_BLACK = 0.0625
LEGAL_WHITE = 0.918
BALANCE_NODE_LABEL = "ASST: Balance"
MATCH_NODE_LABEL = "ASST: Match to ref"
#: Targets in 0..1: legal video leaves headroom, and a black point at 0 crushes shadow detail.
TARGET_BLACK = 0.02
TARGET_WHITE = 0.92
CLIP_WARN_FRACTION = 0.02
CRUSH_WARN_FRACTION = 0.02
#: Corrections smaller than this are noise in the node tree.
MIN_MEANINGFUL_ADJUSTMENT = 0.004
#: How close to the targets already counts as "there".
TARGET_TOLERANCE = 0.03
#: Tonal-range dissimilarity above which a reference match is low confidence.
DISSIMILARITY_WARN = 0.25
_CHANNELS = ("r", "g", "b")


class GuardrailViolation(ResolveError):
    """A plan contains an operation a pre-balance may not make."""

    code = "GUARDRAIL_VIOLATION"
    category = "refused"


def channel_levels(percentiles: Mapping[str, Mapping[str, float]]) -> dict:
    """Per-channel ``black``, ``white``, ``clipped_fraction``, ``crushed_fraction`` plus the spreads.

    ``percentiles``: ``{"r": {"black", "white", "clipped", "crushed"}, ...}`` with values in 0..1.
    """
    out: dict = {}
    for channel in _CHANNELS:
        row = percentiles.get(channel) or {}
        out[channel] = {
            "black": float(row.get("black", 0.0)),
            "white": float(row.get("white", 1.0)),
            "clipped_fraction": float(row.get("clipped", 0.0)),
            "crushed_fraction": float(row.get("crushed", 0.0)),
        }
    blacks = [out[c]["black"] for c in _CHANNELS]
    whites = [out[c]["white"] for c in _CHANNELS]
    out["black_spread"] = round(max(blacks) - min(blacks), 5)
    out["white_spread"] = round(max(whites) - min(whites), 5)
    return out


def validate_plan(plan: Mapping) -> None:
    """Refuse a plan that strays outside neutral technical correction."""
    for name in plan.get("operations") or {}:
        if name in FORBIDDEN_OPERATIONS:
            raise GuardrailViolation(f"a plan may not use {name!r}: {FORBIDDEN_OPERATIONS[name]}")
        if name not in ALLOWED_OPERATIONS:
            raise GuardrailViolation(
                f"a plan proposed an unrecognized operation {name!r}; "
                f"allowed: {', '.join(sorted(ALLOWED_OPERATIONS))}"
            )


def propose_balance(levels: Mapping) -> dict:
    """Lift and gain that align the channel bottoms and set the end points (black first)."""
    within = all(
        abs(levels[c]["black"] - TARGET_BLACK) <= TARGET_TOLERANCE
        and abs(levels[c]["white"] - TARGET_WHITE) <= TARGET_TOLERANCE
        for c in _CHANNELS
    )
    if within:
        return {
            "node_label": BALANCE_NODE_LABEL,
            "operations": {
                "lift": dict.fromkeys(_CHANNELS, 0.0),
                "gain": dict.fromkeys(_CHANNELS, 1.0),
            },
            "reasons": [
                "Already balanced within tolerance: no correction proposed. A node per shot "
                "that changes nothing makes the colorist check every one to find the few that mattered."
            ],
            "midtones": "untouched: nothing to correct",
            "no_op": True,
        }
    lift = {c: round(TARGET_BLACK - levels[c]["black"], 5) for c in _CHANNELS}
    gain = {}
    for c in _CHANNELS:
        span = levels[c]["white"] + lift[c] - TARGET_BLACK
        gain[c] = round((TARGET_WHITE - TARGET_BLACK) / span, 5) if span > 1e-6 else 1.0
    reasons = []
    biggest = max(_CHANNELS, key=lambda c: abs(lift[c]))
    if abs(lift[biggest]) >= MIN_MEANINGFUL_ADJUSTMENT:
        reasons.append(
            f"Black balance: {biggest.upper()} moved {lift[biggest]:+.3f} to align the channel "
            f"bottoms on the parade (spread was {levels['black_spread']:.3f})."
        )
    if any(abs(gain[c] - 1.0) >= MIN_MEANINGFUL_ADJUSTMENT for c in _CHANNELS):
        reasons.append(
            f"White balance: gain set per channel to bring the top of the range to "
            f"{TARGET_WHITE:.2f} without clipping (white spread was {levels['white_spread']:.3f})."
        )
    if not reasons:
        reasons.append("Already balanced within tolerance: no correction proposed.")
    return {
        "node_label": BALANCE_NODE_LABEL,
        "operations": {
            "lift": lift,
            "gain": gain,
            "legal_limit": {"black": LEGAL_BLACK, "white": LEGAL_WHITE},
        },
        "reasons": [
            *reasons,
            f"Legal limiter from the first node ({LEGAL_BLACK:.3f}-{LEGAL_WHITE:.3f}), not added at delivery.",
        ],
        "midtones": (
            "untouched by design: skin is warm and belongs near 11 o'clock on the vectorscope; "
            "neutralizing midtones would make everyone grey"
        ),
    }


def detect_problems(levels: Mapping) -> list[dict]:
    """What a grade cannot fix, flagged and never papered over."""
    problems = []
    for c in _CHANNELS:
        if levels[c]["clipped_fraction"] > CLIP_WARN_FRACTION:
            problems.append(
                {
                    "type": "TECH",
                    "channel": c,
                    "description": (
                        f"{levels[c]['clipped_fraction'] * 100:.1f}% of the {c.upper()} channel is "
                        "clipped at the top: that detail is not in the file and no grade recovers it"
                    ),
                }
            )
        if levels[c]["crushed_fraction"] > CRUSH_WARN_FRACTION:
            problems.append(
                {
                    "type": "TECH",
                    "channel": c,
                    "description": (
                        f"{levels[c]['crushed_fraction'] * 100:.1f}% of the {c.upper()} channel is "
                        "crushed at the bottom"
                    ),
                }
            )
    if levels["black_spread"] > 0.08:
        problems.append(
            {
                "type": "CREATIVE",
                "channel": "all",
                "description": (
                    f"Black spread is {levels['black_spread']:.3f}: a strong colour cast in the "
                    "shadows. Balanced on the assumption it is unintended; if it was asked for, "
                    "leave this correction out"
                ),
            }
        )
    return problems


def group_by_setup(clips: Sequence[Mapping]) -> dict[str, list]:
    """Group clips by ``setup`` (reel or folder), else ``scene``, else ``ungrouped``."""
    groups: dict[str, list] = {}
    for clip in clips:
        groups.setdefault(str(clip.get("setup") or clip.get("scene") or "ungrouped"), []).append(
            clip
        )
    return groups


def pick_hero(group: Sequence[Mapping]) -> Mapping | None:
    """The clip the rest of a setup is judged against: longest on screen, then widest range."""
    if not group:
        return None

    def score(clip: Mapping):
        levels = clip.get("levels") or {}
        span = (
            max((levels[c]["white"] - levels[c]["black"] for c in _CHANNELS), default=0.0)
            if levels
            else 0.0
        )
        return (float(clip.get("duration_seconds") or 0.0), span)

    return max(group, key=score)


def plan_prebalance(clips: Sequence[Mapping]) -> dict:
    """Per-clip neutral balance plan, grouped by setup, hero named.  Plans only; writes nothing.

    Each clip: ``{"name", "duration_seconds", "setup" | "scene", "levels"}`` with ``levels`` from
    ``channel_levels``.  A clip without levels is listed under ``unanalyzed``, never as balanced.
    """
    if not clips:
        raise InvalidAddress("no clips to plan")
    groups = group_by_setup(clips)
    plans, unanalyzed, flagged = [], [], []
    for setup, group in sorted(groups.items()):
        measured = [c for c in group if c.get("levels")]
        for clip in group:
            if not clip.get("levels"):
                unanalyzed.append(
                    {
                        "clip": clip.get("name"),
                        "setup": setup,
                        "reason": clip.get("error")
                        or "no levels measured: NOT balanced, and not certified balanced",
                    }
                )
        hero = pick_hero(measured)
        for clip in measured:
            balance = propose_balance(clip["levels"])
            validate_plan(balance)
            problems = detect_problems(clip["levels"])
            flagged += [
                {
                    "clip": clip.get("name"),
                    "marker_note": f"ASST: {p['type']} - {p['description']}",
                    **p,
                }
                for p in problems
            ]
            plans.append(
                {
                    "clip": clip.get("name"),
                    "setup": setup,
                    "is_hero": hero is not None and clip is hero,
                    **balance,
                    "problems": problems,
                }
            )
    return {
        "kind": "plan",
        "plan_type": "prebalance",
        "applied": False,
        "clip_count": len(clips),
        "planned_count": len(plans),
        "setup_count": len(groups),
        "plans": plans,
        "flagged": flagged,
        "unanalyzed": unanalyzed,
        "guardrails": {
            "allowed_operations": sorted(ALLOWED_OPERATIONS),
            "forbidden_operations": FORBIDDEN_OPERATIONS,
            "node_label": BALANCE_NODE_LABEL,
        },
        "note": (
            f"A PLAN: nothing was applied. Neutral technical correction only, as one bypassable "
            f"'{BALANCE_NODE_LABEL}' node at the head of each tree: no curves, vignettes, saturation "
            "or secondaries, midtones left warm. Lift and gain are 0..1 code-value deltas; how they "
            "map to Resolve's wheels or a CDL is unmeasured. Measured from one frame per clip; it has "
            "scopes and no eyes, and cannot know a dim shot was dim on purpose."
        ),
    }


def match_confidence(reference: Mapping, target: Mapping) -> dict:
    """How comparable two images are, from the shape of their level distributions."""

    def spread(levels):
        return max(levels[c]["white"] - levels[c]["black"] for c in _CHANNELS)

    ref, tgt = spread(reference), spread(target)
    if ref <= 0 or tgt <= 0:
        return {
            "band": "low",
            "dissimilarity": None,
            "reason": "one of the images has no usable tonal range",
        }
    dissimilarity = round(1.0 - min(ref, tgt) / max(ref, tgt), 3)
    if dissimilarity <= 0.10:
        band, reason = "high", "the two images have comparable tonal range"
    elif dissimilarity <= DISSIMILARITY_WARN:
        band, reason = "medium", "tonal ranges differ noticeably; check the match by eye"
    else:
        band, reason = (
            "low",
            "the two images have very different tonal ranges: matching end points across "
            "dissimilar subject matter means little. A starting point only",
        )
    return {"band": band, "dissimilarity": dissimilarity, "reason": reason}


def propose_match(
    reference: Mapping, target: Mapping, *, reference_name: str | None = None
) -> dict:
    """Lift and gain that move the target's end points onto the reference's (black first).

    ``cdl_model`` restates the same per-channel map as ASC slope and offset
    (``out = in * slope + offset``).  It is arithmetic on code values: Resolve's own result for
    a CDL was measured not to follow plain slope arithmetic, so it is a starting point, unverified.
    """
    lift = {c: round(reference[c]["black"] - target[c]["black"], 5) for c in _CHANNELS}
    gain = {}
    for c in _CHANNELS:
        span = target[c]["white"] + lift[c] - reference[c]["black"]
        gain[c] = (
            round((reference[c]["white"] - reference[c]["black"]) / span, 5) if span > 1e-6 else 1.0
        )
    plan = {
        "node_label": MATCH_NODE_LABEL,
        "reference": reference_name,
        "operations": {
            "lift": lift,
            "gain": gain,
            "legal_limit": {"black": LEGAL_BLACK, "white": LEGAL_WHITE},
        },
        "cdl_model": {
            "slope": [gain[c] for c in _CHANNELS],
            "offset": [
                round(reference[c]["black"] - target[c]["black"] * gain[c], 5) for c in _CHANNELS
            ],
            "power": [1.0, 1.0, 1.0],
            "saturation": 1.0,
            "status": "unverified: plain ASC arithmetic on display code values, not measured in Resolve",
        },
        "confidence": match_confidence(reference, target),
        "reasons": [
            f"Black points moved to the reference's ({reference_name or 'reference'}).",
            "Gain derived from the corrected range so the white point lands with it.",
        ],
        "midtones": "untouched, as in a pre-balance: skin is warm and belongs near 11 o'clock",
        "scope": (
            "END POINTS ONLY. This puts the shot in the reference's tonal neighbourhood; it does not "
            "reproduce the reference's grade. Curves, vignettes and secondaries are not transferred."
        ),
    }
    validate_plan(plan)
    return plan


def plan_reference_match(
    reference_levels: Mapping, targets: Sequence[Mapping], *, reference_name: str | None = None
) -> dict:
    """Match a set of clips to one reference still.  Plans only; writes nothing.

    Each target: ``{"name", "levels"}`` with ``levels`` from ``channel_levels``.  A target without
    levels is listed under ``unmatched``, never as matched.
    """
    if not reference_levels:
        raise InvalidAddress("no reference levels supplied")
    if not targets:
        raise InvalidAddress("no target clips supplied")
    plans, unmatched, poor = [], [], []
    for clip in targets:
        if not clip.get("levels"):
            unmatched.append(
                {
                    "clip": clip.get("name"),
                    "reason": clip.get("error")
                    or "no levels measured: NOT matched, and not certified matched",
                }
            )
            continue
        plan = propose_match(reference_levels, clip["levels"], reference_name=reference_name)
        plan["clip"] = clip.get("name")
        if plan["confidence"]["band"] == "low":
            poor.append(str(clip.get("name")))
        plans.append(plan)
    return {
        "kind": "plan",
        "plan_type": "reference_match",
        "applied": False,
        "reference": reference_name,
        "matched_count": len(plans),
        "plans": plans,
        "unmatched": unmatched,
        "low_confidence_clips": poor,
        "guardrails": {
            "allowed_operations": sorted(ALLOWED_OPERATIONS),
            "forbidden_operations": FORBIDDEN_OPERATIONS,
            "node_label": MATCH_NODE_LABEL,
        },
        "note": (
            f"A PLAN: nothing was applied. {len(plans)} clip(s) matched to "
            f"{reference_name or 'the reference'} on END POINTS ONLY, with the same guardrails as a "
            "pre-balance. It does not transfer the reference's grade."
            + (f" Low confidence (very different tonal range): {', '.join(poor)}." if poor else "")
        ),
    }


# ---------------------------------------------------------------------------
# Frames for the planners: given as files, or one per clip from the current timeline
# ---------------------------------------------------------------------------


def _check_entries(frames) -> list[dict]:
    if not isinstance(frames, list) or not frames:
        raise InvalidAddress("frames must be a non-empty list of {name, image_path} objects")
    for row in frames:
        if not isinstance(row, dict) or not row.get("image_path"):
            raise InvalidAddress(f"each frame needs an image_path: {row!r}")
    return [dict(row) for row in frames]


def _setup_of(item) -> str:
    """A clip's reel name, else the folder of its media file."""
    from .. import compat

    mpi = item.GetMediaPoolItem()
    if not mpi:
        return ""
    reel = compat.get_clip_property(mpi, "Reel Name")
    if reel:
        return str(reel)
    path = compat.get_clip_property(mpi, "File Path") or ""
    return os.path.basename(os.path.dirname(str(path))) if path else ""


@contextlib.contextmanager
def _frame_entries(frames, track_type: str, track_index: int, max_clips: int):
    """Yield ``(entries, notes)``: the given frame files, or one exported frame per gradeable clip.

    The timeline route exports each clip's middle frame as seen in the viewer (the graded
    output of the current timeline) and removes the exports on exit.
    """
    if frames:
        yield _check_entries(frames), []
        return
    from .. import addressing

    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise InvalidAddress("No current timeline; pass frames instead.")
    items = [
        it
        for it in tl.GetItemListInTrack(track_type, track_index) or []
        if is_gradeable(it, track_type)
    ]
    if not items:
        raise InvalidAddress(f"No gradeable clips on {track_type} track {track_index}.")
    notes = []
    if len(items) > max_clips:
        notes.append(f"{len(items)} clips on the track; the first {max_clips} were planned")
        items = items[:max_clips]
    fps = addressing.timeline_frame_rate(tl) or 0.0
    wanted = {}
    for it in items:
        start, end = int(it.GetStart()), int(it.GetEnd())
        wanted[start + (end - start) // 2] = it
    with media.captured_frames(list(wanted), timeline=tl, format="png") as rows:
        entries = []
        for row in rows:
            it = wanted[row["frame"]]
            entry = {
                "name": it.GetName(),
                "item_id": it.GetUniqueId(),
                "setup": _setup_of(it),
                "duration_seconds": round((int(it.GetEnd()) - int(it.GetStart())) / fps, 3)
                if fps
                else 0.0,
                "frame": row["frame"],
            }
            if "path" in row:
                entry["image_path"] = row["path"]
            else:
                entry["error"] = f"frame export failed: {row.get('error')}"
            entries.append(entry)
        yield entries, notes


def _with_levels(entries: list[dict], working_space: str) -> list[dict]:
    """Each entry with ``levels`` (and ``mean_lab``); a clip that cannot be decoded gets ``error``."""
    out = []
    for entry in entries:
        entry = dict(entry)
        if entry.get("image_path"):
            try:
                measured = image_qc.measure_levels(entry["image_path"], working_space=working_space)
            except image_qc.ImageQcError as exc:
                if exc.code != "QC_DECODE_FAILED":
                    raise
                entry["error"] = str(exc)
            else:
                entry["levels"] = channel_levels(measured["percentiles"])
                entry["warnings"] = measured["warnings"]
        out.append(entry)
    return out


def plan_prebalance_from_frames(
    frames=None,
    *,
    track_type: str = "video",
    track_index: int = 1,
    max_clips: int = 48,
    working_space: str = "rec709",
) -> dict:
    """``plan_prebalance`` over measured frames: the given files, or one frame per timeline clip."""
    image_qc.require()
    image_qc.check_working_space([], working_space)
    with _frame_entries(frames, track_type, track_index, max_clips) as (entries, notes):
        result = plan_prebalance(_with_levels(entries, working_space))
    result["notes"] = notes
    return result


def plan_reference_match_from_frames(
    reference_path: str,
    frames=None,
    *,
    track_type: str = "video",
    track_index: int = 1,
    max_clips: int = 48,
    working_space: str = "rec709",
) -> dict:
    """``plan_reference_match`` over measured frames, with mean-colour Delta E 2000 before and after."""
    image_qc.require()
    image_qc.check_working_space([], working_space)
    ref = image_qc.measure_levels(reference_path, working_space=working_space)
    ref_levels = channel_levels(ref["percentiles"])
    with _frame_entries(frames, track_type, track_index, max_clips) as (entries, notes):
        targets = _with_levels(entries, working_space)
        result = plan_reference_match(
            ref_levels, targets, reference_name=os.path.basename(reference_path)
        )
        measured = [t for t in targets if t.get("levels")]  # plans come in this order
        for plan, target in zip(result["plans"], measured, strict=True):
            levels = target["levels"]
            plan["delta_e2000_mean_colour"] = image_qc.delta_e_after_affine(
                target["image_path"],
                reference_path,
                black_in=[levels[c]["black"] for c in _CHANNELS],
                gain=[plan["operations"]["gain"][c] for c in _CHANNELS],
                black_out=[ref_levels[c]["black"] for c in _CHANNELS],
            )
    result["reference_levels"] = ref_levels
    result["notes"] = notes + list(ref["warnings"])
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_plan_prebalance(
    frames: list[dict] | None = None,
    track_type: str = "video",
    track_index: int = 1,
    max_clips: int = 48,
    working_space: str = "rec709",
) -> str:
    """Plan a neutral pre-balance for each clip: black and white points from one frame, grouped by reel or folder, hero picked, problems flagged.

    PLAN ONLY, nothing is applied. Proposes lift and gain that align the channel bottoms and set
    the end points, with a legal-level limiter; curves, saturation, qualifiers and midtone
    neutralising are forbidden by a guardrail, and clipped, crushed or cast frames are flagged for a
    person instead of fixed. A clip that could not be measured is listed under ``unanalyzed``, not
    as balanced. Frames come from files or are exported from the current timeline (the viewer
    output, so the clips should be in a display-referred state). Needs the ``[qc]`` extra and ffmpeg.

    Args:
        frames: Optional list of {name, image_path, duration_seconds?, setup?}, one frame per clip.
            Omit to export the middle frame of each gradeable clip on the track.
        track_type: Track type for the timeline route.
        track_index: 1-based track index for the timeline route.
        max_clips: Most clips planned from the timeline.
        working_space: Declared encoding: rec709, srgb, bt709, display_p3 or rec1886.
    """
    return json.dumps(
        plan_prebalance_from_frames(
            frames,
            track_type=track_type,
            track_index=track_index,
            max_clips=max_clips,
            working_space=working_space,
        ),
        indent=2,
        default=str,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_plan_reference_match(
    reference_path: str,
    frames: list[dict] | None = None,
    track_type: str = "video",
    track_index: int = 1,
    max_clips: int = 48,
    working_space: str = "rec709",
) -> str:
    """Plan an end-point match of clips to an approved reference still: lift and gain per clip, a confidence band and the mean-colour Delta E before and after.

    PLAN ONLY, nothing is applied. Moves each clip's black and white points to the reference's under
    the same guardrails as ``cutmaster_plan_prebalance``; it does not reproduce the reference's
    grade, and a clip whose tonal range differs a lot from the reference is marked low confidence.
    ``cdl_model`` restates each plan as ASC slope and offset, unverified in Resolve; the "after"
    Delta E is predicted by that arithmetic. Check a result with ``cutmaster_measure_frame``.
    Needs the ``[qc]`` extra and ffmpeg.

    Args:
        reference_path: Image of the approved reference.
        frames: Optional list of {name, image_path}, one frame per clip. Omit to export the middle
            frame of each gradeable clip on the track.
        track_type: Track type for the timeline route.
        track_index: 1-based track index for the timeline route.
        max_clips: Most clips planned from the timeline.
        working_space: Declared encoding: rec709, srgb, bt709, display_p3 or rec1886.
    """
    return json.dumps(
        plan_reference_match_from_frames(
            reference_path,
            frames,
            track_type=track_type,
            track_index=track_index,
            max_clips=max_clips,
            working_space=working_space,
        ),
        indent=2,
        default=str,
    )
