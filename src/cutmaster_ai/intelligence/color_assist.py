"""Color assist tools — AI-driven CDL recommendations and look development.

Uses Gemini vision to analyze frames and suggest color corrections,
then optionally applies them directly to the node graph.

Data leaving the machine: the frame (and the reference image for
``cutmaster_match_to_reference``) goes to the Google Gemini API.
"""

import json
import math

from pydantic import BaseModel

from .. import resolve_gate
from ..addressing import resolve_item
from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, ResolveError, api_has, safe_resolve_call
from ..readback import verify_by_readback
from ..resolve import _boilerplate
from . import llm
from .vision import KEY_FREE_HINT, _current_frame_jpeg, _data_sent, _load_reference

#: Ranges the prompt states to the model (outside them: accepted, with a warning).
_SOFT = {"slope": (0.8, 1.3), "offset": (-0.1, 0.1), "power": (0.8, 1.2), "saturation": (0.8, 1.3)}
#: Hard limits: a value outside these is rejected (never clamped) and the model is asked again.
_HARD = {"slope": (0.5, 1.6), "offset": (-0.2, 0.2), "power": (0.5, 1.6), "saturation": (0.5, 1.6)}


class CDLAdvice(BaseModel):
    """What the model must return: ASC CDL values and a short explanation."""

    slope: list[float]
    offset: list[float]
    power: list[float]
    saturation: float
    reasoning: str
    node_advice: str


def _check_ranges(advice: CDLAdvice, limits: dict) -> list[str]:
    """Range problems of ``advice`` against ``limits`` (empty list = within)."""
    problems = []
    for name in ("slope", "offset", "power"):
        values = getattr(advice, name)
        if len(values) != 3:
            problems.append(f"{name} needs exactly 3 numbers (R G B), got {len(values)}")
            continue
        lo, hi = limits[name]
        for channel, v in zip("RGB", values, strict=True):
            if not math.isfinite(v) or not lo <= v <= hi:
                problems.append(f"{name} {channel}={v} is outside {lo}..{hi}")
    lo, hi = limits["saturation"]
    if not math.isfinite(advice.saturation) or not lo <= advice.saturation <= hi:
        problems.append(f"saturation={advice.saturation} is outside {lo}..{hi}")
    return problems


def _validate_cdl(advice: CDLAdvice) -> list[str]:
    """``call_structured`` validator: the hard limits."""
    return _check_ranges(advice, _HARD)


def _cdl_payload(advice: CDLAdvice) -> dict:
    """The CDL as Resolve spells it: space-separated strings for the three triples."""

    def triple(values: list[float]) -> str:
        return " ".join(f"{round(v, 4):g}" for v in values)

    return {
        "Slope": triple(advice.slope),
        "Offset": triple(advice.offset),
        "Power": triple(advice.power),
        "Saturation": f"{round(advice.saturation, 4):g}",
    }


def _floats(text) -> list[float]:
    return [float(p) for p in str(text).split()]


def _cdl_matches(expected: dict, actual) -> bool | None:
    """Compare a ``GetCDL`` readback with what was written, within 1e-3."""
    if not isinstance(actual, dict):
        return None
    try:
        for key in ("Slope", "Offset", "Power", "Saturation"):
            a, b = _floats(expected[key]), _floats(actual[key])
            if len(a) != len(b) or any(abs(x - y) > 1e-3 for x, y in zip(a, b, strict=True)):
                return False
    except (KeyError, TypeError, ValueError):
        return None
    return True


def _apply_cdl(item, node_index: int, advice: CDLAdvice) -> dict:
    """Write the CDL to one node and report ``{applied, verified, readback, apply_error}``.

    Uses the L4 plain function ``tools.color.set_cdl_checked`` when it exists; until then the
    same contract is met here: node-count preflight (``NodeIndex`` must be 1..N), a diagnosis
    when Resolve refuses, and a ``GetCDL`` readback on 21.2+.
    """
    try:
        from ..tools.color import set_cdl_checked  # L4-R-005
    except ImportError:
        set_cdl_checked = None
    if set_cdl_checked is not None:
        try:
            out = set_cdl_checked(
                item, node_index, advice.slope, advice.offset, advice.power, advice.saturation
            )
        except (InvalidAddress, ResolveError) as exc:  # the model call is spent: keep its answer
            return {"applied": False, "apply_error": str(exc)}
        applied = bool(out.get("applied"))
        return {
            "applied": applied,
            "verified": out.get("verified"),
            "readback": out.get("readback"),
            **({} if applied else {"apply_error": out.get("diagnosis") or "SetCDL refused"}),
        }

    graph = item.GetNodeGraph() if api_has(item, "GetNodeGraph") else None
    count = graph.GetNumNodes() if graph is not None else None
    if not isinstance(count, int) or count < 1:
        return {
            "applied": False,
            "apply_error": "This item has no node graph (a still, generator or transition).",
        }
    if not 1 <= node_index <= count:
        return {
            "applied": False,
            "apply_error": f"Node {node_index} does not exist; the clip has {count} node(s).",
        }
    payload = {"NodeIndex": str(node_index), **_cdl_payload(advice)}
    if not item.SetCDL(payload):
        return {"applied": False, "apply_error": "Resolve refused SetCDL for this node."}
    out = {"applied": True}
    if api_has(item, "GetCDL"):
        check = verify_by_readback(
            None, lambda: item.GetCDL(node_index), payload, compare=_cdl_matches, retries=1
        )
        out.update(readback=check["readback"], verified=check["verified"])
    else:
        out.update(readback="unavailable (no GetCDL before 21.2)", verified=None)
    return out


def _target_item(tl, track_type: str, track_index: int | None, item_index: int | None):
    """The clip a correction is applied to: the one under the playhead unless told otherwise."""
    if track_index is not None or item_index is not None:
        return resolve_item(
            tl,
            (
                track_type,
                1 if track_index is None else track_index,
                1 if item_index is None else item_index,
            ),
        )
    item = tl.GetCurrentVideoItem() if api_has(tl, "GetCurrentVideoItem") else None
    if not item:
        raise AddressNotFound(
            "No video item under the playhead to apply the correction to; move the playhead "
            "onto a clip or pass track_index and item_index.",
            remediation="Put the playhead on a clip, or name the clip with track_index/item_index.",
        )
    return item


def _preflight_node(item, node_index: int) -> None:
    """Refuse a node the clip does not have before a model call is spent on it."""
    graph = item.GetNodeGraph() if api_has(item, "GetNodeGraph") else None
    count = graph.GetNumNodes() if graph else None
    if isinstance(count, int) and count >= 1 and not 1 <= node_index <= count:
        raise InvalidAddress(
            f"node_index {node_index} is outside 1..{count}: the clip has {count} node(s).",
            remediation="Pick an existing node, or add nodes first.",
        )


def _check_frame_is_target(tl, target, frame: dict) -> None:
    """The frame the model sees must come from the clip the correction is written to.

    The target is resolved from the playhead first and the frame exported a moment later;
    a user or another client moving the playhead or the current timeline in between would
    otherwise grade one clip from a picture of another.
    """
    seen = frame.get("frame")
    same_timeline = frame.get("timeline_id") in (None, tl.GetUniqueId())
    on_clip = not isinstance(seen, int) or target.GetStart() <= seen < target.GetEnd()
    if not (same_timeline and on_clip):
        raise ResolveError(
            "The playhead or the current timeline changed while the frame was exported, so the "
            f"frame is not from the clip '{target.GetName()}'; nothing was sent to the model.",
            code="TARGET_MOVED",
            category="retryable",
            remediation="Leave the playhead alone for the call, or pass track_index and item_index.",
        )


def _target_summary(item) -> dict:
    return {"id": item.GetUniqueId(), "name": item.GetName()}


def _range_notes(advice: CDLAdvice) -> list[str]:
    return _check_ranges(advice, _SOFT)


@mcp.tool
@safe_resolve_call
def cutmaster_color_assist(
    intent: str = "",
    apply: bool = False,
    node: str = "auto",
    six_node_mode: bool = False,
    track_type: str = "video",
    track_index: int | None = None,
    item_index: int | None = None,
) -> str:
    """Get AI-powered color correction suggestions for the current frame.

    Exports the frame, sends it to Gemini for visual analysis, and returns
    CDL (slope/offset/power/saturation) recommendations. Optionally applies
    them directly. Sends 1 frame to the Google Gemini API.

    Works standalone OR within the 6-node log grading structure
    (use `six_node_mode=True` after running `cutmaster_setup_log_grade`).
    In 6-node mode, corrections are applied to the correct nodes:
    white balance → WB (node 1), exposure → EXP (node 2), etc.

    With apply=True the CDL replaces the target node's CDL on the clip under the
    playhead (the clip the frame came from), unless track_index/item_index name another.

    Args:
        intent: What look are you going for? (e.g. 'warm cinematic',
                'cool desaturated', 'neutral balance', 'punchy contrast').
                Leave empty for auto-correction suggestions.
        apply: If True, apply the suggested CDL values to the clip.
        node: Which node to apply CDL to. 'auto' applies to node 1 (or the
              node best suited in 6-node mode). Use 'wb', 'exp', 'sat', 'curves'
              to target specific 6-node structure nodes, or an integer like '2'.
        six_node_mode: True when working within the 6-node log grading structure
                       (set up by cutmaster_setup_log_grade). AI will give advice
                       tailored to each node's role rather than a single CDL.
        track_type: Track type of the target clip (only with track_index/item_index).
        track_index: 1-based track index. Leave unset to target the clip under the playhead.
        item_index: 1-based item position on the track. Leave unset to target the clip under the playhead.
    """
    llm.require_gemini("AI color tools", KEY_FREE_HINT)

    # Resolve node index
    node_map = {"wb": 1, "exp": 2, "sat": 3, "curves": 4, "cst": 5, "lut": 6}
    if node == "auto":
        node_index = 1
    elif node.lower() in node_map:
        node_index = node_map[node.lower()]
    else:
        try:
            node_index = int(node)
        except ValueError:
            node_index = 1

    target = tl = None
    from_playhead = track_index is None and item_index is None
    if apply:  # fail before spending a model call when there is nothing to apply to
        _, project, _ = _boilerplate()
        tl = project.GetCurrentTimeline()
        if not tl:
            raise AddressNotFound("No current timeline.")
        target = _target_item(tl, track_type, track_index, item_index)
        _preflight_node(target, node_index)

    # Build prompt
    intent_text = (
        f"The desired look is: {intent}" if intent else "Suggest neutral, balanced corrections."
    )
    fields = (
        "Fill in: slope (3 numbers R G B, gain, typically 0.8 to 1.3), offset (3 numbers, "
        "lift, typically -0.1 to 0.1), power (3 numbers, gamma, typically 0.8 to 1.2), "
        "saturation (one number, typically 0.8 to 1.3), reasoning (2-3 sentences)."
    )
    if six_node_mode:
        prompt = (
            "You are a professional colorist working in DaVinci Resolve using a 6-node structure:\n"
            "  Node 1 (WB) — White balance via Offset\n"
            "  Node 2 (EXP) — Exposure via Lift/Gamma/Gain\n"
            "  Node 3 (SAT) — Saturation\n"
            "  Node 4 (CURVES) — S-curve contrast, Hue vs Sat/Hue\n"
            "  Node 5 (CST) — Color Space Transform (Log → Rec.709, already applied)\n"
            "  Node 6 (LUT) — Film look LUT at ~0.20 key output gain\n\n"
            f"{intent_text}\n\n"
            "Analyze this Rec.709-converted frame (after CST) and suggest corrections.\n"
            "Remember: less is more. Subtle, tasteful adjustments only.\n\n"
            f"{fields} The CDL is for the primary correction node.\n"
            "In node_advice give node-specific advice for the WB, EXP, SAT and CURVES nodes, "
            "and mention the vectorscope and waveform readings you'd expect to see."
        )
    else:
        prompt = (
            "You are a professional colorist analyzing a video frame. "
            f"{intent_text}\n\n"
            "Analyze this frame and recommend ASC CDL corrections.\n"
            f"{fields} Leave node_advice an empty string."
        )

    image, frame = _current_frame_jpeg()
    if target is not None and from_playhead:
        _check_frame_is_target(tl, target, frame)
    with resolve_gate.released():  # model round trip: no Resolve call in flight
        advice = llm.call_structured(
            "color_assist",
            prompt,
            CDLAdvice,
            images=[(image, "image/jpeg")],
            validate=_validate_cdl,
        )

    analysis = advice.reasoning
    if six_node_mode and advice.node_advice.strip():
        analysis = f"{analysis}\n\n{advice.node_advice.strip()}"
    result = {
        "analysis": analysis,
        "timecode": frame.get("timecode") or "unknown",
        "cdl_parsed": _cdl_payload(advice),
        "cdl_warnings": _range_notes(advice),
        "target_node": node_index,
        "applied": False,
        "six_node_mode": six_node_mode,
        "data_sent": _data_sent(1, "color_assist"),
    }

    if apply and target is not None:
        result["target_item"] = _target_summary(target)
        outcome = _apply_cdl(target, node_index, advice)
        result.update(outcome)
        if outcome["applied"]:
            result["applied_to_node"] = node_index

    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_match_to_reference(
    reference_path: str,
    apply: bool = False,
    track_type: str = "video",
    track_index: int | None = None,
    item_index: int | None = None,
) -> str:
    """Match the current frame's color to a reference image using AI.

    Compares the current frame to a reference and suggests CDL values
    to make them match. Optionally applies the correction to node 1 of the clip
    under the playhead (replacing that node's CDL), unless track_index/item_index
    name another clip. Sends 2 images (the frame and the reference) to the Google
    Gemini API.

    Args:
        reference_path: Path to the reference image (jpg, png, tif, webp; up to 20 MB).
        apply: If True, apply the suggested CDL values.
        track_type: Track type (only with track_index/item_index).
        track_index: 1-based track index. Leave unset to target the clip under the playhead.
        item_index: 1-based item position on the track. Leave unset to target the clip under the playhead.
    """
    llm.require_gemini("AI color tools", KEY_FREE_HINT)
    ref_bytes, ref_mime = _load_reference(reference_path)

    target = tl = None
    from_playhead = track_index is None and item_index is None
    if apply:
        _, project, _ = _boilerplate()
        tl = project.GetCurrentTimeline()
        if not tl:
            raise AddressNotFound("No current timeline.")
        target = _target_item(tl, track_type, track_index, item_index)
        _preflight_node(target, 1)

    prompt = (
        "You are a professional colorist. Image 1 is the CURRENT frame that needs "
        "correction. Image 2 is the REFERENCE that it should match.\n\n"
        "Analyze both frames and provide CDL values to make Image 1 match "
        "Image 2's color, contrast, and tone.\n\n"
        "Fill in: slope (3 numbers R G B, typically 0.8 to 1.3), offset (3 numbers, typically "
        "-0.1 to 0.1), power (3 numbers, typically 0.8 to 1.2), saturation (one number, "
        "typically 0.8 to 1.3), reasoning (2-3 sentences on what corrections are needed). "
        "Leave node_advice an empty string."
    )

    image, frame = _current_frame_jpeg()
    if target is not None and from_playhead:
        _check_frame_is_target(tl, target, frame)
    with resolve_gate.released():
        advice = llm.call_structured(
            "color_assist",
            prompt,
            CDLAdvice,
            images=[(image, "image/jpeg"), (ref_bytes, ref_mime)],
            validate=_validate_cdl,
        )

    result = {
        "analysis": advice.reasoning,
        "cdl_parsed": _cdl_payload(advice),
        "cdl_warnings": _range_notes(advice),
        "reference": reference_path,
        "timecode": frame.get("timecode") or "unknown",
        "applied": False,
        "data_sent": _data_sent(2, "color_assist"),
    }

    if apply and target is not None:
        result["target_item"] = _target_summary(target)
        result.update(_apply_cdl(target, 1, advice))

    return json.dumps(result, indent=2)
