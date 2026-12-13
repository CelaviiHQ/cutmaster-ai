"""Color assist tools — AI-driven CDL recommendations and look development.

Uses Gemini vision to analyze frames and suggest color corrections,
then optionally applies them directly to the node graph.

Data leaving the machine: the frame (and the reference image for
``cutmaster_match_to_reference``) goes to the Google Gemini API.
"""

import json
import math
import os
import tempfile

from pydantic import BaseModel

from .. import resolve_gate
from ..addressing import resolve_item
from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, ResolveError, api_has, safe_resolve_call
from ..readback import verify_by_readback
from ..resolve import _boilerplate, build_at_least
from ..utils import media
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


# ---------------------------------------------------------------------------
# Verify after apply (L7-W-003)
# ---------------------------------------------------------------------------
# ``SetCDL`` returns a bool only, and an exported frame can be stale after a grade made in the UI
# or miss the grade entirely (reported on 21.2.1.7, #437).  So an apply is followed by a look:
# the frame at the same position is exported again and compared with the one the model saw.

#: Findings of the grade assessment (L4-W-002) that make us recommend undoing the write.
_SEVERE_FLAGS = frozenset({"clipped", "crushed", "milky", "posterized"})

_NOT_VISIBLE = (
    "the frame did not change: either the grade did not reach the exported frame (an export can "
    "be stale after a grade made in the UI, or miss the grade, #437) or the grade changes "
    "nothing visible"
)


def _triple_of(raw) -> list[float] | None:
    try:
        if isinstance(raw, str):
            parts = raw.split()
        elif isinstance(raw, dict):
            low = {str(k).lower(): v for k, v in raw.items()}
            parts = [low["r"], low["g"], low["b"]]
        else:
            parts = list(raw)
        values = [float(p) for p in parts]
    except (KeyError, TypeError, ValueError):
        return None
    return values if len(values) == 3 else None


def _cdl_dict(raw) -> dict | None:
    """``{slope, offset, power, saturation}`` as floats from ``GetCDL`` or an L4 readback."""
    if not isinstance(raw, dict):
        return None
    low = {str(k).lower(): v for k, v in raw.items()}
    try:
        out = {name: _triple_of(low[name]) for name in ("slope", "offset", "power")}
        out["saturation"] = float(low["saturation"])
    except (KeyError, TypeError, ValueError):
        return None
    return out if all(v is not None for v in out.values()) else None


def _same_cdl(a: dict, b: dict) -> bool:
    return (
        all(
            len(a[k]) == len(b[k])
            and all(abs(x - y) <= 1e-3 for x, y in zip(a[k], b[k], strict=True))
            for k in ("slope", "offset", "power")
        )
        and abs(a["saturation"] - b["saturation"]) <= 1e-3
    )


def _read_cdl(item, node_index: int) -> dict | None:
    """The node's CDL before a write (``GetCDL``, 21.2+), or None when it cannot be read."""
    if not api_has(item, "GetCDL"):
        return None
    try:
        return _cdl_dict(item.GetCDL(node_index))
    except Exception:  # noqa: BLE001 - a missing "before" must not stop the grade
        return None


def _assess_frame(after_path: str, before_path: str) -> dict:
    """L4's ``assess_grade`` on the after-frame against the before-frame.

    Returns ``grade_flags`` (L4's ``{id, detail, remedy}`` rows) and ``recommend_revert`` (a
    clipped, crushed, milky or posterized flag).  The check needs L4's ``[qc]`` extra; without
    it, or when it fails, ``grade_flags`` says so and nothing is recommended.
    """
    unavailable = {"grade_flags": "unavailable (install the qc extra)", "recommend_revert": False}
    try:
        from ..workflows import grade_qc

        assess = getattr(grade_qc, "assess_grade", None)
        if assess is None:
            return unavailable
        found = assess(graded_path=after_path, source_path=before_path)
    except ImportError:
        return unavailable
    except Exception as exc:  # noqa: BLE001 - the numeric check is advice, never a failure
        reason = f"{type(exc).__name__}: {exc}"
        return {"grade_flags": f"unavailable ({reason})", "recommend_revert": False}
    flags = list(found.get("flags") or []) if isinstance(found, dict) else []
    return {
        "grade_flags": flags,
        "recommend_revert": any(str(f.get("id", "")).lower() in _SEVERE_FLAGS for f in flags),
    }


def _on_build_21_2_1() -> bool:
    try:
        return bool(build_at_least("21.2.1"))
    except Exception:  # noqa: BLE001 - an unreadable build means one route, not a failure
        return False


def _verify_after_apply(
    before: bytes, frame: dict, previous: dict | None, outcome: dict, advice: CDLAdvice
) -> dict:
    """What the apply did, from the node's own CDL and from the picture; never reverts.

    ``visible_change`` is true when the exported frame differs from the one the model saw,
    false when it is identical and the write changed nothing (the previous CDL equals the new
    one), and ``inconclusive`` when it is identical and the write should have changed it, or
    the frame could not be exported.  On 21.2.1 the after-frame is taken on route A and route B
    and both are reported when they disagree (#437 is not known to hit both).  The caller can
    undo with ``previous_cdl``.
    """
    written = _cdl_dict(_cdl_payload(advice))
    readback = _cdl_dict(outcome.get("readback"))
    noop = previous is not None and written is not None and _same_cdl(previous, written)
    info: dict = {
        "previous_cdl": previous if previous is not None else "unavailable",
        "readback_cdl": readback if readback is not None else "unavailable",
    }
    if previous is None:
        info["previous_cdl_note"] = "GetCDL gave no previous values (it needs 21.2)"
    routes = ["auto", "still"] if _on_build_21_2_1() else ["auto"]
    frames: dict[str, dict] = {}
    assessed: dict | None = None
    with tempfile.TemporaryDirectory(prefix="cutmaster-verify-") as tmp:
        before_path = os.path.join(tmp, "before.jpg")
        with open(before_path, "wb") as fh:
            fh.write(before)
        for route in routes:
            try:
                with media.captured_frame(
                    format="jpg", frame=frame.get("frame"), route=route
                ) as after:
                    diff = media.frame_diff(before_path, after["path"])
                    frames[route] = {
                        "route": after.get("route"),
                        "identical": diff["identical"],
                        "psnr": diff["psnr"],
                    }
                    if assessed is None:
                        assessed = _assess_frame(after["path"], before_path)
            except Exception as exc:  # noqa: BLE001 - the write is done; say the look failed
                frames[route] = {"route": route, "error": f"{type(exc).__name__}: {exc}"}

    def verdict(entry: dict):
        if "error" in entry:
            return "inconclusive"
        if not entry["identical"]:
            return True
        return False if noop else "inconclusive"

    verdicts = {route: verdict(entry) for route, entry in frames.items()}
    info["visible_change"] = verdicts["auto"]
    if len(set(map(str, verdicts.values()))) > 1:
        info["routes_differ"] = verdicts
    if info["visible_change"] == "inconclusive":
        entry = frames["auto"]
        info["inconclusive_reason"] = (
            f"the frame could not be exported ({entry['error']})"
            if "error" in entry
            else _NOT_VISIBLE
        )
    info["frames"] = frames
    info.update(
        assessed or {"grade_flags": "unavailable (no after-frame)", "recommend_revert": False}
    )
    if info["recommend_revert"]:
        info["undo"] = "write previous_cdl back to the node" if previous else "reset the node"
    return info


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


# ---------------------------------------------------------------------------
# Deterministic first pass for a reference match (L7-W-004)
# ---------------------------------------------------------------------------


def _deterministic_plan(frame: bytes, reference_path: str) -> tuple[dict | None, str]:
    """L4's end-point match of ``frame`` to the reference, as ``(plan, status)``.

    ``plan`` is ``{slope, offset, power, saturation, confidence, scope, status}`` (arithmetic on
    black and white points; unverified in Resolve) or None, with ``status`` saying why: the
    planner or numpy is missing, the frame could not be measured, or the two images are too
    different in tonal range for end points to mean anything (``low`` confidence).
    """
    try:
        from ..workflows import grade_qc

        planner = getattr(grade_qc, "plan_reference_match_from_frames", None)
        if planner is None:
            return None, "unavailable (the reference-match planner is not installed)"
        with tempfile.TemporaryDirectory(prefix="cutmaster-match-") as tmp:
            path = os.path.join(tmp, "frame.jpg")
            with open(path, "wb") as fh:
                fh.write(frame)
            found = planner(reference_path, frames=[{"name": "current frame", "image_path": path}])
    except ImportError:
        return None, "unavailable (install the qc extra)"
    except Exception as exc:  # noqa: BLE001 - the planner is a head start, never a failure
        return None, f"unavailable ({type(exc).__name__}: {exc})"
    plans = found.get("plans") or []
    if not plans:
        unmatched = found.get("unmatched") or [{}]
        return None, f"unavailable ({unmatched[0].get('reason', 'nothing was matched')})"
    plan = plans[0]
    confidence = plan.get("confidence") or {}
    if confidence.get("band") == "low":
        return None, f"skipped (low confidence: {confidence.get('reason')})"
    model = plan.get("cdl_model") or {}
    try:
        cdl = {
            "slope": [float(v) for v in model["slope"]],
            "offset": [float(v) for v in model["offset"]],
            "power": [float(v) for v in model["power"]],
            "saturation": float(model["saturation"]),
        }
    except (KeyError, TypeError, ValueError):
        return None, "unavailable (the plan carries no CDL)"
    if any(len(cdl[k]) != 3 for k in ("slope", "offset", "power")):
        return None, "unavailable (the plan carries no CDL)"
    return {
        **cdl,
        "confidence": confidence,
        "scope": plan.get("scope"),
        "status": model.get("status"),
    }, "used"


def _compose(plan: dict, residual: CDLAdvice) -> CDLAdvice:
    """One CDL equal to ``plan`` followed by ``residual`` (exact because the plan has power 1)."""
    return CDLAdvice(
        slope=[p * r for p, r in zip(plan["slope"], residual.slope, strict=True)],
        offset=[
            po * r + ro
            for po, r, ro in zip(plan["offset"], residual.slope, residual.offset, strict=True)
        ],
        power=residual.power,
        saturation=plan["saturation"] * residual.saturation,
        reasoning=residual.reasoning,
        node_advice=residual.node_advice,
    )


def _plan_prompt(plan: dict) -> str:
    def triple(values):
        return " ".join(f"{round(v, 4):g}" for v in values)

    return (
        "A deterministic pass has already matched the black and white points of Image 1 to Image "
        f"2: it will be applied first as slope {triple(plan['slope'])}, offset "
        f"{triple(plan['offset'])} (power 1, saturation 1). Do not repeat it. Return only the "
        "RESIDUAL CDL still needed on top of it, to be applied after it; if the match is already "
        "right, return the identity (slope 1 1 1, offset 0 0 0, power 1 1 1, saturation 1).\n\n"
    )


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
    The write is then checked by eye: the same frame is exported again and compared, and
    ``verification`` gives ``previous_cdl``, ``readback_cdl`` and ``visible_change`` (true,
    false or inconclusive), with L4's grade flags and ``recommend_revert`` when the qc extra is
    installed. Nothing is reverted for you.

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
        previous = _read_cdl(target, node_index)
        outcome = _apply_cdl(target, node_index, advice)
        result.update(outcome)
        if outcome["applied"]:
            result["applied_to_node"] = node_index
            result["verification"] = _verify_after_apply(image, frame, previous, outcome, advice)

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
    Gemini API. With the qc extra, an end-point match is computed first without a model
    (``plan``) and the model is asked only for the residual (``residual``); ``cdl_parsed`` is
    the two combined and ``deterministic_pass`` says if it ran. An applied write is checked by
    exporting the frame again (``verification``:
    ``previous_cdl``, ``readback_cdl``, ``visible_change``); nothing is reverted for you.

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

    image, frame = _current_frame_jpeg()
    if target is not None and from_playhead:
        _check_frame_is_target(tl, target, frame)
    plan, pass_status = _deterministic_plan(image, reference_path)

    prompt = (
        "You are a professional colorist. Image 1 is the CURRENT frame that needs "
        "correction. Image 2 is the REFERENCE that it should match.\n\n"
        + (_plan_prompt(plan) if plan else "")
        + "Analyze both frames and provide CDL values to make Image 1 match "
        "Image 2's color, contrast, and tone.\n\n"
        "Fill in: slope (3 numbers R G B, typically 0.8 to 1.3), offset (3 numbers, typically "
        "-0.1 to 0.1), power (3 numbers, typically 0.8 to 1.2), saturation (one number, "
        "typically 0.8 to 1.3), reasoning (2-3 sentences on what corrections are needed). "
        "Leave node_advice an empty string."
    )
    with resolve_gate.released():
        advice = llm.call_structured(
            "color_assist",
            prompt,
            CDLAdvice,
            images=[(image, "image/jpeg"), (ref_bytes, ref_mime)],
            validate=_validate_cdl,
        )

    final = _compose(plan, advice) if plan else advice  # what is written when apply is set
    result = {
        "analysis": advice.reasoning,
        "cdl_parsed": _cdl_payload(final),
        "cdl_warnings": _range_notes(advice),
        "deterministic_pass": pass_status,
        "reference": reference_path,
        "timecode": frame.get("timecode") or "unknown",
        "applied": False,
        "data_sent": _data_sent(2, "color_assist"),
    }
    if plan:
        result["plan"] = plan
        result["residual"] = _cdl_payload(advice)
        unsafe = _check_ranges(final, _HARD)
        if unsafe:
            result["cdl_warnings"] = result["cdl_warnings"] + [
                f"combined CDL: {why}" for why in unsafe
            ]

    if apply and target is not None:
        result["target_item"] = _target_summary(target)
        if plan and _check_ranges(final, _HARD):
            result["apply_error"] = (
                "The planned CDL plus the residual is outside the safe ranges, so nothing was "
                "written; the plan is a starting point only. Apply values by hand from "
                "cdl_parsed if you want them."
            )
            return json.dumps(result, indent=2)
        previous = _read_cdl(target, 1)
        outcome = _apply_cdl(target, 1, final)
        result.update(outcome)
        if outcome["applied"]:
            result["verification"] = _verify_after_apply(image, frame, previous, outcome, final)

    return json.dumps(result, indent=2)
