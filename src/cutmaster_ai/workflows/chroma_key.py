"""Chroma key workflow — green/blue screen removal via Fusion's DeltaKeyer.

Builds a Fusion composition with a DeltaKeyer node to key out a solid-color
background (typically green or blue screen). Works entirely within Resolve —
no ffmpeg workarounds needed.

Input ids come from the Delta Keyer table in Blackmagic's FusionToolReference.md
(``BackgroundRed/Green/Blue``, ``ErodeDilate``, ``Blur``, ``SpillSuppression``,
``SpillMethod`` as a string). Every write is read back; a key whose parameters
did not take is reported as failed, never as succeeded.
"""

import json
import logging

from ..addressing import classify_items
from ..config import mcp
from ..context import restoring_page
from ..errors import ResolveError, safe_resolve_call
from ..resolve import _boilerplate
from ..tools.fusion import (
    add_tool_to_comp,
    connect_tools,
    connected_tool,
    inputs_of,
    locate_item,
    timeline_for,
    tool_id,
    tool_name,
    tools_iter,
    undo_group,
    write_input,
)

log = logging.getLogger("cutmaster-ai")

KEYER_NAME = "CM_DeltaKeyer"

# ---------------------------------------------------------------------------
# Preset key colors (normalized 0–1 RGB for Fusion)
# ---------------------------------------------------------------------------

KEY_COLOR_PRESETS: dict[str, dict[str, float]] = {
    "green": {"Red": 0.0, "Green": 1.0, "Blue": 0.0},
    "blue": {"Red": 0.0, "Green": 0.0, "Blue": 1.0},
    "bright-green": {"Red": 0.0, "Green": 1.0, "Blue": 0.0},  # #00FF00
    "chroma-green": {"Red": 0.0, "Green": 0.81, "Blue": 0.28},  # typical studio green
    "chroma-blue": {"Red": 0.07, "Green": 0.18, "Blue": 0.72},  # typical studio blue
}

#: ``SpillMethod`` is an ID combo: it takes these strings, never an index.
SPILL_METHODS = {"green": "Medium", "blue": "WellDone", "none": "None"}

#: Documented slider ranges (soft; Fusion accepts more). A value outside is warned about.
SOFT_RANGES = {
    "Gain": (0.0, 2.0),
    "Balance": (0.0, 1.0),
    "CleanForeground": (0.0, 0.01),
    "CleanBackground": (0.0, 0.01),
    "ErodeDilate": (-0.02, 0.02),
    "Blur": (0.0, 0.02),
    "SpillSuppression": (0.0, 1.0),
}


def _parameters(
    key_color, gain, balance, clean_fg, clean_bg, erode, blur, spill_method, spill_strength
) -> list[tuple[str, str]]:
    """The ``(input id, value)`` writes for one key, in order."""
    writes: list[tuple[str, str]] = [
        ("BackgroundRed", str(key_color["Red"])),
        ("BackgroundGreen", str(key_color["Green"])),
        ("BackgroundBlue", str(key_color["Blue"])),
        ("Gain", str(gain)),
        ("Balance", str(balance)),
    ]
    if clean_fg > 0:
        writes.append(("CleanForeground", str(clean_fg)))
    if clean_bg > 0:
        writes.append(("CleanBackground", str(clean_bg)))
    if erode != 0:
        writes.append(("ErodeDilate", str(erode)))
    if blur > 0:
        writes.append(("Blur", str(blur)))
    writes.append(("SpillMethod", SPILL_METHODS.get(spill_method, "None")))
    if spill_strength > 0 and spill_method in ("green", "blue"):
        writes.append(("SpillSuppression", str(spill_strength)))
    return writes


def _find_by_id(comp, reg_id: str):
    for tool in tools_iter(comp):
        if tool_id(tool) == reg_id:
            return tool
    return None


def _setup_chroma_key_comp(
    item,
    key_color: dict[str, float],
    gain: float,
    balance: float,
    clean_fg: float,
    clean_bg: float,
    erode: float,
    blur: float,
    spill_method: str,
    spill_strength: float,
) -> dict:
    """Build the DeltaKeyer Fusion comp on a single timeline item.

    Returns a dict of actions taken, warnings, the written parameters with their
    readback, and either ``keyer`` or ``error``. Any setup failure is an ``error``.
    """
    actions: list[str] = []
    warnings: list[str] = []
    written: dict[str, dict] = {}
    keyer_name = None
    clip = item.GetName()

    comp_count = item.GetFusionCompCount() or 0
    if comp_count == 0:
        comp = item.AddFusionComp()
        if not comp:
            return {"clip": clip, "error": "Failed to create Fusion composition."}
        actions.append("Created new Fusion composition")
    else:
        comp = item.GetFusionCompByIndex(1)
        if not comp:
            return {"clip": clip, "error": "Failed to access Fusion composition."}
        actions.append("Using existing Fusion composition (index 1)")

    try:
        with undo_group(comp, "CutMaster Chroma Key"):
            media_in = _find_by_id(comp, "MediaIn")
            media_out = _find_by_id(comp, "MediaOut")
            if not media_in:
                return {"clip": clip, "error": "No MediaIn node found in Fusion comp."}
            if not media_out:
                return {"clip": clip, "error": "No MediaOut node found in Fusion comp."}
            media_out_name = tool_name(media_out)

            keyer = comp.FindTool(KEYER_NAME)
            if keyer:
                keyer_name = tool_name(keyer)
                actions.append(f"Reusing DeltaKeyer node: {keyer_name}")
            else:
                added = add_tool_to_comp(comp, "DeltaKeyer", KEYER_NAME)
                keyer_name = added["tool"]
                keyer = comp.FindTool(keyer_name)
                actions.append(f"Added DeltaKeyer node: {keyer_name}")

            # Extend the existing chain: the keyer takes whatever fed MediaOut.
            feeder = connected_tool(inputs_of(media_out).get("Input"))
            if feeder is None or tool_name(feeder) != keyer_name:
                source = feeder if feeder is not None else media_in
                connect_tools(comp, tool_name(source), keyer_name, "Input")
                actions.append(f"Connected {tool_name(source)} -> {keyer_name}")
                connect_tools(comp, keyer_name, media_out_name, "Input")
                actions.append(f"Connected {keyer_name} -> {media_out_name}")
            else:
                actions.append(f"{keyer_name} already feeds {media_out_name}")

            # Value writes: no Lock(), each read back.
            for iid, value in _parameters(
                key_color,
                gain,
                balance,
                clean_fg,
                clean_bg,
                erode,
                blur,
                spill_method,
                spill_strength,
            ):
                res = write_input(keyer, iid, value)
                written[iid] = {
                    "requested": res["requested"],
                    "readback": res["readback"],
                    "verified": res["verified"],
                }
                bounds = SOFT_RANGES.get(iid)
                if bounds and not (bounds[0] <= res["requested"] <= bounds[1]):
                    warnings.append(
                        f"{iid}={res['requested']} is outside the slider range {bounds}"
                    )
            actions.append(
                f"Key color: R={key_color['Red']:.2f} G={key_color['Green']:.2f} "
                f"B={key_color['Blue']:.2f}; spill: {SPILL_METHODS.get(spill_method, 'None')}"
            )
    except ResolveError as exc:
        return {
            "clip": clip,
            "keyer": keyer_name,
            "error": f"DeltaKeyer setup failed: {exc}",
            "actions": actions,
            "warnings": warnings,
            "written": written,
        }
    except Exception as exc:
        log.warning("chroma key setup raised on %s: %s", clip, exc)
        return {
            "clip": clip,
            "keyer": keyer_name,
            "error": f"DeltaKeyer setup raised {type(exc).__name__}: {exc}",
            "actions": actions,
            "warnings": warnings,
            "written": written,
        }

    result = {
        "clip": clip,
        "keyer": keyer_name,
        "actions": actions,
        "warnings": warnings,
        "written": written,
    }
    unverified = [k for k, v in written.items() if not v["verified"]]
    if unverified:
        result["error"] = f"These DeltaKeyer inputs did not read back as written: {unverified}"
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_chroma_key(
    key_color: str = "green",
    key_color_r: float = -1.0,
    key_color_g: float = -1.0,
    key_color_b: float = -1.0,
    gain: float = 1.0,
    balance: float = 0.0,
    clean_fg: float = 0.005,
    clean_bg: float = 0.005,
    erode: float = 0.001,
    blur: float = 0.002,
    spill_method: str = "auto",
    spill_strength: float = 1.0,
    apply_to_all: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Apply chroma key (green/blue screen removal) to timeline clips via Fusion DeltaKeyer.

    Builds a Fusion composition with a DeltaKeyer node (named ``CM_DeltaKeyer``,
    reused on a rerun) that keys out the specified background color. Works with
    any solid-color backdrop: green screen, blue screen, or custom colors.

    Presets: 'green', 'blue', 'bright-green' (#00FF00), 'chroma-green'
    (studio green), 'chroma-blue' (studio blue).

    For custom key colors, set key_color_r/g/b (0.0–1.0 range) — these
    override the preset.

    The keyer is inserted in front of ``MediaOut``: whatever fed ``MediaOut``
    (``MediaIn``, or a node already in the chain) now feeds the keyer. Every
    parameter is read back and returned under ``written``; a clip whose keyer did
    not take them is counted under ``failed``. The Fusion page is opened for the
    work and the previous page is restored. Refused while the timeline plays.

    Args:
        key_color: Color preset name. See presets above.
        key_color_r: Custom key red (0.0–1.0). Set all three to override preset.
        key_color_g: Custom key green (0.0–1.0).
        key_color_b: Custom key blue (0.0–1.0).
        gain: Keyer gain (0–2): higher keys more aggressively. Default 1.0.
        balance: Keyer balance (0–1; Fusion's own default is 0.5). Default 0.0.
        clean_fg: Clean foreground (0–0.01). Solidifies the subject. Default 0.005.
        clean_bg: Clean background (0–0.01). Removes background remnants. Default 0.005.
        erode: Matte erode/dilate (-0.02 to 0.02). Positive grows. Default 0.001.
        blur: Matte edge blur (0–0.02). Default 0.002.
        spill_method: 'auto' (detects from key_color), 'green' (Medium), 'blue' (WellDone), 'none'.
        spill_strength: Spill suppression strength (0.0–1.0). Default 1.0.
        apply_to_all: True to apply to every clip on the track (transitions and
            other non-clips are skipped).
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track (ignored when apply_to_all=True or
            ``timeline_item_id`` is given).
        timeline_item_id: Unique id of one timeline item (preferred).
        timeline: Timeline id or name; empty is the current timeline.
    """
    resolve, project, _ = _boilerplate()

    if key_color_r >= 0 and key_color_g >= 0 and key_color_b >= 0:
        color = {"Red": key_color_r, "Green": key_color_g, "Blue": key_color_b}
    else:
        color = KEY_COLOR_PRESETS.get(key_color.lower().strip())
        if not color:
            raise ValueError(
                f"Unknown key color preset '{key_color}'. "
                f"Available: {', '.join(KEY_COLOR_PRESETS)}. "
                "Or set key_color_r/g/b for a custom color."
            )

    spill_method = spill_method.lower().strip()
    if spill_method == "auto":
        if color["Green"] > color["Red"] and color["Green"] > color["Blue"]:
            spill_method = "green"
        elif color["Blue"] > color["Red"] and color["Blue"] > color["Green"]:
            spill_method = "blue"
        else:
            spill_method = "none"
    if spill_method not in SPILL_METHODS:
        raise ValueError(f"spill_method must be auto, green, blue or none, got '{spill_method}'.")

    skipped: list[dict] = []
    if apply_to_all and not timeline_item_id:
        tl = timeline_for(project, timeline)
        items = tl.GetItemListInTrack(track_type, track_index) or []
        if not items:
            raise ValueError(f"No clips on {track_type} track {track_index}.")
        targets = []
        for it, kind in zip(items, classify_items(items, track_type), strict=True):
            if kind == "clip":
                targets.append(it)
            else:
                skipped.append({"item": it.GetName(), "kind": kind, "reason": "not a clip"})
    else:
        targets = [
            locate_item(
                project,
                track_type,
                track_index,
                item_index,
                timeline_item_id=timeline_item_id,
                timeline=timeline,
            )
        ]

    cur = project.GetCurrentTimeline()
    with restoring_page(resolve, "fusion", timeline=cur):
        results = [
            _setup_chroma_key_comp(
                item=item,
                key_color=color,
                gain=gain,
                balance=balance,
                clean_fg=clean_fg,
                clean_bg=clean_bg,
                erode=erode,
                blur=blur,
                spill_method=spill_method,
                spill_strength=spill_strength,
            )
            for item in targets
        ]

    succeeded = sum(1 for r in results if "error" not in r)
    failed = len(results) - succeeded
    report = {
        "workflow": "Chroma Key (Fusion DeltaKeyer)",
        "key_color": color,
        "spill_suppression": SPILL_METHODS[spill_method],
        "clips_processed": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "results": results,
        "next_steps": [
            "1. Review the key in Fusion page — set the keyer's ViewMode to 'Matte' to check the alpha",
            "2. Adjust Gain/Balance on the DeltaKeyer if edges aren't clean",
            "3. Use CleanForeground/CleanBackground to solidify the matte",
            "4. Fine-tune spill suppression if green/blue fringing is visible",
            "5. Add a Background node + Merge if you want to composite over a new background",
        ],
    }
    if results and succeeded == 0:
        raise ResolveError(
            "Chroma key failed on every clip: "
            + json.dumps([{"clip": r.get("clip"), "error": r.get("error")} for r in results]),
            code="KEY_NOT_APPLIED",
        )
    return json.dumps(report, indent=2)
