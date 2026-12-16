"""Frame-evidence guard state and tables (stdlib only).

"Look at a frame before you grade" was prose.  This makes it structural: a PostToolUse hook
records that a frame tool ran in this session, and a PreToolUse hook asks before a tool that
writes a grade when nothing was recorded.  What is recorded is the CALL of a frame tool (or a
Read of an image file), which is evidence that a frame was produced, not that the model looked
at it.  The guard is a prompt, not a proof.

Adapted from the frame-verification guard in upstream davinci-resolve-mcp (MIT, Copyright (c)
2025-2026 DaVinci Resolve MCP Contributors and Bradford Operations LLC): the evidence-then-ask
shape, the always-ask rule for bulk writers and the "a dry run writes nothing" exemption.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from hashlib import sha256
from pathlib import Path

#: Set to a truthy value to switch the whole check off (a blind global pass the user asked for).
BLIND_SWITCH = "CUTMASTER_BLIND_GRADE"

#: Tools whose call produces or measures a Resolve-rendered frame.  Seeded from the registry.
EVIDENCE_TOOLS = frozenset(
    {
        "cutmaster_analyze_frame",
        "cutmaster_assess_grade",
        "cutmaster_capture_frame",
        "cutmaster_color_assist",
        "cutmaster_compare_frames",
        "cutmaster_contact_sheet",
        "cutmaster_cut_build",
        "cutmaster_describe_shot",
        "cutmaster_export_clip_frame",
        "cutmaster_export_clip_thumbnails",
        "cutmaster_export_current_frame",
        "cutmaster_export_stills",
        "cutmaster_grab_all_stills",
        "cutmaster_grab_and_export_still",
        "cutmaster_grab_still",
        "cutmaster_match_look",
        "cutmaster_measure_frame",
        "cutmaster_review_cuts",
        "cutmaster_visual_continuity_check",
    }
)

#: A Read of one of these counts: the model opened an image it exported.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".tif", ".tiff")

# How a grade-writing tool says "this call writes nothing":
#   always              every call writes
#   apply               writes only when ``apply`` is truthy (default off)
#   apply_default_on    writes unless ``apply`` is false
#   not_dry_run         writes only when ``dry_run`` is false (default on)
GRADE_WRITERS = {
    "cutmaster_set_cdl": "always",
    "cutmaster_apply_grade_from_drx": "always",
    "cutmaster_copy_grades": "always",
    "cutmaster_copy_grade_to_all": "always",
    "cutmaster_set_lut": "always",
    "cutmaster_batch_apply_lut": "always",
    "cutmaster_quick_grade": "always",
    "cutmaster_setup_log_grade": "always",
    "cutmaster_add_node": "always",
    "cutmaster_apply_dctl_to_node": "always",
    "cutmaster_apply_arri_cdl_lut": "always",
    "cutmaster_apply_auto_color": "always",
    "cutmaster_set_group_graph_lut": "always",
    "cutmaster_match_to_reference": "apply",
    "cutmaster_color_assist": "apply",
    "cutmaster_match_look": "apply_default_on",
    "cutmaster_grade_loop": "not_dry_run",
}

#: Whole-grade writers across many clips: always a confirmation, evidence or not.
BULK_WRITERS = frozenset({"cutmaster_copy_grade_to_all", "cutmaster_batch_apply_lut"})


def blind_grade() -> bool:
    return os.environ.get(BLIND_SWITCH, "").strip().lower() in ("1", "true", "yes", "on")


def writes_grade(tool: str, args: dict) -> bool:
    rule = GRADE_WRITERS.get(tool)
    if rule is None:
        return False
    if rule == "always":
        return True
    if rule == "apply":
        return bool(args.get("apply", False))
    if rule == "apply_default_on":
        return bool(args.get("apply", True))
    return args.get("dry_run", True) is False  # not_dry_run


def is_bulk(tool: str, args: dict) -> bool:
    if tool in BULK_WRITERS:
        return True
    return tool == "cutmaster_setup_log_grade" and bool(args.get("apply_to_all", False))


def is_evidence(tool: str | None, tool_name: str, args: dict) -> bool:
    """Does this finished call count as having produced a frame?"""
    if tool is not None:
        return tool in EVIDENCE_TOOLS
    if tool_name == "Read":
        target = str(args.get("file_path") or args.get("path") or "").lower()
        return target.endswith(IMAGE_SUFFIXES)
    return False


def data_dir() -> Path:
    """``${CLAUDE_PLUGIN_DATA}/frame_evidence`` for the plugin; a temp folder in a dev session."""
    base = os.environ.get("CLAUDE_PLUGIN_DATA")
    root = Path(base) if base else Path(tempfile.gettempdir()) / "cutmaster-ai-hooks"
    return root / "frame_evidence"


def _state_file(session_id: str) -> Path | None:
    if not session_id:
        return None
    return data_dir() / (sha256(session_id.encode("utf-8", "replace")).hexdigest()[:32] + ".json")


def record(session_id: str, tool: str) -> None:
    path = _state_file(session_id)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"session_id": session_id, "time": time.time(), "tool": tool}),
            encoding="utf-8",
        )
    except OSError:
        pass  # a hook bug must never block a user


def has_evidence(session_id: str) -> bool:
    path = _state_file(session_id)
    return bool(path and path.is_file())
