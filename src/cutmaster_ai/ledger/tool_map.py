"""Tool name to ledger symbols (L0-F-009 item 3): a flat-tool version of upstream's ACTION_SYMBOLS.

A failing tool appends the known limitations for the symbols it touches
(``errors.format_tool_error`` calls :func:`note_for`). Rows cover the tools whose behaviour the
ledger documents; lanes add theirs next to the trap row they write. Every symbol must be a real
trap (``tests/test_ledger_drift.py``).
"""

from __future__ import annotations

TOOL_SYMBOLS: dict[str, tuple[str, ...]] = {
    "cutmaster_append_clips_to_timeline": (
        "MediaPool.AppendToTimeline(trackIndex)",
        "MediaPool.AppendToTimeline(recordFrame overlap)",
    ),
    "cutmaster_append_subclips_with_ranges": (
        "MediaPool.AppendToTimeline(errored chunk)",
        "MediaPool.AppendToTimeline(recordFrame space)",
    ),
    "cutmaster_duplicate_timeline": ("Timeline.DuplicateTimeline(current)",),
    "cutmaster_set_current_timeline": ("Project.SetCurrentTimeline(return)",),
    "cutmaster_set_playhead_position": ("Timeline.SetCurrentTimecode(return)",),
    "cutmaster_import_timeline_file": ("MediaPool.ImportTimelineFromFile(name)",),
    "cutmaster_export_timeline": ("Timeline.Export(constants)",),
    "cutmaster_delete_clips": ("Timeline.DeleteClips",),
    "cutmaster_set_lut": ("Graph.SetLUT(path)",),
    "cutmaster_apply_grade_from_drx": ("Graph.ApplyGradeFromDRX(return)",),
    "cutmaster_copy_grades": ("TimelineItem.CopyGrades(replace)",),
    "cutmaster_get_cdl": ("TimelineItem.GetCDL",),
    "cutmaster_add_node": ("Graph.AddNode",),
    "cutmaster_get_render_settings": ("Project.GetRenderSettings",),
    "cutmaster_set_audio_track_volume": ("Timeline.SetSetting(audioTrackNVolume)",),
}


def symbols_for(tool_name: str) -> tuple[str, ...]:
    return TOOL_SYMBOLS.get(tool_name, ())


def note_for(tool_name: str) -> str:
    """One line per known limitation for the tool, or an empty string."""
    from . import traps

    lines: list[str] = []
    for symbol in symbols_for(tool_name):
        for row in traps.effective_traps(symbol)[:1]:
            if row.status == "gated":
                lines.append(
                    f"Needs Resolve {row.floor} or later ({row.evidence}): {row.recommended}"
                )
            else:
                lines.append(f"Known limitation ({row.evidence}): {row.reality}")
    return "\n".join(lines)
