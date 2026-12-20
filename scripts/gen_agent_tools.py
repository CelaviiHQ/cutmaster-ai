#!/usr/bin/env python
"""Assign every registered tool to an agent, and write the agents' ``tools:`` lists (L10-S-020).

One table, ``ASSIGN``, says which tools each agent may call; ``EXEMPT`` lists the tools no agent
gets, each with a reason.  Globs match the bare tool name (``cutmaster_`` stripped).  The script:

* loads the registry (``CUTMASTER_SURFACE=full``) and fails when a tool is neither assigned nor
  exempt, or a pattern matches nothing (so a new tool cannot ship without a decision);
* checks the two read-only agents hold only read-class tools (and a short list of frame exports);
* rewrites the ``tools:`` block in each ``agents/<name>.md`` with the plugin-registered form
  ``mcp__plugin_cutmaster-ai_cutmaster-ai__<tool>``;
* writes ``docs/agent-tool-map.md`` (the table people read).

Usage: python scripts/gen_agent_tools.py [--check]
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = ROOT / "agents"
MAP_DOC = ROOT / "docs" / "agent-tool-map.md"
CLASSES = ROOT / "src" / "cutmaster_ai" / "safety" / "classes.json"

#: The plugin registers the server, so a tool is ``mcp__plugin_<plugin>_<server>__<tool>``.
TOOL_PREFIX = "mcp__plugin_cutmaster-ai_cutmaster-ai__"
PREFIX = "cutmaster_"

# Orientation and the run tools every write agent needs.  The run tools only matter on the
# opt-in `search` surface (CUTMASTER_SURFACE=search), where every other tool is reached through
# them; the hook judges the tool inside the call.
COMMON = [
    "runtime_status",
    "get_version",
    "check_version_support",
    "describe_tool",
    "search_tools",
    "get_current_project",
    "get_current_timeline",
    "switch_page",
    "run_read",
    "run_write",
    "run_destructive",
    "job_status",
    "list_jobs",
]
# The read-only agents never switch pages and never write through the run tools.
COMMON_READ_ONLY = [
    "runtime_status",
    "get_version",
    "check_version_support",
    "describe_tool",
    "search_tools",
    "get_current_project",
    "get_current_timeline",
    "run_read",
]

FRAME_MATH = [
    "frame_info",
    "frame_to_seconds",
    "seconds_to_frame",
    "resolve_timeline_time_to_source",
]
PLAYHEAD = ["get_playhead_position", "set_playhead_position", "get_current_video_item"]
FRAMES_LOOK = [
    "capture_frame",
    "contact_sheet",
    "export_current_frame",
    "export_clip_frame",
    "export_clip_thumbnails",
    "measure_frame",
    "assess_grade",
    "analyze_frame",
    "compare_frames",
    "describe_shot",
]

ASSIGN: dict[str, list[str]] = {
    "colorist": COMMON
    + FRAME_MATH
    + PLAYHEAD
    + FRAMES_LOOK
    + [
        # grade, nodes, LUTs, DCTL
        "get_cdl",
        "set_cdl",
        "get_node_graph",
        "set_node_label",
        "get_node_color",
        "set_node_color",
        "reset_node_colors",
        "set_node_enabled",
        "set_node_cache_mode",
        "set_lut",
        "get_lut",
        "apply_dctl_to_node",
        "copy_grades",
        "copy_grade_to_all",
        "apply_grade_from_drx",
        "quick_grade",
        "batch_apply_lut",
        "setup_log_grade",
        "list_cst_luts",
        "lut_library_status",
        "list_luts",
        "scan_lut_folder",
        "read_lut",
        "install_lut",
        "install_lut_file",
        "remove_lut",
        "refresh_lut_list",
        "attenuate_lut",
        "export_lut",
        "get_lut_install_guide",
        "apply_arri_cdl_lut",
        "apply_auto_color",
        "clear_auto_color",
        "get_auto_color",
        "set_auto_color_enabled",
        "reset_clip_grade",
        "probe_grade",
        "plan_prebalance",
        "plan_reference_match",
        "match_look",
        "match_to_reference",
        "color_assist",
        "generate_look_reference",
        "grade_loop",
        "list_dctls",
        "read_dctl",
        "validate_dctl_source",
        "validate_dctl_native",
        "list_dctl_templates",
        "render_dctl_template",
        "install_dctl",
        "remove_dctl",
        "get_dctl_search_paths",
        "encrypt_dctl",
        "set_color_science_mode",
        "set_color_space",
        # gallery, versions, groups
        "grab_still",
        "grab_all_stills",
        "grab_and_export_still",
        "list_stills",
        "export_stills",
        "import_stills",
        "delete_stills",
        "set_still_label",
        "list_gallery_albums",
        "get_current_album",
        "set_current_album",
        "create_still_album",
        "create_power_grade_album",
        "list_power_grade_albums",
        "rename_album",
        "list_versions",
        "add_version",
        "load_version",
        "rename_version",
        "delete_version",
        "grade_version_snapshot",
        "grade_version_restore",
        "list_color_groups",
        "create_color_group",
        "delete_color_group",
        "rename_color_group",
        "assign_to_color_group",
        "remove_from_color_group",
        "get_color_group_clips",
        "get_item_color_group",
        "get_pre_clip_graph",
        "get_post_clip_graph",
        "set_group_graph_lut",
        # where the clip is
        "list_timelines",
        "set_current_timeline",
        "list_timeline_items",
        "get_item_info",
        "get_item_property",
        "get_selected_timeline_items",
        "get_item_cache_state",
        "set_item_cache_state",
        "get_keyframe_mode",
        "set_keyframe_mode",
        "get_item_clip_color",
        "set_item_clip_color",
        "clear_item_clip_color",
    ],
    "editor": COMMON
    + FRAME_MATH
    + PLAYHEAD
    + [
        # timelines and the cut pipeline
        "list_timelines",
        "create_timeline",
        "create_timeline_from_clips",
        "set_current_timeline",
        "delete_timelines",
        "duplicate_timeline",
        "set_timeline_name",
        "get_timeline_setting",
        "set_timeline_setting",
        "set_timeline_start_timecode",
        "get_timeline_enabled",
        "set_timeline_enabled",
        "build_timeline_from_plan",
        "compare_timeline_to_plan",
        "snapshot_timeline",
        "import_timeline_checked",
        "import_timeline",
        "export_timeline",
        "append_clips_to_timeline",
        "append_subclips_with_ranges",
        "add_clips_to_track",
        "import_into_timeline",
        "quick_assembly",
        "assembly_from_bin",
        "cut_prepare",
        "cut_digest",
        "cut_validate_plan",
        "cut_review",
        "cut_build",
        "cut_broll",
        "plan_report",
        # tracks and items
        "get_track_count",
        "add_track",
        "delete_track",
        "set_track_name",
        "get_track_name",
        "get_track_info",
        "set_track_enabled",
        "set_track_lock",
        "list_timeline_items",
        "get_item_info",
        "get_item_property",
        "set_item_property",
        "get_item_position",
        "set_item_position",
        "set_item_start",
        "set_item_end",
        "set_item_left_offset",
        "set_item_right_offset",
        "set_item_name",
        "set_clip_enabled",
        "set_composite_mode",
        "set_opacity",
        "set_transform",
        "set_crop",
        "set_speed",
        "add_transition",
        "set_transition",
        "get_transition",
        "move_timeline_items",
        "delete_timeline_clips",
        "delete_gaps",
        "ripple_delete_silence",
        "get_linked_items",
        "set_clips_linked",
        "get_item_fades",
        "set_item_fades",
        "copy_item_attributes",
        "add_effect",
        "get_effects",
        "list_available_effects",
        "move_effect",
        "set_effect_enabled",
        "delete_effects",
        "add_item_flag",
        "get_item_flags",
        "clear_item_flags",
        "get_item_clip_color",
        "set_item_clip_color",
        "clear_item_clip_color",
        "get_selected_timeline_items",
        "create_compound_clip",
        "decompose_compound_clip",
        "build_multicam",
        "create_multicam_clip",
        "flatten_multicam",
        "speaker_switch",  # D4: a new flat timeline cut to whoever speaks, or switch markers
        "list_takes",
        "add_take",
        "select_take",
        "finalize_take",
        "delete_take",
        "smart_reframe",
        "auto_reframe",  # #8: a new 9:16 timeline framed on a tracked subject; plan first, apply second
        "get_timeline_ai_job_status",
        # titles
        "insert_generator",
        "insert_title",
        "insert_fusion_title",
        "insert_fusion_generator",
        "place_title_on_track",
        "set_title_text",
        "get_title_text",
        # mattes
        "segment_object",
        "estimate_depth",
        "cutout_subject",
        "place_matte",
        "track_body",  # rotomation 1: 2D pose per person, overlay clip, contact sheet
        "attach_joint",  # rotomation 1: a Fusion tool input follows a joint
        # markers
        "add_timeline_marker",
        "add_timeline_markers",
        "detect_beats",  # L7-O-019: tempo and beats of the music item
        "mark_beats",  # L7-O-019: markers on the beats
        "get_timeline_markers",
        "delete_timeline_marker_at_frame",
        "delete_timeline_marker_by_custom_data",
        "delete_timeline_markers_by_color",
        "get_timeline_marker_by_custom_data",
        "get_timeline_marker_custom_data",
        "update_timeline_marker_custom_data",
        "add_item_marker",
        "get_item_markers",
        "delete_item_marker_at_frame",
        "delete_item_marker_by_custom_data",
        "delete_item_markers_by_color",
        "get_item_marker_by_custom_data",
        "get_item_marker_custom_data",
        "update_item_marker_custom_data",
        "add_clip_marker",
        "get_clip_markers",
        "delete_clip_marker_at_frame",
        "delete_clip_marker_by_custom_data",
        "delete_clip_markers_by_color",
        "get_clip_marker_by_custom_data",
        "get_clip_marker_custom_data",
        "update_clip_marker_custom_data",
        "suggest_markers",
        "get_mark_in_out",
        "set_mark_in_out",
        "clear_mark_in_out",
        "get_clip_marks",
        "set_clip_marks",
        "clear_clip_marks",
        # media and speech to text
        "list_bins",
        "get_current_bin",
        "set_current_bin",
        "list_clips",
        "search_clips",
        "index_clips",
        "find_duplicate_takes",
        "get_clip_info",
        "transcribe_clip",
        "transcribe_folder",
        "transcribe_timeline",
        "get_clip_transcription",
        "set_clip_transcription",
        "transcription_capabilities",
        "create_subtitles_from_audio",
        "detect_scene_cuts",
        "analyze_intellisearch",
        "analyze_slate",
        # looking at the cut (read only)
        "review_cuts",
        "find_shot_cuts",
        "contact_sheet",
        "capture_frame",
        "export_current_frame",
        "timeline_critique",
        "visual_continuity_check",
        "describe_shot",
        "ocr_frame",
    ],
    "conform": COMMON
    + FRAME_MATH
    + [
        "list_timelines",
        "set_current_timeline",
        "duplicate_timeline",
        "snapshot_timeline",
        "compare_timeline_to_plan",
        "import_timeline",
        "import_timeline_file",
        "import_timeline_checked",
        "export_timeline",
        "export_edl",
        "export_fcpxml",
        "export_aaf",
        "export_otio",
        "export_csv",
        "export_metadata",
        "conform_timeline",
        "conform_lint",
        "relink_clips",
        "relink_offline_clips",
        "unlink_clips",
        "replace_clip",
        "replace_clip_preserve_sub_clip",
        "link_full_resolution_media",
        "link_proxy_media",
        "unlink_proxy_media",
        "verify_timeline_media",
        "list_timeline_items",
        "get_item_info",
        "get_linked_items",
        "get_timeline_setting",
        "set_timeline_setting",
        "list_bins",
        "list_clips",
        "search_clips",
        "get_clip_info",
        "get_clip_third_party_metadata",
        "import_media",
        "import_from_storage",
        "browse_storage",
        "list_files_in_storage",
        "reveal_in_storage",
        "list_volumes",
        "detect_scene_cuts",
        "find_shot_cuts",
        "detect_vfr",
        "auto_sync_audio",
        "auto_align_clips",
        "transcribe_clip",
        "transcribe_folder",
        "get_current_bin",
        "set_current_bin",
        "capture_frame",
        "contact_sheet",
    ],
    "delivery": COMMON
    + FRAME_MATH
    + [
        "get_render_formats",
        "get_render_codecs",
        "get_render_resolutions",
        "get_audio_render_formats",
        "get_audio_render_codecs",
        "set_render_format_and_codec",
        "get_render_format_and_codec",
        "get_render_settings",
        "set_render_settings",
        "get_render_mode",
        "set_render_mode",
        "list_render_presets",
        "load_render_preset",
        "save_render_preset",
        "import_render_preset",
        "export_render_preset",
        "delete_render_preset",
        "update_render_preset",
        "add_render_job",
        "get_render_jobs",
        "delete_render_job",
        "delete_all_render_jobs",
        "start_render",
        "stop_render",
        "is_rendering",
        "get_render_job_status",
        "render_status",
        "check_render_progress",
        "wait_for_render",
        "prepare_render_job",
        "prepare_delivery_job",
        "resolve_delivery_target",
        "list_delivery_targets",
        "quick_deliver",
        "batch_deliver",
        "deliver_outputs",
        "restore_clip_overrides",
        "verify_render_output",
        "verify_deliverable",
        "verify_timeline_media",
        "project_lint",
        "list_render_workstations",
        "set_render_job_workstation",
        "quick_export",
        "quick_export_status",
        "set_quick_export_enabled",
        "get_quick_export_presets",
        "list_burn_in_presets",
        "load_burn_in_preset",
        "import_burn_in_preset",
        "export_burn_in_preset",
        "delete_burn_in_preset",
        "get_output_blanking",
        "set_output_blanking",
        "get_use_timeline_for_output_blanking",
        "set_use_timeline_for_output_blanking",
        "set_superscale_settings",
        "get_project_setting",
        "get_timeline_setting",
        "list_timelines",
        "set_current_timeline",
        "create_subtitles_from_audio",
        "measure_loudness",
        "measure_loudness_sections",
        "list_loudness_standards",
        "export_stills",
        "capture_frame",
        "contact_sheet",
    ],
    "producer": COMMON
    + FRAME_MATH
    + [
        "describe_api",
        "search_api",
        "list_projects",
        "create_project",
        "open_project",
        "save_project",
        "close_project",
        "delete_project",
        "rename_project",
        "export_project",
        "import_project",
        "archive_project",
        "restore_project",
        "snapshot_project",
        "list_project_folders",
        "create_project_folder",
        "delete_project_folder",
        "open_project_folder",
        "get_current_project_folder",
        "goto_parent_folder",
        "goto_root_folder",
        "get_current_database",
        "list_databases",
        "switch_database",
        "get_project_setting",
        "set_project_setting",
        "list_project_attributes",
        "list_project_presets",
        "set_timeline_format",
        "set_proxy_mode",
        "set_optimized_media_mode",
        "set_cache_mode",
        "set_superscale_settings",
        "set_color_science_mode",
        "set_color_space",
        "list_layout_presets",
        "save_layout_preset",
        "load_layout_preset",
        "update_layout_preset",
        "delete_layout_preset",
        "export_layout_preset",
        "import_layout_preset",
        # media pool
        "import_media",
        "import_from_storage",
        "import_bin_file",
        "ingest_media",
        "ingest_with_bins",
        "create_bin",
        "delete_bins",
        "move_bins",
        "rename_bin",
        "refresh_bins",
        "list_bins",
        "get_current_bin",
        "set_current_bin",
        "export_bin",
        "list_clips",
        "search_clips",
        "index_clips",
        "find_duplicate_takes",
        "get_clip_info",
        "rename_clip",
        "move_clips",
        "delete_clips",
        "organize_clips",
        "refresh_clip",
        "set_selected_clip",
        "get_selected_clips",
        "set_clip_metadata",
        "copy_clip_metadata",
        "export_metadata",
        "get_clip_third_party_metadata",
        "set_clip_third_party_metadata",
        "set_clip_property",
        "set_clip_color",
        "get_clip_color",
        "clear_clip_color",
        "link_proxy_media",
        "unlink_proxy_media",
        "link_full_resolution_media",
        "monitor_growing_file",
        "detect_vfr",
        "browse_storage",
        "list_files_in_storage",
        "reveal_in_storage",
        "list_volumes",
        "get_clip_marks",
        "set_clip_marks",
        "clear_clip_marks",
        # AI media analysis, extras
        "transcribe_clip",
        "transcribe_folder",
        "get_clip_transcription",
        "set_clip_transcription",
        "clear_clip_transcription",
        "clear_folder_transcription",
        "transcription_capabilities",
        "analyze_intellisearch",
        "analyze_slate",
        "reset_intellisearch_analysis",
        "list_extras_packages",
        "install_extras_package",
        "uninstall_extras_package",
        # status
        "list_timelines",
        "list_timeline_items",
        "get_render_jobs",
        "is_rendering",
        "render_status",
        "verify_timeline_media",
        "project_lint",
    ],
    "sound": COMMON
    + FRAME_MATH
    + PLAYHEAD
    + [
        "get_audio_track_info",
        "get_audio_clip_properties",
        "set_audio_clip_level",
        "normalize_audio_level",
        "get_normalize_audio_modes",
        "analyze_audio_levels",
        "apply_fairlight_preset",
        "get_fairlight_presets",
        "insert_audio_at_playhead",
        "generate_speech",
        "classify_audio",
        "clear_audio_classification",
        "voice_isolation",
        "get_voice_isolation_state",
        "get_item_voice_isolation_state",
        "set_item_voice_isolation_state",
        "get_clip_audio_mapping",
        "get_source_audio_channel_mapping",
        "set_source_audio_channel_mapping",
        "measure_loudness",
        "measure_loudness_sections",
        "measure_level_under_events",
        "detect_beats",  # L7-O-019: tempo, beats and bars of music; ducking and cuts to the beat
        "mark_beats",  # L7-O-019
        "separate_stems",  # D5: vocals / music / drums / bass stems onto new audio tracks
        "list_loudness_standards",
        "plan_mix",
        "render_mix",
        "extract_timeline_audio",
        "audio_boundary_report",
        "get_audio_render_formats",
        "get_audio_render_codecs",
        "ripple_delete_silence",
        "transcribe_clip",
        "transcribe_timeline",
        "get_clip_transcription",
        "clear_clip_transcription",
        "get_track_count",
        "add_track",
        "set_track_name",
        "get_track_name",
        "get_track_info",
        "set_track_enabled",
        "set_track_lock",
        "list_timeline_items",
        "get_item_info",
        "get_item_fades",
        "set_item_fades",
        "add_timeline_marker",
        "get_timeline_markers",
        "import_media",
        "list_clips",
        "search_clips",
        "get_clip_info",
        "list_timelines",
    ],
    "vfx": COMMON
    + FRAME_MATH
    + PLAYHEAD
    + [
        "fusion_*",
        "add_fusion_comp",
        "import_fusion_comp",
        "export_fusion_comp",
        "delete_fusion_comp",
        "load_fusion_comp",
        "rename_fusion_comp",
        "get_fusion_comp_count",
        "insert_fusion_comp_into_timeline",
        "insert_fusion_generator",
        "insert_fusion_title",
        "create_fusion_clip",
        "install_fusion_template",
        "list_fuses",
        "read_fuse",
        "validate_fuse_source",
        "list_fuse_templates",
        "render_fuse_template",
        "install_fuse",
        "remove_fuse",
        "get_fuse_search_paths",
        "refresh_fuses",
        "list_scripts",
        "read_script",
        "install_script",
        "remove_script",
        "execute_lua",
        "create_magic_mask",
        "regenerate_magic_mask",
        "find_magic_masks",
        "stabilize",
        "remove_motion_blur",
        "add_clip_mattes",
        "add_timeline_mattes",
        "chroma_key",
        "segment_object",
        "estimate_depth",
        "cutout_subject",
        "place_matte",
        "track_body",  # rotomation 1: 2D pose per person, overlay clip, contact sheet
        "attach_joint",  # rotomation 1: a Fusion tool input follows a joint
        "place_title_on_track",
        "set_title_text",
        "get_title_text",
        "insert_title",
        "insert_generator",
        "set_transform",
        "set_opacity",
        "set_composite_mode",
        "add_effect",
        "get_effects",
        "list_available_effects",
        "list_timelines",
        "list_timeline_items",
        "get_item_info",
        "get_item_property",
        "set_item_property",
        "capture_frame",
        "contact_sheet",
        "export_current_frame",
    ],
    # Read-only agents: numbers and frames, never a write (L10-S-023, S-024).
    "grade-match-verifier": COMMON_READ_ONLY
    + [
        "capture_frame",
        "contact_sheet",
        "export_current_frame",
        "measure_frame",
        "assess_grade",
        "probe_grade",
        "get_cdl",
        "get_node_graph",
        "get_lut",
        "list_versions",
        "get_node_color",
        "get_item_color_group",
        "get_color_group_clips",
        "get_pre_clip_graph",
        "get_post_clip_graph",
        "list_timeline_items",
        "get_item_info",
        "get_item_property",
        "get_playhead_position",
        "get_current_video_item",
        "get_selected_timeline_items",
        "list_timelines",
        "frame_info",
        "frame_to_seconds",
        "seconds_to_frame",
        "resolve_timeline_time_to_source",
        "list_stills",
        "list_gallery_albums",
        "get_current_album",
        "get_auto_color",
        "plan_reference_match",
    ],
    "cut-reviewer": COMMON_READ_ONLY
    + [
        "review_cuts",
        "find_shot_cuts",
        "job_status",  # find_shot_cuts is a background job; its result is read here
        "contact_sheet",
        "capture_frame",
        "timeline_critique",
        "visual_continuity_check",
        "list_timelines",
        "list_timeline_items",
        "get_item_info",
        "get_item_position",
        "get_track_count",
        "get_track_info",
        "get_track_name",
        "get_timeline_markers",
        "get_item_markers",
        "get_timeline_setting",
        "snapshot_timeline",
        "compare_timeline_to_plan",
        "cut_digest",
        "cut_validate_plan",
        "cut_review",
        "cut_broll",
        "plan_report",
        "conform_lint",
        "list_clips",
        "get_clip_info",
        "get_playhead_position",
        "get_current_video_item",
        "frame_info",
        "frame_to_seconds",
        "seconds_to_frame",
        "resolve_timeline_time_to_source",
        "get_linked_items",
        "verify_timeline_media",
    ],
}

#: Tools no agent gets, with the reason.  Globs on the bare name.
EXEMPT: list[tuple[str, str]] = [
    (
        "add_node",
        "unsupported: no Resolve build creates nodes through the scripting API; the tool only refuses",
    ),
    (
        "add_group_graph_node",
        "unsupported: no Resolve build creates group-graph nodes; the tool only refuses",
    ),
    (
        "set_audio_track_volume",
        "deprecated: Resolve has no track-level volume; the tool always raises",
    ),
    (
        "execute_python",
        "code execution is off in the plugin build and in no agent's list; a user turns it on deliberately",
    ),
]

#: Read-only agents may hold read-class tools, plus these frame exports (they write an image
#: file to scratch, never to the project).
READ_ONLY_AGENTS = {"grade-match-verifier", "cut-reviewer"}
READ_ONLY_ALLOWED_WRITES = {"export_current_frame"}


def _bare(name: str) -> str:
    return name[len(PREFIX) :] if name.startswith(PREFIX) else name


def registry() -> list[str]:
    os.environ["CUTMASTER_SURFACE"] = "full"
    sys.path.insert(0, str(ROOT / "src"))
    import cutmaster_ai  # noqa: F401  (registers every tool)
    from cutmaster_ai.config import mcp

    return sorted(_bare(t.name) for t in asyncio.run(mcp.list_tools(run_middleware=False)))


def classes() -> dict:
    return json.loads(CLASSES.read_text(encoding="utf-8"))


def build(tools: list[str] | None = None) -> dict:
    """{"agents": {agent: [bare names]}, "exempt": {bare name: reason}, "problems": [..]}."""
    tools = tools if tools is not None else registry()
    problems: list[str] = []
    agents: dict[str, list[str]] = {}
    for agent, patterns in ASSIGN.items():
        picked: set[str] = set()
        for pat in patterns:
            hits = fnmatch.filter(tools, pat)
            if not hits:
                problems.append(f"{agent}: pattern {pat!r} matches no registered tool")
            picked.update(hits)
        agents[agent] = sorted(picked)
    exempt: dict[str, str] = {}
    for pat, reason in EXEMPT:
        hits = fnmatch.filter(tools, pat)
        if not hits:
            problems.append(f"exempt: pattern {pat!r} matches no registered tool")
        for h in hits:
            exempt.setdefault(h, reason)
    # an exempt tool is in no agent's list (except where its reason says otherwise)
    for tool, reason in list(exempt.items()):
        holders = [a for a, names in agents.items() if tool in names]
        if holders and not reason.startswith("kept by"):
            problems.append(f"{tool} is exempt but {holders} list it")
        if holders:
            del exempt[tool]
    assigned = {t for names in agents.values() for t in names}
    for t in tools:
        if t not in assigned and t not in exempt:
            problems.append(f"{t} is in no agent's list and not exempt")
    cls = classes()
    for agent in READ_ONLY_AGENTS:
        for t in agents[agent]:
            c = cls[PREFIX + t]["class"]
            if c != "read" and t not in READ_ONLY_ALLOWED_WRITES:
                problems.append(f"{agent} is read-only but holds {t} ({c})")
    return {"agents": agents, "exempt": exempt, "problems": problems}


def frontmatter_block(names: list[str]) -> str:
    return "tools:\n" + "".join(f"  - {TOOL_PREFIX}{PREFIX}{n}\n" for n in names)


_BLOCK = re.compile(r"^tools:\n(?:[ \t]+- .*\n)+", re.M)


def apply_frontmatter(text: str, names: list[str]) -> str:
    head_end = text.index("\n---", 3)
    head, rest = text[:head_end], text[head_end:]
    if not _BLOCK.search(head + "\n"):
        raise SystemExit("agent file has no tools: block")
    new_head = _BLOCK.sub(lambda m: frontmatter_block(names), head + "\n", count=1).rstrip("\n")
    return new_head + rest


def render_doc(result: dict, tools: list[str]) -> str:
    cls = classes()
    agents = result["agents"]
    order = list(agents)
    lines = [
        "# Agent tool map",
        "",
        "Generated by `scripts/gen_agent_tools.py` from the tool registry; do not edit by hand.",
        "Change the assignment table in the script and run it again. `tests/test_agent_tools.py`",
        "fails when this file, an agent's `tools:` list or the registry disagree.",
        "",
        "Every registered tool is assigned to at least one agent or listed under",
        '"Unassigned by design". The two read-only agents hold read-class tools only.',
        "Inside the plugin a tool is named `mcp__plugin_cutmaster-ai_cutmaster-ai__<tool>`.",
        "",
        "| Tool | Safety class | Agents |",
        "| --- | --- | --- |",
    ]
    for t in tools:
        holders = [a for a in order if t in agents[a]]
        if not holders:
            continue
        lines.append(f"| `{PREFIX}{t}` | {cls[PREFIX + t]['class']} | {', '.join(holders)} |")
    lines += ["", "## Unassigned by design", "", "| Tool | Reason |", "| --- | --- |"]
    for t, why in sorted(result["exempt"].items()):
        lines.append(f"| `{PREFIX}{t}` | {why} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    tools = registry()
    result = build(tools)
    if result["problems"]:
        print("\n".join(result["problems"]))
        return 1
    doc = render_doc(result, tools)
    pending: dict[Path, str] = {MAP_DOC: doc}
    for agent, names in result["agents"].items():
        path = AGENTS_DIR / f"{agent}.md"
        if path.exists():
            pending[path] = apply_frontmatter(path.read_text(encoding="utf-8"), names)
        else:
            print(f"note: agents/{agent}.md does not exist yet")
    stale = [
        p for p, text in pending.items() if not p.exists() or p.read_text(encoding="utf-8") != text
    ]
    if "--check" in argv:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)}")
        return 1 if stale else 0
    for p in stale:
        p.write_text(pending[p], encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
