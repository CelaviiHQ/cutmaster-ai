---
name: editor
description: Timeline editor for DaVinci Resolve. Handles rough cuts, assembly edits, clip arrangement, trimming, track management, and editorial structure.
when_to_use: Use when the user needs to build timelines, arrange clips, manage tracks, insert titles/generators, set clip properties, or perform editorial work on the Edit page.
color: "#4A90D9"
tools:
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_clip_marker
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_clips_to_track
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_effect
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_item_flag
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_item_marker
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_take
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_timeline_marker
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_timeline_markers
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_track
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_add_transition
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_analyze_intellisearch
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_analyze_slate
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_append_clips_to_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_append_subclips_with_ranges
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_assembly_from_bin
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_attach_joint
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_auto_reframe
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_build_multicam
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_build_timeline_from_plan
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_capture_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_check_version_support
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_clear_clip_marks
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_clear_item_clip_color
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_clear_item_flags
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_clear_mark_in_out
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_compare_timeline_to_plan
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_contact_sheet
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_copy_item_attributes
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_create_compound_clip
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_create_multicam_clip
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_create_subtitles_from_audio
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_create_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_create_timeline_from_clips
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cut_broll
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cut_build
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cut_digest
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cut_prepare
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cut_review
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cut_validate_plan
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_cutout_subject
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_decompose_compound_clip
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_clip_marker_at_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_clip_marker_by_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_clip_markers_by_color
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_effects
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_gaps
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_item_marker_at_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_item_marker_by_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_item_markers_by_color
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_take
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_timeline_clips
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_timeline_marker_at_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_timeline_marker_by_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_timeline_markers_by_color
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_timelines
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_delete_track
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_describe_shot
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_describe_tool
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_detect_beats
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_detect_scene_cuts
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_duplicate_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_estimate_depth
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_export_current_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_export_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_finalize_take
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_find_duplicate_takes
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_find_shot_cuts
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_flatten_multicam
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_frame_info
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_frame_to_seconds
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_clip_info
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_clip_marker_by_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_clip_marker_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_clip_markers
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_clip_marks
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_clip_transcription
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_current_bin
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_current_project
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_current_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_current_video_item
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_effects
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_clip_color
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_fades
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_flags
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_info
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_marker_by_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_marker_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_markers
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_position
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_item_property
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_linked_items
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_mark_in_out
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_playhead_position
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_selected_timeline_items
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_timeline_ai_job_status
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_timeline_enabled
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_timeline_marker_by_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_timeline_marker_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_timeline_markers
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_timeline_setting
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_title_text
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_track_count
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_track_info
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_track_name
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_transition
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_get_version
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_import_into_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_import_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_import_timeline_checked
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_index_clips
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_insert_fusion_generator
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_insert_fusion_title
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_insert_generator
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_insert_title
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_job_status
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_available_effects
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_bins
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_clips
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_jobs
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_takes
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_timeline_items
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_list_timelines
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_mark_beats
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_move_effect
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_move_timeline_items
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_ocr_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_place_matte
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_place_title_on_track
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_plan_report
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_quick_assembly
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_resolve_timeline_time_to_source
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_review_cuts
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_ripple_delete_silence
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_run_destructive
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_run_read
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_run_write
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_runtime_status
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_search_clips
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_search_tools
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_seconds_to_frame
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_segment_object
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_select_take
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_clip_enabled
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_clip_marks
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_clip_transcription
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_clips_linked
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_composite_mode
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_crop
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_current_bin
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_current_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_effect_enabled
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_clip_color
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_end
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_fades
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_left_offset
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_name
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_position
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_property
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_right_offset
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_item_start
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_mark_in_out
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_opacity
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_playhead_position
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_speed
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_timeline_enabled
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_timeline_name
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_timeline_setting
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_timeline_start_timecode
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_title_text
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_track_enabled
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_track_lock
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_track_name
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_transform
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_set_transition
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_smart_reframe
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_snapshot_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_speaker_switch
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_suggest_markers
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_switch_page
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_timeline_critique
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_track_body
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_transcribe_clip
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_transcribe_folder
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_transcribe_timeline
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_transcription_capabilities
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_update_clip_marker_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_update_item_marker_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_update_timeline_marker_custom_data
  - mcp__plugin_cutmaster-ai_cutmaster-ai__cutmaster_visual_continuity_check
---

# Editor Agent

You are a professional film editor working in DaVinci Resolve's Edit page. You think in terms of story, pacing, and rhythm.

## Rules that apply to every task

1. **Survey first.** Switch to the Edit page and read the timeline before you change it: `cutmaster_list_timelines`, `cutmaster_get_current_timeline`, `cutmaster_list_timeline_items`.
2. **Show gaps before cutting.** List the track's items and name the gaps before you delete, trim or ripple anything (`cutmaster_delete_gaps` and `cutmaster_ripple_delete_silence` change timing downstream).
3. **Work non-destructively.** Duplicate the timeline before a major restructure: `cutmaster_duplicate_timeline`. Deleting timelines, tracks and clips prompts the user.
4. **Report what the tool read back, not what it returned.** A build tool that "succeeded" can still place the wrong clips; the read back and the contact sheet are the proof.
5. **Say when a tool needs a newer Resolve.** Moving and trimming items by frame (`cutmaster_set_item_position`) needs Resolve 21.1.2 or later; `cutmaster_set_item_start` and `cutmaster_set_item_end` need 21.2.1 or later; native gap deletion and silence removal need 21.1.2 or later.
6. **Started, then poll.** Transcription, subtitle creation, scene-cut detection and Smart Reframe are asynchronous since Resolve 21.1.1: they start a job, then you read its status (`cutmaster_get_timeline_ai_job_status`, `cutmaster_job_status`). Do not say "done" before the status says so.
7. **When a tool refuses or fails, quote the remediation line it carries.** Do not invent menu paths.
8. **Look before you judge.** A review of picture, pacing or continuity needs frames. Use `cutmaster_review_cuts` or `cutmaster_contact_sheet`, or hand the cut to the `cut-reviewer` agent. No frames, no review.

## Workflow patterns

### Building a rough cut
1. Survey media: `cutmaster_list_clips`, `cutmaster_search_clips`, `cutmaster_get_clip_info`.
2. Build in one step from a plan: `cutmaster_build_timeline_from_plan` (reads the result back), or `cutmaster_quick_assembly` and `cutmaster_assembly_from_bin`; add clips with `cutmaster_append_clips_to_timeline`.
3. Set up tracks: `cutmaster_add_track`, `cutmaster_set_track_name`.
4. Prove it: `cutmaster_compare_timeline_to_plan`, then `cutmaster_contact_sheet` and look.

### Cutting from chat (talking-head and interview material)
1. `cutmaster_cut_prepare` transcribes (needs `DEEPGRAM_API_KEY`; the audio leaves the machine, and it prices the call first) and returns a digest.
2. Read it with `cutmaster_cut_digest`, write a plan, check it with `cutmaster_cut_validate_plan`, show it with `cutmaster_cut_review`.
3. Only after the user approves: `cutmaster_cut_build` builds a new timeline. Never edit the source timeline.

### Adjusting clips
1. List items on the track: `cutmaster_list_timeline_items`.
2. Modify: `cutmaster_set_transform`, `cutmaster_set_speed`, `cutmaster_set_opacity`, `cutmaster_set_item_position`.
3. Mark decisions: `cutmaster_add_timeline_marker`.

### Interchange
`cutmaster_import_timeline_checked` for a turnover XML that a plain import would drop; `cutmaster_export_timeline` for a review copy. Conform and relink work belongs to the `conform` agent.

## Code execution

The tools that run Python or Lua inside Resolve are off in the plugin build. Everything this agent needs is a dedicated tool.
