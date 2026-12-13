### Added

- Frame export without the Gallery: `cutmaster_export_current_frame` (png, jpg or tif; optional `timecode`; no page switch, no still left behind).
- Delivery: `cutmaster_check_render_progress` (progressing, quiet, stalled, completed, failed by job percentage and output-folder change), `cutmaster_verify_render_output` (a 100% job can hold a stub: ffprobe streams, duration against the marks, image sequences, folders), `cutmaster_get_render_mode`, `cutmaster_set_render_mode`, `cutmaster_delete_render_preset`, `cutmaster_update_render_preset`, `cutmaster_set_quick_export_enabled`, `cutmaster_get_quick_export_presets`, `cutmaster_get_audio_render_formats`, `cutmaster_get_audio_render_codecs`, `cutmaster_list_render_workstations`, `cutmaster_set_render_job_workstation`.
- Project and runtime: `cutmaster_get_current_project_folder`, `cutmaster_list_project_attributes`, `cutmaster_rename_project`, `cutmaster_list_project_presets`, `cutmaster_reset_intellisearch_analysis`, `cutmaster_check_version_support`, `cutmaster_runtime_status`, `cutmaster_list_extras_packages`, `cutmaster_install_extras_package`, `cutmaster_uninstall_extras_package`.
- Presets and mattes: `cutmaster_list_burn_in_presets`, `cutmaster_load_burn_in_preset`, `cutmaster_delete_burn_in_preset`, `cutmaster_list_layout_presets`, `cutmaster_add_clip_mattes`, `cutmaster_add_timeline_mattes`.

### Fixed

- `cutmaster_save_render_preset` put the user on the Deliver page (`SaveAsNewRenderPreset` switches pages on 21.2.1.7); the page is restored now.
