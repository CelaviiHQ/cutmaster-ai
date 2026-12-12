### BREAKING
- `cutmaster_set_proxy_mode`: the aliases now follow Blackmagic's documentation (`off`, `use_proxies_when_available`, `use_proxies_when_source_missing`); the old `prefer_camera_originals` and `prefer_proxies` meant the opposite of what they said and are refused with the new names.
- `cutmaster_set_color_science_mode`: `managed` now means `davinciYRGBColorManagedv2`; the legacy v1 stays reachable as `davinciYRGBColorManaged`.
- `cutmaster_get_render_settings` works again (it called `Project.GetRenderSettings`, which does not exist): it reads the settings back from a queued-and-deleted job and returns JSON.
- `cutmaster_set_render_settings` validates and whitelists the 36 documented keys, sends one key per call and returns `{ok, applied, ignored_settings, refused, warnings}` instead of a sentence.
- `cutmaster_render_status`, `cutmaster_get_render_job_status`: jobs carry a normalised `state` (queued, rendering, completed, failed) derived from percentage and error, never from the localised status text.
- `cutmaster_quick_deliver` and `cutmaster_batch_deliver` return `state`, `output_dir` and `expected_file` (was `status` and `output`); they pin render mode Single clip, check the queued job, and put the page, current timeline and render mode back.
- `cutmaster_switch_database`: `db_type` defaults to the local type of the build (`Local` on 21.2.1, `Disk` before), `Cloud` is refused, it refuses while a project is open unless `close_current=True`; `cutmaster_get_current_database` and `cutmaster_list_databases` return `{vocabulary, ...}` JSON using the 21.2.1 project-library calls.
- `cutmaster_stop_render` returns JSON and raises when the render does not stop; `cutmaster_start_render` takes job ids only (the no-argument Resolve form is gone) and returns per-job states.
### Fixed
- `cutmaster_set_optimized_media_mode` wrote a key that does not exist (`perfOptimizedMediaMode`); it writes `perfOptimisedMediaOn`. `cutmaster_set_cache_mode` wrote `videoCacheMode`; it writes `perfRenderCacheMode` with `none`/`smart`/`user`.
- `cutmaster_set_timeline_format` sent pixel-aspect values Resolve does not accept; it sends `square`, `16_9`, `4_3`, `cinemascope`.
- `cutmaster_export_render_preset`, `cutmaster_export_burn_in_preset`: the path is a folder for Resolve; the real `<name>.xml` path is returned and checked.
- `cutmaster_close_project`, `cutmaster_delete_project`, `cutmaster_create_project`, `cutmaster_open_project`, `cutmaster_export_project`: refuse while a render runs or a name collides, save first where the call would lose work, and report what Resolve actually holds afterwards.
### Added
- `cutmaster_get_version` reports `version_fields`, `edition` and `unavailable_on_this_build`.
- `cutmaster_set_project_setting` accepts numbers and booleans and returns the readback; `cutmaster_set_superscale_settings` accepts Auto (0) and 2x Enhanced; `cutmaster_set_timeline_format` takes `drop_frame`, `output_width`, `output_height`, `playback_frame_rate` (21.2+); `cutmaster_create_project` takes `media_location_path` (20.2.2+).
- `cutmaster_import_from_storage` takes `item_infos` for bounded ranges and reports the folder and item names; `cutmaster_list_files_in_storage` takes `limit` and `offset`; `cutmaster_set_keyframe_mode` accepts only All, Color and Sizing.
