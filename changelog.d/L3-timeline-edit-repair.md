### BREAKING

- Timeline item tools: `item_index` is now **1-based** (1 = the first item on the track), matching track indexes. It defaulted to 0 and counted from 0 before; an old call with `item_index=0` is refused with a message, any other old value now selects the next item, so address items with `timeline_item_id` (the `unique_id` from `cutmaster_list_timeline_items`). Affects `cutmaster_get_item_property`, `cutmaster_set_item_property`, `cutmaster_set_composite_mode`, `cutmaster_set_opacity`, `cutmaster_set_transform`, `cutmaster_set_crop`, `cutmaster_set_speed`, `cutmaster_set_clip_enabled`, the version, take, flag, clip-colour, marker and colour-group item tools. `cutmaster_create_compound_clip` and `cutmaster_create_fusion_clip` take 1-based `item_indices` or `item_ids`. `timeline_edit._get_timeline_item` keeps its 0-based default for the other lanes that import it (pass `one_based=True`).
- `cutmaster_list_timeline_items`: rows are `{index (1-based), unique_id, name, start, end, duration, start_relative, end_relative, kind}`; `start` comes from `GetStart()` (the undocumented `Start` property is gone) and a transition row carries its type, category, duration and alignment.
- `cutmaster_relink_offline_clips` is a preview by default (`dry_run=True`); pass `dry_run=False` to relink.
- `cutmaster_conform_timeline`, `cutmaster_import_timeline_file`, `cutmaster_import_timeline`: the import no longer changes the project's frame rate and resolution on Resolve 21.2.1 unless `set_project_settings=True`.
- Failures that came back as `"Error: ..."` text or `"No current timeline."` are raised as typed errors; successes that came back as sentences are JSON with a read-back.

### Added

- Every timeline-scoped tool takes `timeline` (a name or unique id; empty = the current timeline); an ambiguous name is an error that lists the ids. The caller's current timeline is restored after the call.
- `cutmaster_export_timeline` and the `cutmaster_export_*` tools pass all three arguments to `Timeline.Export`, read the constants at call time, add ALE, ALE_CDL, Dolby Vision, FCPXML versions, EDL and AAF modes, save the project first and check the file (or the FCPXML bundle's `Info.fcpxml`).
- `cutmaster_create_timeline`: `start_timecode`, `if_exists` (`fail`, `version`, `reuse`), `make_current`; `cutmaster_create_timeline_from_clips`: all-or-nothing clip names, `if_exists`, `make_current`.
- `cutmaster_add_track`: audio sub-type validation, a cap of 32 tracks, and an `index` that is refused rather than silently appended when it does not land.
- `cutmaster_import_timeline_file`: `import_source_clips`, `source_clips_folders`, `timeline_name`, `interlace_processing`, `set_project_settings`, `make_current`.
- `cutmaster_add_clips_to_track`: `record_frame` with `record_frame_mode`, `start_frames`, `end_frames`.
- `cutmaster_set_transform`: `pan_px`, `tilt_px`, `zoom_gang`, `flip_x`, `flip_y`, `pitch`, `yaw`; `cutmaster_set_crop`: `retain`; `cutmaster_set_speed`: `pitch_correction`, `stretch_keyframes`, `ripple`, `motion_estimation`.
- `cutmaster_create_subtitles_from_audio` and `cutmaster_detect_scene_cuts` wait for the non-blocking job (`wait_seconds`), report the final status and count subtitle tracks or cuts only after `Complete`; `extended_language_support` and `settings_form`.
- `describe_track_items(tl, track_type, index)` in `tools/timeline_edit.py`: the one item classifier other lanes import.

### Fixed

- `cutmaster_import_timeline`, `cutmaster_import_timeline_file`, `cutmaster_conform_timeline`: `ImportTimelineFromFile` returns one timeline, not a list; the import was reported as a failure while the timeline had been imported.
- `cutmaster_set_current_timeline`, `cutmaster_duplicate_timeline`, `cutmaster_delete_timelines`, `cutmaster_detect_scene_cuts`, `cutmaster_quick_assembly`, `cutmaster_assembly_from_bin`, `cutmaster_conform_timeline`: the current timeline is proved by read-back and restored; deleting by name no longer deletes every timeline with that name.
- `cutmaster_set_speed` wrote a `SpeedFactor` key that does not exist and a string where the retime constants are numbers; it now calls `SetSpeed` (Resolve 21.1+) and says so on an older build.
- `cutmaster_set_composite_mode` sent display strings; it sends the `COMPOSITE_*` constant.
- `cutmaster_set_crop` swallowed failed keys; the crop keys are one all-or-none write.
- Grade version tools sent `"local"`/`"remote"` where the API takes 0/1; flag, marker and clip-colour tools read back what Resolve holds (`All` is accepted where the API takes it; generators and titles that drop a clip colour are reported).
- `cutmaster_append_clips_to_timeline`, `cutmaster_quick_assembly`, `cutmaster_assembly_from_bin`, `cutmaster_add_clips_to_track` place clips with canonical clip infos validated first (track index and lock, subtitle items, overlaps, record frames) and prove the placement from the track item counts after saving.
- `cutmaster_verify_timeline_media` and `cutmaster_conform_timeline` separate `missing` from `unlinked`, treat a foreign-OS path and an image sequence correctly, and report item ids.
- Timeline marker tools say that `frame` is timeline-relative, accept `timecode`, warn on an out-of-range frame and read every write back.
