### BREAKING

- Media pool tools address clips and bins by unique id. Every clip tool takes `clip_id` (batch tools `clip_ids`) and bin tools `folder_id`; a name, stem or file path still works, but a name shared by two clips (`A001.mov` and `A001.wav`, or one file name in two bins) is now an `AMBIGUOUS_ADDRESS` error listing each candidate as `{name, unique_id, bin_path, file_path}` instead of an arbitrary pick. A bin that cannot be resolved is an error, never the current bin or the root.
- Batch tools (`cutmaster_delete_clips`, `move_clips`, `relink_clips`, `unlink_clips`, `export_metadata`, `delete_bins`, `move_bins`) resolve every reference first and fail whole, naming `resolved` and `unresolved`, before anything reaches Resolve. An empty list or a bare string is refused. `delete_bins` and `move_bins` refuse the root bin. `cutmaster_export_metadata` with no clips is refused: pass `all_clips=True` to export the whole pool.
- Results are JSON with read-back, not sentences: `cutmaster_search_clips`, `create_bin`, `set_current_bin`, `delete_*`, `move_*`, `set_clip_*`, `relink_clips`, `unlink_clips`, `link_proxy_media`, `unlink_proxy_media`, `replace_clip`, `export_metadata`, `refresh_bins`. A write Resolve accepted but did not keep (a dropped `Reel Name`, a clip colour on a generator, a relink that changed nothing) is an error.
- `cutmaster_create_bin` returns the existing bin (`created: false`) when a sibling has that name; pass `allow_duplicate=True` for a second one.
- `cutmaster_transcribe_clip` and `cutmaster_transcribe_folder` return `{done, state, status, clips_in_scope, clips_done, verified}` instead of `{transcribed: true}`: the bool only means the job was queued. They wait up to `wait_seconds` (default 30) for `Project.GetTranscribeAudioStatus()` and check each clip. `cutmaster_smart_reframe` does the same with `GetSmartReframeStatus()`. A second job while one runs is refused with `RESOLVE_BUSY`.
- `cutmaster_ingest_media` and `cutmaster_ingest_with_bins` return the new shapes (`scanned`, `imported`, `missing`, `items`, `metadata_verified`; `bins_created` as paths, `imported_per_bin`, `errors`); an unknown `media_types` or `bin_by` is an error.
- `cutmaster_auto_sync_audio` reports `synced` only when a clip's `Synced Audio` property changed, refuses a list without a video and an audio clip, and fails on a missing or ambiguous clip with an MCP error instead of a JSON `error` key.

### Added

- `clip_id`, `clip_ids`, `folder_id`, `bin_ids`, `target_id`, `parent_id`, `timeline_item_id` parameters (see above), `limit` on `cutmaster_search_clips` (`truncated` and `total` when capped), `all_clips` on `export_metadata`, `metadata` (object) on `cutmaster_set_clip_metadata`, `dry_run` and `clip_ids` on `cutmaster_auto_sync_audio`.
- `cutmaster_list_bins` rows carry `unique_id`, `parent_folder_id`, `subfolder_count` and `is_stale`; `cutmaster_get_clip_info` returns `fps`, `start_tc` and `audio_sample_rate`.
- `use_speaker_detection` and `transcribe_as_nested_clip` on the transcribe tools and `clear_nested_clip_transcription` on `cutmaster_clear_clip_transcription`, sent only when supplied and the build is new enough (`VERSION_TOO_OLD` otherwise).

### Fixed

- `cutmaster_import_media` and both ingest tools check that each path exists, name the missing ones, name the files Resolve refused (`not_imported_files`; Resolve skips an unreadable file without a word), verify the parent bin of each imported item and restore the current bin. `ingest_with_bins` no longer imports into the parent bin when `AddSubFolder` fails, and a second run reuses its bins instead of doubling them.
- `cutmaster_export_metadata` redirects temp-folder targets, checks that a file was written and counts its rows (Resolve writes UTF-16).
- `cutmaster_relink_clips`, `unlink_clips`, `replace_clip` and the proxy tools return the file and proxy path before and after, so the old path is on record; `relink_clips` needs a directory and `replace_clip` an existing absolute file.
- `cutmaster_create_magic_mask` and `regenerate_magic_mask` answer a mask that was never seeded with the Color-page steps (`needs_operator`) instead of "Failed"; the four clip AI tools refuse a transition, generator or subtitle item and accept `timeline_item_id`.
- `cutmaster_list_bins`, `get_current_bin`, `set_current_bin` and every bin tool agree on `Master/...` paths.
- Safety: `cutmaster_unlink_proxy_media` snapshots the project first. Classes in `safety/classes.py` are unchanged.
- Live on 21.2.1.7: `AddSubFolder` makes the new bin current and `DeleteFolders` makes the deleted bin's parent current, so `cutmaster_create_bin`, `cutmaster_delete_bins` and both ingest tools (which restored to a bin that had already moved) now put the starting bin back.
- `cutmaster_delete_bins` now says what Resolve does: `DeleteFolders` deletes the clips inside the bin too. The result lists every clip that went with it.
- The speaker-detection argument is position 1 of `TranscribeAudio`; omitted means on (live: `Speaker 1`, `Speaker 2`), `false` gives one segment with no speaker. The docstrings say so, and that the job status stays `Complete` after a job.
