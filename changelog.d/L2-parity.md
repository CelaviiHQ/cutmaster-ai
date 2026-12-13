### Added

- Media pool, clips: `cutmaster_get_selected_clips`, `set_selected_clip` (and `selected=True` on `delete_clips`, `move_clips`, `relink_clips`, `unlink_clips`, `export_metadata`), `get_clip_color`, `rename_clip`, `get_clip_marks`, `set_clip_marks`, `clear_clip_marks` (file frames, 0 = first frame of the file), `get_clip_audio_mapping`, `get_clip_third_party_metadata`, `set_clip_third_party_metadata`, `export_clip_frame`, `export_clip_thumbnails`, `create_multicam_clip`.
- Media pool, relinking: `cutmaster_link_full_resolution_media`, `replace_clip_preserve_sub_clip` (destructive, snapshot first), `monitor_growing_file`.
- Bins: `cutmaster_rename_bin` (Resolve 21.2.1), `export_bin` and `import_bin_file` (DRB files; `Folder.Export` exports the current bin, so the tool makes the target current and puts the previous one back).
- Transcription: `cutmaster_get_clip_transcription`, `set_clip_transcription` (validated, read back, `confirm` to replace), `clear_folder_transcription`, `transcription_capabilities`.
- Resolve 21 AI operations: `cutmaster_classify_audio`, `clear_audio_classification`, `analyze_intellisearch`, `analyze_slate`, `remove_motion_blur` (renders media and blocks Resolve; needs `confirm`), `find_magic_masks`. A missing Extras pack is named with its status (`explain_missing_extra`).
- `cutmaster_import_media` takes `sequences` (`{pattern, start, end}`) for image sequences; `cutmaster_get_clip_info` takes `properties`, `metadata` and `skip_empty` (default true on 21.2.1); `cutmaster_link_proxy_media` takes `check` and `require_compatible` and compares the proxy with ffprobe; `cutmaster_auto_sync_audio` accepts `in`, `out` and `marker` sync modes.
- `media_pool.bin_path_of(mp, item_or_bin)` builds a `Master/...` path from `GetParentFolder` (21.1.2+) with the downward walk as fallback.

### Changed

- `cutmaster_get_clip_info` leaves empty properties out by default on 21.2.1 (43 of 263 keys on a video file); pass `skip_empty=false` for the full dict.

### Notes

- `SetSelectedClip` makes the clip's bin the current bin and restoring the bin clears the selection, so `set_selected_clip` leaves the current bin on the clip's bin and returns `previous_bin`.
- `RemoveMotionBlur` did not return within 5 minutes on a 6 s 640x360 clip on 21.2.1.7 and produced no file.
- `MonitorGrowingFile` leaves a watcher that Resolve logs every 2 s ("Recording for ... has stopped") until the pool item is deleted; no API stops it.
- No call tested (`ReplaceClip`, `ReplaceClipPreserveSubClip`, unlink and relink, `RefreshFolders`, delete and re-import) reliably makes Resolve read a file that was overwritten at the same path.
