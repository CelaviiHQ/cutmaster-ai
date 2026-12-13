### Added

- `cutmaster_refresh_clip` (AP-8): after a file is re-rendered over the same path, copies it to the next free `<name>_vNN.<ext>` beside it (never over a file) and imports the copy into the clip's bin as a new pool item. No Resolve call refreshes such a clip reliably, so there is no in-place route; timeline items are not swapped. The plain function `media_pool.refresh_clips(mp, refs)` takes several ids or paths at once (one walk of the pool, all-or-nothing) for the timeline-from-plan tool.
- `cutmaster_build_multicam`: resolve clips, optional `AutoSyncAudio` (audio-only clips are used for the sync and are not angles), `CreateMulticamClip`, check every result is a multicam item; `dry_run` returns the plan. Registered destructive (project snapshot) because the sync moves audio links.
- `cutmaster_organize_clips`: sort a bin's clips (or given clips) into bins by a property or metadata value (`Resolution`, `FPS`, `Scene`), with `mapping`, `unmatched_bin`, `create_missing` and `dry_run`; bins are reused, moves are read back, the current bin is restored.
- `cutmaster_copy_clip_metadata`: copy metadata and third-party metadata from one clip to others; fills empty fields unless `overwrite`, returns the replaced values as `previous`, leaves `Clip Name`, `File Name` and `Reel Name` out unless listed in `keys`.
- `dry_run=true` on `cutmaster_ingest_media` and `cutmaster_ingest_with_bins`: the files found, the files the filter skips, the bins that would be created and the metadata that would be written; Resolve is only read.
- `status_only=true` on `cutmaster_transcribe_clip`, `transcribe_folder`, `analyze_slate` and `smart_reframe`: read the project's job status again after `{done: false}`, start nothing.
- `background=true` on `cutmaster_stabilize`, `remove_motion_blur`, `classify_audio` and `analyze_intellisearch`: run the blocking call on a job thread that holds the Resolve gate; returns a `job_id` for `cutmaster_job_status`. The default stays blocking.

### Notes

- The background jobs block Resolve's scripting bridge for as long as the call runs. A second Resolve call meanwhile gets `ResolveBusy` naming the holder only with `CUTMASTER_GATE=1`; without it the call hangs in the bridge as before.
- `cutmaster_refresh_clip` copies the whole file; a long render is a long copy.
