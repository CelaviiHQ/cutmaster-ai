### Added

- `resolve.probe_responsive()` asks Resolve for its version from a child process that is killed after a timeout, and `ResolveHung` (`RESOLVE_HUNG`) reports a Resolve that is running but silent. `get_resolve()` probes before an in-process `scriptapp()` (switch off with `CUTMASTER_CONNECT_PROBE=0`), the Resolve gate raises it for a waiter when the holder is past `CUTMASTER_GATE_HUNG_AFTER` seconds (default 120) and a probe gets no answer, and `cutmaster-ai doctor` has a "resolve answers scripting" row. `hold(label, deadline=...)` and `CUTMASTER_GATE_DEADLINE` end a holder stuck in a native Resolve call (off by default; the probe scripts use it).
- `safety.versioning.snapshot_named_project` and `safety.destructive.PROJECT_NAME_ARGS`: the pre-delete snapshot exports the project named in the call.
- `ledger/current_timeline.py` is measured (`MEASURED = True`), with `HANDLE_BOUND`, `MOVES_CURRENT_WHEN_TARGET_IS_CURRENT` and `MOVES_PAGE`; `ledger/data/{current_timeline,deprecated_forms,id_lookup,job_states}.json` hold the 21.2.1.7 measurements; 18 `LIVE 21.2.1.7` rows in `our_traps.json`.
- `utils/jobwait`: state `untracked` for `RenderWithQuickExport`, which reports no progress; a failed start carries Resolve's own reason (status `Error`, or the `str` an `AnalyzeForSlate` without its package returns).
- Live tests under `tests/live/` (foundations, constants, jobs, gate) and probe scripts that hold the Resolve gate and restore the current timeline, folder and page; scratch fixtures `speech.wav` and `av_speech.mov`.

### Fixed

- `compat.import_media` sent `ImportMedia([{"FilePath": p}])` first, which returns `None` and imports nothing on 21.2.1.7; it now sends the list of paths first and passes dict entries (image sequences) through.
- `compat.set_settings` sent every value as a string; `superScale` (an int) and `timelineFrameRate` (a float) refuse that, so values are sent in the type `GetSettings()` reports. `compat.get_clip_property(skip_empty=True)` uses the native `skipEmpty` form.
- The pre-operation snapshot of `cutmaster_delete_project(name=X)` exported the open project; it now exports `X`.
- `clipinfo`: `CLIP_NOT_IN_CURRENT_FOLDER` is a warning (`CreateTimelineFromClips` builds from clips in any bin on 21.2.1.7); the overlap message says the later clip is trimmed, not dropped.
- `addressing.use_timeline` no longer switches for calls that act on their handle (most `Timeline` calls); `DeleteClips`, `DeleteTrack`, `SetTrackEnable`, `SetTrackLock` and `SetCurrentTimecode` (False unless current), `GetCurrentTimecode`, `InsertTitleIntoTimeline` and `InsertGeneratorIntoTimeline` do follow the current timeline.
- `resolve_safe_dir_ex`'s note no longer claims Resolve cannot write to temp folders (EDL, FCP7 XML, OTIO, AAF, DRT, project and metadata exports all wrote to `/tmp` on 21.2.1.7).
- `make_scratch_project.py` holds the gate and puts the current bin and timeline back.
