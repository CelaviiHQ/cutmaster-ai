### Added

- `addressing.py`: resolve timelines, media-pool clips and bins, and timeline items by unique id, path, name or index, all-or-nothing for lists, with ambiguity as an error that lists the candidates; `use_timeline` addresses a timeline without switching Resolve's current one unless the call needs it; `classify_item`; frame-space helpers (`to_record_frame`, `to_marker_frame`, `end_exclusive`, `source_frames_to_timeline`); `frames_to_timecode` / `timecode_to_frames` with drop-frame at 29.97 and 59.94.
- `context.py`: `restoring_page`, `restoring_timeline`, `restoring_folder`, `restoring_playhead`, `capture_ui_state` / `restoring_ui_state`, and `playback_guard` (refuses to switch pages while the playhead moves).
- `readback.py`: write-then-read helpers (`verify_by_readback`, `set_current_timeline_checked`, `open_page_checked`, `ai_result`, `save_project_if_safe`, `seek_verified`).
- `compat.py`: one helper per deprecated calling convention (settings, item properties, clip properties, metadata, `AppendToTimeline`, `CreateTimelineFromClips`, `ImportMedia`, project-library calls); the canonical form is called first.
- `clipinfo.py`: normalise and validate `AppendToTimeline` / `CreateTimelineFromClips` rows before the call (track index, locked tracks, overlaps, subtitle items) and check the result after it.
- `resolve_gate.py`: serialises Resolve calls across threads and across the MCP server and panel processes; opt in with `CUTMASTER_GATE=1`.
- `errors.py`: every failure has a `code`, `category`, `retryable` and `remediation`; `api_has`, `parse_build` and `compare_builds`.
- `config.py`: JSON-string arguments for object and array parameters are parsed; `tools/list` is sorted by name.

### Changed

- `safe_resolve_call` can raise an MCP error (`isError`) instead of returning an `Error:` string: set `CUTMASTER_MCP_ERRORS=1`. The default is unchanged until the sweep; `CUTMASTER_LEGACY_ERRORS=1` always restores the strings.
- `get_resolve()` proves the cached handle is alive before returning it and reconnects after a Resolve restart; it never launches a second Resolve over a running one, and raises `NoDatabaseAttached` when Resolve has no project library. Launches are detached.
- `_boilerplate()` raises `ResolveNotRunning`, `ScriptingUnavailable` or `ProjectNotOpen` (still `ValueError` subclasses) with a remediation instead of one generic message.
- Resolve cannot write to `/tmp` or `/private/tmp` on macOS: `_resolve_safe_dir` now redirects them too, and `resolve_safe_dir_ex` reports the redirect.

### Fixed

- `_validate_path_within` rejected every path when the root was `/`, and treated `/RAID2` as inside `/RAID`.
