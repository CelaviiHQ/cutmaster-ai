# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.10.0] — 2026-12-16

v7: repair of the shipped tools, parity with upstream v5.14.48 and support for DaVinci Resolve Studio 21.2.1. Live checks on 21.2.1.7 are recorded in the v7 plan; some remain open, and the measured Resolve limitations are in `docs/api-limitations.md`.

### BREAKING

- FastMCP is pinned to the 3.4 series (`fastmcp>=3.4,<4`); `uv.lock` moves from 3.2.4 to 3.4.14.

- **The tool list a client receives is about half the size by default.** (A client that read `outputSchema`, `structuredContent` or tool titles from this server sees none of them unless `CUTMASTER_SURFACE=full`.) The server now serves the `slim` surface: the 471-plus tools keep their names, arguments and safety hints, but the list drops `outputSchema` for tools that return text, titles, fastmcp's tag block, `additionalProperties:false`, empty defaults and `null` wrappers, and each description is its first paragraph with parameter notes cut to one short clause. For a client that loads every definition this is about 137k tokens down to about 75k (bytes divided by 4; 133k to 71k by the o200k tokenizer; the figures for Claude's own tokenizer need `ANTHROPIC_API_KEY`, see `docs/tool-surface.md`). Claude Code defers tool definitions itself and sees the same names as before. A tool that returns text now answers with text only (no duplicate `structuredContent`).
- **Get the old list back:** set `CUTMASTER_SURFACE=full` in the server's environment (`"env": {"CUTMASTER_SURFACE": "full"}` in the MCP client config) and restart. Nothing else changes: the registered tools, docstrings and safety rules are the same on every surface.

- `cutmaster_archive_project`: `archive_src_media` now defaults to False; source/proxy media are refused unless `acknowledge_trap=True`; refuses the open project; saves first.

- `cutmaster_set_proxy_mode`: the aliases now follow Blackmagic's documentation (`off`, `use_proxies_when_available`, `use_proxies_when_source_missing`); the old `prefer_camera_originals` and `prefer_proxies` meant the opposite of what they said and are refused with the new names.
- `cutmaster_set_color_science_mode`: `managed` now means `davinciYRGBColorManagedv2`; the legacy v1 stays reachable as `davinciYRGBColorManaged`.
- `cutmaster_get_render_settings` works again (it called `Project.GetRenderSettings`, which does not exist): it reads the settings back from a queued-and-deleted job and returns JSON.
- `cutmaster_set_render_settings` validates and whitelists the 36 documented keys, sends one key per call and returns `{ok, applied, ignored_settings, refused, warnings}` instead of a sentence.
- `cutmaster_render_status`, `cutmaster_get_render_job_status`: jobs carry a normalised `state` (queued, rendering, completed, failed) derived from percentage and error, never from the localised status text.
- `cutmaster_quick_deliver` and `cutmaster_batch_deliver` return `state`, `output_dir` and `expected_file` (was `status` and `output`); they pin render mode Single clip, check the queued job, and put the page, current timeline and render mode back.
- `cutmaster_switch_database`: `db_type` defaults to the local type of the build (`Local` on 21.2.1, `Disk` before), `Cloud` is refused, it refuses while a project is open unless `close_current=True`; `cutmaster_get_current_database` and `cutmaster_list_databases` return `{vocabulary, ...}` JSON using the 21.2.1 project-library calls.
- `cutmaster_stop_render` returns JSON and raises when the render does not stop; `cutmaster_start_render` takes job ids only (the no-argument Resolve form is gone) and returns per-job states.

- Media pool tools address clips and bins by unique id. Every clip tool takes `clip_id` (batch tools `clip_ids`) and bin tools `folder_id`; a name, stem or file path still works, but a name shared by two clips (`A001.mov` and `A001.wav`, or one file name in two bins) is now an `AMBIGUOUS_ADDRESS` error listing each candidate as `{name, unique_id, bin_path, file_path}` instead of an arbitrary pick. A bin that cannot be resolved is an error, never the current bin or the root.
- Batch tools (`cutmaster_delete_clips`, `move_clips`, `relink_clips`, `unlink_clips`, `export_metadata`, `delete_bins`, `move_bins`) resolve every reference first and fail whole, naming `resolved` and `unresolved`, before anything reaches Resolve. An empty list or a bare string is refused. `delete_bins` and `move_bins` refuse the root bin. `cutmaster_export_metadata` with no clips is refused: pass `all_clips=True` to export the whole pool.
- Results are JSON with read-back, not sentences: `cutmaster_search_clips`, `create_bin`, `set_current_bin`, `delete_*`, `move_*`, `set_clip_*`, `relink_clips`, `unlink_clips`, `link_proxy_media`, `unlink_proxy_media`, `replace_clip`, `export_metadata`, `refresh_bins`. A write Resolve accepted but did not keep (a dropped `Reel Name`, a clip colour on a generator, a relink that changed nothing) is an error.
- `cutmaster_create_bin` returns the existing bin (`created: false`) when a sibling has that name; pass `allow_duplicate=True` for a second one.
- `cutmaster_transcribe_clip` and `cutmaster_transcribe_folder` return `{done, state, status, clips_in_scope, clips_done, verified}` instead of `{transcribed: true}`: the bool only means the job was queued. They wait up to `wait_seconds` (default 30) for `Project.GetTranscribeAudioStatus()` and check each clip. `cutmaster_smart_reframe` does the same with `GetSmartReframeStatus()`. A second job while one runs is refused with `RESOLVE_BUSY`.
- `cutmaster_ingest_media` and `cutmaster_ingest_with_bins` return the new shapes (`scanned`, `imported`, `missing`, `items`, `metadata_verified`; `bins_created` as paths, `imported_per_bin`, `errors`); an unknown `media_types` or `bin_by` is an error.
- `cutmaster_auto_sync_audio` reports `synced` only when a clip's `Synced Audio` property changed, refuses a list without a video and an audio clip, and fails on a missing or ambiguous clip with an MCP error instead of a JSON `error` key.

- Timeline item tools: `item_index` is now **1-based** (1 = the first item on the track), matching track indexes. It defaulted to 0 and counted from 0 before; an old call with `item_index=0` is refused with a message, any other old value now selects the next item, so address items with `timeline_item_id` (the `unique_id` from `cutmaster_list_timeline_items`). Affects `cutmaster_get_item_property`, `cutmaster_set_item_property`, `cutmaster_set_composite_mode`, `cutmaster_set_opacity`, `cutmaster_set_transform`, `cutmaster_set_crop`, `cutmaster_set_speed`, `cutmaster_set_clip_enabled`, the version, take, flag, clip-colour, marker and colour-group item tools. `cutmaster_create_compound_clip` and `cutmaster_create_fusion_clip` take 1-based `item_indices` or `item_ids`. `timeline_edit._get_timeline_item` keeps its 0-based default for the other lanes that import it (pass `one_based=True`).
- `cutmaster_list_timeline_items`: rows are `{index (1-based), unique_id, name, start, end, duration, start_relative, end_relative, kind}`; `start` comes from `GetStart()` (the undocumented `Start` property is gone) and a transition row carries its type, category, duration and alignment.
- `cutmaster_relink_offline_clips` is a preview by default (`dry_run=True`); pass `dry_run=False` to relink.
- `cutmaster_conform_timeline`, `cutmaster_import_timeline_file`, `cutmaster_import_timeline`: the import no longer changes the project's frame rate and resolution on Resolve 21.2.1 unless `set_project_settings=True`.
- Failures that came back as `"Error: ..."` text or `"No current timeline."` are raised as typed errors; successes that came back as sentences are JSON with a read-back.

- Gallery indexes are 1-based like every other tool-facing index: `album_index` (`cutmaster_set_current_album`, `cutmaster_list_stills`, `cutmaster_set_still_label`, `cutmaster_export_stills`, `cutmaster_import_stills`, `cutmaster_delete_stills`), `still_index` and `still_indices`. The `index` fields in the album and still listings, in the `cutmaster_delete_stills` preview and in `cutmaster_grab_still` / `cutmaster_quick_grade` (`new_still_index`) count from 1, and 0 or a negative number is refused. Pass 1 where you passed 0 before.
- `cutmaster_grab_still` and `cutmaster_quick_grade(grab_still=True)` report the real position of the new still (found by a momentary label), because Resolve sorts a new still in by clip position instead of appending it; the old value assumed the end of the album.

- Node tools (`cutmaster_get_node_graph`, `cutmaster_set_node_label`, `cutmaster_set_node_enabled`, `cutmaster_set_lut`, `cutmaster_get_lut`, `cutmaster_set_node_cache_mode`): `clip_level` is deprecated and ignored (it was passed to `GetNodeGraph` as a bool, which Resolve answers with False, so every default call failed). New `layer_index` (1-based), `timeline_graph` and `timeline_item_id`; the default target is the clip's own graph (L4-R-001).
- `cutmaster_add_node` and `cutmaster_add_group_graph_node` now raise `NOT_SUPPORTED_BY_API`: `Graph.AddNode` exists on no Resolve build. Use `cutmaster_apply_grade_from_drx` or `cutmaster_setup_log_grade`. Both tools are removed in the next release (L4-R-003).
- `cutmaster_apply_grade_from_drx`: calls `Graph.ApplyGradeFromDRX` (the old `Timeline.ApplyGradeFromDRX` does not exist). `grade_index` is a deprecated alias of `grade_mode`; new `item_ids`, `target`, `layer_index`, `group_name`, `reset_first`, `preserve_previous_version`, `all_layers`, `apply_type` (L4-R-010).
- `cutmaster_copy_grades` and `cutmaster_copy_grade_to_all` refuse without `confirm=True` and add a backup version on every target first (L4-R-009).
- `cutmaster_delete_stills` refuses without `confirm=True`; one invalid or negative index refuses the whole stills call (L4-R-021).
- `cutmaster_set_cdl` reports `{requested, applied, verified, readback, diagnosis}` and fails with the diagnosis instead of "Failed to set CDL values." (L4-R-005).

- `cutmaster_execute_python` returns JSON `{ok, result, result_type, stdout, stderr, truncated}` instead of bare text. A script error is now a tool error carrying the exception type, the failing script lines and the output so far, not `Error: <text>`.
- `cutmaster_execute_lua` returns JSON `{ok, route, result, stdout, stderr, truncated}` and runs through Resolve's `fuscript` interpreter (21.1+) when it is installed; it no longer says "executed" for a call it cannot confirm.
- `cutmaster_fusion_set_input`, `cutmaster_fusion_get_input`, `cutmaster_fusion_get_tool_list`, `cutmaster_fusion_add_tool`, `cutmaster_fusion_connect` and the Fusion comp lifecycle tools return JSON (`{requested, readback, verified, deferred, ...}`) instead of sentences. `cutmaster_fusion_set_input` types the value from the input, not from the string (`"2024"` into Text+ is the text "2024").
- `cutmaster_install_dctl` and `cutmaster_install_fuse` refuse to replace an existing file unless `overwrite=true`. `cutmaster_render_fuse_template` requires `CLASS_ID` to be an identifier (letters, digits, underscore) and refuses unknown params; `cutmaster_render_dctl_template` refuses unknown params.
- `cutmaster_chroma_key` defaults `clean_fg`, `clean_bg` and `blur` changed to 0.005, 0.005 and 0.002 (the old 0.05, 0.05 and 1.0 were outside the DeltaKeyer's documented ranges and were never written, because the input names were wrong).

- `cutmaster_set_audio_track_volume` always raises `NOT_SUPPORTED`: Resolve has no track-level volume, and the `audioTrack{N}Volume` setting it wrote never existed. It names the replacements (`cutmaster_set_audio_clip_level`, `cutmaster_normalize_audio_level`, `cutmaster_apply_fairlight_preset`). Kept for one release.
- `cutmaster_apply_fairlight_preset` returns JSON `{applied, preset, verified: null, note}` and raises on a False or string return, instead of returning a failure sentence.
- Failures in the Fairlight tools are raised (`TimelineNotFound`, `WriteNotApplied`), not returned as "No current timeline." / "Failed ..." strings.

- **Panel request gate (L9-F-001..005).** The panel HTTP API (`cutmaster-ai-panel`, `/cutmaster/**`, plugin routes, `/_docs`, `/openapi.json`) now requires `Authorization: Bearer <token>`. Open without a token: `GET /ping`, `GET /pro/status` (unchanged) and the static panel bundle. The token comes from `CUTMASTER_PANEL_TOKEN`; a launcher such as CutMaster Studio sets it in the spawned process's environment. If it is unset the panel generates one, prints `http://host:port/#token=...` on stderr and writes it to `~/.cutmaster/panel/token` (mode 0600, removed on exit). Browsers open the panel with `/#token=...`.
- **CORS removed.** The panel no longer sends `Access-Control-*` headers (it was `allow_origins=["*"]`). `Host` must be loopback (`127.0.0.1`, `localhost`, `[::1]`), the bound host, or listed in `CUTMASTER_PANEL_ALLOWED_HOSTS` (421 otherwise); a browser `Origin` must match (403); `Sec-Fetch-Site: cross-site` is refused (403).
- **JSON-only mutations.** POST/PUT/PATCH/DELETE must send `Content-Type: application/json`, even with an empty body (415 otherwise).
- **Run ids are validated.** Every `run_id` (request bodies and path parameters) must be 12 lowercase hex characters, else 422. This closes a path traversal in `/cutmaster/delete-run`, `/cutmaster/execute` and the other run routes.
- **Non-loopback bind** (`CUTMASTER_PANEL_HOST`) is refused unless `CUTMASTER_PANEL_TOKEN` is set; a wildcard bind also needs `CUTMASTER_PANEL_ALLOWED_HOSTS`.
- **Rollout switch.** `CUTMASTER_PANEL_AUTH=report` logs every request the gate would deny and lets it through; `CUTMASTER_PANEL_AUTH=off` restores the old behaviour (no gate, allow-all CORS) with a startup deprecation warning. `off` is removed one release after 0.8.0.

### Added

- Every tool now carries MCP annotations (read-only, destructive, idempotent, open-world hints), a sentence-case title and `safety:*` tags, applied when the tool registers; `tools/list` grows by about 46 KB (budget raised). The surface snapshot lists them.
- `CUTMASTER_SAFE_MODE` and `CUTMASTER_DISABLE_CODE_EXECUTION` now take effect at server start (`safety.install`).
- The MCP handshake reports the package version; the server instructions lead with a task-category map and describe Studio-only scripting from 21.1.
- `resolve://doctor`; `resolve://version` adds `build` and `scripting_preference`. Resources hold the Resolve call gate when it is on and return a JSON error with a `code`.
- `resolve.api_constant`, `named_constant`, `export_spec`, `resolve_version`; `constants.EXPORT_SPECS`, `NODE_CACHE_NAMES`, `RETIME_PROCESS_NAMES`, `MOTION_ESTIMATION_NAMES`, `COMPOSITE_MODE_NAMES`, `KEYFRAME_MODE_NAMES`, `VERSION_TYPE_IDS`, `ALL_SENTINEL`, `FLAG_COLORS`: constants are read from the live handle by name.
- A plugin that registers tools without annotations gets one startup warning naming them.
- `scripts/verify_render_presets.py` (read-only check of the render presets against the connected Resolve).

- `addressing.py`: resolve timelines, media-pool clips and bins, and timeline items by unique id, path, name or index, all-or-nothing for lists, with ambiguity as an error that lists the candidates; `use_timeline` addresses a timeline without switching Resolve's current one unless the call needs it; `classify_item`; frame-space helpers (`to_record_frame`, `to_marker_frame`, `end_exclusive`, `source_frames_to_timeline`); `frames_to_timecode` / `timecode_to_frames` with drop-frame at 29.97 and 59.94.
- `context.py`: `restoring_page`, `restoring_timeline`, `restoring_folder`, `restoring_playhead`, `capture_ui_state` / `restoring_ui_state`, and `playback_guard` (refuses to switch pages while the playhead moves).
- `readback.py`: write-then-read helpers (`verify_by_readback`, `set_current_timeline_checked`, `open_page_checked`, `ai_result`, `save_project_if_safe`, `seek_verified`).
- `compat.py`: one helper per deprecated calling convention (settings, item properties, clip properties, metadata, `AppendToTimeline`, `CreateTimelineFromClips`, `ImportMedia`, project-library calls); the canonical form is called first.
- `clipinfo.py`: normalise and validate `AppendToTimeline` / `CreateTimelineFromClips` rows before the call (track index, locked tracks, overlaps, subtitle items) and check the result after it.
- `resolve_gate.py`: serialises Resolve calls across threads and across the MCP server and panel processes; opt in with `CUTMASTER_GATE=1`.
- `errors.py`: every failure has a `code`, `category`, `retryable` and `remediation`; `api_has`, `parse_build` and `compare_builds`.
- `config.py`: JSON-string arguments for object and array parameters are parsed; `tools/list` is sorted by name.

- `hold(label, exclusive=True)` keeps the gate through `released()` and through `utils.jobwait` polling, for callers that must not be interleaved.
- Ledger: `DeleteGaps` follows the current timeline; `SetStartTimecode` acts on its handle and makes it current; `GetIsEnabled`, `SetIsEnabled`, `ClearMarkInOut` act on the handle (a disabled timeline cannot be made current); `GrabAllStills` and `Gallery.SetCurrentStillAlbum` leave Resolve on the Color page (`MOVES_PAGE`). New trap rows: DCTL compile error, unrenderable render jobs, `MonitorGrowingFile`, `Folder.Export`, `AddTool` on a Fuse, `Timeline.SetIsEnabled`.

- `cutmaster_ai.ledger`: the API-truth table. Known Resolve traps (149 imported from upstream's ledger, 27 of ours, 56 documented 21.2.1 verdicts), each pointing at the guard that handles it or the lane step that will add one; version floors seeded from Blackmagic's 21.2.1 changelog; `availability(symbol, build)` answers `available`, `unavailable` or `unknown` with an evidence tag; per-build surface loader and search; tool-to-symbol map for error notes. `scripts/import_upstream_traps.py` regenerates the upstream rows.
- Empty module stubs for lanes L1, L4, L5, L6 and the Phase 7 modules (`tools/lut_files.py`, `fusion_anim.py`, `script_plugins.py`, `fusion_group.py`, `audio_qc.py`, `knowledge.py`, `workflows/delivery_targets.py`, `project_setup.py`, `grade_qc.py`, `titles.py`, `mix.py`, top-level `prompts.py`), imported from `__init__.py`.
- `qc` extra (`numpy>=1.26`); `pip-audit` in the `dev` extra; `live` pytest marker (deselected by default).
- CI: macOS test cell, API-surface audit, tool-surface budget, generated-docs drift checks, wheel smoke test, informational Python 3.13 import cell, `pip-audit`; the SURFACE snapshot job now fails on drift. `publish.yml` runs CI first, requires the tagged commit to be on `main`, and accepts `workflow_dispatch`.
- Tests: offline guard (`tests/conftest.py`), static ratchets (`tests/ratchets.json`), FastMCP contract and 4.0-readiness tests, ledger drift tests, API-surface audit, live-tier bookkeeping, worked example `tests/examples/canonical_tool.py`.
- Scripts: `bump_version.py`, `assemble_changelog.py` (folds `changelog.d/` fragments), `wheel_smoke.py`, `measure_tool_surface.py`, `gen_api_limitations.py`, `live_ledger.py`; `gen_tool_docs.py` gains Class and Floor columns and `--check`.
- `docs/api-limitations.md`, generated from the ledger.

- `resolve.probe_responsive()` asks Resolve for its version from a child process that is killed after a timeout, and `ResolveHung` (`RESOLVE_HUNG`) reports a Resolve that is running but silent. `get_resolve()` probes before an in-process `scriptapp()` (switch off with `CUTMASTER_CONNECT_PROBE=0`), the Resolve gate raises it for a waiter when the holder is past `CUTMASTER_GATE_HUNG_AFTER` seconds (default 120) and a probe gets no answer, and `cutmaster-ai doctor` has a "resolve answers scripting" row. `hold(label, deadline=...)` and `CUTMASTER_GATE_DEADLINE` end a holder stuck in a native Resolve call (off by default; the probe scripts use it).
- `safety.versioning.snapshot_named_project` and `safety.destructive.PROJECT_NAME_ARGS`: the pre-delete snapshot exports the project named in the call.
- `ledger/current_timeline.py` is measured (`MEASURED = True`), with `HANDLE_BOUND`, `MOVES_CURRENT_WHEN_TARGET_IS_CURRENT` and `MOVES_PAGE`; `ledger/data/{current_timeline,deprecated_forms,id_lookup,job_states}.json` hold the 21.2.1.7 measurements; 18 `LIVE 21.2.1.7` rows in `our_traps.json`.
- `utils/jobwait`: state `untracked` for `RenderWithQuickExport`, which reports no progress; a failed start carries Resolve's own reason (status `Error`, or the `str` an `AnalyzeForSlate` without its package returns).
- Live tests under `tests/live/` (foundations, constants, jobs, gate) and probe scripts that hold the Resolve gate and restore the current timeline, folder and page; scratch fixtures `speech.wav` and `av_speech.mov`.

- `scripts/probe_resolve_surface.py` (read-only surface capture, `--python-matrix`), `scripts/audit_api_surface.py` (phantom-call audit), `scripts/make_scratch_project.py` and the scratch-only probes `probe_deprecated_forms.py`, `probe_nonblocking.py`, `probe_ids_and_items.py`, `probe_current_timeline.py`.
- `src/cutmaster_ai/ledger/surfaces/`: names-only surface lists for 21.0.0b.20 (live), 21.2.1 (doc) and 21.2.1.7 (live); `scripts/UPSTREAM_PIN`.
- `tests/test_no_vendor_files.py` enforces that Blackmagic's stub, README and CHANGELOG are never tracked.

- `cutmaster_ai.safety`: `classes.py` classifies every tool as read, write or destructive (verb tables plus an override table), `annotations.py` turns a class into MCP annotations, title, tags and `meta`, `destructive.py` holds the destructive-tool registry, the opt-in safe mode (`CUTMASTER_SAFE_MODE=off|confirm|readonly`), single-use confirm tokens, the audit log (`CUTMASTER_AUDIT_LOG`) and the opt-in pre-operation archive (`CUTMASTER_AUTO_ARCHIVE=1`), and `versioning.py` has `archive_timeline`, `snapshot_items`, `diff_snapshots`, `list_archives` and `rollback`.
- `safety/classes.json` (generated by `scripts/export_safety_classes.py`): the class, destructive, open-world, code-exec, snapshot and confirm values of every tool, for the hook generator.
- Tests: `tests/test_annotations.py` (classification and a ratchet over `tests/safety_unannotated_baseline.json` that only shrinks), `tests/test_safety_destructive.py`, `tests/test_safety_versioning.py`, `tests/test_safety_classes_export.py`.

- `tests/surface_snapshot.json` regenerated from the committed tree (284 tools; 43 added since the v5 port, none removed or changed). The `pyproject.toml` description no longer carries a tool count.

- `CUTMASTER_SURFACE=full|slim|search` (default `slim`), read once at start-up. `search` lists the 30 core tools plus `cutmaster_search_tools`, `cutmaster_describe_tool` and three run tools (about 15.8 KB, under 4k tokens). Every other tool stays registered and callable.
- `cutmaster_describe_tool(name)`: the full docstring, parameters, safety class, domain, ledger floor and known traps of one tool, for the text the slim list leaves out. `cutmaster_search_tools(query, domain, safety, limit)`: find a tool from plain words (BM25 over names, descriptions and parameter text, with a synonym table); not the Resolve API search (`cutmaster_search_api`).
- `cutmaster_run_read`, `cutmaster_run_write` and `cutmaster_run_destructive`: call any tool by name, split by safety class so a client's per-class permissions and read-only hints survive. A run tool re-enters the server's own `call_tool`, so safe mode, confirm tokens, trap acknowledgement, the audit log and the code-execution switch apply to the real tool exactly as for a direct call; a tool of another class, or one that is hidden, is refused. Listed only on the `search` surface, callable on all.
- `CUTMASTER_TOOLSETS=core,color,fusion,...` (toolsets: `core`, `project`, `media`, `timeline`, `color`, `fusion`, `deliver`, `audio`, `ai`, `system`): hides every tool outside the chosen groups at start-up, like `CUTMASTER_SAFE_MODE=readonly` hides writes. A hidden tool is not callable. Fixed for the life of the process.
- `hooks/guard.py` understands the run tools: `cutmaster_run_destructive` always asks, naming the target and showing the code of `execute_python` / `execute_lua`; `run_write` of a code-installing tool asks as a direct call does.
- Tests: `tests/test_surface.py`.

- Platform: `utils/proc.py` is one subprocess helper with stdin closed, a hard timeout that kills the whole process tree, detached launch for Resolve, and `which_tool` that finds Homebrew tools under launchd and GUI clients (L0-F-020).
- Platform: `utils/paths.py` provides `is_within` and output-path confinement (warn by default, `CUTMASTER_OUTPUT_POLICY=enforce` to refuse), safe file names and atomic writes (L0-F-021).
- Platform: `utils/jobwait.py` starts and polls the six non-blocking Resolve calls (transcribe, slate, subtitles, scene cuts, smart reframe, quick export) and returns a status record instead of trusting the start call (L0-F-050).
- Platform: a background-job table (`utils/jobs.py`) with `cutmaster_job_status` and `cutmaster_list_jobs` tools for operations that outlast the client's tool timeout (L0-F-043).
- Platform: `cutmaster-ai doctor [--json]` diagnoses why Resolve will not connect, with a `Fix:` line per problem (L0-F-038).

- Frame export without the Gallery: `cutmaster_export_current_frame` (png, jpg or tif; optional `timecode`; no page switch, no still left behind).
- Delivery: `cutmaster_check_render_progress` (progressing, quiet, stalled, completed, failed by job percentage and output-folder change), `cutmaster_verify_render_output` (a 100% job can hold a stub: ffprobe streams, duration against the marks, image sequences, folders), `cutmaster_get_render_mode`, `cutmaster_set_render_mode`, `cutmaster_delete_render_preset`, `cutmaster_update_render_preset`, `cutmaster_set_quick_export_enabled`, `cutmaster_get_quick_export_presets`, `cutmaster_get_audio_render_formats`, `cutmaster_get_audio_render_codecs`, `cutmaster_list_render_workstations`, `cutmaster_set_render_job_workstation`.
- Project and runtime: `cutmaster_get_current_project_folder`, `cutmaster_list_project_attributes`, `cutmaster_rename_project`, `cutmaster_list_project_presets`, `cutmaster_reset_intellisearch_analysis`, `cutmaster_check_version_support`, `cutmaster_runtime_status`, `cutmaster_list_extras_packages`, `cutmaster_install_extras_package`, `cutmaster_uninstall_extras_package`.
- Presets and mattes: `cutmaster_list_burn_in_presets`, `cutmaster_load_burn_in_preset`, `cutmaster_delete_burn_in_preset`, `cutmaster_list_layout_presets`, `cutmaster_add_clip_mattes`, `cutmaster_add_timeline_mattes`.

- `cutmaster_get_version` reports `version_fields`, `edition` and `unavailable_on_this_build`.
- `cutmaster_set_project_setting` accepts numbers and booleans and returns the readback; `cutmaster_set_superscale_settings` accepts Auto (0) and 2x Enhanced; `cutmaster_set_timeline_format` takes `drop_frame`, `output_width`, `output_height`, `playback_frame_rate` (21.2+); `cutmaster_create_project` takes `media_location_path` (20.2.2+).
- `cutmaster_import_from_storage` takes `item_infos` for bounded ranges and reports the folder and item names; `cutmaster_list_files_in_storage` takes `limit` and `offset`; `cutmaster_set_keyframe_mode` accepts only All, Color and Sizing.

- Delivery: `cutmaster_prepare_render_job` (queue one fully pinned, read-back job without starting it; `dry_run` returns the plan), `cutmaster_wait_for_render` (wait by job percentage and error with stall detection, then ffprobe the file; optional loudness through the loudness engine; long renders are a series of short calls), `cutmaster_deliver_outputs` (several outputs of one timeline in sequence with a per-clip Super Scale for each, saved to a ledger first and always restored; stops on a stall, timeout or failed check), `cutmaster_restore_clip_overrides` (recover from that ledger after a kill), `cutmaster_quick_export` and `cutmaster_quick_export_status` (Quick Export judged by its file, not by a status Resolve leaves at Inactive).
- Delivery targets: `cutmaster_list_delivery_targets`, `cutmaster_resolve_delivery_target`, `cutmaster_prepare_delivery_job` (about 23 named targets, platform aliases, checked against the build's formats and codecs) and `cutmaster_verify_deliverable` (per-field ffprobe check of a finished file against a target or a spec, with loudness folded in).
- `cutmaster_project_lint`: read-only pre-flight (timeline, frame rates, empty timelines, render format, colour science, offline media, queued-job folders, running render, Magic Mask nodes), graded most severe first.
- Every delivery tool that queues a job (`cutmaster_quick_deliver`, `cutmaster_batch_deliver`, `cutmaster_prepare_render_job`, `cutmaster_deliver_outputs`) warns when the timeline holds a Magic Mask node (an untracked mask can make a render fail with "Unable to load project"); it never blocks the queue.

- `tests/test_docs_counts.py` fails on a hand-typed `NN tools` or `NNN tools` in the user docs.

- `docs/RESOLVE_COMPAT.md`: supported Resolve builds (primary verified build 21.2.1), Studio required and free edition untested, External scripting = Local, what each build from 20.0 to 21.2.1 gives you (checked against the ledger floors by `tests/test_resolve_compat_doc.py`), what Blackmagic's built-in MCP server (`ResolveMCP`, File > Setup AI Assistants) exposes and how to run it beside this one, and how to install a script for the Workspace > Scripts menu.
- `docs/PRIVACY.md`: every outbound destination (Deepgram, Google Gemini, Resolve's own Extras download), what each Gemini feature sends, what is stored locally (runs, caches, panel database and the `ai_usage` table, audit log, snapshots), and which tools run code with `CUTMASTER_DISABLE_CODE_EXECUTION` and `CUTMASTER_SAFE_MODE`.
- `docs/v7-port-notes.md` and `docs/THIRD_PARTY.md`: the v7 port record, and the MIT notice for upstream samuelgursky/davinci-resolve-mcp (v5.14.48) with the files that adapt it.

- The Claude Code plugin is installable from a marketplace: `.claude-plugin/marketplace.json` lists it, and `.claude-plugin/plugin.json` now carries its own MCP server (`uvx`, pinned to the release, no machine paths), a display name, documentation, support and privacy links, a Claude Code version floor, the hosts it reaches, and optional `userConfig` entries for the Gemini and Deepgram keys (stored in the credential store) and for code execution.
- Code execution is off in the plugin build (`CUTMASTER_DISABLE_CODE_EXECUTION=1`). Setting the plugin option `disable_code_execution` to `0` turns the Python and Lua tools, the Fuse installer and the script installer back on; every call still prompts. A DCTL install is not behind the switch.
- Frame-evidence guard: a grade-writing tool (`cutmaster_set_cdl`, `cutmaster_set_lut`, `cutmaster_quick_grade`, `cutmaster_apply_grade_from_drx`, `cutmaster_copy_grades`, `cutmaster_match_look`, `cutmaster_color_assist` and `cutmaster_match_to_reference` with `apply`, and others) asks first when no frame tool (`cutmaster_capture_frame`, `cutmaster_contact_sheet`, `cutmaster_review_cuts`, `cutmaster_export_current_frame`, `cutmaster_measure_frame`, ...) or Read of an image has run in the session. Whole-grade writers across clips (`cutmaster_copy_grade_to_all`, `cutmaster_batch_apply_lut`) always ask. `CUTMASTER_BLIND_GRADE=1` turns the check off. It records that a frame tool was called, not that the model looked at the frame.
- Source-media guard: a Bash command that would delete, move, truncate, edit in place or overwrite a media file (`.mov .mp4 .mxf .braw .r3d .arw .mts .m4v .avi .wav .aif .drp .drt .drx`) outside `$TMPDIR`, `/tmp`, `~/.cutmaster/` and `CUTMASTER_OUTPUT_DIR` asks first. It reads the command text only: a tripwire, not a sandbox. Adapted from upstream davinci-resolve-mcp (MIT).
- Two read-only agents: `grade-match-verifier` (measures whether shots match, from frames Resolve rendered, against a tolerance the user states) and `cut-reviewer` (reviews a cut from the frames either side of each edit; stops when it cannot get frames). Adapted from upstream davinci-resolve-mcp (MIT).
- `scripts/gen_agent_tools.py` assigns every tool to an agent or lists it as exempt and writes each agent's `tools:` list and `docs/agent-tool-map.md`; `scripts/gen_hook_lists.py` writes `hooks/destructive_tools.json` from the safety classes; `scripts/merge_global_hooks.py` merges the hooks into global settings.
- Tests: `tests/test_plugin_manifest.py`, `tests/test_plugin_bundle.py`, `tests/test_tool_names.py` (longest bare name 47 characters, longest plugin-form name 86 against the 128 limit), `tests/test_hooks_guards.py`, `tests/test_merge_global_hooks.py`, and the coverage rule in `tests/test_agent_tools.py`.

- **Skills:** `cutmaster` (orientation map and rules), `session` (read-only session start: build, server version, what this build cannot do, project state), `tighten` (variant-timeline contract, chat and native routes, largest lifts, coordinate trap), `media-analysis` (frames first, transcripts, Resolve's AI operations), `audio` (rough mix, loudness routes, voice isolation) and `fusion-templates` (`.setting` authoring, category rule, install lifecycle, the gotchas). Adapted in part from davinci-resolve-mcp (MIT).
- `docs/skill-build-floors.md`: tools whose behaviour depends on the Resolve build, with the fixed wording a skill must carry.
- `tests/test_skills.py`: every skill has portable frontmatter and a useful description, names only registered tools, states the floor of any tool in the floors table, and tells the agent to quote a refusal's remediation.

- `clip_id`, `clip_ids`, `folder_id`, `bin_ids`, `target_id`, `parent_id`, `timeline_item_id` parameters (see above), `limit` on `cutmaster_search_clips` (`truncated` and `total` when capped), `all_clips` on `export_metadata`, `metadata` (object) on `cutmaster_set_clip_metadata`, `dry_run` and `clip_ids` on `cutmaster_auto_sync_audio`.
- `cutmaster_list_bins` rows carry `unique_id`, `parent_folder_id`, `subfolder_count` and `is_stale`; `cutmaster_get_clip_info` returns `fps`, `start_tc` and `audio_sample_rate`.
- `use_speaker_detection` and `transcribe_as_nested_clip` on the transcribe tools and `clear_nested_clip_transcription` on `cutmaster_clear_clip_transcription`, sent only when supplied and the build is new enough (`VERSION_TOO_OLD` otherwise).

- Media pool, clips: `cutmaster_get_selected_clips`, `set_selected_clip` (and `selected=True` on `delete_clips`, `move_clips`, `relink_clips`, `unlink_clips`, `export_metadata`), `get_clip_color`, `rename_clip`, `get_clip_marks`, `set_clip_marks`, `clear_clip_marks` (file frames, 0 = first frame of the file), `get_clip_audio_mapping`, `get_clip_third_party_metadata`, `set_clip_third_party_metadata`, `export_clip_frame`, `export_clip_thumbnails`, `create_multicam_clip`.
- Media pool, relinking: `cutmaster_link_full_resolution_media`, `replace_clip_preserve_sub_clip` (destructive, snapshot first), `monitor_growing_file`.
- Bins: `cutmaster_rename_bin` (Resolve 21.2.1), `export_bin` and `import_bin_file` (DRB files; `Folder.Export` exports the current bin, so the tool makes the target current and puts the previous one back).
- Transcription: `cutmaster_get_clip_transcription`, `set_clip_transcription` (validated, read back, `confirm` to replace), `clear_folder_transcription`, `transcription_capabilities`.
- Resolve 21 AI operations: `cutmaster_classify_audio`, `clear_audio_classification`, `analyze_intellisearch`, `analyze_slate`, `remove_motion_blur` (renders media and blocks Resolve; needs `confirm`), `find_magic_masks`. A missing Extras pack is named with its status (`explain_missing_extra`).
- `cutmaster_import_media` takes `sequences` (`{pattern, start, end}`) for image sequences; `cutmaster_get_clip_info` takes `properties`, `metadata` and `skip_empty` (default true on 21.2.1); `cutmaster_link_proxy_media` takes `check` and `require_compatible` and compares the proxy with ffprobe; `cutmaster_auto_sync_audio` accepts `in`, `out` and `marker` sync modes.
- `media_pool.bin_path_of(mp, item_or_bin)` builds a `Master/...` path from `GetParentFolder` (21.1.2+) with the downward walk as fallback.

- `cutmaster_refresh_clip` (AP-8): after a file is re-rendered over the same path, copies it to the next free `<name>_vNN.<ext>` beside it (never over a file) and imports the copy into the clip's bin as a new pool item. No Resolve call refreshes such a clip reliably, so there is no in-place route; timeline items are not swapped. The plain function `media_pool.refresh_clips(mp, refs)` takes several ids or paths at once (one walk of the pool, all-or-nothing) for the timeline-from-plan tool.
- `cutmaster_build_multicam`: resolve clips, optional `AutoSyncAudio` (audio-only clips are used for the sync and are not angles), `CreateMulticamClip`, check every result is a multicam item; `dry_run` returns the plan. Registered destructive (project snapshot) because the sync moves audio links.
- `cutmaster_organize_clips`: sort a bin's clips (or given clips) into bins by a property or metadata value (`Resolution`, `FPS`, `Scene`), with `mapping`, `unmatched_bin`, `create_missing` and `dry_run`; bins are reused, moves are read back, the current bin is restored.
- `cutmaster_copy_clip_metadata`: copy metadata and third-party metadata from one clip to others; fills empty fields unless `overwrite`, returns the replaced values as `previous`, leaves `Clip Name`, `File Name` and `Reel Name` out unless listed in `keys`.
- `dry_run=true` on `cutmaster_ingest_media` and `cutmaster_ingest_with_bins`: the files found, the files the filter skips, the bins that would be created and the metadata that would be written; Resolve is only read.
- `status_only=true` on `cutmaster_transcribe_clip`, `transcribe_folder`, `analyze_slate` and `smart_reframe`: read the project's job status again after `{done: false}`, start nothing.
- `background=true` on `cutmaster_stabilize`, `remove_motion_blur`, `classify_audio` and `analyze_intellisearch`: run the blocking call on a job thread that holds the Resolve gate; returns a `job_id` for `cutmaster_job_status`. The default stays blocking.

- Timeline editing verbs from Resolve 21.1.2 and 21.2.1: `cutmaster_delete_timeline_clips` (by unique id, optional ripple and linked items, locked tracks refused), `cutmaster_delete_gaps`, `cutmaster_move_timeline_items`, `cutmaster_get_item_position` / `cutmaster_set_item_position`, `cutmaster_set_item_start` / `cutmaster_set_item_end`, `cutmaster_set_item_left_offset` / `cutmaster_set_item_right_offset`, `cutmaster_auto_align_clips`, `cutmaster_set_clips_linked` / `cutmaster_get_linked_items`, `cutmaster_ripple_delete_silence`, `cutmaster_decompose_compound_clip`, `cutmaster_flatten_multicam`, `cutmaster_copy_item_attributes`. Moves, trims and offsets refuse to overwrite neighbouring items unless `allow_overwrite` is set (Resolve overwrites and splits silently).
- Item readers and writers: `cutmaster_get_item_info`, `cutmaster_set_item_name`, `cutmaster_add_transition`, `cutmaster_get_transition` / `cutmaster_set_transition`, `cutmaster_set_item_fades` / `cutmaster_get_item_fades`, `cutmaster_add_take` / `cutmaster_delete_take`, `cutmaster_get_item_clip_color` / `cutmaster_clear_item_clip_color`, `cutmaster_get_output_blanking` / `cutmaster_set_output_blanking`, `cutmaster_get_use_timeline_for_output_blanking` / `cutmaster_set_use_timeline_for_output_blanking`.
- Effects: `cutmaster_list_available_effects`, `cutmaster_add_effect`, `cutmaster_get_effects`, `cutmaster_delete_effects`, `cutmaster_set_effect_enabled`, `cutmaster_move_effect`.
- Timeline: `cutmaster_get_mark_in_out`, `cutmaster_set_mark_in_out`, `cutmaster_clear_mark_in_out`, `cutmaster_get_selected_timeline_items`, `cutmaster_set_timeline_start_timecode`, `cutmaster_get_track_info`, `cutmaster_get_timeline_setting` / `cutmaster_set_timeline_setting`, `cutmaster_get_timeline_enabled` / `cutmaster_set_timeline_enabled` (and `enabled` in `cutmaster_list_timelines`), `cutmaster_import_into_timeline` (AAF), `cutmaster_get_timeline_ai_job_status`.
- Markers: find, read, update and delete by custom data on a timeline, a timeline item and a media pool clip; `cutmaster_delete_clip_marker_at_frame`, `cutmaster_delete_clip_markers_by_color`; `cutmaster_add_timeline_markers` writes a planned list of markers in one call with one readback.
- `cutmaster_grade_version_snapshot` / `cutmaster_grade_version_restore` (and the plain functions `grade_version_snapshot`, `grade_version_restore` in `tools/timeline_items.py`).
- `cutmaster_create_subtitles_from_audio`: ten more caption languages (Finnish, Hindi, Indonesian, Malay, Polish, Romanian, Turkish, Vietnamese, Tamil, Thai); a language the running build lacks says it needs Resolve 21.1.

- Every timeline-scoped tool takes `timeline` (a name or unique id; empty = the current timeline); an ambiguous name is an error that lists the ids. The caller's current timeline is restored after the call.
- `cutmaster_export_timeline` and the `cutmaster_export_*` tools pass all three arguments to `Timeline.Export`, read the constants at call time, add ALE, ALE_CDL, Dolby Vision, FCPXML versions, EDL and AAF modes, save the project first and check the file (or the FCPXML bundle's `Info.fcpxml`).
- `cutmaster_create_timeline`: `start_timecode`, `if_exists` (`fail`, `version`, `reuse`), `make_current`; `cutmaster_create_timeline_from_clips`: all-or-nothing clip names, `if_exists`, `make_current`.
- `cutmaster_add_track`: audio sub-type validation, a cap of 32 tracks, and an `index` that is refused rather than silently appended when it does not land.
- `cutmaster_import_timeline_file`: `import_source_clips`, `source_clips_folders`, `timeline_name`, `interlace_processing`, `set_project_settings`, `make_current`.
- `cutmaster_add_clips_to_track`: `record_frame` with `record_frame_mode`, `start_frames`, `end_frames`.
- `cutmaster_set_transform`: `pan_px`, `tilt_px`, `zoom_gang`, `flip_x`, `flip_y`, `pitch`, `yaw`; `cutmaster_set_crop`: `retain`; `cutmaster_set_speed`: `pitch_correction`, `stretch_keyframes`, `ripple`, `motion_estimation`.
- `cutmaster_create_subtitles_from_audio` and `cutmaster_detect_scene_cuts` wait for the non-blocking job (`wait_seconds`), report the final status and count subtitle tracks or cuts only after `Complete`; `extended_language_support` and `settings_form`.
- `describe_track_items(tl, track_type, index)` in `tools/timeline_edit.py`: the one item classifier other lanes import.

- `cutmaster_build_timeline_from_plan`: builds a new timeline from a plan of clips, tracks and frames in one `AppendToTimeline` and reads every track back against the plan (kind, track, start, end, left offset, file). Refuses an existing timeline name, a bin of that name that holds media and overlapping entries before anything is sent; creates the bin and imports missing files into it; proves the new timeline is current before appending; a mixed-rate clip is expected at `floor(N * timeline_fps / source_fps)` frames; a mismatch raises with the manifest needed to undo the build. `refresh` lists files re-rendered in place (`cutmaster_refresh_clip` copies them under a new name). The plain function `workflows.assembly.build_timeline_from_plan` is what the panel calls.
- `cutmaster_snapshot_timeline` and `cutmaster_compare_timeline_to_plan`: the read-only halves of the build. The snapshot is one pass over every track (kind, span, left offset, source timecode, clip rate, media path and state, reel, opacity, effects; a transition is never read as a clip); the compare lists matches, mismatches, unplanned items, transitions and per-track gaps and overlaps.
- `cutmaster_conform_lint`: nine rules over a snapshot (frame-rate mismatch, offline media, one reel and timecode on two files, reel names, stacked and buried layers, video gaps including the lead gap, fragile effects, no head handle, reused source) with `blocker`/`warning`/`info` severities. A rule that had no data is listed under `not_checked` and the result is never `clean` while one is. Takes a stored snapshot as well as a live timeline.
- `cutmaster_import_timeline_checked` and `utils/timeline_xml.py`: an FCP7 XML or FCPXML (or an FCPXML bundle) is read first; a cleaned copy without missing-media items and generators (FCPXML spine items become gaps) is imported under the requested name, the original is untouched, and the files the timeline ends up linking are compared with the files the XML pointed at. Refuses a `.prproj`, the Untitled Project, an existing name and, unless `allow_blocking`, an `<audio><channelcount>` block.
- `archive` on `cutmaster_delete_timeline_clips`, `cutmaster_delete_gaps`, `cutmaster_detect_scene_cuts` and `cutmaster_create_compound_clip`: duplicates the timeline into the `Archive` bin as `<name>_archived_vNN` first; a failed copy stops the call before anything changes.

- Gallery: `cutmaster_create_still_album`, `cutmaster_create_power_grade_album` (no API deletes an album; creating a still album makes it current in Resolve, and the tool puts the previous album back), `cutmaster_rename_album`, `cutmaster_grab_all_stills` (one still per clip, first or middle frame), `cutmaster_grab_and_export_still` (grab, export with its `.drx`, delete the still).
- Colour: `cutmaster_export_lut` (17, 33, 65 point cube or Panasonic VLUT; Resolve adds `.cube` and writes a VLUT as `.vlt`), `cutmaster_get_node_color` / `cutmaster_set_node_color` (Resolve 21.1.2+, colour names are case sensitive in Resolve and canonicalised here), `cutmaster_reset_node_colors`, `cutmaster_get_item_cache_state` / `cutmaster_set_item_cache_state` (Resolve answers and accepts integers for both caches, not the bool and string of its stub), `cutmaster_apply_arri_cdl_lut`, and `cutmaster_apply_auto_color`, `cutmaster_get_auto_color`, `cutmaster_set_auto_color_enabled`, `cutmaster_clear_auto_color` (Resolve 21.2+; auto color is reported as enabled, disabled or none).
- Colour groups: `cutmaster_rename_color_group`, `cutmaster_get_item_color_group`, `cutmaster_remove_from_color_group`.
- LUT files: `cutmaster_list_luts` (paged, filtered, with the `set_lut_path` for each file), `cutmaster_read_lut`, `cutmaster_install_lut`, `cutmaster_remove_lut` (only inside `<master>/MCP/`), `cutmaster_attenuate_lut`.
- `scan_graph_tools` (`tools/graph.py`, a plain function): `GetToolsInNode` across clip, colour-group pre and post, and timeline graphs, for the Magic Mask finder.

- `cutmaster_get_cdl` takes `node_index` and works on Resolve 21.2+ (it passed no node index before); on earlier builds it says CDL is write-only (L4-R-004).
- `cutmaster_get_node_graph` reports `enabled` (21.2+) and `color` (21.1.2+) where the build has them and the cache mode as the live constant name; `include_tools` is opt-in (L4-R-002).
- `cutmaster_reset_clip_grade` reports node records before and after, the labels that Resolve cleared, and can restore them (`restore_labels`) (L4-R-045).
- `cutmaster_list_gallery_albums`, `cutmaster_get_current_album`, `cutmaster_list_power_grade_albums` return `[{index, name, still_count}]`; the stills tools take `album_index` and `power_grade` (L4-R-018, L4-R-019, L4-R-020).
- `cutmaster_export_stills` accepts `drx`, writes through a private staging folder and names the closed Gallery panel when Resolve writes nothing (L4-R-022).
- LUT helper `set_lut_staged`: path as given, `RefreshLUTList()`, then a byte copy under the master LUT folder `MCP/`, with the form that worked reported. `cutmaster_install_lut_file` takes `overwrite`, accepts `.3dl .cube .dat .lut .olut`, mirrors into `MCP/`; `cutmaster_scan_lut_folder` scans the master folder and reports each LUT's `set_lut_path` (L4-R-026, L4-R-027, L4-R-028).

- Grade QC from decoded frames (needs the optional `[qc]` extra, numpy, and ffmpeg): `cutmaster_assess_grade` flags flat, washed out, milky, noisy, clipped, crushed, posterized and banded results with a remedy each (a graded frame with its source, a source pushed through a LUT by ffmpeg, or a graded frame alone for the source-free checks; a log working space is refused), `cutmaster_measure_frame` reads mean R, G, B, R minus B, luma and the shadow and highlight ends off a frame and inside a mask, and `cutmaster_grade_loop` backs a look LUT toward identity (0.8 per try, three tries, floor 0.5) until the assessment is clean or returns `needs_human`; it only returns a manifest unless `dry_run=False`.
- `cutmaster_plan_prebalance` and `cutmaster_plan_reference_match` (plan only, nothing applied): per-clip lift and gain from one frame, grouped by reel or folder, with a guardrail that refuses curves, saturation, qualifiers and midtone neutralising, problems flagged instead of fixed, a confidence band and a mean-colour Delta E 2000 before and after for the reference match.
- `cutmaster_probe_grade`: one read-only result with every node's label, LUT, cache mode, enabled state, colour and CDL (where the build has them), the auto-colour state, the colour group's pre and post graphs, the timeline graph, the versions and a fingerprint to diff around a grade change.

- `CUTMASTER_DISABLE_CODE_EXECUTION` (truthy: `1`, `true`, `yes`, `on`) turns off `cutmaster_execute_python`, `cutmaster_execute_lua`, `cutmaster_install_fuse` and writes to the `FrameRenderScript`, `StartRenderScript` and `EndRenderScript` inputs; `cutmaster_import_fusion_comp` refuses a comp file that carries those scripts while it is set, and lists them otherwise. Read on every call.
- Fusion tools take `timeline_item_id` (and `timeline`) to address the item; every mutating Fusion tool is one undo step and re-reads a write that did not match at once (Resolve 21.2.1 defers Fusion calls during a save).
- `cutmaster_install_dctl` refreshes the LUT list (`refresh=true`) and returns a `lifecycle` hint; `cutmaster_install_fuse` and `cutmaster_remove_fuse` return one too (`restart_resolve`, `reload_in_inspector`).

- `cutmaster_place_title_on_track`: place a Fusion title or generator on a chosen video track at a chosen frame, with text and duration. `Insert*IntoTimeline` lands on the current timeline at the playhead, splits the V1 item under it and ripples what follows, so this builds the title in a new inner timeline and appends that on the track you name, leaving V1 alone; track and extent are read back and anything the append moved is listed. `share_with` places an earlier placement's title again (one text for every placement), `verify_render` compares a frame inside the extent before and after.
- `cutmaster_get_title_text` and `cutmaster_set_title_text` reach the text of a nested-timeline placement (no Fusion comp of its own) through its inner timeline and say the text is shared; a compound clip is refused with `TEXT_NOT_REACHABLE`.

- Audio tools for Resolve 21.x, all acting on the current timeline and verified live on 21.2.1.7: `cutmaster_get_voice_isolation_state`, `cutmaster_get_item_voice_isolation_state`, `cutmaster_set_item_voice_isolation_state`, `cutmaster_get_normalize_audio_modes`, `cutmaster_normalize_audio_level`, `cutmaster_set_audio_clip_level`, `cutmaster_get_audio_clip_properties`, `cutmaster_analyze_audio_levels`, `cutmaster_get_source_audio_channel_mapping`, `cutmaster_set_source_audio_channel_mapping`, `cutmaster_generate_speech` and `cutmaster_audio_boundary_report`.
- `cutmaster_analyze_audio_levels` is Resolve's own loudness analysis of a clip as placed (clip gain counts, a mono file on a stereo track reads 3 dB louder, channel mapping is ignored). It is a pre-render check, not a verdict on an export.

- Loudness QC of files, measured with ffmpeg `ebur128` and never through Resolve (they work with Resolve closed): `cutmaster_measure_loudness` (integrated LUFS, LRA and true peak of a file or a render, graded against a standard or a custom target), `cutmaster_measure_loudness_sections` (loudness by named section, with the close-versus-body flag), `cutmaster_measure_level_under_events` (the take's own RMS level under each placed effect) and `cutmaster_list_loudness_standards` (web, podcast, EBU R128, ATSC A/85, dialogue-gated OTT; each with the matching Resolve normalise mode). A dialogue-gated standard returns the measurement and no verdict.
- `cutmaster_plan_mix` and `cutmaster_render_mix`: measure dialogue and music stems, plan gains and ducking windows, then render stems and a reference mix with ffmpeg into a new folder and report the loudness measured on the file written. The render refuses a folder that already holds files, never writes beside source media, and says when the limiter ceiling caps the loudness (`limiter_bound`).

- `utils/media.export_current_frame` tries `Timeline.ExportFrame` first (Resolve 21.1.2+, no playhead move) and falls back to `Project.ExportCurrentFrameAsStill`; new keyword-only `frame`, `roi`, `max_dimension` and `quality`, and the result reports `route`, `width`, `height` and `native_error`. `captured_frame()` removes the staging directory it created, also when the caller fails.
- `llm.call_text`, `llm.require_gemini`, and the `vision`, `color_assist` and `critique` agents (override with `CUTMASTER_VISION_MODEL`, `CUTMASTER_COLOR_ASSIST_MODEL`, `CUTMASTER_CRITIQUE_MODEL`).
- Every Gemini-backed result carries `data_sent` (destination, image count, model), and each tool's description says what leaves the machine.
- `cutmaster_color_assist`, `cutmaster_match_to_reference`, `cutmaster_timeline_critique`, `cutmaster_suggest_markers`, `cutmaster_visual_continuity_check`: a `timeline` argument (critique tools) and `target_item` in the colour results. `cutmaster_transcribe_timeline`: `timeline_id`.

- `cutmaster_generate_look_reference` (`intelligence/look_reference.py`): exports a frame of a clip (bound to its unique id and an absolute timeline frame), sends it with an aesthetic in words to an image-output Gemini model (default `gemini-nano-banana-3`, "Nano Banana 3"; override `CUTMASTER_LOOK_REFERENCE_MODEL`), saves `raw.png`, the reference and `look.json` in a new folder under `~/Documents/resolve-exports/looks`, and returns both pictures with a `structure` report (luma and edge correlation, sharpness ratio, aspect) that says whether the model changed more than colour. Writes no grade. One image call per use; counted by the `llm.py` usage meter.
- `llm.call_image` and the `look_reference` agent: an image-output call through the same client, caps and meter as `call_text`; a reply with no image raises `AgentError` with the model's words.
- `utils/lookfit.py`: fits a grade from a (raw frame, reference) pair on colour statistics, not pixels (ffmpeg area-averages both images onto a 48-sample grid; cells that straddle an edge count for little): an ASC CDL by robust least squares, and a 17-point 3D LUT (the CDL plus a smoothed residual) written as `.cube`. Reports mean absolute and RMS error in 8-bit levels and CIE76 delta E, on all cells, on flat cells and on a held-out half. Pure Python; ffmpeg decodes.
- `cutmaster_match_look` (`workflows/look_match.py`): fits (`mode` `cdl`, `lut` or `auto`), adds a new grade version on the clip, clears the target node there, checks the cleared frame against the raw frame, writes the CDL or installs the fitted LUT and applies it, exports the graded frame at the same timeline frame, and reports `baseline_vs_reference`, `after_vs_reference` and `model_vs_resolve`. `second_pass` refits the residual into a composed LUT on another version. The previous version stays and is named in `previous_version`.

- `cutmaster_capture_frame`, `cutmaster_contact_sheet` and `cutmaster_review_cuts`: return a frame, a contact sheet of a frame range, or the frames either side of each cut as an image for the calling model to look at. No Gemini key, nothing leaves the machine. On Resolve 21.2+ the sheet is Resolve's own grid (`Timeline.ExportThumbnails`) with each cell labelled by its timecode (or `c<N> out/in <timecode>` for cuts); with a crop, on older builds and for media files (`path`) it is tiled with ffmpeg and a JSON legend maps every cell to its frame and timecode. Sheets are also saved with a `.json` sidecar under the resolve-exports `contact-sheets` folder. A crop on a timeline frame is the export's region of interest, so it is sharper than an ffmpeg crop of the whole frame.
- `utils/media.capture_frames` (named frames with no playhead move or page switch on 21.1.2+, a verified seek route otherwise), `build_sheet`, `native_sheet`, `extract_file_frame`, `save_sheet`; `cutmaster_frame_info` also reports `current_page`, `playhead_readable`, `can_export_frame`, `routes`, `ffmpeg` and `current_item`.
- `llm.py`: a usage meter (`usage_snapshot`, `report_usage`, `set_usage_sink`), caps (`CUTMASTER_VISION_MAX_IMAGES_PER_CALL`, `CUTMASTER_AI_TOKEN_BUDGET`, per-job `budget_scope`), a per-call timeout (`CUTMASTER_AI_CALL_TIMEOUT_S`), frame downscaling (`CUTMASTER_VISION_MAX_WIDTH`), `request_signature` / `request_meta` / `signature_diff` for cache keys, and `provider_status()`. All caps are off by default.
- `cutmaster_transcribe_timeline`: `background=True` returns a job id (poll with `cutmaster_job_status`); the work is also available as the plain function `transcribe_timeline_to_file`.

- `cutmaster_visual_continuity_check` now looks at the frames: it finds the cuts of a video track (`track`), builds one contact sheet per 8 cuts (Resolve's labelled grid on 21.2+, ffmpeg tiles otherwise) and asks Gemini once per sheet whether each cut reads as `jump`, `continuity`, `mismatch` or `flash` (or `none`), with the evidence seen and a confidence. Flags only, never an edit. Same clip back to back, clips under 12 frames and durations far from the median are computed in code and never sent to the model. `max_cuts` caps a call, `dry_run` counts the sheets and images without exporting a frame or calling the model. New `continuity` agent in `llm.py` (`CUTMASTER_CONTINUITY_MODEL`).
- `cutmaster_timeline_critique` measures pacing in code first (runs of near-identical shot lengths, long shots with no marker near them, cuts per minute as a description) and gives it to the model as "Measured, not judged"; the result carries it as `rhythm`. Fewer than 6 clips abstain.
- `cutmaster_color_assist` and `cutmaster_match_to_reference` check an applied grade by eye: the frame at the same position is exported again and compared with the one the model saw (`verification`: `previous_cdl`, `readback_cdl`, `visible_change` true / false / inconclusive, L4's `grade_flags` and `recommend_revert` when the qc extra is installed). On 21.2.1 the after-frame is taken on both export routes and a disagreement is reported. Nothing is reverted for you.
- `cutmaster_match_to_reference` runs L4's end-point match first (`plan`) and asks the model only for the residual (`residual`); `cdl_parsed` is the two combined and `deterministic_pass` says whether it ran. Without the qc extra it makes the single model call it always did.
- `utils/media.frame_luma` and `frame_diff` (ffmpeg, no numpy): luma of an exported frame and whether two frames differ, for proof steps in other lanes. `export_current_frame(route="still")` takes the second-opinion route.

- Cutting from chat (L8-E-033 to 037): five tools let the chat model do the editorial work the panel's six LLM calls do, with CutMaster supplying the deterministic parts and Deepgram as the only key. `cutmaster_cut_prepare` transcribes a timeline (cached, priced first, refused over `max_cost_usd`, one or several dialogue tracks) and returns a compact paged digest: utterances with word indexes, cut-point candidates with evidence (fillers, false starts, pauses), the takes on the track, near-duplicate take groups with fluency evidence, the source fingerprint. `cutmaster_cut_digest` pages, skims or gives per-word times. `cutmaster_cut_validate_plan` normalises a plan (word ranges, drops by candidate id, range or filter, handles) and names every problem (out of bounds, cut inside a word, overlap, freeze or gap, short handles, near-duplicate takes, stale fingerprint). `cutmaster_cut_review` renders plan and report as a self-contained HTML page (a host can publish it as an artifact) or as chat text. `cutmaster_cut_build` builds an approved plan into a new timeline through `execute_plan` and returns the report with a cut sheet.
- Skill `cut` (`skills/cut/SKILL.md`): the editorial method, presets as guidance, what to do when a tool refuses.
- `cutmaster/chat/schema.py`: the documented cut-plan, cut-report and digest schemas (JSON Schema), shared by the tools, the review page and the panel's Review screen.

- Tightness axis (`generous` / `balanced` / `tight`, default `tight`: today's numbers) on `ScrubParams`, shared by the tightener, the silence gate and the cut-point scorer (`data/tightness.py`).
- Tightener (`plan_tighten`): a pause after a sentence end or a comma has to be longer to be cut, a removed pause keeps a handle of silence each side, and every removed pause or pause kept as breathing room comes back as a cut record or `skipped` item. An unpunctuated transcript falls back to the plain gap with low confidence and an `unverified` note. `build_tightener_segments` is unchanged.
- Scrubber false starts: immediate repeats of 4, 3 or 2 words (gap under 0.6 s, fillers looked through) are removed as restarts; a repeated single word is flagged, and removed only with `remove_single_word_repeats`.
- Auto-calibrated silence gate (`media/silence_gate.py`, `analyze_audio_cues`): the gate is measured from the audio's own dynamics, spans come from the same RMS envelope, and with no credible separation `is_silence_tail` is left unset and an `unverified` item says why. The audio-cue cache key includes the gate parameters.
- `analysis/dead_space.py` (marker specs for strippable silence, Red or Yellow), `analysis/cut_snap.py` (frame offsets for cut points inside the gap, with reasons), `analysis/take_ranking.py` (fluency evidence per dedup take, shown in the Director's take-group block), `analysis/swallowed_retakes.py` (loud audio no word covers), `validate_markers` in `analysis/marker_agent.py` (marker windows clipped to their piece), and an optional numpy prosody tier (`analysis/prosody.py`).

- The cut build now reads the new timeline back (L8-E-002): `execute_plan` returns `accounting` (planned versus placed per track type and track, duration against the plan with a one-frame tolerance per mixed-rate piece, each V1 piece against its planned start, gaps and overlaps, whether the counts survive a save, `verified`) and `accounting_full`. A placement Resolve silently dropped is reported ("PLACED COUNT DISAGREES WITH THE PLAN"); an unreadable timeline reports `verified: false`, never success; zero V1 items after the append rolls the build back.
- Dialogue audio that is not linked to the picked video (dual-system sound, a WAV on A1) is mirrored into the cut as audio-only appends (L8-E-004); the v6 layer pass positions layers from the readback instead of the planned cursor (L8-E-003).
- The source timeline's id and a structural fingerprint are recorded at analyze and checked at execute (L8-E-005): `check_source_fingerprint`, `SourceTimelineChanged`, `PlanChangedSinceReview`, `execute_plan(strict_source=, approved_plan_fingerprint=)`; a changed source warns and skips the layer pass; the result says whether the source came out untouched (`source_unchanged`).
- Typed cut records, `unverified` and `skipped` on the run record (`core/cuts.py`, L8-E-006); handle accounting (`handles` in the execute result, L8-E-016); the plan and execution report (`core/report.py`, `cutmaster_plan_report`, L8-E-017).
- The scrub, audio-cue and take-evidence stages write their evidence to the run; B-roll marker windows are validated before they are placed (`markers_adjusted`); `resolve_segments(offsets=)` applies snapped cut points.

- Analyze can read several dialogue tracks (L8-E-038): `audio_tracks` (and `mix_tracks`) on `POST /analyze` and `run_analyze`; each track is transcribed on its own and the words are merged by timeline time with a `track` label and a speaker per track. Audio cues are not computed for such a run and the run says so. `stt_model` and `stt_language` choose the provider's model and language.

- `cutmaster-ai-transcribe` (also `python -m cutmaster_ai.cutmaster.stt`): word-timed transcript of an audio file as JSON, for other repositories to call instead of reaching into the virtualenv. Compact output `{"provider", "words": [[word, start, end], ...]}` or `--full`; only JSON on stdout; exit 2 when the provider is unavailable (key or SDK missing, network failure, key rejected), 1 for a usage error or any other failure; `--timeline [NAME]` transcribes a Resolve timeline. The console-script line goes in `pyproject.toml`.
- Speech-to-text provider registry (`stt/registry.py`): `ProviderSpec`, `register`, `provider_info()` (label, availability, reason, install hint, offline flag per provider). `available_providers()` still returns `{name: bool}`. A new `ProviderUnavailable` error (a `RuntimeError` and a `ValueError`) marks "cannot use this engine now".
- Every transcription is recorded: provider, model, audio seconds, bytes and estimated cost go to the usage meter and sink (`llm.report_usage`, agent `stt`, record `units`) and to `stt.usage.stt_usage_snapshot()`. Prices live in `stt/pricing.py` with a last-verified date.
- `core/estimate.py`: `estimate_analysis`, `read_timeline_stats`, `estimate_for_run` give the frames, calls, tokens, audio seconds and cost an analyze run would send, before it sends anything.
- Caption profiles: `horizontal` (2 lines of 42 characters, blocks of 0.833 to 7 s, 0.084 s between blocks, best-break cutting, orphan rebalance) beside today's `vertical_short`; `profile_for_format`. A word longer than a line is hard-wrapped; `<laughs>` is written `[laughs]` (Resolve strips angle-bracket runs). `render_vtt`, `write_vtt` and `format_youtube_chapters`.
- Cache signatures (`core/cache_sig.py`): shot tags, per-clip transcripts and boundary frames record what made them (model, prompt, schema, provider, language, source size and mtime); a changed part is a logged miss (`model_changed`, `prompt_changed`, `source_modified`, ...) instead of a stale hit. The stamper records `cutmaster.analysis_signature` and `cutmaster.analysed_at` in Resolve and skips an item whose stamp is current (`skipped_current`, `tags_stale`).
- A source with several audio streams is read as the sum of all of them, so a silent first stream no longer transcribes as silence.
- Several dialogue tracks (`stt/multitrack.py`): each track is transcribed on its own and merged by timeline time with `track`, `track_name` and `speaker_id` labels, or mixed down first; `media.ffmpeg_audio.read_audio_tracks`, `write_track_wavs`, `mix_wavs`.
- `core/safe_zones.py`: safe-zone guide image, geometry and placement on a new top video track (not wired into `execute_plan` yet; the live check is pending).

- **Plan report route (L9-E-004).** `GET /cutmaster/plan-report/{run_id}?format=md|json` serves the plan report (what changes, deliberately left alone, not verified, needs a human). 501 `REPORT_UNAVAILABLE` on a build without it.
- **Usage (L9-E-009, E-010).** Migration `0002_ai_usage.sql` adds the un-prefixed `ai_usage` table; `migrations.default_db_path()` is the one path helper for the panel and the MCP side, and the runner sets WAL and a busy timeout so both can write the same file. `migrations.usage.install_usage_sink()` persists `intelligence.llm` usage records (the panel installs it at start). `GET /cutmaster/usage?day=&run_id=` and `GET /cutmaster/usage/runs` read it; the panel shows "today: N tokens, about $X" and a per-run line in the run drawer.
- **Analyze estimate (L9-E-011).** `POST /cutmaster/analyze/estimate` (same body as `/analyze`) returns `{frames, calls, tokens_estimate, cost_estimate, cost_complete, layers, assumptions, needs_confirm}` from the analyze cost estimator; the panel asks "This sends about N frames. Continue?" before Analyze when a sensory layer is on. `CUTMASTER_ESTIMATE_CONFIRM_FRAMES` raises the frame count at which it asks (default 0). 501 `ESTIMATE_UNAVAILABLE` without the estimator.
- **Diagnostics (L9-E-012).** `GET /cutmaster/diagnostics` returns the `cutmaster-ai doctor` checks plus speech-to-text provider status and the panel state database, each failing row with a copyable fix line; the panel's Setup and tools card shows it.
- **Execute accounting in the panel (L9-E-001).** `/execute` passes the executor's `accounting` through unchanged, stores it on the run and on the `execute_history` entry, and the Review screen shows planned versus placed per track, gaps, overlaps and durability. A count mismatch and a readback that could not be done are both shown as failures, never as success.
- **Evidence in the Review screen (L9-E-005, E-006).** `/build-plan` copies `cut_records`, `unverified`, `skipped` and `take_evidence` from the run onto the plan; the panel shows a confidence chip per cut, "Needs a human", "Not verified" (amber, never styled as clean), "Why this take" with the payload's caveat, and a "Not assessed" line next to the story-coherence score. "Copy report" copies the Markdown report.
- **Tightness (L9-E-013).** The Tightener card has a Generous / Balanced / Tight control (`user_settings.scrub_params.tightness`); `/project-info` gains `capabilities.subtitle_track` and the Captions checkbox label follows it.
- **STT providers (L9-E-008).** `GET /cutmaster/stt-providers` is built from the provider registry and adds `available`, `reason`, `install_hint` and `offline` per provider; `default` and `providers[].key|label|configured` are unchanged. `SttProviderKey` in the panel is a plain string.

- `python -m cutmaster_ai.http` (`http/__main__.py`), as SURFACE.md section 3 already documented; `python -m cutmaster_ai.http.app` keeps working.

- `cutmaster_validate_dctl_native` runs Resolve's own `ValidateDCTL` (21.1+) and returns its text unchanged; `cutmaster_encrypt_dctl` writes an encrypted `.dctle` with `EncryptDCTL` (an empty expiry is sent as none, because 21.2.1.7 rejects an empty string).
- DCTL tools take `category` (`lut`, `aces_idt`, `aces_odt`) on install, list, read and remove, and handle `.dctle` files (listed and installed, never read). ACES folders are scanned at startup only: `lifecycle: restart_resolve`.
- Six DCTL templates: `transform_alpha`, `transition`, `matrix`, `lut_apply`, `aces_idt`, `aces_odt`. Template params now have defaults, types and checks (`cutmaster_list_dctl_templates` shows them and the install category).
- DCTL files written by these tools start with a `// @cutmaster-dctl` marker; `cutmaster_list_dctls(managed_only=True)` and `cutmaster_remove_dctl(require_marker=True)` confine an agent to them.

- `cutmaster_install_script`, `cutmaster_list_scripts`, `cutmaster_read_script`, `cutmaster_remove_script`: install a Lua or Python script (from a file, text, or the `scaffold` template) into `Fusion/Scripts/<category>/` (Workspace > Scripts), syntax-checked first and refused when `CUTMASTER_DISABLE_CODE_EXECUTION` is set. Resolve scans the folders at startup, so a new script needs a restart. The scaffold runs under Resolve's bundled Python and under `fuscript`.
- Seven Fuse templates for `cutmaster_render_fuse_template`: `color_matrix`, `per_pixel` (arithmetic `EXPRESSION` only, allowlisted), `channel_op`, `transform`, `text_overlay`, `source_generator`, `view_lut` (GLSL view LUT). Optional params have defaults, enums are checked, and `cutmaster_list_fuse_templates` lists `optional` and `choices`.
- Fuse source is syntax-checked with Resolve's own `fuscript` (LuaJIT 5.1), else a `luac` on PATH; `validate_fuse_source`, `render_fuse_template` and `install_fuse` report `syntax.checker`.
- Fuses installed or rendered by this server start with a `-- @cutmaster-fuse` marker; `cutmaster_list_fuses(managed_only=True)` lists only those and `cutmaster_remove_fuse(require_marker=True)` refuses any other file.

- Fusion animation and graph tools: `cutmaster_fusion_add_modifier` (spline, path, Follower; display names accepted), `cutmaster_fusion_add_keyframe`, `cutmaster_fusion_get_keyframes`, `cutmaster_fusion_delete_keyframe`, `cutmaster_fusion_bulk_set_inputs`, `cutmaster_fusion_bulk_set_expressions` (Lua; refused when `CUTMASTER_DISABLE_CODE_EXECUTION` is set), `cutmaster_fusion_disconnect`, `cutmaster_fusion_get_inputs`, `cutmaster_fusion_get_outputs`, `cutmaster_fusion_set_attrs`, `cutmaster_fusion_copy_tool`, `cutmaster_fusion_add_mask`. Every write is one undo step, never under a lock, and read back.
- `cutmaster_set_title_text` and `cutmaster_get_title_text` write and read a title's or Text+ clip's text through its Fusion comp (`SetProperty` cannot).
- `cutmaster_install_fusion_template` installs a `.setting` template into `Fusion/Templates/<Edit|Fusion>/<category>/`, with twelve bundled templates (effects, transitions, titles, generators) listed under `settings` by `cutmaster_list_fuse_templates`. New templates need a Resolve restart.
- `cutmaster_search_api` and `cutmaster_describe_api` answer "does Resolve have X?" from the packaged per-build surface files and the trap table, with no Resolve connection.
- Every Fusion tool that takes a comp now takes `comp_name`, `scope` (`item`, `page` for the comp open on the Fusion page, `effect` for a clip's Fusion effect, with `effect_index`) next to `comp_index`.

- `cutmaster-ai <group> <command> --json`: a shell entry point to the same tools. Groups are the toolsets, commands are the tool names without `cutmaster_`, flags come from each tool's parameter schema, `cutmaster-ai tools <plain words>` finds a command with the search behind `cutmaster_search_tools`, and `--help` works per group and per command. Safe mode, the code-execution switch, toolsets and confirm tokens apply as on the server; failures are a JSON error body and an exit code. `cutmaster-ai doctor`, `cutmaster-ai-transcribe` and the bare `cutmaster-ai` stdio server are unchanged. The Bash guard asks before a destructive or code-running `cutmaster-ai` command. See `docs/CLI.md`.

- CI job `plugin-dir`: folder parity, lock check and `claude plugin validate --profile directory --strict`.

### Changed

- `safe_resolve_call` can raise an MCP error (`isError`) instead of returning an `Error:` string: set `CUTMASTER_MCP_ERRORS=1`. The default is unchanged until the sweep; `CUTMASTER_LEGACY_ERRORS=1` always restores the strings.
- `get_resolve()` proves the cached handle is alive before returning it and reconnects after a Resolve restart; it never launches a second Resolve over a running one, and raises `NoDatabaseAttached` when Resolve has no project library. Launches are detached.
- `_boilerplate()` raises `ResolveNotRunning`, `ScriptingUnavailable` or `ProjectNotOpen` (still `ValueError` subclasses) with a remediation instead of one generic message.
- Resolve cannot write to `/tmp` or `/private/tmp` on macOS: `_resolve_safe_dir` now redirects them too, and `resolve_safe_dir_ex` reports the redirect.

- **Breaking:** every tool that takes a timeline item position now counts from 1, like track and node indexes: `item_index=1` is the first item on the track (it was `0`), and `0` is refused with "Item index 0 is below 1. item_index is 1-based ...". The default moved from 0 to 1, so a call that relied on the default still hits the first item; a call that passed `item_index=N` now selects the item after the one it did before, and a call with `item_index=0` is refused. Address items with `timeline_item_id` (the `unique_id` from `cutmaster_list_timeline_items`) to be immune. Timeline-lane tools were already 1-based; this moves the rest:
  - colour: `cutmaster_get_cdl`, `cutmaster_set_cdl`, `cutmaster_get_node_graph`, `cutmaster_add_node`, `cutmaster_set_node_label`, `cutmaster_set_node_enabled`, `cutmaster_set_lut`, `cutmaster_get_lut`, `cutmaster_set_node_cache_mode`, `cutmaster_reset_clip_grade`, `cutmaster_copy_grades` (`source_item_index`, `target_item_indices`), `cutmaster_apply_grade_from_drx` (`item_indices`);
  - grade workflows: `cutmaster_quick_grade`, `cutmaster_setup_log_grade`, `cutmaster_batch_apply_lut` (`item_indices`), `cutmaster_copy_grade_to_all` (`source_item_index`);
  - Fusion and DCTL: every `cutmaster_*fusion_comp*` and `cutmaster_fusion_*` item tool, `cutmaster_apply_dctl_to_node`, `cutmaster_chroma_key`;
  - clip AI: `cutmaster_create_magic_mask`, `cutmaster_regenerate_magic_mask`, `cutmaster_smart_reframe`, `cutmaster_stabilize`;
  - intelligence: `cutmaster_color_assist`, `cutmaster_match_to_reference` (`item_index`, unset still means the clip under the playhead).
- `addressing.resolve_item((track_type, track_index, item_index))` takes a 1-based item index and refuses an index below 1 with the shared message; `cutmaster_list_timeline_items` rows already report a 1-based `index`, so an index read from it can be passed to any item tool.

- `scripts/install.py --search-surface` writes `CUTMASTER_SURFACE=search` for clients that send every tool up front (Claude Desktop, Windsurf, Cline, Roo Code, Zed, Continue, JetBrains) and nothing for Claude Code, Cursor and VS Code. Without the flag every client gets the default `slim` list; the short list is opt-in because tool search misses about one request in six.
- `cutmaster-ai doctor` reports the active surface, the toolsets and the size of `tools/list`.
- `scripts/measure_tool_surface.py` prints `full`, `slim`, `search` and `core` sizes (`--breakdown`, `--domains`, `--tokens`, `--payload`), and `tests/surface_budget.json` has a budget per surface. `scripts/dump_surface.py` always dumps the registry as registered; `--surface slim|search` dumps what a client of that surface sees.

- `cutmaster_save_project` now calls `ProjectManager.SaveProject`, refuses "Untitled Project", and returns JSON `{saved, project}`.

- `cutmaster_quick_deliver` now points at `cutmaster_wait_for_render` as the next step.

- Docs rewritten for v7 (L10-S-050, S-051, S-053, S-054, S-071, S-075, S-076): `README.md`, `docs/SETUP.md`, `docs/CUTMASTER_SETUP.md`, `docs/CONTRIBUTING.md`, `CLAUDE.md` and `SURFACE.md` name Resolve Studio 21.2.1 as the primary verified build (older builds through version gates, free edition untested), describe the two install routes (register the server; the Claude Code plugin) and say that the wheel installs the server only, not skills, agents or hooks, and cover the `full`, `slim` and `search` tool surfaces, `cutmaster-ai doctor`, the opt-in `install.py --search-surface`, safe mode and safety classes, code execution (on for the PyPI and checkout installs, off in the plugin build), what leaves the machine, chat cutting (`cutmaster_cut_*`, the `cut` skill) and the panel review, AI usage accounting and the panel token. Every hand-typed tool count and the "complete Resolve Scripting API" wording are gone; counts live only in the generated `docs/MCP_TOOLS.md`.
- `docs/MCP_TOOLS.md` regenerated (Class and Floor columns); its header no longer says tools return strings. `scripts/gen_tool_docs.py --check` passes.
- `docs/CUTMASTER_SETUP.md`: the panel is opened with the `#token=` URL the backend prints on stderr; the dev-server recipe is `CUTMASTER_PANEL_TOKEN=dev`; the setup no longer uses a `--panel` flag that `scripts/setup.sh` does not have. The pipeline's SRT is always written and the subtitle track is added only on Resolve below 21.
- `SURFACE.md`: new section 3a (console scripts, with the `cutmaster-ai-transcribe` flags, output shapes, streams and exit codes) and section 6a (tool contract: annotations, version floors, errors, surfaces, code execution, deprecation, and the v7 behaviour changes); section 7 says CI fails on drift in the tool snapshot and in the generated docs.

- `SECURITY.md`: adds what the server can do (code execution, destructive tools and confirm tokens, hooks as a tripwire, the panel token gate and bind policy, source media) and drops Anthropic from the credentials line (no module calls it).
- `docs/ARCHITECTURE.md` and `docs/CUTMASTER_ARCHITECTURE.md` rewritten for v7: the foundations, the executor with one `plan_fingerprint`, the plan report, cut from chat, the STT provider registry, usage and multitrack, the new analysis detectors, and the subtitle track that the pipeline no longer creates on Resolve 21 and later (the SRT is always written). "Complete Scripting API" wording is gone.

- The shipped plugin no longer carries the `.env` guard or the ruff `PostToolUse` hook (dev-only; the `.env` guard stays in `.claude/settings.json`).

- All nine agents' `tools:` lists are regenerated from the registry and use the plugin form `mcp__plugin_cutmaster-ai_cutmaster-ai__<tool>`; the broken names are gone (`cutmaster_add_node`, `cutmaster_set_audio_track_volume`) and the bodies follow the repaired tools: frame first for the colorist, show gaps first for the editor, render settings read from a queued job for delivery, no track volume for sound, started-then-poll for the asynchronous AI calls.
- `hooks/hooks.json` ships `PreToolUse` on Bash and on CutMaster tools and `PostToolUse` (frame evidence only; the formatter stays dev-only). `hooks/destructive_tools.json` is generated: 79 destructive tools, up from 41.
- `scripts/build-plugin.sh` builds a ZIP with `.claude-plugin/`, `skills/`, `agents/`, `hooks/`, the README and the licence, checks it (the four parts, hook scripts, no home path, no environment file, `claude plugin validate`), and no longer writes a `.mcp.json` with the builder's own Python path. Load it with `claude --plugin-dir <zip>`.
- `scripts/package.sh` honours `--output`, leaves out `Implementation/`, `.probe/`, environment files other than the example, and old ZIPs, and refuses to build without `agents/` and `hooks/`.
- `scripts/bump_version.py` also writes the `cutmaster-ai==X.Y.Z` pin in the plugin's server.

- Every shipped skill follows the skill conventions: a trigger-oriented description, the refusal convention line, a traps table with the build each trap was confirmed on, and a "What this build cannot do" section. `assembly`, `conform`, `deliver`, `preflight`, `review`, `export-stills`, `color-assist` and `grade-log` are rewritten around the repaired tools (frame-first colour, a template-built node structure reported from readback, settings read back from a queued job, output files verified, "no frames, no review", the Gallery-free single-frame route).

- `cutmaster_get_clip_info` leaves empty properties out by default on 21.2.1 (43 of 263 keys on a video file); pass `skip_empty=false` for the full dict.

- `cutmaster_conform_timeline` imports an XML or FCPXML through the checked import (`sanitize_xml`, default on; `allow_blocking`), lints the imported timeline (`lint`, default on) and returns `lint`, `not_checked`, `format`, `removed_clipitems` and `path_check` beside the existing buckets.

- `cutmaster_setup_log_grade` builds the six nodes from a node-structure template (when installed), reads the node count and labels back, reports `strategy`, `structure_built` and `ok`, no longer claims "Created 6 nodes" unread, and no longer calls the nonexistent `SetNodeKeyOutputGain` (L4-R-034, L4-R-035, L4-R-036).
- `cutmaster_set_node_cache_mode` uses Resolve's `CACHE_*` constants (`Smart` is `CACHE_AUTO_ENABLED`, `On` is `CACHE_ENABLED`); the old table sent an invalid value for `On` (L4-R-007).
- The Osmo Pocket 3 uses the D-Log M LUT that ships in Resolve's master LUT folder (L4-R-029). Camera and look tables are master-relative (L4-R-039).

- `cutmaster_setup_log_grade(lut_gain=...)` is honoured up to the template's 0.20: a `.cube` look is blended toward identity into `MCP/` and applied to node 6 (`lut_gain_route: "attenuated_lut"`). That this equals Key Output Gain is unmeasured, so `lut_gain_applied` stays false and the Key-tab instruction is repeated. `lut_gain` outside 0 to 1 is refused.

- `cutmaster_install_fuse` returns `tool_id` (`Fuse.<registered id>`, what `AddTool` needs; the bare id is refused). `cutmaster_install_fusion_template` reports `available_now` for titles, generators and transitions and `restart_resolve` for effects, as measured.

- Frame grabs no longer use `GrabStill` + `ExportStills` (they failed unless the Gallery panel was open) and leave nothing in the Gallery. A frame that cannot be exported is an error, not a returned `{"error": ...}`.
- The vision, colour and critique tools use `gemini-3.1-flash-lite` through `llm.py` instead of a hard-coded `gemini-2.0-flash`; the model call runs outside the Resolve gate.
- `cutmaster_color_assist` and `cutmaster_match_to_reference` with `apply=True` write to the clip under the playhead (the clip the frame came from) instead of item 0 on V1, unless `track_index`/`item_index` are given; a gap under the playhead refuses before any model call. The CDL comes back as a validated structured answer (values beyond the hard limits are rejected and re-asked, never clamped) and is applied to a node that exists, with a `GetCDL` readback on 21.2+.
- Reference images for `cutmaster_compare_frames` and `cutmaster_match_to_reference` must be regular image files (jpg, png, tif, webp) up to 20 MB; the MIME type follows the extension.
- Critique tools send and return frames relative to the timeline start (frame 0 is the first frame), the space `cutmaster_add_timeline_marker` takes; transitions are listed apart from clips. `cutmaster_suggest_markers` lists suggestions it cannot use under `rejected` instead of returning an empty list for an answer it could not parse.
- The missing-key message of the vision tools names the key-free alternatives.

- `cutmaster_transcribe_timeline` holds the Resolve gate only while the audio items are read: ffmpeg and the speech-to-text call run with it released (`ffmpeg_audio.write_segments_wav` is the ffmpeg half of `extract_timeline_audio`, which is unchanged).

- The RMS envelope pass limits `astats` and `ametadata` to the one measure: same values, a quarter of the time and 2% of the log text.
- With no usable silence gate, `compute_audio_cues` no longer reports `is_silence_tail: false`; the key is absent.

- `/build-plan` now writes the Director's picks as typed cut records, hands the take fluency evidence to the raw-dump Director, and scores every cut point against the run's audio evidence: `resolve_segments(offsets=)` moves a boundary inside the gap it sits in, and the reasons are in the plan's `cut_records`. The cut records and the tightener's pause records are saved on the run, which is what the plan report reads.
- `/execute` hands the stale-source policy to `execute_plan(strict_source=)`: the fingerprint is compared in the same gate hold that builds, before any change. `clone-run` carries the source timeline's id and fingerprint, so a clone of a run whose source was re-cut is flagged too.
- The MCP server records its model and speech-to-text calls in the `ai_usage` table (source `mcp`), as the panel does.
- The audio-cue cache entry carries a signed meta (gate parameters, source size and mtime); per-clip transcripts are keyed on the effective model and language.

- CutMaster: building the cut now proves the new timeline is current before every append, deletes a half-built timeline on any failure and puts the user back on the timeline they started on, and stops before creating anything when a planned source clip is missing from the media pool. A cut is never silently shortened: unplaced segments roll the build back (L8-R-001, R-002, R-003).
- CutMaster: the vertical and square formats read the timeline's width and height back after writing them and report `verified`, with `resolution_warning` on a mismatch (L8-R-005).
- CutMaster: `cutmaster_append_subclips_with_ranges` refuses the whole batch for a bad or locked track, an unknown media type, a `record_frame` below the timeline start or overlapping placements; a falsy return raises and a short one is reported as `short`. `record_frame` is timeline-absolute and `end_frame` exclusive (documented and tested at start frames 86400, 107892 and 108000). The helper takes an explicit target timeline and returns the placed items (L8-R-006, R-007, R-029).
- CutMaster: source in-points are read with `GetSourceStartFrame` (falling back to `GetLeftOffset`) and an unreadable in-point skips the piece with a warning instead of defaulting to frame 0; secondary-layer overlaps are scaled by source rate over timeline rate and retimed items are skipped (L8-R-010). `GetProperty("Speed")` answers `False` on 21.2.1.7, which the old code turned into a speed of 0.0; a boolean or non-positive value is no longer read as a speed. Retime is now read from `TimelineItem.GetSpeed()` (exact on 21.2.1.7 for 25, 50, 150 and 200 %); a freeze, a reverse or a nested-timeline item (all read 0 or below) is skipped with a warning instead of being cut as a source range.
- CutMaster: `cutmaster_resolve_timeline_time_to_source` and `cutmaster_extract_timeline_audio` accept an optional `timeline` (id or name); "no current timeline" raises instead of returning an `Error:` string; `cutmaster_seconds_to_frame` and `cutmaster_frame_to_seconds` do the same, and an unreadable timeline start frame raises instead of reading as 0 (L8-R-012, R-023, R-027).
- CutMaster: transitions are no longer counted as clips in the source clip count, the effective-cut count or the assembled take list (L8-R-014).
- CutMaster: re-stamping shot metadata keeps the editor's keywords and description lines; only the keyword tokens CutMaster recorded last time and its `[CutMaster]` description line are rewritten, in one `SetMetadata` call that is read back (L8-R-015).
- CutMaster: `cutmaster_snapshot_project` and every build refuse on a never-saved ("Untitled Project") project with a message to save it once, instead of calling `SaveProject` (which returns False in the GUI and never returns headless) (L8-R-016).
- CutMaster: every ffmpeg and ffprobe child process under `cutmaster/` runs with stdin closed, a deadline (overridable with `CUTMASTER_SUBPROCESS_TIMEOUT_S`) and UTF-8 output; option-like paths are refused; the tools are found under a GUI-launched process (Homebrew directories, `/opt/local/bin`, the interpreter's own directory). The multi-segment per-clip audio concat command, which passed the concat list twice and could not write a WAV, is fixed (L8-R-020, R-021, R-022).
- CutMaster: the Resolve-touching sections of the build, the analyze VFR check and the audio extract are named, and the ffprobe and ffmpeg work no longer runs while a Resolve read is in progress (L8-R-031).
- CutMaster: deprecated Resolve calling forms (`GetSetting`, `SetSetting`, `GetProperty`, single-key `GetClipProperty` and `SetMetadata`, `ImportMedia([paths])`) are routed through the compat helper at every call site under `cutmaster/` (L8-R-032).
- CutMaster: `frame_math` gains pure `timecode_to_frames` and `frames_to_timecode` with drop-frame at 29.97 and 59.94 (L8-R-030).
- CutMaster: cut pieces from media at another frame rate than the timeline now place at their planned length. Resolve floors the duration of a ranged append (`floor(N * tl_fps / src_fps)`, measured on 40 of 40 rows), so a piece of 24, 25, 29.97 or 30 fps media on a 23.976 timeline came out a frame short about three times in four and everything after it, including markers and captions, drifted; the source range is now sized so the floor lands on the planned frame (L8-R-011). `cutmaster_resolve_timeline_time_to_source` scales its offset by the media rate on mixed-rate items.

- Deepgram requests send `filler_words=true` (`transcribe(..., filler_words=True)`): without it "um" and "uh" never reach the word list, so filler removal and filler candidates could not fire. Measured live: the same sentence gave no fillers without it and "um, uh, um" with it. Deepgram errors for a rejected key, no credit, rate limiting or a 5xx are `ProviderUnavailable`.
- The caches moved to `v2` directories (`shot-tags`, `per-clip-stt`, `boundary-frames`); the first run after the change pays for tags and transcripts once. The `v1` folders are left on disk, unused.
- `transcribe_audio` takes an optional `language`.

- CutMaster: the captions step no longer appends the SRT to a subtitle track on Resolve 21 and later, or when the version cannot be read, because that call can abort the Resolve process. The SRT stays beside the timeline and the run reports `subtitle_track.ok = false` with a reason (L8-G-001).
- CutMaster: run ids are validated as 12 lowercase hex characters before they become file names (L8-R-019).
- CutMaster: secondary-layer track creation is bounded and skips the secondary pass with a warning when `AddTrack` fails, instead of looping forever (L8-R-004).

- CutMaster: transcript word times are now true timeline times. The audio extract used to join a track's items end to end, so every gap, and a first item that starts after the timeline start, pulled all later words earlier by its length (the L8 live check measured A1 starting 48 frames in). `extract_timeline_audio` now places each item at its own timeline position: the WAV starts at the timeline's first frame, gaps and a late start are silence, overlapping items keep every remaining sample at its true time, and a retimed item is time-stretched to the length it plays (a freeze or reverse stays silent instead of shifting its neighbours). The returned `duration_s` is the length of the WAV (the end of the last item counted from the timeline start) and a new `silence_s` says how much of it is padding. The per-clip path already offset each clip by its timeline position; it now also stretches retimed items, so both paths give the same time for the same sound and the audio-cue scan (which re-extracts timeline audio) lines up with per-clip words. The Director, `resolve_segments`, markers, captions and `execute_plan` already read transcript seconds as time from the timeline start, so they needed no change (L8-R-033).

- **Stale source and hash-approved execute (L9-E-002, E-003).** `/build-plan` returns `plan_fingerprint` (and, when the run recorded one, `source_unchanged` / `source_warning`). `/execute` accepts the optional `plan_fingerprint` (409 `PLAN_CHANGED` when the plan was rebuilt since review) and `acknowledge_stale`; it answers 409 `SOURCE_TIMELINE_CHANGED` when the source timeline changed since analysis. Both fields are optional, so existing callers are unaffected.
- **Resolve call gate (L9-E-007).** Every panel route that touches Resolve holds `resolve_gate` for the Resolve segment only (execute exclusively; the Director, Marker, STT, vision and ffmpeg work stays outside). A held gate answers `503 {"detail": {"code": "RESOLVE_BUSY" | "RESOLVE_HUNG", "holder", "since", ...}}`; the panel shows "Resolve is busy with <holder>" and retries the read routes (`/project-info`, `/tracks`).
- `/build-plan` for the Tightener merges only the scrub fields the client sent over the preset's defaults (a lone `tightness` choice used to reset every other default).

- `cutmaster_install_dctl` now writes the marker line, so an installed `.dctl` is one line longer than its source (an encrypted `.dctle` is still copied byte for byte).

- `cutmaster_install_fuse` writes the file atomically, adds the marker line when the source has none, and reads the result back byte for byte.

- A refused `AddModifier` (a NestControl header, a bad id) leaves an orphan modifier tool in Fusion's comp; the new tools remove it.

- `cutmaster_remove_motion_blur` refuses before it calls Resolve when the frames in scope would block the scripting bridge for more than `max_blocking_seconds` (default 120): measured on 21.2.1.7 at about 3.3 s per frame for the default 1920x1080 output and 0.35 s per frame with `RenderAtSourceRes`. The result still lands in `~/DaVinci Resolve Media/<project>/Renders`.
- `cutmaster_set_color_science_mode`, `cutmaster_set_project_setting('colorScienceMode')` and `set_color_space_keys` refuse once Resolve's log shows the Fusion page was loaded in the session (such a write froze Resolve for good in 4 of 9 runs); `acknowledge_trap=true` on `cutmaster_set_color_science_mode` writes anyway.
- `cutmaster_monitor_growing_file` says in its result that Resolve's watcher cannot be stopped from the API (it logs every 2 s until the project is closed and reopened) and that a clip follows a growing file without it.

- `scripts/install.py` writes `CUTMASTER_SURFACE=search` by default for clients that send every tool definition on every turn (Claude Desktop, Windsurf, Cline, Roo Code, Zed, Continue, JetBrains); `--slim-surface` keeps them on `slim`. Claude Code, Cursor and VS Code stay on `slim`. `--search-surface` is still accepted. Measurements in `docs/tool-surface.md`.
- The `search` surface's core list adds `cutmaster_list_delivery_targets` and `cutmaster_search_clips`, and the server instructions tell the model to search before substituting a near match.

- The Claude Code plugin now ships from a committed, generated folder, `plugins/cutmaster-ai/`, and `.claude-plugin/marketplace.json` points at it (`./plugins/cutmaster-ai`). A marketplace install copies about forty files instead of the whole repository, and the dev `.mcp.json` and `CLAUDE.md` no longer ship. `scripts/gen_plugin_folder.py` writes it (`--check` fails on drift, tested in `tests/test_plugin_folder.py`).
- The plugin's server starts with `uv run --frozen --no-python-downloads` from the folder's `pyproject.toml`, `uv.lock` and `server.py` instead of `uvx cutmaster-ai==X`, the form the plugin directory requires. The plugin therefore needs Python 3.11 or later and `uv` on the user's machine.
- The plugin's `hooks/guard.py` copy no longer carries the dev-only `--post-format` branch; the icon path is `./.claude-plugin/icon.png`.
- `scripts/build-plugin.sh` builds its ZIP from the generated folder and validates it with `--profile directory`. `scripts/package.sh` checks the folder is current. `scripts/bump_version.py` also writes the folder's manifest and pin and re-locks it (`--no-lock` to lock after the PyPI release).

### Fixed

- Render presets `dnxhd`, `dnxhr`, `exr`, `proxylt` and `tiff` named codec ids that do not exist on 21.2.1; they now use `DNxHD1080p145`, `DNxHRHQ`, `RGBHalf`, `ProRes422P` and `RGB16`.
- `constants.KEYFRAME_MODES` no longer lists the undocumented `Composite: 3`.
- Finding the scripting module, library and app: both Support-folder spellings, the per-user copy, every installed bundle and the running one; a directory that holds `DaVinciResolveScript.py` beats an empty one; `RESOLVE_SCRIPT_LIB` is honoured.
- Media-pool lookups (`_collect_clips_recursive`, `_find_clip_by_name`, `_find_bin`) no longer overwrite on a name collision (`A001.mov` and `A001.wav`) and log the other matches; `_find_bin` accepts the printed `Master/...` path and refuses the bare root.
- Connecting to the free edition raises `StudioRequired` instead of failing on the first Studio-gated call.
- `scripts/install.py` no longer overwrites a client config it cannot parse (it refuses and exits non-zero), reads JSON with comments and trailing commas, writes atomically and drops empty environment values.
- `scripts/audit_api_surface.py` counts a bound method used as a value and `compat._try(obj, "Method")` as wrapping; `KNOWN_PHANTOMS` is empty and the phase-2 phantom gate test is no longer `xfail`.

- `_validate_path_within` rejected every path when the root was `/`, and treated `/RAID2` as inside `/RAID`.

- `resolve_gate.released()` no longer corrupts the gate when it cannot re-acquire: the enclosing `hold` exits cleanly (it raised `RuntimeError: cannot release un-acquired lock`), and the body's own exception is never replaced by `ResolveBusy`. `released(strict=False)` returns the body's result instead of raising (used for the two ffmpeg segments in `utils/media.py`, which lost finished results).

- The wheel shipped without the panel UI: `src/cutmaster_ai/http/static/` is gitignored and hatch honoured that. `pyproject.toml` now lists it as an artifact and CI and publish build the panel first.
- Twelve tests (`TestCaptionsValidation`, `test_shot_metadata_stamper`) had only passed against a live Resolve; they now stub the connection.

- `compat.import_media` sent `ImportMedia([{"FilePath": p}])` first, which returns `None` and imports nothing on 21.2.1.7; it now sends the list of paths first and passes dict entries (image sequences) through.
- `compat.set_settings` sent every value as a string; `superScale` (an int) and `timelineFrameRate` (a float) refuse that, so values are sent in the type `GetSettings()` reports. `compat.get_clip_property(skip_empty=True)` uses the native `skipEmpty` form.
- The pre-operation snapshot of `cutmaster_delete_project(name=X)` exported the open project; it now exports `X`.
- `clipinfo`: `CLIP_NOT_IN_CURRENT_FOLDER` is a warning (`CreateTimelineFromClips` builds from clips in any bin on 21.2.1.7); the overlap message says the later clip is trimmed, not dropped.
- `addressing.use_timeline` no longer switches for calls that act on their handle (most `Timeline` calls); `DeleteClips`, `DeleteTrack`, `SetTrackEnable`, `SetTrackLock` and `SetCurrentTimecode` (False unless current), `GetCurrentTimecode`, `InsertTitleIntoTimeline` and `InsertGeneratorIntoTimeline` do follow the current timeline.
- `resolve_safe_dir_ex`'s note no longer claims Resolve cannot write to temp folders (EDL, FCP7 XML, OTIO, AAF, DRT, project and metadata exports all wrote to `/tmp` on 21.2.1.7).
- `make_scratch_project.py` holds the gate and puts the current bin and timeline back.

- `scripts/export_safety_classes.py`, `scripts/gen_tool_docs.py` and `scripts/wheel_smoke.py` read the registry directly, so they give the same output whichever surface the environment selects.

- `cutmaster_get_render_settings` and `cutmaster_add_render_job` no longer call `AddRenderJob` without a known output folder: on 21.2.1.7 Resolve opens a modal "Render Path Inaccessible" dialog and blocks every scripting call until a person clicks OK. Both take `target_dir` / `create_dir`; without one they use the folder of a queued job or the last `TargetDir` this server set, and otherwise return the format, codec and mode with a reason (get) or refuse (add). `set_render_settings(verify=True)` skips its readback the same way.
- `cutmaster_set_render_settings`: marks no longer send `SelectAllFrames=False` (Resolve refuses it alone; writing `MarkIn`/`MarkOut` selects the range); `FormatWidth`, `FormatHeight`, `FrameRate` and `AudioBitDepth` get a warning because Resolve resets them when the page leaves Deliver (the tool puts the page back); the delivery tools queue in the same step and are unaffected.
- `cutmaster_close_project` reports the empty "Untitled Project" Resolve opens afterwards; that empty project no longer blocks `create`, `open`, `delete` or `switch_database` (an Untitled project holding a timeline or clips still blocks).
- `cutmaster_set_timeline_format`: `'29.97 DF'` is sent as Resolve's text form and reads back; a `DF` rate that leaves drop frame off (anything but 29.97, 30, 59.94) carries a note; a refused `16_9`/`4_3` pixel aspect carries a hint (21.2.1.7 accepts only `square` and `cinemascope`).
- `cutmaster_set_superscale_settings`: plain scales failed because `superScale` takes a number, not text (typed through `compat.set_settings`).

- `cutmaster_save_render_preset` put the user on the Deliver page (`SaveAsNewRenderPreset` switches pages on 21.2.1.7); the page is restored now.

- `cutmaster_set_optimized_media_mode` wrote a key that does not exist (`perfOptimizedMediaMode`); it writes `perfOptimisedMediaOn`. `cutmaster_set_cache_mode` wrote `videoCacheMode`; it writes `perfRenderCacheMode` with `none`/`smart`/`user`.
- `cutmaster_set_timeline_format` sent pixel-aspect values Resolve does not accept; it sends `square`, `16_9`, `4_3`, `cinemascope`.
- `cutmaster_export_render_preset`, `cutmaster_export_burn_in_preset`: the path is a folder for Resolve; the real `<name>.xml` path is returned and checked.
- `cutmaster_close_project`, `cutmaster_delete_project`, `cutmaster_create_project`, `cutmaster_open_project`, `cutmaster_export_project`: refuse while a render runs or a name collides, save first where the call would lose work, and report what Resolve actually holds afterwards.

- `cutmaster_add_render_job`, `cutmaster_start_render` and `cutmaster_quick_deliver` refuse a job Resolve would start and never render (video in the audio-only Wave format, or no video in a video format with an empty output name). On 21.2.1.7 such a job sat at 0% with `IsRenderingInProgress` True and blocked every later job until Resolve was relaunched.
- `cutmaster_verify_render_output` reports a truncated or corrupt output file (a non-empty MP4 with no `moov` atom that ffprobe cannot open) as a problem; it used to answer `ok` with a "checks skipped" warning.

- Claude Code hooks now read the event from stdin (the old hooks read `$CLAUDE_TOOL_INPUT`, which Claude Code does not set, and exited 1, which does not block). Destructive tools and code-writing tools (`execute_python`, `execute_lua`, `install_fuse`, `install_dctl`) now raise a permission prompt via `hooks/guard.py`; the destructive list is `hooks/destructive_tools.json` (41 tools, up from 13).

- `scripts/setup.sh --global` no longer fails for a user who already has hooks in `~/.claude/settings.json`: it merges by event and matcher, shows errors, keeps a `.backup`, and copies the guard to `~/.claude/cutmaster-ai/hooks/` instead of leaving `${CLAUDE_PLUGIN_ROOT}` in the settings. It also no longer exits on the first skill (`((skill_count++))` under `set -e`).
- The repo-root `.mcp.json` no longer launches an unpinned `@playwright/mcp@latest`; it is loaded by the plugin too.

- `cutmaster_import_media` and both ingest tools check that each path exists, name the missing ones, name the files Resolve refused (`not_imported_files`; Resolve skips an unreadable file without a word), verify the parent bin of each imported item and restore the current bin. `ingest_with_bins` no longer imports into the parent bin when `AddSubFolder` fails, and a second run reuses its bins instead of doubling them.
- `cutmaster_export_metadata` redirects temp-folder targets, checks that a file was written and counts its rows (Resolve writes UTF-16).
- `cutmaster_relink_clips`, `unlink_clips`, `replace_clip` and the proxy tools return the file and proxy path before and after, so the old path is on record; `relink_clips` needs a directory and `replace_clip` an existing absolute file.
- `cutmaster_create_magic_mask` and `regenerate_magic_mask` answer a mask that was never seeded with the Color-page steps (`needs_operator`) instead of "Failed"; the four clip AI tools refuse a transition, generator or subtitle item and accept `timeline_item_id`.
- `cutmaster_list_bins`, `get_current_bin`, `set_current_bin` and every bin tool agree on `Master/...` paths.
- Safety: `cutmaster_unlink_proxy_media` snapshots the project first. Classes in `safety/classes.py` are unchanged.
- Live on 21.2.1.7: `AddSubFolder` makes the new bin current and `DeleteFolders` makes the deleted bin's parent current, so `cutmaster_create_bin`, `cutmaster_delete_bins` and both ingest tools (which restored to a bin that had already moved) now put the starting bin back.
- `cutmaster_delete_bins` now says what Resolve does: `DeleteFolders` deletes the clips inside the bin too. The result lists every clip that went with it.
- The speaker-detection argument is position 1 of `TranscribeAudio`; omitted means on (live: `Speaker 1`, `Speaker 2`), `false` gives one segment with no speaker. The docstrings say so, and that the job status stays `Complete` after a job.

- `cutmaster_export_timeline` and `cutmaster_export_otio`: OTIO no longer warns that it drops timeline markers; on 21.2.1.7 it keeps timeline and item markers (DRT still drops item markers). An EDL export with `missing_clips` and nothing offline returns `bytes: 0` and says Resolve wrote no file, instead of failing. The docstring no longer says Resolve exports the saved state: the live state is exported.
- `cutmaster_add_item_marker` and `cutmaster_add_clip_marker`: a frame past the clip's end is refused and the marker Resolve clamped onto the last frame is removed; before, the call failed but left that marker behind. The item marker frame is counted from the start of the source clip, not the item's in point.
- `cutmaster_delete_version`: the active version is refused with the remedy (load another one first); Resolve returns False for it.
- `cutmaster_create_subtitles_from_audio`: a timeline with no audio clips is refused up front (Resolve returns False for it, which was reported as a missing Extras pack). Both settings-key forms (`enum`, `string`) are accepted by Resolve 21.2.1.7.
- `cutmaster_assembly_from_bin` and `cutmaster_quick_assembly` (from a bin): timeline pool items in the bin are skipped with a warning; Resolve files a new timeline in the clips' bin, so a bin that was assembled from held timelines that were nested as footage.
- `cutmaster_import_timeline_file` and `cutmaster_import_timeline`: for a `.drt` the ignored `timelineName` and `importSourceClips` options are dropped with a warning.
- Docstrings carry what the live run measured: `cutmaster_add_track` `index` form, `cutmaster_set_speed` item length without `ripple`, `cutmaster_create_timeline_from_clips` pool item placement, FCP7 XML and FCPXML bundle import behaviour.

- `cutmaster_create_timeline_from_clips` no longer refuses clips that sit in several bins; Resolve builds the timeline from them (measured on 21.2.1.7). It warns instead.
- `cutmaster_append_clips_to_timeline` reports `mixed_rate_durations`: a clip whose frame rate differs from the timeline's is placed `floor(N * timeline_fps / clip_fps)` frames long, so 144 frames of 24 fps media place 143 on a 23.976 timeline.
- `compat.get_setting` reads a key that `GetSettings()` omits (a Timeline's `useCustomSettings`) through the singular getter.

- `cutmaster_import_timeline`, `cutmaster_import_timeline_file`, `cutmaster_conform_timeline`: `ImportTimelineFromFile` returns one timeline, not a list; the import was reported as a failure while the timeline had been imported.
- `cutmaster_set_current_timeline`, `cutmaster_duplicate_timeline`, `cutmaster_delete_timelines`, `cutmaster_detect_scene_cuts`, `cutmaster_quick_assembly`, `cutmaster_assembly_from_bin`, `cutmaster_conform_timeline`: the current timeline is proved by read-back and restored; deleting by name no longer deletes every timeline with that name.
- `cutmaster_set_speed` wrote a `SpeedFactor` key that does not exist and a string where the retime constants are numbers; it now calls `SetSpeed` (Resolve 21.1+) and says so on an older build.
- `cutmaster_set_composite_mode` sent display strings; it sends the `COMPOSITE_*` constant.
- `cutmaster_set_crop` swallowed failed keys; the crop keys are one all-or-none write.
- Grade version tools sent `"local"`/`"remote"` where the API takes 0/1; flag, marker and clip-colour tools read back what Resolve holds (`All` is accepted where the API takes it; generators and titles that drop a clip colour are reported).
- `cutmaster_append_clips_to_timeline`, `cutmaster_quick_assembly`, `cutmaster_assembly_from_bin`, `cutmaster_add_clips_to_track` place clips with canonical clip infos validated first (track index and lock, subtitle items, overlaps, record frames) and prove the placement from the track item counts after saving.
- `cutmaster_verify_timeline_media` and `cutmaster_conform_timeline` separate `missing` from `unlinked`, treat a foreign-OS path and an image sequence correctly, and report item ids.
- Timeline marker tools say that `frame` is timeline-relative, accept `timecode`, warn on an out-of-range frame and read every write back.

- `cutmaster_grade_loop` and `cutmaster_assess_grade(lut_path=...)` can push Resolve's own Film Looks and HDR cubes through ffmpeg: those files carry `LUT_3D_INPUT_RANGE`, which ffmpeg 8.1's `lut3d` rejects ("3D LUT is empty"), so the check failed with `QC_DECODE_FAILED`. The decode now reads a work-folder copy with the range written as `DOMAIN_MIN` / `DOMAIN_MAX`; the user's file is not changed.
- `cutmaster_place_title_on_track` puts the target timeline's playhead back: `AppendToTimeline` leaves it at the end of the appended item (measured on 21.2.1.7).

- `cutmaster_grab_still`, color group create/delete, `cutmaster_import_stills`, `cutmaster_set_node_label`, `cutmaster_set_node_enabled`, `cutmaster_set_lut` report what Resolve read back instead of the bool it returned.
- `cutmaster_apply_grade_from_drx` no longer reports "changed nothing" for a `.drx` that moves only the primaries: the item fingerprint now includes each node's CDL (measured on 21.2.1.7). A timeline or group target whose change cannot be read back is `status: "unverified"` instead of an error, and a refused group-graph apply says so (L4-R-010).
- `cutmaster_grab_still` puts the starting page back: `GrabStill` works from any page and itself switches Resolve to the Color page (L4-R-011).
- `cutmaster_copy_grade_to_all` and `cutmaster_copy_grades` refuse a source with no node graph (a generator answered `copied: []` as success).
- `cutmaster_reset_clip_grade` names the cache mode by constant in `before` and `after`; the docstring now says what a reset does on 21.2.1.7 (labels cleared, nodes reduced to one, cache mode back to `CACHE_AUTO_ENABLED`) (L4-R-045).

- Bundled Fuse templates `pass_through`, `single_input_image_op`, `dual_input_blend` and `time_modulator` rendered a black frame (`self.Input:GetValue(req)` fails inside `Process`); they now use global inputs and `MultiProcessPixels`. `source_generator` is registered as `CT_SourceTool` (its `Width`/`Height` were nil) and `text_overlay` falls back to "Open Sans"/"Regular" when the font inputs read empty. All eleven were rendered on 21.2.1.7.
- Bundled titles `Title`, `Fade Title` and `Lower Third` exposed Text+'s background colour as their "Color" control and rendered a solid frame; they now drive the text colour.
- `cutmaster_apply_dctl_to_node` checks the DCTL with Resolve's `ValidateDCTL` first (`validate=False` skips it): a DCTL that does not compile is accepted by `SetLUT` and then opens a blocking "Error Processing DaVinci CTL" dialog on the Color page.

- `cutmaster_execute_python`: `print()` output is returned; comprehensions, nested functions and lambdas see the script's names; the script no longer runs twice when its last expression raises `SyntaxError`; `exit()` ends the script, not the server.
- `cutmaster_fusion_get_tool_list` reported integer keys as names; `cutmaster_fusion_probe_comp` listed input keys, not input ids; `cutmaster_fusion_list_animated_inputs` listed plain image links as animated; `cutmaster_fusion_check_render_safe` passed a comp whose MediaOut had no source.
- `cutmaster_fusion_add_tool` no longer passes an invalid fourth argument and no longer auto-connects to the selected tool; `cutmaster_fusion_connect` connects the tool (not `tool.Output`, which is None on mask tools) and reads the connection back.
- `cutmaster_fusion_render` refuses a comp that cannot render; `cutmaster_insert_fusion_comp_into_timeline` reports the track and frames and explains a locked V1.
- `cutmaster_chroma_key` used four DeltaKeyer input names that do not exist and wrote `SpillMethod` as an integer, so a failed key looked like a success. It now uses the documented ids, reads every write back, reuses `CM_DeltaKeyer` on a rerun, extends the existing chain instead of cutting it, and skips transitions under `apply_to_all`. It no longer opens the Fusion page: on 21.2.1.7 every call it makes works from the Edit page.
- `cutmaster_apply_dctl_to_node` stages the DCTL through the master LUT folder when Resolve will not take the absolute path, reads `GetLUT` back and errors on a name that matches several files.
- `cutmaster_read_dctl` and `cutmaster_read_fuse` could read any `.dctl`/`.fuse` on disk through an absolute name; the install tools read their source through the output-path policy. DCTL and Fuse validators ignore comments and strings, accept transition and alpha DCTLs, and flag `loadstring`, `load`, `os.remove`, `os.rename`, `package.loadlib` and `os[...]` in Fuses (lint, not a sandbox). Fuse templates escape quotes and newlines.
- Windows user DCTL and Fuse directories include `Support`.
- `cutmaster_import_fusion_comp` told the caller a comp was added when Resolve 21.2.1.7 had replaced the contents of the item's active composition; the reply now says `replaced_active_comp: true`. `cutmaster_delete_fusion_comp` explains that Resolve refuses to delete the active composition. `cutmaster_insert_fusion_comp_into_timeline` documents that it inserts at the playhead.

- `cutmaster_voice_isolation` now sets voice isolation (`Timeline.SetVoiceIsolationState`) and reads it back; it used to only open the Fairlight page. New parameters `enabled` (default True) and `amount` (0 to 100, optional).
- `cutmaster_insert_audio_at_playhead`: `start_offset` and `duration` are samples, not frames. It switches to the Fairlight page for the call and restores the page, and verifies by counting audio items.
- `cutmaster_get_audio_track_info`: audio cross-fades are no longer counted in `clip_count` (new `transition_count`); adds `sub_type`, `voice_isolation` and `include_items`.
- `cutmaster_get_fairlight_presets` accepts the empty dict Resolve 21.2.1.7 returns and says so.
- `cutmaster_voice_isolation` with `enabled=False` and an `amount` no longer raises on a correct write: Resolve does not store an amount for a disabled track (it reads back 0), so only `isEnabled` is verified and the result carries a note.

- `cutmaster_suggest_markers` suggested frames an hour late on a 01:00:00:00 timeline (absolute clip frames against relative marker frames).
- SRT and VTT timestamps such as `00:00:01,1000` (a fraction of 0.9995 s or more) now carry into the next second.
- `cutmaster_visual_continuity_check` said it exported frames and made one call per cut; it is structure-only and says so.
- A model failure left the exported frame behind in the shared output folder.
- `export_current_frame`: `tif` now uses `Timeline.ExportFrame` (a 16-bit TIFF on 21.2.1.7; a region of interest with tif falls back to `ExportCurrentFrameAsStill` and an ffmpeg crop), and a frame equal to the timeline's end frame is refused (the end frame is exclusive). The result carries `timeline_id`.
- `cutmaster_color_assist` and `cutmaster_match_to_reference` with `apply=True` refuse (`TARGET_MOVED`, before the model call) when the exported frame is not from the clip they would write to, which happens when the playhead or current timeline moves between the two reads. A node the clip does not have is refused before the model call, and a refusal from the CDL write keeps the model's answer under `apply_error`.

- Stdout of `cutmaster-ai-panel` is now `PANEL_READY http://host:port` only: uvicorn's access lines no longer go to stdout (the app's own access log is unchanged).

### Notes

- `SetSelectedClip` makes the clip's bin the current bin and restoring the bin clears the selection, so `set_selected_clip` leaves the current bin on the clip's bin and returns `previous_bin`.
- `RemoveMotionBlur` did not return within 5 minutes on a 6 s 640x360 clip on 21.2.1.7 and produced no file.
- `MonitorGrowingFile` leaves a watcher that Resolve logs every 2 s ("Recording for ... has stopped") until the pool item is deleted; no API stops it.
- No call tested (`ReplaceClip`, `ReplaceClipPreserveSubClip`, unlink and relink, `RefreshFolders`, delete and re-import) reliably makes Resolve read a file that was overwritten at the same path.

- The background jobs block Resolve's scripting bridge for as long as the call runs. A second Resolve call meanwhile gets `ResolveBusy` naming the holder only with `CUTMASTER_GATE=1`; without it the call hangs in the bridge as before.
- `cutmaster_refresh_clip` copies the whole file; a long render is a long copy.

- Resolve accepts and silently clips an out-of-range voice isolation amount, clip volume, pan, speech speed, pitch or variation, and stores an out-of-range channel index as 0; these tools refuse such values instead.
- `cutmaster_normalize_audio_level` takes `target_loudness` only for `ITU-R BS.1770-1`, `ITU-R BS.1770-4` and `TencentVideo`; every other standard normalises to its own fixed target.
- `cutmaster_generate_speech` always sends `AddToTimeline`: Resolve adds the clip to the timeline when the key is absent.

- The ad's reference mix measures -15.3 LUFS, LRA 5.7 LU and -0.9 dBTP; against `web` (ceiling -1 dBTP) that is flagged `true_peak_over`. The render's default limiter ceiling (0.85, the field value) gave -0.8 dBTP on the ad's stems, so pass a lower `limiter_ceiling` for `web`.

- A look fitted on one frame holds for the colours that frame contains, and the image model grades each shot with different numbers: on the test footage the look fitted on shot A did not carry to shot B (delta E 3.8 against 4.3 untouched and 1.8 fitted on B itself).
- New modules need import lines in `src/cutmaster_ai/__init__.py` (`from .intelligence import look_reference`, `from .workflows import look_match`) and entries in `tests/test_conventions.py`.

## [0.6.0] — 2026-05-26

v5 port — agent coverage catch-up across 12 clusters, shipped in 3 waves. 42
new MCP tools + 9 templates + Phase 0 version/Studio gate helpers. Verified
against Resolve 21.0.0b.20. See
[`Implementation/cutmaster_ai/v5/proposal.md`](Implementation/cutmaster_ai/v5/proposal.md)
and [`api_verification.md`](Implementation/cutmaster_ai/v5/api_verification.md).

### Added — v5 Wave 1 · Coverage catch-up (verified against Resolve 21.0.0b.20)

- **C10 project setters (`tools/project.py`)** — typed enum-normalising wrappers
  around `project.SetSetting()`. 7 new tools, each verified against live
  `GetSetting()` round-trip:
  - `cutmaster_set_color_science_mode` — `davinciYRGB` / `davinciYRGBColorManaged`
    / `acescct` / `acescc` (with `yrgb`, `managed` aliases).
  - `cutmaster_set_color_space` — set any of input / timeline / output color
    space + gammas in one call; pass only the fields you want to change.
  - `cutmaster_set_timeline_format` — width / height / fps / pixel-aspect.
  - `cutmaster_set_proxy_mode` — `off` / `prefer_camera_originals` /
    `prefer_proxies`.
  - `cutmaster_set_optimized_media_mode` — boolean toggle.
  - `cutmaster_set_cache_mode` — `none` / `smart` / `user`.
  - `cutmaster_set_superscale_settings` — 1× / 2× / 3× / 4× upscale factor.
- **C11 Fairlight mix presets (`tools/fairlight.py`)** — Resolve **20.2.2+**,
  version-gated via `_requires_method` so older builds get a clean error
  instead of `'NoneType' object is not callable`. 2 new tools:
  - `cutmaster_get_fairlight_presets` — lists installed presets via
    `resolve.GetFairlightPresets()`.
  - `cutmaster_apply_fairlight_preset` — applies a preset to the current
    timeline via `project.ApplyFairlightPresetToCurrentTimeline(name)`.
- **C12 per-clip grade reset (`tools/color.py`)** — `cutmaster_reset_clip_grade`
  via `item.GetNodeGraph(layer_index).ResetAllGrades()`. Snapshots the
  project before mutating; destructive-op hook matcher already covers it.
- **Phase 0 helpers (`errors.py`)** — `ResolveVersionTooOld` exception and
  `_requires_method(obj, name, min_version)` + `_parse_version()` helpers.
- **Verification log** at `Implementation/cutmaster_ai/v5/api_verification.md`
  — source of truth for every Resolve API surface v5 wraps, with Confirmed
  / Rejected sections.

### Deferred — v5 Wave 1

- **C1 keyframes** is not part of this release. The official Resolve Developer
  Scripting README documents only `Resolve.GetKeyframeMode()` /
  `SetKeyframeMode()` (the global page-mode toggle); there is no documented
  `AddKeyframe` / `DeleteKeyframe` / `GetKeyframes` on `TimelineItem`. Live
  probe on Resolve 21.0.0b.20 confirmed those methods return `None`.
  Revisit once Blackmagic publishes a documented keyframe-create surface
  or a stable Resolve 21 reintroduces them. Full investigation logged in
  `Implementation/cutmaster_ai/v5/api_verification.md`.

### Added — v5 Wave 2 · Resolve-native AI ops (Studio only, verified on Resolve 21.0.0b.20)

- **C5 Magic Mask (`tools/clip_ai.py`)** — 2 new tools:
  - `cutmaster_create_magic_mask` — wraps `TimelineItem.CreateMagicMask(mode)`.
    Mode enum: `"F"` (forward — default), `"B"` (backward), `"BI"`
    (bidirectional). Friendly aliases `forward` / `backward` /
    `bidirectional` accepted.
  - `cutmaster_regenerate_magic_mask` — wraps `TimelineItem.RegenerateMagicMask()`.
- **C6 Smart Reframe + Stabilize (`tools/clip_ai.py`)** — 2 new tools, both
  zero-arg wrappers (the proposal's two-step `SetProperty + trigger`
  assumption was wrong — Resolve does not expose stabilization/reframe
  tuning via scripting). Compose with `cutmaster_set_timeline_format` to
  drive the Smart Reframe target aspect.
  - `cutmaster_smart_reframe` — wraps `TimelineItem.SmartReframe()`.
  - `cutmaster_stabilize` — wraps `TimelineItem.Stabilize()`.
- **C8 Native captions + scene cuts (`tools/timeline_native_ai.py`)** — 2 new
  tools, both Studio-gated:
  - `cutmaster_create_subtitles_from_audio` — wraps
    `Timeline.CreateSubtitlesFromAudio({...})` with the documented
    `autoCaptionSettings` dict. Friendly enums for 17 languages, 3 caption
    presets (default / teletext / netflix), single / double line break,
    chars-per-line override, gap. Resolves the underlying `resolve.AUTO_CAPTION_*`
    constants at runtime so we don't hard-code numeric enum values.
  - `cutmaster_detect_scene_cuts` — wraps `Timeline.DetectSceneCuts()`.
    **Destructive** — snapshots the project first via
    `snapshot_project(... label="pre_detect_scene_cuts")`. Destructive-op
    hook matcher already covers it.
- **C9 Native media-pool transcription (`tools/native_transcription.py`)** —
  3 new tools, distinct from `intelligence/transcription.py`'s
  Deepgram/Gemini path. Resolve's native transcription embeds the result
  into clip metadata (visible in inspector + searchable via smart bins).
  - `cutmaster_transcribe_clip(clip_name)` — wraps
    `MediaPoolItem.TranscribeAudio()`.
  - `cutmaster_clear_clip_transcription(clip_name)` — wraps
    `MediaPoolItem.ClearTranscription()`.
  - `cutmaster_transcribe_folder(folder_name="")` — bulk variant wrapping
    `Folder.TranscribeAudio()`; recurses through nested folders.

### Added — v5 Wave 3 · Authoring surfaces + Fusion safety (verified on Resolve 21.0.0b.20)

- **C4 Fusion comp introspection (`tools/fusion_inspect.py`)** — 4 read-only
  tools that let agents probe a comp's structure before mutating it:
  - `cutmaster_fusion_boundary_report` — terse summary (tool counts, input/
    output tools, render range). Wraps `Comp.GetToolList()` +
    `Comp.GetAttrs()`.
  - `cutmaster_fusion_probe_comp(cursor, limit)` — paginated full graph
    snapshot for deep comps; opaque base64 cursor.
  - `cutmaster_fusion_list_animated_inputs` — finds inputs with
    expressions or modifier-tool connections.
  - `cutmaster_fusion_check_render_safe` — boolean "is this comp safe to
    render?" + reasons (no inputs / no outputs / empty comp).
- **C2 Fuse plugin authoring (`tools/fuse_plugins.py`)** — 9 tools + 4
  bundled `.fuse` templates (`pass_through`, `single_input_image_op`,
  `dual_input_blend`, `time_modulator`). Write ops confined to the
  user-level Fuses dir; traversal-safe path resolution. Source validator
  catches missing `FuRegisterClass`, missing `Create()`/`Process()`,
  unbalanced braces, and banned calls (`os.execute`, `io.popen`,
  `loadfile`, `dofile`). Override `CUTMASTER_FUSE_DIR` for tests.
- **C3 DCTL authoring (`tools/dctl.py`)** — 9 tools + 5 bundled `.dctl`
  templates (`identity`, `lift_gamma_gain`, `single_axis_curve`,
  `false_color`, `gamut_clip`). Same write-safety surface as C2.
  Validator checks for `__DEVICE__`, `transform(...)`, `make_float3`,
  balanced braces, no `system(` calls. `cutmaster_apply_dctl_to_node`
  bridges to `Graph.SetLUT` with name-resolution across user + system
  search paths.
- **C7 Multicam — partial (`workflows/multicam.py`)** — 1 tool:
  - `cutmaster_auto_sync_audio(clip_names, sync_mode, channel, ...)` —
    wraps `MediaPool.AutoSyncAudio([items], {settings})` with friendly
    sync-mode + channel enums (`auto` / `mix` / 1-based int). 4-key
    settings dict built with runtime constant lookup.

### Deferred — v5 Wave 3

- **`cutmaster_setup_multicam_timeline`** — proposal called for a multicam-
  timeline-creator wrapping `MediaPool.CreateMultiCamClipWithMediaItems`,
  but that method is **not documented in the Resolve scripting README
  and not callable on Resolve 21.0.0b.20** (live probe returned `None`).
  Samuel's port calls it; ours can't ship it. Re-evaluate when Blackmagic
  publishes a documented multicam-create method.

### Fixed

- Shot-tag cache miss for cut-timeline items with non-zero in-points.
  The writer (`shot_tagger.plan_samples`) cached at canonical
  source-time keys `{0.3, 5.0, 10.0, …, src_dur − 0.3}` because every
  source-timeline clip starts at `in_s == 0`. The reader (paint /
  stamp on a cut timeline) was naïvely calling the same `plan_samples`
  against the cut item, producing keys `{in_s + 0.3, in_s + 5.0, …}`
  the writer never visited. Result: cuts that used mid-clip ranges
  (the common case) missed every cached tag — a live verification on
  `Timeline 1_AI_Cut_17` showed 2/9 V1 items hit cache, the only two
  that happened to start at `in_s == 0`. Fix: new
  `shot_tagger.plan_canonical_read_samples()` reconstructs the
  writer-canonical grid from `manifest.json` (now reliably read back
  via `_resolve_source_duration`) and intersects it with `[in_s,
  out_s]`. New `iter_cached_tags_for_cut_item()` is the high-level
  helper the painter and stamper now call. Verified live: same cut
  goes 2/9 → **9/9 painted**, 9/9 stamped, with `marker_added=True`
  on every row. Falls back to legacy `plan_samples` when no manifest
  exists so caches from older runs don't break entirely. Covered by
  13 new hermetic tests in `test_shot_tagger_canonical_read.py`.

### Added

- `POST /cutmaster/stamp-shot-metadata` + `/clear-shot-metadata`
  endpoints + Review-screen "Stamp shot metadata" button. Two
  complementary writes:
  (1) per-cut **TimelineItem markers** at frame 0 (color: Lavender,
  structured shot record packed into `customData` namespaced as
  `cutmaster.shot.v1`) — scoped to the cut, idempotent, removable;
  (2) optional **MediaPoolItem.SetMetadata** writing `Keywords`
  (e.g. `closeup, speaker_centered, calm`) and a `[CutMaster]…`
  prefixed `Description` so Resolve smart bins can search by shot
  type. The "smart bins" toggle on the panel lets editors opt out
  of the source-clip write when they want per-cut-only stamping
  with no cross-timeline propagation. Lives in
  `cutmaster.analysis.shot_metadata_stamper`; covered by 8 hermetic
  tests. Probe-validated against Resolve 21 — `TimelineItem.SetMetadata`
  is a phantom (raises on call), `TimelineItem.AddMarker` with
  `customData` is the only viable per-item persistence surface.
- `POST /cutmaster/paint-shot-colors` endpoint + Review-screen
  "Paint shot colors" button. After a build succeeds, paints each
  cut-timeline item by its modal cached `shot_type` (closeup → Orange,
  medium → Lime, wide → Teal, over-shoulder → Violet, broll → Blue,
  title-card → Pink). Reuses the analyze-time tag cache so no new
  Gemini calls are made; idempotent. Editor-set manual colors are
  preserved by default (overrideable via `overwrite=true`). Lives in
  `cutmaster.analysis.shot_color_painter`; covered by 7 hermetic tests.
- Pre-merge CI workflow (`.github/workflows/ci.yml`) with four parallel
  jobs — ruff lint + format check, pytest matrix on Python 3.11 and 3.12,
  gitleaks secrets scan, and an absolute home-path hygiene grep to catch
  `/Users/<name>/` leaks before they ship.
- SURFACE.md snapshot enforcement (`tests/surface_snapshot.json` +
  `scripts/dump_surface.py`). A new `surface` CI job fails PRs that
  change a `@mcp.tool` name, parameter schema, or output schema without
  a matching entry under `## [Unreleased]` in the changelog — closing
  the silent-break risk that SURFACE.md previously only described.

## [0.3.0] — 2026-04-20

### BREAKING

- **Renamed Python distribution from `celavii-resolve` to `cutmaster-ai`.**
  Users must `pip uninstall celavii-resolve && pip install cutmaster-ai`.
  Imports change from `celavii_resolve` to `cutmaster_ai`.
  Entry-point groups for third-party plugins renamed to
  `cutmaster_ai.tools` and `cutmaster_ai.panel_routes`. Console scripts
  are `cutmaster-ai` and `cutmaster-ai-panel`.
- **MCP tool names renamed** from `celavii_*` prefix to `cutmaster_*`
  prefix (~280 tools). Downstream skills, agents, and hook matchers
  using `mcp__celavii-resolve__celavii_*` must update to
  `mcp__cutmaster-ai__cutmaster_*`.
- **Environment variables renamed** `CELAVII_PANEL_HOST` / `_PORT` / `_DB`
  → `CUTMASTER_PANEL_HOST` / `_PORT` / `_DB`. Same for all other
  `CELAVII_*` config (`_LOG_FORMAT`, `_STT_PROVIDER`, `_DEEPGRAM_*`,
  `_VISION_CONCURRENCY`, `_<AGENT>_MODEL`, etc.).
- **Default filesystem paths renamed** `~/.celavii/panel/state.db` →
  `~/.cutmaster/panel/state.db`; `~/.celavii/cutmaster/` cache roots
  → `~/.cutmaster/cutmaster/`; `~/Documents/celavii-*` → `~/Documents/cutmaster-*`.
- **launchd Label + plist filename** `com.celavii.resolve-mcp` →
  `ai.cutmaster.mcp`; plist file renamed accordingly. Existing users
  need `launchctl unload` the old plist and re-install the new one.
- **LUT vendor directory** renamed `~/Library/.../LUT/Celavii/` →
  `~/Library/.../LUT/CutMaster/`.
- **Claude Code plugin name** in `.claude-plugin/plugin.json` renamed
  to `cutmaster-ai` — users who installed the old plugin will see two
  entries until they uninstall the old one.

The Celavii (company / parent org) brand is retained for: author field,
contact emails (`engineering@celavii.com`, `security@celavii.com`),
GitHub organisation `CelaviiHQ`, and the SQLite table prefix `studio_`
reserved for the closed-source Studio bundle. See `docs/naming.md` in
the private `cutmaster-studio` repo for the full brand hierarchy.

### Added

- Plugin discovery via two entry-point groups: `cutmaster_ai.tools` (FastMCP)
  and `cutmaster_ai.panel_routes` (FastAPI). Third-party packages can
  register capabilities on either surface without touching OSS code. See
  [SURFACE.md](SURFACE.md) and `src/cutmaster_ai/plugins.py`.
- `GET /pro/status` endpoint on the Panel HTTP server reporting
  `{tier, plugins: {tools, panel_routes}}`.
- `cutmaster_ai.licensing.current_tier()` — returns `"oss"` or
  `"standard"` based on whether any plugin has registered.
- `cutmaster-ai-panel` emits `PANEL_READY http://host:port` as its
  first stdout line so supervisors can discover a randomly assigned port
  (`CUTMASTER_PANEL_PORT=0` picks a free port).
- Idempotent SQLite migration runner at
  `cutmaster_ai.migrations.runner.apply_migrations(db_path)` plus
  `0001_init.sql` creating the initial panel state tables
  (`recent_projects`, `custom_presets`, `cutmaster_sessions`,
  `panel_state`). Runs at Panel boot; path via `CUTMASTER_PANEL_DB`.
- Stable Pydantic model re-exports at `cutmaster_ai.http.models` —
  plugins should import from here instead of the private
  `http.routes.*._models`.
- `SURFACE.md` documenting the versioned consumption contract for
  plugin authors and embedders.
- GitHub Actions workflows: `publish.yml` (tag → PyPI via Trusted
  Publishing) and `changelog-check.yml` (PRs touching `src/` must add a
  bullet under `## [Unreleased]`).

### Changed

- README and CLAUDE.md updated from "two consumers" to "three consumers"
  — MCP, Panel, and CutMaster Studio (the paid macOS app built on top of
  this package).

## [0.2.0] — 2026-04-18

Major restructuring pass to prepare the repo for open-source release. No behaviour changes — all ~240 tools behave identically, but many import paths have changed.

### Changed

- **`ai/` → `intelligence/`**: the old `ai/` subpackage is renamed to `intelligence/` to make room for a broader distinction between *stateless LLM tools* (single MCP call → single LLM roundtrip) and *stateful AI products* (CutMaster and future siblings).
- **`cutmaster/llm.py` promoted to `intelligence/llm.py`**: the shared LLM dispatch layer now lives under `intelligence/` so future products can reuse it without cross-imports from CutMaster.
- **`cutmaster/` split into 6 subpackages** (`core/`, `stt/`, `analysis/`, `media/`, `resolve_ops/`, `data/`) — see [docs/CUTMASTER_ARCHITECTURE.md](docs/CUTMASTER_ARCHITECTURE.md).
- **`http/routes/cutmaster.py` (1,020 LOC) → `http/routes/cutmaster/` package** with feature-split modules (`analyze`, `presets`, `info`, `build`, `execute`). URL prefix `/cutmaster/*` preserved — no panel client changes.
- **`panel/` → `apps/panel/`** and **`panel/resolve-plugin/` → `apps/resolve-plugin/`**. Non-Python deliverables now live under `apps/`.
- **`install.py` / `build-plugin.sh` → `scripts/`**. Top-level is cleaner.
- **`src/cutmaster_ai/lut_registry.py` → `src/cutmaster_ai/tools/lut_registry.py`** — it's a tool module, belongs with its siblings.
- **`launchd/` → `scripts/launchd/`**.

### Added

- `intelligence/` subpackage as a named home for single-shot LLM tools.
- `.pre-commit-config.yaml` with hooks that block `/Users/`, `/home/`, and common API-key patterns.
- [SECURITY.md](SECURITY.md) — responsible disclosure policy.
- [.github/CODEOWNERS](.github/CODEOWNERS) — auto-assigned review on sensitive paths.
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) — first-time setup + responsibility model.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — public-facing layer model.
- [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md) — auto-generated tool catalogue.
- [apps/README.md](apps/README.md) — describes the non-Python deliverables.

### Removed

- Duplicate `.claude/agents/` (canonical copies live in top-level `agents/` for plugin distribution).
- `.mcp.json.backup`.

### Security

- Repository history audited with trufflehog 3.94.3 and gitleaks 8.30.1 — 0 secrets found.
- Pre-commit hooks now block accidental commit of hardcoded local paths.

## [0.1.0] — 2026-04-10

Initial pre-release with ~240 tools, CutMaster v2-8 (per-clip STT, speakers, clip hunter), and React Workflow Integration panel.
