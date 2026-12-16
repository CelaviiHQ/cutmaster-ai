# Resolve compatibility

Which DaVinci Resolve builds CutMaster AI works with, what each build gives you, and how to run it beside Blackmagic's own MCP server.

Evidence tags used below: `DOC 21.2.1` is Blackmagic's own documentation installed with Resolve 21.2.1 (the scripting README and changelog, and the DaVinci Resolve Manual). `LIVE 21.2.1.7` is something this project measured on a running Resolve; the rows are in the project's verification log. `REPORTED` is a third-party report that nobody here has measured. `INFERRED` is read from code and not run. Where a claim has no tag it is a statement about our own code.

## Supported builds

| | |
|---|---|
| Primary verified build | DaVinci Resolve **Studio 21.2.1** (the scripting API reports `21.2.1.7`). `LIVE 21.2.1.7` |
| Older builds | Supported through version gates. A tool that needs a newer method returns "needs Resolve >= X" instead of a `NoneType` error. The floor is stated in each tool's description and, where the ledger has one, in the Floor column of [`MCP_TOOLS.md`](MCP_TOOLS.md). |
| Builds measured here | 21.0.0b.20 (read-only, early work) and 21.2.1.7. Their method lists are in `src/cutmaster_ai/ledger/surfaces/`. Every other build in this page rests on Blackmagic's changelog (`DOC 21.2.1`), not on a measurement. |
| Newer builds | Not tested. A method Blackmagic adds later is unknown to the ledger and reports `unknown`, not `available`. |

Projects saved in Resolve 21.1 or later do not open in 20.3 (`REPORTED`). Take that into account before upgrading a machine that other people share.

Floors live in one place, `src/cutmaster_ai/ledger/floors.py`, seeded from Blackmagic's changelog. The measured traps, with the build each was seen on, are in [`api-limitations.md`](api-limitations.md), a generated file. This page does not copy them.

## Studio is required

CutMaster AI needs **DaVinci Resolve Studio**.

- Blackmagic's manual puts the scripting preference under Preferences > System > General and marks it "Resolve Studio only". `DOC 21.2.1`
- External scripting has been Studio-only for a long time, and `REPORTED` for 21.1 is that Python scripting inside Resolve became Studio-only too. Blackmagic's scripting README does not say either half in so many words, and it also calls the API "a common superset for both the Free and Studio versions" with some calls returning False when they need a Studio function.
- The free edition has not been tested here. The server refuses to connect when the product name says it is not Studio (`StudioRequired`).

So the position is: Studio required, free edition untested. If you try it on the free edition, please tell us what happened.

## Turn scripting on: External scripting = Local

In Resolve, open Preferences > System > General and set **External scripting** to **Local**. `DOC 21.2.1` (the manual labels it "External Scripting Using"; the README says "External scripting").

| Value | What it allows (`DOC 21.2.1`) |
|---|---|
| None | Only scripting in the Console window. CutMaster AI cannot connect. |
| Local | External scripts and applications on the same computer can control Resolve. This is the setting to use. |
| Network | The same, from other computers. Resolve listens on port 1144. Not needed for a local server and not recommended for it. |

The same panel has "Automatic scripted actions". It governs scripts embedded in projects, not an MCP server. Leave it at Blackmagic's recommended "Allow safe".

Run `cutmaster-ai doctor` for a read-only check of the setup: Python version and architecture, the scripting library and module, whether Resolve is running, the External scripting preference, your MCP client configuration, and ffmpeg. It does not launch or change anything.

### Python

- Blackmagic: external scripts need Python 3.6 or higher, 64-bit. Resolve 21.1 and later also ships its own Python 3.14 (`ResolvePython`; no `pip`, no TK or IDLE) for scripts that run inside or beside Resolve. `DOC 21.2.1`
- CutMaster AI needs Python 3.11 or higher (`pyproject.toml`). Blackmagic documents no upper bound. Which interpreters load the scripting library on 21.2.1 is measured by `scripts/probe_resolve_surface.py --python-matrix`.
- If the library is not found, the manual fallback is three environment variables, `RESOLVE_SCRIPT_API`, `RESOLVE_SCRIPT_LIB` and `PYTHONPATH`. The paths are in Blackmagic's scripting README ("External Interpreters"); CutMaster AI's search normally finds them first.

## What each Resolve build gives you

Read this as "the lowest build that has it". Every row is `DOC 21.2.1` (Blackmagic's changelog) unless the [verification log](#how-this-page-is-checked) holds a measured row for it. The Resolve methods named are ledger symbols, and the check below fails if a floor here disagrees with `ledger/floors.py` or a tool named here is not registered. A tool a build row does not list may still use these methods; this lists the ones that wrap them directly.

| Build | What you get | CutMaster AI tools | Resolve methods (ledger) |
|---|---|---|---|
| 20.0 | Link a clip to its full-resolution media, replace a clip and keep its sub-clip, watch a growing file | `cutmaster_link_full_resolution_media`, `cutmaster_replace_clip_preserve_sub_clip`, `cutmaster_monitor_growing_file` | `MediaPoolItem.LinkFullResolutionMedia`, `MediaPoolItem.ReplaceClipPreserveSubClip`, `MediaPoolItem.MonitorGrowingFile` |
| 20.1 | Voice isolation by track, and the state of a clip | `cutmaster_voice_isolation`, `cutmaster_get_voice_isolation_state`, `cutmaster_get_item_voice_isolation_state` | `Timeline.GetVoiceIsolationState`, `Timeline.SetVoiceIsolationState`, `TimelineItem.GetVoiceIsolationState` |
| 20.2 | Rename a clip or timeline item; reset node colours; the render settings `ExportSubtitle` and `SubtitleFormat` | `cutmaster_rename_clip`, `cutmaster_set_item_name`, `cutmaster_reset_node_colors` | `MediaPoolItem.SetName`, `TimelineItem.SetName`, `TimelineItem.ResetAllNodeColors` |
| 20.2.2 | Fairlight presets; a project created with a media location | `cutmaster_get_fairlight_presets`, `cutmaster_apply_fairlight_preset` | `Resolve.GetFairlightPresets`, `Project.ApplyFairlightPresetToCurrentTimeline`, `ProjectManager.CreateProject(mediaLocationPath)` |
| 21.0 | Speaker detection when transcribing, audio classification, motion blur removal, Intellisearch and slate analysis, speech generation | `cutmaster_classify_audio`, `cutmaster_clear_audio_classification`, `cutmaster_remove_motion_blur`, `cutmaster_analyze_intellisearch`, `cutmaster_analyze_slate`, `cutmaster_generate_speech` | `MediaPoolItem.TranscribeAudio(useSpeakerDetection)`, `MediaPoolItem.PerformAudioClassification`, `MediaPoolItem.RemoveMotionBlur`, `MediaPoolItem.AnalyzeForIntellisearch`, `MediaPoolItem.AnalyzeForSlate`, `Project.GenerateSpeech` |
| 21.0.4 | Selected clips on the timeline; render settings for handles, full extents and data burn; project attributes of the current folder; burn-in and layout preset lists | `cutmaster_get_selected_timeline_items`, `cutmaster_list_project_attributes`, `cutmaster_list_burn_in_presets`, `cutmaster_delete_burn_in_preset`, `cutmaster_list_layout_presets` | `Timeline.GetSelectedClips`, `Project.SetRenderSettings(handles)`, `ProjectManager.GetProjectAttributesInCurrentFolder`, `Resolve.GetBurnInPresetList`, `Resolve.DeleteBurnInPreset`, `Resolve.GetLayoutPresetList` |
| 21.1 | Multicam clips and auto-align, transitions, fades and speed on an item, output blanking, audio normalisation, audio channel mapping, reading a clip's transcript, audio render codecs and formats, project settings presets, updating a render preset, DCTL validation and encryption by Resolve itself. Python scripting is Studio-only from this build (`REPORTED`). Blackmagic's own MCP server and a built-in Python 3.14 arrive (see below) | `cutmaster_create_multicam_clip`, `cutmaster_flatten_multicam`, `cutmaster_auto_align_clips`, `cutmaster_add_transition`, `cutmaster_set_item_fades`, `cutmaster_set_speed`, `cutmaster_set_output_blanking`, `cutmaster_normalize_audio_level`, `cutmaster_set_source_audio_channel_mapping`, `cutmaster_get_clip_transcription`, `cutmaster_get_audio_render_codecs`, `cutmaster_list_project_presets`, `cutmaster_update_render_preset`, `cutmaster_validate_dctl_native`, `cutmaster_encrypt_dctl` | `MediaPool.CreateMulticamClip`, `TimelineItem.FlattenMulticam`, `Timeline.AutoAlignClips`, `TimelineItem.AddTransition`, `TimelineItem.SetFades`, `TimelineItem.SetSpeed`, `Timeline.SetOutputBlanking`, `Timeline.NormalizeAudioLevel`, `TimelineItem.SetSourceAudioChannelMapping`, `MediaPoolItem.GetTranscription`, `Project.GetAudioRenderCodecs`, `Project.GetProjectSettingsPresetList`, `Project.UpdateRenderPreset`, `Resolve.ValidateDCTL`, `Resolve.EncryptDCTL` |
| 21.1.1 | Transcription, subtitles from audio, scene-cut detection, Smart Reframe, slate analysis and Quick Export return before the work is done; each has a status call to poll. Grade application can target node layers | `cutmaster_get_timeline_ai_job_status`, `cutmaster_quick_export_status`, `cutmaster_apply_grade_from_drx` | `Project.GetTranscribeAudioStatus`, `Project.GetCreateSubtitlesFromAudioStatus`, `Project.GetDetectSceneCutsStatus`, `Project.GetSmartReframeStatus`, `Project.GetAnalyzeForSlateStatus`, `Project.GetRenderWithQuickExportStatus`, `Graph.ApplyGradeFromDRX(nodeLayers)` |
| 21.1.2 | Single-frame export without the Gallery; trim and move clips; native gap deletion and silence removal; node labels and colours; effects on a clip; copy attributes between clips; write a transcript back to a clip | `cutmaster_export_clip_frame`, `cutmaster_capture_frame`, `cutmaster_set_item_left_offset`, `cutmaster_set_item_position`, `cutmaster_move_timeline_items`, `cutmaster_delete_gaps`, `cutmaster_ripple_delete_silence`, `cutmaster_analyze_audio_levels`, `cutmaster_set_node_label`, `cutmaster_set_node_color`, `cutmaster_add_effect`, `cutmaster_get_effects`, `cutmaster_delete_effects`, `cutmaster_copy_item_attributes`, `cutmaster_set_clip_transcription` | `Timeline.ExportFrame`, `TimelineItem.SetLeftOffset`, `TimelineItem.SetPosition`, `Timeline.MoveItems`, `Timeline.DeleteGaps`, `TimelineItem.RippleDeleteSilence`, `TimelineItem.AnalyzeAudioLevels`, `Graph.SetNodeLabel`, `Graph.SetNodeColor`, `Resolve.GetEffectsList`, `TimelineItem.AddEffect`, `TimelineItem.GetEffects`, `TimelineItem.DeleteEffects`, `TimelineItem.CopyAttributes`, `MediaPoolItem.SetTranscription` |
| 21.2 | Thumbnail contact sheets made by Resolve; CDL readback; Auto Color; Extras package management; node enabled state | `cutmaster_export_clip_thumbnails`, `cutmaster_contact_sheet`, `cutmaster_get_cdl`, `cutmaster_apply_auto_color`, `cutmaster_get_auto_color`, `cutmaster_clear_auto_color`, `cutmaster_list_extras_packages`, `cutmaster_install_extras_package`, `cutmaster_uninstall_extras_package` | `Timeline.ExportThumbnails`, `TimelineItem.ExportThumbnails`, `MediaPoolItem.ExportThumbnails`, `TimelineItem.GetCDL`, `TimelineItem.ApplyAutoColor`, `TimelineItem.GetAutoColorEnabled`, `TimelineItem.ClearAutoColor`, `Resolve.GetExtrasPackages`, `Resolve.InstallExtrasPackage`, `Resolve.UninstallExtrasPackage`, `Graph.GetNodeEnabled` |
| 21.2.1 | Project library names for the database calls; trims by start and end for Fusion comps, generators and adjustment clips; lookup of a timeline by unique id; rename of a bin; decompose a compound clip in place; remote render workstations; timeline import can leave project settings alone; the render settings `RenderAtSourceResolution`, `DisableSizingAndBlankingOutput` and `FlatPass` | `cutmaster_set_item_start`, `cutmaster_set_item_end`, `cutmaster_rename_bin`, `cutmaster_decompose_compound_clip`, `cutmaster_list_render_workstations`, `cutmaster_set_render_job_workstation`, `cutmaster_list_databases`, `cutmaster_get_current_database` | `TimelineItem.SetStart`, `TimelineItem.SetEnd`, `Folder.SetName`, `TimelineItem.DecomposeInPlace`, `Project.GetRemoteRenderingWorkstations`, `Project.SetRenderJobRemoteWorkstation`, `ProjectManager.GetProjectLibraryList`, `ProjectManager.GetCurrentProjectLibrary`, `Project.GetTimelineFromUniqueId`, `MediaPool.ImportTimelineFromFile(setProjectSettings)` |
| Every build | Nothing in the API does these, so no tool can: create a node (`Graph.AddNode`), read or write Edit-page keyframes (`TimelineItem.AddKeyframe`, `TimelineItem.GetKeyframes`), read render settings from the project (`Project.GetRenderSettings`; CutMaster AI reads them back from a queued job instead), apply a grade file to a whole timeline (`Timeline.ApplyGradeFromDRX`; only the node graph has it). `DOC 21.2.1` | none | `Graph.AddNode`, `TimelineItem.AddKeyframe`, `TimelineItem.GetKeyframes`, `Project.GetRenderSettings`, `Timeline.ApplyGradeFromDRX` |
| Not covered | The Photo page. CutMaster AI wraps the scripting API for the Media, Cut, Edit, Fusion, Color, Fairlight and Deliver pages only. | none | none |

Three more things change with the build and are easy to miss:

- **Captions from the cut pipeline.** The pipeline always writes an SRT file. On Resolve 21 and later (or when the version cannot be read) it does **not** import the SRT onto a subtitle track, because appending a subtitle clip aborted the Resolve process on 21.0.3.7 and 21.1.2.10 (`REPORTED` by upstream; the same call is not run here until a safe route is known). The run result says `gated: true` and gives the SRT path. Below 21 the track is created. `cutmaster_create_subtitles_from_audio` is a different path (Resolve's own `CreateSubtitlesFromAudio`) and only starts the job on 21.1.1 and later.
- **Deprecated calling forms.** Resolve 21.2.1 lists `GetSetting`, `SetSetting`, `GetProperty`, `SetProperty`, the single-key `GetClipProperty` and `SetMetadata`, and the bare-list forms of `AppendToTimeline`, `CreateTimelineFromClips` and `ImportMedia` as deprecated. They still work. CutMaster AI calls the canonical form first and the old one only when the new one is missing (`src/cutmaster_ai/compat.py`), so older builds keep working.
- **Render jobs are addressed by id string.** Index-based `StartRendering`, `DeleteRenderJobByIndex` and `GetRenderJobStatus(idx)` are no longer supported. `DOC 21.2.1`

### How this page is checked

`tests/test_resolve_compat_doc.py` reads the table above and fails when a build is not one Blackmagic's changelog dates, when a ledger symbol sits under a build that is not its floor in `ledger/floors.py` (or, in the "Every build" row, is not marked absent), or when a tool named is not registered. The verification log for the v7 work is kept outside the repository; the measured traps it holds are exported to [`api-limitations.md`](api-limitations.md).

## Blackmagic's built-in server

Resolve Studio 21.1 and later ships its own MCP server. This section records what is in the 21.2.1 bundle. Nothing here was run: it comes from reading the files on disk and the manual. Tag: `DOC 21.2.1`, except where it says `INFERRED`.

**What it is.** The manual (chapter "Workflow Integrations", "Using DaVinci Resolve with AI Assistants", page 4318) says Resolve Studio integrates with AI assistants such as Claude Desktop and Claude Code, and to set up you choose **File > Setup AI Assistants** and wait for the confirmation; the assistant may need a restart. The manual's note: "Any scripts created by the AI assistant share the same access permissions to disk, network and other resources as the AI assistant."

**Where it is.** `/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Applications/ResolveMCP`, a universal (x86_64 and arm64) executable that carries a zipped Python package, `resolve_mcp_server`, and a copy of Blackmagic's API stubs and documentation. It starts through `ResolvePython` (the built-in Python 3.14) and reads two environment variables, `BMD_RESOLVE_PYTHON_PATH` and `BMD_RESOLVE_APP_PATH`. The command line accepts `--test`, `--dump-tools` and `--pretty`.

**Transport and handshake.** A local stdio process: one JSON-RPC message per line on standard input and output. It answers `initialize` (protocol version `2024-11-05`, server name `davinci_resolve`, capabilities tools, resources and logging), `ping`, `tools/list`, `tools/call` and `resources/list` (always empty). Its handshake instructions tell the model to prefer a documented skill over working out a workflow from the API stubs.

**Tools in the bundle's source (19).** A name list read from the source files, not from a live `tools/list`; descriptions that are built at start-up could differ in wording.

| Tool | What it does | Annotations as shipped |
|---|---|---|
| `launch_resolve` | Starts Resolve and waits up to 60 seconds | read-only |
| `get_resolve_status` | Says whether Resolve is running and which version | read-only |
| `get_whats_new` | Returns Resolve changelog entries after a version or date | read-only |
| `run_script` | Runs a Python script against the scripting API in a sandbox that blocks filesystem, network and process access; `resolve` and `project` are pre-set; default timeout 15 s, maximum 600 s | destructive |
| `run_script_unsafe` | Runs a Python script with full system access (filesystem, network, subprocess) | destructive, open-world |
| `get_scripting_api`, `search_scripting_api` | Return or search Blackmagic's API stubs (Resolve, Fusion, UI Manager) | read-only |
| `get_docs` | Returns developer documentation, including skills | read-only |
| `describe_timeline`, `describe_grade` | Read the edit or a grade of the current timeline | read-only |
| `get_image`, `get_thumbnails` | Return rendered frames of a timeline, clip or photo | read-only |
| `list_luts`, `read_dctl` | List and read LUT and DCTL files | read-only |
| `write_dctl`, `generate_lut` | Write a DCTL file or a LUT file | not read-only, not marked destructive |
| `delete_lut_file` | Delete a LUT or DCTL file from its own folder | destructive |
| `list_extras_packages` | List Extras packages | read-only |
| `install_extras_package` | Download Extras packages from Blackmagic | not read-only, open-world |

Two details worth knowing: `launch_resolve` is annotated read-only although it starts an application, and a script run by either `run_script` tool can call `describe_grade` and `describe_timeline` through `mcp_tool()`.

**Tools that run code:** `run_script` (sandboxed, by its own description) and `run_script_unsafe` (not sandboxed). `write_dctl` writes GPU code that Resolve compiles. CutMaster AI's code-execution switch does not affect this server; see "Running both" below.

**Does it need External scripting = Local?** It connects with `scriptapp('Resolve')`, the same call an external script uses, and tells the model to call `launch_resolve` when that fails. So the preference applies. `INFERRED`: not measured with the preference on None.

**How it is registered.** File > Setup AI Assistants (manual). What entry it writes into the Claude Code or Claude Desktop configuration (command, arguments, environment, server key) has not been read here. The registration step was not performed.

**What it is for.** It is a script runner with documentation lookup and a few LUT, DCTL, image and Extras helpers. It does not replace a typed, annotated tool server, and CutMaster AI does not replace it.

| Use | When |
|---|---|
| CutMaster AI | Repeatable operations: every tool is typed, annotated read-only, write or destructive, individually described, version-gated, and reads back what it wrote. The editing pipeline, delivery, QC and the Fusion, DCTL and script installs live here. |
| Blackmagic's server | One-off scripts, looking up the scripting API, and its image and LUT helpers. |

### Running both

Both can be registered at the same time: File > Setup AI Assistants adds Blackmagic's, and `claude mcp add` or the plugin adds ours.

- **Same scripting backend, no shared lock.** Both servers call Resolve's scripting bridge, which handles one call at a time. CutMaster AI serialises its own processes (`resolve_gate.py`); it cannot serialise Blackmagic's. Do not let two agents write at the same moment.
- **Check the configuration afterwards.** The menu item and `claude mcp add` can write into the same client configuration. List the servers (`claude mcp list`) and confirm both keys are there.
- **Port clash (`REPORTED`).** A clash in the range Fusion's scripting uses (Obsidian and a Dante driver were named) made the built-in server say Resolve is not running. Not measured here.
- **Code execution is not one switch.** `CUTMASTER_DISABLE_CODE_EXECUTION=1` turns off CutMaster AI's code tools only. Blackmagic's `run_script_unsafe` stays available unless you remove that server or deny it in the client's permissions. The Claude Code plugin's guard hook asks before running our code tools; it does not cover Blackmagic's server today.
- **Coexistence has not been measured.** Nobody has yet run both servers against one Resolve and recorded the result.

## Installing a script for the Workspace > Scripts menu

This is for a script a person runs from Resolve's menu. It follows Blackmagic's scripting README, "Internal Scripting" and "Script Menu and Folders" (`DOC 21.2.1`). Fuses, DCTL files and Fusion `.setting` templates install to other folders and are not covered here.

1. Put the file in a subfolder of the `Fusion/Scripts` folder:
   - macOS, all users: `/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts`
   - macOS, one user: `~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts`
   - Windows and Linux paths are in the README ("Script Menu and Folders").
2. The subfolder decides where the script shows: `Utility` in every page; `Comp` and `Tool` in the Fusion page; `Edit`, `Color` and `Deliver` in that page. Scripts under `Deliver` also appear in the render settings' start and end script lists.
3. **Restart Resolve.** It scans these folders at startup only.
4. Run it from Workspace > Scripts.

A script run from the menu or the Console already has `bmd`, `resolve` and `fusion` as globals, so it must not call `scriptapp`. A script run from outside Resolve has none of them and does call `scriptapp`.

`cutmaster_install_script` installs into the per-user folder only, never the all-users one, and it writes code Resolve will run, so it is switched off by `CUTMASTER_DISABLE_CODE_EXECUTION`. See [`PRIVACY.md`](PRIVACY.md) and [`../SECURITY.md`](../SECURITY.md).
