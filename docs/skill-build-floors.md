# Skill build floors

Some tools behave differently depending on the DaVinci Resolve build, or depend on a scripting call that no build has. A skill that names one of them must say so in the fixed wording of the last column, so a reader of the skill learns the floor without calling the tool.

`tests/test_skills.py` reads the table below: every `skills/*/SKILL.md` that names a listed tool must contain that tool's wording. Floors come from Blackmagic's 21.2.1 changelog (`DOC 21.2.1`) and from our own probes on 21.2.1.7; the full measured list of traps is [`api-limitations.md`](api-limitations.md). When the generated floor column of `MCP_TOOLS.md` ships it replaces this seed table.

A tool below its floor refuses, and the refusal says why. Quote the remediation line the error carries; do not describe a workaround that has not been verified.

Wording is one of:

- `needs Resolve X or later`: the scripting call exists from build X.
- `not available on any build`: the scripting call does not exist on any build, 21.2.1 included; the tool is deprecated or routes elsewhere.
- a short fixed phrase where the tool exists but the API call it seems to need does not.

| Tool | Depends on | Wording the skill must contain |
|---|---|---|
| `cutmaster_get_cdl` | `TimelineItem.GetCDL` | needs Resolve 21.2 or later |
| `cutmaster_set_node_label` | `Graph.SetNodeLabel` | needs Resolve 21.1.2 or later |
| `cutmaster_get_node_color` | `Graph.GetNodeColor` | needs Resolve 21.1.2 or later |
| `cutmaster_set_node_color` | `Graph.SetNodeColor` | needs Resolve 21.1.2 or later |
| `cutmaster_add_node` | `Graph.AddNode` | not available on any build |
| `cutmaster_add_group_graph_node` | `Graph.AddNode` | not available on any build |
| `cutmaster_setup_log_grade` | node creation (`Graph.AddNode`); the tree comes from a template | not available on any build |
| `cutmaster_apply_auto_color` | `TimelineItem.ApplyAutoColor` | needs Resolve 21.2 or later |
| `cutmaster_apply_grade_from_drx` | `Graph.ApplyGradeFromDRX` node-layer argument | needs Resolve 21.1.1 or later |
| `cutmaster_voice_isolation` | `Timeline.SetVoiceIsolationState` | needs Resolve 20.1 or later |
| `cutmaster_get_voice_isolation_state` | `Timeline.GetVoiceIsolationState` | needs Resolve 20.1 or later |
| `cutmaster_set_item_voice_isolation_state` | `TimelineItem.SetVoiceIsolationState` | needs Resolve 20.1 or later |
| `cutmaster_export_current_frame` | `ExportFrame` (Gallery-free route) | needs Resolve 21.1.2 or later |
| `cutmaster_capture_frame` | `ExportFrame` | needs Resolve 21.1.2 or later |
| `cutmaster_contact_sheet` | `ExportThumbnails` (native labelled grid; ffmpeg tiles below) | needs Resolve 21.2 or later |
| `cutmaster_review_cuts` | `ExportThumbnails` (native labelled grid; ffmpeg tiles below) | needs Resolve 21.2 or later |
| `cutmaster_visual_continuity_check` | `ExportThumbnails` (native labelled grid; ffmpeg tiles below) | needs Resolve 21.2 or later |
| `cutmaster_export_clip_thumbnails` | `MediaPoolItem.ExportThumbnails` | needs Resolve 21.2 or later |
| `cutmaster_transcribe_clip` | `TranscribeAudio` is non-blocking; status getter | needs Resolve 21.1.1 or later |
| `cutmaster_transcribe_folder` | `TranscribeAudio` is non-blocking; status getter | needs Resolve 21.1.1 or later |
| `cutmaster_create_subtitles_from_audio` | `CreateSubtitlesFromAudio` is non-blocking; status getter | needs Resolve 21.1.1 or later |
| `cutmaster_detect_scene_cuts` | `DetectSceneCuts` is non-blocking; status getter | needs Resolve 21.1.1 or later |
| `cutmaster_smart_reframe` | `SmartReframe` is non-blocking; status getter | needs Resolve 21.1.1 or later |
| `cutmaster_get_timeline_ai_job_status` | status getters | needs Resolve 21.1.1 or later |
| `cutmaster_quick_export` | `RenderWithQuickExport` is non-blocking; status getter | needs Resolve 21.1.1 or later |
| `cutmaster_quick_export_status` | `GetRenderWithQuickExportStatus` | needs Resolve 21.1.1 or later |
| `cutmaster_analyze_slate` | `AnalyzeForSlate` and the Extras pack | needs Resolve 21.0 or later |
| `cutmaster_analyze_intellisearch` | `AnalyzeForIntellisearch` and the Extras pack | needs Resolve 21.0 or later |
| `cutmaster_classify_audio` | `PerformAudioClassification` | needs Resolve 21.0 or later |
| `cutmaster_clear_audio_classification` | `ClearAudioClassification` | needs Resolve 21.0 or later |
| `cutmaster_remove_motion_blur` | `RemoveMotionBlur` | needs Resolve 21.0 or later |
| `cutmaster_generate_speech` | `Project.GenerateSpeech` and the Extras pack | needs Resolve 21.0 or later |
| `cutmaster_get_clip_transcription` | `MediaPoolItem.GetTranscription` | needs Resolve 21.1 or later |
| `cutmaster_set_clip_transcription` | `MediaPoolItem.SetTranscription` | needs Resolve 21.1.2 or later |
| `cutmaster_list_extras_packages` | `Resolve.GetExtrasPackages` | needs Resolve 21.2 or later |
| `cutmaster_install_extras_package` | `Resolve.InstallExtrasPackage` | needs Resolve 21.2 or later |
| `cutmaster_delete_gaps` | `Timeline.DeleteGaps` | needs Resolve 21.1.2 or later |
| `cutmaster_ripple_delete_silence` | `TimelineItem.RippleDeleteSilence` | needs Resolve 21.1.2 or later |
| `cutmaster_analyze_audio_levels` | `TimelineItem.AnalyzeAudioLevels` | needs Resolve 21.1.2 or later |
| `cutmaster_normalize_audio_level` | `Timeline.NormalizeAudioLevel` | needs Resolve 21.1 or later |
| `cutmaster_get_normalize_audio_modes` | `Timeline.GetNormalizeAudioModes` | needs Resolve 21.1 or later |
| `cutmaster_set_audio_clip_level` | native audio properties on the item | needs Resolve 21.1 or later |
| `cutmaster_get_audio_render_codecs` | `GetAudioRenderCodecs` | needs Resolve 21.1 or later |
| `cutmaster_get_audio_render_formats` | `GetAudioRenderFormats` | needs Resolve 21.1 or later |
| `cutmaster_get_fairlight_presets` | `Resolve.GetFairlightPresets` | needs Resolve 20.2.2 or later |
| `cutmaster_apply_fairlight_preset` | `Project.ApplyFairlightPresetToCurrentTimeline` | needs Resolve 20.2.2 or later |
| `cutmaster_set_item_start` | `TimelineItem.SetStart` (the offset calls fail for Fusion comps, generators and adjustment clips) | needs Resolve 21.2.1 or later |
| `cutmaster_set_item_end` | `TimelineItem.SetEnd` (same) | needs Resolve 21.2.1 or later |
| `cutmaster_conform_timeline` | `ImportTimelineFromFile` option `setProjectSettings` | needs Resolve 21.2.1 or later |
| `cutmaster_import_timeline_file` | `ImportTimelineFromFile` option `setProjectSettings` | needs Resolve 21.2.1 or later |
| `cutmaster_get_render_settings` | `Project.GetRenderSettings` does not exist; read back from a queued job | read back from a queued job |

## Not in the table on purpose

- A scripted MP4 or H.264 render has stalled in Resolve's background helper on the test Mac, and a scripted colour-science write freezes Resolve once the Fusion page has loaded. These are measured traps, not floors; the skills that name the tools carry them in their traps tables, and [`api-limitations.md`](api-limitations.md) has the evidence.
- Floors for tools no skill names. `cutmaster_describe_tool` and `cutmaster_check_version_support` answer for any tool on the connected build.
