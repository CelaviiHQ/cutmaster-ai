### Added

- `utils/media.export_current_frame` tries `Timeline.ExportFrame` first (Resolve 21.1.2+, no playhead move) and falls back to `Project.ExportCurrentFrameAsStill`; new keyword-only `frame`, `roi`, `max_dimension` and `quality`, and the result reports `route`, `width`, `height` and `native_error`. `captured_frame()` removes the staging directory it created, also when the caller fails.
- `llm.call_text`, `llm.require_gemini`, and the `vision`, `color_assist` and `critique` agents (override with `CUTMASTER_VISION_MODEL`, `CUTMASTER_COLOR_ASSIST_MODEL`, `CUTMASTER_CRITIQUE_MODEL`).
- Every Gemini-backed result carries `data_sent` (destination, image count, model), and each tool's description says what leaves the machine.
- `cutmaster_color_assist`, `cutmaster_match_to_reference`, `cutmaster_timeline_critique`, `cutmaster_suggest_markers`, `cutmaster_visual_continuity_check`: a `timeline` argument (critique tools) and `target_item` in the colour results. `cutmaster_transcribe_timeline`: `timeline_id`.

### Changed

- Frame grabs no longer use `GrabStill` + `ExportStills` (they failed unless the Gallery panel was open) and leave nothing in the Gallery. A frame that cannot be exported is an error, not a returned `{"error": ...}`.
- The vision, colour and critique tools use `gemini-3.1-flash-lite` through `llm.py` instead of a hard-coded `gemini-2.0-flash`; the model call runs outside the Resolve gate.
- `cutmaster_color_assist` and `cutmaster_match_to_reference` with `apply=True` write to the clip under the playhead (the clip the frame came from) instead of item 0 on V1, unless `track_index`/`item_index` are given; a gap under the playhead refuses before any model call. The CDL comes back as a validated structured answer (values beyond the hard limits are rejected and re-asked, never clamped) and is applied to a node that exists, with a `GetCDL` readback on 21.2+.
- Reference images for `cutmaster_compare_frames` and `cutmaster_match_to_reference` must be regular image files (jpg, png, tif, webp) up to 20 MB; the MIME type follows the extension.
- Critique tools send and return frames relative to the timeline start (frame 0 is the first frame), the space `cutmaster_add_timeline_marker` takes; transitions are listed apart from clips. `cutmaster_suggest_markers` lists suggestions it cannot use under `rejected` instead of returning an empty list for an answer it could not parse.
- The missing-key message of the vision tools names the key-free alternatives.

### Fixed

- `cutmaster_suggest_markers` suggested frames an hour late on a 01:00:00:00 timeline (absolute clip frames against relative marker frames).
- SRT and VTT timestamps such as `00:00:01,1000` (a fraction of 0.9995 s or more) now carry into the next second.
- `cutmaster_visual_continuity_check` said it exported frames and made one call per cut; it is structure-only and says so.
- A model failure left the exported frame behind in the shared output folder.
- `export_current_frame`: `tif` now uses `Timeline.ExportFrame` (a 16-bit TIFF on 21.2.1.7; a region of interest with tif falls back to `ExportCurrentFrameAsStill` and an ffmpeg crop), and a frame equal to the timeline's end frame is refused (the end frame is exclusive). The result carries `timeline_id`.
- `cutmaster_color_assist` and `cutmaster_match_to_reference` with `apply=True` refuse (`TARGET_MOVED`, before the model call) when the exported frame is not from the clip they would write to, which happens when the playhead or current timeline moves between the two reads. A node the clip does not have is refused before the model call, and a refusal from the CDL write keeps the model's answer under `apply_error`.
