# Privacy: what leaves your machine

CutMaster AI runs on your computer and talks to DaVinci Resolve through its local scripting interface. It makes no network request on its own unless you give it a key for a cloud service and use a feature that needs it. This page lists every place it can send data, what is sent, what is stored on disk, and which tools can run code.

Everything below was read from the source in `src/cutmaster_ai/`. The check: every HTTP client in the package is `httpx` in `cutmaster/stt/deepgram.py` and the `google-genai` client created in `config.py`; no other module opens a network connection (searched for `httpx`, `requests`, `urllib`, `socket`, `genai`, `anthropic`, `deepgram`, `webbrowser`, `curl`). The wording of a tool's own result (`data_sent`) is set by the code named in each row.

## Where data can go

| Destination | Used for | What is sent | Needs |
|---|---|---|---|
| Deepgram, `https://api.deepgram.com/v1/listen` | Speech to text | The audio of the timeline or clip as a WAV file, in the request body, with query parameters `model` (default `nova-3`), `language` (default `en`), `punctuate`, `smart_format`, `diarize` and `filler_words=true`, and your key in the `Authorization` header (`cutmaster/stt/deepgram.py`) | `DEEPGRAM_API_KEY` |
| Google Gemini API (`google-genai`) | Speech to text, the editing pipeline's model calls, and the vision, colour and critique tools | Depends on the feature, see the next table | `GEMINI_API_KEY` |
| Hugging Face, `https://huggingface.co` | `cutmaster_segment_object` loads the SAM 2.1 weights | Nothing from your project. The `transformers` library downloads the model files (`facebook/sam2.1-hiera-<size>`) once, on the first run, into the Hugging Face cache (or `CUTMASTER_MODEL_CACHE`); later runs use the cache (set `HF_HUB_OFFLINE=1` to forbid any check). The tool is marked open-world for that reason (`safety/classes.py`). The frames you segment never leave the machine | `pip install 'cutmaster-ai[sam]'` |
| Hugging Face, `https://huggingface.co` | `cutmaster_estimate_depth` loads the Depth Anything V2 weights (Small by default) | Nothing from your project. The `transformers` library downloads the model files (`depth-anything/Depth-Anything-V2-Small-hf`) once, on the first run, into the Hugging Face cache (or `CUTMASTER_MODEL_CACHE`); later runs use the cache (set `HF_HUB_OFFLINE=1` to forbid any check). The tool is marked open-world for that reason (`safety/classes.py`). The frames you estimate never leave the machine | `pip install 'cutmaster-ai[depth]'` |
| Hugging Face, `https://huggingface.co` | `cutmaster_segment_object` loads a detector when an object is given as `text` | Nothing from your project. The `transformers` library downloads the detector's model files (`google/owlv2-base-patch16-ensemble` by default, or `IDEA-Research/grounding-dino-tiny` or `-base`, or the id you pass as `detector`) once, on the first run, into the Hugging Face cache (or `CUTMASTER_MODEL_CACHE`); later runs use the cache (set `HF_HUB_OFFLINE=1` to forbid any check). The frames you detect on never leave the machine | `pip install 'cutmaster-ai[sam]'` |
| Hugging Face, `https://huggingface.co` | `cutmaster_cutout_subject` loads the BiRefNet ONNX weights (`onnx-community/BiRefNet-ONNX`, about 1 GB, or `onnx-community/BiRefNet_lite-ONNX` with `model="lite"`) | Nothing from your project. `huggingface-hub` downloads the model file once, on the first run, into the Hugging Face cache (or `CUTMASTER_MODEL_CACHE`), at a pinned revision; later runs use the cache (set `HF_HUB_OFFLINE=1` to forbid any check). No code from the model repository is run (`trust_remote_code` is not used). The tool is marked open-world for that reason (`safety/classes.py`). The frames you cut out never leave the machine | `pip install 'cutmaster-ai[cutout]'` |
| Hugging Face, `https://huggingface.co` | `cutmaster_index_clips` loads the SigLIP 2 embedding weights (`google/siglip2-base-patch16-224` by default) and, with `caption=true`, the Florence-2 caption weights (`florence-community/Florence-2-base-ft`) | Nothing from your project. The `transformers` library downloads the model files once, on the first run, into the Hugging Face cache (or `CUTMASTER_MODEL_CACHE`); later runs use the cache (set `HF_HUB_OFFLINE=1` to forbid any check). The tool is marked open-world for that reason (`safety/classes.py`). The frames you index and the sentences you search with never leave the machine: sampled frames, embeddings and captions are written to a local cache folder (`~/Library/Caches/cutmaster-ai/visual-index` on macOS, or `CUTMASTER_INDEX_DIR`); delete the folder to forget them (entries of files that changed, moved or were deleted are not pruned). `cutmaster_search_clips` with `content=true` and `cutmaster_find_duplicate_takes` read that cache and make no request: a search loads the model from the local cache only (`local_files_only`) and says to run `cutmaster_index_clips` when the weights are not there | `pip install 'cutmaster-ai[search]'` |
| Blackmagic Design | `cutmaster_install_extras_package` asks Resolve to download Extras packages | Nothing from us. Resolve itself makes the download; the tool is marked open-world for that reason (`safety/classes.py`) | Resolve Studio 21.2 or later |

Nothing else. In particular:

- **No Anthropic request from this package.** The `[panel]` extra installs the `anthropic` Python package, but no module under `src/` imports it. (Your AI client sends your conversation, including the text a tool returns, to its own model provider; that is between you and the client and is not something this package controls. A tool result such as a transcript digest becomes part of that conversation.)
- **No analytics, crash reporting or usage tracking.** Nothing is sent to us or to anyone to say you used the software. The word "telemetry" in [`TELEMETRY.md`](TELEMETRY.md) means local structured log lines, written through Python logging. This package adds no file handler for them; they go to standard error (or wherever your client or log setup sends them).
- **No update checks, and no model downloads from our own code.** ffmpeg, ffprobe and any speech model are installed by you. The one exception is the optional `[sam]`, `[depth]`, `[cutout]` and `[search]` extras: the Hugging Face library they install fetches the SAM 2.1 (and, for `text` objects, the OWLv2 or Grounding DINO detector), Depth Anything V2 Small, BiRefNet ONNX, or SigLIP 2 and Florence-2 weights on first use (see the table above).
- **Shot-cut detection is local and downloads nothing.** `cutmaster_find_shot_cuts` (optional `[shots]` extra) runs TransNetV2 on this machine; its weights come inside the `transnetv2-pytorch` wheel, so there is no first-use download. It reads the media file, sends nothing, and writes nothing.
- **Beat detection is local and downloads nothing.** `cutmaster_detect_beats` and `cutmaster_mark_beats` (optional `[beats]` extra) run librosa on the audio ffmpeg decodes on this machine; there are no model weights.
- **The panel is local.** It listens on `127.0.0.1` by default and its page loads nothing from the internet (the built panel bundle contains no external URL other than XML namespaces and a React documentation link in an error message; see `SECURITY.md` for its token).

## What each Gemini feature sends

All calls go through `intelligence/llm.py` (or `config.get_gemini_client`) and use `gemini-3.1-flash-lite` unless you set `CUTMASTER_<AGENT>_MODEL`; the look-reference tool uses an image-output model. Every Gemini-backed tool result carries a `data_sent` object (destination, number of images, model), and each tool's description says what leaves the machine.

| Feature | Tools and code | What is sent to Google |
|---|---|---|
| Speech to text with Gemini | `cutmaster/stt/gemini.py`; chosen when `CUTMASTER_STT_PROVIDER=gemini`, or by default when no `DEEPGRAM_API_KEY` is set | The audio file, uploaded with the Gemini Files API. This code does not delete the uploaded file; how long Google keeps it is not measured here |
| Frame analysis | `cutmaster_analyze_frame`, `cutmaster_describe_shot`, `cutmaster_ocr_frame`, `cutmaster_compare_frames` | One frame (two for compare) and your prompt |
| Colour | `cutmaster_color_assist`, `cutmaster_match_to_reference` | The frame under the playhead, plus a reference image for match (a file you name; checked to be an image of 20 MB or less) |
| Look reference | `cutmaster_generate_look_reference` | One frame, to Google's image model |
| Critique | `cutmaster_timeline_critique`, `cutmaster_suggest_markers` | Clip names, durations and marker notes (text, no images). `cutmaster_visual_continuity_check` sends contact sheets of the frames either side of each cut, one image per group of cuts |
| The cut pipeline (panel, Studio) | `cutmaster/core/director.py`, `analysis/marker_agent.py`, `analysis/themes.py`, `analysis/auto_detect`, `stt/reconcile.py`, `intelligence/story_critic.py` | The transcript text (your words), with timings and speaker labels, and your settings |
| Shot tagging and boundary checks | `analysis/shot_tagger.py`, `analysis/boundary_validator.py` (panel pipeline) | Up to 20 frames per call, sampled from your clips |

These send nothing off the machine: `cutmaster_capture_frame`, `cutmaster_contact_sheet`, `cutmaster_review_cuts`, and the cut-from-chat tools `cutmaster_cut_digest`, `cutmaster_cut_validate_plan`, `cutmaster_cut_review`, `cutmaster_cut_build` (they do the deterministic work and let your chat model do the thinking). `cutmaster_cut_prepare` sends the dialogue audio to Deepgram and tells you the estimated cost first.

Cost and spending controls: every model and speech call is metered. `CUTMASTER_AI_TOKEN_BUDGET` and `CUTMASTER_VISION_MAX_IMAGES_PER_CALL` refuse a call before it is made, and `CUTMASTER_VISION_MAX_WIDTH` shrinks a frame before it is sent. Estimates are estimates, never a bill.

Keys are optional. With no key, the tools that need one say so and the rest work. You can supply a key in the environment, in a `.env` file (loaded by `python-dotenv`), or, in the Claude Code plugin, through the plugin's user configuration.

## What is stored on your machine

All of it is under your home folder, readable by you. Nothing here is uploaded.

| What | Where | Holds |
|---|---|---|
| Runs | `~/.cutmaster/cutmaster/<run id>.json` | The transcript, the cut plan and the execution result, with the Director's prompts in `<run id>.director_prompt*.txt` beside it. This is your own footage's words, in clear text |
| Extracted audio | `~/.cutmaster/cutmaster/audio/` | WAV files made for transcription |
| Caches | `~/.cutmaster/cutmaster/per-clip-stt/v2/`, `shot-tags/v2/`, `boundary-frames/v2/`, `audio-cues/v1/` | Per-clip transcripts, shot tags, boundary frames, audio cues; each entry records what made it (model, prompt, source file) so a changed setting is a cache miss |
| Panel state | `~/.cutmaster/panel/state.db` (`CUTMASTER_PANEL_DB` overrides) | SQLite: recent projects, custom presets, sessions, panel state, and the AI usage table below |
| AI usage table | table `ai_usage` in that database (`migrations/0002_ai_usage.sql`) | One row per model or speech call: time, date, run id, agent, provider, model, input and output tokens, frames, estimated cost, and which process made it (`panel`, `mcp` or `cli`). No prompts, no transcripts, no images |
| Panel token | `~/.cutmaster/panel/token`, mode 0600, removed when the panel exits | The bearer token for the local panel |
| Audit log | `~/Library/Logs/cutmaster-ai/audit.jsonl` on macOS, `$XDG_STATE_HOME/cutmaster-ai/audit.jsonl` or `~/.local/state/cutmaster-ai/` elsewhere (`CUTMASTER_AUDIT_LOG` overrides), mode 0600 | One line per call to a destructive tool: tool name, outcome, and its arguments with any key, token, secret, password or credential argument replaced by `[redacted]` and long values cut at 2,000 characters |
| Project snapshots | `~/Documents/cutmaster-snapshots/` | `.drp` exports made before a build or a destructive tool |
| Resolve exports | `~/Documents/resolve-exports/` (`CUTMASTER_SAFE_EXPORT_DIR` overrides) | Frames and other files Resolve exports for a tool, when a temporary folder would fail |
| Call gate | `~/Library/Caches/cutmaster-ai/resolve.lock` and a small holder file | Which process is calling Resolve: pid, tool name, start time |
| Installed code and LUTs | Resolve's user folders (Fusion Scripts, Fuses, Templates, LUTs) and `<LUT folder>/CutMaster/` | Only what you ask a tool to install |

To remove the lot, delete `~/.cutmaster/`, the audit log folder and `~/Documents/cutmaster-snapshots/`.

Source media is not modified by any tool. Edits land on a new or duplicated timeline. The one place CutMaster writes into your clips' metadata is the shot-metadata stamper in the panel pipeline, which adds keywords and a description line; it keeps your own and removes only the ones it added.

## Tools that run code

| Tool | What it runs | Switched off by `CUTMASTER_DISABLE_CODE_EXECUTION` |
|---|---|---|
| `cutmaster_execute_python` | Python you pass in, inside the server process, with the Resolve objects in scope | yes |
| `cutmaster_execute_lua` | Lua you pass in, through Resolve's `fuscript` interpreter when it is installed | yes |
| `cutmaster_install_fuse` | Writes a Fuse (Lua plugin) that Resolve's Fusion later compiles and runs | yes |
| `cutmaster_install_script` | Writes a Lua or Python script that Resolve runs from Workspace > Scripts | yes |
| `cutmaster_fusion_bulk_set_expressions`, and writes of render-script and Fusion expression inputs | Lua that Fusion evaluates | yes (a text scan, not a sandbox) |
| `cutmaster_install_dctl` and the other DCTL tools | A DCTL is GPU compute code with no operating-system access | **no**: they are not switched off |

The switch is `CUTMASTER_DISABLE_CODE_EXECUTION=1` (also `true`, `yes`, `on`), read on every call; the tools are hidden from the tool list and refuse if called anyway. A second switch, `CUTMASTER_SAFE_MODE`, takes `off` (default), `confirm` (high-risk destructive tools refuse until retried with the `confirm_token` they return) or `readonly` (every write and destructive tool is hidden). They are independent.

Defaults: code execution is **on** when you install with `pip` or `uvx`, because those users chose a maximum-control server. It is **off** in the Claude Code plugin build, which sets `CUTMASTER_DISABLE_CODE_EXECUTION=1` for the server it starts. To turn it on in the plugin, remove that setting from the server's environment.

The Claude Code plugin also installs a hook that asks you before any destructive tool and before any tool that runs or installs code, showing the first part of the code. It is a tripwire, not a sandbox ([`SECURITY.md`](../SECURITY.md)).

## Blackmagic's own server

Resolve Studio 21.1 and later can register Blackmagic's MCP server beside ours ([`RESOLVE_COMPAT.md`](RESOLVE_COMPAT.md)). It is Blackmagic's software with its own behaviour; it can run unsandboxed scripts, and the code-execution switch above does not apply to it. This page describes CutMaster AI only.
