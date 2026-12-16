# v7 Port Notes

Engineering notes for the v7 work: what changed, what was taken from upstream and what was not, and the rules a contributor needs before extending the Resolve surface. It follows [`v5-port-notes.md`](v5-port-notes.md), which still holds the v5 cookbook (version gating, Studio gating, the verify-first method).

The plan itself (principles, per-lane step lists, the 21.2.1 ground truth and the live verification log) is in `Implementation/cutmaster_ai/v7/`. That folder is gitignored, so it exists only in maintainers' checkouts. The user-visible changes, release by release, are in `CHANGELOG.md`, assembled from the fragments under `changelog.d/` (one per lane and topic).

## 1. Upstream and the pin

| | |
|---|---|
| Upstream | [samuelgursky/davinci-resolve-mcp](https://github.com/samuelgursky/davinci-resolve-mcp), MIT |
| v5 port (CutMaster 0.6.0) | upstream v2.24.0 (2026-05-26) |
| v7 reference | upstream **v5.14.48**, commit `0528504f5485e58dfa662418e13b2099172cf086` (2026-12-12), recorded in `scripts/UPSTREAM_PIN` |
| Resolve target | Resolve Studio **21.2.1** |

Upstream is a reference for what Resolve actually does, not a source to merge. Its code was read; ours was written (or, in the cases in [`THIRD_PARTY.md`](THIRD_PARTY.md), ported with the MIT notice kept). Its measurements were treated as `UP-M` evidence, its issue reports as `UP-R`, and neither was trusted over a live probe on our own build.

## 2. What v7 was for

1. **Repair.** Make every tool we already shipped do what its docstring says on a current build. v7 started by finding tools that called methods that do not exist, wrote setting keys that do not exist, reported success on writes that did not take, and, in one case, a call that aborts the Resolve process.
2. **Parity.** Wrap Resolve API we did not cover and port the upstream capabilities worth having.
3. **Capability.** Add the compound tools a real production had scripted around: building a timeline from a plan, multi-output delivery that saves and restores per-clip overrides, waiting for a render by job id with a file check, loudness measurement, contact sheets, a stable transcription command.

## 3. Principles (extended from v5)

Every v7 change is checked against these. They are also the conventions in `CLAUDE.md`.

1. **Verify first.** Probe with `callable(getattr(obj, name, None))` or `errors.api_has`, never bare `hasattr` (true for every name on Resolve objects). Record the build.
2. **Read back every write.** Resolve returns True for writes that did not take and False for some that did. A tool reports what it read back (`readback.py`).
3. **Address by id.** Clip names collide; on 21.1 and later item lists include transitions, so indexes shift. Unique ids are the address; names and indexes are conveniences (`addressing.py`).
4. **Never move the user's context silently.** A tool that must switch page, timeline, bin or playhead restores it (`context.py`).
5. **Fail as an error.** A failed call is a typed exception that the server turns into an MCP error, not a string that starts with "Error:" (`errors.py`).
6. **Every tool declares a safety class** (read, write or destructive); destructive tools are registered with a snapshot rule (`safety/`).
7. **Gate by version and report the floor.** The ledger (`ledger/`) says which build has which method; a tool on an older build answers "needs Resolve >= X".
8. **One Resolve call at a time.** The scripting bridge handles one call at a time, and the server and the panel are separate processes, so calls pass a cross-process gate (`resolve_gate.py`).
9. **Source media is never modified.** Edits land on a new or duplicated timeline.
10. **Port behaviour, not architecture.** The four buckets (`tools/`, `workflows/`, `intelligence/`, `cutmaster/`) stay.

## 4. Decisions

| # | Decision | Why |
|---|---|---|
| D1 | Keep the flat `cutmaster_*` tool names; do not adopt upstream's compound `action` tools | Per-agent permissions and hook matchers key on tool names. The advertised size is handled by a surface setting instead (below) |
| D2 | Keep `cutmaster_execute_python` and `cutmaster_execute_lua`; fix them, class them destructive and open-world, add `CUTMASTER_DISABLE_CODE_EXECUTION` | Upstream removed caller-run code in its v3; our users depend on it. Q7: on for the pip install, off in the plugin build |
| D3 | The primary verified build is Resolve Studio 21.2.1; older builds work through version gates | The dev machine moved to 21.2.1 mid-project |
| D4 | No free-edition bridge and no Node runtime in the core package | 21.1 moved Python scripting to Studio; Node is a large dependency for an optional capability |
| D5 | Stay on FastMCP 3.4 for v7 | 4.0 changes tasks, elicitation and sampling; migrating mid-port doubles the risk |
| D6 | Verify first: no wrapper before a live probe row | The v5 port caught five invented methods this way; the v7 research found six more already shipped |
| D7 | A tool whose Resolve method exists on no build is repaired through another route if there is one, else kept for one release raising "not supported by the Resolve API", then removed | Removing a tool is a breaking surface change |
| D8 | Upstream's project setters and Edit-page keyframe calls are not ported | They use invented setting keys and methods Blackmagic gates off |

Also decided: Q1, the cut pipeline does not append an SRT to a subtitle track on Resolve 21 and later (it writes the SRT and says so); Q2, CutMaster Studio passes the panel token through the spawn environment and stdout stays `PANEL_READY` only; Q3, Blackmagic's README and `.pyi` stub are not checked into this repo, only a derived list of `Class.method` names (`src/cutmaster_ai/ledger/surfaces/`).

## 5. What changed

Grouped by area. The tool list and floors are generated: [`MCP_TOOLS.md`](MCP_TOOLS.md). The measured Resolve hazards are in [`api-limitations.md`](api-limitations.md), also generated; they are not repeated here.

### Foundations (shared modules every tool uses)

| Module | What it is |
|---|---|
| `errors.py` | Typed failures with `.code`, `.category`, `.retryable` and `.remediation`; `safe_resolve_call` raises MCP errors instead of returning strings |
| `addressing.py` | Resolve timelines, clips, bins and items by unique id, path, name or index; all-or-nothing plurals; ambiguity is an error that lists the candidates; frame and timecode math with drop-frame |
| `readback.py` | `verify_by_readback` and friends: `{requested, readback, verified}` |
| `context.py` | `restoring_page`, `restoring_timeline`, `restoring_folder`, `restoring_playhead`, `playback_guard` |
| `compat.py` | The canonical calling forms for what Blackmagic deprecated in 21.2.1 (`GetSettings`, `SetProperties`, dict forms of `AppendToTimeline`, `CreateTimelineFromClips`, `ImportMedia`); the old forms are used only when the new one is missing |
| `clipinfo.py` | Normalises and checks clip-info rows before `AppendToTimeline` and `CreateTimelineFromClips`; one bad row refuses the batch |
| `safety/` | Safety classes and MCP annotations for every tool; the destructive registry with a snapshot rule, safe mode (`off`, `confirm`, `readonly`), single-use confirm tokens bound to the exact arguments and state, an audit log |
| `ledger/` | The API-truth table: documented floors from Blackmagic's changelog, known traps (upstream's carried over, ours added), per-build method lists, a tool-to-symbol map for error notes |
| `surface.py` | Three served tool lists, `full`, `slim` (default) and `search`, chosen at start-up by `CUTMASTER_SURFACE`; the slim list cuts what a client has to load; see [`tool-surface.md`](tool-surface.md) |
| `resolve_gate.py`, `utils/proc.py`, `utils/paths.py`, `utils/jobwait.py` | One call at a time across processes; subprocesses with stdin closed and a deadline; output confined to allowed roots; start-then-poll for jobs Resolve runs asynchronously |
| `doctor.py` | `cutmaster-ai doctor`, a read-only diagnosis of why Resolve will not connect |

### Repairs (breaking changes are listed under `BREAKING` in the changelog)

The repair phase touched every domain. The recurring causes were a method that does not exist (`Project.GetRenderSettings`, `Timeline.ApplyGradeFromDRX`, `Graph.AddNode`), a setting key that does not exist (cache and optimised-media modes, track volume), a wrong constant table (OTIO, CSV, node cache), a boolean return believed without a read-back, and a name or index used as an address. Representative changes:

- Render and project: `cutmaster_get_render_settings` reads settings back from a queued job; `cutmaster_archive_project` no longer includes source media by default; proxy-mode aliases follow Blackmagic's documentation (the old ones meant the opposite); job states are normalised from percentage and error, never from localised status text.
- Media pool and timeline: clips and bins are addressed by id; `item_index` is 1-based everywhere; an import no longer rewrites the project's frame rate and resolution unless asked.
- Color: node tools drop the misused `clip_level`; `cutmaster_add_node` and `cutmaster_add_group_graph_node` raise "not supported by the Resolve API" because no build can create a node.
- Audio: voice isolation now sets and reads back (it only opened a page); `cutmaster_set_audio_track_volume` raises because Resolve has no track volume.
- Code execution: `cutmaster_execute_python` returns `{ok, result, result_type, stdout, stderr, truncated}` and raises on failure.
- Panel: a bearer-token gate, no CORS, loopback host checks, run-id validation (a path traversal); see [`../SECURITY.md`](../SECURITY.md).

### Parity and capability

New atomic tools for the API the 21.x builds added (effects, transitions, fades, speed, multicam, trim and move, gap deletion, node colours and labels, Auto Color, thumbnails, Extras packages, transcript read and write, DCTL validation and encryption, render workstations, project and layout presets); new workflows (multi-output delivery with override save and restore, conform lint, project setup, look matching, grade QC, mix planning, titles); measurement tools (loudness by standard and by section, frame and contact-sheet QC). Fuse, DCTL, script and Fusion `.setting` authoring tools with templates; every install that writes code honours the code-execution switch except DCTL, which is GPU code with no system access.

### Intelligence

Vision, colour and critique tools moved to one chokepoint (`intelligence/llm.py`) with a usage meter, spending caps, a per-call timeout and a `data_sent` field on every result, and a frame-export path that does not need the Gallery panel open. See [`PRIVACY.md`](PRIVACY.md).

### The CutMaster pipeline (Phase 5)

- **One executor, one fingerprint.** `core/execute.py` builds the cut and reads the new timeline back (`resolve_ops/readback.py`): planned versus placed per track, and a durability check after a save. `plan_fingerprint` is one function; the panel's review step and `execute_plan(approved_plan_fingerprint=...)` use it, so an approved plan that changed refuses before anything is touched. The source timeline's id and a structural fingerprint are recorded at analyze and checked at execute.
- **Typed cut records.** Decisions carry kind, span, action, confidence, rationale and evidence (`core/cuts.py`); what a stage could not check is `unverified`, what it left alone is `skipped`, and `core/report.py` renders both ("not analysed is not clean").
- **Cutting from chat.** `cutmaster/chat/` lets the host's own model do the editorial thinking: `cutmaster_cut_prepare` (transcribe, priced first), `cutmaster_cut_digest`, `cutmaster_cut_validate_plan`, `cutmaster_cut_review` (a self-contained HTML page and a plain-chat form), `cutmaster_cut_build`. The deterministic parts are code; no model call is made by these tools.
- **Speech to text.** A provider registry (`stt/registry.py`); every transcription is recorded in the usage meter (`stt/usage.py`, `stt/pricing.py`); several dialogue tracks are transcribed and merged by timeline time (`stt/multitrack.py`); `cutmaster-ai-transcribe` is the stable command-line entry. Deepgram requests send `filler_words=true`, because without it "um" and "uh" never reach the word list.
- **Analysis.** An auto-calibrated silence gate, dead-space markers, a cut-point scorer ("aim, never decide"), take fluency evidence, a tightness setting, false-start removal, cache signatures so a changed model, prompt or source is a cache miss.
- **Transcript timing.** Word times are true timeline times (the audio extract used to join items end to end, so every gap shifted them).
- **Captions.** The pipeline always writes an SRT, with vertical-short and broadcast (horizontal) rule sets. It does **not** import the SRT onto a subtitle track on Resolve 21 and later, or when the version cannot be read, because appending a subtitle clip aborts the Resolve process and `try/except` cannot catch that. The run result says `gated: true` and gives the SRT path. Below 21 the track is created. The gate has not been re-probed on 21.2.1.
- **Panel.** Plan report, usage and estimate routes, diagnostics, a per-run accounting view, a tightness control, a provider list built from the registry; migration `0002_ai_usage.sql` adds the `ai_usage` table.

## 6. What was ported from upstream, and what was not

Ported with the MIT notice kept ([`THIRD_PARTY.md`](THIRD_PARTY.md) lists the files): the trap ledger (wording carried over, evidence tags and guards ours), colour measurement and image QC, the pre-balance and reference-match planners, render-id matching and progress, the deliverable comparison, the rhythm audit, the conform lint, the timeline XML approach, the Fusion `.setting` templates.

Not ported, and why:

- **Compound `action` tools, npm launcher, multi-client sessions, free-edition bridge.** D1 and D4.
- **Upstream's project setters and Edit-page keyframes.** D8: invented keys and methods gated off.
- **Film-specific tooling** (turnover, stems, picture changes, sound-density audits): a different product.
- **The Photo page.** CutMaster wraps the Media, Cut, Edit, Fusion, Color, Fairlight and Deliver pages.
- **Writing `.drx` grade files in Python.** A malformed file can crash Resolve.
- **Upstream's captured `.drx` and `.drp` fixtures.** Their provenance was not established, so none are copied; our grade fixtures are our own.
- **The 1.2-second "swallowed retake" flag.** Measured on Deepgram Nova-3 and Gemini 3.1 flash-lite with 24 spliced trials: no word over 1.2 s in either, so the flag would never fire. The trials did show Gemini dropping a repeated sentence from its transcript in six of nine full repeats, which is now a documented limit of that provider.

## 7. Evidence tags

Every claim in the plan and the verification log carries one: `LIVE` (measured on our Resolve, build stated), `UP-M` (measured by upstream), `UP-R` (reported to upstream), `DOC 21.2.1` (Blackmagic's own README, changelog, stub or manual for that build; not a measurement), `STUB`, `WEB`, `CODE`, `INF`. `LIVE` outranks `DOC 21.2.1`, which outranks the rest. A `DOC` row is what Blackmagic says the API is, not what a call does.

## 8. Lessons that cost something

Each of these was measured on 21.2.1.7 in the scratch project and is in the generated limitations page; they are listed because they changed how code is written.

- A frozen Resolve ignores a polite quit and `kill -TERM`; only `kill -KILL` ends it. Live runs probe responsiveness before and during any call that could wedge the bridge, run it in a child process with a wall-clock limit, and hold the gate.
- Some calls block the bridge for their whole duration (motion-blur removal, project-setting writes while the Fusion page has been loaded); tools estimate or refuse before calling.
- A render path Resolve cannot write opens a modal dialog that blocks every scripting call until a person clicks it, so tools check the folder first.
- A render of a timeline with no audio items, using an audio-only preset, queues and never starts.

## 9. Still open at the time of writing

- Whether the free edition scripts at all (untested; see [`RESOLVE_COMPAT.md`](RESOLVE_COMPAT.md)).
- Whether Blackmagic's built-in server and ours coexist on one Resolve (not measured).
- Whether the subtitle-append abort still occurs on 21.2.1 (not run).
- The safe-zone guide exists in `core/safe_zones.py` but is not wired into the executor.
