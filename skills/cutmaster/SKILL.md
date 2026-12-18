---
name: cutmaster
description: Orientation and map for CutMaster AI work in DaVinci Resolve Studio. Use first when a request spans several domains (ingest, edit, color, audio, Fusion, delivery), when you are unsure which skill or agent fits, or before promising a capability. It routes to the domain skills and agents, explains how tool names look under each install route, and sets the cross-cutting rules (read the build first, probe never guess, source media is never modified).
---

# CutMaster AI: map and rules

This is the map, not the depth. Each domain skill carries its own steps and triggers on its own description. Open the one that matches; use this page when a task crosses domains.

If a tool refuses, quote the remediation line its error carries (the second line of the error). Do not invent menu paths or UI steps the error did not give.

## Domains

| Task | Skill | Agent |
|---|---|---|
| Start a session, report the build and the project | `session` | `producer` |
| Import media, bins, metadata | `ingest` | `producer` |
| Build a timeline from clips | `assembly` | `editor` |
| Cut a story from raw footage or a timeline (source timeline, transcript, plan, review, build, revise) | `cut` | `editor` |
| Take silence and fillers out of one long recording | `tighten` | `editor` |
| Look at footage, transcribe, describe shots, Resolve's AI operations | `media-analysis` | `editor` |
| Review a cut (frames first) | `review` | `editor` |
| Conform an EDL, XML, AAF or FCPXML turnover and relink | `conform` | `conform` |
| Log grade, CDL, reference match | `grade-log`, `color-assist` | `colorist` |
| Stills and single frames | `export-stills` | `colorist` |
| Loudness, voice isolation, mix | `audio` | `sound` |
| Fusion titles, transitions, generators as `.setting` templates | `fusion-templates` | `vfx` |
| Check, render, verify the deliverable | `preflight`, `deliver` | `delivery` |

## How tool names look

Tools are `cutmaster_<verb>_<noun>`. The prefix your client shows depends on how the server was registered:

- user-registered server: `mcp__cutmaster-ai__cutmaster_get_version`
- plugin-registered server: `mcp__plugin_<plugin>_<server>__cutmaster_get_version`

The tail after the last double underscore is the same. This page and every skill use the tail.

## A tool you cannot see may still exist

The server can list a short set of tools (the `slim` or `search` surface). Everything else is still registered and callable.

- `cutmaster_search_tools` finds a tool from plain words; `cutmaster_describe_tool` gives its full text, parameters, safety class and limits. Call it before using a tool whose units or return shape you are unsure about.
- On the `search` surface a hidden tool is reached through `cutmaster_run_read`, `cutmaster_run_write` or `cutmaster_run_destructive`, chosen by the tool's safety class.
- `cutmaster_search_api` answers "does Resolve have X?" from the captured API surfaces, with no Resolve connection.
- With a shell you can skip the tool list: `cutmaster-ai tools <plain words> --json` finds a command, `cutmaster-ai <group> <command> --help` shows its flags, and `cutmaster-ai <group> <command> --flag value --json` calls it, with the same safety rules as the tool (`docs/CLI.md`). Image results need MCP.

## Read the build before you promise a capability

The scripting API changes per patch release, not per major one. "Resolve 21" is not a fine enough label.

1. `cutmaster_get_version` returns the build, the edition and `unavailable_on_this_build`, the tools whose floor this build does not clear.
2. `cutmaster_check_version_support` answers for one tool or method, or for another build (`resolve_version`). Its verdicts are `available`, `unavailable` or `unknown`. `unknown` means the ledger has no row: probe it, do not say yes.
3. When the build is below a tool's floor, say so and name the floor. Do not offer the call and let it fail.

Floors the skills state are listed in `docs/skill-build-floors.md`; measured traps are in `docs/api-limitations.md`.

Probe a Resolve object with `callable(getattr(obj, name, None))`, never a bare `hasattr`: on a Resolve object `hasattr` is true for every name, real or invented.

A running MCP server keeps the code it started with. After an upgrade the server and the Resolve build can disagree about what exists until the server restarts; the `session` skill reports both.

## Rules that apply everywhere

- Source media is never modified, transcoded, proxied or relinked unless the user asks. Outputs go to new timelines, new files and sidecars.
- Frame first for colour: look at a Resolve-rendered frame before and after a grade, and keep a recoverable grade version. A readback cannot see a render-level failure.
- Every write is read back. Report what the tool read back, not what Resolve returned (Resolve returns True for writes that did not take).
- Address by unique id. Names collide and, on Resolve 21.1 or later, item lists include transitions, so list positions shift.
- A destructive tool (delete, replace, relink, restore, apply grade) says what it will change before it runs; ask the user first unless they already asked for exactly that.
- Never open, create or switch a project unless asked.
- Data that leaves the machine is named in the tool's description (`Sends ... to the Google Gemini API`, Deepgram for transcripts). Say so before calling such a tool.

## Two MCP servers

Resolve 21.2.1 ships an MCP server of its own, registered from Resolve's AI assistant setup (the app bundle contains it; CutMaster has not run it). Both can be connected at once. Tool names differ: ours all start with `cutmaster_`. Do not mix their arguments. Offline authoring of `.drp`, `.drt` and `.drx` files with Resolve closed is not part of this server's tools.

## What this build cannot do

Nothing here is build dependent. For floors, use `cutmaster_get_version` and the skill for the domain.
