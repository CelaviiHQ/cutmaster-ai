---
name: session
description: Start a Resolve working session. Use at the top of an editing conversation, or when a connection or capability is in doubt. It connects, reports the Resolve build and edition and the server version, lists what this build cannot do, then reports the current project, timelines and media pool and flags offline media and mixed frame rates. Read-only; it never opens, creates or switches a project and never edits.
---

# /session: start a Resolve session

Run this at the top of an editing conversation so the session begins with known state instead of four rounds of discovery. Report compactly; this is orientation, not an audit. It changes nothing.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Adapted in part from the `resolve-session` skill of davinci-resolve-mcp (MIT).

## Steps

1. **Connect and identify the host.** `cutmaster_runtime_status`: connection, edition, version, project library, current project, page, render state. Each field is read on its own, so one failure does not hide the others (failures are listed under `errors`).
   - `library` null with `wedged` true means Resolve is attached to no project library. Calls will hang or return False forever. Say so and give the remedy the tool returns; stop.
   - A refused connection is not "the free edition is unsupported". Python scripting needs Studio; the error's remediation and `cutmaster-ai doctor` name the fix.
2. **Report both versions.** The Resolve build from step 1 (`version`), and the server version: your client's connection details show it, and `cutmaster-ai --version` prints the installed package. A running server keeps the code it started with, so after an upgrade the two can disagree until it restarts. Say which you saw.
3. **Ask what this build cannot do.** `cutmaster_get_version` returns `unavailable_on_this_build`: the version-gated methods the build does not have, with their floors. List them with their floors, because a gap changes what is worth proposing. For one named tool or method use `cutmaster_check_version_support`.
   - An empty list means nothing recorded is missing, not that everything exists. `unknown` means probe it, not yes.
   - Probe with `callable(getattr(obj, name, None))`, never bare `hasattr`.
4. **Report the current project.** `cutmaster_get_current_project`. If none is open, list them with `cutmaster_list_projects` and stop; ask which to open. Never open, create or switch one unprompted.
5. **Report timelines.** `cutmaster_list_timelines`, then for the current one `cutmaster_get_current_timeline`: frame rate, resolution, duration and track layout. Frame rate and resolution matter before any edit decision; state them.
6. **Report the media pool shape.** `cutmaster_list_bins` gives bin paths and clip counts. Enough to know what is available, not a full inventory.
7. **Flag what will bite later.** `cutmaster_project_lint` returns graded findings, most severe first (mixed frame rates, empty timelines, no render format, unmanaged colour science, offline media, delivery readiness). `cutmaster_verify_timeline_media` names offline and unlinked items by id. Report the findings; fix nothing.

## Output

A short block: Resolve build and edition, server version, project, current timeline with its format, pool summary, then warnings, then what this build cannot do (with floors). Say what you are ready to do and wait. Do not start editing off the back of this.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| Resolve not running | The tools do not launch it. `cutmaster_runtime_status` says not connected; ask the user to start Resolve Studio. | 21.2.1.7 |
| A wedged connection (no project library) | Calls hang or return False. Report `wedged` and the remedy; do not retry in a loop. | 21.2.1.7 (api_verification wave 3) |
| `hasattr` on a Resolve object | True for every name; it proves nothing. | reported by upstream, not yet verified here |
| Another session moved the page or timeline | Re-read `cutmaster_runtime_status` before acting on an old report. | 21.2.1.7 |

## What this build cannot do

This skill is read-only and has no floor of its own. `cutmaster_get_version` lists what the connected build lacks; `docs/skill-build-floors.md` lists the floors the skills state, and `docs/api-limitations.md` lists measured traps.
