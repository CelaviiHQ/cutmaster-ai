---
name: conform
description: Import an editorial timeline (EDL, FCP7 XML, FCPXML, AAF, OTIO, DRT), relink it to source media, lint it and verify every clip is online. Use when asked to conform, relink, bring in a turnover or revision, check a conform, or carry grades across a re-conform. Reports clips in buckets (online, missing, unlinked), says what was not checked, and warns that an import can change project settings.
---

# /conform: turnover in, relinked and verified

Import an editorial timeline, relink it to the source media and prove what is online.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Structure adapted from the `resolve-conform` skill of davinci-resolve-mcp (MIT).

## Usage

```
/conform <timeline_file> [media_path]
```

`/conform ~/Desktop/edit_v3.edl /Volumes/Media/`, `/conform project.fcpxml`, `/conform cut.aaf /Volumes/Raw/`.

Formats: EDL, AAF, FCPXML, FCP7 XML, OTIO, DRT.

## Steps

1. **Before you import**, tell the user two things. A conform import can change the project: on Resolve 21.2.1 the import changes the project's frame rate and resolution unless told otherwise (`importOptions.setProjectSettings`, default true; it exists from 21.2.1). `cutmaster_conform_timeline` passes false, so project settings are left alone. Second, Resolve merges media across imports by a coarse identity, so in a non-empty project verify per-item paths afterwards.
2. **Import and lint in one call.** `cutmaster_conform_timeline(file, media_path)`. It imports, counts items by media state, flags items whose name matches neither their pool clip's file name nor clip name, and lints the imported timeline. Read the result:
   - **Buckets:** `online`; `missing` (path set, file absent); `unlinked` (no media pool item; an AAF imported without source clips gives these); `foreign_os_path` (a Windows path on macOS is not an unmounted volume); `unreadable`.
   - **Lint findings** by severity (`blocker`, `warning`, `info`): frame-rate mismatch, offline media, one reel and timecode on two files, missing or overlong reel names, buried video layers, gaps and overlaps, effects that do not survive XML or AAF, reused source ranges.
   - **`not_checked`:** every rule that had no data. `clean` is false while any rule was skipped. Report this list; a rule that did not run is not a pass.
3. **XML that Resolve would silently drop.** FCP7 XML and FCPXML go through `cutmaster_import_timeline_checked`, which reads the XML first: clip items with missing media and generators are removed from the imported copy (the original is untouched) and listed under `removed_clipitems`. It refuses a Premiere project, an unsaved project and an existing timeline name. `cutmaster_conform_timeline` already routes XML through it. When the plain import fails because source paths do not resolve, retry `cutmaster_import_timeline_file` with `import_source_clips=false` and then relink.
4. **Relink.** `cutmaster_relink_offline_clips(media_path)` previews by default (`dry_run`): it lists each offline clip's current path and where it would relink. A relink changes which file every use of the clip points at and Resolve keeps no record of the old path, so the result carries before and after per clip; keep it. Run with `dry_run=false` only after the user agrees to the preview. `cutmaster_relink_clips(clip_ids, new_path)` relinks chosen clips to a folder.
5. **Verify.** `cutmaster_verify_timeline_media` names every offline or unlinked item by unique id. Generators, titles and transitions have no media pool item by design and are counted as `not_media`. Report "X of Y online" and the exceptions.
6. **Repeat** relink and verify with a different path until all clips are online or the user accepts the state. `cutmaster_conform_lint` re-lints without importing, and `cutmaster_snapshot_timeline` keeps a before and after for comparing a revision.
7. **Check the cuts against a reference render (when the user has one).** `cutmaster_find_shot_cuts(path=<reference movie>)` starts a background job (read the result with `cutmaster_job_status`) that finds the reference's cut frames with a confidence each; list the conformed timeline's edit points with `cutmaster_list_timeline_items` (`start_relative` per item) and compare, within one frame. Report the edits that match, the reference cuts with no edit near them (a missing or misplaced cut) and the edits with no cut in the reference. A dissolve in the reference comes back as one `dissolve` event with `start`, `end` and a `transition` name; the matching edit sits inside that span. A `kind: "jump"` row is a jump cut in the reference: flag it with a marker, never edit it out. The reference must run at the timeline's frame rate for frame numbers to compare (the tool reports the file's `fps`). It reads the picture only: a cut between two near-identical shots can be missed, so treat "no reference cut" as a thing to look at, not a defect. Needs the `[shots]` extra; without it the tool's error says so.

## Carrying grades across a re-conform

A revision arrives as a new timeline and the grades are on the old one. Native ColorTrace keys on timecode, name and order inside one project and gives up on renames and reorders; this recipe matches by media.

1. **Keep the old timeline.** Never conform over it. Import the revision under a new name.
2. **Match clips by source, not by name.** `cutmaster_snapshot_timeline` on the old and the new timeline gives each item's media path, source start timecode and state. A clip matches when the file and the overlapping source range match. List what did not match; do not guess.
3. **Save each graded clip's grade.** `cutmaster_grab_and_export_still` writes a `.drx` of the graded frame and deletes the still again (the album count is the same afterwards).
4. **Apply to the matched clips on the new timeline.** `cutmaster_apply_grade_from_drx` with `preserve_previous_version=true`. A `.drx` carries the node graph but not colour-group grades, Color-page input sizing, or keyframes at grade mode 0. The call is destructive and Resolve answers True for an apply that changed nothing, so read the result's `changed_graphs`, which compares node count, labels and LUTs before and after. Resolve invalidates the graph object it ran on, so any later read must start from a fresh `GetNodeGraph()` (the tools do; do the same).
5. **Look.** Capture a frame of each carried grade (`cutmaster_capture_frame`) and compare with the old one, or measure with `cutmaster_measure_frame`. Frame first; a readback cannot see a render-level failure.
6. **Restore if needed.** The backup version is restorable with `cutmaster_load_version`. `cutmaster_copy_grades` and `cutmaster_copy_grade_to_all` replace each target's whole node graph and make no version of their own unless `confirm=true` makes the backup; tell the user the targets first.

Report matched, unmatched and ambiguous clips separately.

## Offline-reference clips and offline authoring

Offline-reference clips have no scripting API. Writing `.drp`, `.drt` or `.drx` files with Resolve closed is an optional sidecar and is not part of this server's tools.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| An import changes project frame rate and resolution | `cutmaster_conform_timeline` sets `setProjectSettings` false; for `cutmaster_import_timeline_file` check the project settings after | DOC 21.2.1; the tool sets it |
| FCP7 XML with a missing file or generator imports as nothing | Use `cutmaster_import_timeline_checked`; read `removed_clipitems` | 21.2.1.7 |
| An FCP7 XML exported from this project's own media came back as nothing with source clips on | Retry with `import_source_clips=false` | 21.2.1.7 |
| A `.fcpxmld` bundle returns the existing timeline of that name | Pass the `Info.fcpxml` inside it | 21.2.1.7 |
| `.otio` failure is not a missing-media problem | Resolve accepts OTIO only in its own document shape | 21.2.1.7 |
| EDL and XML transitions may render inert; B-L dissolves in an EDL are dropped | Tell the user; check the transitions | 21.2.1.7 |
| Resolve merges media across imports by a coarse identity | Verify per-item paths after importing into a non-empty project | 21.2.1.7 |
| A timeline name that already exists | Refused by the tools; older builds block on a modal dialog | DOC 21.2.1 |
| A relink keeps no record of the old path | Keep the tool's before and after | 21.2.1.7 |
| A DRX applied to a node-stack layer above 1 reports `unverified` | Say so | 21.2.1.7 |

## What this build cannot do

- The `setProjectSettings` import option exists from Resolve 21.2.1: keeping project settings from changing needs Resolve 21.2.1 or later (`cutmaster_conform_timeline`, `cutmaster_import_timeline_file`). Below that the import changes them, so tell the user before importing.
- Looking at a carried grade with `cutmaster_capture_frame` needs Resolve 21.1.2 or later.
- Applying a DRX to a node-stack layer needs Resolve 21.1.1 or later for the layer argument.
- There is no scripting API for offline-reference clips.
- Free edition: no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

Deliverable: the imported timeline's name, buckets, lint findings and `not_checked`, relink before and after, and "X of Y online".
