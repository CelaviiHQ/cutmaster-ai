---
name: ingest
description: Import media from a folder or a list of files into the Resolve media pool, organised into bins, with optional clip metadata. Use when asked to import, ingest, bring in or organise footage, audio or stills, to mirror a folder tree as bins, or to tag clips with scene, camera or day. Previews with a dry run, imports into a named bin, reads every metadata write back, and reports files that were missing or not imported. Source files are never modified.
---

# /ingest — Media Ingest

Import media files into DaVinci Resolve's media pool with organisation. Source files are only read, never modified or moved.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Usage

```
/ingest <source_path> [options]
```

## Examples

- `/ingest ~/Desktop/footage/` — Import all media from folder
- `/ingest /Volumes/Card/DCIM/ --bin Footage/Day1` — Import into specific bin
- `/ingest ~/Downloads/audio/ --type audio` — Import audio files only
- `/ingest /Volumes/Shoot/ --mirror` — Mirror folder structure as bins

## Workflow

### Simple Ingest
1. Parse the user's source path and options
2. Call `cutmaster_ingest_media` with source_path, target_bin, and media_types
3. Report: "Imported X files into [bin name]"

### Structured Ingest (--mirror)
1. Call `cutmaster_ingest_with_bins` with source_path
2. This auto-creates bins matching the folder structure
3. Report: "Imported X files, created Y bins"

### With Metadata
If the user wants to tag clips (e.g. scene, day, camera):
1. Call `cutmaster_ingest_media` with set_metadata dict
2. Example metadata: `{"Scene": "1", "Camera": "A", "Day": "1"}`

## Media Type Filters

- `all` (default) — video + audio + images
- `video` — .mp4, .mov, .mxf, .avi, .r3d, .braw, etc.
- `audio` — .wav, .mp3, .aac, .flac, etc.
- `image` — .jpg, .png, .tif, .dpx, .exr, etc.

## Checks and traps

- **Preview first.** `cutmaster_ingest_media` with `dry_run` returns what it scanned, the paths, the bins it would create and the metadata it would set, and changes nothing.
- **Read the result.** Report `scanned`, `imported`, `missing` and `not_imported`. A missing path is named and not sent to Resolve. With `set_metadata`, `metadata_verified` says per clip whether each key read back.
- **The current bin is put back** after the call; raw `ImportMedia` lands in whichever bin is current and returns nothing useful, so use the tools.
- **`Reel Name` is dropped** by Resolve while the project derives reel names automatically.
- **Mixed frame rates and VFR.** After import, `cutmaster_get_clip_info` gives `fps` per clip and `cutmaster_detect_vfr` checks a file; report them before anyone builds a timeline (see `assembly`).
- **`cutmaster_organize_clips`** sorts imported clips into bins by a property such as FPS or resolution.
- Same-name clips in different bins are different clips; address by unique id.

| Trap | Confirmed on |
|---|---|
| `AddSubFolder` makes the new bin current; the tools restore it | 21.2.1.7 |
| `MediaPool.ImportMedia` returns nothing useful; the tool checks each item's parent bin | 21.2.1.7 |
| A WAV import freezes the project frame rate | reported by upstream, not yet verified here |

## What this build cannot do

Nothing here is build dependent. The free edition has no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.
