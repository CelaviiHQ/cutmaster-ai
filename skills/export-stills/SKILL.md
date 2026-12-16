---
name: export-stills
description: Export a frame or stills from DaVinci Resolve to image files, with or without their grades. Use when asked to export, save or grab a still or a frame, export the Gallery to DPX, TIFF, JPEG or PNG, or export stills with their grade as DRX. Chooses the Gallery-free single-frame route when the build has it, otherwise the Gallery route, which needs the Gallery panel open on the Color page, and reports the files written.
---

# /export-stills: frames and Gallery stills to files

Two routes. Pick by what the user wants.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Usage

```
/export-stills [output_path] [format]
```

- `/export-stills` exports the current album as DPX to the exports folder.
- `/export-stills ~/Desktop/stills/ png`, `/export-stills /Volumes/Exports/ tif`.

Formats: `dpx` (default, 10-bit), `tif` or `tiff` (16-bit), `jpg`, `png`, also `cin`, `ppm`, `bmp`, `xpm`, and **`drx`**, which exports the stills' grades rather than pictures.

## Route A: one frame, no Gallery

For a plain image of the current frame, or the frame at a timecode:

1. `cutmaster_export_current_frame(output_dir, format, timecode)`. It needs Resolve 21.1.2 or later for the Gallery-free route (`ExportFrame`); no Gallery panel is needed and no still is left behind. The result has `path`, size, width, height, the `page` and the `route` used.
2. It uses the Edit page and puts the page back. The Fairlight, Deliver, Media and Fusion pages cannot export a frame. It refuses while the playhead is moving.
3. The frame is stale after UI-only Color-page grade edits; re-check if the user just graded by hand.
4. Look at the file if the point is to check the picture. For a frame to look at rather than a file, use `cutmaster_capture_frame` (see `media-analysis`).

Below Resolve 21.1.2 the same tool falls back to a still route; its `route` field says which ran, and the Gallery rules below then apply.

## Route B: stills from the Gallery

Use for existing stills, for a batch, and for `drx`.

**What the export needs:** the Gallery panel open on the Color page. Without it `ExportStills` returns False and writes nothing. Have the agent call `cutmaster_switch_page("color")` first and put the page back with `cutmaster_switch_page` afterwards. If the tool still refuses, quote its remediation; do not describe where the panel is in the menus.

1. `cutmaster_list_stills`: shows what is in the current album, with 1-based indices (the first still is 1). It does not change the current album.
2. No stills: say so, and offer `cutmaster_grab_still` (the current frame goes into the Gallery; the grab switches Resolve to the Color page and the starting page is put back).
3. Selective export: show the list, ask which indices, then pass `still_indices`.
4. `cutmaster_export_stills(output_path, format, still_indices, prefix)`. Files are written to a private subfolder and moved into `output_path` under names that do not collide; the call fails when the count does not match. Report "Exported X stills to [path]" **by naming the files written**.
5. A plain image plus its grade in one step: `cutmaster_grab_and_export_still` grabs the frame, exports the image with its `.drx`, and deletes the still again. An image export always writes a `.drx` sidecar; `drx` alone writes only the grade file. The album count is the same afterwards.

Facts to tell the user:
- **Grabbing a still adds it to the Gallery** (the current album); a later export lists it. Remove stills you do not want with `cutmaster_delete_stills` (needs `confirm=true`).
- **A new still is sorted into the album by clip and timeline position, not appended**, so its index is not the last one. The grab tools return the new still's index (`cutmaster_grab_all_stills` returns `new_still_indices`); use it.
- Creating or switching albums can move Resolve to the Color page; the tools put the page back.
- PowerGrade albums are addressed with `power_grade=true`.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| `ExportStills` returns False and writes nothing without the Gallery panel on the Color page | Open it (switch to Color first); quote the tool's remediation | 21.2.1.7 |
| A new still's index is not the last | Use the index the grab tool returns | 21.2.1.7 |
| `GetStills()` hands out new objects every call, so they never compare equal | The tools locate stills by label; do not match stills by equality in scripts | 21.2.1.7 |
| `Gallery.SetCurrentStillAlbum` moves Resolve to the Color page | The tools restore the page | 21.2.1.7 |
| Name collisions in the destination | The tool adds a `-1` suffix | 21.2.1.7 |
| `ExportFrame` image can be stale after UI-only grade edits | Re-check after manual grading | 21.2.1.7 |

## What this build cannot do

- The Gallery-free single frame (`cutmaster_export_current_frame`) needs Resolve 21.1.2 or later; region of interest and JPEG quality in `ExportFrame` need 21.2.
- `cutmaster_capture_frame` needs Resolve 21.1.2 or later.
- `drx` is exported through the Gallery route only; until a probe shows otherwise it needs the Gallery panel.
- No API deletes a Gallery album.
- Free edition: no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

Deliverable: the file paths written, the format, and the route used.
