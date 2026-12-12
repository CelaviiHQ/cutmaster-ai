### Fixed

- `cutmaster_export_timeline` and `cutmaster_export_otio`: OTIO no longer warns that it drops timeline markers; on 21.2.1.7 it keeps timeline and item markers (DRT still drops item markers). An EDL export with `missing_clips` and nothing offline returns `bytes: 0` and says Resolve wrote no file, instead of failing. The docstring no longer says Resolve exports the saved state: the live state is exported.
- `cutmaster_add_item_marker` and `cutmaster_add_clip_marker`: a frame past the clip's end is refused and the marker Resolve clamped onto the last frame is removed; before, the call failed but left that marker behind. The item marker frame is counted from the start of the source clip, not the item's in point.
- `cutmaster_delete_version`: the active version is refused with the remedy (load another one first); Resolve returns False for it.
- `cutmaster_create_subtitles_from_audio`: a timeline with no audio clips is refused up front (Resolve returns False for it, which was reported as a missing Extras pack). Both settings-key forms (`enum`, `string`) are accepted by Resolve 21.2.1.7.
- `cutmaster_assembly_from_bin` and `cutmaster_quick_assembly` (from a bin): timeline pool items in the bin are skipped with a warning; Resolve files a new timeline in the clips' bin, so a bin that was assembled from held timelines that were nested as footage.
- `cutmaster_import_timeline_file` and `cutmaster_import_timeline`: for a `.drt` the ignored `timelineName` and `importSourceClips` options are dropped with a warning.
- Docstrings carry what the live run measured: `cutmaster_add_track` `index` form, `cutmaster_set_speed` item length without `ripple`, `cutmaster_create_timeline_from_clips` pool item placement, FCP7 XML and FCPXML bundle import behaviour.
