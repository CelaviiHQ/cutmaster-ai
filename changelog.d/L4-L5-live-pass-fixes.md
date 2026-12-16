### Fixed

- `cutmaster_grade_loop` and `cutmaster_assess_grade(lut_path=...)` can push Resolve's own Film Looks and HDR cubes through ffmpeg: those files carry `LUT_3D_INPUT_RANGE`, which ffmpeg 8.1's `lut3d` rejects ("3D LUT is empty"), so the check failed with `QC_DECODE_FAILED`. The decode now reads a work-folder copy with the range written as `DOMAIN_MIN` / `DOMAIN_MAX`; the user's file is not changed.
- `cutmaster_place_title_on_track` puts the target timeline's playhead back: `AppendToTimeline` leaves it at the end of the appended item (measured on 21.2.1.7).
