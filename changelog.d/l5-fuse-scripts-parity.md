### Added

- `cutmaster_install_script`, `cutmaster_list_scripts`, `cutmaster_read_script`, `cutmaster_remove_script`: install a Lua or Python script (from a file, text, or the `scaffold` template) into `Fusion/Scripts/<category>/` (Workspace > Scripts), syntax-checked first and refused when `CUTMASTER_DISABLE_CODE_EXECUTION` is set. Resolve scans the folders at startup, so a new script needs a restart. The scaffold runs under Resolve's bundled Python and under `fuscript`.
- Seven Fuse templates for `cutmaster_render_fuse_template`: `color_matrix`, `per_pixel` (arithmetic `EXPRESSION` only, allowlisted), `channel_op`, `transform`, `text_overlay`, `source_generator`, `view_lut` (GLSL view LUT). Optional params have defaults, enums are checked, and `cutmaster_list_fuse_templates` lists `optional` and `choices`.
- Fuse source is syntax-checked with Resolve's own `fuscript` (LuaJIT 5.1), else a `luac` on PATH; `validate_fuse_source`, `render_fuse_template` and `install_fuse` report `syntax.checker`.
- Fuses installed or rendered by this server start with a `-- @cutmaster-fuse` marker; `cutmaster_list_fuses(managed_only=True)` lists only those and `cutmaster_remove_fuse(require_marker=True)` refuses any other file.

### Changed

- `cutmaster_install_fuse` writes the file atomically, adds the marker line when the source has none, and reads the result back byte for byte.
