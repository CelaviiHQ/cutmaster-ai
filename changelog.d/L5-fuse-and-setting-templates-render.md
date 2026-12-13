### Fixed

- Bundled Fuse templates `pass_through`, `single_input_image_op`, `dual_input_blend` and `time_modulator` rendered a black frame (`self.Input:GetValue(req)` fails inside `Process`); they now use global inputs and `MultiProcessPixels`. `source_generator` is registered as `CT_SourceTool` (its `Width`/`Height` were nil) and `text_overlay` falls back to "Open Sans"/"Regular" when the font inputs read empty. All eleven were rendered on 21.2.1.7.
- Bundled titles `Title`, `Fade Title` and `Lower Third` exposed Text+'s background colour as their "Color" control and rendered a solid frame; they now drive the text colour.
- `cutmaster_apply_dctl_to_node` checks the DCTL with Resolve's `ValidateDCTL` first (`validate=False` skips it): a DCTL that does not compile is accepted by `SetLUT` and then opens a blocking "Error Processing DaVinci CTL" dialog on the Color page.

### Changed

- `cutmaster_install_fuse` returns `tool_id` (`Fuse.<registered id>`, what `AddTool` needs; the bare id is refused). `cutmaster_install_fusion_template` reports `available_now` for titles, generators and transitions and `restart_resolve` for effects, as measured.
