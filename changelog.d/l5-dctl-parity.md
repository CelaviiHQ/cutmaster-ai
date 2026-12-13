### Added

- `cutmaster_validate_dctl_native` runs Resolve's own `ValidateDCTL` (21.1+) and returns its text unchanged; `cutmaster_encrypt_dctl` writes an encrypted `.dctle` with `EncryptDCTL` (an empty expiry is sent as none, because 21.2.1.7 rejects an empty string).
- DCTL tools take `category` (`lut`, `aces_idt`, `aces_odt`) on install, list, read and remove, and handle `.dctle` files (listed and installed, never read). ACES folders are scanned at startup only: `lifecycle: restart_resolve`.
- Six DCTL templates: `transform_alpha`, `transition`, `matrix`, `lut_apply`, `aces_idt`, `aces_odt`. Template params now have defaults, types and checks (`cutmaster_list_dctl_templates` shows them and the install category).
- DCTL files written by these tools start with a `// @cutmaster-dctl` marker; `cutmaster_list_dctls(managed_only=True)` and `cutmaster_remove_dctl(require_marker=True)` confine an agent to them.

### Changed

- `cutmaster_install_dctl` now writes the marker line, so an installed `.dctl` is one line longer than its source (an encrypted `.dctle` is still copied byte for byte).
