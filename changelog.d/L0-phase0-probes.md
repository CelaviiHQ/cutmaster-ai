### Added

- `scripts/probe_resolve_surface.py` (read-only surface capture, `--python-matrix`), `scripts/audit_api_surface.py` (phantom-call audit), `scripts/make_scratch_project.py` and the scratch-only probes `probe_deprecated_forms.py`, `probe_nonblocking.py`, `probe_ids_and_items.py`, `probe_current_timeline.py`.
- `src/cutmaster_ai/ledger/surfaces/`: names-only surface lists for 21.0.0b.20 (live), 21.2.1 (doc) and 21.2.1.7 (live); `scripts/UPSTREAM_PIN`.
- `tests/test_no_vendor_files.py` enforces that Blackmagic's stub, README and CHANGELOG are never tracked.
