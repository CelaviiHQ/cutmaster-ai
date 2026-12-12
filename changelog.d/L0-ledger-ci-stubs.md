### BREAKING

- FastMCP is pinned to the 3.4 series (`fastmcp>=3.4,<4`); `uv.lock` moves from 3.2.4 to 3.4.14.

### Added

- `cutmaster_ai.ledger`: the API-truth table. Known Resolve traps (149 imported from upstream's ledger, 27 of ours, 56 documented 21.2.1 verdicts), each pointing at the guard that handles it or the lane step that will add one; version floors seeded from Blackmagic's 21.2.1 changelog; `availability(symbol, build)` answers `available`, `unavailable` or `unknown` with an evidence tag; per-build surface loader and search; tool-to-symbol map for error notes. `scripts/import_upstream_traps.py` regenerates the upstream rows.
- Empty module stubs for lanes L1, L4, L5, L6 and the Phase 7 modules (`tools/lut_files.py`, `fusion_anim.py`, `script_plugins.py`, `fusion_group.py`, `audio_qc.py`, `knowledge.py`, `workflows/delivery_targets.py`, `project_setup.py`, `grade_qc.py`, `titles.py`, `mix.py`, top-level `prompts.py`), imported from `__init__.py`.
- `qc` extra (`numpy>=1.26`); `pip-audit` in the `dev` extra; `live` pytest marker (deselected by default).
- CI: macOS test cell, API-surface audit, tool-surface budget, generated-docs drift checks, wheel smoke test, informational Python 3.13 import cell, `pip-audit`; the SURFACE snapshot job now fails on drift. `publish.yml` runs CI first, requires the tagged commit to be on `main`, and accepts `workflow_dispatch`.
- Tests: offline guard (`tests/conftest.py`), static ratchets (`tests/ratchets.json`), FastMCP contract and 4.0-readiness tests, ledger drift tests, API-surface audit, live-tier bookkeeping, worked example `tests/examples/canonical_tool.py`.
- Scripts: `bump_version.py`, `assemble_changelog.py` (folds `changelog.d/` fragments), `wheel_smoke.py`, `measure_tool_surface.py`, `gen_api_limitations.py`, `live_ledger.py`; `gen_tool_docs.py` gains Class and Floor columns and `--check`.
- `docs/api-limitations.md`, generated from the ledger.

### Fixed

- The wheel shipped without the panel UI: `src/cutmaster_ai/http/static/` is gitignored and hatch honoured that. `pyproject.toml` now lists it as an artifact and CI and publish build the panel first.
- Twelve tests (`TestCaptionsValidation`, `test_shot_metadata_stamper`) had only passed against a live Resolve; they now stub the connection.
