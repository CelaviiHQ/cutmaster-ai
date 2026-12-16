---
name: release
description: "Bump version, update changelog, validate and build the plugin, tag, and push a new release."
---

# Release a New Version

## Steps

1. **Determine version bump** — ask the user or infer from recent commits:
   - `patch` (0.1.0 → 0.1.1) — bug fixes only
   - `minor` (0.1.0 → 0.2.0) — new features, backward compatible
   - `major` (0.1.0 → 1.0.0) — breaking changes

2. **Write the version once, with the script** (never by hand):
```bash
python scripts/bump_version.py X.Y.Z      # writes every location in the table below
python scripts/bump_version.py --show     # every line must print X.Y.Z
```

3. **Assemble the changelog** from `changelog.d/` (`scripts/assemble_changelog.py`), then check
   that `CHANGELOG.md` has an entry for X.Y.Z.

4. **Publish the package first.** The plugin starts its server with `uvx` pinned to
   `cutmaster-ai==X.Y.Z`, so that release must be on PyPI before the plugin version is published
   (a plugin that names a version PyPI does not have cannot start its server).

5. **Run the full test suite and the checks:**
```bash
uv run ruff check src tests scripts hooks
uv run ruff format --check src tests scripts hooks
CUTMASTER_OFFLINE=1 uv run pytest tests -q -m 'not live'
python scripts/gen_hook_lists.py --check
CUTMASTER_OFFLINE=1 uv run python scripts/gen_agent_tools.py --check
```
   `tests/test_plugin_manifest.py` fails when the versions, the server pin or the manifest fields
   drift; `tests/test_plugin_bundle.py` builds the ZIP and checks what is in it.

6. **Validate and build the plugin:**
```bash
claude plugin validate --profile directory --strict ./plugins/cutmaster-ai   # the folder users install
bash scripts/build-plugin.sh --strict      # the ZIP; it validates the unpacked bundle too
```
   `--strict` also fails on directory warnings (a missing `icon`, a `.DS_Store` in the tree).
   Skills, agents and hooks are not in the wheel: the ZIP and the marketplace are how they ship, both from
   `plugins/cutmaster-ai/` (`scripts/gen_plugin_folder.py`). Its lock needs the new version on PyPI: if
   `bump_version.py` could not re-lock, run `uv lock` in that folder after the upload and commit `uv.lock`.

7. **Commit and tag:**
```bash
git add -A
git commit -m "release: vX.Y.Z"
git tag -a vX.Y.Z -m "Release vX.Y.Z"
```

8. **Push:**
```bash
git push origin main --tags
```

## Version locations

`scripts/bump_version.py` writes all of these; `tests/test_plugin_manifest.py` checks them.

| File | Field |
|------|-------|
| `pyproject.toml` | `version = "..."` |
| `src/cutmaster_ai/__init__.py` | `__version__ = "..."` |
| `.claude-plugin/plugin.json` | `"version": "..."` |
| `.claude-plugin/plugin.json` | the `cutmaster-ai[...]==X.Y.Z` argument of `mcpServers` (the release the server is launched from) |
| `.claude-plugin/marketplace.json` | `plugins[0].version` |
| `plugins/cutmaster-ai/.claude-plugin/plugin.json` | `"version"` (regenerated from the root manifest) |
| `plugins/cutmaster-ai/pyproject.toml` | the `cutmaster-ai[...]==X.Y.Z` dependency |
| `plugins/cutmaster-ai/uv.lock` | the `cutmaster-ai` package version (`uv lock` in that folder, needs X.Y.Z on PyPI) |
| `server.json` | only if an MCP Registry manifest is ever added (add it to `bump_version.py` first) |

All must match.
