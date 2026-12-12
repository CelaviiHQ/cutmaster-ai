### BREAKING

- **Panel request gate (L9-F-001..005).** The panel HTTP API (`cutmaster-ai-panel`, `/cutmaster/**`, plugin routes, `/_docs`, `/openapi.json`) now requires `Authorization: Bearer <token>`. Open without a token: `GET /ping`, `GET /pro/status` (unchanged) and the static panel bundle. The token comes from `CUTMASTER_PANEL_TOKEN`; a launcher such as CutMaster Studio sets it in the spawned process's environment. If it is unset the panel generates one, prints `http://host:port/#token=...` on stderr and writes it to `~/.cutmaster/panel/token` (mode 0600, removed on exit). Browsers open the panel with `/#token=...`.
- **CORS removed.** The panel no longer sends `Access-Control-*` headers (it was `allow_origins=["*"]`). `Host` must be loopback (`127.0.0.1`, `localhost`, `[::1]`), the bound host, or listed in `CUTMASTER_PANEL_ALLOWED_HOSTS` (421 otherwise); a browser `Origin` must match (403); `Sec-Fetch-Site: cross-site` is refused (403).
- **JSON-only mutations.** POST/PUT/PATCH/DELETE must send `Content-Type: application/json`, even with an empty body (415 otherwise).
- **Run ids are validated.** Every `run_id` (request bodies and path parameters) must be 12 lowercase hex characters, else 422. This closes a path traversal in `/cutmaster/delete-run`, `/cutmaster/execute` and the other run routes.
- **Non-loopback bind** (`CUTMASTER_PANEL_HOST`) is refused unless `CUTMASTER_PANEL_TOKEN` is set; a wildcard bind also needs `CUTMASTER_PANEL_ALLOWED_HOSTS`.
- **Rollout switch.** `CUTMASTER_PANEL_AUTH=report` logs every request the gate would deny and lets it through; `CUTMASTER_PANEL_AUTH=off` restores the old behaviour (no gate, allow-all CORS) with a startup deprecation warning. `off` is removed one release after 0.8.0.

### Added

- `python -m cutmaster_ai.http` (`http/__main__.py`), as SURFACE.md section 3 already documented; `python -m cutmaster_ai.http.app` keeps working.

### Fixed

- Stdout of `cutmaster-ai-panel` is now `PANEL_READY http://host:port` only: uvicorn's access lines no longer go to stdout (the app's own access log is unchanged).
