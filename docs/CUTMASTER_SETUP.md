# CutMaster AI — Setup for End Users

This is the install guide for editors who want **CutMaster AI inside DaVinci Resolve**. It does not cover MCP (for that, see [SETUP.md](SETUP.md)) or code contribution (see [CONTRIBUTING.md](CONTRIBUTING.md)).

> **Status check:** the in-Resolve dock panel (via Workflow Integration plugin) is **not shipping yet** — it's scheduled for v3-6. Right now CutMaster AI runs as a local web app in your browser, sitting next to Resolve. Identical features, no plugin install required.

---

## What CutMaster does

Point it at a raw or assembled timeline; pick a preset (Podcast → YouTube, Vlog → Short, Tightener, Curated); click through 4 screens; get a new timeline with the cut assembled for you, ready to review and adjust inside Resolve.

- **Works on assembled cuts too** — Clip Hunter turns a finished YouTube edit into 3 TikTok shorts in one run
- **Speaker-aware** — multi-speaker transcripts stay attributed
- **Non-destructive** — every run creates a `_AI_Cut_N` timeline; your source is never touched
- **Snapshot-based safety** — auto-snapshots before building; rollback is instant

## Prerequisites

| Requirement | Details |
|---|---|
| **DaVinci Resolve Studio** | Primary verified build **21.2.1**; older builds work with the gates described in [RESOLVE_COMPAT.md](RESOLVE_COMPAT.md). Studio is required; the free edition is untested. Verify: `DaVinci Resolve → About`. |
| **External scripting enabled** | `DaVinci Resolve → Preferences → System → General → External scripting` (labelled "External scripting using" in some builds) → **Local** (then Save + restart Resolve). |
| **Python 3.11 or newer** | This package's minimum (`pyproject.toml`). Blackmagic documents no upper bound for external interpreters; `cutmaster-ai doctor` checks the version. |
| **`uv`** (Python runner) | `brew install uv` on macOS, or `curl -LsSf https://astral.sh/uv/install.sh \| sh` on Linux, or `irm https://astral.sh/uv/install.ps1 \| iex` on Windows. |
| **`GEMINI_API_KEY`** | Required for the AI director and the vision layers. Free tier is fine. [Get one →](https://aistudio.google.com/apikey) |
| **`DEEPGRAM_API_KEY`** | Recommended for transcription: it is used automatically when set, and Gemini transcribes otherwise. Chat cutting (`/cut`) requires it. |
| **Modern browser** | Chrome, Safari, Firefox, or Arc. (Once v3-6 ships, this is replaced by Resolve's own dock panel.) |

What leaves your machine, and when: [PRIVACY.md](PRIVACY.md). In short, frames and transcript text go to Google (Gemini) and audio goes to Deepgram or Google, only when you run the step that needs them.

## Install — 5 minutes

### 1. Clone and set up Python

```bash
git clone https://github.com/CelaviiHQ/cutmaster-ai.git
cd cutmaster-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[panel,ai]"
```

The `panel` extra installs the backend (FastAPI, uvicorn); `ai` installs the Gemini client. Check the setup any time with `cutmaster-ai doctor`.

### 2. Add your API keys

```bash
cp .env.example .env
# Open .env in any text editor and set:
# GEMINI_API_KEY=your-key-here
# DEEPGRAM_API_KEY=your-key-here     (optional, recommended for transcription)
```

Or export them in the shell you start the backend from. The `.env` file is gitignored; never commit it.

### 3. Start Resolve and the backend

Order matters:

1. Open **DaVinci Resolve Studio** and load the project you want to cut
2. In a terminal, from the repo root, with the venv active:
   ```bash
   cutmaster-ai-panel
   ```
   It prints `PANEL_READY http://127.0.0.1:8765` on stdout and, on stderr, a line that starts `cutmaster-ai-panel: open http://127.0.0.1:8765/#token=`.
3. Keep that terminal open while you use CutMaster.

### 4. Open the panel with its token

The panel requires a token on every request except `/ping` and the page itself. It generates one each time it starts, unless you set `CUTMASTER_PANEL_TOKEN` yourself.

Open the **full URL from the stderr line**, including `#token=...`:

```bash
open "http://127.0.0.1:8765/#token=<the token from your terminal>"     # macOS
```

The page reads the token from the fragment and removes it from the address bar; the fragment is never sent to the server. After you restart the backend, open the new URL. The token is also saved in `~/.cutmaster/panel/token` (readable only by you, deleted when the backend exits). Opening plain `http://127.0.0.1:8765/` without a token loads the page, but the backend answers 401 and the panel shows "Panel locked".

Ideally, position the browser window next to Resolve so you can see both.

**Dev server.** If you are running the React dev server (`npm run dev` in `apps/panel`), start the backend with a token you choose and put it in the dev URL:

```bash
CUTMASTER_PANEL_TOKEN=dev cutmaster-ai-panel
# then open http://localhost:5173/#token=dev
```

## Using CutMaster — the 4-screen flow

1. **Preset** — pick what you're making (Clip Hunter for YouTube→Shorts, Tightener to clean a cut, Sequencing for raw → narrative, Curated for take selection)
2. **Analyze** — transcribes + detects themes (~1 min per 10 min of audio)
3. **Configure** — tweak: number of clips, target length, themes to prioritise, excludes, output format
4. **Review** — inspect the proposed cut, hit Build, and a new timeline appears in Resolve. Each cut carries its evidence: a confidence chip, "Needs a human", "Not verified" (never shown as clean), and why a take was chosen. "Copy report" copies the Markdown plan report. After the build, the screen shows planned versus placed clips per track, so a mismatch is visible. The panel also shows a "today: N tokens, about $X" line from the local usage table, and asks "This sends about N frames. Continue?" before an Analyze that sends frames to Gemini.

Every run writes:
- A new timeline named `<source>_AI_Cut_<n>` in your current project
- A snapshot of the project state before building (auto-rollback available)
- A run record at `~/.cutmaster/cutmaster/<run_id>.json`
- With captions on, an SRT file beside the timeline. On Resolve 21 and later the pipeline does **not** put it on a subtitle track, because appending an SRT clip can abort Resolve. The run reports why and where the SRT is; import it in the Media Pool and drag it onto a subtitle track yourself. The subtitle-track import stays on for builds below 21.

## Cutting from chat instead

If you work in Claude Code, you can skip the panel: `/cut` has the assistant read the transcript, choose the story, show you a review and build a new timeline once you approve. It needs only `DEEPGRAM_API_KEY`. See the README section "Cutting from chat".

## If something breaks

| Symptom | Likely cause | Fix |
|---|---|---|
| Backend won't start — "Connected to… failed" | Resolve not running, wrong edition, or External scripting not Local | Open Resolve Studio; verify edition via `About`; run `cutmaster-ai doctor` |
| Panel shows "Panel locked", or `Backend: ✗` in the header | Missing or stale token (you opened the URL without `#token=`, or the backend restarted), or the backend died | Open the URL printed on stderr by the running backend; if the terminal shows a stack trace, restart `cutmaster-ai-panel` and report it |
| Every call returns 401 or 421 | Token missing or wrong; or you reached the panel through a hostname that is not loopback | Use the `#token=` URL on `127.0.0.1` or `localhost`; a proxy hostname must be listed in `CUTMASTER_PANEL_ALLOWED_HOSTS` |
| "Resolve is busy with …" | Another call holds the Resolve gate | Wait; reads retry on their own |
| Analyze stage hangs at STT | No STT key, or quota exhausted | Check your keys; set `DEEPGRAM_API_KEY` or `GEMINI_API_KEY` |
| Captions on, but no subtitle track appeared | Resolve 21+: the pipeline writes the SRT only | Import the SRT the run reports into the Media Pool and drag it onto a subtitle track |
| Build succeeds but timeline not in Resolve | Resolve lost focus during Resolve API call | Refresh Resolve's timeline tab — it's there |
| "VFR detected" error at Analyze | Source is variable-frame-rate (mobile footage, screen recordings) | Transcode to CFR in Resolve first (right-click clip → `Clip Attributes`) |
| Panel looks broken / styling wrong | Stale `dist/` from an old build | `cd apps/panel && npm run build` to regenerate |

Panel settings (environment variables of the backend): `CUTMASTER_PANEL_HOST` and `CUTMASTER_PANEL_PORT` (default `127.0.0.1:8765`), `CUTMASTER_PANEL_TOKEN`, `CUTMASTER_PANEL_ALLOWED_HOSTS`. A non-loopback host is refused unless a token is set. The contract is in [SURFACE.md](../SURFACE.md#3-stdout-protocol).

For anything not on this list, see the full [Troubleshooting](SETUP.md#9-troubleshooting) section in `SETUP.md`.

## What's coming (v3)

Track the UI overhaul in [Implementation/cutmaster_ai/v3/tracker.md](../Implementation/cutmaster_ai/v3/tracker.md):

- **v3-1** — Preset Pick screen revamp
- **v3-2** — Analyze screen polish + Cancel button
- **v3-3** — Configure screen per-preset split
- **v3-4** — Review screen reorg + "Open in Resolve" button
- **v3-6** — **DaVinci Resolve Workflow Integration plugin** — the panel will dock inside Resolve itself
- **v3-8** — Live progress feedback during LLM calls (stage events, elapsed counters, token-streaming indicator)

Until v3-6 ships, the browser tab is the canonical entry point.

## Deeper reading

- [CUTMASTER_ARCHITECTURE.md](CUTMASTER_ARCHITECTURE.md) — how the pipeline is structured internally
- [SETUP.md](SETUP.md) — MCP server setup (separate from CutMaster)
- [PRIVACY.md](PRIVACY.md) — what leaves your machine
- [RESOLVE_COMPAT.md](RESOLVE_COMPAT.md) — supported Resolve builds
- [CONTRIBUTING.md](CONTRIBUTING.md) — working on the code
