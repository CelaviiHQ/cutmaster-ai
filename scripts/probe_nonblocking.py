#!/usr/bin/env python3
"""How do the six non-blocking calls and their status getters behave on 21.2.1? (L0-G-014)

Needs the open project to be ``CutMaster-v7-Test`` (G-006): it starts transcription,
slate analysis, subtitle creation, scene detection, smart reframe and a quick
export on scratch media. Result: ``.probe/job_states-<build>.json`` (``--commit``
copies it to ``src/cutmaster_ai/ledger/data/job_states.json`` for F-050).

Measured per kind: (a) call-to-return seconds, (b) the ``JobStatus`` sequence
sampled every 0.25 s (first sample, terminal value, whether it falls back to
'Inactive'), (c) keys per state, (d) the status before any call and after a
failing call (subtitles on a timeline with no audio), (e) a second start while
one runs. Not scripted, recorded as manual: (f) UI-language dependence of the
status text, (g) closing the project or switching timeline mid-run (it would end
the session), (h) shared status between the clip and Folder forms is tested for
transcription only.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import DATA_DIR, PROBE_DIR, connect, open_scratch, safe  # noqa: E402

TERMINAL = {"Complete", "Cancelled", "Failed", "Error"}
INTERVAL = 0.25


def sample(status_fn, until_s: float) -> dict:
    """Poll a status getter; return the sequence of (t, JobStatus, keys) changes."""
    t0 = time.monotonic()
    seq, last = [], None
    first = None
    terminal_at = None
    while time.monotonic() - t0 < until_s:
        st = safe(status_fn)
        value = st.get("value") if st["ok"] else st
        js = value.get("JobStatus") if isinstance(value, dict) else repr(value)
        if first is None:
            first = {"t": round(time.monotonic() - t0, 2), "value": value}
        key = (js, tuple(sorted(value)) if isinstance(value, dict) else None)
        if key != last:
            seq.append(
                {
                    "t": round(time.monotonic() - t0, 2),
                    "JobStatus": js,
                    "keys": sorted(value) if isinstance(value, dict) else None,
                }
            )
            last = key
        if js in TERMINAL and terminal_at is None:
            terminal_at = time.monotonic()
        if terminal_at and time.monotonic() - terminal_at > 3:
            break
        time.sleep(INTERVAL)
    return {
        "first_sample": first,
        "changes": seq,
        "ended_on": seq[-1]["JobStatus"] if seq else None,
        "timed_out": time.monotonic() - t0 >= until_s,
    }


def measure(name, start, status_fn, second_start=None, timeout=90) -> dict:
    out = {"kind": name, "status_before_any_call": safe(status_fn)}
    t = time.monotonic()
    r = safe(start)
    out["call"] = {
        **{k: r[k] for k in r if k != "value"},
        "returned": repr(r.get("value")),
        "seconds_to_return": round(time.monotonic() - t, 3),
    }
    if second_start:
        r2 = safe(second_start)
        out["second_start_while_running"] = {"returned": repr(r2.get("value", r2.get("error")))}
    out["sampled"] = sample(status_fn, timeout)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--timeout", type=float, default=90)
    args = ap.parse_args()
    resolve = connect()
    project = open_scratch(resolve)
    pool = project.GetMediaPool()
    root = pool.GetRootFolder()
    footage = next((f for f in root.GetSubFolderList() or [] if f.GetName() == "Footage"), root)
    audio_clip = next(
        (
            c
            for f in (root.GetSubFolderList() or [])
            if f.GetName() == "Audio"
            for c in f.GetClipList() or []
        ),
        None,
    )
    clip = (footage.GetClipList() or [None])[0]
    tl = project.GetCurrentTimeline()
    items = (tl.GetItemListInTrack("video", 1) or []) if tl else []
    results = []

    if audio_clip:
        results.append(
            measure(
                "TranscribeAudio (MediaPoolItem)",
                audio_clip.TranscribeAudio,
                project.GetTranscribeAudioStatus,
                second_start=audio_clip.TranscribeAudio,
                timeout=args.timeout,
            )
        )
        folder_form = measure(
            "TranscribeAudio (Folder)",
            lambda: next(
                f for f in root.GetSubFolderList() if f.GetName() == "Audio"
            ).TranscribeAudio(),
            project.GetTranscribeAudioStatus,
            timeout=args.timeout,
        )
        folder_form["note"] = "same getter as the clip form: one shared status"
        results.append(folder_form)
    if clip:
        results.append(
            measure(
                "AnalyzeForSlate",
                lambda: clip.AnalyzeForSlate(0),
                project.GetAnalyzeForSlateStatus,
                timeout=args.timeout,
            )
        )
    if tl:
        results.append(
            measure(
                "DetectSceneCuts",
                tl.DetectSceneCuts,
                project.GetDetectSceneCutsStatus,
                timeout=args.timeout,
            )
        )
        results.append(
            measure(
                "CreateSubtitlesFromAudio",
                tl.CreateSubtitlesFromAudio,
                project.GetCreateSubtitlesFromAudioStatus,
                timeout=args.timeout,
            )
        )
    if items:
        results.append(
            measure(
                "SmartReframe",
                items[0].SmartReframe,
                project.GetSmartReframeStatus,
                timeout=args.timeout,
            )
        )
    presets = safe(project.GetQuickExportRenderPresets)
    if tl and presets["ok"] and presets["value"]:
        with tempfile.TemporaryDirectory(prefix="cm-g014-") as d:
            results.append(
                measure(
                    "RenderWithQuickExport",
                    lambda: project.RenderWithQuickExport(
                        presets["value"][0], {"TargetDir": d, "CustomName": "g014"}
                    ),
                    project.GetRenderWithQuickExportStatus,
                    timeout=args.timeout,
                )
            )

    # (d) failing call: subtitles on a timeline with no audio
    empty = pool.CreateEmptyTimeline("g014-empty")
    if empty:
        project.SetCurrentTimeline(empty)
        results.append(
            measure(
                "CreateSubtitlesFromAudio (empty timeline)",
                empty.CreateSubtitlesFromAudio,
                project.GetCreateSubtitlesFromAudioStatus,
                timeout=20,
            )
        )
        project.SetCurrentTimeline(tl) if tl else None
        pool.DeleteTimelines([empty])

    out = {
        "build": resolve.GetVersionString(),
        "interval_s": INTERVAL,
        "results": results,
        "manual_pending": [
            "(f) UI-language dependence of JobStatus text",
            "(g) status after closing the project or switching timeline mid-run",
        ],
    }
    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"job_states-{out['build']}.json").write_text(text)
    if args.commit:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "job_states.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
