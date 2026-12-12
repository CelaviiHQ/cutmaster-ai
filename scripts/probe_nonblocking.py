#!/usr/bin/env python3
"""How do the six non-blocking calls and their status getters behave on 21.2.1? (L0-G-014)

Runs in ``CutMaster-v7-Test`` on probe-owned media (bin ``L0-G014``, timeline
``L0-G014-T``, removed at the end). Speech comes from ``tests/fixtures/scratch/speech.wav``
and ``av_speech.mov`` (macOS ``say``; ``make_scratch_project.py --fixtures-only`` makes them).

Unlike the other probes this one does not hold the Resolve gate for its whole run: a
transcription can take minutes and every other agent shares Resolve. It holds the gate
for each call and for each status read (a *burst*), and sleeps between bursts with the
gate released, which is also how ``utils/jobwait`` polls.

Measured per kind: (a) seconds from call to return and the return value, (b) the
``JobStatus`` sequence sampled every 0.25 s (first sample, terminal value, whether it falls
back to 'Inactive' and when), (c) the keys in each state, (d) the status before any call and
after a failing call (subtitles on an empty timeline), (e) a second start while one runs,
(g) switching the current timeline mid-run (scene cuts), (h) whether the clip form and the
Folder form of ``TranscribeAudio`` share one status. Recorded as manual: (f) UI-language
dependence of the status text (this Resolve is English), what closing the project does.

Result: ``.probe/job_states-<build>.json`` (``--commit`` copies it to
``src/cutmaster_ai/ledger/data/job_states.json``, which replaces the seed in
``utils/jobwait.py``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import (  # noqa: E402
    DATA_DIR,
    PROBE_DIR,
    ROOT,
    connect,
    delete_timelines_named,
    find_clip,
    folder_named,
    open_scratch,
    safe,
    timelines_by_name,
)

PREFIX = "L0-G014"
FIXTURES = ROOT / "tests" / "fixtures" / "scratch"
TERMINAL = {"Complete", "Cancelled", "Failed", "Error", "Render Complete", "Render Failed"}
INTERVAL = 0.25


@contextlib.contextmanager
def burst(label: str, deadline: float = 90.0):
    """One short gated session: gate held, scratch project required, then released."""
    from cutmaster_ai.resolve_gate import hold

    with hold(f"probe:G-014:{label}", timeout=900, deadline=deadline):
        resolve = connect()
        yield resolve, open_scratch(resolve)


def sample(getter, until_s: float, tail_s: float = 6.0, hook=None) -> dict:
    """Poll ``getter(project)`` every 0.25 s until a terminal state (plus ``tail_s``) or timeout."""
    t0 = time.monotonic()
    changes, last, first, terminal_at = [], None, None, None
    while time.monotonic() - t0 < until_s:
        with burst("poll", 30) as (_, project):
            st = safe(getter, project)
        value = st.get("value") if st["ok"] else st
        js = value.get("JobStatus") if isinstance(value, dict) else repr(value)
        now = round(time.monotonic() - t0, 2)
        if first is None:
            first = {"t": now, "value": value}
        key = (js, tuple(sorted(value)) if isinstance(value, dict) else None)
        if key != last:
            changes.append(
                {
                    "t": now,
                    "JobStatus": js,
                    "keys": sorted(value) if isinstance(value, dict) else None,
                    "percent": value.get("CompletionPercentage")
                    if isinstance(value, dict)
                    else None,
                    "raw": value if isinstance(value, dict) else None,
                }
            )
            last = key
            if hook:
                hook(changes[-1])
        if js in TERMINAL and terminal_at is None:
            terminal_at = time.monotonic()
        if terminal_at and time.monotonic() - terminal_at > tail_s:
            break
        time.sleep(INTERVAL)
    return {
        "first_sample": first,
        "changes": changes,
        "ended_on": changes[-1]["JobStatus"] if changes else None,
        "timed_out": terminal_at is None and time.monotonic() - t0 >= until_s,
    }


def measure(
    name, start, getter, *, second_start=None, timeout=120, hook=None, prepare=None
) -> dict:
    out: dict = {"kind": name}
    with burst(f"{name}:before") as (_, project):
        out["status_before_any_call"] = safe(getter, project)
        if prepare:
            prepare(project)
    with burst(f"{name}:start") as (_, project):
        t = time.monotonic()
        r = safe(start, project)
        out["call"] = {
            "ok": r["ok"],
            "returned": repr(r.get("value", r.get("error")))[:160],
            "seconds_to_return": round(time.monotonic() - t, 3),
        }
    if second_start:
        with burst(f"{name}:second") as (_, project):
            r2 = safe(second_start, project)
        out["second_start_while_running"] = {
            "returned": repr(r2.get("value", r2.get("error")))[:160]
        }
    out["sampled"] = sample(getter, timeout, hook=hook)
    return out


def setup() -> dict:
    """Probe-owned bin and timeline; returns the ids needed later."""
    for name in ("speech.wav", "av_speech.mov"):
        if not (FIXTURES / name).exists():
            sys.exit(f"missing fixture {name}: run make_scratch_project.py --fixtures-only")
    with burst("setup", 180) as (resolve, project):
        pool = project.GetMediaPool()
        root = pool.GetRootFolder()
        bin_ = folder_named(pool, PREFIX) or pool.AddSubFolder(root, PREFIX)
        pool.SetCurrentFolder(bin_)
        paths = [FIXTURES / n for n in ("red_24.mov", "blue_24.mov", "av_speech.mov", "speech.wav")]
        pool.ImportMedia([str(p) for p in paths])
        clips = {c.GetName(): c for c in bin_.GetClipList() or []}
        delete_timelines_named(project, pool, PREFIX)
        tl = pool.CreateTimelineFromClips(
            f"{PREFIX}-T",
            [{"mediaPoolItem": clips[n]} for n in ("red_24.mov", "blue_24.mov", "av_speech.mov")],
        )
        if not tl:
            sys.exit("could not build the probe timeline")
        pool.SetCurrentFolder(root)
        return {"timeline": tl.GetName(), "clips": sorted(clips)}


def timeline(project, suffix="T"):
    tl = timelines_by_name(project).get(f"{PREFIX}-{suffix}")
    project.SetCurrentTimeline(tl)
    assert project.GetCurrentTimeline().GetName() == f"{PREFIX}-{suffix}"
    return tl


def clip(project, name):
    pool = project.GetMediaPool()
    return find_clip(pool, PREFIX, name)


def cleanup() -> None:
    with burst("cleanup", 120) as (_, project):
        pool = project.GetMediaPool()
        other = next(
            (t for n, t in timelines_by_name(project).items() if not n.startswith(PREFIX)), None
        )
        if other:
            project.SetCurrentTimeline(other)
        delete_timelines_named(project, pool, PREFIX)
        bin_ = folder_named(pool, PREFIX)
        if bin_:
            clips = bin_.GetClipList() or []
            if clips:
                pool.DeleteClips(clips)
            pool.SetCurrentFolder(pool.GetRootFolder())
            pool.DeleteFolders([bin_])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--timeout", type=float, default=150)
    ap.add_argument("--only", help="comma-separated kinds to run (default: all)")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    built = setup()
    results = []
    with burst("version", 30) as (resolve, project):
        build_id = resolve.GetVersionString()
        started_on = project.GetCurrentTimeline().GetName()
    marker_blue = None

    def want(kind):
        return only is None or kind in only

    try:
        if want("transcribe"):
            speech = lambda p: clip(p, "speech.wav")  # noqa: E731
            results.append(
                measure(
                    "TranscribeAudio (MediaPoolItem)",
                    lambda p: speech(p).TranscribeAudio(),
                    lambda p: p.GetTranscribeAudioStatus(),
                    second_start=lambda p: speech(p).TranscribeAudio(),
                    timeout=args.timeout,
                )
            )
            with burst("transcript-readback") as (_, project):
                tr = safe(lambda: speech(project).GetTranscription())
                results[-1]["transcription_readback"] = {
                    "ok": tr["ok"],
                    "type": type(tr.get("value")).__name__,
                    "keys": sorted(tr["value"])
                    if tr["ok"] and isinstance(tr.get("value"), dict)
                    else None,
                    "segments": len(tr["value"].get("segments", []))
                    if tr["ok"] and isinstance(tr.get("value"), dict)
                    else None,
                }
                safe(lambda: speech(project).ClearTranscription())
            folder_form = measure(
                "TranscribeAudio (Folder)",
                lambda p: folder_named(p.GetMediaPool(), PREFIX).TranscribeAudio(),
                lambda p: p.GetTranscribeAudioStatus(),
                timeout=args.timeout,
            )
            folder_form["note"] = "read through the same getter as the clip form: one shared status"
            results.append(folder_form)
        if want("slate"):
            with burst("marker-constant") as (resolve, _):
                marker_blue = resolve.MARKER_BLUE
            results.append(
                measure(
                    "AnalyzeForSlate",
                    lambda p: clip(p, "av_speech.mov").AnalyzeForSlate(marker_blue),
                    lambda p: p.GetAnalyzeForSlateStatus(),
                    timeout=args.timeout,
                )
            )
        if want("scene_cuts"):
            switched = {}

            def switch_hook(change):
                if change["JobStatus"] == "Analyzing" and not switched:
                    with burst("switch-mid-run") as (_, project):
                        other = next(
                            t
                            for n, t in timelines_by_name(project).items()
                            if not n.startswith(PREFIX)
                        )
                        switched["to"] = other.GetName()
                        switched["returned"] = project.SetCurrentTimeline(other)
                        cur = project.GetCurrentTimeline()
                        switched["current_after"] = cur.GetName() if cur else None

            results.append(
                measure(
                    "DetectSceneCuts",
                    lambda p: timeline(p).DetectSceneCuts(),
                    lambda p: p.GetDetectSceneCutsStatus(),
                    second_start=lambda p: timelines_by_name(p)[f"{PREFIX}-T"].DetectSceneCuts(),
                    timeout=args.timeout,
                    hook=switch_hook,
                )
            )
            results[-1]["switched_timeline_mid_run"] = switched or "never saw 'Analyzing'"
        if want("subtitles"):
            results.append(
                measure(
                    "CreateSubtitlesFromAudio",
                    lambda p: timeline(p).CreateSubtitlesFromAudio(),
                    lambda p: p.GetCreateSubtitlesFromAudioStatus(),
                    second_start=lambda p: timelines_by_name(p)[
                        f"{PREFIX}-T"
                    ].CreateSubtitlesFromAudio(),
                    timeout=args.timeout,
                )
            )
            with burst("subtitle-readback") as (_, project):
                tl = timeline(project)
                results[-1]["subtitle_items_after"] = [
                    (i.GetName(), i.GetStart(), i.GetEnd())
                    for i in (tl.GetItemListInTrack("subtitle", 1) or [])[:5]
                ]
        if want("smart_reframe"):
            results.append(
                measure(
                    "SmartReframe",
                    lambda p: (timeline(p).GetItemListInTrack("video", 1) or [None])[
                        0
                    ].SmartReframe(),
                    lambda p: p.GetSmartReframeStatus(),
                    timeout=args.timeout,
                )
            )
        if want("quick_export"):
            from cutmaster_ai.resolve import resolve_safe_dir_ex

            outdir = (
                Path(resolve_safe_dir_ex(str(Path.home() / "Documents" / "resolve-exports"))[0])
                / "l0-g014"
            )
            outdir.mkdir(parents=True, exist_ok=True)
            with burst("presets") as (_, project):
                presets = safe(project.GetQuickExportRenderPresets)
            preset = presets["value"][0] if presets["ok"] and presets["value"] else None
            if preset:
                row = measure(
                    "RenderWithQuickExport",
                    lambda p: (
                        timeline(p),
                        p.RenderWithQuickExport(
                            preset, {"TargetDir": str(outdir), "CustomName": "g014"}
                        ),
                    )[1],
                    lambda p: p.GetRenderWithQuickExportStatus(),
                    timeout=args.timeout,
                )
                row["preset"] = preset
                row["files"] = sorted(x.name for x in outdir.glob("*"))
                results.append(row)
            else:
                results.append({"kind": "RenderWithQuickExport", "skipped": repr(presets)})
            for x in outdir.glob("*"):
                x.unlink()
            outdir.rmdir()
        if want("quick_export_long"):
            from cutmaster_ai.resolve import resolve_safe_dir_ex

            outdir = (
                Path(resolve_safe_dir_ex(str(Path.home() / "Documents" / "resolve-exports"))[0])
                / "l0-g014-long"
            )
            outdir.mkdir(parents=True, exist_ok=True)
            with burst("long-timeline", 180) as (_, project):
                pool = project.GetMediaPool()
                av = find_clip(pool, PREFIX, "av_speech.mov")
                # CreateTimelineFromClips keeps one copy of a repeated clip, so append the rest
                long_tl = pool.CreateTimelineFromClips(f"{PREFIX}-long", [{"mediaPoolItem": av}])
                project.SetCurrentTimeline(long_tl)
                pool.AppendToTimeline([{"mediaPoolItem": av} for _ in range(79)])
                presets = safe(project.GetQuickExportRenderPresets)
                preset = presets["value"][0] if presets["ok"] and presets["value"] else None
                length = long_tl.GetEndFrame() - long_tl.GetStartFrame() if long_tl else None
            if long_tl and preset:
                row = measure(
                    "RenderWithQuickExport (about 10 minutes of timeline)",
                    lambda p: (
                        timeline(p, "long"),
                        p.RenderWithQuickExport(
                            preset, {"TargetDir": str(outdir), "CustomName": "g014long"}
                        ),
                    )[1],
                    lambda p: p.GetRenderWithQuickExportStatus(),
                    timeout=args.timeout,
                )
                row["timeline_frames"] = length
                row["files"] = sorted(f"{x.name} {x.stat().st_size}" for x in outdir.glob("*"))
                results.append(row)
            for x in outdir.glob("*"):
                x.unlink()
            outdir.rmdir()
        if want("subtitles_empty"):
            with burst("empty-timeline") as (_, project):
                pool = project.GetMediaPool()
                empty = pool.CreateEmptyTimeline(f"{PREFIX}-empty")
                project.SetCurrentTimeline(empty)
            results.append(
                measure(
                    "CreateSubtitlesFromAudio (empty timeline)",
                    lambda p: timelines_by_name(p)[f"{PREFIX}-empty"].CreateSubtitlesFromAudio(),
                    lambda p: p.GetCreateSubtitlesFromAudioStatus(),
                    timeout=30,
                )
            )
    finally:
        with burst("restore") as (_, project):
            tl = timelines_by_name(project).get(started_on)
            if tl:
                project.SetCurrentTimeline(tl)
        cleanup()

    out = {
        "build": build_id,
        "interval_s": INTERVAL,
        "setup": built,
        "results": results,
        "manual_pending": [
            "(f) UI-language dependence of JobStatus text (this Resolve's UI is English)",
            "(g) closing the project mid-run: left alone, it would end every other agent's session",
        ],
    }
    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"job_states-{build_id}.json").write_text(text)
    if args.commit:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "job_states.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
