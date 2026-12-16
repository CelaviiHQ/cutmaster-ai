#!/usr/bin/env python3
"""Create the dedicated ``CutMaster-v7-Test`` project with known media (L0-G-006).

Every V3/V4 measurement of the v7 plan runs here, never in a production project.

  python scripts/make_scratch_project.py --fixtures-only     # ffmpeg files only; touches nothing in Resolve
  python scripts/make_scratch_project.py                     # dry run: prints what it would do
  python scripts/make_scratch_project.py --confirm-switch    # saves + leaves the open project, opens/creates the scratch one

Safety
  * The script refuses to touch any project whose name is not ``CutMaster-v7-Test``
    (it never deletes, closes-without-saving or modifies another project).
  * Switching projects disturbs whoever has the current one open: that is why
    ``--confirm-switch`` is required. The command that restores the previous
    project is printed first.
  * No Subtitle-type clipInfo is appended: it aborted Resolve on 21.1.2 (L8-G-001).
  * Idempotent: a second run reuses the project and every object it finds by name.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import ROOT, SCRATCH_PROJECT, connect, safe  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "scratch"
LAVFI = "testsrc2=size=640x360:rate={rate}:duration=6"

# name -> ffmpeg argument list (after "-y")
FIXTURE_SPECS: dict[str, list[str]] = {
    "red_24.mov": [
        "-f",
        "lavfi",
        "-i",
        "color=c=red:size=640x360:rate=24:duration=6",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "blue_24.mov": [
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:size=640x360:rate=24:duration=6",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "tc_2997.mov": [
        "-f",
        "lavfi",
        "-i",
        LAVFI.format(rate="30000/1001"),
        "-timecode",
        "04:18:37;25",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "film_23976.mov": [
        "-f",
        "lavfi",
        "-i",
        LAVFI.format(rate="24000/1001"),
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "tone_997.wav": [
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=997:duration=6",
        "-ar",
        "48000",
        "-ac",
        "1",
    ],
    "vfr.mov": [
        "-f",
        "lavfi",
        "-i",
        LAVFI.format(rate="30"),
        "-vf",
        "select='lt(mod(n,10),7)'",
        "-fps_mode",
        "vfr",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "collide/a/A001.mov": [
        "-f",
        "lavfi",
        "-i",
        "color=c=green:size=640x360:rate=24:duration=3",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "collide/b/A001.mov": [
        "-f",
        "lavfi",
        "-i",
        "color=c=yellow:size=640x360:rate=24:duration=3",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ],
    "collide/a/A001.wav": [
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-ar",
        "48000",
        "-ac",
        "1",
    ],
    "seq/seq_%03d.png": ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=1"],
}


SPEECH_TEXT = (
    "Hello. This is a short test of the cut master transcription. "
    "The quick brown fox jumps over the lazy dog. Thank you for listening."
)


def make_speech_fixtures(ffmpeg: str) -> list[Path]:
    """``speech.wav`` (macOS ``say``, 7.6 s) and ``av_speech.mov`` (gray video + that speech).

    The transcription, slate, subtitle and smart-reframe probes (L0-G-014) need real speech;
    a sine tone transcribes to nothing. Skipped quietly where ``say`` is not installed.
    """
    say = shutil.which("say")
    wav, mov = FIXTURES / "speech.wav", FIXTURES / "av_speech.mov"
    if wav.exists() and mov.exists():
        return [wav, mov]
    if not say:
        return []
    FIXTURES.mkdir(parents=True, exist_ok=True)
    aiff = FIXTURES / "speech.aiff"
    subprocess.run([say, "-o", str(aiff), SPEECH_TEXT], check=True)
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "48000", "-ac", "1", str(wav)],
        check=True,
    )
    aiff.unlink()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=640x360:rate=24:duration=12",
            "-i",
            str(wav),
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(mov),
        ],
        check=True,
    )
    return [wav, mov]


def make_fixtures() -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found on PATH")
    made = make_speech_fixtures(ffmpeg)
    for rel, args in FIXTURE_SPECS.items():
        out = FIXTURES / rel
        probe = out if "%" not in rel else FIXTURES / "seq" / "seq_001.png"
        if probe.exists():
            made.append(out)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", *args, str(out)], check=True)
        made.append(out)
    return made


def ensure_project(resolve, confirm: bool):
    pm = resolve.GetProjectManager()
    current = pm.GetCurrentProject()
    current_name = current.GetName() if current else None
    plan = {"previous_project": current_name, "restore": None}
    if current_name == SCRATCH_PROJECT:
        print(f"{SCRATCH_PROJECT} is already open: reusing it.")
        return pm, current, plan
    if current_name:
        plan["restore"] = f"resolve.GetProjectManager().LoadProject({current_name!r})"
        print(f"Currently open: {current_name!r}. To restore it afterwards:\n    {plan['restore']}")
    if not confirm:
        print(
            "DRY RUN: pass --confirm-switch to save the open project and open or create the scratch one."
        )
        return pm, None, plan
    if current and not pm.SaveProject():
        sys.exit(f"could not save {current_name!r}; not switching away from it.")
    exists = SCRATCH_PROJECT in (pm.GetProjectListInCurrentFolder() or [])
    project = pm.LoadProject(SCRATCH_PROJECT) if exists else pm.CreateProject(SCRATCH_PROJECT)
    if not project or project.GetName() != SCRATCH_PROJECT:
        sys.exit(f"could not open or create {SCRATCH_PROJECT!r}")
    print(
        f"{'Opened' if exists else 'Created'} {SCRATCH_PROJECT}. Saving immediately (a never-saved project loses preset writes)."
    )
    if not pm.SaveProject():
        sys.exit("SaveProject() returned False on the new scratch project")
    return pm, project, plan


def subfolder(pool, parent, name):
    for f in parent.GetSubFolderList() or []:
        if f.GetName() == name:
            return f
    return pool.AddSubFolder(parent, name)


def import_into(pool, folder, paths: list[Path]) -> list:
    pool.SetCurrentFolder(folder)
    have = {c.GetName() for c in folder.GetClipList() or []}
    todo = [p for p in paths if p.name not in have]
    return (pool.ImportMedia([str(p) for p in todo]) or []) if todo else []


def clip_named(folder, name):
    return next((c for c in folder.GetClipList() or [] if c.GetName() == name), None)


def build(project) -> dict:
    report: dict = {}
    pool = project.GetMediaPool()
    root = pool.GetRootFolder()
    footage, audio = subfolder(pool, root, "Footage"), subfolder(pool, root, "Audio")
    col_a, col_b = subfolder(pool, root, "CollideA"), subfolder(pool, root, "CollideB")
    report["import_footage"] = len(
        import_into(
            pool,
            footage,
            [
                FIXTURES / n
                for n in ("red_24.mov", "blue_24.mov", "tc_2997.mov", "film_23976.mov", "vfr.mov")
            ],
        )
    )
    report["import_audio"] = len(import_into(pool, audio, [FIXTURES / "tone_997.wav"]))
    report["import_collide_a"] = len(
        import_into(pool, col_a, [FIXTURES / "collide/a/A001.mov", FIXTURES / "collide/a/A001.wav"])
    )
    report["import_collide_b"] = len(import_into(pool, col_b, [FIXTURES / "collide/b/A001.mov"]))
    pool.SetCurrentFolder(root)
    seq = safe(
        lambda: pool.ImportMedia(
            [{"FilePath": str(FIXTURES / "seq" / "seq_%03d.png"), "StartIndex": 1, "EndIndex": 24}]
        )
    )
    report["image_sequence"] = seq["ok"] and bool(seq["value"]) or seq

    existing = {
        project.GetTimelineByIndex(i).GetName()
        for i in range(1, (project.GetTimelineCount() or 0) + 1)
    }
    specs = [
        ("T1", "23.976", "01:00:00:00", "film_23976.mov"),
        ("T2", "29.97", "01:00:00:00", "tc_2997.mov"),
        ("T3", "24", "10:00:00:00", "red_24.mov"),
    ]
    timelines = {}
    for name, fps, start_tc, clip in specs:
        if name in existing:
            continue
        project.SetSettings(
            {"timelineFrameRate": fps, "timelineDropFrameTimecode": "1" if fps == "29.97" else "0"}
        )
        tl = pool.CreateEmptyTimeline(name, start_tc) or pool.CreateEmptyTimeline(name)
        report[f"create_{name}"] = bool(tl)
        if tl:
            project.SetCurrentTimeline(tl)
            c = clip_named(footage, clip)
            report[f"append_{name}"] = (
                len(pool.AppendToTimeline([{"mediaPoolItem": c}]) or []) if c else "clip missing"
            )
            timelines[name] = tl
    tl1 = timelines.get("T1")
    if tl1:  # decorations only on first creation
        project.SetCurrentTimeline(tl1)
        c = clip_named(footage, "red_24.mov")
        if c:
            pool.AppendToTimeline([{"mediaPoolItem": c}])
        report["generator"] = safe(tl1.InsertGeneratorIntoTimeline, "Solid Color")["ok"]
        report["title"] = safe(tl1.InsertTitleIntoTimeline, "Text")["ok"]
        items = tl1.GetItemListInTrack("video", 1) or []
        if items:
            it = items[0]
            report["transition"] = safe(
                it.AddTransition,
                {
                    "type": "Cross Dissolve",
                    "category": "simple",
                    "position": "end",
                    "alignment": "center",
                    "duration": 12,
                },
            )["ok"]
            report["marker"] = safe(tl1.AddMarker, 24, "Blue", "scratch", "marker note", 1)["ok"]
            report["item_marker"] = safe(it.AddMarker, 12, "Red", "item", "item marker", 1)["ok"]
            report["version"] = safe(it.AddVersion, "v2", 0)["ok"]
            groups = project.GetColorGroupsList() or []
            group = next(
                (g for g in groups if g.GetName() == "CM-Group"), None
            ) or project.AddColorGroup("CM-Group")
            report["color_group"] = safe(it.AssignToColorGroup, group)["ok"]
            report["fusion_comp"] = safe(it.AddFusionComp)["ok"]
    gallery = project.GetGallery()
    if gallery and not (gallery.GetGalleryPowerGradeAlbums() or []):
        report["powergrade_album"] = safe(gallery.CreateGalleryPowerGradeAlbum)["ok"]
    return report


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--fixtures-only", action="store_true")
    ap.add_argument("--confirm-switch", action="store_true")
    args = ap.parse_args()
    files = make_fixtures()
    print(f"{len(files)} fixture files under {FIXTURES.relative_to(ROOT)}")
    if args.fixtures_only:
        return 0
    from cutmaster_ai.resolve_gate import hold

    with hold("make_scratch_project", timeout=900, deadline=300):
        resolve = connect()
        pm, project, plan = ensure_project(resolve, args.confirm_switch)
        if project is None:
            return 0
        pool = project.GetMediaPool()
        folder, timeline = pool.GetCurrentFolder(), project.GetCurrentTimeline()
        report = build(project)
        # the build moves the current bin and timeline; put them back for whoever is working
        for restore in (
            lambda: folder and pool.SetCurrentFolder(folder),
            lambda: timeline and project.SetCurrentTimeline(timeline),
        ):
            safe(restore)
        pm.SaveProject()
    print(json.dumps({"plan": plan, "report": report}, indent=1, default=str))
    print(
        "\nGUI-only items left for the operator:\n"
        "  - open the Gallery panel on the Color page (ExportStills needs it) and grab a still\n"
        "  - Magic Mask: click-through creation cannot be scripted\n"
        "  - grab a still with Timeline.GrabStill() from the Color page (needs a page switch)\n"
        f"Restore the previous project with:  {plan['restore']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
