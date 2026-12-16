"""L0-F-050 V3: ``utils.jobwait.run_and_wait`` against the real non-blocking calls (21.2.1.7).

Media: ``speech.wav`` and ``av_speech.mov`` (macOS ``say``) imported into a probe-owned bin.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cutmaster_ai.utils import jobwait

pytestmark = pytest.mark.live

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "scratch"
BIN = "L0-live-jobs"


@pytest.fixture
def media(scratch):
    import _resolve_conn as rc

    resolve, project, pool = scratch
    for name in ("speech.wav", "av_speech.mov"):
        if not (FIXTURES / name).exists():
            pytest.skip(
                f"fixture {name} missing: run scripts/make_scratch_project.py --fixtures-only"
            )
    root = pool.GetRootFolder()
    bin_ = rc.folder_named(pool, BIN) or pool.AddSubFolder(root, BIN)
    start = pool.GetCurrentFolder()
    pool.SetCurrentFolder(bin_)
    pool.ImportMedia([str(FIXTURES / n) for n in ("speech.wav", "av_speech.mov")])
    pool.SetCurrentFolder(start)
    clips = {c.GetName(): c for c in bin_.GetClipList() or []}
    try:
        yield resolve, project, pool, clips
    finally:
        pool.SetCurrentFolder(root)
        left = bin_.GetClipList() or []
        if left:
            pool.DeleteClips(left)
        pool.DeleteFolders([bin_])


def test_scene_cuts_subtitles_and_their_failures_through_run_and_wait(media, evidence):
    resolve, project, pool, clips = media
    tl = pool.CreateTimelineFromClips("L0-live-jw", [{"mediaPoolItem": clips["av_speech.mov"]}])
    project.SetCurrentTimeline(tl)

    cuts = jobwait.run_and_wait(
        lambda: tl.DetectSceneCuts(), "scene_cuts", timeout=60, project=project
    )
    assert cuts["state"] == "complete" and cuts["started"], cuts

    subs = jobwait.run_and_wait(
        lambda: tl.CreateSubtitlesFromAudio(), "subtitles", timeout=90, project=project
    )
    assert subs["state"] == "complete", subs
    assert len(tl.GetItemListInTrack("subtitle", 1) or []) >= 3

    empty = pool.CreateEmptyTimeline("L0-live-jw-empty")
    project.SetCurrentTimeline(empty)
    failed = jobwait.run_and_wait(
        lambda: empty.CreateSubtitlesFromAudio(), "subtitles", timeout=30, project=project
    )
    assert failed["state"] == "not-started" and "no audio" in failed["error"], failed

    slate = jobwait.run_and_wait(
        lambda: clips["av_speech.mov"].AnalyzeForSlate(resolve.MARKER_BLUE),
        "slate",
        timeout=30,
        project=project,
    )
    assert slate["state"] == "not-started" and "not installed" in slate["error"], slate
    evidence(
        "L0-F-050",
        scene_cuts={"state": cuts["state"], "elapsed": round(cuts["elapsed"], 1)},
        subtitles={"state": subs["state"], "elapsed": round(subs["elapsed"], 1)},
        subtitles_without_audio={"state": failed["state"], "error": failed["error"]},
        slate_without_package={"state": slate["state"], "error": slate["error"]},
    )


def test_transcribe_through_run_and_wait(media, evidence):
    _, project, _, clips = media
    speech = clips["speech.wav"]
    rec = jobwait.run_and_wait(
        lambda: speech.TranscribeAudio(), "transcribe", timeout=120, project=project
    )
    assert rec["state"] == "complete", rec
    seg = speech.GetTranscription()
    assert seg and seg.get("segments")
    speech.ClearTranscription()
    evidence(
        "L0-F-050",
        transcribe={
            "state": rec["state"],
            "elapsed": round(rec["elapsed"], 1),
            "status": rec["status"],
        },
        segments=len(seg["segments"]),
    )
