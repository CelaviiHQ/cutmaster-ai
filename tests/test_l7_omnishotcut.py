"""OmniShotCut (#1 shot cuts): events from shots, windowing, the dispatcher, the safe loader.

Offline: no weights are downloaded and no real network is needed except the loader tests, which
build the network with random weights (torch and torchvision, no download) and skip without them.
The one test that runs the real checkpoint is gated on ``CUTMASTER_REAL_MODELS=1``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from test_l7_matting import wait_for
from test_l7_shots import frame_difference, make_cut_video, snapshot_global_state

from cutmaster_ai.config import mcp
from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import jobs, model_register, omnishotcut, transnet
from cutmaster_ai.workflows import shots

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
)

GENERAL, DISSOLVE, WIPE, PUSH = 0, 1, 2, 3
NEW_START, HARD_CUT, SOURCE, TRANSITION, JUMP = 0, 1, 2, 3, 4


def shot(start, end, intra=GENERAL, inter=HARD_CUT, confidence=0.9, intra_confidence=None):
    return {
        "start": start,
        "end": end,
        "intra": intra,
        "inter": inter,
        "confidence": confidence,
        "intra_confidence": confidence if intra_confidence is None else intra_confidence,
    }


def opening(end):
    return shot(0, end, GENERAL, NEW_START, None)


# ---------------------------------------------------------------------------
# find_events: shots in, events out
# ---------------------------------------------------------------------------


def test_hard_cut_and_sudden_jump_are_cut_and_jump_on_the_first_frame_of_the_new_shot():
    shots_ = [opening(50), shot(50, 90, inter=HARD_CUT), shot(90, 200, inter=JUMP, confidence=0.84)]
    assert omnishotcut.find_events(shots_, 200) == [
        {"frame": 50, "confidence": 0.9, "kind": "cut"},
        {"frame": 90, "confidence": 0.84, "kind": "jump"},
    ]


def test_a_transition_and_its_follower_are_one_event_with_a_span_and_a_name():
    shots_ = [
        opening(100),
        shot(100, 112, intra=WIPE, inter=SOURCE, confidence=0.95),
        shot(112, 300, intra=GENERAL, inter=TRANSITION, confidence=0.99),
    ]
    events = omnishotcut.find_events(shots_, 300)
    assert events == [
        {
            "frame": 105,
            "confidence": 0.95,
            "kind": "dissolve",
            "transition": "wipe",
            "start": 100,
            "end": 111,
        }
    ]


def test_the_opening_shot_a_new_start_and_a_source_with_no_transition_are_not_events():
    shots_ = [
        opening(3),
        shot(3, 96, intra=GENERAL, inter=SOURCE),  # the false start the network draws near frame 2
        shot(96, 100, inter=HARD_CUT),
        shot(100, 200, inter=HARD_CUT),
    ]
    assert [e["frame"] for e in omnishotcut.find_events(shots_, 200)] == [96, 100]
    assert omnishotcut.find_events([opening(30)], 30) == []


def test_a_cut_or_jump_one_or_two_frames_in_is_an_event_not_dropped():
    shots_ = [opening(1), shot(1, 2, inter=JUMP), shot(2, 50, inter=HARD_CUT), shot(50, 60)]
    assert [(e["frame"], e["kind"]) for e in omnishotcut.find_events(shots_, 60)] == [
        (1, "jump"),
        (2, "cut"),
        (50, "cut"),
    ]


def test_events_outside_the_range_are_dropped_and_the_rest_are_numbered_from_its_start():
    shots_ = [opening(30), shot(30, 60), shot(60, 90, inter=JUMP), shot(90, 120)]
    events = omnishotcut.find_events(shots_, 120, lo=40, hi=90)
    assert [(e["frame"], e["kind"]) for e in events] == [(20, "jump")]  # 30 and 90 are outside
    assert [e["frame"] for e in omnishotcut.find_events(shots_, 120, lo=60, hi=91)] == [0, 30]


def test_a_transition_that_sticks_out_of_the_range_is_clipped_to_it_and_partial():
    shots_ = [
        opening(30),
        shot(30, 42, intra=DISSOLVE, inter=SOURCE),
        shot(42, 100, inter=TRANSITION),
    ]
    (inside,) = omnishotcut.find_events(shots_, 100, lo=20, hi=80)
    assert (inside["start"], inside["end"]) == (10, 21) and "partial" not in inside
    (starts_before,) = omnishotcut.find_events(shots_, 100, lo=36, hi=80)  # range begins mid-way
    assert (starts_before["start"], starts_before["end"], starts_before["frame"]) == (0, 5, 2)
    assert starts_before["partial"] is True
    (ends_after,) = omnishotcut.find_events(shots_, 100, lo=0, hi=36)  # range ends mid-way
    assert (ends_after["start"], ends_after["end"]) == (30, 35) and ends_after["partial"] is True
    assert omnishotcut.find_events(shots_, 100, lo=42, hi=80) == []  # over before the range


def test_a_transition_is_as_sure_as_the_less_sure_of_its_two_probabilities():
    for inter_p, intra_p in ((0.95, 0.4), (0.4, 0.95)):
        shots_ = [
            opening(50),
            shot(50, 60, intra=PUSH, inter=SOURCE, confidence=inter_p, intra_confidence=intra_p),
            shot(60, 100, inter=TRANSITION),
        ]
        assert omnishotcut.find_events(shots_, 100)[0]["confidence"] == 0.4
        assert omnishotcut.find_events(shots_, 100, 0.5) == []
    cut = [opening(50), shot(50, 100, confidence=0.95, intra_confidence=0.1)]
    assert omnishotcut.find_events(cut, 100)[0]["confidence"] == 0.95  # a cut ignores the intra one


def test_the_media_edges_flag_partial_and_the_inside_of_a_longer_file_does_not():
    weak = [opening(5), shot(5, 100, confidence=0.5)]
    assert omnishotcut.find_events(weak, 100)[0]["partial"] is True
    assert "partial" not in omnishotcut.find_events(weak, 100, edge_start=False)[0]
    end = [opening(95), shot(95, 100, intra=DISSOLVE, inter=SOURCE)]
    assert omnishotcut.find_events(end, 100)[0]["partial"] is True
    assert "partial" not in omnishotcut.find_events(end, 100, edge_end=False)[0]


def test_padding_and_orphan_followers_are_not_events():
    shots_ = [
        opening(40),
        shot(40, 80, inter=TRANSITION),  # a follower with no transition before it
        shot(80, 90, intra=8, inter=SOURCE),  # padding intra
        shot(90, 100, inter=5),  # padding inter
    ]
    assert omnishotcut.find_events(shots_, 100) == []


def test_a_transition_touching_either_end_is_partial_and_a_central_one_is_not():
    n = 200
    at_start = [
        opening(1),
        shot(1, 12, intra=DISSOLVE, inter=SOURCE),
        shot(12, n, inter=TRANSITION),
    ]
    at_end = [opening(150), shot(150, n, intra=DISSOLVE, inter=SOURCE)]
    middle = [
        opening(100),
        shot(100, 110, intra=DISSOLVE, inter=SOURCE),
        shot(110, n, inter=TRANSITION),
    ]
    assert omnishotcut.find_events(at_start, n)[0]["partial"] is True
    assert omnishotcut.find_events(at_end, n)[0]["partial"] is True
    assert "partial" not in omnishotcut.find_events(middle, n)[0]


def test_a_weak_cut_near_either_end_is_partial_and_a_sure_or_central_one_is_not():
    n = 100
    weak_start = [opening(5), shot(5, n, inter=HARD_CUT, confidence=0.5)]
    weak_end = [opening(95), shot(95, n, inter=JUMP, confidence=0.5)]
    sure = [opening(5), shot(5, n, inter=HARD_CUT, confidence=0.95)]
    centre = [opening(50), shot(50, n, inter=HARD_CUT, confidence=0.5)]
    assert omnishotcut.find_events(weak_start, n)[0]["partial"] is True
    assert omnishotcut.find_events(weak_end, n)[0]["partial"] is True
    assert "partial" not in omnishotcut.find_events(sure, n)[0]
    assert "partial" not in omnishotcut.find_events(centre, n)[0]


def test_the_threshold_drops_weaker_events_and_none_keeps_all():
    shots_ = [opening(30), shot(30, 60, confidence=0.6), shot(60, 100, inter=JUMP, confidence=0.9)]
    assert len(omnishotcut.find_events(shots_, 100)) == 2
    assert [e["frame"] for e in omnishotcut.find_events(shots_, 100, 0.7)] == [60]


# ---------------------------------------------------------------------------
# Windowing: the authors' algorithm, with a fake network
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 99, 100, 101, 190, 250, 1000])
def test_the_windows_tile_the_frames_once(n):
    owned: list[int] = []
    for start, valid_start, valid_end, valid_len in omnishotcut._windows(n):
        assert valid_len == min(100, n - start)
        owned += range(max(valid_start, 0) + (1 if valid_start else 0), valid_end + 1)
    # every boundary position 1..n is owned by exactly one window (position 0 by none: it is the start)
    assert sorted(set(owned) | {0}) == list(range(0, n + 1))
    assert len(owned) == len(set(owned))


def fake_infer_for(cuts):
    """A network that sees the frame number (written into each frame; a padded window repeats the
    last one) and reports a hard cut wherever the frame is in ``cuts``: what each window would see."""

    def infer(chunk, device):
        number = chunk[:, 0, 0, 0].astype(int) - 1
        valid = int(np.argmax(number == number[-1])) + 1  # the padding repeats the last frame
        ends = [j for j in range(1, valid) if number[j] in cuts] + [valid]
        intra = np.zeros(24, int)
        inter = np.array([NEW_START] + [HARD_CUT] * 23)
        end = np.array(ends + [valid] * (24 - len(ends)))
        return intra, inter, end, np.full(24, 0.9), np.full(24, 0.8)

    return infer


def numbered_frames(n):
    frames = np.zeros((n, 96, 128, 3), np.uint8)
    frames[:, 0, 0, 0] = np.arange(n) + 1
    return frames


def test_a_boundary_in_the_overlap_is_found_once_and_everything_comes_in_order():
    # 250 frames: windows at 0, 90 and 180; the overlap halves split at 95 and 185 (95 and 185 belong
    # to the earlier window, 96 and 186 to the later one)
    cuts = [50, 95, 96, 120, 185, 186, 200]
    result = omnishotcut.predict(numbered_frames(250), "cpu", fake_infer_for(set(cuts)))
    assert [s["start"] for s in result] == [0, *cuts]
    assert [s["end"] for s in result] == [*cuts, 250]
    assert result[0]["inter"] == NEW_START and result[0]["confidence"] is None
    assert all(s["inter"] == HARD_CUT and s["confidence"] == pytest.approx(0.9) for s in result[1:])
    assert all(s["intra_confidence"] == pytest.approx(0.8) for s in result[1:])
    events = omnishotcut.find_events(result, 250)
    assert [e["frame"] for e in events] == cuts


def test_predict_reports_progress_once_per_window():
    calls = []
    omnishotcut.predict(
        numbered_frames(250), "cpu", fake_infer_for(set()), lambda *a: calls.append(a)
    )
    assert [(d, t) for d, t, _ in calls] == [(1, 3), (2, 3), (3, 3)] and calls[0][2]


def test_a_short_range_is_padded_and_a_cutless_one_is_a_single_shot():
    result = omnishotcut.predict(numbered_frames(7), "cpu", fake_infer_for(set()))
    assert result == [shot(0, 7, GENERAL, NEW_START, None)]
    result = omnishotcut.predict(numbered_frames(2), "cpu", fake_infer_for({1}))
    assert [(s["start"], s["end"]) for s in result] == [(0, 1), (1, 2)]


# ---------------------------------------------------------------------------
# detect_cuts and the tool: ranges, the injected network, the dispatcher
# ---------------------------------------------------------------------------


def two_cut_fake(frames, device):
    return [opening(10), shot(10, 24, inter=JUMP), shot(24, len(frames), intra=PUSH, inter=SOURCE)]


def test_detect_cuts_returns_the_events_the_model_and_offsets_from_the_first_frame(tmp_path):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14, 8])  # 32 frames
    res = omnishotcut.detect_cuts(video, predictor=two_cut_fake, device="cpu")
    assert res["model"] == omnishotcut.MODEL_ID and res["frames"] == 32 and res["device"] == "cpu"
    assert [(c["frame"], c["kind"]) for c in res["cuts"]] == [(10, "jump"), (27, "dissolve")]
    assert res["cuts"][1]["transition"] == "push" and res["notes"] == []


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"threshold": 0.01}, "between 0.05 and 0.95"),
        ({"threshold": "high"}, "must be a number"),
        ({"first": 99}, "outside the file"),
        ({"first": 0, "count": 1}, "at least 2 frames"),
        ({"first": 0, "count": omnishotcut.MAX_FRAMES + 1}, "limit of one call"),
        ({"first": 20, "count": 10}, "only"),
    ],
)
def test_bad_ranges_and_thresholds_are_refused_before_the_network_runs(tmp_path, kwargs, message):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    seen = []

    def predictor(frames, device):
        seen.append(device)
        return [opening(len(frames))]

    with pytest.raises(InvalidAddress, match=message):
        omnishotcut.detect_cuts(video, predictor=predictor, device="cpu", **kwargs)
    assert seen == []


def test_frames_are_decoded_at_the_networks_size(tmp_path):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14], size="320x180")
    got = []

    def predictor(frames, device):
        got.append(frames.shape)
        return [opening(len(frames))]

    omnishotcut.detect_cuts(video, predictor=predictor, device="cpu")
    assert got == [(24, 96, 128, 3)]


def changes(frames, device):
    """A stand-in network on the real decoded frames: a hard cut wherever the picture changes."""
    f = np.asarray(frames, dtype=np.float32)
    jump = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2, 3)) > 20
    starts = [0, *(int(i) + 1 for i in np.flatnonzero(jump))]
    return [
        shot(a, b, GENERAL, NEW_START if a == 0 else HARD_CUT, None if a == 0 else 0.9)
        for a, b in zip(starts, [*starts[1:], len(f)], strict=True)
    ]


@pytest.mark.parametrize("first", [94, 95, 96])
def test_a_cut_one_or_two_frames_into_the_range_is_found_with_context(tmp_path, first):
    video = make_cut_video(tmp_path / "v.mp4", [96, 60, 60])  # cuts at 96 and 156
    seen = []

    def spy(frames, device):
        seen.append(len(frames))
        return changes(frames, device)

    res = omnishotcut.detect_cuts(video, first, 40, predictor=spy, device="cpu")
    assert [c["frame"] + first for c in res["cuts"]] == [96]
    tail = min(omnishotcut.TAIL, 216 - first - 40)
    assert res["frames"] == 40 and seen == [first + 40 + tail]  # a lead-in and a tail were run too


def test_the_lead_in_and_the_tail_are_clamped_to_the_media(tmp_path):
    video = make_cut_video(tmp_path / "v.mp4", [30, 30])  # 60 frames, a cut at 30
    seen = []

    def spy(frames, device):
        seen.append(len(frames))
        return changes(frames, device)

    res = omnishotcut.detect_cuts(video, 3, 20, predictor=spy, device="cpu")  # lead 3, tail 37
    assert seen == [3 + 20 + 37] and res["cuts"] == []
    res = omnishotcut.detect_cuts(video, 40, 20, predictor=spy, device="cpu")  # to the file's end
    assert seen[-1] == 40 + 20 and res["frames"] == 20
    res = omnishotcut.detect_cuts(video, 28, None, predictor=spy, device="cpu")  # to the end
    assert [c["frame"] for c in res["cuts"]] == [2] and res["frames"] == 32
    long = make_cut_video(tmp_path / "long.mp4", [150, 150])
    omnishotcut.detect_cuts(long, 100, 20, predictor=spy, device="cpu")
    assert seen[-1] == omnishotcut.LEAD + 20 + omnishotcut.TAIL == 220


def test_a_range_that_starts_or_ends_inside_a_transition_still_reports_it_as_partial(tmp_path):
    video = make_cut_video(tmp_path / "v.mp4", [260])
    dissolve = (157, 167)  # file frames, inclusive

    def fake_for(first):
        lead = min(first, omnishotcut.LEAD)

        def predictor(frames, device):
            a = dissolve[0] - (first - lead)  # span coordinates
            b = dissolve[1] - (first - lead) + 1
            return [
                opening(a),
                shot(a, b, intra=DISSOLVE, inter=SOURCE, confidence=0.9),
                shot(b, len(frames), inter=TRANSITION),
            ]

        return predictor

    res = omnishotcut.detect_cuts(video, 160, 60, predictor=fake_for(160), device="cpu")
    (event,) = res["cuts"]
    assert (event["start"], event["end"]) == (0, 7) and event["partial"] is True  # 160..167
    assert event["transition"] == "dissolve"
    res = omnishotcut.detect_cuts(video, 150, 10, predictor=fake_for(150), device="cpu")
    (event,) = res["cuts"]
    assert (event["start"], event["end"]) == (7, 9) and event["partial"] is True  # 157..159
    res = omnishotcut.detect_cuts(video, 140, 60, predictor=fake_for(140), device="cpu")
    (event,) = res["cuts"]
    assert (event["start"], event["end"]) == (17, 27) and "partial" not in event


def available(monkeypatch, cached=True):
    monkeypatch.setattr(
        omnishotcut,
        "omnishotcut_status",
        lambda: {"available": True, "missing": [], "weights_cached": cached},
    )
    monkeypatch.setattr(omnishotcut, "_load_model", lambda device: None)
    monkeypatch.setattr(omnishotcut, "_FAILED", set())


def test_the_real_path_retries_mps_on_cpu_evicts_the_model_and_remembers(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    available(monkeypatch)
    calls = []

    def flaky(frames, device, progress=None):
        calls.append(device)
        if device == "mps":
            raise RuntimeError("no kernel")
        return [opening(len(frames)), shot(10, len(frames))]

    monkeypatch.setattr(omnishotcut, "predict", flaky)
    monkeypatch.setattr(omnishotcut, "_MODELS", {"mps": object(), "cpu": object()})
    res = omnishotcut.detect_cuts(video, device="mps")
    assert calls == ["mps", "cpu"] and res["device"] == "cpu"
    assert "repeated on cpu" in res["notes"][0] and [c["frame"] for c in res["cuts"]] == [10]
    assert set(omnishotcut._MODELS) == {"cpu"} and {"mps"} == omnishotcut._FAILED
    calls.clear()
    res = omnishotcut.detect_cuts(video, device="mps")  # remembered: straight to cpu
    assert calls == ["cpu"] and "failed earlier" in res["notes"][0]
    calls.clear()

    def broken(frames, device, progress=None):
        calls.append(device)
        raise RuntimeError("really broken")

    monkeypatch.setattr(omnishotcut, "predict", broken)
    with pytest.raises(RuntimeError, match="really broken"):
        omnishotcut.detect_cuts(video, device="cpu")
    assert calls == ["cpu"]


def test_the_job_progress_says_downloading_when_the_weights_are_not_cached(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    seen = []
    for cached, stage in ((False, "downloading"), (True, "loading")):
        available(monkeypatch, cached)
        monkeypatch.setattr(
            omnishotcut,
            "predict",
            lambda frames, device, progress=None: (
                progress(1, 1, "finding shots"),
                [opening(len(frames))],
            )[1],
        )
        seen.clear()
        omnishotcut.detect_cuts(video, device="cpu", progress=lambda *a: seen.append(a))
        assert stage in seen[0][2] and seen[-1] == (1, 1, "finding shots")


def test_the_job_reports_progress_and_a_stage_on_its_status(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    available(monkeypatch)
    ticks = []

    def predict(frames, device, progress=None):
        progress(2, 5, "finding shots")
        ticks.append(jobs.job_status(job["job_id"])["progress"])
        return [opening(len(frames))]

    monkeypatch.setattr(omnishotcut, "predict", predict)
    job = shots.find_shot_cuts(path=video, model="omnishotcut", device="cpu")
    assert wait_for(job["job_id"])["state"] == "done"
    assert ticks == [{"done": 2, "total": 5, "stage": "finding shots"}]


def test_device_choice(monkeypatch):
    assert omnishotcut.pick_device("mps") == "mps" and omnishotcut.pick_device("cpu") == "cpu"
    with pytest.raises(InvalidAddress, match="device must be"):
        omnishotcut.pick_device("tpu")
    assert omnishotcut.check_device("CPU") == "cpu"
    with pytest.raises(InvalidAddress, match="device must be"):
        omnishotcut.check_device("tpu")
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(omnishotcut, "_FAILED", set())
    monkeypatch.setattr(omnishotcut.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert omnishotcut.pick_device("auto") == "cpu"
    with pytest.raises(InvalidAddress, match="no CUDA device"):
        omnishotcut.pick_device("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert omnishotcut.pick_device("auto") == "mps"  # Apple silicon: the GPU is the default
    omnishotcut._FAILED.add("mps")
    assert omnishotcut.pick_device("auto") == "cpu"  # unless it failed here before
    omnishotcut._FAILED.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert omnishotcut.pick_device("cuda") == omnishotcut.pick_device("auto") == "cuda"
    monkeypatch.setattr(omnishotcut.sys, "platform", "darwin")  # a Mac has no CUDA, said up front
    with pytest.raises(InvalidAddress, match="not available on a Mac"):
        omnishotcut.check_device("cuda")


def test_the_last_window_is_padded_with_its_own_last_frame_not_black():
    seen = []

    def infer(chunk, device):
        seen.append(chunk.copy())
        return (np.zeros(24, int), np.zeros(24, int), np.full(24, 7), np.zeros(24), np.zeros(24))

    omnishotcut.predict(numbered_frames(7), "cpu", infer)
    assert (seen[0][7:] == seen[0][6]).all() and seen[0][6, 0, 0, 0] == 7


@pytest.mark.parametrize("version, ok", [("2.4.1", False), ("2.5.0", True), ("2.15.0+cpu", True)])
def test_an_old_torch_is_not_available(monkeypatch, version, ok):
    import importlib.metadata as md

    real = md.version
    monkeypatch.setattr(md, "version", lambda n: version if n == "torch" else real(n))
    status = omnishotcut.omnishotcut_status()
    assert ("torch>=2.5" not in status["missing"]) is ok
    assert status["available"] is (ok and not [m for m in status["missing"] if m != "torch>=2.5"])


def test_the_status_reports_what_is_missing_without_importing_torch(monkeypatch):
    status = omnishotcut.omnishotcut_status()
    assert set(status) == {"available", "missing", "weights_cached"}
    assert status["available"] == (not status["missing"])
    import importlib.util as iu

    real = iu.find_spec
    monkeypatch.setattr(
        iu, "find_spec", lambda name, *a: None if name == "torchvision" else real(name, *a)
    )
    status = omnishotcut.omnishotcut_status()
    assert not status["available"] and "torchvision" in status["missing"]


def both_installed(monkeypatch, omni=True, trans=True):
    monkeypatch.setattr(
        omnishotcut,
        "omnishotcut_status",
        lambda: {
            "available": omni,
            "missing": [] if omni else ["torchvision"],
            "weights_cached": True,
        },
    )
    monkeypatch.setattr(
        transnet,
        "transnet_status",
        lambda: {"available": trans, "missing": [] if trans else ["torch"]},
    )


def test_auto_runs_the_default_model_when_it_is_installed(monkeypatch):
    both_installed(monkeypatch)
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "omnishotcut")
    assert shots._resolve_model("auto", injected=False)[:2] == ("omnishotcut", [])
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "transnetv2")  # the one switch to flip it back
    assert shots._resolve_model("auto", injected=False)[:2] == ("transnetv2", [])
    assert shots._resolve_model("omnishotcut", injected=False)[:2] == ("omnishotcut", [])
    assert shots._resolve_model("OmniShotCut-v1.5", injected=False)[0] == "omnishotcut"


def test_auto_falls_back_to_transnetv2_with_a_note_that_says_how_to_get_omnishotcut(monkeypatch):
    both_installed(monkeypatch, omni=False)
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "omnishotcut")
    name, notes, _ = shots._resolve_model("auto", injected=False)
    assert name == "transnetv2" and len(notes) == 1
    assert "omnishotcut is not installed" in notes[0] and "cutmaster-ai[shots]" in notes[0]


def test_an_explicit_model_that_is_not_installed_is_refused_with_the_extra_named(monkeypatch):
    both_installed(monkeypatch, omni=False)
    with pytest.raises(omnishotcut.OmniShotCutUnavailable) as err:
        shots._resolve_model("omnishotcut", injected=False)
    assert err.value.code == "OMNISHOTCUT_UNAVAILABLE"
    assert "cutmaster-ai[shots]" in err.value.remediation and "211 MB" in err.value.remediation
    both_installed(monkeypatch, omni=False, trans=False)
    with pytest.raises(omnishotcut.OmniShotCutUnavailable):
        shots._resolve_model("auto", injected=False)
    both_installed(monkeypatch, trans=False)
    with pytest.raises(transnet.TransNetUnavailable):
        shots._resolve_model("transnetv2", injected=False)


def test_unavailable_errors_carry_the_instruction_in_the_message(monkeypatch):
    both_installed(monkeypatch, omni=False)
    with pytest.raises(
        omnishotcut.OmniShotCutUnavailable, match=r"pip install 'cutmaster-ai\[shots\]'"
    ):
        shots._resolve_model("omnishotcut", injected=False)
    both_installed(monkeypatch, trans=False)
    with pytest.raises(transnet.TransNetUnavailable, match=r"pip install 'cutmaster-ai\[shots\]'"):
        shots._resolve_model("transnetv2", injected=False)
    monkeypatch.setattr(
        omnishotcut,
        "omnishotcut_status",
        lambda: {"available": True, "missing": [], "weights_cached": False},
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(omnishotcut.OmniShotCutUnavailable) as err:
        shots._resolve_model("omnishotcut", injected=False)
    assert "unset HF_HUB_OFFLINE and run it once" in str(err.value)
    assert "model='transnetv2'" in str(err.value)


def test_a_failed_download_says_what_to_do_in_the_message(monkeypatch):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    def offline(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(omnishotcut.OmniShotCutUnavailable, match="unset HF_HUB_OFFLINE") as err:
        omnishotcut._weights_path()
    assert "transnetv2" in str(err.value)


def test_a_file_over_the_omnishotcut_limit_goes_to_transnetv2_on_auto_and_says_so(
    tmp_path, monkeypatch
):
    both_installed(monkeypatch)
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "omnishotcut")
    monkeypatch.setattr(omnishotcut, "MAX_FRAMES", 40)  # stand in for 10,000
    monkeypatch.setattr(transnet, "MAX_FRAMES", 100)
    monkeypatch.setattr(transnet, "_predict", frame_difference)
    video = make_cut_video(tmp_path / "v.mp4", [30, 30, 20])  # 80 frames
    started = shots.find_shot_cuts(path=video, device="cpu")
    assert started["model"] == "TransNetV2"
    assert "over omnishotcut's 40-frame limit" in started["note"]
    res = wait_for(started["job_id"])["result"]
    assert res["model"] == "TransNetV2" and [c["frame"] for c in res["cuts"]] == [30, 60]
    # inside the model's limit the default is kept; an explicit model is never swapped
    started = shots.find_shot_cuts(
        path=video, first_frame=30, last_frame=60, device="cpu", predictor=two_cut_fake
    )
    assert started["model"] == omnishotcut.MODEL_ID
    assert wait_for(started["job_id"])["state"] == "done"
    with pytest.raises(InvalidAddress, match=r"limit of one call.*model='transnetv2'"):
        shots.find_shot_cuts(path=video, model="omnishotcut", device="cpu")
    monkeypatch.setattr(transnet, "MAX_FRAMES", 50)  # over both limits: refused
    with pytest.raises(InvalidAddress, match="limit of one call"):
        shots.find_shot_cuts(path=video, device="cpu")


@pytest.mark.parametrize("model", ["auto", "omnishotcut", "transnetv2"])
def test_cuda_on_a_mac_is_refused_up_front_for_both_models(tmp_path, monkeypatch, model):
    both_installed(monkeypatch)
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    monkeypatch.setattr(omnishotcut.sys, "platform", "darwin")
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="not available on a Mac"):
        shots.find_shot_cuts(path=video, model=model, device="cuda")
    assert len(jobs.list_jobs()) == before


def test_the_start_note_gives_every_speed_with_where_it_was_measured(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    started = shots.find_shot_cuts(
        path=video, model="omnishotcut", device="cpu", predictor=two_cut_fake
    )
    assert "450 frames/s on mps" in started["note"]
    assert "75 frames/s on cpu (Apple M4 Pro under load" in started["note"]
    assert "about 450 frames/s on cpu" not in started["note"]


def test_a_bad_model_name_is_refused_before_a_job_starts(tmp_path):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="model must be"):
        shots.find_shot_cuts(path=video, model="shotgun")
    assert len(jobs.list_jobs()) == before


def test_auto_goes_to_transnetv2_when_the_weights_are_not_cached_and_the_hub_is_offline(
    monkeypatch,
):
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "omnishotcut")
    both_installed(monkeypatch)
    monkeypatch.setattr(
        omnishotcut,
        "omnishotcut_status",
        lambda: {"available": True, "missing": [], "weights_cached": False},
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert shots._resolve_model("auto", injected=False)[0] == "omnishotcut"  # it can download
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    name, notes, _ = shots._resolve_model("auto", injected=False)
    assert name == "transnetv2" and "HF_HUB_OFFLINE" in notes[0]
    with pytest.raises(omnishotcut.OmniShotCutUnavailable, match="HF_HUB_OFFLINE"):
        shots._resolve_model("omnishotcut", injected=False)
    monkeypatch.setattr(  # cached weights run offline
        omnishotcut,
        "omnishotcut_status",
        lambda: {"available": True, "missing": [], "weights_cached": True},
    )
    assert shots._resolve_model("auto", injected=False)[0] == "omnishotcut"


def failing_detect(*a, **k):
    raise omnishotcut.OmniShotCutUnavailable("could not get the weights: OSError: no network")


def test_auto_falls_back_to_transnetv2_in_the_job_when_the_download_fails(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14, 8])
    both_installed(monkeypatch)
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "omnishotcut")
    monkeypatch.setattr(omnishotcut, "detect_cuts", failing_detect)
    monkeypatch.setattr(transnet, "_predict", frame_difference)
    started = shots.find_shot_cuts(path=video, device="cpu")
    assert started["model"] == "omnishotcut-v1.5"
    res = wait_for(started["job_id"])["result"]
    assert res["model"] == "TransNetV2" and [c["frame"] for c in res["cuts"]] == [10, 24]
    assert "could not run" in res["notes"][0] and "no network" in res["notes"][0]
    # an explicit model does not fall back
    started = shots.find_shot_cuts(path=video, model="omnishotcut", device="cpu")
    snap = wait_for(started["job_id"])
    assert snap["state"] == "failed" and "no network" in snap["error"]


def test_transnetv2_output_is_what_it_was_and_an_omnishotcut_threshold_says_what_it_filters(
    tmp_path, monkeypatch
):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14, 8])
    monkeypatch.setattr(transnet, "transnet_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(transnet, "_predict", frame_difference)
    res = wait_for(shots.find_shot_cuts(path=video, model="transnetv2", device="cpu")["job_id"])[
        "result"
    ]
    assert res["model"] == "TransNetV2" and res["threshold"] == 0.5
    res = wait_for(
        shots.find_shot_cuts(
            path=video,
            model="omnishotcut",
            device="cpu",
            threshold=0.6,
            predictor=two_cut_fake,
        )["job_id"]
    )["result"]
    assert res["threshold"] == 0.6 and any(
        "different" in n or "not TransNetV2" in n for n in res["notes"]
    )
    assert all(c["confidence"] >= 0.6 for c in res["cuts"])


def test_the_tool_never_fetches_weights_or_imports_torch_on_the_calling_thread(
    tmp_path, monkeypatch
):
    import threading

    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    both_installed(monkeypatch)
    monkeypatch.setattr(
        omnishotcut,
        "omnishotcut_status",
        lambda: {"available": True, "missing": [], "weights_cached": False},
    )
    monkeypatch.setattr(omnishotcut, "_MODELS", {})
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    caller, threads = threading.get_ident(), []

    def fake_download(*a, **k):
        threads.append(threading.get_ident())
        raise OSError("no network in tests")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(
        omnishotcut,
        "pick_device",
        lambda d: (
            pytest.fail("device resolved on the tool's thread")
            if threading.get_ident() == caller
            else "cpu"
        ),
    )
    started = shots.find_shot_cuts(path=video, model="omnishotcut", device="auto")
    snap = wait_for(started["job_id"])
    assert snap["state"] == "failed" and threads and caller not in threads


def test_the_job_labels_jumps_and_transitions_and_names_the_model(tmp_path):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14, 8])
    started = shots.find_shot_cuts(
        path=video, model="omnishotcut", device="cpu", predictor=two_cut_fake
    )
    assert started["model"] == omnishotcut.MODEL_ID and started["licence"] == "MIT"
    assert "OmniShotCut v1.5" in started["note"] and "450 frames/s" in started["note"]
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    res = snap["result"]
    assert res["model"] == omnishotcut.MODEL_ID and res["revision"] == omnishotcut.REVISION
    assert res["licence"] == "MIT" and res["threshold"] is None
    kinds = [(c["kind"], c["frame"]) for c in res["cuts"]]
    assert kinds[0] == ("jump", 10)
    transition = res["cuts"][1]
    assert transition["kind"] == "dissolve" and transition["transition"] == "push"
    assert transition["start"] == 24 and transition["end"] == 31 and transition["partial"] is True
    assert res["summary"] == "0 cut(s), 1 jump cut(s), 1 transition(s)"
    assert res["shots"] == 3
    # a range counts from the file's frame 0, not from the start of the range
    started = shots.find_shot_cuts(
        path=video, model="omnishotcut", device="cpu", predictor=two_cut_fake, first_frame=4
    )
    res = wait_for(started["job_id"])["result"]
    # the fake's boundaries are in the decoded span, which starts 4 frames earlier (the lead-in)
    assert res["range"]["first_frame"] == 4 and res["cuts"][0]["frame"] == 10


def test_the_job_reports_the_model_a_fallback_chose_and_why(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    both_installed(monkeypatch, omni=False)
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "omnishotcut")
    monkeypatch.setattr(transnet, "_predict", lambda frames, device: (np.zeros(len(frames)),) * 2)
    started = shots.find_shot_cuts(path=video, device="cpu")
    assert started["model"] == "TransNetV2" and "not installed" in started["note"]
    res = wait_for(started["job_id"])["result"]
    assert res["model"] == "TransNetV2" and res["threshold"] == transnet.DEFAULT_THRESHOLD
    assert "revision" not in res and "not installed" in res["notes"][0]


def test_the_first_run_says_it_downloads_the_weights_when_they_are_not_cached(
    tmp_path, monkeypatch
):
    video = make_cut_video(tmp_path / "v.mp4", [10, 14])
    available(monkeypatch, cached=False)
    monkeypatch.setattr(
        omnishotcut, "predict", lambda frames, device, progress=None: [opening(len(frames))]
    )
    started = shots.find_shot_cuts(path=video, model="omnishotcut", device="cpu")
    assert "downloads its 211 MB" in started["note"]
    assert wait_for(started["job_id"])["state"] == "done"


def test_the_tool_has_the_model_parameter_and_says_what_omnishotcut_adds():
    import cutmaster_ai  # noqa: F401

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    tool = tools["cutmaster_find_shot_cuts"]
    assert "model" in tool.parameters["properties"] and "threshold" not in tool.parameters.get(
        "required", []
    )
    text = tool.description
    assert "OmniShotCut" in text and "jump" in text and "transition" in text
    assert "never labels jumps" in text and "can still be missed" in text
    assert "cutmaster_detect_scene_cuts" in text and "cutmaster-ai[shots]" in text
    from cutmaster_ai.safety import classes

    assert classes.class_of("cutmaster_find_shot_cuts") == classes.READ
    assert "find_shot_cuts" in classes.OPEN_WORLD


# ---------------------------------------------------------------------------
# The register, the pins and the vendored network (torch only)
# ---------------------------------------------------------------------------


def test_the_register_row_matches_the_modules_pins_and_the_default_switch():
    rows = {m.id: m for m in model_register.feature_models("shot_cuts")}
    row = rows[omnishotcut.MODEL_ID]
    assert (row.repo, row.revision, row.licence) == (
        omnishotcut.REPO,
        omnishotcut.REVISION,
        "MIT",
    )
    assert row.extra == "shots" and row.downloads and row.commercial_use
    assert round(omnishotcut.SIZE_BYTES / 1e9, 2) == pytest.approx(row.size_gb, abs=0.01)
    assert row.speed["cpu"].unit == "frames/s"
    default = next(m for m in rows.values() if m.default)
    assert default.id == shots._MODELS[shots.DEFAULT_MODEL][0]
    assert {rid for rid, _ in shots._MODELS.values()} == set(rows)
    assert len(omnishotcut.SHA256) == 64 and len(omnishotcut.REVISION) == 40


def write_checkpoint(path, model_state, args):
    import torch

    torch.save({"model": model_state, "args": args}, path)


def test_a_namespace_checkpoint_loads_with_weights_only_and_other_pickles_are_refused(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "ckpt.pth"
    write_checkpoint(path, {"w": torch.zeros(2)}, argparse.Namespace(**omnishotcut.HYPER))
    ckpt = omnishotcut._read_checkpoint(str(path))
    assert set(ckpt) == {"model", "args"} and ckpt["args"].hidden_dim == 576

    class Payload:
        def __reduce__(self):
            return (os.system, ("exit 1",))

    write_checkpoint(path, {"w": torch.zeros(2)}, Payload())  # would run code if it were let
    with pytest.raises(Exception, match="(?i)weights only|unsupported|not allowed"):
        omnishotcut._read_checkpoint(str(path))
    torch.save(Payload(), path)
    with pytest.raises(Exception, match="(?i)weights only|unsupported|not allowed"):
        omnishotcut._read_checkpoint(str(path))


def test_a_checkpoint_whose_arguments_disagree_or_that_lacks_a_part_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "ckpt.pth"
    write_checkpoint(path, {}, argparse.Namespace(**{**omnishotcut.HYPER, "hidden_dim": 512}))
    with pytest.raises(omnishotcut.OmniShotCutUnavailable, match="hidden_dim"):
        omnishotcut._read_checkpoint(str(path))
    torch.save({"model": {}}, path)
    with pytest.raises(omnishotcut.OmniShotCutUnavailable, match="no 'model' and 'args'"):
        omnishotcut._read_checkpoint(str(path))


def test_a_file_with_the_wrong_sha256_is_refused_and_a_right_one_is_checked_once(
    tmp_path, monkeypatch
):
    path = tmp_path / "weights.pth"
    path.write_bytes(b"not the weights")
    monkeypatch.setattr(omnishotcut, "_VERIFIED", set())
    with pytest.raises(omnishotcut.OmniShotCutUnavailable, match="SHA-256 mismatch"):
        omnishotcut._verify(str(path))
    monkeypatch.setattr(omnishotcut, "SHA256", hashlib.sha256(b"not the weights").hexdigest())
    omnishotcut._verify(str(path))
    monkeypatch.setattr(omnishotcut, "_sha256", lambda p: pytest.fail("hashed twice"))
    omnishotcut._verify(str(path))  # remembered for this file


def test_the_download_is_pinned_to_the_revision_and_a_failure_is_one_typed_error(monkeypatch):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    seen = {}

    def fake(repo, filename, **kw):
        seen.update(repo=repo, filename=filename, **kw)
        return "/cache/x.pth"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    assert omnishotcut._weights_path() == "/cache/x.pth"
    assert (seen["repo"], seen["filename"], seen["revision"]) == (
        omnishotcut.REPO,
        omnishotcut.FILE,
        omnishotcut.REVISION,
    )

    def offline(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(omnishotcut.OmniShotCutUnavailable, match="huggingface.co"):
        omnishotcut._weights_path()


@pytest.fixture
def random_weights(tmp_path, monkeypatch):
    """A checkpoint made from a freshly built network, standing in for the download."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from cutmaster_ai.utils.omnishotcut_model import build_model

    path = tmp_path / "weights.pth"
    write_checkpoint(
        path, build_model(omnishotcut.HYPER).state_dict(), argparse.Namespace(**omnishotcut.HYPER)
    )
    monkeypatch.setattr(omnishotcut, "_weights_path", lambda: str(path))
    monkeypatch.setattr(omnishotcut, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(omnishotcut, "_VERIFIED", set())
    monkeypatch.setattr(omnishotcut, "_MODELS", {})
    return path


def test_loading_the_model_changes_no_global_state_and_loads_strictly(random_weights):
    import torch

    before = snapshot_global_state(torch)
    model = omnishotcut._load_model("cpu")
    after = snapshot_global_state(torch)
    assert not model.training and omnishotcut._load_model("cpu") is model
    for key in before:
        if key == "torch_rng":
            assert torch.equal(before[key], after[key]), "torch's default generator moved"
        elif key == "numpy_rng":
            assert (before[key] == after[key]).all()
        else:
            assert before[key] == after[key], f"{key} changed"


def test_the_real_network_code_runs_end_to_end_on_random_weights(random_weights):
    for n in (2, 7, 101):
        frames = np.random.default_rng(n).integers(0, 255, (n, 96, 128, 3), dtype=np.uint8)
        result = omnishotcut.predict(frames, "cpu")
        assert result[0]["start"] == 0 and result[-1]["end"] == n
        assert all(a["end"] == b["start"] for a, b in zip(result, result[1:], strict=False))
        assert all(s["end"] > s["start"] for s in result)


def test_importing_and_building_the_vendored_network_has_no_side_effects(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torchvision.models  # noqa: F401  (its own import is not what is under test)

    monkeypatch.delitem(sys.modules, "cutmaster_ai.utils.omnishotcut_model", raising=False)
    before = snapshot_global_state(torch)
    seed = torch.initial_seed()

    def no_download(*a, **k):
        raise AssertionError("the network tried to download weights")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", no_download)
    monkeypatch.setattr(torch.hub, "download_url_to_file", no_download)
    from cutmaster_ai.utils.omnishotcut_model import build_model

    with torch.random.fork_rng(devices=[]):
        build_model(omnishotcut.HYPER)
    after = snapshot_global_state(torch)
    assert torch.initial_seed() == seed
    for key in ("env", "warnings", "deterministic", "cudnn"):
        assert before[key] == after[key], f"{key} changed"
    assert list(warnings.filters) == before["warnings"]


# ---------------------------------------------------------------------------
# The real checkpoint (CUTMASTER_REAL_MODELS=1)
# ---------------------------------------------------------------------------


def make_real_clip(path):
    """testsrc2 with frames 48..71 removed (a jump at 48), a hard cut to rgbtestsrc at 96 and a
    half-second fade to smptebars around frames 156..168."""
    graph = (
        "[0:v]split[a][b];"
        "[a]trim=start_frame=0:end_frame=48,setpts=PTS-STARTPTS[a1];"
        "[b]trim=start_frame=72:end_frame=120,setpts=PTS-STARTPTS[a2];"
        "[a1][a2]concat=n=2:v=1:a=0[j];"
        "[1:v]trim=start_frame=0:end_frame=72,setpts=PTS-STARTPTS[m];"
        "[2:v]trim=start_frame=0:end_frame=96,setpts=PTS-STARTPTS[s];"
        "[j][m]concat=n=2:v=1:a=0,fps=24,settb=1/24[jm];[s]fps=24,settb=1/24[s2];"
        "[jm][s2]xfade=transition=fade:duration=0.5:offset=6.5,format=yuv420p[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=6",
            "-f", "lavfi", "-i", "rgbtestsrc=s=320x180:r=24:d=4",
            "-f", "lavfi", "-i", "smptebars=s=320x180:r=24:d=5",
            "-filter_complex", graph, "-map", "[out]", str(path),
        ],
        check=True,
    )  # fmt: skip


@pytest.mark.real_models
def test_the_real_checkpoint_finds_a_jump_a_cut_and_a_dissolve_and_nothing_at_the_start(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("huggingface_hub")
    clip = tmp_path / "clip.mp4"
    make_real_clip(clip)
    res = omnishotcut.detect_cuts(str(clip), device="cpu")
    assert res["model"] == omnishotcut.MODEL_ID and res["frames"] == 252
    by_kind = {}
    for c in res["cuts"]:
        by_kind.setdefault(c["kind"], []).append(c)
    assert len(by_kind["jump"]) == 1 and abs(by_kind["jump"][0]["frame"] - 48) <= 1
    assert len(res["cuts"]) == 3  # one jump, one cut, one dissolve and nothing else
    assert abs(by_kind["cut"][0]["frame"] - 96) <= 1 and len(by_kind["cut"]) == 1
    (dissolve,) = by_kind["dissolve"]
    assert abs(dissolve["start"] - 156) <= 2 and abs(dissolve["end"] - 168) <= 2
    assert dissolve["transition"] in {"dissolve", "fade"}
    assert min(c["frame"] for c in res["cuts"]) > 2 and "partial" not in json.dumps(res["cuts"])


@pytest.mark.real_models
def test_the_real_checkpoint_sees_edge_events_of_a_range_with_their_context(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("huggingface_hub")
    clip = tmp_path / "clip.mp4"
    make_real_clip(clip)

    def run(first, count):
        res = omnishotcut.detect_cuts(str(clip), first, count, device="cpu")
        return [(c["kind"], c["frame"] + first, c.get("partial", False)) for c in res["cuts"]]

    assert run(94, 40) == [("cut", 96, False)]  # two frames into the range
    assert run(46, 40) == [("jump", 48, False)]
    (kind, frame, partial) = run(160, 60)[0]  # the range starts inside the fade at 156..168
    assert kind == "dissolve" and partial is True and 160 <= frame <= 168


def make_long_fade(path):
    """testsrc2 to smptebars with a 1.5 s (36 frame) fade starting at frame 72."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=6",
            "-f", "lavfi", "-i", "smptebars=s=320x180:r=24:d=6",
            "-filter_complex", "[0:v][1:v]xfade=transition=fade:duration=1.5:offset=3,format=yuv420p",
            str(path),
        ],
        check=True,
    )  # fmt: skip


def make_late_cut(path, at, frames=60):
    """testsrc2 for ``at`` frames, then rgbtestsrc, ``frames`` in all: a cut near the file's end."""
    graph = (
        f"[0:v]trim=start_frame=0:end_frame={at},setpts=PTS-STARTPTS[a];"
        f"[1:v]trim=start_frame=0:end_frame={frames - at},setpts=PTS-STARTPTS[b];"
        "[a][b]concat=n=2:v=1:a=0,format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=4",
            "-f", "lavfi", "-i", "rgbtestsrc=s=320x180:r=24:d=4",
            "-filter_complex", graph, str(path),
        ],
        check=True,
    )  # fmt: skip


@pytest.mark.real_models
@pytest.mark.parametrize("first, count", [(72, 20), (90, 90), (40, 56), (84, 24), (100, 60)])
def test_the_real_checkpoint_finds_a_long_fade_a_range_starts_or_ends_inside(
    tmp_path, first, count
):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("huggingface_hub")
    clip = tmp_path / "fade.mp4"
    make_long_fade(clip)
    res = omnishotcut.detect_cuts(str(clip), first, count, device="cpu")
    (fade,) = [c for c in res["cuts"] if c["kind"] == "dissolve"]
    assert 0 <= fade["start"] <= fade["end"] < count
    whole = first <= 72 and first + count - 1 >= 108  # the whole fade (about 72..108) is in range
    assert fade.get("partial", False) is not whole


@pytest.mark.real_models
@pytest.mark.parametrize("at", [56, 57, 58, 59])
def test_the_real_checkpoint_finds_a_cut_in_the_last_frames_of_a_file(tmp_path, at):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("huggingface_hub")
    clip = tmp_path / "late.mp4"
    make_late_cut(clip, at)
    res = omnishotcut.detect_cuts(str(clip), device="cpu")
    assert [(c["kind"], c["frame"]) for c in res["cuts"]] == [("cut", at)]
