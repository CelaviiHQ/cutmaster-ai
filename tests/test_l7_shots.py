# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""L7-O-018: cutmaster_find_shot_cuts and utils/transnet.py, offline.

No torch and no weights: the network is replaced by a fake that fires where two neighbouring frames
differ. Frame decoding, the frame numbering and the timeline arithmetic run against real ffmpeg and
ffprobe on synthetic video and the title-test fakes the matting tests use. One test runs the real
network and is skipped unless ``transnetv2-pytorch`` is installed (the weights come inside it).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import threading
import warnings

import numpy as np
import pytest
from l5_title_fakes import START
from test_l7_matting import fake_sam, out_root, shot, wait_for  # noqa: F401 - fixtures used by name

from cutmaster_ai import addressing
from cutmaster_ai.config import mcp
from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import jobs, sam, transnet
from cutmaster_ai.workflows import shots

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
)


@pytest.fixture(autouse=True)
def _transnet_is_the_model_here(monkeypatch):
    """This file tests the TransNetV2 route and the tool around it; the OmniShotCut route is in
    test_l7_omnishotcut.py. ``DEFAULT_MODEL`` is the one switch for what ``model="auto"`` runs."""
    monkeypatch.setattr(shots, "DEFAULT_MODEL", "transnetv2")


def make_cut_video(path, runs, *, rate=24, size="128x96"):
    """Flat colour shots of the given lengths, one after another: cuts at the running totals."""
    colours = ["red", "green", "blue", "yellow", "white", "magenta"]
    parts = []
    for i, n in enumerate(runs):
        parts.append(f"color=c={colours[i % len(colours)]}:s={size}:r={rate}:d={n / rate}")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in parts:
        cmd += ["-f", "lavfi", "-i", p]
    graph = "".join(f"[{i}:v]" for i in range(len(runs))) + f"concat=n={len(runs)}:v=1:a=0"
    cmd += ["-filter_complex", graph, "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return str(path)


def frame_difference(frames, device):
    """A stand-in network: ``single[i]`` is 1 where frame i+1 differs from frame i (so frame i is
    the last frame of its shot, which is what TransNetV2 flags), ``many`` is the same."""
    f = np.asarray(frames, dtype=np.float32)
    single = np.zeros(len(f), np.float32)
    single[:-1] = (np.abs(f[1:] - f[:-1]).mean(axis=(1, 2, 3)) > 20).astype(np.float32)
    return single, single.copy()


class Seen:
    def __init__(self, fn=frame_difference):
        self.devices, self.fn = [], fn

    def __call__(self, frames, device):
        self.devices.append(device)
        return self.fn(frames, device)


def run(**kw):
    """Start the job and wait for it: ``(result, started)``. The job's own failure is raised."""
    started = shots.find_shot_cuts(**kw)
    assert started["state"] == "running" and started["poll"] == "cutmaster_job_status"
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    return snap["result"], started


# ---------------------------------------------------------------------------
# find_cuts: probabilities in, events out
# ---------------------------------------------------------------------------


def arr(n, **spikes):
    a = np.zeros(n, np.float32)
    for k, v in spikes.items():
        a[int(k[1:])] = v
    return a


def test_a_peak_is_a_cut_on_the_first_frame_of_the_next_shot():
    single = arr(30, f9=0.9)
    cuts = transnet.find_cuts(single, single)
    assert cuts == [{"frame": 10, "confidence": 0.9, "kind": "cut"}]


def test_a_run_of_firing_frames_is_one_cut_at_its_peak():
    single = arr(30, f9=0.6, f10=0.95, f11=0.7)
    cuts = transnet.find_cuts(single, single)
    assert [(c["frame"], c["confidence"]) for c in cuts] == [(11, 0.95)]


def test_two_cuts_one_frame_apart_are_one_event_and_three_apart_are_two():
    near = arr(30, f9=0.9, f11=0.8)  # a gap of one frame is bridged
    assert len(transnet.find_cuts(near, near)) == 1
    apart = arr(30, f9=0.9, f13=0.8)
    assert [c["frame"] for c in transnet.find_cuts(apart, apart)] == [10, 14]


def test_below_the_threshold_is_not_a_cut_and_the_threshold_is_the_users():
    single = arr(30, f9=0.4)
    assert transnet.find_cuts(single, single) == []
    assert len(transnet.find_cuts(single, single, threshold=0.3)) == 1


def test_a_cut_on_the_last_frame_has_no_incoming_shot_and_is_dropped():
    single = arr(30, f29=0.99)
    assert transnet.find_cuts(single, single) == []


def test_a_long_run_of_many_hot_is_a_dissolve_with_its_span_and_the_peak_is_absorbed():
    single, many = arr(40, f19=0.9), np.zeros(40, np.float32)
    many[14:26] = 0.95
    (dissolve,) = transnet.find_cuts(single, many)
    assert dissolve["kind"] == "dissolve"
    assert (dissolve["start"], dissolve["end"], dissolve["frame"]) == (14, 25, 19)
    assert dissolve["confidence"] == 0.95  # the mean of many over the span beats the peak of single


def test_a_slow_dissolve_that_never_fires_single_is_still_found():
    single, many = np.full(60, 0.04, np.float32), np.zeros(60, np.float32)
    many[20:42] = 0.45
    many[28:36] = 0.6
    (dissolve,) = transnet.find_cuts(single, many)
    assert dissolve["kind"] == "dissolve" and dissolve["start"] == 20 and dissolve["end"] == 41


def test_a_short_many_hot_run_is_not_a_dissolve():
    single, many = np.zeros(30, np.float32), np.zeros(30, np.float32)
    many[10:13] = 0.9
    assert transnet.find_cuts(single, many) == []


def test_a_weak_many_hot_run_is_not_a_dissolve():
    single, many = np.zeros(40, np.float32), np.zeros(40, np.float32)
    many[10:30] = 0.4  # long, but never reaches the threshold
    assert transnet.find_cuts(single, many) == []


def test_events_come_back_in_frame_order_mixed():
    single, many = arr(80, f9=0.9, f59=0.8), np.zeros(80, np.float32)
    many[30:42] = 0.9
    kinds = [(c["frame"], c["kind"]) for c in transnet.find_cuts(single, many)]
    assert kinds == [(10, "cut"), (35, "dissolve"), (60, "cut")]


# ---------------------------------------------------------------------------
# detect_cuts: real decode, fake network
# ---------------------------------------------------------------------------


def test_cuts_are_where_the_video_changes(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14, 8])
    res = transnet.detect_cuts(video, predictor=Seen(), device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [10, 24]
    assert res["frames"] == 32 and res["fps"] == 24.0 and res["device"] == "cpu"


def test_a_range_counts_from_its_own_first_frame(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14, 8])
    # frames 6..29 hold the cut at file frame 10 (offset 4) and the one at 24 (offset 18)
    res = transnet.detect_cuts(video, 6, 24, predictor=Seen(), device="cpu")
    assert res["frames"] == 24
    assert [c["frame"] for c in res["cuts"]] == [4, 18]
    # a range that starts after the first cut does not see it
    res = transnet.detect_cuts(video, 12, 20, predictor=Seen(), device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [12]


def test_count_none_runs_to_the_end(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])
    res = transnet.detect_cuts(video, 4, None, predictor=Seen(), device="cpu")
    assert res["frames"] == 20 and [c["frame"] for c in res["cuts"]] == [6]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"threshold": 0.01}, "between 0.05 and 0.95"),
        ({"threshold": 1.5}, "between 0.05 and 0.95"),
        ({"threshold": "high"}, "must be a number"),
        ({"first": 99}, "outside the file"),
        ({"first": -1}, "outside the file"),
        ({"first": 0, "count": 1}, "at least 2 frames"),
        ({"first": 0, "count": transnet.MAX_FRAMES + 1}, "limit of one call"),
        ({"first": 20, "count": 10}, "only"),
    ],
)
def test_bad_ranges_and_thresholds_are_refused_before_the_network_runs(tmp_path, kwargs, message):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])
    seen = Seen()
    with pytest.raises(InvalidAddress, match=message):
        transnet.detect_cuts(video, predictor=seen, device="cpu", **kwargs)
    assert seen.devices == []


def test_a_missing_file_and_an_option_like_path_are_refused(tmp_path):
    with pytest.raises(InvalidAddress, match="not a file"):
        transnet.detect_cuts(str(tmp_path / "nope.mp4"), predictor=Seen())
    with pytest.raises(InvalidAddress, match="begins with '-'"):
        transnet.detect_cuts("-i", predictor=Seen())


def test_an_injected_predictor_is_never_retried(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])

    def picky(frames, device):
        raise RuntimeError("op not supported on mps")

    seen = Seen(picky)
    with pytest.raises(RuntimeError, match="op not supported"):
        transnet.detect_cuts(video, predictor=seen, device="mps")
    assert seen.devices == ["mps"]


def test_a_failure_on_mps_is_repeated_on_cpu_and_says_so(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])
    calls = []

    def predict(frames, device):
        calls.append(device)
        if device == "mps":
            raise RuntimeError("op not supported on mps")
        return frame_difference(frames, device)

    monkeypatch.setattr(transnet, "transnet_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(transnet, "_predict", predict)
    res = transnet.detect_cuts(video, device="mps")
    assert calls == ["mps", "cpu"] and res["device"] == "cpu"
    assert "repeated on cpu" in res["notes"][0] and [c["frame"] for c in res["cuts"]] == [10]


def test_a_failure_on_cpu_is_not_hidden(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])

    def boom(frames, device):
        raise RuntimeError("cpu broke")

    monkeypatch.setattr(transnet, "transnet_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(transnet, "_predict", boom)
    with pytest.raises(RuntimeError, match="cpu broke"):
        transnet.detect_cuts(video, device="cpu")


def test_without_the_extra_the_error_names_it(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])
    monkeypatch.setattr(
        transnet, "transnet_status", lambda: {"available": False, "missing": ["torch"]}
    )
    with pytest.raises(transnet.TransNetUnavailable) as err:
        transnet.detect_cuts(video)
    assert "cutmaster-ai[shots]" in err.value.remediation
    with pytest.raises(transnet.TransNetUnavailable):
        shots.find_shot_cuts(path=video, model="transnetv2")


def test_device_choice(monkeypatch):
    assert transnet.pick_device("mps") == "mps" and transnet.pick_device("cpu") == "cpu"
    with pytest.raises(InvalidAddress):
        transnet.pick_device("tpu")


def test_the_status_reports_what_is_missing_without_importing_torch():
    status = transnet.transnet_status()
    assert set(status) == {"available", "missing"}
    assert status["available"] == (not status["missing"])


# ---------------------------------------------------------------------------
# cutmaster_find_shot_cuts against a fake project
# ---------------------------------------------------------------------------


@pytest.fixture
def cut_shot(shot, monkeypatch):
    """The matting `shot` project with its plate replaced by 32 frames cutting at 10 and 24."""
    make_cut_video(shot.video, [10, 14, 8])
    shot.clip.props["Frames"] = "32"
    shot.item._end = shot.item._start + 32
    shot.item.src_end = 32
    monkeypatch.setattr(transnet, "transnet_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(transnet, "_predict", frame_difference)
    return shot


def test_an_item_gives_offsets_record_frames_and_timecodes(cut_shot):
    res, _ = run(source="item-plate", device="cpu")
    assert res["range"] == {"first_frame": 0, "last_frame": 31, "frames": 32, "fps": 24.0}
    assert [c["frame"] for c in res["cuts"]] == [10, 24]
    assert [c["timeline_frame"] for c in res["cuts"]] == [START + 20 + 10, START + 20 + 24]
    assert (
        res["cuts"][0]["timecode"] == "01:00:01:06" and res["shots"] == 3
    )  # record TC of START+30
    assert (
        res["summary"] == "2 cut(s), 0 jump cut(s), 0 transition(s)"
        and res["source"]["kind"] == "item"
    )


def test_an_item_trimmed_into_its_clip_counts_from_its_first_visible_frame(cut_shot):
    # the item shows file frames 6..29: it starts 6 frames in and is 24 frames long
    cut_shot.item.src_start, cut_shot.item.src_end = 6, 30
    cut_shot.item._end = cut_shot.item._start + 24
    res, _ = run(source="item-plate", device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [4, 18]
    assert [c["timeline_frame"] for c in res["cuts"]] == [START + 20 + 4, START + 20 + 18]


def test_a_range_inside_the_item_keeps_offsets_from_the_item_start(cut_shot):
    res, _ = run(source="item-plate", first_frame=8, last_frame=27, device="cpu")
    assert res["range"]["frames"] == 20
    assert [c["frame"] for c in res["cuts"]] == [10, 24]  # not 2 and 16


def test_a_clip_id_works_and_has_no_timeline_frame(cut_shot):
    res, _ = run(source="clip-plate", device="cpu")
    assert res["source"]["kind"] == "clip" and [c["frame"] for c in res["cuts"]] == [10, 24]
    assert all("timeline_frame" not in c for c in res["cuts"])


def test_a_clip_with_a_start_timecode_reports_source_timecode(cut_shot):
    cut_shot.clip.props["Start TC"] = "01:00:00:00"
    res, _ = run(source="clip-plate", device="cpu")
    assert res["cuts"][0]["timecode"] == "01:00:00:10"


def test_a_file_path_needs_no_resolve(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "ref.mp4", [10, 14, 8])
    monkeypatch.setattr(transnet, "transnet_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(transnet, "_predict", frame_difference)
    res, _ = run(path=video, device="cpu")
    assert res["source"] == {"kind": "file", "path": video}
    assert [c["frame"] for c in res["cuts"]] == [10, 24]
    assert all(set(c) == {"frame", "confidence", "kind"} for c in res["cuts"])
    res, _ = run(path=video, first_frame=11, last_frame=31, device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [
        24
    ]  # numbered from the file's frame 0, not from the range


def test_source_and_path_are_exclusive(tmp_path):
    with pytest.raises(InvalidAddress, match="exactly one"):
        shots.find_shot_cuts()
    with pytest.raises(InvalidAddress, match="exactly one"):
        shots.find_shot_cuts(source="x", path="y")


def test_ranges_must_be_whole_numbers_and_inside_the_media(cut_shot, tmp_path):
    with pytest.raises(InvalidAddress, match="whole number"):
        shots.find_shot_cuts(source="item-plate", first_frame=1.5)
    with pytest.raises(InvalidAddress, match="outside"):
        shots.find_shot_cuts(source="item-plate", first_frame=0, last_frame=99)
    with pytest.raises(InvalidAddress, match="outside"):
        shots.find_shot_cuts(path=cut_shot.video, first_frame=0, last_frame=99)


def test_the_tool_starts_a_job_and_changes_nothing_in_resolve(cut_shot):
    before = [(i.GetStart(), i.GetEnd()) for i in cut_shot.tl.items]
    out = json.loads(
        asyncio.run(
            mcp.call_tool("cutmaster_find_shot_cuts", {"source": "item-plate", "device": "cpu"})
        )
        .content[0]
        .text
    )
    assert out["state"] == "running" and out["poll"] == "cutmaster_job_status"
    snap = wait_for(out["job_id"])
    assert snap["state"] == "done" and snap["result"]["model"] == "TransNetV2"
    assert len(snap["result"]["cuts"]) == 2
    assert [(i.GetStart(), i.GetEnd()) for i in cut_shot.tl.items] == before


def test_the_job_runs_off_the_calling_thread_and_the_call_does_not_wait_for_the_model(
    cut_shot, monkeypatch
):
    release, entered = threading.Event(), threading.Event()
    caller = threading.get_ident()
    seen = []

    def slow(frames, device):
        seen.append(threading.get_ident())
        entered.set()
        assert release.wait(10)
        return frame_difference(frames, device)

    monkeypatch.setattr(transnet, "_predict", slow)
    started = shots.find_shot_cuts(
        source="item-plate", device="cpu"
    )  # returns while the model waits
    assert entered.wait(10) and jobs.job_status(started["job_id"])["state"] == "running"
    release.set()
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done" and seen == [seen[0]] and seen[0] != caller


def test_a_bad_threshold_or_device_is_refused_before_a_job_starts(cut_shot):
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="between 0.05 and 0.95"):
        shots.find_shot_cuts(source="item-plate", threshold=2)
    with pytest.raises(InvalidAddress, match="device must be"):
        shots.find_shot_cuts(source="item-plate", device="tpu")
    assert len(jobs.list_jobs()) == before


def test_an_image_sequence_is_named_and_a_missing_file_says_relink(cut_shot):
    cut_shot.clip.props["File Path"] = "/media/plates/frame_[0001-0100].exr"
    with pytest.raises(InvalidAddress, match="image sequence"):
        shots.find_shot_cuts(source="clip-plate")
    cut_shot.clip.props["File Path"] = "/media/plates/gone.mov"
    with pytest.raises(InvalidAddress, match="relink it first"):
        shots.find_shot_cuts(source="clip-plate")


def test_a_29_97_drop_frame_item_reports_drop_frame_record_timecode(cut_shot, monkeypatch):
    cut_shot.clip.props["FPS"] = "29.97"
    cut_shot.tl.fps = 29.97
    settings = {"timelineFrameRate": "29.97", "timelineDropFrameTimecode": "1"}
    monkeypatch.setattr(
        cut_shot.tl, "GetSettings", lambda key=None: settings if key is None else settings.get(key)
    )
    # the fake plate runs at 24 fps; only the clip's and timeline's declared rate matter here
    res, _ = run(source="item-plate", device="cpu")
    record = START + 20 + res["cuts"][1]["frame"]
    assert res["cuts"][1]["timeline_frame"] == record
    drop = addressing.frames_to_timecode(record, 29.97, True)
    assert res["cuts"][1]["timecode"] == drop and ";" in drop
    assert drop != addressing.frames_to_timecode(record, 29.97, False)


def test_a_dissolve_touching_the_range_edge_is_marked_partial(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])

    def edge(frames, device):
        single, many = np.zeros(len(frames), np.float32), np.zeros(len(frames), np.float32)
        many[:12] = 0.95  # a dissolve already under way at the first frame
        return single, many

    res, _ = run(path=video, predictor=edge, device="cpu")
    (cut,) = res["cuts"]
    assert cut["kind"] == "dissolve" and cut["partial"] is True and cut["start"] == 0
    assert any("partial" in n for n in res["notes"])
    # a dissolve wholly inside the range carries no such flag
    inside = transnet.find_cuts(
        arr(40), np.where((np.arange(40) >= 10) & (np.arange(40) < 22), 0.95, 0)
    )
    assert inside[0]["kind"] == "dissolve" and "partial" not in inside[0]


def test_a_range_ending_inside_a_dissolve_does_not_report_a_sure_hard_cut():
    # the network fires weakly where a range is padded after being cut off mid-dissolve
    single = arr(56, f50=0.527)
    (cut,) = transnet.find_cuts(single, single * 0)
    assert cut["frame"] == 51 and cut["partial"] is True


def test_a_dissolve_within_two_frames_of_an_end_counts_as_touching_it():
    many = np.zeros(60, np.float32)
    many[2:14] = 0.95  # the network answers weakly right at a padded end
    (event,) = transnet.find_cuts(np.zeros(60, np.float32), many)
    assert event["partial"] is True
    many = np.zeros(60, np.float32)
    many[4:16] = 0.95
    assert "partial" not in transnet.find_cuts(np.zeros(60, np.float32), many)[0]


def test_a_weak_cut_near_either_end_is_partial_and_a_sure_or_central_one_is_not():
    n = 120
    assert transnet.find_cuts(arr(n, f3=0.6), arr(n))[0]["partial"] is True  # near the start
    assert "partial" not in transnet.find_cuts(arr(n, f60=0.6), arr(n))[0]  # weak, but central
    assert "partial" not in transnet.find_cuts(arr(n, f112=0.97), arr(n))[0]  # near the end, sure
    assert "partial" not in transnet.find_cuts(arr(n, f100=0.6), arr(n))[0]  # 8+ frames from it


def test_the_job_notes_a_partial_cut(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])

    def weak_at_end(frames, device):
        single = np.zeros(len(frames), np.float32)
        single[len(frames) - 6] = 0.55
        return single, np.zeros(len(frames), np.float32)

    res, _ = run(path=video, predictor=weak_at_end, device="cpu")
    assert res["cuts"][0]["partial"] is True and any("partial" in n for n in res["notes"])


def test_an_item_at_any_speed_but_100_percent_is_refused(cut_shot):
    item = cut_shot.item
    item.GetSpeed = lambda: {"Percentage": 101.0}
    with pytest.raises(InvalidAddress, match="101% speed"):
        shots.find_shot_cuts(source="item-plate", device="cpu")
    item.GetSpeed = lambda: {"Percentage": 100.0}
    assert run(source="item-plate", device="cpu")[0]["cuts"]
    item.GetSpeed = lambda: False  # a generator answers False: unreadable, not refused
    assert run(source="item-plate", device="cpu")[0]["cuts"]
    # the clip itself has no speed
    assert run(source="clip-plate", device="cpu")[0]["cuts"]


def test_an_existing_path_starting_with_a_dash_is_read(tmp_path, monkeypatch):
    make_cut_video(tmp_path / "-cuts.mp4", [10, 14])
    monkeypatch.chdir(tmp_path)
    res, _ = run(path="-cuts.mp4", predictor=Seen(), device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [10]
    with pytest.raises(InvalidAddress, match="not a file"):
        shots.find_shot_cuts(path="-nothing.mp4", predictor=Seen())


def test_a_rotated_or_variable_rate_clip_is_refused_when_called_not_in_the_job(
    cut_shot, monkeypatch
):
    def refuse(path):
        raise InvalidAddress(f"{path} is stored rotated (90 degrees); rotate it to upright first")

    monkeypatch.setattr(sam, "probe_video", refuse)
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="rotated"):
        shots.find_shot_cuts(source="item-plate", device="cpu")
    with pytest.raises(InvalidAddress, match="rotated"):
        shots.find_shot_cuts(source="clip-plate", device="cpu")
    assert len(jobs.list_jobs()) == before


def test_only_minus_one_means_to_the_end(cut_shot):
    for bad in (-2, -10):
        with pytest.raises(InvalidAddress, match="or -1"):
            shots.find_shot_cuts(source="item-plate", last_frame=bad)
        with pytest.raises(InvalidAddress, match="or -1"):
            shots.find_shot_cuts(path=cut_shot.video, last_frame=bad)


def test_a_one_frame_range_says_a_range_needs_two_frames(cut_shot):
    with pytest.raises(InvalidAddress, match="at least 2 frames"):
        shots.find_shot_cuts(source="item-plate", first_frame=5, last_frame=5)
    with pytest.raises(InvalidAddress, match="at least 2 frames"):
        shots.find_shot_cuts(path=cut_shot.video, first_frame=5, last_frame=5)
    with pytest.raises(InvalidAddress, match="before first_frame"):
        shots.find_shot_cuts(source="item-plate", first_frame=9, last_frame=5)


def test_file_mode_to_the_end_fills_the_start_response_from_the_probe(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14, 8])
    _, started = run(path=video, first_frame=4, predictor=Seen(), device="cpu")
    assert started["range"] == {
        "first_frame": 4,
        "last_frame": 31,
        "frames": 28,
        "fps": 24.0,
        "to_end_of_file": True,
        "estimated": True,
    }
    _, started = run(path=video, first_frame=4, last_frame=20, predictor=Seen(), device="cpu")
    assert started["range"] == {"first_frame": 4, "last_frame": 20, "frames": 17, "fps": 24.0}


def test_the_rate_mismatch_refusal_talks_about_shot_cuts_not_segmenting(cut_shot):
    cut_shot.clip.props["FPS"] = "25"
    with pytest.raises(InvalidAddress) as err:
        shots.find_shot_cuts(source="item-plate", device="cpu")
    text = str(err.value)
    assert "find shot cuts in the media pool clip itself" in text and "segment" not in text


# ---------------------------------------------------------------------------
# Files without a frame count in the header
# ---------------------------------------------------------------------------


def test_an_mkv_with_no_frame_count_runs_to_the_end(tmp_path):
    video = tmp_path / "cuts.mkv"
    make_cut_video(video, [10, 14, 8])
    assert sam.probe_video(str(video))["frames"] is None  # the point of the test
    res, started = run(path=str(video), predictor=Seen(), device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [10, 24]
    assert res["range"] == {"first_frame": 0, "last_frame": 31, "frames": 32, "fps": 24.0}
    assert (
        started["range"]["last_frame"] is None and started["range"]["to_end_of_file"]
    )  # not known until decoded
    res, _ = run(path=str(video), first_frame=12, last_frame=31, predictor=Seen(), device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [24]


def test_an_estimated_frame_count_that_overshoots_does_not_fail_to_the_end(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14, 8])
    real = sam.probe_video(video)
    monkeypatch.setattr(sam, "probe_video", lambda path: {**real, "frames": 34})  # 2 too many
    res, _ = run(path=video, predictor=Seen(), device="cpu")
    assert res["range"]["frames"] == 32 and res["range"]["last_frame"] == 31
    monkeypatch.setattr(sam, "probe_video", lambda path: {**real, "frames": 40})
    res, _ = run(path=video, predictor=Seen(), device="cpu")
    assert res["range"]["frames"] == 32
    # an explicit range that really is past the end is still refused, by the decode
    started = shots.find_shot_cuts(
        path=video, first_frame=0, last_frame=38, predictor=Seen(), device="cpu"
    )
    snap = wait_for(started["job_id"])
    assert snap["state"] == "failed" and "only 32" in snap["error"]


def test_a_count_two_frames_short_is_taken_as_asked(tmp_path):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14, 8])
    res = transnet.detect_cuts(video, 0, 34, predictor=Seen(), device="cpu")
    assert res["frames"] == 32
    with pytest.raises(InvalidAddress, match="only 32"):
        transnet.detect_cuts(video, 0, 35, predictor=Seen(), device="cpu")


def test_the_path_is_probed_once(tmp_path, monkeypatch):
    video = make_cut_video(tmp_path / "cuts.mp4", [10, 14])
    real, calls = sam.probe_video, []
    monkeypatch.setattr(sam, "probe_video", lambda path: calls.append(path) or real(path))
    run(path=video, predictor=Seen(), device="cpu")
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# The vendored network: weights from a file, no global state touched (torch only)
# ---------------------------------------------------------------------------


@pytest.fixture
def local_weights(tmp_path, monkeypatch):
    """A weights file made from a freshly built model, so no wheel is needed."""
    torch = pytest.importorskip("torch")
    from cutmaster_ai.utils.transnetv2_model import TransNetV2

    path = tmp_path / "weights.pth"
    torch.save(TransNetV2().state_dict(), path)
    monkeypatch.setattr(transnet, "_weights_path", lambda: str(path))
    monkeypatch.setattr(transnet, "_MODELS", {})
    return path


def snapshot_global_state(torch):
    import numpy

    return {
        "torch_rng": torch.get_rng_state().clone(),
        "numpy_rng": numpy.random.get_state()[1].copy(),
        "random_rng": random.getstate(),
        "deterministic": (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        ),
        "cudnn": (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark),
        "env": dict(os.environ),
        "warnings": list(warnings.filters),
    }


def test_loading_the_model_changes_no_global_state(local_weights):
    import torch

    before = snapshot_global_state(torch)
    model = transnet._load_model("cpu")
    after = snapshot_global_state(torch)
    assert not model.training  # eval mode, so dropout is off
    for key in before:
        if key == "torch_rng":
            assert torch.equal(before[key], after[key]), "torch's default generator moved"
        elif key == "numpy_rng":
            assert (before[key] == after[key]).all()
        else:
            assert before[key] == after[key], f"{key} changed"


def test_concurrent_first_loads_build_one_model(local_weights, monkeypatch):
    pytest.importorskip("torch")
    from cutmaster_ai.utils import transnetv2_model

    built = []
    real = transnetv2_model.TransNetV2

    class Counting(real):
        def __init__(self, *a, **kw):
            built.append(1)
            super().__init__(*a, **kw)

    monkeypatch.setattr(transnetv2_model, "TransNetV2", Counting)
    got, errors = [], []

    def load():
        try:
            got.append(transnet._load_model("cpu"))
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=load) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and len(got) == 6 and all(m is got[0] for m in got)
    assert len(built) == 1


def test_the_weights_are_read_with_weights_only(local_weights):
    torch = pytest.importorskip("torch")

    class Payload:
        def __reduce__(self):
            return (os.system, ("exit 1",))

    torch.save(Payload(), local_weights)  # a pickle that would run code if it were let
    with pytest.raises(Exception, match="(?i)weights only|unsupported|not allowed"):
        transnet._load_model("cpu")


def test_windowing_returns_one_probability_per_frame(local_weights):
    pytest.importorskip("torch")
    for n in (2, 7, 50, 100, 101, 233):
        frames = np.random.default_rng(n).integers(0, 255, (n, 27, 48, 3), dtype=np.uint8)
        single, many = transnet._predict(frames, "cpu")
        assert single.shape == many.shape == (n,)
        assert single.min() >= 0.0 and single.max() <= 1.0
        assert many.min() >= 0.0 and many.max() <= 1.0


def test_the_status_names_a_missing_weights_file(monkeypatch):
    monkeypatch.setattr(transnet, "_weights_path", lambda: None)
    status = transnet.transnet_status()
    assert not status["available"] and any("weights" in m for m in status["missing"])


def test_the_tool_is_registered_as_a_read_and_says_what_it_is_for():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.safety import classes

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    text = tools["cutmaster_find_shot_cuts"].description
    assert classes.class_of("cutmaster_find_shot_cuts") == classes.READ
    assert "cutmaster_detect_scene_cuts" in text and "cutmaster-ai[shots]" in text


# ---------------------------------------------------------------------------
# The real network (skipped without the extra)
# ---------------------------------------------------------------------------


def test_the_real_network_finds_a_hard_cut_on_the_right_frame(tmp_path):
    pytest.importorskip("torch")
    if transnet._weights_path() is None:
        pytest.skip("transnetv2-pytorch (the weights) is not installed")
    testsrc = tmp_path / "a.mp4"
    other = tmp_path / "b.mp4"
    for path, src in ((testsrc, "testsrc2=s=320x180:r=24"), (other, "mandelbrot=s=320x180:r=24")):
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src,
                "-frames:v", "60", "-pix_fmt", "yuv420p", str(path),
            ],
            check=True,
        )  # fmt: skip
    joined = tmp_path / "joined.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(testsrc), "-i", str(other),
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p", str(joined),
        ],
        check=True,
    )  # fmt: skip
    res = transnet.detect_cuts(str(joined), device="cpu")
    assert [c["frame"] for c in res["cuts"]] == [60]
    assert res["cuts"][0]["confidence"] > 0.9
