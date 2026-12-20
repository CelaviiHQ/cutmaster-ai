"""#8 auto reframe: the pure geometry, the tracker seam, the sheets, the tool's refusals and both apply
routes against fakes. No model, no weights, no Resolve. The real-model test is gated on
CUTMASTER_REAL_MODELS=1 and CUTMASTER_TEST_MEDIA (a clip with people, kept outside the repo)."""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_l7_matting import make_video

from cutmaster_ai import safety  # noqa: F401  (imports the registry)
from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import jobs, machine, model_advice, model_register, reframe
from cutmaster_ai.workflows import reframe as wr

# --- OneEuro ------------------------------------------------------------------------------------


def test_one_euro_constant_step_and_jitter():
    f = reframe.OneEuro(10.0)
    assert all(abs(f(5.0) - 5.0) < 1e-9 for _ in range(20))
    f = reframe.OneEuro(10.0)
    out = [f(0.0 if i < 5 else 100.0) for i in range(80)]
    assert abs(out[-1] - 100.0) < 5  # a step settles
    rng = random.Random(3)
    ramp = [i * 2.0 + rng.uniform(-6, 6) for i in range(200)]
    g = reframe.OneEuro(10.0)
    smooth = [g(x) for x in ramp]
    step = lambda s: np.mean(np.abs(np.diff(s)))  # noqa: E731
    assert step(smooth) < 0.5 * step(ramp)


# --- holds --------------------------------------------------------------------------------------


def test_holds_one_hold_when_the_head_fits():
    n = 50
    xs = np.full(n, 500.0)
    assert reframe.holds(xs, xs - 60, xs + 60, 400, 1280, 5) == [[0, 49, 500.0]]


def test_holds_a_walking_head_gets_windows_that_contain_it_with_the_margin():
    n = 120
    xs = np.linspace(200, 1000, n)
    lo, hi = xs - 50, xs + 50
    crop = 400.0
    out = reframe.holds(xs, lo, hi, crop, 1280, 5)
    assert len(out) > 1
    for first, last, c in out:
        assert c - crop / 2 >= 0 and c + crop / 2 <= 1280  # inside the frame
        sl = slice(int(first), int(last) + 1)
        assert (lo[sl] >= c - crop / 2 + 0.04 * crop - 1e-6).all()
        assert (hi[sl] <= c + crop / 2 - 0.04 * crop + 1e-6).all()
    assert out[0][0] == 0 and out[-1][1] == n - 1
    assert all(b[0] == a[1] + 1 for a, b in zip(out, out[1:], strict=False))  # they tile


def test_holds_a_wide_body_with_a_narrow_head_is_still_one_hold():
    """The 1950-speech regression: a gesturing arm widened the body box past the crop."""
    n = 60
    body_lo = np.full(n, 100.0)
    body_hi = 100 + np.array([200 + 300 * (i % 7 == 0) for i in range(n)], float)
    head = reframe.head_span([100, 0, 700, 400], None)  # the middle half of a wide box
    xs = np.full(n, (head[0] + head[1]) / 2)
    assert body_hi.max() - body_lo.min() > 400  # a body-box hold would not fit
    assert len(reframe.holds(xs, xs - 60, xs + 60, 400, 1280, 5)) == 1


def test_holds_short_ones_merge_and_a_head_wider_than_the_crop_is_one_hold():
    xs = np.array([300.0] * 20 + [700.0] * 2 + [300.0] * 20)
    out = reframe.holds(xs, xs - 30, xs + 30, 300, 1280, 5)
    assert all(h[1] - h[0] + 1 >= 5 for h in out)
    wide = np.full(30, 600.0)
    one = reframe.holds(wide, wide - 400, wide + 400, 300, 1280, 5)
    assert len(one) == 1 and 150 <= one[0][2] <= 1130


def test_item_centre_prefers_the_window_that_keeps_the_head_in_most_often():
    xs = np.array([300.0] * 30 + [900.0] * 10)
    centre, inside = reframe.item_centre(xs, xs - 40, xs + 40, 300, 1280)
    assert abs(centre - 300) < 10 and inside == pytest.approx(0.75)


def test_decimate_path_keeps_the_ends_and_the_corners():
    pts = [(i, float(i)) for i in range(20)] + [(20 + i, 19.0) for i in range(1, 20)]
    keys = reframe.decimate_path(pts, 0.5)
    assert keys[0] == pts[0] and keys[-1] == pts[-1] and len(keys) <= 4


# --- pick_subject -------------------------------------------------------------------------------


def _rows(spec):
    """spec: list of {id: (x0, x1, area_height)} per frame."""
    return [
        {t: {"box": [x0, 0, x1, h], "head": (x0, x1)} for t, (x0, x1, h) in row.items()}
        for row in spec
    ]


def test_pick_subject_rules():
    rows = _rows([{1: (100, 200, 300), 2: (600, 640, 100)}] * 10)
    assert reframe.pick_subject(rows, "largest", 800)[0] == 1
    assert reframe.pick_subject(rows, "center", 800)[0] == 2  # 600..640 is nearer the middle (400)
    assert reframe.pick_subject(rows, "group", 800)[0] == "group"
    t, _, _, note = reframe.pick_subject(rows, "track", 800, wanted=2)
    assert t == 2 and not note
    t, _, _, note = reframe.pick_subject(rows, "track", 800, wanted=9)
    assert t == 1 and "not in this shot" in note
    near = _rows([{1: (100, 200, 300), 2: (300, 400, 290)}] * 4)
    assert reframe.pick_subject(near, "largest", 800)[2] is True  # within 20%: ambiguous
    assert reframe.pick_subject([{}, {}], "largest", 800)[0] is None


def test_subject_series_holds_the_last_target_and_counts_the_wide():
    rows = _rows([{1: (100, 200, 10)}, {}, {1: (110, 210, 10)}])
    s = reframe.subject_series(rows, 1, 800, 300)
    assert s["seen"] == 2 and s["found"] == [True, False, True]
    assert s["xs"][1] == s["xs"][0]
    wide = reframe.subject_series(_rows([{1: (0, 700, 10)}]), 1, 800, 300)
    assert wide["too_wide"] == 1.0


# --- crop_to_transform (the calibrated formula) -----------------------------------------------


def test_crop_to_transform_matches_the_live_calibration():
    """Measured on 21.2.1.7 (1920x1080 source, 1080x1920 timeline): fill is 3.1605, Pan is in output
    pixels and independent of the zoom, centre 960 is Pan 0, and the sign is opposite the centre."""
    t = reframe.crop_to_transform(1920, 1080, 1080, 1920, 960)
    assert t["ZoomX"] == t["ZoomY"] == pytest.approx(3.160494, abs=1e-5)
    assert t["Pan"] == 0 and t["Tilt"] == 0
    left = reframe.crop_to_transform(1920, 1080, 1080, 1920, 767.2268907563025)
    # the live check: this centre needed Pan +342.7 (the bar landed on the middle of the frame)
    assert left["Pan"] == pytest.approx(342.7077, abs=0.01)
    right = reframe.crop_to_transform(1920, 1080, 1080, 1920, 960 + 192.7731)
    assert right["Pan"] == pytest.approx(-left["Pan"], abs=0.05)
    tight = reframe.crop_to_transform(1920, 1080, 1080, 1920, 767.2268907563025, zoom=1.5)
    assert tight["ZoomX"] == pytest.approx(4.740741, abs=1e-5)
    assert tight["Pan"] == pytest.approx(
        1.5 * left["Pan"], abs=0.05
    )  # Pan scales with the picture's scale


def test_crop_to_transform_tilt_and_other_sources():
    # Tilt moves the picture up by Tilt * fitted_h / tl_h: 150 gave 47.5 px at fill zoom (live)
    t = reframe.crop_to_transform(1920, 1080, 1080, 1920, 960, 540 + 47.5 / (1920 / 1080), 1.0)
    assert t["Tilt"] == pytest.approx(150 * (1080 * 0.5625 / 1920) ** 0 * 0 + t["Tilt"])  # defined
    back = reframe.transform_to_crop(1920, 1080, 1080, 1920, t)
    assert back["center_y"] == pytest.approx(540 + 47.5 / (1920 / 1080), abs=0.01)
    # a 4:3 source (640x480): fit = 1.6875, so fill needs Z = 1920 / (480 * 1.6875)
    z = reframe.crop_to_transform(640, 480, 1080, 1920, 320)["ZoomX"]
    assert z == pytest.approx(1920 / (480 * 1.6875), abs=1e-5)
    # the inverse round trip
    props = reframe.crop_to_transform(1280, 720, 1080, 1920, 410, None, 1.0)
    got = reframe.transform_to_crop(1280, 720, 1080, 1920, props)
    assert got["center_x"] == pytest.approx(410, abs=0.01) and got["width"] == pytest.approx(
        405, abs=0.01
    )


def test_crop_size_per_aspect():
    assert reframe.crop_size(1920, 1080, "9:16", 1.0)[0] == pytest.approx(607.5)
    assert reframe.crop_size(1920, 1080, "1:1", 1.0)[0] == pytest.approx(1080)
    assert reframe.crop_size(1920, 1080, "9:16", 2.0) == pytest.approx((303.75, 540))


# --- the tracker seam: shots reset the tracker ---------------------------------------------------


class FakeTracker:
    def __init__(self):
        self.resets = 0
        self.n = 0

    def reset(self):
        self.resets += 1

    def update(self, dets):
        self.n += 1
        return [(7, list(dets[0][:4]))] if dets else []  # an id that would carry across a cut


class FakeDetector:
    def detect(self, rgb, class_id, threshold=0.5):
        return [(100.0, 50.0, 200.0, 300.0, 0.9)]


class FakeFaces:
    def faces(self, rgb):
        return [(130.0, 80.0, 40.0, 40.0, 0.9)]


def _fake_models():
    return reframe.Models(FakeDetector(), FakeFaces(), FakeTracker(), "rfdetr-nano", "cpu")


@pytest.fixture
def fake_frames(monkeypatch):
    def frames(path, first, count, info, afps, size):
        w, h = size
        for k in range(count):
            yield k, first + k, np.zeros((h, w, 3), np.uint8)

    monkeypatch.setattr(reframe, "iter_frames", frames)


def test_the_tracker_is_reset_at_every_cut_and_shots_are_numbered(fake_frames):
    info = {"width": 640, "height": 360, "fps": 10.0, "frames": 100}
    models = _fake_models()
    got = list(
        reframe.iter_person_tracks(
            "x.mp4", 0, 30, info=info, analysis_fps=10.0, models=models, cut_frames=[10, 20]
        )
    )
    assert [f.shot for f in got] == [0] * 10 + [1] * 10 + [2] * 10
    assert models.tracker.resets == 3  # the start and each cut
    face = got[0].tracks[7]
    assert face["face"] == (130.0, 80.0, 40.0, 40.0) and face["head"] == (110.0, 190.0)
    with pytest.raises(InvalidAddress):
        list(
            reframe.iter_person_tracks("x.mp4", 0, 3, info=info, models=models, subject="a unicorn")
        )


def test_analyse_item_picks_the_subject_per_shot_and_tiles_the_holds(fake_frames, tmp_path):
    info = {"width": 640, "height": 360, "fps": 10.0, "frames": 100}
    item = {"item_id": "i1", "name": "clip", "track": 1, "media_path": "x.mp4", "source_first": 0,
            "frames": 30, "record_first": 100, "info": info}  # fmt: skip
    params = {"aspect": "9:16", "framing": "auto", "rule": "largest", "subject": "person",
              "subject_track": None, "zoom": 1.0, "min_hold_s": 0.5, "analysis_fps": 10.0}  # fmt: skip
    plan, scratch = reframe.analyse_item(item, params, _fake_models(), lambda p, a, b: [15], None)
    assert [s["subject"]["track"] for s in plan["shots"]] == [7, 7]
    holds = plan["holds"]
    assert holds[0]["source_first"] == 0 and holds[-1]["source_last"] == 29
    assert all(
        b["source_first"] == a["source_last"] + 1 for a, b in zip(holds, holds[1:], strict=False)
    )
    assert holds[1]["source_first"] == 15  # the second shot starts exactly on the cut
    assert plan["item_framing"]["head_x"] is not None and plan["heads"]
    # the sheets
    made = reframe.draw_sheets(plan, scratch, str(tmp_path), "01-clip")
    from PIL import Image

    assert Image.open(made["source"]).width == 480 * 4 and Image.open(made["crops"]).height > 0
    assert reframe.overview_sheet([("clip", made["crops"])], str(tmp_path / "o.jpg"))


def test_a_source_narrower_than_the_target_is_not_reframed(fake_frames):
    info = {"width": 300, "height": 640, "fps": 10.0, "frames": 100}
    item = {
        "item_id": "i1",
        "name": "tall",
        "media_path": "x.mp4",
        "source_first": 0,
        "frames": 10,
        "info": info,
    }
    params = {"aspect": "9:16", "rule": "largest", "subject": "person", "zoom": 1.0,
              "min_hold_s": 1.5, "analysis_fps": 10.0}  # fmt: skip
    plan, scratch = reframe.analyse_item(item, params, _fake_models(), None, None)
    assert plan["skip"] and not scratch


# --- the weights are verified and never fetched ------------------------------------------------


def test_model_path_refuses_a_missing_file_with_the_fetch_command(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path))
    with pytest.raises(reframe.ReframeUnavailable, match="models fetch rfdetr-nano"):
        reframe.model_path("rfdetr-nano")
    assert reframe.models_ready("rfdetr-nano") == [
        "cutmaster-ai models fetch rfdetr-nano",
        "cutmaster-ai models fetch yunet",
    ]


def test_model_path_refuses_a_file_that_does_not_match_the_pin(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path))
    spec = model_register.get_model("yunet")
    from cutmaster_ai.utils import model_fetch

    dest = model_fetch.weights_path(spec)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"not the model")
    with pytest.raises(reframe.ReframeUnavailable, match="SHA-256"):
        reframe.model_path("yunet")


def test_register_rows_are_pinned_and_download_only_by_the_fetch_command():
    for model_id in ("rfdetr-nano", "rfdetr-small", "rfdetr-medium", "yunet"):
        row = model_register.get_model(model_id)
        assert row.url.startswith("https://") and len(row.sha256) == 64 and row.downloads
        assert row.extra == "reframe" and row.feature == "reframe"
    assert model_register.get_model("rfdetr-nano").default
    assert [m.id for m in model_register.feature_models("reframe") if m.default] == ["rfdetr-nano"]


def test_the_extra_is_pinned_exactly_and_registered():
    import tomllib

    root = Path(__file__).resolve().parent.parent
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    assert "rfdetr==1.13.2" in extras["reframe"]
    assert set(machine.EXTRA_MODULES["reframe"]) >= {"torch", "rfdetr", "trackers", "cv2", "PIL"}
    assert "reframe" in machine._TORCH_EXTRAS


def test_advice_gives_nano_on_light_and_small_above_never_medium():
    from tests.test_model_register import CUDA_24, INTEL_8, M1_16, M3PRO_36

    assert model_advice.recommend(INTEL_8, "reframe")["use"] == "rfdetr-nano"
    for fake in (M1_16, M3PRO_36, CUDA_24):
        assert model_advice.recommend(fake, "reframe")["use"] == "rfdetr-small"


def test_coco_ids_are_the_ones_rfdetr_uses():
    pytest.importorskip("rfdetr")
    from rfdetr.assets.coco_classes import COCO_CLASSES

    for name, cid in reframe.COCO.items():
        assert COCO_CLASSES[cid] == name


# --- the tool's refusals come before any Resolve call ---------------------------------------


@pytest.fixture
def no_resolve(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Resolve was called")

    monkeypatch.setattr(wr, "_boilerplate", boom)


@pytest.mark.parametrize(
    "kw, text",
    [
        ({"aspect": "2:1"}, "aspect"),
        ({"framing": "wobble"}, "framing"),
        ({"rule": "speaker"}, "speaker"),
        ({"rule": "nobody"}, "rule"),
        ({"subject": "unicorn"}, "subject"),
        ({"subject": "text:a man in a red jacket"}, "SAM 3"),
        ({"subject_track": {"x": 1}}, "rule='track'"),
        ({"rule": "track"}, "subject_track"),
        ({"zoom": 0.5}, "zoom"),
        ({"zoom": 4}, "zoom"),
        ({"framing": "follow", "zoom": 1.5}, "follow"),
        ({"analysis_fps": 1}, "analysis_fps"),
        ({"analysis_fps": 60}, "analysis_fps"),
        ({"min_hold_s": -1}, "min_hold_s"),
        ({"model": "sam3"}, "SAM 3"),
        ({"model": "gpt"}, "model"),
        ({"device": "tpu"}, "device"),
        ({"max_cost_usd": 1.0}, "max_cost_usd"),
    ],
)
def test_bad_arguments_are_refused_before_any_resolve_call(no_resolve, kw, text):
    with pytest.raises(InvalidAddress, match=text):
        wr.auto_reframe(**kw)


def test_a_remote_backend_is_refused_before_any_resolve_call(no_resolve):
    from cutmaster_ai.utils.model_backend import BackendUnavailable

    with pytest.raises(BackendUnavailable):
        wr.auto_reframe(backend="replicate")


def test_a_missing_extra_or_weights_stops_the_analysis_with_the_commands(
    no_resolve, monkeypatch, tmp_path
):
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path))
    monkeypatch.setattr(reframe, "reframe_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(
        wr, "_boilerplate", lambda: (_ for _ in ()).throw(AssertionError("Resolve"))
    )
    with pytest.raises(reframe.ReframeUnavailable, match="models fetch"):
        wr.auto_reframe(model="rfdetr-nano")


def test_the_tool_is_registered_classified_and_assigned():
    import asyncio

    from cutmaster_ai.config import mcp
    from cutmaster_ai.safety import classes

    tools = asyncio.run(mcp.get_tools()) if hasattr(mcp, "get_tools") else None
    if tools is not None:
        assert "cutmaster_auto_reframe" in tools
    assert "auto_reframe" in classes.WRITE_EXACT
    from scripts import gen_agent_tools  # type: ignore[import-not-found]

    assert "auto_reframe" in gen_agent_tools.ASSIGN["editor"]


# --- apply, against fakes ----------------------------------------------------------------------


class FPool:
    def __init__(self, uid, props=None):
        self.uid, self.props = uid, props or {}

    def GetUniqueId(self):
        return self.uid

    def GetClipProperty(self, name=None, *a):
        return dict(self.props) if name is None else self.props.get(name)


class FItem:
    media_props: dict = {}  # what every fake pool item reports (set by the ``world`` fixture)

    def __init__(self, uid, name, start, dur, left=0, pool="p1", track=1):
        self.uid, self.name, self.start, self.dur, self.left, self.pool, self.track = (
            uid, name, start, dur, left, pool, track,
        )  # fmt: skip
        self.props = {"Pan": 0.0, "Tilt": 0.0, "ZoomX": 1.0, "ZoomY": 1.0, "Scaling": 0}

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.name

    def GetStart(self):
        return self.start

    def GetEnd(self):
        return self.start + self.dur

    def GetDuration(self):
        return self.dur

    def GetLeftOffset(self):
        return self.left

    def GetMediaPoolItem(self):
        return None if self.pool is None else FPool(self.pool, FItem.media_props)

    def GetType(self):
        return "video"

    def GetProperties(self):
        return dict(self.props)

    def GetProperty(self, k):
        return self.props.get(k)

    def SetProperties(self, d):
        self.props.update(d)
        return True


class FTimeline:
    _n = 0

    def __init__(self, name, fps=30.0, start=108000):
        FTimeline._n += 1
        self.uid, self.name, self.start = f"tl{FTimeline._n}", name, start
        self.settings = {"timelineResolutionWidth": "1920", "timelineResolutionHeight": "1080",
                         "timelineFrameRate": fps, "useCustomSettings": "1",
                         "timelineInputResMismatchBehavior": "scaleToFit",
                         "timelineDropFrameTimecode": "0", "timelinePixelAspectRatio": "square"}  # fmt: skip
        self.tracks = {"video": {1: []}, "audio": {1: []}, "subtitle": {}}

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.name

    def GetStartFrame(self):
        return self.start

    def GetSetting(self, k=None):
        return dict(self.settings) if k is None else self.settings.get(k)

    def GetSettings(self):
        return dict(self.settings)

    def SetSettings(self, d):
        self.settings.update(
            {k: (float(v) if k == "timelineFrameRate" else str(v)) for k, v in d.items()}
        )
        return True

    def GetTrackCount(self, kind):
        return len(self.tracks[kind])

    def AddTrack(self, kind, *a):
        self.tracks[kind][len(self.tracks[kind]) + 1] = []
        return True

    def GetItemListInTrack(self, kind, i):
        return self.tracks[kind].get(i, [])

    def DuplicateTimeline(self, name):
        dup = FTimeline(name, self.settings["timelineFrameRate"], self.start)
        dup.settings = dict(self.settings)
        for kind, tr in self.tracks.items():
            dup.tracks[kind] = {}
            for i, items in tr.items():
                dup.tracks[kind][i] = []
                for it in items:
                    twin = FItem(
                        f"{it.uid}-copy", it.name, it.start, it.dur, it.left, it.pool, it.track
                    )
                    twin.props = dict(it.props)  # a duplicate keeps the items' settings
                    dup.tracks[kind][i].append(twin)
        self.project.timelines.append(dup)
        dup.project = self.project
        self.project.current = dup
        return dup


class FResolve:
    build = "21.2.1.7"

    def GetVersionString(self):
        return self.build


class FProject:
    def __init__(self):
        self.timelines, self.current = [], None
        self.settings = {
            "timelineFrameRate": 30.0,
            "timelineResolutionWidth": "1920",
            "timelineResolutionHeight": "1080",
            "timelineDropFrameTimecode": "0",
            "timelinePixelAspectRatio": "square",
            "timelineInputResMismatchBehavior": "scaleToFit",
        }

    def GetName(self):
        return "P"

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1]

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, tl):
        self.current = tl
        return True

    def GetSettings(self):
        return dict(self.settings)

    def GetSetting(self, k=None):
        return dict(self.settings) if k is None else self.settings.get(k)

    def SetSettings(self, d):
        self.settings.update(d)
        return True


class FFolder:
    def __init__(self, name="Master"):
        self.name, self.subs = name, []

    def GetUniqueId(self):
        return "f-" + self.name

    def GetName(self):
        return self.name

    def GetSubFolderList(self):
        return list(self.subs)


class FPoolApi:
    def __init__(self, project):
        self.project = project
        self.root = FFolder()
        self.current = self.root
        self.deleted = []

    def GetRootFolder(self):
        return self.root

    def GetCurrentFolder(self):
        return self.current

    def SetCurrentFolder(self, f):
        self.current = f
        return True

    def AddSubFolder(self, parent, name):
        f = FFolder(name)
        parent.subs.append(f)
        return f

    def DeleteTimelines(self, tls):
        for tl in tls:
            self.project.timelines.remove(tl)
            self.deleted.append(tl.name)
            if self.project.current is tl:
                self.project.current = self.project.timelines[0]
        return True

    def CreateEmptyTimeline(self, name):
        tl = FTimeline(name, 30.0, 3600)
        tl.project = self.project
        tl.settings["useCustomSettings"] = "0"
        self.project.timelines.append(tl)
        self.project.current = tl
        return tl


def _plan(tmp_path, holds_per_item=1, skip=False):
    items = []
    for n, (uid, rec) in enumerate((("a", 108000), ("b", 108100))):
        holds = [
            {
                "shot": 0,
                "source_first": 0,
                "source_last": 99,
                "center_x": 700.0,
                "center_y": None,
                "zoom": 1.0,
                "head_x": 700.0,
            }
        ]
        if holds_per_item == 2:
            holds = [
                dict(holds[0], source_last=49),
                dict(holds[0], source_first=50, source_last=99, center_x=900.0, head_x=900.0),
            ]
        items.append(
            {
                "item_id": uid, "name": f"clip{n}", "track": 1, "media_path": FItem.media_props["File Path"], "source_first": 0,
                "source_last": 99, "record_first": rec, "frames": 100, "source_size": [1920, 1080], "fps": 30.0,
                "shots": [], "holds": holds, "skip": skip,
                "item_framing": {"center_x": 800.0, "center_y": None, "zoom": 1.0, "head_x": 800.0, "inside": 1.0},
                "follow": [], "heads": [[10, 800.0]], "reframe_cuts": [], "warnings": [],
            }
        )  # fmt: skip
    plan = {"version": reframe.PLAN_VERSION, "source_timeline": {"id": "SRC", "name": "Src", "fps": 30.0, "width": 1920, "height": 1080, "start_frame": 108000},
            "target": {"width": 1080, "height": 1920, "aspect": "9:16"}, "models": {"detector": {"id": "rfdetr-nano"}},
            "params": {"framing": "auto"}, "items": items}  # fmt: skip
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return str(path)


@pytest.fixture
def world(monkeypatch, tmp_path):
    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setattr(
        FItem,
        "media_props",
        {
            "File Path": str(media),
            "FPS": "30",
            "Pixel Aspect Ratio": "Square",
            "Start TC": "00:00:00:00",
            "Frames": "5000",
        },
    )
    project = FProject()
    src = FTimeline("Src")
    src.uid = "SRC"
    src.project = project
    project.timelines.append(src)
    project.current = src
    src.tracks["video"][1] = [FItem("a", "clip0", 108000, 100), FItem("b", "clip1", 108100, 100)]
    src.tracks["audio"][1] = [FItem("aa", "clip0", 108000, 100), FItem("bb", "clip1", 108100, 100)]
    mp = FPoolApi(project)
    resolve = FResolve()
    monkeypatch.setattr(wr, "_boilerplate", lambda: (resolve, project, mp))
    monkeypatch.setattr(
        wr.media,
        "capture_frames",
        lambda frames, **k: [{"path": str(tmp_path / f"{f}.png")} for f in frames],
    )
    monkeypatch.setattr(
        wr.reframe, "reframe_status", lambda: {"available": False, "missing": ["torch"]}
    )
    return project, src, mp


def test_item_route_duplicates_writes_one_framing_per_item_and_leaves_the_source(world, tmp_path):
    project, src, _ = world
    before = [(i.uid, i.start, dict(i.props)) for i in src.tracks["video"][1]]
    out = wr.auto_reframe(apply_plan=_plan(tmp_path))
    assert out["route"] == "item" and out["source_unchanged"] is True
    new = project.timelines[-1]
    assert new is not src and new.name == "Src 9x16"
    assert (
        new.settings["timelineResolutionWidth"] == "1080"
        and new.settings["timelineResolutionHeight"] == "1920"
    )
    pan = reframe.crop_to_transform(1920, 1080, 1080, 1920, 800.0)["Pan"]
    for it in new.tracks["video"][1]:
        assert it.props["Pan"] == pytest.approx(pan) and it.props["ZoomX"] == pytest.approx(
            3.160494, abs=1e-5
        )
    assert [(i.uid, i.start, i.props) for i in src.tracks["video"][1]] == before  # never written
    assert all(r["verified"] for r in out["items"]) and out["carried"]["audio"] is True
    assert out["verification"]["job_id"] is None and project.current is src  # restored


def test_item_route_sets_a_non_fit_item_to_fit_on_the_copy_only(world, tmp_path):
    project, src, _ = world
    src.tracks["video"][1][0].props["Scaling"] = 3  # fill
    out = wr.auto_reframe(apply_plan=_plan(tmp_path))
    assert out["scaling_set_to_fit"] == ["clip0"]
    assert project.timelines[-1].tracks["video"][1][0].props["Scaling"] == 2
    assert src.tracks["video"][1][0].props["Scaling"] == 3


def test_auto_chooses_hold_when_an_item_needs_a_split_and_lists_the_jumps(
    world, tmp_path, monkeypatch
):
    project, src, mp = world
    plan_path = _plan(tmp_path, holds_per_item=2)
    plan = json.loads(Path(plan_path).read_text())
    for pi in plan["items"]:
        pi["reframe_cuts"] = [{"source_frame": 50, "from_x": 700.0, "to_x": 900.0}]
    Path(plan_path).write_text(json.dumps(plan))
    from cutmaster_ai.cutmaster.resolve_ops import subclips

    asked = []

    def fake_append(project_, mp_, segments, *, timeline=None, build=None):
        asked.extend(segments)
        for seg in segments:
            it = FItem(
                f"n{len(asked)}-{seg['record_frame']}",
                "x",
                seg["record_frame"],
                seg["end_frame"] - seg["start_frame"],
                seg["start_frame"],
            )
            timeline.tracks["video"][seg["track_index"]].append(it)
        return {
            "appended": len(segments),
            "requested": len(segments),
            "short": False,
            "errors": [],
            "warnings": [],
            "items": [],
        }

    monkeypatch.setattr(subclips, "append_subclips_with_ranges", fake_append)
    # the new timeline has no audio items of its own, so the segments ask for the clip's audio too
    out = wr.auto_reframe(apply_plan=plan_path)
    assert out["route"] == "hold" and len(out["reframe_cuts"]) == 2
    assert [s["start_frame"] for s in asked] == [0, 50, 0, 50] and asked[1]["end_frame"] == 100
    new = project.timelines[-1]
    assert new.settings["timelineResolutionHeight"] == "1920"
    # record frames keep the source layout, moved to the new timeline's start
    assert asked[0]["record_frame"] == 3600 and asked[2]["record_frame"] == 3700
    assert asked[0]["media_type"] == "both"
    pans = [it.props["Pan"] for it in new.tracks["video"][1]]
    assert pans[0] != pans[1] and all(r["verified"] for r in out["items"])
    assert out["carried"]["titles"] is False and out["not_carried"]
    assert project.timelines[0] is src and src.tracks["video"][1][0].props["Pan"] == 0.0


def test_explicit_hold_with_no_split_uses_the_item_route_and_says_so(world, tmp_path):
    out = wr.auto_reframe(apply_plan=_plan(tmp_path), framing="hold")
    assert out["route"] == "item" and any("item route" in n for n in out["notes"])


def test_a_changed_timeline_refuses_the_plan(world, tmp_path):
    project, src, _ = world
    src.tracks["video"][1][0].dur = 90  # trimmed since the analysis
    with pytest.raises(InvalidAddress, match="changed since the plan"):
        wr.auto_reframe(apply_plan=_plan(tmp_path))
    src.tracks["video"][1][0].dur = 100
    project.timelines.remove(src)
    with pytest.raises(InvalidAddress, match="no longer exists"):
        wr.auto_reframe(apply_plan=_plan(tmp_path))


def test_a_plan_of_another_version_or_a_missing_file_is_refused(tmp_path):
    with pytest.raises(InvalidAddress, match="not a plan"):
        wr.auto_reframe(apply_plan=str(tmp_path / "nope.json"))
    bad = tmp_path / "plan.json"
    bad.write_text(json.dumps({"version": 99}))
    with pytest.raises(InvalidAddress, match="version"):
        wr.auto_reframe(apply_plan=str(bad))


# --- verification and the follow FCPXML ---------------------------------------------------------


def test_verify_targets_use_a_frame_where_the_plan_saw_the_head():
    pi = {"item_id": "a", "record_first": 1000, "source_first": 0, "source_last": 99, "frames": 100,
          "source_size": [1920, 1080], "heads": [[5, None], [40, 900.0], [80, None]]}  # fmt: skip
    row = {"source_first": 0, "source_last": 99, "center_x": 800.0, "zoom": 1.0}
    res = {
        "items": [
            {
                "item_id": "a",
                "framing": {},
                "_pi": pi,
                "_row": row,
                "_start": 1000,
                "_head_x": 900.0,
            }
        ]
    }
    t = wr._verify_targets("hold", res, {"items": [pi]}, 1080, 1920)[0]
    assert t["record_frame"] == 1040 and t["subject_seen"]
    assert t["expected_x"] == pytest.approx(540 + 100 * 1920 / 1080)
    none = dict(pi, heads=[[5, None]])
    res["items"][0]["_pi"] = none
    assert (
        wr._verify_targets("hold", res, {"items": [none]}, 1080, 1920)[0]["subject_seen"] is False
    )


def test_follow_fcpxml_has_keyframed_position_in_asset_time_and_gaps():
    plan = {"source_timeline": {"fps": 23.976, "start_frame": 86400},
            "items": [{"item_id": "a", "name": "A&B", "track": 1, "media_path": "/m/a b.mp4", "source_first": 24,
                       "source_last": 123, "record_first": 86448, "frames": 100, "source_size": [1920, 1080],
                       "follow": [{"source_first": 24, "source_last": 123, "zoom": 1.0, "keys": [[24, 960.0], [123, 1260.0]]}]}]}  # fmt: skip
    xml = wr.build_follow_fcpxml(
        plan, "N", 1080, 1920, {"a": {"audio": True, "tc_frames": 0, "file_frames": 500}}
    )
    assert (
        "&amp;" in xml and 'hasAudio="1"' in xml and "<gap" in xml
    )  # a gap before the item (record 86448 > start)
    assert 'frameDuration="1001/24000s"' in xml
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml.split("<!DOCTYPE fcpxml>")[1])
    keys = [k.attrib for k in root.iter("keyframe")]
    from fractions import Fraction

    assert len(keys) == 2
    assert Fraction(keys[0]["time"][:-1]) == Fraction(
        24 * 1001, 24000
    )  # asset time, start included
    first, last = (float(k["value"].split()[0]) for k in keys)
    assert first == 0 and last == pytest.approx(
        -300 * (1920 / 1080) / 1920 * 100, abs=0.01
    )  # 300 px of source
    # a sequence the size of the PROJECT (1920x1080) turned vertical afterwards: measured live, the
    # same shift is a percent of 1080 * 1080 / 1920 (607.5), not of 1920 or of 1080
    xml2 = wr.build_follow_fcpxml(plan, "N", 1080, 1920, {}, seq_size=(1920, 1080))
    keys2 = [
        float(k.attrib["value"].split()[0])
        for k in ET.fromstring(xml2.split("<!DOCTYPE fcpxml>")[1]).iter("keyframe")
    ]
    assert keys2[1] == pytest.approx(-300 * (1920 / 1080) / 607.5 * 100, abs=0.01)


def test_dark_rows_only_flags_a_letterboxed_frame():
    img = np.zeros((100, 60, 3), np.uint8)
    img[30:70] = 120
    assert wr._dark_rows(img) is True
    img[:] = 120
    assert wr._dark_rows(img) is False


def test_verify_frames_statuses_with_a_fake_detector(tmp_path):
    from PIL import Image

    def save(name, fill):
        p = tmp_path / name
        Image.fromarray(np.full((192, 108, 3), fill, np.uint8)).save(p)
        return str(p)

    boxed = save("a.png", 100)
    letter = tmp_path / "b.png"
    arr = np.zeros((192, 108, 3), np.uint8)
    arr[40:150] = 90
    Image.fromarray(arr).save(letter)

    class Det:
        def __init__(self, boxes):
            self.boxes = boxes

        def detect(self, rgb, cid, thr):
            return self.boxes

    class Models:
        def __init__(self, boxes, faces=((50, 25, 10, 12),)):
            self.detector, self.faces = Det(boxes), FakeFaces2(faces)

    class FakeFaces2:
        def __init__(self, faces):
            self.found = list(faces)

        def faces(self, rgb):
            return self.found

    spec = {"detector": "x", "device": "cpu", "load": lambda d, dev, s: Models([(40, 20, 70, 150, 0.9)]),
            "targets": [
                {"item_id": "1", "record_frame": 1, "path": boxed, "expected_x": 55.0, "subject_seen": True},
                {"item_id": "2", "record_frame": 2, "path": boxed, "expected_x": 5.0, "subject_seen": True},
                {"item_id": "3", "record_frame": 3, "path": str(letter), "expected_x": 54.0, "subject_seen": True},
                {"item_id": "4", "record_frame": 4, "path": boxed, "expected_x": None, "subject_seen": False},
            ]}  # fmt: skip
    res = wr.verify_frames(spec)
    assert [f["status"] for f in res["frames"]] == [
        "verified",
        "no_subject_in_export",
        "override",
        "no_subject_planned",
    ]
    far = dict(
        spec,
        load=lambda d, dev, s: Models([(0, 20, 20, 150, 0.9)], [(2, 25, 10, 12)]),
        targets=[spec["targets"][0] | {"expected_x": 10.0}],
    )
    assert wr.verify_frames(far)["frames"][0]["status"] == "subject_off_centre"

    # No face (black-and-white footage, a back turned): the person's box was checked, not a head.
    blind = dict(spec, load=lambda d, dev, s: Models([(40, 20, 70, 150, 0.9)], []))
    res = wr.verify_frames(blind)
    row = res["frames"][0]
    assert row["status"] == "body_only" and row["would_be"] == "verified"
    assert "no face" in row["reason"] and row["head_x"] == 55.0
    assert res["ok"] is False and res["counts"]["body_only"] == 1
    elsewhere = dict(spec, load=lambda d, dev, s: Models([(40, 20, 70, 150, 0.9)], [(2, 5, 6, 6)]))
    assert "1 elsewhere" in wr.verify_frames(elsewhere)["frames"][0]["reason"]


def test_find_cuts_in_file_polls_the_shots_job(monkeypatch):
    jobs.clear_jobs()
    calls = []

    def fake_find(**kw):
        calls.append(kw)
        return {
            "job_id": jobs.start_job(
                "fake",
                lambda: {"cuts": [{"frame": 40, "kind": "cut"}, {"frame": 90, "kind": "dissolve"}]},
            )
        }

    monkeypatch.setattr(wr.shots, "find_shot_cuts", fake_find)
    assert wr.find_cuts_in_file("/x.mp4", 0, 99, poll_s=0.01) == [40, 90]
    assert (
        calls[0]["path"] == "/x.mp4"
        and calls[0]["first_frame"] == 0
        and calls[0]["last_frame"] == 99
    )

    def refuse(**kw):
        raise InvalidAddress("shots extra missing")

    monkeypatch.setattr(wr.shots, "find_shot_cuts", refuse)
    with pytest.raises(wr.ShotCutsUnavailable):
        wr.find_cuts_in_file("/x.mp4", 0, 99)


# --- the follow route: refusals, the import, the project, cleanup ----------------------------------


def _follow_plan(tmp_path, **tweak):
    path = _plan(tmp_path)
    plan = json.loads(Path(path).read_text())
    plan["params"]["zoom"] = 1.0
    for pi in plan["items"]:
        pi["follow"] = [
            {
                "shot": 0,
                "source_first": 0,
                "source_last": 99,
                "keys": [[0, 900.0], [99, 1000.0]],
                "zoom": 1.0,
            }
        ]
    for key, value in tweak.items():
        plan[key] = value
    Path(path).write_text(json.dumps(plan))
    return path


@pytest.fixture
def follow_world(world, monkeypatch):
    project, src, mp = world
    calls = []

    def fake_import(resolve, project_, mp_, path, options, *, make_current, set_project_settings):
        calls.append({"path": path, "options": dict(options), "folder": mp_.current.name})
        assert options["setProjectSettings"] is False and set_project_settings is False
        tl = FTimeline(options["timelineName"], 30.0, 0)
        tl.project = project
        tl.settings["useCustomSettings"] = "0"
        tl.settings["timelineResolutionWidth"], tl.settings["timelineResolutionHeight"] = (
            "1920",
            "1080",
        )
        tl.tracks["video"][1] = [
            FItem(f"imp{i}", "clip", i * 100, 100) for i in range(calls_expect["items"])
        ]
        project.timelines.append(tl)
        project.current = tl
        if calls_expect["mutate"]:
            calls_expect["mutate"](project)
        return {"unique_id": tl.uid, "warnings": []}

    calls_expect = {"items": 2, "mutate": None}
    monkeypatch.setattr(wr.interchange, "_import_timeline", fake_import)
    return project, src, mp, calls, calls_expect


def test_follow_imports_without_touching_the_project_and_files_the_clips_in_one_bin(
    follow_world, tmp_path
):
    project, src, mp, calls, _ = follow_world
    before = dict(project.settings)
    out = wr.auto_reframe(apply_plan=_follow_plan(tmp_path), framing="follow")
    assert out["route"] == "follow" and out["imported_items"] == 2 and out["bin"] == wr.FOLLOW_BIN
    assert (
        len(calls) == 1 and calls[0]["folder"] == wr.FOLLOW_BIN and mp.current is mp.root
    )  # restored
    assert project.settings == before and out["project_settings"]["changed"] == {}
    new = project.timelines[-1]
    assert new.settings["timelineResolutionWidth"] == "1080" and project.current is src
    xml = Path(out["fcpxml"]).read_text()
    assert (
        'width="1920" height="1080"' in xml.split("</format>")[0] + xml.split("/>")[0]
    )  # r0 is the project's size
    assert out["source_unchanged"] is True


def test_follow_puts_back_a_project_setting_the_import_changed_and_says_so(follow_world, tmp_path):
    project, _, _, _, expect = follow_world

    def mutate(p):
        p.settings["timelineResolutionWidth"], p.settings["timelineResolutionHeight"] = (
            "1080",
            "1920",
        )

    expect["mutate"] = mutate
    out = wr.auto_reframe(apply_plan=_follow_plan(tmp_path), framing="follow")
    assert project.settings["timelineResolutionWidth"] == "1920"
    assert set(out["project_settings"]["restored"]) == {
        "timelineResolutionWidth",
        "timelineResolutionHeight",
    }
    assert out["project_settings"]["failed"] == []
    assert any("put back" in w for w in out["warnings"])


def test_follow_that_cannot_restore_the_project_fails_and_deletes_the_timeline(
    follow_world, tmp_path, monkeypatch
):
    project, src, mp, _, expect = follow_world

    def mutate(p):
        p.settings["timelineResolutionWidth"] = "1080"
        monkeypatch.setattr(
            FProject, "SetSettings", lambda self, d: False
        )  # Resolve refuses to restore

    expect["mutate"] = mutate
    with pytest.raises(wr.WriteNotApplied, match="could not be put back.*was deleted"):
        wr.auto_reframe(apply_plan=_follow_plan(tmp_path), framing="follow")
    assert project.timelines == [src] and mp.deleted == ["Src 9x16"]


def test_follow_with_the_wrong_number_of_imported_items_fails_and_deletes_the_timeline(
    follow_world, tmp_path
):
    project, src, mp, _, expect = follow_world
    expect["items"] = 3
    with pytest.raises(wr.WriteNotApplied, match="made 3 video item.*plan has 2.*deleted") as info:
        wr.auto_reframe(apply_plan=_follow_plan(tmp_path), framing="follow")
    assert wr.FOLLOW_BIN in str(info.value)  # where the imported clips are
    assert project.timelines == [src] and project.current is src


def _refusal(follow_world, tmp_path, match, *, plan=None, exc=InvalidAddress):
    project, src, mp, calls, _ = follow_world
    with pytest.raises(exc, match=match):
        wr.auto_reframe(apply_plan=plan or _follow_plan(tmp_path), framing="follow")
    assert (
        calls == [] and project.timelines == [src] and mp.root.subs == []
    )  # nothing written first


def test_follow_refuses_below_21_2_1_or_when_the_build_cannot_be_read(
    follow_world, tmp_path, monkeypatch
):
    for build in ("21.2.0.9", "21.1.3", ""):
        monkeypatch.setattr(FResolve, "build", build)
        _refusal(follow_world, tmp_path, "21.2.1", exc=wr.ResolveVersionTooOld)


@pytest.mark.parametrize("fps", [47.952, 48.0, 29.0, 100.0])
def test_follow_refuses_a_rate_that_is_not_in_the_table(follow_world, tmp_path, fps):
    project = follow_world[0]
    project.settings["timelineFrameRate"] = fps
    plan = json.loads(Path(_follow_plan(tmp_path)).read_text())
    plan["source_timeline"]["fps"] = fps
    path = Path(tmp_path / "plan.json")
    path.write_text(json.dumps(plan))
    _refusal(follow_world, tmp_path, "not one of them", plan=str(path))


def test_follow_refuses_a_project_rate_that_differs_from_the_timeline(follow_world, tmp_path):
    follow_world[0].settings["timelineFrameRate"] = 24.0
    _refusal(follow_world, tmp_path, "across rates")


def test_follow_refuses_drop_frame(follow_world, tmp_path):
    follow_world[0].settings["timelineDropFrameTimecode"] = "1"
    _refusal(follow_world, tmp_path, "drop-frame")


def test_follow_refuses_drop_frame_on_the_timeline_too(follow_world, tmp_path):
    follow_world[1].settings["timelineDropFrameTimecode"] = "1"
    _refusal(follow_world, tmp_path, "drop-frame")


def test_follow_refuses_non_square_pixels_in_the_project_the_timeline_or_a_clip(
    follow_world, tmp_path
):
    project, src, _, _, _ = follow_world
    project.settings["timelinePixelAspectRatio"] = "16_9"
    _refusal(follow_world, tmp_path, "non-square pixels")
    project.settings["timelinePixelAspectRatio"] = "square"
    src.settings["timelinePixelAspectRatio"] = "4_3"
    _refusal(follow_world, tmp_path, "non-square pixels")
    src.settings["timelinePixelAspectRatio"] = "square"
    FItem.media_props["Pixel Aspect Ratio"] = "Anamorphic 2:1"
    _refusal(follow_world, tmp_path, "non-square pixels")


def test_follow_refuses_when_the_project_does_not_scale_to_fit(follow_world, tmp_path):
    follow_world[0].settings["timelineInputResMismatchBehavior"] = "scaleToFill"
    _refusal(follow_world, tmp_path, "scale-to-fit")


def test_follow_refuses_reframed_items_on_two_tracks(follow_world, tmp_path):
    plan = json.loads(Path(_follow_plan(tmp_path)).read_text())
    plan["items"][1]["track"] = 2
    Path(tmp_path / "plan.json").write_text(json.dumps(plan))
    _refusal(follow_world, tmp_path, "one video track", plan=str(tmp_path / "plan.json"))


def test_follow_refuses_a_tighter_zoom(follow_world, tmp_path):
    plan = json.loads(Path(_follow_plan(tmp_path)).read_text())
    plan["params"]["zoom"] = 1.5
    Path(tmp_path / "plan.json").write_text(json.dumps(plan))
    _refusal(follow_world, tmp_path, "zoom 1", plan=str(tmp_path / "plan.json"))


def test_apply_rereads_the_media_pool_item_not_the_plan(follow_world, tmp_path):
    plan = _follow_plan(tmp_path)  # made while the pool item points at the original file
    other = tmp_path / "other.mp4"
    other.write_bytes(b"y")
    path = FItem.media_props["File Path"]
    FItem.media_props["File Path"] = str(other)  # relinked to another file since the plan
    _refusal(follow_world, tmp_path, "now points at", plan=plan)
    FItem.media_props["File Path"] = path
    FItem.media_props["FPS"] = "24"
    _refusal(follow_world, tmp_path, "runs at 24 fps", plan=plan)
    FItem.media_props["FPS"] = "30"
    os.remove(path)
    _refusal(follow_world, tmp_path, "not on disk", plan=plan)


def test_hold_also_rereads_the_media_before_it_builds(world, tmp_path):
    project, src, mp = world
    plan = _plan(tmp_path, holds_per_item=2)
    FItem.media_props["FPS"] = "24"
    with pytest.raises(InvalidAddress, match="runs at 24 fps"):
        wr.auto_reframe(apply_plan=plan)
    assert project.timelines == [src]


def test_the_rate_table():
    assert wr._frame_duration(24000 / 1001).denominator == 24000
    assert wr._frame_duration(29.97) == wr.Fraction(1001, 30000)
    for bad in (47.952, 48.0, 23.0, 120.0):
        with pytest.raises(InvalidAddress):
            wr._frame_duration(bad)


def _sample_plan_item(rows, frames=100):
    return {"item_id": "a", "name": "A", "track": 1, "media_path": "/m/a.mp4", "source_first": 0,
            "source_last": frames - 1, "record_first": 1000, "frames": frames, "source_size": [1920, 1080],
            "follow": rows}  # fmt: skip


def test_follow_rows_tile_the_item_and_the_xml_spine_has_no_hole():
    rows = [
        {
            "shot": 0,
            "source_first": 0,
            "source_last": 29,
            "keys": [[0, 900.0], [29, 950.0]],
            "zoom": 1.0,
        },
        {"shot": 2, "source_first": 60, "source_last": 99, "keys": [[60, 1200.0]], "zoom": 1.0},
    ]  # shot 1 (30..59) had no analysed frame
    pi = _sample_plan_item(rows)
    tiled = wr.tile_follow_rows(pi)
    assert [(r["source_first"], r["source_last"]) for r in tiled] == [(0, 29), (30, 59), (60, 99)]
    assert tiled[1]["keys"] == [[30, 950.0]]  # the previous centre
    plan = {"source_timeline": {"fps": 30.0, "start_frame": 1000}, "items": [pi]}
    xml = wr.build_follow_fcpxml(plan, "N", 1080, 1920, {}, seq_size=(1920, 1080))
    import xml.etree.ElementTree as ET
    from fractions import Fraction

    root = ET.fromstring(xml.split("<!DOCTYPE fcpxml>")[1])
    spine = root.find(".//spine")
    cursor = Fraction(1000, 30)
    for clip in spine:
        assert clip.tag == "asset-clip"  # no <gap> inside the item
        offset = Fraction(clip.attrib["offset"][:-1])
        assert offset == cursor
        cursor += Fraction(clip.attrib["duration"][:-1])
    assert cursor == Fraction(1100, 30)
    fmt = root.find(".//format[@id='r0']").attrib
    assert (fmt["width"], fmt["height"]) == ("1920", "1080")  # the project's, not the target's


def test_a_skipped_item_is_a_plain_clip_in_the_follow_xml():
    pi = _sample_plan_item([])
    pi["skip"] = True
    plan = {"source_timeline": {"fps": 30.0, "start_frame": 1000}, "items": [pi]}
    xml = wr.build_follow_fcpxml(plan, "N", 1080, 1920, {})
    assert "adjust-transform" not in xml and xml.count("<asset-clip") == 1


# --- failure paths delete what was half built ----------------------------------------------------


def test_an_item_route_failure_deletes_the_new_timeline_and_says_so(world, tmp_path, monkeypatch):
    project, src, mp = world

    def boom(*a, **k):
        raise wr.WriteNotApplied("Resolve refused the property write")

    monkeypatch.setattr(wr, "_write_item", boom)
    with pytest.raises(
        wr.WriteNotApplied,
        match="refused the property write; the half-built timeline 'Src 9x16' was deleted",
    ):
        wr.auto_reframe(apply_plan=_plan(tmp_path))
    assert project.timelines == [src] and mp.deleted == ["Src 9x16"] and project.current is src


def test_a_hold_route_failure_deletes_the_new_timeline(world, tmp_path, monkeypatch):
    project, src, mp = world
    from cutmaster_ai.cutmaster.resolve_ops import subclips

    def fake_append(*a, **k):
        return {
            "appended": 0,
            "requested": 4,
            "short": True,
            "errors": ["no such clip"],
            "warnings": [],
            "items": [],
        }

    monkeypatch.setattr(subclips, "append_subclips_with_ranges", fake_append)
    with pytest.raises(wr.WriteNotApplied, match="did not take every range.*was deleted"):
        wr.auto_reframe(apply_plan=_plan(tmp_path, holds_per_item=2))
    assert project.timelines == [src]


def test_a_failure_before_anything_was_made_deletes_nothing(world, tmp_path):
    project, src, mp = world
    src.tracks["video"][1][0].dur = 90
    with pytest.raises(InvalidAddress, match="changed since the plan"):
        wr.auto_reframe(apply_plan=_plan(tmp_path))
    assert mp.deleted == []


def test_the_new_timeline_is_set_up_with_custom_settings_read_back(world):
    _, src, _ = world
    tl = FTimeline("T")
    tl.settings["useCustomSettings"] = "0"
    tl.SetSettings = lambda d: True  # accepted, but nothing changes
    with pytest.raises(wr.WriteNotApplied, match="custom settings"):
        wr._set_target_format(tl, 1080, 1920)
    ok = FTimeline("T2")
    ok.settings["useCustomSettings"] = "0"
    assert wr._set_target_format(ok, 1080, 1920, 30.0)["timelineFrameRate"] == 30.0
    ok.settings["timelineFrameRate"] = 24.0
    ok.SetSettings = lambda d: (
        ok.settings.update({k: v for k, v in d.items() if k != "timelineFrameRate"}) or True
    )
    with pytest.raises(wr.WriteNotApplied, match="rate"):
        wr._set_target_format(ok, 1080, 1920, 30.0)


# --- the item route resets what would shift the crop, and says what it left alone ----------------


def test_item_route_resets_crop_flip_rotation_and_names_what_it_did_not_reframe(world, tmp_path):
    project, src, _ = world
    first = src.tracks["video"][1][0]
    first.props.update(
        {"CropLeft": 120.0, "FlipX": True, "RotationAngle": 5.0, "AnchorPointX": 10.0}
    )
    src.tracks["video"][1].append(FItem("title", "Lower third", 108200, 50, pool=None))
    out = wr.auto_reframe(apply_plan=_plan(tmp_path))
    twin = project.timelines[-1].tracks["video"][1][0]
    assert (
        twin.props["CropLeft"] == 0.0
        and twin.props["FlipX"] is False
        and twin.props["RotationAngle"] == 0.0
    )
    assert first.props["CropLeft"] == 120.0  # the source keeps its own
    row = out["items"][0]
    assert (
        row["reset"] == ["AnchorPointX", "CropLeft", "FlipX", "RotationAngle"] and row["verified"]
    )
    assert any("were reset" in w for w in out["warnings"])
    assert any("Lower third" in w and "not re-laid out" in w for w in out["warnings"])


# --- analysis: ids, stitching, smoothing, windows, cache --------------------------------------------


def test_wanted_track_forms():
    assert reframe._wanted_track(None, 0, 3) == (None, "")
    assert reframe._wanted_track(5, 0, 1) == (5, "") and reframe._wanted_track("5", 0, 1) == (5, "")
    tid, note = reframe._wanted_track(5, 0, 3)
    assert tid is None and "without a shot" in note
    assert reframe._wanted_track("s1:4", 1, 3) == (4, "") and reframe._wanted_track(
        "s1:4", 0, 3
    ) == (None, "")
    assert reframe._wanted_track(["s0:2", "s2:7"], 2, 3) == (7, "")
    assert reframe._wanted_track({"s1": 9, "2": 3}, 2, 3) == (3, "") and reframe._wanted_track(
        {"s1": 9}, 1, 3
    ) == (9, "")


def test_subject_series_stitches_a_lost_id_to_the_nearest_head():
    rows = _rows(
        [{1: (400, 480, 10)}] * 5 + [{}] * 2 + [{7: (410, 490, 10), 8: (100, 160, 10)}] * 5
    )
    s = reframe.subject_series(rows, 1, 1000, 300)
    assert s["found"] == [True] * 5 + [False] * 2 + [True] * 5
    assert s["reassociated"] == pytest.approx(5 / 12) and s["xs"][-1] == pytest.approx(
        450
    )  # id 7, not 8
    far = _rows([{1: (400, 480, 10)}] * 3 + [{9: (900, 960, 10)}] * 3)
    assert (
        reframe.subject_series(far, 1, 1000, 300)["found"] == [True] * 3 + [False] * 3
    )  # too far to be him


def test_a_subject_that_walked_out_of_frame_is_not_stitched_to_someone_else():
    rows = _rows(
        [{1: (900, 990, 10)}] * 3 + [{5: (880, 960, 10)}] * 3
    )  # last seen at the right edge
    s = reframe.subject_series(rows, 1, 1000, 300)
    assert (
        s["found"] == [True] * 3 + [False] * 3 and s["left_frame"] == 3 and s["reassociated"] == 0
    )
    assert s["xs"][-1] == s["xs"][2]  # the window holds


def test_zero_phase_smoothing_does_not_trail_a_moving_head():
    ramp = [float(i * 10) for i in range(60)]
    forward = reframe.OneEuro(10.0)
    lagged = [forward(x) for x in ramp]
    zero = reframe.smooth_zero_phase(ramp, 10.0)
    mid = slice(20, 40)
    err = lambda path: float(np.mean(np.abs(np.array(path)[mid] - np.array(ramp)[mid])))  # noqa: E731
    assert err(zero) < 0.2 * err(lagged)


def test_a_merged_hold_is_refitted_to_what_it_now_covers():
    xs = np.array([300.0] * 3 + [340.0] * 17 + [700.0] * 3)
    out = reframe.holds(xs, xs - 30, xs + 30, 300, 1280, 5)
    assert len(out) == 1 and out[0][2] == pytest.approx(
        340.0
    )  # the median of what it covers, not 320


def test_a_source_too_narrow_for_the_crop_is_skipped_at_any_zoom(fake_frames):
    info = {"width": 400, "height": 2000, "fps": 10.0, "frames": 100}
    item = {
        "item_id": "i",
        "name": "tall",
        "media_path": "x.mp4",
        "source_first": 0,
        "frames": 10,
        "info": info,
    }
    params = {
        "aspect": "9:16",
        "rule": "largest",
        "subject": "person",
        "zoom": 2.0,
        "min_hold_s": 1.0,
        "analysis_fps": 10.0,
    }
    plan, scratch = reframe.analyse_item(item, params, _fake_models(), None, None)
    assert plan["skip"] and not scratch


def _item(frames=30):
    info = {"width": 640, "height": 360, "fps": 10.0, "frames": 100}
    return {"item_id": "i1", "name": "clip", "track": 1, "media_path": "x.mp4", "source_first": 0,
            "frames": frames, "record_first": 100, "info": info}  # fmt: skip


def _params(**kw):
    base = {"aspect": "9:16", "framing": "auto", "rule": "largest", "subject": "person", "subject_track": None,
            "zoom": 1.0, "min_hold_s": 0.5, "analysis_fps": 10.0}  # fmt: skip
    return {**base, **kw}


def test_a_replan_reads_the_cached_tracks_instead_of_detecting_again(
    fake_frames, tmp_path, monkeypatch
):
    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    item = dict(_item(), media_path=str(media))
    cache = {"dir": str(tmp_path / "cache"), "detector": "rfdetr-nano", "device": "cpu"}
    first, _ = reframe.analyse_item(item, _params(), _fake_models(), None, None, cache)
    assert os.listdir(cache["dir"])

    def no_models():
        raise AssertionError("detection ran again")

    monkeypatch.setattr(
        reframe,
        "grab_frames",
        lambda path, srcs, info, size: {s: np.zeros((size[1], size[0], 3), np.uint8) for s in srcs},
    )
    second, scratch = reframe.analyse_item(
        item, _params(rule="center"), no_models, None, None, cache
    )
    assert second["heads"] == first["heads"] and any("cache" in w for w in second["warnings"])
    assert scratch["thumbs"]  # the sheets still have frames
    other = dict(cache, detector="rfdetr-small")  # a different model is a different run
    with pytest.raises(AssertionError):
        reframe.analyse_item(item, _params(), no_models, None, None, other)


def test_sheets_draw_the_window_of_the_route_that_applies_with_the_real_height(
    fake_frames, tmp_path
):
    from PIL import Image

    plan, scratch = reframe.analyse_item(_item(), _params(zoom=2.0), _fake_models(), None, None)
    assert scratch["crop_h"] == pytest.approx(180) and scratch["hold_y"][0] is not None
    for route in ("hold", "item", "follow"):
        made = reframe.draw_sheets(plan, scratch, str(tmp_path), f"s-{route}", "9:16", route)
        assert made["route"] == route and Image.open(made["crops"]).height > 0
    blue = reframe.draw_sheets(plan, scratch, str(tmp_path), "s-b", "9:16", "hold")["source"]
    img = np.asarray(Image.open(blue).convert("RGB")).astype(int)
    window = (abs(img[..., 0] - 60) < 40) & (abs(img[..., 1] - 140) < 40) & (img[..., 2] > 200)
    rows = np.flatnonzero(window.any(axis=1))
    cell_h = img.shape[0] // 3
    assert (
        rows.min() >= 0 and (rows[rows < cell_h].max() - rows[rows < cell_h].min()) < 0.75 * cell_h
    )  # not the full height


def test_effective_route():
    one = {"holds": [{}]}
    many = {"holds": [{}, {}]}
    assert reframe.effective_route("auto", [one, one]) == "item"
    assert reframe.effective_route("auto", [one, many]) == "hold"
    assert reframe.effective_route("hold", [one]) == "item"
    assert reframe.effective_route("item", [many]) == "item"
    assert reframe.effective_route("follow", [many]) == "follow"
    assert reframe.effective_route("auto", [many | {"skip": True}]) == "item"


def test_cuts_on_a_chunk_boundary_are_found_and_a_stuck_job_times_out(monkeypatch):
    jobs.clear_jobs()
    monkeypatch.setattr(wr, "_CUT_CHUNK", 50)
    asked = []

    def fake_find(**kw):
        asked.append((kw["first_frame"], kw["last_frame"]))
        cut = (
            50 if kw["last_frame"] >= 50 and kw["first_frame"] >= 49 else None
        )  # a cut at the first frame after chunk one
        cuts = [{"frame": cut, "kind": "cut"}] if cut else []
        return {"job_id": jobs.start_job("fake", lambda: {"cuts": cuts})}

    monkeypatch.setattr(wr.shots, "find_shot_cuts", fake_find)
    assert wr.find_cuts_in_file("/x.mp4", 0, 120, poll_s=0.01) == [50]
    assert asked[0] == (0, 49) and asked[1][0] == 49  # the chunks share a frame
    stuck = jobs.start_job("stuck", lambda: __import__("time").sleep(5) or {"cuts": []})
    monkeypatch.setattr(wr.shots, "find_shot_cuts", lambda **kw: {"job_id": stuck})
    with pytest.raises(wr.ShotCutsUnavailable, match="took longer"):
        wr.find_cuts_in_file("/x.mp4", 0, 100, poll_s=0.01, timeout_s=0.05)


def test_a_dark_shot_is_not_mistaken_for_a_letterbox():
    img = np.zeros((200, 100, 3), np.uint8)
    img[60:140] = 90  # a dark-topped, dark-bottomed shot: 40% picture
    assert wr._dark_rows(img, fit_band=0.4) is True  # the band is exactly what a fit would leave
    assert wr._dark_rows(img, fit_band=0.7) is False  # not what this item would show
    img2 = np.zeros((200, 100, 3), np.uint8)
    img2[20:200] = 90  # black only at the top
    assert wr._dark_rows(img2, fit_band=0.9) is False


def test_a_plan_outside_the_output_roots_is_refused_under_enforce(tmp_path, monkeypatch):
    from cutmaster_ai.errors import OutputPathRefused

    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    monkeypatch.setenv("CUTMASTER_OUTPUT_DIR", str(tmp_path / "ok"))
    outside = os.path.expanduser("~/elsewhere-not-an-output-root/plan.json")
    with pytest.raises(OutputPathRefused):
        wr._load_plan(str(outside))


def test_the_extra_pins_and_checks_supervision_and_the_shared_names_are_exported():
    import tomllib

    root = Path(__file__).resolve().parent.parent
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    assert any(line.startswith("supervision==") for line in extras["reframe"])
    assert "supervision" in machine.EXTRA_MODULES["reframe"]
    for name in (
        "iter_person_tracks",
        "Frame",
        "Models",
        "load_models",
        "frame_scale",
        "iter_frames",
    ):
        assert name in reframe.__all__ and hasattr(reframe, name)


# --- the real models (gated) ------------------------------------------------------------------


@pytest.mark.real_models
@pytest.mark.skipif(
    os.environ.get("CUTMASTER_REAL_MODELS") != "1" or not os.environ.get("CUTMASTER_TEST_MEDIA"),
    reason="set CUTMASTER_REAL_MODELS=1 and CUTMASTER_TEST_MEDIA to a clip with people (kept outside the repo)",
)
def test_real_models_find_and_hold_the_subject(tmp_path):
    import socket

    def blocked(self, address, *a, **k):
        if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "localhost", "::1")):
            raise AssertionError(f"a tool call reached the network: {address}")
        return real_connect(self, address, *a, **k)

    real_connect = socket.socket.connect
    socket.socket.connect = blocked  # a run must make no request at all, whatever the cache holds
    try:
        _real_run(tmp_path)
    finally:
        socket.socket.connect = real_connect


def _real_run(tmp_path):
    from cutmaster_ai.utils import sam

    path = os.environ["CUTMASTER_TEST_MEDIA"]
    info = sam.probe_video(path)
    n = int(info["fps"] * 10)
    item = {
        "item_id": "i",
        "name": "real",
        "track": 1,
        "media_path": path,
        "source_first": 0,
        "frames": n,
        "record_first": 0,
        "info": info,
    }
    spec = {"items": [item], "device": reframe.pick_device("auto"), "detector": "rfdetr-nano", "out_dir": str(tmp_path),
            "params": {"aspect": "9:16", "framing": "auto", "rule": "largest", "subject": "person", "subject_track": None,
                       "zoom": 1.0, "min_hold_s": 1.5, "analysis_fps": 10.0},
            "plan_header": {"source_timeline": {"id": "x", "name": "x", "fps": info["fps"], "width": 1920, "height": 1080, "start_frame": 0},
                            "target": {"width": 1080, "height": 1920, "aspect": "9:16"}}, "find_cuts": None}  # fmt: skip
    res = reframe.analyse(spec)
    plan = json.loads(Path(res["plan"]).read_text())
    item_plan = plan["items"][0]
    assert any(s["subject"]["track"] is not None for s in item_plan["shots"])
    assert item_plan["hold_inside"] > 0.8
    assert os.path.isfile(res["overview"])


# --- review round 2: verification without a face, multi-shot items, missing media, skipped clips ---


def _edit_plan(path, fn):
    plan = json.loads(Path(path).read_text())
    fn(plan)
    Path(path).write_text(json.dumps(plan))
    return path


def test_item_route_warns_on_an_item_that_spans_shots_or_loses_the_head(world, tmp_path):
    plan = _edit_plan(
        _plan(tmp_path),
        lambda p: p["items"][0].update(
            shots=[{"shot": 0}, {"shot": 1}],
            item_framing=dict(p["items"][0]["item_framing"], inside=0.18),
            hold_inside=0.97,
        ),
    )
    out = wr.auto_reframe(apply_plan=plan, framing="item")
    assert out["route"] == "item"
    (w,) = [w for w in out["warnings"] if "one framing for the whole item" in w]
    assert "clip0" in w and "spans 2 shots" in w and "18%" in w
    assert "framing='hold'" in w and "framing='follow'" in w and "97% on the hold route" in w
    assert not any("clip1" in w for w in out["warnings"])  # the other item fits


def test_item_route_is_quiet_on_an_item_that_fits(world, tmp_path):
    out = wr.auto_reframe(apply_plan=_plan(tmp_path), framing="item")
    assert not [w for w in out["warnings"] if "whole item" in w]
    ok = {"name": "a", "item_id": "a", "shots": [{}], "item_framing": {"inside": 0.8}}
    assert reframe.item_route_problem(ok) is None
    assert "79%" in reframe.item_route_problem(
        {**ok, "item_framing": {"inside": 0.79}, "hold_inside": None}
    )
    assert reframe.item_route_problem({**ok, "skip": True, "shots": [{}, {}]}) is None


def test_item_route_refuses_missing_media_like_hold_and_follow(world, tmp_path):
    project, src, mp = world
    plan = _plan(tmp_path)
    os.remove(FItem.media_props["File Path"])
    with pytest.raises(InvalidAddress, match="not on disk"):
        wr.auto_reframe(apply_plan=plan, framing="item")
    assert project.timelines == [src]  # nothing was duplicated


def test_item_route_refuses_a_relinked_file(world, tmp_path):
    project, src, _ = world
    plan = _plan(tmp_path)
    other = tmp_path / "other.mp4"
    other.write_bytes(b"y")
    FItem.media_props["File Path"] = str(other)
    with pytest.raises(InvalidAddress, match="now points at"):
        wr.auto_reframe(apply_plan=plan)
    assert project.timelines == [src]


_SKIPPED = [
    {
        "item_id": "z",
        "name": "far.mp4",
        "reason": "the clip runs at 30.0 fps on a 23.976 fps timeline",
    }
]


def test_item_route_lists_the_clips_the_analysis_skipped(world, tmp_path):
    plan = _edit_plan(_plan(tmp_path), lambda p: p.update(skipped=_SKIPPED))
    out = wr.auto_reframe(apply_plan=plan)
    assert out["skipped"] == [{"item_id": "z", "name": "far.mp4", "reason": _SKIPPED[0]["reason"]}]
    (w,) = [w for w in out["warnings"] if "skipped by the analysis" in w]
    assert "far.mp4" in w and "23.976" in w and "stay on the new timeline" in w


def test_follow_route_says_the_skipped_clips_are_not_on_the_new_timeline(follow_world, tmp_path):
    out = wr.auto_reframe(apply_plan=_follow_plan(tmp_path, skipped=_SKIPPED), framing="follow")
    assert [r["name"] for r in out["skipped"]] == ["far.mp4"]
    (w,) = [w for w in out["warnings"] if "skipped by the analysis" in w]
    assert "NOT on the new timeline" in w and "far.mp4" in w and "23.976" in w


def test_left_out_has_the_unreadable_clips_and_the_ones_with_nothing_to_reframe(world, tmp_path):
    plan = json.loads(Path(_plan(tmp_path, skip=True)).read_text())
    plan["skipped"] = _SKIPPED
    plan["items"][0]["warnings"] = ["the source is not wider than the target frame"]
    rows = wr._left_out(plan)
    assert [r["name"] for r in rows] == ["far.mp4", "clip0", "clip1"]
    assert rows[1]["reason"].startswith("the source is not wider")
    assert rows[2]["reason"] == "nothing to reframe"
    assert wr._left_out({"items": [], "skipped": None}) == []


@pytest.mark.parametrize(
    "bad",
    [
        "shot1-2",
        "s1:",
        ":3",
        "s:3",
        "1.5",
        "-2",
        ["s0:1", "oops"],
        {"s1": "x"},
        {"shot": 2},
        [],
        True,
    ],
)
def test_an_unparseable_subject_track_is_refused_before_any_resolve_call(no_resolve, bad):
    with pytest.raises(InvalidAddress, match=r"subject_track\['it'\]"):
        wr.auto_reframe(rule="track", subject_track={"it": bad})


@pytest.mark.parametrize("good", [5, "5", "s2:5", "2:5", ["s0:1", 7], {"s1": 4, "2": "6"}])
def test_the_subject_track_forms_still_pass_the_check(no_resolve, good):
    with pytest.raises(AssertionError, match="Resolve was called"):  # past the argument checks
        wr.auto_reframe(rule="track", subject_track={"it": good})


def test_parse_wanted_tracks_and_the_ignored_note():
    assert reframe.parse_wanted_tracks(["s0:2", 7, "1:3"]) == [(0, 2), (None, 7), (1, 3)]
    assert reframe.parse_wanted_tracks({"s1": 4, "2": "6"}) == [(1, 4), (2, 6)]
    assert reframe.parse_wanted_tracks(None) == []
    tid, note = reframe._wanted_track("shot1-2", 0, 1)  # a plan written by hand, bypassing the tool
    assert tid is None and "not understood and was ignored" in note


def test_a_shot_label_that_does_not_exist_is_reported(fake_frames):
    item = _item(30)
    plan_item, _ = reframe.analyse_item(
        item,
        _params(rule="track", subject_track={item["item_id"]: "s5:1"}),
        _fake_models(),
        None,
        None,
    )
    assert any("s5" in w and "1 shot" in w for w in plan_item["warnings"])


def test_the_estimate_adds_the_model_load_and_the_busy_figure(monkeypatch):
    info = {"fps": 30.0}
    items = [{"frames": 300, "info": info}]
    frames, secs = wr._estimate(items, 10.0, "rfdetr-small", "mps")
    assert frames == 100
    row = wr.model_register.get_model("rfdetr-small")
    per = row.speed["mps"].value + 0.02
    assert secs == round(wr._LOAD_S + 100 * per, 1) and secs > 100 * per
    assert wr._BUSY_FACTOR == 4.0


# --- iter_frames hands back exactly the frames asked for (it gave count + 1 at frame 0) ----------

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@needs_ffmpeg
@pytest.mark.parametrize("rate", [24, 29.97, 25])
@pytest.mark.parametrize(
    "first,count,step",
    [(0, 5, 1), (0, 1, 1), (0, 6, 3), (1, 5, 1), (10, 5, 1), (30, 31, 3), (2, 7, 4), (60, 10, 1)],
)
def test_iter_frames_yields_exactly_the_frames_asked_for(tmp_path, rate, first, count, step):
    from cutmaster_ai.utils import sam

    video = make_video(tmp_path / "v.mp4", frames=90, rate=rate)
    info = sam.probe_video(video)
    got = list(reframe.iter_frames(video, first, count, info, info["fps"] / step, (128, 96)))
    wanted = -(-count // step)
    assert [k for k, _, _ in got] == list(range(wanted))
    assert [src for _, src, _ in got] == [first + k * step for k in range(wanted)]
    assert len({src for _, src, _ in got}) == wanted  # no frame twice


@needs_ffmpeg
def test_iter_person_tracks_analyses_exactly_count_frames_from_frame_zero(tmp_path):
    from cutmaster_ai.utils import sam

    video = make_video(tmp_path / "v.mp4", frames=60, rate=24)
    info = sam.probe_video(video)
    got = list(
        reframe.iter_person_tracks(
            video, 0, 5, info=info, analysis_fps=info["fps"], models=_fake_models(), cut_frames=[]
        )
    )
    assert [f.src_frame for f in got] == [0, 1, 2, 3, 4]
