"""L7-P-001..006, P-012: named frames, contact sheets, the key-free vision tools."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from resolve_fakes import FakeItem
from test_v7_l7_media import JPEG, ExportTimeline, FakeResolve, StillProject

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.intelligence import vision
from cutmaster_ai.utils import media

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import l7_counter_fixture as counter  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or os.path.exists("/opt/homebrew/bin/ffmpeg")),
    reason="ffmpeg not installed",
)

START = 86400


class SeekProject(StillProject):
    """Records the timecode the playhead was on at each still export."""

    def __init__(self, tl):
        super().__init__(tl)
        self.seen = []

    def ExportCurrentFrameAsStill(self, path):
        self.seen.append(self.tl.tc)
        return super().ExportCurrentFrameAsStill(path)


@pytest.fixture(autouse=True)
def private_home(monkeypatch, tmp_path_factory):
    """Saved sheets go under ~/Documents/resolve-exports: never the real one."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture
def env(monkeypatch, tmp_path):
    tl = ExportTimeline()
    project = SeekProject(tl)
    resolve = FakeResolve()
    monkeypatch.setattr(media, "_boilerplate", lambda: (resolve, project, None))
    monkeypatch.setattr(vision, "_boilerplate", lambda: (resolve, project, None))
    monkeypatch.setattr(media, "_FILE_WAIT_S", 0.2)
    monkeypatch.setattr(media, "resolve_safe_dir_ex", lambda p: (p, None))
    monkeypatch.setattr(media, "_probe_size", lambda p: (1920, 1080))
    monkeypatch.setattr("cutmaster_ai.context.time.sleep", lambda s: None)
    return tl, project, resolve, str(tmp_path)


# ---------------------------------------------------------------------------
# P-001 capture_frames
# ---------------------------------------------------------------------------


def test_native_route_one_call_per_frame_and_nothing_moves(env):
    tl, project, resolve, out = env
    rows = media.capture_frames([START, START + 1, START + 119], output_dir=out)
    assert [c[0] for c in tl.calls] == [0, 1, 119]  # offsets from the timeline start
    assert [r["route"] for r in rows] == [media.ROUTE_EXPORT_FRAME] * 3
    assert [r["relative_frame"] for r in rows] == [0, 1, 119]
    assert rows[2]["timecode"] == "01:00:04:23"
    assert all(os.path.isfile(r["path"]) for r in rows)
    assert project.seen == [] and tl.tc == "01:00:05:00"  # no seek, no still export
    assert resolve.opened == []


def test_native_route_passes_roi_max_dimension_and_quality(env):
    tl, _, _, out = env
    media.capture_frames(
        [START + 3], roi=(0.1, 0.2, 0.5, 0.25), max_dimension=640, quality=70, output_dir=out
    )
    options = tl.calls[0][1]
    assert options["maxDimension"] == 640 and options["quality"] == 70
    assert (options["roiX"], options["roiY"], options["roiWidth"], options["roiHeight"]) == (
        0.1,
        0.2,
        0.5,
        0.25,
    )


def test_a_frame_outside_the_timeline_is_a_row_error_not_a_failure(env):
    tl, _, _, out = env
    end = tl.GetEndFrame()
    rows = media.capture_frames([START, end, START - 1], output_dir=out)
    assert rows[0]["route"] == media.ROUTE_EXPORT_FRAME and "path" in rows[0]
    assert "outside the timeline" in rows[1]["error"] and "path" not in rows[1]  # end is exclusive
    assert "outside the timeline" in rows[2]["error"]
    assert len(tl.calls) == 1


def test_a_native_failure_falls_back_to_the_seek_route_for_that_frame_only(env):
    tl, project, _, out = env
    original = tl._export_frame

    def flaky(offset, options):
        if offset == 5:
            return {"success": False, "error": "boom"}
        return original(offset, options)

    tl.ExportFrame = flaky
    rows = media.capture_frames([START + 4, START + 5, START + 6], output_dir=out)
    assert [r["route"] for r in rows] == [
        media.ROUTE_EXPORT_FRAME,
        media.ROUTE_STILL,
        media.ROUTE_EXPORT_FRAME,
    ]
    assert "boom" in rows[1]["native_error"]
    assert project.seen == ["01:00:00:05"]  # only frame 5 was sought
    assert tl.tc == "01:00:05:00"  # and the playhead is back


def test_force_seek_visits_every_frame_and_restores_the_playhead_once(env):
    tl, project, _, out = env
    rows = media.capture_frames([START, START + 1, START + 119], force_seek=True, output_dir=out)
    assert project.seen == ["01:00:00:00", "01:00:00:01", "01:00:04:23"]
    assert [r["route"] for r in rows] == [media.ROUTE_STILL] * 3
    assert tl.calls == []  # ExportFrame never called
    assert tl.tc == "01:00:05:00"
    assert not any("playhead_warning" in r for r in rows)


def test_an_unconfirmed_playhead_restore_is_returned_as_a_warning(env, monkeypatch):
    tl, project, _, out = env
    real = media.readback.seek_verified

    def stubborn(tl_, target, *a, **k):
        if target == "01:00:05:00":
            raise media.WriteNotApplied("playhead would not move")
        return real(tl_, target, *a, **k)

    monkeypatch.setattr(media.readback, "seek_verified", stubborn)
    rows = media.capture_frames([START + 2], force_seek=True, output_dir=out)
    assert rows[0]["route"] == media.ROUTE_STILL
    assert "set it to 01:00:05:00" in rows[0]["playhead_warning"]


def test_the_seek_route_on_a_dead_page_enters_edit_and_goes_back(env):
    tl, project, resolve, out = env
    resolve.page = "deliver"
    media.capture_frames([START + 1], force_seek=True, output_dir=out)
    assert resolve.opened == ["edit", "deliver"]


def test_the_seek_route_makes_a_non_current_timeline_current_and_restores(env):
    tl, project, resolve, out = env
    other = ExportTimeline(uid="tl2", name="T2")
    project.timelines = [tl, other]

    def get_current():
        return project.current

    project.current = tl
    project.GetCurrentTimeline = get_current
    project.SetCurrentTimeline = lambda t: setattr(project, "current", t) or True
    # the fake project's timeline for ExportCurrentFrameAsStill is whatever is current
    project.ExportCurrentFrameAsStill = lambda path: (
        project.seen.append((project.current.GetUniqueId(), project.current.tc)),
        Path(path).write_bytes(JPEG),
        True,
    )[-1]
    media.capture_frames([START + 1], timeline=other, force_seek=True, output_dir=out)
    assert project.seen == [("tl2", "01:00:00:01")]
    assert project.current is tl  # the starting timeline is current again


def test_a_timeline_can_be_named_by_id(env):
    tl, project, _, out = env
    other = ExportTimeline(uid="tl2", name="T2")
    project.GetTimelineCount = lambda: 2
    project.GetTimelineByIndex = lambda i: [tl, other][i - 1]
    media.capture_frames([START + 9], timeline="tl2", output_dir=out)
    assert other.calls[0][0] == 9 and tl.calls == []


def test_drop_frame_timecode_labels(env):
    _, project, _, out = env
    df = ExportTimeline(fps="29.97")
    df.settings["timelineDropFrameTimecode"] = "1"
    df._start, df._end = 107892, 107892 + 5000  # 01:00:00;00 drop-frame
    project.tl = df
    project.GetCurrentTimeline = lambda: df
    rows = media.capture_frames([107892, 107892 + 1800], output_dir=out)
    assert rows[0]["timecode"] == "01:00:00;00"
    assert rows[1]["timecode"] == "01:01:00;02"  # minute 1 starts at ;02: ;00 and ;01 are dropped


def test_captured_frames_removes_the_staging_directory(env):
    _, _, _, out = env
    with media.captured_frames([START, START + 1], output_dir=out) as rows:
        staging = rows[0]["staging_dir"]
        assert os.path.isdir(staging)
    assert not os.path.exists(staging)
    with pytest.raises(RuntimeError), media.captured_frames([START], output_dir=out) as rows:
        staging = rows[0]["staging_dir"]
        raise RuntimeError("caller failed")
    assert not os.path.exists(staging)


def test_bad_arguments(env):
    _, _, _, out = env
    with pytest.raises(ValueError):
        media.capture_frames([], output_dir=out)
    with pytest.raises(ValueError):
        media.capture_frames([START], format="exr", output_dir=out)


# ---------------------------------------------------------------------------
# P-012 native_sheet
# ---------------------------------------------------------------------------


def _thumbs(tl, columns=4, **overrides):
    tl.thumb_calls = []

    def export_thumbnails(items, options):
        tl.thumb_calls.append((items, dict(options)))
        Path(options["filePath"]).write_bytes(JPEG)
        n = len(items)
        res = {
            "success": True,
            "width": 1568,
            "height": 900,
            "columns": columns,
            "rows": -(-n // columns),
            "cellWidth": 384,
            "cellHeight": 216,
        }
        res.update(overrides)
        return res

    tl.ExportThumbnails = export_thumbnails


def test_native_sheet_builds_the_legend_from_the_frames_and_columns(env):
    tl, _, _, out = env
    _thumbs(tl, columns=4)
    frames = [START + i * 10 for i in range(10)]
    sheet = media.native_sheet(tl, frames, output_dir=out)
    items, options = tl.thumb_calls[0]
    assert [i["frameOffset"] for i in items] == [i * 10 for i in range(10)]  # 0-based offsets
    assert items[3]["label"] == "01:00:01:06"  # default label: the record timecode
    assert options["maxDimension"] == 1568 and options["outputType"] == "file"
    assert options["filePath"].endswith("sheet.jpg")
    assert (sheet["cols"], sheet["rows"], sheet["route"], sheet["labelled"]) == (
        4,
        3,
        "native",
        True,
    )
    assert (sheet["cell_w"], sheet["cell_h"]) == (384, 216)
    cell = sheet["cells"][9]
    assert (cell["cell"], cell["row"], cell["col"]) == (9, 2, 1)
    assert cell["frame"] == START + 90 and cell["relative_frame"] == 90


def test_native_sheet_custom_labels_and_duplicates(env):
    tl, _, _, out = env
    _thumbs(tl)
    sheet = media.native_sheet(
        tl, [START, START, START + 5], labels=["a", "b", "c"], format="png", output_dir=out
    )
    items, options = tl.thumb_calls[0]
    assert [i["label"] for i in items] == ["a", "b", "c"]
    assert options["filePath"].endswith("sheet.png") and "quality" not in options
    assert [c["frame"] for c in sheet["cells"]] == [START, START, START + 5]


def test_native_sheet_cap_and_argument_errors(env):
    tl, _, _, out = env
    _thumbs(tl)
    with pytest.raises(ValueError, match="48"):
        media.native_sheet(tl, list(range(START, START + 49)), output_dir=out)
    with pytest.raises(ValueError, match="labels"):
        media.native_sheet(tl, [START, START + 1], labels=["x"], output_dir=out)
    with pytest.raises(InvalidAddress):
        media.native_sheet(tl, [START + 99999], output_dir=out)
    with pytest.raises(ValueError):
        media.native_sheet(tl, [START], format="tif", output_dir=out)
    assert tl.thumb_calls == []


def test_native_sheet_failure_names_resolves_error_and_leaves_no_directory(env):
    tl, _, _, out = env
    _thumbs(tl, success=False, error="frames holds 60 entries")
    with pytest.raises(media.FrameExportError, match="frames holds 60 entries"):
        media.native_sheet(tl, [START], output_dir=out)
    assert not os.path.exists(os.path.join(out, media.STAGING_PARENT)) or not os.listdir(
        os.path.join(out, media.STAGING_PARENT)
    )


def test_native_sheet_needs_the_21_2_call(env):
    tl, _, _, out = env
    with pytest.raises(media.FrameExportError, match="21.2"):
        media.native_sheet(tl, [START], output_dir=out)


# ---------------------------------------------------------------------------
# P-003 build_sheet (real ffmpeg)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def counter_clip(tmp_path_factory):
    if not (shutil.which("ffmpeg") or os.path.exists("/opt/homebrew/bin/ffmpeg")):
        pytest.skip("ffmpeg not installed")
    path = str(tmp_path_factory.mktemp("clip") / "counter.mov")
    counter.make_clip(path, 120, (200, 40, 40))
    return path


def _cell_numbers(sheet: dict, workdir: Path) -> list[int | None]:
    """Decode the number drawn in each cell of a sheet (margin and padding 4 px)."""
    ffmpeg = media.proc.which_tool("ffmpeg")
    rows, cw = sheet["rows"], sheet["cell_px"]
    ch = (sheet["height"] - 8 - (rows - 1) * 4) // rows
    out = []
    for cell in sheet["cells"]:
        x = 4 + cell["col"] * (cw + 4)
        y = 4 + cell["row"] * (ch + 4)
        piece = str(workdir / f"cell{cell['cell']}.png")
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", sheet["path"], "-vf",
             f"crop={cw}:{ch}:{x}:{y}", "-frames:v", "1", piece],
            check=True,
            stdin=subprocess.DEVNULL,
        )  # fmt: skip
        out.append(counter.decode_frame(piece))
    return out


@needs_ffmpeg
def test_file_sheet_cells_hold_the_frames_the_legend_names(counter_clip, tmp_path):
    sheet = media.build_sheet(
        path=counter_clip, first=10, last=49, step=2, cols=4, output_dir=str(tmp_path)
    )
    assert (sheet["cols"], sheet["rows"], len(sheet["cells"])) == (4, 5, 20)
    assert [c["frame"] for c in sheet["cells"]] == list(range(10, 50, 2))
    assert (sheet["route"], sheet["labelled"]) == ("ffmpeg", False)
    assert sheet["cells"][5]["row"] == 1 and sheet["cells"][5]["col"] == 1
    assert sheet["cells"][1]["seconds"] == 0.5  # frame 12 at 24 fps
    assert _cell_numbers(sheet, tmp_path) == list(range(10, 50, 2))
    assert sheet["width"] <= media.SHEET_TARGET_WIDTH + 8


@needs_ffmpeg
def test_file_sheet_last_row_is_padded(counter_clip, tmp_path):
    sheet = media.build_sheet(
        path=counter_clip, first=0, last=6, step=1, cols=4, output_dir=str(tmp_path)
    )
    assert (sheet["cols"], sheet["rows"]) == (4, 2)
    assert _cell_numbers(sheet, tmp_path)[:7] == list(range(7))


@needs_ffmpeg
def test_file_sheet_with_fewer_frames_than_columns_has_no_empty_column(counter_clip, tmp_path):
    sheet = media.build_sheet(path=counter_clip, first=3, last=4, cols=4, output_dir=str(tmp_path))
    assert (sheet["cols"], sheet["rows"]) == (2, 1)
    assert _cell_numbers(sheet, tmp_path) == [3, 4]


@needs_ffmpeg
def test_file_sheet_explicit_frames_and_crop(counter_clip, tmp_path):
    sheet = media.build_sheet(
        path=counter_clip,
        frames=[90, 5, 30],
        cols=3,
        width=200,
        crop=[40, 130, 270, 84],
        output_dir=str(tmp_path),
    )
    assert [c["frame"] for c in sheet["cells"]] == [5, 30, 90]  # file order
    assert sheet["cell_px"] == 200
    # the crop is the digits only: 270x84 source px scaled to 200 wide
    assert (sheet["width"], sheet["height"]) == (3 * 200 + 2 * 4 + 2 * 4, sheet["height"])
    assert 60 <= sheet["height"] - 8 <= 66


@needs_ffmpeg
def test_image_sheet_from_frame_files(counter_clip, tmp_path):
    ffmpeg = media.proc.which_tool("ffmpeg")
    files = []
    for n in (7, 8, 9, 50, 51):
        f = str(tmp_path / f"f{n}.jpg")
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", counter_clip, "-vf",
             f"select=eq(n\\,{n})", "-frames:v", "1", f],
            check=True,
            stdin=subprocess.DEVNULL,
        )  # fmt: skip
        files.append(f)
    cells = [{"frame": 86400 + n, "timecode": f"tc{n}"} for n in (7, 8, 9, 50, 51)]
    sheet = media.build_sheet(images=files, cells=cells, cols=3, output_dir=str(tmp_path))
    assert (sheet["cols"], sheet["rows"]) == (3, 2)
    assert sheet["cells"][3] == {"cell": 3, "row": 1, "col": 0, "frame": 86450, "timecode": "tc50"}
    assert _cell_numbers(sheet, tmp_path)[:5] == [7, 8, 9, 50, 51]


@needs_ffmpeg
def test_sheet_argument_errors(counter_clip, tmp_path):
    kw = {"output_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="cap"):
        media.build_sheet(path=counter_clip, first=0, last=119, **kw)
    with pytest.raises(ValueError, match="step=3"):
        media.build_sheet(path=counter_clip, first=0, last=119, step=1, cols=4, **kw)
    with pytest.raises(ValueError, match="either images or path"):
        media.build_sheet(**kw)
    with pytest.raises(ValueError, match="crop"):
        media.build_sheet(path=counter_clip, first=0, last=3, crop=[0, 0, 0, 5], **kw)
    with pytest.raises(FileNotFoundError):
        media.build_sheet(path=str(tmp_path / "nope.mov"), first=0, last=3, **kw)
    with pytest.raises(ValueError):
        media.build_sheet(path="-i", first=0, last=3, **kw)


@needs_ffmpeg
def test_a_variable_frame_rate_file_is_refused(counter_clip, tmp_path, monkeypatch):
    from cutmaster_ai.cutmaster.media import vfr

    monkeypatch.setattr(
        vfr,
        "detect_vfr",
        lambda p: {"is_vfr": True, "r_frame_rate": "30/1", "avg_frame_rate": "20/1", "r_fps": 30.0},
    )
    with pytest.raises(media.FrameExportError, match="variable frame rate"):
        media.build_sheet(path=counter_clip, first=0, last=3, output_dir=str(tmp_path))
    assert not (tmp_path / media.STAGING_PARENT).exists() or not list(
        (tmp_path / media.STAGING_PARENT).iterdir()
    )


@needs_ffmpeg
def test_extract_file_frame(counter_clip, tmp_path):
    res = media.extract_file_frame(counter_clip, 57, output_dir=str(tmp_path))
    assert res["route"] == "ffmpeg_file" and res["frame"] == 57 and res["timecode"] == "00:00:02:09"
    assert counter.decode_frame(res["path"]) == 57
    assert (res["width"], res["height"]) == (640, 360)
    cropped = media.extract_file_frame(
        counter_clip,
        10,
        crop=[40, 130, 270, 84],
        max_dimension=100,
        format="png",
        output_dir=str(tmp_path),
    )
    assert max(cropped["width"], cropped["height"]) == 100
    with pytest.raises(media.FrameExportError):
        media.extract_file_frame(counter_clip, 5000, output_dir=str(tmp_path))
    with pytest.raises(ValueError):
        media.extract_file_frame(counter_clip, -1, output_dir=str(tmp_path))


def test_cell_width_default_fits_the_viewer(env):
    assert media._cell_width(4, 0) == 387  # (1568 - 8 - 12) // 4
    assert media._cell_width(1, 0) == 720  # clamped
    assert media._cell_width(12, 0) == 160
    assert media._cell_width(4, 300) == 300


# ---------------------------------------------------------------------------
# P-006 frame info
# ---------------------------------------------------------------------------


def test_frame_info_reports_routes_page_and_ffmpeg(env, monkeypatch):
    tl, project, resolve, _ = env
    tl.GetCurrentVideoItem = lambda: type(
        "I",
        (),
        {"GetName": lambda s: "clip", "GetDuration": lambda s: 24, "GetUniqueId": lambda s: "id1"},
    )()
    info = media.get_timeline_frame_info()
    assert info["current_page"] == "edit" and info["playhead_readable"] is True
    assert info["routes"] == {
        "export_frame": True,
        "export_current_frame_as_still": True,
        "export_thumbnails": False,
    }
    assert info["can_export_frame"] is True
    assert info["current_item"] == {"id": "id1", "name": "clip"}
    assert info["ffmpeg"] == media.proc.which_tool("ffmpeg")


def test_can_export_frame_without_the_native_route_depends_on_the_page(env, monkeypatch):
    tl, project, resolve, _ = env
    del tl.ExportFrame
    resolve.page = "deliver"
    assert media.get_timeline_frame_info()["can_export_frame"] is False
    resolve.page = "color"
    assert media.get_timeline_frame_info()["can_export_frame"] is True
    bare = SimpleNamespace(GetCurrentTimeline=lambda: tl)  # a build with neither route
    monkeypatch.setattr(media, "_boilerplate", lambda: (resolve, bare, None))
    assert media.get_timeline_frame_info()["can_export_frame"] is False


# ---------------------------------------------------------------------------
# P-002, P-004, P-005: the tools
# ---------------------------------------------------------------------------


def _fake_png_frames(tl):
    """Make the fake ExportFrame write distinct bytes per frame."""

    def export(offset, options):
        tl.calls.append((offset, dict(options)))
        Path(options["filePath"]).write_bytes(JPEG + str(offset).encode())
        return {"success": True, "width": 1920, "height": 1080}

    tl.ExportFrame = export


def _res(tl):
    tl.settings.update(timelineResolutionWidth="1920", timelineResolutionHeight="1080")


def test_capture_frame_returns_an_image_and_a_legend(env):
    tl, _, _, _ = env
    _res(tl)
    reply = vision.cutmaster_capture_frame(frame=START + 12)
    assert isinstance(reply[0], Image) and reply[0].data.startswith(JPEG)
    legend = json.loads(reply[1])
    assert legend["frame"] == START + 12 and legend["relative_frame"] == 12
    assert legend["route"] == "export_frame" and legend["page"] == "edit"
    assert legend["timeline"] == "T1" and legend["size"] == [1920, 1080]
    assert legend["timecode"] == "01:00:00:12"
    assert tl.tc == "01:00:05:00"


def test_capture_frame_defaults_to_the_playhead_and_takes_a_timecode(env):
    tl, _, _, _ = env
    _res(tl)
    legend = json.loads(vision.cutmaster_capture_frame()[1])
    assert legend["frame"] == START + 120
    legend = json.loads(vision.cutmaster_capture_frame(timecode="01:00:02:00")[1])
    assert legend["frame"] == START + 48
    with pytest.raises(ToolError, match="not both"):
        vision.cutmaster_capture_frame(frame=START, timecode="01:00:02:00")


def test_capture_frame_crop_becomes_a_region_of_interest_and_max_width_the_cap(env):
    tl, _, _, _ = env
    _res(tl)
    vision.cutmaster_capture_frame(
        frame=START, crop=[480, 270, 960, 540], max_width=640, format="png"
    )
    options = tl.calls[0][1]
    assert (options["roiX"], options["roiY"], options["roiWidth"], options["roiHeight"]) == (
        0.25,
        0.25,
        0.5,
        0.5,
    )
    assert options["maxDimension"] == 640 and options["filePath"].endswith(".png")
    with pytest.raises(ToolError, match="outside"):
        vision.cutmaster_capture_frame(frame=START, crop=[1900, 0, 100, 100])
    with pytest.raises(ToolError):
        vision.cutmaster_capture_frame(frame=START, format="tif")


def test_capture_frame_a_frame_that_cannot_be_exported_raises(env):
    tl, _, _, _ = env
    _res(tl)
    with pytest.raises(ToolError, match="outside the timeline"):
        vision.cutmaster_capture_frame(frame=START + 99999)


@needs_ffmpeg
def test_capture_frame_from_a_file(counter_clip):
    reply = vision.cutmaster_capture_frame(path=counter_clip, frame=33, crop=[40, 130, 270, 84])
    legend = json.loads(reply[1])
    assert (
        legend["route"] == "ffmpeg_file" and legend["frame"] == 33 and legend["size"] == [270, 84]
    )
    assert isinstance(reply[0], Image)
    with pytest.raises(ToolError, match="timeline mode"):
        vision.cutmaster_capture_frame(path=counter_clip, timecode="00:00:01:00")


def test_contact_sheet_native_route(env):
    tl, _, _, _ = env
    _res(tl)
    _thumbs(tl, columns=3)
    reply = vision.cutmaster_contact_sheet(first=START, last=START + 20, step=5)
    legend = json.loads(reply[1])
    assert legend["route"] == "native" and legend["labelled"] is True
    assert [c["frame"] for c in legend["cells"]] == [START + i for i in (0, 5, 10, 15, 20)]
    assert (legend["cols"], legend["rows"]) == (3, 2)
    assert legend["cells"][4]["row"] == 1 and legend["cells"][4]["col"] == 1
    assert Path(legend["path"]).is_file() and Path(legend["sidecar"]).is_file()
    assert json.loads(Path(legend["sidecar"]).read_text())["cells"] == legend["cells"]
    assert tl.thumb_calls[0][1]["maxDimension"] == media.SHEET_TARGET_WIDTH
    assert tl.calls == []  # no per-frame exports


def test_contact_sheet_of_a_non_current_timeline_carries_the_unopened_note(env):
    tl, project, _, _ = env
    other = ExportTimeline(uid="tl2", name="T2")
    project.GetTimelineCount = lambda: 2
    project.GetTimelineByIndex = lambda i: [tl, other][i - 1]
    project.GetCurrentTimeline = lambda: tl
    _res(other)
    _thumbs(other, columns=3)
    legend = json.loads(
        vision.cutmaster_contact_sheet(first=START, last=START + 5, timeline="tl2")[1]
    )
    assert "cutmaster_set_current_timeline" in legend["note"]
    _res(tl)
    _thumbs(tl, columns=3)
    legend = json.loads(vision.cutmaster_contact_sheet(first=START, last=START + 5)[1])
    assert "note" not in legend


def test_contact_sheet_with_a_crop_skips_the_native_grid(env, monkeypatch):
    tl, _, _, _ = env
    _res(tl)
    _thumbs(tl)
    _fake_png_frames(tl)
    built = {}

    def fake_build(**kw):
        built.update(kw)
        staging = media._make_staging_dir("")
        path = os.path.join(staging, "sheet.jpg")
        Path(path).write_bytes(JPEG)
        return {
            "path": path, "staging_dir": staging, "format": "jpg", "cols": 2, "rows": 1,
            "cell_px": 388, "width": 800, "height": 220, "route": "ffmpeg", "labelled": False,
            "cells": media._legend(kw["cells"], 2),
        }  # fmt: skip

    monkeypatch.setattr(media, "build_sheet", fake_build)
    reply = vision.cutmaster_contact_sheet(
        first=START, last=START + 1, crop=[0, 0, 960, 540], cols=2
    )
    legend = json.loads(reply[1])
    assert legend["route"] == "ffmpeg" and legend["labelled"] is False
    assert tl.thumb_calls == []
    assert [c["frame"] for c in legend["cells"]] == [START, START + 1]
    options = tl.calls[0][1]
    assert (options["roiWidth"], options["roiHeight"]) == (0.5, 0.5)  # crop is the export ROI
    assert built["cols"] == 2 and len(built["images"]) == 2


def test_contact_sheet_falls_back_when_the_native_call_fails(env, monkeypatch):
    tl, _, _, _ = env
    _res(tl)
    _thumbs(tl, success=False, error="no")
    _fake_png_frames(tl)

    def fake_build(**kw):
        staging = media._make_staging_dir("")
        path = os.path.join(staging, "sheet.jpg")
        Path(path).write_bytes(JPEG)
        return {
            "path": path, "staging_dir": staging, "format": "jpg", "cols": 2, "rows": 1,
            "cell_px": 388, "width": 800, "height": 220, "route": "ffmpeg", "labelled": False,
            "cells": media._legend(kw["cells"], 2),
        }  # fmt: skip

    monkeypatch.setattr(media, "build_sheet", fake_build)
    legend = json.loads(vision.cutmaster_contact_sheet(first=START, last=START + 1)[1])
    assert legend["route"] == "ffmpeg" and "no" in legend["native_error"]


def test_contact_sheet_range_errors(env):
    tl, _, _, _ = env
    _res(tl)
    with pytest.raises(ToolError, match="step=2"):
        vision.cutmaster_contact_sheet(first=0, last=95)
    with pytest.raises(ToolError):
        vision.cutmaster_contact_sheet(first=10, last=5)
    with pytest.raises(ToolError, match="timeline mode"):
        vision.cutmaster_contact_sheet(first=0, last=5, path="x.mov", timeline="T1")


@needs_ffmpeg
def test_contact_sheet_from_a_file(counter_clip):
    reply = vision.cutmaster_contact_sheet(first=10, last=49, step=2, path=counter_clip, cols=4)
    legend = json.loads(reply[1])
    assert legend["route"] == "ffmpeg" and len(legend["cells"]) == 20
    assert legend["frame_space"].startswith("0-based")
    assert Path(legend["sidecar"]).is_file()


# --- review_cuts -----------------------------------------------------------


def _cut_timeline():
    """Five clips: A|B hard cut at 100, B|C gap (150..170), C|D dissolve around 230, D|E hard cut at 300."""
    items = [
        FakeItem("a", "A", START, START + 100),
        FakeItem("b", "B", START + 100, START + 150),
        FakeItem("c", "C", START + 170, START + 230),
        FakeItem("t", "dissolve", START + 220, START + 240, pool=False, typ="transition"),
        FakeItem("d", "D", START + 230, START + 300),
        FakeItem("e", "E", START + 300, START + 360),
    ]
    tl = ExportTimeline()
    tl.tracks = {"video": [items], "audio": [[]], "subtitle": []}
    tl.settings.update(timelineResolutionWidth="1920", timelineResolutionHeight="1080")
    return tl


def test_cuts_are_clips_that_meet_and_gaps_and_dissolves_are_not_cuts(env):
    _, project, _, _ = env
    tl = _cut_timeline()
    cuts, skipped = vision._cuts_from_track(tl, 1)
    assert [c["frame"] for c in cuts] == [START + 100, START + 300]
    assert cuts[0]["outgoing"] == {"id": "a", "name": "A"}
    assert cuts[0]["incoming"] == {"id": "b", "name": "B"}
    assert [(s["reason"], s["frame"]) for s in skipped] == [
        ("gap", START + 150),
        ("transition", START + 220),
    ]


def test_review_cuts_native_grid_is_labelled_per_cut_and_side(env):
    _, project, _, _ = env
    tl = _cut_timeline()
    project.tl = tl
    project.GetCurrentTimeline = lambda: tl
    _thumbs(tl, columns=2)
    reply = vision.cutmaster_review_cuts(frames_each_side=1)
    legend = json.loads(reply[1])
    items, _ = tl.thumb_calls[0]
    assert [i["frameOffset"] for i in items] == [99, 100, 299, 300]
    assert [i["label"] for i in items] == [
        "c1 out 01:00:04:03",
        "c1 in 01:00:04:04",
        "c2 out 01:00:12:11",
        "c2 in 01:00:12:12",
    ]
    assert legend["route"] == "native" and legend["rows_are_cuts"] is False
    assert [c["cut"] for c in legend["cuts"]] == [1, 2]
    assert legend["cuts"][1]["cells"] == [2, 3]
    assert legend["cuts"][1]["incoming"]["name"] == "E"
    assert [n["reason"] for n in legend["not_a_cut"]] == ["gap", "transition"]
    assert legend["next_first_cut"] is None and "composite" in legend


def test_review_cuts_paging_and_cell_cap(env):
    _, project, _, _ = env
    tl = _cut_timeline()
    project.tl = tl
    project.GetCurrentTimeline = lambda: tl
    _thumbs(tl, columns=2)
    legend = json.loads(vision.cutmaster_review_cuts(max_cuts=1)[1])
    assert [c["cut"] for c in legend["cuts"]] == [1] and legend["next_first_cut"] == 2
    legend = json.loads(vision.cutmaster_review_cuts(first_cut=2, max_cuts=5)[1])
    assert [c["cut"] for c in legend["cuts"]] == [2] and legend["next_first_cut"] is None
    legend = json.loads(vision.cutmaster_review_cuts(frames_each_side=24, max_cuts=8)[1])
    assert len(legend["cuts"]) == 1  # 48 cells hold one cut of 24 + 24 frames... within the cap
    with pytest.raises(ToolError, match="no cut number 3"):
        vision.cutmaster_review_cuts(first_cut=3)
    with pytest.raises(ToolError):
        vision.cutmaster_review_cuts(frames_each_side=25)


def test_review_cuts_explicit_cuts_override_the_track(env):
    _, project, _, _ = env
    tl = _cut_timeline()
    project.tl = tl
    project.GetCurrentTimeline = lambda: tl
    _thumbs(tl, columns=2)
    legend = json.loads(vision.cutmaster_review_cuts(cuts=[START + 200, START + 50])[1])
    assert [c["frame"] for c in legend["cuts"]] == [START + 50, START + 200]  # sorted
    assert legend["not_a_cut"] == []


def test_review_cuts_ffmpeg_route_makes_one_row_per_cut(env, monkeypatch):
    _, project, _, _ = env
    tl = _cut_timeline()
    project.tl = tl
    project.GetCurrentTimeline = lambda: tl
    _fake_png_frames(tl)
    built = {}

    def fake_build(**kw):
        built.update(kw)
        staging = media._make_staging_dir("")
        path = os.path.join(staging, "sheet.jpg")
        Path(path).write_bytes(JPEG)
        return {
            "path": path, "staging_dir": staging, "format": "jpg", "cols": kw["cols"], "rows": 2,
            "cell_px": 388, "width": 800, "height": 400, "route": "ffmpeg", "labelled": False,
            "cells": media._legend(kw["cells"], kw["cols"]),
        }  # fmt: skip

    monkeypatch.setattr(media, "build_sheet", fake_build)
    legend = json.loads(vision.cutmaster_review_cuts(frames_each_side=2, crop=[0, 0, 960, 540])[1])
    assert built["cols"] == 4  # 2 before + 2 after = one row per cut
    assert legend["rows_are_cuts"] is True
    assert [c["frame"] for c in legend["cells"][:4]] == [
        START + 98,
        START + 99,
        START + 100,
        START + 101,
    ]
    assert legend["cells"][0]["label"] == "c1 out 01:00:04:02"
    assert legend["cells"][2]["label"] == "c1 in 01:00:04:04"


@needs_ffmpeg
def test_review_cuts_on_a_rendered_file(counter_clip):
    legend = json.loads(
        vision.cutmaster_review_cuts(path=counter_clip, cuts=[30, 90], frames_each_side=2)[1]
    )
    assert legend["route"] == "ffmpeg" and legend["cols"] == 4
    assert [c["frame"] for c in legend["cells"]] == [28, 29, 30, 31, 88, 89, 90, 91]
    with pytest.raises(ToolError, match="pass cuts"):
        vision.cutmaster_review_cuts(path=counter_clip)


@pytest.mark.parametrize(
    "name", ["cutmaster_capture_frame", "cutmaster_contact_sheet", "cutmaster_review_cuts"]
)
def test_the_image_tools_have_no_output_schema(name):
    import asyncio

    from cutmaster_ai.config import mcp

    tool = asyncio.run(mcp.get_tool(name))
    assert tool.output_schema is None
    assert tool.annotations.readOnlyHint is True
