"""L7-R-001..004: frame export through ``Timeline.ExportFrame`` then ``ExportCurrentFrameAsStill``."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest
from resolve_fakes import FakeTimeline

from cutmaster_ai.errors import InvalidAddress, PlaybackActive, TimelineNotFound
from cutmaster_ai.utils import media

_REAL_PROBE = media._probe_size
JPEG = b"\xff\xd8\xff\xe0fake-jpeg-bytes"


class ExportTimeline(FakeTimeline):
    """Timeline starting at 01:00:00:00 (24 fps) whose ExportFrame can be scripted."""

    def __init__(self, with_export_frame=True, **kw):
        super().__init__(start=86400, end=86400 + 2400, **kw)
        self.tc = "01:00:05:00"
        self.calls = []
        self.result = None  # None = succeed and write a file
        if with_export_frame:
            self.ExportFrame = self._export_frame

    def _export_frame(self, offset, options):
        self.calls.append((offset, dict(options)))
        if self.result is not None:
            if isinstance(self.result, Exception):
                raise self.result
            return self.result
        with open(options["filePath"], "wb") as fh:
            fh.write(JPEG)
        return {"success": True, "error": "", "width": 1920, "height": 1080}

    def GetCurrentVideoItem(self):
        return None


class StillProject:
    def __init__(self, tl, writes=True):
        self.tl, self.writes = tl, writes
        self.paths = []
        self.move_playhead = False

    def GetCurrentTimeline(self):
        return self.tl

    def ExportCurrentFrameAsStill(self, path):
        self.paths.append(path)
        if self.move_playhead:
            self.tl.tc = "01:00:06:00"
        if self.writes:
            with open(path, "wb") as fh:
                fh.write(JPEG)
        return self.writes


class FakeResolve:
    def __init__(self, page="edit"):
        self.page = page
        self.opened = []

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.opened.append(page)
        self.page = page
        return True


@pytest.fixture
def setup(monkeypatch, tmp_path):
    tl = ExportTimeline()
    project = StillProject(tl)
    resolve = FakeResolve()
    monkeypatch.setattr(media, "_boilerplate", lambda: (resolve, project, None))
    monkeypatch.setattr(media, "_FILE_WAIT_S", 0.2)
    monkeypatch.setattr(media, "resolve_safe_dir_ex", lambda p: (p, None))  # keep pytest's tmp dir
    monkeypatch.setattr(media, "_probe_size", lambda p: (None, None))
    monkeypatch.setattr("cutmaster_ai.context.time.sleep", lambda s: None)
    return tl, project, resolve, str(tmp_path)


def test_route_a_offset_is_relative_to_the_timeline_start(setup):
    tl, project, _, out = setup
    result = media.export_current_frame(out)
    assert result["route"] == media.ROUTE_EXPORT_FRAME
    assert tl.calls[0][0] == 120  # 5 s at 24 fps; the 86400 start frame is not in the offset
    assert result["frame"] == 86400 + 120
    assert result["width"] == 1920
    assert project.paths == []  # route B never ran
    assert tl.tc == "01:00:05:00"  # the playhead did not move
    assert os.path.basename(os.path.dirname(os.path.dirname(result["path"]))) == "cutmaster-frames"
    assert result["base64"]


def test_route_a_named_frame_and_options(setup):
    tl, _, _, out = setup
    media.export_current_frame(
        out, "png", frame=86400 + 10, roi=(0.1, 0.2, 0.5, 0.5), max_dimension=800, quality=80
    )
    offset, options = tl.calls[0]
    assert offset == 10
    assert options["outputType"] == "file" and options["filePath"].endswith("frame.png")
    assert options["maxDimension"] == 800
    assert "quality" not in options  # JPEG only
    assert (options["roiX"], options["roiY"], options["roiWidth"], options["roiHeight"]) == (
        0.1,
        0.2,
        0.5,
        0.5,
    )


def test_route_a_jpg_carries_quality(setup):
    tl, _, _, out = setup
    media.export_current_frame(out, "jpeg", quality=55)
    assert tl.calls[0][1]["quality"] == 55
    assert tl.calls[0][1]["filePath"].endswith("frame.jpg")


def test_route_a_failure_falls_through_to_b_and_records_why(setup):
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "no such frame"}
    result = media.export_current_frame(out)
    assert result["route"] == media.ROUTE_STILL
    assert "no such frame" in result["native_error"]
    assert project.paths == [result["path"]]


def test_route_a_exception_falls_through(setup):
    tl, _, _, out = setup
    tl.result = RuntimeError("boom")
    result = media.export_current_frame(out)
    assert result["route"] == media.ROUTE_STILL and "boom" in result["native_error"]


def test_tif_uses_route_a_and_old_builds_use_route_b(setup):
    # Measured on 21.2.1.7: ExportFrame writes a 16-bit .tif; the extension ``.tiff`` is refused.
    tl, project, _, out = setup
    result = media.export_current_frame(out, "tiff")
    assert result["route"] == media.ROUTE_EXPORT_FRAME and project.paths == []
    assert tl.calls[0][1]["filePath"].endswith("frame.tif")
    assert result["path"].endswith("frame.tif") and "base64" not in result

    old = ExportTimeline(with_export_frame=False)
    project.tl = old
    again = media.export_current_frame(out)
    assert again["route"] == media.ROUTE_STILL and "21.1.2" in again["native_error"]


def test_tif_with_a_region_of_interest_falls_through_to_route_b(setup, monkeypatch):
    # Measured: "A region of interest requires a jpg or png filePath".
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "A region of interest requires a jpg or png filePath"}
    monkeypatch.setattr(media, "_postprocess", lambda *a, **k: None)
    result = media.export_current_frame(out, "tif", roi=(0.25, 0.25, 0.5, 0.5))
    assert result["route"] == media.ROUTE_STILL
    assert "region of interest" in result["native_error"]


def test_route_b_leaves_a_dead_page_and_restores_it(setup):
    tl, _, resolve, out = setup
    tl.result = {"success": False, "error": "x"}
    resolve.page = "fairlight"
    result = media.export_current_frame(out)
    assert result["route"] == media.ROUTE_STILL
    assert resolve.opened == ["edit", "fairlight"]
    assert resolve.page == "fairlight"


def test_route_b_refuses_while_the_transport_runs(setup, monkeypatch):
    tl, project, resolve, out = setup
    tl.result = {"success": False, "error": "x"}
    resolve.page = "deliver"
    ticks = iter(range(100))
    tl.GetCurrentTimecode = lambda: f"01:00:00:{next(ticks):02d}"
    with pytest.raises(PlaybackActive):
        media.export_current_frame(out)
    assert resolve.opened == []  # never switched
    assert project.paths == []


def test_route_b_playhead_that_moves_during_export_is_refused_and_file_removed(setup):
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "x"}
    project.move_playhead = True
    with pytest.raises(PlaybackActive):
        media.export_current_frame(out)
    assert not os.path.exists(project.paths[0])


def test_route_b_false_with_no_file_names_page_timecode_and_path(setup):
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "x"}
    project.writes = False
    with pytest.raises(media.FrameExportError) as err:
        media.export_current_frame(out)
    text = str(err.value)
    assert "edit" in text and "01:00:05:00" in text and project.paths[0] in text
    assert "video item" in text


def test_route_b_seeks_to_a_named_frame_and_puts_the_playhead_back(setup):
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "x"}
    result = media.export_current_frame(out, frame=86400 + 48)
    assert result["timecode"] == "01:00:02:00" and result["frame"] == 86400 + 48
    assert tl.tc == "01:00:05:00"


def test_each_call_gets_its_own_directory_and_ignores_stale_files(setup):
    _, _, _, out = setup
    stale = os.path.join(out, media.STAGING_PARENT, "old", "frame.jpg")
    os.makedirs(os.path.dirname(stale))
    with open(stale, "wb") as fh:
        fh.write(b"stale")
    a = media.export_current_frame(out)
    b = media.export_current_frame(out)
    assert os.path.dirname(a["path"]) != os.path.dirname(b["path"])
    assert a["path"] != stale
    with open(a["path"], "rb") as fh:
        assert fh.read() == JPEG


@pytest.mark.parametrize("fmt", ["dpx", "exr", "bmp", ""])
def test_unsupported_formats_are_refused(setup, fmt):
    with pytest.raises(ValueError, match="format"):
        media.export_current_frame(setup[3], fmt)


def test_bad_roi_and_limits(setup):
    out = setup[3]
    with pytest.raises(ValueError):
        media.export_current_frame(out, roi=(0.5, 0.5, 0.9, 0.9))
    with pytest.raises(ValueError):
        media.export_current_frame(out, roi=(0, 0, 0, 1))
    with pytest.raises(ValueError):
        media.export_current_frame(out, quality=0)
    with pytest.raises(ValueError):
        media.export_current_frame(out, max_dimension=-1)


def test_frame_outside_the_timeline_is_refused_and_leaves_nothing(setup):
    _, _, _, out = setup
    with pytest.raises(InvalidAddress, match="absolute"):
        media.export_current_frame(out, frame=10)
    assert not os.listdir(os.path.join(out, media.STAGING_PARENT))


def test_the_end_frame_is_exclusive(setup):
    # ExportFrame refuses offset ``end - start`` (measured on 21.2.1.7), so the frame is refused here.
    tl, _, _, out = setup
    with pytest.raises(InvalidAddress):
        media.export_current_frame(out, frame=tl.GetEndFrame())
    media.export_current_frame(out, frame=tl.GetEndFrame() - 1)
    assert tl.calls[-1][0] == 2399


def test_failed_export_removes_its_staging_directory(setup):
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "x"}
    project.writes = False
    with pytest.raises(media.FrameExportError):
        media.export_current_frame(out)
    assert os.listdir(os.path.join(out, media.STAGING_PARENT)) == []


def test_no_current_timeline(monkeypatch):
    project = StillProject(None)
    monkeypatch.setattr(media, "_boilerplate", lambda: (FakeResolve(), project, None))
    with pytest.raises(TimelineNotFound):
        media.export_current_frame()
    with pytest.raises(TimelineNotFound):
        media.get_timeline_frame_info()


def test_captured_frame_removes_only_its_own_directory_even_on_error(setup):
    _, _, _, out = setup
    mine = os.path.join(out, "keep-me.txt")
    with open(mine, "w") as fh:
        fh.write("x")
    with pytest.raises(RuntimeError), media.captured_frame(out) as frame:
        assert os.path.isfile(frame["path"])
        raise RuntimeError("model call failed")
    assert not os.path.exists(frame["staging_dir"])
    assert os.path.isfile(mine) and os.path.isdir(os.path.join(out, media.STAGING_PARENT))


def test_captured_frame_keep_leaves_the_file(setup):
    with media.captured_frame(setup[3], keep=True) as frame:
        pass
    assert os.path.isfile(frame["path"])


def test_captured_frame_never_removes_a_directory_it_did_not_make(tmp_path):
    folder = tmp_path / "user-folder"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"x")
    media._remove_staging(str(folder))
    assert (folder / "a.jpg").exists()


needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or os.path.exists("/opt/homebrew/bin/ffmpeg")),
    reason="ffmpeg not installed",
)


@needs_ffmpeg
def test_route_b_roi_and_max_dimension_are_applied_with_ffmpeg(setup, monkeypatch):
    tl, project, _, out = setup
    tl.result = {"success": False, "error": "x"}
    ffmpeg = media.proc.which_tool("ffmpeg")

    def write_real_frame(path):
        project.paths.append(path)
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360",
                "-frames:v",
                "1",
                path,
            ],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        return True

    project.ExportCurrentFrameAsStill = write_real_frame
    monkeypatch.setattr(media, "_probe_size", _REAL_PROBE)  # real ffprobe for this test

    result = media.export_current_frame(
        out, roi=(0.25, 0.25, 0.5, 0.5), max_dimension=100, quality=90
    )
    assert result["route"] == media.ROUTE_STILL
    assert (result["width"], result["height"]) in {
        (100, 56),
        (100, 55),
        (100, 57),
    }  # 320x180 -> 100 wide
    assert result["size_bytes"] > 0
