"""Fakes for the L1 Phase 4 workflow tests: a render queue driven by a fake clock, clips with
Super Scale properties, and a Quick Export that reports Inactive while it writes (measured on
21.2.1.7, 2026-12-12).

Built on ``tests/_l1_fakes.py`` (same ``FakeResolve``); nothing here touches a real Resolve.
"""

from __future__ import annotations

import os

from tests._l1_fakes import FakeProject, FakeResolve, FakeTimeline, install
from tests.resolve_fakes import FakeClip, FakeFolder


class FakeClock:
    """``clock()`` is the time; ``sleep(s)`` moves it.  Nothing really sleeps."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


class FakeMPI(FakeClip):
    """Media pool item with the Super Scale clip properties.

    ``plain_write_resets_strengths`` models a Resolve where writing a plain ``Super Scale`` clears
    the 2x Enhanced strengths (how it really reads back is a pending V3 check).
    """

    plain_write_resets_strengths = False

    def __init__(self, uid, name, width=1280, scale=1, sharpness="", noise_reduction=""):
        super().__init__(
            uid,
            name,
            f"/media/{name}.mov",
            {
                "Super Scale": scale,
                "SuperScale Sharpness": sharpness,
                "SuperScale Noise Reduction": noise_reduction,
                "Resolution": f"{width}x{width * 9 // 16}",
            },
        )
        self.refuse = False
        self.writes: list[tuple] = []

    def SetClipProperty(self, name, value, *extra):
        self.writes.append((name, value, *extra))
        if self.refuse:
            return False
        if name != "Super Scale":
            self.props[name] = value
            return True
        self.props["Super Scale"] = value
        if extra:
            self.props["SuperScale Sharpness"], self.props["SuperScale Noise Reduction"] = extra
        elif self.plain_write_resets_strengths:
            self.props["SuperScale Sharpness"] = ""
            self.props["SuperScale Noise Reduction"] = ""
        return True


class ClipItem:
    def __init__(self, mpi, start=0, end=240):
        self.mpi, self._s, self._e = mpi, start, end

    def GetMediaPoolItem(self):
        return self.mpi

    def GetStart(self):
        return self._s

    def GetEnd(self):
        return self._e

    def GetName(self):
        return self.mpi.GetName()

    def GetUniqueId(self):
        return "item-" + self.mpi.GetUniqueId()


class ClipTimeline(FakeTimeline):
    """Timeline whose video track 1 holds clips (a media pool item each)."""

    def __init__(self, name="T1", uid="tl-1", mpis=(), start=86400, length=240):
        super().__init__(name, uid, start)
        self.mpis = list(mpis)
        self.length = length

    def GetTrackCount(self, track_type):
        return 1 if track_type == "video" and self.mpis else 0

    def GetItemListInTrack(self, track_type, index):
        if track_type != "video" or index != 1:
            return []
        return [
            ClipItem(m, self.start + i * 10, self.start + i * 10 + 9)
            for i, m in enumerate(self.mpis)
        ]

    def GetEndFrame(self):
        return self.start + self.length


class RenderScript:
    """How one queued job behaves once started."""

    def __init__(self, duration=20.0, stall_at=None, error=None, error_at=30, status_text=None):
        self.duration, self.stall_at = duration, stall_at
        self.error, self.error_at, self.status_text = error, error_at, status_text


class WProject(FakeProject):
    """``FakeProject`` whose jobs progress with the fake clock and write their file when done."""

    def __init__(self, resolve, clock, name="Main", timelines=None):
        super().__init__(resolve, name, timelines)
        self.clock = clock
        self.scripts: dict[str, RenderScript] = {}
        self.default_script = RenderScript()
        self.started_at: dict[str, float] = {}
        self.finished: set[str] = set()
        self.cancelled: set[str] = set()
        self.start_snapshots: list[dict] = []
        self.on_start = None  # called with (job ids) at StartRendering
        self.formats = {"QuickTime": "mov", "MP4": "mp4", "MXF": "mxf"}
        self.codecs = {
            "mov": {"Apple ProRes 422 HQ": "ProRes422HQ", "H.264": "H264"},
            "mp4": {"H.264": "H264", "H.265": "H265"},
            "mxf": {},
        }
        self.settings["colorScienceMode"] = "davinciYRGBColorManagedv2"

    reject_pairs: frozenset = frozenset()  # (format, codec) the matrix lists but Resolve rejects

    def SetCurrentRenderFormatAndCodec(self, fmt, codec):
        if (fmt, codec) in self.reject_pairs:
            self._deliver()
            return False
        return super().SetCurrentRenderFormatAndCodec(fmt, codec)

    def AddRenderJob(self):
        job_id = super().AddRenderJob()
        if job_id:
            rs = self.render_settings
            job = next(j for j in self.jobs if j["JobId"] == job_id)
            job.update(
                {
                    "VideoQuality": rs.get("VideoQuality"),
                    "AudioCodec": rs.get("AudioCodec"),
                    "MarkIn": 0,
                    "MarkOut": 239,
                    "FrameRate": 24.0,
                    "VideoFormat": self.fc["format"].upper(),
                    "IsExportAudio": rs.get("ExportAudio", True),
                    "Format": self.fc["format"],
                    "Codec": self.fc["codec"],
                }
            )
        return job_id

    def _script(self, job_id):
        return self.scripts.get(job_id, self.default_script)

    def StartRendering(self, ids, interactive=False):
        self._deliver()
        self.started = list(ids)
        self.start_snapshots.append(
            {
                "ids": list(ids),
                "scales": {
                    m.GetUniqueId(): m.props["Super Scale"]
                    for tl in self.timelines
                    for m in getattr(tl, "mpis", [])
                },
            }
        )
        for job_id in ids:
            self.started_at[job_id] = self.clock()
        if self.on_start:
            self.on_start(ids)
        return self.start_returns

    def _pct(self, job_id) -> int:
        sc = self._script(job_id)
        pct = int((self.clock() - self.started_at[job_id]) / sc.duration * 100)
        pct = max(0, min(100, pct))
        return min(pct, sc.stall_at) if sc.stall_at is not None else pct

    def GetRenderJobStatus(self, job_id):
        if not any(j["JobId"] == job_id for j in self.jobs):
            return {}
        if job_id in self.cancelled:
            return {"JobStatus": "Cancelled", "CompletionPercentage": 0}
        if job_id not in self.started_at:
            return {"JobStatus": "Ready", "CompletionPercentage": 0}
        sc, pct = self._script(job_id), self._pct(job_id)
        if sc.error and pct >= sc.error_at:
            return {"JobStatus": "Failed", "CompletionPercentage": pct, "Error": sc.error}
        if pct >= 100:
            self._finish(job_id)
            return {"JobStatus": sc.status_text or "Complete", "CompletionPercentage": 100}
        return {"JobStatus": sc.status_text or "Rendering", "CompletionPercentage": pct}

    def _finish(self, job_id):
        if job_id in self.finished:
            return
        self.finished.add(job_id)
        job = next(j for j in self.jobs if j["JobId"] == job_id)
        path = os.path.join(job["TargetDir"], job["OutputFilename"])
        os.makedirs(job["TargetDir"], exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(b"x" * 4096)

    def IsRenderingInProgress(self):
        if self.rendering:  # a test can pin the flag (a render started elsewhere)
            return True
        for job_id in list(self.started_at):
            if job_id in self.finished or job_id in self.cancelled:
                continue
            if not any(j["JobId"] == job_id for j in self.jobs):
                continue
            status = self.GetRenderJobStatus(job_id)
            if status.get("Error") or status.get("CompletionPercentage") == 100:
                continue
            return True
        return False

    # --- Quick Export (measured 21.2.1.7: the status stays Inactive while the file is written) ---
    qe_mode = (
        "untracked"  # untracked | tracked | complete_no_file | complete_empty | failed | blocking
    )
    qe_file_after, qe_file_done_after = 5.0, 15.0
    qe_final_size = 8000

    def RenderWithQuickExport(self, preset, settings):
        self.qe_calls = getattr(self, "qe_calls", [])
        self.qe_calls.append((preset, dict(settings)))
        self.qe_started = self.clock()
        self.qe_settings = dict(settings)
        if self.qe_mode == "blocking":  # builds before 21.1.1 return when the file is written
            self._qe_write(self.qe_final_size)
            return True
        return {"JobStatus": "Inactive"}

    def _qe_write(self, size):
        folder = self.qe_settings["TargetDir"]
        name = self.qe_settings.get("CustomName") or "Quick Export"
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, name + ".mp4"), "wb") as fh:
            fh.write(b"x" * size)

    def GetRenderWithQuickExportStatus(self):
        if getattr(self, "qe_status_override", None) is not None:
            return dict(self.qe_status_override)
        started = getattr(self, "qe_started", None)
        if started is None:
            return {"JobStatus": "Inactive"}
        age = self.clock() - started
        mode = self.qe_mode
        if mode == "untracked":
            if age >= self.qe_file_after:
                grown = (age - self.qe_file_after) / (self.qe_file_done_after - self.qe_file_after)
                self._qe_write(int(self.qe_final_size * min(1.0, grown)) or 1)
            return {"JobStatus": "Inactive"}
        if mode == "tracked":
            pct = min(100, int(age / self.qe_file_done_after * 100))
            if pct >= 100:
                self._qe_write(self.qe_final_size)
                return {"JobStatus": "Render Complete", "CompletionPercentage": 100}
            return {"JobStatus": "Rendering", "CompletionPercentage": pct}
        if mode == "complete_no_file":
            return {"JobStatus": "Render Complete", "CompletionPercentage": 100}
        if mode == "complete_empty":
            self._qe_write(0)
            return {"JobStatus": "Render Complete", "CompletionPercentage": 100}
        if mode == "failed":
            return {"JobStatus": "Render Failed", "Error": "codec not available"}
        return {"JobStatus": "Inactive"}

    def StopRendering(self):
        self.stop_calls = getattr(self, "stop_calls", 0) + 1
        for job_id in self.started_at:
            if job_id not in self.finished:
                self.cancelled.add(job_id)


def make_world(monkeypatch, tmp_path, mpis=None, timelines=1):
    """``(resolve, project, clock)`` with the clock wired into the delivery wait loops."""
    from cutmaster_ai.tools import render as render_mod
    from cutmaster_ai.utils import jobwait
    from cutmaster_ai.workflows import delivery

    clock = FakeClock()
    resolve = FakeResolve()
    mpis = (
        mpis if mpis is not None else [FakeMPI("c1", "lowres", 1280), FakeMPI("c2", "hires", 3840)]
    )
    tl = ClipTimeline("T1", "tl-1", mpis)
    all_timelines = [tl]
    if timelines > 1:
        all_timelines.append(ClipTimeline("Other", "tl-2", mpis[:1]))
    project = WProject(resolve, clock, "Main", all_timelines)
    project.media_pool.root = FakeFolder("Master", clips=mpis)
    resolve.pm.current = project
    resolve.storage.pool = project.media_pool
    install(monkeypatch, resolve, render_mod, delivery)
    monkeypatch.setattr(delivery, "_CLOCK", clock)
    monkeypatch.setattr(delivery, "_SLEEP", clock.sleep)
    monkeypatch.setattr(
        render_mod, "_WATCH", render_mod.RenderWatch(clock=clock, sleep=clock.sleep)
    )
    from types import SimpleNamespace

    monkeypatch.setattr(jobwait, "time", SimpleNamespace(monotonic=clock, sleep=clock.sleep))
    monkeypatch.setattr(
        delivery,
        "_scan_magic_masks",
        lambda project, tl, allow_node_scan=False: {"checked": True, "masks": []},
    )
    delivery._QE.clear()
    return resolve, project, clock
