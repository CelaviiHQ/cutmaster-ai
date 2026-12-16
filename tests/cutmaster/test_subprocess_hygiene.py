"""Subprocess hygiene and tool discovery under cutmaster/ (L8-R-020, R-021, R-022, R-026)."""

from __future__ import annotations

import ast
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from cutmaster_ai.cutmaster.media import tools, vfr
from cutmaster_ai.cutmaster.media.vfr import VFRProbeError, detect_vfr
from cutmaster_ai.utils import proc

CUTMASTER = Path(__file__).resolve().parents[2] / "src" / "cutmaster_ai" / "cutmaster"


def _script(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def only_path(monkeypatch, tmp_path):
    """PATH holds one empty directory; Homebrew-style extras are redirected into tmp."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setattr(proc, "EXTRA_PATH_DIRS", ())
    monkeypatch.setattr(tools, "_EXTRA_DIRS", ())
    monkeypatch.setattr("sys.executable", str(tmp_path / "py" / "python"))
    return bin_dir


# --- V0: no bare subprocess or shutil.which in cutmaster/ ----------------------


def _bare_calls(tree: ast.AST) -> list[str]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            base = node.func.value
            if isinstance(base, ast.Name):
                pair = (base.id, node.func.attr)
                if pair in {
                    ("subprocess", "run"),
                    ("subprocess", "Popen"),
                    ("subprocess", "check_output"),
                    ("subprocess", "call"),
                    ("shutil", "which"),
                }:
                    found.append(f"{pair[0]}.{pair[1]} line {node.lineno}")
    return found


def test_no_bare_subprocess_or_which_in_cutmaster():
    offenders = {}
    for path in CUTMASTER.rglob("*.py"):
        if path.name == "tools.py" and path.parent.name == "media":
            continue  # the one place that wraps L0's runner and the which fallback
        calls = _bare_calls(ast.parse(path.read_text()))
        if calls:
            offenders[str(path.relative_to(CUTMASTER))] = calls
    assert offenders == {}


# --- V1: stdin, deadline, discovery ---------------------------------------------


def test_a_child_that_reads_stdin_returns_at_once(only_path):
    _script(only_path, "ffmpeg", "cat; echo finished")
    t0 = time.monotonic()
    result = tools.run(tools.ffmpeg("-i", "x"), 10, "fake ffmpeg")
    assert result.returncode == 0 and "finished" in result.stdout
    assert time.monotonic() - t0 < 5  # inherited stdin would block here


def test_a_hung_child_is_killed_at_the_deadline(only_path, monkeypatch):
    _script(only_path, "ffmpeg", "sleep 30")
    monkeypatch.setenv("CUTMASTER_SUBPROCESS_TIMEOUT_S", "0.5")
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out after 0.5s"):
        tools.run(tools.ffmpeg("-i", "x"), 300, "fake ffmpeg")
    assert time.monotonic() - t0 < 5


def test_env_var_overrides_every_default(monkeypatch):
    monkeypatch.setenv("CUTMASTER_SUBPROCESS_TIMEOUT_S", "7")
    assert {tools.timeout(d) for d in (30.0, 120.0, 300.0)} == {7.0}
    monkeypatch.setenv("CUTMASTER_SUBPROCESS_TIMEOUT_S", "nonsense")
    assert tools.timeout(30.0) == 30.0
    monkeypatch.delenv("CUTMASTER_SUBPROCESS_TIMEOUT_S")
    assert tools.timeout(120.0) == 120.0


def test_a_missing_binary_is_a_runtime_error_not_a_hang(only_path):
    with pytest.raises(RuntimeError, match="could not start"):
        tools.run(["/no/such/binary"], 5, "nothing")


def test_tool_found_in_a_homebrew_style_directory_off_path(monkeypatch, tmp_path):
    brew = tmp_path / "opt-homebrew-bin"
    brew.mkdir()
    _script(brew, "ffmpeg", "echo ok")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(proc, "EXTRA_PATH_DIRS", (str(brew),))
    assert tools.find_tool("ffmpeg") == str(brew / "ffmpeg")


def test_tool_found_next_to_the_interpreter(monkeypatch, tmp_path):
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    _script(venv_bin, "ffprobe", "echo ok")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(proc, "EXTRA_PATH_DIRS", ())
    monkeypatch.setattr("sys.executable", str(venv_bin / "python"))
    assert tools.find_tool("ffprobe") == str(venv_bin / "ffprobe")


def test_missing_tool_error_names_every_directory_searched(only_path, monkeypatch):
    monkeypatch.setenv("PATH", str(only_path))  # Linux runners ship ffmpeg in /usr/bin
    with pytest.raises(FileNotFoundError) as exc:
        tools.require_tool("ffmpeg", "ffprobe")
    text = str(exc.value)
    assert "ffmpeg, ffprobe" in text and str(only_path) in text
    assert all(d in text for d in tools.search_dirs())


# --- R-021: option-like paths ---------------------------------------------------


@pytest.mark.parametrize("bad", ["-report", "-i", "-"])
def test_option_like_paths_are_refused(bad):
    with pytest.raises(ValueError, match="option"):
        tools.refuse_option_like(bad)
    with pytest.raises(ValueError, match="option"):
        detect_vfr(Path(bad))


@pytest.mark.parametrize("ok", ["/abs/clip.mov", "./-weird.mov", "clip.mov"])
def test_absolute_and_relative_paths_are_accepted(ok):
    tools.refuse_option_like(ok)


def test_option_like_out_path_is_refused_before_any_resolve_work():
    from cutmaster_ai.cutmaster.media.ffmpeg_audio import extract_timeline_audio

    with pytest.raises(ValueError, match="option"):
        extract_timeline_audio(object(), Path("-out.wav"))


def test_per_clip_probe_refuses_option_like_sources():
    from cutmaster_ai.cutmaster.stt.per_clip import _probe_fps

    with pytest.raises(ValueError, match="option"):
        _probe_fps(Path("-report"))


# --- R-026: ffprobe-only behaviour on one CFR and one VFR fixture ----------------

_have_ffmpeg = bool(tools.find_tool("ffmpeg") and tools.find_tool("ffprobe"))


def _make(path: Path, vf: str, *extra: str) -> None:
    subprocess.run(
        [
            tools.find_tool("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=64x48:rate=30",
            "-vf",
            vf,
            *extra,
            str(path),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )


@pytest.mark.skipif(not _have_ffmpeg, reason="ffmpeg/ffprobe not installed")
def test_real_ffprobe_cfr_fixture(tmp_path):
    clip = tmp_path / "cfr.mp4"
    _make(clip, "null", "-pix_fmt", "yuv420p")
    result = detect_vfr(clip)
    assert result["is_vfr"] is False
    assert result["r_fps"] == pytest.approx(30.0)


@pytest.mark.skipif(not _have_ffmpeg, reason="ffmpeg/ffprobe not installed")
def test_real_ffprobe_vfr_fixture(tmp_path):
    clip = tmp_path / "vfr.mp4"
    # Irregular frame drops keep the container rate at 30 but the average far below it.
    _make(clip, "select='not(mod(n,3))+not(mod(n,7))'", "-fps_mode", "vfr", "-pix_fmt", "yuv420p")
    result = detect_vfr(clip)
    assert result["is_vfr"] is True
    assert result["avg_fps"] < result["r_fps"]


def test_ffprobe_failure_and_timeout_are_probe_errors(only_path, tmp_path, monkeypatch):
    clip = tmp_path / "x.mov"
    clip.write_bytes(b"x")
    _script(only_path, "ffprobe", "echo boom >&2; exit 1")
    with pytest.raises(VFRProbeError, match="boom"):
        detect_vfr(clip)
    _script(only_path, "ffprobe", "sleep 30")
    monkeypatch.setenv("CUTMASTER_SUBPROCESS_TIMEOUT_S", "0.5")
    with pytest.raises(VFRProbeError, match="timed out"):
        detect_vfr(clip)


def test_vfr_module_no_longer_imports_subprocess():
    assert not hasattr(vfr, "subprocess")
    assert os.path.basename(vfr.__file__) == "vfr.py"


# --- real ffmpeg: the paths that now go through the shared runner ------------------


def _av_fixture(path: Path) -> None:
    subprocess.run(
        [
            tools.find_tool("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=64x48:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            str(path),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )


@pytest.mark.skipif(not _have_ffmpeg, reason="ffmpeg/ffprobe not installed")
def test_frames_come_back_as_intact_jpegs(tmp_path):
    from cutmaster_ai.cutmaster.media.ffmpeg_frames import extract_frames

    clip = tmp_path / "a.mp4"
    _av_fixture(clip)
    [frame] = extract_frames(clip, [1.0], width=32)
    assert frame[:2] == b"\xff\xd8" and frame[-2:] == b"\xff\xd9"  # a JPEG, not text-mangled


@pytest.mark.skipif(not _have_ffmpeg, reason="ffmpeg/ffprobe not installed")
def test_per_clip_multi_segment_concat_works(tmp_path):
    """The concat command used to carry the list file twice and could not produce a WAV."""
    import wave

    from cutmaster_ai.cutmaster.stt.per_clip import ClipAudioSpec, extract_per_clip_audio

    clip = tmp_path / "a.mp4"
    _av_fixture(clip)
    spec = ClipAudioSpec(
        item_index=0,
        source_name="a",
        source_path=str(clip),
        source_in_frame=0,
        source_out_frame=48,
        timeline_offset_s=0.0,
        duration_s=2.0,
        segments=[(str(clip), 0.0, 1.0), (str(clip), 2.0, 3.0)],
    )
    [out] = extract_per_clip_audio([spec], tmp_path / "wavs")
    with wave.open(out.wav_path) as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(2.0, abs=0.1)


@pytest.mark.skipif(not _have_ffmpeg, reason="ffmpeg/ffprobe not installed")
def test_per_clip_probe_reads_the_rate(tmp_path):
    from cutmaster_ai.cutmaster.stt.per_clip import _probe_fps

    clip = tmp_path / "a.mp4"
    _av_fixture(clip)
    assert _probe_fps(clip) == pytest.approx(24.0)


@pytest.mark.skipif(not _have_ffmpeg, reason="ffmpeg/ffprobe not installed")
def test_audio_cue_scans_run_through_the_runner(tmp_path):
    from cutmaster_ai.cutmaster.analysis.audio_cues import probe_rms_envelope, probe_silences

    wav = tmp_path / "s.wav"
    subprocess.run(
        [tools.find_tool("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1", str(wav)],
        check=True,
        stdin=subprocess.DEVNULL,
    )  # fmt: skip
    assert probe_silences(wav) == []
    assert len(probe_rms_envelope(wav)) > 5
