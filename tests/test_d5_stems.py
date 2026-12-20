"""D5: audio stems with Demucs (utils/stems.py, workflows/stems.py).

The audio is synthetic (written by the tests), so nothing third-party is in the repository. The model
is a fake that returns fixed fractions of its input, so these tests need torch (the ``[stems]``
extra) but no weights; the ones that need only Python skip nothing. Real Demucs runs behind
``CUTMASTER_REAL_MODELS=1``. Resolve is the fake from ``l3_fakes``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
from l3_fakes import Clip, Item, Tl, make_world, patch_boilerplate

from cutmaster_ai.errors import InvalidAddress, WriteNotApplied
from cutmaster_ai.utils import jobs, machine, model_register, stems
from cutmaster_ai.workflows import stems as wf

ROOT = Path(__file__).resolve().parent.parent
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the [stems] extra (torch)"
)
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
needs_stack = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("soundfile") is None
    or shutil.which("ffmpeg") is None,
    reason="needs the [stems] extra (torch, soundfile) and ffmpeg",
)
FRACTIONS = {"drums": 0.1, "bass": 0.2, "other": 0.3, "vocals": 0.4}


# ---------------------------------------------------------------------------
# Pins, names, windows (no torch)
# ---------------------------------------------------------------------------


def test_register_rows_match_the_module_pins():
    rows = {m.id: m for m in model_register.feature_models("stems")}
    assert set(rows) == set(stems.MODEL_IDS)
    for name, pin in stems._PINS.items():
        row = rows[pin["register_id"]]
        assert (row.repo, row.revision, row.licence, row.extra) == (
            pin["repo"],
            pin["revision"],
            "MIT",
            "stems",
        )
        assert row.default is (name == stems.DEFAULT_MODEL)
        assert len(pin["revision"]) == 40 and all(len(h) == 64 for h in pin["files"].values())
    assert model_register.FEATURES["stems"][1] == "cutmaster_separate_stems"
    assert rows["htdemucs"].speed["cpu"].unit == "x realtime"
    assert rows["htdemucs"].devices == ("mps", "cuda", "cpu")
    assert rows["htdemucs"].speed["mps"].value > rows["htdemucs"].speed["cpu"].value  # warm


def test_the_extra_is_in_pyproject_and_the_machine_table():
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as fh:
        lines = tomllib.load(fh)["project"]["optional-dependencies"]["stems"]
    assert any(line.startswith("demucs==4.1.0") for line in lines)
    assert {d for _, d, _ in machine.EXTRA_REQUIREMENTS["stems"]} >= {"torch", "demucs"}
    modules = set(machine.EXTRA_MODULES["stems"])
    assert set(stems._missing()) <= {m.replace("_", "-") for m in modules}
    assert "stems" in machine._TORCH_EXTRAS


def test_stem_names_are_checked_against_the_model():
    assert stems.plan_stems(None, "auto") == ["vocals", "music"]
    assert stems.plan_stems(["Vocals", "music", "vocals"], "htdemucs") == ["vocals", "music"]
    with pytest.raises(InvalidAddress, match="htdemucs_6s"):
        stems.plan_stems(["guitar"], "htdemucs")
    assert stems.plan_stems(["guitar", "piano"], "htdemucs_6s") == ["guitar", "piano"]
    with pytest.raises(InvalidAddress, match="stem 'choir'"):
        stems.plan_stems(["choir"], "auto")
    with pytest.raises(InvalidAddress, match="model must be"):
        stems.model_info("demucs_extra")


def test_decode_window_applies_the_mp3_offset_once():
    assert stems.decode_window(10.0, 20.0) == (10.0, 10.0, 0.0)  # a WAV or a bare file: no shift
    start, length, lead = stems.decode_window(10.0, 20.0, 0.04702)
    assert (start, length, lead) == pytest.approx((9.95298, 10.0, 0.0))
    start, length, lead = stems.decode_window(0.0, 5.0, 0.04702)  # before the file's first sample
    assert (start, lead) == (0.0, pytest.approx(0.04702))
    assert length == pytest.approx(5.0 - 0.04702)
    with pytest.raises(InvalidAddress, match="silence"):
        stems.decode_window(0.0, 0.03, 0.04702)
    with pytest.raises(InvalidAddress):
        stems.decode_window(5.0, 5.0)


def test_a_span_over_twenty_minutes_is_refused_before_anything_loads(monkeypatch):
    monkeypatch.setattr(stems, "require", lambda: None)
    monkeypatch.setattr(stems, "load", lambda *a, **k: pytest.fail("loaded a model"))
    with pytest.raises(InvalidAddress, match="20 minute"):
        stems.separate("/x/long.wav", 0.0, 1201.0, out_dir="/nowhere")


def test_estimate_reads_the_register_and_scales_memory():
    short = stems.estimate(60, "auto", "cpu")
    speed = model_register.get_model("htdemucs").speed["cpu"].value
    assert short["seconds"] == pytest.approx(60 / speed, abs=0.1) and "measured" in short["basis"]
    assert short["peak_ram_gb"] == pytest.approx(2.0, abs=0.2)  # measured 2.04 GB for 60 s
    assert stems.estimate(600, "auto", "cpu")["peak_ram_gb"] == pytest.approx(4.4, abs=0.2)
    assert stems.estimate(1200, "auto", "cpu")["peak_ram_gb"] > 6.5
    assert stems.estimate(60, "auto", "cuda")["seconds"] is None  # nothing measured on cuda


def test_a_missing_weights_file_says_to_fetch_and_never_downloads(monkeypatch):
    monkeypatch.setattr(stems, "require", lambda: None)
    monkeypatch.setattr(stems, "_hub_file", lambda *a: None)
    stems._BAGS.clear()
    with pytest.raises(stems.StemsUnavailable, match="cutmaster-ai models fetch htdemucs"):
        stems.load("htdemucs")


def test_a_weights_file_that_is_not_the_pinned_one_is_refused(tmp_path):
    path = tmp_path / "955717e8.safetensors"
    path.write_bytes(b"not the weights")
    seen = []
    with pytest.raises(stems.StemsWeightsRefused, match="SHA-256 mismatch"):  # noqa: SIM117
        with stems._staged(str(path), hashlib.sha256(b"other").hexdigest(), "w") as copy:
            seen.append(copy)  # never reached: the hash is checked before the copy is handed out
    assert seen == []


def test_the_checked_bytes_are_the_loaded_bytes_a_private_copy_not_the_original(tmp_path):
    path = tmp_path / "955717e8.safetensors"
    path.write_bytes(b"the weights")
    with stems._staged(str(path), hashlib.sha256(b"the weights").hexdigest(), "w") as copy:
        assert copy != str(path) and Path(copy).read_bytes() == b"the weights"
        path.write_bytes(b"swapped after the check")  # what loads is still what was checked
        assert Path(copy).read_bytes() == b"the weights"
        assert (Path(copy).parent.stat().st_mode & 0o077) == 0  # a private folder (0700)
    assert not Path(copy).exists() and not Path(copy).parent.exists()


def test_the_bag_definition_may_only_name_pinned_files(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text("models: ['955717e8']\n")
    assert stems._read_bag_yaml("htdemucs", str(good))["models"] == ["955717e8"]
    for text in ("models: ['deadbeef']", "models: ['../../etc/passwd']", "models: []", "- x"):
        bad = tmp_path / "bad.yaml"
        bad.write_text(text)
        with pytest.raises(stems.StemsWeightsRefused):
            stems._read_bag_yaml("htdemucs", str(bad))


# ---------------------------------------------------------------------------
# The safetensors metadata check (needs torch for safe_open)
# ---------------------------------------------------------------------------


def _safetensors(path, **meta):
    import numpy as np
    from safetensors.numpy import save_file

    save_file({"w": np.zeros(2, dtype="float32")}, str(path), metadata=meta)
    return str(path)


@needs_torch
def test_metadata_naming_the_one_allowed_class_is_accepted(tmp_path):
    assert {"demucs.htdemucs.HTDemucs"} == stems.ALLOWED_CLASSES
    path = _safetensors(
        tmp_path / "m.safetensors", klass="demucs.htdemucs.HTDemucs", args="[]", kwargs="{}"
    )
    assert stems.check_metadata(path) == "demucs.htdemucs.HTDemucs"


@needs_torch
@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"klass": "os.system", "args": "[]", "kwargs": "{}"}, "not \\['demucs.htdemucs"),
        ({"klass": "builtins.eval", "args": "[]", "kwargs": "{}"}, "not \\['demucs.htdemucs"),
        ({"klass": "demucs.evil.Model", "args": "[]", "kwargs": "{}"}, "not \\['demucs.htdemucs"),
        (
            {"klass": "demucs.hdemucs.HDemucs", "args": "[]", "kwargs": "{}"},
            "not \\['demucs.htdemucs",
        ),
        ({"args": "[]", "kwargs": "{}"}, "None"),
        (  # any structure at all: it makes Demucs import more classes by name
            {
                "klass": "demucs.htdemucs.HTDemucs",
                "args": "[]",
                "kwargs": "{}",
                "structure": json.dumps({"_list": [{"_class": "demucs.htdemucs.HTDemucs"}]}),
            },
            "carries a 'structure'",
        ),
        (
            {
                "klass": "demucs.htdemucs.HTDemucs",
                "args": "[]",
                "kwargs": "{}",
                "structure": json.dumps({"_class": "os.path.join"}),
            },
            "carries a 'structure'",
        ),
        ({"klass": "demucs.htdemucs.HTDemucs", "args": "[", "kwargs": "{}"}, "unreadable"),
    ],
)
def test_metadata_naming_anything_else_is_refused_before_loading(tmp_path, meta, message):
    path = _safetensors(tmp_path / "m.safetensors", **meta)
    with pytest.raises(stems.StemsWeightsRefused, match=message):
        stems.check_metadata(path)


@pytest.mark.skipif(importlib.util.find_spec("demucs") is None, reason="needs demucs")
def test_demucs_get_model_is_never_called(monkeypatch):
    import demucs.pretrained as pretrained

    def boom(*a, **k):
        raise AssertionError("get_model has a pickle fallback; the loader must bypass it")

    monkeypatch.setattr(pretrained, "get_model", boom)
    monkeypatch.setattr(pretrained, "get_model_from_args", boom, raising=False)
    monkeypatch.setattr(stems, "_hub_file", lambda *a: None)
    stems._BAGS.clear()
    with pytest.raises(stems.StemsUnavailable):
        stems.load("htdemucs")
    import re

    source = (ROOT / "src/cutmaster_ai/utils/stems.py").read_text()
    code = re.sub(r'""".*?"""', "", source, flags=re.S)  # the docstrings explain what is avoided
    assert not re.search(r"demucs\.pretrained|torch\.load\(|weights_only", code)


# ---------------------------------------------------------------------------
# Separation with a fake model
# ---------------------------------------------------------------------------


def _fake_apply(bag, wav, device, progress):
    import torch

    if progress:
        progress(1, 2)
        progress(2, 2)
    return torch.stack([wav * FRACTIONS[name] for name in bag.sources])


@pytest.fixture
def fake_model(monkeypatch):
    bag = types.SimpleNamespace(sources=list(FRACTIONS))
    monkeypatch.setattr(stems, "require", lambda: None)
    monkeypatch.setattr(stems, "load", lambda *a, **k: bag)
    monkeypatch.setattr(stems, "_apply", _fake_apply)
    return bag


def _write_source(path, seconds=4.0, rate=44100, channels=2, click_at=None):
    import numpy as np
    import soundfile

    n = int(seconds * rate)
    rng = np.random.default_rng(7)
    y = (rng.standard_normal((n, channels)) * 0.05).astype("float32")
    if click_at is not None:
        y[:] = 0.0
        y[int(click_at * rate)] = 0.9
    soundfile.write(str(path), y, rate, subtype="PCM_16")
    return str(path)


def _read(path):
    import soundfile

    data, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return data, rate


@needs_stack
def test_stems_are_24_bit_wavs_at_the_source_rate_and_the_range_length(tmp_path, fake_model):
    import soundfile

    src = _write_source(tmp_path / "song.wav", seconds=4.0, rate=48000)
    res = stems.separate(
        src, 1.0, 3.0, out_dir=str(tmp_path / "out"), source_rate=48000, device="cpu"
    )
    assert [f["stem"] for f in res["files"]] == ["vocals", "music"]
    assert res["sample_rate"] == 48000 and res["device"] == "cpu"
    for f in res["files"]:
        info = soundfile.info(f["path"])
        assert (info.subtype, info.samplerate, info.channels) == ("PCM_24", 48000, 2)
        assert info.frames == 96000 and f["seconds"] == pytest.approx(2.0)
    sidecar = json.loads(Path(res["sidecar"]).read_text())
    assert sidecar["model_id"] == "htdemucs" and sidecar["licence"] == "MIT"
    assert sidecar["source"]["path"] == src and sidecar["range"] == {"from_s": 1.0, "to_s": 3.0}
    assert sidecar["revision"] == stems._PINS["htdemucs"]["revision"]
    assert any("vocals stem holds every voice" in w for w in res["warnings"])


@needs_stack
@pytest.mark.parametrize("rate", [48000, 22050, 96000])
def test_resampling_to_the_source_rate_keeps_the_pitch_and_the_timing(tmp_path, fake_model, rate):
    import numpy as np
    import soundfile

    n = 3 * rate
    t = np.arange(n) / rate
    tone = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype("float32") * 0.5
    soundfile.write(str(tmp_path / "tone.wav"), tone, rate, subtype="PCM_16")
    res = stems.separate(
        str(tmp_path / "tone.wav"), 0.0, 3.0, out_dir=str(tmp_path / "out"), source_rate=rate
    )
    data, got = _read(res["files"][0]["path"])
    assert got == rate and len(data) == n
    middle = data[rate // 2 : -rate // 2, 0]  # away from the filter's edges
    freq = np.argmax(np.abs(np.fft.rfft(middle * np.hanning(len(middle))))) * rate / len(middle)
    assert freq == pytest.approx(440, abs=1.0)  # 44.1 kHz audio labelled as another rate would not
    ref = tone[rate // 2 : -rate // 2, 0] * FRACTIONS["vocals"]
    ncc = float(np.sum(middle * ref) / np.sqrt(np.sum(middle**2) * np.sum(ref**2)))
    assert ncc > 0.999  # the same waveform at the same place, not merely the same pitch


@needs_stack
def test_music_is_the_rest_and_vocals_plus_music_is_the_mix(tmp_path, fake_model):
    src = _write_source(tmp_path / "song.wav")
    res = stems.separate(
        src, 0.0, 4.0, out_dir=str(tmp_path / "out"), stems=["vocals", "music", "drums"]
    )
    by = {f["stem"]: _read(f["path"])[0] for f in res["files"]}
    import numpy as np

    assert np.allclose(by["music"], by["vocals"] * 0.6 / 0.4, atol=2e-6)  # drums + bass + other
    assert np.allclose(by["drums"], by["vocals"] * 0.1 / 0.4, atol=2e-6)
    mix, _ = _read(src)
    assert np.allclose(by["vocals"] + by["music"], mix, atol=1e-4)  # less the DC offset of the mix


@needs_stack
def test_the_mp3_offset_moves_the_decode_so_a_click_lands_where_resolve_plays_it(
    tmp_path, fake_model
):
    import numpy as np

    src = _write_source(tmp_path / "click.wav", seconds=4.0, click_at=2.0)
    out = str(tmp_path / "out")
    plain = stems.separate(src, 1.0, 3.0, out_dir=out, stems=["vocals"])
    shifted = stems.separate(src, 1.0, 3.0, out_dir=out, stems=["vocals"], offset_s=0.047)
    where = lambda r: int(np.argmax(np.abs(_read(r["files"][0]["path"])[0][:, 0])))  # noqa: E731
    assert abs(where(plain) - 1.0 * 44100) <= 2  # a click at 2.0 s is 1.0 s into the stem
    assert abs(where(shifted) - 1.047 * 44100) <= 2  # Resolve plays it 47 ms later
    assert shifted["resolve_offset_s"] == 0.047 and plain["resolve_offset_s"] == 0.0
    early = stems.separate(src, 0.0, 3.0, out_dir=out, stems=["vocals"], offset_s=0.047)
    assert abs(where(early) - 2.047 * 44100) <= 2  # silence is put in front of the file's start
    data = _read(early["files"][0]["path"])[0]
    assert data.shape[0] == 3 * 44100


@needs_stack
def test_nothing_is_ever_overwritten_and_the_source_is_untouched(tmp_path, fake_model):
    src = _write_source(tmp_path / "song.wav")
    digest = hashlib.sha256(Path(src).read_bytes()).hexdigest()
    out = str(tmp_path / "out")
    first = stems.separate(src, 0.0, 3.0, out_dir=out, base="song")
    second = stems.separate(src, 0.0, 3.0, out_dir=out, base="song")
    assert first["folder"] != second["folder"]
    assert not set(f["path"] for f in first["files"]) & set(f["path"] for f in second["files"])
    assert hashlib.sha256(Path(src).read_bytes()).hexdigest() == digest
    assert Path(first["folder"]).parent != Path(src).parent  # not written beside the source
    with pytest.raises(FileExistsError):  # an existing file is refused, not replaced
        stems._write_wav(first["files"][0]["path"], __import__("numpy").zeros((10, 2)), 44100)
    assert Path(first["files"][0]["path"]).stat().st_size > 100


@needs_stack
def test_a_mix_that_would_clip_is_lowered_for_every_stem_together(
    tmp_path, fake_model, monkeypatch
):
    import numpy as np

    def loud(bag, wav, device, progress):
        import torch

        return torch.stack([wav * 3.0 for _ in bag.sources])  # peaks far above full scale

    monkeypatch.setattr(stems, "_apply", loud)
    src = _write_source(tmp_path / "song.wav")
    res = stems.separate(src, 0.0, 3.0, out_dir=str(tmp_path / "out"))
    assert res["gain_db"] < 0 and any("lowered" in w for w in res["warnings"])
    peak = max(float(np.abs(_read(f["path"])[0]).max()) for f in res["files"])
    assert peak <= 1.0


@needs_stack
def test_a_silent_range_and_a_mono_file(tmp_path, fake_model):
    import numpy as np
    import soundfile

    silent = tmp_path / "silent.wav"
    soundfile.write(str(silent), np.zeros((44100 * 3, 2), dtype="float32"), 44100)
    with pytest.raises(InvalidAddress, match="silent"):
        stems.separate(str(silent), 0.0, 3.0, out_dir=str(tmp_path / "out"))
    mono = _write_source(tmp_path / "mono.wav", channels=1)
    res = stems.separate(mono, 0.0, 3.0, out_dir=str(tmp_path / "out"))
    assert _read(res["files"][0]["path"])[0].shape[1] == 2  # the model takes stereo


@needs_stack
def test_progress_reaches_the_job(tmp_path, fake_model):
    src = _write_source(tmp_path / "song.wav")
    jid = jobs.start_job(
        "t",
        lambda: stems.separate(
            src, 0.0, 3.0, out_dir=str(tmp_path / "out"), progress=jobs.report_progress
        ),
    )
    snap = _wait(jid)
    assert snap["state"] == "done" and snap["progress"] == {"done": 2, "total": 2}


def _wait(job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        snap = jobs.job_status(job_id)
        if snap["state"] != "running":
            return snap
        time.sleep(0.05)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------------------
# The tool against a fake project
# ---------------------------------------------------------------------------

FPS = 24
TL_START = 86400
ITEM_START = TL_START + 48


@pytest.fixture
def shot(tmp_path, monkeypatch, fake_model):
    """A 4 s WAV, a timeline whose A1 item shows its seconds 2 to 3, and a pool that imports."""
    path = _write_source(tmp_path / "song.wav", seconds=4.0, rate=48000)
    clip = Clip(
        "clip-song",
        "song.wav",
        path=path,
        props={"Type": "Audio", "File Path": path, "FPS": "24", "Start TC": "01:00:00:00"},
    )
    tl = Tl(
        uid="tl1", name="T1", start=TL_START, end=TL_START + 480, fps=str(FPS), video=1, audio=1
    )
    item = Item("item-song", "song.wav", ITEM_START, ITEM_START + FPS, pool=clip)
    item.track = ("audio", 1)
    # a clip that starts at timecode 01:00:00:00: GetSourceStartFrame counts from it (a frame off on
    # some builds), GetLeftOffset counts frames into the file and is what the range comes from
    item.left = 48
    item.GetLeftOffset = lambda: item.left
    item.GetSourceStartFrame = lambda: 86400 + 48 + 1
    tl.tracks["audio"][0].items.append(item)
    world = make_world(timelines=[tl], clips=[clip])
    world[1].GetUniqueId = lambda: "project-1"
    patch_boilerplate(monkeypatch, wf, world)
    pool = world[2]
    imported: list[str] = []

    def fake_import(mp, file_paths, target=None, sequences=None):
        rows = []
        for p in file_paths:
            # a name that says nothing about the file: stems are matched by File Path
            name = f"Imported {len(pool.root.clips)}"
            c = Clip(f"stem-{len(pool.root.clips)}", name, path=p, props={"File Path": p})
            pool.root.clips.append(c)
            rows.append({"name": name, "unique_id": c.GetUniqueId()})
            imported.append(p)
        rows.reverse()  # and not in the order they were given
        return {
            "requested": len(file_paths),
            "imported": len(rows),
            "missing": [],
            "items": rows,
            "bin": "Master/CutMaster Stems",
        }

    monkeypatch.setattr(wf, "checked_import", fake_import)
    monkeypatch.setattr(wf, "ensure_bin_path", lambda mp, parts, created=None: pool.root)
    monkeypatch.setattr(
        stems,
        "status",
        lambda: {
            "available": True,
            "missing": [],
            "weights_cached": {m: True for m in stems.MODEL_IDS},
        },
    )
    loc = {
        "kind": "item", "id": "item-song", "name": "song.wav", "path": path,
        "in_s": 3601.0, "out_s": 3602.0, "speed": 1.0, "frame_rate": float(FPS),  # source start
        "item_start_frame": 48, "item_end_frame": 48 + FPS, "timeline": "T1",
        "timeline_id": "tl1", "timeline_start_frame": TL_START,
    }  # fmt: skip
    monkeypatch.setattr(wf, "_locate_item", lambda project, t, i: dict(loc))
    return types.SimpleNamespace(
        tl=tl, item=item, pool=pool, path=path, out=tmp_path / "out", imported=imported, loc=loc,
        project=world[1],
    )  # fmt: skip


def run(shot, **kw):
    kw = {"source": "item-song", "output_dir": str(shot.out), **kw}
    return wf.separate_stems(**kw)


@needs_stack
def test_an_item_gets_a_job_then_stems_on_new_audio_tracks_at_its_start(shot):
    started = run(shot)
    assert started["state"] == "running" and started["places_on_timeline"] is True
    assert started["range"] == {"from_s": 2.0, "to_s": 3.0, "seconds": 1.0}
    assert started["model_id"] == "htdemucs" and started["licence"] == "MIT"
    assert any("vocals stem holds every voice" in w for w in started["warnings"])
    snap = _wait(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    res = snap["result"]
    placed = {p["stem"]: p for p in res["placement"]["placed"]}
    assert {k: v["track"] for k, v in placed.items()} == {"vocals": 2, "music": 3}
    for p in placed.values():
        assert (p["start"], p["duration"]) == (ITEM_START, FPS)
        assert p["start_relative"] == 48
    assert res["placement"]["aligned_to_source"]["delta_frames"] == 0
    assert res["placement"]["bin"] == "Master/CutMaster Stems"
    assert len(shot.imported) == 2 and all(Path(p).is_file() for p in shot.imported)
    assert int(shot.tl.GetTrackCount("audio")) == 3
    assert [i.GetUniqueId() for i in shot.tl.GetItemListInTrack("audio", 1)] == ["item-song"]
    assert snap["progress"] == {"done": 2, "total": 2}
    assert res["seconds"]["realtime"] > 0 and Path(res["sidecar"]).is_file()
    assert Path(res["folder"]).parent != Path(shot.path).parent


@needs_stack
def test_dry_run_plans_and_writes_nothing(shot):
    jobs.clear_jobs()
    plan = run(shot, dry_run=True, stems_wanted=["vocals", "drums"])
    assert plan["dry_run"] is True and plan["stems"] == ["vocals", "drums"]
    assert plan["estimate"]["seconds"] and plan["weights_cached"] is True
    assert not shot.out.exists() and jobs.list_jobs() == [] and shot.imported == []
    assert int(shot.tl.GetTrackCount("audio")) == 1


@needs_stack
def test_place_false_on_a_file_never_touches_resolve(shot, monkeypatch):
    monkeypatch.setattr(wf, "_boilerplate", lambda: pytest.fail("Resolve was called"))
    started = run(shot, source=shot.path, place=False, from_s=1.0, to_s=3.0)
    assert started["source"]["kind"] == "file" and started["places_on_timeline"] is False
    snap = _wait(started["job_id"])
    assert snap["state"] == "done" and "placement" not in snap["result"]
    assert shot.imported == []


@needs_stack
def test_a_clip_is_imported_to_the_bin_but_not_placed(shot):
    started = run(shot, source="clip-song", from_s=0.0, to_s=2.0)
    assert started["source"]["kind"] == "clip"
    snap = _wait(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    placement = snap["result"]["placement"]
    assert len(placement["imported"]) == 2 and "placed" not in placement
    assert int(shot.tl.GetTrackCount("audio")) == 1


@needs_stack
def test_from_s_and_to_s_cut_an_items_range_not_extend_it(shot):
    started = run(shot, from_s=2.0, to_s=9.0)
    assert started["range"]["from_s"] == 2.0 and started["range"]["to_s"] == 3.0
    _wait(started["job_id"])
    with pytest.raises(InvalidAddress, match="under 1 second"):  # the item's start wins over from_s
        run(shot, from_s=0.0, to_s=2.5)


@needs_stack
def test_a_placement_that_did_not_stick_fails_naming_the_files(shot):
    shot.pool.append_drop = 1  # Resolve places one of the two
    started = run(shot)
    snap = _wait(started["job_id"])
    assert snap["state"] == "failed" and "WriteNotApplied" in snap["error"]
    assert "the stems are on disk" in snap["error"] and ".vocals.wav" in snap["error"]
    assert list(shot.out.rglob("*.vocals.wav"))  # and they are there


@needs_stack
def test_a_stem_placed_at_the_wrong_frame_is_caught(shot, monkeypatch):
    real = shot.pool.AppendToTimeline

    def shifted(rows):
        return real([{**r, "recordFrame": r["recordFrame"] + 5} for r in rows])

    monkeypatch.setattr(shot.pool, "AppendToTimeline", shifted)
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "placement not as asked" in snap["error"]


@needs_stack
def test_refusals_come_before_a_job_starts(shot, monkeypatch):
    jobs.clear_jobs()
    shot.loc["speed"] = 2.0
    with pytest.raises(InvalidAddress, match="retimed"):
        run(shot)
    shot.loc["speed"] = 1.0
    for kwargs, error, message in [
        ({"stems_wanted": ["guitar"]}, InvalidAddress, "htdemucs_6s"),
        ({"model": "nope"}, InvalidAddress, "model must be"),
        ({"device": "tpu"}, InvalidAddress, "device must be"),
        ({"from_s": -1.0}, InvalidAddress, "from_s must be 0"),
        ({"from_s": 2.9, "to_s": 3.0}, InvalidAddress, "under 1 second"),
        ({"source": ""}, InvalidAddress, "source must be"),
    ]:
        with pytest.raises(error, match=message):
            run(shot, **kwargs)
    with pytest.raises(Exception, match="not available yet"):
        run(shot, backend="replicate")
    monkeypatch.setattr(wf, "_boilerplate", lambda: pytest.fail("Resolve was read"))
    assert jobs.list_jobs() == []
    with pytest.raises(InvalidAddress, match="20 minute"):
        wf._range({"in_s": 0.0, "out_s": 1500.0}, None, None, {}, 0.0)


@needs_stack
def test_missing_weights_fail_up_front_but_a_dry_run_reports_them(shot, monkeypatch):
    monkeypatch.setattr(
        stems, "status", lambda: {"available": True, "missing": [], "weights_cached": {}}
    )
    with pytest.raises(stems.StemsUnavailable, match="cutmaster-ai models fetch htdemucs"):
        run(shot)
    assert run(shot, dry_run=True)["weights_cached"] is False


@needs_stack
def test_the_range_comes_from_the_left_offset_not_from_a_timecode_based_source_start(shot):
    plan = run(shot, dry_run=True)  # GetSourceStartFrame says 86497 here; the left offset 48
    assert plan["range"] == {"from_s": 2.0, "to_s": 3.0, "seconds": 1.0}
    shot.item.left = 72  # three seconds into a clip that starts at 01:00:00:00
    shot.item.GetDuration = lambda: 48
    shot.loc["item_end_frame"] = 48 + 48
    plan = run(shot, dry_run=True)
    assert plan["range"] == {"from_s": 3.0, "to_s": 5.0, "seconds": 2.0}
    shot.item.GetLeftOffset = lambda: None  # Resolve gave nothing: no guess, no job
    with pytest.raises(InvalidAddress, match="no left offset"):
        run(shot)


@needs_stack
def test_the_new_tracks_are_named_for_their_stem_and_stems_are_matched_by_file_path(shot):
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "done", snap.get("error")
    assert shot.tl.GetTrackName("audio", 2) == "Stem vocals"
    assert shot.tl.GetTrackName("audio", 3) == "Stem music"
    for track, stem in ((2, "vocals"), (3, "music")):
        (placed,) = shot.tl.GetItemListInTrack("audio", track)
        # the imported clips were named "Imported n" and returned in reverse order
        assert placed.GetMediaPoolItem().GetClipProperty("File Path").endswith(f".{stem}.wav")


@needs_stack
def test_a_failed_placement_removes_the_empty_tracks_it_added_and_keeps_the_others(shot):
    shot.pool.append_drop = 1  # vocals lands on A2, music never lands on A3
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed"
    assert "[3] it had added were removed" in snap["error"] and "[2] hold stems" in snap["error"]
    assert int(shot.tl.GetTrackCount("audio")) == 2


@needs_stack
def test_a_placement_that_placed_nothing_leaves_the_timeline_as_it_was(shot):
    shot.pool.append_returns = None  # Resolve places nothing
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "[2, 3] it had added were removed" in snap["error"]
    assert int(shot.tl.GetTrackCount("audio")) == 1
    assert [i.GetUniqueId() for i in shot.tl.GetItemListInTrack("audio", 1)] == ["item-song"]


def _after_separating(monkeypatch, change):
    """Run ``change()`` once the job has separated and before it places: the editor was busy."""
    real = stems.separate

    def separate(*a, **k):
        out = real(*a, **k)
        change()
        return out

    monkeypatch.setattr(stems, "separate", separate)


@needs_stack
def test_nothing_is_placed_in_another_project(shot, monkeypatch):
    _after_separating(monkeypatch, lambda: setattr(shot.project, "GetUniqueId", lambda: "other"))
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed"
    assert (
        "is not the one the stems were made in" in snap["error"] and ".vocals.wav" in snap["error"]
    )
    assert int(shot.tl.GetTrackCount("audio")) == 1 and shot.imported == []


@needs_stack
def test_nothing_is_placed_against_a_trimmed_item(shot, monkeypatch):
    _after_separating(monkeypatch, lambda: setattr(shot.item, "left", 50))  # trimmed by 2 frames
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "was trimmed while the stems were made" in snap["error"]
    assert int(shot.tl.GetTrackCount("audio")) == 1 and shot.imported == []


@needs_stack
def test_nothing_is_placed_against_an_item_that_was_shortened(shot, monkeypatch):
    _after_separating(monkeypatch, lambda: setattr(shot.item, "GetDuration", lambda: 20))
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "duration 24 -> 20" in snap["error"]


@needs_stack
def test_a_project_without_an_id_is_told_apart_by_its_name(shot, monkeypatch):
    del shot.project.GetUniqueId
    _after_separating(monkeypatch, lambda: setattr(shot.project, "name", "Another"))
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "'Another'" in snap["error"]


@needs_stack
def test_a_span_beyond_a_light_machine_or_the_free_memory_is_refused_up_front(shot, monkeypatch):
    profile = types.SimpleNamespace(tier="light", ram_total_gb=8, ram_available_gb=6.0)
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: profile)
    stems.check_capacity(299.0, "htdemucs", "cpu")
    with pytest.raises(InvalidAddress, match="light tier.*at most 5 minutes"):
        stems.check_capacity(400.0, "htdemucs", "cpu")
    profile.tier = "standard"
    stems.check_capacity(1000.0, "htdemucs", "cuda")  # a card's memory is not system memory
    profile.ram_available_gb = 2.0
    with pytest.raises(InvalidAddress, match="needs about .* GB of memory and only 2.0 GB"):
        stems.check_capacity(900.0, "htdemucs", "cpu")
    stems.check_capacity(60.0, "htdemucs", "cpu")  # 2.0 GB peak against 2.0 GB free
    profile.ram_available_gb = None
    stems.check_capacity(900.0, "htdemucs", "mps")  # unknown free memory: no verdict


@needs_stack
def test_a_device_that_is_not_there_is_refused_and_auto_picks_mps_only_from_standard_up(
    monkeypatch,
):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(InvalidAddress, match="no NVIDIA GPU"):
        stems.pick_device("cuda")
    with pytest.raises(InvalidAddress, match="no Apple GPU"):
        stems.pick_device("mps")
    assert stems.pick_device("auto") == stems.pick_device("cpu") == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(stems, "_tier", lambda: "standard")
    assert stems.pick_device("auto") == "mps" and stems.pick_device("mps") == "mps"
    monkeypatch.setattr(stems, "_tier", lambda: "light")
    assert stems.pick_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert stems.pick_device("auto") == "cuda"


@needs_stack
def test_an_auto_run_that_fails_on_mps_is_repeated_on_the_cpu_and_says_so(
    tmp_path, fake_model, monkeypatch
):
    ran = []

    def apply(bag, wav, device, progress):
        ran.append(device)
        if device == "mps":
            raise RuntimeError("an op mps lacks")
        return _fake_apply(bag, wav, device, progress)

    monkeypatch.setattr(stems, "_apply", apply)
    monkeypatch.setattr(stems, "pick_device", lambda request="auto": "mps")
    src = _write_source(tmp_path / "song.wav")
    res = stems.separate(src, 0.0, 3.0, out_dir=str(tmp_path / "out"))
    assert ran == ["mps", "cpu"] and res["device"] == "cpu"
    assert any("mps failed" in w for w in res["warnings"])
    with pytest.raises(RuntimeError, match="an op mps lacks"):  # asked for by name: not swapped
        stems.separate(src, 0.0, 3.0, out_dir=str(tmp_path / "out"), device="mps")


@needs_stack
def test_disk_space_is_checked_and_a_failed_sidecar_leaves_nothing_behind(
    tmp_path, fake_model, monkeypatch
):
    src = _write_source(tmp_path / "song.wav")
    real_usage = shutil.disk_usage
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1, used=1, free=10 * 1024**2)
    )
    with pytest.raises(InvalidAddress, match="MB is free under"):
        stems.separate(src, 0.0, 3.0, out_dir=str(tmp_path / "out" / "deeper"))
    assert not (tmp_path / "out").exists()  # refused before anything was made
    monkeypatch.setattr(shutil, "disk_usage", real_usage)

    def boom(*a, **k):
        raise OSError("disk full while writing the sidecar")

    monkeypatch.setattr(json, "dump", boom)
    with pytest.raises(OSError, match="sidecar"):
        stems.separate(src, 0.0, 3.0, out_dir=str(tmp_path / "out"))
    assert list((tmp_path / "out").iterdir()) == []  # the folder and every file in it are gone


@needs_stack
def test_the_sidecar_is_written_whole_or_not_at_all(tmp_path, fake_model):
    res = stems.separate(_write_source(tmp_path / "s.wav"), 0.0, 3.0, out_dir=str(tmp_path / "o"))
    assert not list(Path(res["folder"]).glob("*.part"))
    assert json.loads(Path(res["sidecar"]).read_text())["seconds"]["total"] >= 0


def test_file_names_keep_the_letters_of_any_script():
    name = stems.safe_name("Café été / 日本語: take 2.wav")
    assert "Café" in name and "日本語" in name and "/" not in name and ":" not in name
    assert stems.safe_name("../..") == "audio" and len(stems.safe_name("x" * 300)) == 80


def _ffmpeg_has(encoder):
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return encoder in out.stdout


@needs_stack
@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or not _ffmpeg_has("libmp3lame"), reason="needs libmp3lame"
)
def test_a_vbr_mp3_is_cut_exactly_with_an_output_side_seek(tmp_path):
    import numpy as np
    import soundfile

    rng = np.random.default_rng(5)
    rate, seconds = 44100, 12
    t = np.arange(rate * seconds) / rate
    y = 0.2 * np.sin(2 * np.pi * (200 + 40 * t) * t) + 0.05 * rng.standard_normal(len(t))
    wav = tmp_path / "v.wav"
    soundfile.write(str(wav), np.stack([y, y], 1).astype("float32"), rate)
    mp3 = tmp_path / "v.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "libmp3lame", "-q:a", "2", str(mp3)], check=True)  # fmt: skip
    full = tmp_path / "full.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "44100", "-c:a", "pcm_f32le", str(full)], check=True)  # fmt: skip
    data, _ = _read(str(full))

    def residual(win, start, accurate, offset=0.0):
        first = int(round(max(0.0, start - offset) * rate))
        ref = data[first : first + len(win)]
        return 10 * np.log10(max(np.sum((ref - win) ** 2), 1e-12) / np.sum(ref**2))

    for start, offset in ((3.3, 0.0), (5.0, 0.04702)):
        got = stems._decode(str(mp3), start, start + 4.0, offset, accurate_seek=True).numpy().T
        assert (
            residual(got, start, True, offset) < -45
        )  # sample exact, to the decoder's own rounding
    # the stems tool asks for it for every MP3
    assert stems._decode.__doc__ and "output side" in stems._decode.__doc__


@needs_stack
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_only_the_first_audio_stream_is_separated(tmp_path):
    import numpy as np
    import soundfile

    rate = 44100
    t = np.arange(rate * 3) / rate
    for name, hz in (("a", 440), ("b", 880)):
        tone = (0.3 * np.sin(2 * np.pi * hz * t)).astype("float32")
        soundfile.write(str(tmp_path / f"{name}.wav"), np.stack([tone, tone], 1), rate)
    two = tmp_path / "two.mka"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_path / "a.wav"), "-i", str(tmp_path / "b.wav"), "-map", "0", "-map", "1", "-c:a", "pcm_s16le", str(two)], check=True)  # fmt: skip
    got = stems._decode(str(two), 0.0, 3.0, 0.0).numpy()[0]
    freq = (
        np.argmax(np.abs(np.fft.rfft(got[rate // 2 : -rate // 2])))
        * rate
        / len(got[rate // 2 : -rate // 2])
    )
    assert freq == pytest.approx(440, abs=2)


def test_ntsc_rates_are_the_rationals_resolve_means():
    from fractions import Fraction

    for shown, nominal in ((23.976, 24), (29.97, 30), (47.952, 48), (59.94, 60), (119.88, 120)):
        assert wf.exact_rate(shown) == Fraction(nominal * 1000, 1001)
    assert wf.exact_rate(24.0) == 24 and wf.exact_rate(25) == 25 and wf.exact_rate(50.0) == 50


def _bare_item(left, duration):
    return types.SimpleNamespace(
        GetLeftOffset=lambda: left,
        GetDuration=lambda: duration,
        GetMediaPoolItem=lambda: Clip("c", "c.wav", props={"FPS": "23.976"}),
    )


@pytest.mark.parametrize("left", [24, 288, 2400, 86400 // 4])
def test_the_start_is_exact_to_the_sample_at_ntsc_rates_however_far_in(left):
    # 23.976 as a float would be 25 ppm off: 288 frames came out 0.58 of a sample late at 48 kHz
    loc = {"name": "x", "frame_rate": 23.976}
    wf._exact_range(loc, _bare_item(left, 240))
    samples = loc["in_s"] * 48000
    assert samples == pytest.approx(left * 2002, abs=1e-6)  # 48000 * 1001 / 24000 per frame
    assert loc["out_s"] * 48000 == pytest.approx((left + 240) * 2002, abs=1e-6)


@needs_stack
def test_a_mono_file_is_copied_to_both_channels_at_its_own_level(tmp_path):
    import numpy as np
    import soundfile

    rate = 44100
    t = np.arange(rate * 3) / rate
    tone = (0.4 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    soundfile.write(str(tmp_path / "m.wav"), tone, rate, subtype="FLOAT")
    assert stems.probe_channels(str(tmp_path / "m.wav")) == 1
    got = stems._decode(str(tmp_path / "m.wav"), 0.0, 3.0, 0.0).numpy()
    mid = slice(rate // 2, -rate // 2)
    for ch in (0, 1):  # not 3 dB down, as ffmpeg's plain -ac 2 would give
        assert np.sqrt(np.mean(got[ch, mid] ** 2)) == pytest.approx(
            np.sqrt(np.mean(tone[mid] ** 2)), rel=0.002
        )
    stereo = np.stack([tone, tone * 0.5], axis=1)
    soundfile.write(str(tmp_path / "s.wav"), stereo, rate, subtype="FLOAT")
    got = stems._decode(str(tmp_path / "s.wav"), 0.0, 3.0, 0.0).numpy()
    assert np.sqrt(np.mean(got[1, mid] ** 2)) == pytest.approx(
        np.sqrt(np.mean((tone[mid] * 0.5) ** 2)), rel=0.002
    )


def _other_timeline(shot):
    other = Tl(uid="tl2", name="Other", start=TL_START, end=TL_START + 100, fps=str(FPS))
    other.project = shot.project
    shot.project.timelines.append(other)
    return other


@needs_stack
def test_cleanup_makes_the_timeline_current_first_because_delete_track_needs_it(shot, monkeypatch):
    other = _other_timeline(shot)
    real_delete = shot.tl.DeleteTrack

    def delete_track(kind, index):  # Resolve refuses on a timeline that is not the current one
        return real_delete(kind, index) if shot.project.current is shot.tl else False

    monkeypatch.setattr(shot.tl, "DeleteTrack", delete_track)

    def append_then_the_editor_switches(*a, **k):
        shot.project.current = other
        raise WriteNotApplied("Resolve went away")

    monkeypatch.setattr(wf, "_append_and_verify", append_then_the_editor_switches)
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "[2, 3] it had added were removed" in snap["error"]
    assert int(shot.tl.GetTrackCount("audio")) == 1
    assert shot.project.current is shot.tl or shot.project.current is other  # theirs is put back


@needs_stack
def test_a_track_that_cannot_be_removed_is_reported_as_that_not_as_holding_items(shot, monkeypatch):
    def lock_then_fail(*a, **k):
        shot.tl.tracks["audio"][2].locked = True  # the editor locks A3 meanwhile
        raise WriteNotApplied("Resolve went away")

    monkeypatch.setattr(wf, "_append_and_verify", lock_then_fail)
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed"
    assert "[2] it had added were removed" in snap["error"]
    assert (
        "could not be removed: A3 (locked)" in snap["error"] and "hold stems" not in snap["error"]
    )


@needs_stack
def test_a_track_that_comes_up_locked_is_not_placed_on(shot, monkeypatch):
    real_add = shot.tl.AddTrack

    def add_locked(kind, sub=None):
        ok = real_add(kind, sub)
        shot.tl.tracks[kind][-1].locked = True
        return ok

    monkeypatch.setattr(shot.tl, "AddTrack", add_locked)
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "audio track 2 is locked" in snap["error"]
    assert "A2 (locked)" in snap["error"] and shot.pool.append_calls == []


@needs_stack
def test_every_failure_after_the_stems_are_written_names_their_files(shot, monkeypatch):
    from cutmaster_ai.errors import ResolveBusy

    seen = {}
    real_hold = wf.resolve_gate.hold

    def hold(label, timeout=None, **kw):
        seen["timeout"] = timeout
        return real_hold(label, timeout=timeout, **kw)

    monkeypatch.setattr(wf.resolve_gate, "hold", hold)

    def raising(error):
        def boilerplate():
            raise error

        return lambda: monkeypatch.setattr(wf, "_boilerplate", boilerplate)

    working = wf._boilerplate
    _after_separating(monkeypatch, raising(ResolveBusy("busy")))  # Resolve goes away mid-job
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "ResolveBusy" in snap["error"]
    assert ".vocals.wav" in snap["error"] and seen["timeout"] >= 120  # it waits for the gate
    monkeypatch.setattr(wf, "_boilerplate", working)
    _after_separating(monkeypatch, raising(RuntimeError()))  # an exception with no message at all
    snap = _wait(run(shot)["job_id"])
    assert snap["state"] == "failed" and "RuntimeError" in snap["error"]
    assert ".music.wav" in snap["error"]


@needs_stack
def test_a_repeat_run_does_not_reuse_a_file_or_clip_name(shot):
    names = []
    for _ in range(2):
        snap = _wait(run(shot)["job_id"])
        assert snap["state"] == "done", snap.get("error")
        names += [Path(f["path"]).name for f in snap["result"]["files"]]
        assert Path(snap["result"]["sidecar"]).name.endswith(".stems.json")
    assert len(set(names)) == 4 and all(n.endswith((".vocals.wav", ".music.wav")) for n in names)
    assert len({c.GetName() for c in shot.pool.root.clips}) == len(shot.pool.root.clips)


@needs_stack
def test_a_dry_run_checks_the_disk_too(shot, monkeypatch):
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1, used=1, free=10 * 1024**2)
    )
    with pytest.raises(InvalidAddress, match="MB is free under"):
        run(shot, dry_run=True)
    assert not shot.out.exists()


def test_the_tool_is_a_write_tool_and_belongs_to_the_sound_agent():
    from cutmaster_ai.safety import classes

    assert classes.class_of("cutmaster_separate_stems") == "write"
    spec = importlib.util.spec_from_file_location(
        "gen_agent_tools", ROOT / "scripts/gen_agent_tools.py"
    )
    gen = importlib.util.module_from_spec(spec)
    sys.modules["gen_agent_tools"] = gen
    spec.loader.exec_module(gen)
    owners = [a for a, names in gen.ASSIGN.items() if "separate_stems" in names]
    assert owners == ["sound"]
    schema = wf.cutmaster_separate_stems.__doc__ or ""
    assert "Vocals is not dialogue" in schema and "sung" in schema


# ---------------------------------------------------------------------------
# Real Demucs (CUTMASTER_REAL_MODELS=1; the weights must be fetched first)
# ---------------------------------------------------------------------------


def _sdr(reference, estimate):
    import numpy as np

    n = min(len(reference), len(estimate))
    ref, est = reference[:n].ravel(), estimate[:n].ravel()
    return 10 * np.log10(np.sum(ref**2) / max(np.sum((ref - est) ** 2), 1e-12))


def _speech_over_music(tmp_path):
    """Spoken words (macOS ``say``) over a chordal bed with percussion, both at 44.1 kHz."""
    import numpy as np
    import soundfile

    if shutil.which("say") is None:
        pytest.skip("needs macOS `say` for the synthetic dialogue")
    aiff = tmp_path / "talk.aiff"
    subprocess.run(
        [
            "say",
            "-o",
            str(aiff),
            "The quick brown fox jumps over the lazy dog. Please hold the line.",
        ],
        check=True,
    )
    wav = tmp_path / "talk.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "44100", "-ac", "2", str(wav)], check=True)  # fmt: skip
    talk, rate = soundfile.read(str(wav), dtype="float32", always_2d=True)
    n = len(talk)
    t = np.arange(n) / rate
    bed = np.zeros(n, dtype="float64")
    for f in (220.0, 277.18, 329.63, 440.0):  # an A major chord with a slow tremolo
        bed += np.sin(2 * np.pi * f * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t))
    kick = np.zeros(n)
    for beat in np.arange(0.0, n / rate, 0.5):
        i = int(beat * rate)
        k = np.arange(min(8000, n - i))
        kick[i : i + len(k)] += np.sin(2 * np.pi * 55 * k / rate) * np.exp(-k / 1500)
    bed = (bed / np.abs(bed).max() * 0.25 + kick * 0.25).astype("float32")
    bed = np.stack([bed, bed], axis=1)
    gain = (
        0.3 * np.sqrt(np.mean(talk**2)) / np.sqrt(np.mean(bed**2)) * 4
    )  # the bed 1.2 times as loud as the speech
    mix = talk + bed * gain
    norm = max(
        float(np.abs(mix).max()) / 0.8, 1.0
    )  # the mix is brought down to fit, so is the talk
    mix, talk = mix / norm, talk / norm
    path = tmp_path / "mix.wav"
    soundfile.write(str(path), mix, rate, subtype="PCM_16")
    return str(path), talk, mix, n / rate


@pytest.mark.real_models
def test_real_demucs_lifts_dialogue_out_of_an_instrumental_bed(tmp_path):
    path, talk, mix, seconds = _speech_over_music(tmp_path)
    res = stems.separate(path, 0.0, seconds, out_dir=str(tmp_path / "out"))
    vocals = next(f for f in res["files"] if f["stem"] == "vocals")
    est, _ = _read(vocals["path"])
    n = min(len(est), len(talk))
    before, after = _sdr(talk[:n], mix[:n]), _sdr(talk[:n], est[:n])  # talk as it sits in the mix
    print(f"dialogue SDR in the mix {before:.1f} dB -> in vocals {after:.1f} dB")
    assert after - before >= 8.0
    assert res["seconds"]["realtime"] > 2


@pytest.mark.real_models
def test_real_demucs_three_minutes_in_under_a_minute_and_four_gb(tmp_path):
    import numpy as np
    import soundfile

    rng = np.random.default_rng(3)
    rate = 44100
    t = np.arange(180 * rate) / rate
    y = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(len(t))
    path = tmp_path / "three.wav"
    soundfile.write(str(path), np.stack([y, y], 1).astype("float32"), rate)
    code = (
        "import json, resource, sys\n"
        "from cutmaster_ai.utils import stems\n"
        f"r = stems.separate({str(path)!r}, 0.0, 180.0, out_dir={str(tmp_path / 'o')!r})\n"
        "print(json.dumps({'seconds': r['seconds'], 'rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    got = json.loads(out.stdout.strip().splitlines()[-1])
    peak_gb = got["rss"] / (1 if sys.platform == "darwin" else 1024) / 1e9
    # 17 s on an idle M4 Pro CPU, 45 s with other heavy jobs running; peak 2.6 GB
    assert got["seconds"]["total"] < 60 and peak_gb < 4.0, (got, peak_gb)
