"""D6: the pyannote community-1 local diarizer (offline: a fake pipeline and a fake ``pyannote`` package).

The real weights are gated and were not downloadable where this was built (the Hugging Face account
had not accepted the conditions), so the gated real test is skipped unless
``CUTMASTER_REAL_MODELS=1`` and the snapshot is on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import wave

import pytest

from cutmaster_ai.utils import diarize, model_register


@pytest.fixture(autouse=True)
def _restore_metrics_env(monkeypatch):
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "x")  # put back (or removed) after each test
    monkeypatch.delenv("PYANNOTE_METRICS_ENABLED")


class _Segment:
    def __init__(self, start, end):
        self.start, self.end = start, end


class _Annotation:
    def __init__(self, rows, overlaps=()):
        self.rows = rows
        self._overlaps = overlaps

    def get_overlap(self):
        return [_Segment(a, b) for a, b in self._overlaps]

    def itertracks(self, yield_label=False):
        for i, (a, b, label) in enumerate(self.rows):
            yield _Segment(a, b), i, label


class _Output:
    def __init__(self, rows, overlaps=()):
        self.exclusive_speaker_diarization = _Annotation(rows)
        self.speaker_diarization = _Annotation(rows, overlaps)


def _wav(path, seconds=2.0, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def test_the_register_row_is_an_explicit_gated_cc_by_choice():
    spec = model_register.get_model("pyannote-community-1")
    assert spec.feature == "diarize" and spec.extra == "diarize"
    assert spec.licence == "CC-BY-4.0" and spec.gated
    # the only local diarizer, so the register's default; the tool itself defaults to the transcript
    assert spec.revision == "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
    assert (
        not spec.commercial_use and not spec.default
    )  # not in the permissive set: never a default
    assert "attribution" in spec.licence_note and "gated" in spec.licence_note
    assert "diarize" in model_register.NO_LOCAL_DEFAULT
    assert [m.id for m in model_register.feature_models("diarize")] == ["pyannote-community-1"]


def test_the_turns_are_the_exclusive_diarization_named_s1_s2_in_order_of_appearance(tmp_path):
    rows = [(0.0, 2.0, "SPEAKER_01"), (2.5, 5.0, "SPEAKER_00"), (5.2, 6.0, "SPEAKER_01")]
    seen = {}

    def pipeline(audio, **kw):
        seen["audio"], seen["kw"] = audio, kw
        return _Output(rows)

    turns = diarize.diarize(_wav(tmp_path / "a.wav", 6.0), num_speakers=2, pipeline=pipeline)
    assert [(t["speaker"], t["start_s"], t["end_s"]) for t in turns] == [
        ("S1", 0.0, 2.0),
        ("S2", 2.5, 5.0),
        ("S1", 5.2, 6.0),
    ]
    assert seen["kw"] == {"num_speakers": 2} and seen["audio"]["sample_rate"] == 16000
    assert (
        tuple(seen["audio"]["waveform"].shape)[0] == 1
    )  # mono, as a waveform: no torchcodec needed


def test_the_overlapping_diarization_is_returned_beside_the_exclusive_turns(tmp_path):
    rows = [(0.0, 4.0, "SPEAKER_00"), (3.0, 8.0, "SPEAKER_01")]

    def pipeline(audio, **kw):
        return _Output(rows, overlaps=[(3.0, 4.0)])

    turns, overlaps = diarize.diarize_with_overlaps(
        _wav(tmp_path / "a.wav", 8.0), pipeline=pipeline
    )
    assert len(turns) == 2 and overlaps == [(3.0, 4.0)]


def test_a_missing_runtime_or_weights_is_refused_with_what_to_do(monkeypatch):
    monkeypatch.setattr(diarize, "_runtime_installed", lambda: False)
    with pytest.raises(diarize.DiarizeUnavailable) as err:
        diarize.require()
    assert "cutmaster-ai[diarize]" in err.value.remediation
    monkeypatch.setattr(diarize, "_runtime_installed", lambda: True)
    monkeypatch.setattr(diarize, "snapshot_dir", lambda: None)
    with pytest.raises(diarize.DiarizeUnavailable) as err:
        diarize.require()
    text = err.value.remediation
    assert "accept the terms" in text and "cutmaster-ai models fetch pyannote-community-1" in text
    assert "hf_" not in text  # no token is named or read


def test_status_reads_no_network_and_says_what_is_missing(monkeypatch):
    monkeypatch.setattr(diarize, "snapshot_dir", lambda: None)
    st = diarize.status()
    assert st["licence"] == "CC-BY-4.0" and st["gated"] and st["weights_fetched"] is False
    assert st["fetch"] == "cutmaster-ai models fetch pyannote-community-1"
    assert "attribution" in st["licence_note"]


GOOD_CONFIG = """\
version: 4.0.0
pipeline:
  name: pyannote.audio.pipelines.SpeakerDiarization
  params:
    clustering: VBxClustering
    segmentation: $model/segmentation
    embedding: $model/embedding
    plda: $model/plda
    segmentation_batch_size: 32
"""


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _snapshot(tmp_path, monkeypatch, *, config=GOOD_CONFIG, tamper=None):
    """A folder of fake files, with the pins pointed at what they are."""
    pins = {}
    for rel in diarize.WEIGHT_SHA256:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"fake {rel}".encode())
        pins[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "config.yaml").write_text(config)
    monkeypatch.setattr(diarize, "WEIGHT_SHA256", pins)
    monkeypatch.setattr(diarize, "CONFIG_GIT_BLOB", _git_blob(config.encode()))
    if tamper:
        (tmp_path / tamper).write_bytes(b"changed")


def test_the_pinned_files_are_checked_before_anything_is_loaded(tmp_path, monkeypatch):
    _snapshot(tmp_path, monkeypatch)
    diarize.verify_weights(tmp_path)  # passes
    bad = tmp_path / "t"
    bad.mkdir()
    _snapshot(bad, monkeypatch, tamper="segmentation/pytorch_model.bin")
    with pytest.raises(diarize.DiarizeUnavailable, match="not the file pinned"):
        diarize.verify_weights(bad)
    (bad / "plda" / "plda.npz").unlink()
    with pytest.raises(diarize.DiarizeUnavailable):
        diarize.verify_weights(bad)


def test_the_config_is_pinned_and_may_only_name_the_pipeline_and_the_pinned_folders(
    tmp_path, monkeypatch
):
    other_pipeline = GOOD_CONFIG.replace("SpeakerDiarization", "SomethingElse")
    outside = GOOD_CONFIG.replace("$model/embedding", "someone/else-embedding")
    absolute = GOOD_CONFIG.replace("$model/plda", "/etc/passwd")
    for n, (config, why) in enumerate(
        ((other_pipeline, "names the pipeline"), (outside, "points to"), (absolute, "points to"))
    ):
        folder = tmp_path / str(n)
        folder.mkdir()
        _snapshot(folder, monkeypatch, config=config)  # the blob id is the fake's: the shape check
        with pytest.raises(diarize.DiarizeUnavailable, match=why):
            diarize.verify_weights(folder)
    # a config that is not the pinned bytes is refused first, whatever it says
    folder = tmp_path / "edited"
    folder.mkdir()
    _snapshot(folder, monkeypatch)
    (folder / "config.yaml").write_text(GOOD_CONFIG + "extra: 1\n")
    with pytest.raises(diarize.DiarizeUnavailable, match="config.yaml is not the file pinned"):
        diarize.verify_weights(folder)
    (folder / "config.yaml").unlink()
    with pytest.raises(diarize.DiarizeUnavailable, match="config.yaml is missing"):
        diarize.verify_weights(folder)


def test_the_real_pins_are_the_hubs_for_the_pinned_commit():
    # recorded from the Hub's file metadata at 3533c8cf (LFS sha256, and the git blob id of config.yaml)
    assert diarize.WEIGHT_SHA256["segmentation/pytorch_model.bin"].startswith("7ad24338")
    assert all(len(v) == 64 for v in diarize.WEIGHT_SHA256.values())
    assert diarize.CONFIG_GIT_BLOB.startswith("4022db43") and len(diarize.CONFIG_GIT_BLOB) == 40


def test_status_says_fetched_only_when_every_pinned_file_is_there(tmp_path, monkeypatch):
    _snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(diarize, "_raw_snapshot", lambda: tmp_path)
    assert diarize.status()["weights_fetched"] is True
    (tmp_path / "embedding" / "pytorch_model.bin").unlink()
    assert diarize.status()["weights_fetched"] is False


FAKE_PYANNOTE = """\
import os
import huggingface_hub.constants as C
IMPORT_ENV = (os.environ.get("PYANNOTE_METRICS_ENABLED"), C.HF_HUB_OFFLINE)

class Pipeline:
    loaded = None
    @classmethod
    def from_pretrained(cls, path):
        cls.loaded = (path, C.HF_HUB_OFFLINE)
        return cls()
    def to(self, device):
        return self
"""


def _fake_pyannote(root):
    pkg = root / "pyannote" / "audio"
    (pkg / "telemetry").mkdir(parents=True)
    (root / "pyannote" / "__init__.py").write_text("")
    (pkg / "telemetry" / "__init__.py").write_text(
        "import os\ncalls = []\n"
        "def set_telemetry_metrics(enabled, save_choice_as_default=False):\n"
        "    calls.append((enabled, save_choice_as_default, os.environ['PYANNOTE_METRICS_ENABLED']))\n"
    )
    (pkg / "__init__.py").write_text(FAKE_PYANNOTE)


def test_pyannote_is_imported_with_metrics_off_and_the_hub_switched_offline(tmp_path):
    """A fake ``pyannote.audio`` records the state it is imported and loaded in (a subprocess).

    ``HF_HUB_OFFLINE`` from the environment only counts when ``huggingface_hub`` is first imported,
    so the switch is the ``huggingface_hub.constants`` flag, put back afterwards; the environment's
    own ``HF_HUB_OFFLINE`` is not touched.
    """
    _fake_pyannote(tmp_path)
    script = textwrap.dedent(
        f"""
        import json, os, sys
        sys.path.insert(0, {str(tmp_path)!r})
        import huggingface_hub.constants as C        # imported BEFORE our code, as in a real server
        from cutmaster_ai.utils import diarize
        assert "pyannote" not in sys.modules          # nothing imported by importing our module
        diarize.require = lambda: {str(tmp_path)!r}
        diarize.verify_weights = lambda folder: None
        before = C.HF_HUB_OFFLINE
        diarize.load_pipeline()
        import pyannote.audio as pa
        from pyannote.audio.telemetry import calls
        print(json.dumps({{
            "before": before, "at_import": pa.IMPORT_ENV, "loaded": pa.Pipeline.loaded,
            "calls": calls, "after": C.HF_HUB_OFFLINE,
            "env": [os.environ.get("PYANNOTE_METRICS_ENABLED"), os.environ.get("HF_HUB_OFFLINE")],
        }}))
        """
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYANNOTE_METRICS_ENABLED", "HF_HUB_OFFLINE")
    }
    out = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, env=env, check=True
    )
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["before"] is False  # a normal online process
    assert got["at_import"] == [
        "0",
        True,
    ]  # metrics off and the Hub offline BEFORE pyannote is imported
    assert got["loaded"] == [str(tmp_path), True]
    assert got["calls"] == [
        [False, False, "0"]
    ]  # switched off, and the choice not saved as a default
    assert got["after"] is False  # the flag is put back
    assert got["env"] == [
        "0",
        None,
    ]  # metrics stay off; the environment's HF_HUB_OFFLINE is untouched


def test_loading_and_running_open_no_socket(tmp_path, monkeypatch):
    """The pipeline loads and runs with every way of reaching the network blocked."""
    import socket
    import types

    calls = {"net": 0}

    def blocked(*a, **k):
        calls["net"] += 1
        raise OSError("network is blocked in this test")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def to(self, device):
            return self

        def __call__(self, audio, **kw):
            return _Output([(0.0, 1.0, "A")])

    pa = types.ModuleType("pyannote.audio")
    pa.Pipeline = Pipeline
    tel = types.ModuleType("pyannote.audio.telemetry")
    tel.set_telemetry_metrics = lambda *a, **k: None
    for name, mod in (
        ("pyannote", types.ModuleType("pyannote")),
        ("pyannote.audio", pa),
        ("pyannote.audio.telemetry", tel),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(diarize, "require", lambda: tmp_path)
    monkeypatch.setattr(diarize, "verify_weights", lambda folder: None)
    turns = diarize.diarize(_wav(tmp_path / "a.wav", 1.0), device="cpu")
    assert turns == [{"start_s": 0.0, "end_s": 1.0, "speaker": "S1"}]
    assert calls["net"] == 0


def test_the_environment_is_not_mutated_around_a_run(tmp_path, monkeypatch):
    """Other jobs read ``os.environ`` while a diarization runs: only metrics-off is ever written."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    snapshot = dict(os.environ)
    with diarize._offline_and_quiet():
        during = dict(os.environ)
    assert {(k, v) for k, v in during.items() if snapshot.get(k) != v} <= {
        ("PYANNOTE_METRICS_ENABLED", "0")
    }
    assert "HF_HUB_OFFLINE" not in during


def test_the_switch_with_a_local_diarizer_runs_in_a_job_and_reports_the_licence(
    tmp_path, monkeypatch
):
    from cutmaster_ai.utils import jobs
    from cutmaster_ai.workflows import speaker_switch as ss

    monkeypatch.setattr(diarize, "require", lambda: tmp_path)
    started = {}

    def fake_start(name, fn, *args):
        started["name"], started["fn"], started["args"] = name, fn, args
        return "job123"

    monkeypatch.setattr(jobs, "start_job", fake_start)
    out = json.loads(ss.cutmaster_speaker_switch(model="pyannote-community-1", run_id=""))
    assert out["job_id"] == "job123" and started["name"] == "speaker_switch"
    assert out["licence"] == "CC-BY-4.0" and "attribution" in out["licence_note"]
    assert started["args"][0]["model"] == "pyannote-community-1"


def test_the_job_body_runs_the_same_switch_with_the_local_turns(tmp_path, monkeypatch):
    from cutmaster_ai import addressing
    from cutmaster_ai.cutmaster.media import ffmpeg_audio

    monkeypatch.setattr(diarize, "require", lambda: tmp_path)
    tl = object()
    monkeypatch.setattr(
        "cutmaster_ai.resolve._boilerplate",
        lambda: (None, type("P", (), {"GetCurrentTimeline": lambda self: tl})(), None),
    )
    monkeypatch.setattr(addressing, "resolve_timeline", lambda p, ref: tl)
    monkeypatch.setattr(ffmpeg_audio, "read_audio_sources", lambda t, n: (n, ["seg"], []))
    monkeypatch.setattr(ffmpeg_audio, "write_segments_wav", lambda *a: {"duration_s": 1.0})
    monkeypatch.setattr(
        diarize,
        "diarize_with_overlaps",
        lambda wav: ([{"start_s": 0.0, "end_s": 2.0, "speaker": "S1"}], [(1.0, 1.8)]),
    )
    got = {}

    def switch(**kw):
        got.update(kw)
        return {"ok": True, **kw["extra"]}

    params = {"timeline": "", "audio_track": 1, "model": "pyannote-community-1", "dry_run": True}
    out = diarize.run_switch_job(params, switch)
    assert out["licence"] == "CC-BY-4.0" and "attribution" in out["licence_note"]
    assert got["turns"][0]["speaker"] == "S1" and got["speakers"] == ["S1"]
    assert got["overlaps"] == [(1.0, 1.8)]  # where it heard two at once reaches the planner
    assert "model" not in got and got["dry_run"] is True


@pytest.mark.skipif(
    os.environ.get("CUTMASTER_REAL_MODELS") != "1" or diarize.snapshot_dir() is None,
    reason="needs CUTMASTER_REAL_MODELS=1, pyannote.audio and the fetched (gated) weights",
)
def test_real_two_voices_get_turns_within_half_a_second(tmp_path):  # pragma: no cover - gated
    import shutil

    if shutil.which("say") is None:
        pytest.skip("macOS `say` builds the dialogue")
    rate, cursor, truth, chunks = 16000, 1.0, [], []
    for voice, who, text in (
        ("Samantha", "S1", "Welcome back to the show everyone, today we are building a workshop."),
        (
            "Daniel",
            "S2",
            "Thanks for having me, it is great to be here and I have looked forward to it.",
        ),
        ("Samantha", "S1", "Let us start with the basics, what is the first tool you would buy?"),
        (
            "Daniel",
            "S2",
            "Honestly a good workbench, because everything else depends on a solid surface.",
        ),
    ):
        line = tmp_path / f"{who}.wav"
        subprocess.run(
            ["say", "-v", voice, "-o", str(line), "--data-format=LEI16@16000", text], check=True
        )
        with wave.open(str(line)) as w:
            pcm = w.readframes(w.getnframes())
        secs = len(pcm) / 2 / rate
        chunks.append((cursor, pcm))
        truth.append((who, cursor, cursor + secs))
        cursor += secs + 0.8
    total = bytearray(int((cursor + 1) * rate) * 2)
    for at, pcm in chunks:
        o = int(at * rate) * 2
        total[o : o + len(pcm)] = pcm
    wav = tmp_path / "d.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(total))
    turns = diarize.diarize(wav)
    assert [t["speaker"] for t in turns] == [t[0] for t in truth]
    for got, want in zip(turns, truth, strict=True):
        assert abs(got["start_s"] - want[1]) <= 0.5


def test_a_partial_snapshot_is_not_fetched_and_shows_the_gated_steps(tmp_path, monkeypatch):
    """An earlier 403 leaves a folder holding only README.md: that is not 'fetched'."""
    (tmp_path / "README.md").write_text("card")
    monkeypatch.setattr(diarize, "_raw_snapshot", lambda: tmp_path)
    monkeypatch.setattr(diarize, "_runtime_installed", lambda: True)
    assert diarize.snapshot_dir() is None
    st = diarize.status()
    assert st["weights_fetched"] is False and st["weights_dir"] is None and st["partial"] is True
    assert "config.yaml" in st["missing_files"]
    with pytest.raises(diarize.DiarizeUnavailable) as err:
        diarize.require()
    assert "incomplete" in str(err.value)
    assert "accept the terms" in err.value.remediation and "hf auth login" in err.value.remediation
    assert "cutmaster-ai models fetch pyannote-community-1" in err.value.remediation


def test_the_register_row_lists_every_file_the_loader_needs():
    spec = model_register.get_model("pyannote-community-1")
    assert set(spec.required_files) == {"config.yaml", *diarize.WEIGHT_SHA256}


def test_fetch_does_not_call_a_partial_snapshot_already_downloaded(tmp_path, monkeypatch):
    from cutmaster_ai.utils import model_fetch

    spec = model_register.get_model("pyannote-community-1")
    monkeypatch.setattr(model_fetch, "missing_files", lambda s: ["config.yaml"])
    import huggingface_hub

    calls = []

    def snapshot_download(repo, **kw):
        calls.append(kw.get("local_files_only"))
        if kw.get("local_files_only"):
            return str(tmp_path)
        raise OSError("403 Client Error: gated")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(model_fetch.ModelFetchError, match="gated model"):
        model_fetch.fetch_hf(spec)
    assert calls == [True, None]  # looked locally, saw it was partial, tried the download
