"""Beat This! network, front end and real weights (utils/beat_this_model.py, utils/beat_this.py).

Needs torch, einops and rotary-embedding-torch (the ``[beats]`` extra; not on an Intel Mac), else the
whole file is skipped. The tests that run the real weights are marked ``real_models``
(``CUTMASTER_REAL_MODELS=1``, after ``cutmaster-ai models fetch beat-this-final0``; point
``CUTMASTER_MODEL_CACHE`` at the folder that holds them).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from cutmaster_ai.utils import beat_this, model_fetch, model_register
from cutmaster_ai.workflows import beats as wb

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("rotary_embedding_torch")
from cutmaster_ai.utils import beat_this_model as bm  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
SR = 22050
#: Where the real weights are (read before any test points the cache at an empty folder).
REAL_CACHE = os.environ.get("CUTMASTER_MODEL_CACHE")


@pytest.fixture(autouse=True)
def empty_model_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path / "model-cache"))


def reference_log_mel(y):
    """The spectrogram computed with numpy and librosa's filters, one frame at a time."""
    librosa = pytest.importorskip("librosa")
    padded = np.pad(np.asarray(y, dtype="float64"), 512, mode="reflect")
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)  # periodic Hann
    frames = [
        np.abs(np.fft.rfft(padded[i * 441 : i * 441 + 1024] * window)) / 32.0
        for i in range(len(y) // 441 + 1)
    ]
    fb = librosa.filters.mel(
        sr=SR, n_fft=1024, n_mels=128, fmin=30, fmax=11000, htk=False, norm=None
    )
    return np.log1p(1000.0 * (np.array(frames) @ fb.T))


def test_the_front_end_matches_an_independent_numpy_computation():
    pytest.importorskip("librosa")
    rng = np.random.default_rng(7)
    y = (rng.standard_normal(SR * 2) * 0.3).astype("float32")
    y += (0.5 * np.sin(2 * np.pi * 440 * np.arange(len(y)) / SR)).astype("float32")
    mine = bm.log_mel(y).numpy()
    assert mine.shape == (101, 128)
    assert np.abs(mine - reference_log_mel(y)).max() < 2e-3
    # numbers recorded once from beat_this.preprocessing.LogMelSpect (torchaudio 2.11) on this signal
    assert abs(float(mine.mean()) - 6.137983798980713) < 1e-3
    assert abs(float(mine.std()) - 0.9276806116104126) < 1e-3
    for (i, j), want in {
        (0, 0): 5.237,
        (10, 5): 5.6521,
        (20, 40): 5.904,
        (44, 100): 7.2698,
        (70, 127): 7.8542,
    }.items():
        assert abs(float(mine[i, j]) - want) < 2e-3


def test_the_mel_filters_match_librosa_slaney_filters():
    librosa = pytest.importorskip("librosa")
    ref = librosa.filters.mel(
        sr=SR, n_fft=1024, n_mels=128, fmin=30, fmax=11000, htk=False, norm=None
    )
    assert np.abs(bm.mel_filterbank() - ref.T).max() < 1e-5


def test_chunked_prediction_puts_every_frame_back_in_place():
    class Echo(torch.nn.Module):  # a "model" whose output is the first mel column
        def forward(self, x):
            return {"beat": x[:, :, 0], "downbeat": -x[:, :, 0]}

    for frames in (900, 1488, 1490, 4000, 7777):
        spect = torch.randn(frames, 128)
        beat, down = bm.predict(Echo(), spect)
        assert np.allclose(beat, spect[:, 0].numpy()) and np.allclose(down, -spect[:, 0].numpy()), (
            frames
        )


def test_the_network_builds_and_runs_with_the_published_shape():
    model = bm.BeatThis().eval()
    beat, down = bm.predict(model, torch.randn(1600, 128))
    assert beat.shape == down.shape == (1600,) and np.isfinite(beat).all()


def test_a_file_that_is_not_the_pinned_one_is_never_loaded(monkeypatch):
    row = model_register.get_model("beat-this-final0")
    path = model_fetch.weights_path(row)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\0" * 10)
    monkeypatch.setattr(beat_this, "BYTES", 10)
    loaded = []
    monkeypatch.setattr(torch, "load", lambda *a, **k: loaded.append(a))
    with pytest.raises(beat_this.BeatsModelMissing, match="not the pinned"):
        beat_this.load("cpu")
    assert loaded == []


# ---------------------------------------------------------------------------
# The real weights (CUTMASTER_REAL_MODELS=1, after cutmaster-ai models fetch beat-this-final0)
# ---------------------------------------------------------------------------


@pytest.fixture
def real_weights(monkeypatch):
    """Use the weights from the default cache (the autouse fixture pointed it at an empty one)."""
    if REAL_CACHE:
        monkeypatch.setenv("CUTMASTER_MODEL_CACHE", REAL_CACHE)
    else:
        monkeypatch.delenv("CUTMASTER_MODEL_CACHE")
    st = beat_this.status()
    if not st["available"]:
        pytest.skip(st["reason"])


def music_wav(tmp_path, name):
    import soundfile
    from _beats_music import piece

    audio, beat_times, down_times = piece(name)
    path = tmp_path / f"{name}.wav"
    soundfile.write(path, audio, 44100, subtype="PCM_16")
    return path, np.array(beat_times), np.array(down_times)


def f1(found, truth, tol=0.07):
    found, truth = np.asarray(found), np.asarray(truth)
    errs = [
        found[np.argmin(np.abs(found - t))] - t for t in truth if np.abs(found - t).min() <= tol
    ]
    p, r = len(errs) / max(len(found), 1), len(errs) / len(truth)
    return (2 * p * r / (p + r) if errs else 0.0), np.array(errs)


@pytest.mark.real_models
@needs_ffmpeg
@pytest.mark.parametrize("name, per_bar", [("change", 4), ("waltz", 3), ("four", 4)])
def test_real_weights_find_the_beats_bars_and_metre_of_synthetic_music(
    real_weights, tmp_path, name, per_bar
):
    path, beat_truth, down_truth = music_wav(tmp_path, name)
    r = wb.detect_beats(str(path), model="beat_this", units="seconds")
    assert r["model"]["id"] == "beat-this-final0" and r["beats_per_bar"] == per_bar
    score, errs = f1(r["beats_s"], beat_truth)
    assert score >= 0.97 and abs(errs.mean()) < 0.010 and np.median(np.abs(errs)) < 0.010
    assert f1(r["bar_starts_s"], down_truth)[0] >= 0.95
    if name == "change":
        assert min(r["beats_s"]) > 1.9  # nothing in the 2 s quiet intro


@pytest.mark.real_models
@needs_ffmpeg
def test_real_weights_on_fifteen_minutes_stay_fast_and_small(real_weights, tmp_path):
    import soundfile

    path, beat_truth, _ = music_wav(tmp_path, "four")
    audio, rate = soundfile.read(path, dtype="float32")
    long = tmp_path / "long.wav"
    soundfile.write(long, np.tile(audio, 15)[: int(899 * rate)], rate, subtype="PCM_16")
    code = (
        "import resource, time, json, sys;"
        "from cutmaster_ai.workflows import beats as wb;"
        "t=time.perf_counter(); r=wb.detect_beats(sys.argv[1], model='beat_this', units='seconds');"
        "print(json.dumps({'s': time.perf_counter()-t, 'n': len(r['beats_s']),"
        "'rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, str(long)], capture_output=True, text=True, check=True,
        env={**os.environ},
    )  # fmt: skip
    out = json.loads(done.stdout.strip().splitlines()[-1])
    rss_gb = out["rss"] / (1024**3 if sys.platform == "darwin" else 1024**2)
    assert out["s"] < 15 and rss_gb < 3 and out["n"] > 1750 * 0.97


@pytest.mark.real_models
def test_real_weights_match_the_package_front_end_and_activations(real_weights):
    pytest.importorskip("torchaudio")
    beat_this_pkg = pytest.importorskip("beat_this.preprocessing")
    y = np.random.default_rng(3).standard_normal(SR * 5).astype("float32") * 0.2
    ref = beat_this_pkg.LogMelSpect()(torch.tensor(y)).numpy()
    assert np.abs(bm.log_mel(y).numpy() - ref).max() < 1e-4


@pytest.mark.real_models
@needs_ffmpeg
@pytest.mark.parametrize("gain_db", [-30, -40])
def test_real_weights_keep_the_beats_of_a_soft_intro_under_a_loud_section(
    real_weights, tmp_path, gain_db
):
    """A level rule alone took the 28 beats of a soft intro 30 dB under the rest off the result."""
    import soundfile

    path, beat_truth, _ = music_wav(tmp_path, "four")
    audio, rate = soundfile.read(path, dtype="float32")
    audio[: 14 * rate] *= 10 ** (gain_db / 20)
    soft = tmp_path / "soft.wav"
    soundfile.write(soft, audio, rate, subtype="FLOAT")
    r = wb.detect_beats(str(soft), model="beat_this", units="seconds")
    inside = [t for t in r["beats_s"] if t < 14]
    assert len(inside) >= 26 and min(r["beats_s"]) < 1.0  # 28 beats in the first 14 s
    assert f1(r["beats_s"], beat_truth)[0] >= 0.97
