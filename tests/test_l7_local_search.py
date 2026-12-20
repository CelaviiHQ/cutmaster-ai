"""L7-O-016 and L7-O-017: local visual index, content search and near-duplicate takes, offline.

No torch and no weights: the embedder and captioner are replaced by fakes that read a frame's
mean colour (an image) or a colour word (a text) into one 3-vector, so a "red" query finds the red
clips. Frame sampling, the cache, the job and the contact sheets run against real ffmpeg and real
synthetic clips.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
import pytest
from _l2_fakes import FClip, FFolder, FPool
from fastmcp.exceptions import ToolError
from PIL import Image

from cutmaster_ai.tools import media_pool as mpt
from cutmaster_ai.utils import jobs
from cutmaster_ai.utils import visual_index as vi
from cutmaster_ai.utils.machine import MachineProfile
from cutmaster_ai.workflows import local_search as ls

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
)

LIGHT = MachineProfile(
    device="cpu",
    ram_total_gb=8.0,
    gpu_memory_gb=None,
    gpu_name=None,
    os="linux",
    arch="x86_64",
    chip="",
)
STANDARD = MachineProfile(
    device="mps",
    ram_total_gb=16.0,
    gpu_memory_gb=None,
    gpu_name=None,
    os="macos",
    arch="arm64",
    chip="Apple M1",
    extras={"search": True},
)

WORDS = {"red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0)}


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


class FakeEmbedder:
    """Image -> its mean colour; text -> the colour word it contains. Counts what it was asked."""

    instances: list = []

    on_embed = None  # a hook a test sets to act in the middle of an index run
    calibrated = True

    def __init__(self, model, device, fail_on=(), local_only=False, text_only=False):
        self.model_name, self.device, self.fail_on = model, device, fail_on
        self.local_only, self.closed, self.text_only = local_only, False, text_only
        if vi.embed_family(vi.embed_model_id(model)) == "gemma":
            self.calibrated = False  # EmbeddingGemma 2 has a cosine only
        self.logit_scale, self.logit_bias = 40.0, -30.0
        self.images_seen = 0
        FakeEmbedder.instances.append(self)

    def embed_images(self, paths):
        assert not self.closed, "the embedder was closed while an index run was using it"
        if FakeEmbedder.on_embed is not None:
            hook, FakeEmbedder.on_embed = FakeEmbedder.on_embed, None
            hook()
        if self.device in self.fail_on:
            raise RuntimeError(f"{self.device} op not implemented")
        out = []
        for p in paths:
            with Image.open(p) as im:
                mean = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            out.append(_unit(mean))
            self.images_seen += 1
        return np.stack(out)

    def embed_text(self, queries):
        out = []
        for q in queries:
            word = next((w for w in WORDS if w in q.lower()), None)
            out.append(_unit(WORDS[word] if word else (1.0, 1.0, 1.0)))
        return np.stack(out)

    def probability(self, cosine):
        if not self.calibrated:
            return None
        return 1.0 / (1.0 + np.exp(-(self.logit_scale * np.asarray(cosine) + self.logit_bias)))

    def close(self):
        self.closed = True


class FakeCaptioner:
    instances: list = []

    def __init__(self, model, device):
        self.model_name, self.device, self.seen = model, device, 0
        FakeCaptioner.instances.append(self)

    def caption(self, paths):
        self.seen += len(paths)
        out = []
        for p in paths:
            with Image.open(p) as im:
                r, g, b = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            out.append("a red picture" if r > max(g, b) else "a green or blue picture")
        return out

    def close(self):
        pass


@pytest.fixture
def local(monkeypatch, tmp_path):
    FakeEmbedder.instances, FakeCaptioner.instances = [], []
    FakeEmbedder.on_embed, FakeEmbedder.calibrated = None, True
    monkeypatch.setenv("CUTMASTER_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # nothing in the offline suite may download weights
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    vi.release()
    monkeypatch.setattr(
        vi,
        "load_embedder",
        lambda model, device, local_only=False, text_only=False: FakeEmbedder(
            model, device, local_only=local_only, text_only=text_only
        ),
    )
    monkeypatch.setattr(vi, "load_captioner", lambda model, device: FakeCaptioner(model, device))
    monkeypatch.setattr(
        vi, "pick_device", lambda request="auto": "cpu" if request == "auto" else request
    )
    monkeypatch.setattr(vi, "status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(ls, "_profile", lambda: LIGHT)  # model="auto" must not depend on this Mac
    jobs.clear_jobs()
    yield tmp_path
    vi.release()


def colour_clip(path, colour, seconds=3.0, size="160x90", rate=24):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={colour}:s={size}:r={rate}:d={seconds}",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return str(path)


@pytest.fixture
def clips(local):
    d = local / "media"
    d.mkdir()
    return {
        "red1": colour_clip(d / "red1.mp4", "0xe02020"),
        "red2": colour_clip(d / "red2.mp4", "0xe82424", seconds=2.0),
        "green": colour_clip(d / "green.mp4", "0x20c040"),
        "blue": colour_clip(d / "blue.mp4", "0x2030e0", seconds=9.0),
    }


def wait_for(job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        snap = jobs.job_status(job_id)
        if snap["state"] != "running":
            return snap
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def items_of(clips):
    return [{"path": p, "name": n} for n, p in clips.items()]


# ---------------------------------------------------------------------------
# Models and licences
# ---------------------------------------------------------------------------


def test_default_models_are_permissive_and_named():
    assert vi.embed_model_id("") == "google/siglip2-base-patch16-224"
    assert vi.embed_model_id("large") == "google/siglip2-so400m-patch14-384"
    assert vi.caption_model_id("base") == "florence-community/Florence-2-base-ft"
    assert vi.licence_of(vi.embed_model_id("base")) == "Apache-2.0"
    assert vi.licence_of(vi.caption_model_id("base")) == "MIT"
    assert vi.licence_note(vi.embed_model_id("base")) is None


def test_any_hugging_face_id_is_accepted_and_its_licence_flagged_unknown():
    assert vi.embed_model_id("someorg/some-siglip") == "someorg/some-siglip"
    assert vi.licence_of("someorg/some-siglip").startswith("unknown")
    assert "check its licence" in vi.licence_note("someorg/some-siglip")


def test_a_bad_model_name_is_refused():
    from cutmaster_ai.errors import InvalidAddress

    with pytest.raises(InvalidAddress):
        vi.embed_model_id("huge")
    with pytest.raises(InvalidAddress):
        vi.caption_model_id("-x/evil")


def test_missing_dependencies_name_the_extra(monkeypatch):
    monkeypatch.setattr(vi, "status", lambda: {"available": False, "missing": ["torch"]})
    err = vi.VisualIndexUnavailable("missing: torch")
    assert "pip install 'cutmaster-ai[search]'" in err.remediation
    with pytest.raises(vi.VisualIndexUnavailable):
        ls.index_clips()


# ---------------------------------------------------------------------------
# Frame planning
# ---------------------------------------------------------------------------


def test_auto_frame_count_is_one_per_four_seconds_within_bounds():
    assert len(vi.plan_times(2.0)) == 3
    assert len(vi.plan_times(20.0)) == 5
    assert len(vi.plan_times(3600.0)) == 24
    assert len(vi.plan_times(20.0, frames_per_clip=7)) == 7


def test_frames_are_slice_middles_and_a_still_gets_one():
    times = vi.plan_times(8.0, frames_per_clip=4)
    assert times == [1.0, 3.0, 5.0, 7.0]
    assert vi.plan_times(0.0) == [0.0]
    assert vi.plan_times(0.05, fps=24.0) == [0.025]  # fewer frames than slices: one


# ---------------------------------------------------------------------------
# Indexing and the cache
# ---------------------------------------------------------------------------


def test_index_writes_entries_and_frames(local, clips):
    rep = vi.index_files(items_of(clips))
    assert rep["counts"] == {"indexed": 4, "cached": 0, "skipped": 0, "failed": 0}
    assert rep["licence"] == "Apache-2.0" and rep["caption_model"] is None
    entry = vi.lookup(clips["blue"], vi.embed_model_id("base"))
    assert len(entry.times) == 3 and entry.emb.shape == (3, 3)  # 9 s -> 3 frames
    assert os.path.isfile(entry.frame_path(0)) and entry.frame_path(0).endswith(".jpg")
    assert np.allclose(np.linalg.norm(entry.emb, axis=1), 1.0, atol=1e-5)
    assert vi.active_model() == vi.embed_model_id("base")


def test_a_second_run_does_nothing_and_a_changed_file_is_redone(local, clips):
    vi.index_files(items_of(clips))
    seen = FakeEmbedder.instances[-1].images_seen
    rep = vi.index_files(items_of(clips))
    assert rep["counts"]["cached"] == 4 and rep["counts"]["indexed"] == 0
    assert sum(e.images_seen for e in FakeEmbedder.instances) == seen  # no frame embedded again
    st = os.stat(clips["green"])
    os.utime(clips["green"], ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    rep = vi.index_files(items_of(clips))
    assert rep["counts"] == {"indexed": 1, "cached": 3, "skipped": 0, "failed": 0}
    assert [r["name"] for r in rep["clips"] if r["status"] == "indexed"] == ["green"]


def test_a_different_frame_count_reindexes_and_zero_accepts_what_exists(local, clips):
    vi.index_files(items_of(clips))
    assert vi.index_files(items_of(clips), frames_per_clip=0)["counts"]["cached"] == 4
    rep = vi.index_files(items_of(clips), frames_per_clip=5)
    assert rep["counts"]["indexed"] == 4
    assert len(vi.lookup(clips["red1"], vi.embed_model_id("base")).times) == 5


def test_offline_and_non_video_files_are_skipped_with_a_reason(local, clips):
    wav = local / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", str(wav)], check=True
    )
    rep = vi.index_files(
        [
            {"path": clips["red1"], "name": "red1"},
            {"path": str(local / "gone.mov"), "name": "gone"},
            {"path": str(wav), "name": "tone"},
        ]
    )
    by = {r["name"]: r for r in rep["clips"]}
    assert by["red1"]["status"] == "indexed"
    assert by["gone"]["status"] == "skipped" and "offline" in by["gone"]["reason"]
    assert by["tone"]["status"] == "skipped" and "video" in by["tone"]["reason"]


def test_one_unreadable_file_does_not_stop_the_run(local, clips):
    bad = local / "junk.mp4"
    bad.write_bytes(b"not a video at all")
    rep = vi.index_files([{"path": str(bad)}, {"path": clips["red1"], "name": "red1"}])
    assert rep["counts"]["indexed"] == 1
    assert rep["counts"]["skipped"] + rep["counts"]["failed"] == 1


def test_captions_are_added_later_without_embedding_again(local, clips):
    vi.index_files(items_of(clips))
    seen = sum(e.images_seen for e in FakeEmbedder.instances)
    rep = vi.index_files(items_of(clips), caption=True)
    assert rep["counts"]["indexed"] == 4 and rep["caption_licence"] == "MIT"
    assert sum(e.images_seen for e in FakeEmbedder.instances) == seen
    entry = vi.lookup(clips["red1"], vi.embed_model_id("base"))
    assert entry.caption(0) == "a red picture"
    assert vi.index_files(items_of(clips), caption=True)["counts"]["cached"] == 4


def test_an_mps_failure_is_repeated_on_cpu_and_says_so(local, clips, monkeypatch):
    monkeypatch.setattr(
        vi, "pick_device", lambda request="auto": "mps" if request == "auto" else request
    )
    monkeypatch.setattr(
        vi,
        "load_embedder",
        lambda model, device, local_only=False: FakeEmbedder(model, device, fail_on=("mps",)),
    )
    rep = vi.index_files([{"path": clips["red1"], "name": "red1"}])
    assert rep["counts"]["indexed"] == 1 and rep["device"] == "cpu"
    assert any("mps failed" in n for n in rep["notes"])


# ---------------------------------------------------------------------------
# Search and duplicates (engine)
# ---------------------------------------------------------------------------


def entries_of(clips):
    model = vi.embed_model_id("base")
    return [vi.lookup(p, model) for p in clips.values()]


def test_search_ranks_the_matching_clip_first_with_frame_and_caption(local, clips):
    vi.index_files(items_of(clips), caption=True)
    emb = vi.get_embedder("base")
    rows = vi.search_entries("a red wall", entries_of(clips), emb)
    assert [os.path.basename(r["path"]) for r in rows[:2]] == ["red1.mp4", "red2.mp4"] or [
        os.path.basename(r["path"]) for r in rows[:2]
    ] == ["red2.mp4", "red1.mp4"]
    top = rows[0]
    assert top["score"] > 0.9 and rows[-1]["score"] < 0.1
    assert os.path.isfile(top["frame_path"]) and top["caption"] == "a red picture"
    assert 0 < top["frame_time"] < 3 and top["frame"] == round(top["frame_time"] * 24)
    green = vi.search_entries("green", entries_of(clips), emb)[0]
    assert os.path.basename(green["path"]) == "green.mp4"


def test_an_empty_query_is_refused(local, clips):
    from cutmaster_ai.errors import InvalidAddress

    vi.index_files(items_of(clips))
    with pytest.raises(InvalidAddress):
        vi.search_entries("  ", entries_of(clips), vi.get_embedder("base"))


def test_near_identical_clips_group_and_different_ones_do_not(local, clips):
    vi.index_files(items_of(clips))
    entries = entries_of(clips)
    groups = vi.duplicate_groups(entries, 0.95)
    assert len(groups) == 1
    names = {os.path.basename(entries[i].path) for i in groups[0]["indices"]}
    assert names == {"red1.mp4", "red2.mp4"}
    assert groups[0]["min_score"] >= 0.95
    from cutmaster_ai.errors import InvalidAddress

    with pytest.raises(InvalidAddress):
        vi.duplicate_groups(entries, 0.0)


def test_similarity_is_symmetric_with_ones_on_the_diagonal(local, clips):
    vi.index_files(items_of(clips))
    sim = vi.clip_similarity(entries_of(clips))
    assert np.allclose(sim, sim.T) and np.allclose(np.diag(sim), 1.0, atol=1e-5)


def test_group_sheet_is_a_jpeg_with_a_row_per_clip(local, clips):
    vi.index_files(items_of(clips))
    entries = entries_of(clips)[:2]
    out = vi.group_sheet(entries, ["red1", "red2"], str(local / "sheets" / "g.jpg"))
    with Image.open(out["path"]) as im:
        assert im.format == "JPEG" and im.width >= 3 * 200
    assert [r["label"] for r in out["rows"]] == ["red1", "red2"]


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------


@pytest.fixture
def pool(local, clips, monkeypatch):
    root = FFolder("Master", uid="root")
    day1 = root.add(FFolder("Day1", uid="f-day1"))
    for name, path in clips.items():
        day1.put(FClip(f"c-{name}", f"{name}.mp4", path, "Video"))
    day1.put(FClip("c-red1-again", "red1_copy.mp4", clips["red1"], "Video"))  # same file twice
    root.put(FClip("c-tone", "tone.wav", "/nowhere/tone.wav", "Audio"))
    root.put(FClip("c-offline", "offline.mov", str(local / "offline.mov"), "Video"))
    p = FPool(root)
    monkeypatch.setattr(mpt, "_boilerplate", lambda: (object(), object(), p))
    monkeypatch.setattr(ls, "_boilerplate", lambda: (object(), object(), p))
    monkeypatch.setattr(mpt, "resolve_safe_dir_ex", lambda d: (d, None))
    return p


def err(fn, *a, **k) -> str:
    with pytest.raises(ToolError) as exc:
        fn(*a, **k)
    return str(exc.value)


def run_index(**kw):
    started = json.loads(ls.cutmaster_index_clips(**kw))
    assert started["state"] == "running" and started["poll"] == "cutmaster_job_status"
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap
    return started, snap["result"]


def test_index_clips_job_reads_the_pool_once_and_indexes_each_file_once(pool):
    started, result = run_index()
    assert started["clips"] == 5  # four files + the offline one; the copy and the wav are not extra
    assert started["licence"] == "Apache-2.0"
    assert result["counts"] == {"indexed": 4, "cached": 0, "skipped": 1, "failed": 0}
    assert (
        result["model"] == "google/siglip2-base-patch16-224" and result["licence"] == "Apache-2.0"
    )
    offline = next(r for r in result["clips"] if r["status"] == "skipped")
    assert offline["name"] == "offline.mov" and offline["unique_id"] == "c-offline"
    assert result["seconds_per_clip"] is not None
    assert result["search_with"] == {"tool": "cutmaster_search_clips", "content": True}


def test_index_clips_with_captions_reports_both_licences(pool):
    started, result = run_index(caption=True)
    assert started["caption_licence"] == "MIT" and result["caption_licence"] == "MIT"


def test_index_clips_scope_and_bad_arguments(pool):
    assert "INVALID_ADDRESS" in err(ls.cutmaster_index_clips, model="nope")
    assert "INVALID_ADDRESS" in err(ls.cutmaster_index_clips, frames_per_clip=-1)
    started = json.loads(ls.cutmaster_index_clips(bin_path="Day1"))
    assert started["clips"] == 4
    wait_for(started["job_id"])


def test_content_search_through_search_clips(pool):
    run_index(caption=True)
    out = json.loads(mpt.cutmaster_search_clips("something red", content=True, limit=3))
    assert out["mode"] == "content" and out["licence"] == "Apache-2.0"
    assert out["indexed"] == 5 and out["unindexed"] == 0 and out["offline"] == 1  # offline apart
    top = out["matches"][0]
    assert top["name"] in ("red1.mp4", "red2.mp4", "red1_copy.mp4")
    assert top["score"] > 0.9 and os.path.isfile(top["frame_path"])
    assert top["caption"] == "a red picture" and top["bin_path"] == "Master/Day1"
    assert {"unique_id", "file_path", "frame_time", "frame"} <= set(top)
    assert len(out["matches"]) == 3 and out["truncated"] is True and out["total"] == 5
    blue = json.loads(mpt.cutmaster_search_clips("blue", content=True, limit=1))["matches"][0]
    assert blue["unique_id"] == "c-blue"


def test_content_search_respects_the_bin(pool):
    run_index()
    out = json.loads(mpt.cutmaster_search_clips("red", content=True, bin_path="Day1"))
    assert out["indexed"] == 5 and all(m["bin_path"] == "Master/Day1" for m in out["matches"])


def test_name_search_is_unchanged_by_the_new_argument(pool):
    out = json.loads(mpt.cutmaster_search_clips("red"))
    assert out["total"] == 3 and "mode" not in out and "score" not in out["matches"][0]
    assert set(out["matches"][0]) == {"name", "unique_id", "bin_path", "file_path"}


def test_content_search_before_any_index_says_what_to_run(pool):
    text = err(mpt.cutmaster_search_clips, "red", content=True)
    assert text.startswith("INDEX_NOT_BUILT") and "cutmaster_index_clips" in text


def test_content_search_with_nothing_indexed_in_scope(pool, clips):
    vi.index_files([{"path": clips["red1"]}])  # indexed elsewhere, not these clips: stale path
    os.remove(clips["red1"])
    text = err(mpt.cutmaster_search_clips, "red", content=True, bin_path="Day1")
    assert text.startswith("INDEX_NOT_BUILT")


def test_find_duplicate_takes_groups_writes_a_sheet_and_changes_nothing(pool, local):
    run_index()
    out = json.loads(
        ls.cutmaster_find_duplicate_takes(output_dir=str(local / "dups"), threshold=0.95)
    )
    assert out["groups_found"] == 1 and out["clips_compared"] == 4
    assert out["unindexed"] == 0 and out["offline"] == 1
    g = out["groups"][0]
    assert {c["name"] for c in g["clips"]} == {"red1.mp4", "red2.mp4"}
    assert g["min_score"] >= 0.95 and g["pairs"][0]["score"] >= 0.95
    assert {g["pairs"][0]["a"], g["pairs"][0]["b"]} == {"c-red1", "c-red2"}
    assert os.path.isfile(g["contact_sheet"]) and g["contact_sheet"].startswith(str(local / "dups"))
    assert out["tag_with"]["tool"] == "cutmaster_set_clip_color"
    assert out["licence"] == "Apache-2.0"
    for clip in pool.root.clips + pool.root.subs[0].clips:  # nothing was written to Resolve
        assert clip.color == "" and not clip.calls and clip.metadata == {}


def test_find_duplicate_takes_threshold_and_errors(pool, local):
    assert "INDEX_NOT_BUILT" in err(ls.cutmaster_find_duplicate_takes)
    run_index()
    assert "INVALID_ADDRESS" in err(ls.cutmaster_find_duplicate_takes, threshold=1.5)
    assert "INVALID_ADDRESS" in err(ls.cutmaster_find_duplicate_takes, max_groups=0)
    loose = json.loads(
        ls.cutmaster_find_duplicate_takes(output_dir=str(local / "dups"), threshold=0.2)
    )
    assert loose["groups_found"] >= 1 and len(loose["groups"][0]["clips"]) >= 2


def test_the_new_tools_are_classified():
    from cutmaster_ai.safety import classes

    assert classes.class_of("cutmaster_find_duplicate_takes") == classes.READ
    assert classes.class_of("cutmaster_index_clips") == classes.WRITE
    assert classes.class_of("cutmaster_search_clips") == classes.READ


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_an_index_run_owns_its_embedder_and_a_search_cannot_close_it(local, clips):
    """A search with another model, in the middle of a run, must not close the run's model."""
    searched = []

    def search_with_another_model():
        other = vi.get_embedder("large")  # the shared search cache, a different model
        other.embed_text(["red"])
        searched.append(other)

    FakeEmbedder.on_embed = search_with_another_model
    rep = vi.index_files(items_of(clips))
    assert rep["counts"]["indexed"] == 4 and searched  # the FakeEmbedder asserts if used closed
    job_models = [e for e in FakeEmbedder.instances if not e.local_only]
    assert len(job_models) == 1 and job_models[0].closed  # closed by the run itself, when done
    assert all(e.local_only for e in FakeEmbedder.instances if e is searched[0])


def test_a_search_loads_from_the_local_cache_only(local, clips):
    vi.index_files(items_of(clips))
    vi.release()
    FakeEmbedder.instances.clear()
    vi.get_embedder("base")
    assert [e.local_only for e in FakeEmbedder.instances] == [True]
    assert "cutmaster_index_clips" in vi._load_failure("a/b", True, OSError("no"))
    assert "downloads" in vi._load_failure("a/b", False, OSError("no"))


def test_a_fully_cached_run_still_makes_its_model_the_active_one(local, clips):
    vi.index_files(items_of(clips), model="base")
    vi.index_files([{"path": clips["red1"]}], model="large")
    assert vi.active_model() == vi.embed_model_id("large")
    rep = vi.index_files(items_of(clips), model="base")  # nothing new to do
    assert rep["counts"]["cached"] == 4
    assert vi.active_model() == vi.embed_model_id("base")


def test_nothing_in_scope_names_the_active_model(pool, local):
    run_index()
    other = colour_clip(local / "elsewhere.mp4", "0x808080")
    vi.index_files([{"path": other}], model="large")  # active is now large; the pool has none
    text = err(mpt.cutmaster_search_clips, "red", content=True)
    assert text.startswith("INDEX_NOT_BUILT") and "siglip2-so400m-patch14-384" in text


def test_the_report_caps_every_kind_of_row_and_keeps_reason_counts(pool, local, monkeypatch):
    day1 = pool.root.subs[0]
    for i in range(30):
        day1.put(FClip(f"gone{i}", f"gone{i}.mov", str(local / f"gone{i}.mov"), "Video"))
    for i in range(30):
        day1.put(FClip(f"nofile{i}", f"nofile{i}.mov", "", "Video"))
    started, result = run_index()
    assert result["counts"]["skipped"] == 31  # 30 + the offline clip of the pool
    assert len([r for r in result["clips"] if r["status"] == "skipped"]) == 20
    assert result["clips_omitted"] == 11
    assert result["reasons"] == {"the file is not on disk (offline media)": 31}
    assert len(result["skipped_before_start"]) == 20 and result["skipped_before_start_total"] == 30


def test_entries_are_built_aside_and_renamed_into_place(local, clips):
    vi.index_files(items_of(clips))
    root = os.path.join(vi.cache_root(), vi._slug(vi.embed_model_id("base")))
    assert sorted(os.listdir(root)) and not [n for n in os.listdir(root) if ".tmp-" in n]
    # a failed embed leaves neither an entry nor a half-built folder
    bad = colour_clip(local / "media" / "new.mp4", "0x808080")

    class Boom(FakeEmbedder):
        def embed_images(self, paths):
            raise ValueError("broken frame")

    import cutmaster_ai.utils.visual_index as mod

    orig = mod.load_embedder
    mod.load_embedder = lambda model, device, local_only=False: Boom(model, device)
    try:
        rep = vi.index_files([{"path": bad, "name": "new"}])
    finally:
        mod.load_embedder = orig
    assert rep["counts"]["failed"] == 1 and vi.lookup(bad, vi.embed_model_id("base")) is None
    assert not [n for n in os.listdir(root) if ".tmp-" in n]


def test_a_run_that_lost_the_race_keeps_the_winners_entry(local, clips, monkeypatch):
    path = clips["red1"]
    model = vi.embed_model_id("base")
    real_rename = os.rename

    def rename_after_a_rival_finished(src, dst):
        vi.index_files([{"path": path}])  # the rival run completes first (into the same place)
        monkeypatch.setattr(os, "rename", real_rename)
        return real_rename(src, dst)

    # Our run builds aside; just before it renames, a rival run puts its own entry in place.
    monkeypatch.setattr(os, "rename", rename_after_a_rival_finished)
    rep = vi.index_files([{"path": path, "name": "red1"}])
    assert rep["counts"]["failed"] == 0
    assert vi.lookup(path, model) is not None
    root = os.path.join(vi.cache_root(), vi._slug(model))
    assert not [n for n in os.listdir(root) if ".tmp-" in n]


class _Run:
    def __init__(self, stdout):
        self.ok, self.stdout, self.stderr, self.returncode = True, stdout, "", 0


def test_fps_is_the_average_rate_not_the_timebase(monkeypatch):
    seen = {}

    def fake_run(cmd, timeout=None, **kw):
        seen["cmd"] = cmd
        return _Run(
            json.dumps(
                {
                    "streams": [
                        {
                            "width": 640,
                            "height": 360,
                            "r_frame_rate": "90000/1",
                            "avg_frame_rate": "30000/1001",
                            "duration": "4.0",
                        }
                    ]
                }
            )
        )

    monkeypatch.setattr(vi.proc, "safe_run", fake_run)
    info = vi.probe("/x/y.mp4")
    assert abs(info["fps"] - 29.97) < 0.01
    assert "avg_frame_rate" in " ".join(seen["cmd"])
    assert seen["cmd"][seen["cmd"].index("-protocol_whitelist") + 1] == "file"

    monkeypatch.setattr(
        vi.proc,
        "safe_run",
        lambda cmd, timeout=None, **kw: _Run(
            json.dumps({"streams": [{"r_frame_rate": "24/1", "avg_frame_rate": "0/0", "width": 1}]})
        ),
    )
    assert vi.probe("/x/y.mp4")["fps"] == 24.0


def test_decoding_is_limited_to_local_files(local, clips, monkeypatch):
    cmds = []
    real = vi.proc.safe_run
    monkeypatch.setattr(
        vi.proc, "safe_run", lambda cmd, **kw: (cmds.append(cmd), real(cmd, **kw))[1]
    )
    vi.index_files([{"path": clips["red1"]}])
    assert cmds and all("-protocol_whitelist" in c for c in cmds)


def test_an_image_sequence_path_is_named_as_one(local):
    rep = vi.index_files(
        [
            {"path": str(local / "shot_[0001-0100].exr"), "name": "seq"},
            {"path": str(local / "gone.mov"), "name": "gone"},
        ]
    )
    by = {r["name"]: r["reason"] for r in rep["clips"]}
    assert by["seq"] == "image sequence, not supported" and "offline" in by["gone"]


def test_hugging_face_ids_are_validated():
    from cutmaster_ai.errors import InvalidAddress

    assert vi.embed_model_id("org/some-model_v1.2") == "org/some-model_v1.2"
    for bad in ("a/b/c", "org/na me", "../x", "org/..", "-o/x", "org/x;rm", ".hidden/x", "/abs/x"):
        with pytest.raises(InvalidAddress):
            vi.embed_model_id(bad)


def test_a_model_without_siglip_calibration_reports_cosine_only(local, clips):
    vi.index_files(items_of(clips))
    emb = vi.get_embedder("base")
    emb.calibrated = False
    rows = vi.search_entries("red", entries_of(clips), emb)
    assert all("score" not in r and "cosine" in r for r in rows)
    assert os.path.basename(rows[0]["path"]) in ("red1.mp4", "red2.mp4")


def test_a_different_caption_model_is_not_cached(local, clips):
    vi.index_files(items_of(clips), caption=True, caption_model="base")
    assert vi.index_files(items_of(clips), caption=True)["counts"]["cached"] == 4
    rep = vi.index_files(items_of(clips), caption=True, caption_model="large")
    assert rep["counts"]["indexed"] == 4 and rep["caption_model"].endswith("Florence-2-large-ft")
    assert (
        vi.lookup(clips["red1"], vi.embed_model_id("base"))
        .meta["caption_model"]
        .endswith("large-ft")
    )


def test_two_pool_clips_on_one_file_are_both_ranked(pool):
    run_index()
    out = json.loads(mpt.cutmaster_search_clips("red", content=True, limit=10))
    ids = [m["unique_id"] for m in out["matches"]]
    assert "c-red1" in ids and "c-red1-again" in ids and len(ids) == len(set(ids))
    both = [m for m in out["matches"] if m["unique_id"] in ("c-red1", "c-red1-again")]
    assert both[0]["frame_path"] == both[1]["frame_path"]


def test_content_search_lets_go_of_the_resolve_gate_while_it_embeds(pool, local, monkeypatch):
    from cutmaster_ai import resolve_gate

    monkeypatch.setenv("CUTMASTER_GATE_LOCK", str(local / "gate.lock"))
    run_index()
    held_during = []
    real = FakeEmbedder.embed_text

    def watching(self, queries):
        held_during.append(resolve_gate._depth)
        return real(self, queries)

    monkeypatch.setattr(FakeEmbedder, "embed_text", watching)
    with resolve_gate.hold("search"):
        out = json.loads(mpt.cutmaster_search_clips("red", content=True, limit=1))
        assert resolve_gate._depth == 1  # taken again for the caller afterwards
    assert out["matches"] and held_during == [0]


# ---------------------------------------------------------------------------
# Tester findings
# ---------------------------------------------------------------------------


def test_a_jpeg_still_indexes_as_one_frame_at_zero(local):
    still = local / "still.jpg"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0xe02020:s=160x90",
            "-frames:v", "1", str(still),
        ],
        check=True,
    )  # fmt: skip
    png = local / "still.png"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x20c040:s=160x90",
            "-frames:v", "1", str(png),
        ],
        check=True,
    )  # fmt: skip
    rep = vi.index_files([{"path": str(still), "name": "still"}, {"path": str(png), "name": "png"}])
    assert rep["counts"] == {"indexed": 2, "cached": 0, "skipped": 0, "failed": 0}, rep["clips"]
    entry = vi.lookup(str(still), vi.embed_model_id("base"))
    assert entry.times == [0.0] and entry.emb.shape == (1, 3)
    rows = vi.search_entries("red", [entry, vi.lookup(str(png), vi.embed_model_id("base"))],
                             vi.get_embedder("base"))  # fmt: skip
    assert os.path.basename(rows[0]["path"]) == "still.jpg"


def test_a_jpeg_grabbed_from_a_video_frame_indexes_too(local):
    """A still cut from a clip at 0.8 s keeps that time stamp, and any -ss then drops its frame."""
    src = local / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=25:d=3",
            "-pix_fmt", "yuv420p", str(src),
        ],
        check=True,
    )  # fmt: skip
    photo = local / "photo.jpg"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-ss", "0.8", "-i", str(src), "-frames:v", "1",
            "-vf", "format=yuvj420p", str(photo),
        ],
        check=True,
    )  # fmt: skip
    rep = vi.index_files([{"path": str(photo), "name": "photo"}])
    assert rep["counts"]["indexed"] == 1, rep["clips"]
    assert vi.lookup(str(photo), vi.embed_model_id("base")).times == [0.0]


def test_a_one_frame_video_is_a_still_too(local):
    one = local / "one.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x2030e0:s=160x90:r=24",
            "-frames:v", "1", "-pix_fmt", "yuv420p", str(one),
        ],
        check=True,
    )  # fmt: skip
    assert vi.index_files([{"path": str(one)}])["counts"]["indexed"] == 1


def test_not_built_says_what_to_run_in_the_message_itself():
    assert "cutmaster_index_clips" in str(vi.IndexNotBuilt("no clip has been indexed"))


def test_the_default_error_format_names_the_instruction(pool, monkeypatch):
    monkeypatch.delenv("CUTMASTER_MCP_ERRORS", raising=False)
    out = mpt.cutmaster_search_clips("red", content=True)
    assert out.startswith("Error:") and "Run cutmaster_index_clips" in out


def test_an_empty_scope_says_it_has_no_video(pool):
    pool.root.add(FFolder("Empty", uid="f-empty"))
    pool.root.subs[-1].put(FClip("a1", "tone.wav", "/x/tone.wav", "Audio"))
    text = err(mpt.cutmaster_search_clips, "red", content=True, bin_path="Empty")
    assert text.startswith("ADDRESS_NOT_FOUND") and "no video clips" in text
    assert "INDEX_NOT_BUILT" not in text
    text = err(ls.cutmaster_find_duplicate_takes, bin_path="Empty")
    assert "no video clips" in text


def test_an_unwritable_output_dir_is_a_typed_path_error(pool, local):
    run_index()
    blocker = local / "file.txt"
    blocker.write_text("x")
    text = err(ls.cutmaster_find_duplicate_takes, output_dir=str(blocker / "sub"), threshold=0.95)
    assert text.startswith("OUTPUT_PATH_REFUSED") and "output_dir" in text


def test_the_index_job_reports_progress(pool):
    started, _ = run_index()
    snap = jobs.job_status(started["job_id"])
    assert snap["progress"] == {"done": 5, "total": 5}
    seen = []
    vi.index_files([{"path": p} for p in ()], progress=lambda d, t: seen.append((d, t)))
    assert seen == [(0, 0)]


def test_progress_counts_cached_files_at_the_start_and_each_one_done(local, clips):
    vi.index_files([{"path": clips["red1"]}])
    seen = []
    vi.index_files(items_of(clips), progress=lambda d, t: seen.append((d, t)))
    assert seen[0] == (1, 4) and seen[-1] == (4, 4) and len(seen) == 4


def test_progress_outside_a_job_is_a_no_op():
    jobs.report_progress(1, 2)  # no job on this thread: nothing happens, nothing raises


def test_the_config_warning_filter_restores_the_log_level():
    pytest.importorskip("transformers")
    from transformers.utils import logging as hf_logging

    before = hf_logging.get_verbosity()
    with vi._quiet_config_warnings():
        assert hf_logging.get_verbosity() == hf_logging.ERROR
    assert hf_logging.get_verbosity() == before


# ---------------------------------------------------------------------------
# #4: pinned models, EmbeddingGemma 2, index versioning
# ---------------------------------------------------------------------------

BASE = "google/siglip2-base-patch16-224"
LARGE = "google/siglip2-so400m-patch14-384"
GEMMA = "google/embeddinggemma-2"


def test_every_known_model_has_a_pin_a_family_a_vector_size_and_a_threshold():
    for key, repo in vi.EMBED_SIZES.items():
        assert len(vi.EMBED_REVISIONS[repo]) == 40, key
        assert vi.EMBED_FAMILIES[repo] in ("siglip", "gemma")
        assert vi.EMBED_DIMS[repo] > 0 and 0.5 < vi.DUPLICATE_THRESHOLDS[repo] < 1
        assert vi.licence_of(repo) == "Apache-2.0" and vi.licence_note(repo) is None
    for repo in vi.CAPTION_SIZES.values():
        assert len(vi.CAPTION_REVISIONS[repo]) == 40
    assert vi.embed_model_id("gemma") == GEMMA and vi.embed_family(GEMMA) == "gemma"
    assert vi.embed_family("someorg/some-siglip") == "siglip"  # an unknown id is SigLIP style
    assert vi.revision_of("someorg/some-siglip") is None
    assert vi.score_kind_of(GEMMA) == "cosine" and vi.score_kind_of(BASE) == "probability"
    assert vi.score_kind_of("someorg/some-siglip") is None
    assert vi.threshold_for("someorg/some-siglip") == vi.DEFAULT_THRESHOLD


@pytest.fixture
def fake_hf(monkeypatch):
    """Fake ``torch`` and ``transformers`` modules that record every ``from_pretrained``."""
    import sys
    import types
    from types import SimpleNamespace

    calls: list = []
    import huggingface_hub.constants  # noqa: F401  (the real one: the load must switch it)

    class Obj:
        logit_scale = SimpleNamespace(exp=lambda: SimpleNamespace(item=lambda: 1.0))
        logit_bias = SimpleNamespace(item=lambda: 0.0)

        def to(self, *a, **k):
            return self

        def eval(self):
            return self

        def get_text_features(self, **k):
            return None

    def loader(kind):
        class Loader:
            @staticmethod
            def from_pretrained(name, **kw):
                hub = sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE
                calls.append((kind, name, {**kw, "_hub_offline": hub}))  # the Hub switch, as seen
                return Obj()

        return Loader

    tf = types.ModuleType("transformers")
    tf.AutoModel, tf.AutoProcessor = loader("model"), loader("processor")
    tf.Florence2ForConditionalGeneration = loader("florence")
    tf_utils, tf_logging = types.ModuleType("transformers.utils"), types.ModuleType("x")
    tf_logging.get_verbosity = lambda: 0
    tf_logging.set_verbosity = tf_logging.set_verbosity_error = lambda *a: None
    tf_utils.logging, tf.utils = tf_logging, tf_utils
    torch = types.ModuleType("torch")
    torch.float32, torch.bfloat16 = "float32", "bfloat16"
    torch.cuda = SimpleNamespace(is_bf16_supported=lambda: True)
    for name, mod in (
        ("transformers", tf),
        ("transformers.utils", tf_utils),
        ("transformers.utils.logging", tf_logging),
        ("torch", torch),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    return calls


@pytest.mark.parametrize(
    "repo, local_only", [(BASE, False), (LARGE, True), (GEMMA, False), (GEMMA, True)]
)
def test_every_load_is_pinned_to_safetensors_and_a_search_stays_local(fake_hf, repo, local_only):
    emb = vi.load_embedder(repo, "cpu", local_only=local_only)
    assert emb.model_name == repo
    assert {k for k, *_ in fake_hf} == {"processor", "model"}
    for kind, name, kw in fake_hf:
        assert name == repo and kw["revision"] == vi.EMBED_REVISIONS[repo], kind
        assert kw["use_safetensors"] is True and "trust_remote_code" not in kw
        assert kw.get("local_files_only", False) is local_only  # both the processor and the model
    model_kw = next(kw for kind, _, kw in fake_hf if kind == "model")
    if vi.embed_family(repo) == "gemma":
        assert model_kw["audio_config"] is None and "vision_config" not in model_kw
        assert model_kw["dtype"] == "float32"  # cpu: never half precision


def test_a_text_only_load_drops_the_vision_tower_and_search_loads_that_way(fake_hf):
    vi.release()
    emb = vi.get_embedder("gemma", "cpu")
    assert emb.text_only is True
    model_kw = next(kw for kind, _, kw in fake_hf if kind == "model")
    assert model_kw["vision_config"] is None and model_kw["audio_config"] is None
    assert all(kw["local_files_only"] is True for _, _, kw in fake_hf)
    from cutmaster_ai.errors import InvalidAddress

    with pytest.raises(InvalidAddress, match="text-only"):
        emb.embed_images(["x.jpg"])
    vi.release()


def test_captioner_and_an_unknown_id_load_as_pinned_or_as_given(fake_hf):
    vi.load_captioner("large", "cpu")
    _, name, kw = next(c for c in fake_hf if c[0] == "florence")
    assert kw["revision"] == vi.CAPTION_REVISIONS[name] and kw["use_safetensors"] is True
    fake_hf.clear()
    vi.load_embedder("someorg/some-siglip", "cpu")
    assert all("revision" not in kw and kw["use_safetensors"] is True for _, _, kw in fake_hf)


def test_gemma_refuses_float16_and_needs_a_new_enough_transformers(fake_hf, monkeypatch):
    from cutmaster_ai.errors import InvalidAddress

    for device in ("mps", "cuda", "cpu"):
        with pytest.raises(InvalidAddress, match="float16"):
            vi.gemma_dtype_name(device, "float16")
    assert vi.gemma_dtype_name("cpu") == "float32" and vi.gemma_dtype_name("mps") == "bfloat16"
    assert vi.gemma_dtype_name("cuda", bf16_ok=False) == "float32"
    with pytest.raises(InvalidAddress, match="float16"):
        vi.GemmaEmbedder(GEMMA, "mps", dtype="float16")
    monkeypatch.setattr(vi, "gemma_supported", lambda: False)
    with pytest.raises(vi.VisualIndexUnavailable, match="5.19"):
        vi.GemmaEmbedder(GEMMA, "cpu")


def test_status_names_torchvision_when_it_is_missing(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "torchvision" else real(name, *a),
    )
    st = vi.status()
    assert not st["available"] and st["missing"] == ["torchvision"]


def _bare(cls, torch, **attrs):
    import threading

    emb = object.__new__(cls)
    emb.torch, emb.device, emb._lock = torch, "cpu", threading.Lock()
    for k, v in attrs.items():
        setattr(emb, k, v)
    return emb


def test_gemma_prefixes_queries_only_and_pools_over_the_attention_mask(tmp_path):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    seen = []

    class Proc:
        def __call__(self, text, images=None, padding=None, return_tensors=None):
            seen.append((list(text), images))
            return {"attention_mask": torch.tensor([[1, 1, 0]] * len(text))}

    class Model:
        def __call__(self, attention_mask=None, **k):
            # two real positions [2, 0] and [0, 0]; the padded third position is huge and must not count
            h = torch.tensor([[[2.0, 0.0], [0.0, 0.0], [100.0, 100.0]]] * attention_mask.shape[0])
            return SimpleNamespace(last_hidden_state=h)

    emb = _bare(
        vi.GemmaEmbedder,
        torch,
        dtype=torch.float32,
        text_only=False,
        processor=Proc(),
        model=Model(),
    )
    q = emb.embed_text(["a dog"])
    assert seen[-1][0] == ["task: search result | query: a dog"] and seen[-1][1] is None
    assert np.allclose(
        q, [[1.0, 0.0]], atol=1e-6
    )  # the padded position was ignored, then unit length
    pic = tmp_path / "p.jpg"
    Image.new("RGB", (8, 8), "red").save(pic)
    v = emb.embed_images([str(pic), str(pic)])
    texts, images = seen[-1]
    assert texts == ["<|image|>", "<|image|>"] and len(images) == 2 and len(images[0]) == 1
    assert v.shape == (2, 2) and v.dtype == np.float32
    assert emb.calibrated is False and emb.probability(0.5) is None


def test_siglip_still_lowercases_its_text(tmp_path):
    torch = pytest.importorskip("torch")
    seen = []

    class Proc:
        def __call__(self, text=None, **k):
            seen.append(list(text))
            return {"input_ids": torch.tensor([[1]])}

    class Model:
        def get_text_features(self, **k):
            return torch.tensor([[3.0, 4.0]])

    emb = _bare(vi.SiglipEmbedder, torch, processor=Proc(), model=Model())
    out = emb.embed_text(["A Red Door"])
    assert seen == [["a red door"]] and np.allclose(out, [[0.6, 0.8]])


def test_entries_record_revision_dim_backend_and_space(local, clips):
    vi.index_files([{"path": clips["red1"]}])
    entry = vi.lookup(clips["red1"], BASE)
    pin = vi.EMBED_REVISIONS[BASE]
    assert entry.meta["revision"] == pin and entry.meta["dim"] == 3
    assert entry.meta["backend"] == "local" and entry.meta["format"] == 1
    assert entry.meta["space"] == f"local:{BASE}@{pin}:3" == entry.space == vi.active_space()
    with open(os.path.join(vi.cache_root(), "active.json")) as fh:
        active = json.load(fh)
    assert active["model"] == BASE and active["revision"] == pin and active["set_at"] > 0
    assert vi.active_model() == BASE


def _rewrite_meta(entry, **changes):
    path = os.path.join(entry.dir, "meta.json")
    with open(path) as fh:
        meta = json.load(fh)
    for k, v in changes.items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    with open(path, "w") as fh:
        json.dump(meta, fh)


def test_a_legacy_entry_is_found_and_an_entry_of_another_revision_is_reindexed(local, clips):
    items = [{"path": clips["red1"], "name": "red1"}]
    vi.index_files(items)
    entry = vi.lookup(clips["red1"], BASE)
    _rewrite_meta(entry, revision=None, dim=None, backend=None, space=None)
    old = vi.lookup(clips["red1"], BASE)
    assert old is not None and old.space == f"local:{BASE}@{vi.EMBED_REVISIONS[BASE]}:3"  # the pin
    assert vi.index_files(items)["counts"]["cached"] == 1  # no forced re-index for existing users
    with open(os.path.join(vi.cache_root(), "active.json"), "w") as fh:
        json.dump({"model": BASE}, fh)  # written before spaces existed
    assert vi.active_space() == f"local:{BASE}@{vi.EMBED_REVISIONS[BASE]}:768"

    _rewrite_meta(old, revision="0" * 40)  # built from other weights than the pinned ones
    assert vi.lookup(clips["red1"], BASE) is None
    rep = vi.index_files(items)
    assert rep["counts"]["indexed"] == 1
    assert vi.lookup(clips["red1"], BASE).meta["revision"] == vi.EMBED_REVISIONS[BASE]


def test_auto_keeps_the_active_index_else_the_machine_tier(local, clips, monkeypatch):
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    assert ls.resolve_embed_model("auto") == (BASE, "machine tier")  # the light machine
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    assert ls.resolve_embed_model("auto") == (GEMMA, "machine tier")
    assert ls.resolve_embed_model("large") == ("large", "requested")
    vi.index_files([{"path": clips["red1"]}], model="base")
    assert ls.resolve_embed_model("auto") == (BASE, "active index")  # sticky, even on this machine
    monkeypatch.setattr(vi, "active_index", lambda: None)
    monkeypatch.setattr(vi, "gemma_supported", lambda: False)  # a transformers without Gemma 2
    assert ls.resolve_embed_model("auto") == ("base", "default")


def test_auto_without_a_tier_default_is_siglip_base(local, monkeypatch):
    import dataclasses

    from cutmaster_ai.utils import model_register

    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    rows = tuple(
        dataclasses.replace(m, tier_default=()) if m.id == "embeddinggemma-2" else m
        for m in model_register.MODELS
    )
    monkeypatch.setattr(model_register, "MODELS", rows)
    assert ls.resolve_embed_model("auto")[0] == BASE


def test_index_clips_says_which_rule_chose_the_model_and_the_index_it_makes(pool, monkeypatch):
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    started, result = run_index()
    assert started["model_chosen_by"] == "machine tier" and started["model"] == BASE
    assert result["model"] == BASE and result["backend"] == "local" and result["dim"] == 3
    assert result["revision"] == vi.EMBED_REVISIONS[BASE] and result["score_kind"] == "probability"
    assert result["space"] == f"local:{BASE}@{vi.EMBED_REVISIONS[BASE]}:3"
    assert "switched_from" not in started


def test_a_new_index_on_a_standard_machine_uses_embeddinggemma(pool, monkeypatch):
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    started, result = run_index()
    assert started["model"] == GEMMA and started["model_chosen_by"] == "machine tier"
    assert started["revision"] == vi.EMBED_REVISIONS[GEMMA] and started["dim"] == 768
    assert started["score_kind"] == "cosine" and result["score_kind"] == "cosine"
    out = json.loads(mpt.cutmaster_search_clips("a red thing", content=True, limit=2))
    assert out["model"] == GEMMA and out["score_kind"] == "cosine"
    assert "score" not in out["matches"][0] and out["matches"][0]["cosine"] > 0.9
    assert out["indexed_other_models"] == {} and "note" not in out
    searchers = [e for e in FakeEmbedder.instances if e.local_only]
    assert searchers and all(e.text_only for e in searchers)  # no vision tower to search


def test_switching_models_keeps_the_old_index_and_says_what_is_not_in_the_new(pool, clips):
    run_index(model="base")
    started, result = run_index(model="gemma")
    assert started["switched_from"] == BASE and started["still_under_previous"] == 4
    assert "go back" in started["switch_note"] and "instant" in started["switch_note"]
    assert vi.active_model() == GEMMA and result["counts"]["indexed"] == 4
    # the old index is untouched, so going back costs nothing
    started, result = run_index(model="base")
    assert started["switched_from"] == GEMMA and started["still_under_previous"] == 0
    assert result["counts"] == {"indexed": 0, "cached": 4, "skipped": 1, "failed": 0}
    assert vi.active_model() == BASE


def test_a_search_ranks_only_the_active_index_and_reports_the_others(pool, clips):
    vi.index_files([{"path": clips["red1"]}, {"path": clips["red2"]}], model="base")
    vi.index_files([{"path": clips["green"]}], model="gemma")  # the active one: a single clip
    out = json.loads(mpt.cutmaster_search_clips("red", content=True))
    assert out["model"] == GEMMA and out["indexed"] == 1
    assert [m["name"] for m in out["matches"]] == ["green.mp4"]  # nothing from the other space
    assert out["indexed_other_models"] == {BASE: 2}
    assert out["unindexed"] == 4 and out["offline"] == 1  # online but not searchable; offline apart
    assert "cutmaster_index_clips" in out["note"] and BASE in out["note"]
    assert vi.index_inventory([clips["red1"], clips["green"], clips["blue"]]) == {BASE: 1, GEMMA: 1}


def test_nothing_searchable_names_the_other_models(pool, clips):
    vi.index_files([{"path": clips["red1"]}], model="base")
    vi.index_files([{"path": clips["blue"]}], model="gemma")
    os.remove(clips["blue"])
    text = err(mpt.cutmaster_search_clips, "red", content=True)
    assert text.startswith("INDEX_NOT_BUILT") and BASE in text


def test_a_remote_backend_is_refused_before_resolve_or_anything_else(local, monkeypatch):
    def touched():
        raise AssertionError("Resolve was read")

    monkeypatch.setattr(ls, "_boilerplate", touched)
    monkeypatch.setattr(
        vi, "status", lambda: (_ for _ in ()).throw(AssertionError("extra checked"))
    )
    for backend in ("replicate", "runpod"):
        assert err(ls.cutmaster_index_clips, backend=backend).startswith("BACKEND_UNAVAILABLE")
    assert err(ls.cutmaster_index_clips, backend="nonsense").startswith("INVALID_ADDRESS")


def test_duplicate_threshold_zero_means_the_models_own(pool, local, monkeypatch):
    run_index()
    out = json.loads(ls.cutmaster_find_duplicate_takes(output_dir=str(local / "dups")))
    assert out["threshold_used"] == vi.DUPLICATE_THRESHOLDS[BASE] == 0.88
    assert out["groups_found"] == 1 and out["revision"] == vi.EMBED_REVISIONS[BASE]
    monkeypatch.setitem(vi.DUPLICATE_THRESHOLDS, BASE, 0.2)
    out = json.loads(ls.cutmaster_find_duplicate_takes(output_dir=str(local / "dups")))
    assert out["threshold_used"] == 0.2 and out["groups_found"] >= 1
    out = json.loads(
        ls.cutmaster_find_duplicate_takes(output_dir=str(local / "dups"), threshold=0.97)
    )
    assert out["threshold_used"] == 0.97
    assert "INVALID_ADDRESS" in err(ls.cutmaster_find_duplicate_takes, threshold=-0.5)


def test_duplicates_report_clips_that_sit_under_another_model(pool, clips, local):
    vi.index_files([{"path": clips["red1"]}, {"path": clips["red2"]}], model="base")
    vi.index_files([{"path": clips["green"]}], model="gemma")
    text = err(ls.cutmaster_find_duplicate_takes, output_dir=str(local / "dups"))
    assert text.startswith("INDEX_NOT_BUILT") and BASE in text


# ---------------------------------------------------------------------------
# #6 hand-off: captions written by a Qwen3.5 model (index side)
# ---------------------------------------------------------------------------


class FakeVlm:
    """Stands in for ``VlmCaptioner``: one description per clip, two shots, a caption per frame."""

    instances: list = []
    broken = False

    def __init__(self, model, device):
        self.model_name, self.device = model, device
        FakeVlm.instances.append(self)

    def describe_clip(self, frames, times):
        base = {"model": "qwen3.5-2b", "revision": "r" * 40}
        if FakeVlm.broken:
            return {
                **base,
                "description": "{not json",
                "shots": [],
                "captions": None,
                "raw": "{not json",
                "note": "the model's answer was not valid JSON for a clip",
            }
        split = times[0] + (times[-1] - times[0]) / 2
        shots = [
            {"start": 0.0, "end": round(split, 2), "description": "a wide shot of a wall"},
            {
                "start": round(split, 2),
                "end": round(times[-1] + 1, 2),
                "description": "a close shot",
            },
        ]
        caps = [shots[0]["description"] if t <= split else shots[1]["description"] for t in times]
        return {
            **base,
            "description": "A wall, then a close shot.",
            "shots": shots,
            "captions": caps,
            "raw": None,
            "note": None,
            "resolution_s": 8.0,
        }

    def close(self):
        pass


@pytest.fixture
def vlm(local, monkeypatch):
    from cutmaster_ai.utils import describe

    FakeVlm.instances, FakeVlm.broken = [], False
    monkeypatch.setattr(describe, "status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(
        vi,
        "load_captioner",
        lambda model, device: (
            FakeVlm(model, device)
            if vi.is_vlm_caption(vi.caption_model_id(model))
            else FakeCaptioner(model, device)
        ),
    )


def test_a_qwen_caption_model_is_a_describer_with_a_pin_and_a_licence(vlm):
    from cutmaster_ai.utils import describe

    repo = describe.DESCRIBE_MODELS["qwen3.5-2b"]
    assert vi.caption_model_id("qwen3.5-2b") == repo and vi.is_vlm_caption(repo)
    assert not vi.is_vlm_caption(vi.caption_model_id("base"))
    assert vi.licence_of(repo) == "Apache-2.0" and vi.licence_note(repo) is None
    assert vi.revision_of(repo) == describe.REVISIONS[repo]


def test_the_index_stores_description_shots_and_captions_from_one_call_per_clip(vlm, clips):
    rep = vi.index_files(items_of(clips), caption=True, caption_model="qwen3.5-2b")
    assert rep["counts"]["indexed"] == 4 and rep["caption_revision"] == vi.revision_of(
        vi.caption_model_id("qwen3.5-2b")
    )
    assert len(FakeVlm.instances) == 1  # loaded once for the whole run
    entry = vi.lookup(clips["blue"], BASE)  # 9 s: three frames, two shots
    assert entry.meta["description"] == "A wall, then a close shot."
    assert [s["description"] for s in entry.meta["shots"]] == [
        "a wide shot of a wall",
        "a close shot",
    ]
    assert entry.caption(0) == "a wide shot of a wall" and entry.caption(2) == "a close shot"
    assert entry.meta["description_model"] == vi.caption_model_id("qwen3.5-2b")
    assert entry.meta["description_revision"] == "r" * 40 and "caption_note" not in entry.meta
    assert entry.meta["shot_resolution_s"] == 8.0 and entry.shot_resolution_s == 8.0
    assert vi.captions_for(clips["blue"]) == ["a wide shot of a wall", "a close shot"]
    rows = vi.search_entries("blue", [entry], vi.get_embedder("base"))
    assert rows[0]["description"] == "A wall, then a close shot."
    assert rows[0]["shot"] == {
        "start": 0.0,
        "end": entry.meta["shots"][0]["end"],
        "description": "a wide shot of a wall",
    }
    assert rows[0]["shot_resolution_s"] == 8.0  # a shot edge is only good to about two samples
    assert (
        vi.index_files(items_of(clips), caption=True, caption_model="qwen3.5-2b")["counts"][
            "cached"
        ]
        == 4
    )


def test_an_unreadable_answer_keeps_the_raw_text_and_says_so(vlm, clips):
    FakeVlm.broken = True
    rep = vi.index_files(
        [{"path": clips["red1"], "name": "red1"}], caption=True, caption_model="qwen3.5-2b"
    )
    entry = vi.lookup(clips["red1"], BASE)
    assert entry.meta["description"] == "{not json" and entry.meta["shots"] == []
    assert entry.meta["captions"] is None and "valid JSON" in entry.meta["caption_note"]
    assert "valid JSON" in rep["clips"][0]["caption_note"] and any(
        "red1" in n for n in rep["notes"]
    )
    assert vi.captions_for(clips["red1"]) == []
    rows = vi.search_entries("red", [entry], vi.get_embedder("base"))
    assert (
        rows[0]["description"] == "{not json"
        and "shot" not in rows[0]
        and "shot_resolution_s" not in rows[0]
        and rows[0]["caption"] is None
    )


def test_changing_the_caption_model_recaptions_without_embedding_again(vlm, clips):
    vi.index_files(items_of(clips), caption=True, caption_model="qwen3.5-2b")
    seen = sum(e.images_seen for e in FakeEmbedder.instances)
    rep = vi.index_files(items_of(clips), caption=True, caption_model="base")
    assert (
        rep["counts"]["indexed"] == 4 and sum(e.images_seen for e in FakeEmbedder.instances) == seen
    )
    entry = vi.lookup(clips["red1"], BASE)
    assert entry.meta["description"] is None and entry.meta["shots"] == []
    assert entry.caption(0) == "a red picture" and entry.meta[
        "caption_model"
    ] == vi.caption_model_id("base")
    back = vi.index_files(items_of(clips), caption=True, caption_model="qwen3.5-2b")
    assert back["counts"]["indexed"] == 4 and vi.lookup(clips["red1"], BASE).meta["shots"]


def test_the_vlm_captioner_hands_frames_and_times_to_the_describer(monkeypatch):
    from cutmaster_ai.utils import describe

    calls = {}

    class Describer:
        def close(self):
            calls["closed"] = True

    monkeypatch.setattr(
        describe,
        "load_describer",
        lambda model, device: (calls.update(load=(model, device)), Describer())[1],
    )
    monkeypatch.setattr(
        describe,
        "describe_clip",
        lambda d, frames, times: calls.update(clip=(frames, times)) or {"description": "x"},
    )
    cap = vi.load_captioner("Qwen/Qwen3.5-2B", "cpu")  # a repo id works as well as the key
    assert isinstance(cap, vi.VlmCaptioner) and calls["load"] == ("qwen3.5-2b", "cpu")
    assert cap.describe_clip(["a.jpg", "b.jpg"], [1.0, 3.0]) == {"description": "x"}
    assert calls["clip"] == (["a.jpg", "b.jpg"], [1.0, 3.0])
    cap.close()
    assert calls["closed"]


def test_caption_model_auto_is_florence_on_light_and_qwen_on_standard(vlm, monkeypatch):
    from cutmaster_ai.utils import describe

    assert ls.resolve_caption_model("auto") == ("base", None)
    assert ls.resolve_caption_model("large") == ("large", None)
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    key, note = ls.resolve_caption_model("auto")
    assert key in describe.DESCRIBE_MODELS and note is None
    monkeypatch.setattr(
        describe, "status", lambda: {"available": False, "missing": ["torchvision"]}
    )
    key, note = ls.resolve_caption_model("auto")
    assert key == "base" and "[describe]" in note


def test_index_clips_with_a_qwen_model_needs_the_describe_extra(pool, monkeypatch):
    from cutmaster_ai.utils import describe

    monkeypatch.setattr(
        describe, "status", lambda: {"available": False, "missing": ["torchvision"]}
    )
    text = err(ls.cutmaster_index_clips, caption=True, caption_model="qwen3.5-2b")
    assert text.startswith("DESCRIBE_UNAVAILABLE")


def test_index_clips_reports_the_caption_revision(pool, vlm):
    started, result = run_index(caption=True, caption_model="qwen3.5-2b")
    assert started["caption_licence"] == "Apache-2.0" and started["caption_revision"]
    assert result["caption_model"] == started["caption_model"]


# ---------------------------------------------------------------------------
# Review fixes: a damaged active.json, one index job, custom ids, estimates
# ---------------------------------------------------------------------------


def _write_active(text: str):
    os.makedirs(vi.cache_root(), exist_ok=True)
    with open(os.path.join(vi.cache_root(), "active.json"), "w") as fh:
        fh.write(text)


def test_active_json_is_written_aside_and_a_failed_write_leaves_the_old_one(
    local, clips, monkeypatch
):
    vi.index_files([{"path": clips["red1"]}], model="base")
    root = vi.cache_root()
    with open(os.path.join(root, "active.json")) as fh:
        before = fh.read()
    monkeypatch.setattr(
        vi.json, "dump", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(OSError):
        vi._set_active(GEMMA, 768)
    with open(os.path.join(root, "active.json")) as fh:
        assert fh.read() == before  # the live file was never opened for writing
    assert not [n for n in os.listdir(root) if n.endswith(".tmp")]
    replaced = []
    monkeypatch.undo()
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (replaced.append((a, b)), real(a, b))[1])
    vi._set_active(GEMMA, 768)
    assert replaced and replaced[-1][1].endswith("active.json") and replaced[-1][0].endswith(".tmp")


def _stamp(model, when):
    """Make every entry of one model's index folder (and the folder) look written at ``when``."""
    folder = vi._model_folders()[model]
    for n in os.listdir(folder):
        os.utime(os.path.join(folder, n), (when, when))
    os.utime(folder, (when, when))


@pytest.mark.parametrize("damage", ["{truncated", "", "[]", '{"model": ""}', None])
def test_a_damaged_active_json_keeps_the_index_in_use_never_the_tier_default(
    local, clips, monkeypatch, damage
):
    vi.index_files([{"path": clips["red1"]}, {"path": clips["red2"]}], model="base")  # two entries
    vi.index_files([{"path": clips["green"]}], model="gemma")  # one, and active.json says gemma
    _stamp(BASE, 1_000_000_000)
    _stamp(GEMMA, 2_000_000_000)  # written to last, though it holds fewer clips
    if damage is None:
        os.remove(os.path.join(vi.cache_root(), "active.json"))
    else:
        _write_active(damage)
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    active = vi.active_index()
    assert active["model"] == GEMMA and active["recovered"] is True
    assert "most recently indexed" in active["note"]
    assert vi.active_model() == GEMMA and vi.active_space().startswith(f"local:{GEMMA}@")
    model, rule = ls.resolve_embed_model("auto")
    assert model == GEMMA and rule.startswith("active index (recovered")
    # a result says so too, not only an index run
    assert vi.recovery_fields(GEMMA) == {"index_recovered": True, "index_note": active["note"]}
    assert vi.recovery_fields(BASE) == {}


def test_recovery_prefers_the_newest_index_and_uses_the_clip_count_only_on_a_tie(local, clips):
    assert vi.active_index() is None and vi.active_model() is None  # a clean cache has none
    vi.index_files([{"path": clips["red1"]}, {"path": clips["red2"]}], model="base")
    vi.index_files([{"path": clips["red1"]}], model="gemma")
    os.remove(os.path.join(vi.cache_root(), "active.json"))
    _stamp(BASE, 2_000_000_000)
    _stamp(GEMMA, 1_000_000_000)
    assert vi.active_model() == BASE  # newest
    _stamp(BASE, 1_000_000_000)
    _stamp(GEMMA, 2_000_000_000)
    assert vi.active_model() == GEMMA  # newest, though it has one clip against two
    _stamp(BASE, 1_500_000_000)
    _stamp(GEMMA, 1_500_000_000)
    assert vi.active_model() == BASE  # a tie: the one with more clips


def test_an_active_json_naming_a_model_with_no_index_falls_back_with_a_note(
    local, clips, monkeypatch
):
    vi.index_files([{"path": clips["red1"]}], model="base")
    with open(os.path.join(vi.cache_root(), "active.json")) as fh:
        data = json.load(fh)
    data.update(model="foo/bar", revision="abc")
    _write_active(json.dumps(data))
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    active = vi.active_index()
    assert active["model"] == BASE and active["recovered"] and "foo/bar" in active["note"]
    assert ls.resolve_embed_model("auto")[0] == BASE  # an auto run does not try to fetch foo/bar
    _write_active('{"model": 5}')
    assert vi.active_model() == BASE


def test_an_active_gemma_that_this_transformers_cannot_run_does_not_fail_every_auto_run(
    local, clips, monkeypatch
):
    vi.index_files([{"path": clips["red1"]}], model="gemma")
    monkeypatch.setattr(vi, "gemma_supported", lambda: False)
    model, rule = ls.resolve_embed_model("auto")
    assert model == "base" and rule.startswith("default (") and "5.19" in rule


def test_a_damaged_active_json_does_not_start_a_new_index_on_a_standard_machine(
    pool, clips, monkeypatch
):
    vi.index_files(items_of(clips), model="base")
    _write_active("{torn")
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    started, result = run_index()
    assert started["model"] == BASE and started["model_chosen_by"].startswith(
        "active index (recovered"
    )
    assert "switched_from" not in started and result["counts"]["cached"] == 4
    assert vi.active_index()["recovered"] is False  # the run wrote a whole file again


def test_a_second_index_job_is_refused_while_one_runs(pool):
    import threading

    gate = threading.Event()
    FakeEmbedder.on_embed = lambda: gate.wait(20)  # the first job waits inside its first embed
    first = json.loads(ls.cutmaster_index_clips())
    try:
        text = err(ls.cutmaster_index_clips)
        assert text.startswith("INDEX_JOB_RUNNING") and first["job_id"] in text
        assert "cutmaster_job_status" in text
    finally:
        gate.set()
    assert wait_for(first["job_id"])["state"] == "done"
    again = json.loads(ls.cutmaster_index_clips())  # fine once the first is done
    assert wait_for(again["job_id"])["state"] == "done"


class _Pinned(FakeEmbedder):
    """A fake embedder that reports the commit its weights came from, as a real one does."""

    revision = "a" * 40


def test_a_custom_id_records_the_commit_it_loaded_and_entries_of_other_weights_are_stale(
    local, clips, monkeypatch
):
    custom = "someorg/some-siglip"
    revisions = {"rev": "a" * 40}

    def load(model, device, local_only=False, text_only=False):
        emb = FakeEmbedder(model, device, local_only=local_only, text_only=text_only)
        emb.revision = revisions["rev"]
        return emb

    monkeypatch.setattr(vi, "load_embedder", load)
    items = [{"path": clips["red1"], "name": "red1"}]
    rep = vi.index_files(items, model=custom)
    assert rep["revision"] == "a" * 40 and rep["space"] == f"local:{custom}@{'a' * 40}:3"
    entry = vi.lookup(clips["red1"], custom)
    assert entry.meta["revision"] == "a" * 40 and entry.space == rep["space"]
    assert vi.active_index()["revision"] == "a" * 40 and vi.active_space() == rep["space"]
    assert vi.index_files(items, model=custom)["counts"]["cached"] == 1

    # the local cache now holds newer weights of that id: the old vectors are another space
    cache = local / "hfcache"
    refs = cache / "models--someorg--some-siglip" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("b" * 40)
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(cache))
    assert vi.lookup(clips["red1"], custom) is None
    revisions["rev"] = "b" * 40
    rep = vi.index_files(items, model=custom)
    assert rep["counts"]["indexed"] == 1 and rep["revision"] == "b" * 40
    assert vi.lookup(clips["red1"], custom).meta["revision"] == "b" * 40
    assert vi.active_index()["revision"] == "b" * 40


def test_without_a_local_ref_the_active_revision_holds_a_custom_id_to_its_weights(
    local, clips, monkeypatch
):
    custom = "someorg/some-siglip"
    monkeypatch.setattr(
        vi,
        "load_embedder",
        lambda m, d, local_only=False, text_only=False: _set_rev(FakeEmbedder(m, d), "a" * 40),
    )
    vi.index_files([{"path": clips["red1"]}], model=custom)
    assert vi.lookup(clips["red1"], custom) is not None
    with open(os.path.join(vi.cache_root(), "active.json")) as fh:
        data = json.load(fh)
    data["revision"] = "c" * 40  # the active index moved to other weights
    _write_active(json.dumps(data))
    assert vi.lookup(clips["red1"], custom) is None
    assert vi.lookup(clips["red1"], BASE) is None  # nothing under another model either


def _set_rev(emb, rev):
    emb.revision = rev
    return emb


def test_a_custom_id_without_safetensors_gets_a_clear_message():
    msg = vi._load_failure(
        "someorg/old",
        False,
        OSError("someorg/old does not appear to have a file named model.safetensors"),
    )
    assert "no safetensors weights" in msg and "safetensors only" in msg
    assert "downloads" in vi._load_failure("a/b", False, OSError("no network"))


@pytest.mark.parametrize("failure", [RuntimeError, TypeError])
def test_an_mps_failure_while_loading_is_repeated_on_cpu(local, clips, monkeypatch, failure):
    monkeypatch.setattr(
        vi, "pick_device", lambda request="auto": "mps" if request == "auto" else request
    )
    loaded = []

    def load(model, device, local_only=False, text_only=False):
        loaded.append(device)
        if device == "mps":
            raise failure("MPS backend out of memory")
        return FakeEmbedder(model, device)

    monkeypatch.setattr(vi, "load_embedder", load)
    rep = vi.index_files([{"path": clips["red1"], "name": "red1"}])
    assert loaded == ["mps", "cpu"] and rep["device"] == "cpu" and rep["counts"]["indexed"] == 1
    assert any("failed to load" in n for n in rep["notes"])


def test_a_captioner_that_fails_on_mps_closes_the_embedder_and_retries_on_cpu(
    local, clips, monkeypatch
):
    monkeypatch.setattr(
        vi, "pick_device", lambda request="auto": "mps" if request == "auto" else request
    )

    def load_captioner(model, device):
        if device == "mps":
            raise RuntimeError("mps")
        return FakeCaptioner(model, device)

    monkeypatch.setattr(vi, "load_captioner", load_captioner)
    rep = vi.index_files([{"path": clips["red1"], "name": "red1"}], caption=True)
    assert rep["device"] == "cpu" and rep["counts"]["indexed"] == 1
    assert FakeEmbedder.instances[0].closed  # the half-loaded pair did not leak


def test_a_load_failure_that_is_not_the_accelerator_is_not_retried(local, clips, monkeypatch):
    monkeypatch.setattr(
        vi, "pick_device", lambda request="auto": "mps" if request == "auto" else request
    )
    monkeypatch.setattr(
        vi,
        "load_embedder",
        lambda *a, **k: (_ for _ in ()).throw(vi.VisualIndexUnavailable("not in the cache")),
    )
    with pytest.raises(vi.VisualIndexUnavailable):
        vi.index_files([{"path": clips["red1"]}])


def test_the_start_reply_estimates_the_time_and_says_why_gemma_was_picked(pool, monkeypatch):
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    monkeypatch.setattr(ls, "_LONG_RUN_SECONDS", 5)
    started, _ = run_index()
    est = started["estimate"]
    assert est["clips_to_index"] == 4 and est["clips_of_unknown_length"] == 4
    frames = 4 * ls._GUESS_FRAMES
    total = frames * 0.268 + frames * vi.DECODE_SECONDS_PER_FRAME + vi.MODEL_LOAD_SECONDS["gemma"]
    assert est["frames"] == frames and est["seconds"] == round(total, 1)  # decode and load included
    assert est["parts"] == {
        "embed": round(frames * 0.268, 1),
        "decode": round(frames * 0.075, 1),
        "load": 4.0,
    }
    assert est["seconds_other_machine"] == round(
        total * ls._OTHER_MACHINE_FACTOR, 1
    )  # not an M4 Pro
    assert "to embed on mps (measured on Apple M4 Pro)" in est["basis"] and "decode" in est["basis"]
    assert "may take up to about 3 times" in est["basis"]
    note = started["slow_note"]
    assert "about 1 minutes" in note and "slower machine" in note
    assert "model='base'" in note and "about 4 times as long" in note and "20 times" not in note
    assert "model_warnings" not in started  # a standard machine runs it comfortably


def test_a_known_clip_length_is_planned_and_siglip_on_a_light_machine_has_an_estimate_but_no_notes(
    pool, monkeypatch
):
    blue = next(c for c in pool.root.subs[0].clips if c.GetUniqueId() == "c-blue")
    blue.props["Frames"] = 2400  # 100 s at 24 fps: the automatic rate caps at 24 frames
    started, _ = run_index()
    assert (
        started["model"] == BASE and "slow_note" not in started and "model_warnings" not in started
    )
    est = started["estimate"]  # a cpu estimate exists too, labelled as an estimate
    frames = 24 + 3 * ls._GUESS_FRAMES
    assert est["frames"] == frames and "estimate on Apple M4 Pro" in est["basis"]
    assert est["seconds"] == round(frames * 0.06 + frames * 0.075 + 3.0, 1)
    monkeypatch.setattr(ls, "_profile", lambda: STANDARD)
    started, _ = run_index(model="base")
    est = started["estimate"]  # everything is cached now, so nothing is left to index
    assert est["clips_to_index"] == 0 and est["frames"] == 0
    by_path = vi.models_by_path([it["path"] for it in ls._scope_video_clips(pool, "", "")[0]])
    items, _ = ls._scope_video_clips(pool, "", "")
    assert next(it for it in items if it["id"] == "c-blue")["duration"] == 100.0
    assert ls._estimate(GEMMA, items, by_path, 0, "mps", STANDARD)["frames"] == 24 + 3 * 5


def test_an_explicit_gemma_on_a_small_machine_carries_the_registers_warnings(pool, monkeypatch):
    monkeypatch.setattr(vi, "gemma_supported", lambda: True)
    started, _ = run_index(model="gemma")  # the fixture machine is a light 8 GB one
    assert started["model_chosen_by"] == "requested"
    assert any(
        "EmbeddingGemma 2" in w and "16 GB recommended" in w for w in started["model_warnings"]
    )
    assert "to embed on cpu" in started["estimate"]["basis"]
    assert "slow_note" not in started or "picked for this machine" not in started["slow_note"]


def test_search_and_duplicates_report_the_space_they_actually_used(pool, local):
    run_index()
    out = json.loads(mpt.cutmaster_search_clips("red", content=True))
    pin = vi.EMBED_REVISIONS[BASE]
    assert out["revision"] == pin and out["space"] == f"local:{BASE}@{pin}:3"
    dup = json.loads(ls.cutmaster_find_duplicate_takes(output_dir=str(local / "dups")))
    assert dup["space"] == out["space"] and dup["revision"] == pin
    assert (
        "threshold" not in dup and dup["threshold_used"] == vi.DUPLICATE_THRESHOLDS[BASE]
    )  # one key


# ---------------------------------------------------------------------------
# Tester fixes: the Hub stays off for a search, offline counted apart, install line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("local_only", [True, False])
def test_a_search_load_switches_the_hub_off_and_an_index_load_does_not(fake_hf, local_only):
    import huggingface_hub.constants as hub

    vi.load_embedder(BASE, "cpu", local_only=local_only)
    assert [kw["_hub_offline"] for _, _, kw in fake_hf] == [local_only] * 2  # processor and model
    assert hub.HF_HUB_OFFLINE is False  # put back
    fake_hf.clear()
    vi.load_captioner("base", "cpu")
    assert [kw["_hub_offline"] for _, _, kw in fake_hf] == [
        False
    ] * 2  # a caption load may download


def test_a_search_waits_briefly_then_says_so_while_an_index_run_downloads(fake_hf, monkeypatch):
    from cutmaster_ai.utils import hf_offline as hf

    real = hf.hf_offline
    monkeypatch.setattr(vi, "hf_offline", lambda timeout=None: real(timeout=0.05))
    with hf.hf_online():  # an index run is downloading
        with pytest.raises(vi.VisualIndexUnavailable, match="downloading for an index run"):
            vi.load_embedder(BASE, "cpu", local_only=True)
        vi.load_embedder(BASE, "cpu", local_only=False)  # the download itself is not blocked


_NO_CONNECTION_SCRIPT = """
import contextlib, json, os, socket, sys
attempts = []
def guard(name):
    def blocked(*a, **k):
        attempts.append(name)
        raise OSError("network blocked: " + name)
    return blocked
socket.socket.connect = guard("connect")
socket.getaddrinfo = guard("getaddrinfo")
socket.create_connection = guard("create_connection")
from cutmaster_ai.utils import visual_index as vi
if os.environ.get("NOFIX"):
    @contextlib.contextmanager
    def nothing(local_only):
        yield
    vi._hub_scope = nothing
vi.gemma_supported = lambda: True
result = {}
for model in ("google/embeddinggemma-2", "google/siglip2-base-patch16-224"):
    try:
        vi.load_embedder(model, "cpu", local_only=True)
    except vi.VisualIndexUnavailable as exc:
        result[model] = str(exc)[:300]
print(json.dumps({"attempts": attempts, "result": result}))
"""


def _run_no_connection_script(tmp_path, **extra_env):
    import sys

    empty = tmp_path / "emptyhf"  # no weights, and no cached agent-harness list either
    env = {
        **os.environ,
        "HF_HOME": str(empty),
        "HF_HUB_CACHE": str(empty / "hub"),
        "CUTMASTER_MODEL_CACHE": str(empty / "hub"),
        **extra_env,
    }
    env.pop("HF_HUB_OFFLINE", None)  # the variable would hide the bug: it is read at import
    out = subprocess.run(
        [sys.executable, "-c", _NO_CONNECTION_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_search_with_no_weights_makes_no_connection_at_all(tmp_path):
    """Run in a clean interpreter: Hugging Face asks the Hub about the agent harness while it builds
    a user-agent, which happened on a search with the weights missing. Sockets are blocked and every
    connection attempt is recorded."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    got = _run_no_connection_script(tmp_path)
    assert got["attempts"] == []
    assert len(got["result"]) == 2 and all(
        "cutmaster_index_clips" in v for v in got["result"].values()
    )


@pytest.mark.skipif(not os.environ.get("CUTMASTER_PROVE_NOFIX"), reason="shows the test can fail")
def test_the_no_connection_check_fails_without_the_fix(tmp_path):
    got = _run_no_connection_script(tmp_path, NOFIX="1")
    assert got["attempts"], "without the switch the load should have tried to connect"


def test_missing_packages_come_with_the_install_line_in_the_message():
    text = str(vi.VisualIndexUnavailable.missing(["torch", "torchvision"]))
    assert "missing: torch, torchvision" in text and "pip install 'cutmaster-ai[search]'" in text


def test_the_tools_raise_missing_packages_with_the_install_line(pool, monkeypatch):
    run_index()
    monkeypatch.setattr(vi, "status", lambda: {"available": False, "missing": ["torchvision"]})
    for call in (
        lambda: ls.cutmaster_index_clips(),
        lambda: mpt.cutmaster_search_clips("red", content=True),
    ):
        text = err(call)
        assert (
            text.startswith("VISUAL_INDEX_UNAVAILABLE")
            and "pip install 'cutmaster-ai[search]'" in text
        )


def test_offline_clips_are_counted_apart_and_get_no_index_advice(pool, local):
    run_index()
    for path in {c.props["File Path"] for c in pool.root.subs[0].clips}:  # every file goes offline
        os.remove(path)
    text = err(mpt.cutmaster_search_clips, "red", content=True, bin_path="Day1")
    assert text.startswith("ADDRESS_NOT_FOUND") and "offline" in text
    assert "cutmaster_index_clips" not in text


def test_nothing_searchable_text_is_readable_and_says_what_is_offline(local):
    with pytest.raises(vi.IndexNotBuilt) as exc:
        vi.raise_nothing_to_search(GEMMA, 3, 2, {BASE: 2, LARGE: 1})
    text = str(exc.value)
    assert f"2 under {BASE}" in text and f"1 under {LARGE}" in text and "{" not in text
    assert "2 more are offline" in text and "none of the 3 online" in text


def test_indexing_a_bin_with_no_footage_explains_instead_of_starting_a_job(pool):
    empty = pool.root.add(FFolder("Empty", uid="f-empty"))
    empty.put(FClip("a1", "tone.wav", "/x/tone.wav", "Audio"))
    empty.put(FClip("nofile", "nofile.mov", "", "Video"))
    text = err(ls.cutmaster_index_clips, bin_path="Empty")
    assert text.startswith("ADDRESS_NOT_FOUND") and "no video clips to index" in text
    assert "1 clip(s) have no file path" in text and jobs.list_jobs() == []


def test_a_recovered_index_is_flagged_on_a_search_result_too(pool, clips, monkeypatch):
    run_index()
    _write_active("{torn")
    out = json.loads(mpt.cutmaster_search_clips("red", content=True, limit=1))
    assert (
        out["index_recovered"] is True
        and "active.json was missing or unreadable" in out["index_note"]
    )
    assert out["model"] == BASE and out["matches"]
    run_index()  # an index run writes a whole file again
    assert "index_recovered" not in json.loads(
        mpt.cutmaster_search_clips("red", content=True, limit=1)
    )


def test_the_duplicate_thresholds_sit_between_the_measured_pairs():
    # different clips scored 0.78 (SigLIP) and 0.82 (gemma) at most; an 8 s trim 0.887 and 0.920
    assert 0.78 < vi.DUPLICATE_THRESHOLDS[BASE] < 0.887
    assert 0.82 < vi.DUPLICATE_THRESHOLDS[GEMMA] < 0.920
    assert vi.threshold_for("someorg/other") == vi.DEFAULT_THRESHOLD == 0.95
