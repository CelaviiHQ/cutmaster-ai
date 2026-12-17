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
from cutmaster_ai.workflows import local_search as ls

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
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

    def __init__(self, model, device, fail_on=(), local_only=False):
        self.model_name, self.device, self.fail_on = model, device, fail_on
        self.local_only, self.closed = local_only, False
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
        lambda model, device, local_only=False: FakeEmbedder(model, device, local_only=local_only),
    )
    monkeypatch.setattr(vi, "load_captioner", lambda model, device: FakeCaptioner(model, device))
    monkeypatch.setattr(
        vi, "pick_device", lambda request="auto": "cpu" if request == "auto" else request
    )
    monkeypatch.setattr(vi, "status", lambda: {"available": True, "missing": []})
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
    assert out["indexed"] == 5 and out["unindexed"] == 1  # the offline clip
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
    assert out["groups_found"] == 1 and out["clips_compared"] == 4 and out["unindexed"] == 1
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
