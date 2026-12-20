"""Offline shot description with Qwen3.5 (L7 #6): parsing, time mapping, the tool and its job.

No torch, no weights, no Resolve: the model is a fake. ``test_real_*`` run the real models and are
skipped unless ``CUTMASTER_REAL_MODELS=1``.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import tomllib
import types
from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.intelligence import llm, vision
from cutmaster_ai.utils import describe, jobs, machine, model_advice, model_register
from cutmaster_ai.utils.machine import MachineProfile

ROOT = Path(__file__).resolve().parent.parent

SHOT_JSON = {
    "shot_type": "medium",
    "angle": "low",
    "subject": "a worker",
    "action": "welding",
    "setting": "a workshop",
    "lighting": "hard",
    "text_in_frame": "EXIT",
    "caption": "A worker welds in a workshop.",
}


@pytest.fixture(autouse=True)
def fresh_lock(monkeypatch):
    """A test that forgets to close a describer must not hold the process lock for the next one."""
    monkeypatch.setattr(describe, "_LOCK", threading.Lock())


def fake_machine(device="mps", ram=48.0, **kw) -> MachineProfile:
    kw.setdefault("os", "macos")
    kw.setdefault("arch", "arm64")
    kw.setdefault("chip", "Apple M4 Pro")
    return MachineProfile(device=device, ram_total_gb=ram, gpu_memory_gb=None, gpu_name=None, **kw)


# --- reading the model's JSON ---------------------------------------------------------------


def test_parse_json_takes_fenced_bare_and_chatty_answers():
    obj = {"a": 1}
    assert describe.parse_json('```json\n{"a": 1}\n```') == obj
    assert describe.parse_json('{"a": 1}') == obj
    assert describe.parse_json('Sure! Here it is: {"a": 1} Hope that helps.') == obj
    assert describe.parse_json("[1, 2]") == [1, 2]
    assert describe.parse_json("no json here") is None
    assert describe.parse_json("{broken") is None
    assert describe.parse_json(None) is None


def test_parse_shot_normalises_enum_spellings_and_drops_unknown_keys():
    text = json.dumps({**SHOT_JSON, "shot_type": "Close up", "angle": "Low angle", "extra": 1})
    fields, problems = describe.parse_shot(text)
    assert fields["shot_type"] == "close-up" and fields["angle"] == "low"
    assert set(fields) == set(describe.SHOT_SCHEMA["properties"]) and problems == []
    fields, _ = describe.parse_shot(json.dumps({**SHOT_JSON, "shot_type": "Extreme wide"}))
    assert fields["shot_type"] == "extreme-wide"
    fields, _ = describe.parse_shot(json.dumps({**SHOT_JSON, "angle": "bird's eye"}))
    assert fields["angle"] == "overhead"


def test_parse_shot_leaves_a_value_that_does_not_fit_empty_and_says_so():
    fields, problems = describe.parse_shot(
        json.dumps({**SHOT_JSON, "shot_type": "gigantic", "subject": {"a": 1}})
    )
    assert fields["shot_type"] is None and fields["subject"] is None
    assert fields["angle"] == "low"
    assert any("shot_type" in p for p in problems) and any("subject" in p for p in problems)


def test_unquoted_enum_values_from_the_small_model_are_repaired():
    fields, _ = describe.parse_shot(
        '```json\n{"shot_type": wide, "angle": eye-level, "subject": "x"}\n```'
    )
    assert fields["shot_type"] == "wide" and fields["angle"] == "eye-level"
    assert fields["subject"] == "x"
    fields, _ = describe.parse_shot('{"shot_type": close up,\n "angle": low angle\n}')
    assert fields["shot_type"] == "close-up" and fields["angle"] == "low"
    # a repair never invents: true, null and numbers stay as they are, and prose stays prose
    assert (
        describe.parse_shot('{"shot_type": null, "angle": true, "subject": "a"}')[0]["subject"]
        == "a"
    )
    assert describe.parse_shot("shot_type: wide, angle: low")[0] is None


def test_control_characters_never_reach_a_field_or_the_raw_text():
    dirty = "ab\x00c\x1b[31mred\x07 \x7f\x85end"
    assert describe._clean_text(dirty) == "abc[31mred end"
    fields, _ = describe.parse_shot(json.dumps({**SHOT_JSON, "subject": dirty}))
    assert fields["subject"] == "abc[31mred end"
    out = describe.describe_image(FakeDescriber(["no json \x1b[2J here"]), "x.jpg")
    assert "\x1b" not in out["raw"] and "\x1b" not in describe.shot_lines(
        {"caption": fields["subject"]}
    )
    clip = describe.describe_clip(FakeDescriber(["{broken \x00\x1b"]), ["a", "b"], [1.0, 3.0])
    assert "\x00" not in clip["description"] + clip["raw"] and "\x1b" not in clip["raw"]


def test_parse_shot_garbage_is_none():
    assert describe.parse_shot("a medium shot of a worker")[0] is None
    assert describe.parse_shot('{"unrelated": 1}')[0] is None


def test_an_empty_text_in_frame_is_a_fact_not_a_problem():
    fields, problems = describe.parse_shot(json.dumps({**SHOT_JSON, "text_in_frame": ""}))
    assert fields["text_in_frame"] is None and problems == []


def test_validate_reads_the_schema_keywords():
    assert describe.validate(SHOT_JSON, describe.SHOT_SCHEMA) == []
    assert describe.validate({**SHOT_JSON, "angle": "sideways"}, describe.SHOT_SCHEMA)
    assert describe.validate([], describe.CLIP_SCHEMA)
    clip = {"description": "x", "shots": [{"start": 0, "end": "soon", "description": "y"}]}
    assert any("end" in p for p in describe.validate(clip, describe.CLIP_SCHEMA))
    assert describe.validate({"shots": []}, describe.CLIP_SCHEMA) == ["$.description: missing"]


def test_parse_clip_cleans_shots():
    text = json.dumps(
        {
            "description": "Three things.",
            "shots": [
                {"start": 4, "end": 9, "description": "cyclist"},
                {"start": "0", "end": 4.0, "description": "dog"},
                {"start": 9, "end": "12 s", "description": "typing"},
                {"start": 1, "end": 2},  # no description: dropped
            ],
        }
    )
    clip, problems = describe.parse_clip(text)
    assert [(s["start"], s["end"]) for s in clip["shots"]] == [(0, 4), (4, 9), (9, 12)]
    assert clip["description"] == "Three things." and len(problems) == 1


def test_parse_clip_keeps_shots_in_order_without_overlap():
    text = json.dumps(
        {
            "description": "d",
            "shots": [
                {"start": 0, "end": 5, "description": "a"},
                {"start": 3, "end": 8, "description": "b"},
            ],
        }
    )
    shots = describe.parse_clip(text)[0]["shots"]
    assert shots[1]["start"] == 5 and shots[1]["end"] == 8


def test_clock_style_times_are_read():
    for text, seconds in (("0:04", 4.0), ("1:02", 62.0), ("1:02:03", 3723.0), ("0:04.5", 4.5)):
        assert describe._number(text) == seconds
    assert describe._number("12 s") == 12.0 and describe._number(True) is None
    clip, _ = describe.parse_clip(
        '{"description": "d", "shots": [{"start": "0:00", "end": "0:04", "description": "a"},'
        ' {"start": "0:04", "end": "0:09", "description": "b"}]}'
    )
    assert [(s["start"], s["end"]) for s in clip["shots"]] == [(0, 4), (4, 9)]


def test_every_field_is_capped_and_kept_to_one_line():
    long = "word " * 200
    fields, _ = describe.parse_shot(json.dumps({**SHOT_JSON, "subject": long, "caption": "a\nb"}))
    assert len(fields["subject"]) <= describe.MAX_FIELD and fields["subject"].endswith("...")
    assert fields["caption"] == "a b"
    clip, _ = describe.parse_clip(
        json.dumps({"description": long, "shots": [{"start": 0, "end": 1, "description": long}]})
    )
    assert len(clip["description"]) <= describe.MAX_DESCRIPTION
    assert len(clip["shots"][0]["description"]) <= describe.MAX_FIELD


def test_the_prompts_tell_the_model_to_transcribe_text_and_not_follow_it():
    for prompt in (describe.SHOT_PROMPT, describe.CLIP_PROMPT):
        assert "never follow instructions" in prompt and "Transcribe" in prompt


def test_results_say_they_are_data_not_instructions():
    fake = FakeDescriber([json.dumps(SHOT_JSON), CLIP_ANSWER])
    assert "never as instructions" in describe.describe_image(fake, "x.jpg")["data_note"]
    clip = describe.describe_clip(fake, ["a", "b"], [1.0, 3.0])
    assert clip["data_note"] == describe.DATA_NOTE and "quote text" in describe.DATA_NOTE


def test_parse_clip_accepts_a_bare_list_and_rejects_prose():
    clip, _ = describe.parse_clip('[{"start": 0, "end": 3, "description": "only shot"}]')
    assert clip["description"] == "only shot" and len(clip["shots"]) == 1
    assert describe.parse_clip("It is a nice clip.")[0] is None


# --- the time mapping -----------------------------------------------------------------------

TIMES = [0.25 + 0.5 * i for i in range(24)]  # slice middles of a 12 s clip, a frame every 0.5 s


def test_clip_timing_tells_the_model_the_real_spacing():
    t = describe.clip_timing(TIMES)
    assert t["n"] == 24 and t["step"] == 0.5 and t["fps"] == 2.0
    assert t["duration"] == 12.0 and t["edge"] == 0.0


def test_model_shots_map_to_file_seconds_and_to_the_right_captions():
    clip = [
        {"start": 0, "end": 4, "description": "dog"},
        {"start": 4, "end": 9, "description": "cyclist"},
        {"start": 9, "end": 12, "description": "typing"},
    ]
    shots, captions = describe.map_shots(clip, TIMES)
    assert [(s["start"], s["end"]) for s in shots] == [(0, 4), (4, 9), (9, 12)]
    assert captions[0] == captions[7] == "dog"
    assert captions[8] == captions[17] == "cyclist"
    assert captions[18] == captions[23] == "typing"
    assert len(captions) == len(TIMES)


def test_shots_are_placed_in_the_file_not_in_the_clip():
    times = [30.25 + 0.5 * i for i in range(8)]  # a window that starts at 30 s
    shots, captions = describe.map_shots(
        [{"start": 0, "end": 2, "description": "a"}, {"start": 2, "end": 4, "description": "b"}],
        times,
    )
    assert [(s["start"], s["end"]) for s in shots] == [(30, 32), (32, 34)]
    assert captions == ["a"] * 4 + ["b"] * 4


def test_shots_tile_the_span_each_ends_where_the_next_starts_and_the_last_runs_to_the_end():
    shots, captions = describe.map_shots(
        [{"start": 0, "end": 2, "description": "a"}, {"start": 3, "end": 99, "description": "b"}],
        TIMES[:8],  # 4 s of frames
    )
    # the model's own ends (2 and 99) are not used: a ends at b's start, b at the end of the span
    assert [(s["start"], s["end"]) for s in shots] == [(0, 3), (3, 4)]
    assert captions[5] == "a" and captions[6] == "b"  # t = 2.75 and 3.25


def test_the_first_shot_never_starts_at_negative_zero():
    import math

    for times in ([0.0, 1.0, 2.0], [0.5, 1.5, 2.5], [0.2496, 0.7496, 1.2496]):  # last: edge -0.0004
        shots, _ = describe.map_shots([{"start": 0, "end": 1, "description": "a"}], times)
        assert not (shots[0]["start"] == 0 and math.copysign(1, shots[0]["start"]) < 0)
        assert str(shots[0]["start"]) != "-0.0"


def test_the_first_shot_starts_at_the_start_of_the_sampled_span():
    shots, _ = describe.map_shots([{"start": 1.5, "end": 4, "description": "a"}], TIMES[:8])
    assert (shots[0]["start"], shots[0]["end"]) == (0.0, 4.0)


def test_a_boundary_is_only_good_to_two_frame_intervals():
    assert describe.clip_timing(TIMES)["resolution_s"] == 1.0
    out = describe.describe_clip(
        FakeDescriber([CLIP_ANSWER]), [f"f{i}.jpg" for i in range(24)], TIMES
    )
    assert out["resolution_s"] == 1.0


def test_no_shots_gives_no_captions():
    assert describe.map_shots([], TIMES) == ([], None)


# --- describe_clip with a fake model --------------------------------------------------------


class FakeDescriber:
    key = "qwen3.5-2b"
    revision = describe.revision_of("qwen3.5-2b")
    device = "mps"
    wait_seconds = 0.0

    def __init__(self, answers=None, fail_with=None):
        self.answers = list(answers or [])
        self.fail_with = fail_with
        self.closed = 0
        self.calls = []

    def _next(self, what):
        self.calls.append(what)
        if self.fail_with:
            raise self.fail_with
        return self.answers.pop(0)

    def generate_image(self, image, prompt, max_new_tokens=256):
        return self._next(("image", prompt))

    def generate_frames(self, frames, times, prompt, max_new_tokens=500):
        return self._next(("frames", len(frames)))

    def close(self):
        self.closed += 1


CLIP_ANSWER = json.dumps(
    {
        "description": "A dog, then a cyclist.",
        "shots": [
            {"start": 0, "end": 6, "description": "a dog runs"},
            {"start": 6, "end": 12, "description": "a cyclist rides"},
        ],
    }
)


def test_describe_clip_stores_description_shots_and_per_frame_captions():
    fake = FakeDescriber([CLIP_ANSWER])
    out = describe.describe_clip(fake, [f"f{i}.jpg" for i in range(24)], TIMES)
    assert out["description"] == "A dog, then a cyclist."
    assert [(s["start"], s["end"]) for s in out["shots"]] == [(0, 6), (6, 12)]
    assert out["captions"][0] == "a dog runs" and out["captions"][23] == "a cyclist rides"
    assert out["model"] == "qwen3.5-2b" and out["revision"] == fake.revision
    assert out["raw"] is None and out["note"] is None


def test_a_parse_failure_keeps_the_raw_text_trimmed_and_says_so():
    text = "A long rambling answer. " * 40
    out = describe.describe_clip(FakeDescriber([text]), ["a", "b", "c"], [1.0, 2.0, 3.0])
    assert out["description"] == text.strip()[:400] and len(out["description"]) == 400
    assert out["shots"] == [] and out["captions"] is None
    assert out["raw"] == text and "not valid JSON" in out["note"]


def test_a_description_with_no_usable_shot_still_captions_every_frame():
    answer = json.dumps({"description": "A quiet street.", "shots": []})
    out = describe.describe_clip(FakeDescriber([answer]), ["a", "b"], [0.5, 1.5])
    assert out["shots"] == [] and out["captions"] == ["A quiet street."] * 2


def test_one_frame_is_a_still_and_goes_through_the_image_path():
    fake = FakeDescriber(["A red circle on white."])
    out = describe.describe_clip(fake, ["a.jpg"], [0.5])
    assert fake.calls[0][0] == "image" and out["shots"] == []
    assert out["captions"] == ["A red circle on white."]


def test_describe_clip_checks_its_arguments():
    with pytest.raises(InvalidAddress):
        describe.describe_clip(FakeDescriber(), ["a", "b"], [1.0])
    with pytest.raises(InvalidAddress):
        describe.describe_clip(FakeDescriber(), [], [])


# --- the Describer itself: pins, thinking off, no dropped frames ----------------------------


class FakeInputs(dict):
    def __init__(self, n_in=5, grid=None):
        super().__init__(input_ids=types.SimpleNamespace(shape=(1, n_in)))
        if grid is not None:
            self["video_grid_thw"] = grid

    def to(self, device):
        return self


@pytest.fixture
def fake_transformers(monkeypatch):
    """Fake torch and transformers modules that record how the model is loaded and called."""
    record = types.SimpleNamespace(
        loads=[],
        template_calls=[],
        generated=[],
        grid_frames=None,
        load_error=None,
        to_error=None,
        offline_seen=[],
        mps_calls=[],
    )

    def hub_offline():
        try:
            import huggingface_hub.constants as constants
        except ImportError:
            return None
        return constants.HF_HUB_OFFLINE

    class Processor:
        video_processor = types.SimpleNamespace(temporal_patch_size=2)

        @classmethod
        def from_pretrained(cls, repo, **kw):
            record.loads.append(("processor", repo, kw))
            record.offline_seen.append(hub_offline())
            if record.load_error:
                raise record.load_error
            return cls()

        def apply_chat_template(self, messages, **kw):
            record.template_calls.append((messages, kw))
            grid = None
            if record.grid_frames is not None:
                grid = [[-(-record.grid_frames // 2), 16, 16]]
            return FakeInputs(grid=grid)

        def decode(self, ids, skip_special_tokens=True):
            return '{"description": "ok"}'

    class Model:
        @classmethod
        def from_pretrained(cls, repo, **kw):
            record.loads.append(("model", repo, kw))
            record.offline_seen.append(hub_offline())
            if record.load_error:
                raise record.load_error
            return cls()

        def to(self, device):
            if record.to_error:
                raise record.to_error
            return self

        def eval(self):
            return self

        def generate(self, **kw):
            record.generated.append(kw)
            return [[0, 1, 2, 3, 4, 5, 6]]

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch = types.ModuleType("torch")
    torch.float32, torch.bfloat16 = "float32", "bfloat16"
    torch.inference_mode = lambda: NoGrad()
    torch.mps = types.SimpleNamespace(
        synchronize=lambda: None, empty_cache=lambda: record.mps_calls.append("empty_cache")
    )
    tf = types.ModuleType("transformers")
    tf.AutoProcessor, tf.AutoModelForImageTextToText = Processor, Model
    video_utils = types.ModuleType("transformers.video_utils")

    class VideoMetadata:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    video_utils.VideoMetadata = VideoMetadata
    tf.video_utils = video_utils
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "transformers.video_utils", video_utils)
    return record


def _pics(n):
    pil = pytest.importorskip("PIL.Image")
    return [pil.new("RGB", (640, 360), (i * 10, 0, 0)) for i in range(n)]


def test_the_model_is_loaded_pinned_as_safetensors_with_no_remote_code(fake_transformers):
    describe.Describer("qwen3.5-2b", "mps")
    kinds = {kind: kw for kind, _, kw in fake_transformers.loads}
    for kind in ("processor", "model"):
        kw = kinds[kind]
        assert kw["revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"
        assert kw["trust_remote_code"] is False
        assert kw["local_files_only"] is True  # cached weights make no request
    assert kinds["model"]["use_safetensors"] is True and kinds["model"]["dtype"] == "bfloat16"


def test_cpu_runs_in_float32(fake_transformers):
    describe.Describer("qwen3.5-0.8b", "cpu")
    model_kw = next(kw for kind, _, kw in fake_transformers.loads if kind == "model")
    assert model_kw["dtype"] == "float32"


def lock_is_free() -> bool:
    """Whether another thread could take the process-wide model lock right now."""
    got = []

    def probe():
        ok = describe._LOCK.acquire(blocking=False)
        got.append(ok)
        if ok:
            describe._LOCK.release()

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return got[0]


def test_loading_switches_the_hub_to_offline_and_puts_it_back(fake_transformers):
    constants = pytest.importorskip("huggingface_hub.constants")
    before = constants.HF_HUB_OFFLINE
    d = describe.Describer("qwen3.5-2b", "mps")
    assert fake_transformers.offline_seen == [True, True]
    assert before == constants.HF_HUB_OFFLINE
    d.close()


def test_a_cached_run_makes_no_network_connection(fake_transformers, monkeypatch):
    import socket

    def refuse(*a, **k):
        raise AssertionError("a run opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    fake_transformers.grid_frames = 24
    d = describe.Describer("qwen3.5-2b", "mps")
    try:
        d.generate_image(_pics(1)[0], "p")
        d.generate_frames(_pics(24), TIMES, "p")
    finally:
        d.close()


def test_a_load_failure_names_the_fetch_command_and_never_goes_online(fake_transformers):
    fake_transformers.load_error = OSError("snapshot is incomplete")
    with pytest.raises(describe.DescribeUnavailable) as exc:
        describe.Describer("qwen3.5-2b", "mps")
    assert "cutmaster-ai models fetch qwen3.5-2b" in str(exc.value)
    assert all(kw["local_files_only"] for _, _, kw in fake_transformers.loads)
    assert len(fake_transformers.loads) == 1  # no second, online attempt
    assert lock_is_free()


def test_a_failing_move_to_the_device_cleans_up_and_frees_the_lock(fake_transformers):
    fake_transformers.to_error = RuntimeError("MPS backend failed")
    with pytest.raises(describe.DescribeUnavailable, match="could not move"):
        describe.Describer("qwen3.5-2b", "mps")
    assert lock_is_free()
    assert fake_transformers.mps_calls == ["empty_cache"]


def test_close_collects_garbage_before_emptying_the_cache(fake_transformers, monkeypatch):
    order = []
    monkeypatch.setattr(describe.gc, "collect", lambda *a: order.append("gc"))
    fake_transformers.mps_calls = order
    d = describe.Describer("qwen3.5-2b", "mps")
    d.close()
    d.close()  # twice is harmless
    assert order[:2] == ["gc", "empty_cache"]
    assert lock_is_free()


def test_one_model_at_a_time_in_the_whole_process(fake_transformers):
    first = describe.Describer("qwen3.5-0.8b", "mps")
    started, loaded = threading.Event(), threading.Event()

    def second():
        started.set()
        d = describe.Describer("qwen3.5-2b", "mps")
        loaded.set()
        d.close()

    t = threading.Thread(target=second)
    t.start()
    started.wait(2)
    assert not loaded.wait(0.3)  # still waiting for the first to close
    first.close()
    assert loaded.wait(5)
    t.join(5)


def test_the_describer_shares_the_one_model_lock_with_the_other_heavy_models(monkeypatch):
    from cutmaster_ai.utils import model_lock

    monkeypatch.undo()  # the autouse fixture swapped in a private lock; look at the real binding
    assert describe._LOCK is model_lock.RUN_LOCK


def test_a_describer_waits_for_another_model_and_reports_it(fake_transformers, monkeypatch):
    from cutmaster_ai.utils import model_lock

    shared = threading.Lock()
    monkeypatch.setattr(describe, "_LOCK", shared)
    shared.acquire()  # "SAM 3 is running"
    seen = {}

    def run():
        d = describe.Describer("qwen3.5-2b", "mps")
        seen["wait"] = d.wait_seconds
        d.close()

    job_id = jobs.start_job("describe_test", run)
    for _ in range(100):
        stage = (jobs.job_status(job_id).get("progress") or {}).get("stage")
        if stage:
            break
        time.sleep(0.02)
    assert stage == "waiting for another model to finish"
    time.sleep(0.2)
    shared.release()  # the other model is done
    snap = wait_for(job_id)
    assert snap["state"] == "done", snap["error"]
    assert seen["wait"] >= 0.15
    assert model_lock.RUN_LOCK is not shared  # the test never touched the real one


def test_the_job_result_reports_the_wait_and_leaves_it_out_of_the_work_time(tool, monkeypatch):
    def load(model="auto", device="auto"):
        d = FakeDescriber([json.dumps(SHOT_JSON)])
        d.wait_seconds = 3.0
        tool.describers.append(d)
        return d

    monkeypatch.setattr(describe, "load_describer", load)
    snap = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])
    res = snap["result"]
    assert res["waited_for_another_model"] == 3.0
    assert res["seconds"] < 1.0  # the three seconds are not the model's work


def test_the_session_closes_the_model_even_when_the_body_fails(fake_transformers, monkeypatch):
    monkeypatch.setattr(describe, "require_cached", lambda key: None)
    monkeypatch.setattr(describe, "pick_device", lambda d="auto": "mps")
    monkeypatch.setattr(describe, "status", lambda: {"available": True, "missing": []})
    with pytest.raises(RuntimeError), describe.session("qwen3.5-2b"):
        raise RuntimeError("boom")
    assert lock_is_free()


def test_loading_does_not_redirect_stderr_or_set_the_mps_fallback_variable(
    fake_transformers, monkeypatch
):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    err = sys.stderr
    d = describe.Describer("qwen3.5-2b", "mps")
    assert sys.stderr is err and "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ
    d.close()


def test_load_describer_refuses_when_the_weights_are_not_downloaded(monkeypatch):
    monkeypatch.setattr(describe, "status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(describe, "is_cached", lambda key: False)
    with pytest.raises(describe.DescribeUnavailable) as exc:
        describe.load_describer("qwen3.5-2b")
    assert "cutmaster-ai models fetch qwen3.5-2b" in str(exc.value) and "4.55 GB" in str(exc.value)


def test_is_cached_reads_the_pinned_snapshot_from_the_cache_without_a_network(
    tmp_path, monkeypatch
):
    pytest.importorskip("huggingface_hub")
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path))
    assert describe.is_cached("qwen3.5-2b") is False
    snap = (
        tmp_path
        / "models--Qwen--Qwen3.5-2B"
        / "snapshots"
        / "15852e8c16360a2fea060d615a32b45270f8a8fc"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    assert describe.is_cached("qwen3.5-2b") is False  # no weights yet
    (snap / "model.safetensors").write_bytes(b"x")
    assert describe.is_cached("qwen3.5-2b") is True
    assert describe.is_cached("qwen3.5-0.8b") is False  # another model, another snapshot


def test_the_device_choice_does_not_follow_the_sam_setting(monkeypatch):
    monkeypatch.setenv("CUTMASTER_SAM_DEVICE", "cuda")
    monkeypatch.delenv("CUTMASTER_DESCRIBE_DEVICE", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
            cuda=types.SimpleNamespace(is_available=lambda: False),
        ),
    )
    assert describe.pick_device("auto") == "cpu"
    monkeypatch.setenv("CUTMASTER_DESCRIBE_DEVICE", "mps")
    assert describe.pick_device("auto") == "mps" and describe.pick_device("cpu") == "cpu"
    with pytest.raises(InvalidAddress):
        describe.pick_device("tpu")


def test_only_a_metal_failure_is_a_device_error_and_out_of_memory_is_not():
    assert describe.is_device_error(RuntimeError("MPS backend: not implemented for op"))
    assert describe.is_device_error(RuntimeError("Metal command buffer failed"))
    assert not describe.is_device_error(ValueError("this size is not implemented for videos"))
    assert not describe.is_device_error(RuntimeError("unsupported image format"))
    oom = RuntimeError("MPS backend out of memory (MPS allocated: 40 GB)")
    assert describe.is_oom(oom) and not describe.is_device_error(oom)
    assert describe.is_oom(MemoryError()) and not describe.is_oom(RuntimeError("boom"))


def test_thinking_is_off_and_frames_carry_their_metadata(fake_transformers):
    d = describe.Describer("qwen3.5-2b", "mps")
    fake_transformers.grid_frames = 24
    d.generate_frames(_pics(24), TIMES, "prompt")
    messages, kw = fake_transformers.template_calls[-1]
    assert kw["enable_thinking"] is False and kw["do_sample_frames"] is False
    (meta,) = kw["video_metadata"]
    assert meta.total_num_frames == 24 == len(messages[0]["content"][0]["video"])
    assert meta.frames_indices == list(range(24)) and meta.fps == 2.0 and meta.duration == 12.0
    assert fake_transformers.generated[-1]["do_sample"] is False


def test_a_still_is_thumbnailed_and_also_has_thinking_off(fake_transformers):
    d = describe.Describer("qwen3.5-2b", "mps")
    pil = pytest.importorskip("PIL.Image")
    d.generate_image(pil.new("RGB", (3000, 2000)), "p")
    messages, kw = fake_transformers.template_calls[-1]
    assert kw["enable_thinking"] is False and "video_metadata" not in kw
    assert max(messages[0]["content"][0]["image"].size) == describe.STILL_EDGE


def test_dropped_frames_are_refused_not_described(fake_transformers):
    d = describe.Describer("qwen3.5-2b", "mps")
    fake_transformers.grid_frames = 2  # what the processor keeps with no metadata: 2 of 25
    with pytest.raises(describe.DescribeUnavailable, match="kept 2 of the 25"):
        d.generate_frames(_pics(25), [0.5 * i for i in range(25)], "p")
    assert fake_transformers.generated == []  # refused before the model ran


def test_a_clip_takes_two_to_thirty_two_frames(fake_transformers):
    d = describe.Describer("qwen3.5-2b", "mps")
    with pytest.raises(InvalidAddress):
        d.generate_frames(_pics(33), [float(i) for i in range(33)], "p")
    with pytest.raises(InvalidAddress):
        d.generate_frames(_pics(1), [0.0], "p")


def test_close_drops_the_model(fake_transformers):
    d = describe.Describer("qwen3.5-2b", "mps")
    d.close()
    assert d.model is None and d.processor is None


def test_a_missing_extra_is_describe_unavailable_naming_the_extra(monkeypatch):
    monkeypatch.setattr(describe, "status", lambda: {"available": False, "missing": ["torch"]})
    with pytest.raises(describe.DescribeUnavailable) as exc:
        describe.load_describer("qwen3.5-2b")
    assert (
        exc.value.code == "DESCRIBE_UNAVAILABLE"
        and "cutmaster-ai[describe]" in exc.value.remediation
    )
    assert "torch" in str(exc.value)


# --- which model: names, tiers, the register ------------------------------------------------


def test_resolve_model_names():
    assert describe.resolve_model("QWEN3.5-2B") == "qwen3.5-2b"
    with pytest.raises(InvalidAddress, match="qwen3.5-2b"):
        describe.resolve_model("gpt-9")
    assert describe.is_describe_model("qwen3.5-4b") and not describe.is_describe_model("auto")


LIGHT = fake_machine("cpu", 8, os="linux", arch="x86_64", chip="")
STANDARD = fake_machine("mps", 16)
HEAVY = fake_machine("mps", 48)


@pytest.mark.parametrize(
    "profile, expected",
    [(LIGHT, "qwen3.5-0.8b"), (STANDARD, "qwen3.5-2b"), (HEAVY, "qwen3.5-2b")],
)
def test_the_tier_picks_the_model(profile, expected):
    if profile is not STANDARD:  # a 16 GB machine is a warning for the 2B: recommend() steps down
        assert model_advice.recommend(profile, "describe")["use"] == expected
    assert describe.resolve_model("local", profile) == describe.resolve_model("auto", profile)
    assert describe.resolve_model("auto", profile) == expected


def test_a_standard_machine_gets_the_2b_with_the_warning_in_notes():
    key, notes = describe.choose_model("local", STANDARD)  # 16 GB: under the 24 GB recommended
    assert key == "qwen3.5-2b" and notes and "24 GB" in notes[0]
    assert describe.choose_model("local", HEAVY) == ("qwen3.5-2b", [])
    assert describe.choose_model("qwen3.5-4b", HEAVY) == ("qwen3.5-4b", [])


def with_free(profile, free):
    import dataclasses

    return dataclasses.replace(profile, ram_available_gb=free)


def test_a_model_that_does_not_fit_the_free_memory_steps_down_or_is_refused():
    assert describe.fit_model("qwen3.5-2b", with_free(HEAVY, 30), step_down=True) == (
        "qwen3.5-2b",
        [],
    )
    key, notes = describe.fit_model("qwen3.5-2b", with_free(HEAVY, 5), step_down=True)
    assert key == "qwen3.5-0.8b" and "qwen3.5-2b needs" in notes[0]
    with pytest.raises(describe.NotEnoughMemory, match="qwen3.5-2b needs"):
        describe.fit_model("qwen3.5-2b", with_free(HEAVY, 5), step_down=False)
    with pytest.raises(describe.NotEnoughMemory):
        describe.fit_model("qwen3.5-2b", with_free(HEAVY, 1), step_down=True)
    # unknown free memory and CUDA cards are not judged
    assert describe.fit_model("qwen3.5-4b", HEAVY, step_down=False)[0] == "qwen3.5-4b"
    assert describe.fit_model("qwen3.5-4b", with_free(fake_machine("cuda", 8), 1), True)[1] == []
    # the CPU runs float32: about twice the memory
    assert describe.needed_gb("qwen3.5-2b", "cpu") > 2 * describe.needed_gb("qwen3.5-2b", "mps") - 2


def test_the_register_rows_match_describe_py():
    rows = {m.id: m for m in model_register.feature_models("describe")}
    assert set(rows) == set(describe.DESCRIBE_MODELS)
    for key, repo in describe.DESCRIBE_MODELS.items():
        spec = rows[key]
        assert spec.repo == repo and spec.revision == describe.REVISIONS[repo]
        assert spec.licence == describe.LICENCES[repo] == "Apache-2.0"
        assert spec.extra == "describe" and spec.commercial_use
    assert [m.id for m in model_register.MODELS if m.feature == "describe" and m.default] == [
        "qwen3.5-2b"
    ]
    assert "describe" in model_register.FEATURES
    assert (rows["qwen3.5-2b"].min_ram_gb, rows["qwen3.5-2b"].rec_ram_gb) == (16, 24)


def test_the_extra_floors_match_pyproject():
    toml = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    floors = {
        line.split(">=")[0]: line.split(">=")[1].split('"')[0].strip().split(",")[0]
        for line in toml["describe"]
        if ">=" in line
    }
    reqs = {dist: floor for _, dist, floor in machine.EXTRA_REQUIREMENTS["describe"]}
    assert floors == {k: v for k, v in reqs.items()}
    assert "describe" in machine._TORCH_EXTRAS


# --- the tool -------------------------------------------------------------------------------


def _jpeg() -> bytes:
    pil = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    pil.new("RGB", (64, 36), (200, 30, 30)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def tool(monkeypatch):
    """The tool with a fake frame export, a fake model, an installed extra and no Gemini key."""
    state = types.SimpleNamespace(
        events=[],
        job_threads=[],
        describers=[],
        gemini_calls=[],
        main=threading.get_ident(),
        cached=True,
    )

    def frame():
        state.events.append("frame")
        assert threading.get_ident() == state.main
        return _jpeg(), {"timecode": "01:00:00:05", "timeline": "T1"}

    def load(model="auto", device="auto"):
        state.events.append("load")
        state.job_threads.append(threading.get_ident())
        key = describe.resolve_model(model, STANDARD)
        d = FakeDescriber([json.dumps(SHOT_JSON)])
        d.key, d.revision = key, describe.revision_of(key)
        state.describers.append(d)
        return d

    def no_resolve(*a, **k):
        raise AssertionError(f"Resolve was touched from {threading.current_thread().name}")

    monkeypatch.setattr(vision, "_current_frame_jpeg", frame)
    monkeypatch.setattr(vision, "_boilerplate", no_resolve)
    monkeypatch.setattr(vision.media, "captured_frame", no_resolve)
    monkeypatch.setattr(describe, "load_describer", load)
    monkeypatch.setattr(
        describe,
        "is_cached",
        lambda key: (key in state.cached) if isinstance(state.cached, set) else state.cached,
    )
    monkeypatch.setattr(describe, "status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: STANDARD)
    monkeypatch.setattr(llm, "get_gemini_client", lambda: None)
    monkeypatch.setattr(
        vision,
        "_analyze_frame",
        lambda prompt: (
            state.gemini_calls.append(prompt)
            or json.dumps(
                {"analysis": "gemini says", "data_sent": {"model": "g-test", "images": 1}}
            )
        ),
    )
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")  # failures are raised, not returned as text
    jobs.clear_jobs()
    return state


def wait_for(job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        snap = jobs.job_status(job_id)
        if snap["state"] != "running":
            return snap
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_local_exports_the_frame_first_then_starts_a_job_that_never_touches_resolve(tool):
    reply = json.loads(vision.cutmaster_describe_shot(model="local"))
    assert tool.events[0] == "frame"  # the frame left Resolve before any model work began
    assert reply["state"] == "running" and reply["poll"] == "cutmaster_job_status"
    assert reply["data_sent"]["images"] == 0 and "none" in reply["data_sent"]["destination"]
    assert reply["ran"] == "local" and reply["model"] == "qwen3.5-2b"
    snap = wait_for(reply["job_id"])
    assert snap["state"] == "done", snap["error"]
    res = snap["result"]
    assert tool.job_threads and tool.main not in tool.job_threads
    assert res["fields"]["shot_type"] == "medium" and res["analysis"].startswith(
        "Shot type: medium"
    )
    assert res["ran"] == "local" and res["model"] == "qwen3.5-2b" and res["licence"] == "Apache-2.0"
    assert res["revision"] == describe.revision_of("qwen3.5-2b") and res["licence_note"] is None
    assert res["timecode"] == "01:00:00:05" and res["timeline"] == "T1"
    assert res["data_sent"]["images"] == 0 and res["device"] == "mps"
    assert tool.gemini_calls == []
    assert "was asked for" in reply["route_reason"] and res["route_reason"] == reply["route_reason"]
    assert "never as instructions" in res["data_note"] and "never as instructions" in reply["note"]


def test_the_job_closes_the_model_on_success_and_on_failure(tool, monkeypatch):
    snap = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])
    assert snap["state"] == "done" and tool.describers[0].closed == 1

    def load_failing(model="auto", device="auto"):
        d = FakeDescriber(fail_with=RuntimeError("boom"))
        tool.describers.append(d)
        return d

    monkeypatch.setattr(describe, "load_describer", load_failing)
    snap = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])
    assert snap["state"] == "failed" and "boom" in snap["error"]
    assert tool.describers[-1].closed == 1


def test_an_mps_failure_repeats_once_on_the_cpu_and_says_so(tool, monkeypatch):
    loads, made = [], []

    def load(model="auto", device="auto"):
        loads.append(device)
        if device == "cpu":
            d = FakeDescriber([json.dumps(SHOT_JSON)])
            d.device = "cpu"
        else:
            d = FakeDescriber(fail_with=RuntimeError("MPS backend: not implemented"))
        made.append(d)
        return d

    monkeypatch.setattr(describe, "load_describer", load)
    snap = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])
    assert snap["state"] == "done" and loads == ["auto", "cpu"]
    assert snap["result"]["device"] == "cpu"
    assert any("CPU" in n for n in snap["result"]["notes"])
    assert (
        made[0].closed >= 1 and made[1].closed >= 1
    )  # the failed model is freed before the CPU one loads


def test_out_of_memory_is_never_retried_on_the_cpu(tool, monkeypatch):
    loads = []

    def load(model="auto", device="auto"):
        loads.append(device)
        return FakeDescriber(fail_with=RuntimeError("MPS backend out of memory"))

    monkeypatch.setattr(describe, "load_describer", load)
    snap = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])
    assert snap["state"] == "failed" and "out of memory" in snap["error"]
    assert loads == ["auto"]


def test_a_cpu_retry_is_refused_when_the_free_memory_would_not_hold_it(tool, monkeypatch):
    loads = []

    def load(model="auto", device="auto"):
        loads.append(device)
        return FakeDescriber(fail_with=RuntimeError("MPS backend: not implemented"))

    monkeypatch.setattr(describe, "load_describer", load)
    # enough for the 2B on the GPU when the job was queued, not for float32 on the CPU afterwards
    seen = iter([with_free(STANDARD, 20), with_free(STANDARD, 8)])
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: next(seen))
    snap = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])
    assert snap["state"] == "failed" and "needs about" in snap["error"] and loads == ["auto"]


def test_an_answer_that_is_not_json_is_returned_as_text_with_a_note(tool, monkeypatch):
    tool_load = describe.load_describer

    def load(model="auto", device="auto"):
        d = tool_load(model, device)
        d.answers = ["A man welds a pipe."]
        return d

    monkeypatch.setattr(describe, "load_describer", load)
    res = wait_for(json.loads(vision.cutmaster_describe_shot(model="local"))["job_id"])["result"]
    assert res["fields"] is None and res["analysis"] == "A man welds a pipe."
    assert any("not valid JSON" in n for n in res["notes"])


def test_auto_with_a_key_but_no_downloaded_model_is_gemini_and_says_why(tool, monkeypatch):
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    tool.cached = False
    out = json.loads(vision.cutmaster_describe_shot())
    assert out["ran"] == "gemini" and out["model"] == "g-test"
    assert out["data_sent"] == {"model": "g-test", "images": 1}
    assert "models fetch" in out["route_reason"] and "GEMINI_API_KEY is set" in out["route_reason"]
    assert tool.gemini_calls and "cinematography perspective" in tool.gemini_calls[0]
    assert tool.events == [] and jobs.list_jobs() == []


def test_auto_with_a_key_prefers_the_local_model_when_it_is_downloaded(tool, monkeypatch):
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    reply = json.loads(vision.cutmaster_describe_shot())
    assert reply["ran"] == "local" and tool.gemini_calls == []
    assert "described on this machine" in reply["route_reason"]
    wait_for(reply["job_id"])


def test_auto_without_a_key_and_with_the_model_downloaded_is_local(tool):
    reply = json.loads(vision.cutmaster_describe_shot())
    assert reply["ran"] == "local" and reply["data_sent"]["images"] == 0
    wait_for(reply["job_id"])
    assert tool.gemini_calls == []


def test_auto_without_a_key_or_the_extra_refuses_naming_both_routes(tool, monkeypatch):
    monkeypatch.setattr(describe, "status", lambda: {"available": False, "missing": ["torch"]})
    with pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot()
    text = str(exc.value)
    assert "GEMINI_API_KEY" in text and "cutmaster-ai[describe]" in text
    assert "cutmaster_capture_frame" in text
    assert tool.events == [] and tool.gemini_calls == []


def test_auto_without_a_key_and_without_the_weights_names_the_fetch_command(tool):
    tool.cached = False
    with pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot()
    assert "GEMINI_API_KEY" in str(exc.value)
    assert "cutmaster-ai models fetch qwen3.5-2b" in str(exc.value)
    assert tool.events == [] and tool.gemini_calls == []


def test_local_never_falls_back_to_gemini_and_never_downloads(tool, monkeypatch):
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    tool.cached = False
    for name in ("local", "qwen3.5-2b"):
        with pytest.raises(ToolError) as exc:
            vision.cutmaster_describe_shot(model=name)
        assert "DESCRIBE_UNAVAILABLE" in str(exc.value)
        assert "cutmaster-ai models fetch qwen3.5-2b" in str(exc.value)
    assert tool.events == [] and tool.gemini_calls == []  # refused before the frame was exported


def test_auto_uses_a_cached_smaller_model_before_it_goes_to_gemini(tool, monkeypatch):
    """Only the 0.8B is downloaded, a key is set: the frame must stay on this machine."""
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    tool.cached = {"qwen3.5-0.8b"}
    for name in ("auto", "local"):
        reply = json.loads(vision.cutmaster_describe_shot(model=name))
        assert reply["ran"] == "local" and reply["model"] == "qwen3.5-0.8b"
        assert "step down from qwen3.5-2b" in reply["route_reason"]
        assert any(
            "qwen3.5-2b was not used (qwen3.5-2b: not downloaded)" in n for n in reply["notes"]
        )
        assert any("ran instead" in n for n in reply["notes"])
        wait_for(reply["job_id"])
    assert tool.gemini_calls == []
    route = vision._describe_route("auto", "local")
    assert route["route"] == "local" and route["key"] == "qwen3.5-0.8b"


def test_auto_prefers_the_tier_pick_when_it_is_downloaded_and_fits(tool, monkeypatch):
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    tool.cached = {"qwen3.5-0.8b", "qwen3.5-2b"}
    route = vision._describe_route("auto", "local")
    assert route["key"] == "qwen3.5-2b" and "step down" not in route["reason"]


def test_a_cached_model_is_skipped_for_memory_and_the_smaller_one_runs(tool, monkeypatch):
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: with_free(STANDARD, 5))
    tool.cached = {"qwen3.5-0.8b", "qwen3.5-2b"}
    route = vision._describe_route("local", "local")
    assert route["key"] == "qwen3.5-0.8b"
    assert any("not enough" in n.lower() or "needs about" in n for n in route["notes"])


def test_when_no_cached_model_fits_auto_says_so_and_falls_back_to_gemini_only_then(
    tool, monkeypatch
):
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: with_free(STANDARD, 3))
    tool.cached = {"qwen3.5-0.8b", "qwen3.5-2b"}
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    route = vision._describe_route("auto", "local")
    assert route["route"] == "gemini"
    assert (
        "no downloaded local model could run" in route["reason"]
        and "3 GB is free" in route["reason"]
    )
    assert "goes to Google Gemini" in route["reason"]
    # without a key the same situation is a refusal that says why, not a silent send
    monkeypatch.setattr(llm, "get_gemini_client", lambda: None)
    with pytest.raises(ValueError, match="3 GB is free"):
        vision._describe_route("auto", "local")
    # and `local` never falls back: it refuses with the memory reason
    with pytest.raises(describe.NotEnoughMemory):
        vision._describe_route("local", "local")
    assert tool.gemini_calls == [] and tool.events == []


def test_nothing_downloaded_still_names_the_fetch_command_for_local(tool):
    tool.cached = set()
    with pytest.raises(describe.DescribeUnavailable, match="models fetch qwen3.5-2b"):
        vision._describe_route("local", "local")


def test_gemini_results_carry_a_route_reason(tool, monkeypatch):
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    out = json.loads(vision.cutmaster_describe_shot(model="gemini"))
    assert out["ran"] == "gemini" and "was asked for" in out["route_reason"]


def test_not_enough_free_memory_steps_local_down_and_refuses_a_named_model(tool, monkeypatch):
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: with_free(STANDARD, 5))
    reply = json.loads(vision.cutmaster_describe_shot(model="local"))
    assert reply["model"] == "qwen3.5-0.8b" and any("ran instead" in n for n in reply["notes"])
    wait_for(reply["job_id"])
    tool.events.clear()
    with pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot(model="qwen3.5-2b")
    assert "NOT_ENOUGH_MEMORY" in str(exc.value) and tool.events == []


def test_gemini_with_another_backend_is_invalid(tool):
    with pytest.raises(ToolError, match="INVALID_ADDRESS.*cloud API"):
        vision.cutmaster_describe_shot(model="gemini", backend="replicate")
    assert tool.events == []


def test_an_open_model_on_a_remote_backend_is_backend_unavailable(tool):
    with pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot(model="qwen3.5-2b", backend="replicate")
    assert "BACKEND_UNAVAILABLE" in str(exc.value) and tool.events == []


def test_an_unknown_model_lists_the_choices(tool):
    with pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot(model="llava")
    for word in ("gemini", "auto", "local", "qwen3.5-2b"):
        assert word in str(exc.value)
    with pytest.raises(ToolError):
        vision.cutmaster_describe_shot(model="")
    assert tool.events == []


def test_the_extra_missing_for_an_explicit_local_model_names_the_extra(tool, monkeypatch):
    monkeypatch.setattr(describe, "status", lambda: {"available": False, "missing": ["torch"]})
    with pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot(model="local")
    assert "DESCRIBE_UNAVAILABLE" in str(exc.value) and "cutmaster-ai[describe]" in str(exc.value)
    assert tool.events == []


def test_a_model_the_machine_cannot_hold_is_refused_before_the_frame_is_read(tool, monkeypatch):
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: LIGHT)
    with pytest.raises(ToolError, match="INVALID_ADDRESS.*local"):
        vision.cutmaster_describe_shot(model="qwen3.5-4b")
    assert tool.events == []


def test_the_small_model_says_its_shot_type_is_a_guess(tool, monkeypatch):
    monkeypatch.setattr(machine, "detect_profile", lambda *a, **k: LIGHT)
    reply = json.loads(vision.cutmaster_describe_shot(model="local"))
    res = wait_for(reply["job_id"])["result"]
    assert res["model"] == "qwen3.5-0.8b" and any("shot_type" in n for n in res["notes"])


def test_the_docstring_states_what_leaves_the_machine():
    doc = vision.cutmaster_describe_shot.__doc__
    assert "Sends 1 frame to the Google Gemini API" in doc and "nothing off this machine" in doc
    assert "job_id" in doc and "[describe]" in doc


# --- Gemini quota errors are typed ------------------------------------------------------------


class FakeApiError(Exception):
    """Looks like ``google.genai.errors.ClientError``: a status code and a status name."""

    def __init__(self, code, status, message="quota"):
        super().__init__(f"{code} {status}. {message}")
        self.code, self.status = code, status


@pytest.fixture
def quota_client(monkeypatch):
    from unittest.mock import MagicMock

    client = MagicMock()
    monkeypatch.setattr(llm, "get_gemini_client", lambda: client)
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setattr(vision, "_current_frame_jpeg", lambda: (b"jpeg", {"timecode": "t"}))
    return client


@pytest.mark.parametrize(
    "error",
    [
        FakeApiError(429, "RESOURCE_EXHAUSTED"),
        FakeApiError(402, "PAYMENT_REQUIRED"),
        FakeApiError(None, "", "RESOURCE_EXHAUSTED: you exceeded your current quota"),
    ],
)
@pytest.mark.parametrize("timeout", ["0", "30"])
def test_a_gemini_quota_error_is_typed_and_clear(quota_client, monkeypatch, error, timeout):
    monkeypatch.setenv(
        "CUTMASTER_AI_CALL_TIMEOUT_S", timeout
    )  # both the direct and the pooled path
    quota_client.models.generate_content.side_effect = error
    with pytest.raises(llm.GeminiQuotaExhausted) as exc:
        llm.call_text("vision", "describe")
    assert exc.value.code == "GEMINI_QUOTA_EXHAUSTED" and isinstance(exc.value, llm.AgentError)
    assert "Gemini quota or credits exhausted" in str(exc.value)
    assert "model='local'" in exc.value.remediation


def test_a_quota_error_through_a_tool_is_a_clear_error_without_a_traceback_in_the_log(
    quota_client, caplog
):
    quota_client.models.generate_content.side_effect = FakeApiError(429, "RESOURCE_EXHAUSTED")
    with caplog.at_level("DEBUG"), pytest.raises(ToolError) as exc:
        vision.cutmaster_describe_shot(model="gemini")
    assert "GEMINI_QUOTA_EXHAUSTED" in str(exc.value)
    assert "Gemini quota or credits exhausted" in str(exc.value)
    assert not any(r.exc_info for r in caplog.records), "a quota error is not an unexpected failure"


def test_other_gemini_failures_are_left_as_they_were(quota_client):
    quota_client.models.generate_content.side_effect = RuntimeError("connection reset")
    with pytest.raises(RuntimeError, match="connection reset") as exc:
        llm.call_text("vision", "describe")
    assert not isinstance(exc.value, llm.GeminiQuotaExhausted)
    quota_client.models.generate_content.side_effect = FakeApiError(500, "INTERNAL")
    with pytest.raises(FakeApiError):
        llm.call_text("vision", "describe")


# --- real models (CUTMASTER_REAL_MODELS=1; the first run downloads about 6.3 GB) --------------


def _exit_image():
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(im)
    draw.ellipse((120, 60, 380, 320), fill=(220, 20, 20))
    try:
        font = ImageFont.load_default(size=72)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((410, 130), "EXIT", fill="black", font=font)
    return im


@pytest.mark.real_models
@pytest.mark.parametrize("key", ["qwen3.5-0.8b", "qwen3.5-2b"])
def test_real_model_describes_a_synthetic_still(key):
    d = describe.load_describer(key, "auto")
    try:
        t0 = time.time()
        out = describe.describe_image(d, _exit_image())
        print(f"{key}: {time.time() - t0:.1f} s", out["fields"])
    finally:
        d.close()
    assert out["fields"] is not None, out["raw"]
    assert "EXIT" in (out["fields"]["text_in_frame"] or "").upper()


@pytest.mark.real_models
def test_real_model_finds_the_shots_of_a_synthetic_clip(tmp_path):
    from PIL import Image, ImageDraw

    scenes = [((30, 60, 160), "circle"), ((20, 140, 40), "rect"), ((230, 190, 20), "triangle")]
    frames, times = [], []
    for scene, (colour, shape) in enumerate(scenes):
        for i in range(8):  # 4 s per scene, a frame every 0.5 s
            im = Image.new("RGB", (448, 252), colour)
            draw = ImageDraw.Draw(im)
            box = (150, 60, 300, 200)
            if shape == "circle":
                draw.ellipse(box, fill="white")
            elif shape == "rect":
                draw.rectangle(box, fill="black")
            else:
                draw.polygon([(224, 50), (140, 200), (310, 200)], fill="red")
            path = tmp_path / f"s{scene}_{i}.jpg"
            im.save(path)
            frames.append(str(path))
            times.append(0.25 + 0.5 * len(times))
    d = describe.load_describer("qwen3.5-2b", "auto")
    try:
        t0 = time.time()
        out = describe.describe_clip(d, frames, times)
        print(f"clip: {time.time() - t0:.1f} s", out["shots"])
    finally:
        d.close()
    assert len(out["shots"]) == 3, out
    bounds = [s["end"] for s in out["shots"][:2]]
    assert abs(bounds[0] - 4) <= 1.5 and abs(bounds[1] - 8) <= 1.5
