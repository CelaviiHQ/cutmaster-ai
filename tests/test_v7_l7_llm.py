"""L7-P-007..011: usage meter and caps, request signatures, provider status, transcription."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from cutmaster_ai import resolve_gate
from cutmaster_ai.intelligence import llm, transcription
from cutmaster_ai.utils import jobs

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or os.path.exists("/opt/homebrew/bin/ffmpeg")),
    reason="ffmpeg not installed",
)


class Plan(BaseModel):
    value: int


def _response(text="ok", tokens_in=10, tokens_out=5, parsed=None):
    resp = MagicMock()
    resp.text = text
    resp.parsed = parsed
    resp.usage_metadata = SimpleNamespace(
        prompt_token_count=tokens_in, candidates_token_count=tokens_out
    )
    return resp


@pytest.fixture(autouse=True)
def clean_meter(monkeypatch):
    for name in (
        "CUTMASTER_VISION_MAX_IMAGES_PER_CALL",
        "CUTMASTER_AI_TOKEN_BUDGET",
        "CUTMASTER_AI_CALL_TIMEOUT_S",
        "CUTMASTER_VISION_MAX_WIDTH",
    ):
        monkeypatch.delenv(name, raising=False)
    llm.reset_usage()
    llm.set_usage_sink(None)
    yield
    llm.reset_usage()
    llm.set_usage_sink(None)


@pytest.fixture
def client(monkeypatch):
    fake = MagicMock()
    fake.models.generate_content.return_value = _response()
    monkeypatch.setattr(llm, "get_gemini_client", lambda: fake)
    return fake


IMG = (b"\xff\xd8\xff\xe0jpeg", "image/jpeg")


# ---------------------------------------------------------------------------
# P-007 meter
# ---------------------------------------------------------------------------


def test_every_call_is_counted_per_process_and_per_agent(client):
    llm.call_text("vision", "look", images=[IMG, IMG])
    llm.call_text("critique", "think")
    snap = llm.usage_snapshot()
    assert snap["total"] == {"calls": 2, "tokens_in": 20, "tokens_out": 10, "images": 2}
    assert snap["by_agent"]["vision"] == {"calls": 1, "tokens_in": 10, "tokens_out": 5, "images": 2}
    assert snap["by_agent"]["critique"]["images"] == 0


def test_every_structured_attempt_is_counted(client):
    client.models.generate_content.side_effect = [
        _response(parsed=Plan(value=1)),
        _response(parsed=Plan(value=2)),
    ]
    out = llm.call_structured(
        "director", "p", Plan, validate=lambda p: [] if p.value == 2 else ["bad"], images=[IMG]
    )
    assert out.value == 2
    total = llm.usage_snapshot()["total"]
    assert (total["calls"], total["tokens_in"], total["images"]) == (2, 20, 2)


def test_a_call_with_no_usage_metadata_counts_zero_tokens(client):
    resp = _response()
    resp.usage_metadata = None
    client.models.generate_content.return_value = resp
    llm.call_text("vision", "x")
    assert llm.usage_snapshot()["total"] == {
        "calls": 1,
        "tokens_in": 0,
        "tokens_out": 0,
        "images": 0,
    }


def test_reset_zeroes_the_meter(client):
    llm.call_text("vision", "x")
    llm.reset_usage()
    assert llm.usage_snapshot() == {
        "total": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "images": 0},
        "by_agent": {},
    }


# ---------------------------------------------------------------------------
# P-007 caps
# ---------------------------------------------------------------------------


def test_images_per_call_cap_refuses_before_the_call_and_names_the_variable(client, monkeypatch):
    monkeypatch.setenv("CUTMASTER_VISION_MAX_IMAGES_PER_CALL", "2")
    llm.call_text("vision", "x", images=[IMG, IMG])  # at the cap: fine
    with pytest.raises(llm.BudgetExceeded, match="CUTMASTER_VISION_MAX_IMAGES_PER_CALL"):
        llm.call_text("vision", "x", images=[IMG, IMG, IMG])
    with pytest.raises(llm.BudgetExceeded):
        llm.call_structured("vision", "x", Plan, images=[IMG] * 3)
    assert client.models.generate_content.call_count == 1


def test_a_cap_of_zero_or_garbage_means_unlimited(client, monkeypatch):
    monkeypatch.setenv("CUTMASTER_VISION_MAX_IMAGES_PER_CALL", "0")
    llm.call_text("vision", "x", images=[IMG] * 5)
    monkeypatch.setenv("CUTMASTER_VISION_MAX_IMAGES_PER_CALL", "many")
    llm.call_text("vision", "x", images=[IMG] * 5)
    assert client.models.generate_content.call_count == 2


def test_process_token_budget_refuses_once_reached(client, monkeypatch):
    monkeypatch.setenv("CUTMASTER_AI_TOKEN_BUDGET", "20")
    llm.call_text("vision", "x")  # 15 used
    llm.call_text("vision", "x")  # 30 used: the check is before the call, so this one ran
    with pytest.raises(llm.BudgetExceeded, match="CUTMASTER_AI_TOKEN_BUDGET"):
        llm.call_text("vision", "x")
    assert client.models.generate_content.call_count == 2


def test_budget_scope_caps_images_and_tokens_for_one_job(client):
    with llm.budget_scope("clip-1", max_images=3) as view:
        llm.call_text("vision", "x", images=[IMG, IMG])
        with pytest.raises(llm.BudgetExceeded, match="clip-1"):
            llm.call_text("vision", "x", images=[IMG, IMG])
        llm.call_text("vision", "x", images=[IMG])
    assert (view["images"], view["calls"], view["tokens"]) == (3, 2, 30)
    llm.call_text("vision", "x", images=[IMG] * 9)  # outside the scope: uncapped

    with llm.budget_scope("clip-2", max_tokens=10):
        llm.call_text("vision", "x")  # 15 tokens: over, but known only afterwards
        with pytest.raises(llm.BudgetExceeded, match="clip-2"):
            llm.call_text("vision", "x")


def test_scopes_nest_and_charge_every_enclosing_scope(client):
    with llm.budget_scope("job", max_images=2) as outer, llm.budget_scope("clip") as inner:
        llm.call_text("vision", "x", images=[IMG, IMG])
        with pytest.raises(llm.BudgetExceeded, match="job"):
            llm.call_text("vision", "x", images=[IMG])
    assert outer["images"] == 2 and inner["images"] == 2


def test_the_scope_is_gone_after_the_block(client):
    with llm.budget_scope("x", max_images=1):
        pass
    llm.call_text("vision", "x", images=[IMG, IMG])


# ---------------------------------------------------------------------------
# P-007 sink and report_usage
# ---------------------------------------------------------------------------


def test_the_sink_gets_one_record_per_call_with_the_agreed_keys(client):
    seen = []
    llm.set_usage_sink(seen.append)
    with llm.budget_scope("job-9"):
        llm.call_text("vision", "x", images=[IMG])
    llm.call_text("critique", "x")
    assert set(seen[0]) == {
        "ts",
        "agent",
        "provider",
        "model",
        "tokens_in",
        "tokens_out",
        "images",
        "scope",
    }
    assert seen[0]["agent"] == "vision" and seen[0]["provider"] == "gemini"
    assert seen[0]["model"] == llm.model_for("vision") and seen[0]["scope"] == "job-9"
    assert (seen[0]["tokens_in"], seen[0]["tokens_out"], seen[0]["images"]) == (10, 5, 1)
    assert seen[1]["scope"] is None


def test_report_usage_from_a_speech_to_text_provider_lands_in_the_same_meter(client):
    seen = []
    llm.set_usage_sink(seen.append)
    record = llm.report_usage("stt", "deepgram", "nova-3", units={"audio_s": 61.2})
    llm.call_text("vision", "x")
    snap = llm.usage_snapshot()
    assert snap["total"]["calls"] == 2 and snap["by_agent"]["stt"]["calls"] == 1
    assert record["units"] == {"audio_s": 61.2} and "units" not in seen[1]
    assert seen[0]["provider"] == "deepgram"


def test_a_sink_that_raises_does_not_fail_the_call(client):
    def broken(record):
        raise RuntimeError("db is down")

    llm.set_usage_sink(broken)
    assert llm.call_text("vision", "x") == "ok"
    assert llm.usage_snapshot()["total"]["calls"] == 1


# ---------------------------------------------------------------------------
# P-007 timeout and downscale
# ---------------------------------------------------------------------------


def test_a_slow_call_is_abandoned_at_the_timeout(client, monkeypatch):
    monkeypatch.setenv("CUTMASTER_AI_CALL_TIMEOUT_S", "0.05")
    client.models.generate_content.side_effect = lambda **kw: time.sleep(0.5) or _response()
    start = time.monotonic()
    with pytest.raises(llm.AgentError, match="CUTMASTER_AI_CALL_TIMEOUT_S"):
        llm.call_text("vision", "x")
    assert time.monotonic() - start < 0.4


def test_a_fast_call_is_unaffected_by_the_timeout(client, monkeypatch):
    monkeypatch.setenv("CUTMASTER_AI_CALL_TIMEOUT_S", "5")
    assert llm.call_text("vision", "x") == "ok"


@needs_ffmpeg
def test_large_frames_are_downscaled_when_asked(client, monkeypatch, tmp_path):
    from cutmaster_ai.utils import proc

    src = str(tmp_path / "big.jpg")
    subprocess.run(
        [
            proc.which_tool("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720",
            "-frames:v",
            "1",
            src,
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    with open(src, "rb") as fh:
        data = fh.read()
    sent = []
    from google.genai import types

    real = types.Part.from_bytes
    monkeypatch.setattr(
        types.Part,
        "from_bytes",
        staticmethod(
            lambda data, mime_type: sent.append(data) or real(data=data, mime_type=mime_type)
        ),
    )
    monkeypatch.setenv("CUTMASTER_VISION_MAX_WIDTH", "320")
    llm.call_text("vision", "x", images=[(data, "image/jpeg")])
    out = str(tmp_path / "sent.jpg")
    with open(out, "wb") as fh:
        fh.write(sent[0])
    size = subprocess.run(
        [
            proc.which_tool("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            out,
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    ).stdout.strip()
    assert size == "320x180"
    assert len(sent[0]) < len(data)


def test_downscale_is_off_by_default():
    assert llm._downscale_images([IMG]) == [IMG]


def test_downscale_without_ffmpeg_says_so(monkeypatch):
    from cutmaster_ai.utils import proc

    monkeypatch.setenv("CUTMASTER_VISION_MAX_WIDTH", "320")
    monkeypatch.setattr(proc, "which_tool", lambda name: None)
    with pytest.raises(ValueError, match="ffmpeg"):
        llm._downscale_images([IMG])


# ---------------------------------------------------------------------------
# P-008 signatures
# ---------------------------------------------------------------------------


class SchemaA(BaseModel):
    a: int


class SchemaB(BaseModel):
    a: int
    b: str = ""


def test_a_signature_is_stable_and_each_input_changes_it(monkeypatch):
    monkeypatch.delenv("CUTMASTER_VISION_MODEL", raising=False)
    base = llm.request_signature("vision", "tag {x}", SchemaA, temperature=0.3)
    assert base == llm.request_signature("vision", "tag {x}", SchemaA, temperature=0.3)
    assert len(base) == 40
    assert base != llm.request_signature("vision", "tag {x}!", SchemaA, temperature=0.3)
    assert base != llm.request_signature("vision", "tag {x}", SchemaB, temperature=0.3)
    assert base != llm.request_signature("vision", "tag {x}", SchemaA, temperature=0.4)
    monkeypatch.setenv("CUTMASTER_VISION_MODEL", "other-model")
    assert base != llm.request_signature("vision", "tag {x}", SchemaA, temperature=0.3)


def test_extras_are_order_independent():
    a = llm.request_signature("vision", "t", None, one=1, two=2)
    b = llm.request_signature("vision", "t", None, two=2, one=1)
    assert a == b


def test_signature_diff_names_the_reason(monkeypatch):
    monkeypatch.delenv("CUTMASTER_VISION_MODEL", raising=False)
    old = llm.request_meta("vision", "p", SchemaA, v=1)
    assert llm.signature_diff(old, llm.request_meta("vision", "p", SchemaA, v=1)) == []
    assert llm.signature_diff(old, llm.request_meta("vision", "p2", SchemaA, v=1)) == [
        "prompt_changed"
    ]
    assert llm.signature_diff(old, llm.request_meta("vision", "p", SchemaB, v=1)) == [
        "schema_changed"
    ]
    assert llm.signature_diff(old, llm.request_meta("vision", "p", SchemaA, v=2)) == [
        "extra_changed"
    ]
    monkeypatch.setenv("CUTMASTER_VISION_MODEL", "other-model")
    new = llm.request_meta("vision", "p2", SchemaB, v=1)
    assert llm.signature_diff(old, new) == ["model_changed", "prompt_changed", "schema_changed"]


def test_signature_diff_with_bare_strings_and_old_entries():
    assert llm.signature_diff("a", "a") == []
    assert llm.signature_diff("a", "b") == ["signature_changed"]
    new = llm.request_meta("vision", "p")
    assert llm.signature_diff({"signature": "x"}, new)  # an old entry lacking parts differs


# ---------------------------------------------------------------------------
# P-009 provider status
# ---------------------------------------------------------------------------


def test_provider_status_reports_without_importing_the_sdk(monkeypatch):
    import importlib.util
    import sys

    from cutmaster_ai import config
    from cutmaster_ai.utils import proc

    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(proc, "which_tool", lambda name: None)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "google.genai" else object()
    )
    imported_before = "google.genai" in sys.modules
    status = llm.provider_status()
    assert status["gemini"]["key_set"] is False and status["gemini"]["sdk_importable"] is False
    assert status["gemini"]["models"]["vision"] == llm.model_for("vision")
    assert status["ffmpeg"] == {"path": None}
    assert status["key_free_vision"] is True and status["no_auto_install"] is True
    assert set(status["install_guidance"]) >= {"gemini_sdk", "gemini_key", "ffmpeg"}
    assert ("google.genai" in sys.modules) == imported_before
    assert set(status["stt"]) >= {"gemini", "deepgram"}


def test_provider_status_with_everything_present(monkeypatch):
    from cutmaster_ai import config
    from cutmaster_ai.utils import proc

    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(proc, "which_tool", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "d")
    status = llm.provider_status()
    assert status["gemini"]["key_set"] is True and status["ffmpeg"]["path"] == "/usr/bin/ffmpeg"
    assert (
        "gemini_key" not in status["install_guidance"]
        and "ffmpeg" not in status["install_guidance"]
    )
    json.dumps(status)  # serialisable for the doctor and the panel


# ---------------------------------------------------------------------------
# P-010, P-011 transcription
# ---------------------------------------------------------------------------


class FakeTl:
    def __init__(self, uid="tl-1", name="One"):
        self.uid, self.name = uid, name

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.name


class FakeProj:
    def __init__(self, *tls):
        self.tls = list(tls)

    def GetCurrentTimeline(self):
        return self.tls[0]

    def GetTimelineCount(self):
        return len(self.tls)

    def GetTimelineByIndex(self, i):
        return self.tls[i - 1]

    def GetTimelineFromUniqueId(self, uid):
        return next((t for t in self.tls if t.uid == uid), None)


@pytest.fixture
def stt(monkeypatch, tmp_path):
    events = []
    proj = FakeProj(FakeTl())
    monkeypatch.setattr(transcription, "_boilerplate", lambda: (None, proj, None))
    monkeypatch.setattr(transcription, "_resolve_safe_dir", lambda p: p)
    monkeypatch.setattr(
        transcription,
        "read_audio_sources",
        lambda tl, track_index=None: events.append(("extract", track_index)) or (1, ["seg"], []),
    )
    monkeypatch.setattr(
        transcription, "write_segments_wav", lambda segments, dest: {"duration_s": 3.0}
    )
    word = MagicMock()
    word.model_dump.return_value = {"word": "hello", "start_time": 0.0, "end_time": 0.5}
    monkeypatch.setattr(
        transcription,
        "transcribe_audio",
        lambda path, provider: events.append(("stt", provider)) or MagicMock(words=[word]),
    )
    jobs.clear_jobs()
    return events, str(tmp_path)


def test_the_plain_function_returns_what_the_tool_returns_as_json(stt):
    events, out = stt
    result = transcription.transcribe_timeline_to_file(
        output_dir=out, output_format="txt", provider="gemini", audio_track=2
    )
    assert (
        result["word_count"] == 1 and result["provider"] == "gemini" and result["timeline"] == "One"
    )
    assert result["audio_kept"] is False and os.path.isfile(result["path"])
    assert events == [("extract", 2), ("stt", "gemini")]
    tool = json.loads(
        transcription.cutmaster_transcribe_timeline(
            output_dir=out, output_format="txt", provider="gemini", audio_track=2
        )
    )
    assert tool == result


def test_the_plain_function_validates_the_format(stt):
    with pytest.raises(ValueError, match="output_format"):
        transcription.transcribe_timeline_to_file(output_format="docx")


def _wait_for(job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = jobs.job_status(job_id)
        if snap["state"] != "running":
            return snap
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_background_returns_a_job_id_and_the_result_arrives_in_the_job(stt, monkeypatch):
    events, out = stt
    held = []

    @contextlib.contextmanager
    def hold(label, *a, **k):
        held.append(label)
        yield

    monkeypatch.setattr(resolve_gate, "hold", hold)
    reply = json.loads(
        transcription.cutmaster_transcribe_timeline(
            output_dir=out, output_format="srt", provider="gemini", background=True
        )
    )
    assert reply["state"] == "running" and reply["poll"] == "cutmaster_job_status"
    assert reply["timeline"] == "One"
    snap = _wait_for(reply["job_id"])
    assert snap["state"] == "done"
    assert snap["result"]["word_count"] == 1 and os.path.isfile(snap["result"]["path"])
    assert held == ["transcribe_timeline"]  # the worker thread holds the Resolve gate itself


def test_background_fails_fast_on_a_wrong_timeline_and_format(stt):
    _, out = stt
    reply = transcription.cutmaster_transcribe_timeline(
        timeline_name="nope", output_dir=out, background=True
    )
    assert "nope" in reply and not reply.startswith("{")  # an error text, no job
    reply = transcription.cutmaster_transcribe_timeline(output_format="docx", background=True)
    assert "output_format" in reply
    assert jobs.list_jobs() == []  # nothing was started


def test_a_failing_background_job_reports_the_error(stt, monkeypatch):
    _, out = stt

    def boom(path, provider):
        raise RuntimeError("deepgram is down")

    monkeypatch.setattr(transcription, "transcribe_audio", boom)
    reply = json.loads(
        transcription.cutmaster_transcribe_timeline(
            output_dir=out, provider="gemini", background=True
        )
    )
    snap = _wait_for(reply["job_id"])
    assert snap["state"] == "failed" and "deepgram is down" in snap["error"]
