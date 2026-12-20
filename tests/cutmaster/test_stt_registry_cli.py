"""L8-E-001 (CLI), E-020 (registry), E-023 (usage recording)."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import wave

import pytest

from cutmaster_ai.cutmaster import stt
from cutmaster_ai.cutmaster.stt import base, cli, pricing, registry, usage
from cutmaster_ai.cutmaster.stt.base import TranscriptResponse, TranscriptWord
from cutmaster_ai.intelligence import llm


def make_wav(path, seconds=2.0, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(int(seconds * rate) * 2))
    return path


def fake_response():
    return TranscriptResponse(
        words=[
            TranscriptWord(
                word="Hello", speaker_id="S1", start_time=0.1234, end_time=0.5, confidence=0.99
            ),
            TranscriptWord(word="world.", speaker_id="S2", start_time=0.6, end_time=1.0),
        ]
    )


@pytest.fixture
def fake_provider():
    """Register an engine named 'fake' that answers with two words and prints noise to stdout."""
    calls = []

    def transcribe(path, model=None, language=None):
        calls.append((str(path), model, language))
        print("noise that must not reach stdout")
        return fake_response()

    registry.register(
        registry.ProviderSpec(
            name="fake",
            label="Fake",
            is_configured=lambda: True,
            transcribe=transcribe,
            default_model=lambda: "fake-1",
        ),
        replace=True,
    )
    yield calls
    registry.unregister("fake")


@pytest.fixture
def down_provider():
    def transcribe(path, model=None, language=None):
        raise registry.ProviderUnavailable("service unreachable")

    registry.register(
        registry.ProviderSpec(
            name="down", label="Down", is_configured=lambda: True, transcribe=transcribe
        ),
        replace=True,
    )
    yield
    registry.unregister("down")


@pytest.fixture(autouse=True)
def _fresh_meter():
    llm.reset_usage()
    usage.reset_stt_usage()
    llm.set_usage_sink(None)
    yield
    llm.set_usage_sink(None)


# --- registry ------------------------------------------------------------------------------


def test_builtins_are_registered_in_order():
    assert registry.names()[:2] == ["gemini", "deepgram"]


def test_a_fake_provider_registers_and_dispatches(tmp_path, fake_provider):
    audio = make_wav(tmp_path / "a.wav")
    resp = stt.transcribe_audio(audio, "m1", "fake", language="de")
    assert [w.word for w in resp.words] == ["Hello", "world."]
    assert fake_provider == [(str(audio), "m1", "de")]
    assert stt.available_providers()["fake"] is True


def test_registering_twice_needs_replace(fake_provider):
    spec = registry.get("fake")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(spec)
    registry.register(spec, replace=True)


def test_unknown_provider_lists_the_registered_names(tmp_path):
    audio = make_wav(tmp_path / "a.wav")
    with pytest.raises(
        ValueError, match="unknown STT provider 'martian'. Valid: 'gemini', 'deepgram'"
    ):
        stt.transcribe_audio(audio, provider="martian")


def test_available_providers_keeps_its_dict_of_bool(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_x")
    monkeypatch.setattr("cutmaster_ai.cutmaster.stt.gemini.is_configured", lambda: False)
    assert stt.available_providers() == {"gemini": False, "deepgram": True}


def test_provider_info_says_why_not_and_never_leaks_a_key(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_secret_value")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("cutmaster_ai.cutmaster.stt.gemini.is_configured", lambda: False)
    info = stt.provider_info()
    assert info["deepgram"] == {
        "label": "Deepgram Nova-3 (long-form, diarized)",
        "available": True,
        "reason": "",
        "install_hint": "Set DEEPGRAM_API_KEY; no SDK is needed.",
        "offline": False,
    }
    assert info["gemini"]["available"] is False
    assert info["gemini"]["reason"] == "GEMINI_API_KEY not set"
    assert "dg_secret_value" not in json.dumps(info)

    monkeypatch.delenv("DEEPGRAM_API_KEY")
    assert stt.provider_info()["deepgram"]["reason"] == "DEEPGRAM_API_KEY not set"


def test_a_failing_status_check_reports_unavailable_not_an_error():
    def boom():
        raise RuntimeError("no")

    registry.register(
        registry.ProviderSpec("boom", "Boom", boom, lambda *a, **k: None, local=True), replace=True
    )
    try:
        assert registry.available()["boom"] is False
        assert registry.provider_info()["boom"]["offline"] is True
    finally:
        registry.unregister("boom")


# --- CLI, in process -----------------------------------------------------------------------


def run_cli(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_compact_output_only_json_on_stdout(tmp_path, fake_provider, capsys):
    audio = make_wav(tmp_path / "a.wav")
    code, out, err = run_cli(capsys, str(audio), "--provider", "fake")
    assert code == 0
    assert json.loads(out) == {
        "provider": "fake",
        "words": [["Hello", 0.123, 0.5], ["world.", 0.6, 1.0]],
    }
    assert "noise that must not reach stdout" in err  # stdout noise is diverted to stderr


def test_cli_full_output_adds_speaker_and_confidence(tmp_path, fake_provider, capsys):
    audio = make_wav(tmp_path / "a.wav")
    code, out, _ = run_cli(capsys, str(audio), "--provider", "fake", "--full", "--model", "x")
    payload = json.loads(out)
    assert code == 0 and payload["provider"] == "fake"
    assert payload["words"][0] == {
        "word": "Hello",
        "speaker_id": "S1",
        "start_time": 0.1234,
        "end_time": 0.5,
        "confidence": 0.99,
    }
    assert fake_provider[0][1] == "x"


def test_cli_writes_a_file_and_leaves_stdout_empty(tmp_path, fake_provider, capsys):
    audio = make_wav(tmp_path / "a.wav")
    out_file = tmp_path / "deep" / "out.json"
    code, out, _ = run_cli(capsys, str(audio), "--provider", "fake", "-o", str(out_file))
    assert code == 0 and out == ""
    assert json.loads(out_file.read_text())["words"][1] == ["world.", 0.6, 1.0]


def test_cli_language_reaches_the_provider(tmp_path, fake_provider, capsys):
    audio = make_wav(tmp_path / "a.wav")
    run_cli(capsys, str(audio), "--provider", "fake", "--language", "es")
    assert fake_provider[0][2] == "es"


def test_cli_default_provider_is_deepgram_and_an_unset_key_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CUTMASTER_STT_PROVIDER", raising=False)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    audio = make_wav(tmp_path / "a.wav")
    code, out, err = run_cli(capsys, str(audio))
    assert code == 2 and out == ""
    assert "deepgram unavailable: DEEPGRAM_API_KEY not set" in err


def test_cli_follows_the_provider_env_var(tmp_path, fake_provider, monkeypatch, capsys):
    monkeypatch.setenv("CUTMASTER_STT_PROVIDER", "fake")
    audio = make_wav(tmp_path / "a.wav")
    code, out, _ = run_cli(capsys, str(audio))
    assert code == 0 and json.loads(out)["provider"] == "fake"


def test_cli_provider_that_fails_as_unavailable_exits_2(tmp_path, down_provider, capsys):
    audio = make_wav(tmp_path / "a.wav")
    code, out, err = run_cli(capsys, str(audio), "--provider", "down")
    assert code == 2 and out == ""
    assert "service unreachable" in err


def test_cli_any_other_failure_exits_1(tmp_path, capsys):
    def transcribe(path, model=None, language=None):
        raise RuntimeError("audio could not be decoded")

    registry.register(registry.ProviderSpec("bad", "Bad", lambda: True, transcribe), replace=True)
    try:
        audio = make_wav(tmp_path / "a.wav")
        code, out, err = run_cli(capsys, str(audio), "--provider", "bad")
    finally:
        registry.unregister("bad")
    assert code == 1 and out == ""
    assert "audio could not be decoded" in err


@pytest.mark.parametrize(
    "argv",
    [
        [],  # neither audio nor --timeline
        ["/no/such/file.wav", "--provider", "fake"],
        ["x.wav", "--provider", "martian"],
        ["x.wav", "--no-such-flag"],
        ["x.wav", "--timeline"],  # both
    ],
)
def test_cli_usage_errors_exit_1_never_2(argv, fake_provider, capsys):
    code, out, _ = run_cli(capsys, *argv)
    assert code == 1 and out == ""


def test_cli_timeline_mode_reads_the_timeline_through_the_plain_function(
    tmp_path, fake_provider, monkeypatch, capsys
):
    from cutmaster_ai import resolve_gate
    from cutmaster_ai.intelligence import transcription

    seen = {}

    def fake_to_file(**kwargs):
        seen.update(kwargs)
        path = tmp_path / "tl.json"
        path.write_text(json.dumps({"words": [w.model_dump() for w in fake_response().words]}))
        return {"path": str(path)}

    monkeypatch.setattr(transcription, "transcribe_timeline_to_file", fake_to_file)
    monkeypatch.setattr(
        resolve_gate, "hold", lambda label, *a, **k: __import__("contextlib").nullcontext()
    )
    code, out, _ = run_cli(capsys, "--timeline", "T1", "--provider", "fake")
    assert code == 0
    assert seen["timeline_name"] == "T1" and seen["provider"] == "fake"
    assert seen["output_format"] == "json"
    assert json.loads(out)["words"][0] == ["Hello", 0.123, 0.5]


# --- CLI, as a separate process (what the other repositories do) ---------------------------

STUB = textwrap.dedent(
    """
    import sys
    from cutmaster_ai.cutmaster.stt import registry
    from cutmaster_ai.cutmaster.stt.base import TranscriptResponse, TranscriptWord
    from cutmaster_ai.cutmaster.stt.cli import main

    def transcribe(path, model=None, language=None):
        print("a library printing to stdout")
        return TranscriptResponse(words=[TranscriptWord(word="hi", start_time=0.0, end_time=0.4)])

    registry.register(registry.ProviderSpec("stub", "Stub", lambda: True, transcribe))
    sys.exit(main(sys.argv[1:]))
    """
)


def test_the_command_in_a_subprocess_prints_only_json_on_stdout(tmp_path):
    audio = make_wav(tmp_path / "a.wav")
    r = subprocess.run(
        [sys.executable, "-c", STUB, str(audio), "--provider", "stub"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"provider": "stub", "words": [["hi", 0.0, 0.4]]}
    assert "a library printing to stdout" in r.stderr


def test_python_dash_m_runs_the_same_command_and_exits_2_without_a_key(tmp_path):
    audio = make_wav(tmp_path / "a.wav")
    env = {"DEEPGRAM_API_KEY": "", "PATH": "/usr/bin:/bin", "CUTMASTER_OFFLINE": "1"}
    r = subprocess.run(
        [sys.executable, "-m", "cutmaster_ai.cutmaster.stt", str(audio), "--provider", "deepgram"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert r.returncode == 2, r.stderr
    assert r.stdout == ""
    assert "DEEPGRAM_API_KEY not set" in r.stderr


# --- usage recording -----------------------------------------------------------------------


def test_a_transcription_is_recorded_through_the_meter_and_the_sink(tmp_path, fake_provider):
    registry.register(
        registry.ProviderSpec(
            "deepgram",
            "DG",
            lambda: True,
            lambda p, m=None, language=None: fake_response(),
            default_model=lambda: "nova-3",
        ),
        replace=True,
    )
    try:
        records = []
        llm.set_usage_sink(records.append)
        audio = make_wav(tmp_path / "a.wav", seconds=90.0)
        stt.transcribe_audio(audio, provider="deepgram")
    finally:
        registry._register_builtins()  # put the real deepgram entry back

    [rec] = records
    assert rec["agent"] == "stt" and rec["provider"] == "deepgram" and rec["model"] == "nova-3"
    assert rec["tokens_in"] == 0 and rec["tokens_out"] == 0
    units = rec["units"]
    assert units["kind"] == "stt"
    assert units["audio_seconds"] == pytest.approx(90.0)
    assert units["bytes"] == audio.stat().st_size
    assert units["est_cost_usd"] == pytest.approx(0.0043 * 1.5, abs=1e-6)
    assert units["words"] == 2 and units["audio_seconds_source"] == "wav_header"

    snap = usage.stt_usage_snapshot()
    assert snap["total"]["calls"] == 1
    assert snap["by_provider"]["deepgram"]["audio_seconds"] == pytest.approx(90.0)
    assert llm.usage_snapshot()["by_agent"]["stt"]["calls"] == 1


def test_an_explicit_model_wins_and_an_unpriced_provider_has_no_cost(tmp_path, fake_provider):
    records = []
    llm.set_usage_sink(records.append)
    audio = make_wav(tmp_path / "a.wav", seconds=10.0)
    stt.transcribe_audio(audio, "special-model", "fake")
    [rec] = records
    assert rec["model"] == "special-model"
    assert rec["units"]["est_cost_usd"] is None
    assert usage.stt_usage_snapshot()["total"]["est_cost_usd"] == 0.0


def test_a_non_wav_file_falls_back_to_the_last_word_time(tmp_path, fake_provider):
    records = []
    llm.set_usage_sink(records.append)
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"not a wav")
    stt.transcribe_audio(audio, provider="fake")
    assert records[0]["units"]["audio_seconds"] == pytest.approx(1.0)
    assert records[0]["units"]["audio_seconds_source"] == "last_word"


def test_a_failed_transcription_records_nothing(tmp_path, down_provider):
    records = []
    llm.set_usage_sink(records.append)
    audio = make_wav(tmp_path / "a.wav")
    with pytest.raises(registry.ProviderUnavailable):
        stt.transcribe_audio(audio, provider="down")
    assert records == []
    assert usage.stt_usage_snapshot()["total"]["calls"] == 0


def test_a_broken_sink_does_not_fail_the_transcript(tmp_path, fake_provider):
    def bad_sink(_record):
        raise RuntimeError("disk full")

    llm.set_usage_sink(bad_sink)
    audio = make_wav(tmp_path / "a.wav")
    assert len(stt.transcribe_audio(audio, provider="fake").words) == 2


def test_pricing_table_is_dated_and_exact_for_deepgram():
    assert pricing.PRICING_LAST_VERIFIED == "2026-12-12"
    assert pricing.stt_cost_usd("deepgram", "nova-3", 600) == pytest.approx(0.043)
    assert pricing.price_for("deepgram", "nova-3").estimated is False
    assert pricing.price_for("gemini", "gemini-3.1-flash-lite").estimated is True
    assert pricing.stt_cost_usd("nobody", None, 60) is None


def test_the_timeline_function_still_calls_transcribe_audio_with_the_old_signature(
    tmp_path, fake_provider
):
    """transcription.py calls transcribe_audio(path, provider=...): the new argument is optional."""
    audio = make_wav(tmp_path / "a.wav")
    assert base.transcribe_audio(audio, provider="fake").words


# --- Deepgram request parameters -----------------------------------------------------------


def _post_params(monkeypatch, tmp_path, **kwargs):
    import httpx

    from cutmaster_ai.cutmaster.stt import deepgram

    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_xxx")
    seen = {}

    class Ok:
        status_code = 200

        def json(self):
            word = {"word": "um", "punctuated_word": "um,", "start": 0.1, "end": 0.3, "speaker": 0}
            return {"results": {"channels": [{"alternatives": [{"words": [word]}]}]}}

    def post(url, params=None, **kw):
        seen.update(params)
        return Ok()

    monkeypatch.setattr(httpx, "post", post)
    audio = make_wav(tmp_path / "a.wav")
    deepgram.transcribe(audio, **kwargs)
    return seen


def test_deepgram_keeps_filler_words_by_default(monkeypatch, tmp_path):
    """Without ``filler_words=true`` Deepgram drops every um and uh (none in 8,574 words of a
    47-minute run), and the scrubber and the digest never see a filler. Measured live
    2026-12-12: the same spoken sentence gave no fillers without it and um, uh, um with it."""
    params = _post_params(monkeypatch, tmp_path)
    assert params["filler_words"] == "true"
    assert params["smart_format"] == "true" and params["diarize_model"] == "v2"


def test_filler_words_can_be_turned_off(monkeypatch, tmp_path):
    assert _post_params(monkeypatch, tmp_path, filler_words=False)["filler_words"] == "false"


def test_a_rejected_key_or_a_busy_service_is_unavailable_but_a_bad_request_is_not(
    monkeypatch, tmp_path
):
    import httpx

    from cutmaster_ai.cutmaster.stt import deepgram

    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_xxx")
    audio = make_wav(tmp_path / "a.wav")
    for status, unavailable in [(401, True), (402, True), (429, True), (503, True), (400, False)]:

        class Bad:
            text = "nope"

        Bad.status_code = status
        monkeypatch.setattr(httpx, "post", lambda *a, **k: Bad())
        expected = registry.ProviderUnavailable if unavailable else RuntimeError
        with pytest.raises(expected) as exc:
            deepgram.transcribe(audio)
        assert isinstance(exc.value, registry.ProviderUnavailable) is unavailable, status
