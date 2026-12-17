"""Layer Audio — deterministic DSP cues from the timeline's audio.

Runs post-scrub during analyze (gated on ``layer_audio_enabled``). Purely
deterministic — no LLM calls, no new Python dependencies beyond the
ffmpeg binary the rest of the pipeline already requires.

For every scrubbed word the layer attaches an ``audio_cue`` dict:

    {
      "pause_before_ms":  int   # silence before the word's start
      "pause_after_ms":   int   # silence after the word's end
      "rms_db_delta":     float # this word's mean RMS minus previous word's
      "is_silence_tail":  bool  # silence ≥ 400ms under the gate directly after
                                # (absent when the gate is unusable)
    }

Derivations:

- **Pauses** — pure arithmetic on STT timestamps. No ffmpeg.
- **RMS envelope** — one ffmpeg ``astats`` pass per WAV at 100ms window.
- **Silence regions** — a voice-activity model when the optional ``[vad]`` extra is installed
  (L8-E-010, ``utils/vad``): silence is what is not speech, whatever the level of the room.
  Otherwise calibrated from that envelope (``media/silence_gate``):
  the gate is measured from the material's own dynamics and spans are the stretches of the
  envelope under it. ``AudioCueResult.method`` says which one ran. When the separation between room tone and speech is not credible the
  gate is unusable, ``is_silence_tail`` is left unset on every word and an ``unverified``
  item says why; the fixed -40 dB is never used as a guess. The legacy fixed-gate path
  (``gate="fixed"``, ffmpeg ``silencedetect``) stays for callers that ask for it.

Laughter / breath detection is explicitly deferred to v4.1 because
spectral features need numpy, which the repo otherwise avoids. The
ffmpeg-only path covers the high-leverage Assembled-mode use case
(filler tightening on natural pause endpoints) without the dep.

Cache: per-source-file under
``~/.cutmaster/cutmaster/audio-cues/v1/<sha1(wav_path)>/cues.json``.
Invalidated when the WAV is regenerated because file-size-and-mtime
join the hash (re-analyze always rebuilds the concat WAV, so the
cache naturally cycles).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from ...utils import vad
from ..core import cache_sig
from ..data.tightness import tightness_settings
from ..media import tools
from ..media.silence_gate import GateResult, calibrate_gate, spans_below_gate

log = logging.getLogger("cutmaster-ai.cutmaster.audio_cues")


CACHE_ROOT = Path.home() / ".cutmaster" / "cutmaster" / "audio-cues" / "v1"

# Silence detection thresholds. -40 dB matches the proposal's
# is_silence_tail definition; 0.3s catches even short intentional beats
# so "within 100ms after word end, lasting ≥ 400ms" matches accurately.
SILENCE_NOISE_DB = -40.0
SILENCE_MIN_DURATION_S = 0.3

# RMS envelope window — 100ms balances resolution vs. parse cost. At
# 48kHz mono that's 4800 samples per chunk; at 16kHz mono (the STT rate)
# it's 1600 samples. We stay sample-rate-agnostic by using asetnsamples
# computed from the probed rate.
RMS_WINDOW_MS = 100

# Significance thresholds — what earns a row in the Director prompt
# block. Kept conservative so a long transcript still yields a bounded
# block (~30-80 rows for a typical 10-min source).
#: Under the voice-activity model a silence may start this long before an STT word end and still
#: be that word's tail. STT word ends run late (measured on a real 90 s recording: the model's
#: speech ends a median 184 ms, up to 712 ms, before Deepgram's word end, which absorbs the pause),
#: so the RMS rule's +-0.1 s found 4 of 16 real pauses and 0.4 s found 13, with no short-gap word
#: flagged (``scripts/vad_compare.py``).
VAD_TAIL_LEAD_S = 0.4
#: Speech the model heard, as a share of the time the transcript's words span, under which the
#: silences are suspect. STT word times include the pause after each word, so a healthy file reads
#: below 1.0 (0.88-0.95 on the real recordings measured, noisy mixes included); a recording scaled down 40 dB read 0.04.
VAD_MIN_SPEECH_RATIO = 0.5
SIGNIFICANT_PAUSE_MS = 600
SIGNIFICANT_RMS_DELTA_DB = 4.0
# Hard cap on how many rows the Director prompt block can carry.
# Beyond this, the tail is summarised as "... N more cues omitted".
MAX_CUE_ROWS = 120


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


#: Bumped when the cached payload gains fields; an entry without it is a miss.
CACHE_SCHEMA = 3


def resolve_gate_mode(gate: str = "auto") -> str:
    """``"vad"``, ``"rms"`` or ``"fixed"``: what a ``gate`` request runs here and now.

    ``"auto"`` is the voice-activity model when the ``[vad]`` extra is installed, else the
    calibrated RMS gate. ``"vad"`` is the same but raises ``VadUnavailable`` when the extra is
    missing; ``"rms"`` and ``"fixed"`` never use the model.
    """
    if gate not in ("auto", "vad", "rms", "fixed"):
        raise ValueError(f"gate must be auto, vad, rms or fixed, got {gate!r}")
    if gate in ("rms", "fixed"):
        return gate
    if vad.vad_status()["available"]:
        return "vad"
    if gate == "vad":
        raise vad.VadUnavailable(f"pysilero-vad is not installed: {vad.VadUnavailable.remediation}")
    return "rms"


def gate_signature(tightness: str | None, gate_mode: str = "auto") -> str:
    """Everything about the silence gate that changes the cached cues (L8-E-010, E-024).

    ``gate_mode`` is resolved first, so a cache written without the VAD extra is not served
    once it is installed (and the other way round).
    """
    from ..media import silence_gate as g

    mode = resolve_gate_mode(gate_mode)
    t = tightness_settings(tightness)
    return (
        f"{mode}|{tightness or 'tight'}|{g.GATE_MIN_DB}|{g.GATE_MAX_DB}|{g.GATE_FRACTION}|"
        f"{g.MIN_SEPARATION_DB}|{g.HYSTERESIS_DB}|{t.min_strip_s}|"
        f"{t.guard_pre_frames}|{t.guard_post_frames}"
        + (f"|{vad.params_signature()}" if mode == "vad" else "")
    )


def _cache_key(wav_path: Path, signature: str = "") -> str:
    """sha1(path + size + mtime + gate signature) so cache invalidates on WAV regeneration.

    The pipeline rebuilds the concat WAV on every analyze, so path alone
    would falsely hit the cache after a re-analyze. Including mtime +
    size keeps the cache useful for clone-runs / dry re-invocations on
    the same WAV. The gate signature keeps a change of tightness or gate
    parameters from serving cues derived under the old gate.
    """
    try:
        stat = wav_path.stat()
        key_material = f"{wav_path}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        key_material = str(wav_path)
    if signature:
        key_material += f"|{signature}"
    return hashlib.sha1(key_material.encode("utf-8")).hexdigest()


def _cache_meta(wav_path: Path, signature: str = "") -> dict:
    """What a cue entry made now depends on (``core.cache_sig``, L8-E-024): the gate parameters
    (``gate_signature``) and the WAV's size and mtime. Stored beside the cues; a read whose meta
    differs is a miss that logs why (``gate_changed``, ``source_modified``, ``version_changed``)."""
    return cache_sig.build_meta(
        "audio_cues", gate=signature or None, **cache_sig.source_parts(wav_path)
    )


def _cache_path(wav_path: Path, signature: str = "") -> Path:
    return CACHE_ROOT / _cache_key(wav_path, signature) / "cues.json"


def _load_payload(wav_path: Path, signature: str = "") -> dict | None:
    path = _cache_path(wav_path, signature)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except Exception as exc:
        log.warning("audio-cues cache %s unreadable: %s", path, exc)
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("cues"), list):
        return None
    if cache_sig.check(payload.get("meta"), _cache_meta(wav_path, signature), "audio cues"):
        return None
    return payload


def _load_cached(wav_path: Path, signature: str = "") -> list[dict] | None:
    payload = _load_payload(wav_path, signature)
    return None if payload is None else payload["cues"]


def _save_cached(
    wav_path: Path, cues: list[dict], extra: dict | None = None, signature: str = ""
) -> None:
    path = _cache_path(wav_path, signature)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = {
            "wav_path": str(wav_path),
            "cues": cues,
            "schema": CACHE_SCHEMA,
            "meta": _cache_meta(wav_path, signature),
        }
        payload.update(extra or {})
        path.write_text(json.dumps(payload))
    except OSError as exc:
        log.warning("audio-cues cache write failed (%s): %s", path, exc)


# ---------------------------------------------------------------------------
# ffmpeg helpers — silencedetect + astats
# ---------------------------------------------------------------------------


def _require_ffmpeg() -> None:
    tools.require_tool("ffmpeg")


def _scan(cmd: list[str], what: str, wav_path: Path):
    """Run one analysis pass; ``None`` (with a warning) when it fails or times out."""
    try:
        r = tools.run(cmd, tools.SCAN_TIMEOUT_S, f"{what} on {wav_path.name}")
    except RuntimeError as exc:
        log.warning("%s", exc)
        return None
    if r.returncode != 0:
        log.warning("%s failed on %s: %s", what, wav_path.name, r.stderr.strip()[:200])
        return None
    return r


_SILENCE_START_RE = re.compile(r"silence_start:\s*([\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)")


def probe_silences(
    wav_path: Path,
    *,
    noise_db: float = SILENCE_NOISE_DB,
    min_duration_s: float = SILENCE_MIN_DURATION_S,
) -> list[tuple[float, float]]:
    """Run ffmpeg silencedetect once, return ``[(start_s, end_s), ...]``.

    Uses ffmpeg's ``silencedetect`` audio filter, which emits
    ``silence_start`` / ``silence_end`` lines on stderr. Parsing is
    line-based so corrupt / non-matching lines drop silently — we only
    pick up the structured markers.

    Returns an empty list on ffmpeg failure; the caller treats that as
    "no silence signal" and continues with pause-only cues.
    """
    _require_ffmpeg()
    cmd = tools.ffmpeg(
        "-i",
        str(wav_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration_s}",
        "-f",
        "null",
        "-",
    )
    r = _scan(cmd, "silencedetect", wav_path)
    if r is None:
        return []

    silences: list[tuple[float, float]] = []
    current_start: float | None = None
    for line in r.stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start is not None:
            current_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end is not None and current_start is not None:
            end_s = float(m_end.group(1))
            silences.append((current_start, end_s))
            current_start = None
    return silences


_METADATA_TIME_RE = re.compile(r"pts_time:\s*([\d.]+)")
_METADATA_RMS_RE = re.compile(r"lavfi\.astats\.Overall\.RMS_level=(-?[\d.]+|-?inf|nan)")


def probe_rms_envelope(
    wav_path: Path,
    *,
    window_ms: int = RMS_WINDOW_MS,
    sample_rate: int = 16000,
) -> list[tuple[float, float]]:
    """Run one ffmpeg pass, return ``[(time_s, rms_db), ...]`` at ``window_ms``.

    Uses ``asetnsamples`` to chunk audio into fixed-length windows,
    then ``astats`` with ``metadata=1:reset=1`` to emit per-chunk
    Overall.RMS_level, and ``ametadata=mode=print`` to dump those
    metadata lines to stdout. ``astats`` is limited to the one measure
    and ``ametadata`` to the one key: measured on 11 minutes of speech
    that is 0.36 s against 1.2 s, and 13k log lines against 309k (an
    hour-long source would otherwise hold ~130 MB of log text in memory).

    ``-inf`` / ``nan`` RMS values (pure silence chunks) are normalised
    to a conservative floor of -100 dB so downstream arithmetic (deltas)
    stays well-defined.
    """
    _require_ffmpeg()
    # Samples per window = sample_rate * window_ms / 1000.
    nsamples = max(1, int(sample_rate * window_ms / 1000))
    cmd = tools.ffmpeg(
        "-i",
        str(wav_path),
        "-af",
        (
            f"aresample={sample_rate},"
            f"asetnsamples=n={nsamples}:p=0,"
            "astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            "ametadata=mode=print:key=lavfi.astats.Overall.RMS_level"
        ),
        "-f",
        "null",
        "-",
    )
    r = _scan(cmd, "astats pass", wav_path)
    if r is None:
        return []

    # ametadata=print emits to stdout for stream 0 audio; different
    # ffmpeg builds route it to stdout OR stderr so we read both to
    # stay robust across distributions.
    haystack = (r.stdout or "") + "\n" + (r.stderr or "")
    return _parse_rms_envelope(haystack)


def _parse_rms_envelope(text: str) -> list[tuple[float, float]]:
    """Pair each ``pts_time`` line with the following ``RMS_level`` line.

    ffmpeg's ametadata output alternates one frame stanza per chunk:

        frame:N    pts:N    pts_time:T
        lavfi.astats.Overall.RMS_level=-XX.YY

    A missing RMS line is skipped (don't invent a data point).
    """
    envelope: list[tuple[float, float]] = []
    pending_time: float | None = None
    for line in text.splitlines():
        m_time = _METADATA_TIME_RE.search(line)
        if m_time is not None:
            pending_time = float(m_time.group(1))
            continue
        m_rms = _METADATA_RMS_RE.search(line)
        if m_rms is not None and pending_time is not None:
            raw = m_rms.group(1)
            if raw in ("-inf", "nan"):
                rms = -100.0
            else:
                rms = float(raw)
            envelope.append((pending_time, rms))
            pending_time = None
    return envelope


# ---------------------------------------------------------------------------
# Per-word cue derivation (pure functions — trivially testable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _WordWindow:
    start_s: float
    end_s: float


def _word_pauses(words: list[dict]) -> list[tuple[int, int]]:
    """Return ``[(pause_before_ms, pause_after_ms), ...]`` per word."""
    out: list[tuple[int, int]] = []
    for i, w in enumerate(words):
        try:
            start = float(w["start_time"])
            end = float(w["end_time"])
        except (KeyError, TypeError, ValueError):
            out.append((0, 0))
            continue
        before = 0
        after = 0
        if i > 0:
            try:
                prev_end = float(words[i - 1]["end_time"])
                before = max(0, int(round((start - prev_end) * 1000)))
            except (KeyError, TypeError, ValueError):
                before = 0
        if i < len(words) - 1:
            try:
                next_start = float(words[i + 1]["start_time"])
                after = max(0, int(round((next_start - end) * 1000)))
            except (KeyError, TypeError, ValueError):
                after = 0
        out.append((before, after))
    return out


def _silence_tails(
    words: list[dict],
    silences: list[tuple[float, float]],
    *,
    grace_s: float = 0.1,
    min_tail_s: float = 0.4,
    lead_s: float | None = None,
) -> list[bool]:
    """Flag words whose end is directly followed by a silence of ≥ ``min_tail_s``.

    A silence region qualifies when its ``start_s`` lies in
    ``[word_end - lead_s, word_end + grace_s]`` AND its duration is at
    least ``min_tail_s`` (``lead_s`` defaults to ``grace_s``). Silences input must be sorted by
    start (true for the raw ffmpeg output).
    """
    lead = grace_s if lead_s is None else lead_s
    out: list[bool] = []
    # Two-pointer walk to stay O(n+m).
    j = 0
    for w in words:
        try:
            end = float(w["end_time"])
        except (KeyError, TypeError, ValueError):
            out.append(False)
            continue
        tail = False
        # Advance j past silences ending before the word.
        while j < len(silences) and silences[j][1] < end - lead:
            j += 1
        # Scan silences whose start is within the grace window.
        k = j
        while k < len(silences) and silences[k][0] <= end + grace_s:
            s_start, s_end = silences[k]
            if s_start >= end - lead and (s_end - s_start) >= min_tail_s:
                tail = True
                break
            k += 1
        out.append(tail)
    return out


def _word_rms_means(
    words: list[dict],
    envelope: list[tuple[float, float]],
) -> list[float | None]:
    """Mean RMS-dB over each word's time window; ``None`` when no chunks overlap."""
    if not envelope:
        return [None] * len(words)

    # Two-pointer sweep — envelope is sorted by time.
    means: list[float | None] = []
    i = 0
    for w in words:
        try:
            start = float(w["start_time"])
            end = float(w["end_time"])
        except (KeyError, TypeError, ValueError):
            means.append(None)
            continue
        # Advance i past chunks that end before the word starts.
        while i < len(envelope) and envelope[i][0] < start - 0.05:
            i += 1
        samples: list[float] = []
        k = i
        while k < len(envelope) and envelope[k][0] <= end + 0.05:
            samples.append(envelope[k][1])
            k += 1
        means.append(sum(samples) / len(samples) if samples else None)
    return means


def derive_cues(
    words: list[dict],
    silences: list[tuple[float, float]],
    envelope: list[tuple[float, float]],
    *,
    silence_known: bool = True,
    tail_lead_s: float | None = None,
) -> list[dict]:
    """Pure: (words, silences, rms_envelope) → list of per-word cue dicts.

    Separated from the ffmpeg-running orchestrator so tests can
    exercise the arithmetic without invoking ffmpeg. ``silence_known=False``
    (no usable gate) leaves ``is_silence_tail`` out of every cue: "could not
    tell" must not read as "no silence".
    """
    pauses = _word_pauses(words)
    tails = _silence_tails(words, silences, lead_s=tail_lead_s)
    rms_means = _word_rms_means(words, envelope)

    cues: list[dict] = []
    for i, _w in enumerate(words):
        before, after = pauses[i]
        cue: dict = {
            "pause_before_ms": before,
            "pause_after_ms": after,
        }
        if silence_known:
            cue["is_silence_tail"] = tails[i]
        current = rms_means[i]
        prev = rms_means[i - 1] if i > 0 else None
        if current is not None and prev is not None:
            cue["rms_db_delta"] = round(current - prev, 1)
        else:
            cue["rms_db_delta"] = 0.0
        cues.append(cue)
    return cues


# ---------------------------------------------------------------------------
# Orchestrator + transcript attachment
# ---------------------------------------------------------------------------


@dataclass
class AudioCueResult:
    """Cues plus the evidence they were derived from.

    ``gate`` is the calibrated silence gate (``None`` on the fixed-gate path); ``silences``
    are the spans under it; ``envelope`` is the 100 ms RMS envelope (``[(t, db)]``, rounded);
    ``unverified`` lists what could not be analysed, as ``{"what", "why"}`` items for
    ``run["unverified"]`` (L8-E-006): nothing downstream may read them as "analysed, fine".
    """

    cues: list[dict]
    gate: GateResult | None = None
    silences: list[tuple[float, float]] = field(default_factory=list)
    envelope: list[tuple[float, float]] = field(default_factory=list)
    unverified: list[dict] = field(default_factory=list)
    #: What found the silences: ``"vad"`` (voice-activity model), ``"rms_gate"`` (calibrated RMS
    #: gate) or ``"fixed"`` (legacy -40 dB ``silencedetect``). Under ``"vad"`` ``gate`` is still
    #: the RMS calibration of the envelope (other analyses read it) and may be unusable while the
    #: silences are fine; ``is_silence_tail`` is set whenever the method produced spans.
    method: str = "rms_gate"
    #: Speech spans the model found (``method == "vad"`` only).
    speech: list[tuple[float, float]] = field(default_factory=list)


def _speech_vs_words(speech: list[tuple[float, float]], words: list[dict]) -> float | None:
    """Seconds of ``speech`` as a share of the seconds the ``words`` span; ``None`` with no words."""
    spans: list[list[float]] = []
    for w in sorted(words, key=lambda w: float(w.get("start_time") or 0.0)):
        try:
            a, b = float(w["start_time"]), float(w["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if b <= a:
            continue
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    word_s = sum(b - a for a, b in spans)
    if word_s <= 0:
        return None
    return sum(b - a for a, b in speech) / word_s


def _result_extra(r: AudioCueResult) -> dict:
    return {
        "gate": r.gate.to_dict() if r.gate else None,
        "silences": [[round(a, 3), round(b, 3)] for a, b in r.silences],
        "envelope": [[round(t, 2), round(db, 1)] for t, db in r.envelope],
        "unverified": r.unverified,
        "method": r.method,
        "speech": [[round(a, 3), round(b, 3)] for a, b in r.speech],
    }


def analyze_audio_cues(
    wav_path: Path,
    words: list[dict],
    *,
    tightness: str | None = None,
    gate: str = "auto",
    use_cache: bool = True,
) -> AudioCueResult:
    """Main entry: RMS envelope, silence spans, per-word cues.

    ``gate="auto"`` (default) finds silence with the voice-activity model when the ``[vad]``
    extra is installed and otherwise with the calibrated RMS gate (L8-E-010); ``result.method``
    says which. ``"vad"`` insists on the model (``VadUnavailable`` when it is missing),
    ``"rms"`` insists on the calibrated gate. On the RMS path, when the material has no credible
    silence level or the envelope could not be read, ``is_silence_tail`` is left unset and
    ``unverified`` says why. ``gate="fixed"`` is the legacy path: ffmpeg ``silencedetect`` at
    -40 dB. ``tightness`` sets the shortest span
    and the guard bands (default ``tight``, the numbers the pipeline always used).
    """
    mode = resolve_gate_mode(gate)
    sig = gate_signature(tightness, mode)
    if use_cache:
        payload = _load_payload(wav_path, sig)
        if (
            payload is not None
            and payload.get("schema") == CACHE_SCHEMA
            and len(payload["cues"]) == len(words)
        ):
            log.info("audio_cues cache hit (%s)", wav_path.name)
            g = payload.get("gate")
            return AudioCueResult(
                cues=payload["cues"],
                gate=GateResult.from_dict(g) if g else None,
                silences=[(a, b) for a, b in payload.get("silences") or []],
                envelope=[(t, db) for t, db in payload.get("envelope") or []],
                unverified=list(payload.get("unverified") or []),
                method=payload.get("method") or ("fixed" if gate == "fixed" else "rms_gate"),
                speech=[(a, b) for a, b in payload.get("speech") or []],
            )

    try:
        envelope = probe_rms_envelope(wav_path)
    except Exception as exc:
        log.warning("astats crashed (%s): %s", wav_path.name, exc)
        envelope = []

    t = tightness_settings(tightness)
    unverified: list[dict] = []
    gate_result: GateResult | None = None
    speech: list[tuple[float, float]] = []
    method = "fixed" if mode == "fixed" else "rms_gate"
    silences: list[tuple[float, float]] = []
    silence_known = False
    fell_back = (
        False  # an auto-mode model failure: the RMS answer must not be cached as the VAD one
    )
    if mode == "fixed":
        try:
            silences = probe_silences(wav_path)
        except Exception as exc:
            log.warning("silencedetect crashed (%s): %s", wav_path.name, exc)
            silences = []
        silence_known = True
    else:
        # The RMS calibration runs under the model too: the envelope analyses (cut snapping,
        # swallowed retakes, prosody) read its gate.
        gate_result = calibrate_gate([db for _, db in envelope], tightness or "tight")
        if mode == "vad":
            try:
                found = vad.detect_speech(wav_path)
                speech = found.spans
                silences = vad.silences_between(
                    speech, found.duration_s, min_duration_s=t.min_strip_s
                )
                silence_known = True
                method = "vad"
                heard = _speech_vs_words(speech, words)
                if heard is not None and heard < VAD_MIN_SPEECH_RATIO:
                    unverified.append(
                        {
                            "what": "silence_method",
                            "why": (
                                f"the voice-activity model heard speech for {heard:.0%} of the "
                                "time the transcript has words; very quiet or distant speech is "
                                "scored as not-speech, so the silences found here may include "
                                "speech: listen before cutting on them"
                            ),
                        }
                    )
            except (vad.VadUnavailable, OSError) as exc:
                if gate == "vad":
                    raise
                fell_back = True
                log.warning("VAD failed on %s (%s); using the RMS gate", wav_path.name, exc)
                unverified.append(
                    {
                        "what": "silence_method",
                        "why": f"the voice-activity model failed ({exc}); the RMS gate was used",
                    }
                )
        if method == "rms_gate":
            if gate_result.usable:
                silences = spans_below_gate(
                    envelope, gate_result.gate_db, min_duration_s=t.min_strip_s
                )
                silence_known = True
                if gate_result.marginal:
                    unverified.append(
                        {
                            "what": "silence_gate",
                            "why": (
                                f"gate {gate_result.gate_db:g} dB is marginal: room tone "
                                f"{gate_result.trough_db:g} dB and speech {gate_result.peak_db:g} dB "
                                "are barely apart; silences found here are low confidence"
                            ),
                        }
                    )
            else:
                unverified.append(
                    {
                        "what": "silence_gate",
                        "why": f"{gate_result.reason}; silence tails were not computed for {wav_path.name}",
                    }
                )

    cues = derive_cues(
        words,
        silences,
        envelope,
        silence_known=silence_known,
        tail_lead_s=VAD_TAIL_LEAD_S if method == "vad" else None,
    )
    result = AudioCueResult(cues, gate_result, silences, envelope, unverified, method, speech)
    if use_cache and len(cues) == len(words) and not fell_back:
        _save_cached(wav_path, cues, _result_extra(result), sig)
    return result


def compute_audio_cues(
    wav_path: Path,
    words: list[dict],
    *,
    use_cache: bool = True,
    tightness: str | None = None,
    gate: str = "auto",
) -> list[dict]:
    """Per-word cue list (parallel to ``words``); see :func:`analyze_audio_cues`.

    Any ffmpeg failure falls back to pause-only cues so the stage never blocks
    analyze progression. Callers that also want the gate, the silence spans, the
    envelope and the ``unverified`` items call :func:`analyze_audio_cues`.
    """
    return analyze_audio_cues(
        wav_path, words, tightness=tightness, gate=gate, use_cache=use_cache
    ).cues


def attach_cues_to_transcript(
    transcript: list[dict],
    cues: list[dict],
) -> list[dict]:
    """Annotate each word with ``audio_cue``. Returns new list of dict copies.

    ``cues`` must be parallel to ``transcript``; a length mismatch
    returns the transcript unchanged (log a warning) so Layer Audio
    never corrupts the run record on a bad compute.
    """
    if len(transcript) != len(cues):
        log.warning(
            "audio_cues length mismatch: transcript=%d cues=%d — attaching skipped",
            len(transcript),
            len(cues),
        )
        return list(transcript)

    out: list[dict] = []
    for word, cue in zip(transcript, cues, strict=True):
        new_word = dict(word)
        new_word["audio_cue"] = dict(cue)
        out.append(new_word)
    return out


# ---------------------------------------------------------------------------
# Stats helper for SSE events + plan surface
# ---------------------------------------------------------------------------


def summarise_cues(cues: list[dict]) -> dict:
    """Compact summary for the SSE event payload + run state.

    Keeps counts small + comparable across runs without leaking the
    per-word cue payload into structured logs (the allowlist wouldn't
    pass it anyway).
    """
    total = len(cues)
    pause_hits = sum(
        1
        for c in cues
        if (c.get("pause_before_ms") or 0) >= SIGNIFICANT_PAUSE_MS
        or (c.get("pause_after_ms") or 0) >= SIGNIFICANT_PAUSE_MS
    )
    silence_tail_hits = sum(1 for c in cues if c.get("is_silence_tail"))
    rms_hits = sum(1 for c in cues if abs(c.get("rms_db_delta") or 0.0) >= SIGNIFICANT_RMS_DELTA_DB)
    return {
        "words_total": total,
        "significant_pause_hits": pause_hits,
        "silence_tail_hits": silence_tail_hits,
        "rms_delta_hits": rms_hits,
    }
