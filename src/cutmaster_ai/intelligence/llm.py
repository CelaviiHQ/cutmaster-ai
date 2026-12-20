"""Single chokepoint for all LLM calls across intelligence tools and AI products.

v1 targets Gemini via google-genai + ``response_schema``. Every agent goes
through ``call_structured`` so:
  - model selection is env-var tunable per agent
  - retry + validation logic lives in one place
  - swapping in a second provider (e.g. Anthropic) is a dispatcher change,
    not a rewrite of every agent.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, TypeVar

from pydantic import BaseModel

from ..config import get_gemini_client
from ..errors import ResolveError

log = logging.getLogger("cutmaster-ai.intelligence.llm")

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# v4 Phase 4.5 — shared vision-call concurrency gate
# ---------------------------------------------------------------------------
#
# Long timelines can trigger dozens of Gemini vision calls (shot_tagger +
# boundary_validator + validator_loop retries). Without a budget, a single
# analyze can saturate the quota and bleed into whatever the user does
# next. Semaphore is shared across both vision agents so the total
# in-flight ceiling is bounded regardless of which layer fires.
#
# Default 3 — plenty for the panel's one-editor-at-a-time usage while
# staying polite to free-tier quotas. Override via
# ``CUTMASTER_VISION_CONCURRENCY`` (positive int).


def _vision_concurrency_limit() -> int:
    raw = os.environ.get("CUTMASTER_VISION_CONCURRENCY", "").strip()
    if not raw:
        return 3
    try:
        v = int(raw)
    except ValueError:
        log.warning("CUTMASTER_VISION_CONCURRENCY not an int (%s), using 3", raw)
        return 3
    return max(1, v)


_VISION_SEM = threading.Semaphore(_vision_concurrency_limit())

# (data, mime_type) — the minimal shape callers need to supply. Keeping the
# public surface as plain bytes + str avoids coupling callers to google-genai
# types; the dispatcher wraps them into ``types.Part.from_bytes`` internally.
ImagePart = tuple[bytes, str]


# ---------------------------------------------------------------------------
# Usage meter and caps (L7-P-007)
# ---------------------------------------------------------------------------
#
# Every model call is counted per process and per agent from ``usage_metadata``. Caps are
# opt-in and refuse *before* the call:
#   CUTMASTER_VISION_MAX_IMAGES_PER_CALL  images in one request (unset or 0 = unlimited)
#   CUTMASTER_AI_TOKEN_BUDGET             tokens (in + out) for the process lifetime
#   CUTMASTER_AI_CALL_TIMEOUT_S           wall-clock seconds to wait for one call
#   CUTMASTER_VISION_MAX_WIDTH            longer edge; larger frames are downscaled by ffmpeg first
# ``budget_scope`` caps one job or clip; day caps need persistence and live in L9. No
# database code is imported here: ``set_usage_sink`` lets the panel or server persist records.

_usage_lock = threading.Lock()
_totals: dict[str, int] = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "images": 0}
_by_agent: dict[str, dict[str, int]] = {}
_usage_sink: Callable[[dict], None] | None = None
_scopes: contextvars.ContextVar[tuple] = contextvars.ContextVar(
    "cutmaster_budget_scopes", default=()
)


class _Scope:
    def __init__(self, job_id: str, max_tokens: int | None, max_images: int | None):
        self.job_id, self.max_tokens, self.max_images = job_id, max_tokens, max_images
        self.tokens = 0
        self.images = 0
        self.calls = 0

    def snapshot(self) -> dict:
        return {
            "job_id": self.job_id,
            "calls": self.calls,
            "tokens": self.tokens,
            "images": self.images,
        }


def _env_int(name: str) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        log.warning("%s is not an integer (%s); ignored", name, raw)
        return 0


def _env_float(name: str) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        log.warning("%s is not a number (%s); ignored", name, raw)
        return 0.0


def set_usage_sink(sink: Callable[[dict], None] | None) -> None:
    """Install (or, with None, remove) the callable that receives every usage record.

    A record is ``{ts, agent, provider, model, tokens_in, tokens_out, images, scope}`` (plus
    ``units`` when ``report_usage`` was given some); ``scope`` is the innermost
    ``budget_scope`` job id or None. A sink that raises is logged and ignored.
    """
    global _usage_sink
    _usage_sink = sink


def usage_snapshot() -> dict:
    """Totals for this process: ``{total: {...}, by_agent: {agent: {...}}}`` (copies)."""
    with _usage_lock:
        return {
            "total": dict(_totals),
            "by_agent": {a: dict(v) for a, v in _by_agent.items()},
        }


def reset_usage() -> None:
    """Zero the meter (tests, or a panel that starts a new session)."""
    with _usage_lock:
        for key in _totals:
            _totals[key] = 0
        _by_agent.clear()


@contextlib.contextmanager
def budget_scope(
    job_id: str, max_tokens: int | None = None, max_images: int | None = None
) -> Iterator[dict]:
    """Cap one job: calls made inside count against ``max_tokens`` / ``max_images``.

    Scopes nest (every enclosing scope is charged and checked); a call that would break a cap
    raises :class:`BudgetExceeded` before it is made. Tokens are known only after a call, so a
    token cap refuses the *next* call once reached. Yields a ``{job_id, calls, tokens,
    images}`` dict that holds the totals once the block ends. Scopes follow the calling thread's context, not worker threads.
    """
    scope = _Scope(job_id, max_tokens, max_images)
    token = _scopes.set((*_scopes.get(), scope))
    try:
        view = scope.snapshot()
        yield view
    finally:
        view.update(scope.snapshot())
        _scopes.reset(token)


def _precheck(agent: str, images: int) -> None:
    """Refuse a call that would break a cap; raises :class:`BudgetExceeded`."""
    cap = _env_int("CUTMASTER_VISION_MAX_IMAGES_PER_CALL")
    if cap and images > cap:
        raise BudgetExceeded(
            f"{agent}: {images} images in one request is over CUTMASTER_VISION_MAX_IMAGES_PER_CALL "
            f"({cap}); send fewer frames or raise the variable"
        )
    budget = _env_int("CUTMASTER_AI_TOKEN_BUDGET")
    if budget:
        with _usage_lock:
            used = _totals["tokens_in"] + _totals["tokens_out"]
        if used >= budget:
            raise BudgetExceeded(
                f"{agent}: this process has used {used} tokens, at or over "
                f"CUTMASTER_AI_TOKEN_BUDGET ({budget}); raise the variable or restart"
            )
    for scope in _scopes.get():
        if scope.max_images is not None and scope.images + images > scope.max_images:
            raise BudgetExceeded(
                f"{agent}: job {scope.job_id!r} would send {scope.images + images} images, over "
                f"its cap of {scope.max_images}"
            )
        if scope.max_tokens is not None and scope.tokens >= scope.max_tokens:
            raise BudgetExceeded(
                f"{agent}: job {scope.job_id!r} has used {scope.tokens} tokens, at its cap of "
                f"{scope.max_tokens}"
            )


def report_usage(
    agent: str,
    provider: str,
    model: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
    images: int = 0,
    units: Any = None,
) -> dict:
    """Add one call to the meter and pass the record to the sink; returns the record.

    Public so a speech-to-text provider reports into the same meter (``units`` is free-form,
    for example ``{"audio_s": 61.2}``). Model calls made here report themselves.
    """
    tokens_in, tokens_out, images = int(tokens_in or 0), int(tokens_out or 0), int(images or 0)
    scopes = _scopes.get()
    with _usage_lock:
        for bucket in (_totals, _by_agent.setdefault(agent, dict.fromkeys(_totals, 0))):
            bucket["calls"] += 1
            bucket["tokens_in"] += tokens_in
            bucket["tokens_out"] += tokens_out
            bucket["images"] += images
        for scope in scopes:
            scope.calls += 1
            scope.tokens += tokens_in + tokens_out
            scope.images += images
    record = {
        "ts": time.time(),
        "agent": agent,
        "provider": provider,
        "model": model,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "images": images,
        "scope": scopes[-1].job_id if scopes else None,
    }
    if units is not None:
        record["units"] = units
    sink = _usage_sink
    if sink is not None:
        try:
            sink(record)
        except Exception as exc:  # noqa: BLE001 - a broken sink must not fail the model call
            log.warning("usage sink raised %s: %s", type(exc).__name__, exc)
    return record


def _quota_error(exc: BaseException) -> ResolveError | None:
    """A typed error when ``exc`` is Gemini saying the quota or the credits are used up (HTTP 402 or
    429, status ``RESOURCE_EXHAUSTED``); None for any other failure. The Google client's errors carry
    ``code`` and ``status``; the text is checked too for a client that wraps them."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "")
    text = f"{type(exc).__name__} {exc}"
    if code in (402, 429) or "RESOURCE_EXHAUSTED" in status or "RESOURCE_EXHAUSTED" in text:
        return GeminiQuotaExhausted(
            "Gemini quota or credits exhausted"
            + (f" (HTTP {code})" if isinstance(code, int) else "")
            + ". Nothing was sent that the API accepted."
        )
    return None


def _call_with_timeout(fn: Callable[[], Any], agent: str) -> Any:
    """Run ``fn`` and wait at most ``CUTMASTER_AI_CALL_TIMEOUT_S`` seconds for it (0 = no limit).

    A call that overruns keeps running on its worker thread (Python cannot stop it) but the
    caller gets :class:`AgentError` at once. A quota or credits error from Gemini comes back as
    :class:`GeminiQuotaExhausted` (typed, so it is logged as a plain error, not with a traceback).
    """
    limit = _env_float("CUTMASTER_AI_CALL_TIMEOUT_S")
    if not limit:
        try:
            return fn()
        except Exception as exc:
            typed = _quota_error(exc)
            if typed is None:
                raise
            raise typed from None
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cutmaster-llm")
    future = pool.submit(fn)
    try:
        return future.result(timeout=limit)
    except Exception as exc:
        if isinstance(exc, FutureTimeout):
            raise AgentError(
                f"{agent}: the model call took longer than CUTMASTER_AI_CALL_TIMEOUT_S ({limit:g} s)"
            ) from None
        typed = _quota_error(exc)
        if typed is None:
            raise
        raise typed from None
    finally:
        pool.shutdown(wait=False)


def _downscale_images(images: Sequence[ImagePart] | None) -> list[ImagePart]:
    """Shrink frames wider or taller than ``CUTMASTER_VISION_MAX_WIDTH`` with ffmpeg (0 = off)."""
    out = list(images or ())
    limit = _env_int("CUTMASTER_VISION_MAX_WIDTH")
    if not limit or not out:
        return out
    import tempfile

    from ..utils import proc

    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ValueError(
            "CUTMASTER_VISION_MAX_WIDTH is set but ffmpeg was not found; install ffmpeg "
            "or unset the variable."
        )
    shrunk: list[ImagePart] = []
    for data, mime in out:
        ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(mime)
        if ext is None or not data:
            shrunk.append((data, mime))
            continue
        with tempfile.TemporaryDirectory(prefix="cutmaster-llm-") as tmp:
            src, dst = os.path.join(tmp, "in" + ext), os.path.join(tmp, "out" + ext)
            with open(src, "wb") as fh:
                fh.write(data)
            res = proc.safe_run(
                proc.ffmpeg_cmd(
                    "-y", "-i", src, "-vf",
                    f"scale=w='min(iw,{limit})':h='min(ih,{limit})':force_original_aspect_ratio=decrease",
                    "-frames:v", "1", dst,
                    ffmpeg=ffmpeg,
                ),
                timeout=60,
            )  # fmt: skip
            if res.ok and os.path.isfile(dst):
                with open(dst, "rb") as fh:
                    shrunk.append((fh.read(), mime))
            else:
                log.warning(
                    "could not downscale a frame (%s); sending it as it is", res.stderr[-200:]
                )
                shrunk.append((data, mime))
    return shrunk


# ---------------------------------------------------------------------------
# Model dispatch — env var overrides per agent
# ---------------------------------------------------------------------------


DEFAULTS: dict[str, str] = {
    # gemini-3-flash-preview was observed running 3:40 per call in
    # preview-channel queues — moving Director + Marker to the lite-preview
    # (same model the other agents use) brings calls back to 2–10 s.
    "director": "gemini-3.1-flash-lite",
    "marker": "gemini-3.1-flash-lite",
    "autodetect": "gemini-3.1-flash-lite",
    "theme": "gemini-3.1-flash-lite",
    "reconcile": "gemini-3.1-flash-lite",
    "stt": "gemini-3.1-flash-lite",  # stt.py has its own override for legacy
    # v4 Layer C / Layer A vision agents. Same lite default; per-agent
    # overrides via CUTMASTER_SHOT_TAGGER_MODEL / CUTMASTER_BOUNDARY_VALIDATOR_MODEL.
    "shot_tagger": "gemini-3.1-flash-lite",
    "boundary_validator": "gemini-3.1-flash-lite",
    # Story-coherence critic (Implementation/optimizaiton/story-critic.md).
    # Defaults to the same lite-preview slug as the other agents because the
    # non-lite gemini-3.1-flash is not available on the v1beta endpoint.
    # Override with CUTMASTER_STORY_CRITIC_MODEL once a non-lite slug ships.
    "story_critic": "gemini-3.1-flash-lite",
    # Stateless MCP tools (vision.py, color_assist.py, timeline_critique.py) that used to
    # hard-code ``gemini-2.0-flash``. Overrides: CUTMASTER_VISION_MODEL,
    # CUTMASTER_COLOR_ASSIST_MODEL, CUTMASTER_CRITIQUE_MODEL.
    "vision": "gemini-3.1-flash-lite",
    "color_assist": "gemini-3.1-flash-lite",
    "critique": "gemini-3.1-flash-lite",
    # One call per contact sheet of cuts (``cutmaster_visual_continuity_check``).
    # Override with CUTMASTER_CONTINUITY_MODEL.
    "continuity": "gemini-3.1-flash-lite",
    # Image-output model for look references (L7-O-011): the API lists it as "Nano Banana 3".
    # Override with CUTMASTER_LOOK_REFERENCE_MODEL; ``models.list()`` is the source of truth.
    "look_reference": "gemini-nano-banana-3",
}


def model_for(agent: str) -> str:
    """Resolve the model slug for a given agent.

    Checks ``CUTMASTER_<AGENT>_MODEL`` env var, then falls back to default.
    Raises ``ValueError`` for an agent that is neither in ``DEFAULTS`` nor overridden.
    """
    env_key = f"CUTMASTER_{agent.upper()}_MODEL"
    override = os.environ.get(env_key)
    if override:
        return override
    try:
        return DEFAULTS[agent]
    except KeyError:
        raise ValueError(
            f"Unknown agent {agent!r}: add it to llm.DEFAULTS or set {env_key}. "
            f"Registered agents: {', '.join(sorted(DEFAULTS))}"
        ) from None


# ---------------------------------------------------------------------------
# Cache signatures (L7-P-008)
# ---------------------------------------------------------------------------
#
# A cache keyed on the source file and timestamps alone serves stale tags once the model slug,
# the prompt or the response schema changes. A caller stores ``request_meta(...)`` beside each
# cache entry and compares with ``signature_diff`` when it reads one back.

_SIGNATURE_PARTS = (
    ("model", "model_changed"),
    ("prompt_hash", "prompt_changed"),
    ("schema_hash", "schema_changed"),
    ("extra_hash", "extra_changed"),
)


def _digest(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def request_meta(
    agent: str,
    prompt_template: str,
    response_schema: type[BaseModel] | None = None,
    **extra: Any,
) -> dict:
    """The parts of a request that decide its answer, hashed, plus their combined ``signature``.

    ``model`` is the slug from :func:`model_for`; ``prompt_hash`` hashes the template text;
    ``schema_hash`` the schema's ``model_json_schema()`` (None schema for a free-text agent);
    ``extra_hash`` any keyword extras (sampling settings, a version number).
    """
    schema = response_schema.model_json_schema() if response_schema is not None else None
    parts = {
        "model": model_for(agent),
        "prompt_hash": _digest(prompt_template),
        "schema_hash": _digest(schema),
        "extra_hash": _digest(extra),
    }
    return {**parts, "signature": _digest(parts)}


def request_signature(
    agent: str,
    prompt_template: str,
    response_schema: type[BaseModel] | None = None,
    **extra: Any,
) -> str:
    """One sha1 hex string over :func:`request_meta`'s parts; store it beside a cache entry."""
    return request_meta(agent, prompt_template, response_schema, **extra)["signature"]


def signature_diff(old_meta: Any, new_meta: Any) -> list[str]:
    """Why two requests differ: ``model_changed``, ``prompt_changed``, ``schema_changed``,
    ``extra_changed``; empty when they match.

    Takes the dicts from :func:`request_meta`. Given bare signature strings it can only say
    ``signature_changed``; an old entry that lacks a part counts that part as changed.
    """
    if not isinstance(old_meta, dict) or not isinstance(new_meta, dict):
        return [] if old_meta == new_meta else ["signature_changed"]
    reasons = [name for key, name in _SIGNATURE_PARTS if old_meta.get(key) != new_meta.get(key)]
    if not reasons and old_meta.get("signature") != new_meta.get("signature"):
        reasons.append("signature_changed")
    return reasons


# ---------------------------------------------------------------------------
# Provider status (L7-P-009)
# ---------------------------------------------------------------------------


def provider_status() -> dict:
    """What this install can do, without calling anything: for ``doctor`` and the Setup card.

    ``gemini`` (key set, SDK importable, the model slug per agent), ``ffmpeg`` (path or None),
    ``stt`` (which transcription providers are configured), ``key_free_vision`` (always True:
    ``cutmaster_capture_frame`` and ``cutmaster_contact_sheet`` need no key) and
    ``install_guidance`` for each missing piece. Nothing is installed or imported to find out
    (the SDK is looked up with ``importlib.util.find_spec``).
    """
    import importlib.util

    from .. import config
    from ..utils import proc

    try:
        sdk = importlib.util.find_spec("google.genai") is not None
    except (ImportError, ValueError):
        sdk = False
    key_set = bool(config.GEMINI_API_KEY)
    ffmpeg = proc.which_tool("ffmpeg")
    try:
        from ..cutmaster.stt.base import available_providers

        stt = available_providers()
    except Exception as exc:  # noqa: BLE001 - a status report must not fail
        log.warning("stt provider status unavailable: %s", exc)
        stt = {}
    guidance: dict[str, str] = {}
    if not sdk:
        guidance["gemini_sdk"] = "Install the Gemini SDK: pip install 'cutmaster-ai[ai]'"
    if not key_set:
        guidance["gemini_key"] = "Set GEMINI_API_KEY in the environment or the dotenv file."
    if not ffmpeg:
        guidance["ffmpeg"] = "Install ffmpeg (macOS: brew install ffmpeg)."
    if stt and not any(stt.values()):
        guidance["stt"] = "Set DEEPGRAM_API_KEY (preferred) or GEMINI_API_KEY for transcription."
    return {
        "gemini": {
            "key_set": key_set,
            "sdk_importable": sdk,
            "models": {agent: model_for(agent) for agent in sorted(DEFAULTS)},
        },
        "ffmpeg": {"path": ffmpeg},
        "stt": stt,
        "key_free_vision": True,
        "install_guidance": guidance,
        "no_auto_install": True,
    }


def require_gemini(feature: str, hint: str = ""):
    """Return the Gemini client or raise ``ValueError`` naming ``feature`` and how to fix it.

    The key is read once, when ``config`` is imported: ``config`` loads the dotenv file in the
    working directory and then the one at the repo root (neither overrides a variable already
    in the environment) *before* it reads ``GEMINI_API_KEY``, so a key added after the server
    started is not seen until it restarts.  ``hint`` is appended for tools that have a
    key-free alternative.
    """
    client = get_gemini_client()
    if client is None:
        message = f"{feature} needs GEMINI_API_KEY. Set it in your environment or dotenv file."
        raise ValueError(f"{message} {hint}".strip())
    return client


def call_text(
    agent: str,
    prompt: str,
    images: Sequence[ImagePart] | None = None,
    *,
    temperature: float = 0.3,
) -> str:
    """One free-text Gemini call through the shared chokepoint; returns the response text.

    Uses the same client, per-agent model selection (``model_for``), vision semaphore (when
    ``images`` is given) and token logging as :func:`call_structured`.  An empty response
    raises :class:`AgentError`.  Callers hold no Resolve call gate while this runs.
    """
    client = require_gemini(f"The {agent} agent")

    from google.genai import types  # deferred — optional dependency

    model = model_for(agent)
    _precheck(agent, len(images or ()))
    parts = []
    for data, mime in _downscale_images(images):
        if not data:
            raise ValueError("image data must be non-empty bytes")
        parts.append(types.Part.from_bytes(data=data, mime_type=mime))
    contents: list = [prompt, *parts]
    config = types.GenerateContentConfig(temperature=temperature)

    def _generate():
        if parts:
            with _VISION_SEM:
                return client.models.generate_content(model=model, contents=contents, config=config)
        return client.models.generate_content(model=model, contents=contents, config=config)

    call_start = time.monotonic()
    response = _call_with_timeout(_generate, agent)
    elapsed_ms = int((time.monotonic() - call_start) * 1000)

    tokens_in = _safe_token_count(response, "prompt_token_count")
    tokens_out = _safe_token_count(response, "candidates_token_count")
    report_usage(agent, "gemini", model, tokens_in or 0, tokens_out or 0, len(parts))
    log.info(
        "agent=%s call=text elapsed_ms=%d tokens_in=%s tokens_out=%s images=%d",
        agent,
        elapsed_ms,
        tokens_in,
        tokens_out,
        len(parts),
        extra={
            "model": model,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "elapsed_ms": elapsed_ms,
            "cache_hit": False,
        },
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise AgentError(f"{agent} agent: the model returned no text (model {model})")
    return text


class ImageResult:
    """What an image-output call returned: the images, the model's words and what it cost."""

    def __init__(
        self, images: list[ImagePart], text: str, model: str, tokens_in: int, tokens_out: int
    ):
        self.images, self.text, self.model = images, text, model
        self.tokens_in, self.tokens_out = tokens_in, tokens_out


def call_image(
    agent: str,
    prompt: str,
    images: Sequence[ImagePart] | None = None,
    *,
    aspect_ratio: str = "",
    image_size: str = "",
    timeout_s: float = 240.0,
) -> ImageResult:
    """One image-output Gemini call (an "image model"): returns the pictures it made and its text.

    Same client, per-agent model slug (``model_for``), vision semaphore, caps and usage meter as
    :func:`call_text`; the meter counts the call under ``agent`` with the input image count.
    ``aspect_ratio`` ("16:9") and ``image_size`` ("1K", "2K") go to the model's image config when
    given.  A response with no image (a refusal, a safety block) raises :class:`AgentError` with the
    model's own words.  ``timeout_s`` is the HTTP timeout; an overrun raises the SDK's error.
    """
    client = require_gemini(f"The {agent} agent")

    from google.genai import types  # deferred — optional dependency

    model = model_for(agent)
    _precheck(agent, len(images or ()))
    parts = []
    for data, mime in _downscale_images(images):
        if not data:
            raise ValueError("image data must be non-empty bytes")
        parts.append(types.Part.from_bytes(data=data, mime_type=mime))
    image_config = None
    if aspect_ratio or image_size:
        image_config = types.ImageConfig(
            aspect_ratio=aspect_ratio or None, image_size=image_size or None
        )
    config = types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=image_config,
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
    )
    contents: list = [prompt, *parts]

    def _generate():
        with _VISION_SEM:
            return client.models.generate_content(model=model, contents=contents, config=config)

    call_start = time.monotonic()
    response = _call_with_timeout(_generate, agent)
    elapsed_ms = int((time.monotonic() - call_start) * 1000)

    made: list[ImagePart] = []
    words: list[str] = []
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            blob = getattr(part, "inline_data", None)
            if blob is not None and getattr(blob, "data", None):
                made.append((blob.data, getattr(blob, "mime_type", None) or "image/png"))
            elif isinstance(getattr(part, "text", None), str) and part.text.strip():
                words.append(part.text.strip())
    tokens_in = _safe_token_count(response, "prompt_token_count") or 0
    tokens_out = _safe_token_count(response, "candidates_token_count") or 0
    report_usage(
        agent, "gemini", model, tokens_in, tokens_out, len(parts), units={"images_out": len(made)}
    )
    log.info(
        "agent=%s call=image elapsed_ms=%d tokens_in=%s tokens_out=%s images_in=%d images_out=%d",
        agent, elapsed_ms, tokens_in, tokens_out, len(parts), len(made),
    )  # fmt: skip
    if not made:
        feedback = getattr(response, "prompt_feedback", None)
        raise AgentError(
            f"{agent} agent: the model returned no image (model {model}). "
            f"Its words: {' '.join(words) or '(none)'}"
            + (f" Prompt feedback: {feedback}." if feedback else "")
        )
    return ImageResult(made, "\n".join(words), model, tokens_in, tokens_out)


# ---------------------------------------------------------------------------
# Structured call with retry + validation
# ---------------------------------------------------------------------------


class AgentError(RuntimeError):
    """Raised when an agent's output is still invalid after all retries."""


class GeminiQuotaExhausted(ResolveError, AgentError):
    """Gemini refused a call because the quota or the credits are used up (HTTP 402 or 429)."""

    code = "GEMINI_QUOTA_EXHAUSTED"
    category = "not_applied"
    remediation = (
        "Check the Gemini plan and billing for GEMINI_API_KEY, wait for the quota to reset, or use "
        "a model that runs on this machine (cutmaster_describe_shot with model='local')."
    )


class BudgetExceeded(AgentError):
    """A usage cap refused a model call before it was made (``budget_scope`` or an env cap)."""


def call_structured(
    agent: str,
    prompt: str,
    response_schema: type[T],
    *,
    temperature: float = 0.3,
    max_retries: int = 3,
    validate: Callable[[T], list[str]] | None = None,
    accept_best_effort: bool = False,
    images: Sequence[ImagePart] | None = None,
    summarise_attempt: Callable[[T], str] | None = None,
) -> T:
    """Call Gemini with ``response_schema`` enforcement + optional validator.

    If ``validate`` returns a non-empty list of errors, the call is retried
    with the errors fed back into the prompt. After ``max_retries``:
      - ``accept_best_effort=True``: return the attempt with the fewest
        validation errors (caller surfaces the remaining errors as warnings
        rather than failing the request).
      - ``accept_best_effort=False`` (default): raise :class:`AgentError`.

    Retry feedback is cumulative: every prior attempt's errors (plus its
    optional summary) are rendered into a ``PREVIOUS ATTEMPTS`` block so
    the model can see what it already tried instead of getting only the
    most recent failure. Without this, multi-constraint validators
    (e.g. Director coverage + duration + boundaries) can random-walk —
    the model fixes constraint A on attempt 2, breaks constraint B,
    then re-introduces A's failure on attempt 3 because it has no memory
    of the trade-off it made.

    Args:
        agent: Logical agent name — used to pick the model via env override.
        prompt: System+user prompt concatenated (Gemini has no system slot).
        response_schema: Pydantic model Gemini must match.
        temperature: Sampling temperature (default 0.3 — agents should be
            mostly deterministic).
        max_retries: Max attempts including the first call.
        validate: Optional callback returning a list of error strings; empty
            list means accept.
        accept_best_effort: When all retries fail, return the best attempt
            instead of raising. The returned object's ``_validation_errors``
            attribute (set via object.__setattr__) carries the final error
            list so the caller can surface warnings. Use only for agents
            whose output is a *suggestion* reviewed by the editor.
        images: Optional list of ``(bytes, mime_type)`` tuples for vision
            agents. Appended to the request contents after the prompt so
            the model sees ``[prompt, image_0, image_1, ...]``. v4 Layer C
            (shot tagging) and Layer A (boundary validator) use this to
            inject sampled frames. All vision calls go through here so
            cost telemetry + retry logic stay in one place.
        summarise_attempt: Optional callback that turns a parsed (but
            invalid) attempt into a one-line summary. Rendered above the
            attempt's error list in the cumulative feedback block so the
            model can distinguish "I tried 11 segments at 261s" from
            "I tried 10 segments at 165s" — different shapes, different
            failure modes. Receives the same parsed object the validator
            saw; should not raise (raises are caught and the summary is
            simply skipped).
    """
    client = get_gemini_client()
    if client is None:
        raise ValueError("GEMINI_API_KEY not set. Add it to .env or the environment.")

    from google.genai import types  # deferred — optional dependency

    model = model_for(agent)
    log.info("agent=%s model=%s", agent, model)

    image_parts: list = []
    if images:
        for data, mime in _downscale_images(images):
            if not data:
                raise ValueError("image data must be non-empty bytes")
            image_parts.append(types.Part.from_bytes(data=data, mime_type=mime))

    best_parsed: T | None = None
    best_errors: list[str] = []
    # Cumulative attempt history — every prior attempt's errors and
    # optional summary, rendered into the next retry's prompt so the
    # model sees the full trade-off space, not just the last failure.
    attempt_history: list[dict] = []
    # Sum token usage across every retry inside this call_structured
    # invocation. The iterative-critic-loop reads `_token_usage` off the
    # returned plan to feed its per-iteration token-budget check, so any
    # retry that fired must be billed even if its parse was discarded.
    total_tokens_in = 0
    total_tokens_out = 0

    for attempt in range(1, max_retries + 1):
        retry_prompt = prompt + _build_retry_block(attempt_history)

        contents: list = [retry_prompt, *image_parts] if image_parts else [retry_prompt]

        # Vision calls go through the shared semaphore so shot_tagger +
        # boundary_validator + any future vision agent never exceed the
        # configured concurrent-call budget. Non-vision calls skip the
        # gate entirely — they're already cheap by comparison.
        _precheck(agent, len(image_parts))

        def _generate(contents=contents):
            def once():
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )

            if image_parts:
                with _VISION_SEM:
                    return once()
            return once()

        call_start = time.monotonic()
        response = _call_with_timeout(_generate, agent)
        elapsed_ms = int((time.monotonic() - call_start) * 1000)

        # v4 Phase 4.5.5 — per-call cost telemetry. Logs only; no UI
        # surface. Gemini exposes usage under ``usage_metadata`` with
        # ``prompt_token_count`` / ``candidates_token_count``. Guarded
        # because older SDK versions may not populate it.
        tokens_in = _safe_token_count(response, "prompt_token_count")
        tokens_out = _safe_token_count(response, "candidates_token_count")
        report_usage(agent, "gemini", model, tokens_in or 0, tokens_out or 0, len(image_parts))
        if tokens_in is not None:
            total_tokens_in += tokens_in
        if tokens_out is not None:
            total_tokens_out += tokens_out
        log.info(
            "agent=%s attempt=%d elapsed_ms=%d tokens_in=%s tokens_out=%s",
            agent,
            attempt,
            elapsed_ms,
            tokens_in,
            tokens_out,
            extra={
                "model": model,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "elapsed_ms": elapsed_ms,
                "cache_hit": False,  # in-process call, not a cache replay
            },
        )

        parsed = _parse_response(response, response_schema)

        if validate is None:
            _stash_token_usage(parsed, total_tokens_in, total_tokens_out)
            return parsed

        errors = validate(parsed)
        if not errors:
            _stash_token_usage(parsed, total_tokens_in, total_tokens_out)
            return parsed

        log.warning("agent=%s attempt=%d validation_errors=%d", agent, attempt, len(errors))
        if best_parsed is None or len(errors) < len(best_errors):
            best_parsed = parsed
            best_errors = errors

        entry: dict = {"attempt": attempt, "errors": errors}
        if summarise_attempt is not None:
            try:
                summary = summarise_attempt(parsed)
            except Exception as exc:  # noqa: BLE001 — never let a summary helper kill a retry
                log.warning(
                    "agent=%s summarise_attempt raised %s; rendering attempt without summary",
                    agent,
                    exc,
                )
            else:
                if summary:
                    entry["summary"] = summary
        attempt_history.append(entry)

    if accept_best_effort and best_parsed is not None:
        log.warning(
            "agent=%s using best-effort after %d retries (%d remaining errors)",
            agent,
            max_retries,
            len(best_errors),
        )
        try:
            object.__setattr__(best_parsed, "_validation_errors", best_errors)
            object.__setattr__(best_parsed, "_attempt_history", attempt_history)
        except Exception:
            pass  # Pydantic v2 allows __setattr__ on extra attrs; swallow otherwise
        _stash_token_usage(best_parsed, total_tokens_in, total_tokens_out)
        return best_parsed

    raise AgentError(
        f"{agent} agent failed after {max_retries} retries. "
        f"Last errors: {attempt_history[-1]['errors'] if attempt_history else []}"
    )


def _build_retry_block(history: list[dict]) -> str:
    """Render the cumulative ``PREVIOUS ATTEMPTS`` block for the next retry.

    Returns the empty string for the first attempt (no history yet).
    Each prior attempt is rendered as ``Attempt N: <summary>`` followed
    by an indented bullet list of the validation errors that fired on
    that attempt. The model gets the full trade-off picture instead of
    only the last failure, which is what stops the random-walk between
    "fix coverage by adding clip X" → "now duration is over" → "drop X
    again" cycles.

    Token cost: roughly 30-80 tokens per attempt (1 summary line + 2-5
    error lines). Five attempts add ~300 tokens to the prompt — cheap
    next to the retry's regenerate cost.
    """
    if not history:
        return ""
    lines: list[str] = [
        "",
        "PREVIOUS ATTEMPTS — these failed validation. Do not repeat the same",
        "approach; produce something materially different that satisfies",
        "every constraint listed in the rules above.",
        "",
    ]
    for entry in history:
        n = entry["attempt"]
        summary = entry.get("summary")
        errs = entry.get("errors") or []
        header = f"Attempt {n}: {summary}" if summary else f"Attempt {n}:"
        lines.append(header)
        for err in errs:
            lines.append(f"  - {err}")
        lines.append("")
    lines.append(
        "Now produce a plan that avoids every failure mode above and satisfies "
        "every constraint in the rules section."
    )
    return "\n".join(lines)


def _stash_token_usage(parsed, tokens_in: int, tokens_out: int) -> None:
    """Attach summed retry-token totals to the returned parsed object.

    The iterative-critic-loop reads ``getattr(plan, "_token_usage", {})``
    off the returned Director plan and accumulates the totals across
    iterations to enforce ``CUTMASTER_STORY_CRITIC_TOKEN_BUDGET``.
    Callers that don't care simply never look at the attribute.
    Mirrors the existing ``_validation_errors`` stash idiom.
    """
    try:
        object.__setattr__(parsed, "_token_usage", {"in": tokens_in, "out": tokens_out})
    except Exception:
        pass


def _safe_token_count(response, attr: str) -> int | None:
    """Best-effort extract of a token count from Gemini's ``usage_metadata``.

    Older google-genai SDK versions (and some response shapes) don't
    populate ``usage_metadata``; those calls log ``tokens_in=None`` /
    ``tokens_out=None`` rather than crashing the telemetry path.
    """
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    value = getattr(usage, attr, None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_response(response, schema: type[T]) -> T:
    """Extract a Pydantic instance from the Gemini response, tolerating both
    the SDK's ``.parsed`` attribute and a raw JSON fallback.
    """
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed

    try:
        payload = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise AgentError(f"model returned non-JSON: {exc}") from exc

    # Tolerate bare-array responses by wrapping if schema has a single list
    # field (the way TranscriptResponse does).
    if isinstance(payload, list):
        list_fields = [
            name
            for name, f in schema.model_fields.items()
            if getattr(f.annotation, "__origin__", None) is list
        ]
        if len(list_fields) == 1:
            payload = {list_fields[0]: payload}

    try:
        return schema.model_validate(payload)
    except Exception as exc:  # pydantic ValidationError
        raise AgentError(f"schema validation failed: {exc}") from exc
