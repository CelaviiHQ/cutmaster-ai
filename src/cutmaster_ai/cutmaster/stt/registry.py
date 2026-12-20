"""Provider registry for speech-to-text (L8-E-020).

One table says which engines exist, how to ask whether each is usable, how to call it and what
to tell a user who cannot use it. ``base.transcribe_audio``, ``base.available_providers`` and
the panel's provider picker all read it, so adding an engine is one :func:`register` call.

The built-in providers are registered here with lazy wrappers: importing this module imports
no SDK and no provider module, and each wrapper looks its provider module up when it is called
(so tests, and users, can still replace ``deepgram.transcribe`` or ``gemini.is_configured``).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("cutmaster-ai.cutmaster.stt.registry")


class ProviderUnavailable(RuntimeError, ValueError):
    """The engine cannot be used right now: no key, no SDK, or the service cannot be reached.

    A caller that has a fallback (captions, another provider) catches this one; the
    ``cutmaster-ai-transcribe`` command turns it into exit code 2. It is also a ``ValueError``
    because a missing key has always been reported that way.
    """


@dataclass(frozen=True)
class ProviderSpec:
    """One speech-to-text engine."""

    name: str
    label: str
    #: ``() -> bool``: True when a call could be made (key present, SDK importable).
    is_configured: Callable[[], bool]
    #: ``(audio_path, model, language) -> TranscriptResponse``; ``model``/``language`` may be None.
    transcribe: Callable[..., Any]
    #: True for an engine that runs on this machine (offline, no per-minute cost).
    local: bool = False
    install_hint: str = ""
    #: ``() -> str``: why :attr:`is_configured` is False. Never returns a secret.
    unavailable_reason: Callable[[], str] | None = None
    #: ``() -> str | None``: the model used when the caller passes none (for the usage record).
    default_model: Callable[[], str | None] | None = None
    #: ``() -> str | None``: the language used when the caller passes none (``None``: the engine
    #: takes no language). Named so a cache can be keyed on it.
    default_language: Callable[[], str | None] | None = None
    #: ``() -> str | None``: the diarizer the engine asks for (``None``: it does not diarize).
    #: Named so a cache can be keyed on it, as it is on the language.
    default_diarize_model: Callable[[], str | None] | None = None


_registry: dict[str, ProviderSpec] = {}


def register(spec: ProviderSpec, *, replace: bool = False) -> ProviderSpec:
    """Add ``spec``. Registering a name twice raises ``ValueError`` unless ``replace``."""
    key = spec.name.lower()
    if key in _registry and not replace:
        raise ValueError(f"STT provider '{key}' is already registered")
    _registry[key] = spec
    return spec


def unregister(name: str) -> None:
    """Remove a provider (tests)."""
    _registry.pop(name.lower(), None)


def names() -> list[str]:
    """Registered provider names, in registration order."""
    return list(_registry)


def get(name: str) -> ProviderSpec:
    """The spec for ``name``; ``ValueError`` listing the registered names when unknown."""
    key = (name or "").lower()
    try:
        return _registry[key]
    except KeyError:
        valid = ", ".join(f"'{n}'" for n in _registry)
        raise ValueError(f"unknown STT provider '{key}'. Valid: {valid}.") from None


def _configured(spec: ProviderSpec) -> bool:
    try:
        return bool(spec.is_configured())
    except Exception:  # noqa: BLE001 - a status question must not raise
        return False


def available() -> dict[str, bool]:
    """``{name: is_configured}`` for every registered provider (what ``available_providers`` returns)."""
    return {name: _configured(spec) for name, spec in _registry.items()}


def provider_info() -> dict[str, dict]:
    """Per provider: ``label``, ``available``, ``reason`` (why not; ``""`` when available),
    ``install_hint`` and ``offline`` (True for a local engine). Nothing is called, no secret is
    returned. This is what the panel's picker and the command line read.
    """
    info: dict[str, dict] = {}
    for name, spec in _registry.items():
        ok = _configured(spec)
        reason = ""
        if not ok:
            try:
                reason = spec.unavailable_reason() if spec.unavailable_reason else "not configured"
            except Exception:  # noqa: BLE001
                reason = "not configured"
        info[name] = {
            "label": spec.label,
            "available": ok,
            "reason": reason,
            "install_hint": spec.install_hint,
            "offline": spec.local,
        }
    return info


def default_model(name: str) -> str | None:
    """The model ``name`` uses when none is given, or None when unknown."""
    spec = _registry.get((name or "").lower())
    if spec is None or spec.default_model is None:
        return None
    try:
        return spec.default_model()
    except Exception:  # noqa: BLE001
        return None


def default_language(name: str) -> str | None:
    """The language ``name`` uses when none is given, or None (unknown, or it takes none)."""
    spec = _registry.get((name or "").lower())
    if spec is None or spec.default_language is None:
        return None
    try:
        return spec.default_language()
    except Exception:  # noqa: BLE001
        return None


def default_diarize_model(name: str) -> str | None:
    """The diarizer ``name`` asks for, or None (unknown provider, or it does not diarize)."""
    spec = _registry.get((name or "").lower())
    if spec is None or spec.default_diarize_model is None:
        return None
    try:
        return spec.default_diarize_model()
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Built-ins: Gemini and Deepgram. Every call goes through the provider module's attribute so a
# patched ``deepgram.transcribe`` or ``gemini.is_configured`` is honoured.
# ---------------------------------------------------------------------------


def _mod(name: str):
    return importlib.import_module(f"{__package__}.{name}")


def _gemini_configured() -> bool:
    try:
        return bool(_mod("gemini").is_configured())
    except Exception:  # noqa: BLE001
        return False


def _gemini_reason() -> str:
    if not os.environ.get("GEMINI_API_KEY"):
        return "GEMINI_API_KEY not set"
    try:
        sdk = importlib.util.find_spec("google.genai") is not None
    except (ImportError, ValueError):
        sdk = False
    if not sdk:
        return "google-genai SDK not installed"
    return "Gemini client could not be created"


def _gemini_transcribe(audio_path: Path, model: str | None = None, language: str | None = None):
    # The Gemini prompt is language-agnostic; ``language`` is accepted and ignored.
    return _mod("gemini").transcribe(audio_path, model)


def _deepgram_configured() -> bool:
    try:
        return bool(_mod("deepgram").is_configured())
    except Exception:  # noqa: BLE001
        return False


def _deepgram_reason() -> str:
    return "DEEPGRAM_API_KEY not set"


def _deepgram_transcribe(audio_path: Path, model: str | None = None, language: str | None = None):
    dg = _mod("deepgram")
    if language:
        return dg.transcribe(audio_path, model, language=language)
    return dg.transcribe(audio_path, model)


def _gemini_default_model() -> str | None:
    return getattr(_mod("gemini"), "DEFAULT_MODEL", None)


def _deepgram_default_model() -> str | None:
    return getattr(_mod("deepgram"), "DEFAULT_MODEL", None)


def _deepgram_default_language() -> str | None:
    return getattr(_mod("deepgram"), "DEFAULT_LANGUAGE", None)


def _deepgram_default_diarize_model() -> str | None:
    fn = getattr(_mod("deepgram"), "diarize_model", None)
    return fn() if callable(fn) else None


def _register_builtins() -> None:
    register(
        ProviderSpec(
            name="gemini",
            label="Gemini Flash-Lite (about 8 min of audio validated)",
            is_configured=_gemini_configured,
            transcribe=_gemini_transcribe,
            install_hint="Set GEMINI_API_KEY and install the google-genai package.",
            unavailable_reason=_gemini_reason,
            default_model=_gemini_default_model,
        ),
        replace=True,
    )
    register(
        ProviderSpec(
            name="deepgram",
            label="Deepgram Nova-3 (long-form, diarized)",
            is_configured=_deepgram_configured,
            transcribe=_deepgram_transcribe,
            install_hint="Set DEEPGRAM_API_KEY; no SDK is needed.",
            unavailable_reason=_deepgram_reason,
            default_model=_deepgram_default_model,
            default_language=_deepgram_default_language,
            default_diarize_model=_deepgram_default_diarize_model,
        ),
        replace=True,
    )


_register_builtins()
