"""Cutmaster tests run on the RMS silence gate whatever is installed.

``pip install 'cutmaster-ai[vad]'`` switches ``analyze_audio_cues(gate="auto")`` to the
voice-activity model; the suite's synthetic audio is not speech to that model. Tests of the VAD
path (``test_vad.py``) install a fake backend and report it available themselves.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _vad_not_installed(monkeypatch):
    from cutmaster_ai.utils import vad

    monkeypatch.setattr(
        vad,
        "vad_status",
        lambda: {"available": False, "missing": ["pysilero-vad"], "model": vad.MODEL_NAME},
    )
