"""A made-up interview for the chat-cut tests: words with known times, one clip on V1."""

from __future__ import annotations

from cutmaster_ai.cutmaster.chat import digest as D
from cutmaster_ai.cutmaster.chat.guidance import pause_min_for, preset_guidance, scrub_params_for

FPS = 24.0
WORD_S = 0.30
GAP_S = 0.05

# (speaker, text, silence before the first word in seconds)
SCRIPT = [
    ("S1", "So tell me about the first shop you opened.", 0.0),
    ("S2", "Well um it was a tiny place on the corner.", 0.4),
    ("S2", "I was going to say I was going to say it was nothing special.", 0.2),
    ("S2", "But it had a real window onto the street.", 1.6),
    ("S1", "And how did the first customers find you?", 0.5),
    ("S2", "Mostly by walking past, honestly.", 2.1),
    ("S2", "We painted the door red and people stopped to look at it.", 0.3),
]


def make_words(script=SCRIPT) -> list[dict]:
    words, t = [], 0.0
    for speaker, text, lead in script:
        t += lead
        for tok in text.split():
            words.append(
                {
                    "word": tok,
                    "speaker_id": speaker,
                    "start_time": round(t, 3),
                    "end_time": round(t + WORD_S, 3),
                    "confidence": 0.99,
                }
            )
            t += WORD_S + GAP_S
    return words


def item(index=1, start_s=0.0, end_s=60.0, **kw) -> dict:
    row = {
        "index": index,
        "id": f"item{index}",
        "name": f"clip{index}",
        "kind": "clip",
        "start_frame": 86400 + round(start_s * FPS),
        "end_frame": 86400 + round(end_s * FPS),
        "start_s": start_s,
        "end_s": end_s,
        "cuttable": True,
        "reason": None,
        "media_id": f"mp{index}",
        "path": f"/media/clip{index}.mov",
        "source_in_frame": 0,
        "source_fps": FPS,
        "speed": 1.0,
        "source_total_frames": 5000,
    }
    row.update(kw)
    return row


def make_digest(words=None, items=None, preset="interview", cues=None, run_id="abcdef012345", **kw):
    words = words if words is not None else make_words()
    items = items if items is not None else [item(end_s=round(words[-1]["end_time"] + 5.0, 3))]
    ev = D.scrub_evidence(words, scrub_params_for(preset))
    removed = ev.removed
    pause = kw.pop("pause_min_s", pause_min_for(preset))
    cands, unverified = D.find_candidates(
        words, removed, pause, cues, meta=ev.meta, flagged=ev.flagged
    )
    dg = D.build_digest(
        run_id=run_id,
        words=words,
        items=items,
        candidates=cands,
        unverified=unverified,
        timeline={
            "name": "Interview",
            "id": "tl-src",
            "fps": FPS,
            "start_frame": 86400,
            "duration_s": items[-1]["end_s"],
            "video_track": 1,
            "audio_track": 1,
        },
        source_fingerprint="fp00000000000001",
        pause_min_s=pause,
        removed=removed,
        markers=kw.pop("markers", []),
        take_groups=kw.pop("take_groups", []),
        take_evidence=kw.pop("take_evidence", []),
        preset=preset_guidance(preset),
        stt={"provider": "deepgram"},
    )
    return dg, words
