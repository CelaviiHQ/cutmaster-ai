"""Vision tools — Gemini-powered frame analysis, OCR, and visual inspection.

These tools export frames from the Resolve timeline and send them to
Google's Gemini model for visual analysis. Requires GEMINI_API_KEY.

Data leaving the machine: the frame (and the reference image, when one is
passed) goes to the Google Gemini API. ``cutmaster_frame_info`` sends nothing.
"""

import json
import os

from .. import resolve_gate
from ..config import mcp
from ..errors import safe_resolve_call
from ..utils.media import captured_frame, get_timeline_frame_info
from . import llm

#: Shown when the key is missing; names the tools that need no key.
KEY_FREE_HINT = (
    "To look at the frame yourself instead, call `cutmaster_capture_frame` or "
    "`cutmaster_contact_sheet`."
)

DESTINATION = "Google Gemini API"

#: Largest reference image that is read and sent.
_MAX_REFERENCE_BYTES = 20 * 1024 * 1024

_REFERENCE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
}


def _require_gemini(feature: str = "AI vision tools"):
    """Return the Gemini client or raise ValueError (names the key-free tools)."""
    return llm.require_gemini(feature, KEY_FREE_HINT)


def _data_sent(images: int, agent: str = "vision") -> dict:
    """What leaves the machine on one call, for the result JSON."""
    return {"destination": DESTINATION, "images": images, "model": llm.model_for(agent)}


def _load_reference(path: str) -> tuple[bytes, str]:
    """Read a reference image the caller named; returns ``(bytes, mime type)``.

    The path is resolved first (symlinks followed), must be a regular file with an image
    extension and no larger than 20 MB: whatever it names is sent to Google.
    """
    if not path or not isinstance(path, str):
        raise ValueError("reference_path is required")
    real = os.path.realpath(os.path.expanduser(path))
    if not os.path.isfile(real):
        raise ValueError(f"Reference file '{path}' not found or not a regular file.")
    ext = os.path.splitext(real)[1].lower()
    mime = _REFERENCE_MIME.get(ext)
    if mime is None:
        raise ValueError(
            f"Reference '{path}' is not an image file I will send "
            f"(allowed: {', '.join(sorted(_REFERENCE_MIME))})."
        )
    size = os.path.getsize(real)
    if size > _MAX_REFERENCE_BYTES:
        raise ValueError(
            f"Reference '{path}' is {size / 1048576:.1f} MB; the limit is "
            f"{_MAX_REFERENCE_BYTES // 1048576} MB."
        )
    with open(real, "rb") as fh:
        return fh.read(), mime


def _current_frame_jpeg() -> tuple[bytes, dict]:
    """Export the playhead frame as JPEG; returns ``(bytes, export result)`` and cleans up."""
    with captured_frame(format="jpg") as frame, open(frame["path"], "rb") as fh:
        return fh.read(), frame


def _analyze_frame(prompt: str) -> str:
    """Export the current frame and analyze it with Gemini.

    Internal helper used by all vision tools.
    """
    _require_gemini()
    data, frame = _current_frame_jpeg()
    with resolve_gate.released():  # the model round trip needs no Resolve call
        text = llm.call_text("vision", prompt, images=[(data, "image/jpeg")])
    result = {
        "analysis": text,
        "timecode": frame.get("timecode") or "unknown",
        "timeline": frame.get("timeline") or "unknown",
        "data_sent": _data_sent(1),
    }
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_analyze_frame(
    prompt: str = "Describe this video frame in detail, including composition, lighting, color palette, and any text visible.",
) -> str:
    """Analyze the current timeline frame using Gemini vision AI.

    Exports the frame at the playhead and sends it to Gemini for analysis.
    Requires GEMINI_API_KEY to be set. Sends 1 frame to the Google Gemini API.

    Args:
        prompt: Custom analysis prompt. Default provides a comprehensive description.
    """
    return _analyze_frame(prompt)


@mcp.tool
@safe_resolve_call
def cutmaster_ocr_frame(
    language: str = "English",
) -> str:
    """Extract text from the current frame using Gemini OCR.

    Reads any visible text in the current frame — titles, lower thirds,
    signs, subtitles, watermarks, etc. Sends 1 frame to the Google Gemini API.

    Args:
        language: Expected language of the text. Helps improve accuracy.
    """
    prompt = (
        f"Extract ALL text visible in this video frame. "
        f"The text is expected to be in {language}. "
        f"Return the text organized by position (top, middle, bottom of frame). "
        f"Include any text in graphics, lower thirds, signs, or overlays. "
        f"If no text is visible, say 'No text detected'."
    )
    return _analyze_frame(prompt)


@mcp.tool
@safe_resolve_call
def cutmaster_describe_shot() -> str:
    """Get a cinematography-focused description of the current frame.

    Analyzes shot type, camera angle, lens, lighting, and composition.
    Useful for logging, metadata, or editorial notes.
    Sends 1 frame to the Google Gemini API.
    """
    prompt = (
        "Analyze this video frame from a cinematography perspective. Describe:\n"
        "1. Shot type (wide, medium, close-up, extreme close-up, etc.)\n"
        "2. Camera angle (eye level, high angle, low angle, bird's eye, dutch)\n"
        "3. Estimated focal length range (wide, normal, telephoto)\n"
        "4. Lighting style (natural, studio, hard, soft, high-key, low-key)\n"
        "5. Color temperature (warm, neutral, cool)\n"
        "6. Composition notes (rule of thirds, symmetry, leading lines, depth)\n"
        "7. Subject description\n"
        "Be concise — one line per point."
    )
    return _analyze_frame(prompt)


@mcp.tool
@safe_resolve_call
def cutmaster_compare_frames(
    reference_path: str,
    comparison_prompt: str = "",
) -> str:
    """Compare the current frame to a reference image.

    Exports the current frame and sends both images to Gemini for comparison.
    Useful for color matching, continuity checking, or A/B review.
    Sends 2 images (the frame and the reference) to the Google Gemini API.

    Args:
        reference_path: Path to the reference image (jpg, png, tif, webp; up to 20 MB).
        comparison_prompt: Custom comparison prompt. Default compares color and composition.
    """
    _require_gemini()
    ref_bytes, ref_mime = _load_reference(reference_path)
    data, frame = _current_frame_jpeg()

    prompt = comparison_prompt or (
        "Compare these two video frames:\n"
        "Image 1 is the CURRENT frame from the timeline.\n"
        "Image 2 is the REFERENCE frame.\n\n"
        "Analyze differences in:\n"
        "1. Color balance and temperature\n"
        "2. Exposure and contrast\n"
        "3. Saturation\n"
        "4. Overall look/mood\n"
        "5. Suggest CDL adjustments (slope, offset, power, saturation) to make "
        "the current frame match the reference."
    )
    with resolve_gate.released():
        text = llm.call_text("vision", prompt, images=[(data, "image/jpeg"), (ref_bytes, ref_mime)])

    result = {
        "comparison": text,
        "timecode": frame.get("timecode") or "unknown",
        "reference": reference_path,
        "data_sent": _data_sent(2),
    }
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_frame_info() -> str:
    """Get metadata about the current frame without AI analysis.

    Returns timecode, timeline name, and current clip info.
    No Gemini API key required; sends nothing off this machine.
    """
    info = get_timeline_frame_info()
    return json.dumps(info, indent=2)
