"""CutMaster AI: Maximum-control MCP server for DaVinci Resolve."""

__version__ = "0.10.0"

from .config import mcp  # noqa: F401 — re-export for entry points


def main():
    """Console script entry point."""
    import sys

    args = sys.argv[1:]
    if args and args[0] == "doctor":
        from .doctor import main as _doctor_main

        raise SystemExit(_doctor_main(args[1:]))
    if args and args[0] == "models":
        from .utils.model_fetch import main as _models_main

        raise SystemExit(_models_main(args[1:]))
    if args and args[0] in ("--version", "-V"):
        print(__version__)
        return
    if args and args[0] in ("-h", "--help"):
        print(
            "usage: cutmaster-ai [doctor [--json] | models fetch <model-id> | --version | <group> <command> [--json] | tools <words>]\n"
            "No argument starts the MCP server on stdio. A group is a toolset (project, media, timeline,\n"
            "color, fusion, deliver, audio, ai, system); `cutmaster-ai help` lists them and their commands."
        )
        return
    if args:
        from . import cli as _cli

        if _cli.is_command(args[0]):
            _install_usage_sink(source="cli")
            raise SystemExit(_cli.main(args))
    _install_usage_sink()
    mcp.run()


def _install_usage_sink(source: str = "mcp") -> None:
    """Count this server's model and speech-to-text calls in the ``ai_usage`` table (L9-E-009).

    The panel installs the same sink in its own process; both write one SQLite file. The sink
    opens the database on its first record and logs once, then goes quiet, when it cannot, so
    a server without a writable home directory is unaffected. Only the stdlib is imported here.
    """
    try:
        from .migrations.usage import install_usage_sink

        install_usage_sink(source=source)
    except Exception:  # noqa: BLE001 - metering must never stop the server from starting
        import logging

        logging.getLogger("cutmaster-ai").warning("usage metering not installed", exc_info=True)


# Tool modules — importing registers @mcp.tool decorators.
# Modules listed here plus their cascading imports cover all tools.
from .tools import project  # noqa: F401, E402
from .tools import media_storage  # noqa: F401, E402
from .tools import media_pool  # noqa: F401, E402
from .tools import timeline_mgmt  # noqa: F401, E402
from .tools import timeline_edit  # noqa: F401, E402
from .tools import timeline_items  # noqa: F401, E402
from .tools import markers  # noqa: F401, E402
from .tools import color  # noqa: F401, E402
from .tools import fusion  # noqa: F401, E402
from .tools import render  # noqa: F401, E402
from .tools import gallery  # noqa: F401, E402
from .tools import fairlight  # noqa: F401, E402
from .tools import layout  # noqa: F401, E402
from .tools import graph  # noqa: F401, E402
from .tools import scripting  # noqa: F401, E402
from .tools import clip_ai  # noqa: F401, E402 — v5 Wave 2 (Magic Mask, Smart Reframe, Stabilize)
from .tools import timeline_native_ai  # noqa: F401, E402 — v5 Wave 2 (captions + scene cuts)
from .tools import native_transcription  # noqa: F401, E402 — v5 Wave 2 (Resolve-native STT)
from .tools import fusion_inspect  # noqa: F401, E402 — v5 Wave 3 (Fusion comp introspection)
from .tools import fuse_plugins  # noqa: F401, E402 — v5 Wave 3 (Fuse plugin authoring)
from .tools import dctl  # noqa: F401, E402 — v5 Wave 3 (DCTL authoring)
from .workflows import multicam  # noqa: F401, E402 — v5 Wave 3 (audio sync)
from .tools import interchange  # noqa: F401, E402
from .workflows import ingest  # noqa: F401, E402
from .workflows import assembly  # noqa: F401, E402
from .workflows import delivery  # noqa: F401, E402
from .workflows import conform  # noqa: F401, E402
from .workflows import grade  # noqa: F401, E402
from .workflows import chroma_key  # noqa: F401, E402
from .intelligence import vision  # noqa: F401, E402
from .intelligence import color_assist  # noqa: F401, E402
from .intelligence import timeline_critique  # noqa: F401, E402
from .intelligence import story_critic  # noqa: F401, E402
from .intelligence import transcription  # noqa: F401, E402
from .intelligence import look_reference  # noqa: F401, E402 — L7-O-011
from .cutmaster.media import frame_math  # noqa: F401, E402
from .cutmaster.media import ffmpeg_audio  # noqa: F401, E402
from .cutmaster.media import vfr  # noqa: F401, E402
from .cutmaster.resolve_ops import source_mapper  # noqa: F401, E402
from .cutmaster.resolve_ops import subclips  # noqa: F401, E402
from .cutmaster.resolve_ops import segments as resolve_segments  # noqa: F401, E402
from .cutmaster.core import snapshot  # noqa: F401, E402
from .cutmaster.core import state as cutmaster_state  # noqa: F401, E402
from .cutmaster.core import pipeline  # noqa: F401, E402
from .cutmaster.core import director  # noqa: F401, E402
from .cutmaster.core import execute as cutmaster_execute  # noqa: F401, E402
from .cutmaster.core import report_tool  # noqa: F401, E402
from .cutmaster.chat import tools as cut_chat_tools  # noqa: F401, E402
from .cutmaster import stt  # noqa: F401, E402 — subpackage re-exports base symbols
from .cutmaster.analysis import scrubber  # noqa: F401, E402
from .cutmaster.analysis import marker_agent  # noqa: F401, E402
from .cutmaster.analysis import auto_detect  # noqa: F401, E402
from .cutmaster.analysis import themes as cutmaster_themes  # noqa: F401, E402
from .cutmaster.data import presets as cutmaster_presets  # noqa: F401, E402
from .intelligence import llm as cutmaster_llm  # noqa: F401, E402
from .tools import lut_registry  # noqa: F401, E402

# v7 module stubs (L0-F-039) — empty until the owning lane fills them.
from .tools import jobs  # noqa: F401, E402 — L0 (F-043)
from .tools import lut_files  # noqa: F401, E402 — L4
from .tools import fusion_anim  # noqa: F401, E402 — L5
from .tools import script_plugins  # noqa: F401, E402 — L5
from .tools import fusion_group  # noqa: F401, E402 — L5 (Phase 7)
from .tools import audio_qc  # noqa: F401, E402 — L6
from .tools import knowledge  # noqa: F401, E402 — L0 (Phase 7, O-014)
from .tools import catalog  # noqa: F401, E402 — L0 (S-004, S-006): search, describe, run tools
from .workflows import delivery_targets  # noqa: F401, E402 — L1
from .workflows import project_setup  # noqa: F401, E402 — L1
from .workflows import grade_qc  # noqa: F401, E402 — L4
from .workflows import titles  # noqa: F401, E402 — L5
from .workflows import mix  # noqa: F401, E402 — L6
from .workflows import look_match  # noqa: F401, E402 — L7-O-013
from .workflows import matting  # noqa: F401, E402 — L7-O-006, O-009
from .workflows import beats  # noqa: F401, E402 — L7-O-019
from .workflows import stems  # noqa: F401, E402 — D5
from .workflows import shots  # noqa: F401, E402 — L7-O-018
from .workflows import speaker_switch  # noqa: F401, E402 — D4
from .workflows import reframe  # noqa: F401, E402 — #8
from .workflows import body_track  # noqa: F401, E402 — rotomation slice 1 (2D body pose)
from .workflows import local_search  # noqa: F401, E402 — L7-O-016, O-017
from . import prompts  # noqa: F401, E402 — L0 (Phase 7, O-013)
from . import resources  # noqa: F401, E402

# Third-party MCP tool plugins — run last so OSS tools register first.
from .plugins import discover_tools  # noqa: E402

discover_tools(mcp)

# Safe mode, code-execution switch and audit log (L0-F-013).  Applied last so the
# tag rules see every tool; done at import so `python -m cutmaster_ai` is covered.
from .safety import destructive as _destructive  # noqa: E402

_destructive.install(mcp)

# Tool surface (L0-S-003 to S-006): what tools/list carries, fixed for the life of the process.
# After the safety install so toolset hiding and safe-mode hiding see the same registry.
from . import surface as _surface  # noqa: E402

_surface.install(mcp)
