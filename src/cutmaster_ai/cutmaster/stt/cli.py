"""``cutmaster-ai-transcribe``: the stable command-line entry to speech-to-text (L8-E-001, AP-9).

Other repositories transcribe through this command instead of reaching into the virtualenv by
absolute path::

    cutmaster-ai-transcribe AUDIO [-o OUT.json] [--provider NAME] [--model M] [--language L] [--full]
    cutmaster-ai-transcribe --timeline [NAME] [-o OUT.json] ...      (Resolve must be running)
    python -m cutmaster_ai.cutmaster.stt AUDIO ...                   (same thing, no console script)

Contract (the three ``celavii-shows`` wrappers' contract, unchanged):

* input: an audio file (a 16 kHz mono WAV is the intended shape);
* output, compact (default): ``{"provider": "deepgram", "words": [[word, start, end], ...]}``,
  times in seconds rounded to milliseconds;
* output, ``--full``: ``{"provider": ..., "words": [{"word", "speaker_id", "start_time",
  "end_time", "confidence"[, "speaker_confidence"]}, ...]}`` (``TranscriptResponse.model_dump()``
  plus the provider; ``speaker_confidence`` appears only when the engine reports it);
* without ``-o`` the JSON goes to stdout and **nothing else does** (logs and messages go to
  stderr); with ``-o`` the file is written atomically and stdout stays empty;
* exit codes: ``0`` ok, ``1`` usage error or unexpected failure, ``2`` the provider is
  unavailable (key missing, SDK missing, service unreachable or rejecting the key), so a
  caller can fall back to the video's captions.

The default provider is ``CUTMASTER_STT_PROVIDER`` when set, else ``deepgram`` (the required
engine; it does not silently become Gemini when the key is missing, it exits 2).

API keys: the process environment, then a ``.env`` in the working directory; a source
checkout also loads its own ``.env`` (``config.py``), which does not exist for an installed
package.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_UNAVAILABLE = 2

DEFAULT_CLI_PROVIDER = "deepgram"


class _Parser(argparse.ArgumentParser):
    """argparse exits 2 on a bad command line; 2 is reserved here for 'provider unavailable'."""

    def error(self, message: str):  # type: ignore[override]
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR)


def _build_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="cutmaster-ai-transcribe",
        description="Word-timed transcript of an audio file (or a Resolve timeline) as JSON.",
        epilog=(
            "Exit codes: 0 ok; 1 usage error or unexpected failure; 2 provider unavailable "
            "(key or SDK missing, network failure). Keys come from the environment, then a "
            ".env in the working directory."
        ),
    )
    p.add_argument("audio", nargs="?", help="audio file to transcribe (16 kHz mono WAV)")
    p.add_argument("-o", "--output", metavar="OUT.json", help="write JSON here instead of stdout")
    p.add_argument(
        "--provider",
        metavar="NAME",
        help=f"engine name (default: $CUTMASTER_STT_PROVIDER, else {DEFAULT_CLI_PROVIDER})",
    )
    p.add_argument("--model", metavar="M", help="provider-specific model override")
    p.add_argument("--language", metavar="L", help="language code, for providers that take one")
    p.add_argument(
        "--full",
        action="store_true",
        help="emit word objects with speaker_id and confidence instead of [word, start, end]",
    )
    p.add_argument(
        "--timeline",
        nargs="?",
        const="",
        metavar="NAME",
        help="transcribe a Resolve timeline (NAME, or the current one) instead of a file; "
        "Resolve must be running",
    )
    return p


def _say(message: str) -> None:
    print(message, file=sys.stderr)


def _shape(provider: str, words: list[dict], full: bool) -> dict:
    if full:
        # ``speaker_confidence`` is an optional addition (Deepgram diarize_model v2): left out
        # when the engine gave none, so the contract's other keys read exactly as before.
        return {
            "provider": provider,
            "words": [
                {k: v for k, v in w.items() if not (k == "speaker_confidence" and v is None)}
                for w in words
            ],
        }
    return {
        "provider": provider,
        "words": [
            [w["word"], round(float(w["start_time"]), 3), round(float(w["end_time"]), 3)]
            for w in words
        ],
    }


def _emit(payload: dict, output: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False)
    if output:
        from ...utils.paths import write_atomically

        out = Path(output).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(out, text)
    else:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()


def _words_from_timeline(provider: str, timeline: str) -> list[dict]:
    """Run the plain function behind ``cutmaster_transcribe_timeline`` and read its file back."""
    from ... import resolve_gate
    from ...intelligence.transcription import transcribe_timeline_to_file

    with tempfile.TemporaryDirectory(prefix="cm-transcribe-") as tmp:
        with resolve_gate.hold("transcribe_timeline"):
            result = transcribe_timeline_to_file(
                timeline_name=timeline,
                output_dir=tmp,
                provider=provider,
                output_format="json",
            )
        path = Path(result["path"])
        try:
            return json.loads(path.read_text(encoding="utf-8"))["words"]
        finally:
            path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Run the command; returns the exit code (the console script passes it to ``sys.exit``)."""
    logging.basicConfig(
        stream=sys.stderr, level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:  # a bad command line (exit 1 here) or --help (exit 0)
        return int(exc.code or 0)

    if args.timeline is None and not args.audio:
        _say("cutmaster-ai-transcribe: give an AUDIO file or --timeline")
        return EXIT_ERROR
    if args.timeline is not None and args.audio:
        _say("cutmaster-ai-transcribe: give either an AUDIO file or --timeline, not both")
        return EXIT_ERROR

    # A library that prints to stdout must not corrupt the JSON, so the work runs with stdout
    # pointed at stderr and only the final document is written to the real stdout.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            from . import registry  # light: no provider SDK is imported here
            from .base import transcribe_audio
            from .registry import ProviderUnavailable
        except Exception as exc:  # noqa: BLE001
            _say(f"transcription unavailable: could not load the package: {exc}")
            return EXIT_UNAVAILABLE

        provider = (
            args.provider or os.environ.get("CUTMASTER_STT_PROVIDER") or DEFAULT_CLI_PROVIDER
        ).lower()
        try:
            registry.get(provider)
        except ValueError as exc:
            _say(f"cutmaster-ai-transcribe: {exc}")
            return EXIT_ERROR

        info = registry.provider_info()[provider]
        if not info["available"]:
            hint = f". {info['install_hint']}" if info["install_hint"] else ""
            _say(f"{provider} unavailable: {info['reason']}{hint}")
            return EXIT_UNAVAILABLE

        try:
            if args.timeline is not None:
                words = _words_from_timeline(provider, args.timeline)
            else:
                audio = Path(args.audio).expanduser()
                if not audio.is_file():
                    _say(f"cutmaster-ai-transcribe: no such audio file: {audio}")
                    return EXIT_ERROR
                response = transcribe_audio(audio, args.model, provider, language=args.language)
                words = [w.model_dump() for w in response.words]
        except ProviderUnavailable as exc:
            _say(f"{provider} unavailable: {exc}")
            return EXIT_UNAVAILABLE
        except Exception as exc:  # noqa: BLE001 - the contract is an exit code, not a traceback
            _say(f"{provider} failed: {type(exc).__name__}: {exc}")
            return EXIT_ERROR

    try:
        _emit(_shape(provider, words, args.full), args.output)
    except OSError as exc:
        _say(f"cutmaster-ai-transcribe: could not write the output: {exc}")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
