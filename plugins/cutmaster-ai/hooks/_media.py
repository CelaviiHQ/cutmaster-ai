"""Source-media tripwire for Bash commands (stdlib only).

Principle 9: source media is never modified.  This reads a shell command lexically and answers
with the paths a mutating command would write to, move or delete, so ``guard.py`` can ask the
user first.  It is a tripwire for the common direct mistake, not a sandbox: a directory delete
with no media suffix (``rm -rf /Volumes/CARD/DCIM``), an indirect delete (``find ... -delete``,
``... | xargs rm``) or a script that writes media itself (``python transcode.py``) all pass.

Adapted from the source-media guard in upstream davinci-resolve-mcp (MIT, Copyright (c)
2025-2026 DaVinci Resolve MCP Contributors and Bradford Operations LLC): the verb list, the
rule that ``ffmpeg -i x x`` is an in-place overwrite, and the splitting of multi-line commands.
"""

from __future__ import annotations

import os
import re
import shlex

# Camera originals, delivery containers, audio and project/grade files (L10-S-011).
MEDIA_SUFFIXES = (
    ".mov",
    ".mp4",
    ".mxf",
    ".braw",
    ".r3d",
    ".arw",
    ".mts",
    ".m4v",
    ".avi",
    ".wav",
    ".aif",
    ".drp",
    ".drt",
    ".drx",
)

# Commands whose operands are deleted, moved or overwritten whether or not the file exists yet.
_DESTRUCTIVE = {"rm", "unlink", "shred", "mv", "truncate"}
_FFMPEG = {"ffmpeg", "avconv"}
_IMAGE_TOOLS = {"convert", "magick"}
# Words that put a command in front of the real one: `sudo rm x.mov`, `env A=1 rm x.mov`.
_PREFIXES = {"sudo", "command", "nohup", "time", "env", "exec", "nice"}

_SPLIT = re.compile(r"&&|\|\||;|\||\n")
# `> file`, `>> file`, `>| file`; not `2>`, `&>` or `>&` (those carry descriptors, not files).
_REDIRECT = re.compile(r"(?<![0-9&>])>>?\|?\s*([^\s<>|;&]+)")


def _home() -> str:
    return os.path.normpath(os.path.expanduser("~"))


def normalise(path: str, cwd: str | None = None) -> str:
    """Absolute, ``..``-collapsed, ``~``- and variable-expanded."""
    expanded = os.path.expanduser(os.path.expandvars(path))
    if not os.path.isabs(expanded):
        expanded = os.path.join(cwd or os.getcwd(), expanded)
    return os.path.normpath(expanded)


def scratch_roots() -> list[str]:
    """Where a write is not a source-media write: temp space, ``~/.cutmaster`` and the output dir."""
    roots = ["/tmp", "/private/tmp", "/var/folders", os.path.join(_home(), ".cutmaster")]
    out = os.environ.get("CUTMASTER_OUTPUT_DIR", "")
    if out:
        roots.append(normalise(out))
    tmpdir = os.environ.get("TMPDIR", "")
    if tmpdir:
        root = normalise(tmpdir)
        home = _home()
        # TMPDIR is set for reasons unrelated to this guard.  A filesystem root, the home
        # directory or one of its ancestors would exempt everything, so it is not trusted.
        if os.path.dirname(root) != root and not (home == root or home.startswith(root + os.sep)):
            roots.append(root)
    return roots


def is_scratch(path: str, cwd: str | None = None) -> bool:
    resolved = normalise(path, cwd)
    return any(
        resolved == r or resolved.startswith(r.rstrip(os.sep) + os.sep) for r in scratch_roots()
    )


def is_media(token: str) -> bool:
    return token.lower().endswith(MEDIA_SUFFIXES)


def split_commands(command: str) -> list[str]:
    """Split on newlines, ``;``, ``&&``, ``||`` and ``|`` so a second verb cannot hide.

    The split ignores quoting, so text that merely quotes ``rm clip.mov`` inside a commit
    message is read as a command too.  That errs toward asking, which is the right way round
    for a tripwire.
    """
    return [part for part in _SPLIT.split(command) if part.strip()]


def _tokens(segment: str) -> list[str]:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    # Drop leading VAR=value assignments and wrapper words.
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _PREFIXES or ("=" in t and not t.startswith("-") and "/" not in t.split("=")[0]):
            i += 1
        else:
            break
    return tokens[i:]


def _operands(args: list[str]) -> list[str]:
    return [a for a in args if not a.startswith("-")]


def _exists(path: str, cwd: str | None) -> bool:
    return os.path.exists(normalise(path, cwd))


def _flagged(paths: list[str], cwd: str | None, *, must_exist: bool = False) -> list[str]:
    out = []
    for p in paths:
        if not is_media(p) or is_scratch(p, cwd):
            continue
        if must_exist and not _exists(p, cwd):
            continue
        out.append(p)
    return out


def _segment_targets(segment: str, cwd: str | None) -> list[str]:
    tokens = _tokens(segment)
    hits: list[str] = []
    if tokens:
        verb = os.path.basename(tokens[0])
        args = tokens[1:]
        if verb in _DESTRUCTIVE:
            hits += _flagged(_operands(args), cwd)
        elif verb == "dd":
            hits += _flagged([a[3:] for a in args if a.startswith("of=")], cwd)
        elif verb == "sed" or verb == "perl":
            in_place = any(
                a == "--in-place" or re.fullmatch(r"-[A-Za-z]*i[A-Za-z.]*", a) for a in args
            )
            if in_place:
                hits += _flagged(_operands(args), cwd)
        elif verb == "rsync":
            ops = _operands(args)
            if any(a.startswith("--delete") for a in args):
                hits += _flagged(ops, cwd)
            hits += _flagged(ops[-1:], cwd, must_exist=True)
        elif verb == "cp":
            hits += _flagged(_operands(args)[-1:], cwd, must_exist=True)
        elif verb == "tee":
            hits += _flagged(_operands(args), cwd, must_exist=True)
        elif verb in _FFMPEG:
            hits += _ffmpeg_targets(args, cwd)
        elif verb in _IMAGE_TOOLS:
            hits += _flagged(_operands(args)[-1:], cwd, must_exist=True)
        elif verb == "exiftool":
            writes = any(
                re.match(r"-[\w:.-]+[=<>]", a) or a.startswith("-overwrite_original") for a in args
            )
            if writes and "-o" not in args:
                hits += _flagged(_operands(args), cwd)
    # `... > clip.mov` onto an existing media file, whatever the verb is.
    for target in _REDIRECT.findall(segment):
        hits += _flagged([target.strip("'\"")], cwd, must_exist=True)
    return hits


def _ffmpeg_targets(args: list[str], cwd: str | None) -> list[str]:
    """The trailing operand is the output.  `-i x` followed by nothing writes nothing."""
    if not args or args[-1].startswith("-") or (len(args) >= 2 and args[-2] == "-i"):
        return []
    out = args[-1]
    inputs = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "-i" and i + 1 < len(args)]
    # `ffmpeg -i x x` is the in-place overwrite this exists to stop: the output is not
    # exempted for matching an input, and an existing output file is overwritten.
    same = any(normalise(out, cwd) == normalise(i, cwd) for i in inputs)
    return _flagged([out], cwd, must_exist=not same)


def endangered_targets(command: str, cwd: str | None = None) -> list[str]:
    """Media paths the command would write to, move or delete outside a scratch root."""
    hits: list[str] = []
    for segment in split_commands(command):
        hits += _segment_targets(segment, cwd)
    return list(dict.fromkeys(hits))
