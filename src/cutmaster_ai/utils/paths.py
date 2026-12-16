"""Path confinement and safe-name helpers (L0-F-021).

``is_within`` uses ``os.path.commonpath`` on resolved paths, never ``startswith``
(``/tmp`` would match ``/tmpdata``; root ``/`` would build a ``//`` prefix).
Stdlib only.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import tempfile
from collections.abc import Iterable

__all__ = [
    "OutputPathRefused",
    "confine_output_path",
    "default_output_roots",
    "is_within",
    "output_policy",
    "safe_id_filename",
    "write_atomically",
]

log = logging.getLogger("cutmaster_ai.paths")

_SAFE_NAME = re.compile(r"[A-Za-z0-9 ._-]+")


class OutputPathRefused(ValueError):
    """An output path is outside the allowed roots (policy ``enforce``)."""


def is_within(path: str | os.PathLike, root: str | os.PathLike) -> bool:
    """True if *path* resolves to *root* or something under it (symlinks resolved)."""
    try:
        real_path = os.path.realpath(os.fspath(path))
        real_root = os.path.realpath(os.fspath(root))
        return os.path.commonpath([real_path, real_root]) == real_root
    except (ValueError, OSError, TypeError):
        return False  # mixed drives, empty strings, NUL bytes


def output_policy() -> str:
    """``warn`` (default) or ``enforce``, from ``CUTMASTER_OUTPUT_POLICY``."""
    v = os.environ.get("CUTMASTER_OUTPUT_POLICY", "warn").strip().lower()
    return "enforce" if v == "enforce" else "warn"


def default_output_roots() -> list[str]:
    """Roots a tool may write under: user media folders, volumes, temp, CUTMASTER_OUTPUT_DIR."""
    home = os.path.expanduser("~")
    roots = [os.path.join(home, d) for d in ("Documents", "Movies", "Desktop")]
    # A volume that resolves to "/" (the boot volume's /Volumes alias) would allow every path.
    roots += [v for v in sorted(glob.glob("/Volumes/*")) if os.path.realpath(v) != os.sep]
    roots.append(tempfile.gettempdir())
    extra = os.environ.get("CUTMASTER_OUTPUT_DIR")
    if extra:
        roots.append(os.path.expanduser(extra))
    return roots


def _check_existing(path: str) -> str | None:
    """Reason to refuse an existing file target (symlink, hard link, other owner)."""
    if os.path.islink(path):
        return "is a symlink"
    if os.path.exists(path):
        st = os.stat(path)
        if os.path.isfile(path) and st.st_nlink > 1:
            return "is a hard link"
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return "is owned by another user"
    return None


def confine_output_path(
    path: str | os.PathLike,
    roots: Iterable[str | os.PathLike] | None = None,
    policy: str | None = None,
) -> str:
    """Return the absolute form of *path* after checking it against *roots*.

    ``warn`` logs a violation and allows it; ``enforce`` raises
    ``OutputPathRefused``. Under ``enforce`` a symlink, hard link or file owned
    by another user is also refused. A NUL byte is always refused.
    """
    raw = os.fspath(path)
    if "\x00" in raw:
        raise OutputPathRefused("path contains a NUL byte")
    policy = policy or output_policy()
    full = os.path.abspath(os.path.expanduser(raw))
    allowed = list(default_output_roots() if roots is None else roots)
    problems: list[str] = []
    if not any(is_within(full, r) for r in allowed):
        problems.append(f"{full!r} is outside the allowed output roots")
    if policy == "enforce":
        reason = _check_existing(full)
        if reason:
            problems.append(f"{full!r} {reason}")
    if problems:
        msg = "; ".join(problems)
        if policy == "enforce":
            raise OutputPathRefused(msg)
        log.warning("output path accepted under warn policy: %s", msg)
    return full


def safe_id_filename(name: str) -> str:
    """Validate an identifier used as a file name; return it unchanged or raise ValueError.

    Charset ``[A-Za-z0-9 ._-]``; refuses empty, ``.``, ``..``, separators, ``:`` and NUL.
    """
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise ValueError(f"unsafe file name: {name!r}")
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"unsafe file name: {name!r} (allowed: letters, digits, space . _ -)")
    return name


def write_atomically(path: str | os.PathLike, data: bytes | str, *, secret: bool = False) -> str:
    """Write via a temp file in the same directory then ``os.replace``.

    ``secret=True`` creates the temp file ``O_EXCL`` with mode 0600.
    """
    target = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    payload = data.encode("utf-8") if isinstance(data, str) else data
    mode = 0o600 if secret else 0o644
    tmp = os.path.join(
        directory, f".{os.path.basename(target)}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    )
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target
