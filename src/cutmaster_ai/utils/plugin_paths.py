"""Path rules shared by the DCTL, Fuse and other plugin install tools.

One destination check (segment-wise containment, so ``…/LUT2`` is not inside
``…/LUT``), one name check (spaces allowed: Blackmagic ships ``Blur Merge.fuse``),
and one policy for the file an install tool reads (``CUTMASTER_OUTPUT_POLICY``:
``warn`` by default, ``enforce`` refuses a path outside the allowed roots and a
symlink, hard link or foreign-owned file).
"""

from __future__ import annotations

import os
from pathlib import Path

from ..errors import InvalidAddress
from .paths import confine_output_path, is_within


def check_name(name: str, what: str = "name") -> str:
    """Reject empty names, separators, drive colons, ``..``, a leading dot and control characters."""
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress(f"Invalid {what} '{name}': empty.")
    if name != name.strip():
        raise InvalidAddress(f"Invalid {what} '{name}': leading or trailing space.")
    if any(c in name for c in "/\\:") or ".." in name:
        raise InvalidAddress(f"Invalid {what} '{name}': separators and '..' are not allowed.")
    if name.startswith("."):
        raise InvalidAddress(f"Invalid {what} '{name}': names may not start with '.'.")
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise InvalidAddress(f"Invalid {what}: control characters are not allowed.")
    return name


def check_relative(rel: str, what: str = "path") -> str:
    """A relative path inside a directory: no absolute form, drive letter or ``..`` segment."""
    if not rel or rel.startswith(("/", "\\")) or ":" in rel or "\x00" in rel:
        raise InvalidAddress(f"Invalid {what} '{rel}': must be a relative path.")
    parts = rel.replace("\\", "/").split("/")
    if any(p in ("..", "") for p in parts):
        raise InvalidAddress(f"Invalid {what} '{rel}': '..' and empty segments are not allowed.")
    return rel


def user_target(user_dir: Path, name: str, suffix: str, subfolder: str = "") -> Path:
    """``user_dir[/subfolder]/name<suffix>``, confined to ``user_dir``."""
    check_name(name, f"{suffix} name")
    if not name.endswith(suffix):
        name += suffix
    root = user_dir
    target_dir = root
    if subfolder:
        check_relative(subfolder, "subfolder")
        target_dir = root / subfolder
    if not is_within(target_dir, root):
        raise InvalidAddress(f"Refusing to write outside the user directory '{root}'.")
    target = target_dir / name
    if not is_within(target, root):
        raise InvalidAddress(f"Refusing to write outside the user directory '{root}'.")
    return target


def confine_source(source_path: str, suffix: str) -> Path:
    """The file an install tool will read, after the output-path policy and a suffix check.

    Raises ``InvalidAddress`` for a missing file or wrong suffix; under the
    ``enforce`` policy ``OutputPathRefused`` for a path outside the allowed roots
    or a symlink.
    """
    path = Path(confine_output_path(os.path.expanduser(source_path)))
    if not path.is_file():
        raise InvalidAddress(f"Source '{source_path}' not found.")
    if path.suffix.lower() != suffix:
        raise InvalidAddress(f"Source '{source_path}' is not a {suffix} file.")
    return path
