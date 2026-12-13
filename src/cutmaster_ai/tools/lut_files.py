"""LUT files on disk — list, read, install, remove and attenuate (L4-P-015 to P-019).

Everything here is file work in the folders Resolve's ``SetLUT`` reads: the master LUT
folder, its ``MCP/`` staging subfolder, the per-user folder and the CutMaster registry
folder.  Resolve is only needed for the ``RefreshLUTList()`` after an install or removal,
and a missing Resolve is reported (``refreshed: null``), not an error.

``parse_lut`` and ``attenuate_cube`` are plain functions; ``tools/color.py`` uses
``parse_lut`` to check an exported cube.  The ``.cube`` reader opens the bytes as
``utf-8-sig`` (a BOM would corrupt the first keyword) and falls back to latin-1 (a
latin-1 ``TITLE`` must not raise); an unreadable file raises one error type that names
the file, the line and the keyword.  The cube keywords follow Adobe's and Resolve's
conventions (``LUT_3D_INPUT_RANGE``, ``DOMAIN_MIN`` / ``DOMAIN_MAX``).
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
from pathlib import Path

from ..config import mcp
from ..errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    safe_resolve_call,
)
from ..safety.destructive import register_destructive
from ..utils.paths import is_within, write_atomically
from .lut_registry import (
    _USER_LUT_BASE,
    CUTMASTER_LUT_DIR,
    LUT_EXTENSIONS,
    MCP_SUBDIR,
    _file_digest,
    _project_or_none,
    _refresh_lut_list,
    master_lut_dir,
)

register_destructive("remove_lut", rating="medium", snapshot="none", confirm=False)

#: Types ``cutmaster_list_luts`` shows; Blackmagic's own ``.ilut`` is listed, not installed.
LIST_EXTENSIONS = (*LUT_EXTENSIONS, ".ilut")
_FOLDERS = ("all", "master", "mcp", "user", "cutmaster")
_MAX_LIST = 500
_MAX_CUBE_BYTES = 64 * 1024 * 1024


class LutFormatError(ResolveError):
    """A LUT file that cannot be read; the message names the file, line and keyword."""

    code = "LUT_FORMAT"
    category = "bad_address"

    def __init__(self, path, line: int | None, keyword: str | None, problem: str):
        where = f"{path}" + (f" line {line}" if line else "")
        what = f" ({keyword})" if keyword else ""
        super().__init__(f"{where}{what}: {problem}")
        self.path, self.line, self.keyword = str(path), line, keyword


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _decode(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _floats(tokens: list[str], path, lineno: int, keyword: str, count: int) -> list[float]:
    if len(tokens) != count:
        raise LutFormatError(path, lineno, keyword, f"expected {count} numbers, got {len(tokens)}")
    try:
        values = [float(t) for t in tokens]
    except ValueError:
        raise LutFormatError(path, lineno, keyword, f"not a number: {tokens}") from None
    if not all(math.isfinite(v) for v in values):
        raise LutFormatError(path, lineno, keyword, "a value is not finite")
    return values


def read_cube(path: str | os.PathLike) -> dict:
    """Parse a ``.cube`` file into ``{title, dimension, size, domain_min, domain_max, values}``.

    ``values`` is the list of ``(r, g, b)`` rows (red varies fastest in a 3D cube).
    """
    file = Path(path)
    try:
        if file.stat().st_size > _MAX_CUBE_BYTES:
            raise LutFormatError(file, None, None, "file is larger than 64 MB")
        text = _decode(file.read_bytes())
    except OSError as exc:
        raise LutFormatError(file, None, None, f"cannot read: {exc}") from exc
    title = None
    size1d = size3d = None
    dmin, dmax = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    values: list[tuple[float, float, float]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head, _, rest = line.partition(" ")
        key = head.upper()
        if key == "TITLE":
            title = rest.strip().strip('"')
            continue
        line = line.split("#", 1)[0].strip()
        tokens = line.split()
        if not tokens:
            continue
        key = tokens[0].upper()
        if key in ("LUT_1D_SIZE", "LUT_3D_SIZE"):
            (n,) = _floats(tokens[1:], file, lineno, key, 1)
            if n != int(n) or n < 2:
                raise LutFormatError(file, lineno, key, f"bad size {tokens[1]}")
            if key == "LUT_1D_SIZE":
                size1d = int(n)
            else:
                size3d = int(n)
        elif key == "DOMAIN_MIN":
            dmin = _floats(tokens[1:], file, lineno, key, 3)
        elif key == "DOMAIN_MAX":
            dmax = _floats(tokens[1:], file, lineno, key, 3)
        elif key in ("LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
            lo, hi = _floats(tokens[1:], file, lineno, key, 2)
            dmin, dmax = [lo] * 3, [hi] * 3
        elif key[0].isalpha():
            raise LutFormatError(file, lineno, tokens[0], "unknown keyword")
        else:
            r, g, b = _floats(tokens, file, lineno, "data", 3)
            values.append((r, g, b))
    if size1d and size3d:
        raise LutFormatError(file, None, "LUT_3D_SIZE", "both LUT_1D_SIZE and LUT_3D_SIZE given")
    if not size1d and not size3d:
        raise LutFormatError(file, None, "LUT_3D_SIZE", "no LUT_1D_SIZE or LUT_3D_SIZE line")
    size = size3d or size1d
    expected = size**3 if size3d else size
    if len(values) != expected:
        raise LutFormatError(
            file,
            None,
            "LUT_3D_SIZE" if size3d else "LUT_1D_SIZE",
            f"expected {expected} data rows, found {len(values)}",
        )
    return {
        "title": title,
        "dimension": "3D" if size3d else "1D",
        "size": size,
        "domain_min": dmin,
        "domain_max": dmax,
        "values": values,
    }


def _read_3dl(file: Path) -> dict:
    try:
        text = _decode(file.read_bytes())
    except OSError as exc:
        raise LutFormatError(file, None, None, f"cannot read: {exc}") from exc
    mesh: list[float] = []
    rows: list[tuple[float, float, float]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        tokens = raw.split("#", 1)[0].split()
        if not tokens:
            continue
        values = _floats(tokens, file, lineno, "data", len(tokens))
        if len(values) == 3:
            rows.append((values[0], values[1], values[2]))
        elif not rows and not mesh:
            mesh = values
        else:
            raise LutFormatError(file, lineno, "data", f"expected 3 numbers, got {len(values)}")
    size = len(mesh) if mesh else round(len(rows) ** (1 / 3))
    if size < 2 or size**3 != len(rows):
        raise LutFormatError(file, None, "data", f"{len(rows)} rows do not form a cube")
    return {"title": None, "dimension": "3D", "size": size, "values": rows, "mesh": mesh}


def _samples(values: list, count: int) -> list[list[float]]:
    if count <= 0 or not values:
        return []
    picks = sorted({0, len(values) // 2, len(values) - 1})[: max(count, 1)]
    return [[round(c, 6) for c in values[i]] for i in picks]


def locate_lut(ref: str) -> Path:
    """A LUT file from an absolute path, or one relative to the master LUT folder."""
    text = str(ref).strip()
    if not text:
        raise InvalidAddress("give a LUT path")
    path = Path(text).expanduser()
    if path.is_absolute():
        if path.is_file():
            return path
        raise AddressNotFound(f"No LUT file at {path}.", unresolved=[text])
    master = master_lut_dir()
    if master is not None and (master / text).is_file():
        return master / text
    raise AddressNotFound(f"No LUT {text!r} under the master LUT folder.", unresolved=[text])


def parse_lut(path: str | os.PathLike, samples: int = 3) -> dict:
    """Summary of a ``.cube`` or ``.3dl``: format, 1D or 3D, size, domain, title, entries.

    ``samples`` entries (first, middle, last) are included when above 0.
    """
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix == ".cube":
        data = read_cube(file)
        low, high = data["domain_min"], data["domain_max"]
        out = {
            "format": "cube",
            "dimension": data["dimension"],
            "size": data["size"],
            "title": data["title"],
            "domain_min": low,
            "domain_max": high,
            "unit_range": low == [0.0, 0.0, 0.0] and high == [1.0, 1.0, 1.0],
            "entries": len(data["values"]),
            "zero_rows": sum(1 for row in data["values"] if row == (0.0, 0.0, 0.0)),
        }
    elif suffix == ".3dl":
        data = _read_3dl(file)
        out = {
            "format": "3dl",
            "dimension": "3D",
            "size": data["size"],
            "title": None,
            "mesh_points": len(data["mesh"]),
            "max_value": max(max(r) for r in data["values"]),
            "entries": len(data["values"]),
        }
    else:
        raise LutFormatError(
            file, None, None, f"cannot summarise a {suffix or 'no-extension'} file"
        )
    out["path"] = str(file)
    out["samples"] = _samples(data["values"], samples)
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_read_lut(lut_path: str) -> str:
    """Summarise a .cube or .3dl: 1D/3D, size, domain, title and a few sampled entries.

    Args:
        lut_path: Absolute path, or a path relative to Resolve's master LUT folder.
    """
    return json.dumps(parse_lut(locate_lut(lut_path)), indent=2)


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def _folder_roots(folder: str) -> list[tuple[str, Path, Path | None]]:
    """``(label, directory, relative_to)``; ``relative_to`` None means absolute ``set_lut_path``."""
    master = master_lut_dir()
    roots: list[tuple[str, Path, Path | None]] = []
    if master is not None:
        roots.append(("master", master, master))
        roots.append(("mcp", master / MCP_SUBDIR, master))
    roots.append(("user", _USER_LUT_BASE, None))
    roots.append(("cutmaster", CUTMASTER_LUT_DIR, None))
    return [r for r in roots if folder == "all" or r[0] == folder]


def list_luts(query: str = "", folder: str = "all", limit: int = 100, offset: int = 0) -> dict:
    """LUT files by folder, filtered by a name substring and paged; works without Resolve."""
    if folder not in _FOLDERS:
        raise InvalidAddress(f"folder must be one of {', '.join(_FOLDERS)}")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_LIST:
        raise InvalidAddress(f"limit must be 1..{_MAX_LIST}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise InvalidAddress("offset must be 0 or more")
    needle = str(query).strip().lower()
    master = master_lut_dir()
    mcp_dir = (master / MCP_SUBDIR) if master else None
    found: list[dict] = []
    dirs = {}
    for label, root, rel_to in _folder_roots(folder):
        dirs[label] = {"dir": str(root), "exists": root.is_dir()}
        if not root.is_dir():
            continue
        for file in sorted(root.rglob("*")):
            if file.suffix.lower() not in LIST_EXTENSIONS or not file.is_file():
                continue
            if label == "master" and mcp_dir is not None and is_within(file, mcp_dir):
                continue  # listed once, under mcp
            set_path = file.relative_to(rel_to).as_posix() if rel_to else str(file)
            if needle and needle not in set_path.lower():
                continue
            found.append(
                {
                    "name": file.name,
                    "folder": label,
                    "set_lut_path": set_path,
                    "size_kb": round(file.stat().st_size / 1024, 1),
                    "type": file.suffix.lower().lstrip("."),
                }
            )
    page = found[offset : offset + limit]
    return {
        "total": len(found),
        "offset": offset,
        "returned": len(page),
        "next_offset": offset + limit if offset + limit < len(found) else None,
        "folders": dirs,
        "luts": page,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_list_luts(
    query: str = "", folder: str = "all", limit: int = 100, offset: int = 0
) -> str:
    """List LUT files SetLUT can reach, each with the exact ``set_lut_path`` to pass (paged, no Resolve needed).

    Args:
        query: Case-insensitive substring of the path.
        folder: 'all', 'master', 'mcp' (staged by this server), 'user' or 'cutmaster'.
        limit: Page size, 1..500.
        offset: Entries to skip.
    """
    return json.dumps(list_luts(query, folder, limit, offset), indent=2)


# ---------------------------------------------------------------------------
# Install / remove / attenuate
# ---------------------------------------------------------------------------


def _mcp_dir(master: Path | None = None) -> Path:
    master = master or master_lut_dir()
    if master is None:
        raise ResolveError(
            "Resolve's master LUT folder was not found on this machine.",
            code="MASTER_LUT_DIR_MISSING",
            category="not_applied",
        )
    return master / MCP_SUBDIR


def _manual_copy(src: Path, dest_dir: Path) -> str:
    return f"mkdir -p {shlex.quote(str(dest_dir))} && cp {shlex.quote(str(src))} {shlex.quote(str(dest_dir))}/"


def _check_lut_name(name: str) -> str:
    if (
        not name
        or name in (".", "..")
        or any(c in name for c in "/\\\0:")
        or Path(name).suffix.lower() not in LUT_EXTENSIONS
    ):
        raise InvalidAddress(
            f"{name!r} is not a plain LUT file name ending {', '.join(LUT_EXTENSIONS)}"
        )
    return name


def install_lut_checked(
    src: str | os.PathLike, *, overwrite: bool = False, master: Path | None = None, project=None
) -> dict:
    """Byte-copy a LUT into ``<master>/MCP/`` and refresh Resolve's list.

    Never overwrites without ``overwrite``; an identical file already there is reported as
    unchanged.  The copy is confined to ``MCP/`` by path segments and read back by digest.
    """
    source = Path(src).expanduser()
    if not source.is_file():
        raise AddressNotFound(f"No LUT file at {source}.", unresolved=[str(src)])
    name = _check_lut_name(source.name)
    dest_dir = _mcp_dir(master)
    dest = dest_dir / name
    if not is_within(dest, dest_dir) or dest.is_symlink():
        raise InvalidAddress(f"{dest} is not a plain file inside {dest_dir}")
    digest = _file_digest(source)
    existed = dest.exists()
    copied = False
    if existed and _file_digest(dest) == digest:
        pass
    elif existed and not overwrite:
        raise ResolveError(
            f"{dest} already exists with different content.",
            code="LUT_EXISTS",
            category="not_applied",
            remediation="Pass overwrite=True to replace it.",
        )
    else:
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{name}.{os.getpid()}.tmp")
            shutil.copyfile(source, tmp)
            os.replace(tmp, dest)
            copied = True
        except OSError as exc:
            raise WriteNotApplied(
                f"Could not write {dest}: {exc}",
                remediation=f"Copy it yourself: {_manual_copy(source, dest_dir)}",
            ) from exc
    if _file_digest(dest) != digest:
        raise WriteNotApplied(f"{dest} does not match {source} after the copy.")
    refreshed = _refresh_lut_list(project)
    return {
        "path": str(dest),
        "set_lut_path": f"{MCP_SUBDIR}/{name}",
        "copied": copied,
        "overwritten": copied and existed,
        "refreshed": refreshed,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_install_lut(lut_path: str, overwrite: bool = False) -> str:
    """Copy a LUT file byte for byte into Resolve's ``<master>/MCP/`` folder so SetLUT and the UI see it.

    Refuses to replace a different file of the same name unless ``overwrite``. Returns
    ``set_lut_path`` (``MCP/<name>``) and whether ``RefreshLUTList`` ran (null without Resolve).
    For the camera registry use ``cutmaster_install_lut_file``.

    Args:
        lut_path: Path to a .3dl, .cube, .dat, .lut or .olut file.
        overwrite: Replace an existing different file.
    """
    return json.dumps(
        install_lut_checked(lut_path, overwrite=overwrite, project=_project_or_none()), indent=2
    )


def remove_lut_checked(ref: str, *, master: Path | None = None, project=None) -> dict:
    """Delete one LUT file that sits directly in ``<master>/MCP/``; refuse anything else.

    The file's resolved parent must equal the resolved ``MCP/`` folder (path segments, so
    ``MCP_old/`` and ``..`` do not pass); a symlink is refused.
    """
    text = str(ref).strip()
    if not text:
        raise InvalidAddress("give a LUT name or path")
    mcp_dir = _mcp_dir(master)
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        prefix = f"{MCP_SUBDIR}/"
        candidate = mcp_dir / (text[len(prefix) :] if text.startswith(prefix) else text)
    if candidate.is_symlink():
        raise InvalidAddress(f"{candidate} is a symlink; refusing to remove it")
    real = candidate.resolve()
    if real.parent != mcp_dir.resolve():
        raise InvalidAddress(f"{text!r} is not a file directly inside {mcp_dir}")
    if real.suffix.lower() not in LIST_EXTENSIONS:
        raise InvalidAddress(f"{real.name!r} is not a LUT file")
    if not real.is_file():
        raise AddressNotFound(f"No LUT {real.name!r} in {mcp_dir}.", unresolved=[text])
    real.unlink()
    if real.exists():
        raise WriteNotApplied(f"{real} is still there after the delete.")
    return {"removed": f"{MCP_SUBDIR}/{real.name}", "refreshed": _refresh_lut_list(project)}


@mcp.tool
@safe_resolve_call
def cutmaster_remove_lut(lut_path: str, confirm: bool = False) -> str:
    """Delete a LUT from Resolve's ``<master>/MCP/`` staging folder (nowhere else). DESTRUCTIVE.

    Args:
        lut_path: ``MCP/<name>``, the bare name, or the absolute path of a file in that folder.
        confirm: Must be True to delete.
    """
    if not confirm:
        raise ConfirmationRequired(
            f"Would delete {lut_path!r} from the MCP LUT folder. Call again with confirm=True."
        )
    return json.dumps(remove_lut_checked(lut_path, project=_project_or_none()), indent=2)


def attenuate_values(
    values: list[tuple[float, float, float]], size: int, strength: float
) -> list[tuple[float, float, float]]:
    """Blend a 3D cube's rows toward identity: ``identity + strength * (value - identity)``."""
    out = []
    last = size - 1
    for idx, (r, g, b) in enumerate(values):
        ir = (idx % size) / last
        ig = ((idx // size) % size) / last
        ib = (idx // (size * size)) / last
        out.append((ir + strength * (r - ir), ig + strength * (g - ig), ib + strength * (b - ib)))
    return out


def attenuate_cube(path: str | os.PathLike, strength: float) -> tuple[str, dict]:
    """``(cube_text, summary)`` of ``path`` attenuated by ``strength`` (0 identity, 1 unchanged)."""
    if isinstance(strength, bool) or not isinstance(strength, int | float):
        raise InvalidAddress("strength must be a number from 0 to 1")
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise InvalidAddress("strength must be a number from 0 to 1")
    data = read_cube(path)
    if data["dimension"] != "3D":
        raise LutFormatError(path, None, "LUT_1D_SIZE", "only a 3D cube can be attenuated")
    if data["domain_min"] != [0.0, 0.0, 0.0] or data["domain_max"] != [1.0, 1.0, 1.0]:
        raise LutFormatError(
            path,
            None,
            "DOMAIN_MIN/DOMAIN_MAX",
            f"input range {data['domain_min']} to {data['domain_max']} is not 0 to 1; "
            "attenuation toward identity is only defined for a unit range",
        )
    rows = attenuate_values(data["values"], data["size"], float(strength))
    title = f"{data['title'] or Path(path).stem} (attenuated {strength:.2f})"
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {data['size']}", ""]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows]
    return "\n".join(lines) + "\n", {"size": data["size"], "title": title}


def attenuate_lut_checked(
    lut_path: str, strength: float, name: str = "", overwrite: bool = False
) -> dict:
    """Blend a 3D .cube toward identity into ``<master>/MCP/`` and read it back.

    Returns ``{path, set_lut_path, strength, size, overwritten, refreshed}``; raises typed errors
    (so ``cutmaster_setup_log_grade`` can fall back instead of parsing an error string).
    """
    source = locate_lut(lut_path)
    if source.suffix.lower() != ".cube":
        raise InvalidAddress("only a .cube file can be attenuated")
    text, summary = attenuate_cube(source, strength)
    out_name = name.strip() or f"{source.stem}-att{round(float(strength) * 100):03d}.cube"
    if Path(_check_lut_name(out_name)).suffix.lower() != ".cube":
        raise InvalidAddress("name must end .cube")
    dest_dir = _mcp_dir()
    dest = dest_dir / out_name
    if not is_within(dest, dest_dir) or dest.is_symlink():
        raise InvalidAddress(f"{dest} is not a plain file inside {dest_dir}")
    existed = dest.exists()
    if existed and not overwrite:
        raise ResolveError(
            f"{dest} already exists.",
            code="LUT_EXISTS",
            category="not_applied",
            remediation="Pass overwrite=True or another name.",
        )
    write_atomically(dest, text)
    check = parse_lut(dest, samples=0)
    if check["size"] != summary["size"]:
        raise WriteNotApplied(
            f"{dest} reads back size {check['size']}, expected {summary['size']}."
        )
    return {
        "path": str(dest),
        "set_lut_path": f"{MCP_SUBDIR}/{out_name}",
        "strength": float(strength),
        "size": summary["size"],
        "overwritten": existed,
        "refreshed": _refresh_lut_list(_project_or_none()),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_attenuate_lut(
    lut_path: str, strength: float, name: str = "", overwrite: bool = False
) -> str:
    """Blend a 3D .cube toward identity and stage the result in ``<master>/MCP/`` (strength 1 = unchanged, 0 = no effect).

    Refuses a cube whose input range is not 0 to 1. Returns the new ``set_lut_path``.

    Args:
        lut_path: Absolute path, or relative to Resolve's master LUT folder.
        strength: 0.0 to 1.0.
        name: Output file name ending .cube (default ``<stem>-att<percent>.cube``).
        overwrite: Replace an existing file of that name.
    """
    return json.dumps(attenuate_lut_checked(lut_path, strength, name, overwrite), indent=2)
