"""LUT Library — registry, installer, and scanner for camera manufacturer LUTs.

Manages a library of camera-specific LUTs that aren't bundled with DaVinci Resolve.
Downloads official manufacturer LUTs on demand and installs them where Resolve
and the 6-node grading workflow can find them automatically.

LUTs are installed to:
  ~/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT/CutMaster/{vendor}/

The registry maps cameras → official LUT download URLs → local install paths.
Once installed, `cutmaster_setup_log_grade(camera="osmo pocket 3")` picks them up
automatically — no more "apply CST manually" messages.
"""

import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import zipfile
from pathlib import Path

from ..config import mcp
from ..errors import InvalidAddress, WriteNotApplied, safe_resolve_call
from ..utils.paths import confine_output_path, is_within

log = logging.getLogger("cutmaster-ai")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_SYSTEM = platform.system()

if _SYSTEM == "Darwin":
    _USER_LUT_BASE = (
        Path.home() / "Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT"
    )
elif _SYSTEM == "Windows":
    _USER_LUT_BASE = (
        Path(os.environ.get("APPDATA", "")) / "Blackmagic Design/DaVinci Resolve/Support/LUT"
    )
else:  # Linux
    _USER_LUT_BASE = Path.home() / ".local/share/DaVinciResolve/LUT"

CUTMASTER_LUT_DIR = _USER_LUT_BASE / "CutMaster"

#: LUT file types Resolve reads (``.ilut``/``.olut`` are Blackmagic's own forms).
LUT_EXTENSIONS = (".3dl", ".cube", ".dat", ".lut", ".olut")
#: Folder inside the master LUT folder where this package stages LUTs for ``SetLUT``.
MCP_SUBDIR = "MCP"


def master_lut_candidates() -> list[Path]:
    """Master LUT folders for this platform, most likely first (the folder ``SetLUT`` resolves)."""
    if _SYSTEM == "Darwin":
        return [Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT")]
    if _SYSTEM == "Windows":
        base = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        return [Path(base) / "Blackmagic Design/DaVinci Resolve/Support/LUT"]
    return [Path("/opt/resolve/LUT"), Path("/home") / "resolve" / "LUT"]


def master_lut_dir() -> Path | None:
    """The master LUT folder that exists on this machine, else None."""
    for cand in master_lut_candidates():
        if cand.is_dir():
            return cand
    return None


# ---------------------------------------------------------------------------
# LUT Registry — camera → LUT metadata
# ---------------------------------------------------------------------------

# Each entry defines:
#   vendor:      Manufacturer name (used as subfolder)
#   cameras:     List of camera models this applies to
#   log_format:  Name of the log profile
#   lut_files:   List of LUT files that should exist after install
#   cst_lut:     Which file from lut_files to use as the default CST
#   download_url: Direct download URL (zip or .cube). None if manual download needed.
#   download_page: Web page where user can manually download (fallback)
#   install_notes: Human-readable instructions
#   resolve_cst:  Resolve OFX Color Space Transform settings (if supported natively)

LUT_REGISTRY: dict[str, dict] = {
    # -----------------------------------------------------------------------
    # DJI — D-Log M (Osmo Pocket 3, Mini 3 Pro, Mini 4 Pro, Air 3, Mavic 3)
    # -----------------------------------------------------------------------
    "dji-dlog-m": {
        "vendor": "DJI",
        "cameras": [
            "Osmo Pocket 3",
            "Osmo Action 5 Pro",
            "Mini 3 Pro",
            "Mini 4 Pro",
            "Air 3",
            "Mavic 3",
            "Mavic 3 Pro",
            "Avata 2",
        ],
        "log_format": "D-Log M",
        "lut_files": [
            "DJI_DLogM_to_Rec709.cube",
        ],
        "cst_lut": "DJI_DLogM_to_Rec709.cube",
        # Shipped in Resolve's own master LUT folder (21.0): Osmo Pocket 3 only.
        "builtin_lut": "DJI/DJI OSMO Pocket 3 D-Log M to Rec.709 V1.cube",
        "builtin_cameras": ["Osmo Pocket 3"],
        "download_url": None,  # DJI requires manual download from their site
        "download_page": "https://www.dji.com/downloads/products/mini-4-pro",
        "install_notes": (
            "1. Go to https://www.dji.com/downloads and find your camera model\n"
            "2. Download the D-Log M to Rec.709 LUT (usually a .zip file)\n"
            "3. Run: cutmaster_install_lut_file('/path/to/downloaded/DJI_DLogM_to_Rec709.cube', 'dji-dlog-m')\n"
            "   Or unzip and copy the .cube file to the CutMaster/DJI/ folder."
        ),
        "resolve_cst": {
            "input_color_space": "DJI D-Gamut",
            "input_gamma": "D-Log M",
        },
    },
    # -----------------------------------------------------------------------
    # DJI — D-Log (legacy: Phantom 4 Pro, Inspire 2 / X5S / X7)
    # Note: These already have built-in Resolve LUTs, but users may want
    # the official DJI versions which are slightly different.
    # -----------------------------------------------------------------------
    "dji-dlog": {
        "vendor": "DJI",
        "cameras": ["Inspire 2", "X5S", "X7", "Phantom 4 Pro V2"],
        "log_format": "D-Log",
        "lut_files": [
            "DJI_DLog_to_Rec709.cube",
        ],
        "cst_lut": "DJI_DLog_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://www.dji.com/downloads/products/zenmuse-x7",
        "install_notes": (
            "DJI legacy D-Log cameras (X7, Phantom 4 Pro) already have built-in\n"
            "Resolve LUTs. This entry is for installing the official DJI versions."
        ),
        "resolve_cst": {
            "input_color_space": "DJI D-Gamut",
            "input_gamma": "D-Log",
        },
    },
    # -----------------------------------------------------------------------
    # Insta360
    # -----------------------------------------------------------------------
    "insta360": {
        "vendor": "Insta360",
        "cameras": [
            "X5",
            "X4",
            "X3",
            "X2",
            "Ace Pro 2",
            "Ace Pro",
            "Ace",
            "GO 3S",
            "GO 3",
            "ONE RS",
        ],
        "log_format": "Insta360 Log",
        "lut_files": [
            "Insta360_Log_to_Rec709.cube",
        ],
        "cst_lut": "Insta360_Log_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://onlinemanual.insta360.com/x4/en-us/faq/video/lut",
        "install_notes": (
            "1. Go to https://onlinemanual.insta360.com/x4/en-us/faq/video/lut\n"
            "   or search 'Insta360 LUT download' for your specific model\n"
            "2. Download the LUT pack (usually a .zip)\n"
            "3. Run: cutmaster_install_lut_file('/path/to/Insta360_Log_to_Rec709.cube', 'insta360')"
        ),
        "resolve_cst": None,  # Not in Resolve's OFX CST
    },
    # -----------------------------------------------------------------------
    # GoPro
    # -----------------------------------------------------------------------
    "gopro": {
        "vendor": "GoPro",
        "cameras": ["Hero 13", "Hero 12", "Hero 11", "Hero 10", "Hero 9"],
        "log_format": "GP-Log / Protune Flat",
        "lut_files": [
            "GoPro_Protune_to_Rec709.cube",
        ],
        "cst_lut": "GoPro_Protune_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://community.gopro.com/s/article/GoPro-LUTs",
        "install_notes": (
            "1. Go to https://community.gopro.com/s/article/GoPro-LUTs\n"
            "2. Download the official GoPro LUT pack\n"
            "3. Run: cutmaster_install_lut_file('/path/to/GoPro_Protune_to_Rec709.cube', 'gopro')"
        ),
        "resolve_cst": {
            "input_color_space": "Rec.709",
            "input_gamma": "GoPro Protune Flat",
        },
    },
    # -----------------------------------------------------------------------
    # Apple iPhone (ProRes Log)
    # -----------------------------------------------------------------------
    "iphone-log": {
        "vendor": "Apple",
        "cameras": ["iPhone 16 Pro Max", "iPhone 16 Pro", "iPhone 15 Pro Max", "iPhone 15 Pro"],
        "log_format": "Apple Log",
        "lut_files": [
            "Apple_Log_to_Rec709.cube",
        ],
        "cst_lut": "Apple_Log_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://support.apple.com/en-us/108329",
        "install_notes": (
            "Apple Log is natively supported in Resolve's Color Space Transform OFX.\n"
            "You don't need a LUT file — just apply CST to node 5 and set:\n"
            "  Input Color Space: Apple Log\n"
            "  Input Gamma: Apple Log\n\n"
            "If you prefer a LUT: download from Apple Developer or search 'Apple Log LUT'."
        ),
        "resolve_cst": {
            "input_color_space": "Apple Log",
            "input_gamma": "Apple Log",
        },
    },
    # -----------------------------------------------------------------------
    # Canon (C-Log2 / C-Log3)
    # -----------------------------------------------------------------------
    "canon-clog3": {
        "vendor": "Canon",
        "cameras": ["R5 C", "R5 II", "C70", "C300 III", "C500 II"],
        "log_format": "Canon Log 3",
        "lut_files": [
            "Canon_CLog3_to_Rec709.cube",
        ],
        "cst_lut": "Canon_CLog3_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://www.usa.canon.com/support/p/cinema-eos-c70",
        "install_notes": (
            "Canon Log 3 is supported in Resolve's Color Space Transform OFX.\n"
            "Apply CST to node 5: Input Color Space: Cinema Gamut, Input Gamma: Canon Log 3.\n"
            "For a LUT file, download from Canon's support page for your camera model."
        ),
        "resolve_cst": {
            "input_color_space": "Cinema Gamut",
            "input_gamma": "Canon Log 3",
        },
    },
    "canon-clog2": {
        "vendor": "Canon",
        "cameras": ["C200", "C300 II", "1DX III"],
        "log_format": "Canon Log 2",
        "lut_files": [
            "Canon_CLog2_to_Rec709.cube",
        ],
        "cst_lut": "Canon_CLog2_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://www.usa.canon.com/support",
        "install_notes": (
            "Canon Log 2 is supported in Resolve's CST OFX.\n"
            "Apply CST to node 5: Input Color Space: Cinema Gamut, Input Gamma: Canon Log 2."
        ),
        "resolve_cst": {
            "input_color_space": "Cinema Gamut",
            "input_gamma": "Canon Log 2",
        },
    },
    # -----------------------------------------------------------------------
    # Nikon (N-Log)
    # -----------------------------------------------------------------------
    "nikon-nlog": {
        "vendor": "Nikon",
        "cameras": ["Z9", "Z8", "Z6 III", "Z5"],
        "log_format": "N-Log",
        "lut_files": [
            "Nikon_NLog_to_Rec709.cube",
        ],
        "cst_lut": "Nikon_NLog_to_Rec709.cube",
        "download_url": "https://downloadcenter.nikonimglib.com/en/download/fw/311.html",
        "download_page": "https://downloadcenter.nikonimglib.com/en/products/548/Z_8.html",
        "install_notes": (
            "Nikon provides official N-Log LUTs on their Download Center.\n"
            "1. Go to https://downloadcenter.nikonimglib.com and search for your camera\n"
            "2. Download the N-Log 3D LUT\n"
            "3. Run: cutmaster_install_lut_file('/path/to/NLog_to_Rec709.cube', 'nikon-nlog')"
        ),
        "resolve_cst": {
            "input_color_space": "Nikon N-Gamut",
            "input_gamma": "N-Log",
        },
    },
    # -----------------------------------------------------------------------
    # Fujifilm (F-Log / F-Log2)
    # -----------------------------------------------------------------------
    "fujifilm-flog2": {
        "vendor": "Fujifilm",
        "cameras": ["X-H2S", "X-H2", "X-T5", "GFX 100 II"],
        "log_format": "F-Log2",
        "lut_files": [
            "Fujifilm_FLog2_to_Rec709.cube",
        ],
        "cst_lut": "Fujifilm_FLog2_to_Rec709.cube",
        "download_url": None,
        "download_page": "https://fujifilm-x.com/en-us/support/lut/",
        "install_notes": (
            "Fujifilm provides official F-Log2 LUTs on their support site.\n"
            "1. Go to https://fujifilm-x.com/en-us/support/lut/\n"
            "2. Download the F-Log2 to Rec.709 LUT\n"
            "3. Run: cutmaster_install_lut_file('/path/to/FLog2_to_Rec709.cube', 'fujifilm-flog2')"
        ),
        "resolve_cst": {
            "input_color_space": "FujiFilm F-Gamut",
            "input_gamma": "F-Log2",
        },
    },
}

# Alias mapping for natural camera names → registry keys
LUT_REGISTRY_ALIASES: dict[str, str] = {
    # DJI D-Log M
    "osmo pocket 3": "dji-dlog-m",
    "osmo pocket": "dji-dlog-m",
    "osmo action 5": "dji-dlog-m",
    "dji mini 3 pro": "dji-dlog-m",
    "dji mini 4 pro": "dji-dlog-m",
    "dji mini 3": "dji-dlog-m",
    "dji mini 4": "dji-dlog-m",
    "dji air 3": "dji-dlog-m",
    "dji mavic 3": "dji-dlog-m",
    "mavic 3": "dji-dlog-m",
    "mavic 3 pro": "dji-dlog-m",
    "avata 2": "dji-dlog-m",
    "dlog-m": "dji-dlog-m",
    "dlogm": "dji-dlog-m",
    "d-log m": "dji-dlog-m",
    # Insta360
    "insta360 x5": "insta360",
    "insta360 x4": "insta360",
    "insta360 x3": "insta360",
    "insta360 x2": "insta360",
    "insta360 ace pro": "insta360",
    "insta360 ace pro 2": "insta360",
    "insta360 ace": "insta360",
    "insta360 go 3s": "insta360",
    "insta360 go 3": "insta360",
    "x5": "insta360",
    "x4": "insta360",
    "x3": "insta360",
    # GoPro
    "gopro hero 13": "gopro",
    "gopro hero 12": "gopro",
    "gopro hero 11": "gopro",
    "gopro hero": "gopro",
    "hero 13": "gopro",
    "hero 12": "gopro",
    "protune": "gopro",
    "gp-log": "gopro",
    # iPhone
    "iphone 16 pro max": "iphone-log",
    "iphone 16 pro": "iphone-log",
    "iphone 15 pro max": "iphone-log",
    "iphone 15 pro": "iphone-log",
    "iphone log": "iphone-log",
    "iphone prores": "iphone-log",
    "apple log": "iphone-log",
    # Canon
    "canon r5c": "canon-clog3",
    "canon r5 c": "canon-clog3",
    "canon r5 ii": "canon-clog3",
    "canon c70": "canon-clog3",
    "canon c300 iii": "canon-clog3",
    "canon c300": "canon-clog3",
    "clog3": "canon-clog3",
    "c-log3": "canon-clog3",
    "canon log 3": "canon-clog3",
    "clog2": "canon-clog2",
    "c-log2": "canon-clog2",
    "canon log 2": "canon-clog2",
    # Nikon
    "nikon z9": "nikon-nlog",
    "nikon z8": "nikon-nlog",
    "nikon z6 iii": "nikon-nlog",
    "nikon z6": "nikon-nlog",
    "nikon z5": "nikon-nlog",
    "n-log": "nikon-nlog",
    "nlog": "nikon-nlog",
    # Fujifilm
    "fujifilm x-h2s": "fujifilm-flog2",
    "fujifilm x-h2": "fujifilm-flog2",
    "fujifilm x-t5": "fujifilm-flog2",
    "x-h2s": "fujifilm-flog2",
    "x-h2": "fujifilm-flog2",
    "flog2": "fujifilm-flog2",
    "f-log2": "fujifilm-flog2",
    "fuji flog": "fujifilm-flog2",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_registry_key(camera: str) -> str | None:
    """Resolve a camera name to a registry key."""
    key = camera.lower().strip()
    if key in LUT_REGISTRY:
        return key
    if key in LUT_REGISTRY_ALIASES:
        return LUT_REGISTRY_ALIASES[key]
    # Partial match
    for alias, target in LUT_REGISTRY_ALIASES.items():
        if alias in key or key in alias:
            return target
    return None


def _get_vendor_dir(vendor: str) -> Path:
    """Get the install directory for a vendor's LUTs."""
    return CUTMASTER_LUT_DIR / vendor


def _get_installed_luts(registry_key: str) -> list[Path]:
    """Return list of installed LUT files for a registry entry."""
    entry = LUT_REGISTRY.get(registry_key)
    if not entry:
        return []
    vendor_dir = _get_vendor_dir(entry["vendor"])
    installed = []
    for lut_file in entry["lut_files"]:
        path = vendor_dir / lut_file
        if path.is_file():
            installed.append(path)
    return installed


def builtin_lut_for_camera(camera: str) -> str | None:
    """Master-relative path of a LUT Resolve itself ships for ``camera``, or None.

    Only returned when the file exists in this machine's master LUT folder.
    The registry entry's ``builtin_cameras`` limits it to the models the LUT
    was made for (D-Log M has one for the Osmo Pocket 3 only).
    """
    key = _resolve_registry_key(camera)
    entry = LUT_REGISTRY.get(key or "")
    rel = (entry or {}).get("builtin_lut")
    master = master_lut_dir()
    if not rel or master is None or not (master / rel).is_file():
        return None
    models = [m.lower() for m in entry.get("builtin_cameras", [])]
    low = camera.lower().strip()
    if models and not any(m in low or low in m for m in models):
        return None
    return rel


def get_cst_lut_for_camera(camera: str) -> str | None:
    """Return a CST LUT path for a camera that ``set_lut_staged`` can apply, or None.

    Resolve's own master-folder LUT comes first and is returned master-relative
    (the form ``SetLUT`` resolves and ``GetLUT`` reports).  An installed file in
    the per-user CutMaster folder is returned as its absolute path;
    ``set_lut_staged`` copies it under ``<master>/MCP/`` when Resolve will not
    take it as given.
    """
    builtin = builtin_lut_for_camera(camera)
    if builtin:
        return builtin
    key = _resolve_registry_key(camera)
    if not key:
        return None
    entry = LUT_REGISTRY.get(key)
    if not entry:
        return None
    cst_file = entry.get("cst_lut")
    if not cst_file:
        return None
    path = _get_vendor_dir(entry["vendor"]) / cst_file
    if path.is_file():
        return str(path)
    return None


# ---------------------------------------------------------------------------
# Staging: make Resolve's SetLUT take a LUT (L4-R-026)
# ---------------------------------------------------------------------------
#
# Upstream measured (19.1.3.7, 21.1.0.14) that Graph/TimelineItem SetLUT resolves
# only against the master LUT folder.  Blackmagic's 21.2.1 README says an absolute
# path or one relative to the custom LUT paths or the master folder works for LUT
# paths Resolve "has already discovered" (Project.RefreshLUTList).  Neither is
# measured here on 21.2.1, so the helper tries the README route first and keeps
# staging as the last resort; the result names the form that worked.


def _norm(path: str) -> str:
    return str(path).replace("\\", "/").strip().lower()


def lut_readback_matches(readback, form: str) -> bool:
    """True when ``GetLUT`` output ``readback`` names the LUT requested as ``form``.

    Resolve reports a master-relative path, so a match is the same file name and
    one path ending with the other.
    """
    if not readback:
        return False
    a, b = _norm(readback), _norm(form)
    if os.path.basename(a) != os.path.basename(b):
        return False
    return a == b or b.endswith("/" + a) or a.endswith("/" + b)


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_lut(src: str | os.PathLike, master: Path | None = None) -> dict:
    """Byte-copy ``src`` to ``<master>/MCP/<name>``; never overwrite different content.

    Returns ``{staged, relative, copied}`` or ``{staged: False, reason, manual_command}``.
    A name taken by a different file gets a ``-<sha8>`` suffix.  The copy is
    byte for byte (a ``.cube`` with a latin-1 ``TITLE`` must not raise) and the
    destination is confined by path segments (``MCP_old/`` is not ``MCP/``).
    """
    source = Path(src)
    if not source.is_file():
        return {"staged": False, "reason": f"LUT file not found: {src}"}
    master = master or master_lut_dir()
    if master is None:
        return {
            "staged": False,
            "reason": "Resolve's master LUT folder was not found on this machine",
        }
    dest_dir = master / MCP_SUBDIR
    name = source.name
    dest = dest_dir / name
    if not is_within(dest, dest_dir) or os.path.dirname(str(dest)) != str(dest_dir):
        return {"staged": False, "reason": f"unsafe LUT file name: {name!r}"}
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        digest = _file_digest(source)
        if dest.exists() and _file_digest(dest) != digest:
            dest = dest_dir / f"{source.stem}-{digest[:8]}{source.suffix}"
        copied = not dest.exists()
        if copied:
            shutil.copyfile(source, dest)
    except OSError as exc:
        manual = f"mkdir -p {shlex.quote(str(dest_dir))} && cp {shlex.quote(str(source))} {shlex.quote(str(dest_dir))}/"
        return {
            "staged": False,
            "reason": f"could not write to {dest_dir}: {exc}",
            "manual_command": manual,
        }
    return {"staged": True, "relative": f"{MCP_SUBDIR}/{dest.name}", "copied": copied}


def _refresh_lut_list(project) -> bool | None:
    """``Project.RefreshLUTList()`` with its bool; None when there is no project handle."""
    if project is None:
        return None
    ok = project.RefreshLUTList()
    return bool(ok)


def set_lut_staged(graph, node_index: int, lut_path: str, *, project=None, master=None) -> dict:
    """Apply a LUT to a node, trying the forms Resolve may accept, and read it back.

    Order: the path as given; ``RefreshLUTList()`` and the path again (the
    README route); then, for a file that exists, a byte copy under
    ``<master>/MCP/`` and ``MCP/<name>``.  Returns ``{requested, set_form,
    readback, verified, applied, steps}``; ``set_form`` is the string that
    worked (None when none did) and ``steps`` lists each attempt.  When the
    master folder is not writable the result carries ``manual_command``.

    ``graph`` must be a Graph fetched for this call (a Graph is invalid after
    ``ApplyGradeFromDRX``).  A plain function: no MCP tool, importable by other
    lanes.
    """
    if not lut_path or not str(lut_path).strip():
        raise InvalidAddress("lut_path must be a non-empty path")
    count = int(graph.GetNumNodes() or 0)
    if isinstance(node_index, bool) or not isinstance(node_index, int):
        raise InvalidAddress("node_index must be an integer")
    if not 1 <= node_index <= count:
        raise InvalidAddress(f"node_index {node_index} is outside 1..{count}")
    result: dict = {
        "requested": lut_path,
        "set_form": None,
        "readback": None,
        "verified": False,
        "applied": False,
        "steps": [],
    }

    def attempt(form: str, label: str) -> bool:
        ok = graph.SetLUT(node_index, form)
        read = graph.GetLUT(node_index)
        matched = bool(ok) and lut_readback_matches(read, form)
        result["steps"].append(
            {"step": label, "form": form, "returned": bool(ok), "readback": read}
        )
        if matched:
            result.update(set_form=form, readback=read, verified=True, applied=True)
        return matched

    if attempt(lut_path, "as given"):
        return result
    refreshed = _refresh_lut_list(project)
    if refreshed is not None:
        result["steps"].append({"step": "RefreshLUTList", "returned": refreshed})
        if attempt(lut_path, "as given after RefreshLUTList"):
            return result
    if os.path.isfile(lut_path):
        staged = stage_lut(lut_path, master)
        result["steps"].append({"step": "stage", **staged})
        if staged["staged"]:
            refreshed = _refresh_lut_list(project)
            if refreshed is not None:
                result["steps"].append({"step": "RefreshLUTList", "returned": refreshed})
            if attempt(staged["relative"], "staged copy"):
                return result
        elif staged.get("manual_command"):
            result["manual_command"] = staged["manual_command"]
    return result


def require_lut_applied(outcome: dict) -> dict:
    """Raise ``WriteNotApplied`` unless ``set_lut_staged`` proved the LUT; else return it."""
    if outcome.get("applied"):
        return outcome
    hint = (
        f" Copy it yourself: {outcome['manual_command']}" if outcome.get("manual_command") else ""
    )
    raise WriteNotApplied(
        f"SetLUT did not apply {outcome.get('requested')!r} (tried "
        f"{[s.get('step') for s in outcome.get('steps', [])]}).{hint}",
        remediation="Put the LUT under Resolve's master LUT folder and run RefreshLUTList.",
    )


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_lut_library_status() -> str:
    """Show the status of the LUT library — what's installed and what's available.

    Lists every supported camera, whether its LUT is installed, and
    download instructions for missing LUTs.
    """
    entries = []
    for key, entry in LUT_REGISTRY.items():
        installed = _get_installed_luts(key)
        vendor_dir = _get_vendor_dir(entry["vendor"])

        entries.append(
            {
                "key": key,
                "vendor": entry["vendor"],
                "cameras": entry["cameras"],
                "log_format": entry["log_format"],
                "installed": len(installed) > 0,
                "installed_files": [str(p) for p in installed],
                "expected_files": [str(vendor_dir / f) for f in entry["lut_files"]],
                "has_resolve_cst": entry.get("resolve_cst") is not None,
                "builtin_lut": builtin_lut_for_camera(entry["cameras"][0])
                if entry.get("builtin_lut")
                else None,
                "download_page": entry.get("download_page", ""),
            }
        )

    installed_count = sum(1 for e in entries if e["installed"])
    total = len(entries)

    # Also scan for any extra .cube files in the CutMaster LUT directory
    extra_luts = []
    if CUTMASTER_LUT_DIR.is_dir():
        for cube in CUTMASTER_LUT_DIR.rglob("*.cube"):
            rel = str(cube.relative_to(CUTMASTER_LUT_DIR))
            known = any(
                rel.endswith(f) for entry in LUT_REGISTRY.values() for f in entry["lut_files"]
            )
            if not known and "DECSFILM" not in rel:
                extra_luts.append(str(cube))

    return json.dumps(
        {
            "summary": f"{installed_count}/{total} camera LUT packs installed",
            "lut_directory": str(CUTMASTER_LUT_DIR),
            "cameras": entries,
            "extra_luts": extra_luts,
        },
        indent=2,
    )


def _project_or_none():
    """The open project, or None when Resolve is not reachable (installing needs no Resolve)."""
    try:
        from ..resolve import _boilerplate

        return _boilerplate()[1]
    except Exception:  # noqa: BLE001 - install is file work; a refresh is a bonus
        return None


def _copy_lut(data_src, dest: Path, roots: list, overwrite: bool, warnings: list) -> dict:
    """Write one LUT byte for byte to ``dest`` (inside ``roots``); report what happened."""
    target = Path(confine_output_path(dest, roots=roots))
    existed = target.exists()
    if existed and not overwrite:
        warnings.append(f"{target.name} already exists; not overwritten (pass overwrite=True)")
        return {"file": str(target), "overwritten": False, "skipped": True}
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data_src, Path):
        shutil.copyfile(data_src, target)
    else:
        with data_src as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return {"file": str(target), "overwritten": existed, "skipped": False}


@mcp.tool
@safe_resolve_call
def cutmaster_install_lut_file(
    file_path: str,
    camera: str,
    overwrite: bool = False,
) -> str:
    """Install a downloaded LUT file into the CutMaster LUT library.

    Use this after downloading a manufacturer LUT. The file is copied byte for
    byte into the per-user CutMaster folder, mirrored under Resolve's master
    LUT folder (``MCP/``) so ``SetLUT`` finds it, and ``RefreshLUTList()`` is
    called. The result lists each file, whether it replaced an existing one
    (read from the disk, not from the argument) and its final name.

    Args:
        file_path: Path to a LUT file (.cube .3dl .dat .lut .olut) or a .zip holding them.
        camera: Camera name or registry key (e.g. 'osmo pocket 3', 'insta360',
                'gopro', 'iphone', 'canon c70', 'nikon z8', 'fuji x-h2s').
        overwrite: Replace a file that already exists (default: keep it and say so).
    """
    key = _resolve_registry_key(camera)
    if not key:
        raise InvalidAddress(
            f"Camera '{camera}' not found in registry. "
            f"Available: {', '.join(sorted(LUT_REGISTRY.keys()))}"
        )
    entry = LUT_REGISTRY[key]
    vendor_dir = _get_vendor_dir(entry["vendor"])
    source = Path(file_path)
    if not source.exists():
        raise InvalidAddress(f"File not found: {file_path}")
    master = master_lut_dir()
    roots = [vendor_dir] + ([master / MCP_SUBDIR] if master else [])
    suffix = source.suffix.lower()
    warnings: list[str] = []
    installed: list[dict] = []

    if suffix == ".zip":
        try:
            with zipfile.ZipFile(source, "r") as zf:
                for name in zf.namelist():
                    base = Path(name).name
                    if (
                        name.startswith("__MACOSX")
                        or base.startswith(".")
                        or Path(base).suffix.lower() not in LUT_EXTENSIONS
                    ):
                        continue
                    if ".." in Path(name.replace("\\", "/")).parts:
                        raise InvalidAddress(f"zip member {name!r} climbs out of the archive")
                    installed.append(
                        _copy_lut(zf.open(name), vendor_dir / base, roots, overwrite, warnings)
                    )
        except zipfile.BadZipFile as exc:
            raise InvalidAddress(f"'{file_path}' is not a valid zip file.") from exc
    elif suffix in LUT_EXTENSIONS:
        expected = entry.get("cst_lut", source.name)
        final = expected if Path(expected).suffix.lower() == suffix else source.name
        item = _copy_lut(source, vendor_dir / final, roots, overwrite, warnings)
        if final != source.name:
            item["renamed_from"] = source.name
        installed.append(item)
    else:
        raise InvalidAddress(
            f"Unsupported file type '{source.suffix}'. Expected one of "
            f"{', '.join(LUT_EXTENSIONS)} or .zip."
        )

    written = [i for i in installed if not i["skipped"]]
    if not installed:
        raise InvalidAddress("No LUT files found in the archive.")

    # Mirror into <master>/MCP/ so the first SetLUT needs no second copy.
    staged = []
    for item in written:
        outcome = stage_lut(item["file"], master)
        if not outcome["staged"]:
            warnings.append(outcome.get("manual_command") or outcome["reason"])
        staged.append({"file": item["file"], **outcome})
    refreshed = _refresh_lut_list(_project_or_none()) if written else None

    cst_path = get_cst_lut_for_camera(camera)
    return json.dumps(
        {
            "installed": installed,
            "staged": staged,
            "refresh_lut_list": refreshed,
            "vendor": entry["vendor"],
            "camera": camera,
            "registry_key": key,
            "cst_lut_ready": cst_path is not None,
            "cst_lut_path": cst_path,
            "warnings": warnings,
            "next": (
                f"Run cutmaster_setup_log_grade(camera='{camera}'); the CST is applied to node 5."
            ),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_lut_install_guide(camera: str) -> str:
    """Get step-by-step instructions for installing the LUT for a specific camera.

    Tells you exactly where to download it, what file to look for,
    and how to install it so the 6-node workflow picks it up automatically.

    Args:
        camera: Camera name (e.g. 'osmo pocket 3', 'insta360 x5', 'gopro hero 12').
    """
    key = _resolve_registry_key(camera)
    if not key:
        return f"Camera '{camera}' not found in the LUT registry. Supported cameras:\n" + "\n".join(
            f"  - {k}: {', '.join(v['cameras'])}" for k, v in LUT_REGISTRY.items()
        )

    entry = LUT_REGISTRY[key]
    installed = _get_installed_luts(key)
    vendor_dir = _get_vendor_dir(entry["vendor"])

    guide = {
        "camera": camera,
        "registry_key": key,
        "vendor": entry["vendor"],
        "log_format": entry["log_format"],
        "supported_cameras": entry["cameras"],
        "already_installed": len(installed) > 0,
    }

    if installed:
        guide["status"] = "Already installed and ready to use!"
        guide["installed_files"] = [str(p) for p in installed]
        guide["usage"] = f"cutmaster_setup_log_grade(camera='{camera}')"
    else:
        guide["status"] = "Not installed yet"
        guide["install_directory"] = str(vendor_dir)

        # Provide two options: OFX CST (if supported) or LUT file
        options = []

        if entry.get("resolve_cst"):
            cst = entry["resolve_cst"]
            options.append(
                {
                    "option": "A — Use Resolve's built-in Color Space Transform (no download needed)",
                    "steps": [
                        "In the Color page, select node 5 (CST)",
                        "Open Effects panel (top-left icon)",
                        "Search for 'Color Space Transform'",
                        "Drag it onto node 5",
                        f"Set Input Color Space: {cst['input_color_space']}",
                        f"Set Input Gamma: {cst['input_gamma']}",
                        "Leave Output as Rec.709 / Gamma 2.4",
                    ],
                }
            )

        options.append(
            {
                "option": "B — Download and install the manufacturer LUT",
                "steps": entry["install_notes"].split("\n"),
                "download_page": entry.get("download_page", ""),
                "after_download": (
                    f"Run: cutmaster_install_lut_file('/path/to/your_downloaded_file.cube', '{camera}')\n"
                    f"Then: cutmaster_setup_log_grade(camera='{camera}') will apply it automatically."
                ),
            }
        )

        guide["options"] = options

    return json.dumps(guide, indent=2)


_SCAN_CAP = 500


def _scan_root(root: Path, label: str, relative_to: Path | None, absolute: bool) -> dict:
    """LUT files under ``root``: ``set_lut_path`` is what SetLUT accepts for each."""
    out: list[dict] = []
    total = 0
    if root.is_dir():
        for f in sorted(p for p in root.rglob("*") if p.suffix.lower() in LUT_EXTENSIONS):
            total += 1
            if len(out) >= _SCAN_CAP:
                continue
            rel = f.relative_to(relative_to or root).as_posix()
            out.append(
                {
                    "name": f.name,
                    "path": str(f),
                    "set_lut_path": str(f) if absolute else rel,
                    "size_kb": round(f.stat().st_size / 1024, 1),
                    "type": f.suffix.lower().lstrip("."),
                }
            )
    return {
        "label": label,
        "dir": str(root),
        "exists": root.is_dir(),
        "total": total,
        "truncated": total > len(out),
        "luts": out,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_scan_lut_folder() -> str:
    """Scan every folder Resolve's SetLUT reads and show the LUTs in each.

    Scans Resolve's master LUT folder, its ``MCP/`` staging subfolder, the
    per-user LUT folder and the CutMaster registry folder (capped at 500 per
    folder, sorted). Each LUT carries ``set_lut_path``, the exact string to give
    ``cutmaster_set_lut``: master-relative for the first two, an absolute path
    (staged on first use) for the others.
    """
    master = master_lut_dir()
    folders = []
    if master is not None:
        folders.append(_scan_root(master, "master", master, absolute=False))
        folders.append(_scan_root(master / MCP_SUBDIR, "master/MCP", master, absolute=False))
    folders.append(_scan_root(_USER_LUT_BASE, "user", None, absolute=True))
    folders.append(_scan_root(CUTMASTER_LUT_DIR, "cutmaster", None, absolute=True))
    # The master folder walk already includes MCP/; list those files once, under MCP.
    if master is not None and folders[0]["luts"]:
        mcp_prefix = f"{MCP_SUBDIR}/"
        folders[0]["luts"] = [
            e for e in folders[0]["luts"] if not e["set_lut_path"].startswith(mcp_prefix)
        ]
    return json.dumps(
        {
            "master_lut_dir": str(master) if master else None,
            "folders": folders,
            "total": sum(f["total"] for f in folders),
        },
        indent=2,
    )
