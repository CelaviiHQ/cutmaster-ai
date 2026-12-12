"""DaVinci Resolve connection management and shared helpers.

Provides lazy connection with auto-launch, the ``_boilerplate()`` helper for
quick access to the core API objects, and utility functions for navigating the
media pool, finding clips, and sanitising paths.
"""

import logging
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

from .errors import (
    NoDatabaseAttached,
    ProjectNotOpen,
    ResolveLaunchStalled,
    ResolveNotRunning,
    ScriptingUnavailable,
    compare_builds,
    parse_build,
)

log = logging.getLogger("cutmaster-ai")

# ---------------------------------------------------------------------------
# Globals — populated lazily on first tool call
# ---------------------------------------------------------------------------
_resolve = None
_dvr_script = None
_module_loaded = False
_LIVE_TTL = 2.0  # seconds a successful liveness probe stays valid
_live_at = 0.0
_version_cache: str | None = None
_last_failure: Exception | None = None


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------


def _system() -> str:
    """Return normalised platform name: 'darwin', 'windows', or 'linux'."""
    return platform.system().lower()


def _resolve_module_path() -> str | None:
    """Return the Resolve scripting Modules directory for the current OS.

    Checks the ``RESOLVE_SCRIPT_API`` env-var first, then falls back to the
    standard installation path per platform.
    """
    override = os.getenv("RESOLVE_SCRIPT_API")
    if override:
        modules = os.path.join(override, "Modules")
        if os.path.isdir(modules):
            return modules
        if os.path.isdir(override):
            return override

    paths: dict[str, list[str]] = {
        "darwin": [
            "/Library/Application Support/Blackmagic Design/"
            "DaVinci Resolve/Developer/Scripting/Modules",
            os.path.expanduser(
                "~/Library/Application Support/Blackmagic Design/"
                "DaVinci Resolve/Developer/Scripting/Modules"
            ),
        ],
        "windows": [
            os.path.expandvars(
                r"%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve"
                r"\Support\Developer\Scripting\Modules"
            ),
        ],
        "linux": [
            "/opt/resolve/Developer/Scripting/Modules",
            "/opt/resolve/libs/Fusion/Developer/Scripting/Modules",
        ],
    }

    for p in paths.get(_system(), paths["linux"]):
        if os.path.isdir(p):
            return p

    return None


def _resolve_lib_path() -> str | None:
    """Return the path to fusionscript shared library."""
    libs: dict[str, list[str]] = {
        "darwin": [
            "/Applications/DaVinci Resolve/DaVinci Resolve.app/"
            "Contents/Libraries/Fusion/fusionscript.so",
        ],
        "windows": [
            os.path.expandvars(
                r"%PROGRAMFILES%\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
            ),
        ],
        "linux": [
            "/opt/resolve/libs/Fusion/fusionscript.so",
        ],
    }
    for p in libs.get(_system(), libs["linux"]):
        if os.path.isfile(p):
            return p
    return None


def _resolve_app_path() -> str | None:
    """Return the Resolve application path for auto-launch."""
    apps: dict[str, str] = {
        "darwin": "/Applications/DaVinci Resolve/DaVinci Resolve.app",
        "windows": r"C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe",
        "linux": "/opt/resolve/bin/resolve",
    }
    p = apps.get(_system())
    if p and os.path.exists(p):
        return p
    return None


# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------


def _load_module():
    """Import DaVinciResolveScript into the global ``_dvr_script``."""
    global _dvr_script, _module_loaded

    if _module_loaded:
        return

    _module_loaded = True

    mod_path = _resolve_module_path()
    if mod_path is None:
        log.error(
            "Could not find DaVinci Resolve Scripting Modules. "
            "Set RESOLVE_SCRIPT_API or install Resolve Studio."
        )
        return

    if mod_path not in sys.path:
        sys.path.insert(0, mod_path)

    # Also set env vars that Resolve's module may look for
    lib_path = _resolve_lib_path()
    if lib_path:
        os.environ.setdefault("RESOLVE_SCRIPT_LIB", lib_path)

    api_dir = os.path.dirname(mod_path)
    os.environ.setdefault("RESOLVE_SCRIPT_API", api_dir)

    try:
        import DaVinciResolveScript as dvr  # type: ignore[import-untyped]

        _dvr_script = dvr
        log.info("DaVinciResolveScript module loaded from %s", mod_path)
    except ImportError as exc:
        log.error("Cannot import DaVinciResolveScript: %s", exc)
        _dvr_script = None


# ---------------------------------------------------------------------------
# Connection management — lazy + auto-launch
# ---------------------------------------------------------------------------


def _try_connect():
    """Attempt a single connection to a running Resolve instance.

    Returns the Resolve object or ``None``.
    """
    global _resolve, _live_at, _version_cache

    _load_module()
    if _dvr_script is None:
        return None

    try:
        _resolve = _dvr_script.scriptapp("Resolve")
        if _resolve:
            try:
                name = _resolve.GetProductName()
                ver = _resolve.GetVersionString()
                _version_cache = ver if isinstance(ver, str) else None
                _live_at = time.monotonic()
                log.info("Connected to %s %s", name, ver)
            except Exception:
                log.info("Connected to DaVinci Resolve")
        return _resolve
    except Exception as exc:
        log.error("Connection error: %s", exc)
        _resolve = None
        return None


# ---------------------------------------------------------------------------
# Process state and scripting preference (L0-F-024)
# ---------------------------------------------------------------------------


class ProcessState(NamedTuple):
    """Whether a Resolve process exists.  ``None`` means 'cannot tell'."""

    running: bool | None
    headless: bool | None  # argv contains -nogui; None when argv is unreadable
    pids: tuple[int, ...] = ()


_RESOLVE_COMM_SUFFIX = "/Contents/MacOS/Resolve"


def _ps(fields: str) -> str | None:
    """Run ``ps -axww -o <fields>``; ``None`` when ps cannot run."""
    try:
        out = subprocess.run(
            ["ps", "-axww", "-o", fields],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def resolve_process_state() -> ProcessState:
    """Is a Resolve (GUI) process running?

    ``comm`` decides whether an instance exists (``pgrep -f`` also matches the
    IOXPC helper); ``args`` only decides ``-nogui`` and an unreadable argv
    gives ``headless=None``, never False.  'Cannot tell' never decays into
    'not running'.
    """
    if _system() == "windows":
        return ProcessState(None, None)
    comm = _ps("pid=,comm=")
    if comm is None:
        return ProcessState(None, None)
    pids: list[int] = []
    for line in comm.splitlines():
        parts = line.strip().split(None, 1)
        if (
            len(parts) == 2
            and parts[0].isdigit()
            and parts[1].strip().endswith(_RESOLVE_COMM_SUFFIX)
        ):
            pids.append(int(parts[0]))
    if not pids:
        return ProcessState(False, False)
    args = _ps("pid=,args=")
    headless: bool | None = None
    if args is not None:
        seen = False
        headless = False
        for line in args.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                seen = True
                if "-nogui" in parts[1].split():
                    headless = True
        if not seen:
            headless = None
    return ProcessState(True, headless, tuple(pids))


def scripting_preference() -> int | None:
    """``System.Scripting.Mode`` from Resolve's ``config.dat``, or ``None`` if unknown.

    1 means external scripting is Local.  A refusal with Mode 1 means 'quit and
    relaunch Resolve', not 'set External scripting to Local'.  Override the
    directory with ``BMD_RESOLVE_CONFIG_DIR``.
    """
    base = os.getenv("BMD_RESOLVE_CONFIG_DIR") or os.path.expanduser(
        "~/Library/Preferences/Blackmagic Design/DaVinci Resolve"
    )
    try:
        text = Path(base, "config.dat").read_text(errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "System.Scripting.Mode":
            try:
                return int(value.strip())
            except ValueError:
                return None
    return None


def _launch_detached(cmd: list[str]) -> None:
    """Start ``cmd`` with no stdio and its own session (a Resolve that inherits the
    server's pipes outlives the client and then refuses connections)."""
    try:
        from .utils.proc import launch_detached  # type: ignore[attr-defined]

        launch_detached(cmd)
        return
    except ImportError:
        pass
    subprocess.Popen(  # noqa: S603
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _launch_resolve() -> bool:
    """Launch DaVinci Resolve and poll until it responds (up to 60 s)."""
    app = _resolve_app_path()
    if not app:
        log.error("DaVinci Resolve application not found — cannot auto-launch")
        return False

    sys_name = _system()
    try:
        if sys_name == "darwin":
            _launch_detached(["open", app])
        else:
            _launch_detached([app])
    except Exception as exc:
        log.error("Failed to launch Resolve: %s", exc)
        return False

    log.info("Launched DaVinci Resolve, waiting for it to respond...")

    for i in range(30):  # 30 x 2 s = 60 s
        time.sleep(2)
        if _try_connect():
            log.info("Resolve responded after %d s", (i + 1) * 2)
            return True

    log.warning("Resolve did not respond within 60 s after launch")
    return False


def known_build_string() -> str | None:
    """The connected build string if already known.  Never connects."""
    return _version_cache if _resolve is not None else None


def _probe_live(handle) -> bool:
    """Cheap proof that ``handle`` still reaches a running Resolve."""
    global _live_at, _version_cache
    try:
        ver = handle.GetVersionString()
    except Exception:
        return False
    if not isinstance(ver, str) or not ver:
        return False
    _version_cache = ver
    _live_at = time.monotonic()
    return True


def _drop_handle() -> None:
    global _resolve, _live_at, _version_cache
    _resolve = None
    _live_at = 0.0
    _version_cache = None


def _check_database(handle) -> None:
    """Raise ``NoDatabaseAttached`` when Resolve is up but has no project library."""
    from . import compat

    try:
        pm = handle.GetProjectManager()
        if not pm:
            return
        lib = compat.current_project_library(pm)
    except Exception:
        return  # cannot tell: do not call it unhealthy
    if lib is None:
        raise NoDatabaseAttached(
            "Resolve is running but no project library (database) is attached."
        )


def _connect_failure() -> Exception:
    """Typed reason the last connect failed."""
    if _dvr_script is None:
        return ScriptingUnavailable(
            "Could not import DaVinciResolveScript (scripting module not found).",
            remediation=(
                "Install DaVinci Resolve Studio, or set RESOLVE_SCRIPT_API to its "
                "Developer/Scripting folder."
            ),
        )
    state = resolve_process_state()
    if state.running is None:
        return ScriptingUnavailable(
            "Resolve refused the scripting connection and its process state cannot be read."
        )
    if state.running:
        mode = scripting_preference()
        if mode == 1:
            return ScriptingUnavailable(
                "Resolve is running and External scripting is set to Local, but it refuses "
                "the scripting connection.",
                remediation="Quit and relaunch Resolve, then retry.",
            )
        return ScriptingUnavailable("Resolve is running but refuses the scripting connection.")
    return ResolveNotRunning("DaVinci Resolve is not running or not reachable.")


def get_resolve():
    """Return the Resolve scripting object, connecting lazily.

    * A cached handle is proved live with ``GetVersionString()`` (answer
      cached 2 s); a dead one is dropped and one reconnect is attempted.
    * With no handle: try to connect; if refused and a Resolve process exists
      do NOT launch a second one (the reason is recorded for ``_boilerplate``);
      only when no process exists is Resolve launched, detached.
    * After a fresh connect, a Resolve attached to no project library raises
      ``NoDatabaseAttached``.

    Returns ``None`` when no connection could be made; ``last_failure()`` says
    why.
    """
    global _last_failure

    if _resolve is not None:
        if time.monotonic() - _live_at < _LIVE_TTL or _probe_live(_resolve):
            return _resolve
        log.warning("Resolve handle is dead; reconnecting")
        _drop_handle()

    from . import resolve_gate

    with resolve_gate.hold("connect"):
        if _try_connect():
            _last_failure = None
            _check_database(_resolve)
            return _resolve

        state = resolve_process_state()
        if state.running is not False:
            # running, or cannot tell: never launch over it
            _last_failure = _connect_failure()
            return None

        log.info("Resolve not running, attempting auto-launch...")
        if _launch_resolve():
            _last_failure = None
            _check_database(_resolve)
            return _resolve
        _last_failure = (
            ResolveLaunchStalled("Launched Resolve but it did not answer within 60 s.")
            if _resolve_app_path()
            else ResolveNotRunning("DaVinci Resolve is not running and was not found to launch.")
        )
        return None


def last_failure() -> Exception | None:
    """The typed reason the last ``get_resolve()`` returned ``None``."""
    return _last_failure


# ---------------------------------------------------------------------------
# Boilerplate — quick access to core API objects
# ---------------------------------------------------------------------------


def _boilerplate():
    """Return ``(resolve, project, media_pool)`` or raise a typed error.

    Every tool that needs a project should call this first.  The raised
    errors (``ResolveNotRunning``, ``ScriptingUnavailable``, ``ProjectNotOpen``)
    are also ``ValueError`` so older callers keep working, and are caught by
    ``@safe_resolve_call``.
    """
    resolve = get_resolve()
    if not resolve:
        failure = last_failure()
        if isinstance(failure, ResolveNotRunning | ScriptingUnavailable):
            raise failure
        raise ResolveNotRunning("DaVinci Resolve is not running or not reachable.")

    pm = resolve.GetProjectManager()
    if not pm:
        raise ScriptingUnavailable("Could not access the Project Manager.")

    project = pm.GetCurrentProject()
    if not project:
        raise ProjectNotOpen("No project is currently open in Resolve.")

    media_pool = project.GetMediaPool()
    return resolve, project, media_pool


# ---------------------------------------------------------------------------
# Studio detection
# ---------------------------------------------------------------------------


def is_studio() -> bool:
    """Return ``True`` if the connected Resolve instance is Studio edition."""
    resolve = get_resolve()
    if not resolve:
        return False
    try:
        product = resolve.GetProductName()
        if product and "Studio" in product:
            return True
    except (AttributeError, TypeError):
        pass
    try:
        ver = resolve.GetVersionString()
        if ver and "Studio" in ver:
            return True
    except (AttributeError, TypeError):
        pass
    return False


class ResolveBuild(NamedTuple):
    """Connected build as data: ``key`` orders betas below their release."""

    version: str | None
    key: tuple
    studio: bool | None


def resolve_build() -> ResolveBuild:
    """The connected build and edition (``studio`` None when it cannot be read)."""
    resolve = get_resolve()
    version = None
    studio: bool | None = None
    if resolve:
        try:
            v = resolve.GetVersionString()
            version = v if isinstance(v, str) else None
            product = resolve.GetProductName()
            if isinstance(product, str):
                studio = "Studio" in product
        except Exception:
            pass
    return ResolveBuild(version, parse_build(version), studio)


def build_at_least(floor: str) -> bool | None:
    """True/False for 'connected build >= floor'; ``None`` when the build is unknown."""
    version = resolve_build().version
    if not version:
        return None
    return compare_builds(version, floor) >= 0


def _require_studio(feature_name: str) -> None:
    """Raise ``ValueError`` if Resolve is not the Studio edition."""
    if not is_studio():
        raise ValueError(
            f"'{feature_name}' requires DaVinci Resolve Studio. "
            f"The free edition does not support this feature."
        )


# ---------------------------------------------------------------------------
# Media pool helpers
# ---------------------------------------------------------------------------


def _collect_clips_recursive(folder) -> dict:
    """Walk the media pool depth-first, returning a flat dict mapping
    both the full filename and the stem (without extension) to the clip
    object.  This allows lookup by either form.
    """
    result: dict[str, object] = {}
    for clip in folder.GetClipList() or []:
        try:
            name = clip.GetName()
        except Exception:
            continue
        result[name] = clip
        result[Path(name).stem] = clip
    for sub in folder.GetSubFolderList() or []:
        result.update(_collect_clips_recursive(sub))
    return result


def _find_clip(folder, clip_id: str):
    """Recursively search the folder tree for a clip by unique ID."""
    for clip in folder.GetClipList() or []:
        try:
            if clip.GetUniqueId() == clip_id:
                return clip
        except Exception:
            continue
    for sub in folder.GetSubFolderList() or []:
        found = _find_clip(sub, clip_id)
        if found:
            return found
    return None


def _find_clip_by_name(media_pool, clip_name: str):
    """Find a clip in the media pool by name (stem or full filename)."""
    pool_clips = _collect_clips_recursive(media_pool.GetRootFolder())
    return pool_clips.get(clip_name) or pool_clips.get(Path(clip_name).stem)


def _find_bin(root_folder, bin_path: str):
    """Locate a media pool folder by name or ``/``-separated path.

    Supports both ``"SubFolder"`` (recursive name search) and
    ``"Master/Sub/Deep"`` (path-based navigation).
    """
    if "/" in bin_path:
        current = root_folder
        for seg in (s for s in bin_path.split("/") if s):
            found = next(
                (sub for sub in (current.GetSubFolderList() or []) if sub.GetName() == seg),
                None,
            )
            if found is None:
                return None
            current = found
        return current

    # Recursive name search
    def _search(folder):
        if folder.GetName() == bin_path:
            return folder
        for sub in folder.GetSubFolderList() or []:
            result = _search(sub)
            if result is not None:
                return result
        return None

    return _search(root_folder)


def _enumerate_bins(folder, prefix: str = "") -> list[dict]:
    """Recursively list all bins as ``{"path": ..., "clip_count": ...}``."""
    name = folder.GetName()
    path = f"{prefix}/{name}" if prefix else name
    clips = folder.GetClipList() or []
    entries: list[dict] = [{"path": path, "clip_count": len(clips)}]
    for sub in folder.GetSubFolderList() or []:
        entries.extend(_enumerate_bins(sub, path))
    return entries


def _navigate_folder(media_pool, path: str):
    """Navigate to a folder by ``/``-separated path like ``Master/Sub``.

    Returns the folder object or ``None``.
    """
    root = media_pool.GetRootFolder()
    if not path or path in ("Master", "/", ""):
        return root

    parts = path.strip("/").split("/")
    if parts and parts[0] == "Master":
        parts = parts[1:]

    current = root
    for part in parts:
        found = False
        for sub in current.GetSubFolderList() or []:
            if sub.GetName() == part:
                current = sub
                found = True
                break
        if not found:
            return None
    return current


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


_DARWIN_UNSAFE_ROOTS = ("/tmp", "/private/tmp", "/var", "/private/var")


def _is_within(path: str, root: str) -> bool:
    """``path`` is ``root`` or below it, by path components (never ``startswith``)."""
    try:
        a = os.path.abspath(path)
        r = os.path.abspath(root)
        return os.path.commonpath([a, r]) == r
    except ValueError:
        return False


def resolve_safe_dir_ex(path: str) -> tuple[str, str | None]:
    """Like ``_resolve_safe_dir`` but also returns a note when the path was redirected."""
    system_temp = tempfile.gettempdir()
    _is_sandbox = False

    sys_name = _system()
    if sys_name == "darwin":
        _is_sandbox = any(_is_within(path, root) for root in _DARWIN_UNSAFE_ROOTS)
    elif sys_name == "linux":
        _is_sandbox = _is_within(path, "/tmp") or _is_within(path, "/var/tmp")
    elif sys_name == "windows":
        _is_sandbox = _is_within(path, system_temp)

    if _is_sandbox:
        safe = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports")
        os.makedirs(safe, exist_ok=True)
        return safe, f"redirected from {path} to {safe} (Resolve cannot write to temp folders)"
    return path, None


def _resolve_safe_dir(path: str) -> str:
    """Redirect sandbox / temp paths that Resolve cannot access.

    On macOS (``/tmp``, ``/private/tmp``, ``/var``, ``/private/var``), Linux
    (``/tmp``, ``/var/tmp``) and Windows (the temp dir) the folders Resolve's
    exporters cannot reach are replaced with ``~/Documents/resolve-exports``.
    Use :func:`resolve_safe_dir_ex` to learn that a redirect happened.
    """
    return resolve_safe_dir_ex(path)[0]


def _validate_path_within(path: str, allowed_root: str) -> bool:
    """Return ``True`` if *path* resolves within *allowed_root*.

    Used to prevent path-traversal attacks on preset import/export.  Compares
    path components, so root ``/`` works and ``/RAID`` does not match ``/RAID2``.
    """
    try:
        return _is_within(os.path.realpath(path), os.path.realpath(allowed_root))
    except (ValueError, OSError):
        return False


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _ser(obj):
    """Recursively convert Resolve API objects to JSON-safe values."""
    if obj is None:
        return None
    if isinstance(obj, str | int | float | bool):
        return obj
    if isinstance(obj, dict):
        return {k: _ser(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_ser(v) for v in obj]
    return str(obj)
