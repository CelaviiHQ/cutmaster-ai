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
    ResolveHung,
    ResolveLaunchStalled,
    ResolveNotRunning,
    ResolveVersionTooOld,
    ScriptingUnavailable,
    StudioRequired,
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


_DARWIN_SUPPORT_BASES = (
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve",
    "~/Library/Application Support/Blackmagic Design/DaVinci Resolve",
)
_BUNDLE_PATTERNS = (
    "/Applications/DaVinci Resolve*/DaVinci Resolve*.app",
    "/Applications/DaVinci Resolve*.app",
)


def _running_bundle() -> str | None:
    """The ``.app`` of the Resolve process that is running, from its process path."""
    out = _ps("pid=,comm=") if _system() == "darwin" else None
    for line in (out or "").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].strip().endswith(_RESOLVE_COMM_SUFFIX):
            return parts[1].strip()[: -len(_RESOLVE_COMM_SUFFIX)]
    return None


def _darwin_bundles() -> list[str]:
    """Installed Resolve bundles, including the App Store ``DaVinci Resolve Studio.app``."""
    import glob

    found: list[str] = []
    for pattern in _BUNDLE_PATTERNS:
        for app in sorted(glob.glob(pattern)):
            if os.path.isfile(os.path.join(app, "Contents", "MacOS", "Resolve")) and (
                app not in found
            ):
                found.append(app)
    return found


def _scripting_roots() -> list[str]:
    """Candidate ``Developer/Scripting`` directories in search order."""
    system = _system()
    roots: list[str] = []
    if system == "darwin":
        for base in _DARWIN_SUPPORT_BASES:
            base = os.path.expanduser(base)
            roots += [
                os.path.join(base, "Developer", "Scripting"),
                os.path.join(base, "Support", "Developer", "Scripting"),
            ]
        bundles = _darwin_bundles()
        running = _running_bundle()
        if running and running not in bundles:
            bundles.append(running)
        for app in bundles:
            roots += [
                os.path.join(app, "Contents", "Resources", "Developer", "Scripting"),
                os.path.join(app, "Contents", "Developer", "Scripting"),
            ]
    elif system == "windows":
        base = os.path.expandvars(r"%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve")
        roots += [
            os.path.join(base, "Support", "Developer", "Scripting"),
            os.path.join(base, "Developer", "Scripting"),
        ]
    else:
        roots += [
            "/opt/resolve/Developer/Scripting",
            "/opt/resolve/libs/Fusion/Developer/Scripting",
        ]
    return roots


def _resolve_module_path() -> str | None:
    """Return the Resolve scripting Modules directory for the current OS.

    ``RESOLVE_SCRIPT_API`` wins whenever it points at something that exists and
    is never overwritten.  Otherwise the first standard layout that contains
    ``DaVinciResolveScript.py`` is used; a directory that merely exists (an
    uninstall can leave one) is only a last resort.
    """
    override = os.getenv("RESOLVE_SCRIPT_API")
    if override:
        modules = os.path.join(override, "Modules")
        if os.path.isdir(modules):
            return modules
        if os.path.isdir(override):
            return override

    candidates = [os.path.join(root, "Modules") for root in _scripting_roots()]
    for p in candidates:
        if os.path.isfile(os.path.join(p, "DaVinciResolveScript.py")):
            return p
    for p in candidates:
        if os.path.isdir(p):
            return p
    return None


def _resolve_lib_path() -> str | None:
    """Return the path to the fusionscript shared library.

    ``RESOLVE_SCRIPT_LIB`` when it is a file, then next to the module, then the
    ``Libraries/Fusion`` directory of each bundle and the platform install.
    """
    override = os.getenv("RESOLVE_SCRIPT_LIB")
    if override and os.path.isfile(override):
        return override
    system = _system()
    names = {"darwin": "fusionscript.so", "windows": "fusionscript.dll"}.get(
        system, "fusionscript.so"
    )
    candidates: list[str] = []
    module_dir = _resolve_module_path()
    if module_dir:
        candidates.append(os.path.join(module_dir, names))
    if system == "darwin":
        bundles = _darwin_bundles()
        running = _running_bundle()
        if running and running not in bundles:
            bundles.insert(0, running)
        candidates += [
            os.path.join(app, "Contents", "Libraries", "Fusion", names) for app in bundles
        ]
    elif system == "windows":
        candidates.append(
            os.path.expandvars(r"%PROGRAMFILES%\Blackmagic Design\DaVinci Resolve\fusionscript.dll")
        )
    else:
        candidates.append("/opt/resolve/libs/Fusion/fusionscript.so")
    return next((p for p in candidates if os.path.isfile(p)), None)


def _resolve_app_path() -> str | None:
    """Return the Resolve application path for auto-launch."""
    system = _system()
    if system == "darwin":
        bundles = _darwin_bundles()
        # The standard install first, then the App Store Studio build.
        bundles.sort(key=lambda a: (os.path.basename(a) != "DaVinci Resolve.app", a))
        return bundles[0] if bundles else None
    apps = {
        "windows": r"C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe",
        "linux": "/opt/resolve/bin/resolve",
    }
    p = apps.get(system)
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


_PROBE_RETRY_PAUSE = 0.3

_PROBE_SRC = (
    "import os, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "if sys.argv[2]:\n"
    "    os.environ.setdefault('RESOLVE_SCRIPT_LIB', sys.argv[2])\n"
    "os.environ.setdefault('RESOLVE_SCRIPT_API', os.path.dirname(sys.argv[1]))\n"
    "import DaVinciResolveScript as dvr\n"
    "r = dvr.scriptapp('Resolve')\n"
    "print(r.GetVersionString() if r else 'NONE')\n"
)


def probe_responsive(timeout: float = 8.0) -> dict:
    """Ask Resolve for its version from a *child process* that is killed after ``timeout``.

    A hung Resolve blocks ``scriptapp()`` and every call after it inside native code, where
    neither ``SIGALRM`` nor a Python timeout can interrupt the calling thread (measured
    2026-12-12: a deadlock in Resolve's Fusion settings sync).  Only a parent process can give
    up, so this is the one safe way to ask whether Resolve answers.

    Returns ``{"responsive": True|False|None, "hung": bool, "seconds": float, "build": str|None,
    "error": str|None}``; ``responsive`` is ``None`` when the probe could not be set up (offline
    test mode, no scripting module).  ``hung`` is True only when the child had to be killed.
    A child that gets no handle from ``scriptapp`` ("NONE") is run once more after a short pause
    (``retried`` is then True): one false negative on a day's first connection was measured.
    """
    out: dict = {"responsive": None, "hung": False, "seconds": 0.0, "build": None, "error": None}
    if os.environ.get("CUTMASTER_OFFLINE") == "1":
        out["error"] = "offline test mode"
        return out
    mod = _resolve_module_path()
    if mod is None:
        out["error"] = "the Resolve scripting modules were not found"
        return out
    from .utils.proc import safe_run

    cmd = [sys.executable, "-I", "-c", _PROBE_SRC, mod, _resolve_lib_path() or ""]
    res = safe_run(cmd, timeout)
    out["seconds"] = round(res.elapsed, 2)
    if res.timed_out:
        out.update(responsive=False, hung=True, error=f"no answer within {timeout:g} s")
        return out
    text = (res.stdout or "").strip()
    if res.returncode == 0 and text == "NONE":
        # Measured 2026-12-15: ``scriptapp`` gave no handle once, on the day's first connection,
        # then answered; 0 of 420 fresh-process probes against a warm Resolve (8 in parallel
        # included) did it again.  One short retry costs ~0.05 s and keeps ``doctor`` from
        # reporting a transient as "not responsive".  A Resolve that is not running answers
        # NONE twice and is reported as before.
        time.sleep(_PROBE_RETRY_PAUSE)
        retry = safe_run(cmd, timeout)
        out["seconds"] = round(res.elapsed + _PROBE_RETRY_PAUSE + retry.elapsed, 2)
        out["retried"] = True
        if retry.timed_out:
            out.update(responsive=False, hung=True, error=f"no answer within {timeout:g} s")
            return out
        res = retry
        text = (res.stdout or "").strip()
    if res.returncode == 0 and text and text != "NONE":
        out.update(responsive=True, build=text)
    else:
        out.update(responsive=False, error=(res.stderr or text or "no answer").strip()[-200:])
    return out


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


def _connect_probe() -> Exception | None:
    """``ResolveHung`` when a running Resolve does not answer a child-process probe, else None.

    Runs before an in-process ``scriptapp()``: against a hung Resolve that call never returns
    and nothing in this process can interrupt it.  Skipped in offline test mode, when no Resolve
    process is known to run, and when ``CUTMASTER_CONNECT_PROBE=0``.
    """
    if (
        os.environ.get("CUTMASTER_OFFLINE") == "1"
        or os.environ.get("CUTMASTER_CONNECT_PROBE") == "0"
    ):
        return None
    if resolve_process_state().running is not True:
        return None
    try:
        timeout = float(os.environ.get("CUTMASTER_PROBE_TIMEOUT", "10"))
    except ValueError:
        timeout = 10.0
    probe = probe_responsive(timeout)
    if probe["hung"]:
        return ResolveHung(
            f"Resolve is running but did not answer a scripting probe within {timeout:g} s."
        )
    return None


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


def _check_edition(handle) -> None:
    """Raise ``StudioRequired`` when the connected Resolve is conclusively the free edition.

    Python scripting is Studio-only from 21.1, and on the free edition a
    Studio-gated call returns False and raises a modal that blocks later calls,
    so say so at connect time instead.  ``IsStudio()`` (21.1+) decides when it
    answers a bool, otherwise ``GetProductName()``; any failure to read it means
    'cannot tell', never 'free'.
    """
    studio: bool | None = None
    try:
        probe = getattr(handle, "IsStudio", None)
        if callable(probe):
            answer = probe()
            studio = answer if isinstance(answer, bool) else None
        if studio is None:
            product = handle.GetProductName()
            if isinstance(product, str) and product.strip():
                studio = "Studio" in product
    except Exception:
        return
    if studio is False:
        raise StudioRequired(
            "The connected DaVinci Resolve is the free edition. Python scripting is "
            "Studio-only from 21.1, and a Studio-gated call on the free edition raises "
            "a modal dialog that blocks later calls."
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
      ``NoDatabaseAttached``, and one that is the free edition raises
      ``StudioRequired``.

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
        hung = _connect_probe()
        if hung is not None:
            _last_failure = hung
            return None
        if _try_connect():
            _last_failure = None
            _check_edition(_resolve)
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
            _check_edition(_resolve)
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
        if isinstance(failure, ResolveNotRunning | ScriptingUnavailable | ResolveHung):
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


def resolve_version() -> tuple[int, int, int] | None:
    """``(major, minor, patch)`` of the connected build; ``None`` when unknown.

    The tuple view of :func:`resolve_build`.  A beta of 21.0 is ``(21, 0, 0)``
    here; use ``resolve_build().key`` or :func:`build_at_least` when betas must
    order below their release.
    """
    build = resolve_build()
    if not build.version:
        return None
    return tuple(build.key[:3])  # type: ignore[return-value]


def _prime_constants(resolve) -> None:
    """Fetch a media pool and the current timeline so lazy constants register.

    Measured on 19.1.3.7: ``AUDIO_SYNC_*`` read None until a media pool had been
    fetched, ``SUBTITLE_*``, ``AUTO_CAPTION_*`` and ``EXPORT_*`` until a timeline
    had been fetched.  Reads only; any failure leaves the constant missing.
    """
    try:
        project = resolve.GetProjectManager().GetCurrentProject()
        if project:
            project.GetMediaPool()
            project.GetCurrentTimeline()
    except Exception:
        pass


def api_constant(resolve, name: str, prime=None):
    """Read the constant ``name`` from the live ``resolve`` handle.

    Missing is ``None`` (compared with ``is None``: ``EXPORT_AAF`` and
    ``COMPOSITE_NORMAL`` are a genuine, falsy ``0.0``).  A missing constant is
    read again after priming (``prime`` is a callable taking the handle; the
    default fetches the media pool and current timeline).  Never read through a
    module-level handle: a stale or ``None`` handle degrades values to bare
    strings that the API then silently rejects.  Returns Resolve's raw value
    (floats).  A name still absent raises ``ResolveVersionTooOld`` rather than
    letting ``None`` flow into a call.
    """
    if resolve is None:
        raise ResolveNotRunning(f"cannot read constant {name}: no Resolve handle")
    value = getattr(resolve, name, None)
    if value is None:
        (prime or _prime_constants)(resolve)
        value = getattr(resolve, name, None)
    if value is None:
        build = known_build_string()
        raise ResolveVersionTooOld(
            f"Resolve constant {name} is not exposed on this Resolve build"
            + (f" ({build})" if build else "")
            + ".",
            build=build,
        )
    return value


def _constant_key(word) -> str:
    return str(word).strip().lower().replace(" ", "_").replace("-", "_")


def named_constant(resolve, table: dict[str, str], word, what: str = "value"):
    """The live constant that ``word`` names in ``table`` (see ``constants.*_NAMES``).

    ``word`` is case-insensitive and spaces or hyphens count as underscores.
    An unknown word raises ``ValueError`` listing the accepted ones; a constant
    this build lacks raises ``ResolveVersionTooOld`` (via :func:`api_constant`).
    """
    name = table.get(_constant_key(word))
    if name is None:
        raise ValueError(f"Invalid {what} {word!r}. Valid: {', '.join(sorted(table))}")
    return api_constant(resolve, name)


def export_spec(resolve, key: str) -> tuple:
    """``(type, subtype)`` for ``Timeline.Export`` from ``constants.EXPORT_SPECS``.

    ``subtype`` is ``None`` when the format has none.  A name absent on this
    build raises ``ResolveVersionTooOld``; ``EXPORT_AAF`` is a genuine ``0.0``.
    """
    from .constants import EXPORT_SPECS

    spec = EXPORT_SPECS.get(str(key).strip().upper())
    if spec is None:
        raise ValueError(f"Invalid export type {key!r}. Valid: {', '.join(EXPORT_SPECS)}")
    type_name, subtype_name = spec
    return (
        api_constant(resolve, type_name),
        None if subtype_name is None else api_constant(resolve, subtype_name),
    )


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


class _RootOnly:
    """Adapter so the folder-based helpers can use ``addressing`` (which takes a pool)."""

    def __init__(self, root):
        self._root = root

    def GetRootFolder(self):  # noqa: N802 - Resolve spelling
        return self._root


def _clip_label(bin_path: str, clip) -> str:
    try:
        return f"{clip.GetName()} (id {clip.GetUniqueId()}, bin {bin_path})"
    except Exception:
        return f"<unreadable clip in {bin_path}>"


def _collect_clips_recursive(folder) -> dict:
    """Flat dict mapping both the full filename and the stem to the clip.

    A full filename always beats a stem and the first clip wins; a name that
    two clips share is logged with both ids instead of silently overwriting
    (``A001.mov`` and ``A001.wav`` share the stem ``A001``).
    """
    from .addressing import walk_clips

    result: dict[str, object] = {}
    owners: dict[str, str] = {}
    stems: list[tuple[str, str, object]] = []
    for bin_path, clip in walk_clips(folder):
        try:
            name = clip.GetName()
        except Exception:
            continue
        label = _clip_label(bin_path, clip)
        if name in result:
            log.warning(
                "clip name %r is not unique: using %s, ignoring %s", name, owners[name], label
            )
            continue
        result[name] = clip
        owners[name] = label
        stems.append((Path(name).stem, label, clip))
    stem_owner: dict[str, str] = {}
    for stem, label, clip in stems:
        if stem in stem_owner:
            log.warning(
                "clip stem %r is ambiguous: using %s, ignoring %s", stem, stem_owner[stem], label
            )
        elif stem not in result:  # a full filename always beats a stem
            result[stem] = clip
            stem_owner[stem] = label
    return result


def _find_clip(folder, clip_id: str):
    """Search the folder tree for a clip by unique ID."""
    from .addressing import walk_clips

    for _bin, clip in walk_clips(folder):
        try:
            if clip.GetUniqueId() == clip_id:
                return clip
        except Exception:
            continue
    return None


def _find_clip_by_name(media_pool, clip_name: str):
    """Find a clip in the media pool by name (stem or full filename).

    The first match wins as before; every other match is logged with its id.
    """
    from .addressing import walk_clips

    entries = []
    for bin_path, clip in walk_clips(media_pool.GetRootFolder()):
        try:
            entries.append((bin_path, clip, clip.GetName()))
        except Exception:
            continue
    for matches in (
        [e for e in entries if e[2] == clip_name],
        [e for e in entries if Path(e[2]).stem == clip_name],
        [e for e in entries if Path(e[2]).stem == Path(clip_name).stem],
    ):
        if matches:
            if len(matches) > 1:
                log.warning(
                    "clip name %r matches %d clips: using %s; also %s; address by id",
                    clip_name,
                    len(matches),
                    _clip_label(matches[0][0], matches[0][1]),
                    "; ".join(_clip_label(b, c) for b, c, _ in matches[1:]),
                )
            return matches[0][1]
    return None


def _find_bin(root_folder, bin_path: str, allow_root: bool = False):
    """Locate a media pool folder by name or ``/``-separated path.

    Accepts ``"SubFolder"`` (name search), ``"Footage/Day1"`` and the printed
    ``"Master/Footage/Day1"`` form (the root name prefix is tolerated).  The
    bare root is refused (``None``) unless ``allow_root``.  A name shared by
    several bins returns the first in depth-first order and logs the rest.
    """
    from .addressing import resolve_bin
    from .errors import AddressNotFound, AmbiguousAddress, InvalidAddress

    pool = _RootOnly(root_folder)
    try:
        return resolve_bin(pool, bin_path, allow_root=allow_root)
    except AmbiguousAddress as exc:
        log.warning("%s; using the first", exc)
        from .addressing import enumerate_bins

        return next((f for path, f in enumerate_bins(pool) if path in exc.candidates), None)
    except (AddressNotFound, InvalidAddress):
        return None


def _enumerate_bins(folder, prefix: str = "") -> list[dict]:
    """Every bin under ``folder`` as ``{"path": ..., "clip_count": ...}``."""
    from .addressing import enumerate_bins

    entries: list[dict] = []
    for path, bin_folder in enumerate_bins(_RootOnly(folder)):
        entries.append(
            {
                "path": f"{prefix}/{path}" if prefix else path,
                "clip_count": len(bin_folder.GetClipList() or []),
            }
        )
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
    """Like ``_resolve_safe_dir`` but also returns a note when the path was redirected.

    The redirect is a precaution: on 21.2.1.7 (L0-F-025 V3) ``Timeline.Export`` (EDL, FCP7 XML,
    OTIO, AAF, DRT), ``ExportProject``, ``ExportMetadata`` and ``ExportCurrentFrameAsStill``
    all wrote to ``/tmp`` and the files were there, so the failure the research reported was
    not reproduced for them.  A caller that was given a ``/tmp`` path now learns where the file
    went from the note.
    """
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
        safe = os.environ.get("CUTMASTER_SAFE_EXPORT_DIR") or os.path.join(
            os.path.expanduser("~"), "Documents", "resolve-exports"
        )
        os.makedirs(safe, exist_ok=True)
        return safe, (
            f"redirected from {path} to {safe} (Resolve's exporters have failed silently in temp "
            "folders on some builds)"
        )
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
