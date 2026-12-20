"""``cutmaster-ai doctor``: read-only diagnosis of why Resolve will not connect (L0-F-038).

``run_checks() -> list[Check]`` is the library entry (the panel's diagnostics
endpoint and the ``resolve://doctor`` resource import it); ``main(argv)`` is the
command. Nothing here connects to Resolve, launches anything, installs anything,
or prints a secret. Every environment-dependent fact goes through a ``Probes``
object so tests can fake it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import struct
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .utils import proc

__all__ = [
    "Check",
    "Probes",
    "main",
    "run_checks",
    "format_report",
    "machine_report",
    "format_machine",
    "public_checks",
]

OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"

RESOLVE_APP = "/Applications/DaVinci Resolve/DaVinci Resolve.app"
SCRIPTING_DIRS = (
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting",
    "~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting",
    "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Support/Developer/Scripting",
)
LIB_CANDIDATES = (
    RESOLVE_APP + "/Contents/Libraries/Fusion/fusionscript.so",
    "/Applications/DaVinci Resolve Studio/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so",
    "/Applications/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so",  # App Store
)
CONFIG_DAT = "~/Library/Preferences/Blackmagic Design/DaVinci Resolve/config.dat"
OPTIONAL_PACKAGES = (
    ("google.genai", "google-genai"),
    ("opentimelineio", "opentimelineio"),
    ("numpy", "numpy"),
    ("anthropic", "anthropic"),
)
API_KEYS = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
FFMPEG_FILTERS = (
    "ebur128",
    "astats",
    "silencedetect",
    "sidechaincompress",
    "alimiter",
    "amix",
    "amerge",
)

_CPU = {0x01000007: "x86_64", 0x0100000C: "arm64"}


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail | info
    detail: str
    fix: str = ""


# --------------------------------------------------------------------------
# Probes (everything environment-dependent)
# --------------------------------------------------------------------------


def macho_archs(path: str) -> list[str] | None:
    """CPU architectures in a Mach-O or fat file, or None if it is not one."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            if len(head) < 8:
                return None
            magic = struct.unpack(">I", head[:4])[0]
            if magic in (0xCAFEBABE, 0xCAFEBABF):  # fat (32/64-bit offsets), big-endian
                n = struct.unpack(">I", head[4:8])[0]
                if n > 16:
                    return None
                size = 32 if magic == 0xCAFEBABF else 20  # fat_arch_64 vs fat_arch
                archs = []
                for _ in range(n):
                    entry = fh.read(size)
                    cpu = struct.unpack(">I", entry[:4])[0]
                    archs.append(_CPU.get(cpu, hex(cpu)))
                return archs
            le = struct.unpack("<I", head[:4])[0]
            if le in (0xFEEDFACF, 0xFEEDFACE):
                cpu = struct.unpack("<I", head[4:8])[0]
                return [_CPU.get(cpu, hex(cpu))]
    except OSError:
        return None
    return None


class Probes:
    """Environment access. Subclass or monkeypatch in tests."""

    def system(self) -> str:
        return platform.system()

    def python(self) -> dict:
        return {
            "version": sys.version_info[:3],
            "machine": platform.machine(),
            "bits": 64 if sys.maxsize > 2**32 else 32,
            "executable": sys.executable,
        }

    def environ(self) -> dict:
        return dict(os.environ)

    def exists(self, path: str) -> bool:
        return os.path.exists(os.path.expanduser(path))

    def read_text(self, path: str) -> str | None:
        try:
            return Path(os.path.expanduser(path)).read_text(errors="replace")
        except OSError:
            return None

    def macho_archs(self, path: str) -> list[str] | None:
        return macho_archs(os.path.expanduser(path))

    def ps(self) -> str | None:
        r = proc.safe_run(["ps", "-axww", "-o", "pid=,comm="], timeout=10)
        return r.stdout if r.ok else None

    def ps_args(self, pid: str) -> str | None:
        r = proc.safe_run(["ps", "-ww", "-o", "args=", "-p", pid], timeout=10)
        return r.stdout.strip() if r.ok else None

    def responsive(self, timeout: float = 8.0) -> dict:
        """Child-process scripting probe (``resolve.probe_responsive``)."""
        from . import resolve

        return resolve.probe_responsive(timeout)

    def which(self, name: str) -> str | None:
        return proc.which_tool(name)

    def run(self, cmd: list[str], timeout: float = 15) -> proc.ProcResult:
        return proc.safe_run(cmd, timeout=timeout)

    def find_spec(self, module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            return False

    def pkg_version(self, dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    def requirement(self, dist: str) -> str | None:
        try:
            for req in importlib.metadata.requires("cutmaster-ai") or []:
                if re.match(rf"{re.escape(dist)}\b", req, re.I):
                    return req.split(";")[0].strip()
        except importlib.metadata.PackageNotFoundError:
            pass
        return None

    def writable_dir(self, path: str) -> bool:
        p = Path(os.path.expanduser(path))
        try:
            p.mkdir(parents=True, exist_ok=True)
            return os.access(p, os.W_OK)
        except OSError:
            return False

    def optional(self, dotted: str):
        """Import an optional sibling module; None when absent or broken."""
        try:
            return importlib.import_module(dotted)
        except Exception:
            return None

    def surface_size(self, mode: str, selected: tuple[str, ...] | None) -> dict | None:
        """Size of ``tools/list`` for a surface and toolset selection (L0-S-005); None on failure."""
        try:
            import asyncio

            from . import surface
            from .config import mcp

            tools = list(asyncio.run(mcp.list_tools(run_middleware=False)))
            keep = surface.toolset_names(selected, [t.name for t in tools])
            wire = [
                t.to_mcp_tool(name=t.name).model_dump(mode="json", exclude_none=True, by_alias=True)
                for t in surface.apply_surface([t for t in tools if t.name in keep], mode)
            ]
            size = len(json.dumps(wire, separators=(",", ":"), ensure_ascii=False).encode())
            return {"tools": len(wire), "bytes": size}
        except Exception:
            return None

    def client_configs(self) -> list[tuple[str, str, str]]:
        """(client, path, key) for the MCP client config files we know about."""
        h = Path.home()
        return [
            (
                "claude-desktop",
                str(h / "Library/Application Support/Claude/claude_desktop_config.json"),
                "mcpServers",
            ),
            ("claude-code (project)", str(Path.cwd() / ".mcp.json"), "mcpServers"),
            ("cursor", str(h / ".cursor/mcp.json"), "mcpServers"),
            ("vscode", str(Path.cwd() / ".vscode/mcp.json"), "servers"),
            ("windsurf", str(h / ".codeium/windsurf/mcp_config.json"), "mcpServers"),
        ]


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _find_lib(p: Probes, env: dict) -> str | None:
    override = env.get("RESOLVE_SCRIPT_LIB")
    for cand in ([override] if override else []) + list(LIB_CANDIDATES):
        if cand and p.exists(cand):
            return cand
    return None


def _check_python(p: Probes) -> list[Check]:
    py = p.python()
    v = ".".join(map(str, py["version"]))
    out = []
    if py["bits"] == 32:
        out.append(
            Check(
                "python bitness",
                FAIL,
                f"32-bit Python {v}",
                "Use a 64-bit Python 3.11 or 3.12; Resolve's scripting library is 64-bit only.",
            )
        )
    major_minor = tuple(py["version"][:2])
    if major_minor < (3, 11):
        out.append(
            Check("python version", FAIL, f"Python {v}", "cutmaster-ai needs Python 3.11 or newer.")
        )
    elif major_minor >= (3, 13):
        out.append(
            Check(
                "python version",
                WARN,
                f"Python {v} {py['machine']}: 3.13+ may not load Resolve's scripting library before Resolve 20.3.2",
                "Use Python 3.11 or 3.12 unless Resolve is 20.3.2 or newer (`uv venv --python 3.12`).",
            )
        )
    else:
        out.append(Check("python version", OK, f"Python {v} {py['machine']}"))
    return out


def _check_arch(p: Probes, env: dict) -> Check:
    py = p.python()
    lib = _find_lib(p, env)
    if lib is None:
        return Check(
            "scripting library",
            WARN,
            "fusionscript library not found",
            "Install DaVinci Resolve Studio, or set RESOLVE_SCRIPT_LIB to the fusionscript.so path.",
        )
    archs = p.macho_archs(lib)
    if archs is None:
        return Check("scripting library", INFO, f"{lib} (architecture not readable)")
    machine = py["machine"]
    if machine in archs:
        return Check(
            "python architecture", OK, f"{machine} interpreter; library provides {', '.join(archs)}"
        )
    return Check(
        "python architecture",
        FAIL,
        f"{machine} interpreter but the library provides only {', '.join(archs)}; the import fails without mentioning architecture",
        f"Run a {archs[0]} Python (e.g. `uv venv --python 3.12` with a matching build).",
    )


def _check_scripting_module(p: Probes, env: dict) -> list[Check]:
    out = []
    api = env.get("RESOLVE_SCRIPT_API")
    found = []
    for d in ([api] if api else []) + list(SCRIPTING_DIRS):
        if d and p.exists(os.path.join(d, "Modules", "DaVinciResolveScript.py")):
            found.append(d)
    if found:
        out.append(Check("scripting module", OK, f"DaVinciResolveScript.py under {found[0]}"))
    else:
        out.append(
            Check(
                "scripting module",
                FAIL,
                "DaVinciResolveScript.py not found under any known location",
                "Install DaVinci Resolve Studio, or set RESOLVE_SCRIPT_API to its Developer/Scripting directory.",
            )
        )
    if api and not p.exists(api):
        out.append(
            Check(
                "RESOLVE_SCRIPT_API",
                FAIL,
                f"set to {api!r}, which does not exist",
                "Unset it or point it at Developer/Scripting.",
            )
        )
    lib_env = env.get("RESOLVE_SCRIPT_LIB")
    if lib_env and not p.exists(lib_env):
        out.append(
            Check(
                "RESOLVE_SCRIPT_LIB",
                FAIL,
                f"set to {lib_env!r}, which does not exist",
                "Unset it or point it at fusionscript.so.",
            )
        )
    return out


def _scripting_mode(p: Probes) -> int | None:
    resolve = p.optional("cutmaster_ai.resolve")
    fn = getattr(resolve, "scripting_preference", None)
    if callable(fn):
        try:
            v = fn()
            return v if isinstance(v, int) else None
        except Exception:
            return None
    text = p.read_text(CONFIG_DAT)
    if text:
        m = re.search(r"System\.Scripting\.Mode\s*=\s*(\d+)", text)
        if m:
            return int(m.group(1))
    return None


def _resolve_process(p: Probes) -> tuple[Check, str | None]:
    out = p.ps()
    if out is None:
        return Check("resolve process", INFO, "cannot list processes; state unknown"), None
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].endswith("/Contents/MacOS/Resolve"):
            pid = parts[0]
            args = p.ps_args(pid) or ""
            if "-nogui" in args.split():
                head = " (headless, -nogui)"
            elif args and args != parts[1]:
                head = ""
            else:
                head = " (arguments not readable, headless state unknown)"
            return Check("resolve process", OK, f"running, pid {pid}{head}"), pid
    return Check(
        "resolve process",
        WARN,
        "DaVinci Resolve is not running",
        "Start Resolve Studio; scripting only works while it runs.",
    ), None


def _check_scripting_mode(p: Probes, running: bool) -> Check:
    mode = _scripting_mode(p)
    if mode is None:
        return Check("external scripting", INFO, "System.Scripting.Mode not readable")
    if mode == 0:
        return Check(
            "external scripting",
            FAIL,
            "System.Scripting.Mode = 0 (None)",
            "Resolve > Preferences > System > General > External scripting using: Local, then restart Resolve.",
        )
    note = "; if connections are refused, quit and relaunch Resolve" if running else ""
    return Check("external scripting", OK, f"System.Scripting.Mode = {mode}{note}")


def _check_responsive(p: Probes) -> list[Check]:
    """A running Resolve that never answers scripting is hung, not misconfigured."""
    probe = p.responsive(8.0)
    if probe.get("responsive") is None:
        return []
    if probe["responsive"]:
        return [Check("resolve answers scripting", OK, f"{probe['build']} in {probe['seconds']} s")]
    if probe.get("hung"):
        return [
            Check(
                "resolve answers scripting",
                FAIL,
                "Resolve is running but a scripting probe got no answer within 8 s (a dialog, "
                "a long export, or a deadlock inside Resolve)",
                "Dismiss any dialog and wait for a running export. If nothing changes, force-quit "
                "Resolve, relaunch it and reopen the project.",
            )
        ]
    return [
        Check(
            "resolve answers scripting",
            WARN,
            f"the probe was refused: {probe.get('error')}",
            "See the scripting mode check above.",
        )
    ]


def _check_clients(p: Probes) -> list[Check]:
    out, me = [], os.path.realpath(p.python()["executable"])
    for client, path, key in p.client_configs():
        text = p.read_text(path)
        if text is None:
            continue
        try:
            entry = (json.loads(text).get(key) or {}).get("cutmaster-ai")
        except (ValueError, AttributeError):
            out.append(Check(f"client config: {client}", WARN, f"{path} is not valid JSON"))
            continue
        if not isinstance(entry, dict):
            continue
        cmd = str(entry.get("command", ""))
        if cmd in ("python", "python3"):
            out.append(
                Check(
                    f"client config: {client}",
                    WARN,
                    f"command is bare {cmd!r}; GUI clients do not see the shell PATH",
                    "Use the absolute path to the project's .venv/bin/python.",
                )
            )
        elif cmd and os.path.isabs(cmd) and os.path.realpath(cmd) != me:
            out.append(
                Check(
                    f"client config: {client}",
                    INFO,
                    f"names {cmd}; this check is running under {me}",
                )
            )
        else:
            out.append(Check(f"client config: {client}", OK, f"{path}"))
    if not out:
        out.append(
            Check("client config", INFO, "no cutmaster-ai entry found in known MCP client configs")
        )
    return out


def _check_tools(p: Probes) -> list[Check]:
    out = []
    ff, fp = p.which("ffmpeg"), p.which("ffprobe")
    out.append(
        Check(
            "ffmpeg",
            OK if ff else WARN,
            ff or "not found (looked on PATH plus /opt/homebrew/bin, /usr/local/bin)",
            "" if ff else "brew install ffmpeg",
        )
    )
    out.append(
        Check("ffprobe", OK if fp else WARN, fp or "not found", "" if fp else "brew install ffmpeg")
    )
    if ff:
        r = p.run([ff, "-nostdin", "-hide_banner", "-filters"])
        if r.ok:
            missing = [f for f in FFMPEG_FILTERS if not re.search(rf"\s{f}\s", r.stdout)]
            out.append(
                Check(
                    "ffmpeg filters",
                    WARN if missing else OK,
                    f"missing: {', '.join(missing)}" if missing else "all audio filters present",
                    "Install a full ffmpeg build." if missing else "",
                )
            )
    luac = p.which("luac")
    out.append(Check("luac", INFO, luac or "not found (Lua syntax checks disabled)"))
    node = p.which("node")
    if node:
        r = p.run([node, "--version"])
        m = re.match(r"v(\d+)\.(\d+)", r.stdout.strip()) if r.ok else None
        if m and (int(m[1]), int(m[2])) < (20, 9):
            out.append(Check("node", INFO, f"{r.stdout.strip()}; the optional sidecar needs 20.9+"))
        else:
            out.append(Check("node", INFO, r.stdout.strip() if r.ok else "installed"))
    return out


def _check_packages(p: Probes, env: dict) -> list[Check]:
    out = []
    for module, dist in OPTIONAL_PACKAGES:
        present = p.find_spec(module.split(".")[0])
        out.append(
            Check(
                f"package {dist}",
                OK if present else INFO,
                "installed" if present else "not installed (optional)",
            )
        )
    keys = [k for k in API_KEYS if env.get(k)]
    out.append(
        Check("api keys", INFO, f"set: {', '.join(keys) if keys else 'none'}")
    )  # names only, never values
    out.append(
        Check(
            "code execution",
            INFO,
            "disabled"
            if env.get("CUTMASTER_DISABLE_CODE_EXECUTION")
            else "enabled (CUTMASTER_DISABLE_CODE_EXECUTION not set)",
        )
    )
    fm = p.pkg_version("fastmcp")
    req = p.requirement("fastmcp")
    if fm is None:
        out.append(Check("fastmcp", FAIL, "not installed", "pip install fastmcp"))
    else:
        out.append(Check("fastmcp", OK, f"{fm}" + (f" (declared {req})" if req else "")))
    prov = p.optional("cutmaster_ai.intelligence.llm")
    fn = getattr(prov, "provider_status", None)
    if callable(fn):
        try:
            out.append(Check("llm providers", INFO, json.dumps(fn(), default=str)))
        except Exception as exc:
            out.append(Check("llm providers", WARN, f"provider_status failed: {exc}"))
    return out


def _check_surface(p: Probes, env: dict) -> list[Check]:
    """Which tool surface this server presents and what it costs a client that loads every tool."""
    from . import surface

    mode = surface.surface_mode(env)
    chosen = surface.toolsets(env)
    out: list[Check] = []
    problem = surface.env_problem(env)
    if problem:
        out.append(
            Check(
                "tool surface setting",
                WARN,
                problem,
                f"Set {surface.SURFACE_ENV} to one of {', '.join(surface.SURFACES)}.",
            )
        )
    size = p.surface_size(mode, chosen)
    where = "set" if env.get(surface.SURFACE_ENV) else "default"
    sets = f"; toolsets {', '.join(chosen)}" if chosen else ""
    if size:
        out.append(
            Check(
                "tool surface",
                INFO,
                f"{mode} ({where}){sets}: {size['tools']} tools, {size['bytes']:,} bytes in tools/list "
                f"(about {round(size['bytes'] / 4000)}k tokens by bytes/4, for a client that loads every tool)",
            )
        )
    else:
        out.append(Check("tool surface", INFO, f"{mode} ({where}){sets}; size not measured"))
    if mode == "full":
        out.append(
            Check(
                "tool surface advice",
                INFO,
                "full sends every long description; slim (the default) or search is much smaller. "
                f"Unset {surface.SURFACE_ENV} for slim.",
            )
        )
    return out


def _check_runtime(p: Probes, env: dict) -> list[Check]:
    out = []
    lock_dir = os.path.dirname(
        env.get("CUTMASTER_GATE_LOCK") or "~/Library/Caches/cutmaster-ai/resolve.lock"
    )
    ok = p.writable_dir(lock_dir)
    out.append(
        Check(
            "gate lock directory",
            OK if ok else WARN,
            lock_dir,
            "" if ok else "Make it writable or set CUTMASTER_GATE_LOCK.",
        )
    )
    mcp_bundle = RESOLVE_APP + "/Contents/Applications/ResolveMCP"
    if p.exists(mcp_bundle):
        out.append(
            Check(
                "resolve built-in MCP",
                INFO,
                "Blackmagic's own ResolveMCP is bundled; File > Setup AI Assistants may register a second server",
            )
        )
    raw = env.get("CUTMASTER_DEEPGRAM_DIARIZE_MODEL")
    if raw and raw.strip():
        try:
            from .cutmaster.stt import deepgram

            deepgram.diarize_model_of(raw)
        except ValueError as exc:
            out.append(
                Check(
                    "deepgram diarize model", WARN, str(exc), "Set v1, v2 or latest, or unset it."
                )
            )
    surf = p.optional("cutmaster_ai.ledger.surface")
    out.append(
        Check(
            "surface ledger",
            INFO,
            "available" if surf else "not available in this build of the package",
        )
    )
    return out


def run_checks(probes: Probes | None = None) -> list[Check]:
    """Run every check; never raises (a failing check becomes a WARN row)."""
    p = probes or Probes()
    env = p.environ()
    checks: list[Check] = []
    if p.system() != "Darwin":
        checks.append(Check("platform", INFO, f"{p.system()}: macOS-specific checks are skipped"))
    steps: list[Callable[[], list[Check] | Check]] = [lambda: _check_python(p)]
    if p.system() == "Darwin":
        steps += [lambda: _check_arch(p, env), lambda: _check_scripting_module(p, env)]
    pid = None
    for step in steps:
        try:
            r = step()
            checks.extend(r if isinstance(r, list) else [r])
        except Exception as exc:
            checks.append(Check("doctor", WARN, f"a check crashed: {type(exc).__name__}: {exc}"))
    try:
        proc_check, pid = _resolve_process(p)
        checks.append(proc_check)
        checks.append(_check_scripting_mode(p, pid is not None))
        if pid is not None:
            checks.extend(_check_responsive(p))
        for fn in (
            lambda: _check_clients(p),
            lambda: _check_tools(p),
            lambda: _check_packages(p, env),
            lambda: _check_surface(p, env),
            lambda: _check_runtime(p, env),
        ):
            checks.extend(fn())
    except Exception as exc:
        checks.append(Check("doctor", WARN, f"a check crashed: {type(exc).__name__}: {exc}"))
    return checks


# --------------------------------------------------------------------------
# Command
# --------------------------------------------------------------------------

_MARK = {OK: "ok  ", WARN: "WARN", FAIL: "FAIL", INFO: "info"}


def _tilde(text: str) -> str:
    """``text`` with the home folder written as ``~``: a report that gets pasted carries no user name."""
    from .utils.machine import display_text

    return display_text(text)


def public_checks(checks: list[Check]) -> list[dict]:
    """The checks as JSON rows, with the home folder written as ``~``."""
    return [{**asdict(c), "detail": _tilde(c.detail), "fix": _tilde(c.fix)} for c in checks]


def format_report(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f"[{_MARK[c.status]}] {c.name}: {_tilde(c.detail)}")
        if c.fix and c.status in (WARN, FAIL):
            lines.append(f"       Fix: {_tilde(c.fix)}")
    n_fail = sum(c.status == FAIL for c in checks)
    n_warn = sum(c.status == WARN for c in checks)
    lines.append(f"\n{n_fail} failed, {n_warn} warnings, {len(checks)} checks")
    return "\n".join(lines)


def machine_report(profile=None) -> dict:
    """``{machine, models}``: this machine's profile and what it can run; ``{error}`` if it cannot be read.

    ``machine`` is ``utils.machine.MachineProfile.to_dict()``, ``models`` is
    ``utils.model_advice.models_report``. Local and offline; nothing is imported from torch.
    """
    try:
        from .utils import machine, model_advice

        profile = profile or machine.detect_profile()
        return {"machine": profile.to_dict(), "models": model_advice.models_report(profile)}
    except Exception as exc:  # noqa: BLE001 - a diagnostic never takes the command down
        return {"error": _tilde(f"{type(exc).__name__}: {exc}")}


def format_machine(report: dict) -> str:
    """The Machine and Models sections of ``cutmaster-ai doctor``."""
    if "error" in report:
        return f"\nMachine\n  could not be read: {report['error']}"
    m, models = report["machine"], report["models"]
    known = m["ram_total_gb"] > 0
    if m["device"] == "cuda":
        gpu = f"{m['gpu_name']}, {m['gpu_memory_gb']:g} GB video memory"
    elif m["device"] == "mps":
        gpu = f"Apple GPU, shares the {m['ram_total_gb']:g} GB of unified memory"
    elif m["gpu_name"]:
        gpu = f"GPU found: {m['gpu_name']}; torch is a CPU build, so it is not used"
    else:
        gpu = "none (models run on the CPU)"
    free = m["ram_available_gb"]
    lines = [
        "",
        "Machine",
        f"  tier: {m['tier']}"
        + (
            f" ({m['model_memory_gb']:g} GB of model memory)"
            if known
            else " (memory could not be read)"
        ),
        f"  system: {m['os']} {m['arch']}, {m['chip'] or 'unknown chip'}, {m['cpu_count']} cores",
        f"  device: {m['device']} ({gpu})",
        "  memory: "
        + (f"{m['ram_total_gb']:g} GB total" if known else "unknown")
        + (f", {free:g} GB free now" if free is not None else ""),
        "  disk: "
        + (f"{m['disk_free_gb']:g} GB free" if m["disk_free_gb"] is not None else "unknown")
        + f" where models are cached ({m['cache_dir']})",  # already written with ~ for the home folder
    ]
    lines += [f"  note: {n}" for n in m["notes"]]
    lines += ["", "Models"]
    have = ", ".join(models["extras_installed"]) or "none"
    lines.append(
        f"  extras installed: {have}; not installed: {', '.join(models['extras_missing']) or 'none'}"
    )
    lines += [f"  extra too old: {why}" for why in models["extras_problems"].values()]
    lines += [
        f"  extra unavailable: [{e}] {why}" for e, why in models["extras_unavailable"].items()
    ]
    if models["unjudged"]:
        lines.append(
            "  not judged, because the memory could not be read: " + ", ".join(models["unjudged"])
        )
    remote = []
    for title, key in (
        ("runs comfortably", "comfortable"),
        ("runs with a warning", "with_warnings"),
        ("not recommended", "not_recommended"),
    ):
        rows = models[key]
        if not rows:
            continue
        lines.append(f"  {title}:")
        for r in rows:
            note = "" if key == "comfortable" else f": {r['reason']}"
            speed = f" ({r['speed']})" if r["speed"] else ""
            lines.append(f"    {r['feature']} -> {r['use'] or 'none'}{speed}{note}")
            lines += [f"      ! {w}" for w in r["warnings"]]
            if key != "comfortable" and r["remote_better"]:
                remote.append(r["feature"])
    choices = models.get("choices") or []
    if choices:
        lines.append("  choices (never picked for you):")
    for c in choices:
        have = {True: "weights downloaded", False: "weights not downloaded", None: ""}[
            c["downloaded"]
        ]
        flags = ", ".join(
            x
            for x in (
                c["licence"],
                "gated: accept the terms and `hf auth login`" if c["gated"] else "",
                have,
                "" if c["installed"] else f"extra [{c['extra']}] not installed",
            )
            if x
        )
        # the unknown-tier note above already says why nothing is judged; don't repeat it per row
        verdict = "not judged" if m["tier"] == "unknown" else f"{c['verdict']}, {c['reason']}"
        lines.append(f"    {c['feature']} -> {c['id']} ({flags}): {verdict}")
        if c["fetch"] and c["downloaded"] is False:
            lines.append(f"      download: {c['fetch']} ({c['size_gb']:g} GB)")
    for key, label in (
        ("comfortable", "install"),
        ("with_warnings", "install, with the warnings above"),
    ):
        if models["install"][key]:
            lines.append(f"  {label}: {models['install'][key]}")
    if remote:
        lines.append(f"  remote runs (coming later) would suit: {', '.join(remote)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """``cutmaster-ai doctor [--json]``. Exit 1 only when a check FAILs."""
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in args):
        print(
            "usage: cutmaster-ai doctor [--json]\n\nRead-only diagnosis of the Resolve scripting setup, "
            "this machine's tier and which local models it can run."
        )
        return 0
    checks = run_checks()
    report = machine_report()
    if "--json" in args:
        print(
            json.dumps(
                {
                    "checks": public_checks(checks),
                    "ok": not any(c.status == FAIL for c in checks),
                    **report,
                },
                indent=2,
            )
        )
    else:
        print(format_report(checks))
        print(format_machine(report))
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
