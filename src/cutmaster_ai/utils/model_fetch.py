"""``cutmaster-ai models fetch <id>``: download one register model's weights, on purpose.

A model tool never downloads inside a call that has a client timeout (MCP clients give up at 60
s, and a slow host takes minutes), and a model that is not a Hugging Face repository has no cache
of its own. This module is the explicit step: the user runs the command once, sees progress, and
the file is checked against the hash the register pins before it is kept.

Two kinds of row can be fetched (``utils.model_register``):

* ``url`` and ``sha256``: one file from a host that is not Hugging Face (Beat This! is on the
  authors' university server). The bytes stream into a temporary file next to the destination,
  the SHA-256 is computed on the way, and the file is renamed into place only when it matches.
  A mismatch deletes the partial file and refuses. The file lands in
  ``<model cache>/<model id>/<file name>`` (``weights_path``).
* ``repo``: a Hugging Face repository at the row's pinned ``revision`` (the whole snapshot, into
  the Hugging Face cache or ``CUTMASTER_MODEL_CACHE``). A row with no pinned revision is fetched
  from the default branch, and the result says it is not pinned.

Nothing here runs inside a tool call: the tools only look for the file (``weights_path``,
``is_fetched``) and tell the user to run the command when it is missing.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

from ..errors import InvalidAddress, ResolveError
from . import machine, model_register

__all__ = [
    "ModelFetchError",
    "is_downloaded",
    "gated_help",
    "is_gate_error",
    "scrub_secrets",
    "fetch",
    "fetch_command",
    "fetchable",
    "file_sha256",
    "is_fetched",
    "main",
    "weights_path",
]

CHUNK = 1 << 20
TIMEOUT_S = 60

Progress = Callable[[int, int | None], None]


class ModelFetchError(ResolveError):
    """A model download failed or its file did not match the pinned hash."""

    code = "MODEL_FETCH_FAILED"
    category = "not_applied"
    retryable = True


def fetch_command(model_id: str) -> str:
    """The command a user runs to download ``model_id``."""
    return f"cutmaster-ai models fetch {model_id}"


_SAFE_NAME = re.compile(r"[\w.-]+\Z")


def _safe_name(value: str, what: str) -> str:
    """``value`` when it is a plain file name (letters, digits, ``_``, ``.``, ``-``, not ``.`` or ``..``)."""
    if not _SAFE_NAME.match(value) or value in (".", ".."):
        raise InvalidAddress(
            f"{what} {value!r} is not a plain file name, so it is not used as a path"
        )
    return value


def weights_path(spec: model_register.ModelSpec) -> Path | None:
    """Where a ``url`` row's file lives (``<model cache>/<id>/<file name>``); None for other rows.

    The model id and the file name from the URL must be plain names: nothing from a register row or
    a redirect can climb out of the cache folder.
    """
    if not spec.url:
        return None
    name = os.path.basename(urlparse(spec.url).path) or "weights.bin"
    return (
        Path(machine.model_cache_dir())
        / _safe_name(spec.id, "model id")
        / _safe_name(name, "file name")
    )


def is_fetched(spec: model_register.ModelSpec) -> bool:
    """True when a ``url`` row's file is on disk (its hash is checked when it is fetched and loaded)."""
    path = weights_path(spec)
    return bool(path and path.is_file())


def fetchable() -> list[model_register.ModelSpec]:
    """Every register row the command can download (a ``url`` or a Hugging Face ``repo``)."""
    return [m for m in model_register.MODELS if m.url or m.repo]


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# One file from a URL
# ---------------------------------------------------------------------------


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Follow at most five redirects, only to https, and never carry credentials to another host."""

    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != "https":
            raise ModelFetchError(
                f"the host redirected to {_clean(newurl)}, which is not https; refused",
                retryable=False,
            )
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlparse(newurl).netloc != urlparse(req.full_url).netloc:
            for header in ("Authorization", "Cookie"):
                new.remove_header(header)
        return new


_OPENER = urllib.request.build_opener(_Redirects)


def _clean(text) -> str:
    """``text`` without the user info and query string of a URL (they can carry a key) or a token."""
    text = re.sub(r"(https?://)[^/\s@]*@", r"\1", str(text))
    return scrub_secrets(re.sub(r"\?[^\s'\"]*", "?[removed]", text))


def _size_limit(spec: model_register.ModelSpec) -> int:
    """Bytes past which a download is abandoned: 1.1 times the register's size, plus a megabyte."""
    return int(spec.size_gb * 1024**3 * 1.1) + (1 << 20)


def fetch_url(
    spec: model_register.ModelSpec,
    progress: Progress | None = None,
    opener: Callable | None = None,
) -> tuple[Path, bool]:
    """Download ``spec.url`` to ``weights_path(spec)``: ``(path, already_there)``.

    Streams into ``<file>.part`` while hashing and renames it over the destination only when the
    SHA-256 equals ``spec.sha256``; a mismatch deletes the partial file and raises
    ``ModelFetchError``. A transfer that stops (network, a full disk) keeps its partial file, and
    the next run resumes it with an HTTP Range request (the whole file is hashed in the end, so a
    wrong resume cannot get through; a server that answers 200 starts the file again). A download
    past 1.1 times the size in the register is abandoned. Redirects go only to https, at most five.
    A file already in place with the right hash is left alone. ``opener`` replaces the URL opener
    (tests).
    """
    dest = weights_path(spec)
    if dest is None or not spec.url or not spec.sha256:
        raise InvalidAddress(f"{spec.id} has no url and sha256 to fetch")
    if dest.is_file() and file_sha256(dest) == spec.sha256:
        return dest, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    limit = _size_limit(spec)
    where = _clean(spec.url)
    try:
        for attempt in (1, 2):
            have = part.stat().st_size if part.is_file() else 0
            if have > limit:
                part.unlink()
                have = 0
            headers = {"User-Agent": "cutmaster-ai"}
            if have:
                headers["Range"] = f"bytes={have}-"
            try:
                resp = (opener or _OPENER.open)(
                    urllib.request.Request(spec.url, None, headers), timeout=TIMEOUT_S
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and have and attempt == 1:  # the partial file is not a prefix
                    part.unlink()
                    continue
                raise
            break
        with resp:
            resumed = bool(have) and getattr(resp, "status", 200) == 206
            digest = hashlib.sha256()
            done = 0
            if resumed:
                with open(part, "rb") as old:
                    for block in iter(lambda: old.read(CHUNK), b""):
                        digest.update(block)
                        done += len(block)
            length = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
            total = (
                (int(length) + (done if resumed else 0)) if length and length.isdigit() else None
            )
            if total and total > limit:
                raise ModelFetchError(
                    f"{spec.label}: the host says the file is {total / 1e6:.0f} MB, over the "
                    f"{limit / 1e6:.0f} MB the register allows for it; refused",
                    retryable=False,
                )
            with open(part, "ab" if resumed else "wb") as out:
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    out.write(block)
                    digest.update(block)
                    done += len(block)
                    if done > limit:
                        raise ModelFetchError(
                            f"{spec.label}: the download passed {limit / 1e6:.0f} MB, 1.1 times "
                            "its expected size; it was abandoned and deleted",
                            retryable=False,
                        )
                    if progress:
                        progress(done, total)
        if total and done < total:  # the host closed the body early: keep the part for a resume
            raise ModelFetchError(
                f"{spec.label}: the download ended at {done} of {total} bytes; the part already "
                "downloaded is kept and the next run resumes it"
            )
        if digest.hexdigest() != spec.sha256:
            raise ModelFetchError(
                f"{spec.label}: the downloaded file's SHA-256 is {digest.hexdigest()[:16]}..., not "
                f"the pinned {spec.sha256[:16]}...; it was deleted. The host may have changed the "
                "file or the download was cut short: try again, and report it if it repeats",
                retryable=False,
            )
        os.chmod(part, 0o644)
        os.replace(part, dest)
    except ModelFetchError as exc:
        if not exc.retryable:  # a wrong or oversized file is no use to a resume
            with contextlib.suppress(OSError):
                part.unlink()
        raise
    except Exception as exc:  # noqa: BLE001 - network, disk and TLS errors all read the same way
        kept = part.is_file() and part.stat().st_size > 0
        raise ModelFetchError(
            f"{spec.label}: could not download {where}: {type(exc).__name__}: {_clean(exc)}"
            + ("; the part already downloaded is kept and the next run resumes it" if kept else "")
        ) from None
    finally:
        with contextlib.suppress(OSError):
            if part.is_file() and part.stat().st_size == 0:
                part.unlink()
    return dest, False


# ---------------------------------------------------------------------------
# A Hugging Face repository
# ---------------------------------------------------------------------------

_HF_TOKEN = re.compile(
    r"hf_[A-Za-z0-9]{30,}"
)  # token-shaped only: "hf_" plus 30 or more characters
_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")


def scrub_secrets(text: str) -> str:
    """``text`` with any Hugging Face token (``hf_...``) or bearer value replaced. Never log or return
    an error text that has not gone through this: a Hub error can echo the request headers."""
    return _BEARER.sub(r"\1[removed]", _HF_TOKEN.sub("hf_[removed]", str(text)))


def is_gate_error(exc: BaseException) -> bool:
    """True when ``exc`` means the Hub refused a gated or private repository (terms not accepted, or no
    login): ``GatedRepoError``, ``RepositoryNotFoundError`` (what a gated repo looks like without a
    token), or an ``OSError``/HTTP error whose text says 401, 403 or gated."""
    if {c.__name__ for c in type(exc).__mro__} & {"GatedRepoError", "RepositoryNotFoundError"}:
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return isinstance(exc, OSError) and any(w in text for w in ("401", "403", "gated"))


def gated_help(spec: model_register.ModelSpec) -> str:
    """What to do about a gated repository, in the order to do it. Names no token and reads none."""
    return (
        f"{spec.label} is a gated model: Hugging Face only serves its weights to an account that "
        f"has accepted the owner's terms. 1) Open https://huggingface.co/{spec.repo} while signed in "
        "and accept the terms. 2) Run `hf auth login` on this machine (or set HF_TOKEN), which stores "
        "your token locally; CutMaster never reads or shows it. 3) Run "
        f"`{fetch_command(spec.id)}`; it downloads about {spec.size_gb:g} GB once."
    )


def missing_files(spec: model_register.ModelSpec) -> list[str]:
    """The ``spec.required_files`` that are not in the cache at the pinned revision (disk only, no network).

    An interrupted download leaves a snapshot folder that ``snapshot_download(local_files_only=True)``
    still returns, so "downloaded" means every needed file is there. A row with no list is judged by
    ``snapshot_download`` alone (an empty result here).
    """
    if not (spec.repo and spec.required_files):
        return []
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return list(spec.required_files)
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    cache = os.path.expanduser(value) if value else None
    return [
        name
        for name in spec.required_files
        if not isinstance(
            try_to_load_from_cache(spec.repo, name, cache_dir=cache, revision=spec.revision), str
        )
    ]


def fetch_hf(spec: model_register.ModelSpec) -> tuple[str, bool]:
    """Download ``spec.repo`` at ``spec.revision``: ``(folder, already_there)``. Progress is the Hub's own."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        hint = f" (pip install 'cutmaster-ai[{spec.extra}]')" if spec.extra else ""
        raise ModelFetchError(f"{spec.label}: huggingface-hub is not installed{hint}") from exc
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    cache = os.path.expanduser(value) if value else None
    skip = list(spec.ignore_patterns) or None
    with contextlib.suppress(Exception):
        folder = snapshot_download(
            spec.repo,
            revision=spec.revision,
            cache_dir=cache,
            ignore_patterns=skip,
            local_files_only=True,
        )
        if not missing_files(spec):  # a half-finished download is not "already there"
            return folder, True
    try:
        return snapshot_download(
            spec.repo, revision=spec.revision, cache_dir=cache, ignore_patterns=skip
        ), False
    except Exception as exc:  # noqa: BLE001
        if spec.gated and is_gate_error(exc):
            raise ModelFetchError(
                gated_help(spec)
            ) from None  # no chained text: it may echo headers
        raise ModelFetchError(
            f"{spec.label}: could not download {spec.repo}: {type(exc).__name__}: "
            f"{scrub_secrets(str(exc))}"
        ) from None


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def fetch(model_id: str, progress: Progress | None = None, opener: Callable | None = None) -> dict:
    """Download one register model; the result names where it went and what was checked."""
    spec = model_register.get_model(model_id)
    if spec is None:
        raise InvalidAddress(
            f"{model_id!r} is not a model in the register; fetchable: "
            f"{', '.join(m.id for m in fetchable()) or 'none'}"
        )
    base = {
        "id": spec.id,
        "label": spec.label,
        "licence": spec.licence,
        "size_gb": spec.size_gb,
    }
    if spec.url:
        path, already = fetch_url(spec, progress, opener)
        return {
            **base,
            "source": spec.url,
            "sha256": spec.sha256,
            "verified": True,
            "destination": machine.display_path(str(path)),
            "already_downloaded": already,
        }
    if spec.repo:
        folder, already = fetch_hf(spec)
        return {
            **base,
            "source": f"https://huggingface.co/{spec.repo}",
            "revision": spec.revision,
            "pinned": spec.revision is not None,
            "destination": machine.display_path(folder),
            "already_downloaded": already,
        }
    raise InvalidAddress(
        f"{spec.label} has no weights to download ({spec.note or 'it ships inside its package'})"
    )


def _bar(stream) -> Progress:
    """A progress reporter: a one-line bar on a terminal, a line per 10 per cent otherwise."""
    state = {"last": -1, "t": 0.0}
    tty = hasattr(stream, "isatty") and stream.isatty()

    def report(done: int, total: int | None) -> None:
        now = time.monotonic()
        mb = done / 1e6
        if total:
            pct = int(100 * done / total)
            if tty and now - state["t"] > 0.2:
                stream.write(f"\r  {mb:7.1f} / {total / 1e6:.1f} MB  {pct:3d}%")
                stream.flush()
                state["t"] = now
            elif not tty and pct // 10 > state["last"] // 10:
                stream.write(f"  {mb:.1f} / {total / 1e6:.1f} MB  {pct}%\n")
                stream.flush()
            state["last"] = pct
        elif now - state["t"] > 2:
            stream.write(f"  {mb:.1f} MB\n" if not tty else f"\r  {mb:.1f} MB")
            stream.flush()
            state["t"] = now

    return report


def is_downloaded(spec: model_register.ModelSpec) -> bool | None:
    """True when the weights are on this machine, False when not, None when it cannot be told without
    the network or the Hub library. Reads the disk only."""
    if spec.url:
        return is_fetched(spec)
    if not spec.repo:
        return None
    if spec.required_files:
        return not missing_files(spec)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    try:
        snapshot_download(
            spec.repo,
            revision=spec.revision,
            cache_dir=os.path.expanduser(value) if value else None,
            ignore_patterns=list(spec.ignore_patterns) or None,
            local_files_only=True,
        )
    except Exception:  # noqa: BLE001 - not in the cache
        return False
    return True


def _listing() -> str:
    rows = []
    for m in fetchable():
        have = is_downloaded(m)
        marks = [
            "gated (accept the terms, `hf auth login`)" if m.gated else "",
            {True: "downloaded", False: "not downloaded", None: ""}[have],
        ]
        rows.append(
            f"  {m.id:<28} {m.size_gb:>5.2f} GB  {'url' if m.url else 'Hugging Face':<13}"
            + "  ".join(x for x in marks if x)
        )
    return "\n".join(["Models that can be downloaded:", *rows])


def main(argv: list[str], out=None, err=None, opener: Callable | None = None) -> int:
    """``cutmaster-ai models fetch <id> [--json]``. Exit 0 on success, 2 for a bad command, 1 on failure."""
    out, err = out or sys.stdout, err or sys.stderr
    as_json = "--json" in argv
    args = [a for a in argv if a != "--json"]
    if not args or args[0] not in ("fetch", "list"):
        err.write(
            "usage: cutmaster-ai models fetch <model-id> [--json]\n       cutmaster-ai models list\n"
        )
        return 2
    if args[0] == "list" or len(args) == 1:
        out.write(json.dumps([m.id for m in fetchable()]) + "\n" if as_json else _listing() + "\n")
        return 0 if args[0] == "list" else 2
    spec = model_register.get_model(args[1])
    try:
        if spec is not None and spec.url:
            err.write(
                f"{spec.label}: {spec.size_gb * 1000:.0f} MB from {urlparse(spec.url).netloc}"
                f" -> {machine.display_path(str(weights_path(spec)))}\n"
            )
        result = fetch(args[1], None if as_json else _bar(err), opener)
    except ResolveError as exc:
        if as_json:
            out.write(json.dumps({"error": exc.code, "message": str(exc)}) + "\n")
        else:
            err.write(f"\n{exc.code}: {exc}\n")
        return 2 if isinstance(exc, InvalidAddress) else 1
    if as_json:
        out.write(json.dumps(result) + "\n")
        return 0
    err.write("\n")
    state = "downloaded"
    if result["already_downloaded"]:  # "verified" only where a hash was checked (url rows)
        state = "already downloaded" + (" and verified" if result.get("verified") else "")
    lines = [f"{result['label']}: {state}", f"  source:      {result['source']}"]
    if result.get("sha256"):
        lines.append(f"  sha256:      {result['sha256']}  (checked)")
    if result.get("revision"):
        lines.append(f"  revision:    {result['revision']}")
    if result.get("pinned") is False:
        lines.append(
            "  note:        the register pins no revision for this model; the default branch was used"
        )
    lines += [f"  destination: {result['destination']}", f"  licence:     {result['licence']}"]
    out.write("\n".join(lines) + "\n")
    return 0
