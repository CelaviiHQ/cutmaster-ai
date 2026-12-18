"""Where a model job runs: ``local`` now, ``runpod`` and ``replicate`` later, one job contract.

Interface only. ``local`` is the only backend that runs; ``require_backend`` is the check a tool
makes on its ``backend`` parameter before it starts a job, and any other backend is refused with a
clear not-yet-available error. Nothing here talks to a network.

The contract a remote backend meets, so a tool does not change when one is added:

* It is a job on ``utils.jobs``: the tool calls ``jobs.start_job(name, fn, ...)`` and returns the
  job id, ``cutmaster_job_status`` polls it, and ``fn`` reports through ``jobs.report_progress``.
  A remote ``fn`` polls the remote run and reports the same ``progress: {done, total}``; it ends
  ``done`` with a ``result`` or ``failed`` with an ``error``. There is no second job table.
* The ``result`` has the local result's shape: the same output files (written to the same local
  paths; a remote backend downloads them) and the same fields, plus ``backend`` and ``cost_usd``.
* Before it starts, a remote backend returns a ``RemotePlan``: the estimated cost, what will be
  uploaded (and where to, and how long the provider keeps it), and the spending cap the user set
  (``max_cost_usd``, as the Deepgram transcription has). A cost that is unknown, negative or not a
  number is refused when the plan is built. The tool shows the plan and starts only when
  ``plan.ensure_within_cap()`` passes; a run that would go over the cap is refused, never started,
  and only the user raises the cap, never the agent. Remote runs are opt-in, per call.
* ``run`` must stop the remote work when the spend reaches ``max_cost_usd`` (it does not rely on the
  estimate) and return the actual ``cost_usd`` in its result.
* ``configured()`` says whether the backend is set up (a key is present): a bool, never the value.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Protocol

from ..errors import ConfirmationRequired, InvalidAddress, ResolveError

__all__ = [
    "BACKENDS",
    "DEFAULT_BACKEND",
    "BackendUnavailable",
    "RemoteBackend",
    "RemotePlan",
    "Upload",
    "backend_status",
    "require_backend",
    "usd_text",
]

BACKENDS = ("local", "runpod", "replicate")
DEFAULT_BACKEND = "local"


class BackendUnavailable(ResolveError):
    """A backend other than ``local`` was asked for; none runs yet."""

    code = "BACKEND_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Use backend='local' (the default). RunPod and Replicate runs are not available yet; when "
        "they are, they will show what would be uploaded and the estimated cost, and need a spending cap."
    )


@dataclass(frozen=True)
class Upload:
    """One thing a remote run would send away."""

    what: str  # "frames 100-220 of A001.mov, decoded to JPEG"
    bytes: int
    destination: str  # who receives it: "Replicate", "a RunPod pod in <region>"
    retention: str  # how long they keep it: "deleted when the run ends", or "unknown"


@dataclass(frozen=True)
class RemotePlan:
    """What a remote backend must report before it starts."""

    backend: str
    model: str  # a ``utils.model_register`` id
    estimated_cost_usd: float
    max_cost_usd: float  # the cap the user set
    upload: tuple[Upload, ...] = field(default_factory=tuple)

    def __post_init__(self):
        for name in ("estimated_cost_usd", "max_cost_usd"):
            value = getattr(self, name)
            ok = isinstance(value, int | float) and not isinstance(value, bool)
            if not ok or not math.isfinite(value) or value < 0:
                raise InvalidAddress(
                    f"{name} must be a number of dollars, 0 or more, got {value!r}"
                    + (
                        " (an unknown cost is refused: a remote run needs an estimate)"
                        if value is None
                        else ""
                    )
                )

    def ensure_within_cap(self) -> None:
        if self.estimated_cost_usd > self.max_cost_usd:
            cost = usd_text(self.estimated_cost_usd)
            # The instruction is in the message: the default error format shows only the message.
            raise ConfirmationRequired(
                f"{self.backend} would cost about {cost}, over the max_cost_usd={self.max_cost_usd:g} "
                f"the user set. Do not change max_cost_usd yourself; ask the user to approve about {cost}.",
                remediation=f"ask the user to approve about {cost}",
            )

    def to_dict(self) -> dict:
        out = asdict(self)
        out["upload_bytes"] = sum(u.bytes for u in self.upload)
        return out


class RemoteBackend(Protocol):
    """What ``runpod`` and ``replicate`` will implement."""

    name: str

    def configured(self) -> bool:
        """Whether it is set up (a key is present). A bool only, never the key."""

    def plan(self, model: str, params: dict, max_cost_usd: float) -> RemotePlan:
        """Cost and upload for the run, without starting it."""

    def run(self, plan: RemotePlan, params: dict) -> dict:
        """Run it inside a job thread, reporting progress, stopping at ``plan.max_cost_usd``.

        Returns the local result's shape plus ``backend`` and the actual ``cost_usd``.
        """


#: Remote backends that exist; empty until one is built.
_REMOTE: dict[str, RemoteBackend] = {}


def backend_status() -> dict[str, dict]:
    """``{name: {runs, configured}}`` for each backend, for ``doctor`` to show. Never a key's value."""
    out = {"local": {"runs": True, "configured": True}}
    for name in BACKENDS[1:]:
        backend = _REMOTE.get(name)
        out[name] = {
            "runs": backend is not None,
            "configured": bool(backend and backend.configured()),
        }
    return out


def usd_text(amount: float) -> str:
    """Dollars for a message: ``$1.25``, or ``under $0.01`` for a few tenths of a cent."""
    return "under $0.01" if 0 < amount < 0.005 else f"${amount:.2f}"


def require_backend(backend: str = DEFAULT_BACKEND) -> str:
    """``"local"``, or an error: unknown names are invalid, remote ones are not available yet."""
    if backend is not None and not isinstance(backend, str):
        raise InvalidAddress(f"backend must be one of {list(BACKENDS)}, got {backend!r}")
    key = (backend or DEFAULT_BACKEND).strip().lower()
    if key == "local":
        return key
    if key in BACKENDS:
        raise BackendUnavailable(
            f"backend {key!r} is not available yet; only 'local' runs. Use backend='local' (the "
            "default). When RunPod and Replicate arrive they will show what would be uploaded and "
            "the estimated cost first, and need a spending cap the user sets."
        )
    raise InvalidAddress(f"backend must be one of {list(BACKENDS)}, got {backend!r}")
