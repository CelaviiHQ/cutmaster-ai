"""Which local model to use on this machine, which to avoid and why, and when remote would be better.

Pure functions over a ``utils.machine.MachineProfile`` and the ``utils.model_register`` table: no
imports of torch, no network, nothing run. ``recommend`` answers for one feature; ``models_report``
answers for all of them (``cutmaster-ai doctor`` and the ``resolve://doctor`` resource print it).

A model's verdict on a machine:

* ``avoid``: the machine has less memory than the model needs to run at all, no device it runs on,
  or cannot install the extra it needs.
* ``warn``: it fits but not comfortably: less memory than recommended, a tier below the one the
  model is recommended for, or a machine whose memory could not be read. It may run slowly or
  squeeze Resolve; the reason says how.
* ``ok``: comfortable.

The memory compared is the card's VRAM when the model would run on CUDA and RAM otherwise (Apple
unified memory is RAM). ``remote.better`` is a flag and a reason only. Remote backends are
described in ``utils.model_backend`` and do not run yet.
"""

from __future__ import annotations

from . import model_fetch
from .machine import TIERS, MachineProfile, tier_of
from .model_register import FEATURES, NO_LOCAL_DEFAULT, ModelSpec, feature_models

__all__ = ["install_command", "models_report", "recommend", "verdict_for"]

_ORDER = {"ok": 0, "warn": 1, "avoid": 2}


def _gb(value: float) -> str:
    return f"{value:g}"


def _run_device(profile: MachineProfile, model: ModelSpec) -> str | None:
    """The device the model would run on here: the machine's own if it supports it, else cpu."""
    if profile.device in model.devices:
        if (
            profile.device == "cuda"
            and model.min_vram_gb is not None
            and (profile.gpu_memory_gb or 0) < model.min_vram_gb
            and "cpu" in model.devices
        ):
            return "cpu"  # the card is too small, the CPU is not
        return profile.device
    return "cpu" if "cpu" in model.devices else None


def _memory(
    profile: MachineProfile, model: ModelSpec, device: str
) -> tuple[float, float, float, str]:
    """``(have, minimum, recommended, what)`` in GB: VRAM for a CUDA run, RAM for anything else."""
    if device == "cuda" and model.min_vram_gb is not None:
        return (
            profile.gpu_memory_gb or 0.0,
            model.min_vram_gb,
            model.rec_vram_gb or model.min_vram_gb,
            "video memory",
        )
    return profile.ram_total_gb, model.min_ram_gb, model.rec_ram_gb, "memory"


def verdict_for(profile: MachineProfile, model: ModelSpec) -> dict:
    """``{verdict, reason, device, tier}`` for one model on one machine.

    ``tier`` is the machine's tier for the device the model runs on: a model that runs on the CPU
    (BiRefNet through ONNX Runtime) is judged on RAM, whatever graphics card the machine has.
    """
    if model.extra and model.extra in profile.extras_unavailable:
        return {
            "verdict": "avoid",
            "device": None,
            "tier": profile.tier,
            "reason": f"{model.label}: {profile.extras_unavailable[model.extra]}.",
        }
    device = _run_device(profile, model)
    if device is None:
        return {
            "verdict": "avoid",
            "device": None,
            "tier": profile.tier,
            "reason": f"{model.label} needs a {'/'.join(model.devices)} device; this machine has none.",
        }
    have, least, comfortable, what = _memory(profile, model, device)
    tier = tier_of(device, have)
    if have <= 0:
        if model.negligible:  # memory decides nothing for a model of a few MB
            return {
                "verdict": "ok",
                "device": device,
                "tier": tier,
                "reason": f"{model.label} runs on any machine.",
            }
        return {
            "verdict": "warn",
            "device": device,
            "tier": tier,
            "reason": f"{model.label}: this machine's {what} could not be read, so it cannot be judged.",
        }
    peak = (
        f"peaks at about {_gb(model.peak_ram_gb)} GB of {what}"
        if model.peak_ram_gb and model.peak_ram_gb >= 1
        else f"needs about {_gb(least)} GB of {what}"
    )
    if have < least:
        verdict, reason = (
            "avoid",
            f"{model.label} {peak}; this machine has {_gb(have)} GB, under the {_gb(least)} GB it needs.",
        )
    elif have < comfortable:
        verdict, reason = (
            "warn",
            f"{model.label} {peak}; this machine has {_gb(have)} GB: allowed with a warning "
            f"({_gb(comfortable)} GB recommended, and Resolve needs memory too).",
        )
    elif _tier_fits(tier, model):
        verdict, reason = "ok", f"{model.label} fits ({_gb(have)} GB, {tier} tier)."
    else:
        verdict, reason = (
            "warn",
            f"{model.label} is recommended from the {model.min_tier} tier; this machine is {tier} "
            "for it, so expect it to be slow.",
        )
    return {"verdict": verdict, "device": device, "tier": tier, "reason": reason}


def _tier_fits(tier: str, model: ModelSpec) -> bool:
    return tier in TIERS and TIERS.index(tier) >= TIERS.index(model.min_tier)


def _speed(model: ModelSpec, device: str | None) -> dict | None:
    s = model.speed.get(device or "")
    return None if s is None else {"device": device, **vars(s)}


def _warnings(profile: MachineProfile, model: ModelSpec) -> list[str]:
    out = []
    if profile.ram_available_gb is not None and profile.ram_available_gb < model.min_ram_gb:
        out.append(
            f"only {_gb(profile.ram_available_gb)} GB of memory is free right now, under the "
            f"{_gb(model.min_ram_gb)} GB {model.label} needs: close other apps first."
        )
    if (
        model.downloads
        and profile.disk_free_gb is not None
        and profile.disk_free_gb < model.size_gb + 2
    ):
        out.append(
            f"{model.label} downloads about {_gb(model.size_gb)} GB into the model cache; "
            f"{_gb(profile.disk_free_gb)} GB is free there."
        )
    if (
        model.url
        and model.extra
        and profile.extras.get(model.extra, False)
        and not model_fetch.is_fetched(model)
    ):
        out.append(
            f"{model.label} weights are not downloaded: run {model_fetch.fetch_command(model.id)}"
        )
    if model.licence_note:
        out.append(f"{model.label} is {model.licence}: {model.licence_note}")
    elif not model.commercial_use:
        out.append(f"{model.label} is {model.licence}: not for commercial work.")
    return out


#: The extras the Claude Code plugin already pins; a rebuilt ``uvx --from`` spec keeps them.
PLUGIN_EXTRAS = ("ai", "interchange", "qc")


def install_command(extras, kind: str = "pip") -> str | None:
    """How to add ``extras`` to the installation the server runs from (``kind``: pip, uvx, uv-tool, plugin)."""
    extras = sorted(set(extras))
    if not extras:
        return None
    names = ",".join(extras)
    spec = f"cutmaster-ai[{','.join([*PLUGIN_EXTRAS, *extras])}]"
    if kind == "plugin":
        return (
            f"the Claude Code plugin's environment is locked and cannot take extras ({names}); run the "
            f"server from an environment that has them, for example `uvx --from '{spec}' cutmaster-ai` "
            "(docs/SETUP.md, Optional local models)"
        )
    if kind == "uvx":
        return f"change the uvx arguments to: --from '{spec}' cutmaster-ai"
    if kind == "uv-tool":
        return f"uv tool install --force 'cutmaster-ai[{names}]'"
    return f"pip install 'cutmaster-ai[{names}]'"


def recommend(profile: MachineProfile, feature: str) -> dict:
    """What to run for ``feature`` here: ``use`` (a model id or None), every model's verdict, and a remote flag."""
    if feature not in FEATURES:
        raise KeyError(f"unknown feature {feature!r}; one of {sorted(FEATURES)}")
    title, tool = FEATURES[feature]
    rows = []
    for model in feature_models(feature):
        v = verdict_for(profile, model)
        rows.append(
            {
                "id": model.id,
                "label": model.label,
                "default": model.default,
                "extra": model.extra,
                "installed": profile.extras.get(model.extra, False) if model.extra else True,
                "licence": model.licence,
                "commercial_use": model.commercial_use,
                "gated": model.gated,
                "choice_only": model.choice_only,
                "size_gb": model.size_gb,
                "tier_fits": _tier_fits(v["tier"], model),
                "tier_default": v["tier"] in model.tier_default,
                "negligible": model.negligible,
                "speed": _speed(model, v["device"]),
                "warnings": _warnings(profile, model) if v["verdict"] != "avoid" else [],
                **v,
            }
        )
    # The best commercial model that fits: comfortable before warned, then one that suits the
    # machine's tier (a light machine gets the small model), then the default, then the smallest.
    # A comfortable model that names this machine's tier in ``tier_default`` goes first, so a
    # stronger machine gets the bigger model; without one the rule above decides, as before.
    fits = [
        r for r in rows if r["verdict"] != "avoid" and r["commercial_use"] and not r["choice_only"]
    ]
    preferred = [r for r in fits if r["tier_default"] and r["verdict"] == "ok"]
    best = min(
        preferred or fits,
        key=lambda r: (_ORDER[r["verdict"]], not r["tier_fits"], not r["default"], r["size_gb"]),
        default=None,
    )
    # Remote runs do not exist yet, so this is only a flag: true when the best local choice is not
    # comfortable. A model too small to matter (VAD, beats) never needs one. The reason is the local
    # verdict's own, so the real cause (an extra that cannot be installed, too little memory) leads.
    default_row = next((r for r in rows if r["default"]), rows[0])
    if all(r["negligible"] for r in rows):
        remote = {"better": False, "reason": "runs on any machine."}
    elif best is None:
        remote = {"better": True, "reason": default_row["reason"]}
    elif best["verdict"] == "warn":
        remote = {"better": True, "reason": best["reason"]}
    else:
        remote = {"better": False, "reason": "it runs comfortably here."}
    return {
        "feature": feature,
        "title": title,
        "tool": tool,
        "use": best["id"] if best else None,
        "verdict": best["verdict"] if best else "avoid",
        "extra": best["extra"] if best else None,
        "models": rows,
        "remote": remote,
    }


def _speed_text(speed: dict | None) -> str | None:
    if not speed:
        return None
    return f"about {speed['value']:g} {speed['unit']}, {speed['basis']} on {speed['on']}"


def choices_report(profile: MachineProfile) -> list[dict]:
    """The models that are only ever an explicit choice or need an account to download (``choice_only``
    or ``gated``), with whether each runs here, is gated and has its weights on disk. Reads the disk
    only: ``doctor`` shows these because ``recommend`` never puts them forward."""
    rows = []
    for feature in FEATURES:
        for m in feature_models(feature):
            if not (m.choice_only or m.gated):
                continue
            v = verdict_for(profile, m)
            rows.append(
                {
                    "id": m.id,
                    "feature": feature,
                    "label": m.label,
                    "licence": m.licence,
                    "gated": m.gated,
                    "choice_only": m.choice_only,
                    "downloaded": model_fetch.is_downloaded(m),
                    "fetch": model_fetch.fetch_command(m.id) if m.downloads else None,
                    "extra": m.extra,
                    "installed": profile.extras.get(m.extra, False) if m.extra else True,
                    "verdict": v["verdict"],
                    "reason": v["reason"],
                    "size_gb": m.size_gb,
                }
            )
    return rows


def models_report(profile: MachineProfile) -> dict:
    """Every feature sorted into comfortable, with warnings and not recommended, plus the install lines.

    A machine whose memory could not be read cannot be judged: its features are listed once in
    ``unjudged`` (the models too small for memory to matter still count as comfortable).
    """
    comfortable, warned, avoided, unjudged = [], [], [], []
    for feature in FEATURES:
        if feature in NO_LOCAL_DEFAULT:  # an explicit choice, not something to install by default
            continue
        rec = recommend(profile, feature)
        chosen = next((m for m in rec["models"] if m["id"] == rec["use"]), None)
        if profile.tier == "unknown" and not all(m["negligible"] for m in rec["models"]):
            unjudged.append(feature)
            continue
        row = {
            "feature": feature,
            "title": rec["title"],
            "use": rec["use"],
            "extra": rec["extra"],
            "reason": chosen["reason"] if chosen else rec["remote"]["reason"],
            "speed": _speed_text(chosen["speed"]) if chosen else None,
            "warnings": chosen["warnings"] if chosen else [],
            "remote_better": rec["remote"]["better"],
        }
        bucket = {"ok": comfortable, "warn": warned, "avoid": avoided}[rec["verdict"]]
        bucket.append(row)
    have = {e for e, ok in profile.extras.items() if ok}

    def missing(rows: list[dict]) -> set[str]:
        return {r["extra"] for r in rows if r["extra"]} - have - set(profile.extras_unavailable)

    kind = profile.install_kind
    return {
        "tier": profile.tier,
        "extras_installed": sorted(have),
        "extras_missing": sorted(e for e, ok in profile.extras.items() if not ok),
        "extras_problems": dict(profile.extra_problems),
        "extras_unavailable": dict(profile.extras_unavailable),
        "comfortable": comfortable,
        "with_warnings": warned,
        "not_recommended": avoided,
        "unjudged": unjudged,
        "choices": choices_report(profile),
        "install": {
            "kind": kind,
            "comfortable": install_command(missing(comfortable), kind),
            "with_warnings": install_command(missing(warned) - missing(comfortable), kind),
        },
    }
