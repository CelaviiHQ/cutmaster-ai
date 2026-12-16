#!/usr/bin/env python3
"""Import upstream's API-truth ledger into ours (L0-F-008).

Reads upstream's ``api_truth`` entries (a JSON list; 149 at the pinned commit) and writes
``src/cutmaster_ai/ledger/data/upstream_traps.json`` in our ``Trap`` schema. Idempotent.

Evidence mapping from the ``verified_on`` field:

* ``Withdrawn ...``                      -> UP-R, ``withdrawn: true`` (never becomes a guard)
* ``[DaVinci Resolve ]Studio <build>``    -> UP-M <build> (plain measurement statement)
* anything else non-empty (``Reported on...``, ``Narrowed on...``, ``dir() on ...``) -> UP-R
* no ``verified_on``                      -> UP-R

Offline file-format entries (DRT/AAF blobs, ``Sm2*`` objects) get ``scope: offline-format``:
stored, never wired to a guard.

    python scripts/import_upstream_traps.py --src path/to/04-upstream-api_truth.json
    python scripts/import_upstream_traps.py --src ... --upstream-checkout ~/src/upstream

With ``--upstream-checkout`` the script refuses to run unless the checkout's HEAD equals
``scripts/UPSTREAM_PIN`` (when that file exists).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "cutmaster_ai" / "ledger" / "data" / "upstream_traps.json"
PIN = ROOT / "scripts" / "UPSTREAM_PIN"

PLAIN_MEASURED = re.compile(r"^(?:DaVinci Resolve )?Studio (\d+\.\d+\.\d+(?:\.\d+)?)$")
BUILD_IN_TEXT = re.compile(r"\b(\d{2}\.\d+\.\d+(?:\.\d+)?)\b")
BARE_SYMBOL = re.compile(r"^([A-Z][A-Za-z0-9]*)\.([A-Z][A-Za-z0-9]*)$")
LEADING_SYMBOL = re.compile(r"^([A-Z][A-Za-z0-9]*\.[A-Z][A-Za-z0-9]*)\b")
OFFLINE_TAGS = {"drt"}


def evidence_for(entry: dict) -> tuple[str, str, bool]:
    """Return (evidence, build, withdrawn)."""
    verified = (entry.get("verified_on") or "").strip()
    if not verified:
        return "UP-R", "unspecified", False
    withdrawn = verified.startswith("Withdrawn")
    m = PLAIN_MEASURED.match(verified)
    if m and not withdrawn:
        return f"UP-M {m.group(1)}", m.group(1), False
    found = BUILD_IN_TEXT.search(verified)
    return "UP-R", found.group(1) if found else "unspecified", withdrawn


def convert(entry: dict) -> dict:
    symbol = entry["symbol"]
    evidence, build, withdrawn = evidence_for(entry)
    tags = list(entry.get("tags") or [])
    lead = LEADING_SYMBOL.match(symbol)
    api_symbol = lead.group(1) if lead else None
    offline = (
        bool(OFFLINE_TAGS & set(tags))
        or entry.get("object", "").startswith("Sm2")
        or "Sm2" in symbol
    )
    if BARE_SYMBOL.match(symbol) and "missing-method" in tags and entry.get("submit") == "missing":
        status = "absent"
    elif entry.get("submit") == "missing":
        status = "limitation"
    else:
        status = "behavior"
    return {
        "symbol": symbol,
        "api_symbol": api_symbol,
        "object": entry.get("object", ""),
        "reality": entry.get("reality", ""),
        "recommended": entry.get("recommended", ""),
        "evidence": evidence,
        "build": build,
        "scope": "offline-format" if offline else "api",
        "status": status,
        "guard": "doc",
        "lane_step": [],
        "tags": tags,
        "submit": entry.get("submit"),
        "withdrawn": withdrawn,
        "source": "upstream",
    }


def pinned_sha() -> str | None:
    """The ``sha:`` line of scripts/UPSTREAM_PIN, or the first token of a bare file."""
    if not PIN.exists():
        return None
    for line in PIN.read_text().splitlines():
        if line.startswith("sha:"):
            return line.split(":", 1)[1].strip()
    return PIN.read_text().split()[0]


def check_pin(checkout: Path) -> None:
    pinned = pinned_sha()
    if pinned is None:
        print("scripts/UPSTREAM_PIN not present: pin check skipped", file=sys.stderr)
        return
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=True,
    ).stdout.strip()
    if not head.startswith(pinned) and not pinned.startswith(head):
        sys.exit(f"upstream checkout {head[:12]} differs from scripts/UPSTREAM_PIN {pinned[:12]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path, help="upstream api_truth JSON list")
    ap.add_argument("--upstream-checkout", type=Path, help="verify HEAD against UPSTREAM_PIN")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.upstream_checkout:
        check_pin(args.upstream_checkout)
    entries = json.loads(args.src.read_text())
    rows = [convert(e) for e in entries]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    scopes: dict[str, int] = {}
    for r in rows:
        scopes[r["scope"]] = scopes.get(r["scope"], 0) + 1
    submit = sum(1 for e in entries if e.get("submit"))
    print(f"{len(rows)} entries imported, {submit} with submit set; per scope: {scopes}")
    print(f"withdrawn: {sum(r['withdrawn'] for r in rows)}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
