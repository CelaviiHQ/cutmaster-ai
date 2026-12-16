#!/usr/bin/env python3
"""Measure the fixed cost of being connected: what ``tools/list`` weighs on each surface.

    python scripts/measure_tool_surface.py                 # table: full, slim, search, core
    python scripts/measure_tool_surface.py --breakdown     # slim and full by wire component
    python scripts/measure_tool_surface.py --domains       # slim size per toolset
    python scripts/measure_tool_surface.py --tokens        # add real token counts where available
    python scripts/measure_tool_surface.py --check         # exit 1 when over tests/surface_budget.json
    python scripts/measure_tool_surface.py --payload DIR   # write each surface's wire JSON to DIR

Surfaces (``src/cutmaster_ai/surface.py``): ``full`` (the registered descriptions and schemas),
``slim`` (layers A and B, the default), ``search`` (core set plus the catalogue and run tools) and
``core`` (the core toolset on the slim wire, ``CUTMASTER_TOOLSETS=core``).

Tokens.  ``bytes/4`` is the repo's long-standing convention (``research/08``).  ``--tokens`` adds,
when available: ``tiktoken`` ``o200k_base`` (OpenAI's tokenizer; run it with
``uv run --with tiktoken python scripts/measure_tool_surface.py --tokens``), Gemini's token count
(when ``GEMINI_API_KEY`` is set; counting runs no model) and, when ``ANTHROPIC_API_KEY`` is set, the
count the Anthropic API reports for the same tool definitions (``messages.count_tokens``; it also runs
no model).  Only the last is Claude's tokenizer; the other two are stand-ins.

The budget is raised deliberately by editing ``tests/surface_budget.json``.  Claude Code defers MCP
tools by default, so the size matters most to clients that load every tool up front.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
BUDGET = ROOT / "tests" / "surface_budget.json"
BYTES_PER_TOKEN = 4.0  # rough, matches research/08's 165,865 bytes ~ 41.5k tokens
SURFACE_NAMES = ("full", "slim", "search", "core")


def _compact(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _wire(tools) -> list[dict]:
    return [
        t.to_mcp_tool(name=t.name).model_dump(mode="json", exclude_none=True, by_alias=True)
        for t in tools
    ]


def _registered():
    """Every enabled tool, in registered (unslimmed) form."""
    import cutmaster_ai  # noqa: F401  registers every tool
    from cutmaster_ai.config import mcp

    return asyncio.run(mcp.list_tools(run_middleware=False))


def surface_wire(tools, name: str) -> list[dict]:
    """The wire form of one named surface (``core`` is the core toolset on the slim wire)."""
    from cutmaster_ai import surface

    if name == "core":
        keep = set(surface.CORE_TOOLS) | surface.CATALOG_TOOLS
        return _wire(surface.apply_surface([t for t in tools if t.name in keep], "slim"))
    return _wire(surface.apply_surface(tools, name))


def measure(name: str = "full", tools=None) -> dict:
    wire = surface_wire(tools if tools is not None else _registered(), name)
    size = len(_compact(wire))
    return {
        "tools": len(wire),
        "bytes": size,
        "tokens": round(size / BYTES_PER_TOKEN),
        "bytes_per_tool": round(size / max(len(wire), 1)),
    }


def breakdown(wire: list[dict]) -> dict[str, int]:
    """Bytes by wire component; the remainder is JSON punctuation and key names."""
    parts = {
        "description": 0,
        "inputSchema": 0,
        "outputSchema": 0,
        "annotations": 0,
        "_meta": 0,
        "title": 0,
        "name": 0,
    }
    for t in wire:
        for key in parts:
            if key in t:
                parts[key] += len(_compact(t[key]))
    total = len(_compact(wire))
    parts["structure (keys, braces)"] = total - sum(parts.values())
    parts["total"] = total
    return parts


def real_tokens(wire: list[dict]) -> dict[str, int | str]:
    """Token counts from a real tokenizer, where one is installed or reachable."""
    out: dict[str, int | str] = {}
    text = _compact(wire).decode("utf-8")
    try:
        import tiktoken

        out["tiktoken_o200k"] = len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception as exc:  # noqa: BLE001
        out["tiktoken_o200k"] = f"unavailable ({type(exc).__name__})"
    try:  # Gemini's tokenizer through the key the package already loads; counting runs no model
        from cutmaster_ai.config import get_gemini_client

        client = get_gemini_client()
        if client is None:
            out["gemini_count_tokens"] = "not run (GEMINI_API_KEY unset)"
        else:
            model = os.environ.get("CUTMASTER_COUNT_MODEL_GEMINI", "gemini-3.1-flash-lite")
            out["gemini_count_tokens"] = client.models.count_tokens(
                model=model, contents=text
            ).total_tokens
    except Exception as exc:  # noqa: BLE001
        out["gemini_count_tokens"] = f"failed ({type(exc).__name__})"
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            api_tools = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t["inputSchema"],
                }
                for t in wire
            ]
            client = anthropic.Anthropic()
            model = os.environ.get("CUTMASTER_COUNT_MODEL", "claude-sonnet-4-5")
            res = client.messages.count_tokens(
                model=model, messages=[{"role": "user", "content": "hi"}], tools=api_tools
            )
            base = client.messages.count_tokens(
                model=model, messages=[{"role": "user", "content": "hi"}]
            )
            out["anthropic_count_tokens"] = res.input_tokens - base.input_tokens
        except Exception as exc:  # noqa: BLE001
            out["anthropic_count_tokens"] = f"failed ({type(exc).__name__}: {str(exc)[:80]})"
    else:
        out["anthropic_count_tokens"] = "not run (ANTHROPIC_API_KEY unset)"
    return out


def _print_table(rows: list[tuple[str, dict, dict | None]]) -> None:
    head = f"{'surface':<8} {'tools':>5} {'bytes':>9} {'tokens(b/4)':>12} {'B/tool':>7}"
    extra = rows and rows[0][2] is not None
    if extra:
        head += f" {'tiktoken':>9} {'gemini':>8} {'anthropic':>10}"
    print(head)
    for name, m, tok in rows:
        line = (
            f"{name:<8} {m['tools']:>5} {m['bytes']:>9} {m['tokens']:>12} {m['bytes_per_tool']:>7}"
        )
        if tok is not None:
            line += (
                f" {str(tok.get('tiktoken_o200k', '')):>9} {str(tok.get('gemini_count_tokens', '')):>8}"
                f" {str(tok.get('anthropic_count_tokens', '')):>10}"
            )
        print(line)


def main(argv: list[str]) -> int:
    tools = _registered()
    names = list(SURFACE_NAMES)
    if "--surface" in argv:
        names = [argv[argv.index("--surface") + 1]]
    want_tokens = "--tokens" in argv
    rows = []
    wires = {}
    for n in names:
        wires[n] = surface_wire(tools, n)
        m = measure(n, tools)
        rows.append((n, m, real_tokens(wires[n]) if want_tokens else None))
    _print_table(rows)

    if "--payload" in argv:
        out = Path(argv[argv.index("--payload") + 1])
        out.mkdir(parents=True, exist_ok=True)
        for n, w in wires.items():
            (out / f"{n}.json").write_bytes(_compact(w))
        print(f"wrote {', '.join(wires)} to {out}")

    if "--breakdown" in argv:
        for n in ("full", "slim"):
            w = wires.get(n) or surface_wire(tools, n)
            print(f"\n{n}: bytes by component")
            for k, v in breakdown(w).items():
                print(f"  {k:<28} {v:>9} {round(v / BYTES_PER_TOKEN):>8} tokens")

    if "--domains" in argv:
        from cutmaster_ai import surface

        print("\nslim wire per toolset (tools, bytes, tokens by bytes/4)")
        for d in surface.DOMAINS + (surface.OTHER_DOMAIN,):
            sel = [t for t in tools if surface.domain_of(t.name) == d]
            if not sel:
                continue
            size = len(_compact(_wire(surface.apply_surface(sel, "slim"))))
            print(f"  {d:<9} {len(sel):>4} {size:>9} {round(size / BYTES_PER_TOKEN):>7}")

    if "--check" not in argv:
        return 0
    budget = json.loads(BUDGET.read_text())
    over = []
    full = measure("full", tools)
    over += [
        f"full {k}: {full[k]} > budget {budget[k]}"
        for k in ("tools", "bytes")
        if k in budget and full[k] > budget[k]
    ]
    for n, limits in (budget.get("surfaces") or {}).items():
        got = measure(n, tools)
        over += [
            f"{n} {k}: {got[k]} > budget {limits[k]}"
            for k in ("tools", "bytes")
            if k in limits and got[k] > limits[k]
        ]
    if over:
        print("::error::tool surface over budget: " + "; ".join(over), file=sys.stderr)
        print(
            "Raise tests/surface_budget.json deliberately if the growth is intended.",
            file=sys.stderr,
        )
        return 1
    print(
        "within budget "
        + ", ".join(f"{n} <= {v['bytes']} B" for n, v in (budget.get("surfaces") or {}).items())
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
