import type { UsageTotals } from "./types";

/** 12345 -> "12.3k tokens"; 0 -> "0 tokens". */
export function formatTokens(n: number): string {
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M tokens`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k tokens`;
    return `${n} tokens`;
}

/** An estimate, never a bill: "about $0.04", or "<$0.01". `null` (nothing priced) shows nothing. */
export function formatCost(cost: number | null): string | null {
    if (cost === null || cost === undefined) return null;
    if (cost > 0 && cost < 0.01) return "about <$0.01";
    return `about $${cost.toFixed(2)}`;
}

/** "12.3k tokens, about $0.04"; the cost part is left out when no call was priced. */
export function usageLine(u: UsageTotals): string {
    const parts = [formatTokens(u.input_tokens + u.output_tokens)];
    if (u.frames > 0) parts.push(`${u.frames} frame${u.frames === 1 ? "" : "s"}`);
    const cost = formatCost(u.cost_estimate);
    if (cost) parts.push(cost);
    return parts.join(", ");
}
