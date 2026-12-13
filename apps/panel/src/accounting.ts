import type { ExecuteAccounting } from "./types";

/**
 * How to read an execute accounting (L9-E-001). One place decides, so the card, the history
 * list and the "built N timelines" lines never disagree about what counts as success.
 *
 *  - `verified`: the readback agreed with the plan on every count, and nothing else is off.
 *  - `disagrees`: some track's placed count differs from the planned count.
 *  - `problems`: counts agree but the readback found something else wrong (a piece in the wrong
 *    place, a gap, an overlap, the wrong length).
 *  - `unverified`: the readback could not be done. Shown as prominently as a mismatch.
 *  - `none`: an older server sent no accounting; the screen falls back to the plain line.
 */
export type AccountingKind = "none" | "verified" | "disagrees" | "problems" | "unverified";

export function accountingKind(acc: ExecuteAccounting | null | undefined): AccountingKind {
    if (!acc) return "none";
    if (acc.readback === false) return "unverified";
    const tracks = Object.values(acc.tracks ?? {});
    if (tracks.some((t) => t && t.delta !== 0)) return "disagrees";
    if (acc.verified === false) return "problems";
    if (acc.verified === true) return "verified";
    // `verified` missing: the producer did not say, so do not claim success.
    return "unverified";
}

export const ACCOUNTING_HEADLINE: Record<Exclude<AccountingKind, "none" | "verified">, string> = {
    disagrees: "PLACED COUNT DISAGREES WITH THE PLAN",
    problems: "PLACEMENT DIFFERS FROM THE PLAN",
    unverified: "PLACEMENT NOT VERIFIED",
};

/** A short suffix for a one-line list entry, or null when there is nothing to flag. */
export function accountingFlag(acc: ExecuteAccounting | null | undefined): string | null {
    const kind = accountingKind(acc);
    if (kind === "none" || kind === "verified") return null;
    return ACCOUNTING_HEADLINE[kind].toLowerCase();
}

/** `{k: v}` as `k v · k v`, for a gap or overlap row whose exact shape the producer owns. */
export function rowText(row: Record<string, unknown>): string {
    return Object.entries(row)
        .filter(([, v]) => v !== null && v !== undefined && typeof v !== "object")
        .slice(0, 5)
        .map(([k, v]) => `${k.replace(/_/g, " ")} ${String(v)}`)
        .join(" · ");
}
