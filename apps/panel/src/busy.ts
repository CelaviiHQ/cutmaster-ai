/**
 * "Resolve is busy" state (L9-E-007).
 *
 * The panel and the MCP server drive one single-threaded scripting bridge. When the server's
 * cross-process gate is held by another caller, a route answers 503 `RESOLVE_BUSY` with the
 * holder's name. `api.ts` records that here; the banner shows it; a read route that succeeds
 * afterwards clears it. A hung Resolve (`RESOLVE_HUNG`) is shown the same way but not retried.
 */

export interface BusyState {
  code: "RESOLVE_BUSY" | "RESOLVE_HUNG";
  /** Name of the call holding the gate, when known (`cutmaster_render`, `panel:execute`). */
  holder: string | null;
  /** Epoch seconds the holder took the gate, when known. */
  since: number | null;
  message: string;
  /** True while a read route is retrying by itself. */
  retrying: boolean;
}

type Listener = () => void;

let current: BusyState | null = null;
const listeners = new Set<Listener>();

export function getBusy(): BusyState | null {
  return current;
}

export function setBusy(next: BusyState | null): void {
  current = next;
  listeners.forEach((l) => l());
}

export function subscribeBusy(l: Listener): () => void {
  listeners.add(l);
  return () => {
    listeners.delete(l);
  };
}

/** "cutmaster_render" -> "cutmaster_render"; "panel:execute" -> "the panel's execute". */
export function describeHolder(holder: string | null): string {
  if (!holder) return "another call";
  if (holder.startsWith("panel:")) return `the panel (${holder.slice(6)})`;
  return holder;
}
