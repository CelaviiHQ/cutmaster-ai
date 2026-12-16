import type { CutRecord, CutSegment, TakeEvidenceGroup } from "./types";

/** Records that take time out of the cut (the Director's picks are `keep`). */
export const isLift = (r: CutRecord): boolean => r.action === "remove" || r.action === "trim";

/** True when a record needs an editor's eye: low confidence, or a gate that barely separated signal from noise. */
export function needsHuman(r: CutRecord): boolean {
  return r.confidence === "low" || (r.evidence?.marginal as unknown) === true;
}

const CONFIDENCE_ORDER: Record<string, number> = { low: 0, medium: 1, high: 2 };

/** Low confidence first, then in time order: what to look at first. */
export function byAttention(a: CutRecord, b: CutRecord): number {
  const ca = a.confidence ? CONFIDENCE_ORDER[a.confidence] : 3;
  const cb = b.confidence ? CONFIDENCE_ORDER[b.confidence] : 3;
  return ca - cb || a.span[0] - b.span[0];
}

export function confidenceLabel(c: CutRecord["confidence"] | undefined): string {
  return c ? `${c} confidence` : "not scored";
}

/** `evidence` as short `key value` text, skipping bookkeeping keys and nested objects. */
export function evidenceText(ev: Record<string, unknown> | undefined): string {
  if (!ev) return "";
  return Object.entries(ev)
    .filter(([k, v]) => k !== "stage" && v !== null && v !== undefined)
    .map(([k, v]) => {
      const val = Array.isArray(v) ? v.map(String).join(" ") : typeof v === "object" ? "…" : String(v);
      return `${k.replace(/_/g, " ")}: ${val}`;
    })
    .join(" · ");
}

/** The Director's pick that matches a plan segment, if L8 recorded one (same span within 10 ms). */
export function recordForSegment(records: CutRecord[], seg: Pick<CutSegment, "start_s" | "end_s">) {
  return records.find(
    (r) =>
      r.kind === "director" &&
      Math.abs(r.span[0] - seg.start_s) < 0.01 &&
      Math.abs(r.span[1] - seg.end_s) < 0.01,
  );
}

/** Lifts that fall inside a plan segment: what the cut removes from within that piece. */
export function liftsInside(records: CutRecord[], seg: Pick<CutSegment, "start_s" | "end_s">) {
  return records.filter(
    (r) => isLift(r) && r.span[0] >= seg.start_s - 0.001 && r.span[1] <= seg.end_s + 0.001,
  );
}

export const hasTakeEvidence = (groups: TakeEvidenceGroup[] | undefined): boolean =>
  !!groups && groups.some((g) => Object.keys(g.takes ?? {}).length > 0);

/**
 * Which `clip_index` of a group the plan uses: the clips with a word inside a selected segment.
 * `words` are the transcript words (each carries `clip_index` on a per-clip run).
 */
export function pickedClips(
  group: TakeEvidenceGroup,
  segments: Array<Pick<CutSegment, "start_s" | "end_s">>,
  words: Array<{ start_time: number; end_time: number; clip_index?: number | null }>,
): number[] {
  const wanted = new Set(group.clip_indexes);
  const picked = new Set<number>();
  for (const w of words) {
    if (w.clip_index == null || !wanted.has(w.clip_index)) continue;
    if (segments.some((s) => w.start_time >= s.start_s - 0.001 && w.end_time <= s.end_s + 0.001)) {
      picked.add(w.clip_index);
    }
  }
  return [...picked];
}
