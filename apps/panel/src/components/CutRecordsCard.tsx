import { useState } from "react";
import { byAttention, confidenceLabel, evidenceText, isLift, needsHuman } from "../planEvidence";
import type { CutRecord, SkippedItem, UnverifiedItem } from "../types";

const tc = (s: number): string => {
    const total = Math.max(0, s);
    const m = Math.floor(total / 60);
    return `${m}:${(total % 60).toFixed(1).padStart(4, "0")}`;
};

function ConfidenceChip({ record }: { record: CutRecord }) {
    const c = record.confidence ?? "none";
    return (
        <span className={`conf-chip conf-chip--${c}`} title={confidenceLabel(record.confidence)}>
            {record.confidence ?? "unscored"}
        </span>
    );
}

interface Props {
    records: CutRecord[];
    unverified: UnverifiedItem[];
    skipped: SkippedItem[];
}

/**
 * What the cut removes, how sure each call is, and what it did not judge (L9-E-005).
 *
 * Three honest lists: the lifts with a confidence chip and evidence on expand; "Needs a human"
 * (low confidence, or a gate that barely separated signal from noise); and "Not verified" (stages
 * that could not check something). Not analysed never shares a style with clean: it has its own
 * amber box, and an empty list says that no check was missing rather than staying silent.
 * Everything here is optional, so a run made before cut records existed shows only the notice.
 */
export default function CutRecordsCard({ records, unverified, skipped }: Props) {
    const [open, setOpen] = useState<number | null>(null);
    const lifts = records.filter(isLift).sort((a, b) => a.span[0] - b.span[0]);
    const human = records.filter(needsHuman).sort(byAttention);
    if (records.length === 0 && unverified.length === 0 && skipped.length === 0) return null;

    return (
        <div className="card cut-records">
            <h2>What this cut changes</h2>

            {unverified.length > 0 && (
                <div className="notice notice--unverified" role="alert">
                    <strong>Not verified</strong>
                    <p className="notice-lead">
                        These were not checked. That is not the same as clean.
                    </p>
                    <ul>
                        {unverified.map((u, i) => (
                            <li key={i}>
                                <strong>{u.what}</strong>: {u.why}
                            </li>
                        ))}
                    </ul>
                </div>
            )}

            {human.length > 0 && (
                <div className="notice notice--human">
                    <strong>Needs a human</strong>
                    <ul>
                        {human.map((r, i) => (
                            <li key={i}>
                                {tc(r.span[0])}: {r.kind} ({r.action}) — {r.rationale || "low confidence"}
                                {(r.evidence?.marginal as unknown) === true && " · marginal gate"}
                            </li>
                        ))}
                    </ul>
                </div>
            )}

            {lifts.length > 0 ? (
                <details className="cut-lifts">
                    <summary>
                        {lifts.length} cut{lifts.length === 1 ? "" : "s"} (
                        {lifts.reduce((n, r) => n + (r.span[1] - r.span[0]), 0).toFixed(1)} s)
                    </summary>
                    <ul className="lift-list">
                        {lifts.map((r, i) => {
                            const isOpen = open === i;
                            const ev = evidenceText(r.evidence);
                            return (
                                <li key={i}>
                                    <button
                                        type="button"
                                        className="lift-row"
                                        aria-expanded={isOpen}
                                        onClick={() => setOpen(isOpen ? null : i)}
                                    >
                                        <span className="seg-card-tc">
                                            {tc(r.span[0])} → {tc(r.span[1])}
                                        </span>
                                        <span className="lift-kind">{r.kind.replace(/_/g, " ")}</span>
                                        <ConfidenceChip record={r} />
                                        <span className="lift-why">{r.rationale}</span>
                                    </button>
                                    {isOpen && (
                                        <p className="lift-evidence muted">
                                            {ev || "No evidence recorded for this cut."}
                                        </p>
                                    )}
                                </li>
                            );
                        })}
                    </ul>
                </details>
            ) : (
                <p className="muted">No cuts were recorded for this run.</p>
            )}

            {skipped.length > 0 && (
                <details className="cut-skipped">
                    <summary>Deliberately left alone ({skipped.length})</summary>
                    <ul>
                        {skipped.map((s, i) => (
                            <li key={i}>
                                <strong>{s.what}</strong>: {s.why}
                            </li>
                        ))}
                    </ul>
                </details>
            )}
        </div>
    );
}
