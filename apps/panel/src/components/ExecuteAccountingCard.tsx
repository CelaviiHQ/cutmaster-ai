import { useState } from "react";
import { api, errorText } from "../api";
import { ACCOUNTING_HEADLINE, accountingKind, rowText } from "../accounting";
import type { ExecuteAccounting, SampledRows } from "../types";

interface Props {
    runId: string;
    accounting: ExecuteAccounting;
    /** Resolve's own count of appended items, shown only as a footnote. */
    appended?: number;
    /** From L8: the source timeline is untouched by the build. */
    sourceUnchanged?: boolean;
}

const TRACK_LABEL: Record<string, string> = { video: "Video", audio: "Audio" };

/**
 * Planned versus placed after the cut was built (L9-E-001).
 *
 * The old line, "N segment(s) appended", is Resolve's own count and says nothing about where
 * anything landed. This card shows what the server read back from the new timeline: a per-track
 * table, gaps, overlaps and whether the counts survived a save. A disagreement and a readback
 * that could not be done are both shown as loudly as each other; neither reads as success.
 * Long lists arrive as a count plus a few rows; the full record is one click away.
 */
export default function ExecuteAccountingCard({
    runId,
    accounting,
    appended,
    sourceUnchanged,
}: Props) {
    const kind = accountingKind(accounting);
    const [full, setFull] = useState<string | null>(null);
    const [fullErr, setFullErr] = useState<string | null>(null);
    const [loadingFull, setLoadingFull] = useState(false);

    if (kind === "none") return null;

    const loadFull = async () => {
        setLoadingFull(true);
        setFullErr(null);
        try {
            const state = await api.getState(runId);
            const exec = state.execute as { accounting_full?: unknown; accounting?: unknown } | null;
            setFull(JSON.stringify(exec?.accounting_full ?? exec?.accounting ?? accounting, null, 2));
        } catch (e) {
            setFullErr(errorText(e));
        } finally {
            setLoadingFull(false);
        }
    };

    const rows: Array<{ label: string; planned: number; placed: number; delta: number }> = [];
    for (const [type, t] of Object.entries(accounting.tracks ?? {})) {
        if (!t) continue;
        const byTrack = Object.entries(t.by_track ?? {});
        if (byTrack.length === 0) {
            rows.push({ label: TRACK_LABEL[type] ?? type, planned: t.planned, placed: t.placed, delta: t.delta });
        } else {
            for (const [idx, c] of byTrack) {
                rows.push({
                    label: `${TRACK_LABEL[type] ?? type} ${idx}`,
                    planned: c.planned,
                    placed: c.placed,
                    delta: c.delta,
                });
            }
        }
    }

    const bad = kind !== "verified";
    const dur = accounting.duration;
    const notes = [...(accounting.notes ?? []), ...(accounting.warnings ?? [])];

    return (
        <div
            className={`accounting accounting--${kind}`}
            role={bad ? "alert" : "status"}
            data-accounting={kind}
        >
            {bad ? (
                <div className="accounting-banner">
                    <strong>{ACCOUNTING_HEADLINE[kind as keyof typeof ACCOUNTING_HEADLINE]}</strong>
                    <span>
                        {kind === "unverified"
                            ? " The new timeline could not be read back, so what Resolve placed is unchecked. Look at it before you rely on it."
                            : " The timeline was built, but not exactly as planned. Check the table below before you render."}
                    </span>
                </div>
            ) : (
                <p className="accounting-ok">
                    ✓ Placement verified: every planned item is on the timeline where the plan put it.
                </p>
            )}

            {rows.length > 0 && (
                <table className="accounting-table">
                    <thead>
                        <tr>
                            <th>Track</th>
                            <th>Planned</th>
                            <th>Placed</th>
                            <th>Δ</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows.map((r) => (
                            <tr key={r.label} className={r.delta !== 0 ? "is-off" : undefined}>
                                <td>{r.label}</td>
                                <td>{r.planned}</td>
                                <td>{r.placed}</td>
                                <td>{r.delta > 0 ? `+${r.delta}` : r.delta}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            )}

            {dur && (
                <p className="muted accounting-line">
                    Length: planned {dur.planned_frames} frames, placed {dur.placed_frames}
                    {dur.delta !== 0 && ` (${dur.delta > 0 ? "+" : ""}${dur.delta})`}
                    {dur.within_tolerance === false && " — outside tolerance"}
                </p>
            )}

            <Sampled label="Gaps" rows={accounting.gaps} />
            <Sampled label="Overlaps" rows={accounting.overlaps} />
            <Sampled label="Pieces that differ" rows={accounting.pieces} mismatchesOnly />
            <Sampled label="On the timeline but not in the plan" rows={accounting.unplanned} />

            {notes.length > 0 && (
                <ul className="accounting-notes">
                    {notes.map((n, i) => (
                        <li key={i}>{n}</li>
                    ))}
                </ul>
            )}

            {accounting.durable === false && (
                <p className="accounting-line accounting-line--bad">
                    Some placements were gone after the project was saved. Do not trust this timeline.
                </p>
            )}
            {accounting.durable === "not_checked" && (
                <p className="muted accounting-line">
                    Not checked after a save (the project is untitled or could not be saved).
                </p>
            )}
            {sourceUnchanged === true && (
                <p className="muted accounting-line">
                    The source timeline is untouched; the cut is on a new timeline.
                </p>
            )}
            {sourceUnchanged === false && (
                <p className="accounting-line accounting-line--bad">
                    The source timeline changed while the cut was built.
                </p>
            )}
            {typeof appended === "number" && (
                <p className="muted accounting-line">Resolve reported {appended} item(s) appended.</p>
            )}

            <div className="row" style={{ margin: 0 }}>
                <button type="button" className="link-button" onClick={loadFull} disabled={loadingFull}>
                    {loadingFull ? "Loading…" : full ? "Reload full record" : "Show full record"}
                </button>
            </div>
            {fullErr && <p className="error-box">{fullErr}</p>}
            {full && <pre className="accounting-full">{full}</pre>}
        </div>
    );
}

function Sampled({
    label,
    rows,
    mismatchesOnly,
}: {
    label: string;
    rows?: SampledRows<Record<string, unknown>>;
    mismatchesOnly?: boolean;
}) {
    if (!rows) return null;
    const shown = mismatchesOnly ? (rows.mismatches ?? []) : [...rows.head, ...rows.tail];
    const count = mismatchesOnly ? (rows.mismatched ?? shown.length) : rows.count;
    if (count === 0) return null;
    return (
        <details className="accounting-list" open={count <= 3}>
            <summary>
                {label}: {count}
            </summary>
            <ul>
                {shown.map((r, i) => (
                    <li key={i}>{rowText(r as Record<string, unknown>)}</li>
                ))}
            </ul>
            {count > shown.length && (
                <p className="muted accounting-line">…and {count - shown.length} more in the full record.</p>
            )}
        </details>
    );
}
