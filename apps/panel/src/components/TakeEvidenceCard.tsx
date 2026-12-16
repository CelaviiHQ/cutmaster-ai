import { pickedClips } from "../planEvidence";
import type { CutSegment, TakeEvidenceGroup, TakeScore } from "../types";

interface Props {
    groups: TakeEvidenceGroup[];
    /** The segments the plan keeps, to find which take of each group it uses. */
    segments: Array<Pick<CutSegment, "start_s" | "end_s">>;
    words: Array<{ start_time: number; end_time: number; clip_index?: number | null }>;
}

function evidenceLine(t: TakeScore): string {
    if (t.short) return "under 3 s: ranked last, not dropped";
    const parts = [
        `fluency ${Math.round(t.score)}/100`,
        `${t.fillers_per_min.toFixed(1)} fillers/min`,
        `${t.restarts} false start${t.restarts === 1 ? "" : "s"}`,
        `longest clean run ${t.longest_clean_run_s.toFixed(1)} s of ${t.duration_s.toFixed(1)} s`,
    ];
    if (t.coverage !== null && t.coverage !== undefined) {
        parts.push(`covers ${Math.round(t.coverage * 100)}% of the script`);
    }
    return parts.join(" · ");
}

/**
 * "Why this take" (L9-E-006). For each group of near-duplicate takes: which take the cut uses and
 * the fluency evidence behind each take. The evidence orders takes by how cleanly the words come
 * out; it never picks one, and the caveat that says so is the server's text, shown as sent.
 */
export default function TakeEvidenceCard({ groups, segments, words }: Props) {
    const shown = groups.filter((g) => Object.keys(g.takes ?? {}).length > 0);
    if (shown.length === 0) return null;
    return (
        <div className="card take-evidence">
            <h2>Why this take</h2>
            {shown.map((g) => {
                const picked = new Set(pickedClips(g, segments, words));
                const order = g.ranking?.length ? g.ranking : g.clip_indexes;
                return (
                    <div key={g.group} className="take-group">
                        <h3 className="take-group-title">Takes of the same line (group {g.group})</h3>
                        <ul className="take-list">
                            {order.map((ci) => {
                                const t = g.takes[String(ci)];
                                if (!t) return null;
                                const isPicked = picked.has(ci);
                                return (
                                    <li key={ci} className={isPicked ? "is-picked" : undefined}>
                                        <span className="take-name">
                                            Take {ci}
                                            {isPicked && <span className="take-badge">in the cut</span>}
                                        </span>
                                        <span className="take-evidence-line">{evidenceLine(t)}</span>
                                    </li>
                                );
                            })}
                        </ul>
                        {g.caveat && <p className="not-assessed">{g.caveat}</p>}
                    </div>
                );
            })}
        </div>
    );
}
