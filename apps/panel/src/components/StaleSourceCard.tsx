interface Props {
    message?: string;
    busy: boolean;
    onReanalyze: () => void;
    onNewRun: () => void;
    onBuildAnyway: () => void;
    onDismiss: () => void;
}

/**
 * "The source timeline changed since analysis" (L9-E-002).
 *
 * Between Analyze and Build the editor re-cut the source timeline, so the Director's word-to-frame
 * mapping may point at different content. The server refuses (409 SOURCE_TIMELINE_CHANGED); this
 * card says so and offers the three honest ways on. "Re-analyze" starts a fresh run that keeps the
 * transcript (no new speech-to-text cost), which is right when only the cut around the speech
 * moved; if words were trimmed or re-ordered, "Start a new run" transcribes again.
 */
export default function StaleSourceCard({
    message,
    busy,
    onReanalyze,
    onNewRun,
    onBuildAnyway,
    onDismiss,
}: Props) {
    return (
        <div className="card stale-card" role="alert" data-stale="true">
            <h2>The source timeline changed since analysis</h2>
            <p>
                The plan maps words to frames on the timeline as it was when you analyzed it.
                Building now could cut different content than you reviewed.
            </p>
            {message && <p className="muted">{message}</p>}
            <div className="row">
                <button type="button" onClick={onReanalyze} disabled={busy}>
                    Re-analyze (keeps the transcript)
                </button>
                <button type="button" className="secondary" onClick={onNewRun} disabled={busy}>
                    Start a new run
                </button>
                <button type="button" className="secondary" onClick={onBuildAnyway} disabled={busy}>
                    Build anyway
                </button>
                <button type="button" className="btn-ghost" onClick={onDismiss} disabled={busy}>
                    Dismiss
                </button>
            </div>
        </div>
    );
}
