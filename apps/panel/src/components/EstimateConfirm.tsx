import { formatCost, formatTokens } from "../usageFormat";
import type { AnalyzeEstimate } from "../types";

interface Props {
    estimate: AnalyzeEstimate;
    onContinue: () => void;
    onCancel: () => void;
}

/**
 * "This sends about N frames. Continue?" (L9-E-011).
 *
 * Turning on the sensory layers sends up to 20 frames per shot-tag call. The server's estimator
 * (no model call is made to produce it) says how much before anything is sent. A preview, not a
 * gate: Continue always works, and the figures are estimates (the assumptions are listed).
 */
export default function EstimateConfirm({ estimate, onContinue, onCancel }: Props) {
    const cost = formatCost(estimate.cost_estimate);
    const layers = estimate.layers.filter(
        (l) => Number(l.frames ?? 0) > 0 || Number(l.calls ?? 0) > 0,
    );
    return (
        <div className="prompt-overlay" role="dialog" aria-label="Confirm analyze volume" onClick={onCancel}>
            <div className="prompt-modal estimate-modal" onClick={(e) => e.stopPropagation()}>
                <h2>Shot-aware analysis sends images to a model</h2>
                <p>
                    This sends about <strong>{estimate.frames.toLocaleString()} frame{estimate.frames === 1 ? "" : "s"}</strong>{" "}
                    in <strong>{estimate.calls}</strong> call{estimate.calls === 1 ? "" : "s"}
                    {" "}(about {formatTokens(estimate.tokens_estimate)}
                    {cost ? `, ${estimate.cost_complete === false ? "at least " : ""}${cost.replace(/^about /, "")}` : ""}).
                    Continue?
                </p>
                {layers.length > 0 && (
                    <ul className="estimate-layers">
                        {layers.map((l, i) => (
                            <li key={i}>
                                {String(l.name ?? "layer").replace(/_/g, " ")}: {Number(l.frames ?? 0)} frames,{" "}
                                {Number(l.calls ?? 0)} calls
                            </li>
                        ))}
                    </ul>
                )}
                {estimate.assumptions.length > 0 && (
                    <details>
                        <summary>How this was estimated</summary>
                        <ul className="muted">
                            {estimate.assumptions.map((a, i) => (
                                <li key={i}>{a}</li>
                            ))}
                        </ul>
                    </details>
                )}
                <div className="row" style={{ marginTop: "var(--s-3)" }}>
                    <button type="button" onClick={onContinue} data-hotkey="primary">
                        Continue
                    </button>
                    <button type="button" className="secondary" onClick={onCancel}>
                        Cancel
                    </button>
                </div>
            </div>
        </div>
    );
}
