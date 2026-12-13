import { useState } from "react";
import { api, errorText } from "../api";
import { ACCOUNTING_HEADLINE, accountingKind } from "../accounting";
import type { BuildPlanResult, ExecuteAccounting } from "../types";

interface Props {
    runId: string;
    plan: BuildPlanResult;
    /** The accounting of the most recent build of this run, when there is one. */
    accounting?: ExecuteAccounting | null;
}

/** Copy text without the async clipboard API (a Resolve webview may not grant it). */
function legacyCopy(text: string): boolean {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
        ok = document.execCommand("copy");
    } catch {
        ok = false;
    }
    document.body.removeChild(ta);
    return ok;
}

/**
 * The top of the Review screen (L9-E-004, E-005).
 *
 * Shows, at the top and never in a folded section, whether anything about this run is unverified:
 * stages that could not check something, a source timeline that changed since analysis, or a
 * build whose placement was not verified. Beside it, "Copy report" puts the plan report
 * (what changes, left alone, not verified, needs a human) on the clipboard as Markdown, falling
 * back to showing the text to copy by hand.
 */
export default function PlanReportBar({ runId, plan, accounting }: Props) {
    const [busy, setBusy] = useState(false);
    const [status, setStatus] = useState<string | null>(null);
    const [manual, setManual] = useState<string | null>(null);

    const reasons: string[] = [];
    const unverified = plan.unverified ?? [];
    if (unverified.length > 0) {
        reasons.push(
            `${unverified.length} thing${unverified.length === 1 ? " was" : "s were"} not checked ` +
                `(${unverified.map((u) => u.what).slice(0, 3).join(", ")}${unverified.length > 3 ? ", …" : ""})`,
        );
    }
    if (plan.source_unchanged === false) {
        reasons.push(plan.source_warning || "the source timeline changed since analysis");
    }
    const kind = accountingKind(accounting);
    if (kind !== "none" && kind !== "verified") {
        reasons.push(`${ACCOUNTING_HEADLINE[kind].toLowerCase()} in the last build`);
    }

    const copy = async () => {
        setBusy(true);
        setStatus(null);
        setManual(null);
        try {
            const text = await api.planReport(runId);
            let copied = false;
            try {
                await navigator.clipboard.writeText(text);
                copied = true;
            } catch {
                copied = legacyCopy(text);
            }
            if (copied) setStatus("Report copied");
            else {
                setManual(text);
                setStatus("Could not copy automatically; select the text below");
            }
        } catch (e) {
            setStatus(errorText(e));
        } finally {
            setBusy(false);
        }
    };

    return (
        <div className="plan-report-bar">
            {reasons.length > 0 && (
                <div className="notice notice--unverified" role="alert" data-verified="false">
                    <strong>Not fully verified</strong>
                    <ul>
                        {reasons.map((r, i) => (
                            <li key={i}>{r}</li>
                        ))}
                    </ul>
                </div>
            )}
            <div className="row" style={{ margin: 0, justifyContent: "flex-end" }}>
                <button type="button" className="secondary" disabled={busy} onClick={copy}>
                    {busy ? "Preparing…" : "Copy report"}
                </button>
                {status && (
                    <span className="muted" role="status">
                        {status}
                    </span>
                )}
            </div>
            {manual && (
                <textarea
                    className="report-manual"
                    readOnly
                    value={manual}
                    rows={10}
                    onFocus={(e) => e.currentTarget.select()}
                />
            )}
        </div>
    );
}
