import { useEffect, useState } from "react";
import { api } from "../api";
import type { UsageReport } from "../types";
import { usageLine } from "../usageFormat";

/**
 * "today: 12.3k tokens, about $0.04" (L9-E-010). Read-only: it shows what the model and
 * speech-to-text calls used, from the server's ai_usage table; it enforces nothing. The cost is
 * an estimate and is left out when no call was priced. Hidden until something has been spent.
 *
 * `refreshKey` changes when a run finishes a step, so the chip follows the work.
 */
export default function UsageChip({ refreshKey }: { refreshKey: unknown }) {
    const [report, setReport] = useState<UsageReport | null>(null);

    useEffect(() => {
        let cancelled = false;
        api.usage()
            .then((r) => {
                if (!cancelled) setReport(r);
            })
            .catch(() => {
                /* usage is a convenience: stay quiet when the route is unavailable */
            });
        return () => {
            cancelled = true;
        };
    }, [refreshKey]);

    if (!report || report.today.calls === 0) return null;
    const detail = report.by_agent
        .map((a) => `${a.agent ?? "other"}: ${usageLine(a)}`)
        .join("\n");
    return (
        <span
            className="hdr-usage"
            title={`Estimate from the provider's usage counts, not a bill.\n${detail}`}
        >
            today: {usageLine(report.today)}
        </span>
    );
}
