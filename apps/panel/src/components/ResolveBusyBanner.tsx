import { useEffect, useState, useSyncExternalStore } from "react";
import { describeHolder, getBusy, setBusy, subscribeBusy } from "../busy";

/**
 * "Resolve is busy with <holder>" (L9-E-007).
 *
 * Shown while the server's Resolve gate is held by another caller (an MCP tool, another panel
 * action). Read routes retry by themselves and clear it on success; after a refused action the
 * editor dismisses it and presses the button again.
 */
export default function ResolveBusyBanner() {
    const busy = useSyncExternalStore(subscribeBusy, getBusy, getBusy);
    const [now, setNow] = useState(() => Date.now() / 1000);

    useEffect(() => {
        if (!busy?.since) return;
        const t = setInterval(() => setNow(Date.now() / 1000), 1000);
        return () => clearInterval(t);
    }, [busy?.since]);

    if (!busy) return null;
    const hung = busy.code === "RESOLVE_HUNG";
    const age = busy.since ? Math.max(0, Math.round(now - busy.since)) : null;

    return (
        <div
            className={`resolve-busy${hung ? " resolve-busy--hung" : ""}`}
            role="status"
            aria-live="polite"
        >
            <span className="resolve-busy-text">
                {hung ? (
                    <>
                        <strong>Resolve is not answering.</strong> {busy.message}
                    </>
                ) : (
                    <>
                        <strong>Resolve is busy with {describeHolder(busy.holder)}</strong>
                        {age !== null && <> · {age}s</>}
                        {busy.retrying ? " · retrying…" : " · try again when it finishes"}
                    </>
                )}
            </span>
            <button
                type="button"
                className="link-button"
                onClick={() => setBusy(null)}
                aria-label="Dismiss"
            >
                Dismiss
            </button>
        </div>
    );
}
