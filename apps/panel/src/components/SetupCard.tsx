import { useState } from "react";
import { api, errorText } from "../api";
import type { Diagnostics, DiagnosticCheck } from "../types";

const MARK: Record<DiagnosticCheck["status"], string> = {
    ok: "✓",
    warn: "!",
    fail: "✕",
    info: "·",
};

/** Copy without the async clipboard API (a Resolve webview may not grant it). */
async function copyText(text: string): Promise<boolean> {
    try {
        await navigator.clipboard.writeText(text);
        return true;
    } catch {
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
}

/**
 * "Setup and tools" (L9-E-012): why something does not work, and the one line to fix it.
 *
 * Read-only. The checks come from the server (`cutmaster-ai doctor`: Resolve build and scripting,
 * ffmpeg on the PATH a GUI-launched app sees, Python, optional packages; plus the speech-to-text
 * providers and the panel's state database). Nothing is installed from here: a failing row shows a
 * fix line to copy. Loaded when the card is opened, since the probe asks Resolve.
 */
export default function SetupCard() {
    const [data, setData] = useState<Diagnostics | null>(null);
    const [loading, setLoading] = useState(false);
    const [err, setErr] = useState<string | null>(null);
    const [copied, setCopied] = useState<string | null>(null);

    const load = async () => {
        setLoading(true);
        setErr(null);
        try {
            setData(await api.diagnostics());
        } catch (e) {
            setErr(errorText(e));
        } finally {
            setLoading(false);
        }
    };

    const problems = data ? data.summary.fail + data.summary.warn : 0;

    return (
        <details
            className="card card--secondary setup-card"
            onToggle={(e) => {
                if ((e.target as HTMLDetailsElement).open && !data && !loading) void load();
            }}
        >
            <summary>
                <span>
                    Setup and tools{" "}
                    {data && (
                        <span className="muted" style={{ fontSize: "var(--fs-2)" }}>
                            {problems === 0
                                ? "· all clear"
                                : `· ${data.summary.fail} failing, ${data.summary.warn} to look at`}
                        </span>
                    )}
                </span>
            </summary>
            <div className="card-body">
                {loading && <p className="muted">Checking…</p>}
                {err && <p className="error-box">{err}</p>}
                {data && (
                    <ul className="setup-list">
                        {data.checks.map((c, i) => (
                            <li key={`${c.name}-${i}`} className={`setup-row setup-row--${c.status}`}>
                                <span className="setup-mark" aria-label={c.status}>
                                    {MARK[c.status]}
                                </span>
                                <span className="setup-body">
                                    <strong>{c.name}</strong>
                                    <span className="muted"> — {c.detail}</span>
                                    {c.fix && (c.status === "fail" || c.status === "warn") && (
                                        <span className="setup-fix">
                                            <code>{c.fix}</code>
                                            <button
                                                type="button"
                                                className="link-button"
                                                onClick={async () => {
                                                    const ok = await copyText(c.fix);
                                                    setCopied(ok ? c.name : null);
                                                }}
                                            >
                                                {copied === c.name ? "Copied" : "Copy"}
                                            </button>
                                        </span>
                                    )}
                                </span>
                            </li>
                        ))}
                    </ul>
                )}
                {data && (
                    <div className="row" style={{ marginTop: "var(--s-3)" }}>
                        <button type="button" className="btn-ghost" onClick={load} disabled={loading}>
                            ↻ Check again
                        </button>
                    </div>
                )}
            </div>
        </details>
    );
}
