import { Lock } from "lucide-react";

/** Shown when the backend answers 401: the panel was opened without a valid token. */
export default function LockedScreen() {
    return (
        <div
            role="alert"
            style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: 12,
                height: "100vh",
                padding: 24,
                textAlign: "center",
                color: "var(--text-primary, #f2f2f7)",
            }}
        >
            <Lock size={28} aria-hidden />
            <h2 style={{ margin: 0 }}>Panel locked</h2>
            <p style={{ margin: 0, maxWidth: 420, opacity: 0.75 }}>
                Reopen it from Resolve or CutMaster Studio. Running the panel by
                hand? Open the URL printed in the terminal, which ends in
                <code> #token=…</code>.
            </p>
        </div>
    );
}
