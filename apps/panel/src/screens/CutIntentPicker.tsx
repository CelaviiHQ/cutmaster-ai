import { CUT_INTENTS, cutIntentModeIncompatibilityReason } from "../axes";
import type { CutIntent, TimelineMode } from "../types";

interface Props {
    /** null = Auto (resolver picks at analyze). */
    cutIntent: CutIntent | null;
    onCutIntentChange: (ci: CutIntent | null) => void;
    /** Used to disable cells the (intent × mode) compat matrix blocks. */
    timelineMode: TimelineMode;
}

export default function CutIntentPicker({
    cutIntent,
    onCutIntentChange,
    timelineMode,
}: Props) {
    return (
        <div className="card">
            <h2>What kind of cut?</h2>
            <p>
                Pick the cut shape — or let Auto decide from duration and clip count.
            </p>
            <div className="grid-presets">
                <div
                    role="button"
                    tabIndex={0}
                    className={`preset-card auto ${cutIntent == null ? "selected" : ""}`}
                    onClick={() => onCutIntentChange(null)}
                    onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            onCutIntentChange(null);
                        }
                    }}
                >
                    <h3>✨ Auto</h3>
                    <p>
                        Resolver picks at analyze based on duration, num_clips, and
                        timeline state.
                    </p>
                </div>
                {CUT_INTENTS.map((ci) => {
                    const incompatReason = cutIntentModeIncompatibilityReason(
                        ci.key,
                        timelineMode,
                    );
                    const disabled = incompatReason != null;
                    const selected = cutIntent === ci.key;
                    return (
                        <div
                            key={ci.key}
                            role="button"
                            tabIndex={disabled ? -1 : 0}
                            aria-disabled={disabled}
                            title={incompatReason ?? ci.description}
                            className={`preset-card ${selected ? "selected" : ""}`}
                            style={
                                disabled
                                    ? { opacity: 0.45, cursor: "not-allowed" }
                                    : undefined
                            }
                            onClick={() => {
                                if (!disabled) onCutIntentChange(ci.key);
                            }}
                            onKeyDown={(e) => {
                                if (disabled) return;
                                if (e.key === "Enter" || e.key === " ") {
                                    e.preventDefault();
                                    onCutIntentChange(ci.key);
                                }
                            }}
                        >
                            <h3>{ci.label}</h3>
                            <p>{ci.description}</p>
                        </div>
                    );
                })}
            </div>
        </div>
    );
}
