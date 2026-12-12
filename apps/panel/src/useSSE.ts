/** Hook: subscribe to /cutmaster/events/{runId} SSE stream.
 *
 * Uses a fetch stream instead of EventSource because EventSource cannot send
 * the Authorization header the panel backend requires.
 */

import { useEffect, useState } from "react";
import type { PipelineEvent } from "./types";
import { authHeaders, markLocked } from "./auth";

type Terminal = "done" | "error" | null;

/** Parse one SSE record (lines between blank lines) into its data payload. */
function recordData(record: string): string | null {
  const data: string[] = [];
  for (const line of record.split(/\r\n|\n|\r/)) {
    if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  return data.length ? data.join("\n") : null;
}

export function useSSE(runId: string | null) {
  const [events, setEvents] = useState<PipelineEvent[]>([]);
  const [terminal, setTerminal] = useState<Terminal>(null);

  useEffect(() => {
    if (!runId) {
      setEvents([]);
      setTerminal(null);
      return;
    }

    const ctrl = new AbortController();

    const handle = (raw: string): boolean => {
      try {
        const payload = JSON.parse(raw) as PipelineEvent;
        setEvents((prev) => [...prev, payload]);
        if (payload.stage === "done" || payload.stage === "error") {
          setTerminal(payload.stage);
          return true;
        }
      } catch {
        // keepalive and other non-JSON records are ignored
      }
      return false;
    };

    (async () => {
      try {
        const res = await fetch(`/cutmaster/events/${runId}`, {
          headers: { Accept: "text/event-stream", ...authHeaders() },
          signal: ctrl.signal,
        });
        if (res.status === 401) markLocked();
        if (!res.ok || !res.body) return;
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          // Records end at a blank line; sse-starlette uses CRLF.
          const parts = buf.split(/\r\n\r\n|\n\n|\r\r/);
          buf = parts.pop() ?? "";
          for (const part of parts) {
            const data = recordData(part);
            if (data !== null && handle(data)) {
              ctrl.abort();
              return;
            }
          }
        }
      } catch {
        // Aborted on unmount or terminal event; no reconnect (as before).
      }
    })();

    return () => ctrl.abort();
  }, [runId]);

  return { events, terminal };
}
