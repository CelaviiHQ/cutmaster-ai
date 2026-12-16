/** Panel bearer token.
 *
 * A launcher opens the panel as `http://host:port/#token=<value>`. A URL
 * fragment is never sent to the server, so the token stays out of access
 * logs. We read it once, keep it in memory and in sessionStorage (so a reload
 * of the same tab still works), then strip the fragment from the address bar.
 * No cookies: the Resolve plugin iframe is third-party to its file:// parent.
 */

const KEY = "cutmaster.panelToken";

let token: string | null = null;
let locked = false;
const listeners = new Set<() => void>();

function readStored(): string | null {
    try {
        return sessionStorage.getItem(KEY);
    } catch {
        return null;
    }
}

function store(value: string) {
    try {
        sessionStorage.setItem(KEY, value);
    } catch {
        /* storage disabled; the in-memory copy still works until reload */
    }
}

export function initAuth() {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.hash.replace(/^#/, ""));
    const fromHash = params.get("token");
    if (fromHash) {
        token = fromHash;
        store(fromHash);
        params.delete("token");
        const rest = params.toString();
        const url =
            window.location.pathname +
            window.location.search +
            (rest ? `#${rest}` : "");
        try {
            window.history.replaceState(null, "", url);
        } catch {
            /* ignore */
        }
    } else if (!token) {
        token = readStored();
    }
}

export function getToken(): string | null {
    return token;
}

/** Headers to merge into every request to the panel backend. */
export function authHeaders(): Record<string, string> {
    return token ? { Authorization: `Bearer ${token}` } : {};
}

/** Called by the HTTP layer on a 401: the token is missing or stale. */
export function markLocked() {
    if (locked) return;
    locked = true;
    listeners.forEach((l) => l());
}

export function isLocked(): boolean {
    return locked;
}

export function subscribeLocked(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

// Resolve the token before any component mounts and fires a request.
initAuth();
