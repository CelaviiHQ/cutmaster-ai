/** Typed HTTP client for the cutmaster-ai-panel backend. */

import type {
  AnalyzeEstimate,
  BuildPlanResult,
  Diagnostics,
  ExecuteAccounting,
  FormatSpec,
  PresetBundle,
  PresetRecommendation,
  ProjectInfo,
  RunListResponse,
  RunState,
  SpeakerRosterEntry,
  SttProviderKey,
  SttProviderList,
  StoryAnalysis,
  TrackListResponse,
  UsageReport,
  UsageTotals,
  UserSettings,
} from "./types";
import { authHeaders, markLocked } from "./auth";
import { getBusy, setBusy } from "./busy";

export interface SourceAspectInfo {
  width: number;
  height: number;
  aspect: number;
  recommended_format: "horizontal" | "vertical_short" | "square";
}

/** All requests are same-origin in production (served from the Python app).
 *  In dev, Vite proxies /cutmaster/* and /ping to 127.0.0.1:8765. */
const BASE = "";

/** Routes that read Resolve and are safe to retry while another caller holds the gate. */
function isRetryableRead(path: string, init?: RequestInit): boolean {
  const method = (init?.method ?? "GET").toUpperCase();
  return (
    method === "GET" &&
    (path === "/cutmaster/project-info" || path.startsWith("/cutmaster/tracks/"))
  );
}

/** Routes that touch Resolve: a success on one means the gate is free again. */
function touchesResolve(path: string): boolean {
  return /^\/cutmaster\/(project-info|tracks\/|source-aspect\/|build-plan|execute|delete-cut|delete-all-cuts|paint-shot-colors|stamp-shot-metadata|clear-shot-metadata)/.test(
    path,
  );
}

const BUSY_RETRIES = 8;
const BUSY_RETRY_MS = 2000;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const retryable = isRetryableRead(path, init);
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...authHeaders(),
        ...(init?.headers ?? {}),
      },
    });
    if (res.ok) {
      if (getBusy() && touchesResolve(path)) setBusy(null);
      return res.json() as Promise<T>;
    }
    if (res.status === 401) markLocked();
    const body = await res.text().catch(() => "");
    const err = new ApiError(res.status, path, body, res.statusText);
    if (res.status === 503 && (err.code === "RESOLVE_BUSY" || err.code === "RESOLVE_HUNG")) {
      const d = (err.detail ?? {}) as Record<string, unknown>;
      const willRetry =
        retryable && err.code === "RESOLVE_BUSY" && attempt < BUSY_RETRIES;
      setBusy({
        code: err.code,
        holder: typeof d.holder === "string" ? d.holder : null,
        since: typeof d.since === "number" ? d.since : null,
        message: typeof d.message === "string" ? d.message : "Resolve is busy.",
        retrying: willRetry,
      });
      if (willRetry) {
        await sleep(BUSY_RETRY_MS);
        continue;
      }
    }
    throw err;
  }
}

/** Like `http()` but returns the body as text (e.g. the Director prompt). */
async function httpText(path: string, init?: RequestInit): Promise<string> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    if (res.status === 401) markLocked();
    const body = await res.text().catch(() => "");
    throw new HttpError(res.status, body);
  }
  return res.text();
}

/** Non-2xx response from a route that callers surface as "<status> — <body>". */
export class HttpError extends Error {
  status: number;
  body: string;
  constructor(status: number, body: string) {
    super(`${status} — ${body}`);
    this.status = status;
    this.body = body;
  }
}

/**
 * Non-2xx response from `http()`. The message keeps the old
 * `"<status> <path> — <body>"` form; `code` and `detail` carry the structured part when the
 * server sent one (`{"detail": {"code": "PLAN_CHANGED", ...}}`).
 */
export class ApiError extends HttpError {
  path: string;
  /** `detail.code` when the server sent a structured detail, else null. */
  code: string | null;
  /** The parsed `detail` (string or object), or null when the body was not JSON. */
  detail: unknown;
  constructor(status: number, path: string, body: string, statusText = "") {
    super(status, body);
    this.path = path;
    this.message = `${status} ${path} — ${body || statusText}`;
    let detail: unknown = null;
    try {
      detail = (JSON.parse(body) as { detail?: unknown }).detail ?? null;
    } catch {
      /* not JSON */
    }
    this.detail = detail;
    this.code =
      detail && typeof detail === "object" && typeof (detail as { code?: unknown }).code === "string"
        ? (detail as { code: string }).code
        : null;
  }

  /** A sentence for the person using the panel: the server's message when it sent one. */
  get friendly(): string {
    const d = this.detail;
    if (typeof d === "string") return d;
    if (d && typeof d === "object" && typeof (d as { message?: unknown }).message === "string") {
      return (d as { message: string }).message;
    }
    return this.message;
  }
}

/** Message to show for any thrown value; structured errors show their own sentence. */
export function errorText(e: unknown): string {
  return e instanceof ApiError ? e.friendly : String(e);
}

export interface AnalyzeOptions {
  perClipStt?: boolean;
  expectedSpeakers?: number | null;
  sttProvider?: SttProviderKey | null;
  sensoryMasterEnabled?: boolean;
  layerCEnabled?: boolean;
  layerAudioEnabled?: boolean;
  videoTrack?: number | null;
  audioTrack?: number | null;
}

function analyzeBody(timelineName: string, preset: string, options?: AnalyzeOptions) {
  return {
    timeline_name: timelineName,
    preset,
    ...(options?.perClipStt ? { per_clip_stt: true } : {}),
    ...(options?.expectedSpeakers != null
      ? { expected_speakers: options.expectedSpeakers }
      : {}),
    ...(options?.sttProvider ? { stt_provider: options.sttProvider } : {}),
    ...(options?.sensoryMasterEnabled ? { sensory_master_enabled: true } : {}),
    ...(options?.layerCEnabled ? { layer_c_enabled: true } : {}),
    ...(options?.layerAudioEnabled ? { layer_audio_enabled: true } : {}),
    ...(options?.videoTrack != null ? { video_track: options.videoTrack } : {}),
    ...(options?.audioTrack != null ? { audio_track: options.audioTrack } : {}),
  };
}

export const api = {
  ping: () => http<{ ok: boolean; service: string; version: string }>("/ping"),

  listPresets: () =>
    http<{ presets: PresetBundle[] }>("/cutmaster/presets"),

  projectInfo: () => http<ProjectInfo>("/cutmaster/project-info"),

  sttProviders: () =>
    http<SttProviderList>("/cutmaster/stt-providers"),

  listFormats: () =>
    http<{ formats: FormatSpec[] }>("/cutmaster/formats"),

  sourceAspect: (runId: string) =>
    http<SourceAspectInfo>(`/cutmaster/source-aspect/${runId}`),

  speakers: (runId: string) =>
    http<{ speakers: SpeakerRosterEntry[] }>(`/cutmaster/speakers/${runId}`),

  tracks: (timelineName: string) =>
    http<TrackListResponse>(
      `/cutmaster/tracks/${encodeURIComponent(timelineName)}`,
    ),

  analyze: (timelineName: string, preset: string, options?: AnalyzeOptions) =>
    http<{ run_id: string; status: string }>("/cutmaster/analyze", {
      method: "POST",
      body: JSON.stringify(analyzeBody(timelineName, preset, options)),
    }),

  /** What Analyze would send (frames, calls, tokens, cost estimate); makes no model call. */
  analyzeEstimate: (timelineName: string, preset: string, options?: AnalyzeOptions) =>
    http<AnalyzeEstimate>("/cutmaster/analyze/estimate", {
      method: "POST",
      body: JSON.stringify(analyzeBody(timelineName, preset, options)),
    }),

  /** Re-run the story critic on a built plan. Throws HttpError on non-2xx. */
  critique: async (runId: string): Promise<void> => {
    await httpText(`/cutmaster/critique/${runId}`, { method: "POST" });
  },

  /** Director prompt text for a run; `pass` is "rework" or an iteration number. */
  debugPrompt: (runId: string, pass?: "rework" | number) =>
    httpText(
      `/cutmaster/debug/prompt/${runId}` +
        (pass === undefined ? "" : `?pass=${pass}`),
    ),

  getState: (runId: string) =>
    http<RunState>(`/cutmaster/state/${runId}`),

  cancel: (runId: string) =>
    http<{ run_id: string; status: string; noop: boolean }>(
      `/cutmaster/cancel/${runId}`,
      { method: "POST" },
    ),

  detectPreset: (runId: string) =>
    http<PresetRecommendation>("/cutmaster/detect-preset", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),

  analyzeThemes: (runId: string, preset: string) =>
    http<StoryAnalysis>("/cutmaster/analyze-themes", {
      method: "POST",
      body: JSON.stringify({ run_id: runId, preset }),
    }),

  themesCache: (runId: string) =>
    http<{ preset: string; analysis: StoryAnalysis }>(
      `/cutmaster/themes-cache/${runId}`,
    ),

  buildPlan: (
    runId: string,
    preset: string,
    userSettings: UserSettings,
    contentType?: string | null,
    /**
     * Optional story-critic feedback from a prior build, surfaced into
     * the Director's first call as a rework prompt. Used by the panel's
     * "Regenerate with recommendations" button on the Cut-health card.
     */
    criticFeedback?: Record<string, unknown> | null,
  ) =>
    http<BuildPlanResult>("/cutmaster/build-plan", {
      method: "POST",
      body: JSON.stringify({
        run_id: runId,
        preset,
        // Phase 5.8 — three-axis Axis 1. Panel sends ``content_type``
        // explicitly when set; backend validator wins over legacy
        // preset remapping when both arrive. Omit when null so
        // pre-three-axis clients stay wire-compatible.
        ...(contentType ? { content_type: contentType } : {}),
        user_settings: userSettings,
        ...(criticFeedback ? { critic_feedback: criticFeedback } : {}),
      }),
    }),

  execute: (
    runId: string,
    candidateIndex?: number,
    customName?: string | null,
    replaceExisting: boolean = false,
    opts?: {
      /** `plan_fingerprint` of the plan the editor reviewed; a rebuilt plan answers 409 PLAN_CHANGED. */
      planFingerprint?: string | null;
      /** "Build anyway" after a 409 SOURCE_TIMELINE_CHANGED. */
      acknowledgeStale?: boolean;
    },
  ) =>
    http<ExecuteResult>("/cutmaster/execute", {
      method: "POST",
      body: JSON.stringify({
        run_id: runId,
        ...(candidateIndex != null ? { candidate_index: candidateIndex } : {}),
        ...(customName && customName.trim() ? { custom_name: customName.trim() } : {}),
        ...(replaceExisting ? { replace_existing: true } : {}),
        ...(opts?.planFingerprint ? { plan_fingerprint: opts.planFingerprint } : {}),
        ...(opts?.acknowledgeStale ? { acknowledge_stale: true } : {}),
      }),
    }),

  /** The plan report as Markdown text (what changes, left alone, not verified, needs a human). */
  planReport: (runId: string) => httpText(`/cutmaster/plan-report/${runId}?format=md`),

  /** Model and speech-to-text usage: today by default, or one run. */
  usage: (opts?: { runId?: string; day?: string }) => {
    const params = new URLSearchParams();
    if (opts?.runId) params.set("run_id", opts.runId);
    if (opts?.day) params.set("day", opts.day);
    const qs = params.toString();
    return http<UsageReport>(`/cutmaster/usage${qs ? `?${qs}` : ""}`);
  },

  /** Usage totals per run, for the run drawer's per-run line (one request, not one per row). */
  usageByRun: () => http<{ runs: Record<string, UsageTotals> }>("/cutmaster/usage/runs"),

  diagnostics: () => http<Diagnostics>("/cutmaster/diagnostics"),

  deleteCut: (runId: string) =>
    http<DeleteCutResult>("/cutmaster/delete-cut", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),

  deleteAllCuts: (runId: string) =>
    http<{ deleted: string[]; skipped: string[] }>("/cutmaster/delete-all-cuts", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),

  listRuns: (opts?: { limit?: number; status?: string; timeline?: string }) => {
    const params = new URLSearchParams();
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    if (opts?.status) params.set("status", opts.status);
    if (opts?.timeline) params.set("timeline", opts.timeline);
    const qs = params.toString();
    return http<RunListResponse>(`/cutmaster/runs${qs ? `?${qs}` : ""}`);
  },

  deleteRun: (runId: string) =>
    http<{ run_id: string; removed: string[] }>("/cutmaster/delete-run", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),

  cloneRun: (runId: string) =>
    http<{
      run_id: string;
      cloned_from: string;
      timeline_name: string;
      preset: string;
      status: string;
      has_transcript: boolean;
    }>("/cutmaster/clone-run", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),

  paintShotColors: (
    timelineName: string,
    opts?: { overwrite?: boolean; videoTrack?: number },
  ) =>
    http<PaintShotColorsResult>("/cutmaster/paint-shot-colors", {
      method: "POST",
      body: JSON.stringify({
        timeline_name: timelineName,
        ...(opts?.overwrite ? { overwrite: true } : {}),
        ...(opts?.videoTrack ? { video_track: opts.videoTrack } : {}),
      }),
    }),

  stampShotMetadata: (
    timelineName: string,
    opts?: { addMarkers?: boolean; touchMediaPool?: boolean; videoTrack?: number },
  ) =>
    http<StampShotMetadataResult>("/cutmaster/stamp-shot-metadata", {
      method: "POST",
      body: JSON.stringify({
        timeline_name: timelineName,
        ...(opts?.addMarkers === false ? { add_markers: false } : {}),
        ...(opts?.touchMediaPool === false ? { touch_media_pool: false } : {}),
        ...(opts?.videoTrack ? { video_track: opts.videoTrack } : {}),
      }),
    }),

  clearShotMetadata: (timelineName: string, videoTrack?: number) =>
    http<{ timeline_name: string; markers_removed: number; namespace: string }>(
      "/cutmaster/clear-shot-metadata",
      {
        method: "POST",
        body: JSON.stringify({
          timeline_name: timelineName,
          ...(videoTrack ? { video_track: videoTrack } : {}),
        }),
      },
    ),
};

export interface ExecuteResult {
  new_timeline_name: string;
  appended: number;
  append_errors: string[];
  markers_added: number;
  markers_skipped: Array<{ name?: string; original_at_s: number; reason: string }>;
  snapshot_path: string;
  snapshot_size_kb: number;
  format?: { format: string; width: number; height: number; resolution_warning?: string };
  captions?: {
    enabled: boolean;
    lines?: number;
    path?: string | null;
    subtitle_track?: { ok: boolean; method?: string; reason?: string; error?: string };
  };
  safe_zones?: { enabled: boolean; added?: number; reason?: string };
  replaced_timelines?: string[];
  /** Planned versus placed, read back from the new timeline (absent on an older server). */
  accounting?: ExecuteAccounting;
  source_unchanged?: boolean;
}

export interface StampShotMetadataResult {
  timeline_name: string;
  total_items: number;
  stamped: number;
  skipped_no_tags: number;
  skipped_unknown: number;
  markers_removed: number;
  media_pool_writes: number;
  rows: Array<{
    item_index: number;
    action: "stamped" | "skipped_no_tags" | "skipped_unknown";
    shot_type?: string | null;
    framing?: string | null;
    gesture_intensity?: string | null;
    notable?: string | null;
    marker_added?: boolean;
    media_pool_updated?: boolean;
    media_pool_clip_name?: string | null;
  }>;
  namespace: string;
  marker_color: string;
  options: { add_markers: boolean; touch_media_pool: boolean };
}

export interface PaintShotColorsResult {
  timeline_name: string;
  total_items: number;
  painted: number;
  skipped_already_colored: number;
  skipped_no_tags: number;
  skipped_unknown: number;
  rows: Array<{
    item_index: number;
    action:
      | "painted"
      | "skipped_already_colored"
      | "skipped_no_tags"
      | "skipped_unknown";
    shot_type?: string | null;
    color?: string | null;
  }>;
  color_legend: Record<string, string>;
}

export interface DeleteCutResult {
  deleted: boolean;
  timeline?: string;
  reason?: string;
  snapshot_preserved_at?: string;
}
