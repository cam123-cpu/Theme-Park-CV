/**
 * Typed REST client for the ClearToDispatch backend (ARCHITECTURE §9).
 * All URLs are relative so the same build works behind the Vite proxy and when
 * served by the backend in demo mode.
 *
 * Responses whose exact shape is not part of the frozen contract (scenario list,
 * fault catalogue, verify, vision status, config envelope) are normalised here so
 * the UI only depends on the types below.
 */
import type {
  AuditEvent,
  DispatchDecision,
  OperatorActionResult,
  OperatorActionType,
  RideConfig,
  RideWatchNow,
  RunMode,
  RunSummary,
  ScenarioCategory,
  StationSnapshot,
} from "./contracts";

export class ApiError extends Error {
  readonly status: number;
  readonly path: string;
  readonly detail: unknown;
  constructor(message: string, status: number, path: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.path = path;
    this.detail = detail;
  }
  /** Human-readable one-liner for display. */
  get display(): string {
    if (this.status === 0) return `Backend unreachable (${this.path})`;
    return `HTTP ${this.status}: ${this.message}`;
  }
}

export interface ScenarioSummary {
  scenario_id: string;
  title: string;
  description: string;
  category: ScenarioCategory | string;
  expected_decision: DispatchDecision | null;
  expected_notes: string;
  duration_s: number | null;
}

export interface FaultPreset {
  id: string;
  label: string;
  category: string;
  description: string;
  command: Record<string, unknown> | null;
}

export interface VerifyResult {
  /** true = chain verified, false = broken/incomplete, null = not verified (e.g. chaining disabled). */
  valid: boolean | null;
  events: number | null;
  message: string;
  /** Backend status: "ok" | "failed" | "disabled" (or "unknown" when absent). */
  status: string;
  problems: string[];
  gaps: number[];
  expectedLastSeq: number | null;
}

export interface VisionStatus {
  model_available: boolean;
  model_name: string;
  model_version: string;
  pose_available: boolean;
  error: string | null;
  setup_instructions: string | null;
  samples: string[];
}

export interface HealthInfo {
  ok: boolean;
  version: string | null;
  raw: Record<string, unknown>;
}

export interface ConfigInfo {
  config: RideConfig;
  hash: string | null;
  version: string | null;
}

export interface StartRunRequest {
  mode: RunMode;
  scenario_id?: string;
  video_source?: string;
  speed?: number;
}

export type ControlAction = "play" | "pause" | "reset" | "speed" | "load_scenario";

export interface OperatorActionRequest {
  action_type: OperatorActionType;
  target_id?: string | null;
  reason?: string | null;
  operator_id?: string;
}

/** The surface the UI uses. Implemented by HttpApi and by the mock backend. */
export interface Api {
  readonly isMock: boolean;
  health(): Promise<HealthInfo>;
  config(): Promise<ConfigInfo>;
  scenarios(): Promise<ScenarioSummary[]>;
  faults(): Promise<FaultPreset[]>;
  startRun(req: StartRunRequest): Promise<unknown>;
  current(): Promise<StationSnapshot>;
  control(action: ControlAction, value?: unknown): Promise<unknown>;
  injectFault(body: { preset_id: string } | { command: Record<string, unknown> }): Promise<unknown>;
  clearFaults(): Promise<unknown>;
  operatorAction(req: OperatorActionRequest): Promise<OperatorActionResult>;
  runs(): Promise<RunSummary[]>;
  events(runId: string, afterSeq?: number, limit?: number): Promise<AuditEvent[]>;
  snapshot(runId: string, snapshotId: string): Promise<StationSnapshot>;
  verify(runId: string): Promise<VerifyResult>;
  uploadVideo(file: File): Promise<{ video_source: string }>;
  visionStatus(): Promise<VisionStatus>;
  rideWatch(): Promise<RideWatchNow[]>;
}

export const exportJsonUrl = (runId: string) => `api/runs/${encodeURIComponent(runId)}/export.json`;
export const reportHtmlUrl = (runId: string) => `api/runs/${encodeURIComponent(runId)}/report.html`;
export const snapshotJpgUrl = (runId: string, snapshotId: string) =>
  `api/runs/${encodeURIComponent(runId)}/snapshots/${encodeURIComponent(snapshotId)}.jpg`;

type Json = Record<string, unknown>;
const isObj = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown, d = ""): string => (typeof v === "string" ? v : v == null ? d : String(v));

function extractMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail) return detail;
  if (isObj(detail)) {
    const d = detail.detail ?? detail.message ?? detail.error;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {
      // FastAPI validation errors
      return d
        .map((e) =>
          isObj(e) ? `${Array.isArray(e.loc) ? e.loc.join(".") : ""} ${str(e.msg)}`.trim() : str(e),
        )
        .join("; ");
    }
    if (isObj(d)) return extractMessage(d, fallback);
  }
  return fallback;
}

function listFrom(raw: unknown, ...keys: string[]): unknown[] {
  if (Array.isArray(raw)) return raw;
  if (isObj(raw)) for (const k of keys) if (Array.isArray(raw[k])) return raw[k] as unknown[];
  return [];
}

export function normaliseScenario(raw: unknown): ScenarioSummary | null {
  if (!isObj(raw)) return null;
  const id = str(raw.scenario_id ?? raw.id);
  if (!id) return null;
  const exp = raw.expected;
  let decision: DispatchDecision | null = null;
  let notes = "";
  if (isObj(exp)) {
    decision = (exp.decision as DispatchDecision) ?? null;
    notes = str(exp.notes);
  } else if (typeof exp === "string") {
    decision = exp as DispatchDecision;
  } else if (typeof raw.expected_decision === "string") {
    decision = raw.expected_decision as DispatchDecision;
  }
  return {
    scenario_id: id,
    title: str(raw.title, id),
    description: str(raw.description),
    category: str(raw.category, "other"),
    expected_decision: decision,
    expected_notes: notes,
    duration_s: typeof raw.duration_s === "number" ? raw.duration_s : null,
  };
}

export function normaliseFault(raw: unknown): FaultPreset | null {
  if (!isObj(raw)) return null;
  const id = str(raw.id ?? raw.preset_id);
  if (!id) return null;
  return {
    id,
    label: str(raw.label ?? raw.title, id),
    category: str(raw.category, "other"),
    description: str(raw.description),
    command: isObj(raw.command) ? raw.command : null,
  };
}

export function normaliseVerify(raw: unknown): VerifyResult {
  if (!isObj(raw))
    return {
      valid: null,
      events: null,
      message: "No verification data",
      status: "unknown",
      problems: [],
      gaps: [],
      expectedLastSeq: null,
    };
  const v = raw.ok !== undefined ? raw.ok : (raw.valid ?? raw.chain_valid);
  const n = raw.events ?? raw.checked ?? raw.event_count ?? raw.count;
  const bad = raw.first_bad_seq;
  const problems = Array.isArray(raw.problems) ? raw.problems.map((p) => str(p)) : [];
  const gaps = Array.isArray(raw.gaps) ? raw.gaps.filter((g): g is number => typeof g === "number") : [];
  const valid = typeof v === "boolean" ? v : null;
  const status =
    typeof raw.status === "string"
      ? raw.status
      : valid === true
        ? "ok"
        : valid === false
          ? "failed"
          : "unknown";
  return {
    valid,
    events: typeof n === "number" ? n : null,
    message:
      str(raw.message ?? raw.detail ?? raw.error, "") ||
      problems.join(" ") ||
      (bad != null ? `First bad event seq ${bad}` : ""),
    status,
    problems,
    gaps,
    expectedLastSeq: typeof raw.expected_last_seq === "number" ? raw.expected_last_seq : null,
  };
}

export function normaliseVision(raw: unknown): VisionStatus {
  const r = isObj(raw) ? raw : {};
  const instr = r.setup_instructions;
  return {
    model_available: r.model_available === true,
    model_name: str(r.model_name, "unknown"),
    model_version: str(r.model_version, ""),
    pose_available: r.pose_available === true,
    error: r.error == null ? null : str(r.error),
    setup_instructions: Array.isArray(instr)
      ? instr.map((x) => str(x)).join("\n")
      : instr == null
        ? null
        : str(instr),
    samples: listFrom(r.samples ?? r.sample_videos ?? r.available_samples).map((s) =>
      isObj(s) ? str(s.source ?? s.name ?? s.id) : str(s),
    ),
  };
}

export function normaliseConfig(raw: unknown): ConfigInfo {
  const r = isObj(raw) ? raw : {};
  const cfg = (isObj(r.config) ? r.config : r) as RideConfig;
  return {
    config: cfg,
    hash: (r.hash ?? r.config_hash ?? null) as string | null,
    version: (r.version ?? r.config_version ?? cfg.config_version ?? null) as string | null,
  };
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export class HttpApi implements Api {
  readonly isMock = false;
  private readonly base: string;
  private readonly fetchImpl: FetchLike;

  constructor(base = "", fetchImpl?: FetchLike) {
    this.base = base;
    this.fetchImpl = fetchImpl ?? ((i, init) => fetch(i, init));
  }

  async request<T>(method: string, path: string, body?: unknown, timeoutMs = 10_000): Promise<T> {
    const url = `${this.base}${path}`;
    const ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), timeoutMs) : null;
    const init: RequestInit = { method, signal: ctl?.signal, headers: { Accept: "application/json" } };
    if (body instanceof FormData) {
      init.body = body;
    } else if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { ...init.headers, "Content-Type": "application/json" };
    }
    let res: Response;
    try {
      res = await this.fetchImpl(url, init);
    } catch (e) {
      const aborted = e instanceof DOMException && e.name === "AbortError";
      throw new ApiError(aborted ? `Request timed out after ${timeoutMs} ms` : "Network error", 0, path, e);
    } finally {
      if (timer) clearTimeout(timer);
    }
    const text = await res.text();
    let parsed: unknown = undefined;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = text;
      }
    }
    if (!res.ok) {
      throw new ApiError(
        extractMessage(parsed, res.statusText || "Request failed"),
        res.status,
        path,
        parsed,
      );
    }
    return parsed as T;
  }

  async health(): Promise<HealthInfo> {
    const r = await this.request<Json>("GET", "/api/health", undefined, 3000);
    return {
      ok: r?.status === "ok" || r?.ok === true || r?.status === undefined,
      version: (r?.version as string) ?? null,
      raw: r ?? {},
    };
  }
  async config() {
    return normaliseConfig(await this.request("GET", "/api/config"));
  }
  async scenarios() {
    const raw = await this.request("GET", "/api/scenarios");
    return listFrom(raw, "scenarios", "items")
      .map(normaliseScenario)
      .filter((s): s is ScenarioSummary => s !== null);
  }
  async faults() {
    const raw = await this.request("GET", "/api/faults");
    return listFrom(raw, "faults", "presets", "items")
      .map(normaliseFault)
      .filter((f): f is FaultPreset => f !== null);
  }
  startRun(req: StartRunRequest) {
    return this.request("POST", "/api/runs", req);
  }
  current() {
    return this.request<StationSnapshot>("GET", "/api/runs/current");
  }
  control(action: ControlAction, value?: unknown) {
    return this.request(
      "POST",
      "/api/runs/current/control",
      value === undefined ? { action } : { action, value },
    );
  }
  injectFault(body: { preset_id: string } | { command: Record<string, unknown> }) {
    return this.request("POST", "/api/runs/current/faults", body);
  }
  clearFaults() {
    return this.request("DELETE", "/api/runs/current/faults");
  }
  async operatorAction(req: OperatorActionRequest): Promise<OperatorActionResult> {
    const body = {
      action_type: req.action_type,
      operator_id: req.operator_id ?? "operator-demo",
      // The server overwrites the timestamp with its run clock.
      timestamp: Date.now() / 1000,
      target_id: req.target_id ?? null,
      reason: req.reason ?? null,
    };
    return this.request<OperatorActionResult>("POST", "/api/runs/current/operator-actions", body);
  }
  async runs() {
    return listFrom(await this.request("GET", "/api/runs"), "runs", "items") as RunSummary[];
  }
  async events(runId: string, afterSeq?: number, limit = 500) {
    const q = new URLSearchParams();
    if (afterSeq !== undefined) q.set("after_seq", String(afterSeq));
    q.set("limit", String(limit));
    const raw = await this.request("GET", `/api/runs/${encodeURIComponent(runId)}/events?${q}`);
    return listFrom(raw, "events", "items") as AuditEvent[];
  }
  snapshot(runId: string, snapshotId: string) {
    return this.request<StationSnapshot>(
      "GET",
      `/api/runs/${encodeURIComponent(runId)}/snapshots/${encodeURIComponent(snapshotId)}`,
    );
  }
  async verify(runId: string) {
    return normaliseVerify(await this.request("GET", `/api/runs/${encodeURIComponent(runId)}/verify`));
  }
  async uploadVideo(file: File) {
    const fd = new FormData();
    fd.append("file", file);
    const r = await this.request<Json>("POST", "/api/video/upload", fd, 120_000);
    const src = str(r?.video_source ?? r?.source ?? r?.path);
    if (!src)
      throw new ApiError("Upload response did not include a video source", 200, "/api/video/upload", r);
    return { video_source: src };
  }
  async rideWatch() {
    return listFrom(await this.request("GET", "/api/ride-watch"), "items") as RideWatchNow[];
  }
  async visionStatus() {
    return normaliseVision(await this.request("GET", "/api/vision/status"));
  }
}

export function errorText(e: unknown): string {
  if (e instanceof ApiError) return e.display;
  if (e instanceof Error) return e.message;
  return String(e);
}
