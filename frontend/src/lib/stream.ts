/**
 * WebSocket client for /ws/stream with auto-reconnect (exponential backoff) and
 * stale detection. If no snapshot arrives for `staleMs` (default 2 s) the status
 * becomes "stale" so the UI can grey out the last state and never present a
 * stale READY as live.
 */
import type { AuditEvent, StationSnapshot } from "./contracts";

/**
 * connecting   socket opening / waiting for first message
 * live         snapshots arriving (fresh within staleMs)
 * idle         connected, backend reports no active run
 * stale        connected but no snapshot for > staleMs
 * disconnected socket closed; reconnect scheduled
 */
export type StreamStatus = "connecting" | "live" | "idle" | "stale" | "disconnected";

export interface StreamStatusInfo {
  status: StreamStatus;
  lastSnapshotAt: number | null;
  attempts: number;
  nextRetryMs: number | null;
  error: string | null;
}

export interface StreamHandlers {
  onSnapshot(s: StationSnapshot): void;
  onEvent(e: AuditEvent): void;
  onStatus(info: StreamStatusInfo): void;
  /** Optional structured overlay (VIDEO mode, `{"type":"vision"}`); raw payload, validated by the consumer. */
  onVision?(data: unknown): void;
}

/** Minimal WebSocket surface so tests can inject a fake. */
export interface SocketLike {
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  close(): void;
}

export interface StreamDeps {
  createSocket(url: string): SocketLike;
  now(): number;
  setTimeout(fn: () => void, ms: number): unknown;
  clearTimeout(h: unknown): void;
  setInterval(fn: () => void, ms: number): unknown;
  clearInterval(h: unknown): void;
}

export interface StreamOptions {
  staleMs?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  watchdogMs?: number;
  deps?: Partial<StreamDeps>;
}

export const STALE_MS = 2000;

export function backoffDelay(attempt: number, baseMs = 500, maxMs = 10_000): number {
  return Math.min(maxMs, baseMs * 2 ** Math.max(0, attempt));
}

export function wsUrlFromLocation(loc: Pick<Location, "protocol" | "host">): string {
  const proto = loc.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${loc.host}/ws/stream`;
}

export function isStale(lastSnapshotAt: number | null, now: number, staleMs = STALE_MS): boolean {
  return lastSnapshotAt === null || now - lastSnapshotAt > staleMs;
}

const defaultDeps: StreamDeps = {
  createSocket: (url) => new WebSocket(url) as unknown as SocketLike,
  now: () => Date.now(),
  setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms),
  clearTimeout: (h) => globalThis.clearTimeout(h as ReturnType<typeof setTimeout>),
  setInterval: (fn, ms) => globalThis.setInterval(fn, ms),
  clearInterval: (h) => globalThis.clearInterval(h as ReturnType<typeof setInterval>),
};

export class StreamClient {
  private readonly url: string;
  private readonly h: StreamHandlers;
  private readonly deps: StreamDeps;
  private readonly staleMs: number;
  private readonly baseDelayMs: number;
  private readonly maxDelayMs: number;
  private readonly watchdogMs: number;

  private socket: SocketLike | null = null;
  private retryTimer: unknown = null;
  private watchdog: unknown = null;
  private stopped = true;
  private info: StreamStatusInfo = {
    status: "disconnected",
    lastSnapshotAt: null,
    attempts: 0,
    nextRetryMs: null,
    error: null,
  };

  constructor(url: string, handlers: StreamHandlers, opts: StreamOptions = {}) {
    this.url = url;
    this.h = handlers;
    this.deps = { ...defaultDeps, ...opts.deps };
    this.staleMs = opts.staleMs ?? STALE_MS;
    this.baseDelayMs = opts.baseDelayMs ?? 500;
    this.maxDelayMs = opts.maxDelayMs ?? 10_000;
    this.watchdogMs = opts.watchdogMs ?? 250;
  }

  get status(): StreamStatusInfo {
    return this.info;
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.watchdog = this.deps.setInterval(() => this.checkStale(), this.watchdogMs);
    this.connect();
  }

  stop(): void {
    this.stopped = true;
    if (this.retryTimer !== null) this.deps.clearTimeout(this.retryTimer);
    if (this.watchdog !== null) this.deps.clearInterval(this.watchdog);
    this.retryTimer = null;
    this.watchdog = null;
    const s = this.socket;
    this.socket = null;
    if (s) {
      s.onclose = null;
      s.onmessage = null;
      s.onerror = null;
      s.close();
    }
    this.setStatus({ status: "disconnected", nextRetryMs: null });
  }

  /** Force an immediate reconnect attempt (e.g. user clicked "Reconnect"). */
  reconnectNow(): void {
    if (this.stopped) return;
    if (this.retryTimer !== null) this.deps.clearTimeout(this.retryTimer);
    this.retryTimer = null;
    if (this.socket) {
      const s = this.socket;
      this.socket = null;
      s.onclose = null;
      s.close();
    }
    this.connect();
  }

  private setStatus(patch: Partial<StreamStatusInfo>) {
    const next = { ...this.info, ...patch };
    const changed = (Object.keys(patch) as (keyof StreamStatusInfo)[]).some((k) => this.info[k] !== next[k]);
    this.info = next;
    if (changed) this.h.onStatus(next);
  }

  private connect() {
    if (this.stopped) return;
    this.setStatus({ status: "connecting", nextRetryMs: null });
    let sock: SocketLike;
    try {
      sock = this.deps.createSocket(this.url);
    } catch (e) {
      this.setStatus({ error: e instanceof Error ? e.message : String(e) });
      this.scheduleReconnect();
      return;
    }
    this.socket = sock;
    sock.onopen = () => {
      // Connected, but not "live" until a snapshot arrives.
      this.setStatus({ error: null });
    };
    sock.onmessage = (ev) => this.handleMessage(ev.data);
    sock.onerror = () => {
      this.setStatus({ error: "WebSocket error" });
    };
    sock.onclose = () => {
      if (this.socket !== sock) return;
      this.socket = null;
      this.scheduleReconnect();
    };
  }

  private scheduleReconnect() {
    if (this.stopped) return;
    const delay = backoffDelay(this.info.attempts, this.baseDelayMs, this.maxDelayMs);
    this.setStatus({ status: "disconnected", attempts: this.info.attempts + 1, nextRetryMs: delay });
    this.retryTimer = this.deps.setTimeout(() => {
      this.retryTimer = null;
      this.connect();
    }, delay);
  }

  handleMessage(data: unknown) {
    let msg: unknown;
    try {
      msg = typeof data === "string" ? JSON.parse(data) : data;
    } catch {
      return; // ignore malformed frames
    }
    if (typeof msg !== "object" || msg === null) return;
    const m = msg as { type?: string; data?: unknown };
    if (m.type === "snapshot" && m.data) {
      this.setStatus({ status: "live", lastSnapshotAt: this.deps.now(), attempts: 0, error: null });
      this.h.onSnapshot(m.data as StationSnapshot);
    } else if (m.type === "vision" && m.data) {
      // Overlays do not count as snapshots for liveness: safety state freshness comes from snapshots only.
      this.h.onVision?.(m.data);
    } else if (m.type === "event" && m.data) {
      this.h.onEvent(m.data as AuditEvent);
    } else if (m.type === "idle") {
      this.setStatus({ status: "idle", attempts: 0, error: null });
    }
  }

  checkStale() {
    if (this.info.status === "live" && isStale(this.info.lastSnapshotAt, this.deps.now(), this.staleMs)) {
      this.setStatus({ status: "stale" });
    }
  }
}
