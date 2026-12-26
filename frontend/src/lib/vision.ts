/**
 * Vision overlay intake: tolerant parsing of {"type":"vision"} stream messages and a tiny
 * imperative store the Live CV canvas reads from at requestAnimationFrame rate.
 *
 * Nothing here goes through the React store: overlays arrive at up to 15 Hz and are drawn
 * imperatively, so pushing them through useSyncExternalStore would re-render the dashboard
 * on every frame. The overlay is display data only; seat statuses are the backend's.
 */
import type {
  FootageAttribution,
  OverlayKeypoint,
  OverlaySeat,
  OverlaySeatStatus,
  OverlayTrack,
  Point,
  SeatReadings,
  VisionOverlay,
} from "./contracts";

const SEAT_STATUSES: readonly OverlaySeatStatus[] = ["PASS", "WARN", "HOLD", "UNKNOWN", "EMPTY"];

type Rec = Record<string, unknown>;
const isRec = (v: unknown): v is Rec => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown, d = 0): number => (typeof v === "number" && Number.isFinite(v) ? v : d);
const str = (v: unknown, d = ""): string => (typeof v === "string" ? v : d);
const strOrNull = (v: unknown): string | null => (typeof v === "string" && v.length > 0 ? v : null);

function point(v: unknown): Point | null {
  if (!Array.isArray(v) || v.length < 2) return null;
  const x = v[0];
  const y = v[1];
  return typeof x === "number" && typeof y === "number" && Number.isFinite(x) && Number.isFinite(y)
    ? [x, y]
    : null;
}

function points(v: unknown): Point[] {
  if (!Array.isArray(v)) return [];
  const out: Point[] = [];
  for (const p of v) {
    const q = point(p);
    if (q) out.push(q);
  }
  return out;
}

function keypoints(v: unknown): OverlayKeypoint[] | null {
  if (!Array.isArray(v) || v.length === 0) return null;
  const out: OverlayKeypoint[] = [];
  for (const k of v) {
    const p = point(k);
    // A missing joint keeps its slot (score 0) so COCO indices stay aligned.
    out.push(p ? [p[0], p[1], Array.isArray(k) ? Math.max(0, Math.min(1, num(k[2], 1))) : 0] : [0, 0, 0]);
  }
  return out;
}

function track(v: unknown): OverlayTrack | null {
  if (!isRec(v)) return null;
  const b = v.bbox;
  if (
    !Array.isArray(b) ||
    b.length < 4 ||
    !b.slice(0, 4).every((x) => typeof x === "number" && Number.isFinite(x))
  )
    return null;
  const [x1, y1, x2, y2] = b as number[];
  const id = v.track_id;
  if ((typeof id !== "number" || !Number.isFinite(id)) && (typeof id !== "string" || id === "")) return null;
  const vel = point(v.velocity) ?? [0, 0];
  const kind = v.kind === "object" ? "object" : "person";
  return {
    track_id: String(id),
    kind,
    label: str(v.label, kind),
    article_class: strOrNull(v.article_class),
    bbox: [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)],
    conf: Math.max(0, Math.min(1, num(v.conf, 0))),
    velocity: vel,
    trail: points(v.trail),
    keypoints: keypoints(v.keypoints),
    seat_id: strOrNull(v.seat_id),
    flags: Array.isArray(v.flags) ? v.flags.filter((f): f is string => typeof f === "string") : [],
    age_frames: num(v.age_frames, 0),
  };
}

const isScore = (v: unknown): v is number => typeof v === "number" && v >= 0 && v <= 1;

function probs(v: unknown): Record<string, number> | null {
  if (!isRec(v)) return null;
  const ok = Object.entries(v).filter((e): e is [string, number] => isScore(e[1]));
  return ok.length ? Object.fromEntries(ok) : null;
}

function readings(v: unknown): SeatReadings | null {
  if (!isRec(v)) return null;
  return {
    restraint_probs: probs(v.restraint_probs),
    restraint_gate: strOrNull(v.restraint_gate),
    restraint_state: strOrNull(v.restraint_state),
    restraint_not_loaded: v.restraint_not_loaded === true,
    belt_probs: probs(v.belt_probs),
    belt_gate: strOrNull(v.belt_gate),
    belt_state: strOrNull(v.belt_state),
    belt_not_loaded: v.belt_not_loaded === true,
    phone_score: isScore(v.phone_score) ? v.phone_score : null,
    phone_hands_unseen: v.phone_hands_unseen === true,
    phone_gate: strOrNull(v.phone_gate),
    phone_not_loaded: v.phone_not_loaded === true,
    blocked: strOrNull(v.blocked),
    unsure: strOrNull(v.unsure),
  };
}

function seat(v: unknown): OverlaySeat | null {
  if (!isRec(v)) return null;
  const id = strOrNull(v.seat_id);
  const poly = points(v.polygon);
  if (!id || poly.length < 3) return null;
  const st = typeof v.status === "string" ? v.status.toUpperCase() : "";
  return {
    seat_id: id,
    polygon: poly,
    status: (SEAT_STATUSES as readonly string[]).includes(st) ? (st as OverlaySeatStatus) : "UNKNOWN",
    occupant: typeof v.occupant === "string" || typeof v.occupant === "number" ? String(v.occupant) : null,
    readings: readings(v.readings),
  };
}

function attribution(v: unknown): FootageAttribution | null {
  if (!isRec(v)) return null;
  const title = strOrNull(v.title);
  if (!title) return null;
  return { title, author: strOrNull(v.author), license: strOrNull(v.license), url: strOrNull(v.url) };
}

/**
 * Validates an incoming overlay. Returns null when the payload is unusable (no frame size);
 * otherwise drops malformed tracks/seats individually and fills safe defaults.
 */
export function normalizeOverlay(raw: unknown): VisionOverlay | null {
  if (!isRec(raw)) return null;
  const width = num(raw.width);
  const height = num(raw.height);
  if (width <= 0 || height <= 0) return null;
  const model = isRec(raw.model) ? raw.model : {};
  const tracks: OverlayTrack[] = [];
  if (Array.isArray(raw.tracks))
    for (const t of raw.tracks) {
      const n = track(t);
      if (n) tracks.push(n);
    }
  const seats: OverlaySeat[] = [];
  if (Array.isArray(raw.seats))
    for (const s of raw.seats) {
      const n = seat(s);
      if (n) seats.push(n);
    }
  return {
    camera_id: str(raw.camera_id, "camera"),
    frame_id: num(raw.frame_id),
    t: num(raw.t),
    width,
    height,
    fps: num(raw.fps),
    latency_ms: num(raw.latency_ms),
    model: {
      detector: str(model.detector, "—"),
      pose: strOrNull(model.pose),
      tracker: str(model.tracker, "—"),
    },
    tracks,
    seats,
    notes: Array.isArray(raw.notes) ? raw.notes.filter((n): n is string => typeof n === "string") : [],
    attribution: attribution(raw.attribution ?? raw.source ?? raw.clip),
    synthetic: raw.synthetic === true,
  };
}

export const ATTR_NOTE = /^\s*(footage|source|attribution|clip)\s*[:=]\s*(.+)$/i;

/**
 * "Footage: <title> — <author>, <license>" when the overlay (or a note) carries attribution,
 * else null. Absence is normal: synthetic and webcam sources have none.
 */
export function attributionText(
  o: Pick<VisionOverlay, "attribution" | "notes"> | null | undefined,
): string | null {
  if (!o) return null;
  const a = o.attribution;
  if (a) {
    const tail = [a.author, a.license].filter(Boolean).join(", ");
    return `Footage: ${a.title}${tail ? ` — ${tail}` : ""}`;
  }
  for (const n of o.notes ?? []) {
    const m = ATTR_NOTE.exec(n);
    if (m) return `Footage: ${m[2].trim()}`;
  }
  return null;
}

/** Overlay older than this (ms since receipt) is drawn as stale. */
export const OVERLAY_STALE_MS = 1500;
const SPEED_HISTORY = 48;

export interface OnDemandSource {
  start(store: VisionStore): void;
  stop(): void;
}

/** Latest overlay plus small per-track histories (sparklines). Imperative pub/sub. */
export class VisionStore {
  latest: VisionOverlay | null = null;
  /** performance.now() when `latest` arrived. */
  recvAt = 0;
  /** Count of overlays received from the backend (not the synthetic source). */
  backendCount = 0;
  readonly speeds = new Map<string, number[]>();
  private listeners = new Set<(o: VisionOverlay, at: number) => void>();
  private holders = 0;

  constructor(readonly onDemand: OnDemandSource | null = null) {}

  get synthetic(): boolean {
    return this.onDemand !== null;
  }

  /** Accepts a raw stream payload; ignores it when invalid. */
  pushRaw(raw: unknown, now = nowMs()): void {
    const o = normalizeOverlay(raw);
    if (o) this.push(o, now);
  }

  push(o: VisionOverlay, now = nowMs()): void {
    if (!o.synthetic) this.backendCount += 1;
    this.latest = o;
    this.recvAt = now;
    const seen = new Set<string>();
    for (const t of o.tracks) {
      seen.add(t.track_id);
      const h = this.speeds.get(t.track_id) ?? [];
      h.push(Math.hypot(t.velocity[0], t.velocity[1]));
      if (h.length > SPEED_HISTORY) h.splice(0, h.length - SPEED_HISTORY);
      this.speeds.set(t.track_id, h);
    }
    for (const id of this.speeds.keys()) if (!seen.has(id)) this.speeds.delete(id);
    for (const l of this.listeners) l(o, now);
  }

  subscribe(fn: (o: VisionOverlay, at: number) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /** Starts the on-demand (synthetic) source while at least one view holds it. */
  acquire(): () => void {
    this.holders += 1;
    if (this.holders === 1) this.onDemand?.start(this);
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.holders -= 1;
      if (this.holders === 0) this.onDemand?.stop();
    };
  }

  isStale(now = nowMs()): boolean {
    return this.latest === null || now - this.recvAt > OVERLAY_STALE_MS;
  }
}

export function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}
