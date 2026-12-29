/**
 * Presentation mapping for backend enums. Every value has an icon AND a text label
 * so state is never conveyed by colour alone. Tones map to CSS variables:
 *   ok      verified pass (the only green)
 *   warn    pending / verifying / warning
 *   crit    hold
 *   fault   system fault (red + distinct stripe pattern)
 *   info    active, non-safety states (loading, dispatching)
 *   muted   unknown / empty / inactive
 *   override operator override (purple)
 */
import type {
  ArticleClass,
  ArticleLocation,
  ArticleTrackStatus,
  AuditEventType,
  CameraStatus,
  CheckStatus,
  DispatchDecision,
  EvidenceSource,
  GateState,
  LooseArticleTrack,
  SecuredState,
  StationState,
} from "./contracts";

export type Tone = "ok" | "warn" | "crit" | "fault" | "info" | "muted" | "override";

export type IconName =
  | "check"
  | "warn"
  | "stop"
  | "bolt"
  | "question"
  | "dash"
  | "hourglass"
  | "load"
  | "arrow"
  | "cycle"
  | "unload"
  | "idle"
  | "lock"
  | "eye"
  | "camera"
  | "gate"
  | "person"
  | "train"
  | "cpu"
  | "zone"
  | "box"
  | "hand"
  | "user"
  | "sim"
  | "chain"
  | "play"
  | "pause"
  | "reset"
  | "close"
  | "chevronLeft"
  | "chevronRight"
  | "download"
  | "file"
  | "video"
  | "upload"
  | "replay"
  | "shield"
  | "recheck"
  | "signal";

export interface StatusMeta {
  label: string;
  icon: IconName;
  tone: Tone;
  /** Visual pattern so states differ without colour. */
  pattern: "solid" | "stripe" | "hatch" | "dots" | "none" | "fault";
}

export const CHECK_STATUS_META: Record<CheckStatus, StatusMeta> = {
  PASS: { label: "PASS", icon: "check", tone: "ok", pattern: "solid" },
  WARN: { label: "WARN", icon: "warn", tone: "warn", pattern: "stripe" },
  HOLD: { label: "HOLD", icon: "stop", tone: "crit", pattern: "hatch" },
  UNKNOWN: { label: "UNKNOWN", icon: "question", tone: "muted", pattern: "dots" },
  NOT_APPLICABLE: { label: "N/A", icon: "dash", tone: "muted", pattern: "none" },
  FAULT: { label: "FAULT", icon: "bolt", tone: "fault", pattern: "fault" },
};

/** A WARN that is blocking and verifying is shown as "VERIFYING" (amber). */
export function checkMeta(
  status: CheckStatus,
  opts?: { verifying?: boolean; override?: boolean },
): StatusMeta {
  if (opts?.override && status === "PASS") {
    return { label: "OVERRIDDEN", icon: "user", tone: "override", pattern: "stripe" };
  }
  if (status === "WARN" && opts?.verifying) {
    return { label: "VERIFYING", icon: "hourglass", tone: "warn", pattern: "stripe" };
  }
  return CHECK_STATUS_META[status];
}

export interface StateMeta extends StatusMeta {
  /** Big banner headline. */
  headline: string;
}

export const STATION_STATE_META: Record<StationState, StateMeta> = {
  IDLE: { label: "IDLE", headline: "IDLE", icon: "idle", tone: "muted", pattern: "none" },
  LOADING: { label: "LOADING", headline: "LOADING", icon: "load", tone: "info", pattern: "none" },
  CHECKING: { label: "CHECKING", headline: "CHECKING", icon: "hourglass", tone: "warn", pattern: "stripe" },
  READY: { label: "READY", headline: "READY", icon: "check", tone: "ok", pattern: "solid" },
  DISPATCHING: {
    label: "DISPATCHING",
    headline: "DISPATCHING",
    icon: "arrow",
    tone: "info",
    pattern: "none",
  },
  CYCLE_RUNNING: {
    label: "CYCLE RUNNING",
    headline: "ON CIRCUIT",
    icon: "cycle",
    tone: "info",
    pattern: "none",
  },
  UNLOADING: { label: "UNLOADING", headline: "UNLOADING", icon: "unload", tone: "info", pattern: "none" },
  HOLD: { label: "HOLD", headline: "HOLD", icon: "stop", tone: "crit", pattern: "hatch" },
  FAULT: { label: "FAULT", headline: "FAULT", icon: "bolt", tone: "fault", pattern: "fault" },
};

export const DECISION_META: Record<DispatchDecision, StatusMeta> = {
  CLEAR: { label: "CLEAR", icon: "check", tone: "ok", pattern: "solid" },
  PENDING: { label: "PENDING", icon: "hourglass", tone: "warn", pattern: "stripe" },
  HOLD: { label: "HOLD", icon: "stop", tone: "crit", pattern: "hatch" },
  FAULT: { label: "FAULT", icon: "bolt", tone: "fault", pattern: "fault" },
};

export interface SourceMeta {
  label: string;
  short: string;
  icon: IconName;
  cls: string;
  description: string;
}

export const SOURCE_META: Record<EvidenceSource, SourceMeta> = {
  SIMULATED_GROUND_TRUTH: {
    label: "SIMULATED GROUND TRUTH",
    short: "SIM",
    icon: "sim",
    cls: "src-sim",
    description: "Simulator ground truth with simulated confidence — not a model output",
  },
  MODEL_INFERENCE: {
    label: "MODEL INFERENCE",
    short: "MODEL",
    icon: "cpu",
    cls: "src-model",
    description: "Computer-vision model inference on camera frames",
  },
  OPERATOR_CONFIRMED: {
    label: "OPERATOR CONFIRMED",
    short: "OPERATOR",
    icon: "user",
    cls: "src-operator",
    description: "Confirmed by a human operator — not a vision pass",
  },
  SYSTEM_HEALTH: {
    label: "SYSTEM HEALTH",
    short: "SYSTEM",
    icon: "signal",
    cls: "src-system",
    description: "Camera, stream or model health monitoring",
  },
};

export const CAMERA_STATUS_META: Record<CameraStatus, StatusMeta> = {
  OK: { label: "CAMERA OK", icon: "camera", tone: "ok", pattern: "solid" },
  DEGRADED: { label: "CAMERA DEGRADED", icon: "camera", tone: "warn", pattern: "stripe" },
  STALE: { label: "CAMERA STALE", icon: "camera", tone: "fault", pattern: "fault" },
  FAILED: { label: "CAMERA FAILED", icon: "camera", tone: "fault", pattern: "fault" },
};

export const GATE_STATE_META: Record<GateState, StatusMeta> = {
  OPEN: { label: "OPEN", icon: "gate", tone: "crit", pattern: "hatch" },
  CLOSING: { label: "CLOSING", icon: "gate", tone: "warn", pattern: "stripe" },
  CLOSED: { label: "CLOSED", icon: "gate", tone: "ok", pattern: "solid" },
  OBSTRUCTED: { label: "OBSTRUCTED", icon: "gate", tone: "crit", pattern: "hatch" },
  UNKNOWN: { label: "UNKNOWN", icon: "question", tone: "muted", pattern: "dots" },
};

export const ARTICLE_STATUS_META: Record<ArticleTrackStatus, StatusMeta> = {
  PENDING_WARNING: { label: "PENDING WARNING", icon: "warn", tone: "warn", pattern: "stripe" },
  HOLD: { label: "HOLD", icon: "stop", tone: "crit", pattern: "hatch" },
  RECHECK: { label: "RECHECK", icon: "recheck", tone: "warn", pattern: "stripe" },
  CLEARED: { label: "CLEARED", icon: "check", tone: "ok", pattern: "solid" },
  ALLOWED: { label: "ALLOWED", icon: "check", tone: "muted", pattern: "none" },
};

export const SECURED_STATE_META: Record<SecuredState, { label: string; tone: Tone }> = {
  UNSECURED: { label: "UNSECURED", tone: "crit" },
  SECURED: { label: "SECURED", tone: "ok" },
  OPERATOR_REMOVED: { label: "REMOVED BY OPERATOR", tone: "muted" },
  AMBIGUOUS: { label: "AMBIGUOUS", tone: "warn" },
  NOT_PRESENT: { label: "NOT PRESENT", tone: "muted" },
};

export type EventFilter = "all" | "checks" | "state" | "articles" | "operator" | "system";

export const EVENT_FILTERS: { id: EventFilter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "checks", label: "Checks" },
  { id: "state", label: "State" },
  { id: "articles", label: "Articles" },
  { id: "operator", label: "Operator" },
  { id: "system", label: "System" },
];

export const EVENT_GROUP: Record<AuditEventType, Exclude<EventFilter, "all">> = {
  RUN_STARTED: "system",
  RUN_ENDED: "system",
  CONFIG_LOADED: "system",
  SCENARIO_LOADED: "system",
  CHECK_TRANSITION: "checks",
  STATE_TRANSITION: "state",
  DECISION_CHANGED: "state",
  ARTICLE_TRANSITION: "articles",
  OPERATOR_ACTION: "operator",
  OPERATOR_ACTION_REJECTED: "operator",
  DISPATCH: "state",
  CYCLE_EVENT: "state",
  SYSTEM_HEALTH: "system",
  FAULT_INJECTED: "system",
  FAULT_CLEARED: "system",
  EVIDENCE_SNAPSHOT: "checks",
};

export const EVENT_TYPE_LABEL: Record<AuditEventType, string> = {
  RUN_STARTED: "RUN START",
  RUN_ENDED: "RUN END",
  CONFIG_LOADED: "CONFIG",
  SCENARIO_LOADED: "SCENARIO",
  CHECK_TRANSITION: "CHECK",
  STATE_TRANSITION: "STATE",
  DECISION_CHANGED: "DECISION",
  ARTICLE_TRANSITION: "ARTICLE",
  OPERATOR_ACTION: "OPERATOR",
  OPERATOR_ACTION_REJECTED: "REJECTED",
  DISPATCH: "DISPATCH",
  CYCLE_EVENT: "CYCLE",
  SYSTEM_HEALTH: "HEALTH",
  FAULT_INJECTED: "FAULT INJ",
  FAULT_CLEARED: "FAULT CLR",
  EVIDENCE_SNAPSHOT: "EVIDENCE",
};

export function eventMatches(type: AuditEventType, filter: EventFilter): boolean {
  return filter === "all" || EVENT_GROUP[type] === filter;
}

export function humanize(value: string | null | undefined): string {
  if (!value) return "—";
  return value.replace(/_/g, " ");
}

export function isOverridden(check: {
  source: EvidenceSource;
  evidence: { note: string | null } | null;
}): boolean {
  return (
    check.source === "OPERATOR_CONFIRMED" && !!check.evidence?.note && /override/i.test(check.evidence.note)
  );
}

// ---------------------------------------------------------------- presenter-friendly wording

/** Station states during which the train is away / not being verified. */
export const TRAIN_AWAY_STATES: readonly StationState[] = ["DISPATCHING", "CYCLE_RUNNING", "UNLOADING"];

export function isTrainAway(state: StationState | null | undefined): boolean {
  return !!state && TRAIN_AWAY_STATES.includes(state);
}

/** Simulator scene phases (SceneRender.phase) in plain words. */
export const SIM_PHASE_LABEL: Record<string, string> = {
  BOARDING: "Boarding",
  GATES_CLOSING: "Gates closing",
  OPERATOR_CHECK: "Operator check",
  READY_WAIT: "Train in station",
  DISPATCHED: "Train on circuit",
  RETURNING: "Train returning",
  UNLOADING: "Unloading",
};

export function simPhaseLabel(phase: string | null | undefined): string {
  if (!phase) return "—";
  return SIM_PHASE_LABEL[phase] ?? sentenceCase(phase);
}

function sentenceCase(v: string): string {
  const s = v.replace(/_/g, " ").toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Known snake_case identifiers that can leak into backend titles/explanations. */
const TERM_LABEL: Record<string, string> = {
  platform_objects: "platform objects",
  storage_bins: "storage bins",
  storage_bin: "storage bin",
  load_platform: "load platform",
  exit_platform: "exit platform",
  restricted_zone: "restricted zone",
  train_alignment: "train alignment",
  camera_freshness: "camera freshness",
  camera_quality: "camera quality",
  model_health: "model health",
  loose_article: "loose article",
  visual_check: "visual check",
  operator_station: "operator station",
};

/**
 * Replaces raw snake_case identifiers (e.g. "platform_objects") in free text with
 * words, and drops a trailing " — <subject>" that only repeats the label.
 */
export function humanizeText(text: string | null | undefined): string {
  if (!text) return "";
  let out = text.replace(/\b[a-z]+(?:_[a-z]+)+\b/g, (m) => TERM_LABEL[m] ?? m.replace(/_/g, " "));
  const parts = out.split(" — ");
  if (parts.length === 2 && parts[0].toLowerCase().startsWith(parts[1].toLowerCase())) out = parts[0];
  return out.charAt(0).toUpperCase() + out.slice(1);
}

/**
 * "Seat 2" for C1-R1-S2, as on the bench demo's picture and seat cards, when the whole ride is one row of one car.
 * On any other ride "Seat 2" could be several seats, so there the text stays as it is. A check's own name
 * (seat.C1-R1-S2.restraint) is never changed: people type and search for those.
 */
export function seatWords(text: string, seats: readonly { seat_id: string }[]): string {
  if (seats.length === 0 || !seats.every((s) => /^C1-R1-S\d+$/.test(s.seat_id))) return text;
  return text.replace(/(^|[^\w.-])(?:seat )?C1-R1-S(\d+)(?![\w-]|\.\w)/gi, "$1Seat $2");
}

export const ARTICLE_LOCATION_LABEL: Record<ArticleLocation, string> = {
  HAND: "in hand",
  LAP: "on lap",
  FEET: "at feet",
  HEAD: "on head",
  OPEN_BAG: "in open bag",
  OPEN_POCKET: "in open pocket",
  HANGING: "hanging",
  STORAGE_BIN: "in storage bin",
  ZIPPERED_POUCH: "in zipped pouch",
  LOCKER: "in locker",
  PLATFORM: "on platform",
  RESTRICTED_ZONE: "in restricted zone",
  EXIT_PATH: "on exit path",
  SEAT_UNSPECIFIED: "at seat",
  UNKNOWN: "location unknown",
};

/** Locations that only make sense while the item is with a rider at a seat. */
const SEAT_LOCATIONS: ReadonlySet<ArticleLocation> = new Set([
  "HAND",
  "LAP",
  "FEET",
  "HEAD",
  "OPEN_BAG",
  "OPEN_POCKET",
  "HANGING",
  "SEAT_UNSPECIFIED",
]);

/**
 * Presentation-only: a track that is between places (seat association dropped while
 * its location is still a seat-type location, or a RECHECK with no zone yet).
 */
export function isInTransit(
  t: Pick<LooseArticleTrack, "seat_id" | "location" | "status" | "zone_type">,
): boolean {
  if (t.seat_id === null && SEAT_LOCATIONS.has(t.location)) return true;
  return t.status === "RECHECK" && t.zone_type === null && t.seat_id === null;
}

/** "in hand", "in transit", "in storage bin"… */
export function articleWhere(
  t: Pick<LooseArticleTrack, "seat_id" | "location" | "status" | "zone_type">,
): string {
  return isInTransit(t) ? "in transit" : ARTICLE_LOCATION_LABEL[t.location];
}

export function articleClassLabel(c: ArticleClass): string {
  return c === "UNKNOWN_HANDHELD" ? "handheld item" : c.replace(/_/g, " ").toLowerCase();
}

/** Short secured-state words for seat cards. */
export const SECURED_SHORT: Record<SecuredState, string> = {
  UNSECURED: "loose",
  SECURED: "secured",
  OPERATOR_REMOVED: "removed",
  NOT_PRESENT: "gone",
  AMBIGUOUS: "unclear",
};

/** Short station-check labels that fit the narrow panel. */
export const CHECK_KIND_SHORT: Record<string, string> = {
  restricted_zone: "Restricted zone",
  platform_objects: "Platform objects",
  train_alignment: "Train alignment",
  operator: "Op. visual check",
  camera_freshness: "Cam freshness",
  camera_quality: "Cam quality",
  model_health: "Model health",
};
