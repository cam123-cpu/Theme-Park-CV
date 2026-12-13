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
  ArticleTrackStatus,
  AuditEventType,
  CameraStatus,
  CheckStatus,
  DispatchDecision,
  EvidenceSource,
  GateState,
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
export function checkMeta(status: CheckStatus, opts?: { verifying?: boolean; override?: boolean }): StatusMeta {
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
  DISPATCHING: { label: "DISPATCHING", headline: "DISPATCHING", icon: "arrow", tone: "info", pattern: "none" },
  CYCLE_RUNNING: { label: "CYCLE RUNNING", headline: "CYCLE RUNNING", icon: "cycle", tone: "info", pattern: "none" },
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

export function isOverridden(check: { source: EvidenceSource; evidence: { note: string | null } | null }): boolean {
  return check.source === "OPERATOR_CONFIRMED" && !!check.evidence?.note && /override/i.test(check.evidence.note);
}
