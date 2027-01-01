/**
 * TypeScript mirror of backend/app/domain/models.py (ClearToDispatch contracts v1, FROZEN).
 * Field names are kept identical (snake_case). Enums are string-literal unions, with
 * runtime value arrays so tests can assert exhaustive mappings.
 */

export const SCHEMA_VERSION = "1.0.0";

export type Point = [number, number];
export type Polygon = Point[];

// ---------------------------------------------------------------- enums

export const STATION_STATES = [
  "IDLE",
  "LOADING",
  "CHECKING",
  "READY",
  "DISPATCHING",
  "CYCLE_RUNNING",
  "UNLOADING",
  "HOLD",
  "FAULT",
] as const;
export type StationState = (typeof STATION_STATES)[number];

export const CHECK_STATUSES = ["PASS", "WARN", "HOLD", "UNKNOWN", "NOT_APPLICABLE", "FAULT"] as const;
export type CheckStatus = (typeof CHECK_STATUSES)[number];

export const SEVERITIES = ["INFO", "WARNING", "CRITICAL"] as const;
export type Severity = (typeof SEVERITIES)[number];

export const EVIDENCE_SOURCES = [
  "SIMULATED_GROUND_TRUTH",
  "MODEL_INFERENCE",
  "OPERATOR_CONFIRMED",
  "SYSTEM_HEALTH",
] as const;
export type EvidenceSource = (typeof EVIDENCE_SOURCES)[number];

export const CHECK_SCOPES = ["SEAT", "CAR", "STATION", "CAMERA", "OPERATOR"] as const;
export type CheckScope = (typeof CHECK_SCOPES)[number];

export const DISPATCH_DECISIONS = ["CLEAR", "PENDING", "HOLD", "FAULT"] as const;
export type DispatchDecision = (typeof DISPATCH_DECISIONS)[number];

export const RUN_MODES = ["SIMULATOR", "VIDEO"] as const;
export type RunMode = (typeof RUN_MODES)[number];

export const OCCUPANCIES = ["OCCUPIED", "EMPTY", "UNKNOWN"] as const;
export type Occupancy = (typeof OCCUPANCIES)[number];

export const POSTURES = [
  "UPRIGHT",
  "SLUMPED",
  "LEANING_OUT",
  "ARMS_RAISED",
  "STANDING",
  "MISSING",
  "UNKNOWN",
] as const;
export type Posture = (typeof POSTURES)[number];

export const RESTRAINT_STATES = ["OPEN", "PARTIAL", "CLOSED", "LOCKED", "UNKNOWN"] as const;
export type RestraintState = (typeof RESTRAINT_STATES)[number];

export const BELT_STATES = ["BUCKLED", "UNBUCKLED", "NOT_VISIBLE", "NOT_APPLICABLE"] as const;
export type BeltState = (typeof BELT_STATES)[number];

export const GATE_STATES = ["OPEN", "CLOSING", "CLOSED", "OBSTRUCTED", "UNKNOWN"] as const;
export type GateState = (typeof GATE_STATES)[number];

export const ARTICLE_CLASSES = [
  "PHONE",
  "HAT",
  "BAG",
  "BOTTLE",
  "CAMERA",
  "KEYS",
  "SUNGLASSES",
  "PLUSH",
  "FOOD_CONTAINER",
  "UMBRELLA",
  "CLOTHING",
  "UNKNOWN_HANDHELD",
] as const;
export type ArticleClass = (typeof ARTICLE_CLASSES)[number];

export const ARTICLE_LOCATIONS = [
  "HAND",
  "LAP",
  "FEET",
  "HEAD",
  "OPEN_BAG",
  "OPEN_POCKET",
  "HANGING",
  "STORAGE_BIN",
  "ZIPPERED_POUCH",
  "LOCKER",
  "PLATFORM",
  "RESTRICTED_ZONE",
  "EXIT_PATH",
  "SEAT_UNSPECIFIED",
  "UNKNOWN",
] as const;
export type ArticleLocation = (typeof ARTICLE_LOCATIONS)[number];

export const SECURED_STATES = ["UNSECURED", "SECURED", "OPERATOR_REMOVED", "AMBIGUOUS", "NOT_PRESENT"] as const;
export type SecuredState = (typeof SECURED_STATES)[number];

export const ARTICLE_TRACK_STATUSES = ["PENDING_WARNING", "HOLD", "RECHECK", "CLEARED", "ALLOWED"] as const;
export type ArticleTrackStatus = (typeof ARTICLE_TRACK_STATUSES)[number];

export const ZONE_TYPES = [
  "PLATFORM",
  "STORAGE_BIN",
  "RESTRICTED",
  "EXIT_PATH",
  "OPERATOR_STATION",
  "TRAIN",
] as const;
export type ZoneType = (typeof ZONE_TYPES)[number];

export const PERSON_ROLES = ["OPERATOR", "GUEST", "UNKNOWN"] as const;
export type PersonRole = (typeof PERSON_ROLES)[number];

export const OPERATOR_GESTURES = ["NONE", "VISUAL_CHECK"] as const;
export type OperatorGesture = (typeof OPERATOR_GESTURES)[number];

export const CAMERA_STATUSES = ["OK", "DEGRADED", "STALE", "FAILED"] as const;
export type CameraStatus = (typeof CAMERA_STATUSES)[number];

export const OPERATOR_ACTION_TYPES = [
  "CONFIRM_CLEAR",
  "DISPATCH",
  "BEGIN_CHECKS",
  "ACKNOWLEDGE",
  "GUEST_SECURED_ITEM",
  "OPERATOR_REMOVED_ITEM",
  "FALSE_DETECTION_CONFIRMED",
  "OVERRIDE",
] as const;
export type OperatorActionType = (typeof OPERATOR_ACTION_TYPES)[number];

export const AUDIT_EVENT_TYPES = [
  "RUN_STARTED",
  "RUN_ENDED",
  "CONFIG_LOADED",
  "SCENARIO_LOADED",
  "CHECK_TRANSITION",
  "STATE_TRANSITION",
  "DECISION_CHANGED",
  "ARTICLE_TRANSITION",
  "OPERATOR_ACTION",
  "OPERATOR_ACTION_REJECTED",
  "DISPATCH",
  "CYCLE_EVENT",
  "SYSTEM_HEALTH",
  "FAULT_INJECTED",
  "FAULT_CLEARED",
  "EVIDENCE_SNAPSHOT",
] as const;
export type AuditEventType = (typeof AUDIT_EVENT_TYPES)[number];

export type ScenarioCategory =
  | "baseline"
  | "restraint"
  | "loose_article"
  | "station"
  | "system"
  | "operator"
  | "combined";

// ---------------------------------------------------------------- geometry

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Keypoint {
  name: string;
  x: number;
  y: number;
  confidence: number;
}

// ---------------------------------------------------------------- evaluation outputs

export interface StabilityInfo {
  consecutive_pass: number;
  required: number;
  verifying: boolean;
}

export interface EvidenceRef {
  snapshot_id: string | null;
  frame_id: number | null;
  bboxes: BBox[];
  object_ids: string[];
  note: string | null;
}

/** One camera's view of a check (multi-camera backends). */
export interface CheckCameraView {
  camera_id: string;
  status: CheckStatus;
  confidence: number | null;
  usable: boolean;
  note: string | null;
}

export interface StationCheck {
  check_id: string;
  name: string;
  scope: CheckScope;
  kind: string;
  subject_id: string | null;
  status: CheckStatus;
  raw_status: CheckStatus;
  severity: Severity;
  confidence: number | null;
  source: EvidenceSource;
  timestamp: number;
  frame_id: number;
  explanation: string;
  recommended_action: string;
  blocks_dispatch: boolean;
  rule_id: string;
  policy_version: string;
  stability: StabilityInfo;
  evidence: EvidenceRef | null;
  candidate_seats: string[];
  /** Per-camera evidence for this check (optional; multi-camera backends only). */
  views?: CheckCameraView[];
}

export type HighlightKind = "seat" | "zone" | "gate" | "camera" | "operator" | "article" | "train";

export interface HighlightTarget {
  kind: HighlightKind;
  ids: string[];
  bbox: BBox | null;
}

export interface BlockingReason {
  rank: number;
  check_id: string;
  scope: CheckScope;
  subject_id: string | null;
  status: CheckStatus;
  severity: Severity;
  title: string;
  explanation: string;
  recommended_action: string;
  source: EvidenceSource;
  confidence: number | null;
  highlight: HighlightTarget;
}

export interface ConfidencePoint {
  t: number;
  confidence: number;
}

export interface ArticleTransition {
  t: number;
  frame_id: number;
  from_state: SecuredState | null;
  to_state: SecuredState;
  from_location: ArticleLocation | null;
  to_location: ArticleLocation;
  from_status: ArticleTrackStatus | null;
  to_status: ArticleTrackStatus;
  reason: string;
}

export interface LooseArticleTrack {
  track_id: string;
  article_class: ArticleClass;
  raw_label: string;
  secured_state: SecuredState;
  location: ArticleLocation;
  status: ArticleTrackStatus;
  seat_id: string | null;
  candidate_seats: string[];
  car: number | null;
  row: number | null;
  zone_id: string | null;
  zone_type: ZoneType | null;
  rider_track_id: string | null;
  bbox: BBox | null;
  confidence: number;
  confidence_history: ConfidencePoint[];
  first_seen: number;
  last_seen: number;
  persistence_frames: number;
  stable_clear_frames: number;
  blocks_dispatch: boolean;
  policy_rule: string;
  explanation: string;
  clear_actions: string[];
  needs_human_confirmation: boolean;
  operator_resolution: OperatorActionType | null;
  source: EvidenceSource;
  source_object_id: string | null;
  evidence_frame_id: number | null;
  history: ArticleTransition[];
}

export interface CheckTransition {
  check_id: string;
  from_status: CheckStatus | null;
  to_status: CheckStatus;
  t: number;
  frame_id: number;
  explanation: string;
  source: EvidenceSource;
  confidence: number | null;
}

export interface SeatView {
  seat_id: string;
  car: number;
  row: number;
  seat: number;
  occupancy: Occupancy;
  posture: Posture;
  restraint: RestraintState;
  belt: BeltState;
  articles: string[];
  status: CheckStatus;
  confidence: number | null;
  check_ids: string[];
  summary: string;
  source: EvidenceSource;
}

// ---------------------------------------------------------------- operator / audit

export interface OperatorAction {
  action_type: OperatorActionType;
  operator_id: string;
  timestamp: number;
  target_id: string | null;
  reason: string | null;
}

export interface OperatorActionResult {
  accepted: boolean;
  message: string;
  action: OperatorAction;
}

export interface StateTransition {
  from_state: StationState;
  to_state: StationState;
  t: number;
  reason: string;
}

export interface AuditEvent {
  seq: number;
  run_id: string;
  timestamp: number;
  frame_id: number | null;
  event_type: AuditEventType;
  source: EvidenceSource;
  summary: string;
  data: Record<string, unknown>;
  source_version: string;
  config_hash: string;
  snapshot_id: string | null;
  prev_hash: string;
  hash: string;
}

// ---------------------------------------------------------------- scene render

export interface SceneRider {
  seat_id: string;
  occupied: boolean;
  posture: Posture;
  restraint: RestraintState;
  belt: BeltState;
  bbox: BBox | null;
  palette: number;
}

export interface SceneArticle {
  object_id: string;
  article_class: ArticleClass;
  bbox: BBox;
  location: ArticleLocation;
  secured: boolean;
}

export interface SceneGate {
  gate_id: string;
  polygon: Polygon;
  state: GateState;
}

export interface SceneZone {
  zone_id: string;
  zone_type: ZoneType;
  name: string;
  polygon: Polygon;
}

export interface ScenePerson {
  track_id: string;
  role: PersonRole;
  bbox: BBox;
  gesture: OperatorGesture;
}

export interface SceneRender {
  width: number;
  height: number;
  seat_polygons: Record<string, Polygon>;
  zones: SceneZone[];
  gates: SceneGate[];
  riders: SceneRider[];
  articles: SceneArticle[];
  persons: ScenePerson[];
  train_offset_x: number;
  train_visible: boolean;
  lighting: number;
  occluders: BBox[];
  camera_frozen: boolean;
  /** Multi-camera render info (optional; shape owned by the backend). */
  camera_views?: unknown;
  phase: string;
}

// ---------------------------------------------------------------- snapshot

export interface SystemHealthView {
  camera_status: CameraStatus;
  frame_age_ms: number;
  fps: number;
  inference_latency_ms: number;
  processing_ms: number;
  model_name: string;
  model_version: string;
  model_available: boolean;
  stream_clients: number;
}

export interface AvailableActions {
  can_confirm: boolean;
  can_dispatch: boolean;
  confirm_disabled_reason: string | null;
  dispatch_disabled_reason: string | null;
}

/** Counts for the screen. Totals are of this run. Nothing here is about one person, and no check reads it. */
export interface RideData {
  source: string;
  /** null without a good picture. */
  people_now: number | null;
  seats_unsure: number;
  seats: number;
  rides: number;
  people_total: number;
  unsure_total: number;
  last_people: number | null;
  last_seconds: number | null;
  not_saved: number;
}

/** What scripts/ride_watch.py sees right now (GET /api/ride-watch). */
export interface RideWatchNow {
  name: string;
  source: "camera" | "clip";
  running: boolean;
  updated: number;
  passes: number;
  lost: boolean;
  unsure: number;
  not_watched_s: number;
  slow: boolean;
  not_saved: number;
  per_hour: number | null;
  last_seconds: number | null;
  shake: number | null;
  word: "LEARNING" | "AS USUAL" | "CHECKING" | "MORE THAN USUAL" | "NOT MEASURED" | null;
  why: string | null;
}

export interface StationSnapshot {
  schema_version: string;
  run_id: string;
  mode: RunMode;
  scenario_id: string | null;
  frame_id: number;
  timestamp: number;
  station_state: StationState;
  decision: DispatchDecision;
  operator_confirmed: boolean;
  state_reason: string;
  seats: SeatView[];
  checks: StationCheck[];
  blocking_reasons: BlockingReason[];
  articles: LooseArticleTrack[];
  pending_warnings: string[];
  scene: SceneRender | null;
  video_stream_url: string | null;
  health: SystemHealthView;
  actions: AvailableActions;
  active_faults: string[];
  source_version: string;
  config_version: string;
  config_hash: string;
  policy_version: string;
  paused: boolean;
  speed: number;
  last_event_seq: number;
  /** Multi-camera (optional; absent from older backends). */
  camera_ids?: string[];
  ride_data?: RideData | null;
}

// ---------------------------------------------------------------- scenarios

export interface ScenarioEvent {
  t: number;
  action: string;
  params: Record<string, unknown>;
}

export interface ScenarioExpectation {
  decision: DispatchDecision;
  blocking_checks: string[];
  settle_by_s: number;
  article_seats: Record<string, string | null>;
  notes: string;
}

export interface ScenarioDefinition {
  scenario_id: string;
  title: string;
  description: string;
  category: ScenarioCategory;
  seed: number;
  duration_s: number;
  initial: Record<string, unknown>;
  timeline: ScenarioEvent[];
  expected: ScenarioExpectation;
  checkpoints: Record<string, unknown>[];
}

// ---------------------------------------------------------------- config (subset used by UI)

export interface ZoneConfig {
  zone_id: string;
  zone_type: ZoneType;
  name: string;
  polygon: Polygon;
}

export interface GateConfig {
  gate_id: string;
  name: string;
  polygon: Polygon;
}

export interface CameraConfig {
  camera_id: string;
  name: string;
  kind: "simulated" | "video" | "webcam";
  width: number;
  height: number;
  seat_regions: Record<string, Polygon>;
  zones: ZoneConfig[];
  gates: GateConfig[];
}

export interface LayoutConfig {
  cars: number;
  rows_per_car: number;
  seats_per_row: number;
}

export interface RideConfig {
  config_version: string;
  ride_name: string;
  station_name: string;
  layout: LayoutConfig;
  cameras: CameraConfig[];
  primary_camera_simulator: string;
  primary_camera_video: string;
  policy_version: string;
  [key: string]: unknown;
}

// ---------------------------------------------------------------- runs

export interface RunSummary {
  run_id: string;
  mode: RunMode;
  scenario_id: string | null;
  video_source: string | null;
  started_at: number;
  ended_at: number | null;
  frames: number;
  events: number;
  dispatches: number;
  holds: number;
  final_state: StationState | null;
  config_hash: string;
  source_version: string;
  chain_valid: boolean | null;
}

// ---------------------------------------------------------------- helpers

export function seatId(car: number, row: number, seat: number): string {
  return `C${car}-R${row}-S${seat}`;
}

export function parseSeatId(value: string): [number, number, number] | null {
  const m = /^C(\d+)-R(\d+)-S(\d+)$/.exec(value);
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

// ---------------------------------------------------------------- vision overlay (VIDEO mode, optional)
//
// Structured per-frame tracking data pushed over the stream as {"type":"vision","data":VisionOverlay}
// (≤15 Hz). Every field is treated as optional by the UI: see lib/vision.ts normalizeOverlay().
// The overlay is display data only — seat `status` is the backend's per-seat verdict, rendered as-is.

export type OverlayTrackKind = "person" | "object";
export type OverlaySeatStatus = "PASS" | "WARN" | "HOLD" | "UNKNOWN" | "EMPTY";
export type OverlayFlag = "arm_raised" | "leaning_out" | "standing" | "phone_in_hand" | "new" | "lost";

/** [x, y, score] in frame pixels; 17 entries in COCO order. */
export type OverlayKeypoint = [number, number, number];

export interface OverlayTrack {
  /** Tracker id, e.g. "P12" (numbers from older producers are stringified). */
  track_id: string;
  kind: OverlayTrackKind;
  label: string;
  article_class: string | null;
  /** [x1, y1, x2, y2] in frame pixels. */
  bbox: [number, number, number, number];
  conf: number;
  /** px/s in frame coordinates. */
  velocity: [number, number];
  trail: Point[];
  keypoints: OverlayKeypoint[] | null;
  seat_id: string | null;
  /** Known flags plus any future strings (rendered as text). */
  flags: string[];
  age_frames: number;
}

/** Raw model scores for the bench screen. Display only: no check reads them. */
export interface SeatReadings {
  /** null = no usable score for this frame (or no model, when the gate is null too). */
  restraint_probs: Record<string, number> | null;
  restraint_gate: string | null;
  /** What the app itself decided from the scores on this frame, or null (an older backend). */
  restraint_state: string | null;
  /** The model file is in the models folder but could not be loaded: not the same as "no model yet". */
  restraint_not_loaded: boolean;
  belt_probs: Record<string, number> | null;
  belt_gate: string | null;
  belt_state: string | null;
  belt_not_loaded: boolean;
  /** The phone model's own score for the hands at this seat, or null. A phone it is sure about is a box in `tracks`. */
  phone_score: number | null;
  /** It has not looked at every hand at this seat lately: a hidden hand, or a helper it did not get to. */
  phone_hands_unseen: boolean;
  /** null = there is no phone model: only the general object detector looks for phones. */
  phone_gate: string | null;
  phone_not_loaded: boolean;
  /** Why this seat cannot be read on this frame, or null. */
  blocked: string | null;
  unsure: string | null;
}

export interface OverlaySeat {
  seat_id: string;
  polygon: Polygon;
  status: OverlaySeatStatus;
  /** Person track id of the occupant. */
  occupant: string | null;
  readings?: SeatReadings | null;
}

export interface OverlayModel {
  detector: string;
  pose: string | null;
  tracker: string;
}

export interface FootageAttribution {
  title: string;
  author: string | null;
  license: string | null;
  url: string | null;
}

export interface VisionOverlay {
  camera_id: string;
  frame_id: number;
  t: number;
  width: number;
  height: number;
  fps: number;
  latency_ms: number;
  model: OverlayModel;
  tracks: OverlayTrack[];
  seats: OverlaySeat[];
  notes: string[];
  /** Optional clip attribution (data/clips/manifest.json via the backend), if provided. */
  attribution?: FootageAttribution | null;
  /** UI-only marker set by the in-browser synthetic generator (never sent by the backend). */
  synthetic?: boolean;
}
