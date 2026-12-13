/**
 * Realistic mock StationSnapshots used by tests and the `?mock=1` mode.
 * These emulate what the backend sends; they are hand-authored, not computed by the UI.
 */
import type {
  BBox,
  BeltState,
  BlockingReason,
  CheckStatus,
  EvidenceSource,
  GateState,
  LooseArticleTrack,
  Posture,
  RestraintState,
  SceneArticle,
  ScenePerson,
  SceneRender,
  SceneRider,
  SeatView,
  StationCheck,
  StationSnapshot,
} from "../lib/contracts";
import { parseSeatId } from "../lib/contracts";
import { GATES, SEAT_IDS, SEAT_POLYGONS, ZONES } from "./geometry";

const SIM: EvidenceSource = "SIMULATED_GROUND_TRUTH";
const SYS: EvidenceSource = "SYSTEM_HEALTH";
export const MOCK_RUN_ID = "run-20261213-0842-sim";
const T0 = 1_797_150_000; // epoch seconds (fixture base time)

type CheckPatch = Partial<StationCheck>;

interface SeatSpec {
  occupied?: boolean;
  posture?: Posture;
  restraint?: RestraintState;
  belt?: BeltState;
  checks?: Partial<Record<"occupancy" | "restraint" | "belt" | "posture" | "loose_article", CheckPatch>>;
  articles?: string[];
  summary?: string;
}

const SEVERITY_FOR: Record<CheckStatus, StationCheck["severity"]> = {
  PASS: "INFO",
  NOT_APPLICABLE: "INFO",
  WARN: "WARNING",
  UNKNOWN: "WARNING",
  HOLD: "CRITICAL",
  FAULT: "CRITICAL",
};

function check(id: string, base: Omit<CheckPatch, "check_id">, frame: number, t: number): StationCheck {
  const status = base.status ?? "PASS";
  return {
    check_id: id,
    name: base.name ?? id,
    scope: base.scope ?? "SEAT",
    kind: base.kind ?? "occupancy",
    subject_id: base.subject_id ?? null,
    status,
    raw_status: base.raw_status ?? status,
    severity: base.severity ?? SEVERITY_FOR[status],
    confidence: base.confidence === undefined ? 0.94 : base.confidence,
    source: base.source ?? SIM,
    timestamp: t,
    frame_id: frame,
    explanation: base.explanation ?? "Verified",
    recommended_action: base.recommended_action ?? "None",
    blocks_dispatch: base.blocks_dispatch ?? status !== "NOT_APPLICABLE",
    rule_id: base.rule_id ?? `rule.${base.kind ?? "check"}.v1`,
    policy_version: "policy-1.0.0",
    stability: base.stability ?? { consecutive_pass: 5, required: 5, verifying: false },
    evidence: base.evidence ?? null,
    candidate_seats: base.candidate_seats ?? [],
  };
}

const RANK: Record<CheckStatus, number> = { FAULT: 5, HOLD: 4, UNKNOWN: 3, WARN: 2, PASS: 1, NOT_APPLICABLE: 0 };

const verifying = (k: number, n = 5): CheckPatch => ({
  status: "WARN",
  raw_status: "PASS",
  severity: "WARNING",
  blocks_dispatch: true,
  stability: { consecutive_pass: k, required: n, verifying: true },
  explanation: `Verifying: ${k}/${n} stable frames`,
  recommended_action: "Wait for stable verification",
});

function seatChecks(id: string, spec: SeatSpec, frame: number, t: number): StationCheck[] {
  const occ = spec.occupied ?? true;
  const kinds = ["occupancy", "restraint", "belt", "posture", "loose_article"] as const;
  const defaults: Record<(typeof kinds)[number], CheckPatch> = {
    occupancy: {
      name: "Seat occupancy",
      explanation: occ ? "Rider detected in seat" : "Seat empty",
      confidence: 0.97,
    },
    restraint: {
      name: "Lap bar",
      explanation: occ ? `Lap bar ${spec.restraint ?? "LOCKED"} (indicator visible)` : "Empty seat — lap bar closed",
      confidence: 0.93,
    },
    belt: occ
      ? { name: "Seat belt", explanation: "Belt buckled", confidence: 0.9 }
      : { name: "Seat belt", status: "NOT_APPLICABLE", explanation: "Empty seat", confidence: null },
    posture: occ
      ? { name: "Rider posture", explanation: "Rider upright, within envelope", confidence: 0.91 }
      : { name: "Rider posture", status: "NOT_APPLICABLE", explanation: "Empty seat", confidence: null },
    loose_article: { name: "Loose articles", explanation: "No loose article associated with this seat", confidence: 0.95 },
  };
  return kinds.map((k) =>
    check(
      `seat.${id}.${k}`,
      {
        kind: k,
        scope: "SEAT",
        subject_id: id,
        rule_id: `seat.${k}.v1`,
        ...defaults[k],
        ...(spec.checks?.[k] ?? {}),
      },
      frame,
      t,
    ),
  );
}

function seatView(id: string, spec: SeatSpec, checks: StationCheck[]): SeatView {
  const [car, row, seat] = parseSeatId(id)!;
  const occ = spec.occupied ?? true;
  const worst = checks.reduce<CheckStatus>((w, c) => (RANK[c.status] > RANK[w] ? c.status : w), "NOT_APPLICABLE");
  const confs = checks.map((c) => c.confidence).filter((c): c is number => c !== null);
  const bad = checks.find((c) => c.status === worst && worst !== "PASS");
  return {
    seat_id: id,
    car,
    row,
    seat,
    occupancy: occ ? "OCCUPIED" : "EMPTY",
    posture: occ ? (spec.posture ?? "UPRIGHT") : "UNKNOWN",
    restraint: spec.restraint ?? (occ ? "LOCKED" : "CLOSED"),
    belt: occ ? (spec.belt ?? "BUCKLED") : "NOT_APPLICABLE",
    articles: spec.articles ?? [],
    status: worst,
    confidence: confs.length ? Math.min(...confs) : null,
    check_ids: checks.map((c) => c.check_id),
    summary: spec.summary ?? (bad ? bad.explanation : occ ? "Verified" : "Empty — verified"),
    source: SIM,
  };
}

function stationChecks(
  frame: number,
  t: number,
  patches: Record<string, CheckPatch> = {},
): StationCheck[] {
  const base: [string, CheckPatch][] = [
    ...GATES.map(
      (g): [string, CheckPatch] => [
        `station.gate.${g.gate_id}`,
        {
          name: `Air gate ${g.gate_id}`,
          scope: "STATION",
          kind: "gate",
          subject_id: g.gate_id,
          explanation: `${g.gate_id} closed`,
          confidence: 0.96,
          rule_id: "station.gate.v1",
        },
      ],
    ),
    [
      "station.restricted_zone",
      {
        name: "Restricted dispatch envelope",
        scope: "STATION",
        kind: "restricted_zone",
        subject_id: "dispatch_envelope",
        explanation: "No person inside the dispatch envelope",
        confidence: 0.95,
        rule_id: "station.restricted_zone.v1",
      },
    ],
    [
      "station.platform_objects",
      {
        name: "Platform objects",
        scope: "STATION",
        kind: "platform_objects",
        explanation: "No unattended objects on platform, exit path or envelope",
        confidence: 0.92,
        rule_id: "station.platform_objects.v1",
      },
    ],
    [
      "station.train_alignment",
      {
        name: "Train alignment",
        scope: "STATION",
        kind: "train_alignment",
        subject_id: "train",
        explanation: "Train present and aligned (offset 0 px)",
        confidence: 0.98,
        rule_id: "station.train_alignment.v1",
      },
    ],
    [
      "operator.visual_check",
      {
        name: "Operator visual check",
        scope: "OPERATOR",
        kind: "operator",
        subject_id: "op-1",
        explanation: "Operator VISUAL_CHECK gesture observed this cycle",
        confidence: 0.9,
        rule_id: "operator.visual_check.v1",
      },
    ],
    [
      "camera.sim_overhead.freshness",
      {
        name: "Camera freshness",
        scope: "CAMERA",
        kind: "camera_freshness",
        subject_id: "sim_overhead",
        source: SYS,
        explanation: "Frame age 42 ms, 10.0 fps",
        confidence: null,
        rule_id: "camera.freshness.v1",
      },
    ],
    [
      "camera.sim_overhead.quality",
      {
        name: "Camera quality",
        scope: "CAMERA",
        kind: "camera_quality",
        subject_id: "sim_overhead",
        source: SYS,
        explanation: "Lighting 0.98, global occlusion 0.00",
        confidence: null,
        rule_id: "camera.quality.v1",
      },
    ],
    [
      "model.health",
      {
        name: "Model health",
        scope: "CAMERA",
        kind: "model_health",
        subject_id: "sim_overhead",
        source: SYS,
        explanation: "station-sim/1.0.0 available",
        confidence: null,
        rule_id: "model.health.v1",
      },
    ],
  ];
  return base.map(([id, p]) => check(id, { ...p, ...(patches[id] ?? {}) }, frame, t));
}

function riderBox(id: string): BBox {
  const p = SEAT_POLYGONS[id];
  return { x1: p[0][0] + 28, y1: p[0][1] + 8, x2: p[0][0] + 102, y2: p[0][1] + 72 };
}

function scene(
  seats: Record<string, SeatSpec>,
  opts: {
    articles?: SceneArticle[];
    persons?: ScenePerson[];
    gates?: Partial<Record<string, GateState>>;
    lighting?: number;
    frozen?: boolean;
    phase?: string;
    offset?: number;
    occluders?: BBox[];
  } = {},
): SceneRender {
  const riders: SceneRider[] = SEAT_IDS.map((id, i) => {
    const s = seats[id] ?? {};
    const occ = s.occupied ?? true;
    return {
      seat_id: id,
      occupied: occ,
      posture: occ ? (s.posture ?? "UPRIGHT") : "UNKNOWN",
      restraint: s.restraint ?? (occ ? "LOCKED" : "CLOSED"),
      belt: occ ? (s.belt ?? "BUCKLED") : "NOT_APPLICABLE",
      bbox: occ ? riderBox(id) : null,
      palette: (i * 5) % 8,
    };
  });
  return {
    width: 1280,
    height: 720,
    seat_polygons: SEAT_POLYGONS,
    zones: ZONES.map((z) => ({ ...z })),
    gates: GATES.map((g) => ({ gate_id: g.gate_id, polygon: g.polygon, state: opts.gates?.[g.gate_id] ?? "CLOSED" })),
    riders,
    articles: opts.articles ?? [],
    persons: opts.persons ?? [
      { track_id: "op-1", role: "OPERATOR", bbox: { x1: 1196, y1: 540, x2: 1244, y2: 596 }, gesture: "VISUAL_CHECK" },
    ],
    train_offset_x: opts.offset ?? 0,
    train_visible: true,
    lighting: opts.lighting ?? 1,
    occluders: opts.occluders ?? [],
    camera_frozen: opts.frozen ?? false,
    phase: opts.phase ?? "CHECKING",
  };
}

interface BuildOpts {
  frame: number;
  state: StationSnapshot["station_state"];
  decision: StationSnapshot["decision"];
  reason: string;
  seats?: Record<string, SeatSpec>;
  station?: Record<string, CheckPatch>;
  blocking?: BlockingReason[];
  articles?: LooseArticleTrack[];
  pending?: string[];
  confirmed?: boolean;
  actions?: Partial<StationSnapshot["actions"]>;
  sceneOpts?: Parameters<typeof scene>[1];
  health?: Partial<StationSnapshot["health"]>;
  faults?: string[];
  scenario?: string;
}

export function buildSnapshot(o: BuildOpts): StationSnapshot {
  const t = T0 + o.frame / 10;
  const seats = o.seats ?? {};
  const seatViews: SeatView[] = [];
  const checks: StationCheck[] = [];
  for (const id of SEAT_IDS) {
    const sc = seatChecks(id, seats[id] ?? {}, o.frame, t);
    checks.push(...sc);
    seatViews.push(seatView(id, seats[id] ?? {}, sc));
  }
  checks.push(...stationChecks(o.frame, t, o.station));
  return {
    schema_version: "1.0.0",
    run_id: MOCK_RUN_ID,
    mode: "SIMULATOR",
    scenario_id: o.scenario ?? "baseline_all_clear",
    frame_id: o.frame,
    timestamp: t,
    station_state: o.state,
    decision: o.decision,
    operator_confirmed: o.confirmed ?? false,
    state_reason: o.reason,
    seats: seatViews,
    checks,
    blocking_reasons: o.blocking ?? [],
    articles: o.articles ?? [],
    pending_warnings: o.pending ?? [],
    scene: scene(seats, o.sceneOpts),
    video_stream_url: null,
    health: {
      camera_status: "OK",
      frame_age_ms: 42,
      fps: 10,
      inference_latency_ms: 1.8,
      processing_ms: 3.4,
      model_name: "station-sim",
      model_version: "1.0.0",
      model_available: true,
      stream_clients: 1,
      ...o.health,
    },
    actions: {
      can_confirm: false,
      can_dispatch: false,
      confirm_disabled_reason: "Decision is not CLEAR",
      dispatch_disabled_reason: "Station is not READY",
      ...o.actions,
    },
    active_faults: o.faults ?? [],
    source_version: "station-sim/1.0.0",
    config_version: "demo_coaster-1.0.0",
    config_hash: "9f2c4be1a07d63e5c1b8f0aa4d2e7c96b3e1f05d8a7c2b9e4f6a1d3c5b7e9f20",
    policy_version: "policy-1.0.0",
    paused: false,
    speed: 1,
    last_event_seq: 40,
  };
}

const reason = (
  rank: number,
  check_id: string,
  r: Omit<BlockingReason, "rank" | "check_id" | "source" | "confidence"> &
    Partial<Pick<BlockingReason, "source" | "confidence">>,
): BlockingReason => ({ rank, check_id, source: SIM, confidence: 0.9, ...r });

// ---------------------------------------------------------------- 1. verifying

export const verifyingSnapshot = buildSnapshot({
  frame: 182,
  state: "CHECKING",
  decision: "PENDING",
  reason: "Verifying 4 checks — seats turning green as evidence stabilises",
  seats: {
    "C1-R1-S2": { occupied: false },
    "C3-R2-S2": { occupied: false },
    "C2-R2-S1": { checks: { restraint: verifying(3) } },
    "C3-R1-S1": { checks: { restraint: verifying(1), belt: verifying(2) } },
    "C3-R2-S1": { checks: { belt: verifying(4) } },
  },
  station: { "operator.visual_check": verifying(2) },
  actions: { confirm_disabled_reason: "Still verifying: 5 checks not yet stable" },
});

// ---------------------------------------------------------------- 2. ready

export const readySnapshot = buildSnapshot({
  frame: 236,
  state: "READY",
  decision: "CLEAR",
  confirmed: true,
  reason: "All checks pass — operator confirmed. Ready to dispatch (simulated).",
  seats: { "C1-R1-S2": { occupied: false }, "C3-R2-S2": { occupied: false } },
  actions: {
    can_confirm: false,
    can_dispatch: true,
    confirm_disabled_reason: "Already confirmed",
    dispatch_disabled_reason: null,
  },
});

export const awaitingConfirmSnapshot = buildSnapshot({
  frame: 230,
  state: "CHECKING",
  decision: "CLEAR",
  reason: "All checks pass — awaiting operator confirmation",
  seats: { "C1-R1-S2": { occupied: false }, "C3-R2-S2": { occupied: false } },
  actions: {
    can_confirm: true,
    can_dispatch: false,
    confirm_disabled_reason: null,
    dispatch_disabled_reason: "Operator has not confirmed all clear",
  },
});

// ---------------------------------------------------------------- 3. HOLD lap bar

export const holdLapBarSnapshot = buildSnapshot({
  frame: 214,
  state: "HOLD",
  decision: "HOLD",
  scenario: "restraint_lap_bar_open",
  reason: "2 blocking checks — lap bar open at C2-R1-S2",
  seats: {
    "C1-R1-S2": { occupied: false },
    "C3-R2-S2": { occupied: false },
    "C2-R1-S2": {
      restraint: "OPEN",
      checks: {
        restraint: {
          status: "HOLD",
          raw_status: "HOLD",
          severity: "CRITICAL",
          confidence: 0.91,
          explanation: "Lap bar OPEN on occupied seat (conf 0.91)",
          recommended_action: "Close and lock the lap bar at C2-R1-S2, then re-verify",
          stability: { consecutive_pass: 0, required: 5, verifying: false },
          evidence: { snapshot_id: "snap-0214-a", frame_id: 214, bboxes: [], object_ids: [], note: null },
        },
      },
    },
  },
  station: {
    "operator.visual_check": {
      status: "UNKNOWN",
      raw_status: "UNKNOWN",
      confidence: null,
      explanation: "Operator visual check not observed this cycle",
      recommended_action: "Operator: walk the train and give the visual-check signal",
    },
  },
  sceneOpts: {
    persons: [{ track_id: "op-1", role: "OPERATOR", bbox: { x1: 1196, y1: 540, x2: 1244, y2: 596 }, gesture: "NONE" }],
  },
  blocking: [
    reason(1, "seat.C2-R1-S2.restraint", {
      scope: "SEAT",
      subject_id: "C2-R1-S2",
      status: "HOLD",
      severity: "CRITICAL",
      title: "Lap bar open — C2-R1-S2",
      explanation: "Lap bar OPEN on occupied seat (conf 0.91)",
      recommended_action: "Close and lock the lap bar, then re-verify",
      confidence: 0.91,
      highlight: { kind: "seat", ids: ["C2-R1-S2"], bbox: null },
    }),
    reason(2, "operator.visual_check", {
      scope: "OPERATOR",
      subject_id: "op-1",
      status: "UNKNOWN",
      severity: "WARNING",
      title: "Operator visual check not observed",
      explanation: "No VISUAL_CHECK gesture since loading completed",
      recommended_action: "Walk the train and give the visual-check signal",
      confidence: null,
      highlight: { kind: "operator", ids: ["op-1"], bbox: null },
    }),
  ],
  actions: { confirm_disabled_reason: "Decision is HOLD: 2 blocking checks" },
});

// ---------------------------------------------------------------- 4. HOLD loose phone

const phoneBox: BBox = { x1: 580, y1: 392, x2: 604, y2: 422 };
export const phoneTrack: LooseArticleTrack = {
  track_id: "art-0007",
  article_class: "PHONE",
  raw_label: "phone",
  secured_state: "UNSECURED",
  location: "HAND",
  status: "HOLD",
  seat_id: "C2-R1-S2",
  candidate_seats: ["C2-R1-S2"],
  car: 2,
  row: 1,
  zone_id: "train_bay",
  zone_type: "TRAIN",
  rider_track_id: "rider-C2-R1-S2",
  bbox: phoneBox,
  confidence: 0.88,
  confidence_history: Array.from({ length: 24 }, (_, i) => ({
    t: T0 + 19 + i * 0.1,
    confidence: Math.min(0.92, 0.42 + i * 0.03 + (i % 3) * 0.015),
  })),
  first_seen: T0 + 19,
  last_seen: T0 + 21.3,
  persistence_frames: 24,
  stable_clear_frames: 0,
  blocks_dispatch: true,
  policy_rule: "loose_article.class.PHONE.HOLD@launch_coaster",
  explanation: "Phone held in hand by rider at C2-R1-S2 — unsecured items are not permitted on a launch coaster",
  clear_actions: ["Guest stows phone in zippered pouch or storage bin", "Operator removes item to bin"],
  needs_human_confirmation: false,
  operator_resolution: null,
  source: SIM,
  source_object_id: "obj-phone-1",
  evidence_frame_id: 205,
  history: [
    {
      t: T0 + 19,
      frame_id: 190,
      from_state: null,
      to_state: "UNSECURED",
      from_location: null,
      to_location: "HAND",
      from_status: null,
      to_status: "PENDING_WARNING",
      reason: "First detection 0.42 below immediate-hold threshold 0.75",
    },
    {
      t: T0 + 19.3,
      frame_id: 193,
      from_state: "UNSECURED",
      to_state: "UNSECURED",
      from_location: "HAND",
      to_location: "HAND",
      from_status: "PENDING_WARNING",
      to_status: "HOLD",
      reason: "Persisted 3 frames — escalated to HOLD",
    },
  ],
};

const sunglassesTrack: LooseArticleTrack = {
  ...phoneTrack,
  track_id: "art-0009",
  article_class: "SUNGLASSES",
  raw_label: "sunglasses",
  location: "HEAD",
  status: "PENDING_WARNING",
  seat_id: "C1-R2-S1",
  candidate_seats: ["C1-R2-S1"],
  car: 1,
  row: 2,
  rider_track_id: "rider-C1-R2-S1",
  bbox: { x1: 372, y1: 300, x2: 398, y2: 314 },
  confidence: 0.46,
  confidence_history: [0.39, 0.44, 0.46].map((c, i) => ({ t: T0 + 21 + i * 0.1, confidence: c })),
  first_seen: T0 + 21,
  last_seen: T0 + 21.3,
  persistence_frames: 2,
  blocks_dispatch: false,
  policy_rule: "loose_article.class.SUNGLASSES.HOLD@launch_coaster",
  explanation: "Low-confidence sunglasses on head — escalates to HOLD after 3 frames",
  source_object_id: "obj-sunglasses-1",
  history: [],
};

const looseCheck: CheckPatch = {
  status: "HOLD",
  raw_status: "HOLD",
  severity: "CRITICAL",
  confidence: 0.88,
  explanation: "Unsecured PHONE in HAND (track art-0007, conf 0.88)",
  recommended_action: "Guest must stow the phone in the zippered pouch or the storage bin",
  rule_id: "loose_article.unsecured.v1",
  evidence: { snapshot_id: "snap-0205-p", frame_id: 205, bboxes: [phoneBox], object_ids: ["art-0007"], note: null },
};

export const holdPhoneSnapshot = buildSnapshot({
  frame: 213,
  state: "HOLD",
  decision: "HOLD",
  scenario: "loose_phone_in_hand",
  reason: "Unsecured phone in hand at C2-R1-S2 — 2 blocking checks",
  seats: {
    "C1-R1-S2": { occupied: false },
    "C3-R2-S2": { occupied: false },
    "C2-R1-S2": { articles: ["art-0007"], checks: { loose_article: looseCheck } },
    "C1-R2-S1": {
      articles: ["art-0009"],
      checks: {
        loose_article: {
          status: "WARN",
          raw_status: "WARN",
          blocks_dispatch: false,
          confidence: 0.46,
          explanation: "Possible SUNGLASSES on HEAD (conf 0.46) — pending, 2/3 frames",
          recommended_action: "Watch — ask guest to secure sunglasses if confirmed",
          rule_id: "loose_article.pending.v1",
        },
      },
    },
    "C3-R2-S1": {
      belt: "NOT_VISIBLE",
      checks: {
        belt: {
          status: "UNKNOWN",
          raw_status: "UNKNOWN",
          confidence: 0.41,
          explanation: "Belt not visible — rider arm occludes buckle (occlusion 0.48)",
          recommended_action: "Physically verify belt; override only after hands-on check",
          stability: { consecutive_pass: 0, required: 5, verifying: false },
        },
      },
    },
  },
  articles: [phoneTrack, sunglassesTrack],
  pending: ["seat.C1-R2-S1.loose_article"],
  blocking: [
    reason(1, "seat.C2-R1-S2.loose_article", {
      scope: "SEAT",
      subject_id: "C2-R1-S2",
      status: "HOLD",
      severity: "CRITICAL",
      title: "Loose phone in hand — C2-R1-S2",
      explanation: "Unsecured PHONE in HAND, persisted 24 frames (conf 0.88)",
      recommended_action: "Guest stows phone in pouch or bin; operator confirms",
      confidence: 0.88,
      highlight: { kind: "article", ids: ["art-0007", "C2-R1-S2"], bbox: phoneBox },
    }),
    reason(2, "seat.C3-R2-S1.belt", {
      scope: "SEAT",
      subject_id: "C3-R2-S1",
      status: "UNKNOWN",
      severity: "WARNING",
      title: "Belt not visible — C3-R2-S1",
      explanation: "Buckle occluded by rider arm (occlusion 0.48); unknown is not safe",
      recommended_action: "Physically verify the belt; override only if confirmed",
      confidence: 0.41,
      highlight: { kind: "seat", ids: ["C3-R2-S1"], bbox: null },
    }),
  ],
  sceneOpts: {
    articles: [
      { object_id: "obj-phone-1", article_class: "PHONE", bbox: phoneBox, location: "HAND", secured: false },
      {
        object_id: "obj-sunglasses-1",
        article_class: "SUNGLASSES",
        bbox: { x1: 372, y1: 300, x2: 398, y2: 314 },
        location: "HEAD",
        secured: false,
      },
      {
        object_id: "obj-bag-9",
        article_class: "BAG",
        bbox: { x1: 400, y1: 660, x2: 440, y2: 700 },
        location: "STORAGE_BIN",
        secured: true,
      },
    ],
    occluders: [],
  },
  actions: { confirm_disabled_reason: "Decision is HOLD: 2 blocking checks" },
});

// ---------------------------------------------------------------- 5. FAULT camera stale

export const faultCameraSnapshot = buildSnapshot({
  frame: 251,
  state: "FAULT",
  decision: "FAULT",
  scenario: "system_camera_freeze",
  reason: "Camera sim_overhead stale — frame age 1840 ms exceeds 500 ms",
  seats: { "C1-R1-S2": { occupied: false }, "C3-R2-S2": { occupied: false } },
  station: {
    "camera.sim_overhead.freshness": {
      status: "FAULT",
      raw_status: "FAULT",
      severity: "CRITICAL",
      explanation: "Frame age 1840 ms > 500 ms timeout (status STALE)",
      recommended_action: "Check camera feed; do not dispatch on stale imagery",
      source: SYS,
    },
  },
  blocking: [
    reason(1, "camera.sim_overhead.freshness", {
      scope: "CAMERA",
      subject_id: "sim_overhead",
      status: "FAULT",
      severity: "CRITICAL",
      title: "Camera stale — sim_overhead",
      explanation: "No fresh frame for 1840 ms (timeout 500 ms). All vision checks are untrusted.",
      recommended_action: "Restore camera feed; verify station manually before any dispatch",
      source: SYS,
      confidence: null,
      highlight: { kind: "camera", ids: ["sim_overhead"], bbox: null },
    }),
  ],
  health: { camera_status: "STALE", frame_age_ms: 1840, fps: 0, inference_latency_ms: 0 },
  faults: ["freeze_camera"],
  sceneOpts: { frozen: true, phase: "CHECKING" },
  actions: { confirm_disabled_reason: "Decision is FAULT: camera sim_overhead stale" },
});

export const FIXTURES = {
  verifying: verifyingSnapshot,
  awaiting_confirm: awaitingConfirmSnapshot,
  ready: readySnapshot,
  hold_lapbar: holdLapBarSnapshot,
  hold_phone: holdPhoneSnapshot,
  fault_camera: faultCameraSnapshot,
} as const;

export type FixtureId = keyof typeof FIXTURES;

export const FIXTURE_LABELS: Record<FixtureId, { title: string; description: string; category: string }> = {
  verifying: {
    title: "All clear — verifying",
    description: "Riders seated; restraint/belt checks stabilising frame by frame",
    category: "baseline",
  },
  awaiting_confirm: {
    title: "All clear — awaiting confirmation",
    description: "Every check stable PASS; operator confirmation required",
    category: "baseline",
  },
  ready: { title: "READY (confirmed)", description: "Operator confirmed; dispatch enabled", category: "baseline" },
  hold_lapbar: {
    title: "Lap bar open C2-R1-S2",
    description: "Occupied seat with lap bar open; operator check not yet observed",
    category: "restraint",
  },
  hold_phone: {
    title: "Loose phone in hand C2-R1-S2",
    description: "Unsecured phone, pending sunglasses warning, occluded belt (UNKNOWN)",
    category: "loose_article",
  },
  fault_camera: {
    title: "Camera frozen",
    description: "Stale camera feed forces FAULT",
    category: "system",
  },
};
