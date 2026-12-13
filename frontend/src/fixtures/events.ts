import type { AuditEvent, AuditEventType, EvidenceSource, StationSnapshot } from "../lib/contracts";
import {
  MOCK_RUN_ID,
  faultCameraSnapshot,
  holdLapBarSnapshot,
  holdPhoneSnapshot,
  readySnapshot,
  verifyingSnapshot,
} from "./snapshots";

const T0 = 1_797_150_000;

function fakeHash(seq: number): string {
  let h = (seq * 2654435761) >>> 0;
  let out = "";
  for (let i = 0; i < 8; i++) {
    h = (h * 1103515245 + 12345) >>> 0;
    out += h.toString(16).padStart(8, "0");
  }
  return out.slice(0, 64);
}

type Row = [number, AuditEventType, EvidenceSource, string, string | null, Record<string, unknown>?];

const S: EvidenceSource = "SIMULATED_GROUND_TRUTH";
const SYS: EvidenceSource = "SYSTEM_HEALTH";
const OP: EvidenceSource = "OPERATOR_CONFIRMED";

const ROWS: Row[] = [
  [0.0, "RUN_STARTED", SYS, "Run started — SIMULATOR, scenario loose_phone_in_hand", null],
  [0.0, "CONFIG_LOADED", SYS, "Config demo_coaster-1.0.0 loaded (hash 9f2c4be1)", null],
  [0.0, "SCENARIO_LOADED", SYS, "Scenario loose_phone_in_hand loaded (seed 7)", null],
  [0.1, "STATE_TRANSITION", SYS, "IDLE → LOADING: run started", null, { from_state: "IDLE", to_state: "LOADING" }],
  [12.0, "STATE_TRANSITION", SYS, "LOADING → CHECKING: loading complete", null],
  [12.1, "DECISION_CHANGED", S, "Decision → PENDING (9 checks verifying)", "snap-0121-v"],
  [14.2, "CHECK_TRANSITION", S, "seat.C2-R2-S1.restraint WARN → PASS (5/5 stable)", null],
  [16.4, "CHECK_TRANSITION", S, "seat.C2-R1-S2.restraint PASS → HOLD: lap bar OPEN (0.91)", "snap-0214-a"],
  [16.4, "STATE_TRANSITION", S, "CHECKING → HOLD: lap bar open C2-R1-S2", "snap-0214-a"],
  [17.9, "CHECK_TRANSITION", S, "seat.C2-R1-S2.restraint HOLD → WARN (verifying 1/5)", null],
  [19.0, "ARTICLE_TRANSITION", S, "art-0007 PHONE in HAND at C2-R1-S2 → PENDING_WARNING (0.42)", null],
  [19.3, "ARTICLE_TRANSITION", S, "art-0007 PENDING_WARNING → HOLD: persisted 3 frames", "snap-0205-p"],
  [19.3, "CHECK_TRANSITION", S, "seat.C2-R1-S2.loose_article PASS → HOLD: unsecured PHONE", "snap-0205-p"],
  [20.1, "OPERATOR_ACTION_REJECTED", OP, "CONFIRM_CLEAR rejected: decision is HOLD", "snap-0201-r"],
  [20.6, "CHECK_TRANSITION", S, "seat.C3-R2-S1.belt PASS → UNKNOWN: buckle occluded (0.41)", "snap-0205-p"],
  [21.0, "ARTICLE_TRANSITION", S, "art-0009 SUNGLASSES on HEAD at C1-R2-S1 → PENDING_WARNING (0.46)", null],
  [22.4, "FAULT_INJECTED", SYS, "Fault injected: camera_freeze", null],
  [22.9, "SYSTEM_HEALTH", SYS, "camera.sim_overhead.freshness → FAULT: frame age 1840 ms", "snap-0251-f"],
  [22.9, "DECISION_CHANGED", SYS, "Decision HOLD → FAULT", "snap-0251-f"],
  [24.0, "FAULT_CLEARED", SYS, "Faults cleared", null],
  [27.5, "OPERATOR_ACTION", OP, "CONFIRM_CLEAR accepted — operator-demo", "snap-0236-r"],
  [27.5, "STATE_TRANSITION", OP, "CHECKING → READY: operator confirmed", "snap-0236-r"],
];

export const MOCK_EVENTS: AuditEvent[] = ROWS.map(([t, type, source, summary, snap, data], i) => ({
  seq: i + 1,
  run_id: MOCK_RUN_ID,
  timestamp: T0 + t,
  frame_id: Math.round(t * 10),
  event_type: type,
  source,
  summary,
  data: data ?? {},
  source_version: "station-sim/1.0.0",
  config_hash: "9f2c4be1a07d63e5c1b8f0aa4d2e7c96b3e1f05d8a7c2b9e4f6a1d3c5b7e9f20",
  snapshot_id: snap,
  prev_hash: i === 0 ? "0".repeat(64) : fakeHash(i),
  hash: fakeHash(i + 1),
}));

export const MOCK_SNAPSHOT_STORE: Record<string, StationSnapshot> = {
  "snap-0121-v": verifyingSnapshot,
  "snap-0214-a": holdLapBarSnapshot,
  "snap-0205-p": holdPhoneSnapshot,
  "snap-0201-r": holdPhoneSnapshot,
  "snap-0251-f": faultCameraSnapshot,
  "snap-0236-r": readySnapshot,
};
