/**
 * In-browser mock backend for `?mock=1` (and tests). Serves fixture snapshots and
 * events through the same Api surface as HttpApi. It does not evaluate safety: it
 * only switches between hand-authored fixtures.
 */
import type {
  Api,
  ConfigInfo,
  ControlAction,
  FaultPreset,
  OperatorActionRequest,
  ScenarioSummary,
  StartRunRequest,
  VerifyResult,
  VisionStatus,
} from "../lib/api";
import { ApiError } from "../lib/api";
import type { AuditEvent, OperatorActionResult, RunSummary, StationSnapshot } from "../lib/contracts";
import type { StreamHandlers } from "../lib/stream";
import { MOCK_EVENTS, MOCK_SNAPSHOT_STORE } from "./events";
import { DEMO_CONFIG } from "./geometry";
import { FIXTURES, FIXTURE_LABELS, MOCK_RUN_ID, type FixtureId } from "./snapshots";

const EXPECTED: Record<FixtureId, ScenarioSummary["expected_decision"]> = {
  verifying: "PENDING",
  awaiting_confirm: "CLEAR",
  ready: "CLEAR",
  hold_lapbar: "HOLD",
  hold_phone: "HOLD",
  fault_camera: "FAULT",
};

const preset = (id: string, label: string, category: string, description: string): FaultPreset => ({
  id,
  label,
  category,
  description,
  command: null,
});

/** Subset of the backend FAULT_PRESETS catalogue (ids match app/simulator/faults.py). */
export const MOCK_FAULTS: FaultPreset[] = [
  preset("raise_lap_bar_C2-R1-S2", "Raise lap bar C2-R1-S2", "restraint", "Rider lifts the lap bar to fully OPEN."),
  preset("phone_in_hand_C2-R1-S2", "Phone in hand C2-R1-S2", "loose_article", "Rider takes out a phone and holds it."),
  preset("move_phone_to_bin_C2-R1-S2", "Move phone to bin C2-R1-S2", "loose_article", "Phone put into the bin."),
  preset("hat_on_C1-R2-S1", "Hat on head C1-R2-S1", "loose_article", "Loose hat worn on a launch coaster."),
  preset("bag_on_lap_C3-R1-S2", "Bag on lap C3-R1-S2", "loose_article", "Bag held on the rider's lap."),
  preset("open_gate_G3", "Open gate G3", "station", "Air gate G3 re-opens."),
  preset("freeze_camera", "Freeze camera", "system", "Camera keeps sending the same frame."),
  preset("dim_lights", "Dim station lights", "system", "Lighting drops to 0.3."),
];

export class MockBackend implements Api {
  readonly isMock = true;
  fixture: FixtureId;
  paused = false;
  speed = 1;
  private seq = MOCK_EVENTS.length;
  private log: AuditEvent[] = [...MOCK_EVENTS];
  private handlers = new Set<StreamHandlers>();

  constructor(fixture: FixtureId = "hold_phone") {
    this.fixture = fixture;
  }

  snapshotNow(): StationSnapshot {
    const base = FIXTURES[this.fixture];
    return {
      ...base,
      timestamp: Date.now() / 1000,
      paused: this.paused,
      speed: this.speed,
      last_event_seq: this.seq,
    };
  }

  subscribe(h: StreamHandlers): () => void {
    this.handlers.add(h);
    return () => this.handlers.delete(h);
  }

  private emitEvent(summary: string, type: AuditEvent["event_type"], source: AuditEvent["source"]) {
    this.seq += 1;
    const ev: AuditEvent = {
      ...MOCK_EVENTS[0],
      seq: this.seq,
      timestamp: Date.now() / 1000,
      event_type: type,
      source,
      summary,
      snapshot_id: null,
      data: { mock: true },
    };
    this.log.push(ev);
    for (const h of this.handlers) h.onEvent(ev);
  }

  async health() {
    return { ok: true, version: "mock", raw: { mock: true } };
  }
  async config(): Promise<ConfigInfo> {
    return { config: DEMO_CONFIG, hash: FIXTURES.ready.config_hash, version: DEMO_CONFIG.config_version };
  }
  async scenarios(): Promise<ScenarioSummary[]> {
    return (Object.keys(FIXTURES) as FixtureId[]).map((id) => ({
      scenario_id: id,
      title: FIXTURE_LABELS[id].title,
      description: FIXTURE_LABELS[id].description,
      category: FIXTURE_LABELS[id].category,
      expected_decision: EXPECTED[id],
      expected_notes: "Mock fixture",
      duration_s: 30,
    }));
  }
  async faults() {
    return MOCK_FAULTS;
  }
  async startRun(req: StartRunRequest) {
    if (req.mode === "VIDEO") throw new ApiError("Video mode is unavailable in mock mode", 409, "/api/runs");
    if (req.scenario_id && req.scenario_id in FIXTURES) this.fixture = req.scenario_id as FixtureId;
    this.emitEvent(`Mock: scenario ${this.fixture} loaded`, "SCENARIO_LOADED", "SYSTEM_HEALTH");
    return { run_id: MOCK_RUN_ID };
  }
  async current() {
    return this.snapshotNow();
  }
  async control(action: ControlAction, value?: unknown) {
    if (action === "play") this.paused = false;
    if (action === "pause") this.paused = true;
    if (action === "speed" && typeof value === "number") this.speed = value;
    if (action === "reset") this.fixture = "verifying";
    return { ok: true };
  }
  async injectFault(body: { preset_id: string } | { command: Record<string, unknown> }) {
    const id = "preset_id" in body ? body.preset_id : JSON.stringify(body.command);
    if (id === "freeze_camera") this.fixture = "fault_camera";
    if (id === "raise_lap_bar_C2-R1-S2") this.fixture = "hold_lapbar";
    if (id === "phone_in_hand_C2-R1-S2") this.fixture = "hold_phone";
    this.emitEvent(`Mock: fault injected ${id}`, "FAULT_INJECTED", "SYSTEM_HEALTH");
    return { ok: true };
  }
  async clearFaults() {
    if (this.fixture === "fault_camera") this.fixture = "verifying";
    this.emitEvent("Mock: faults cleared", "FAULT_CLEARED", "SYSTEM_HEALTH");
    return { ok: true };
  }
  async operatorAction(req: OperatorActionRequest): Promise<OperatorActionResult> {
    const action = {
      action_type: req.action_type,
      operator_id: req.operator_id ?? "operator-demo",
      timestamp: Date.now() / 1000,
      target_id: req.target_id ?? null,
      reason: req.reason ?? null,
    };
    if (req.action_type === "CONFIRM_CLEAR" && this.fixture === "awaiting_confirm") this.fixture = "ready";
    if (req.action_type === "DISPATCH" && this.fixture === "ready") this.fixture = "verifying";
    this.emitEvent(`Mock: ${req.action_type} recorded (no backend)`, "OPERATOR_ACTION", "OPERATOR_CONFIRMED");
    return { accepted: true, message: `MOCK — ${req.action_type} recorded locally; no backend connected`, action };
  }
  async runs(): Promise<RunSummary[]> {
    return [];
  }
  async events(_runId: string, afterSeq = 0) {
    return this.log.filter((e) => e.seq > afterSeq);
  }
  async snapshot(_runId: string, snapshotId: string) {
    const s = MOCK_SNAPSHOT_STORE[snapshotId];
    if (!s) throw new ApiError(`Snapshot ${snapshotId} not found`, 404, `/snapshots/${snapshotId}`);
    return s;
  }
  async verify(): Promise<VerifyResult> {
    return { valid: true, events: this.log.length, message: "Mock chain", status: "ok", problems: [], gaps: [], expectedLastSeq: null };
  }
  async uploadVideo(): Promise<{ video_source: string }> {
    throw new ApiError("Upload is unavailable in mock mode", 409, "/api/video/upload");
  }
  async rideWatch() {
    return [];
  }

  async visionStatus(): Promise<VisionStatus> {
    return {
      model_available: false,
      model_name: "yolox-nano-onnx",
      model_version: "",
      pose_available: false,
      error: "Mock mode — no backend",
      setup_instructions: "Start the backend, then run from the repo root: .venv/bin/python scripts/download_models.py",
      samples: [],
    };
  }
}

/** Stream stand-in that pushes the mock backend's current snapshot at 4 Hz. */
export class MockStream {
  private timer: ReturnType<typeof setInterval> | null = null;
  private unsub: (() => void) | null = null;
  private readonly backend: MockBackend;
  private readonly h: StreamHandlers;
  constructor(backend: MockBackend, h: StreamHandlers) {
    this.backend = backend;
    this.h = h;
  }
  start() {
    this.unsub = this.backend.subscribe(this.h);
    const tick = () => {
      this.h.onSnapshot(this.backend.snapshotNow());
      this.h.onStatus({ status: "live", lastSnapshotAt: Date.now(), attempts: 0, nextRetryMs: null, error: null });
    };
    tick();
    this.timer = setInterval(tick, 250);
  }
  stop() {
    if (this.timer) clearInterval(this.timer);
    this.unsub?.();
  }
  reconnectNow() {}
}
