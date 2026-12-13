import { describe, expect, it } from "vitest";
import {
  ARTICLE_CLASSES,
  AUDIT_EVENT_TYPES,
  CHECK_STATUSES,
  DISPATCH_DECISIONS,
  EVIDENCE_SOURCES,
  STATION_STATES,
  type StationSnapshot,
} from "../lib/contracts";
import { MOCK_EVENTS, MOCK_SNAPSHOT_STORE } from "./events";
import { FIXTURES } from "./snapshots";

// Compile-time: fixtures must satisfy the contract types (checked by `tsc --noEmit`).
const typed: Record<string, StationSnapshot> = FIXTURES;

describe("contract fixtures", () => {
  it("use only valid enum values", () => {
    for (const [name, s] of Object.entries(typed)) {
      expect(STATION_STATES, name).toContain(s.station_state);
      expect(DISPATCH_DECISIONS, name).toContain(s.decision);
      expect(s.seats).toHaveLength(12);
      for (const c of s.checks) {
        expect(CHECK_STATUSES).toContain(c.status);
        expect(EVIDENCE_SOURCES).toContain(c.source);
      }
      for (const a of s.articles) expect(ARTICLE_CLASSES).toContain(a.article_class);
      // blocking reasons are ranked 1..n
      expect(s.blocking_reasons.map((r) => r.rank)).toEqual(s.blocking_reasons.map((_, i) => i + 1));
      // every blocking reason refers to a check present in the snapshot
      for (const r of s.blocking_reasons) expect(s.checks.some((c) => c.check_id === r.check_id)).toBe(true);
    }
  });

  it("cover the required demo states", () => {
    expect(FIXTURES.verifying.decision).toBe("PENDING");
    expect(FIXTURES.ready.station_state).toBe("READY");
    expect(FIXTURES.hold_lapbar.blocking_reasons[0].subject_id).toBe("C2-R1-S2");
    expect(FIXTURES.hold_phone.articles[0].article_class).toBe("PHONE");
    expect(FIXTURES.fault_camera.scene?.camera_frozen).toBe(true);
  });

  it("events are hash-chained shaped and reference stored snapshots", () => {
    MOCK_EVENTS.forEach((e, i) => {
      expect(e.seq).toBe(i + 1);
      expect(AUDIT_EVENT_TYPES).toContain(e.event_type);
      expect(e.hash).toHaveLength(64);
      if (i > 0) expect(e.prev_hash).toBe(MOCK_EVENTS[i - 1].hash);
      if (e.snapshot_id) expect(MOCK_SNAPSHOT_STORE[e.snapshot_id]).toBeDefined();
    });
  });
});
