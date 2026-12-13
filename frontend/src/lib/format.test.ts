import { describe, expect, it } from "vitest";
import { holdLapBarSnapshot, verifyingSnapshot } from "../fixtures/snapshots";
import { checksForSeat, formatTime, groupSeats, seatVerifying, stationPanelChecks } from "./format";

describe("seat grouping", () => {
  it("groups 12 seats Car 1/2/3 → Row 1/2 → S1/S2 in order, regardless of input order", () => {
    const shuffled = [...holdLapBarSnapshot.seats].reverse();
    const groups = groupSeats(shuffled);
    expect(groups.map((g) => g.car)).toEqual([1, 2, 3]);
    for (const g of groups) {
      expect(g.rows.map((r) => r.row)).toEqual([1, 2]);
      for (const r of g.rows) expect(r.seats.map((s) => s.seat)).toEqual([1, 2]);
    }
    const flat = groups.flatMap((g) => g.rows.flatMap((r) => r.seats.map((s) => s.seat_id)));
    expect(flat).toEqual([
      "C1-R1-S1",
      "C1-R1-S2",
      "C1-R2-S1",
      "C1-R2-S2",
      "C2-R1-S1",
      "C2-R1-S2",
      "C2-R2-S1",
      "C2-R2-S2",
      "C3-R1-S1",
      "C3-R1-S2",
      "C3-R2-S1",
      "C3-R2-S2",
    ]);
  });

  it("reports the least-progressed verifying check for a seat", () => {
    const seat = verifyingSnapshot.seats.find((s) => s.seat_id === "C3-R1-S1")!;
    expect(seatVerifying(checksForSeat(verifyingSnapshot, seat))).toEqual({ k: 1, n: 5 });
    const done = verifyingSnapshot.seats.find((s) => s.seat_id === "C1-R1-S1")!;
    expect(seatVerifying(checksForSeat(verifyingSnapshot, done))).toBeNull();
  });
});

describe("formatting", () => {
  it("formats epoch and run-clock timestamps", () => {
    expect(formatTime(12.34)).toBe("T+12.3s");
    expect(formatTime(null)).toBe("—");
    expect(formatTime(1_797_150_000.25)).toMatch(/^\d\d:\d\d:\d\d\.\d$/);
  });

  it("orders station checks gates → zone → objects → train → operator → camera → model", () => {
    const kinds = stationPanelChecks(holdLapBarSnapshot).map((c) => c.kind);
    expect(kinds.slice(0, 6)).toEqual(Array(6).fill("gate"));
    expect(kinds.slice(6)).toEqual([
      "restricted_zone",
      "platform_objects",
      "train_alignment",
      "operator",
      "camera_freshness",
      "camera_quality",
      "model_health",
    ]);
  });
});
