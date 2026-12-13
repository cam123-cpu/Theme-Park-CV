import { describe, expect, it } from "vitest";
import { MOCK_EVENTS } from "../fixtures/events";
import { holdLapBarSnapshot, readySnapshot } from "../fixtures/snapshots";
import type { AuditEvent } from "./contracts";
import {
  MAX_EVENTS,
  Store,
  actionsBlockedReason,
  initialState,
  isLive,
  mergeEvents,
  reducer,
  viewSnapshot,
  type AppState,
} from "./store";

const live = (s: AppState): AppState => ({
  ...s,
  stream: { status: "live", lastSnapshotAt: 1, attempts: 0, nextRetryMs: null, error: null },
});

const ev = (seq: number, run_id = holdLapBarSnapshot.run_id): AuditEvent => ({ ...MOCK_EVENTS[0], seq, run_id });

describe("store reducer", () => {
  it("stores snapshots and run id", () => {
    const s = reducer(initialState, { type: "snapshot", snapshot: holdLapBarSnapshot });
    expect(s.live).toBe(holdLapBarSnapshot);
    expect(s.runId).toBe(holdLapBarSnapshot.run_id);
  });

  it("merges events by seq, de-duplicated and ordered", () => {
    let s = reducer(initialState, { type: "snapshot", snapshot: holdLapBarSnapshot });
    s = reducer(s, { type: "events", events: [ev(3), ev(1)] });
    s = reducer(s, { type: "event", event: ev(2) });
    s = reducer(s, { type: "event", event: ev(2) });
    expect(s.events.map((e) => e.seq)).toEqual([1, 2, 3]);
  });

  it("caps the events list to the newest MAX_EVENTS", () => {
    const many = Array.from({ length: MAX_EVENTS + 50 }, (_, i) => ev(i + 1));
    const merged = mergeEvents([], many);
    expect(merged).toHaveLength(MAX_EVENTS);
    expect(merged[0].seq).toBe(51);
    expect(merged[merged.length - 1].seq).toBe(MAX_EVENTS + 50);
  });

  it("ignores events from another run", () => {
    let s = reducer(initialState, { type: "snapshot", snapshot: holdLapBarSnapshot });
    s = reducer(s, { type: "event", event: ev(1, "other-run") });
    expect(s.events).toHaveLength(0);
  });

  it("clears events, replay and selection when a new run starts", () => {
    let s = reducer(initialState, { type: "snapshot", snapshot: holdLapBarSnapshot });
    s = reducer(s, { type: "events", events: [ev(1)] });
    s = reducer(s, { type: "select", selection: { kind: "seat", id: "C2-R1-S2" }, openDrawer: true });
    s = reducer(s, { type: "replayEnter", snapshot: readySnapshot, snapshotId: "x", eventSeq: 1 });
    s = reducer(s, { type: "snapshot", snapshot: { ...holdLapBarSnapshot, run_id: "run-2" } });
    expect(s.events).toHaveLength(0);
    expect(s.replay).toBeNull();
    expect(s.selection).toBeNull();
    expect(s.drawerOpen).toBe(false);
  });

  it("renders the replay snapshot while replaying and is never 'live' then", () => {
    let s = live(reducer(initialState, { type: "snapshot", snapshot: holdLapBarSnapshot }));
    expect(isLive(s)).toBe(true);
    s = reducer(s, { type: "replayEnter", snapshot: readySnapshot, snapshotId: "snap", eventSeq: 4 });
    expect(viewSnapshot(s)).toBe(readySnapshot);
    expect(isLive(s)).toBe(false);
    expect(actionsBlockedReason(s)).toMatch(/Replay/);
    s = reducer(s, { type: "replayExit" });
    expect(viewSnapshot(s)).toBe(holdLapBarSnapshot);
  });

  it("blocks actions when the stream is stale or disconnected", () => {
    const base = live(reducer(initialState, { type: "snapshot", snapshot: readySnapshot }));
    expect(actionsBlockedReason(base)).toBeNull();
    for (const status of ["stale", "disconnected", "connecting", "idle"] as const) {
      const s = reducer(base, { type: "stream", info: { ...base.stream, status } });
      expect(isLive(s)).toBe(false);
      expect(actionsBlockedReason(s)).toMatch(/not live/i);
    }
  });

  it("Store notifies subscribers only on change", () => {
    const store = new Store();
    let calls = 0;
    store.subscribe(() => calls++);
    store.dispatch({ type: "snapshot", snapshot: readySnapshot });
    store.dispatch({ type: "closeDrawer" });
    expect(calls).toBe(2);
    expect(store.getState().live).toBe(readySnapshot);
  });
});
