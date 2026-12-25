import { act, fireEvent, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readySnapshot } from "../../fixtures/snapshots";
import type { StationSnapshot } from "../../lib/contracts";
import { VisionStore, normalizeOverlay } from "../../lib/vision";
import { makeStore, renderApp } from "../../test/helpers";
import { StationView } from "../StationView";
import { BENCH_BANNER, BenchView } from "./BenchView";
import { CLEAR_MS, beltReading, holdBlocked, personText, phoneReading, restraintReading } from "./readings";

const poly = [[0, 0], [10, 0], [10, 10]];
function overlay(readings: unknown, tracks: unknown[] = [], pose: string | null = "mediapipe") {
  return normalizeOverlay({
    width: 100,
    height: 100,
    model: { detector: "d", pose, tracker: "t" },
    tracks,
    seats: [{ seat_id: "A", polygon: poly, status: "UNKNOWN", occupant: "P-1", readings }],
  })!;
}
const phone = { track_id: "O-1", kind: "object", article_class: "PHONE", bbox: [1, 1, 3, 3], conf: 0.8, seat_id: "A" };
const rider = { track_id: "P-1", kind: "person", bbox: [0, 0, 9, 9], conf: 0.9, seat_id: "A", flags: ["phone_in_hand"] };

describe("bench readings", () => {
  it("does not flicker: Can't see shows at once and stays until the view was clear for a full second", () => {
    const open = { restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" };
    const clear = overlay(open).seats;
    const covered = overlay({ ...open, blocked: "camera looks covered" }).seats;
    const memory = new Map();
    const at = (seats: typeof clear, ms: number) => restraintReading(holdBlocked(seats, memory, ms)[0]).text;
    expect(at(clear, 0)).toBe("Bar up");
    for (let ms = 200; ms < 3000; ms += 400) {
      expect(at(covered, ms)).toBe("Can't see");
      expect(at(clear, ms + 200)).toBe("Can't see");
    }
    expect(at(covered, 3000)).toBe("Can't see");
    expect(at(clear, 3000 + CLEAR_MS - 1)).toBe("Can't see");
    expect(at(clear, 3000 + CLEAR_MS)).toBe("Bar up");
    expect(clear[0].readings?.blocked ?? null).toBeNull(); // the real data is left alone
    const other = [{ ...clear[0], seat_id: "B" }];
    memory.set("A", { why: "seat blocked from view", until: 9e9 });
    expect(at(other, 5000)).toBe("Bar up"); // one blocked seat does not hide the other
  });

  it("says so when there is no model, and when a model gave no score", () => {
    const s = overlay({ restraint_gate: "not passed" }).seats[0];
    expect(beltReading(s).text).toBe("No model yet");
    expect(restraintReading(s).text).toBe("No reading on this frame");
    expect(restraintReading(overlay(undefined).seats[0]).text).toBe("No model yet");
  });

  it("shows the highest score in plain words and flags an unvalidated model", () => {
    const s = overlay({
      restraint_probs: { OPEN: 0.8, CLOSED: 0.2, LOCKED: 7 },
      restraint_gate: "not passed",
      belt_probs: { UNBUCKLED: 0.1, BUCKLED: 0.9 },
      belt_gate: "not passed",
    }).seats[0];
    expect(restraintReading(s)).toEqual({ text: "Bar up", tone: "alert", score: 0.8, note: "unvalidated model" });
    expect(beltReading(s)).toMatchObject({ text: "Belt looks buckled", tone: "seen", score: 0.9 });
  });

  it("puts a phone on the right seat and ignores lost or other-seat phones", () => {
    const at = (tracks: unknown[], pose: string | null = "mediapipe") => {
      const o = overlay(undefined, tracks, pose);
      return phoneReading(o.seats[0], o);
    };
    expect(at([phone])).toMatchObject({ text: "Phone seen", tone: "alert", score: 0.8 });
    expect(at([rider]).text).toBe("Phone in hand");
    expect(at([{ ...phone, seat_id: "B" }]).text).toBe("No phone detected");
    expect(at([{ ...phone, flags: ["lost"] }]).text).toBe("No phone detected");
    expect(at([{ ...phone, flags: ["new"] }]).text).toBe("No phone detected");
    expect(at([], null).note).toContain("pose model not installed");
    const slow = { ...overlay(undefined), notes: ["load shedding level 2/3 (processing 300 ms/frame): x"] };
    expect(phoneReading(slow.seats[0], slow).note).toContain("too slow");
    const off = overlay(undefined);
    off.model.detector = "yolox/1 (unavailable)";
    expect(phoneReading(off.seats[0], off).text).toBe("Can't check");
    const failed = { ...overlay({}), notes: ["phone check failed"] };
    expect(phoneReading(failed.seats[0], failed).text).toBe("Can't check");
    const seen = { ...overlay({}, [phone]), notes: ["phone check failed"] };
    expect(phoneReading(seen.seats[0], seen).text).toBe("Phone seen"); // a phone that was seen still counts
  });

  it("says nobody is there only when it really looked and saw nobody", () => {
    const at = (occupant: string | null, readings: unknown = {}, detector = "d") => {
      const o = overlay(readings);
      o.model.detector = detector;
      return personText({ ...o.seats[0], occupant }, o);
    };
    expect(at("P-1")).toBe("Person in seat");
    expect(at(null)).toBe("No person detected");
    expect(at(null, { unsure: "person overlaps seat" })).toBe("Not sure if someone is here");
    expect(at("P-1", { unsure: "rider detection below seat confidence threshold" })).toBe("Not sure if someone is here");
    expect(at(null, {}, "yolox/1 (unavailable)")).toBe("Can't check for people");
    expect(at("P-1", { blocked: "camera looks covered" })).toBe("Can't see");
  });

  it("never says anything reassuring when the camera is covered", () => {
    const o = overlay({ blocked: "camera looks covered", restraint_gate: "passed", belt_gate: "passed" }, [phone]);
    const s = o.seats[0];
    for (const r of [restraintReading(s), beltReading(s), phoneReading(s, o)])
      expect(r).toEqual({ text: "Can't see", tone: "none", score: null, note: "camera looks covered" });
  });
});

describe("bench screen", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("opens from the video view, always shows the warning, and blanks old readings", () => {
    const latest = overlay({ restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" });
    let stale = false;
    vi.spyOn(VisionStore.prototype, "isStale").mockImplementation(() => stale);
    const sub = vi.spyOn(VisionStore.prototype, "acquire").mockImplementation(function (this: VisionStore) {
      this.latest = latest;
      return () => {};
    });
    const snap = { ...readySnapshot, mode: "VIDEO", scene: null } as StationSnapshot;
    renderApp(<StationView />, makeStore(snap));
    expect(sub).toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Bench demo" }));
    act(() => void vi.advanceTimersByTime(250));
    expect(screen.getByText(BENCH_BANNER)).toBeInTheDocument();
    const seat = within(screen.getByRole("region", { name: "Seat A" }));
    expect(seat.getByText("Bar up")).toBeInTheDocument();
    expect(seat.getByText("No model yet")).toBeInTheDocument();
    latest.seats[0].readings!.blocked = "camera looks covered";
    act(() => void vi.advanceTimersByTime(250));
    expect(screen.queryByText("Bar up")).toBeNull();
    expect(screen.queryByText("Person in seat")).toBeNull();
    latest.seats[0].readings!.blocked = null;
    act(() => void vi.advanceTimersByTime(250));
    expect(screen.queryByText("Person in seat")).toBeNull(); // clear, but not for a full second yet
    act(() => void vi.advanceTimersByTime(1000));
    expect(screen.getByText("Person in seat")).toBeInTheDocument();
    stale = true;
    act(() => void vi.advanceTimersByTime(250));
    expect(screen.queryByText("Bar up")).toBeNull();
    expect(screen.getByText(/No live readings/)).toBeInTheDocument();
    expect(screen.getByText(BENCH_BANNER)).toBeInTheDocument();
  });

  it("notices a blocked view that comes and goes between two looks of the screen's timer", () => {
    const readings = { restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" };
    const clear = overlay(readings);
    const covered = overlay({ ...readings, blocked: "camera looks covered" });
    const subscribed = vi.spyOn(VisionStore.prototype, "subscribe");
    const snap = { ...readySnapshot, mode: "VIDEO", scene: null } as StationSnapshot;
    renderApp(<BenchView snapshot={snap} />, makeStore(snap));
    const store = subscribed.mock.contexts[0] as VisionStore;
    const tick = (o: typeof clear) =>
      act(() => {
        store.push(o);
        vi.advanceTimersByTime(100);
      });
    for (let i = 0; i < 4; i++) tick(clear);
    expect(screen.getByText("Bar up")).toBeInTheDocument();
    for (let i = 0; i < 10; i++) {
      tick(covered);
      tick(clear); // the timer looks every second overlay: always a clear one
      expect(screen.queryByText("Bar up")).toBeNull();
    }
    for (let i = 0; i < 12; i++) tick(clear);
    expect(screen.getByText("Bar up")).toBeInTheDocument();
  });

  it("says so when the picture stops changing, and recovers by itself", async () => {
    let frame = 1;
    let mode: "ok" | "down" | "hang" = "ok";
    let stale = false;
    vi.spyOn(VisionStore.prototype, "isStale").mockImplementation(() => stale);
    URL.createObjectURL = vi.fn(() => `blob:${frame}`);
    URL.revokeObjectURL = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn((_url: string, init?: RequestInit) => {
        if (mode === "down") return Promise.reject(new Error("offline"));
        if (mode === "hang")
          return new Promise((_ok, no) => init?.signal?.addEventListener("abort", () => no(new Error("aborted"))));
        return Promise.resolve({
          ok: true,
          headers: new Headers({ "X-Frame-Id": String(frame) }),
          blob: () => Promise.resolve(new Blob(["x"])),
        });
      }),
    );
    const snap = { ...readySnapshot, mode: "VIDEO", scene: null, video_stream_url: "/api/video/stream.mjpg" };
    const view = renderApp(<BenchView snapshot={snap as StationSnapshot} />, makeStore(snap as StationSnapshot));
    const run = async (ms: number, moving: boolean) => {
      for (let t = 0; t < ms; t += 100) {
        if (moving) frame += 1;
        await act(() => vi.advanceTimersByTimeAsync(100));
      }
    };
    const frozen = () => screen.queryByText(/Picture frozen/) !== null;
    await run(3000, false); // opened on a dead camera: the backend still serves its last picture
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.getByText(/No picture yet/)).toBeInTheDocument();
    await run(1000, true);
    expect(screen.getByRole("img")).toBeInTheDocument();
    expect(frozen()).toBe(false);
    for (const broken of ["ok", "down", "hang"] as const) {
      mode = broken; // "ok" here: requests work, but the frame number no longer moves
      await run(3000, false);
      expect(frozen(), broken).toBe(true);
      stale = true; // everything is lost: the big "not live" sign says so, without a second text on top of it
      await run(300, false);
      expect(frozen()).toBe(false);
      stale = false;
      mode = "ok";
      await run(5000, true);
      expect(frozen(), `${broken} recovered`).toBe(false);
    }
    view.unmount();
    const calls = vi.mocked(fetch).mock.calls.length;
    await vi.advanceTimersByTimeAsync(5000);
    expect(vi.mocked(fetch).mock.calls.length).toBe(calls); // nothing keeps asking after the screen is closed
    vi.unstubAllGlobals();
  });

  it("is not offered in simulator mode", () => {
    renderApp(<StationView />, makeStore(readySnapshot));
    expect(screen.queryByRole("button", { name: "Bench demo" })).toBeNull();
  });
});
