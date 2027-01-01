import { act, cleanup, fireEvent, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readySnapshot } from "../../fixtures/snapshots";
import type { StationSnapshot } from "../../lib/contracts";
import { VisionStore, normalizeOverlay } from "../../lib/vision";
import { makeStore, renderApp } from "../../test/helpers";
import { StationView } from "../StationView";
import { BENCH_BANNER, BenchView, shownScore } from "./BenchView";
import { CLEAR_MS, beltReading, holdBlocked, personText, phoneReading, restraintReading, seatName } from "./readings";

const poly = [[0, 0], [10, 0], [10, 10]];
function overlay(readings: unknown, tracks: unknown[] = [], pose: string | null = "mediapipe", seats = ["A"]) {
  return normalizeOverlay({
    width: 100,
    height: 100,
    model: { detector: "d", pose, tracker: "t" },
    tracks,
    seats: seats.map((seat_id) => ({ seat_id, polygon: poly, status: "UNKNOWN", occupant: "P-1", readings })),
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

  it("calls the bar up when up and halfway together reach half, whichever single class is highest", () => {
    const bar = (restraint_probs: Record<string, number>, more: object = {}) =>
      restraintReading(overlay({ restraint_probs, restraint_gate: "not passed", ...more }).seats[0]);
    // the reviewer's picture: a bar halfway, and "down and locked" as the highest single score
    const split = bar({ OPEN: 0.3, PARTIAL: 0.3, CLOSED: 0.02, LOCKED: 0.36, UNKNOWN: 0.02 });
    expect(split).toMatchObject({ text: "Bar up", tone: "alert", note: "unvalidated model" });
    expect(split.score).toBeCloseTo(0.6); // up and halfway together
    expect(bar({ OPEN: 0.2, PARTIAL: 0.31, LOCKED: 0.49 }).text).toBe("Bar halfway");
    expect(bar({ OPEN: 0.2, PARTIAL: 0.29, LOCKED: 0.51 }).text).toBe("Bar looks down and locked");
    // what the app decided wins over the scores that arrived, and shows without any scores
    expect(bar({ CLOSED: 0.9, OPEN: 0.1 }, { restraint_state: "PARTIAL" }).text).toBe("Bar halfway");
    const noScores = restraintReading(overlay({ restraint_gate: "not passed", restraint_state: "OPEN" }).seats[0]);
    expect(noScores).toEqual({ text: "Bar up", tone: "alert", score: null, note: "unvalidated model" });
    const belt = overlay({ belt_probs: { BUCKLED: 0.5, UNBUCKLED: 0.5 }, belt_gate: "not passed" }).seats[0];
    expect(beltReading(belt)).toMatchObject({ text: "Belt off", tone: "alert", score: 0.5 });
  });

  it("lets a model that passed its gate say 'down' only when the app decided so too", () => {
    const bar = (restraint_state: string | undefined, restraint_gate = "passed") =>
      restraintReading(
        overlay({ restraint_probs: { CLOSED: 0.6, OPEN: 0.4 }, restraint_gate, restraint_state }).seats[0],
      );
    const below = { text: "Not sure", tone: "none", score: 0.6, note: "score is below this model's limit" };
    expect(bar("UNKNOWN")).toEqual(below);
    expect(bar("CLOSED")).toEqual({ text: "Bar looks down", tone: "seen", score: 0.6, note: undefined });
    // no decision in the message is no decision: the screen and the app ship together
    const silent = { text: "Not sure", tone: "none", score: 0.6, note: "the app did not say what it decided" };
    expect(bar(undefined)).toEqual(silent);
    expect(bar("")).toEqual(silent);
    expect(bar(undefined, "not passed")).toMatchObject({ text: "Bar looks down", note: "unvalidated model" });
    expect(bar("UNKNOWN", "not passed")).toMatchObject({ text: "Bar looks down", note: "unvalidated model" });
  });

  it("says that a model file did not load, which is not the same as no model", () => {
    const s = overlay({ restraint_not_loaded: true }).seats[0];
    const said = { text: "Model file did not load", tone: "none", score: null, note: "the Terminal says why" };
    expect(restraintReading(s)).toEqual(said);
    expect(beltReading(s).text).toBe("No model yet");
  });

  it("puts a phone on the right seat and ignores lost or other-seat phones", () => {
    const at = (tracks: unknown[], pose: string | null = "mediapipe") => {
      const o = overlay(undefined, tracks, pose);
      return phoneReading(o.seats[0], o);
    };
    expect(at([phone])).toMatchObject({ text: "Phone seen", tone: "alert", score: 0.8 });
    expect(at([rider]).text).toBe("Phone in hand");
    const two = (tracks: unknown[]) => {
      const o = overlay(undefined, tracks, "mediapipe", ["A", "B"]);
      return o.seats.map((s) => phoneReading(s, o).text);
    };
    expect(two([{ ...phone, seat_id: "B" }])).toEqual(["No phone detected", "Phone seen"]);
    // A phone in no seat area: the app saw a phone, so no seat may say there is none.
    const loose = { ...phone, seat_id: null };
    const near = "Phone seen near the seats";
    expect(at([loose])).toEqual({ text: near, tone: "alert", score: 0.8, note: "outside the seat areas" });
    expect(two([loose])).toEqual([near, near]);
    expect(two([loose, phone])).toEqual(["Phone seen", near]);
    expect(two([{ ...rider, seat_id: null }])).toEqual([near, near]); // a hand with a phone, in no seat area
    expect(at([{ ...phone, seat_id: "B" }]).text).toBe(near); // seat B is not on this screen
    // Lost, but the app still follows the place where it was: not "no phone", and not a phone that is there now.
    const gone = { ...phone, flags: ["lost"] };
    const ago = "Phone seen a moment ago";
    const note = "the app has lost sight of it";
    expect(at([gone])).toEqual({ text: ago, tone: "alert", score: null, note });
    expect(two([gone])).toEqual([ago, "No phone detected"]);
    expect(two([{ ...gone, seat_id: null }])).toEqual([ago, ago]); // it was in no seat area
    expect(at([{ ...gone, seat_id: "B" }]).text).toBe(ago); // seat B is not on this screen
    expect(at([gone, { ...phone, track_id: "O-2" }]).text).toBe("Phone seen"); // seen now wins
    expect(at([gone, { ...loose, track_id: "O-2" }]).text).toBe(near);
    expect(at([{ ...gone, flags: ["new", "lost"] }]).text).toBe("No phone detected"); // it was only a guess
    expect(at([{ ...gone, article_class: "BAG" }]).text).toBe("No phone detected");
    expect(at([{ ...rider, flags: ["phone_in_hand", "lost"] }]).text).toBe("No phone detected");
    expect(at([{ ...loose, flags: ["new"] }]).text).toBe("No phone detected");
    expect(at([{ ...phone, flags: ["new"] }]).text).toBe("No phone detected");
    expect(at([], null).note).toContain("pose model not installed");
    const slow = { ...overlay(undefined), notes: ["load shedding level 2/3 (processing 300 ms/frame): x"] };
    expect(phoneReading(slow.seats[0], slow)).toMatchObject({ text: "Can't check", note: expect.stringContaining("too slow") });
    const off = overlay(undefined);
    off.model.detector = "yolox/1 (unavailable)";
    expect(phoneReading(off.seats[0], off).text).toBe("Can't check");
    const failed = { ...overlay({}), notes: ["phone check failed"] };
    expect(phoneReading(failed.seats[0], failed).text).toBe("Can't check");
    const failedAfter = { ...overlay({}, [gone]), notes: ["phone check failed"] };
    expect(phoneReading(failedAfter.seats[0], failedAfter).text).toBe(ago);
    const seen = { ...overlay({}, [phone]), notes: ["phone check failed"] };
    expect(phoneReading(seen.seats[0], seen).text).toBe("Phone seen"); // a phone that was seen still counts
  });

  it("does not hide what the phone model thinks, and says when only the general detector is looking", () => {
    const at = (readings: object, tracks: unknown[] = []) => {
      const o = overlay(readings, tracks);
      return phoneReading(o.seats[0], o);
    };
    const own = (phone_score: unknown, phone_gate = "not passed") => ({ phone_score, phone_gate });
    // the reviewer's picture: 85% sure of a phone, but the app only counts one from 90%
    const maybe = { text: "Maybe a phone", tone: "alert", score: 0.85, note: "unvalidated model" };
    expect(at(own(0.85))).toEqual(maybe);
    expect(at(own(0.85, "passed"))).toEqual({ ...maybe, note: "not sure enough to count as a phone" });
    const none = { text: "No phone detected", tone: "none", score: null, note: undefined };
    expect(at(own(0.4999))).toEqual(none);
    expect(at(own(0.85), [{ ...phone, flags: ["lost"] }])).toEqual(maybe); // what it thinks now comes first
    expect(at(own(0.4999), [{ ...phone, flags: ["lost"] }]).text).toBe("Phone seen a moment ago");
    // no score: the phone model has not seen this person's hands, so only the general detector was looking
    const unseen = { ...none, note: "hands not seen: only the general detector is looking" };
    for (const nothing of [null, 7, Number.NaN]) expect(at(own(nothing))).toEqual(unseen);
    const chair = (readings: object) => {
      const o = overlay({ ...own(null), ...readings });
      return phoneReading({ ...o.seats[0], occupant: null }, o);
    };
    expect(chair({})).toEqual(none); // an empty chair has no hands
    expect(chair({ unsure: "person overlaps seat" })).toEqual(unseen);
    expect(chair({ unsure: "person overlaps seat", phone_score: 0.85 })).toEqual(maybe);
    // one hand is hidden, or a helper at this seat was not looked at: a low score speaks only for the hands it saw
    const some = { ...none, note: "not all hands seen: only the general detector looks for the rest" };
    expect(at({ ...own(0.1), phone_hands_unseen: true })).toEqual(some);
    expect(at({ ...own(0.1), phone_hands_unseen: false })).toEqual(none);
    expect(at({ ...own(0.1), phone_hands_unseen: "true" })).toEqual(none); // only a real yes counts
    expect(at({ ...own(null), phone_hands_unseen: true })).toEqual(unseen); // nobody's hands were seen
    expect(at({ ...own(0.85), phone_hands_unseen: true })).toEqual(maybe);
    expect(at({ phone_gate: null, phone_hands_unseen: true }).note).toContain("no phone model yet");
    // the detector's first box does not count yet, and must not take the model's own score away
    expect(at(own(0.85), [{ ...phone, flags: ["new"] }])).toEqual(maybe);
    // a phone box that comes from the model has a capped score: the higher of the two is the model's own
    expect(at(own(0.95), [{ ...phone, conf: 0.6 }])).toMatchObject({ text: "Phone seen", score: 0.95 });
    expect(at(own(0.3), [{ ...phone, conf: 0.6 }])).toMatchObject({ text: "Phone seen", score: 0.6 });
    expect(at(own(0.95), [rider])).toMatchObject({ text: "Phone in hand", score: 0.95 });
    expect(at({}, [rider])).toMatchObject({ text: "Phone in hand", score: null });
    // without the phone model many phones are missed, so "No phone detected" says who was looking
    expect(at({ phone_not_loaded: true }).note).toContain("phone model did not load");
    expect(at({}).note).toContain("no phone model yet");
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

  /** The bench screen with one live message on it. */
  function show(o: ReturnType<typeof overlay>, more: Partial<StationSnapshot> = {}) {
    const subscribed = vi.spyOn(VisionStore.prototype, "subscribe");
    const snap = { ...readySnapshot, mode: "VIDEO", scene: null, ...more } as StationSnapshot;
    renderApp(<BenchView snapshot={snap} />, makeStore(snap));
    const store = subscribed.mock.contexts[0] as VisionStore;
    const push = (next: ReturnType<typeof overlay>) =>
      act(() => {
        store.push(next);
        vi.advanceTimersByTime(250);
      });
    push(o);
    return push;
  }

  it("Big picture: off until pressed, counts what the hidden list holds, and stays on after a reload", () => {
    window.sessionStorage.clear();
    const reason = (check_id: string) => ({ ...readySnapshot, check_id }) as unknown;
    const reasons = (n: number) =>
      ({ blocking_reasons: Array.from({ length: n }, (_, i) => reason(`c${i}`)) }) as Partial<StationSnapshot>;
    const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
    const isBig = () => document.querySelector(".bench-big") !== null; // styles.css hides the list for this class
    show(overlay({}), reasons(3));
    expect(isBig()).toBe(false);
    expect(screen.queryByText(/attention at this station/)).toBeNull();
    press("Big picture");
    expect(isBig()).toBe(true);
    expect(screen.getByText(/^3 things need attention at this station/)).toBeInTheDocument();
    expect(screen.getByText(BENCH_BANNER)).toBeInTheDocument();
    cleanup(); // a reload of the page
    show(overlay({}), reasons(1));
    expect(isBig()).toBe(true);
    expect(screen.getByText(/^1 thing needs attention/)).toBeInTheDocument();
    press("Normal view");
    expect(isBig()).toBe(false);
    cleanup();
    show(overlay({}), reasons(1));
    expect(isBig()).toBe(false);
  });

  it("Big picture: counts the warnings that wait too, because their list is hidden as well", () => {
    window.sessionStorage.setItem("ctd.bench.big", "1");
    show(overlay({}), { blocking_reasons: [], pending_warnings: ["article:LA-1", "posture:A"] });
    expect(screen.getByText(/^2 things need attention at this station/)).toBeInTheDocument();
    cleanup();
    show(overlay({}), { blocking_reasons: [], pending_warnings: [] });
    expect(screen.queryByText(/attention at this station/)).toBeNull();
    window.sessionStorage.clear();
  });

  it("calls the seats Seat 1 and Seat 2, like the picture and the filming tool, with the id next to it", () => {
    const names = ["C1-R1-S1", "C1-R1-S12", "C2-R1-S1", "C1-R2-S1", "C1-R1-S", "A"].map(seatName);
    expect(names).toEqual(["Seat 1", "Seat 12", "Seat C2-R1-S1", "Seat C1-R2-S1", "Seat C1-R1-S", "Seat A"]);
    show(overlay({ restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" }, [], "mediapipe", ["C1-R1-S1", "C1-R1-S2"]));
    for (const n of [1, 2]) {
      const seat = screen.getByRole("region", { name: `Seat ${n}` });
      expect(within(seat).getByText(`C1-R1-S${n}`)).toBeInTheDocument();
    }
  });

  it("shows a raw score as a score, not as a percent, and never rounds it up", () => {
    const shown = ["0.996", "1", "0.29", "0.58", "0", "0.6"].map((n) => shownScore(Number(n)));
    expect(shown).toEqual(["0.99", "1.00", "0.29", "0.58", "0.00", "0.60"]);
    show(overlay({ restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" }, [phone]));
    const seat = screen.getByRole("region", { name: "Seat A" });
    expect(within(seat).getByText("score 0.90")).toBeInTheDocument(); // the lap bar
    expect(within(seat).getByText("score 0.80")).toBeInTheDocument(); // the phone
    expect(seat.textContent).not.toContain("%"); // "98%" reads as "98% sure", which no raw score means
  });

  it("says Paused, and not to wait for the camera, when Pause was pressed", () => {
    vi.spyOn(VisionStore.prototype, "isStale").mockReturnValue(true);
    const snap = (paused: boolean) => ({ ...readySnapshot, mode: "VIDEO", scene: null, paused }) as StationSnapshot;
    const view = renderApp(<BenchView snapshot={snap(true)} />, makeStore(snap(true)));
    act(() => void vi.advanceTimersByTime(250));
    expect(screen.getByText("Paused. Press Play in Demo controls.")).toBeInTheDocument();
    expect(screen.queryByText(/No live readings/)).toBeNull();
    view.unmount();
    renderApp(<BenchView snapshot={snap(false)} />, makeStore(snap(false)));
    act(() => void vi.advanceTimersByTime(250));
    expect(screen.getByText(/No live readings. Waiting for the camera/)).toBeInTheDocument();
    expect(screen.queryByText(/Paused/)).toBeNull();
  });

  it("says so when the webcam was lost and came back, for as long as the app says so", () => {
    const readings = { restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" };
    const push = show({ ...overlay(readings), notes: ["webcam came back"] });
    expect(screen.getByRole("alert")).toHaveTextContent(/webcam was lost and came back.*right camera.*Begin checks/);
    expect(screen.getByText("Bar up")).toBeInTheDocument(); // the readings stay: the camera may well be the right one
    push(overlay(readings)); // somebody pressed Begin checks: the app stops sending the note
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("never passes a recorded clip off as the live camera, also when it stops", () => {
    const readings = { restraint_probs: { OPEN: 0.9 }, restraint_gate: "not passed" };
    const push = show(overlay(readings));
    expect(screen.queryByText(/RECORDED CLIP/)).toBeNull(); // the webcam
    push({ ...overlay(readings), notes: ["recorded clip"] });
    expect(screen.getByText("RECORDED CLIP, not the live camera")).toBeInTheDocument();
    expect(screen.getByText("Bar up")).toBeInTheDocument(); // the readings are real: the AI looks at the clip now
    act(() => void vi.advanceTimersByTime(20_000)); // no more pictures: the last one stays up, so the label must too
    expect(screen.getByText(/No live readings/)).toBeInTheDocument();
    expect(screen.getByText(/RECORDED CLIP/)).toBeInTheDocument();
  });

  it("says so on the Live CV view too, one click away, and never calls a clip live", () => {
    const snap = { ...readySnapshot, mode: "VIDEO", scene: null } as StationSnapshot;
    vi.spyOn(VisionStore.prototype, "acquire").mockReturnValue(() => {}); // no pretend feed
    const subscribed = vi.spyOn(VisionStore.prototype, "subscribe");
    renderApp(<StationView />, makeStore(snap)); // opens on Live CV, not on the bench screen
    const store = subscribed.mock.contexts[0] as VisionStore;
    const push = (o: ReturnType<typeof overlay>) => act(() => store.push(o));
    push(overlay({}));
    expect(screen.getByText("LIVE CV")).toBeInTheDocument();
    expect(screen.queryByText(/RECORDED CLIP/)).toBeNull();
    push({ ...overlay({}), notes: ["recorded clip"] });
    expect(screen.getByText("RECORDED CLIP, not the live camera")).toBeInTheDocument();
    expect(screen.queryByText("LIVE CV")).toBeNull();
    act(() => void vi.advanceTimersByTime(20_000)); // the clip stops: its last picture stays up, and so does the label
    expect(screen.getByText(/RECORDED CLIP/)).toBeInTheDocument();
    push(overlay({})); // back to the webcam
    expect(screen.getByText("LIVE CV")).toBeInTheDocument();
    expect(screen.queryByText(/RECORDED CLIP/)).toBeNull();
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
