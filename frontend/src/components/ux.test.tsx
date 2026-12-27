import { act, cleanup, fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MOCK_EVENTS } from "../fixtures/events";
import { buildSnapshot, holdLapBarSnapshot, holdPhoneSnapshot, phoneTrack, readySnapshot } from "../fixtures/snapshots";
import type { AuditEvent } from "../lib/contracts";
import { evidenceForCheck, stabilityText } from "../lib/format";
import { articleWhere, humanizeText, isInTransit, seatWords, simPhaseLabel } from "../lib/status";
import { makeStore, renderApp, spyApi } from "../test/helpers";
import { ExportArea } from "./ControlBar";
import { AttentionPanel } from "./AttentionPanel";
import { StatusHeader } from "./StatusHeader";
import { SystemInfo } from "./DetailsDrawer";
import { vi } from "vitest";
import { ArticleDetail, EvidenceDrawer } from "./EvidenceDrawer";
import { Footer } from "./Footer";
import { SeatGrid } from "./SeatGrid";
import { StationChecks } from "./StationChecks";
import { StationView } from "./StationView";
import { TopBar } from "./TopBar";

function DecisionPanel() {
  return (
    <>
      <StatusHeader />
      <AttentionPanel />
    </>
  );
}

describe("presentation helpers", () => {
  it("humanizes raw identifiers in titles", () => {
    expect(humanizeText("Platform objects not verified — platform_objects")).toBe(
      "Platform objects not verified",
    );
    expect(humanizeText("Unattributed phone in load_platform near storage_bins")).toBe(
      "Unattributed phone in load platform near storage bins",
    );
    expect(humanizeText("Lap bar open — C2-R1-S2")).toBe("Lap bar open — C2-R1-S2");
  });

  it("names the seat of a loose item like the rest of the two-chair screen", () => {
    const item = holdPhoneSnapshot.articles[0];
    const seat = holdPhoneSnapshot.seats[0];
    const snap = (ids: string[]) => ({
      ...holdPhoneSnapshot,
      seats: ids.map((seat_id) => ({ ...seat, seat_id })),
      articles: [{ ...item, seat_id: "C1-R1-S2", status: "HOLD" as const, blocks_dispatch: true }],
      blocking_reasons: [],
    });
    const box = () => screen.getByRole("group", { name: "Loose article actions" });
    const bench = snap(["C1-R1-S1", "C1-R1-S2"]);
    renderApp(<AttentionPanel />, makeStore(bench));
    expect(box()).toHaveTextContent("· Seat 2");
    expect(box()).not.toHaveTextContent("C1-R1-S2");
    cleanup();
    const ride = snap(["C1-R1-S1", "C1-R1-S2", "C2-R1-S1"]);
    renderApp(<AttentionPanel />, makeStore(ride));
    expect(box()).toHaveTextContent("· C1-R1-S2");
  });

  it("says Seat 2 for C1-R1-S2 only when the ride is one row, and never inside a check's name", () => {
    const row = [{ seat_id: "C1-R1-S1" }, { seat_id: "C1-R1-S2" }];
    expect(seatWords("HOLD — Unsecured phone — C1-R1-S2 (+12 more)", row)).toBe("HOLD — Unsecured phone — Seat 2 (+12 more)");
    expect(seatWords("Look at seat C1-R1-S1 and confirm", row)).toBe("Look at Seat 1 and confirm");
    expect(seatWords("C1-R1-S1, C1-R1-S12.", row)).toBe("Seat 1, Seat 12.");
    for (const same of ["seat.C1-R1-S2.restraint reads UNKNOWN", "C1-R1-S2.restraint", "C2-R1-S2", "XC1-R1-S2", "C1-R1-S2b"])
      expect(seatWords(same, row)).toBe(same);
    // Another row or car, or no seats at all: "Seat 2" could be anywhere.
    for (const seats of [[...row, { seat_id: "C1-R2-S1" }], [...row, { seat_id: "C2-R1-S1" }], []])
      expect(seatWords("Lap bar open — C1-R1-S2", seats)).toBe("Lap bar open — C1-R1-S2");
  });

  it("labels sim phases and in-transit articles", () => {
    expect(simPhaseLabel("READY_WAIT")).toBe("Train in station");
    expect(simPhaseLabel("OPERATOR_CHECK")).toBe("Operator check");
    const t = { seat_id: null, location: "HAND" as const, status: "RECHECK" as const, zone_type: null };
    expect(isInTransit(t)).toBe(true);
    expect(articleWhere(t)).toBe("in transit");
    expect(articleWhere({ ...t, seat_id: "C2-R1-S2" })).toBe("in hand");
  });

  it("clamps stability to the requirement", () => {
    expect(stabilityText({ consecutive_pass: 94, required: 5, verifying: false })).toBe(
      "5/5 stable (94 frames)",
    );
    expect(stabilityText({ consecutive_pass: 3, required: 5, verifying: true })).toBe("3/5 verifying");
  });

  it("links a check to the snapshot of its latest audit event", () => {
    const ev = (seq: number, check_id: string, snapshot_id: string | null, to: string): AuditEvent =>
      ({
        ...MOCK_EVENTS[0],
        seq,
        event_type: "CHECK_TRANSITION",
        snapshot_id,
        data: { check_id, to_status: to },
      }) as AuditEvent;
    const events = [ev(1, "a", "snap-1", "HOLD"), ev(2, "b", "snap-2", "HOLD"), ev(3, "a", "snap-3", "HOLD")];
    expect(evidenceForCheck(events, "a")).toMatchObject({ snapshotId: "snap-3", eventSeq: 3, latest: true });
    expect(evidenceForCheck(events, "c")).toBeNull();
  });
});

describe("UX behaviours", () => {
  it("shows a calm train-away panel and the raw state while the train is on circuit", () => {
    const snap = buildSnapshot({
      frame: 300,
      state: "CYCLE_RUNNING",
      decision: "HOLD",
      reason: "Train on circuit",
      pending: ["seat.C1-R1-S1.restraint"],
    });
    renderApp(
      <>
        <DecisionPanel />
        <SeatGrid />
        <StationChecks />
      </>,
      makeStore(snap),
    );
    expect(screen.getByTestId("state-headline")).toHaveTextContent("ON CIRCUIT");
    expect(screen.getByTestId("state-raw")).toHaveTextContent("CYCLE_RUNNING");
    expect(screen.getByTestId("train-away")).toHaveTextContent(
      "Train on circuit — checks resume when the train returns",
    );
    expect(screen.queryByRole("list", { name: "Blocking reasons in priority order" })).toBeNull();
    expect(screen.queryByLabelText("Pending warnings")).toBeNull();
    expect(screen.getAllByText("Train away").length).toBe(1);
    expect(screen.getByText(/Train away — results are paused/)).toBeInTheDocument();
  });

  it("collapses pending warnings and hides override outside CHECKING/HOLD", () => {
    const snap = buildSnapshot({
      frame: 240,
      state: "READY",
      decision: "CLEAR",
      reason: "ok",
      pending: ["seat.C1-R1-S1.restraint", "seat.C1-R1-S2.restraint"],
      seats: { "C1-R1-S1": { checks: { belt: { status: "UNKNOWN" } } } },
    });
    renderApp(<DecisionPanel />, makeStore(snap));
    const toggle = screen.getByRole("button", { name: /2 pending warnings/ });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);
    expect(screen.getByText("seat.C1-R1-S1.restraint")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: /UNKNOWN check to override/ })).toBeNull();
  });

  it("drawer offers the evidence snapshot and closing clears the selection and restores focus", () => {
    const events: AuditEvent[] = [
      {
        ...MOCK_EVENTS[0],
        seq: 99,
        event_type: "CHECK_TRANSITION",
        snapshot_id: "snap-x",
        frame_id: 200,
        data: { check_id: "seat.C2-R1-S2.restraint", to_status: "HOLD" },
      } as AuditEvent,
    ];
    const store = makeStore(holdLapBarSnapshot, { events });
    renderApp(
      <>
        <SeatGrid />
        <EvidenceDrawer />
      </>,
      store,
    );
    const card = document.querySelector<HTMLButtonElement>('[data-seat="C2-R1-S2"]')!;
    card.focus();
    fireEvent.click(card);
    const drawer = screen.getByRole("dialog", { name: "Evidence: Seat C2-R1-S2" });
    const first = drawer.querySelector("article")!;
    expect(first).toHaveAttribute("aria-label", "Check seat.C2-R1-S2.restraint");
    expect(screen.getAllByRole("button", { name: /Replay evidence snapshot/ }).length).toBeGreaterThan(0);
    expect(drawer).toHaveTextContent("SIMULATED GROUND TRUTH");
    fireEvent.click(screen.getByRole("button", { name: "Close evidence drawer" }));
    expect(store.getState().selection).toBeNull();
    expect(document.activeElement).toBe(card);
  });

  it("says so when an item's older steps are only in the event log", () => {
    const [first, second] = phoneTrack.history;
    const note = /Older steps are in the event log\./;
    renderApp(<ArticleDetail t={{ ...phoneTrack, history: [second] }} />, makeStore(holdPhoneSnapshot));
    expect(screen.getByText(note)).toBeInTheDocument();
    cleanup();
    renderApp(<ArticleDetail t={{ ...phoneTrack, history: [first, second] }} />, makeStore(holdPhoneSnapshot));
    expect(screen.queryByText(/Older steps are in the event log/)).toBeNull();
  });

  it("pulses the offending seat on a new HOLD and auto-highlights it without opening the drawer", () => {
    const store = makeStore(readySnapshot);
    renderApp(
      <>
        <StationView />
        <SeatGrid />
        <DecisionPanel />
      </>,
      store,
    );
    expect(document.querySelector(".seat-card.is-pulse")).toBeNull();
    act(() => store.dispatch({ type: "snapshot", snapshot: holdLapBarSnapshot }));
    expect(document.querySelector('[data-seat="C2-R1-S2"]')).toHaveClass("is-pulse");
    expect(screen.getByTestId("scene-pulse-C2-R1-S2")).toBeInTheDocument();
    expect(store.getState().selection).toMatchObject({ id: "C2-R1-S2" });
    expect(store.getState().drawerOpen).toBe(false);
  });

  it("station checks show a seat summary row and short labels; footer disclaimer is complete", () => {
    renderApp(
      <>
        <StationChecks />
        <Footer />
        <TopBar />
        <SystemInfo />
      </>,
      makeStore(holdLapBarSnapshot),
    );
    expect(screen.getByTestId("seat-summary")).toHaveTextContent(/Seats:\s*1 HOLD · 11 PASS/);
    expect(screen.getByText("Op. visual check")).toBeInTheDocument();
    expect(screen.getByTestId("footer-disclaimer")).toHaveTextContent(
      "SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A CERTIFIED SAFETY SYSTEM",
    );
    expect(screen.getByRole("link", { name: "Skip to decision" })).toBeInTheDocument();
    expect(screen.getByLabelText("Camera rate and latency")).toHaveTextContent(
      /Camera 10 fps.*frame 42 ms old.*processing 3 ms/,
    );
  });

  it("shows IN TRANSIT for a phone with no seat while it is being moved", () => {
    const moving = {
      ...holdPhoneSnapshot,
      articles: holdPhoneSnapshot.articles.map((a) => ({
        ...a,
        seat_id: null,
        status: "RECHECK" as const,
        zone_type: null,
      })),
    };
    renderApp(<DecisionPanel />, makeStore(moving));
    expect(screen.getByLabelText("Loose article actions")).toHaveTextContent("IN TRANSIT");
  });

  it("never shows a disabled hash chain as verified", async () => {
    const api = spyApi();
    vi.spyOn(api, "verify").mockResolvedValue({
      valid: null,
      events: 10,
      message: "Hash chaining is disabled",
      status: "disabled",
      problems: [],
      gaps: [],
      expectedLastSeq: null,
    });
    renderApp(<ExportArea runId={readySnapshot.run_id} />, makeStore(readySnapshot), api);
    expect(await screen.findByText(/CHAIN NOT VERIFIED \(disabled\)/)).toBeInTheDocument();
    expect(screen.queryByText(/CHAIN VERIFIED/)).toBeNull();
  });
});
