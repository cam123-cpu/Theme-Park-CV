import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MOCK_EVENTS } from "../fixtures/events";
import {
  awaitingConfirmSnapshot,
  faultCameraSnapshot,
  holdLapBarSnapshot,
  holdPhoneSnapshot,
  readySnapshot,
} from "../fixtures/snapshots";
import { makeStore, renderApp, spyApi } from "../test/helpers";
import { AttentionPanel } from "./AttentionPanel";
import { StatusHeader } from "./StatusHeader";
import { ReasonModal } from "./ReasonModal";
import { ReplayBanner } from "./ReplayBanner";
import { SeatGrid } from "./SeatGrid";
import { StationView } from "./StationView";
import { Timeline } from "./Timeline";
import { StreamBanner } from "./StreamBanner";
import { Dashboard } from "../App";
import { render } from "@testing-library/react";

/** Status header (state + primary actions) and the attention list, as on the dashboard. */
function DecisionPanel() {
  return (
    <>
      <StatusHeader />
      <AttentionPanel />
    </>
  );
}

describe("DecisionPanel", () => {
  it("shows the state headline and blocking reasons in rank order", () => {
    renderApp(<DecisionPanel />, makeStore(holdLapBarSnapshot));
    expect(screen.getByTestId("state-headline")).toHaveTextContent("HOLD");
    const items = screen.getAllByRole("button", { name: /Lap bar open|Operator visual check/ });
    expect(items[0]).toHaveTextContent("Lap bar open — C2-R1-S2");
    expect(items[1]).toHaveTextContent("Operator visual check not observed");
  });

  it("clicking a blocking reason selects its seat and highlights it in the station view", () => {
    const { store } = renderApp(
      <>
        <StationView />
        <DecisionPanel />
        <SeatGrid />
      </>,
      makeStore(holdLapBarSnapshot),
    );
    fireEvent.click(screen.getByRole("button", { name: /Lap bar open — C2-R1-S2/ }));
    expect(store.getState().selection).toMatchObject({ kind: "seat", id: "C2-R1-S2", checkId: "seat.C2-R1-S2.restraint" });
    expect(store.getState().drawerOpen).toBe(true);
    const card = document.querySelector('[data-seat="C2-R1-S2"]')!;
    expect(card).toHaveAttribute("aria-pressed", "true");
    expect(document.querySelectorAll(".sim-scene .hl-ring").length).toBeGreaterThan(0);
  });

  it("disables confirm and dispatch per backend action flags and shows the reasons", () => {
    renderApp(<DecisionPanel />, makeStore(holdLapBarSnapshot));
    expect(screen.getByRole("button", { name: /Confirm all clear/ })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Dispatch \(simulated\)/ })).toBeDisabled();
    expect(screen.getByText("Decision is HOLD: 2 blocking checks")).toBeInTheDocument();
    expect(screen.getByText("Station is not READY")).toBeInTheDocument();
  });

  it("enables confirm only when can_confirm, and posts CONFIRM_CLEAR", async () => {
    const api = spyApi();
    renderApp(<DecisionPanel />, makeStore(awaitingConfirmSnapshot), api);
    const confirm = screen.getByRole("button", { name: /Confirm all clear/ });
    expect(confirm).toBeEnabled();
    expect(screen.getByRole("button", { name: /Dispatch \(simulated\)/ })).toBeDisabled();
    fireEvent.click(confirm);
    await waitFor(() => expect(api.operatorAction).toHaveBeenCalledWith(expect.objectContaining({ action_type: "CONFIRM_CLEAR" })));
    expect(await screen.findByText(/ACCEPTED/)).toBeInTheDocument();
  });

  it("enables dispatch when can_dispatch", () => {
    renderApp(<DecisionPanel />, makeStore(readySnapshot));
    expect(screen.getByRole("button", { name: /Dispatch \(simulated\)/ })).toBeEnabled();
    expect(screen.getByRole("button", { name: /Confirm all clear/ })).toBeDisabled();
  });

  it("never presents a stale READY as live: banner flags STREAM LOST and actions are disabled", () => {
    renderApp(<DecisionPanel />, makeStore(readySnapshot, { status: "stale" }));
    const banner = screen.getByRole("status", { name: /stream lost, not live/i });
    expect(banner).toHaveTextContent("STREAM LOST");
    expect(banner.className).toContain("tone-stale");
    expect(screen.getByRole("button", { name: /Dispatch \(simulated\)/ })).toBeDisabled();
    expect(screen.getAllByText(/Stream not live/).length).toBeGreaterThan(0);
  });

  it("shows loose-article actions for the blocking article and posts with its track id", async () => {
    const api = spyApi();
    renderApp(<DecisionPanel />, makeStore(holdPhoneSnapshot), api);
    fireEvent.click(screen.getByRole("button", { name: "Guest secured item" }));
    await waitFor(() =>
      expect(api.operatorAction).toHaveBeenCalledWith(
        expect.objectContaining({ action_type: "GUEST_SECURED_ITEM", target_id: "art-0007" }),
      ),
    );
  });

  it("offers override only for UNKNOWN checks", () => {
    renderApp(<DecisionPanel />, makeStore(holdPhoneSnapshot));
    const select = screen.getByRole("combobox", { name: /UNKNOWN check to override/ });
    const options = within(select).getAllByRole("option").map((o) => o.textContent);
    expect(options).toEqual(["seat.C3-R2-S1.belt"]);
    // HOLD lap bar fixture has an UNKNOWN operator check but the HOLD restraint is not offered
    renderApp(<DecisionPanel />, makeStore(holdLapBarSnapshot));
    const opts2 = within(screen.getAllByRole("combobox", { name: /UNKNOWN check to override/ })[1])
      .getAllByRole("option")
      .map((o) => o.textContent);
    expect(opts2).not.toContain("seat.C2-R1-S2.restraint");
  });
});

describe("ReasonModal", () => {
  it("requires a typed reason of at least 8 characters before submitting an override", async () => {
    const onSubmit = vi.fn();
    render(
      <ReasonModal variant="override" title="Override" subject="seat.C3-R2-S1.belt" confirmLabel="Submit override" onSubmit={onSubmit} onClose={() => {}} />,
    );
    expect(screen.getByText(/OVERRIDE IS NOT A VISION PASS/)).toBeInTheDocument();
    const submit = screen.getByRole("button", { name: "Submit override" });
    const box = screen.getByRole("textbox");
    expect(submit).toBeDisabled();
    fireEvent.change(box, { target: { value: "  short  " } });
    expect(submit).toBeDisabled();
    fireEvent.change(box, { target: { value: "Belt checked by hand" } });
    expect(submit).toBeEnabled();
    fireEvent.click(submit);
    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith("Belt checked by hand"));
  });

  it("closes on Escape", () => {
    const onClose = vi.fn();
    render(<ReasonModal variant="false-detection" title="FD" subject="x" confirmLabel="OK" onSubmit={() => {}} onClose={onClose} />);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalled();
  });

  it("override flow from the decision panel posts OVERRIDE with the reason", async () => {
    const api = spyApi();
    renderApp(<DecisionPanel />, makeStore(holdPhoneSnapshot), api);
    fireEvent.click(screen.getByRole("button", { name: "OVERRIDE…" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Physically verified belt buckled" } });
    fireEvent.click(screen.getByRole("button", { name: "Submit override" }));
    await waitFor(() =>
      expect(api.operatorAction).toHaveBeenCalledWith(
        expect.objectContaining({ action_type: "OVERRIDE", target_id: "seat.C3-R2-S1.belt", reason: "Physically verified belt buckled" }),
      ),
    );
  });
});

describe("SeatGrid", () => {
  it("renders 12 seat cards grouped by car, with status label and icon text", () => {
    renderApp(<SeatGrid />, makeStore(holdLapBarSnapshot));
    const cards = document.querySelectorAll(".seat-card");
    expect(cards).toHaveLength(12);
    expect(screen.getByRole("listitem", { name: "Car 1" })).toBeInTheDocument();
    const c = document.querySelector('[data-seat="C2-R1-S2"]')!;
    expect(c).toHaveTextContent("HOLD");
    expect(c).toHaveTextContent("OPEN");
  });

  it("dims seat results during a system FAULT", () => {
    renderApp(<SeatGrid />, makeStore(faultCameraSnapshot));
    expect(screen.getByRole("note")).toHaveTextContent(/untrusted imagery/);
  });
});

describe("Replay", () => {
  it("clicking an event with a snapshot enters replay and shows the not-live banner", async () => {
    const api = spyApi();
    const store = makeStore(holdPhoneSnapshot, { events: MOCK_EVENTS });
    renderApp(
      <>
        <ReplayBanner />
        <Timeline />
        <DecisionPanel />
      </>,
      store,
      api,
    );
    const btn = screen.getAllByRole("button", { name: /Replay evidence for event 8/ })[0];
    fireEvent.click(btn);
    const banner = await screen.findByTestId("replay-banner");
    expect(banner).toHaveTextContent(/REPLAY — frame 214 @ .* — not live/);
    expect(api.snapshot).toHaveBeenCalledWith(holdPhoneSnapshot.run_id, "snap-0214-a");
    expect(screen.getByText(/REPLAY — STORED FRAME, NOT LIVE/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Confirm all clear/ })).toBeDisabled();
    // step to the next evidence event
    fireEvent.click(screen.getByRole("button", { name: "Next evidence event" }));
    await waitFor(() => expect(store.getState().replay?.eventSeq).toBe(9));
    fireEvent.click(screen.getByRole("button", { name: /Exit replay/ }));
    expect(store.getState().replay).toBeNull();
    expect(screen.queryByTestId("replay-banner")).toBeNull();
  });

  it("timeline filters by event group", () => {
    renderApp(<Timeline />, makeStore(holdPhoneSnapshot, { events: MOCK_EVENTS }));
    fireEvent.click(screen.getByRole("button", { name: "Operator" }));
    const rows = document.querySelectorAll(".tl-list li");
    expect(rows).toHaveLength(MOCK_EVENTS.filter((e) => e.event_type.startsWith("OPERATOR")).length);
  });
});

describe("Stream banner and dashboard", () => {
  it("shows STREAM LOST when disconnected", () => {
    renderApp(<StreamBanner />, makeStore(readySnapshot, { status: "disconnected" }));
    expect(screen.getByTestId("stream-lost")).toHaveTextContent(/STREAM LOST.*NOT LIVE/);
  });

  it("renders the full dashboard from a fixture without crashing", async () => {
    const store = makeStore(holdPhoneSnapshot, { events: MOCK_EVENTS });
    await act(async () => {
      renderApp(<Dashboard />, store);
    });
    expect(document.querySelector(".wordmark")?.textContent).toBe("ClearToDispatch");
    expect(screen.getByRole("group", { name: "Simulated overhead station view" })).toBeInTheDocument();
    expect(screen.getByText(/SIMULATED GROUND TRUTH · station-sim\/1.0.0/)).toBeInTheDocument();
  });
});
