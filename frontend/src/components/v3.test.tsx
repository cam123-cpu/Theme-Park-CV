import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Dashboard } from "../App";
import { MOCK_EVENTS } from "../fixtures/events";
import { awaitingConfirmSnapshot, holdLapBarSnapshot, readySnapshot } from "../fixtures/snapshots";
import type { StationSnapshot } from "../lib/contracts";
import { makeStore, renderApp } from "../test/helpers";
import { AttentionPanel } from "./AttentionPanel";
import { EvidenceDrawer } from "./EvidenceDrawer";
import { SeatGrid } from "./SeatGrid";

describe("simplified dashboard", () => {
  it("keeps Details and Demo controls closed by default and opens them on demand", async () => {
    window.localStorage.clear();
    await act(async () => {
      renderApp(<Dashboard />, makeStore(readySnapshot, { events: MOCK_EVENTS }));
    });
    // Disclaimer is always visible.
    expect(screen.getByTestId("footer-disclaimer")).toHaveTextContent(
      "SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A CERTIFIED SAFETY SYSTEM",
    );
    expect(screen.queryByRole("toolbar", { name: "Demo controls" })).toBeNull();
    expect(screen.queryByRole("list", { name: "Audit events" })).toBeNull();

    const demo = screen.getByRole("button", { name: "Demo controls" });
    fireEvent.click(demo);
    expect(demo).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("toolbar", { name: "Demo controls" })).toBeInTheDocument();
    expect(window.localStorage.getItem("ctd.demoControls")).toBe("1");

    const details = screen.getByRole("button", { name: "Details" });
    fireEvent.click(details);
    expect(details).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("list", { name: "Audit events" })).toBeInTheDocument();

    // Tabs are keyboard operable (arrow keys move between tabs).
    const tablist = screen.getByRole("tablist", { name: "Details" });
    const timelineTab = within(tablist).getByRole("tab", { name: "Timeline" });
    expect(timelineTab).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(timelineTab, { key: "ArrowRight" });
    expect(within(tablist).getByRole("tab", { name: "Checks" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("region", { name: "Station checks" })).toBeInTheDocument();
    fireEvent.keyDown(tablist, { key: "End" });
    expect(within(tablist).getByRole("tab", { name: "Export" })).toHaveAttribute("aria-selected", "true");
    fireEvent.click(within(tablist).getByRole("tab", { name: "System" }));
    expect(screen.getByLabelText("Camera rate and latency")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Close details" }));
    expect(screen.queryByRole("tablist", { name: "Details" })).toBeNull();
  });

  it("shows a calm confirmation with the next step when nothing needs attention", () => {
    renderApp(<AttentionPanel />, makeStore(awaitingConfirmSnapshot));
    expect(screen.getByText("No blocking reasons")).toBeInTheDocument();
    expect(screen.getByText(/Next: your own visual check, then Confirm all clear/)).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Blocking reasons in priority order" })).toBeNull();
  });

  it("seat strip shows the finding text for a held seat and nothing extra for a pass", () => {
    renderApp(<SeatGrid />, makeStore(holdLapBarSnapshot));
    expect(document.querySelector('[data-seat="C2-R1-S2"]')).toHaveTextContent(/HOLD\s*Bar OPEN/);
    expect(document.querySelector('[data-seat="C1-R1-S1"]')).toHaveTextContent(/PASS\s*Occupied/);
    expect(screen.getByText("11/12 verified")).toBeInTheDocument();
  });

  it("renders per-camera views in the evidence drawer when the backend sends them (and tolerates absence)", () => {
    const withViews: StationSnapshot = {
      ...holdLapBarSnapshot,
      camera_ids: ["overhead", "side"],
      checks: holdLapBarSnapshot.checks.map((c) =>
        c.check_id === "seat.C2-R1-S2.restraint"
          ? {
              ...c,
              views: [
                { camera_id: "overhead", status: "HOLD", confidence: 0.95, usable: true, note: null },
                { camera_id: "side", status: "UNKNOWN", confidence: null, usable: false, note: "occluded" },
              ],
            }
          : c,
      ),
    };
    const store = makeStore(withViews);
    renderApp(<EvidenceDrawer />, store);
    act(() =>
      store.dispatch({
        type: "select",
        selection: { kind: "seat", id: "C2-R1-S2", checkId: "seat.C2-R1-S2.restraint" },
        openDrawer: true,
      }),
    );
    const table = screen.getByRole("table", { name: "Camera views for seat.C2-R1-S2.restraint" });
    expect(table).toHaveTextContent("overhead");
    expect(table).toHaveTextContent("occluded");
    // Checks without views render no table.
    expect(screen.getAllByRole("table", { name: /^Camera views/ })).toHaveLength(1);
  });
});
