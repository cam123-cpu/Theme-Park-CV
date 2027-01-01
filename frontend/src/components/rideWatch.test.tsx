import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { RideWatchNow } from "../lib/contracts";
import { makeStore, renderApp, spyApi } from "../test/helpers";
import { RideWatchBar } from "./RideWatchBar";

const now: RideWatchNow = {
  name: "coaster", source: "camera", running: true, updated: 1_800_000_000, passes: 30, unsure: 0, lost: false, not_watched_s: 0, slow: false, not_saved: 0, per_hour: 24.4,
  last_seconds: 1.2, shake: 0.512, word: "AS USUAL", why: null,
};
async function shown(w: Partial<RideWatchNow>) {
  const api = spyApi();
  api.rideWatch = vi.fn().mockResolvedValue([{ ...now, ...w }]);
  renderApp(<RideWatchBar />, makeStore(null), api);
  return (await screen.findByLabelText("Ride watch coaster")).textContent!;
}

describe("RideWatchBar", () => {
  it("shows the count, the speed and the shake", async () => {
    const t = await shown({});
    expect(t).toContain("Passes 30");
    expect(t).toContain("About 24 an hour");
    expect(t).toContain("0.51 px");
    expect(t).toContain("Not an inspection");
    expect(t.toLowerCase()).not.toContain("safe");
  });
  it("says how often it was not sure, and nothing when it always was", async () => {
    expect(await shown({ unsure: 2 })).toContain("Not sure 2 more times");
  });
  it("says it when the camera does not see the track, but not about a watch that has stopped", async () => {
    await shown({ lost: true });
    expect(screen.getByRole("alert")).toHaveTextContent("trains are not counted now");
  });
  it("says how long it was blind, that pictures are few, and that the table waits", async () => {
    const t = await shown({ not_watched_s: 240, slow: true, not_saved: 3 });
    expect(t).toContain("Could not see the track for 4 min");
    expect(t).toContain("a very fast train can be missed");
    expect(t).toContain("close it in Excel");
  });
  it("does not go on saying 'as usual' when a pass could not be measured", async () => {
    const t = await shown({ word: "NOT MEASURED", shake: null });
    expect(t).toContain("could not be measured");
    expect(t).not.toContain("as usual");
  });
  it("does not mention doubt when there was none", async () => {
    expect(await shown({})).not.toContain("Not sure");
  });
  it("warns when the ride shakes more than usual", async () => {
    await shown({ word: "MORE THAN USUAL" });
    expect(screen.getByRole("alert")).toHaveTextContent("have it inspected");
  });
  it("does not call a single shaky pass usual", async () => {
    const t = await shown({ word: "CHECKING" });
    expect(t).toContain("Shook more this time");
    expect(t).not.toContain("as usual");
  });
  it("says so when the watch has stopped, and marks a clip", async () => {
    const t = await shown({ running: false, source: "clip" });
    expect(t).toContain("Not watching now");
    expect(t).toContain("Recorded clip");
  });
  it("shows nothing when there is no watch", async () => {
    const api = spyApi();
    api.rideWatch = vi.fn().mockResolvedValue([]);
    const { container } = renderApp(<RideWatchBar />, makeStore(null), api);
    await waitFor(() => expect(api.rideWatch).toHaveBeenCalled());
    expect(container).toBeEmptyDOMElement();
  });
});
