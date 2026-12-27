import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { readySnapshot } from "../../fixtures/snapshots";
import type { Api } from "../../lib/api";
import { AppProvider, useApp } from "../../lib/AppContext";
import { normalizeOverlay, type VisionStore } from "../../lib/vision";
import { LiveCvView } from "./LiveCvView";

const box = (x: number, y: number, w: number, h: number) => [
  [x, y],
  [x + w, y],
  [x + w, y + h],
  [x, y + h],
];
const picture = (width: number, height: number, x: number) =>
  normalizeOverlay({
    camera_id: "webcam_bench",
    width,
    height,
    model: {},
    tracks: [],
    seats: [
      { seat_id: "C1-R1-S1", polygon: box(x, 20, 200, 400) },
      { seat_id: "C1-R1-S2", polygon: box(x + 300, 20, 200, 400) },
    ],
  })!;

let vision: VisionStore;
function Grab() {
  vision = useApp().vision;
  return null;
}
const page = (runId: string) => (
  <AppProvider api={{ runs: async () => [] } as unknown as Api} connect={false}>
    <Grab />
    <LiveCvView snapshot={{ ...readySnapshot, mode: "VIDEO", run_id: runId }} camera={null} />
  </AppProvider>
);
const push = (...args: Parameters<typeof picture>) => act(async () => vision.push(picture(...args)));
const firstCorner = () => screen.getByLabelText(/^C1-R1-S1 vertex 1 at/).getAttribute("aria-label");

/** Draws on a 960x540 picture: the first corner goes from 50 to another place. */
async function draw() {
  const { rerender } = render(page("run-1"));
  await push(960, 540, 50);
  fireEvent.click(screen.getByText("Edit seat zones"));
  expect(firstCorner()).toContain("at 50, 20");
  fireEvent.keyDown(screen.getByLabelText(/^C1-R1-S1 vertex 1 at/), { key: "ArrowRight" });
  expect(firstCorner()).not.toContain("at 50, 20");
  return rerender;
}

describe("a seat drawing", () => {
  afterEach(() => vi.restoreAllMocks());

  it("is still there after Done, in the same demo", async () => {
    await draw();
    const moved = firstCorner();
    fireEvent.click(screen.getByText("Done"));
    fireEvent.click(screen.getByText("Edit seat zones"));
    expect(firstCorner()).toBe(moved);
  });

  it("is not laid over the picture of another camera", async () => {
    await draw();
    fireEvent.click(screen.getByText("Done"));
    await push(640, 480, 10);
    fireEvent.click(screen.getByText("Edit seat zones"));
    expect(firstCorner()).toContain("at 10, 20");
  });

  it("does not come back after the demo was started again with other seats", async () => {
    const rerender = await draw();
    fireEvent.click(screen.getByText("Done"));
    rerender(page("run-2"));
    await push(960, 540, 90);
    fireEvent.click(screen.getByText("Edit seat zones"));
    expect(firstCorner()).toContain("at 90, 20");
  });

  it("is not saved for a picture that changed its size in the meantime", async () => {
    URL.createObjectURL = vi.fn(() => "blob:x");
    await draw();
    await push(640, 480, 10);
    fireEvent.click(screen.getByText(/Download seats.json/));
    expect(URL.createObjectURL).not.toHaveBeenCalled();
    expect(firstCorner()).toContain("at 10, 20");
  });
});
