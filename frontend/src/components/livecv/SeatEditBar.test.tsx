import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { SeatProblem } from "./calibration";
import { NEXT_STEP, SeatEditBar } from "./SeatEditBar";

const TOO_SMALL: SeatProblem = { kind: "small", text: "Seat A is too small. Draw it around the whole chair." };

function bar(problem: SeatProblem | null, downloaded = false, withYaml = true) {
  const on = { onCopyYaml: vi.fn(), onDownload: vi.fn(), onReset: vi.fn(), onDone: vi.fn() };
  render(<SeatEditBar problem={problem} downloaded={downloaded} {...on} onCopyYaml={withYaml ? on.onCopyYaml : undefined} />);
  return { on, download: screen.getByRole("button", { name: /Download seats\.json/ }) as HTMLButtonElement };
}

describe("seat editor buttons", () => {
  it("offer the download while the launcher would take the seats", () => {
    const { on, download } = bar(null);
    expect(download.disabled).toBe(false);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText(/Editing seat zones/)).toBeTruthy();
    fireEvent.click(download);
    expect(on.onDownload).toHaveBeenCalledTimes(1);
  });

  it("say what is wrong, and switch the download off, while the launcher would refuse the seats", () => {
    const { on, download } = bar(TOO_SMALL);
    expect(screen.getByRole("alert").textContent).toContain(TOO_SMALL.text);
    expect(download.disabled).toBe(true);
    expect(download.getAttribute("aria-describedby")).toBe(screen.getByRole("alert").id);
    fireEvent.click(download);
    expect(on.onDownload).not.toHaveBeenCalled();
    expect(screen.queryByText(/Editing seat zones/)).toBeNull();
  });

  it("say the next step after a download", () => {
    bar(null, true);
    expect(screen.getByRole("status").textContent).toContain(NEXT_STEP);
    expect(NEXT_STEP).toContain("Ctrl+C");
    expect(NEXT_STEP).toContain("scripts/run_bench.sh --seats");
    expect(NEXT_STEP).toContain("Windows: run_bench.ps1 with --seats");
    expect(NEXT_STEP).not.toContain("Terminal"); // the Mac's name for it: Windows has no such window
  });

  it("have no Copy YAML on the bench, where pasting it would be wrong", () => {
    const { on, download } = bar(null, false, false);
    expect(screen.queryByRole("button", { name: /Copy YAML/ })).toBeNull();
    expect(screen.getAllByRole("button").map((b) => b.textContent?.trim())).toEqual(["Download seats.json", "Reset", "Done"]);
    fireEvent.click(download);
    expect([on.onDownload.mock.calls.length, on.onCopyYaml.mock.calls.length]).toEqual([1, 0]);
  });

  it("put a problem before the next step", () => {
    bar(TOO_SMALL, true);
    expect(screen.getByRole("alert").textContent).toContain(TOO_SMALL.text);
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("keep Reset, Done and Copy YAML working while a seat is wrong", () => {
    const { on } = bar(TOO_SMALL);
    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    fireEvent.click(screen.getByRole("button", { name: /Copy YAML/ }));
    expect([on.onReset.mock.calls.length, on.onDone.mock.calls.length, on.onCopyYaml.mock.calls.length]).toEqual([1, 1, 1]);
  });
});
