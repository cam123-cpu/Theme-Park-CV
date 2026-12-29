/**
 * The seat editor must refuse exactly the seat maps the bench launcher refuses. The same cases are checked
 * against scripts/bench.py by backend/tests/bench/test_seat_cases.py.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { Polygon } from "../../lib/contracts";
import { benchSeatProblem, insideShape, seatOverlap, seatProblem, seatRegionsYaml, seatsJson } from "./calibration";

interface Case {
  name: string;
  width: number;
  height: number;
  seats: Record<string, Polygon>;
  /** null for a map that is fine, else the kind of the first problem. */
  problem: string | null;
}

const file = path.join(path.dirname(fileURLToPath(import.meta.url)), "seats.cases.json");
const { cases } = JSON.parse(readFileSync(file, "utf8")) as { cases: Case[] };

const box = (x1: number, x2: number, y1 = 40, y2 = 500): Polygon => [
  [x1, y1],
  [x2, y1],
  [x2, y2],
  [x1, y2],
];
const SIZE = { width: 960, height: 540 };

describe("seat rules (cases shared with scripts/bench.py)", () => {
  it("has cases of every kind", () =>
    expect(new Set(cases.map((c) => c.problem))).toEqual(
      new Set([null, "corners", "count", "outside", "cross", "small", "overlap"]),
    ));

  it.each(cases)("$name", ({ width, height, seats, problem }) => {
    expect(seatProblem(seats, { width, height })?.kind ?? null).toBe(problem);
  });

  it("names the seat and says what to do", () => {
    const fine = box(520, 920);
    expect(seatProblem({ A: box(40, 50, 40, 50), B: fine }, SIZE)?.text).toBe(
      "Seat A is too small. Draw it around the whole chair.",
    );
    expect(seatProblem({ A: fine, B: [[40, 40], [440, 500], [440, 40], [40, 500]] }, SIZE)?.text).toBe(
      "The sides of seat B cross each other. Make it a simple box.",
    );
    expect(seatProblem({ A: fine, B: box(40, 970) }, SIZE)?.text).toBe("Seat B is outside the picture.");
    expect(seatProblem({ A: fine, B: fine }, SIZE)?.text).toBe(
      "Two seats cover the same place. Draw one box around each chair.",
    );
  });

  it("judges the numbers the file will hold, which are rounded to one decimal", () => {
    // 50 x 51.86 is big enough as drawn, and the file holds 51.9. 50 x 51.84 becomes 51.8: too small.
    const other = box(520, 920);
    expect(seatProblem({ A: box(40, 90, 40, 91.86), B: other }, SIZE)).toBeNull();
    expect(seatProblem({ A: box(40, 90, 40, 91.84), B: other }, SIZE)?.kind).toBe("small");
    const held = JSON.parse(seatsJson({ A: box(40, 90, 40, 91.84), B: other }, SIZE)) as { seats: Record<string, Polygon> };
    expect(held.seats.A[2]).toEqual([90, 91.8]);
  });

  it("a point is inside a shape only within its outline", () => {
    // An L: its box is 10 x 10, its notch is not part of it.
    const corner: Polygon = [[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]];
    expect([insideShape([2, 2], corner), insideShape([8, 2], corner), insideShape([2, 8], corner)]).toEqual([true, true, true]);
    expect([insideShape([8, 8], corner), insideShape([12, 2], corner), insideShape([-1, 5], corner)]).toEqual([false, false, false]);
  });

  it.each([
    ["apart", box(520, 920), 0],
    ["40% shared", box(280, 680), 0.4],
    ["60% shared", box(200, 600), 0.6],
    ["the same box", box(40, 440), 1],
    ["a small box inside", box(100, 150, 100, 150), 1],
  ] as const)("overlap is the part of the smaller seat that lies in the other: %s", (_name, other, share) => {
    expect(seatOverlap(box(40, 440), other)).toBeCloseTo(share, 1);
    expect(seatOverlap(other, box(40, 440))).toBeCloseTo(share, 1);
  });

  it("are the bench launcher's rules: no other camera's seats are judged by them", () => {
    const tiny = { A: box(40, 50, 40, 50), B: box(45, 55, 45, 55) };
    expect(benchSeatProblem("webcam_bench", tiny, SIZE)?.kind).toBe("small");
    expect(benchSeatProblem("platform_cam_1", tiny, SIZE)).toBeNull();
    expect(benchSeatProblem("camera", { A: box(40, 440), B: box(40, 440) }, SIZE)).toBeNull();
  });

  it("the bench needs its two seats, each with 3 to 50 corners, as the launcher does", () => {
    const line: Polygon = [[520, 40], [920, 500]];
    expect(seatProblem({}, SIZE)?.text).toBe("The bench needs exactly 2 seats, and this picture has 0.");
    expect(seatProblem({ A: box(40, 440) }, SIZE)?.text).toBe("The bench needs exactly 2 seats, and this picture has 1.");
    expect(seatProblem({ A: box(40, 440), B: line }, SIZE)?.text).toBe("Seat B needs 3 to 50 corners.");
    // the corners come first, as in the launcher, which cannot read such a file at all
    expect(seatProblem({ B: line }, SIZE)?.kind).toBe("corners");
    expect(benchSeatProblem("webcam_bench", { A: box(40, 440) }, SIZE)?.kind).toBe("count");
    expect(benchSeatProblem("platform_cam_1", { A: box(40, 440) }, SIZE)).toBeNull();
    expect(benchSeatProblem("platform_cam_1", { A: line }, SIZE)).toBeNull();
  });
});

describe("copy YAML in the bench demo", () => {
  it("says not to paste it, and nowhere says to paste it, because the bench launcher writes its own config", () => {
    const text = seatRegionsYaml("webcam_bench", { A: box(40, 440) }, SIZE);
    expect(text).toContain('# Bench demo (scripts/run_bench.sh): do NOT paste this. Click "Download seats.json"');
    expect(text).not.toMatch(/paste under/i);
    expect(text.match(/paste/gi)).toHaveLength(1);
    expect(text.split("\n").filter((l) => !l.startsWith("#"))[0]).toBe("  seat_regions:");
  });

  it("keeps the paste advice for every other camera", () => {
    const text = seatRegionsYaml("platform_cam_1", { A: box(40, 440) }, SIZE);
    expect(text).not.toContain("Bench demo");
    expect(text).toContain("# Paste under cameras[camera_id: platform_cam_1]");
  });
});
