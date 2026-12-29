import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { APIRequestContext, Page, TestInfo } from "@playwright/test";
import { expect, test } from "./fixtures";

// The seat editor on the two-chair bench: it says what is wrong with a seat, and what it lets you download
// is a file the launcher takes. No webcam needed: the sample clip that is in the repo.
const bench = process.env.CTD_BENCH_URL;
test.skip(!bench, "needs an app started with config/rides/webcam_bench.yaml (CTD_BENCH_URL)");

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const python =
  process.platform === "win32"
    ? path.join(repoRoot, ".venv", "Scripts", "python.exe")
    : path.join(repoRoot, ".venv", "bin", "python");
// The launcher's own check of a seat map, for the 640x360 picture of the sample clip.
const LAUNCHER_TAKES = `
import json, sys, yaml
sys.path.insert(0, sys.argv[1] + "/scripts")
import bench
template = yaml.safe_load(open(sys.argv[1] + "/config/rides/webcam_bench.yaml", encoding="utf-8"))
bench.build_config(template, 640, 360, json.load(open(sys.argv[2], encoding="utf-8")))
print("taken")
`;

// 1440 px is the width of every other spec. At 1280 px the note after a download used to push the buttons
// sideways, so that the second click of a double click landed on another button. 1000 px is a small window,
// where the longest note still has to fit on the two lines kept for it.
for (const width of [1440, 1280, 1000]) seatEditor(width);

function seatEditor(width: number) {
  test(`seat editor at ${width} px: names what is wrong with a seat, and only offers a download the launcher takes`, async ({
    page,
    request,
  }, testInfo) => {
    await page.setViewportSize({ width, height: 900 });
    await body(page, request, testInfo);
  });
}

async function body(page: Page, request: APIRequestContext, testInfo: TestInfo) {
  const run = await request.post(`${bench}/api/runs`, {
    data: { mode: "VIDEO", video_source: "sample:synthetic_station" },
  });
  expect(run.status(), await run.text()).toBe(201);
  await page.goto(`${bench}/?view=bench`);
  await page.getByRole("button", { name: "Live CV", exact: true }).click();
  await page.getByRole("button", { name: "Edit seat zones" }).click();

  const [A, B] = ["C1-R1-S1", "C1-R1-S2"];
  const download = page.getByRole("button", { name: /Download seats\.json/ });
  const problem = page.locator("#lcv-seat-problem");
  const reset = page.getByRole("button", { name: "Reset" });
  const corner = (seat: string, n: number) => page.getByRole("button", { name: new RegExp(`^${seat} vertex ${n} at `) });
  const centre = async (seat: string, n: number) => {
    // At 1000 px the page is wider than the window, and a click on a button at the right can scroll it sideways.
    // Always measure and drag from the same place, or the mouse misses the corner.
    await page.evaluate(() => window.scrollTo(0, 0));
    const b = (await corner(seat, n).boundingBox())!;
    return [b.x + b.width / 2, b.y + b.height / 2] as const;
  };
  const drag = async (seat: string, n: number, x: number, y: number) => {
    const [cx, cy] = await centre(seat, n);
    await page.mouse.move(cx, cy);
    await page.mouse.down();
    await page.mouse.move(x, y, { steps: 6 });
    await page.mouse.up();
  };

  // As opened: the default left and right halves are fine.
  await expect(corner(A, 1)).toBeVisible();
  await expect(problem).toHaveCount(0);
  await expect(download).toBeEnabled();
  // The bench launcher writes its own config, so there is no YAML to paste here.
  await expect(page.getByRole("button", { name: /Copy YAML/ })).toHaveCount(0);
  // Nothing may move when a note appears. Not the buttons: a second click would land on another button. And
  // not the picture, which starts where this bar ends: it would slide away under a corner that is being dragged.
  // (Measured inside the bar, because the rest of the page changes by itself while the clip plays.)
  const place = async () => {
    const bar = (await page.locator(".lcv-toolbar").boundingBox())!;
    const b = (await download.boundingBox())!;
    return { button: [Math.round(b.x - bar.x), Math.round(b.y - bar.y)], barHeight: Math.round(bar.height) };
  };
  const before = await place();

  // A seat squeezed tiny.
  const [ax, ay] = await centre(A, 1);
  for (const n of [2, 3, 4]) await drag(A, n, ax + (n === 4 ? 0 : 14), ay + (n === 2 ? 0 : 14));
  await expect(problem).toHaveText(`Seat ${A} is too small. Draw it around the whole chair.`);
  await expect(problem).toHaveAttribute("role", "alert");
  await expect(download).toBeDisabled();
  expect(await place()).toEqual(before);
  await reset.click();
  await expect(problem).toHaveCount(0);
  await expect(download).toBeEnabled();

  // Two corners swapped, so the sides cross.
  const second = await centre(A, 2);
  const third = await centre(A, 3);
  await drag(A, 2, third[0], third[1]);
  await drag(A, 3, second[0], second[1]);
  await expect(problem).toHaveText(`The sides of seat ${A} cross each other. Make it a simple box.`);
  await expect(download).toBeDisabled();
  await reset.click();

  // Both boxes on one chair.
  for (const n of [1, 2, 3, 4]) {
    const [x, y] = await centre(A, n);
    await drag(B, n, x + 6, y + 6);
  }
  await expect(problem).toHaveText("Two seats cover the same place. Draw one box around each chair.");
  await expect(download).toBeDisabled();
  await reset.click();

  // A normal adjustment can be downloaded, the screen says what to do next, and the launcher takes the file.
  const [bx, by] = await centre(B, 1);
  await drag(B, 1, bx + 30, by + 20);
  await expect(problem).toHaveCount(0);
  const at = (await download.boundingBox())!;
  // The file must stay available after the click: a browser that is slow to pick it up would download nothing.
  const waiting = page.waitForEvent("download");
  const clicked = await download.evaluate((button: HTMLElement) => {
    const files: string[] = [];
    const revoke = URL.revokeObjectURL;
    const create = URL.createObjectURL;
    URL.createObjectURL = (blob: Blob) => {
      const url = create.call(URL, blob);
      if (blob.type === "application/json") files.push(url);
      return url;
    };
    let gone = 0;
    URL.revokeObjectURL = (url: string) => {
      if (files.includes(url)) gone++;
      revoke.call(URL, url);
    };
    button.click();
    URL.createObjectURL = create;
    URL.revokeObjectURL = revoke;
    return { files: files.length, gone };
  });
  expect(clicked).toEqual({ files: 1, gone: 0 });
  const file = testInfo.outputPath("seats.json");
  await (await waiting).saveAs(file);
  const next = page.getByRole("status").filter({ hasText: "seats.json was downloaded" });
  await expect(next).toContainText("Press Ctrl+C where you started the app, then run: scripts/run_bench.sh --seats (Windows:");
  expect(await place()).toEqual(before);
  // A second click at the same spot (a double click) is a second download, never another button.
  const again = page.waitForEvent("download");
  await page.mouse.click(at.x + at.width / 2, at.y + at.height / 2);
  await (await again).cancel();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  const map = JSON.parse(readFileSync(file, "utf8")) as { seats: Record<string, number[][]> };
  expect(Object.keys(map.seats)).toEqual([A, B]);
  expect(execFileSync(python, ["-c", LAUNCHER_TAKES, repoRoot, file], { encoding: "utf8" }).trim()).toBe("taken");

  // One more change: the file is no longer what is on the screen, so the note goes away.
  await corner(B, 2).focus();
  await page.keyboard.press("ArrowLeft");
  await expect(next).toHaveCount(0);
  expect(await place()).toEqual(before);
}
