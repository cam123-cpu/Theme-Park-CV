import type { Locator } from "@playwright/test";
import { expect, test } from "./fixtures";

// Live CV view in mock mode (synthetic overlay, no camera / model): the canvas renders,
// layer toggles change what is drawn, tracks are selectable and the seat-zone editor
// produces YAML without writing anything.

/** Sum of alpha over the overlay canvas (0 = nothing drawn). */
async function inkOf(canvas: Locator): Promise<number> {
  return canvas.evaluate((el) => {
    const c = el as HTMLCanvasElement;
    const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
    let s = 0;
    for (let i = 3; i < d.length; i += 16) s += d[i];
    return s;
  });
}

test("Live CV canvas renders and layer toggles work (mock)", async ({ page, consoleErrors }) => {
  await page.goto("/?mock=1");
  await page.getByRole("button", { name: "Live CV (synthetic)" }).click();

  const canvas = page.getByTestId("livecv-canvas");
  await expect(canvas).toBeVisible();
  await expect(page.locator(".station-view")).toContainText("SYNTHETIC");
  await expect(page.getByTestId("footer-disclaimer")).toBeVisible();
  const box = await canvas.boundingBox();
  expect(box!.width).toBeGreaterThan(300);
  // 16:9 frame.
  expect(Math.abs(box!.width / box!.height - 16 / 9)).toBeLessThan(0.03);

  await expect.poll(() => inkOf(canvas), { message: "overlay draws something" }).toBeGreaterThan(0);
  await expect(page.locator(".lcv-hud-tl")).toContainText(/SRC \d+(\.\d)? fps/);

  // Turn every layer off: the overlay canvas goes blank.
  const bar = page.getByRole("toolbar", { name: "Live CV layers" });
  for (const name of ["Boxes", "Skeletons", "Trails", "Seats", "Labels"]) {
    const b = bar.getByRole("button", { name, exact: true });
    await expect(b).toHaveAttribute("aria-pressed", "true");
    await b.click();
    await expect(b).toHaveAttribute("aria-pressed", "false");
  }
  await expect.poll(() => inkOf(canvas), { message: "all layers off → blank overlay" }).toBe(0);

  // One layer back on (keyboard): something is drawn again.
  const seats = bar.getByRole("button", { name: "Seats", exact: true });
  await seats.focus();
  await page.keyboard.press("Enter");
  await expect(seats).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => inkOf(canvas)).toBeGreaterThan(0);

  const heat = bar.getByRole("button", { name: "Heatmap", exact: true });
  await expect(heat).toHaveAttribute("aria-pressed", "false");
  await heat.click();
  await expect(heat).toHaveAttribute("aria-pressed", "true");

  // Track list: select a person track.
  const tracks = page.getByRole("list", { name: "Person tracks" }).getByRole("button");
  await expect(tracks.first()).toBeVisible();
  await tracks.first().click();
  await expect(tracks.first()).toHaveAttribute("aria-pressed", "true");

  // Seat-zone editor: nudge a vertex with the keyboard, then copy YAML.
  await page.getByRole("button", { name: "Edit seat zones" }).click();
  const v = page.getByRole("button", { name: /^C1-R1-S1 vertex 1 at / });
  await expect(v).toBeVisible();
  const before = await v.getAttribute("aria-label");
  await v.focus();
  await page.keyboard.press("Shift+ArrowRight");
  await expect(v).not.toHaveAttribute("aria-label", before!);
  await page.getByRole("button", { name: "Copy YAML" }).click();
  const dialog = page.getByRole("dialog", { name: "Seat zones YAML" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("textbox", { name: "Generated YAML" })).toHaveValue(
    /seat_regions:\n    C1-R1-S1:/,
  );
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();

  // The two-chair bench has rules for seat shapes (spec 11). They are not this ride's rules: squeeze a seat
  // tiny here and nothing is refused.
  const corner = async (n: number) => {
    const b = (await page.getByRole("button", { name: new RegExp(`^C1-R1-S1 vertex ${n} at `) }).boundingBox())!;
    return [b.x + b.width / 2, b.y + b.height / 2] as const;
  };
  const [x1, y1] = await corner(1);
  for (const n of [2, 3, 4]) {
    const [x, y] = await corner(n);
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x1 + 3, y1 + 3, { steps: 4 });
    await page.mouse.up();
  }
  await expect(v).toHaveAttribute("aria-label", /vertex 1 at /);
  await expect(page.locator("#lcv-seat-problem")).toHaveCount(0);
  await expect(page.getByRole("button", { name: /Download seats\.json/ })).toBeEnabled();
  await page.getByRole("button", { name: "Done" }).click();
  await expect(page.getByRole("button", { name: "Edit seat zones" })).toBeVisible();

  // Back to the scene view.
  await page.getByRole("button", { name: "Scene", exact: true }).click();
  await expect(canvas).toBeHidden();

  expect(consoleErrors, consoleErrors.join("\n")).toEqual([]);
});
