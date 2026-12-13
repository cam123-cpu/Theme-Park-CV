import { expect, test } from "./fixtures";

// Main demo flow driven through the UI, failing on any console error or uncaught page error.
test("no console errors during the main demo flow", async ({ backend, dash, page, consoleErrors }) => {
  await backend.startRun("all_clear", 4);
  await dash.open();

  // Start a fresh run from the scenario picker (UI path).
  await page.getByRole("button", { name: /Scenario/ }).click();
  await page.locator(".popover .scn-list").getByRole("button", { name: /^All clear/ }).click();
  await dash.expectAwaitingConfirm(20_000);
  await dash.confirmToReady();

  // Fault → HOLD → evidence → clear → re-confirm.
  await dash.injectViaMenu(/^Raise lap bar C2-R1-S2/);
  await dash.expectState("HOLD", 3_000);
  await dash.reasons.first().click();
  await expect(dash.drawer("Seat C2-R1-S2")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(dash.drawer("Seat C2-R1-S2")).toBeHidden();
  await dash.clearFaults.click();
  await dash.expectAwaitingConfirm(10_000);
  await dash.confirmToReady();

  // Replay round-trip (timeline lives in the Details drawer).
  await dash.openDetails("Timeline");
  await dash.timeline.getByRole("button", { name: /^Replay evidence for event/ }).first().click();
  await expect(dash.replayBanner).toBeVisible();
  await page.getByRole("button", { name: "Exit replay" }).click();
  await expect(dash.replayBanner).toBeHidden();

  // Speed change, dispatch and a full cycle.
  await page.getByRole("radio", { name: "2×" }).click();
  await expect(page.getByRole("radio", { name: "2×" })).toHaveAttribute("aria-checked", "true");
  await dash.dispatch.click();
  await expect(dash.headline).toHaveText("DISPATCHING", { timeout: 3_000 });
  await expect(dash.headline).toHaveText("LOADING", { timeout: 20_000 });

  expect((await backend.current()).speed).toBe(2);
  expect(consoleErrors, consoleErrors.join("\n")).toEqual([]);
});
