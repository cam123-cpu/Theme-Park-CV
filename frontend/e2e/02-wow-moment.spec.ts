import { expect, test } from "./fixtures";

// The headline demo beat, at 1x speed: READY → rider raises a lap bar → HOLD in well
// under 1.5 s, with the seat, the reason and the evidence all pointing at C2-R1-S2.
test("wow moment: raise lap bar C2-R1-S2 from READY → HOLD, evidence, clear → re-verify → fresh confirm", async ({
  backend,
  dash,
  page,
}) => {
  await backend.startRun("all_clear", 1);
  await dash.open();
  await dash.expectAwaitingConfirm(20_000);
  await dash.confirmToReady();

  // Inject via the UI fault menu and time the HOLD.
  const t0 = Date.now();
  await dash.injectViaMenu(/^Raise lap bar C2-R1-S2/);
  await expect(dash.headline).toHaveText("HOLD", { timeout: 1_500 });
  const holdMs = Date.now() - t0;
  test.info().annotations.push({ type: "hold-latency-ms", description: String(holdMs) });
  expect(holdMs).toBeLessThan(1_500);

  await expect(dash.topState).toHaveAccessibleName(/^Live station state HOLD/);
  await expect(dash.decisionPanel).toContainText("Decision HOLD");
  // Any non-CLEAR decision revokes the confirmation.
  await expect(dash.decisionPanel).toContainText("Operator confirmed NO");
  await expect(dash.stateReason).toContainText("C2-R1-S2");
  await expect(dash.reasons.first()).toContainText("Lap bar open — C2-R1-S2");
  await expect(dash.seat("C2-R1-S2")).toHaveAccessibleName(/^Seat C2-R1-S2: HOLD/);
  await expect(dash.seat("C2-R1-S2")).toContainText(/Bar\s*OPEN/);
  await expect(dash.dispatch).toBeDisabled();
  await expect(dash.dispatch).toHaveAccessibleDescription(/HOLD/);
  await expect(dash.confirm).toBeDisabled();
  await expect(page.getByRole("button", { name: /Inject fault/ })).toContainText("1"); // active-fault badge

  const held = await backend.current();
  expect(held.station_state).toBe("HOLD");
  expect(held.operator_confirmed).toBe(false);
  expect(held.active_faults).toEqual(["raise_lap_bar_C2-R1-S2"]);
  expect(held.blocking_reasons[0].check_id).toBe("seat.C2-R1-S2.restraint");

  // Click the blocking reason → evidence drawer for that seat.
  await dash.reasons.first().click();
  const drawer = dash.drawer("Seat C2-R1-S2");
  await expect(drawer).toBeVisible();
  await expect(drawer.getByRole("article", { name: "Check seat.C2-R1-S2.restraint" })).toBeVisible();
  await expect(drawer).toContainText("HOLD");
  await expect(dash.seat("C2-R1-S2")).toHaveAttribute("aria-pressed", "true");
  await drawer.getByRole("button", { name: "Close evidence drawer" }).click();
  await expect(drawer).toBeHidden();

  // Clear faults → re-verifying (transient, ~0.5 s at 1x) → CLEAR awaiting a fresh confirm.
  const sawVerifying = page.waitForFunction(
    () => {
      const reason = document.querySelector(".decision-panel .state-reason")?.textContent ?? "";
      const seat = document.querySelector('button.seat-card[data-seat="C2-R1-S2"]')?.getAttribute("aria-label") ?? "";
      return reason.startsWith("Verifying") || seat.includes("VERIFYING");
    },
    undefined,
    { polling: "raf", timeout: 10_000 },
  );
  await dash.clearFaults.click();
  await sawVerifying;
  await dash.expectAwaitingConfirm(10_000);
  await expect(dash.seat("C2-R1-S2")).toHaveAccessibleName(/^Seat C2-R1-S2: PASS/);
  await expect(dash.clearFaults).toBeDisabled();

  const after = await backend.current();
  expect(after.decision).toBe("CLEAR");
  expect(after.station_state).toBe("CHECKING");
  expect(after.operator_confirmed).toBe(false);
  expect(after.active_faults).toEqual([]);

  // Backend audit shows the confirmation revocation and the re-verification.
  const events = await backend.events(after.run_id);
  const iFault = events.findIndex((e) => e.event_type === "FAULT_INJECTED");
  const iClear = events.findIndex((e) => e.event_type === "FAULT_CLEARED");
  expect(iFault).toBeGreaterThan(0);
  expect(iClear).toBeGreaterThan(iFault);
  const afterClear = events.slice(iClear).map((e) => e.summary).join("\n");
  expect(afterClear).toMatch(/seat\.C2-R1-S2\.restraint: HOLD → WARN/);

  // A fresh confirm is required before dispatch.
  await dash.confirmToReady();
});
