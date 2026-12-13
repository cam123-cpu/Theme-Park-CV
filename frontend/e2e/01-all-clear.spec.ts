import { expect, test } from "./fixtures";

// Scenario all_clear at 4x: gates close ~1.5 s, CLEAR by ~2 s; cycle timers 2/8/4 s
// become 0.5/2/1 s.
test("all-clear flow: verify → confirm → READY → dispatch → full cycle", async ({ backend, dash }) => {
  await backend.startRun("all_clear", 4);
  await dash.open();

  // Seats verify against the backend.
  await expect(dash.seatsVerified).toHaveText("12/12 verified", { timeout: 20_000 });
  for (const id of ["C1-R1-S1", "C2-R1-S2", "C3-R2-S2"]) {
    await expect(dash.seat(id)).toHaveAccessibleName(new RegExp(`^Seat ${id}: PASS`));
  }

  // CLEAR but awaiting operator confirmation; Dispatch disabled with a reason.
  await dash.expectAwaitingConfirm();
  await expect(dash.page.getByText("No blocking reasons")).toBeVisible();
  await expect(dash.reasonsCount).toHaveText("0");
  const before = await backend.current();
  expect(before.decision).toBe("CLEAR");
  expect(before.operator_confirmed).toBe(false);
  expect(before.actions.can_dispatch).toBe(false);

  // Confirm → READY → Dispatch enabled.
  await dash.confirmToReady();
  await expect(dash.feedback).toContainText("ACCEPTED");
  await expect(dash.feedback).toContainText("All-clear confirmed");
  const ready = await backend.current();
  expect(ready.station_state).toBe("READY");
  expect(ready.operator_confirmed).toBe(true);
  expect(ready.actions.can_dispatch).toBe(true);

  // Dispatch → DISPATCHING → CYCLE_RUNNING → UNLOADING → LOADING.
  await dash.dispatch.click();
  await expect(dash.headline).toHaveText("DISPATCHING", { timeout: 3_000 });
  await expect(dash.dispatch).toBeDisabled();
  await expect(dash.headline).toHaveText("ON CIRCUIT", { timeout: 5_000 }); // CYCLE_RUNNING (raw state shown below)
  await expect(dash.page.getByTestId("state-raw")).toHaveText("State CYCLE_RUNNING");
  await expect(dash.headline).toHaveText("UNLOADING", { timeout: 8_000 });
  await expect(dash.headline).toHaveText("LOADING", { timeout: 8_000 });

  // The audit log recorded the dispatch and every phase transition.
  const events = await backend.events(ready.run_id);
  const actions = events
    .filter((e) => e.event_type === "OPERATOR_ACTION")
    .map((e) => e.summary)
    .join("\n");
  expect(actions).toMatch(/CONFIRM_CLEAR/);
  expect(actions).toMatch(/DISPATCH/);
  const states = events
    .filter((e) => e.event_type === "STATE_TRANSITION")
    .map((e) => e.summary)
    .join("\n");
  for (const s of ["READY", "DISPATCHING", "CYCLE_RUNNING", "UNLOADING", "LOADING"])
    expect(states).toContain(s);
  // Confirmation was used up by the dispatch.
  expect((await backend.current()).operator_confirmed).toBe(false);
});
