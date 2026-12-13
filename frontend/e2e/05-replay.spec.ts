import { expect, test } from "./fixtures";

test("timeline replay: click an evidence event → REPLAY banner with stored frame → exit to live", async ({
  backend,
  dash,
  page,
  request,
}) => {
  await backend.startRun("all_clear", 4);
  await dash.open();
  await dash.expectAwaitingConfirm();
  await dash.injectViaMenu(/^Open gate G3/);
  await dash.expectState("HOLD", 5_000);

  // Pick the HOLD state transition (it carries an evidence snapshot).
  const live = await backend.current();
  let ev: { seq: number; snapshot_id: string | null; summary: string } | undefined;
  await expect
    .poll(async () => {
      const events = await backend.events(live.run_id);
      ev = events.filter((e) => e.event_type === "STATE_TRANSITION" && e.snapshot_id && /HOLD/.test(e.summary)).pop();
      return !!ev;
    })
    .toBe(true);
  const stored = await (await request.get(`/api/runs/${live.run_id}/snapshots/${ev!.snapshot_id}`)).json();
  expect(stored.station_state).toBe("HOLD");

  await dash.clearFaults.click(); // live goes back to CHECKING; the replay must still show the stored HOLD frame
  await expect(dash.topState).toHaveAccessibleName(/^Live station state CHECKING/, { timeout: 10_000 });

  await dash.openDetails("Timeline");
  const row = dash.timeline.getByRole("button", { name: new RegExp(`^Replay evidence for event ${ev!.seq}:`) });
  await row.click();
  await expect(dash.replayBanner).toBeVisible();
  await expect(dash.replayBanner).toContainText(`REPLAY — frame ${stored.frame_id}`);
  await expect(dash.replayBanner).toContainText("not live");
  await expect(dash.replayBanner).toContainText(`event #${ev!.seq}`);
  await expect(page.getByRole("alert", { name: "Replay mode" })).toBeVisible();
  await expect(dash.decisionPanel).toContainText("REPLAY — STORED FRAME, NOT LIVE");
  await expect(dash.headline).toHaveText("HOLD");
  await expect(dash.reasons.first()).toContainText("Gate open — G3");
  await expect(row.locator("xpath=..")).toHaveClass(/is-active/);
  // Top bar keeps reporting the LIVE state, flagged as such.
  await expect(dash.topState).toHaveAccessibleName(/^Live station state CHECKING/);
  await expect(dash.topState).toContainText("LIVE");
  // Operator actions are blocked during replay.
  await expect(dash.confirm).toBeDisabled();

  await page.getByRole("button", { name: "Exit replay" }).click();
  await expect(dash.replayBanner).toBeHidden();
  await expect(dash.decisionPanel).not.toContainText("REPLAY — STORED FRAME");
  await expect(dash.headline).toHaveText("CHECKING");
  await expect(dash.confirm).toBeEnabled();
});
