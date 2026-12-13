import { expect, test } from "./fixtures";

interface FaultCase {
  preset: string;
  /** Fault menu label (from /api/faults). */
  label: RegExp;
  state: "HOLD" | "FAULT";
  decision: "HOLD" | "FAULT";
  /** Top blocking reason as rendered in the UI. */
  reasonStatus: "HOLD" | "UNKNOWN" | "FAULT";
  reasonTitle: string | RegExp;
  checkId: string;
  seat?: { id: string; status: "HOLD" | "UNKNOWN" };
}

const CASES: FaultCase[] = [
  {
    preset: "open_gate_G3",
    label: /^Open gate G3/,
    state: "HOLD",
    decision: "HOLD",
    reasonStatus: "HOLD",
    reasonTitle: "Gate open — G3",
    checkId: "station.gate.G3",
  },
  {
    preset: "person_in_restricted_zone",
    label: /^Person in dispatch envelope/,
    state: "HOLD",
    decision: "HOLD",
    reasonStatus: "HOLD",
    reasonTitle: "Person in restricted zone — dispatch envelope", // UI humanizes raw ids
    checkId: "station.restricted_zone",
  },
  {
    preset: "freeze_camera",
    label: /^Freeze camera/,
    state: "FAULT",
    decision: "FAULT",
    reasonStatus: "FAULT",
    reasonTitle: /Camera fault — sim overhead/, // UI humanizes raw ids
    checkId: "camera.sim_overhead.freshness",
  },
  {
    preset: "occlude_seat_C1-R1-S2",
    label: /^Occlude seat C1-R1-S2/,
    state: "HOLD",
    decision: "HOLD",
    reasonStatus: "UNKNOWN",
    reasonTitle: /not verified — C1-R1-S2/,
    checkId: "seat.C1-R1-S2.occupancy",
    seat: { id: "C1-R1-S2", status: "UNKNOWN" },
  },
  {
    preset: "unbuckle_C3-R1-S1",
    label: /^Unbuckle belt C3-R1-S1/,
    state: "HOLD",
    decision: "HOLD",
    reasonStatus: "HOLD",
    reasonTitle: "Seat belt unbuckled — C3-R1-S1",
    checkId: "seat.C3-R1-S1.belt",
    seat: { id: "C3-R1-S1", status: "HOLD" },
  },
];

test.describe("fault flows (inject from READY via the UI fault menu)", () => {
  for (const c of CASES) {
    test(`${c.preset} → ${c.state}`, async ({ backend, dash, page }) => {
      await backend.startRun("all_clear", 4);
      await dash.open();
      await dash.expectAwaitingConfirm();
      await dash.confirmToReady();

      await dash.injectViaMenu(c.label);
      await dash.expectState(c.state, 5_000);
      await expect(dash.decisionPanel).toContainText(`Decision ${c.decision}`);
      await expect(dash.decisionPanel).toContainText("Operator confirmed NO");
      const top = dash.reasons.first();
      await expect(top).toContainText(c.reasonStatus);
      await expect(top).toContainText(c.reasonTitle);
      await expect(dash.dispatch).toBeDisabled();
      await expect(dash.dispatch).toHaveAccessibleDescription(new RegExp(`Dispatch refused: station is ${c.state}`));
      await expect(dash.confirm).toBeDisabled();
      // HOLD/FAULT offers the audit-only acknowledge.
      await expect(page.getByRole("button", { name: "Acknowledge (audit only)" })).toBeVisible();

      if (c.seat) {
        await expect(dash.seat(c.seat.id)).toHaveAccessibleName(new RegExp(`^Seat ${c.seat.id}: ${c.seat.status}`));
        await expect(dash.seatsVerified).toHaveText("11/12 verified");
      }
      if (c.state === "FAULT") {
        await expect(page.getByRole("note").filter({ hasText: "System FAULT" })).toBeVisible();
      }

      const s = await backend.current();
      expect(s.station_state).toBe(c.state);
      expect(s.decision).toBe(c.decision);
      expect(s.operator_confirmed).toBe(false);
      expect(s.active_faults).toContain(c.preset);
      expect(s.blocking_reasons[0].check_id).toBe(c.checkId);
      expect(s.actions.can_dispatch).toBe(false);
    });
  }

  test("occluded seat: UNKNOWN check can be overridden only with a typed reason", async ({ backend, dash, page }) => {
    await backend.startRun("all_clear", 4);
    await dash.open();
    await dash.expectAwaitingConfirm();
    await dash.injectViaMenu(/^Occlude seat C1-R1-S2/);
    await dash.expectState("HOLD", 5_000);

    const target = page.getByRole("combobox", { name: "UNKNOWN check to override" });
    await expect(target).toHaveValue("seat.C1-R1-S2.occupancy");
    await page.getByRole("button", { name: "OVERRIDE…" }).click();
    const modal = page.getByRole("dialog", { name: "Override UNKNOWN check" });
    await expect(modal).toBeVisible();
    await expect(modal).toContainText("OVERRIDE IS NOT A VISION PASS");
    const submit = modal.getByRole("button", { name: "Submit override" });
    await expect(submit).toBeDisabled();
    await modal.getByRole("textbox").fill("short");
    await expect(submit).toBeDisabled();
    await modal.getByRole("textbox").fill("Seat physically checked by operator — jacket occluding view");
    await expect(submit).toBeEnabled();
    await submit.click();
    await expect(modal).toBeHidden();
    await expect(dash.feedback).toContainText("ACCEPTED");

    const s = await backend.current();
    const ev = await backend.events(s.run_id);
    expect(ev.some((e) => e.event_type === "OPERATOR_ACTION" && /OVERRIDE/.test(e.summary))).toBe(true);
    // Still HOLD: the four other UNKNOWN checks on the seat remain.
    expect(s.decision).toBe("HOLD");
  });

  test("operator_check_missing scenario → HOLD on operator.visual_check (UNKNOWN)", async ({ backend, dash }) => {
    await backend.startRun("operator_check_missing", 4);
    await dash.open();
    await dash.expectState("HOLD", 20_000);
    // HOLD can be entered while gates are still finishing verification; wait until the
    // backend's blocking list settles to the operator check alone, then assert the UI.
    await expect
      .poll(async () => (await backend.current()).blocking_reasons.map((r) => r.check_id), { timeout: 10_000 })
      .toEqual(["operator.visual_check"]);
    const top = dash.reasons.first();
    await expect(top).toContainText("UNKNOWN");
    await expect(top).toContainText("Operator visual check not observed");
    await expect(dash.seatsVerified).toHaveText("12/12 verified");
    await expect(dash.dispatch).toBeDisabled();
    await expect(dash.confirm).toBeDisabled();

    // Clicking the reason opens the operator evidence.
    await top.click();
    const drawer = dash.drawer("Operator");
    await expect(drawer).toBeVisible();
    await expect(drawer.getByRole("article", { name: "Check operator.visual_check" })).toBeVisible();

    const s = await backend.current();
    expect(s.station_state).toBe("HOLD");
    expect(s.blocking_reasons.map((r) => r.check_id)).toEqual(["operator.visual_check"]);
  });
});
