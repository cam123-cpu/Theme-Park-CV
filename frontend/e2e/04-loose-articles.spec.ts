import { expect, test } from "./fixtures";

test("loose-article sequence: phone → bin → hat + bag, operator actions and false-detection validation", async ({
  backend,
  dash,
  page,
}) => {
  await backend.startRun("all_clear", 4);
  await dash.open();
  await dash.expectAwaitingConfirm();
  await dash.confirmToReady();

  const demoBtn = page.getByRole("button", { name: /Loose-article demo/ });
  const steps = page.locator(".popover .demo-steps");
  const step = async (name: RegExp) => {
    if (!(await steps.isVisible())) await demoBtn.click();
    await steps.getByRole("button", { name }).click();
  };

  // 1 · Phone in hand → HOLD "Unsecured phone — C2-R1-S2".
  await step(/^1 · Phone in hand C2-R1-S2/);
  await dash.expectState("HOLD", 5_000);
  await expect(dash.reasons).toHaveCount(1);
  await expect(dash.reasons.first()).toContainText("Unsecured phone — C2-R1-S2");
  await expect(dash.seat("C2-R1-S2")).toHaveAccessibleName(/^Seat C2-R1-S2: HOLD/);
  await expect(dash.seat("C2-R1-S2")).toContainText(/PHONE/);
  await expect(dash.dispatch).toBeDisabled();
  let s = await backend.current();
  expect(s.blocking_reasons[0].check_id).toBe("seat.C2-R1-S2.loose_article");
  expect(s.articles.find((a) => a.article_class === "PHONE")?.status).toBe("HOLD");

  // 2 · Move phone to bin → eventually CLEAR awaiting a fresh confirm.
  await step(/^2 · Move phone to bin/);
  await dash.expectAwaitingConfirm(15_000);
  await expect(dash.reasonsCount).toHaveText("0");
  s = await backend.current();
  expect(s.decision).toBe("CLEAR");
  expect(s.operator_confirmed).toBe(false);
  expect(s.articles.find((a) => a.article_class === "PHONE")?.status).toBe("CLEARED");

  // 3 · Hat C1-R2-S1 + bag on lap C3-R1-S2 → two loose-article blocking reasons.
  await step(/^3 · Hat C1-R2-S1 \+ bag lap C3-R1-S2/);
  await page.keyboard.press("Escape");
  await expect(steps).toBeHidden();
  await dash.expectState("HOLD", 5_000);
  await expect(dash.reasons).toHaveCount(2);
  await expect(dash.reasons.filter({ hasText: "Unsecured hat — C1-R2-S1" })).toHaveCount(1);
  await expect(dash.reasons.filter({ hasText: "Unsecured bag — C3-R1-S2" })).toHaveCount(1);
  await expect(dash.reasonsCount).toHaveText("2");
  s = await backend.current();
  expect(s.blocking_reasons.map((r) => r.check_id).sort()).toEqual([
    "seat.C1-R2-S1.loose_article",
    "seat.C3-R1-S2.loose_article",
  ]);
  const hat = s.articles.find((a) => a.article_class === "HAT")!;
  const bag = s.articles.find((a) => a.article_class === "BAG")!;

  // Select the hat (via its blocking reason) and record "Guest secured item".
  await dash.reasons.filter({ hasText: "Unsecured hat" }).click();
  const hatDrawer = dash.drawer(`Article ${hat.track_id}`);
  await expect(hatDrawer).toBeVisible();
  await expect(hatDrawer).toContainText("HAT");
  await hatDrawer.getByRole("button", { name: "Close evidence drawer" }).click();
  const articleActions = page.getByLabel("Loose article actions");
  await expect(articleActions).toContainText(hat.track_id);
  await articleActions.getByRole("button", { name: "Guest secured item" }).click();
  await expect(dash.feedback).toContainText("ACCEPTED");
  await expect(dash.feedback).toContainText(`${hat.track_id}: guest secured the item recorded`);

  // Select the bag and try "False detection…": a reason of ≥ 8 chars is required.
  await dash.reasons.filter({ hasText: "Unsecured bag" }).click();
  await page.getByRole("dialog", { name: `Evidence: Article ${bag.track_id}` }).getByRole("button", { name: "Close evidence drawer" }).click();
  await expect(articleActions).toContainText(bag.track_id);
  await articleActions.getByRole("button", { name: "False detection…" }).click();
  const modal = page.getByRole("dialog", { name: "Confirm false detection" });
  await expect(modal).toBeVisible();
  await expect(modal).toContainText(bag.track_id);
  const submit = modal.getByRole("button", { name: "Confirm false detection" });
  const reason = modal.getByRole("textbox");
  await expect(submit).toBeDisabled();
  await expect(reason).toHaveAttribute("aria-invalid", "true");
  await reason.fill("  bag  ");
  await expect(submit).toBeDisabled();
  await expect(modal).toContainText("3/8 characters minimum");
  await reason.fill("Strap shadow, no bag present");
  await expect(reason).toHaveAttribute("aria-invalid", "false");
  await expect(modal).toContainText("— OK");
  await expect(submit).toBeEnabled();
  await submit.click();
  await expect(modal).toBeHidden();
  await expect(dash.feedback).toContainText("ACCEPTED");

  // Backend audit records both operator resolutions, attributed to the operator.
  const events = await backend.events(s.run_id);
  const ops = events.filter((e) => e.event_type === "OPERATOR_ACTION").map((e) => e.summary).join("\n");
  expect(ops).toMatch(/GUEST_SECURED_ITEM/);
  expect(ops).toMatch(/FALSE_DETECTION_CONFIRMED/);
});
