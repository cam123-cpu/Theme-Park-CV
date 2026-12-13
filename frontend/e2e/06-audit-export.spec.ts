import { expect, test } from "./fixtures";

test("audit export: JSON + HTML report links return the run's audit, chain verified badge", async ({
  backend,
  dash,
  page,
  request,
}) => {
  await backend.startRun("all_clear", 4);
  await dash.open();
  await dash.expectAwaitingConfirm();
  await dash.confirmToReady();
  const runId = (await backend.current()).run_id;

  // Chain badge (polled by the UI from /verify) lives in Details → Export.
  await dash.openDetails("Export");
  await expect(page.getByText(/CHAIN VERIFIED/)).toBeVisible({ timeout: 15_000 });
  const verify = await (await request.get(`/api/runs/${runId}/verify`)).json();
  expect(verify.ok).toBe(true);
  expect(verify.first_bad_seq).toBeNull();

  // JSON export link.
  const jsonLink = page.getByRole("link", { name: "JSON" });
  const jsonHref = await jsonLink.getAttribute("href");
  expect(jsonHref).toContain(`api/runs/${runId}/export.json`);
  const jr = await request.get(new URL(jsonHref!, page.url()).toString());
  expect(jr.status()).toBe(200);
  expect(jr.headers()["content-type"]).toContain("application/json");
  expect(jr.headers()["content-disposition"]).toContain(`${runId}-audit.json`);
  const exp = await jr.json();
  expect(exp.disclaimer).toMatch(/Not a certified safety system/);
  expect(exp.run.run_id).toBe(runId);
  expect(exp.events.length).toBeGreaterThan(10);
  expect(exp.events.some((e: { summary: string }) => /CONFIRM_CLEAR/.test(e.summary))).toBe(true);
  expect(Array.isArray(exp.snapshots)).toBe(true);
  expect(JSON.stringify(exp.chain_verification)).toMatch(/true/);
  // Hash chain is contiguous in the export.
  for (let i = 1; i < exp.events.length; i++) expect(exp.events[i].prev_hash).toBe(exp.events[i - 1].hash);

  // HTML report link.
  const reportHref = await page.getByRole("link", { name: "Report" }).getAttribute("href");
  expect(reportHref).toContain(`api/runs/${runId}/report.html`);
  const hr = await request.get(new URL(reportHref!, page.url()).toString());
  expect(hr.status()).toBe(200);
  expect(hr.headers()["content-type"]).toContain("text/html");
  const html = await hr.text();
  expect(html).toContain(`ClearToDispatch audit report — ${runId}`);
  expect(html).toMatch(/CONFIRM_CLEAR/);

  // The report link actually opens in a new tab and renders.
  const [popup] = await Promise.all([page.waitForEvent("popup"), page.getByRole("link", { name: "Report" }).click()]);
  await expect(popup).toHaveTitle(new RegExp(runId));
  await popup.close();
});
