import type { WebSocketRoute } from "@playwright/test";
import { expect, test } from "./fixtures";

// Simulate a dropped station stream by proxying the dashboard's WebSocket.
test("stream lost: banner, NOT LIVE flags, actions disabled, reconnect recovers", async ({ backend, dash, page }) => {
  let allow = true;
  let current: WebSocketRoute | null = null;
  await page.routeWebSocket(/\/ws\/stream/, (ws) => {
    if (!allow) {
      void ws.close({ code: 1011, reason: "e2e: stream down" });
      return;
    }
    ws.connectToServer();
    current = ws;
  });

  await backend.startRun("all_clear", 4);
  await dash.open();
  await dash.expectAwaitingConfirm();

  allow = false;
  await current!.close({ code: 1011, reason: "e2e: stream down" });

  const banner = page.getByTestId("stream-lost");
  await expect(banner).toBeVisible({ timeout: 5_000 });
  await expect(banner).toContainText("STREAM LOST");
  await expect(banner).toContainText("NOT LIVE. Do not act on it.");
  await expect(dash.decisionPanel).toContainText("STREAM LOST — LAST KNOWN STATE, NOT LIVE");
  await expect(dash.topState).toHaveAccessibleName(/not live$/);
  await expect(page.locator(".footer .stream-ind")).toContainText("DISCONNECTED");
  await expect(dash.confirm).toBeDisabled();
  await expect(dash.confirm).toHaveAccessibleDescription(/Stream not live/);
  await expect(dash.dispatch).toBeDisabled();

  // The backend run itself is unaffected.
  expect((await backend.current()).decision).toBe("CLEAR");

  allow = true;
  await banner.getByRole("button", { name: "Reconnect now" }).click();
  await expect(banner).toBeHidden({ timeout: 10_000 });
  await expect(page.locator(".footer .stream-ind")).toContainText("LIVE");
  await dash.expectAwaitingConfirm();
});
