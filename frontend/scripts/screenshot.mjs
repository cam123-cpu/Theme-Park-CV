// Visual QA: screenshots of the dashboard at 1440x900.
// Usage: node scripts/screenshot.mjs [baseUrl] [outDir]
//   default baseUrl http://localhost:5173 ; mock fixtures via ?mock=1&fixture=<id>
import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";

const base = process.argv[2] ?? "http://localhost:5173";
const out = resolve(process.argv[3] ?? "screenshots");
const live = process.env.LIVE === "1";
mkdirSync(out, { recursive: true });

const fixtures = ["verifying", "awaiting_confirm", "ready", "hold_lapbar", "hold_phone", "fault_camera"];
const width = Number(process.env.W ?? 1440);
const height = Number(process.env.H ?? 900);

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width, height } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

async function shot(name) {
  const p = `${out}/${name}-${width}x${height}.png`;
  await page.screenshot({ path: p });
  console.log("wrote", p);
}

if (live) {
  await page.goto(base, { waitUntil: "networkidle" });
  await page.waitForTimeout(2500);
  await shot("live");
} else {
  for (const f of fixtures) {
    await page.goto(`${base}/?mock=1&fixture=${f}`);
    await page.waitForSelector("[data-testid=state-headline]");
    await page.waitForTimeout(400);
    await shot(`mock-${f}`);
  }
  // Interactions on the phone fixture: select blocking reason (drawer), then replay an event.
  await page.goto(`${base}/?mock=1&fixture=hold_phone`);
  await page.waitForSelector("[data-testid=state-headline]");
  await page.locator(".reason").first().click();
  await page.waitForTimeout(300);
  await shot("mock-hold_phone-drawer");
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Details", exact: true }).click();
  await page.locator(".tl-row-btn").first().click();
  await page.waitForSelector("[data-testid=replay-banner]");
  await page.waitForTimeout(300);
  await shot("mock-replay");
  await page.locator(".replay-banner .btn-exit").click();
  await page.getByRole("button", { name: "Close details" }).click();
  await page.locator(".override-area .btn-override").click();
  await page.locator(".modal textarea").fill("Belt checked by hand");
  await page.waitForTimeout(200);
  await shot("mock-override-modal");
}
if (errors.length) {
  console.log("PAGE ERRORS:\n" + errors.join("\n"));
}
await browser.close();
