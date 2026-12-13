import { defineConfig, devices } from "@playwright/test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

// E2E specs are owned by the QA agent.
//
// By default Playwright starts its own backend (uvicorn) on a dedicated port with a
// throw-away SQLite DB and CTD_AUTOSTART=0, so the run is hermetic. The backend serves
// the built dashboard (frontend/dist) — run `npm run build` first.
//
// Set CTD_BASE_URL to point the specs at an already-running backend instead
// (no webServer is started then).
const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
const port = Number(process.env.CTD_E2E_PORT ?? 8010);
const external = process.env.CTD_BASE_URL;
const baseURL = external ?? `http://127.0.0.1:${port}`;

const python =
  process.platform === "win32"
    ? path.join(repoRoot, ".venv", "Scripts", "python.exe")
    : path.join(repoRoot, ".venv", "bin", "python");

// Only create the temp dir when we actually start a server.
const tmp = external ? "" : mkdtempSync(path.join(tmpdir(), "ctd-e2e-"));

export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  expect: { timeout: 10_000 },
  // The backend has a single active run: specs must not run concurrently.
  workers: 1,
  fullyParallel: false,
  retries: 0,
  reporter: [["list"], ["html", { open: "never", outputFolder: "playwright-report" }]],
  outputDir: "test-results",
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } }],
  webServer: external
    ? undefined
    : {
        command: `"${python}" -m uvicorn app.main:app --host 127.0.0.1 --port ${port} --no-proxy-headers`,
        cwd: path.join(repoRoot, "backend"),
        url: `${baseURL}/api/health`,
        reuseExistingServer: false,
        timeout: 120_000,
        stdout: "ignore",
        stderr: "pipe",
        env: {
          CTD_DB_PATH: path.join(tmp, "e2e.sqlite3"),
          CTD_UPLOAD_DIR: path.join(tmp, "uploads"),
          CTD_AUTOSTART: "0",
          PYTHONUNBUFFERED: "1",
        },
      },
});
