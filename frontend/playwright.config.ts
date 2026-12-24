import { defineConfig, devices } from "@playwright/test";
import { execFileSync } from "node:child_process";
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
const benchPort = Number(process.env.CTD_E2E_BENCH_PORT ?? port + 1);
// The bench spec reads this. With CTD_BASE_URL it is skipped unless you set it yourself.
if (!external) process.env.CTD_BENCH_URL = `http://127.0.0.1:${benchPort}`;
const baseURL = external ?? `http://127.0.0.1:${port}`;

const python =
  process.platform === "win32"
    ? path.join(repoRoot, ".venv", "Scripts", "python.exe")
    : path.join(repoRoot, ".venv", "bin", "python");

// The two-chair config, resized to the 640x360 sample clip by the same code the real launcher uses.
const BENCH_CONFIG = `
import sys, yaml
sys.path.insert(0, sys.argv[1] + "/scripts")
import bench
template = yaml.safe_load(open(sys.argv[1] + "/config/rides/webcam_bench.yaml", encoding="utf-8"))
yaml.safe_dump(bench.build_config(template, 640, 360), open(sys.argv[2], "w", encoding="utf-8"))
`;

function server(onPort: number, twoChairs = false) {
  const tmp = mkdtempSync(path.join(tmpdir(), "ctd-e2e-")); // its own database and audit key
  const rideConfig = path.join(tmp, "bench.yaml");
  if (twoChairs) execFileSync(python, ["-c", BENCH_CONFIG, repoRoot, rideConfig]);
  return {
    command: `"${python}" -m uvicorn app.main:app --host 127.0.0.1 --port ${onPort} --no-proxy-headers`,
    cwd: path.join(repoRoot, "backend"),
    url: `http://127.0.0.1:${onPort}/api/health`,
    reuseExistingServer: false,
    timeout: 120_000,
    stdout: "ignore" as const,
    stderr: "pipe" as const,
    env: {
      CTD_DB_PATH: path.join(tmp, "e2e.sqlite3"),
      CTD_UPLOAD_DIR: path.join(tmp, "uploads"),
      CTD_AUTOSTART: "0",
      PYTHONUNBUFFERED: "1",
      ...(twoChairs ? { CTD_RIDE_CONFIG: rideConfig } : {}),
    },
  };
}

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
  // Two chairs need their own ride config, and the app reads that once at startup: a second app for the bench spec.
  webServer: external ? undefined : [server(port), server(benchPort, true)],
});
