import { defineConfig, devices } from "@playwright/test";

// E2E specs are owned by the QA agent. The backend serves the built dashboard
// (frontend/dist) on port 8000 in demo mode.
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  use: {
    baseURL: process.env.CTD_BASE_URL ?? "http://localhost:8000",
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } }],
});
