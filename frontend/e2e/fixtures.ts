/**
 * Shared Playwright fixtures and helpers for the ClearToDispatch dashboard E2E suite.
 *
 * - `backend`: thin API client (via Playwright's request fixture) used to set up state
 *   quickly and to read the backend-authoritative snapshot / audit log.
 * - `dash`: page-object for the dashboard (locators by role / accessible name / test id).
 * - `consoleErrors`: collects page console "error" messages and uncaught page errors.
 */
import { test as base, expect, type APIRequestContext, type Locator, type Page } from "@playwright/test";

export interface BlockingReason {
  rank: number;
  status: string;
  check_id: string;
  title: string;
  highlight: { kind: string; ids: string[] };
}

export interface Snapshot {
  run_id: string;
  scenario_id: string | null;
  station_state: string;
  decision: string;
  operator_confirmed: boolean;
  state_reason: string;
  seats: { seat_id: string; status: string }[];
  blocking_reasons: BlockingReason[];
  articles: { track_id: string; article_class: string; status: string; seat_id: string | null }[];
  active_faults: string[];
  actions: { can_confirm: boolean; can_dispatch: boolean; dispatch_disabled_reason: string | null };
  speed: number;
}

export interface AuditEvent {
  seq: number;
  event_type: string;
  summary: string;
  snapshot_id: string | null;
  data: Record<string, unknown>;
}

export class Backend {
  constructor(private readonly request: APIRequestContext) {}

  async startRun(scenario_id = "all_clear", speed = 1): Promise<Snapshot> {
    const r = await this.request.post("/api/runs", { data: { mode: "SIMULATOR", scenario_id, speed } });
    expect(r.status(), await r.text()).toBe(201);
    return (await r.json()) as Snapshot;
  }

  async current(): Promise<Snapshot> {
    const r = await this.request.get("/api/runs/current");
    expect(r.ok(), await r.text()).toBeTruthy();
    return (await r.json()) as Snapshot;
  }

  async inject(preset_id: string): Promise<void> {
    const r = await this.request.post("/api/runs/current/faults", { data: { preset_id } });
    expect(r.ok(), await r.text()).toBeTruthy();
  }

  async confirm(): Promise<void> {
    const r = await this.request.post("/api/runs/current/operator-actions", { data: { action_type: "CONFIRM_CLEAR" } });
    const body = await r.json();
    expect(body.accepted, body.message).toBe(true);
  }

  async events(runId: string): Promise<AuditEvent[]> {
    const r = await this.request.get(`/api/runs/${runId}/events?limit=10000`);
    expect(r.ok()).toBeTruthy();
    return (await r.json()) as AuditEvent[];
  }

  /** Polls until the backend snapshot satisfies `pred` (returns that snapshot). */
  async waitFor(pred: (s: Snapshot) => boolean, message: string, timeout = 20_000): Promise<Snapshot> {
    let last: Snapshot | null = null;
    await expect
      .poll(
        async () => {
          last = await this.current();
          return pred(last);
        },
        { message, timeout, intervals: [100, 200, 250] },
      )
      .toBe(true);
    return last!;
  }

  /** Waits for CLEAR with operator confirmation still outstanding (CHECKING). */
  waitForAwaitingConfirm(timeout = 20_000): Promise<Snapshot> {
    return this.waitFor(
      (s) => s.decision === "CLEAR" && s.station_state === "CHECKING" && s.actions.can_confirm,
      "backend reaches CLEAR / awaiting operator confirmation",
      timeout,
    );
  }
}

export class Dashboard {
  readonly headline: Locator;
  readonly topState: Locator;
  readonly stateReason: Locator;
  readonly decisionPanel: Locator;
  readonly confirm: Locator;
  readonly dispatch: Locator;
  readonly reasons: Locator;
  readonly reasonsCount: Locator;
  readonly seatsVerified: Locator;
  readonly feedback: Locator;
  readonly injectFault: Locator;
  readonly clearFaults: Locator;
  readonly timeline: Locator;
  readonly replayBanner: Locator;
  readonly attention: Locator;
  readonly demoToggle: Locator;
  readonly detailsToggle: Locator;

  constructor(readonly page: Page) {
    this.headline = page.getByTestId("state-headline");
    this.topState = page.getByLabel(/^Live station state /);
    this.decisionPanel = page.getByRole("region", { name: "Dispatch decision" });
    this.stateReason = this.decisionPanel.locator(".state-reason");
    this.confirm = page.getByRole("button", { name: "Confirm all clear" });
    this.dispatch = page.getByRole("button", { name: "Dispatch (simulated)" });
    // Zone 3 ("What needs attention"): each ranked reason is a button.reason (inline
    // loose-article action buttons live in the same list item but are not reasons).
    this.attention = page.getByRole("complementary", { name: "What needs attention" });
    this.reasons = page.getByRole("list", { name: "Blocking reasons in priority order" }).locator("button.reason");
    this.reasonsCount = this.attention.locator(".reasons-h .count");
    this.seatsVerified = page.getByRole("region", { name: "Seats" }).locator(".panel-head-right");
    this.feedback = this.attention.locator(".feedback");
    this.injectFault = page.getByRole("button", { name: /Inject fault/ });
    this.clearFaults = page.getByRole("button", { name: "Clear faults" });
    this.timeline = page.getByRole("list", { name: "Audit events" });
    this.replayBanner = page.getByTestId("replay-banner");
    this.demoToggle = page.getByRole("button", { name: "Demo controls", exact: true });
    this.detailsToggle = page.getByRole("button", { name: "Details", exact: true });
  }

  /** Opens the dashboard and the presenter "Demo controls" bar (specs drive the demo via the UI). */
  async open(): Promise<void> {
    await this.page.goto("/");
    await expect(this.page.locator(".footer .stream-ind")).toContainText("LIVE", { timeout: 15_000 });
    await this.openDemoControls();
  }

  async openDemoControls(): Promise<void> {
    if ((await this.demoToggle.getAttribute("aria-expanded")) !== "true") await this.demoToggle.click();
    await expect(this.page.getByRole("toolbar", { name: "Demo controls" })).toBeVisible();
  }

  /** Opens the Details drawer (closed by default) on the given tab. */
  async openDetails(tab: "Timeline" | "Checks" | "System" | "Export"): Promise<void> {
    if ((await this.detailsToggle.getAttribute("aria-expanded")) !== "true") await this.detailsToggle.click();
    const t = this.page.getByRole("tablist", { name: "Details" }).getByRole("tab", { name: tab });
    await t.click();
    await expect(t).toHaveAttribute("aria-selected", "true");
  }

  seat(id: string): Locator {
    return this.page.locator(`button.seat-card[data-seat="${id}"]`);
  }

  drawer(title: string): Locator {
    return this.page.getByRole("dialog", { name: `Evidence: ${title}` });
  }

  async expectState(state: string, timeout = 15_000): Promise<void> {
    await expect(this.headline).toHaveText(state, { timeout });
    await expect(this.topState).toHaveAccessibleName(new RegExp(`^Live station state ${state}`), { timeout: 2_000 });
  }

  /** Waits for CLEAR awaiting confirmation as shown in the UI (backend-authoritative state). */
  async expectAwaitingConfirm(timeout = 20_000): Promise<void> {
    await expect(this.stateReason).toHaveText("All checks pass — awaiting operator confirmation", { timeout });
    await expect(this.headline).toHaveText("CHECKING");
    await expect(this.decisionPanel).toContainText("Decision CLEAR");
    await expect(this.decisionPanel).toContainText("Operator confirmed NO");
    await expect(this.confirm).toBeEnabled();
    await expect(this.dispatch).toBeDisabled();
    await expect(this.dispatch).toHaveAccessibleDescription(/operator has not confirmed/i);
  }

  async confirmToReady(): Promise<void> {
    await this.confirm.click();
    await this.expectState("READY");
    await expect(this.decisionPanel).toContainText("Operator confirmed YES");
    await expect(this.dispatch).toBeEnabled();
  }

  /** Opens the fault menu and clicks a preset by its catalogue label. */
  async injectViaMenu(label: string | RegExp): Promise<void> {
    await this.injectFault.click();
    const menu = this.page.locator(".popover .fault-list");
    await expect(menu).toBeVisible();
    await menu.getByRole("button", { name: label }).click();
    await expect(menu).toBeHidden();
  }
}

type Fixtures = {
  backend: Backend;
  dash: Dashboard;
  consoleErrors: string[];
};

export const test = base.extend<Fixtures>({
  backend: async ({ request }, use) => {
    await use(new Backend(request));
  },
  // Auto: every spec collects console errors; they are attached as annotations
  // (07-console-clean asserts there are none).
  consoleErrors: [
    async ({ page }, use, testInfo) => {
      const errors: string[] = [];
      page.on("console", (m) => {
        if (m.type() === "error") errors.push(`console.error: ${m.text()} @ ${m.location().url}:${m.location().lineNumber}`);
      });
      page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
      await use(errors);
      for (const e of errors) testInfo.annotations.push({ type: "console-error", description: e });
    },
    { auto: true },
  ],
  dash: async ({ page }, use) => {
    await use(new Dashboard(page));
  },
});

export { expect };
