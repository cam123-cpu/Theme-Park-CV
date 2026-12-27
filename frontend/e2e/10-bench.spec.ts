import { expect, test } from "./fixtures";

// The bench demo screen on the sample clip that is in the repo: no webcam and no trained models needed.
const bench = process.env.CTD_BENCH_URL;
test.skip(!bench, "needs an app started with config/rides/webcam_bench.yaml (CTD_BENCH_URL)");

test("bench screen: live picture and seats, a frozen or lost picture is never shown as live", async ({
  page,
  request,
  context,
}) => {
  const run = await request.post(`${bench}/api/runs`, {
    data: { mode: "VIDEO", video_source: "sample:synthetic_station" },
  });
  expect(run.status(), await run.text()).toBe(201);
  // Counts the "keep the screen on" locks the page really holds. A test browser refuses them unless it is told to allow them.
  await context.grantPermissions(["screen-wake-lock"]);
  await page.addInitScript(() => {
    const locks: WakeLockSentinel[] = [];
    const ask = navigator.wakeLock.request.bind(navigator.wakeLock);
    navigator.wakeLock.request = async (type) => {
      const lock = await ask(type);
      locks.push(lock);
      return lock;
    };
    Object.assign(window, { screenLocks: () => locks.filter((l) => !l.released).length });
  });
  const screenLocks = () => page.evaluate(() => (window as unknown as { screenLocks(): number }).screenLocks());
  await page.goto(`${bench}/?view=bench`);

  // Always labelled as a demo, with both chairs and all three readings.
  await expect(page.locator(".bench-banner")).toHaveText("BENCH DEMO: UNVALIDATED MODEL, NOT A SAFETY DECISION");
  // This spec plays a clip, and the screen must say so: it may never look like the live camera.
  await expect(page.locator(".bench-recorded")).toHaveText("RECORDED CLIP, not the live camera");
  for (const n of [1, 2]) {
    const seat = page.getByRole("region", { name: `Seat ${n}`, exact: true });
    await expect(seat.locator("h3")).toContainText(`Seat ${n} C1-R1-S${n}`);
    await expect(seat.locator("dt")).toHaveText(["Lap bar", "Belt", "Phone"], { timeout: 20_000 });
    // Real answers, not "Can't see" on every line. "No model yet" is normal without trained models.
    const answers = [/^(No model yet|Bar |Not sure)/, /^(No model yet|Belt |Not sure)/, /phone/i];
    await expect(seat.locator(".bench-text")).toHaveText(answers);
  }

  // Both seats fit without scrolling, also in a small laptop window.
  const size = page.viewportSize()!;
  for (const height of [680, 800]) {
    await page.setViewportSize({ width: 1280, height });
    const hidden = () => page.locator(".bench-seats").evaluate((e) => e.scrollHeight - e.clientHeight);
    await expect.poll(hidden, `hidden pixels at 1280x${height}`).toBeLessThanOrEqual(0);
  }
  await page.setViewportSize(size);

  // Big picture gives the station list's room to the picture and the seats. It never hides how much is open, the
  // decision, or whether a button press was refused, and both seats still fit.
  const list = page.getByRole("list", { name: "Blocking reasons in priority order" });
  const big = page.getByRole("button", { name: "Big picture" });
  const wide = () => page.locator(".bench-video").evaluate((e) => e.clientWidth);
  await expect(list).toBeVisible();
  const before = await wide();
  await big.click();
  await expect(list).toBeHidden();
  await expect(page.locator("#seats")).toBeHidden();
  expect(await wide()).toBeGreaterThan(before * 1.2);
  await expect(page.locator(".bench-open")).toHaveText(/^\d+ things? needs? attention at this station/);
  await expect(page.locator(".bench-banner")).toBeInViewport({ ratio: 1 });
  await expect(page.locator(".bench-recorded")).toBeInViewport({ ratio: 1 });
  await expect(page.getByRole("button", { name: /Confirm all clear/ })).toBeInViewport({ ratio: 1 });
  // Begin checks comes from the hidden list's panel. It stays, and so does the answer to pressing it.
  const begin = page.getByRole("button", { name: "Begin checks" });
  await expect(begin).toBeInViewport({ ratio: 1 });
  await begin.click();
  const answer = page.locator(".attention .feedback");
  await expect(answer).toHaveText(/(ACCEPTED|REJECTED) · /);
  await expect(answer).toBeInViewport({ ratio: 1 });
  // The big line names the seats like the picture does.
  await expect(page.locator(".state-reason")).toContainText(/HOLD|verif/i);
  await expect(page.locator(".state-reason")).not.toContainText("C1-R1-");
  await expect(list).toBeHidden(); // also in the next state
  await expect(page.getByLabel("Override", { exact: true })).toBeHidden();
  for (const height of [680, 800, 900]) {
    await page.setViewportSize({ width: 1280, height });
    const hidden = () => page.locator(".bench-seats").evaluate((e) => e.scrollHeight - e.clientHeight);
    await expect.poll(hidden, `hidden pixels at 1280x${height}, big`).toBeLessThanOrEqual(0);
  }
  await page.setViewportSize(size);
  await page.getByRole("button", { name: "Live CV" }).click(); // other views always have the list
  await expect(list).toBeVisible();
  await page.getByRole("button", { name: "Bench demo" }).click();
  await expect(list).toBeHidden();
  await page.getByRole("button", { name: "Normal view" }).click();
  await expect(list).toBeVisible();
  await expect(list).toContainText("Seat 1");
  await expect(list).not.toContainText("C1-R1-");

  // The picture is shown and keeps changing.
  const video = page.locator(".bench-video");
  const img = page.getByRole("img", { name: "Annotated camera stream" });
  await expect(img).toBeVisible();
  await expect(video).not.toHaveClass(/is-stale/);
  const first = await img.getAttribute("src");
  await expect(img).not.toHaveAttribute("src", first!);

  // The same picture again and again: marked frozen although every request succeeds. Then it recovers.
  const frames = "**/api/video/frame.jpg*";
  const frozen = page.getByText("Picture frozen. Reconnecting…");
  const same = await request.get(`${bench}/api/video/frame.jpg`);
  const reply = { status: 200, headers: same.headers(), body: await same.body() };
  await page.route(frames, (r) => r.fulfill(reply));
  await expect(frozen).toBeVisible();
  await expect(video).toHaveClass(/is-stale/);
  await page.unroute(frames);
  await expect(frozen).toBeHidden();
  await expect(video).not.toHaveClass(/is-stale/);

  // No picture at all: also marked.
  await page.route(frames, (r) => r.abort());
  await expect(frozen).toBeVisible();
  await page.unroute(frames);
  await expect(frozen).toBeHidden();

  // Nobody touches the laptop during the demo, so the bench screen keeps the laptop's screen on. Other views do not.
  await expect.poll(screenLocks).toBe(1);
  await page.getByRole("button", { name: "Live CV" }).click();
  await expect(page.locator(".bench")).toHaveCount(0);
  await expect.poll(screenLocks).toBe(0);
  // One click away the same clip plays, and it may not look live there either.
  await expect(page.locator(".lcv-recorded")).toHaveText("RECORDED CLIP, not the live camera");
  await expect(page.locator(".lcv-recorded")).toBeInViewport({ ratio: 1 });
  await expect(page.locator(".lcv-hud-title")).not.toContainText("LIVE");

  // A bench run never gets to all clear.
  await expect(page.getByRole("button", { name: /Confirm all clear/ })).toBeDisabled();
  await expect(page.getByRole("button", { name: /Dispatch/ })).toBeDisabled();
  const now = await (await request.get(`${bench}/api/runs/current`)).json();
  expect(now.decision).not.toBe("CLEAR");
});

test("bench screen: both seats fit without scrolling, also with the longest texts that trained models can give", async ({
  page,
  request,
}) => {
  const run = await request.post(`${bench}/api/runs`, {
    data: { mode: "VIDEO", video_source: "sample:synthetic_station" },
  });
  expect(run.status(), await run.text()).toBe(201);
  // There are no trained models in the repo, so this writes their readings into the live messages.
  type Json = Record<string, unknown>;
  const notSure = {
    restraint_probs: { CLOSED: 0.62, LOCKED: 0.02, OPEN: 0.2, PARTIAL: 0.1, UNKNOWN: 0.06 },
    restraint_gate: "passed",
    restraint_state: "UNKNOWN",
    belt_probs: { BUCKLED: 0.61, UNBUCKLED: 0.3, NOT_VISIBLE: 0.09 },
    belt_gate: "passed",
    belt_state: null,
    phone_gate: "passed",
    blocked: null,
    unsure: "x",
  };
  const notLoaded = { restraint_probs: null, restraint_not_loaded: true, belt_probs: null, belt_not_loaded: true };
  const plainWall = "camera looks covered, or the wall behind is too plain";
  // [readings, a text that must then be on both seats: without it this would measure nothing]. "blocked" comes last:
  // the screen keeps "Can't see" for a second after it is over.
  const cases: [Json, string, number][] = [
    [{ ...notSure, phone_score: 0.85 }, "not sure enough to count as a phone", 2],
    [{ ...notSure, phone_score: 0.1, phone_hands_unseen: true }, "not all hands seen: only the general detector looks", 2],
    [{ ...notSure, ...notLoaded, phone_score: null, phone_gate: null, phone_not_loaded: true }, "phone model did not load", 2],
    [{ blocked: plainWall }, plainWall, 6],
  ];
  let readings: Json = cases[0][0];
  const change = (o: unknown): void => {
    if (!o || typeof o !== "object") return;
    const m = o as Json;
    if (Array.isArray(m.seats) && Array.isArray(m.tracks) && m.model) {
      for (const s of m.seats as Json[]) s.readings = { ...(s.readings as Json), blocked: null, ...readings };
      // A slow test computer pauses the hand check, and then the screen gives that reason instead.
      m.notes = (m.notes as string[]).filter((n) => !n.startsWith("load shedding"));
    }
    Object.values(m).forEach(change);
  };
  await page.routeWebSocket(/\/ws\//, (ws) => {
    const server = ws.connectToServer();
    ws.onMessage((m) => server.send(m));
    server.onMessage((m) => {
      const message = JSON.parse(String(m)) as Json;
      change(message);
      ws.send(JSON.stringify(message));
    });
  });
  await page.goto(`${bench}/?view=bench`);
  const seats = page.locator(".bench-seats");
  const sizes = [[1280, 680], [1280, 720], [1440, 790], [1512, 860], [1280, 880], [1440, 900], [1280, 1000], [1700, 1000], [1920, 1080]];
  for (const [now, text, times] of cases) {
    readings = now;
    await expect(seats.getByText(text)).toHaveCount(times);
    for (const view of ["Normal view", "Big picture"]) {
      const button = page.getByRole("button", { name: view });
      if (await button.isVisible()) await button.click(); // the button names the other view
      for (const [width, height] of sizes) {
        const where = `"${text}", ${view} at ${width}x${height}`;
        await page.setViewportSize({ width, height });
        await expect(seats.getByText(text)).toHaveCount(times);
        // "Lap bar" stays on one line.
        const lines = await seats.locator("dt").first().evaluate((e) => {
          const r = document.createRange();
          r.selectNodeContents(e);
          return r.getClientRects().length;
        });
        expect(lines, `lines of "Lap bar", ${where}`).toBe(1);
        const hidden = () => seats.evaluate((e) => Math.max(e.scrollHeight - e.clientHeight, e.scrollWidth - e.clientWidth));
        await expect.poll(hidden, `hidden pixels, ${where}`).toBeLessThanOrEqual(0);
      }
    }
  }
});
