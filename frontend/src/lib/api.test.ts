import { describe, expect, it, vi } from "vitest";
import { ApiError, HttpApi, normaliseConfig, normaliseScenario, normaliseVerify } from "./api";

function res(status: number, body: unknown) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("HttpApi", () => {
  it("raises ApiError with the backend's structured error message", async () => {
    const f = vi
      .fn()
      .mockResolvedValue(
        res(409, { error: { code: "ACTION_REJECTED", message: "No active run", detail: null } }),
      );
    const api = new HttpApi("", f);
    const err = (await api.control("play").catch((e) => e)) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(409);
    expect(err.message).toBe("No active run");
    expect(err.display).toBe("HTTP 409: No active run");
  });

  it("reports network failures as status 0", async () => {
    const api = new HttpApi("", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    const err = await api.health().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(0);
    expect(err.display).toMatch(/unreachable/);
  });

  it("posts operator actions with the contract body", async () => {
    const f = vi.fn().mockResolvedValue(res(200, { accepted: true, message: "ok", action: {} }));
    const api = new HttpApi("", f);
    const r = await api.operatorAction({
      action_type: "OVERRIDE",
      target_id: "seat.C1-R1-S1.belt",
      reason: "checked by hand",
    });
    expect(r.accepted).toBe(true);
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("/api/runs/current/operator-actions");
    expect(init.method).toBe("POST");
    const body = JSON.parse(init.body);
    expect(body).toMatchObject({
      action_type: "OVERRIDE",
      operator_id: "operator-demo",
      target_id: "seat.C1-R1-S1.belt",
      reason: "checked by hand",
    });
    expect(typeof body.timestamp).toBe("number");
  });
});

describe("normalisers", () => {
  it("normalises scenarios from {id, expected:{decision}}", () => {
    const s = normaliseScenario({
      id: "baseline_all_clear",
      title: "All clear",
      description: "d",
      category: "baseline",
      expected: { decision: "CLEAR", notes: "n" },
    });
    expect(s).toMatchObject({
      scenario_id: "baseline_all_clear",
      expected_decision: "CLEAR",
      expected_notes: "n",
    });
  });

  it("normalises the verify response {ok, event_count, first_bad_seq}", () => {
    expect(normaliseVerify({ ok: true, event_count: 41, first_bad_seq: null })).toMatchObject({
      valid: true,
      events: 41,
    });
    expect(normaliseVerify({ ok: false, event_count: 41, first_bad_seq: 7 }).message).toMatch(/7/);
    const disabled = normaliseVerify({
      ok: null,
      status: "disabled",
      problems: ["Hash chaining is disabled"],
      gaps: [],
      expected_last_seq: 12,
    });
    expect(disabled).toMatchObject({ valid: null, status: "disabled", expectedLastSeq: 12 });
    expect(disabled.message).toMatch(/disabled/);
    expect(
      normaliseVerify({ ok: false, status: "failed", problems: ["Missing seqs: [3]"], gaps: [3] }),
    ).toMatchObject({ valid: false, gaps: [3] });
  });

  it("normalises the config envelope", () => {
    const c = normaliseConfig({ config: { config_version: "v1", ride_name: "R" }, config_hash: "abc" });
    expect(c.hash).toBe("abc");
    expect(c.config.ride_name).toBe("R");
    expect(c.version).toBe("v1");
  });
});
