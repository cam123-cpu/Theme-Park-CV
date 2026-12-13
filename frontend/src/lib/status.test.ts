import { describe, expect, it } from "vitest";
import { ICON_NAMES } from "../components/Icon";
import {
  ARTICLE_TRACK_STATUSES,
  AUDIT_EVENT_TYPES,
  CAMERA_STATUSES,
  CHECK_STATUSES,
  DISPATCH_DECISIONS,
  EVIDENCE_SOURCES,
  GATE_STATES,
  STATION_STATES,
} from "./contracts";
import {
  ARTICLE_STATUS_META,
  CAMERA_STATUS_META,
  CHECK_STATUS_META,
  DECISION_META,
  EVENT_GROUP,
  EVENT_TYPE_LABEL,
  GATE_STATE_META,
  SOURCE_META,
  STATION_STATE_META,
  checkMeta,
  eventMatches,
  type StatusMeta,
} from "./status";

const icons = new Set(ICON_NAMES);
function assertMeta(m: StatusMeta | undefined) {
  expect(m).toBeDefined();
  expect(m!.label.length).toBeGreaterThan(0);
  expect(icons.has(m!.icon)).toBe(true);
  expect(m!.tone).toBeTruthy();
}

describe("status → style mapping", () => {
  it("every CheckStatus has an icon and a text label", () => {
    for (const s of CHECK_STATUSES) assertMeta(CHECK_STATUS_META[s]);
  });

  it("every StationState has an icon, label and headline", () => {
    for (const s of STATION_STATES) {
      assertMeta(STATION_STATE_META[s]);
      expect(STATION_STATE_META[s].headline.length).toBeGreaterThan(0);
    }
  });

  it("every decision, camera, gate and article status is mapped", () => {
    for (const s of DISPATCH_DECISIONS) assertMeta(DECISION_META[s]);
    for (const s of CAMERA_STATUSES) assertMeta(CAMERA_STATUS_META[s]);
    for (const s of GATE_STATES) assertMeta(GATE_STATE_META[s]);
    for (const s of ARTICLE_TRACK_STATUSES) assertMeta(ARTICLE_STATUS_META[s]);
  });

  it("green is reserved for verified pass / ready / clear", () => {
    const greens = [
      ...CHECK_STATUSES.filter((s) => CHECK_STATUS_META[s].tone === "ok"),
      ...STATION_STATES.filter((s) => STATION_STATE_META[s].tone === "ok"),
      ...DISPATCH_DECISIONS.filter((s) => DECISION_META[s].tone === "ok"),
    ];
    expect(greens).toEqual(["PASS", "READY", "CLEAR"]);
    expect(STATION_STATE_META.HOLD.tone).toBe("crit");
    expect(STATION_STATE_META.FAULT.pattern).toBe("fault");
    expect(STATION_STATE_META.HOLD.pattern).not.toBe(STATION_STATE_META.FAULT.pattern);
  });

  it("verifying WARN and overrides get distinct labels", () => {
    expect(checkMeta("WARN", { verifying: true }).label).toBe("VERIFYING");
    expect(checkMeta("PASS", { override: true }).tone).toBe("override");
    expect(checkMeta("UNKNOWN").tone).not.toBe("ok");
  });

  it("every evidence source has a distinct badge", () => {
    const cls = EVIDENCE_SOURCES.map((s) => SOURCE_META[s].cls);
    expect(new Set(cls).size).toBe(EVIDENCE_SOURCES.length);
    for (const s of EVIDENCE_SOURCES) expect(icons.has(SOURCE_META[s].icon)).toBe(true);
  });

  it("every audit event type has a label and a filter group", () => {
    for (const t of AUDIT_EVENT_TYPES) {
      expect(EVENT_TYPE_LABEL[t]).toBeTruthy();
      expect(EVENT_GROUP[t]).toBeTruthy();
      expect(eventMatches(t, "all")).toBe(true);
    }
    expect(eventMatches("OPERATOR_ACTION_REJECTED", "operator")).toBe(true);
    expect(eventMatches("ARTICLE_TRANSITION", "checks")).toBe(false);
  });
});
