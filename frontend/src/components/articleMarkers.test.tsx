import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { holdPhoneSnapshot, phoneTrack } from "../fixtures/snapshots";
import { articleMarkers } from "../lib/articleMarkers";
import type { BBox, LooseArticleTrack, StationSnapshot } from "../lib/contracts";
import { emptyHighlight } from "../lib/highlight";
import { SimScene } from "./SimScene";

const OVERHEAD = "sim_overhead";
const PLATFORM = "sim_platform_oblique";
const EXIT = "sim_exit_oblique";
/** Far from the phone's real place, like a box in the pixels of an angled camera. */
const elsewhere: BBox = { x1: 928, y1: 421, x2: 945, y2: 437 };

const seenBy = (camera: string, over: Partial<LooseArticleTrack> = {}): LooseArticleTrack => ({
  ...phoneTrack,
  track_id: `${camera}:LA-0001`,
  bbox: camera === OVERHEAD ? phoneTrack.bbox : elsewhere,
  ...over,
});
const station = (articles: LooseArticleTrack[], over: Partial<StationSnapshot> = {}): StationSnapshot => ({
  ...holdPhoneSnapshot,
  camera_ids: [OVERHEAD, PLATFORM, EXIT],
  articles,
  ...over,
});

describe("articleMarkers", () => {
  it("draws one phone seen by three cameras once, where the overhead camera sees it", () => {
    const markers = articleMarkers(station([seenBy(EXIT), seenBy(PLATFORM), seenBy(OVERHEAD)]));
    expect(markers).toHaveLength(1);
    expect(markers[0].track.track_id).toBe(`${OVERHEAD}:LA-0001`);
    expect(markers[0].track.bbox).toEqual(phoneTrack.bbox);
    expect(markers[0].trackIds).toHaveLength(3);
  });

  it("still draws an item only an angled camera sees, at its real place", () => {
    const markers = articleMarkers(station([seenBy(EXIT)]));
    expect(markers).toHaveLength(1);
    expect(markers[0].track.bbox).toEqual(
      holdPhoneSnapshot.scene!.articles.find((a) => a.object_id === phoneTrack.source_object_id)!.bbox,
    );
  });

  it("puts it on its seat when the scene does not know the object", () => {
    const [m] = articleMarkers(station([seenBy(EXIT, { source_object_id: "unlisted" })]));
    const xs = holdPhoneSnapshot.scene!.seat_polygons["C2-R1-S2"].map((p) => p[0]);
    expect(m.track.bbox.x1).toBeGreaterThan(Math.min(...xs));
    expect(m.track.bbox.x2).toBeLessThan(Math.max(...xs));
  });

  it("shows the most serious status when cameras disagree, at the overhead place", () => {
    const [m] = articleMarkers(station([seenBy(OVERHEAD, { status: "PENDING_WARNING" }), seenBy(EXIT)]));
    expect(m.track.status).toBe("HOLD");
    expect(m.track.bbox).toEqual(phoneTrack.bbox);
  });

  it("does not let a cleared overhead report hide a hold from another camera", () => {
    const markers = articleMarkers(station([seenBy(OVERHEAD, { status: "CLEARED" }), seenBy(EXIT)]));
    expect(markers.map((m) => m.track.status)).toEqual(["HOLD"]);
  });

  it("keeps two phones on the same seat apart", () => {
    const second = seenBy(OVERHEAD, { track_id: `${OVERHEAD}:LA-0002`, source_object_id: "obj-phone-2" });
    expect(articleMarkers(station([seenBy(OVERHEAD), second]))).toHaveLength(2);
  });

  it("never merges reports without a shared object id", () => {
    const unknown = { source_object_id: null };
    expect(articleMarkers(station([seenBy(OVERHEAD, unknown), seenBy(EXIT, unknown)]))).toHaveLength(2);
  });

  it("leaves a single-camera snapshot as it was", () => {
    const markers = articleMarkers({ ...holdPhoneSnapshot, camera_ids: undefined });
    expect(markers.map((m) => m.track)).toEqual(
      holdPhoneSnapshot.articles.filter((a) => a.bbox && a.status !== "CLEARED"),
    );
  });
});

describe("SimScene", () => {
  it("draws one marker and highlights it when another camera's report is selected", () => {
    const highlight = emptyHighlight();
    highlight.articles.add(`${EXIT}:LA-0001`);
    const { container } = render(
      <SimScene
        snapshot={station([seenBy(OVERHEAD), seenBy(PLATFORM), seenBy(EXIT)])}
        highlight={highlight}
        onSelect={() => {}}
      />,
    );
    expect(container.querySelectorAll(".article-box")).toHaveLength(1);
    expect(container.querySelectorAll(".article-box .hl-ring")).toHaveLength(1);
  });
});
