import { describe, expect, it, vi } from "vitest";
import type { OverlayTrack, VisionOverlay } from "../../lib/contracts";
import { attributionText, normalizeOverlay, VisionStore } from "../../lib/vision";
import { StreamClient } from "../../lib/stream";
import { SyntheticVisionFeed, poseKeypoints } from "../../fixtures/syntheticVision";
import { seatRegionsYaml, seatsJson, moveVertex, clampPoint } from "./calibration";
import { placeLabel } from "./draw";
import { Heatmap } from "./heatmap";
import { TrackAnimator, expAlpha, lerpBox, lerpKeypoints, predictBox, type Box } from "./interp";

const track = (over: Partial<OverlayTrack> = {}): OverlayTrack => ({
  track_id: "1",
  kind: "person",
  label: "person",
  article_class: null,
  bbox: [100, 100, 200, 300],
  conf: 0.9,
  velocity: [0, 0],
  trail: [],
  keypoints: null,
  seat_id: null,
  flags: [],
  age_frames: 20,
  ...over,
});

const overlay = (tracks: OverlayTrack[]): VisionOverlay => ({
  camera_id: "cam",
  frame_id: 1,
  t: 0,
  width: 1280,
  height: 720,
  fps: 15,
  latency_ms: 60,
  model: { detector: "d", pose: null, tracker: "t" },
  tracks,
  seats: [],
  notes: [],
});

describe("interpolation math", () => {
  it("expAlpha is frame-rate independent", () => {
    // Two 8 ms steps equal one 16 ms step.
    const one = expAlpha(16, 70);
    const a = expAlpha(8, 70);
    const two = 1 - (1 - a) * (1 - a);
    expect(two).toBeCloseTo(one, 10);
    expect(expAlpha(0, 70)).toBe(0);
    expect(expAlpha(10, 0)).toBe(1);
    expect(expAlpha(1e6, 70)).toBeCloseTo(1, 6);
  });

  it("predictBox extrapolates along velocity and caps the horizon", () => {
    const b: Box = [0, 0, 10, 10];
    expect(predictBox(b, [100, -50], 0.1)).toEqual([10, -5, 20, 5]);
    expect(predictBox(b, [100, 0], 5, 0.2)).toEqual([20, 0, 30, 10]);
    expect(predictBox(b, [100, 0], -1)).toEqual(b);
  });

  it("lerpBox and lerpKeypoints interpolate; mismatched shapes snap to target", () => {
    expect(lerpBox([0, 0, 10, 10], [10, 10, 20, 20], 0.5)).toEqual([5, 5, 15, 15]);
    const a: [number, number, number][] = [
      [0, 0, 1],
      [10, 10, 0],
    ];
    const b: [number, number, number][] = [
      [10, 0, 0.5],
      [20, 20, 0.9],
    ];
    const r = lerpKeypoints(a, b, 0.5)!;
    expect(r[0]).toEqual([5, 0, 0.5]);
    // Joint 1 was missing (score 0): it jumps instead of sliding in.
    expect(r[1]).toEqual([20, 20, 0.9]);
    expect(lerpKeypoints([[0, 0, 1]], b, 0.5)).toEqual(b);
    expect(lerpKeypoints(a, null, 0.5)).toBeNull();
  });

  it("TrackAnimator converges smoothly toward the extrapolated target without overshoot", () => {
    const anim = new TrackAnimator({ tauMs: 50 });
    anim.ingest(overlay([track({ bbox: [0, 0, 10, 10] })]), 0);
    anim.step(0);
    anim.ingest(overlay([track({ bbox: [100, 0, 110, 10], velocity: [0, 0] })]), 100);
    let prev = 0;
    for (let t = 116; t <= 600; t += 16) {
      anim.step(t);
      const x = anim.tracks.get("1")!.box[0];
      expect(x).toBeGreaterThanOrEqual(prev);
      expect(x).toBeLessThanOrEqual(100);
      prev = x;
    }
    expect(prev).toBeGreaterThan(99);
  });

  it("uses velocity between updates (moving track keeps moving)", () => {
    const anim = new TrackAnimator({ tauMs: 1 });
    anim.ingest(overlay([track({ bbox: [0, 0, 10, 10], velocity: [150, 0] })]), 0);
    anim.step(0);
    anim.step(16);
    anim.step(66);
    expect(anim.tracks.get("1")!.box[0]).toBeCloseTo(150 * 0.066, 0);
  });

  it("fades new tracks in and vanished / lost tracks out, then drops them", () => {
    const anim = new TrackAnimator({ fadeMs: 100 });
    anim.ingest(overlay([track({ flags: ["new"] })]), 0);
    anim.step(0);
    expect(anim.tracks.get("1")!.presence).toBeLessThan(0.5);
    for (let t = 16; t < 200; t += 16) anim.step(t);
    expect(anim.tracks.get("1")!.presence).toBe(1);
    anim.ingest(overlay([track({ flags: ["lost"] })]), 200);
    for (let t = 216; t < 400; t += 16) anim.step(t);
    expect(anim.tracks.get("1")!.presence).toBe(0);
    anim.ingest(overlay([]), 400);
    anim.step(416);
    expect(anim.tracks.has("1")).toBe(false);
  });

  it("reduced motion: no fades", () => {
    const anim = new TrackAnimator();
    anim.reduced = true;
    anim.ingest(overlay([track()]), 0);
    anim.step(0);
    expect(anim.tracks.get("1")!.presence).toBe(1);
  });

  it("hitTest picks the smallest box under the point", () => {
    const anim = new TrackAnimator();
    anim.reduced = true;
    anim.ingest(
      overlay([
        track({ track_id: "1", bbox: [0, 0, 500, 500] }),
        track({ track_id: "2", bbox: [10, 10, 50, 50] }),
      ]),
      0,
    );
    anim.step(0);
    expect(anim.hitTest(20, 20)?.id).toBe("2");
    expect(anim.hitTest(300, 300)?.id).toBe("1");
    expect(anim.hitTest(900, 900)).toBeNull();
  });
});

describe("overlay type tolerance", () => {
  it("rejects payloads without a frame size", () => {
    expect(normalizeOverlay(null)).toBeNull();
    expect(normalizeOverlay("x")).toBeNull();
    expect(normalizeOverlay({ tracks: [] })).toBeNull();
  });

  it("fills defaults and drops malformed tracks / seats individually", () => {
    const o = normalizeOverlay({
      width: 640,
      height: 360,
      future_field: { a: 1 },
      tracks: [
        {
          track_id: 3,
          bbox: [50, 60, 10, 20],
          keypoints: [[1, 2], "bad", [3, 4, 2]],
          flags: ["standing", 5],
          extra: 1,
        },
        { track_id: 4, bbox: [1, 2, 3] },
        { bbox: [1, 2, 3, 4] },
        { track_id: "", bbox: [1, 2, 3, 4] },
        "nope",
        {
          track_id: "17",
          kind: "object",
          bbox: [0, 0, 1, 1],
          velocity: "fast",
          trail: [
            [1, 1],
            [NaN, 2],
            [2, 2],
          ],
        },
      ],
      seats: [
        {
          seat_id: "A",
          polygon: [
            [0, 0],
            [1, 0],
            [1, 1],
          ],
          status: "hold",
          occupant: "P3",
        },
        {
          seat_id: "B",
          polygon: [
            [0, 0],
            [1, 0],
            [1, 1],
          ],
          status: "WEIRD",
        },
        { seat_id: "C", polygon: [[0, 0]] },
      ],
    })!;
    expect(o.camera_id).toBe("camera");
    expect(o.model).toEqual({ detector: "—", pose: null, tracker: "—" });
    expect(o.tracks.map((t) => t.track_id)).toEqual(["3", "17"]);
    const t3 = o.tracks[0];
    expect(t3.bbox).toEqual([10, 20, 50, 60]); // normalised corner order
    expect(t3.kind).toBe("person");
    expect(t3.keypoints).toEqual([
      [1, 2, 1],
      [0, 0, 0],
      [3, 4, 1],
    ]);
    expect(t3.flags).toEqual(["standing"]);
    expect(t3.velocity).toEqual([0, 0]);
    const t17 = o.tracks[1];
    expect(t17.kind).toBe("object");
    expect(t17.trail).toEqual([
      [1, 1],
      [2, 2],
    ]);
    expect(o.seats[0].occupant).toBe("P3");
    expect(o.seats.map((s) => [s.seat_id, s.status])).toEqual([
      ["A", "HOLD"],
      ["B", "UNKNOWN"],
    ]);
  });

  it("accepts the synthetic generator's output unchanged", () => {
    const feed = new SyntheticVisionFeed();
    const raw = feed.overlayAt(5000);
    const n = normalizeOverlay(JSON.parse(JSON.stringify(raw)))!;
    expect(n.tracks.length).toBe(raw.tracks.length);
    expect(n.seats.length).toBe(4);
    expect(n.synthetic).toBe(true);
    for (const t of n.tracks.filter((x) => x.kind === "person")) expect(t.keypoints).toHaveLength(17);
  });

  it("attribution from the overlay field or a note; absent otherwise", () => {
    const base = overlay([]);
    expect(attributionText(base)).toBeNull();
    expect(
      attributionText({
        ...base,
        attribution: { title: "Clip", author: "A. Person", license: "CC BY 4.0", url: null },
      }),
    ).toBe("Footage: Clip — A. Person, CC BY 4.0");
    expect(attributionText({ ...base, notes: ["other", "Footage: Coaster load — Jo, CC0"] })).toBe(
      "Footage: Coaster load — Jo, CC0",
    );
    expect(normalizeOverlay({ width: 1, height: 1, source: { title: "T" } })!.attribution).toEqual({
      title: "T",
      author: null,
      license: null,
      url: null,
    });
  });

  it("stream client routes vision messages without marking the stream live", () => {
    const onVision = vi.fn();
    const onStatus = vi.fn();
    const c = new StreamClient("ws://x", { onSnapshot: vi.fn(), onEvent: vi.fn(), onStatus, onVision });
    c.handleMessage(JSON.stringify({ type: "vision", data: { width: 1, height: 1 } }));
    expect(onVision).toHaveBeenCalledWith({ width: 1, height: 1 });
    expect(onStatus).not.toHaveBeenCalled();
  });

  it("VisionStore keeps speed history and starts the on-demand source only while held", () => {
    const start = vi.fn();
    const stop = vi.fn();
    const s = new VisionStore({ start, stop });
    const r1 = s.acquire();
    const r2 = s.acquire();
    expect(start).toHaveBeenCalledTimes(1);
    r1();
    r1();
    expect(stop).not.toHaveBeenCalled();
    r2();
    expect(stop).toHaveBeenCalledTimes(1);
    s.push(overlay([track({ velocity: [3, 4] })]), 0);
    s.push(overlay([track({ velocity: [6, 8] })]), 10);
    expect(s.speeds.get("1")).toEqual([5, 10]);
    s.push(overlay([]), 20);
    expect(s.speeds.has("1")).toBe(false);
    expect(s.isStale(30)).toBe(false);
    expect(s.isStale(5000)).toBe(true);
  });
});

describe("synthetic scene", () => {
  it("draws no face beyond the head: face points sit next to the nose", () => {
    const kp = poseKeypoints({
      hx: 100,
      hy: 300,
      h: 300,
      mode: "walk",
      phase: 1,
      dir: 1,
      armRaise: 0,
      lean: 0,
      phone: 0,
      sway: 0,
    });
    expect(kp).toHaveLength(17);
    for (let i = 1; i <= 4; i++)
      expect(Math.hypot(kp[i][0] - kp[0][0], kp[i][1] - kp[0][1])).toBeLessThan(20);
  });

  it("produces flagged riders and seat verdicts over the loop", () => {
    const feed = new SyntheticVisionFeed();
    const flags = new Set<string>();
    const statuses = new Set<string>();
    for (let ms = 0; ms < 24000; ms += 250) {
      const o = feed.overlayAt(ms);
      o.tracks.forEach((t) => t.flags.forEach((f) => flags.add(f)));
      o.seats.forEach((s) => statuses.add(s.status));
    }
    expect([...flags]).toEqual(expect.arrayContaining(["phone_in_hand", "arm_raised", "leaning_out", "new"]));
    expect([...statuses]).toEqual(expect.arrayContaining(["PASS", "WARN", "HOLD", "EMPTY"]));
  });
});

describe("calibration + helpers", () => {
  it("writes seats.json in the format the launcher and the importer read", () => {
    const poly: [number, number][] = [[1.04, 2], [3, 4], [5, 6], [7, 8]];
    const out = JSON.parse(seatsJson({ B: poly, A: poly }, { width: 960, height: 540 }));
    expect(out).toEqual({ width: 960, height: 540, seats: { A: [[1, 2], [3, 4], [5, 6], [7, 8]], B: [[1, 2], [3, 4], [5, 6], [7, 8]] } });
  });

  it("seat-region YAML matches the ride config layout", () => {
    const y = seatRegionsYaml("platform_cam_1", {
      "C1-R1-S2": [
        [1, 2],
        [3.25, 4],
        [5, 6],
      ],
      "C1-R1-S1": [
        [0, 0],
        [10, 0],
        [10, 10],
      ],
    });
    const lines = y.trim().split("\n");
    expect(lines).toContain("  seat_regions:");
    const i = lines.indexOf("    C1-R1-S1:");
    expect(i).toBeGreaterThan(0);
    expect(lines[i + 1]).toBe("    - [0, 0]");
    expect(lines.indexOf("    C1-R1-S2:")).toBeGreaterThan(i);
    expect(y).toContain("    - [3.3, 4]");
  });

  it("moveVertex is immutable and clampPoint bounds to the frame", () => {
    const p: [number, number][] = [
      [0, 0],
      [1, 1],
    ];
    const q = moveVertex(p, 1, [5, 5]);
    expect(p[1]).toEqual([1, 1]);
    expect(q[1]).toEqual([5, 5]);
    expect(clampPoint([-5, 900], 1280, 720)).toEqual([0, 720]);
  });

  it("placeLabel moves colliding labels up", () => {
    const placed: [number, number, number, number][] = [];
    expect(placeLabel(0, 100, 50, 10, placed, 2)).toBe(100);
    expect(placeLabel(20, 100, 50, 10, placed, 2)).toBe(88);
    expect(placeLabel(200, 100, 50, 10, placed, 2)).toBe(100);
  });

  it("heatmap accumulates and decays by half-life", () => {
    const h = new Heatmap(16, 9, 2);
    h.add(640, 360, 1280, 720);
    const m = h.max();
    expect(m).toBeGreaterThan(0.5);
    h.decay(2);
    expect(h.max()).toBeCloseTo(m / 2, 5);
  });
});

describe("clip attribution", () => {
  it("maps sample sources to manifest attribution and formats the HUD line", async () => {
    const { clipAttribution } = await import("../../fixtures/clipAttribution");
    const a = clipAttribution("sample:cc_i305_station")!;
    expect(a.author).toBe("Canobie Coaster");
    expect(attributionText({ attribution: a, notes: [] })).toMatch(
      /^Footage: Intimidator 305 .* — Canobie Coaster, CC BY 3\.0$/,
    );
    expect(clipAttribution("uploads/cc_bleachers_rows.mp4")?.license).toBe("Pexels License");
    expect(clipAttribution("webcam:0")).toBeNull();
    expect(clipAttribution(null)).toBeNull();
  });
});
