/**
 * SYNTHETIC vision overlay for mock mode and the hosted preview (no backend, no model).
 *
 * A scripted scene — three seated riders, platform walkers, an operator — is evaluated in
 * continuous time. The "camera frame" is painted from it (dark station, featureless
 * silhouettes; never faces) and a VisionOverlay is sampled from it at 15 Hz with latency,
 * keypoint noise and trails, so the Live CV renderer can be developed and demonstrated
 * offline. Seat statuses here are a scripted stand-in for the backend's verdicts; they are
 * fixture data, not computed by the UI, and are not linked to the station decision.
 */
import type {
  OverlayKeypoint,
  OverlaySeat,
  OverlaySeatStatus,
  OverlayTrack,
  Point,
  Polygon,
  VisionOverlay,
} from "../lib/contracts";
import type { OnDemandSource, VisionStore } from "../lib/vision";

export const SYN_W = 1280;
export const SYN_H = 720;
export const SYN_CAMERA_ID = "platform_cam_1";
const HZ = 15;
const LATENCY_S = 0.07;
const LOOP_S = 24;
const TRAIL_LEN = 26;

// ---------------------------------------------------------------- geometry

export interface SynSeat {
  id: string;
  polygon: Polygon;
  cx: number;
  hipY: number;
}

const SEAT_IDS = ["C1-R1-S1", "C1-R1-S2", "C1-R2-S1", "C1-R2-S2"];
export const SYN_SEATS: SynSeat[] = SEAT_IDS.map((id, i) => {
  const x0 = 196 + i * 236;
  return {
    id,
    polygon: [
      [x0 + 10, 238],
      [x0 + 206, 238],
      [x0 + 216, 454],
      [x0, 454],
    ],
    cx: x0 + 108,
    hipY: 392,
  };
});

// ---------------------------------------------------------------- pose model (COCO-17)

export interface PoseParams {
  /** Hip centre. */
  hx: number;
  hy: number;
  /** Standing height in px. */
  h: number;
  mode: "walk" | "stand" | "sit";
  phase: number;
  dir: 1 | -1;
  armRaise: number;
  lean: number;
  phone: number;
  sway: number;
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** Body keypoints for a simple articulated figure, COCO order (face points near the nose). */
export function poseKeypoints(p: PoseParams): Point[] {
  const { h, dir } = p;
  const profile = p.mode === "walk";
  const sw = profile ? 0.055 * h : 0.1 * h;
  const hw = profile ? 0.04 * h : 0.065 * h;
  let hy = p.hy;
  if (p.mode === "walk") hy -= Math.abs(Math.cos(p.phase)) * 0.012 * h;
  const hx = p.hx;
  const breathe = Math.sin(p.sway) * 0.004 * h;
  const shY = hy - 0.3 * h + breathe;
  const lx = p.lean * 0.14 * h;
  const ly = p.lean * 0.05 * h;
  const nose: Point = [
    hx + (profile ? dir * 0.025 * h : 0) + lx * 1.15,
    hy - 0.43 * h + breathe + ly + p.phone * 0.02 * h,
  ];
  const kp: Point[] = new Array(17);
  kp[0] = nose;
  kp[1] = [nose[0] - 0.018 * h, nose[1] - 0.018 * h];
  kp[2] = [nose[0] + 0.018 * h, nose[1] - 0.018 * h];
  kp[3] = [nose[0] - 0.04 * h, nose[1] - 0.008 * h];
  kp[4] = [nose[0] + 0.04 * h, nose[1] - 0.008 * h];
  // Image-left is the person's right for a front-facing figure.
  const shR: Point = [hx - sw + lx, shY + ly];
  const shL: Point = [hx + sw + lx, shY + ly];
  kp[5] = shL;
  kp[6] = shR;
  kp[11] = [hx + hw, hy];
  kp[12] = [hx - hw, hy];

  if (p.mode === "sit") {
    kp[7] = [shL[0] + 0.03 * h, shY + 0.16 * h + ly];
    kp[8] = [shR[0] - 0.03 * h, shY + 0.16 * h + ly];
    kp[9] = [hx + 0.06 * h + lx * 0.5, hy + 0.02 * h];
    kp[10] = [hx - 0.06 * h + lx * 0.5, hy + 0.02 * h];
    kp[13] = [hx + 0.085 * h, hy + 0.07 * h];
    kp[14] = [hx - 0.085 * h, hy + 0.07 * h];
    kp[15] = [hx + 0.075 * h, hy + 0.27 * h];
    kp[16] = [hx - 0.075 * h, hy + 0.27 * h];
  } else {
    const s = p.mode === "walk" ? Math.sin(p.phase) : 0;
    const kneeY = hy + 0.24 * h;
    const ankY = hy + 0.47 * h;
    kp[13] = [hx + hw + dir * s * 0.07 * h, kneeY];
    kp[14] = [hx - hw - dir * s * 0.07 * h, kneeY];
    kp[15] = [hx + hw + dir * s * 0.16 * h, ankY - Math.max(0, s) * 0.03 * h];
    kp[16] = [hx - hw - dir * s * 0.16 * h, ankY - Math.max(0, -s) * 0.03 * h];
    kp[7] = [shL[0] - dir * s * 0.045 * h, shY + 0.16 * h + ly];
    kp[8] = [shR[0] + dir * s * 0.045 * h, shY + 0.16 * h + ly];
    kp[9] = [shL[0] - dir * s * 0.1 * h, shY + 0.31 * h + ly];
    kp[10] = [shR[0] + dir * s * 0.1 * h, shY + 0.31 * h + ly];
  }
  if (p.phone > 0) {
    const t = p.phone;
    kp[8] = [mix(kp[8][0], hx - 0.12 * h + lx, t), mix(kp[8][1], shY + 0.19 * h + ly, t)];
    kp[10] = [mix(kp[10][0], hx - 0.025 * h + lx, t), mix(kp[10][1], shY + 0.13 * h + ly, t)];
  }
  if (p.armRaise > 0) {
    const t = p.armRaise;
    kp[7] = [mix(kp[7][0], shL[0] + 0.06 * h, t), mix(kp[7][1], shY - 0.12 * h + ly, t)];
    kp[9] = [mix(kp[9][0], shL[0] + 0.08 * h, t), mix(kp[9][1], shY - 0.3 * h + ly, t)];
  }
  return kp;
}

// ---------------------------------------------------------------- scene

interface ScenePerson {
  key: string;
  id: number;
  pose: PoseParams;
  kp: Point[];
  seat: string | null;
  flags: string[];
  /** Hand-held phone position (object track), if any. */
  phone: Point | null;
  phoneId: number;
  role: "rider" | "walker" | "operator";
}

interface Walker {
  speed: number;
  dir: 1 | -1;
  footY: number;
  h: number;
  offset: number;
  pauses: boolean;
}

const BASE_WALKERS: Walker[] = [
  { speed: 74, dir: 1, footY: 690, h: 372, offset: 300, pauses: false },
  { speed: 106, dir: -1, footY: 652, h: 338, offset: 1100, pauses: false },
  { speed: 48, dir: 1, footY: 712, h: 392, offset: 1500, pauses: true },
];
const SPAN = SYN_W + 320;

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 0→1→0 window with eased edges (seconds). */
function windowEase(t: number, a: number, b: number, edge = 0.45): number {
  if (t <= a || t >= b) return 0;
  const up = Math.min(1, (t - a) / edge);
  const down = Math.min(1, (b - t) / edge);
  const x = Math.min(up, down);
  return x * x * (3 - 2 * x);
}

function walkerDistance(w: Walker, t: number): { d: number; moving: boolean } {
  if (!w.pauses) return { d: w.offset + w.speed * t, moving: true };
  const period = 20;
  const k = Math.floor(t / period);
  const r = t - k * period;
  const paused = Math.min(3, Math.max(0, r - 9));
  return { d: w.offset + w.speed * (t - 3 * k - paused), moving: r < 9 || r > 12 };
}

export function makeWalkers(extra: number, seed = 7): Walker[] {
  const rnd = mulberry32(seed);
  const out = [...BASE_WALKERS];
  for (let i = 0; i < extra; i++) {
    const footY = 560 + rnd() * 150;
    out.push({
      speed: 40 + rnd() * 90,
      dir: rnd() < 0.5 ? 1 : -1,
      footY,
      h: 230 + (footY - 560) * 1.1,
      offset: rnd() * SPAN,
      pauses: rnd() < 0.2,
    });
  }
  return out;
}

export function sceneAt(t: number, walkers: Walker[]): ScenePerson[] {
  const out: ScenePerson[] = [];
  const lt = ((t % LOOP_S) + LOOP_S) % LOOP_S;
  const loop = Math.floor(t / LOOP_S);
  const rider = (i: number, id: number, extra: Partial<PoseParams>, flags: string[]): ScenePerson => {
    const s = SYN_SEATS[i];
    const pose: PoseParams = {
      hx: s.cx,
      hy: s.hipY,
      h: 236,
      mode: "sit",
      phase: 0,
      dir: 1,
      armRaise: 0,
      lean: 0,
      phone: 0,
      sway: t * 1.3 + i,
      ...extra,
    };
    return {
      key: `r${i}`,
      id,
      pose,
      kp: poseKeypoints(pose),
      seat: s.id,
      flags,
      phone: null,
      phoneId: 0,
      role: "rider",
    };
  };
  out.push(rider(0, 1, {}, []));
  const raise = windowEase(lt, 8, 11.2);
  const lean = windowEase(lt, 17, 19.8, 0.6);
  const f2: string[] = [];
  if (raise > 0.5) f2.push("arm_raised");
  if (lean > 0.5) f2.push("leaning_out");
  out.push(rider(1, 2, { armRaise: raise, lean }, f2));
  const phone = windowEase(lt, 4, 16, 0.5);
  const r3 = rider(2, 3, { phone }, phone > 0.6 ? ["phone_in_hand"] : []);
  if (phone > 0.6) {
    r3.phone = [r3.kp[10][0] + 4, r3.kp[10][1] - 10];
    r3.phoneId = 40 + loop;
  }
  out.push(r3);

  // Operator at the panel (right), gentle sway.
  const oh = 300;
  const opPose: PoseParams = {
    hx: 1206 + Math.sin(t * 0.6) * 6,
    hy: 612 - 0.5 * oh,
    h: oh,
    mode: "stand",
    phase: 0,
    dir: -1,
    armRaise: 0,
    lean: 0,
    phone: 0,
    sway: t * 1.1,
  };
  out.push({
    key: "op",
    id: 7,
    pose: opPose,
    kp: poseKeypoints(opPose),
    seat: null,
    flags: [],
    phone: null,
    phoneId: 0,
    role: "operator",
  });

  walkers.forEach((w, k) => {
    const { d, moving } = walkerDistance(w, t);
    const cycle = Math.floor(d / SPAN);
    const along = d - cycle * SPAN - 160;
    const hx = w.dir === 1 ? along : SYN_W - along;
    const pose: PoseParams = {
      hx,
      hy: w.footY - 0.5 * w.h,
      h: w.h,
      mode: moving ? "walk" : "stand",
      phase: (d / (0.62 * w.h)) * Math.PI,
      dir: w.dir,
      armRaise: 0,
      lean: 0,
      phone: 0,
      sway: t + k,
    };
    out.push({
      key: `w${k}:${cycle}`,
      id: 10 + k + cycle * walkers.length,
      pose,
      kp: poseKeypoints(pose),
      seat: null,
      flags: [],
      phone: null,
      phoneId: 0,
      role: "walker",
    });
  });
  return out;
}

function kpBox(kp: Point[], h: number): [number, number, number, number] {
  let x1 = Infinity;
  let x2 = -Infinity;
  let y2 = -Infinity;
  for (let i = 5; i < 17; i++) {
    x1 = Math.min(x1, kp[i][0]);
    x2 = Math.max(x2, kp[i][0]);
    y2 = Math.max(y2, kp[i][1]);
  }
  x1 = Math.min(x1, kp[0][0] - 0.05 * h);
  x2 = Math.max(x2, kp[0][0] + 0.05 * h);
  return [x1 - 0.04 * h, kp[0][1] - 0.085 * h, x2 + 0.04 * h, y2 + 0.025 * h];
}

function visibleFraction(b: [number, number, number, number]): number {
  const w = b[2] - b[0];
  if (w <= 0) return 0;
  return Math.max(0, Math.min(b[2], SYN_W) - Math.max(b[0], 0)) / w;
}

// ---------------------------------------------------------------- feed

interface Hist {
  first: number;
  trail: Point[];
}

export interface SyntheticOptions {
  extraWalkers?: number;
  seed?: number;
}

/** On-demand source for VisionStore: samples the scripted scene at 15 Hz. */
export class SyntheticVisionFeed implements OnDemandSource {
  private timer: ReturnType<typeof setInterval> | null = null;
  private t0 = 0;
  private frame = 0;
  private hist = new Map<string, Hist>();
  private rnd: () => number;
  private spare: number | null = null;
  readonly walkers: Walker[];
  private bg: HTMLCanvasElement | null | undefined;
  private grain: HTMLCanvasElement | null | undefined;

  constructor(opts: SyntheticOptions = {}) {
    this.walkers = makeWalkers(opts.extraWalkers ?? 0, opts.seed ?? 7);
    this.rnd = mulberry32(opts.seed ?? 11);
  }

  start(store: VisionStore): void {
    this.stop();
    this.t0 = performance.now();
    const tick = () => store.push(this.overlayAt(performance.now()));
    tick();
    this.timer = setInterval(tick, 1000 / HZ);
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  /** Scene time (s) shown by the "camera" at wall time `nowMs` (frames lag by the pipeline latency). */
  sceneTime(nowMs: number): number {
    return (nowMs - this.t0) / 1000 - LATENCY_S;
  }

  private gauss(sd: number): number {
    if (this.spare !== null) {
      const s = this.spare;
      this.spare = null;
      return s * sd;
    }
    const u = Math.max(1e-9, this.rnd());
    const v = this.rnd();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v) * sd;
  }

  /** Samples one overlay. Stateful (frame counter, trails, track ages). */
  overlayAt(nowMs: number): VisionOverlay {
    this.frame += 1;
    const t = this.sceneTime(nowMs);
    const dt = 1 / HZ;
    const people = sceneAt(t, this.walkers);
    const prev = new Map(sceneAt(t - dt, this.walkers).map((p) => [p.key, p]));
    const tracks: OverlayTrack[] = [];
    const live = new Set<string>();
    const torsoBoxes: { x1: number; x2: number; y1: number }[] = [];
    // Draw-order independent: riders first so seat occupancy is known.
    for (const p of people) {
      const h = p.pose.h;
      const box = kpBox(p.kp, h);
      const vis = visibleFraction(box);
      if (vis < 0.08) continue;
      const before = prev.get(p.key);
      const foot: Point = [(box[0] + box[2]) / 2, box[3]];
      let vel: [number, number] = [0, 0];
      if (before) {
        const pb = kpBox(before.kp, h);
        vel = [((box[0] + box[2]) / 2 - (pb[0] + pb[2]) / 2) / dt, (box[3] - pb[3]) / dt];
      }
      const pid = `P${p.id}`;
      const hist = this.hist.get(pid) ?? { first: this.frame, trail: [] };
      hist.trail.push([foot[0] + this.gauss(0.8), foot[1] + this.gauss(0.5)]);
      if (hist.trail.length > TRAIL_LEN) hist.trail.shift();
      this.hist.set(pid, hist);
      live.add(pid);
      const age = this.frame - hist.first;
      const flags = [...p.flags];
      if (age < 10) flags.push("new");
      const exiting = (vel[0] > 0 && box[2] > SYN_W) || (vel[0] < 0 && box[0] < 0);
      if (vis < 0.45 && exiting) flags.push("lost");
      const noise = 1.1 * (h / 300);
      const kps: OverlayKeypoint[] = p.kp.map(([x, y], i) => {
        let score = 0.9 + this.gauss(0.03);
        if (i >= 1 && i <= 4) score = 0.55 + this.gauss(0.05);
        if (p.role === "rider" && i >= 13) score = (i >= 15 ? 0.32 : 0.5) + this.gauss(0.04);
        if (p.role === "walker" && (i === 8 || i === 10 || i === 14 || i === 16))
          score = 0.68 + this.gauss(0.05);
        return [x + this.gauss(noise), y + this.gauss(noise), Math.max(0, Math.min(1, score))];
      });
      const jb = (v: number) => v + this.gauss(1.4);
      const bbox: [number, number, number, number] = [jb(box[0]), jb(box[1]), jb(box[2]), jb(box[3])];
      if (p.role === "walker")
        torsoBoxes.push({ x1: p.kp[6][0] - 0.04 * h, x2: p.kp[5][0] + 0.04 * h, y1: box[1] });
      tracks.push({
        track_id: pid,
        kind: "person",
        label: p.role === "operator" ? "person · operator" : "person",
        article_class: null,
        bbox,
        conf: Math.max(0.5, Math.min(0.99, (p.role === "rider" ? 0.88 : 0.93) + this.gauss(0.02))),
        velocity: [vel[0] + this.gauss(3), vel[1] + this.gauss(2)],
        trail: hist.trail.slice(),
        keypoints: kps,
        seat_id: p.seat,
        flags,
        age_frames: age,
      });
      if (p.phone) {
        const oid = `O${p.phoneId}`;
        const ph = this.hist.get(oid) ?? { first: this.frame, trail: [] };
        ph.trail.push([p.phone[0], p.phone[1]]);
        if (ph.trail.length > 8) ph.trail.shift();
        this.hist.set(oid, ph);
        live.add(oid);
        const page = this.frame - ph.first;
        tracks.push({
          track_id: oid,
          kind: "object",
          label: "phone",
          article_class: "PHONE",
          bbox: [
            p.phone[0] - 11 + this.gauss(1),
            p.phone[1] - 19 + this.gauss(1),
            p.phone[0] + 11 + this.gauss(1),
            p.phone[1] + 17 + this.gauss(1),
          ],
          conf: Math.max(0.4, Math.min(0.95, 0.74 + this.gauss(0.04))),
          velocity: [this.gauss(2), this.gauss(2)],
          trail: ph.trail.slice(),
          keypoints: null,
          seat_id: p.seat,
          flags: page < 10 ? ["new"] : [],
          age_frames: page,
        });
      }
    }
    for (const id of this.hist.keys()) if (!live.has(id)) this.hist.delete(id);

    // Scripted seat verdicts (stand-in for the backend; display only).
    const seats: OverlaySeat[] = SYN_SEATS.map((s) => {
      const occ = people.find((p) => p.seat === s.id && p.role === "rider");
      const occluded = torsoBoxes.some((b) => s.cx > b.x1 && s.cx < b.x2 && b.y1 < 360);
      let status: OverlaySeatStatus;
      if (occluded) status = "UNKNOWN";
      else if (!occ) status = "EMPTY";
      else if (occ.flags.includes("phone_in_hand")) status = "HOLD";
      else if (occ.flags.length > 0) status = "WARN";
      else status = "PASS";
      return { seat_id: s.id, polygon: s.polygon, status, occupant: occ ? `P${occ.id}` : null };
    });

    return {
      camera_id: SYN_CAMERA_ID,
      frame_id: this.frame,
      t: Date.now() / 1000,
      width: SYN_W,
      height: SYN_H,
      fps: 15 + this.gauss(0.15),
      latency_ms: LATENCY_S * 1000 + this.gauss(4),
      model: { detector: "synthetic-detector", pose: "synthetic-pose", tracker: "synthetic-tracker" },
      tracks,
      seats,
      notes: ["SYNTHETIC overlay generated in the browser from a scripted scene — not model output"],
      attribution: null,
      synthetic: true,
    };
  }

  // ------------------------------------------------------------ "camera" frame painter

  /** Paints the synthetic camera frame. `ctx` must already map frame px (1280×720). */
  paintFrame(ctx: CanvasRenderingContext2D, nowMs: number): void {
    const bg = this.background();
    if (bg) ctx.drawImage(bg, 0, 0, SYN_W, SYN_H);
    else {
      ctx.fillStyle = "#0e1114";
      ctx.fillRect(0, 0, SYN_W, SYN_H);
    }
    // ~30 fps camera cadence.
    const t = Math.floor(this.sceneTime(nowMs) * 30) / 30;
    const people = sceneAt(t, this.walkers);
    const riders = people.filter((p) => p.role === "rider");
    for (const p of riders) paintFigure(ctx, p);
    // Lap bars over the riders' legs.
    for (const s of SYN_SEATS) {
      ctx.fillStyle = "#2b323b";
      roundRect(ctx, s.cx - 86, s.hipY + 10, 172, 15, 7);
      ctx.fill();
      ctx.fillStyle = "rgba(255,255,255,0.07)";
      ctx.fillRect(s.cx - 80, s.hipY + 11, 160, 2);
    }
    for (const p of riders) if (p.phone) paintPhone(ctx, p.phone);
    const standing = people
      .filter((p) => p.role !== "rider")
      .sort((a, b) => a.pose.hy + a.pose.h / 2 - (b.pose.hy + b.pose.h / 2));
    for (const p of standing) paintFigure(ctx, p);
    this.paintGrain(ctx, nowMs);
  }

  private background(): HTMLCanvasElement | null {
    if (this.bg !== undefined) return this.bg;
    this.bg = null;
    if (typeof document === "undefined") return null;
    const c = document.createElement("canvas");
    c.width = SYN_W;
    c.height = SYN_H;
    const g = c.getContext("2d");
    if (!g) return null;
    paintStation(g);
    this.bg = c;
    return c;
  }

  private paintGrain(ctx: CanvasRenderingContext2D, nowMs: number): void {
    if (this.grain === undefined) {
      this.grain = null;
      if (typeof document !== "undefined") {
        const c = document.createElement("canvas");
        c.width = 192;
        c.height = 192;
        const g = c.getContext("2d");
        if (g) {
          const img = g.createImageData(192, 192);
          const r = mulberry32(3);
          for (let i = 0; i < img.data.length; i += 4) {
            const v = Math.floor(r() * 255);
            img.data[i] = v;
            img.data[i + 1] = v;
            img.data[i + 2] = v;
            img.data[i + 3] = 255;
          }
          g.putImageData(img, 0, 0);
          this.grain = c;
        }
      }
    }
    if (!this.grain) return;
    const pat = ctx.createPattern(this.grain, "repeat");
    if (!pat) return;
    const f = Math.floor(nowMs / 42);
    const ox = (f * 73) % 192;
    const oy = (f * 131) % 192;
    ctx.save();
    ctx.globalAlpha = 0.045;
    ctx.globalCompositeOperation = "overlay";
    ctx.translate(-ox, -oy);
    ctx.fillStyle = pat;
    ctx.fillRect(ox, oy, SYN_W, SYN_H);
    ctx.restore();
  }
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function paintStation(g: CanvasRenderingContext2D) {
  // Back wall.
  let grad = g.createLinearGradient(0, 0, 0, 230);
  grad.addColorStop(0, "#07090b");
  grad.addColorStop(1, "#11151a");
  g.fillStyle = grad;
  g.fillRect(0, 0, SYN_W, 230);
  g.strokeStyle = "rgba(255,255,255,0.025)";
  g.lineWidth = 2;
  for (let x = 40; x < SYN_W; x += 120) {
    g.beginPath();
    g.moveTo(x, 40);
    g.lineTo(x, 225);
    g.stroke();
  }
  // Ceiling light strip with soft pools.
  for (let x = 110; x < SYN_W; x += 210) {
    const rg = g.createRadialGradient(x, 18, 4, x, 40, 210);
    rg.addColorStop(0, "rgba(220,228,236,0.22)");
    rg.addColorStop(0.25, "rgba(200,210,222,0.07)");
    rg.addColorStop(1, "rgba(200,210,222,0)");
    g.fillStyle = rg;
    g.fillRect(x - 220, 0, 440, 360);
    g.fillStyle = "rgba(236,240,245,0.7)";
    roundRect(g, x - 46, 10, 92, 6, 3);
    g.fill();
  }
  // Station sign.
  g.fillStyle = "#151a20";
  roundRect(g, 520, 70, 240, 46, 6);
  g.fill();
  g.fillStyle = "rgba(200,208,218,0.45)";
  g.font = "600 18px system-ui, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText("STATION A  ·  LOAD", 640, 94);
  // Track bed behind/below the car.
  g.fillStyle = "#0a0c0e";
  g.fillRect(0, 430, SYN_W, 60);
  // Car body.
  grad = g.createLinearGradient(0, 200, 0, 480);
  grad.addColorStop(0, "#1d242c");
  grad.addColorStop(0.55, "#161b21");
  grad.addColorStop(1, "#0f1317");
  g.fillStyle = grad;
  roundRect(g, 150, 206, 1000, 266, 22);
  g.fill();
  g.strokeStyle = "rgba(255,255,255,0.08)";
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(172, 208);
  g.lineTo(1128, 208);
  g.stroke();
  // Nose of the car.
  g.fillStyle = "#141920";
  g.beginPath();
  g.moveTo(1150, 230);
  g.quadraticCurveTo(1236, 250, 1250, 440);
  g.lineTo(1150, 470);
  g.closePath();
  g.fill();
  // Seats: backrests + headrests.
  for (const s of SYN_SEATS) {
    const [a, b, c, d] = s.polygon;
    const sg = g.createLinearGradient(0, a[1], 0, c[1]);
    sg.addColorStop(0, "#232a33");
    sg.addColorStop(1, "#1a2027");
    g.fillStyle = sg;
    g.beginPath();
    g.moveTo(a[0] + 18, a[1] + 8);
    g.lineTo(b[0] - 18, b[1] + 8);
    g.lineTo(c[0] - 14, c[1] - 30);
    g.lineTo(d[0] + 14, d[1] - 30);
    g.closePath();
    g.fill();
    g.fillStyle = "#2a323c";
    roundRect(g, s.cx - 44, 246, 88, 40, 12);
    g.fill();
    g.fillStyle = "rgba(255,255,255,0.05)";
    g.fillRect(s.cx - 38, 249, 76, 3);
  }
  // Platform edge + floor.
  grad = g.createLinearGradient(0, 480, 0, SYN_H);
  grad.addColorStop(0, "#171a1e");
  grad.addColorStop(1, "#1e2227");
  g.fillStyle = grad;
  g.fillRect(0, 482, SYN_W, SYN_H - 482);
  g.fillStyle = "rgba(150,140,110,0.32)";
  g.fillRect(0, 486, SYN_W, 7);
  g.fillStyle = "rgba(0,0,0,0.35)";
  for (let x = 0; x < SYN_W; x += 18) g.fillRect(x, 486, 9, 7);
  // Floor perspective seams.
  g.strokeStyle = "rgba(255,255,255,0.03)";
  g.lineWidth = 1.5;
  for (let i = -8; i <= 8; i++) {
    g.beginPath();
    g.moveTo(640 + i * 60, 494);
    g.lineTo(640 + i * 260, SYN_H);
    g.stroke();
  }
  for (const y of [540, 600, 670]) {
    g.beginPath();
    g.moveTo(0, y);
    g.lineTo(SYN_W, y);
    g.stroke();
  }
  // Operator panel.
  g.fillStyle = "#1a1f25";
  roundRect(g, 1150, 520, 100, 70, 6);
  g.fill();
  g.fillStyle = "rgba(160,170,180,0.25)";
  g.fillRect(1162, 532, 30, 8);
  g.fillRect(1162, 546, 50, 6);
  // Vignette.
  const vg = g.createRadialGradient(640, 380, 260, 640, 380, 860);
  vg.addColorStop(0, "rgba(0,0,0,0)");
  vg.addColorStop(1, "rgba(0,0,0,0.55)");
  g.fillStyle = vg;
  g.fillRect(0, 0, SYN_W, SYN_H);
}

const LIMBS: [number, number][] = [
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

/** Featureless silhouette (no face): torso, limbs as capsules, plain head disc. */
function paintFigure(ctx: CanvasRenderingContext2D, p: ScenePerson) {
  const k = p.kp;
  const h = p.pose.h;
  const body = p.role === "operator" ? "#2b3138" : p.role === "rider" ? "#262d35" : "#2a3037";
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  // Ground shadow for standing figures.
  if (p.role !== "rider") {
    const fy = Math.max(k[15][1], k[16][1]);
    const sh = ctx.createRadialGradient(p.pose.hx, fy, 2, p.pose.hx, fy, 0.16 * h);
    sh.addColorStop(0, "rgba(0,0,0,0.5)");
    sh.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = sh;
    ctx.beginPath();
    ctx.ellipse(p.pose.hx, fy, 0.16 * h, 0.03 * h, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.strokeStyle = body;
  // Legs / arms.
  ctx.lineWidth = 0.062 * h;
  for (const [a, b] of LIMBS.slice(4)) {
    ctx.beginPath();
    ctx.moveTo(k[a][0], k[a][1]);
    ctx.lineTo(k[b][0], k[b][1]);
    ctx.stroke();
  }
  // Torso.
  ctx.fillStyle = body;
  ctx.beginPath();
  ctx.moveTo(k[6][0] - 0.015 * h, k[6][1]);
  ctx.lineTo(k[5][0] + 0.015 * h, k[5][1]);
  ctx.lineTo(k[11][0] + 0.01 * h, k[11][1] + 0.02 * h);
  ctx.lineTo(k[12][0] - 0.01 * h, k[12][1] + 0.02 * h);
  ctx.closePath();
  ctx.fill();
  ctx.lineWidth = 0.05 * h;
  ctx.stroke();
  ctx.lineWidth = 0.045 * h;
  for (const [a, b] of LIMBS.slice(0, 4)) {
    ctx.beginPath();
    ctx.moveTo(k[a][0], k[a][1]);
    ctx.lineTo(k[b][0], k[b][1]);
    ctx.stroke();
  }
  // Neck + head (plain disc; the real feed is face-blurred, synthetic has no face at all).
  const neckX = (k[5][0] + k[6][0]) / 2;
  const neckY = (k[5][1] + k[6][1]) / 2;
  ctx.lineWidth = 0.04 * h;
  ctx.beginPath();
  ctx.moveTo(neckX, neckY);
  ctx.lineTo(k[0][0], k[0][1] + 0.02 * h);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(k[0][0], k[0][1] - 0.012 * h, 0.06 * h, 0, Math.PI * 2);
  ctx.fill();
  // Soft top rim light.
  ctx.strokeStyle = "rgba(210,220,232,0.10)";
  ctx.lineWidth = 0.012 * h;
  ctx.beginPath();
  ctx.arc(k[0][0], k[0][1] - 0.012 * h, 0.06 * h, Math.PI * 1.1, Math.PI * 1.9);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(k[6][0], k[6][1] - 0.005 * h);
  ctx.lineTo(k[5][0], k[5][1] - 0.005 * h);
  ctx.stroke();
  ctx.restore();
}

function paintPhone(ctx: CanvasRenderingContext2D, at: Point) {
  ctx.save();
  ctx.translate(at[0], at[1]);
  ctx.rotate(-0.15);
  ctx.fillStyle = "#0b0d10";
  roundRect(ctx, -8, -15, 16, 28, 3);
  ctx.fill();
  ctx.fillStyle = "rgba(150,190,230,0.55)";
  roundRect(ctx, -6.5, -13, 13, 23, 2);
  ctx.fill();
  ctx.restore();
}
