/**
 * Imperative Live CV overlay renderer. Draws in frame-pixel coordinates; `u` is one CSS pixel
 * in frame units so strokes and text stay crisp and constant-size at any zoom.
 *
 * Colour rules: person/object graphics are neutral (ice white / info blue). Seat fills use the
 * backend's seat status only (green PASS, amber WARN, red HOLD, grey UNKNOWN/EMPTY), always with
 * an icon and a word. Attention rings take their colour from the track's seat status — the UI
 * never decides that a flag is a hold.
 */
import type { OverlaySeat, OverlaySeatStatus, OverlayTrack, Polygon } from "../../lib/contracts";
import type { IconName } from "../../lib/status";
import { ICON_PATHS } from "../Icon";
import type { Heatmap } from "./heatmap";
import type { AnimTrack, TrackAnimator } from "./interp";

export interface Layers {
  boxes: boolean;
  skeletons: boolean;
  trails: boolean;
  seats: boolean;
  labels: boolean;
  heatmap: boolean;
}

export const DEFAULT_LAYERS: Layers = {
  boxes: true,
  skeletons: true,
  trails: true,
  seats: true,
  labels: true,
  heatmap: false,
};

export const SEAT_STYLE: Record<
  OverlaySeatStatus,
  { color: string; icon: IconName; label: string; dash: number[] }
> = {
  PASS: { color: "#3ccf75", icon: "check", label: "PASS", dash: [] },
  WARN: { color: "#f2ae3a", icon: "warn", label: "WARN", dash: [8, 5] },
  HOLD: { color: "#f4574e", icon: "stop", label: "HOLD", dash: [] },
  UNKNOWN: { color: "#b7c0ca", icon: "question", label: "UNKNOWN", dash: [3, 5] },
  EMPTY: { color: "#6c737d", icon: "dash", label: "EMPTY", dash: [2, 6] },
};

/** Flags that call for an attention ring (colour still comes from the seat's backend status). */
export const ATTENTION_FLAGS = ["phone_in_hand", "leaning_out", "standing", "arm_raised"];

export const FLAG_LABELS: Record<string, string> = {
  arm_raised: "ARM RAISED",
  leaning_out: "LEANING OUT",
  standing: "STANDING",
  phone_in_hand: "PHONE IN HAND",
  new: "NEW",
  lost: "LOST",
};

export const flagLabel = (f: string): string => FLAG_LABELS[f] ?? f.replace(/_/g, " ").toUpperCase();

const PERSON = "232,239,247";
const OBJECT = "130,180,255";
const SKEL_L = "150,208,255";
const SKEL_R = "196,212,232";

/** COCO body edges only (no face): arms, torso, legs. */
export const BODY_EDGES: [number, number, boolean][] = [
  [5, 7, true],
  [7, 9, true],
  [6, 8, false],
  [8, 10, false],
  [5, 6, true],
  [5, 11, true],
  [6, 12, false],
  [11, 12, true],
  [11, 13, true],
  [13, 15, true],
  [12, 14, false],
  [14, 16, false],
];
const BODY_JOINTS = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const MIN_SCORE = 0.2;
/** Below this detector confidence a track gets no label chip or velocity arrow (unless selected / hovered). */
export const LABEL_MIN_CONF = 0.4;

const iconCache = new Map<IconName, Path2D>();
function iconPath(name: IconName): Path2D | null {
  if (typeof Path2D === "undefined") return null;
  let p = iconCache.get(name);
  if (!p) {
    p = new Path2D(ICON_PATHS[name]);
    iconCache.set(name, p);
  }
  return p;
}

function drawIcon(
  ctx: CanvasRenderingContext2D,
  name: IconName,
  x: number,
  y: number,
  size: number,
  color: string,
) {
  const p = iconPath(name);
  if (!p) return;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size / 24, size / 24);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.4;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke(p);
  ctx.restore();
}

function rrect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

export interface DrawState {
  anim: TrackAnimator;
  seats: OverlaySeat[];
  /** Polygons being edited (seat layer then draws these outlines only). */
  editing: boolean;
  selected: string | null;
  hovered: string | null;
  reduced: boolean;
  stale: boolean;
  now: number;
  /** CSS px → frame px. */
  u: number;
  width: number;
  height: number;
  heatmap: Heatmap | null;
}

const MONO = "ui-monospace, 'Cascadia Mono', 'Segoe UI Mono', Consolas, monospace";
const SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";

export function drawOverlay(ctx: CanvasRenderingContext2D, st: DrawState, layers: Layers): void {
  const { u } = st;
  ctx.clearRect(0, 0, st.width, st.height);
  ctx.save();
  if (st.stale) ctx.globalAlpha = 0.45;

  if (layers.heatmap && st.heatmap) {
    const bmp = st.heatmap.bitmap();
    if (bmp) {
      ctx.save();
      ctx.globalAlpha *= 0.6;
      ctx.globalCompositeOperation = "screen";
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(bmp, 0, 0, st.width, st.height);
      ctx.restore();
    }
  }

  if (layers.seats && !st.editing) for (const s of st.seats) drawSeat(ctx, s, u, layers.labels, st.height);

  const seatStatus = new Map(st.seats.map((s) => [s.seat_id, s.status]));
  // Back-to-front by foot position so nearer people draw over farther ones.
  const tracks = [...st.anim.tracks.values()].sort((a, b) => a.box[3] - b.box[3]);
  const placed: LabelRect[] = [];
  if (layers.trails)
    for (const a of tracks)
      if (a.src.conf >= LABEL_MIN_CONF || st.selected === a.id) drawTrail(ctx, a, u, st);
  for (const a of tracks) {
    if (a.presence <= 0.01) continue;
    const sel = st.selected === a.id;
    const dim = st.selected !== null && !sel ? 0.45 : 1;
    ctx.save();
    ctx.globalAlpha *= a.presence * dim;
    if (layers.boxes || layers.skeletons) drawAttention(ctx, a, u, st, seatStatus);
    if (layers.skeletons && a.kps) drawSkeleton(ctx, a, u, sel);
    if (layers.boxes) drawBox(ctx, a, u, sel || st.hovered === a.id);
    const emph = sel || st.hovered === a.id;
    const confident = a.src.conf >= LABEL_MIN_CONF && !a.src.flags.includes("lost");
    if (layers.trails && (confident || emph)) drawVelocity(ctx, a, u);
    if (layers.labels && (confident || emph)) drawLabel(ctx, a, u, sel, placed);
    ctx.restore();
  }
  ctx.restore();
}

function polyPath(ctx: CanvasRenderingContext2D, p: Polygon) {
  ctx.beginPath();
  p.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.closePath();
}

function drawSeat(ctx: CanvasRenderingContext2D, s: OverlaySeat, u: number, label: boolean, frameH: number) {
  const style = SEAT_STYLE[s.status];
  ctx.save();
  polyPath(ctx, s.polygon);
  ctx.globalAlpha *= s.status === "EMPTY" ? 0.05 : 0.11;
  ctx.fillStyle = style.color;
  ctx.fill();
  ctx.globalAlpha /= s.status === "EMPTY" ? 0.05 : 0.11;
  ctx.globalAlpha *= 0.75;
  ctx.setLineDash(style.dash.map((d) => d * u));
  ctx.lineWidth = (s.status === "HOLD" ? 2 : 1.25) * u;
  ctx.strokeStyle = style.color;
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
  if (!label) return;
  // Badge: icon + seat id + status word, centred under the polygon's lowest edge (rider labels sit above).
  let minX = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of s.polygon) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  const text = `${s.seat_id}  ${style.label}`;
  ctx.save();
  ctx.font = `600 ${10.5 * u}px ${MONO}`;
  const tw = ctx.measureText(text).width;
  const h = 18 * u;
  const w = tw + 26 * u;
  const x = (minX + maxX) / 2 - w / 2;
  const y = Math.min(maxY + 5 * u, frameH - h - 2 * u);
  rrect(ctx, x, y, w, h, 4 * u);
  ctx.fillStyle = "rgba(10,12,15,0.78)";
  ctx.fill();
  ctx.lineWidth = u;
  ctx.strokeStyle = style.color;
  ctx.globalAlpha *= 0.9;
  ctx.stroke();
  drawIcon(ctx, style.icon, x + 5 * u, y + 3 * u, 12 * u, style.color);
  ctx.fillStyle = "#e8ecf1";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + 21 * u, y + h / 2 + 0.5 * u);
  ctx.restore();
}

function drawTrail(ctx: CanvasRenderingContext2D, a: AnimTrack, u: number, st: DrawState) {
  const pts = a.src.trail;
  if (pts.length < 2 || a.presence <= 0.01) return;
  const rgb = a.src.kind === "object" ? OBJECT : PERSON;
  const head: [number, number] = [(a.box[0] + a.box[2]) / 2, a.box[3]];
  const n = pts.length;
  ctx.save();
  ctx.lineCap = "round";
  const dim = st.selected !== null && st.selected !== a.id ? 0.4 : 1;
  for (let i = 1; i <= n; i++) {
    const p0 = pts[i - 1];
    const p1 = i === n ? (st.reduced ? null : head) : pts[i];
    if (!p1) break;
    const f = i / n;
    ctx.globalAlpha = a.presence * dim * (st.stale ? 0.45 : 1) * f * f * 0.6;
    ctx.lineWidth = (0.8 + 2.2 * f) * u;
    ctx.strokeStyle = `rgb(${rgb})`;
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
  }
  // Ground contact marker.
  ctx.globalAlpha = a.presence * dim * 0.5;
  ctx.beginPath();
  ctx.ellipse(head[0], head[1], 10 * u, 3.5 * u, 0, 0, Math.PI * 2);
  ctx.strokeStyle = `rgb(${rgb})`;
  ctx.lineWidth = u;
  ctx.stroke();
  ctx.restore();
}

function drawVelocity(ctx: CanvasRenderingContext2D, a: AnimTrack, u: number) {
  if (a.src.kind !== "person") return;
  const [vx, vy] = a.vel;
  const sp = Math.hypot(vx, vy);
  if (sp < 18) return;
  const x0 = (a.box[0] + a.box[2]) / 2;
  const y0 = a.box[3];
  if (a.src.age_frames < 3) return;
  // Capped relative to the person's size so noisy low-rate velocity estimates stay modest.
  const len = Math.min(140, sp * 0.55, (a.box[3] - a.box[1]) * 0.45);
  const x1 = x0 + (vx / sp) * len;
  const y1 = y0 + (vy / sp) * len;
  const ang = Math.atan2(vy, vx);
  ctx.save();
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0, `rgba(${PERSON},0)`);
  g.addColorStop(1, `rgba(${PERSON},0.9)`);
  ctx.strokeStyle = g;
  ctx.lineWidth = 2 * u;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.fillStyle = `rgba(${PERSON},0.9)`;
  const ah = 8 * u;
  ctx.beginPath();
  ctx.moveTo(x1 + Math.cos(ang) * ah * 0.6, y1 + Math.sin(ang) * ah * 0.6);
  ctx.lineTo(x1 + Math.cos(ang + 2.5) * ah, y1 + Math.sin(ang + 2.5) * ah);
  ctx.lineTo(x1 + Math.cos(ang - 2.5) * ah, y1 + Math.sin(ang - 2.5) * ah);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawBox(ctx: CanvasRenderingContext2D, a: AnimTrack, u: number, emph: boolean) {
  const [x1, y1, x2, y2] = a.box;
  const w = x2 - x1;
  const h = y2 - y1;
  const rgb = a.src.kind === "object" ? OBJECT : PERSON;
  const c = Math.max(7 * u, Math.min(24 * u, Math.min(w, h) * 0.2));
  const conf = 0.55 + 0.45 * a.src.conf;
  ctx.save();
  if (emph) {
    ctx.fillStyle = `rgba(${rgb},0.06)`;
    ctx.fillRect(x1, y1, w, h);
    ctx.setLineDash([4 * u, 4 * u]);
    ctx.strokeStyle = `rgba(${rgb},0.45)`;
    ctx.lineWidth = u;
    ctx.strokeRect(x1, y1, w, h);
    ctx.setLineDash([]);
  }
  ctx.strokeStyle = `rgba(${rgb},${(emph ? 1 : 0.88) * conf})`;
  ctx.lineWidth = (emph ? 2.4 : 1.6) * u;
  ctx.lineCap = "square";
  ctx.beginPath();
  ctx.moveTo(x1, y1 + c);
  ctx.lineTo(x1, y1);
  ctx.lineTo(x1 + c, y1);
  ctx.moveTo(x2 - c, y1);
  ctx.lineTo(x2, y1);
  ctx.lineTo(x2, y1 + c);
  ctx.moveTo(x2, y2 - c);
  ctx.lineTo(x2, y2);
  ctx.lineTo(x2 - c, y2);
  ctx.moveTo(x1 + c, y2);
  ctx.lineTo(x1, y2);
  ctx.lineTo(x1, y2 - c);
  ctx.stroke();
  ctx.restore();
}

function drawSkeleton(ctx: CanvasRenderingContext2D, a: AnimTrack, u: number, sel: boolean) {
  const k = a.kps!;
  if (k.length < 17) return;
  ctx.save();
  ctx.lineCap = "round";
  const base = ctx.globalAlpha;
  for (const [i, j, left] of BODY_EDGES) {
    const s = Math.min(k[i][2], k[j][2]);
    if (s < MIN_SCORE) continue;
    ctx.globalAlpha = base * Math.min(1, 0.15 + s * 0.85);
    ctx.strokeStyle = `rgb(${left ? SKEL_L : SKEL_R})`;
    ctx.lineWidth = (sel ? 3 : 2.2) * u;
    ctx.beginPath();
    ctx.moveTo(k[i][0], k[i][1]);
    ctx.lineTo(k[j][0], k[j][1]);
    ctx.stroke();
  }
  // Neck: shoulder midpoint to the head dot.
  const nose = k[0];
  if (nose[2] >= MIN_SCORE && k[5][2] >= MIN_SCORE && k[6][2] >= MIN_SCORE) {
    const mx = (k[5][0] + k[6][0]) / 2;
    const my = (k[5][1] + k[6][1]) / 2;
    ctx.globalAlpha = base * 0.6;
    ctx.strokeStyle = `rgb(${SKEL_R})`;
    ctx.lineWidth = 1.6 * u;
    ctx.beginPath();
    ctx.moveTo(mx, my);
    ctx.lineTo(nose[0], nose[1]);
    ctx.stroke();
  }
  ctx.fillStyle = "#0b0d10";
  for (const i of BODY_JOINTS) {
    const s = k[i][2];
    if (s < MIN_SCORE) continue;
    ctx.globalAlpha = base * Math.min(1, 0.15 + s * 0.85);
    ctx.beginPath();
    ctx.arc(k[i][0], k[i][1], 2.6 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineWidth = 1.3 * u;
    ctx.strokeStyle = `rgb(${i % 2 === 1 ? SKEL_L : SKEL_R})`;
    ctx.stroke();
  }
  // Head: a single dot only — no face landmarks are drawn.
  if (nose[2] >= MIN_SCORE) {
    ctx.globalAlpha = base * 0.9;
    ctx.fillStyle = `rgb(${PERSON})`;
    ctx.beginPath();
    ctx.arc(nose[0], nose[1], 3.4 * u, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawAttention(
  ctx: CanvasRenderingContext2D,
  a: AnimTrack,
  u: number,
  st: DrawState,
  seatStatus: Map<string, OverlaySeatStatus>,
) {
  if (!a.src.flags.some((f) => ATTENTION_FLAGS.includes(f))) return;
  // Only when the backend's seat verdict is HOLD (pulsing) or WARN (steady): flags alone decide nothing.
  const status = a.src.seat_id ? seatStatus.get(a.src.seat_id) : undefined;
  if (status !== "HOLD" && status !== "WARN") return;
  const color = SEAT_STYLE[status].color;
  const [cx, cy] = [(a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2];
  const rx = (a.box[2] - a.box[0]) * 0.5 + 10 * u;
  const ry = (a.box[3] - a.box[1]) * 0.5 + 10 * u;
  const pulse = status === "HOLD" && !st.reduced;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2 * u;
  ctx.globalAlpha *= 0.85;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.stroke();
  if (pulse) {
    const ph = (st.now % 1400) / 1400;
    ctx.globalAlpha *= (1 - ph) * 0.8;
    ctx.lineWidth = (2 + 3 * (1 - ph)) * u;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx * (1 + ph * 0.2), ry * (1 + ph * 0.12), 0, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

function labelText(t: OverlayTrack): { head: string; flags: string[] } {
  const name = t.kind === "object" ? (t.article_class ?? t.label).toUpperCase() : t.label.toUpperCase();
  // new / lost are shown by the fade itself (and as text in the track list).
  const flags = t.flags.filter((f) => f !== "new" && f !== "lost").map(flagLabel);
  return { head: `${t.track_id} ${name} ${Math.round(t.conf * 100)}%`, flags };
}

type LabelRect = [number, number, number, number];
const overlaps = (r: LabelRect, q: LabelRect) => r[0] < q[2] && r[2] > q[0] && r[1] < q[3] && r[3] > q[1];

/** Moves a label up (then below the box) until it clears already placed labels. */
export function placeLabel(
  x: number,
  y: number,
  w: number,
  h: number,
  placed: LabelRect[],
  gap: number,
): number {
  let yy = y;
  for (let i = 0; i < 4; i++) {
    const r: LabelRect = [x, yy, x + w, yy + h];
    const hit = placed.find((q) => overlaps(r, q));
    if (!hit) break;
    yy = hit[1] - h - gap;
  }
  placed.push([x, yy, x + w, yy + h]);
  return yy;
}

function drawLabel(
  ctx: CanvasRenderingContext2D,
  a: AnimTrack,
  u: number,
  sel: boolean,
  placed: LabelRect[],
) {
  const { head, flags } = labelText(a.src);
  const rgb = a.src.kind === "object" ? OBJECT : PERSON;
  const h = 17 * u;
  const pad = 6 * u;
  ctx.save();
  ctx.font = `600 ${10.5 * u}px ${MONO}`;
  ctx.textBaseline = "middle";
  const w = ctx.measureText(head).width + pad * 2;
  const x = a.box[0];
  let y = a.box[1] - h - 4 * u;
  if (y < 2 * u) y = a.box[1] + 4 * u;
  ctx.font = `600 ${9.5 * u}px ${SANS}`;
  let total = w;
  for (const f of flags) total += ctx.measureText(f).width + pad * 1.6 + 3 * u;
  ctx.font = `600 ${10.5 * u}px ${MONO}`;
  y = Math.max(2 * u, placeLabel(x, y, total, h, placed, 2 * u));
  rrect(ctx, x, y, w, h, 3 * u);
  ctx.fillStyle = sel ? `rgba(${rgb},0.95)` : "rgba(10,12,15,0.8)";
  ctx.fill();
  ctx.fillStyle = sel ? "#0b0c0e" : `rgb(${rgb})`;
  ctx.fillText(head, x + pad, y + h / 2 + 0.5 * u);
  let fx = x + w + 3 * u;
  ctx.font = `600 ${9.5 * u}px ${SANS}`;
  for (const f of flags) {
    const fw = ctx.measureText(f).width + pad * 1.6;
    rrect(ctx, fx, y, fw, h, 3 * u);
    ctx.fillStyle = "rgba(10,12,15,0.8)";
    ctx.fill();
    ctx.strokeStyle = "rgba(232,239,247,0.5)";
    ctx.lineWidth = u;
    ctx.stroke();
    ctx.fillStyle = "#e8eef6";
    ctx.fillText(f, fx + pad * 0.8, y + h / 2 + 0.5 * u);
    fx += fw + 3 * u;
  }
  ctx.restore();
}
