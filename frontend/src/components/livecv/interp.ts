/**
 * Per-track interpolation for the Live CV canvas. Overlays arrive at ≤15 Hz; the canvas draws
 * at display rate. Each track's latest sample is extrapolated along its reported velocity for
 * the time since it arrived (capped), and the drawn state eases toward that target with a
 * frame-rate-independent exponential filter — smooth motion, no jitter, no overshoot.
 * Presentation only: nothing here feeds back into any decision.
 */
import type { OverlayKeypoint, OverlayTrack, VisionOverlay } from "../../lib/contracts";

export type Box = [number, number, number, number];

export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** Fraction to move toward the target after `dtMs` with time constant `tauMs` (frame-rate independent). */
export function expAlpha(dtMs: number, tauMs: number): number {
  if (!(tauMs > 0)) return 1;
  if (!(dtMs > 0)) return 0;
  return 1 - Math.exp(-dtMs / tauMs);
}

/** Box shifted by velocity (px/s) over `dtS` seconds, capped at `maxS`. */
export function predictBox(b: Box, v: readonly [number, number], dtS: number, maxS = 0.2): Box {
  const s = Math.max(0, Math.min(dtS, maxS));
  const dx = v[0] * s;
  const dy = v[1] * s;
  return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy];
}

export function lerpBox(a: Box, b: Box, t: number): Box {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t), lerp(a[3], b[3], t)];
}

export function boxCenter(b: Box): [number, number] {
  return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
}

export function centerDistance(a: Box, b: Box): number {
  const [ax, ay] = boxCenter(a);
  const [bx, by] = boxCenter(b);
  return Math.hypot(ax - bx, ay - by);
}

/**
 * Eases keypoints `a` toward `b` (shifted by `shift`). Scores follow the target. Returns a
 * fresh copy of the target when the shapes differ (pose appeared, model changed).
 */
export function lerpKeypoints(
  a: OverlayKeypoint[] | null,
  b: OverlayKeypoint[] | null,
  t: number,
  shift: readonly [number, number] = [0, 0],
): OverlayKeypoint[] | null {
  if (!b) return null;
  if (!a || a.length !== b.length) return b.map(([x, y, s]) => [x + shift[0], y + shift[1], s]);
  const out: OverlayKeypoint[] = new Array(b.length);
  for (let i = 0; i < b.length; i++) {
    const [bx, by, bs] = b[i];
    const [ax, ay] = a[i];
    // A joint that was missing (score 0) jumps rather than sliding in from (0, 0).
    const jump = a[i][2] <= 0;
    out[i] = jump
      ? [bx + shift[0], by + shift[1], bs]
      : [lerp(ax, bx + shift[0], t), lerp(ay, by + shift[1], t), bs];
  }
  return out;
}

export interface AnimTrack {
  id: string;
  src: OverlayTrack;
  /** performance.now() when `src` arrived. */
  at: number;
  box: Box;
  kps: OverlayKeypoint[] | null;
  vel: [number, number];
  /** 0..1 fade (new tracks fade in; lost / vanished tracks fade out). */
  presence: number;
  /** Not in the latest overlay (kept only while fading out). */
  gone: boolean;
}

export interface AnimatorOptions {
  tauMs?: number;
  fadeMs?: number;
  maxPredictS?: number;
  snapPx?: number;
}

export class TrackAnimator {
  readonly tracks = new Map<string, AnimTrack>();
  tauMs: number;
  fadeMs: number;
  maxPredictS: number;
  snapPx: number;
  /** prefers-reduced-motion: no fades (presence jumps). */
  reduced = false;
  private last: number | null = null;

  constructor(o: AnimatorOptions = {}) {
    this.tauMs = o.tauMs ?? 70;
    this.fadeMs = o.fadeMs ?? 240;
    this.maxPredictS = o.maxPredictS ?? 0.2;
    this.snapPx = o.snapPx ?? 180;
  }

  ingest(o: VisionOverlay, at: number): void {
    const seen = new Set<string>();
    for (const t of o.tracks) {
      seen.add(t.track_id);
      const cur = this.tracks.get(t.track_id);
      if (cur) {
        cur.src = t;
        cur.at = at;
        cur.gone = false;
      } else {
        this.tracks.set(t.track_id, {
          id: t.track_id,
          src: t,
          at,
          box: [...t.bbox] as Box,
          kps: t.keypoints ? t.keypoints.map((k) => [...k] as OverlayKeypoint) : null,
          vel: [t.velocity[0], t.velocity[1]],
          presence: this.reduced ? 1 : 0,
          gone: false,
        });
      }
    }
    for (const a of this.tracks.values()) if (!seen.has(a.id)) a.gone = true;
  }

  /** Target presence: 0 for vanished or "lost" tracks, else 1. */
  static targetPresence(a: AnimTrack): number {
    return a.gone || a.src.flags.includes("lost") ? 0 : 1;
  }

  step(now: number): void {
    const dt = this.last === null ? 16 : Math.max(0, Math.min(100, now - this.last));
    this.last = now;
    const k = expAlpha(dt, this.tauMs);
    for (const a of this.tracks.values()) {
      const s = a.src;
      const pred = Math.min((now - a.at) / 1000, this.maxPredictS);
      const target = predictBox(s.bbox, s.velocity, pred, this.maxPredictS);
      const shift: [number, number] = [target[0] - s.bbox[0], target[1] - s.bbox[1]];
      if (centerDistance(a.box, target) > this.snapPx) {
        a.box = target;
        a.kps = lerpKeypoints(null, s.keypoints, 1, shift);
      } else {
        a.box = lerpBox(a.box, target, k);
        a.kps = lerpKeypoints(a.kps, s.keypoints, k, shift);
      }
      a.vel = [lerp(a.vel[0], s.velocity[0], k), lerp(a.vel[1], s.velocity[1], k)];
      const tp = TrackAnimator.targetPresence(a);
      if (this.reduced) a.presence = tp;
      else {
        const d = dt / this.fadeMs;
        a.presence = tp > a.presence ? Math.min(tp, a.presence + d) : Math.max(tp, a.presence - d);
      }
      if (a.gone && a.presence <= 0) this.tracks.delete(a.id);
    }
  }

  /** Topmost (smallest-area) visible track containing the point, or null. */
  hitTest(x: number, y: number): AnimTrack | null {
    let best: AnimTrack | null = null;
    let bestArea = Infinity;
    for (const a of this.tracks.values()) {
      if (a.presence < 0.3) continue;
      const [x1, y1, x2, y2] = a.box;
      if (x < x1 || x > x2 || y < y1 || y > y2) continue;
      const area = (x2 - x1) * (y2 - y1);
      if (area < bestArea) {
        best = a;
        bestArea = area;
      }
    }
    return best;
  }

  clear(): void {
    this.tracks.clear();
    this.last = null;
  }
}
