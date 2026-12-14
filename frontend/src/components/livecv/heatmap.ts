/**
 * Activity heatmap: hip positions of person tracks accumulated on a coarse grid that decays
 * exponentially (half-life in seconds). Rendered through a small ImageData scaled up with
 * smoothing. A cool blue→white ramp keeps it clear of the status colours.
 */
export class Heatmap {
  readonly cols: number;
  readonly rows: number;
  readonly grid: Float32Array;
  halfLifeS: number;
  private canvas: HTMLCanvasElement | null | undefined;
  private img: ImageData | null = null;

  constructor(cols = 96, rows = 54, halfLifeS = 6) {
    this.cols = cols;
    this.rows = rows;
    this.grid = new Float32Array(cols * rows);
    this.halfLifeS = halfLifeS;
  }

  /** Adds a gaussian splat at frame position (x, y) of a frame sized w×h. */
  add(x: number, y: number, w: number, h: number, weight = 1): void {
    if (!(w > 0 && h > 0)) return;
    const cx = (x / w) * this.cols;
    const cy = (y / h) * this.rows;
    const r = 2.2;
    const x0 = Math.max(0, Math.floor(cx - r * 2));
    const x1 = Math.min(this.cols - 1, Math.ceil(cx + r * 2));
    const y0 = Math.max(0, Math.floor(cy - r * 2));
    const y1 = Math.min(this.rows - 1, Math.ceil(cy + r * 2));
    for (let j = y0; j <= y1; j++)
      for (let i = x0; i <= x1; i++) {
        const d2 = (i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2;
        this.grid[j * this.cols + i] += weight * Math.exp(-d2 / (2 * r * r));
      }
  }

  decay(dtS: number): void {
    if (!(dtS > 0)) return;
    const f = Math.pow(0.5, dtS / this.halfLifeS);
    for (let i = 0; i < this.grid.length; i++) this.grid[i] *= f;
  }

  max(): number {
    let m = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] > m) m = this.grid[i];
    return m;
  }

  clear(): void {
    this.grid.fill(0);
  }

  /** Updates the internal low-res bitmap; returns it (or null without canvas support). */
  bitmap(): HTMLCanvasElement | null {
    if (this.canvas === undefined) {
      this.canvas = null;
      if (typeof document !== "undefined") {
        const c = document.createElement("canvas");
        c.width = this.cols;
        c.height = this.rows;
        const g = c.getContext("2d");
        if (g) {
          this.canvas = c;
          this.img = g.createImageData(this.cols, this.rows);
        }
      }
    }
    const c = this.canvas;
    const img = this.img;
    if (!c || !img) return null;
    const norm = Math.max(4, this.max());
    const d = img.data;
    for (let i = 0; i < this.grid.length; i++) {
      const v = Math.min(1, this.grid[i] / norm);
      const [r, g, b, a] = ramp(v);
      d[i * 4] = r;
      d[i * 4 + 1] = g;
      d[i * 4 + 2] = b;
      d[i * 4 + 3] = a;
    }
    c.getContext("2d")!.putImageData(img, 0, 0);
    return c;
  }
}

/** 0..1 → RGBA: transparent → deep blue → cyan-blue → near white. */
export function ramp(v: number): [number, number, number, number] {
  if (v <= 0.02) return [0, 0, 0, 0];
  const t = Math.sqrt(v);
  const r = Math.round(40 + 200 * Math.max(0, t - 0.55) * 2.2);
  const g = Math.round(70 + 170 * t);
  const b = Math.round(160 + 95 * t);
  return [Math.min(255, r), Math.min(255, g), Math.min(255, b), Math.round(255 * Math.min(1, t * 1.15))];
}
