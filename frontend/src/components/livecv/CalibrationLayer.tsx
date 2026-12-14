import { useEffect, useId, useRef, useState } from "react";
import type { Point, Polygon } from "../../lib/contracts";
import { clampPoint, moveVertex } from "./calibration";

/**
 * Draggable seat-polygon vertices over the frame (SVG in frame coordinates). Each vertex is a
 * focusable control: arrow keys nudge it 1 px (Shift: 10 px).
 */
export function CalibrationLayer({
  width,
  height,
  polygons,
  onChange,
}: {
  width: number;
  height: number;
  polygons: Record<string, Polygon>;
  onChange(next: Record<string, Polygon>): void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<{ seat: string; i: number } | null>(null);
  const [active, setActive] = useState<string | null>(null);

  const toFrame = (clientX: number, clientY: number): Point => {
    const r = svgRef.current!.getBoundingClientRect();
    return clampPoint(
      [((clientX - r.left) / r.width) * width, ((clientY - r.top) / r.height) * height],
      width,
      height,
    );
  };
  const set = (seat: string, i: number, p: Point) =>
    onChange({ ...polygons, [seat]: moveVertex(polygons[seat], i, clampPoint(p, width, height)) });

  // Handle radius in frame px for ~7 CSS px.
  const [scale, setScale] = useState(1);
  useEffect(() => {
    const el = svgRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setScale(width / Math.max(1, el.getBoundingClientRect().width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [width]);
  const r = 7 * scale;

  return (
    <svg
      ref={svgRef}
      className="lcv-calib"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      role="group"
      aria-label="Seat zone editor"
      onPointerMove={(e) => {
        const d = drag.current;
        if (d) set(d.seat, d.i, toFrame(e.clientX, e.clientY));
      }}
      onPointerUp={() => (drag.current = null)}
      onPointerCancel={() => (drag.current = null)}
    >
      {Object.entries(polygons).map(([seat, poly]) => {
        const minX = Math.min(...poly.map((p) => p[0]));
        const minY = Math.min(...poly.map((p) => p[1]));
        return (
          <g key={seat} className={`lcv-calib-seat ${active === seat ? "is-active" : ""}`}>
            <polygon points={poly.map((p) => p.join(",")).join(" ")} style={{ strokeWidth: 1.5 * scale }} />
            <text x={minX + 8 * scale} y={minY + 18 * scale} style={{ fontSize: 12 * scale }}>
              {seat}
            </text>
            {poly.map(([x, y], i) => (
              <Vertex
                key={i}
                seat={seat}
                i={i}
                x={x}
                y={y}
                r={r}
                onFocus={() => setActive(seat)}
                onDown={(e) => {
                  (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                  drag.current = { seat, i };
                  setActive(seat);
                }}
                onNudge={(dx, dy) => set(seat, i, [x + dx, y + dy])}
              />
            ))}
          </g>
        );
      })}
    </svg>
  );
}

function Vertex({
  seat,
  i,
  x,
  y,
  r,
  onFocus,
  onDown,
  onNudge,
}: {
  seat: string;
  i: number;
  x: number;
  y: number;
  r: number;
  onFocus(): void;
  onDown(e: React.PointerEvent): void;
  onNudge(dx: number, dy: number): void;
}) {
  return (
    <circle
      className="lcv-vertex"
      cx={x}
      cy={y}
      r={r}
      tabIndex={0}
      role="button"
      aria-label={`${seat} vertex ${i + 1} at ${Math.round(x)}, ${Math.round(y)}. Arrow keys move it.`}
      onFocus={onFocus}
      onPointerDown={onDown}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 10 : 1;
        const d: Record<string, [number, number]> = {
          ArrowLeft: [-step, 0],
          ArrowRight: [step, 0],
          ArrowUp: [0, -step],
          ArrowDown: [0, step],
        };
        const m = d[e.key];
        if (m) {
          e.preventDefault();
          onNudge(m[0], m[1]);
        }
      }}
    />
  );
}

/** Shows generated YAML (read-only) with a copy button. Escape closes. */
export function YamlDialog({
  yaml,
  copied,
  onCopy,
  onClose,
}: {
  yaml: string;
  copied: string | null;
  onCopy(): void;
  onClose(): void;
}) {
  const titleId = useId();
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    ref.current?.focus();
    ref.current?.select();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal lcv-yaml-modal" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <header className="modal-head">
          <h2 id={titleId}>Seat zones YAML</h2>
          <button type="button" className="btn btn-icon" aria-label="Close dialog" onClick={onClose}>
            ✕
          </button>
        </header>
        <div className="modal-body">
          <p className="muted small">
            The browser does not write config. Paste this under the camera in{" "}
            <span className="mono">config/rides/&lt;ride&gt;.yaml</span>, then restart the backend to apply
            it.
          </p>
          <textarea
            ref={ref}
            className="lcv-yaml mono"
            readOnly
            value={yaml}
            rows={14}
            aria-label="Generated YAML"
          />
          <div className="char-count" aria-live="polite">
            {copied ?? ""}
          </div>
        </div>
        <footer className="modal-foot">
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
          <button type="button" className="btn btn-primary" onClick={onCopy}>
            Copy to clipboard
          </button>
        </footer>
      </div>
    </div>
  );
}
