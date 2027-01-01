/**
 * SVG rendering of SceneRender (simulator mode). Top-down view from the virtual
 * overhead camera (1280x720). Everything drawn here comes from the snapshot:
 * scene geometry/state from `snapshot.scene`, tints from SeatView/StationCheck
 * statuses, article boxes from `snapshot.articles` tracks.
 */
import type { KeyboardEvent } from "react";
import { articleMarkers } from "../lib/articleMarkers";
import type {
  BBox,
  CheckStatus,
  LooseArticleTrack,
  Polygon,
  SceneArticle,
  SceneGate,
  ScenePerson,
  SceneRider,
  SceneZone,
  StationSnapshot,
} from "../lib/contracts";
import type { HighlightSet } from "../lib/highlight";
import { parseSeatId } from "../lib/contracts";
import {
  ARTICLE_STATUS_META,
  CHECK_STATUS_META,
  articleClassLabel,
  articleWhere,
  isInTransit,
  type Tone,
} from "../lib/status";
import type { Selection } from "../lib/store";
import { Icon } from "./Icon";
import { emptySeatWarnOnly } from "./SeatGrid";
import { checksForSeat } from "../lib/format";

const pts = (p: Polygon) => p.map(([x, y]) => `${x},${y}`).join(" ");
const bounds = (p: Polygon) => {
  const xs = p.map((q) => q[0]);
  const ys = p.map((q) => q[1]);
  return { x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) };
};

const PALETTE = ["#5b7fa6", "#8a6fae", "#4f9a8b", "#b0805a", "#7d8a4f", "#a65b6b", "#5f8fb8", "#9a7a3c"];

const STATUS_FILL: Record<CheckStatus, string> = {
  PASS: "url(#pat-pass)",
  WARN: "url(#pat-warn)",
  HOLD: "url(#pat-hold)",
  UNKNOWN: "url(#pat-unknown)",
  NOT_APPLICABLE: "transparent",
  FAULT: "url(#pat-fault)",
};

function onActivate(fn: () => void) {
  return (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fn();
    }
  };
}

function Patterns() {
  return (
    <defs>
      <pattern id="pat-pass" width="10" height="10" patternUnits="userSpaceOnUse">
        <rect width="10" height="10" fill="var(--ok)" opacity="0.16" />
      </pattern>
      <pattern
        id="pat-warn"
        width="12"
        height="12"
        patternUnits="userSpaceOnUse"
        patternTransform="rotate(45)"
      >
        <rect width="12" height="12" fill="var(--warn)" opacity="0.1" />
        <rect width="4" height="12" fill="var(--warn)" opacity="0.35" />
      </pattern>
      <pattern id="pat-hold" width="10" height="10" patternUnits="userSpaceOnUse">
        <rect width="10" height="10" fill="var(--crit)" opacity="0.22" />
        <path d="M0 0L10 10M10 0L0 10" stroke="var(--crit)" strokeWidth="1.6" opacity="0.65" />
      </pattern>
      <pattern id="pat-unknown" width="10" height="10" patternUnits="userSpaceOnUse">
        <rect width="10" height="10" fill="var(--muted)" opacity="0.12" />
        <circle cx="5" cy="5" r="1.6" fill="var(--muted-fg)" opacity="0.8" />
      </pattern>
      <pattern
        id="pat-fault"
        width="16"
        height="16"
        patternUnits="userSpaceOnUse"
        patternTransform="rotate(-45)"
      >
        <rect width="16" height="16" fill="var(--crit)" opacity="0.18" />
        <rect width="8" height="16" fill="#000" opacity="0.35" />
      </pattern>
      <pattern
        id="pat-restricted"
        width="18"
        height="18"
        patternUnits="userSpaceOnUse"
        patternTransform="rotate(45)"
      >
        <rect width="18" height="18" fill="#2a1416" />
        <rect width="6" height="18" fill="#7a2a2e" opacity="0.8" />
      </pattern>
      <pattern id="pat-occluder" width="8" height="8" patternUnits="userSpaceOnUse">
        <rect width="8" height="8" fill="#22272e" />
        <path d="M0 8L8 0" stroke="#4a525d" strokeWidth="1.2" />
      </pattern>
      <pattern
        id="pat-frozen"
        width="24"
        height="24"
        patternUnits="userSpaceOnUse"
        patternTransform="rotate(-30)"
      >
        <rect width="24" height="24" fill="#8fb3e0" opacity="0.08" />
        <rect width="3" height="24" fill="#8fb3e0" opacity="0.18" />
      </pattern>
    </defs>
  );
}

function Zone({ z, hl, tone }: { z: SceneZone; hl: boolean; tone: Tone | null }) {
  const b = bounds(z.polygon);
  const label = z.name.toUpperCase();
  let fill = "#171b21";
  if (z.zone_type === "TRAIN") fill = "#0e1114";
  if (z.zone_type === "STORAGE_BIN") fill = "#1a2028";
  if (z.zone_type === "OPERATOR_STATION") fill = "#16202e";
  if (z.zone_type === "RESTRICTED") fill = "url(#pat-restricted)";
  return (
    <g className={`zone zone-${z.zone_type}`} data-zone={z.zone_id}>
      <polygon
        points={pts(z.polygon)}
        fill={fill}
        className={tone ? `zone-outline tone-stroke-${tone}` : "zone-outline"}
      />
      {z.zone_type === "STORAGE_BIN" &&
        Array.from({ length: Math.floor((b.x2 - b.x1) / 106) }, (_, i) => (
          <rect
            key={i}
            x={b.x1 + 8 + i * 106}
            y={b.y1 + 8}
            width={94}
            height={b.y2 - b.y1 - 16}
            rx={4}
            className="bin"
          />
        ))}
      {z.zone_type === "PLATFORM" && (
        <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={5} fill="#a68a1d" opacity="0.7" />
      )}
      {z.zone_type === "RESTRICTED" ? (
        <text
          className="zone-label zone-label-restricted"
          transform={`translate(${(b.x1 + b.x2) / 2 + 6} ${(b.y1 + b.y2) / 2}) rotate(-90)`}
          textAnchor="middle"
        >
          RESTRICTED · DISPATCH ENVELOPE
        </text>
      ) : z.zone_type === "OPERATOR_STATION" ? (
        <text className="zone-label" x={(b.x1 + b.x2) / 2} y={b.y1 + 20} textAnchor="middle">
          OPERATOR
        </text>
      ) : z.zone_type !== "TRAIN" ? (
        <text
          className="zone-label"
          x={b.x1 + 12}
          y={z.zone_type === "PLATFORM" || z.zone_type === "EXIT_PATH" ? b.y2 - 10 : b.y1 + 22}
        >
          {z.zone_type === "STORAGE_BIN" ? "" : label}
        </text>
      ) : null}
      {z.zone_type === "STORAGE_BIN" && (
        <text className="zone-label zone-label-bins" x={b.x2 - 12} y={b.y2 - 8} textAnchor="end">
          APPROVED STORAGE BINS
        </text>
      )}
      {hl && <polygon points={pts(z.polygon)} className="hl-ring" />}
    </g>
  );
}

function Gate({
  g,
  status,
  hl,
  onSelect,
}: {
  g: SceneGate;
  status: CheckStatus | null;
  hl: boolean;
  onSelect: () => void;
}) {
  const b = bounds(g.polygon);
  const w = b.x2 - b.x1;
  const h = b.y2 - b.y1;
  const tone = status ? CHECK_STATUS_META[status].tone : "muted";
  const cy = (b.y1 + b.y2) / 2;
  return (
    <g
      className={`gate gate-${g.state} tone-${tone}`}
      role="button"
      tabIndex={-1}
      aria-label={`Gate ${g.gate_id}: ${g.state}${status ? `, check ${status}` : ""}`}
      onClick={onSelect}
      onKeyDown={onActivate(onSelect)}
    >
      <rect x={b.x1 - 6} y={b.y1 - 6} width={w + 12} height={h + 30} fill="transparent" />
      {/* posts */}
      <rect x={b.x1 - 5} y={b.y1 - 2} width={5} height={h + 4} className="gate-post" />
      <rect x={b.x2} y={b.y1 - 2} width={5} height={h + 4} className="gate-post" />
      {g.state === "CLOSED" && <rect x={b.x1} y={cy - 4} width={w} height={8} rx={2} className="gate-bar" />}
      {g.state === "CLOSING" && (
        <>
          <rect x={b.x1} y={cy - 4} width={w * 0.38} height={8} rx={2} className="gate-bar" />
          <rect x={b.x2 - w * 0.38} y={cy - 4} width={w * 0.38} height={8} rx={2} className="gate-bar" />
        </>
      )}
      {g.state === "OPEN" && (
        <>
          <line x1={b.x1} y1={cy} x2={b.x1 + 14} y2={cy + 26} className="gate-leaf" />
          <line x1={b.x2} y1={cy} x2={b.x2 - 14} y2={cy + 26} className="gate-leaf" />
        </>
      )}
      {g.state === "OBSTRUCTED" && (
        <>
          <rect x={b.x1} y={cy - 4} width={w * 0.42} height={8} rx={2} className="gate-bar" />
          <rect x={b.x2 - w * 0.42} y={cy - 4} width={w * 0.42} height={8} rx={2} className="gate-bar" />
          <path
            d={`M${b.x1 + w / 2 - 8} ${cy - 8}l16 16M${b.x1 + w / 2 + 8} ${cy - 8}l-16 16`}
            className="gate-x"
          />
        </>
      )}
      {g.state === "UNKNOWN" && (
        <rect x={b.x1} y={cy - 4} width={w} height={8} rx={2} className="gate-bar gate-unknown" />
      )}
      <text x={b.x1 + w / 2} y={b.y2 + 20} textAnchor="middle" className="gate-label">
        {g.gate_id}
        {g.state !== "CLOSED" ? ` ${g.state}` : ""}
      </text>
      {hl && <rect x={b.x1 - 10} y={b.y1 - 8} width={w + 20} height={h + 16} rx={4} className="hl-ring" />}
    </g>
  );
}

function Rider({ r, poly, offset }: { r: SceneRider; poly: Polygon; offset: number }) {
  const sb = bounds(poly);
  const b: BBox = r.bbox ?? {
    x1: sb.x1 + 28 + offset,
    y1: sb.y1 + 8,
    x2: sb.x1 + 102 + offset,
    y2: sb.y2 - 8,
  };
  const cx = (b.x1 + b.x2) / 2 - 6;
  const cy = (b.y1 + b.y2) / 2;
  const color = PALETTE[r.palette % PALETTE.length];
  const isS1 = r.seat_id.endsWith("S1");
  const outward = isS1 ? -1 : 1; // S1 is on the exit side (up), S2 on the platform side (down)
  let headX = cx + 16;
  let headY = cy;
  let bodyRx = 20;
  let bodyRy = 24;
  let tag: string | null = null;
  switch (r.posture) {
    case "SLUMPED":
      headX = cx + 24;
      headY = cy + 6 * outward;
      bodyRx = 18;
      tag = "SLUMPED";
      break;
    case "LEANING_OUT":
      headX = cx + 10;
      headY = cy + 34 * outward;
      tag = "LEANING OUT";
      break;
    case "STANDING":
      bodyRx = 24;
      bodyRy = 28;
      tag = "STANDING";
      break;
    case "ARMS_RAISED":
      tag = "ARMS RAISED";
      break;
    case "MISSING":
      tag = "NOT VISIBLE";
      break;
    case "UNKNOWN":
      tag = r.occupied ? "POSTURE ?" : null;
      break;
  }
  if (!r.occupied) return null;
  if (r.posture === "MISSING") {
    return (
      <g className="rider rider-missing">
        <ellipse cx={cx} cy={cy} rx={20} ry={24} className="rider-ghost" />
        <text x={cx} y={cy + 5} textAnchor="middle" className="rider-q">
          ?
        </text>
      </g>
    );
  }
  return (
    <g className={`rider posture-${r.posture}`}>
      {r.posture === "STANDING" && <circle cx={cx + 4} cy={cy} r={36} className="rider-standing-ring" />}
      {r.posture === "ARMS_RAISED" && (
        <g className="rider-arms">
          <line x1={cx + 4} y1={cy - 16} x2={cx + 30} y2={cy - 30} />
          <line x1={cx + 4} y1={cy + 16} x2={cx + 30} y2={cy + 30} />
          <circle cx={cx + 31} cy={cy - 31} r={4} />
          <circle cx={cx + 31} cy={cy + 31} r={4} />
        </g>
      )}
      {r.posture === "LEANING_OUT" && (
        <line x1={cx + 4} y1={cy} x2={headX} y2={headY} className="rider-neck" stroke={color} />
      )}
      <ellipse cx={cx} cy={cy} rx={bodyRx} ry={bodyRy} fill={color} className="rider-body" />
      <circle cx={headX} cy={headY} r={11} className="rider-head" />
      {/* belt */}
      {r.belt === "BUCKLED" && (
        <line x1={cx - 12} y1={cy - 18} x2={cx + 10} y2={cy + 18} className="belt belt-buckled" />
      )}
      {r.belt === "UNBUCKLED" && (
        <>
          <line x1={cx - 12} y1={cy - 18} x2={cx - 6} y2={cy - 4} className="belt belt-unbuckled" />
          <line x1={cx + 6} y1={cy + 10} x2={cx + 16} y2={cy + 26} className="belt belt-unbuckled" />
        </>
      )}
      {tag && (
        <g className="posture-tag">
          <rect x={cx - 34} y={sb.y1 + 22} width={68} height={14} rx={2} />
          <text x={cx} y={sb.y1 + 32.5} textAnchor="middle">
            {tag}
          </text>
        </g>
      )}
    </g>
  );
}

function Restraint({ r, poly, offset }: { r: SceneRider; poly: Polygon; offset: number }) {
  const b = bounds(poly);
  const top = b.y1 + 10;
  const h = b.y2 - b.y1 - 20;
  const base = b.x1 + offset;
  const x = r.restraint === "OPEN" ? base + 118 : r.restraint === "PARTIAL" ? base + 108 : base + 96;
  if (r.restraint === "UNKNOWN") {
    return (
      <g className="restraint restraint-UNKNOWN">
        <rect x={base + 98} y={top} width={8} height={h} rx={2} />
        <text x={base + 102} y={top + h / 2 + 4} textAnchor="middle">
          ?
        </text>
      </g>
    );
  }
  return (
    <g className={`restraint restraint-${r.restraint}`}>
      <rect x={x} y={top} width={8} height={h} rx={2} />
      {r.restraint === "LOCKED" && (
        <g transform={`translate(${x - 3} ${top - 1})`} className="lock-glyph">
          <rect x={0} y={5} width={14} height={10} rx={1.5} />
          <path d="M3 5V3a4 4 0 0 1 8 0v2" />
        </g>
      )}
      {(r.restraint === "OPEN" || r.restraint === "PARTIAL") && (
        <text x={x + 4} y={top - 3} textAnchor="middle" className="restraint-tag">
          {r.restraint === "OPEN" ? "OPEN" : "PART"}
        </text>
      )}
    </g>
  );
}

function ArticleGlyph({ a }: { a: SceneArticle }) {
  const cx = (a.bbox.x1 + a.bbox.x2) / 2;
  const cy = (a.bbox.y1 + a.bbox.y2) / 2;
  const w = Math.max(8, a.bbox.x2 - a.bbox.x1);
  const h = Math.max(8, a.bbox.y2 - a.bbox.y1);
  let shape;
  switch (a.article_class) {
    case "PHONE":
      shape = <rect x={cx - w / 2 + 2} y={cy - h / 2 + 2} width={w - 4} height={h - 4} rx={3} />;
      break;
    case "HAT":
      shape = (
        <>
          <ellipse cx={cx} cy={cy} rx={w / 2} ry={h / 2} />
          <circle cx={cx} cy={cy} r={Math.min(w, h) / 4} className="glyph-inner" />
        </>
      );
      break;
    case "BAG":
      shape = (
        <>
          <rect x={cx - w / 2 + 2} y={cy - h / 2 + 6} width={w - 4} height={h - 8} rx={3} />
          <path
            d={`M${cx - w / 5} ${cy - h / 2 + 6}v-3a${w / 5} ${w / 5} 0 0 1 ${(2 * w) / 5} 0v3`}
            className="glyph-inner"
          />
        </>
      );
      break;
    case "BOTTLE":
      shape = <rect x={cx - w / 4} y={cy - h / 2} width={w / 2} height={h} rx={w / 4} />;
      break;
    case "SUNGLASSES":
      shape = (
        <>
          <circle cx={cx - w / 4} cy={cy} r={h / 2} />
          <circle cx={cx + w / 4} cy={cy} r={h / 2} />
        </>
      );
      break;
    default:
      shape = (
        <path d={`M${cx} ${cy - h / 2}L${cx + w / 2} ${cy}L${cx} ${cy + h / 2}L${cx - w / 2} ${cy}Z`} />
      );
  }
  return <g className={`article-glyph ${a.secured ? "secured" : "unsecured"}`}>{shape}</g>;
}

/** Which seat row (1 = exit side, 2 = platform side) an article sits in, if any. */
function articleSeatRow(t: LooseArticleTrack, seatPolys: Record<string, Polygon>): 1 | 2 | null {
  const b = t.bbox!;
  const cx = (b.x1 + b.x2) / 2;
  const cy = (b.y1 + b.y2) / 2;
  let seat = t.seat_id;
  if (!seat) {
    for (const [id, p] of Object.entries(seatPolys)) {
      const sb = bounds(p);
      if (cy >= sb.y1 && cy <= sb.y2 && cx >= sb.x1 - 200 && cx <= sb.x2 + 200) {
        seat = id;
        break;
      }
    }
  }
  const parsed = seat ? parseSeatId(seat) : null;
  if (!parsed) return null;
  return parsed[2] === 1 ? 1 : 2;
}

function ArticleBox({
  t,
  hl,
  pulse,
  seatPolys,
  onSelect,
}: {
  t: LooseArticleTrack;
  hl: boolean;
  pulse: boolean;
  seatPolys: Record<string, Polygon>;
  onSelect: () => void;
}) {
  if (!t.bbox) return null;
  const meta = ARTICLE_STATUS_META[t.status];
  const b = t.bbox;
  const transit = isInTransit(t);
  const label = `${articleClassLabel(t.article_class)}${transit ? " · in transit" : ""} ${t.confidence.toFixed(2)}`;
  const fs = 19;
  const lh = 25;
  const lw = Math.max(70, label.length * fs * 0.56 + 14);
  // Labels sit outside the train (exit platform above row 1, load platform below row 2)
  // so they never cover seat ids or riders; a leader line joins label and box.
  const row = articleSeatRow(t, seatPolys);
  let ly: number;
  if (row === 1) ly = 224;
  else if (row === 2) ly = 524;
  else ly = b.y1 > 140 ? b.y1 - lh - 12 : b.y2 + 12;
  const lx = Math.max(92, b.x1 - 3);
  const cx = (b.x1 + b.x2) / 2;
  const leader = row !== null;
  return (
    <g
      className={`article-box tone-${meta.tone} status-${t.status} ${transit ? "is-transit" : ""}`}
      role="button"
      tabIndex={-1}
      aria-label={`Article ${t.track_id}: ${articleClassLabel(t.article_class)} ${articleWhere(t)}, ${meta.label}, confidence ${t.confidence.toFixed(2)}`}
      onClick={onSelect}
      onKeyDown={onActivate(onSelect)}
    >
      <rect x={b.x1 - 3} y={b.y1 - 3} width={b.x2 - b.x1 + 6} height={b.y2 - b.y1 + 6} className="abox" />
      {leader && (
        <line
          x1={cx}
          y1={row === 1 ? ly + lh : ly}
          x2={cx}
          y2={row === 1 ? b.y1 - 3 : b.y2 + 3}
          className="abox-leader"
        />
      )}
      <rect x={lx} y={ly} width={lw} height={lh} rx={2} className="abox-tag" />
      <text x={lx + 7} y={ly + lh - 6} className="abox-text" style={{ fontSize: fs }}>
        {label}
      </text>
      {hl && (
        <rect
          x={b.x1 - 8}
          y={b.y1 - 8}
          width={b.x2 - b.x1 + 16}
          height={b.y2 - b.y1 + 16}
          className="hl-ring"
        />
      )}
      {pulse && (
        <rect
          x={b.x1 - 12}
          y={b.y1 - 12}
          width={b.x2 - b.x1 + 24}
          height={b.y2 - b.y1 + 24}
          className="pulse-ring"
        />
      )}
    </g>
  );
}

function Person({ p, hl, onSelect }: { p: ScenePerson; hl: boolean; onSelect: () => void }) {
  const cx = (p.bbox.x1 + p.bbox.x2) / 2;
  const cy = (p.bbox.y1 + p.bbox.y2) / 2;
  const r = Math.max(14, Math.min(24, (p.bbox.x2 - p.bbox.x1) / 2));
  const role = p.role === "OPERATOR" ? "OP" : p.role === "GUEST" ? "G" : "?";
  return (
    <g
      className={`person role-${p.role}`}
      role="button"
      tabIndex={-1}
      aria-label={`${p.role} ${p.track_id}${p.gesture === "VISUAL_CHECK" ? ", visual check gesture" : ""}`}
      onClick={onSelect}
      onKeyDown={onActivate(onSelect)}
    >
      <circle cx={cx} cy={cy} r={r} className="person-body" />
      <text x={cx} y={cy + 5} textAnchor="middle" className="person-label">
        {role}
      </text>
      {p.gesture === "VISUAL_CHECK" && (
        <g className="gesture">
          <circle cx={cx + r * 0.8} cy={cy - r * 0.8} r={9} />
          <path d={`M${cx + r * 0.8 - 4.5} ${cy - r * 0.8}l3 3 6-6`} />
          <text x={cx} y={cy + r + 14} textAnchor="middle" className="gesture-label">
            VISUAL CHECK
          </text>
        </g>
      )}
      {hl && <circle cx={cx} cy={cy} r={r + 7} className="hl-ring" />}
    </g>
  );
}

export interface SimSceneProps {
  snapshot: StationSnapshot;
  highlight: HighlightSet;
  /** Elements to pulse briefly after a new HOLD (presentation only). */
  pulse?: HighlightSet | null;
  onSelect(sel: Selection): void;
}

export function SimScene({ snapshot, highlight, pulse, onSelect }: SimSceneProps) {
  const scene = snapshot.scene!;
  const seatById = new Map(snapshot.seats.map((s) => [s.seat_id, s]));
  const checkById = new Map(snapshot.checks.map((c) => [c.check_id, c]));
  const off = scene.train_offset_x;
  const zoneTone = (z: SceneZone): Tone | null => {
    if (z.zone_type === "RESTRICTED") {
      const c = checkById.get("station.restricted_zone");
      return c ? CHECK_STATUS_META[c.status].tone : null;
    }
    return null;
  };
  const carIds = [
    ...new Set(Object.keys(scene.seat_polygons).map((id) => Number(id.slice(1).split("-")[0]))),
  ].sort();
  const seatBounds = Object.fromEntries(
    Object.entries(scene.seat_polygons).map(([id, p]) => [id, bounds(p)]),
  );
  const cars = carIds.map((c) => {
    const bs = Object.entries(seatBounds)
      .filter(([id]) => id.startsWith(`C${c}-`))
      .map(([, b]) => b);
    return {
      car: c,
      x1: Math.min(...bs.map((b) => b.x1)) - 14 + off,
      x2: Math.max(...bs.map((b) => b.x2)) + 14 + off,
      y1: Math.min(...bs.map((b) => b.y1)) - 12,
      y2: Math.max(...bs.map((b) => b.y2)) + 12,
    };
  });
  const trackY1 = cars.length ? cars[0].y1 - 4 : 270;
  const trackY2 = cars.length ? cars[0].y2 + 4 : 462;

  return (
    <svg
      className="sim-scene"
      viewBox={`88 96 ${scene.width - 88} ${scene.height - 96}`}
      preserveAspectRatio="xMidYMid meet"
      role="group"
      aria-label="Simulated overhead station view"
    >
      <Patterns />
      <rect x={0} y={0} width={scene.width} height={scene.height} fill="#0b0d10" />
      {scene.zones.map((z) => (
        <Zone key={z.zone_id} z={z} hl={highlight.zones.has(z.zone_id)} tone={zoneTone(z)} />
      ))}
      {/* track rails */}
      <g className="rails">
        <line x1={100} y1={trackY1} x2={scene.width - 8} y2={trackY1} />
        <line x1={100} y1={trackY2} x2={scene.width - 8} y2={trackY2} />
      </g>

      {/* train */}
      {scene.train_visible && (
        <g className="train">
          {cars.map((c, i) => (
            <g key={c.car}>
              {i > 0 && (
                <rect
                  x={cars[i - 1].x2}
                  y={(c.y1 + c.y2) / 2 - 5}
                  width={c.x1 - cars[i - 1].x2}
                  height={10}
                  className="coupler"
                />
              )}
              <rect x={c.x1} y={c.y1} width={c.x2 - c.x1} height={c.y2 - c.y1} rx={14} className="car-body" />
              <text x={c.x1 + 14} y={c.y1 - 6} className="car-label">
                CAR {c.car}
              </text>
              {i === cars.length - 1 && (
                <path
                  d={`M${c.x2} ${c.y1 + 20}l18 ${(c.y2 - c.y1) / 2 - 20}l-18 ${(c.y2 - c.y1) / 2 - 20}`}
                  className="car-nose"
                />
              )}
            </g>
          ))}
          {Object.entries(scene.seat_polygons).map(([id, p]) => {
            const b = bounds(p);
            return (
              <rect
                key={id}
                x={b.x1 + 4 + off}
                y={b.y1 + 4}
                width={b.x2 - b.x1 - 8}
                height={b.y2 - b.y1 - 8}
                rx={8}
                className="seat-cushion"
              />
            );
          })}
          {highlight.train &&
            cars.map((c) => (
              <rect
                key={c.car}
                x={c.x1 - 5}
                y={c.y1 - 5}
                width={c.x2 - c.x1 + 10}
                height={c.y2 - c.y1 + 10}
                rx={16}
                className="hl-ring"
              />
            ))}
        </g>
      )}

      {/* seat regions (camera calibration) tinted by SeatView.status */}
      {Object.entries(scene.seat_polygons).map(([id, p]) => {
        const s = seatById.get(id);
        const status = s?.status ?? "UNKNOWN";
        const meta = CHECK_STATUS_META[status];
        const select = () => onSelect({ kind: "seat", id });
        return (
          <g
            key={id}
            className={`seat-region tone-${meta.tone} ${scene.train_visible ? "" : "is-quiet"}`}
            role="button"
            tabIndex={-1}
            aria-label={`Seat ${id}: ${meta.label}${s ? ` — ${s.summary}` : ""}`}
            onClick={select}
            onKeyDown={onActivate(select)}
          >
            <polygon points={pts(p)} fill={STATUS_FILL[status]} className="seat-poly" />
          </g>
        );
      })}

      {/* riders + restraints */}
      {scene.train_visible &&
        scene.riders.map((r) => {
          const p = scene.seat_polygons[r.seat_id];
          if (!p) return null;
          return (
            <g key={r.seat_id} pointerEvents="none">
              <Rider r={r} poly={p} offset={off} />
              <Restraint r={r} poly={p} offset={off} />
            </g>
          );
        })}

      {/* seat labels (on top of riders): id + status icon; non-pass seats get a status word */}
      {Object.entries(scene.seat_polygons).map(([id, p]) => {
        const s = seatById.get(id);
        const status = s?.status ?? "UNKNOWN";
        const meta = CHECK_STATUS_META[status];
        const b = bounds(p);
        const w = b.x2 - b.x1;
        // No train in the station (on circuit): keep the empty berth calm — ids only.
        // Empty seat with only a non-blocking warning (e.g. open restraint): no flag (matches the strip).
        const quietEmpty = !!s && emptySeatWarnOnly(s, checksForSeat(snapshot, s));
        const flag = scene.train_visible && !quietEmpty && status !== "PASS" && status !== "NOT_APPLICABLE";
        const fw = meta.label.length * 11 + 38;
        return (
          <g key={id} className={`seat-badge tone-${meta.tone}`} pointerEvents="none">
            <text x={b.x1 + 8} y={b.y1 + 17} className="seat-badge-id">
              {id}
            </text>
            {!flag && status === "PASS" && (
              <Icon name="check" size={15} x={b.x2 - 21} y={b.y1 + 5} strokeWidth={3} className="seat-badge-ok" />
            )}
            {flag && (
              <g className="seat-flag">
                <rect x={b.x1 + (w - fw) / 2} y={b.y2 - 33} width={fw} height={28} rx={14} />
                <Icon
                  name={meta.icon}
                  size={17}
                  x={b.x1 + (w - fw) / 2 + 9}
                  y={b.y2 - 28.5}
                  strokeWidth={2.8}
                />
                <text x={b.x1 + (w - fw) / 2 + 30} y={b.y2 - 13.5}>
                  {meta.label}
                </text>
              </g>
            )}
          </g>
        );
      })}
      {Object.entries(scene.seat_polygons).map(([id, p]) =>
        highlight.seats.has(id) ? (
          <polygon key={id} points={pts(p)} className="hl-ring" pointerEvents="none" />
        ) : null,
      )}
      {pulse &&
        Object.entries(scene.seat_polygons).map(([id, p]) => {
          if (!pulse.seats.has(id)) return null;
          const b = bounds(p);
          return (
            <rect
              key={`pulse-${id}`}
              x={b.x1 - 9}
              y={b.y1 - 9}
              width={b.x2 - b.x1 + 18}
              height={b.y2 - b.y1 + 18}
              rx={8}
              className="pulse-ring"
              data-testid={`scene-pulse-${id}`}
              pointerEvents="none"
            />
          );
        })}
      {pulse &&
        scene.gates.map((g) => {
          if (!pulse.gates.has(g.gate_id)) return null;
          const b = bounds(g.polygon);
          return (
            <rect
              key={`pulse-${g.gate_id}`}
              x={b.x1 - 12}
              y={b.y1 - 12}
              width={b.x2 - b.x1 + 24}
              height={b.y2 - b.y1 + 24}
              rx={6}
              className="pulse-ring"
              pointerEvents="none"
            />
          );
        })}

      {/* gates */}
      {scene.gates.map((g) => (
        <Gate
          key={g.gate_id}
          g={g}
          status={checkById.get(`station.gate.${g.gate_id}`)?.status ?? null}
          hl={highlight.gates.has(g.gate_id)}
          onSelect={() => onSelect({ kind: "gate", id: g.gate_id, checkId: `station.gate.${g.gate_id}` })}
        />
      ))}

      {/* scene articles (ground-truth glyphs) */}
      {scene.articles.map((a) => (
        <ArticleGlyph key={a.object_id} a={a} />
      ))}

      {/* persons */}
      {scene.persons.map((p) => (
        <Person
          key={p.track_id}
          p={p}
          hl={highlight.persons.has(p.track_id)}
          onSelect={() =>
            onSelect(
              p.role === "OPERATOR"
                ? { kind: "operator", id: p.track_id, checkId: "operator.visual_check" }
                : { kind: "check", id: "station.restricted_zone" },
            )
          }
        />
      ))}

      {/* tracked articles (evaluated), one marker per physical object */}
      {articleMarkers(snapshot).map(({ track: t, trackIds }) => (
        <ArticleBox
          key={trackIds[0]}
          t={t}
          hl={trackIds.some((id) => highlight.articles.has(id))}
          pulse={!!pulse && trackIds.some((id) => pulse.articles.has(id))}
          seatPolys={scene.seat_polygons}
          onSelect={() => onSelect({ kind: "article", id: t.track_id })}
        />
      ))}

      {/* occluders */}
      {scene.occluders.map((o, i) => (
        <g key={i} className="occluder">
          <rect x={o.x1} y={o.y1} width={o.x2 - o.x1} height={o.y2 - o.y1} fill="url(#pat-occluder)" />
          <text x={(o.x1 + o.x2) / 2} y={(o.y1 + o.y2) / 2 + 4} textAnchor="middle">
            OCCLUDED
          </text>
        </g>
      ))}

      {/* lighting */}
      {scene.lighting < 0.999 && (
        <rect
          x={0}
          y={0}
          width={scene.width}
          height={scene.height}
          fill="#000"
          opacity={Math.min(0.8, (1 - scene.lighting) * 0.85)}
          pointerEvents="none"
        />
      )}

      {/* frozen camera */}
      {scene.camera_frozen && (
        <g className="frozen" pointerEvents="none">
          <rect x={88} y={96} width={scene.width} height={scene.height} fill="url(#pat-frozen)" />
          <rect x={scene.width / 2 - 250} y={160} width={500} height={64} rx={4} className="frozen-box" />
          <text x={scene.width / 2} y={190} textAnchor="middle" className="frozen-title">
            CAMERA FROZEN
          </text>
          <text x={scene.width / 2} y={213} textAnchor="middle" className="frozen-sub">
            Last received frame — not a live view
          </text>
        </g>
      )}

      {highlight.camera && (
        <rect
          x={92}
          y={100}
          width={scene.width - 96}
          height={scene.height - 104}
          className="hl-ring"
          pointerEvents="none"
        />
      )}
    </svg>
  );
}
