import type { SeatView, StationCheck, StationSnapshot } from "./contracts";
import { parseSeatId } from "./contracts";

const pad = (n: number, w = 2) => String(Math.floor(n)).padStart(w, "0");

/** Timestamps are float seconds: epoch (wall) or run clock. */
export function formatTime(t: number | null | undefined, withTenths = true): string {
  if (t == null || !Number.isFinite(t)) return "—";
  if (t > 1e9) {
    const d = new Date(t * 1000);
    const base = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
    return withTenths ? `${base}.${Math.floor(d.getMilliseconds() / 100)}` : base;
  }
  return `T+${t.toFixed(withTenths ? 1 : 0)}s`;
}

export function formatClock(d: Date): string {
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function formatConf(c: number | null | undefined): string {
  if (c == null || !Number.isFinite(c)) return "—";
  return c.toFixed(2);
}

export function formatMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return "—";
  if (ms >= 10_000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.round(ms)} ms`;
}

export function shortHash(h: string | null | undefined, n = 8): string {
  if (!h) return "—";
  return h.length > n ? h.slice(0, n) : h;
}

// ---------------------------------------------------------------- seats

export interface RowGroup {
  row: number;
  seats: SeatView[];
}
export interface CarGroup {
  car: number;
  rows: RowGroup[];
}

/** Group seats Car → Row → Seat, ordered numerically. */
export function groupSeats(seats: SeatView[]): CarGroup[] {
  const cars = new Map<number, Map<number, SeatView[]>>();
  for (const s of seats) {
    const parsed = parseSeatId(s.seat_id);
    const car = s.car ?? parsed?.[0] ?? 0;
    const row = s.row ?? parsed?.[1] ?? 0;
    if (!cars.has(car)) cars.set(car, new Map());
    const rows = cars.get(car)!;
    if (!rows.has(row)) rows.set(row, []);
    rows.get(row)!.push(s);
  }
  return [...cars.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([car, rows]) => ({
      car,
      rows: [...rows.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([row, list]) => ({ row, seats: [...list].sort((a, b) => a.seat - b.seat) })),
    }));
}

export function checksForSeat(snap: StationSnapshot, seat: SeatView): StationCheck[] {
  const ids = new Set(seat.check_ids);
  const prefix = `seat.${seat.seat_id}.`;
  return snap.checks.filter((c) => ids.has(c.check_id) || c.check_id.startsWith(prefix));
}

/** Verification progress for a seat: the least-progressed verifying check, or null. */
export function seatVerifying(checks: StationCheck[]): { k: number; n: number } | null {
  let best: { k: number; n: number } | null = null;
  for (const c of checks) {
    if (c.stability?.verifying && c.stability.required > 0) {
      const p = { k: c.stability.consecutive_pass, n: c.stability.required };
      if (!best || p.k / p.n < best.k / best.n) best = p;
    }
  }
  return best;
}

export function checkKind(c: StationCheck): string {
  return c.kind;
}

/** Order of the station check panel. */
export function stationPanelChecks(snap: StationSnapshot): StationCheck[] {
  const order = (c: StationCheck): number => {
    if (c.kind === "gate") return 0;
    if (c.kind === "restricted_zone") return 1;
    if (c.kind === "platform_objects") return 2;
    if (c.kind === "train_alignment") return 3;
    if (c.kind === "operator") return 4;
    if (c.kind === "camera_freshness") return 5;
    if (c.kind === "camera_quality") return 6;
    if (c.kind === "model_health") return 7;
    return 8;
  };
  return snap.checks
    .filter((c) => c.scope !== "SEAT")
    .sort((a, b) => order(a) - order(b) || a.check_id.localeCompare(b.check_id, undefined, { numeric: true }));
}
