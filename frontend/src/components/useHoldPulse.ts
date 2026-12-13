/**
 * Presentation-only "new HOLD" cue. When the backend's rank-1 blocking reason changes
 * while the decision is HOLD (live feed only), returns the elements to pulse for ~2 s.
 * Nothing here decides safety state — it only reacts to what the snapshot reports.
 */
import { useEffect, useRef, useState } from "react";
import type { BlockingReason, StationSnapshot } from "../lib/contracts";
import { computeHighlight, selectionForReason, type HighlightSet } from "../lib/highlight";

export const PULSE_MS = 2000;

export function topHoldReason(s: StationSnapshot | null): BlockingReason | null {
  if (!s || s.decision !== "HOLD" || s.blocking_reasons.length === 0) return null;
  return [...s.blocking_reasons].sort((a, b) => a.rank - b.rank)[0];
}

/** Key that changes on a new HOLD (empty → HOLD, or a new rank-1 reason). */
export function holdKey(s: StationSnapshot | null): string | null {
  const r = topHoldReason(s);
  return r && s ? `${s.run_id}|${r.check_id}|${r.highlight.ids.join(",")}` : null;
}

/**
 * Calls `onNewHold` once per new HOLD on the live feed. The first snapshot seen does
 * not count (opening the page on an existing HOLD is not a "new" hold).
 */
export function useNewHold(
  snapshot: StationSnapshot | null,
  live: boolean,
  onNewHold: (r: BlockingReason) => void,
) {
  const prev = useRef<string | null | undefined>(undefined);
  const cb = useRef(onNewHold);
  useEffect(() => {
    cb.current = onNewHold;
  });
  const key = holdKey(snapshot);
  useEffect(() => {
    if (!live) return; // replay / stale: keep the last live key
    const before = prev.current;
    prev.current = key;
    if (before === undefined || key === null || key === before) return;
    const r = topHoldReason(snapshot);
    if (r) cb.current(r);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the hold identity only
  }, [key, live]);
}

/** Highlight set to pulse for PULSE_MS after a new HOLD, or null. */
export function useHoldPulse(snapshot: StationSnapshot | null, live: boolean): HighlightSet | null {
  const [pulse, setPulse] = useState<{ hl: HighlightSet; n: number } | null>(null);
  const snapRef = useRef(snapshot);
  useEffect(() => {
    snapRef.current = snapshot;
  });
  useNewHold(snapshot, live, (r) => {
    setPulse((p) => ({ hl: computeHighlight(selectionForReason(r), snapRef.current), n: (p?.n ?? 0) + 1 }));
  });
  const n = pulse?.n;
  useEffect(() => {
    if (n === undefined) return;
    const t = setTimeout(() => setPulse(null), PULSE_MS);
    return () => clearTimeout(t);
  }, [n]);
  return pulse?.hl ?? null;
}
