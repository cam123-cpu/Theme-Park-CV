/**
 * Presentation-level guard used right after the operator picks a scenario or resets:
 * action buttons stay disabled until the stream delivers a snapshot of the new run
 * (scenario) or a fresh snapshot after the reset completed. Purely a UI latch — the
 * backend still validates every action.
 */
import { useSyncExternalStore } from "react";

export interface Switching {
  label: string;
  kind: "scenario" | "reset";
  fromRunId: string | null;
  /** Set once the control request has resolved. */
  resolved: boolean;
  startedAt: number;
}

let current: Switching | null = null;
const listeners = new Set<() => void>();
let timer: ReturnType<typeof setTimeout> | null = null;

function emit() {
  for (const l of listeners) l();
}

export const SWITCH_TIMEOUT_MS = 8000;

export function beginSwitch(kind: Switching["kind"], label: string, fromRunId: string | null) {
  current = { kind, label, fromRunId, resolved: false, startedAt: Date.now() };
  if (timer) clearTimeout(timer);
  timer = setTimeout(endSwitch, SWITCH_TIMEOUT_MS);
  emit();
}

export function resolveSwitch(ok: boolean) {
  if (!current) return;
  if (!ok) return endSwitch();
  current = { ...current, resolved: true };
  emit();
}

export function endSwitch() {
  if (timer) clearTimeout(timer);
  timer = null;
  if (current === null) return;
  current = null;
  emit();
}

/** Called for every live snapshot: ends the latch once the new state has arrived. */
export function noteSnapshot(runId: string) {
  if (!current || !current.resolved) return;
  if (current.kind === "reset" || runId !== current.fromRunId) endSwitch();
}

export function getSwitching(): Switching | null {
  return current;
}

export function useSwitching(): Switching | null {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    getSwitching,
    getSwitching,
  );
}
