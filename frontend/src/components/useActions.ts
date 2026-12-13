import { useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import type { OperatorActionType } from "../lib/contracts";
import { actionsBlockedReason } from "../lib/store";
import { useSwitching } from "./switching";

/**
 * Shared operator-action plumbing: a UI-level "blocked" reason (stream not live, replay,
 * scenario switching) and a busy latch. The backend still validates every action and
 * `snapshot.actions` decides what is enabled.
 */
export function useOperatorActions() {
  const { sendAction } = useApp();
  const state = useAppState((s) => s);
  const switching = useSwitching();
  const blocked =
    actionsBlockedReason(state) ??
    (switching
      ? switching.kind === "reset"
        ? "Resetting… waiting for the new frame"
        : "Switching scenario… waiting for the new run"
      : null);
  const [busy, setBusy] = useState<OperatorActionType | null>(null);
  const act = async (type: OperatorActionType, target_id?: string | null, reason?: string | null) => {
    setBusy(type);
    try {
      await sendAction({ action_type: type, target_id: target_id ?? null, reason: reason ?? null });
    } finally {
      setBusy(null);
    }
  };
  return { blocked, busy, act };
}
