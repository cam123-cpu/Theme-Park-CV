import { useEffect, useRef } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import type { StationSnapshot } from "../lib/contracts";
import { selectionForReason } from "../lib/highlight";
import { DECISION_META, STATION_STATE_META, humanizeText, seatWords } from "../lib/status";
import { Icon } from "./Icon";
import { useOperatorActions } from "./useActions";
import { useNewHold } from "./useHoldPulse";

/** The station state word, readable from across the room. Renders snapshot fields only. */
export function StateBlock({
  snapshot,
  live,
  replay,
  streamStatus,
}: {
  snapshot: StationSnapshot | null;
  live: boolean;
  replay: boolean;
  streamStatus: string;
}) {
  if (!snapshot) {
    return (
      <div className="state tone-muted" role="status" aria-live="polite">
        <div className="state-main">
          <span className="state-icon">
            <Icon name="signal" size={40} />
          </span>
          <div className="state-word">NO DATA</div>
        </div>
        <p className="state-reason">Waiting for station snapshot ({streamStatus})</p>
      </div>
    );
  }
  const m = STATION_STATE_META[snapshot.station_state];
  const d = DECISION_META[snapshot.decision];
  const stale = !live && !replay;
  return (
    <div
      className={`state tone-${stale ? "stale" : m.tone} pat-${stale ? "none" : m.pattern}`}
      role="status"
      aria-live="polite"
      aria-label={`Station state ${m.label}${stale ? " — stream lost, not live" : replay ? " — replay, not live" : ""}`}
    >
      {stale && (
        <div className="state-flag state-flag-stale">
          <Icon name="signal" size={14} /> STREAM LOST — LAST KNOWN STATE, NOT LIVE
        </div>
      )}
      {replay && (
        <div className="state-flag state-flag-replay">
          <Icon name="replay" size={14} /> REPLAY — STORED FRAME, NOT LIVE
        </div>
      )}
      <div className="state-main">
        <span className="state-icon">
          <Icon name={m.icon} size={44} strokeWidth={2.4} />
        </span>
        <div className="state-word" data-testid="state-headline">
          {m.headline}
        </div>
        {m.headline !== m.label && (
          <div className="state-raw" data-testid="state-raw">
            State {snapshot.station_state}
          </div>
        )}
      </div>
      <p className="state-reason">{seatWords(humanizeText(snapshot.state_reason), snapshot.seats)}</p>
      <div className="state-meta tnum">
        <span>
          Decision <strong>{d.label}</strong>
        </span>
        <span>
          Operator confirmed <strong>{snapshot.operator_confirmed ? "YES" : "NO"}</strong>
        </span>
        <span>Frame {snapshot.frame_id}</span>
      </div>
    </div>
  );
}

function PrimaryActions({ snapshot }: { snapshot: StationSnapshot }) {
  const { blocked, busy, act } = useOperatorActions();
  const a = snapshot.actions;
  const confirmReason = blocked ?? (a.can_confirm ? null : (a.confirm_disabled_reason ?? "Not available"));
  const dispatchReason = blocked ?? (a.can_dispatch ? null : (a.dispatch_disabled_reason ?? "Not available"));
  return (
    <div className="primary-actions" aria-label="Operator actions">
      <div className="pa-cell">
        <button
          type="button"
          className="btn btn-xl btn-confirm"
          disabled={!!confirmReason || busy !== null}
          aria-describedby="confirm-reason"
          onClick={() => void act("CONFIRM_CLEAR")}
        >
          <Icon name="shield" size={20} /> Confirm all clear
        </button>
        <div id="confirm-reason" className="pa-reason">
          {confirmReason ?? "All checks pass — confirm after your own visual check"}
        </div>
      </div>
      <div className="pa-cell">
        <button
          type="button"
          className="btn btn-xl btn-dispatch"
          disabled={!!dispatchReason || busy !== null}
          aria-describedby="dispatch-reason"
          onClick={() => void act("DISPATCH")}
        >
          <Icon name="arrow" size={20} /> Dispatch (simulated)
        </button>
        <div id="dispatch-reason" className="pa-reason">
          {dispatchReason ?? "Simulated dispatch — no real ride control"}
        </div>
      </div>
    </div>
  );
}

/** Zone 1: state word + one-line reason + the two primary actions. */
export function StatusHeader() {
  const { store } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const stream = useAppState((s) => s.stream.status);
  const snapshot = replay?.snapshot ?? live;
  const isLiveNow = !replay && !!live && stream === "live";
  const autoSel = useRef<string | null>(null);

  // New HOLD: highlight (do not open) the rank-1 target so the scene points at it.
  useNewHold(live, isLiveNow, (r) => {
    const st = store.getState();
    if (st.drawerOpen) return; // never steal an operator's open evidence view
    autoSel.current = r.check_id;
    store.dispatch({ type: "select", selection: selectionForReason(r), openDrawer: false });
  });

  // Drop an auto-highlight once the hold it pointed at is gone.
  const holdGone = !!live && live.decision !== "HOLD";
  useEffect(() => {
    if (!holdGone || autoSel.current === null) return;
    const st = store.getState();
    if (!st.drawerOpen && st.selection?.checkId === autoSel.current) store.dispatch({ type: "clearSelection" });
    autoSel.current = null;
  }, [holdGone, store]);

  // New load cycle (UNLOADING → LOADING): previous selection no longer applies.
  const liveState = live?.station_state ?? null;
  const prevState = useRef<string | null>(null);
  useEffect(() => {
    if (prevState.current === "UNLOADING" && liveState === "LOADING") store.dispatch({ type: "clearSelection" });
    prevState.current = liveState;
  }, [liveState, store]);

  return (
    <section className="status-header" aria-label="Dispatch decision" id="decision" tabIndex={-1}>
      <StateBlock snapshot={snapshot} live={isLiveNow} replay={!!replay} streamStatus={stream} />
      {snapshot && <PrimaryActions snapshot={snapshot} />}
    </section>
  );
}
