/**
 * Application store: a pure reducer plus a tiny external store consumed with
 * useSyncExternalStore. The store only holds what the backend sent (snapshots,
 * audit events) plus UI state (selection, replay, drawer). It never derives
 * safety state.
 */
import type { AuditEvent, OperatorActionType, StationSnapshot } from "./contracts";
import type { StreamStatusInfo } from "./stream";

export const MAX_EVENTS = 500;

export type SelectionKind = "seat" | "check" | "article" | "gate" | "zone" | "train" | "camera" | "operator";

export interface Selection {
  kind: SelectionKind;
  id: string;
  /** Additional ids to highlight (e.g. candidate seats of an ambiguous article). */
  ids?: string[];
  /** The check that led to this selection (e.g. a clicked blocking reason). */
  checkId?: string;
}

export interface ReplayState {
  snapshot: StationSnapshot;
  snapshotId: string;
  eventSeq: number | null;
}

export interface ActionFeedback {
  ok: boolean;
  label: string;
  message: string;
  at: number;
}

export interface AppState {
  live: StationSnapshot | null;
  events: AuditEvent[]; // ascending by seq, capped to MAX_EVENTS
  runId: string | null;
  stream: StreamStatusInfo;
  selection: Selection | null;
  drawerOpen: boolean;
  replay: ReplayState | null;
  replayLoading: boolean;
  replayError: string | null;
  feedback: ActionFeedback | null;
}

export const initialState: AppState = {
  live: null,
  events: [],
  runId: null,
  stream: { status: "connecting", lastSnapshotAt: null, attempts: 0, nextRetryMs: null, error: null },
  selection: null,
  drawerOpen: false,
  replay: null,
  replayLoading: false,
  replayError: null,
  feedback: null,
};

export type Action =
  | { type: "snapshot"; snapshot: StationSnapshot }
  | { type: "event"; event: AuditEvent }
  | { type: "events"; events: AuditEvent[] }
  | { type: "stream"; info: StreamStatusInfo }
  | { type: "select"; selection: Selection; openDrawer?: boolean }
  | { type: "clearSelection" }
  | { type: "closeDrawer" }
  | { type: "replayLoading"; loading: boolean; error?: string | null }
  | { type: "replayEnter"; snapshot: StationSnapshot; snapshotId: string; eventSeq: number | null }
  | { type: "replayExit" }
  | { type: "feedback"; feedback: ActionFeedback | null };

export function mergeEvents(existing: AuditEvent[], incoming: AuditEvent[], cap = MAX_EVENTS): AuditEvent[] {
  if (incoming.length === 0) return existing;
  const bySeq = new Map<number, AuditEvent>();
  for (const e of existing) bySeq.set(e.seq, e);
  for (const e of incoming) bySeq.set(e.seq, e);
  const merged = [...bySeq.values()].sort((a, b) => a.seq - b.seq);
  return merged.length > cap ? merged.slice(merged.length - cap) : merged;
}

/** Highest seq held, or null when no events are loaded. */
export function lastEventSeq(events: AuditEvent[]): number | null {
  return events.length ? events[events.length - 1].seq : null;
}

/**
 * The `after_seq` to backfill from when events before `incomingSeq` are
 * missing (pass an event's seq, or a snapshot's `last_event_seq + 1`), or null
 * when nothing is missing. Only the newest MAX_EVENTS are kept, so the fetch
 * never starts further back than that window.
 */
export function backfillAfter(events: AuditEvent[], incomingSeq: number, cap = MAX_EVENTS): number | null {
  const last = lastEventSeq(events);
  if (last === null) {
    // Nothing loaded yet: fetch the most recent window, not the oldest events.
    return incomingSeq > 1 ? Math.max(0, incomingSeq - 1 - cap) : null;
  }
  if (incomingSeq <= last + 1) return null;
  return Math.max(last, incomingSeq - 1 - cap);
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "snapshot": {
      const s = action.snapshot;
      if (state.runId !== null && s.run_id !== state.runId) {
        // New run: previous run's events, replay and selection no longer apply.
        return {
          ...state,
          live: s,
          runId: s.run_id,
          events: [],
          replay: null,
          replayError: null,
          selection: null,
          drawerOpen: false,
        };
      }
      return { ...state, live: s, runId: s.run_id };
    }
    case "event": {
      if (state.runId !== null && action.event.run_id !== state.runId) return state;
      return { ...state, events: mergeEvents(state.events, [action.event]) };
    }
    case "events": {
      const evs = state.runId === null ? action.events : action.events.filter((e) => e.run_id === state.runId);
      return { ...state, events: mergeEvents(state.events, evs) };
    }
    case "stream":
      return { ...state, stream: action.info };
    case "select":
      return { ...state, selection: action.selection, drawerOpen: action.openDrawer ?? state.drawerOpen };
    case "clearSelection":
      return { ...state, selection: null, drawerOpen: false };
    case "closeDrawer":
      return { ...state, drawerOpen: false };
    case "replayLoading":
      return { ...state, replayLoading: action.loading, replayError: action.error ?? null };
    case "replayEnter":
      return {
        ...state,
        replay: { snapshot: action.snapshot, snapshotId: action.snapshotId, eventSeq: action.eventSeq },
        replayLoading: false,
        replayError: null,
      };
    case "replayExit":
      return { ...state, replay: null, replayLoading: false, replayError: null };
    case "feedback":
      return { ...state, feedback: action.feedback };
    default:
      return state;
  }
}

/** The snapshot to render: the replay snapshot if replaying, else the live one. */
export function viewSnapshot(state: AppState): StationSnapshot | null {
  return state.replay?.snapshot ?? state.live;
}

/** True only when rendering a fresh live snapshot. */
export function isLive(state: AppState): boolean {
  return state.replay === null && state.live !== null && state.stream.status === "live";
}

/** Why operator actions are unavailable regardless of backend flags, or null. */
export function actionsBlockedReason(state: AppState): string | null {
  if (state.replay) return "Replay mode — actions are disabled while viewing a stored frame";
  if (!state.live) return "No live snapshot received";
  if (state.stream.status !== "live") return "Stream not live — actions disabled until the feed recovers";
  return null;
}

export type Listener = () => void;

export class Store {
  private state: AppState;
  private listeners = new Set<Listener>();
  constructor(init: AppState = initialState) {
    this.state = init;
  }
  getState = (): AppState => this.state;
  dispatch = (action: Action): void => {
    const next = reducer(this.state, action);
    if (next !== this.state) {
      this.state = next;
      for (const l of this.listeners) l();
    }
  };
  subscribe = (l: Listener): (() => void) => {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  };
}

export type FetchEvents = (runId: string, afterSeq: number | undefined) => Promise<AuditEvent[]>;

/**
 * Keeps the event list gap-free. The stream can miss events (reconnects, a
 * backlog overflow close), so every live event and snapshot is checked against
 * what the store holds; a gap triggers `GET /api/runs/{id}/events?after_seq=…`
 * and the result is merged. At most one fetch is in flight; requests made
 * meanwhile are coalesced into one follow-up fetch.
 */
export class EventBackfill {
  private inflight = false;
  private queued: { runId: string; after: number | undefined } | null = null;

  constructor(
    private readonly store: Store,
    private readonly fetchEvents: FetchEvents,
  ) {}

  /** Dispatch a live event; backfill if it skipped ahead of what we hold. */
  onEvent(e: AuditEvent): void {
    const st = this.store.getState();
    const sameRun = st.runId === null || st.runId === e.run_id;
    const after = sameRun ? backfillAfter(st.events, e.seq) : null;
    this.store.dispatch({ type: "event", event: e });
    if (after !== null) this.request(e.run_id, after);
  }

  /** Dispatch a snapshot; backfill if its last_event_seq is ahead of what we hold. */
  onSnapshot(s: StationSnapshot): void {
    this.store.dispatch({ type: "snapshot", snapshot: s });
    const seq = typeof s.last_event_seq === "number" ? s.last_event_seq : 0;
    const after = backfillAfter(this.store.getState().events, seq + 1);
    if (after !== null) this.request(s.run_id, after);
  }

  /** Stream recovered: fetch anything after the newest held event. */
  resync(): void {
    const st = this.store.getState();
    const last = lastEventSeq(st.events);
    if (st.runId && last !== null) this.request(st.runId, last);
  }

  request(runId: string, after: number | undefined): void {
    if (this.inflight) {
      const q = this.queued;
      this.queued =
        q && q.runId === runId
          ? { runId, after: q.after === undefined || after === undefined ? undefined : Math.min(q.after, after) }
          : { runId, after };
      return;
    }
    this.inflight = true;
    void this.fetchEvents(runId, after)
      .then((list) => this.store.dispatch({ type: "events", events: list }))
      .catch(() => {
        /* events will still arrive over the stream; the next gap check retries */
      })
      .finally(() => {
        this.inflight = false;
        const q = this.queued;
        this.queued = null;
        if (q && q.runId === this.store.getState().runId) this.request(q.runId, q.after);
      });
  }

  get busy(): boolean {
    return this.inflight;
  }
}

export const ACTION_LABELS: Record<OperatorActionType, string> = {
  CONFIRM_CLEAR: "Confirm all clear",
  DISPATCH: "Dispatch (simulated)",
  BEGIN_CHECKS: "Begin checks",
  ACKNOWLEDGE: "Acknowledge",
  GUEST_SECURED_ITEM: "Guest secured item",
  OPERATOR_REMOVED_ITEM: "Operator removed item",
  FALSE_DETECTION_CONFIRMED: "False detection confirmed",
  OVERRIDE: "Override",
};
