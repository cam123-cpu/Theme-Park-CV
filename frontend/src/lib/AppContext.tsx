import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { ReactNode } from "react";
import type { Api, ConfigInfo, FaultPreset, OperatorActionRequest, ScenarioSummary } from "./api";
import { errorText } from "./api";
import type { AuditEvent, OperatorActionResult } from "./contracts";
import { ACTION_LABELS, EventBackfill, Store, type AppState, type Selection } from "./store";
import { StreamClient, wsUrlFromLocation, type StreamHandlers } from "./stream";
import { MockBackend, MockStream } from "../fixtures/mockBackend";
import { SyntheticVisionFeed } from "../fixtures/syntheticVision";
import { VisionStore } from "./vision";

export interface Catalog {
  config: ConfigInfo | null;
  scenarios: ScenarioSummary[];
  faults: FaultPreset[];
  backendUp: boolean | null;
  error: string | null;
}

interface StreamLike {
  start(): void;
  stop(): void;
  reconnectNow(): void;
}

export interface AppController {
  store: Store;
  api: Api;
  /** Live CV overlays (imperative; not part of the React store). Synthetic in mock mode. */
  vision: VisionStore;
  catalog: Catalog;
  reloadCatalog(): void;
  select(sel: Selection, openDrawer?: boolean): void;
  enterReplay(snapshotId: string, eventSeq: number | null): Promise<void>;
  exitReplay(): void;
  sendAction(req: OperatorActionRequest): Promise<OperatorActionResult | null>;
  /** Runs a control call and reports failures in the feedback area. */
  run(label: string, fn: () => Promise<unknown>): Promise<boolean>;
  reconnect(): void;
}

const Ctx = createContext<AppController | null>(null);

export interface AppProviderProps {
  api: Api;
  /** Optional pre-built store (tests). */
  store?: Store;
  /** Disable network side effects (tests that drive the store directly). */
  connect?: boolean;
  children: ReactNode;
}

export function AppProvider({ api, store: injected, connect = true, children }: AppProviderProps) {
  const storeRef = useRef<Store>(injected ?? new Store());
  const store = storeRef.current;
  const streamRef = useRef<StreamLike | null>(null);
  const [vision] = useState<VisionStore>(() => {
    const extra = typeof window !== "undefined" ? Number(new URLSearchParams(window.location.search).get("cvload") ?? 0) : 0;
    return new VisionStore(
      api instanceof MockBackend ? new SyntheticVisionFeed({ extraWalkers: Math.max(0, Math.min(40, extra || 0)) }) : null,
    );
  });
  const [catalog, setCatalog] = useState<Catalog>({
    config: null,
    scenarios: [],
    faults: [],
    backendUp: null,
    error: null,
  });
  const [catalogNonce, setCatalogNonce] = useState(0);

  // ------------------------------------------------------------ catalog (config, scenarios, faults)
  useEffect(() => {
    if (!connect) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const load = async () => {
      try {
        await api.health();
        const [config, scenarios, faults] = await Promise.all([
          api.config().catch(() => null),
          api.scenarios().catch(() => [] as ScenarioSummary[]),
          api.faults().catch(() => [] as FaultPreset[]),
        ]);
        if (!cancelled) setCatalog({ config, scenarios, faults, backendUp: true, error: null });
      } catch (e) {
        if (cancelled) return;
        setCatalog((c) => ({ ...c, backendUp: false, error: errorText(e) }));
        timer = setTimeout(load, 3000);
      }
    };
    void load();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [api, connect, catalogNonce]);

  // ------------------------------------------------------------ stream + event backlog
  useEffect(() => {
    if (!connect) return;
    let lastStatus: string | null = null;
    // Gap-free event list: initial load fetches the newest window (from the snapshot's
    // last_event_seq), and any seq gap on the stream is backfilled and merged.
    const backfill = new EventBackfill(store, (runId, after) => api.events(runId, after));
    const handlers: StreamHandlers = {
      onSnapshot: (s) => backfill.onSnapshot(s),
      onEvent: (e: AuditEvent) => backfill.onEvent(e),
      onVision: (data) => vision.pushRaw(data),
      onStatus: (info) => {
        store.dispatch({ type: "stream", info });
        if (info.status === "live" && lastStatus !== null && lastStatus !== "live") {
          backfill.resync(); // recovered: fill any gap
        }
        lastStatus = info.status;
      },
    };
    const stream: StreamLike =
      api instanceof MockBackend
        ? new MockStream(api, handlers)
        : new StreamClient(wsUrlFromLocation(window.location), handlers);
    streamRef.current = stream;
    stream.start();
    return () => stream.stop();
  }, [api, connect, store, vision]);

  const feedback = useCallback(
    (ok: boolean, label: string, message: string) =>
      store.dispatch({ type: "feedback", feedback: { ok, label, message, at: Date.now() } }),
    [store],
  );

  const controller = useMemo<AppController>(
    () => ({
      store,
      api,
      vision,
      catalog,
      reloadCatalog: () => setCatalogNonce((n) => n + 1),
      select: (sel, openDrawer = true) => store.dispatch({ type: "select", selection: sel, openDrawer }),
      enterReplay: async (snapshotId, eventSeq) => {
        const runId = store.getState().runId;
        if (!runId) return;
        store.dispatch({ type: "replayLoading", loading: true });
        try {
          const snap = await api.snapshot(runId, snapshotId);
          store.dispatch({ type: "replayEnter", snapshot: snap, snapshotId, eventSeq });
        } catch (e) {
          store.dispatch({ type: "replayLoading", loading: false, error: errorText(e) });
        }
      },
      exitReplay: () => store.dispatch({ type: "replayExit" }),
      sendAction: async (req) => {
        const label = ACTION_LABELS[req.action_type];
        try {
          const res = await api.operatorAction(req);
          feedback(res.accepted, label, res.message);
          return res;
        } catch (e) {
          feedback(false, label, errorText(e));
          return null;
        }
      },
      run: async (label, fn) => {
        try {
          await fn();
          feedback(true, label, "Sent");
          return true;
        } catch (e) {
          feedback(false, label, errorText(e));
          return false;
        }
      },
      reconnect: () => streamRef.current?.reconnectNow(),
    }),
    [store, api, vision, catalog, feedback],
  );

  return <Ctx.Provider value={controller}>{children}</Ctx.Provider>;
}

export function useApp(): AppController {
  const c = useContext(Ctx);
  if (!c) throw new Error("useApp outside AppProvider");
  return c;
}

export function useAppState<T>(selector: (s: AppState) => T): T {
  const { store } = useApp();
  return useSyncExternalStore(
    store.subscribe,
    () => selector(store.getState()),
    () => selector(store.getState()),
  );
}
