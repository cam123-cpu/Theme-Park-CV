import { render } from "@testing-library/react";
import type { ReactNode } from "react";
import { vi } from "vitest";
import type { Api } from "../lib/api";
import { AppProvider } from "../lib/AppContext";
import type { AuditEvent, StationSnapshot } from "../lib/contracts";
import { Store, initialState } from "../lib/store";
import type { StreamStatus } from "../lib/stream";
import { MockBackend } from "../fixtures/mockBackend";

export function makeStore(snapshot: StationSnapshot | null, opts: { status?: StreamStatus; events?: AuditEvent[] } = {}) {
  const store = new Store({
    ...initialState,
    live: snapshot,
    runId: snapshot?.run_id ?? null,
    events: opts.events ?? [],
    stream: { status: opts.status ?? "live", lastSnapshotAt: Date.now(), attempts: 0, nextRetryMs: null, error: null },
  });
  return store;
}

export function spyApi(): Api & { operatorAction: ReturnType<typeof vi.fn> } {
  const api = new MockBackend("hold_phone");
  vi.spyOn(api, "operatorAction");
  vi.spyOn(api, "snapshot");
  return api as unknown as Api & { operatorAction: ReturnType<typeof vi.fn> };
}

export function renderApp(ui: ReactNode, store: Store, api: Api = spyApi()) {
  const r = render(
    <AppProvider api={api} store={store} connect={false}>
      {ui}
    </AppProvider>,
  );
  return { ...r, store, api };
}
