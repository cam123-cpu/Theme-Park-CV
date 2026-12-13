import { describe, expect, it, vi } from "vitest";
import { holdLapBarSnapshot } from "../fixtures/snapshots";
import { MOCK_EVENTS } from "../fixtures/events";
import {
  StreamClient,
  backoffDelay,
  isStale,
  wsUrlFromLocation,
  type SocketLike,
  type StreamDeps,
  type StreamStatusInfo,
} from "./stream";

class FakeSocket implements SocketLike {
  onopen: ((ev: unknown) => void) | null = null;
  onclose: ((ev: unknown) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  closed = false;
  close() {
    this.closed = true;
  }
  open() {
    this.onopen?.({});
  }
  send(obj: unknown) {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }
  drop() {
    this.onclose?.({});
  }
}

/** Deterministic clock + timers. */
function harness() {
  let now = 1000;
  const timers: { at: number; fn: () => void; every?: number; id: number }[] = [];
  let nextId = 1;
  const sockets: FakeSocket[] = [];
  const deps: StreamDeps = {
    createSocket: () => {
      const s = new FakeSocket();
      sockets.push(s);
      return s;
    },
    now: () => now,
    setTimeout: (fn, ms) => {
      const id = nextId++;
      timers.push({ at: now + ms, fn, id });
      return id;
    },
    clearTimeout: (h) => {
      const i = timers.findIndex((t) => t.id === h);
      if (i >= 0) timers.splice(i, 1);
    },
    setInterval: (fn, ms) => {
      const id = nextId++;
      timers.push({ at: now + ms, fn, every: ms, id });
      return id;
    },
    clearInterval: (h) => {
      const i = timers.findIndex((t) => t.id === h);
      if (i >= 0) timers.splice(i, 1);
    },
  };
  const advance = (ms: number) => {
    const end = now + ms;
    for (;;) {
      timers.sort((a, b) => a.at - b.at);
      const t = timers[0];
      if (!t || t.at > end) break;
      now = t.at;
      if (t.every) t.at += t.every;
      else timers.shift();
      t.fn();
    }
    now = end;
  };
  return { deps, sockets, advance, timers };
}

function setup() {
  const h = harness();
  const statuses: StreamStatusInfo[] = [];
  const onSnapshot = vi.fn();
  const onEvent = vi.fn();
  const client = new StreamClient(
    "ws://x/ws/stream",
    { onSnapshot, onEvent, onStatus: (i) => statuses.push(i) },
    { deps: h.deps, staleMs: 2000, baseDelayMs: 500, maxDelayMs: 8000 },
  );
  return { ...h, client, statuses, onSnapshot, onEvent, last: () => statuses[statuses.length - 1] };
}

describe("stream helpers", () => {
  it("computes exponential backoff with a cap", () => {
    expect([0, 1, 2, 3, 4, 10].map((a) => backoffDelay(a, 500, 8000))).toEqual([500, 1000, 2000, 4000, 8000, 8000]);
  });
  it("derives the websocket URL from window.location", () => {
    expect(wsUrlFromLocation({ protocol: "http:", host: "localhost:8000" })).toBe("ws://localhost:8000/ws/stream");
    expect(wsUrlFromLocation({ protocol: "https:", host: "demo.example" })).toBe("wss://demo.example/ws/stream");
  });
  it("treats no snapshot or an old snapshot as stale", () => {
    expect(isStale(null, 10_000)).toBe(true);
    expect(isStale(9_000, 10_000)).toBe(false);
    expect(isStale(7_900, 10_000)).toBe(true);
  });
});

describe("StreamClient", () => {
  it("is not live until the first snapshot arrives, then live", () => {
    const t = setup();
    t.client.start();
    expect(t.last().status).toBe("connecting");
    t.sockets[0].open();
    expect(t.last().status).toBe("connecting");
    t.sockets[0].send({ type: "snapshot", data: holdLapBarSnapshot });
    expect(t.last().status).toBe("live");
    expect(t.onSnapshot).toHaveBeenCalledWith(holdLapBarSnapshot);
  });

  it("forwards audit events and ignores malformed frames", () => {
    const t = setup();
    t.client.start();
    t.sockets[0].open();
    t.sockets[0].onmessage?.({ data: "{not json" });
    t.sockets[0].send({ type: "event", data: MOCK_EVENTS[0] });
    expect(t.onEvent).toHaveBeenCalledTimes(1);
    expect(t.onSnapshot).not.toHaveBeenCalled();
  });

  it("marks the stream stale when no snapshot arrives for more than 2 s", () => {
    const t = setup();
    t.client.start();
    t.sockets[0].open();
    t.sockets[0].send({ type: "snapshot", data: holdLapBarSnapshot });
    t.advance(1900);
    expect(t.last().status).toBe("live");
    t.advance(400);
    expect(t.last().status).toBe("stale");
    // a fresh snapshot recovers
    t.sockets[0].send({ type: "snapshot", data: holdLapBarSnapshot });
    expect(t.last().status).toBe("live");
  });

  it("reconnects with exponential backoff after the socket drops", () => {
    const t = setup();
    t.client.start();
    t.sockets[0].open();
    t.sockets[0].drop();
    expect(t.last().status).toBe("disconnected");
    expect(t.last().nextRetryMs).toBe(500);
    t.advance(499);
    expect(t.sockets).toHaveLength(1);
    t.advance(1);
    expect(t.sockets).toHaveLength(2);
    t.sockets[1].drop();
    expect(t.last().nextRetryMs).toBe(1000);
    t.advance(1000);
    expect(t.sockets).toHaveLength(3);
    t.sockets[2].drop();
    expect(t.last().nextRetryMs).toBe(2000);
    expect(t.last().attempts).toBe(3);
  });

  it("resets the backoff once a snapshot is received", () => {
    const t = setup();
    t.client.start();
    t.sockets[0].drop();
    t.advance(500);
    t.sockets[1].open();
    t.sockets[1].send({ type: "snapshot", data: holdLapBarSnapshot });
    expect(t.last().attempts).toBe(0);
    t.sockets[1].drop();
    expect(t.last().nextRetryMs).toBe(500);
  });

  it("reports idle when the backend has no active run", () => {
    const t = setup();
    t.client.start();
    t.sockets[0].open();
    t.sockets[0].send({ type: "idle", data: { code: "NO_ACTIVE_RUN" } });
    expect(t.last().status).toBe("idle");
    t.advance(5000);
    expect(t.last().status).toBe("idle");
  });

  it("stops reconnecting after stop()", () => {
    const t = setup();
    t.client.start();
    t.sockets[0].drop();
    t.client.stop();
    t.advance(60_000);
    expect(t.sockets).toHaveLength(1);
    expect(t.last().status).toBe("disconnected");
  });
});
