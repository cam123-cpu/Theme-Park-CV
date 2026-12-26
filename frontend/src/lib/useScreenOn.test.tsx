import { act, render } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useScreenOn } from "./useScreenOn";

function View() {
  useScreenOn();
  return <p>the demo</p>;
}

/** A pretend browser: it hands out locks, and takes one back when the tab is hidden, as real browsers do. */
function browser(request = vi.fn()) {
  const locks: { released: boolean; release: () => Promise<void> }[] = [];
  if (!request.getMockImplementation()) {
    request.mockImplementation(async () => {
      const lock = {
        released: false,
        release: async () => {
          lock.released = true;
        },
      };
      locks.push(lock);
      return lock;
    });
  }
  let visibility = "visible";
  Object.defineProperty(navigator, "wakeLock", { configurable: true, value: { request } });
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => visibility });
  const show = (now: string) =>
    act(async () => {
      visibility = now;
      if (now === "hidden") locks.forEach((l) => (l.released = true));
      document.dispatchEvent(new Event("visibilitychange"));
    });
  return { request, locks, show, held: () => locks.filter((l) => !l.released).length };
}

afterEach(() => {
  Reflect.deleteProperty(navigator, "wakeLock");
  Reflect.deleteProperty(document, "visibilityState");
});

describe("the screen stays on during the demo", () => {
  it("asks once, and lets go when the view closes", async () => {
    const b = browser();
    const view = await act(async () => render(<View />));
    expect(b.request.mock.calls).toEqual([["screen"]]);
    expect(b.held()).toBe(1);
    await act(async () => view.rerender(<View />)); // new readings five times a second must not ask again
    await b.show("visible");
    expect(b.request).toHaveBeenCalledTimes(1);
    await act(async () => view.unmount());
    expect(b.held()).toBe(0);
    await b.show("visible");
    expect(b.request).toHaveBeenCalledTimes(1);
  });

  it("asks again when the tab comes back, because the browser let go when it was hidden", async () => {
    const b = browser();
    await act(async () => render(<View />));
    await b.show("hidden");
    expect(b.held()).toBe(0);
    expect(b.request).toHaveBeenCalledTimes(1); // a hidden tab gets no lock, so it does not ask
    await b.show("visible");
    expect(b.held()).toBe(1);
  });

  it("does not keep the screen on when the view closed before the browser answered", async () => {
    let answer = (_: unknown) => undefined as void;
    const request = vi.fn(() => new Promise((ok) => (answer = ok)));
    const b = browser(request);
    const view = await act(async () => render(<View />));
    await b.show("visible"); // still waiting for the first answer: no second question
    expect(request).toHaveBeenCalledTimes(1);
    await act(async () => view.unmount());
    const lock = { released: false, release: vi.fn(async () => undefined) };
    await act(async () => answer(lock));
    expect(lock.release).toHaveBeenCalledTimes(1);
  });

  it("carries on when the browser refuses (a low battery) or has no such thing (an old one)", async () => {
    const refuse = vi.fn(() => Promise.reject(new DOMException("battery", "NotAllowedError")));
    const b = browser(refuse);
    const view = await act(async () => render(<View />));
    expect(view.getByText("the demo")).toBeInTheDocument();
    await b.show("visible"); // plugged in again: it may ask once more
    expect(refuse).toHaveBeenCalledTimes(2);
    await act(async () => view.unmount());
    Reflect.deleteProperty(navigator, "wakeLock");
    expect((await act(async () => render(<View />))).getByText("the demo")).toBeInTheDocument();
  });
});
