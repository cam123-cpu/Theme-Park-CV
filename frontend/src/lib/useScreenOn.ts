import { useEffect } from "react";

/**
 * Keeps the laptop's screen on for as long as the calling view is open. In front of the two chairs nobody touches the
 * laptop for minutes, and a laptop then turns its screen off. A browser lets go by itself when its tab is hidden, so
 * this asks again when the tab is back. A browser that cannot do it, or refuses (a low battery), changes nothing else.
 */
export function useScreenOn(): void {
  useEffect(() => {
    const api = navigator.wakeLock as WakeLock | undefined; // missing in old browsers
    if (!api) return;
    let lock: WakeLockSentinel | null = null;
    let asking = false;
    let closed = false;
    const ask = async () => {
      if (asking || document.visibilityState !== "visible" || (lock && !lock.released)) return;
      asking = true;
      try {
        lock = await api.request("screen");
        if (closed) await lock.release();
      } catch {
        // refused: the screen follows the computer's own settings, as before
      } finally {
        asking = false;
      }
    };
    void ask();
    document.addEventListener("visibilitychange", ask);
    return () => {
      closed = true;
      document.removeEventListener("visibilitychange", ask);
      lock?.release().catch(() => undefined);
    };
  }, []);
}
