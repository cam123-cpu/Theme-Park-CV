import { useEffect, useState } from "react";
import type { StationSnapshot } from "./contracts";

const EVERY_MS = 100;
const RETRY_MS = 1000;
const GIVE_UP_MS = 3000;
/** Same picture for this long: it no longer shows what is happening now. */
export const FROZEN_MS = 2000;

interface Picture {
  src: string | null;
  frozen: boolean;
}

/**
 * The newest camera picture, fetched one at a time. A browser cannot tell that a video stream has silently stopped,
 * so the last picture would stay up looking live. Here every picture carries its frame number, so a picture that
 * stops changing is noticed, and the next request reconnects by itself. The first picture is not shown: only a
 * second, different one proves that the camera is running.
 */
export function useLivePicture(snapshot: StationSnapshot): Picture {
  const stream = snapshot.video_stream_url;
  const url = stream ? `${stream.replace(/stream\.mjpg.*$/, "frame.jpg")}?run=${snapshot.run_id}` : null;
  const [picture, setPicture] = useState<Picture>({ src: null, frozen: true });

  useEffect(() => {
    if (!url) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    let request: AbortController | undefined;
    let shown: string | null = null;
    let frame: string | null = null;
    let changedAt = performance.now();

    const load = async () => {
      const ctl = new AbortController();
      request = ctl;
      const giveUp = setTimeout(() => ctl.abort(), GIVE_UP_MS);
      let wait = EVERY_MS;
      try {
        const res = await fetch(url, { cache: "no-store", signal: ctl.signal });
        if (!res.ok) throw new Error(String(res.status));
        const id = res.headers.get("X-Frame-Id");
        const blob = await res.blob();
        if (stopped) return;
        if (id === null) throw new Error("no frame number");
        const first = frame === null;
        const moved = id !== frame;
        frame = id;
        if (moved && !first) {
          const old = shown;
          changedAt = performance.now();
          shown = URL.createObjectURL(blob);
          setPicture({ src: shown, frozen: false });
          if (old) URL.revokeObjectURL(old);
        }
      } catch {
        wait = RETRY_MS;
      } finally {
        clearTimeout(giveUp);
      }
      if (!stopped) timer = setTimeout(() => void load(), wait);
    };
    // On its own timer, so a request that hangs is noticed too.
    const watch = setInterval(() => {
      if (performance.now() - changedAt > FROZEN_MS) setPicture((p) => (p.frozen ? p : { ...p, frozen: true }));
    }, 250);
    void load();
    return () => {
      stopped = true;
      clearTimeout(timer);
      clearInterval(watch);
      request?.abort();
      if (shown) URL.revokeObjectURL(shown);
      setPicture({ src: null, frozen: true });
    };
  }, [url]);

  return picture;
}
