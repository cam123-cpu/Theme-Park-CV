import { useEffect, useState } from "react";
import type { StationSnapshot } from "./contracts";

const RETRY_MS = 3000;

/** A browser keeps a removed <img> stream open. Six of those use up every connection and block the buttons. */
const closeOnRemove = (img: HTMLImageElement | null) => () => img?.removeAttribute("src");

/**
 * The camera stream for an <img>. An <img> never reconnects by itself, so the address carries the run id: after the
 * app is restarted the browser asks again instead of keeping a dead picture. A failed stream is retried.
 */
export function useVideoStream(snapshot: StationSnapshot, raw = false) {
  const base = snapshot.video_stream_url;
  const query = new URLSearchParams({ run: snapshot.run_id, ...(raw ? { annotate: "0" } : {}) });
  const url = base ? `${base}${base.includes("?") ? "&" : "?"}${query}` : null;
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const failed = url !== null && failedUrl === url;

  useEffect(() => {
    if (!failed) return;
    const id = setTimeout(() => setFailedUrl(null), RETRY_MS);
    return () => clearTimeout(id);
  }, [failed]);

  return { url, failed, ref: closeOnRemove, onError: () => setFailedUrl(url) };
}
