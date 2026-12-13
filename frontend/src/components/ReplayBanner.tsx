import { useEffect } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import { formatTime } from "../lib/format";
import { Icon } from "./Icon";

export function ReplayBanner() {
  const { enterReplay, exitReplay } = useApp();
  const replay = useAppState((s) => s.replay);
  const events = useAppState((s) => s.events);
  const loading = useAppState((s) => s.replayLoading);

  useEffect(() => {
    if (!replay) return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
      if (e.key === "Escape" && !document.querySelector(".modal") && !document.querySelector(".drawer.open")) {
        exitReplay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [replay, exitReplay]);

  if (!replay) return null;
  const withSnap = events.filter((e) => e.snapshot_id);
  const idx = withSnap.findIndex((e) => e.seq === replay.eventSeq);
  const prev = idx > 0 ? withSnap[idx - 1] : null;
  const next = idx >= 0 && idx < withSnap.length - 1 ? withSnap[idx + 1] : null;
  const ev = idx >= 0 ? withSnap[idx] : null;
  return (
    <div className="replay-banner" role="alert" aria-label="Replay mode">
      <span className="replay-tag">
        <Icon name="replay" size={16} /> REPLAY
      </span>
      <span className="replay-text tnum" data-testid="replay-banner">
        REPLAY — frame {replay.snapshot.frame_id} @ {formatTime(replay.snapshot.timestamp)} — not live
        {ev ? <span className="replay-ev"> · event #{ev.seq}: {ev.summary}</span> : null}
      </span>
      <span className="replay-ctrls">
        <button
          type="button"
          className="btn btn-sm"
          disabled={!prev || loading}
          onClick={() => prev && void enterReplay(prev.snapshot_id!, prev.seq)}
          aria-label="Previous evidence event"
        >
          <Icon name="chevronLeft" size={14} /> Prev
        </button>
        <button
          type="button"
          className="btn btn-sm"
          disabled={!next || loading}
          onClick={() => next && void enterReplay(next.snapshot_id!, next.seq)}
          aria-label="Next evidence event"
        >
          Next <Icon name="chevronRight" size={14} />
        </button>
        <button type="button" className="btn btn-sm btn-exit" onClick={exitReplay}>
          <Icon name="close" size={13} /> Exit replay
        </button>
      </span>
    </div>
  );
}
