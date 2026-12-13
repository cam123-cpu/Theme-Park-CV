import { useApp, useAppState } from "../lib/AppContext";
import { formatTime } from "../lib/format";
import { Icon } from "./Icon";

/** Prominent banner shown whenever the live feed is not live. */
export function StreamBanner() {
  const { reconnect } = useApp();
  const stream = useAppState((s) => s.stream);
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  if (replay || stream.status === "live") return null;
  if (stream.status === "idle") {
    return (
      <div className="stream-banner stream-banner-connecting" role="status">
        <Icon name="idle" size={16} /> NO ACTIVE RUN — choose a scenario (or video mode) to start.
        {live ? " Last run's state is shown greyed and is not live." : ""}
      </div>
    );
  }
  if (stream.status === "connecting" && !live) {
    return (
      <div className="stream-banner stream-banner-connecting" role="status">
        <Icon name="signal" size={16} /> CONNECTING TO STATION STREAM…
      </div>
    );
  }
  const age = stream.lastSnapshotAt ? ((Date.now() - stream.lastSnapshotAt) / 1000).toFixed(1) : null;
  return (
    <div className="stream-banner" role="alert" data-testid="stream-lost">
      <Icon name="signal" size={18} />
      <strong>STREAM LOST</strong>
      <span>
        {live
          ? `Showing last known state from ${formatTime(live.timestamp)}${age ? ` (${age}s ago)` : ""} — NOT LIVE. Do not act on it.`
          : "No station data received."}
      </span>
      <span className="muted">
        {stream.status === "disconnected" && stream.nextRetryMs != null
          ? `Reconnecting in ${(stream.nextRetryMs / 1000).toFixed(1)} s (attempt ${stream.attempts})`
          : stream.status === "stale"
            ? "Connected but no snapshot for > 2 s"
            : "Connecting…"}
      </span>
      <button type="button" className="btn btn-sm" onClick={reconnect}>
        Reconnect now
      </button>
    </div>
  );
}
