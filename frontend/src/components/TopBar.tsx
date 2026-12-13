import { useEffect, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import { formatClock, formatMs } from "../lib/format";
import { CAMERA_STATUS_META, STATION_STATE_META } from "../lib/status";
import { Pill } from "./common";
import { Icon } from "./Icon";

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <span className="clock tnum" aria-label="Local time">
      {formatClock(now)}
    </span>
  );
}

function skipTo(id: string) {
  return (e: React.MouseEvent<HTMLAnchorElement>) => {
    const el = document.getElementById(id);
    if (!el) return;
    e.preventDefault();
    el.focus();
    el.scrollIntoView?.({ block: "nearest" });
  };
}

export function TopBar() {
  const { catalog, api } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const stream = useAppState((s) => s.stream.status);
  // The top bar always reflects the LIVE feed (never a replayed frame).
  const snap = live;
  const cfg = catalog.config?.config;
  const notLive = stream !== "live";
  const stateMeta = snap ? STATION_STATE_META[snap.station_state] : null;

  return (
    <header className="topbar" role="banner">
      <nav className="skip-links" aria-label="Skip links">
        <a href="#decision" className="skip-link" onClick={skipTo("decision")}>
          Skip to decision
        </a>
        <a href="#seats" className="skip-link" onClick={skipTo("seats")}>
          Skip to seats
        </a>
      </nav>
      <div className="tb-brand">
        <span className="wordmark">
          Clear<span>To</span>Dispatch
        </span>
        <span className="tb-sub">Visual verification · decision support</span>
      </div>
      <div className="tb-ride">
        <div className="tb-ride-name">{cfg?.ride_name ?? "Ride"}</div>
        <div className="tb-station">
          {cfg?.station_name ?? (catalog.backendUp === false ? "Backend offline" : "—")}
        </div>
      </div>
      <div className="tb-group">
        {snap && (
          <span className={`mode-pill mode-${snap.mode}`}>
            <Icon name={snap.mode === "SIMULATOR" ? "sim" : "video"} size={13} />
            {snap.mode}
          </span>
        )}
        {api.isMock && <span className="mode-pill mode-mock">MOCK DATA</span>}
        {snap && <Pill meta={CAMERA_STATUS_META[snap.health.camera_status]} size="sm" />}
        {snap && (
          <span className="tb-metrics tnum" aria-label="Camera rate and latency">
            {snap.health.camera_status !== "STALE" && snap.health.camera_status !== "FAILED" && (
              <span>
                Camera <b>{snap.health.fps.toFixed(0)}</b> fps
              </span>
            )}
            <span>
              frame <b>{formatMs(snap.health.frame_age_ms)}</b> old
            </span>
            <span className="tb-metric-proc">
              processing <b>{formatMs(snap.health.processing_ms)}</b>
            </span>
          </span>
        )}
      </div>
      <Clock />
      <div className="tb-state">
        {stateMeta ? (
          <span
            className={`state-pill tone-${notLive ? "stale" : stateMeta.tone} pat-${notLive ? "none" : stateMeta.pattern}`}
            aria-label={`Live station state ${stateMeta.label}${notLive ? ", not live" : ""}`}
          >
            <Icon name={stateMeta.icon} size={22} strokeWidth={2.6} />
            {stateMeta.label}
            {notLive && <small>NOT LIVE</small>}
            {replay && !notLive && <small>LIVE</small>}
          </span>
        ) : (
          <span className="state-pill tone-muted">NO DATA</span>
        )}
      </div>
    </header>
  );
}
