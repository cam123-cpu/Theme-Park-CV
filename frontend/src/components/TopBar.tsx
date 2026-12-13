import { useEffect, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import { formatClock } from "../lib/format";
import { STATION_STATE_META } from "../lib/status";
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

export interface TopBarProps {
  demoOpen?: boolean;
  onToggleDemo?(): void;
  detailsOpen?: boolean;
  onToggleDetails?(): void;
}

export function TopBar({ demoOpen = false, onToggleDemo, detailsOpen = false, onToggleDetails }: TopBarProps) {
  const { catalog, api, reloadCatalog } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const stream = useAppState((s) => s.stream.status);
  // The live chip always reflects the LIVE feed (never a replayed frame).
  const cfg = catalog.config?.config;
  const notLive = stream !== "live";
  const stateMeta = live ? STATION_STATE_META[live.station_state] : null;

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
      <span className="wordmark">
        Clear<span>To</span>Dispatch
      </span>
      <span className="tb-ride">
        {cfg?.ride_name ?? "Ride"}
        <span className="tb-sep" aria-hidden>
          /
        </span>
        {cfg?.station_name ?? (catalog.backendUp === false ? "Backend offline" : "—")}
      </span>
      {live && (
        <span className="tb-mode">
          <Icon name={live.mode === "SIMULATOR" ? "sim" : "video"} size={13} />
          {live.mode === "SIMULATOR" ? "Simulator" : "Video"}
        </span>
      )}
      {api.isMock && <span className="tb-mode tb-mock">Mock data</span>}
      <span className="tb-spacer" />
      {catalog.backendUp === false && !api.isMock && (
        <button type="button" className="btn btn-sm btn-warn" onClick={reloadCatalog} title={catalog.error ?? undefined}>
          Backend offline — retry
        </button>
      )}
      {stateMeta ? (
        <span
          className={`live-chip tone-${notLive ? "stale" : stateMeta.tone}`}
          aria-label={`Live station state ${stateMeta.label}${notLive ? ", not live" : ""}`}
        >
          <Icon name={stateMeta.icon} size={13} strokeWidth={2.6} />
          {stateMeta.label}
          {notLive && <small>NOT LIVE</small>}
          {replay && !notLive && <small>LIVE</small>}
        </span>
      ) : (
        <span className="live-chip tone-muted">NO DATA</span>
      )}
      <Clock />
      <button
        type="button"
        className={`btn btn-quiet ${detailsOpen ? "btn-on" : ""}`}
        aria-expanded={detailsOpen}
        aria-controls="details-drawer"
        onClick={onToggleDetails}
      >
        <Icon name="file" size={14} /> Details
      </button>
      <button
        type="button"
        className={`btn btn-quiet ${demoOpen ? "btn-on" : ""}`}
        aria-expanded={demoOpen}
        aria-controls="demo-bar"
        onClick={onToggleDemo}
      >
        <Icon name="sim" size={14} /> Demo controls
      </button>
    </header>
  );
}
