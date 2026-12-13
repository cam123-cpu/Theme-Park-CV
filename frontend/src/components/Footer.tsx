import { useApp, useAppState } from "../lib/AppContext";
import { formatMs, shortHash } from "../lib/format";
import { Icon } from "./Icon";

const STREAM_LABEL: Record<string, string> = {
  live: "LIVE",
  idle: "IDLE (NO RUN)",
  stale: "STALE",
  connecting: "CONNECTING",
  disconnected: "DISCONNECTED",
};

export function Footer() {
  const { api } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const stream = useAppState((s) => s.stream);
  const events = useAppState((s) => s.events.length);
  const snap = replay?.snapshot ?? live;
  return (
    <footer className="footer tnum" role="contentinfo">
      <span className="footer-disclaimer" data-testid="footer-disclaimer">
        SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A CERTIFIED SAFETY SYSTEM
      </span>
      <div className="footer-items">
        <span className={`stream-ind stream-${stream.status}`}>
          <Icon name="signal" size={12} /> <b>STREAM</b> {api.isMock ? "MOCK" : STREAM_LABEL[stream.status]}
          {stream.status === "disconnected" && stream.nextRetryMs != null
            ? ` · retry ${Math.round(stream.nextRetryMs / 100) / 10}s (#${stream.attempts})`
            : ""}
        </span>
        <span title="Source / model version">
          <b>SRC</b> {snap?.source_version ?? "—"}
        </span>
        <span title="Model">
          <b>MODEL</b> {snap ? `${snap.health.model_name} ${snap.health.model_version}` : "—"}
          {snap && !snap.health.model_available ? " (UNAVAILABLE)" : ""}
        </span>
        <span title={snap?.config_hash ?? ""}>
          <b>CONFIG</b> {snap?.config_version ?? "—"} #{shortHash(snap?.config_hash)}
        </span>
        <span>
          <b>POLICY</b> {snap?.policy_version ?? "—"}
        </span>
        <span className="ft-narrow-hide">
          <b>FRAME AGE</b> {formatMs(snap?.health.frame_age_ms)}
        </span>
        <span className="ft-narrow-hide">
          <b>PROC</b> {formatMs(snap?.health.processing_ms)}
        </span>
        <span className="ft-narrow-hide">
          <b>CLIENTS</b> {snap?.health.stream_clients ?? "—"}
        </span>
        <span className="ft-narrow-hide">
          <b>EVENTS</b> {events}
        </span>
      </div>
    </footer>
  );
}
