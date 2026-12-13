import { useApp, useAppState } from "../lib/AppContext";
import { Icon } from "./Icon";

const STREAM_LABEL: Record<string, string> = {
  live: "LIVE",
  idle: "IDLE (NO RUN)",
  stale: "STALE",
  connecting: "CONNECTING",
  disconnected: "DISCONNECTED",
};

/** Always-visible disclaimer and stream status. Versions and health live in Details → System. */
export function Footer() {
  const { api } = useApp();
  const stream = useAppState((s) => s.stream);
  const snap = useAppState((s) => s.replay?.snapshot ?? s.live);
  return (
    <footer className="footer tnum" role="contentinfo">
      <span className={`stream-ind stream-${stream.status}`}>
        <Icon name="signal" size={12} /> Stream {api.isMock ? "MOCK" : STREAM_LABEL[stream.status]}
        {stream.status === "disconnected" && stream.nextRetryMs != null
          ? ` · retry ${Math.round(stream.nextRetryMs / 100) / 10}s (#${stream.attempts})`
          : ""}
      </span>
      {snap && (
        <span className="footer-ver" title="Policy / config">
          {snap.policy_version} · {snap.config_version}
        </span>
      )}
      <span className="footer-disclaimer" data-testid="footer-disclaimer">
        SIMULATED DISPATCH · DECISION SUPPORT ONLY · NOT A CERTIFIED SAFETY SYSTEM
      </span>
    </footer>
  );
}
