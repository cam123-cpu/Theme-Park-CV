import { useRef } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import { formatMs, shortHash } from "../lib/format";
import { CAMERA_STATUS_META } from "../lib/status";
import { KV, Pill } from "./common";
import { ExportArea } from "./ControlBar";
import { Icon } from "./Icon";
import { StationChecks } from "./StationChecks";
import { Timeline } from "./Timeline";

export type DetailsTab = "timeline" | "checks" | "system" | "export";

const TABS: { id: DetailsTab; label: string }[] = [
  { id: "timeline", label: "Timeline" },
  { id: "checks", label: "Checks" },
  { id: "system", label: "System" },
  { id: "export", label: "Export" },
];

/** Health and provenance of the current snapshot (System tab). */
export function SystemInfo() {
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const stream = useAppState((s) => s.stream.status);
  const events = useAppState((s) => s.events.length);
  const snap = replay?.snapshot ?? live;
  if (!snap) return <p className="muted">No snapshot yet.</p>;
  const h = snap.health;
  const camOk = h.camera_status !== "STALE" && h.camera_status !== "FAILED";
  return (
    <div className="system">
      <div className="system-head">
        <Pill meta={CAMERA_STATUS_META[h.camera_status]} size="sm" />
        <span className="muted tnum" aria-label="Camera rate and latency">
          {camOk && (
            <>
              Camera <b>{h.fps.toFixed(0)}</b> fps ·{" "}
            </>
          )}
          frame <b>{formatMs(h.frame_age_ms)}</b> old · processing <b>{formatMs(h.processing_ms)}</b>
        </span>
      </div>
      <dl className="kv-grid kv-grid-3">
        <KV k="Mode" v={snap.mode} />
        <KV k="Stream" v={stream.toUpperCase()} />
        <KV k="Inference" v={formatMs(h.inference_latency_ms)} mono />
        <KV k="Model" v={`${h.model_name} ${h.model_version}`} mono />
        <KV k="Model available" v={h.model_available ? "yes" : "NO"} />
        <KV k="Clients" v={h.stream_clients} mono />
        <KV k="Source" v={snap.source_version} mono />
        <KV k="Config" v={`${snap.config_version} #${shortHash(snap.config_hash)}`} mono />
        <KV k="Policy" v={snap.policy_version} mono />
        <KV k="Run" v={snap.run_id} mono />
        <KV k="Scenario" v={snap.scenario_id ?? "—"} mono />
        <KV k="Events loaded" v={events} mono />
        {snap.camera_ids && snap.camera_ids.length > 0 && (
          <KV k="Cameras" v={snap.camera_ids.join(", ")} mono />
        )}
      </dl>
    </div>
  );
}

export function DetailsDrawer({
  tab,
  onTab,
  onClose,
}: {
  tab: DetailsTab;
  onTab(t: DetailsTab): void;
  onClose(): void;
}) {
  const runId = useAppState((s) => s.runId);
  const { api } = useApp();
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const onKey = (e: React.KeyboardEvent) => {
    const i = TABS.findIndex((t) => t.id === tab);
    let next = -1;
    if (e.key === "ArrowRight") next = (i + 1) % TABS.length;
    else if (e.key === "ArrowLeft") next = (i - 1 + TABS.length) % TABS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = TABS.length - 1;
    if (next < 0) return;
    e.preventDefault();
    onTab(TABS[next].id);
    tabRefs.current[TABS[next].id]?.focus();
  };

  return (
    <section className="details" id="details-drawer" aria-label="Details">
      <header className="details-head">
        <div className="tabs" role="tablist" aria-label="Details" onKeyDown={onKey}>
          {TABS.map((t) => (
            <button
              key={t.id}
              ref={(el) => {
                tabRefs.current[t.id] = el;
              }}
              type="button"
              role="tab"
              id={`details-tab-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls="details-panel"
              tabIndex={tab === t.id ? 0 : -1}
              className={`tab ${tab === t.id ? "is-on" : ""}`}
              onClick={() => onTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <button type="button" className="btn btn-icon btn-quiet" aria-label="Close details" onClick={onClose}>
          <Icon name="close" size={15} />
        </button>
      </header>
      <div className="details-body" id="details-panel" role="tabpanel" aria-labelledby={`details-tab-${tab}`}>
        {tab === "timeline" && <Timeline />}
        {tab === "checks" && <StationChecks />}
        {tab === "system" && <SystemInfo />}
        {tab === "export" && (
          <div className="export-tab">
            <p className="muted">
              Audit export for the current run{runId ? ` (${runId})` : ""}. The hash chain is re-verified every 10 s.
            </p>
            <ExportArea runId={runId} />
            {api.isMock && <p className="muted small">Mock data — exports are not available.</p>}
          </div>
        )}
      </div>
    </section>
  );
}
