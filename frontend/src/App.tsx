import { useEffect, useState } from "react";
import { AttentionPanel } from "./components/AttentionPanel";
import { DemoBar, useSwitchLatch } from "./components/ControlBar";
import { DetailsDrawer, type DetailsTab } from "./components/DetailsDrawer";
import { EvidenceDrawer } from "./components/EvidenceDrawer";
import { Footer } from "./components/Footer";
import { ReplayBanner } from "./components/ReplayBanner";
import { SeatGrid } from "./components/SeatGrid";
import { StationView } from "./components/StationView";
import { StatusHeader } from "./components/StatusHeader";
import { StreamBanner } from "./components/StreamBanner";
import { TopBar } from "./components/TopBar";
import { useAppState } from "./lib/AppContext";

const DEMO_KEY = "ctd.demoControls";

/** Hosted static preview build (VITE_DEMO_MOCK=1): sample snapshots, no backend. */
export const PREVIEW = import.meta.env.VITE_DEMO_MOCK === "1";

function readDemoPref(): boolean {
  try {
    const v = window.localStorage.getItem(DEMO_KEY);
    return v === null ? PREVIEW : v === "1";
  } catch {
    return PREVIEW;
  }
}

function PreviewBanner() {
  return (
    <div className="banner banner-preview" role="note">
      <strong>Online preview.</strong> These are hand-authored sample snapshots, not the live
      simulator or real camera output. Use <em>Demo controls → Scenario</em> or <em>Inject fault</em> to
      switch views. The full version (live simulator, multi-camera fusion, video mode, audit
      verification) runs locally.
    </div>
  );
}

/**
 * One primary screen: status header (state + primary actions), the station view as the
 * hero with a compact seat strip, and a single "What needs attention" list. Secondary
 * detail (timeline, checks, system, export) lives in the Details drawer; presenter-only
 * controls live in the Demo controls bar.
 */
export function Dashboard() {
  const replay = useAppState((s) => s.replay !== null);
  const stale = useAppState((s) => s.replay === null && s.stream.status !== "live");
  const [demoOpen, setDemoOpen] = useState<boolean>(readDemoPref);
  const [details, setDetails] = useState<DetailsTab | null>(null);
  useSwitchLatch();

  useEffect(() => {
    try {
      window.localStorage.setItem(DEMO_KEY, demoOpen ? "1" : "0");
    } catch {
      /* storage unavailable: preference is per-session only */
    }
  }, [demoOpen]);

  return (
    <div className={`app ${replay ? "app-replay" : ""} ${stale ? "app-stale" : ""}`}>
      <TopBar
        demoOpen={demoOpen}
        onToggleDemo={() => setDemoOpen((v) => !v)}
        detailsOpen={details !== null}
        onToggleDetails={() => setDetails((t) => (t === null ? "timeline" : null))}
      />
      {demoOpen && <DemoBar />}
      <div className="banners">
        {PREVIEW && <PreviewBanner />}
        <StreamBanner />
        <ReplayBanner />
      </div>
      <StatusHeader />
      <main className="stage">
        <div className="stage-main">
          <StationView />
          <SeatGrid />
          {details !== null && (
            <DetailsDrawer tab={details} onTab={setDetails} onClose={() => setDetails(null)} />
          )}
        </div>
        <AttentionPanel />
        <EvidenceDrawer />
      </main>
      <Footer />
    </div>
  );
}
