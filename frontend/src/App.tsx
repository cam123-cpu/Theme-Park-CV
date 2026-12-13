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

function readDemoPref(): boolean {
  try {
    return window.localStorage.getItem(DEMO_KEY) === "1";
  } catch {
    return false;
  }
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
