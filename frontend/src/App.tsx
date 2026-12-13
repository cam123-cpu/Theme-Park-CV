import { ControlBar } from "./components/ControlBar";
import { DecisionPanel } from "./components/DecisionPanel";
import { EvidenceDrawer } from "./components/EvidenceDrawer";
import { Footer } from "./components/Footer";
import { ReplayBanner } from "./components/ReplayBanner";
import { SeatGrid } from "./components/SeatGrid";
import { StationChecks } from "./components/StationChecks";
import { StationView } from "./components/StationView";
import { StreamBanner } from "./components/StreamBanner";
import { Timeline } from "./components/Timeline";
import { TopBar } from "./components/TopBar";
import { useAppState } from "./lib/AppContext";

export function Dashboard() {
  const replay = useAppState((s) => s.replay !== null);
  const stale = useAppState((s) => s.replay === null && s.stream.status !== "live");
  return (
    <div className={`app ${replay ? "app-replay" : ""} ${stale ? "app-stale" : ""}`}>
      <TopBar />
      <ControlBar />
      <div className="banners">
        <StreamBanner />
        <ReplayBanner />
      </div>
      <main className="layout">
        <div className="col-main">
          <div className="row-top">
            <StationView />
            <StationChecks />
          </div>
          <SeatGrid />
        </div>
        <div className="col-side">
          <DecisionPanel />
          <Timeline />
        </div>
        <EvidenceDrawer />
      </main>
      <Footer />
    </div>
  );
}
