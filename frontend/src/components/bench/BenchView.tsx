/**
 * Bench demo: what the lap bar, belt and phone models say about each seat, in plain words.
 * Display only. The station decision above it comes from the backend and ignores these scores.
 */
import { useEffect, useState } from "react";
import { useApp } from "../../lib/AppContext";
import type { StationSnapshot, VisionOverlay } from "../../lib/contracts";
import { useVideoStream } from "../../lib/useVideoStream";
import { Icon } from "../Icon";
import { beltReading, phoneReading, restraintReading, type Reading } from "./readings";

export const BENCH_BANNER = "BENCH DEMO: UNVALIDATED MODEL, NOT A SAFETY DECISION";
const REFRESH_MS = 200;

function Row({ label, r }: { label: string; r: Reading }) {
  return (
    <div className={`bench-row bench-${r.tone}`}>
      <dt>{label}</dt>
      <dd>
        <span className="bench-text">{r.text}</span>
        {r.score !== null && <span className="bench-score tnum">{Math.round(r.score * 100)}%</span>}
        {r.note && <span className="bench-note">{r.note}</span>}
      </dd>
    </div>
  );
}

export function BenchView({ snapshot }: { snapshot: StationSnapshot }) {
  const { vision } = useApp();
  const [view, setView] = useState<{ o: VisionOverlay | null; stale: boolean }>(() => ({
    o: vision.latest,
    stale: vision.isStale(),
  }));
  const video = useVideoStream(snapshot);

  // Overlays arrive at up to 15 Hz; 5 Hz is plenty to read, and the timer also notices a dead stream.
  useEffect(() => {
    const id = setInterval(() => setView({ o: vision.latest, stale: vision.isStale() }), REFRESH_MS);
    return () => clearInterval(id);
  }, [vision]);

  const { o, stale } = view;
  return (
    <div className="bench">
      <div className="bench-banner" role="note">
        {BENCH_BANNER}
      </div>
      <div className="bench-body">
        <div className={`bench-video ${stale || !o ? "is-stale" : ""}`}>
          {video.url && !video.failed ? (
            <img key={video.url} ref={video.ref} src={video.url} alt="Annotated camera stream" onError={video.onError} />
          ) : (
            <div className="video-empty">
              <Icon name="video" size={28} />
              <p>Video stream unavailable. Check the backend video source.</p>
            </div>
          )}
        </div>
        <div className="bench-seats">
          {stale || !o ? (
            <p className="bench-wait" role="status">
              No live readings. Waiting for the camera…
            </p>
          ) : o.seats.length === 0 ? (
            <p className="bench-wait">No seats are mapped for this camera.</p>
          ) : (
            o.seats.map((s) => (
              <section key={s.seat_id} className="bench-seat" aria-label={`Seat ${s.seat_id}`}>
                <h3>
                  {s.seat_id}
                  <span>{s.readings?.blocked ? "Can't see" : s.occupant ? "Person in seat" : "No person detected"}</span>
                </h3>
                <dl>
                  <Row label="Lap bar" r={restraintReading(s)} />
                  <Row label="Belt" r={beltReading(s)} />
                  <Row label="Phone" r={phoneReading(s, o)} />
                </dl>
              </section>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
