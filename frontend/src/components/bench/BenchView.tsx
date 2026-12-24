/**
 * Bench demo: what the lap bar, belt and phone models say about each seat, in plain words.
 * Display only. The station decision above it comes from the backend and ignores these scores.
 */
import { useEffect, useRef, useState } from "react";
import { useApp } from "../../lib/AppContext";
import type { StationSnapshot, VisionOverlay } from "../../lib/contracts";
import { useLivePicture } from "../../lib/useLivePicture";
import { Icon } from "../Icon";
import {
  beltReading,
  holdBlocked,
  personText,
  phoneReading,
  restraintReading,
  type BlockedMemory,
  type Reading,
} from "./readings";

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
  const picture = useLivePicture(snapshot);
  const blocked = useRef<BlockedMemory>(new Map());

  // Every overlay counts for "Can't see", also the ones that arrive between two looks of the timer below.
  useEffect(() => vision.subscribe((o, at) => void holdBlocked(o.seats, blocked.current, at)), [vision]);

  // Overlays arrive at up to 15 Hz; 5 Hz is plenty to read, and the timer also notices a dead stream.
  useEffect(() => {
    const id = setInterval(() => {
      const o = vision.latest;
      const steady = o && { ...o, seats: holdBlocked(o.seats, blocked.current, performance.now()) };
      setView({ o: steady, stale: vision.isStale() });
    }, REFRESH_MS);
    return () => clearInterval(id);
  }, [vision]);

  const { o, stale } = view;
  return (
    <div className="bench">
      <div className="bench-banner" role="note">
        {BENCH_BANNER}
      </div>
      <div className="bench-body">
        <div className={`bench-video ${stale || !o || picture.frozen ? "is-stale" : ""}`}>
          {picture.src ? (
            <>
              <img src={picture.src} alt="Annotated camera stream" />
              {picture.frozen && !stale && (
                <p className="bench-frozen" role="status">
                  Picture frozen. Reconnecting…
                </p>
              )}
            </>
          ) : (
            <div className="video-empty">
              <Icon name="video" size={28} />
              <p>No picture yet. Waiting for the camera…</p>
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
                  <span>{personText(s, o)}</span>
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
