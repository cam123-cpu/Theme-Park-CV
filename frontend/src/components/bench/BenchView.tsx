/**
 * Bench demo: what the lap bar, belt and phone models say about each seat, in plain words.
 * Display only. The station decision above it comes from the backend and ignores these scores.
 */
import { useEffect, useRef, useState } from "react";
import { useApp } from "../../lib/AppContext";
import type { StationSnapshot, VisionOverlay } from "../../lib/contracts";
import { useLivePicture } from "../../lib/useLivePicture";
import { useScreenOn } from "../../lib/useScreenOn";
import { Icon } from "../Icon";
import {
  beltReading,
  holdBlocked,
  personText,
  phoneReading,
  restraintReading,
  seatName,
  RECORDED,
  RECORDED_LABEL,
  WEBCAM_BACK,
  type BlockedMemory,
  type Reading,
} from "./readings";

export const BENCH_BANNER = "BENCH DEMO: UNVALIDATED MODEL, NOT A SAFETY DECISION";
const REFRESH_MS = 200;
const BIG_KEY = "ctd.bench.big";

/** Remembered for this browser tab only, so a reload during the demo does not change the screen. */
function readBig(): boolean {
  try {
    return window.sessionStorage.getItem(BIG_KEY) === "1";
  } catch {
    return false;
  }
}

/** Two places, rounded down: 0.996 shows as 0.99, and only a full 1 shows as 1.00. */
export const shownScore = (score: number) => (Math.floor(score * 100 + 1e-9) / 100).toFixed(2);

function Row({ label, r }: { label: string; r: Reading }) {
  return (
    <div className={`bench-row bench-${r.tone}`}>
      <dt>{label}</dt>
      <dd>
        <span className="bench-text">{r.text}</span>
        {(r.note || r.score !== null) && (
          <span className="bench-small">
            {r.note && <span className="bench-note">{r.note}</span>}
            {/* A raw model score, not a chance of being right: no percent sign, and never rounded up. */}
            {r.score !== null && <span className="bench-score tnum">score {shownScore(r.score)}</span>}
          </span>
        )}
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
  useScreenOn();
  const [big, setBig] = useState(readBig);
  useEffect(() => {
    try {
      window.sessionStorage.setItem(BIG_KEY, big ? "1" : "0");
    } catch {
      /* storage unavailable: a reload goes back to the normal view */
    }
  }, [big]);
  // Warnings that wait are a list of their own, and Big picture hides that one too.
  const open = snapshot.blocking_reasons.length + snapshot.pending_warnings.length;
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
    // "bench-big" also hides the station's own list and seat strip (styles.css). The decision above always stays.
    <div className={`bench ${big ? "bench-big" : ""}`}>
      <div className="bench-top">
        <div className="bench-banner" role="note">
          {BENCH_BANNER}
        </div>
        <button type="button" className="btn" onClick={() => setBig((b) => !b)}>
          {big ? "Normal view" : "Big picture"}
        </button>
      </div>
      {/* Never hidden without a word: how many reasons and waiting warnings there are, and where the list is. */}
      {big && open > 0 && (
        <p className="bench-open" role="note">
          {open === 1 ? "1 thing needs" : `${open} things need`} attention at this station. For the list, press Normal view.
        </p>
      )}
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
          {o?.notes.includes(RECORDED) && <p className="bench-recorded">{RECORDED_LABEL}</p>}
          {/* On the picture, because the picture is what he must look at. It takes no room from the seats. */}
          {!stale && o?.notes.includes(WEBCAM_BACK) && (
            <p className="bench-warn" role="alert">
              The webcam was lost and came back. Check that it is the right camera and that it still points at
              the seats. Then press Begin checks.
            </p>
          )}
        </div>
        <div className="bench-seats">
          {stale || !o ? (
            <p className="bench-wait" role="status">
              {snapshot.paused
                ? "Paused. Press Play in Demo controls."
                : "No live readings. Waiting for the camera…"}
            </p>
          ) : o.seats.length === 0 ? (
            <p className="bench-wait">No seats are mapped for this camera.</p>
          ) : (
            o.seats.map((s) => (
              <section key={s.seat_id} className="bench-seat" aria-label={seatName(s.seat_id)}>
                <h3>
                  <b>
                    {seatName(s.seat_id)} <small>{s.seat_id}</small>
                  </b>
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
