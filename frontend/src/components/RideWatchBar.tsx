/** The pass counter and shake check (scripts/ride_watch.py), which runs beside the app. Display only. */
import { useEffect, useState } from "react";
import type { RideWatchNow } from "../lib/contracts";
import { useApp } from "../lib/AppContext";

const EVERY_MS = 3000;

export function RideWatchLine({ w }: { w: RideWatchNow }) {
  return (
    <p className="ride-data ride-watch" aria-label={`Ride watch ${w.name}`}>
      <span>
        Ride watch <b>{w.name}</b>
      </span>
      <span>
        Passes <b className="tnum">{w.passes}</b>
      </span>
      {w.running && w.lost && (
        <span className="ride-alarm" role="alert">
          The camera does not see the track: trains are not counted now
        </span>
      )}
      {w.unsure > 0 && (
        <span className="ride-lost">
          Not sure <b className="tnum">{w.unsure}</b> more times
        </span>
      )}
      {w.not_watched_s >= 1 && (
        <span className="ride-lost">
          Could not see the track for{" "}
          <b className="tnum">{w.not_watched_s < 120 ? `${Math.round(w.not_watched_s)} s` : `${Math.round(w.not_watched_s / 60)} min`}</b>
        </span>
      )}
      {w.running && w.slow && <span className="ride-lost">Few pictures a second: a very fast train can be missed</span>}
      {w.not_saved > 0 && (
        <span className="ride-lost">Table not saved: {w.running ? "close it in Excel" : `${w.not_saved} lines are missing`}</span>
      )}
      {w.per_hour !== null && (
        <span>
          About <b className="tnum">{Math.round(w.per_hour)}</b> an hour
        </span>
      )}
      {w.shake !== null && (
        <span>
          Last shake <b className="tnum">{w.shake.toFixed(2)} px</b>
        </span>
      )}
      {/* Never green, and never "fine": it only compares the ride with itself. */}
      {w.word === "LEARNING" && <span>Shake: still learning what is normal</span>}
      {w.word === "AS USUAL" && <span>Shake: as usual. Not an inspection</span>}
      {w.word === "NOT MEASURED" && <span>Shake: the last pass could not be measured</span>}
      {w.word === "CHECKING" && <b>Shook more this time: checking the next passes</b>}
      {w.word === "MORE THAN USUAL" && (
        <span className="ride-alarm" role="alert">
          Shakes more than usual: have it inspected
        </span>
      )}
      {w.source === "clip" && <span>Recorded clip</span>}
      {!w.running && (
        <span className="ride-lost">Not watching now. Last: {new Date(w.updated * 1000).toLocaleTimeString()}</span>
      )}
    </p>
  );
}

export function RideWatchBar() {
  const { api } = useApp();
  const [watches, setWatches] = useState<RideWatchNow[]>([]);
  const [lost, setLost] = useState(false);
  useEffect(() => {
    let over = false;
    const look = () =>
      api.rideWatch().then(
        (w) => {
          if (over) return;
          setWatches(w);
          setLost(false);
        },
        () => !over && setLost(true),
      );
    void look();
    const id = setInterval(look, EVERY_MS);
    return () => {
      over = true;
      clearInterval(id);
    };
  }, [api]);
  return (
    <>
      {watches.map((w) => (
        <RideWatchLine key={w.name} w={lost ? { ...w, running: false } : w} />
      ))}
    </>
  );
}
