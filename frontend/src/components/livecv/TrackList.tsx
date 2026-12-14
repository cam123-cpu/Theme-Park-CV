import { useEffect, useState } from "react";
import type { OverlaySeatStatus, OverlayTrack } from "../../lib/contracts";
import { ATTR_NOTE, type VisionStore } from "../../lib/vision";
import { Icon } from "../Icon";
import { SEAT_STYLE, flagLabel } from "./draw";

const TONE: Record<OverlaySeatStatus, string> = {
  PASS: "ok",
  WARN: "warn",
  HOLD: "crit",
  UNKNOWN: "muted",
  EMPTY: "muted",
};

const collator = new Intl.Collator(undefined, { numeric: true });
const byId = (a: OverlayTrack, b: OverlayTrack) => collator.compare(a.track_id, b.track_id);

function Sparkline({ values }: { values: number[] }) {
  const w = 76;
  const h = 20;
  if (values.length < 2) return <svg className="lcv-spark" width={w} height={h} aria-hidden="true" />;
  const max = Math.max(60, ...values);
  const step = w / (values.length - 1);
  const pts = values
    .map((v, i) => `${(i * step).toFixed(1)},${(h - 2 - (v / max) * (h - 4)).toFixed(1)}`)
    .join(" ");
  return (
    <svg className="lcv-spark" width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
      <polyline points={`0,${h} ${pts} ${w},${h}`} className="lcv-spark-fill" />
      <polyline points={pts} className="lcv-spark-line" />
    </svg>
  );
}

/** Person/object tracks with speed sparklines and flag chips. Re-renders at 4 Hz, not per frame. */
export function TrackList({
  vision,
  selected,
  onSelect,
}: {
  vision: VisionStore;
  selected: string | null;
  onSelect(id: string | null): void;
}) {
  const [, setTick] = useState(0);
  useEffect(() => {
    const h = setInterval(() => setTick((n) => (n + 1) % 1e6), 250);
    return () => clearInterval(h);
  }, []);
  const o = vision.latest;
  const tracks = o?.tracks ?? [];
  const notes = (o?.notes ?? []).filter((n) => !ATTR_NOTE.test(n)).slice(0, 6);
  const seatStatus = new Map((o?.seats ?? []).map((s) => [s.seat_id, s.status]));
  const people = tracks.filter((t) => t.kind === "person").sort(byId);
  const objects = tracks.filter((t) => t.kind === "object").sort(byId);

  const row = (t: OverlayTrack) => {
    const speeds = vision.speeds.get(t.track_id) ?? [];
    const sp = Math.hypot(t.velocity[0], t.velocity[1]);
    const st = t.seat_id ? seatStatus.get(t.seat_id) : undefined;
    const sel = selected === t.track_id;
    const name = t.kind === "object" ? (t.article_class ?? t.label) : t.label;
    return (
      <li key={t.track_id}>
        <button
          type="button"
          className={`lcv-track ${sel ? "is-sel" : ""} ${t.flags.includes("lost") ? "is-lost" : ""}`}
          aria-pressed={sel}
          onClick={() => onSelect(sel ? null : t.track_id)}
          data-track={t.track_id}
        >
          <span className="lcv-track-top">
            <span className="lcv-track-id mono">{t.track_id}</span>
            <span className="lcv-track-name">{name}</span>
            <span className="lcv-track-speed tnum mono">{Math.round(sp)} px/s</span>
          </span>
          <span className="lcv-track-mid">
            <Sparkline values={speeds} />
            {t.seat_id && (
              <span className={`lcv-seat tone-${st ? TONE[st] : "muted"}`}>
                <Icon name={st ? SEAT_STYLE[st].icon : "question"} size={11} />
                {t.seat_id}
                {st ? ` · ${SEAT_STYLE[st].label}` : ""}
              </span>
            )}
          </span>
          {t.flags.length > 0 && (
            <span className="lcv-flags">
              {t.flags.map((f) => (
                <span key={f} className={`lcv-flag lcv-flag-${f}`}>
                  {flagLabel(f)}
                </span>
              ))}
            </span>
          )}
        </button>
      </li>
    );
  };

  return (
    <aside className="lcv-side" aria-label="Tracks">
      <div className="lcv-side-head">
        <span>Tracks</span>
        <span className="tnum muted">
          {people.length} people · {objects.length} objects
        </span>
      </div>
      {tracks.length === 0 ? (
        <p className="lcv-side-empty muted">No tracks in the latest overlay.</p>
      ) : (
        <div className="lcv-side-scroll">
          <ul className="lcv-tracks" aria-label="Person tracks">
            {people.map(row)}
          </ul>
          {objects.length > 0 && (
            <>
              <div className="lcv-side-sub">Objects</div>
              <ul className="lcv-tracks" aria-label="Object tracks">
                {objects.map(row)}
              </ul>
            </>
          )}
        </div>
      )}
      <div className="lcv-side-note">
        {notes.length > 0 && (
          <details className="lcv-notes-box">
            <summary>Overlay notes ({notes.length})</summary>
            <ul className="lcv-notes" aria-label="Overlay notes">
              {notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          </details>
        )}
        <p>
          Selecting a track highlights it on the frame. Flags are model observations; seat status comes from
          the backend.
        </p>
      </div>
    </aside>
  );
}
