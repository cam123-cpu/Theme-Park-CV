import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import type { AuditEvent } from "../lib/contracts";
import { formatTime } from "../lib/format";
import { EVENT_FILTERS, EVENT_TYPE_LABEL, eventMatches, type EventFilter } from "../lib/status";
import { SourceBadge } from "./common";
import { Icon } from "./Icon";

export function Timeline() {
  const { enterReplay } = useApp();
  const events = useAppState((s) => s.events);
  const replay = useAppState((s) => s.replay);
  const replayLoading = useAppState((s) => s.replayLoading);
  const replayError = useAppState((s) => s.replayError);
  const [filter, setFilter] = useState<EventFilter>("all");
  const [newestFirst, setNewestFirst] = useState(true);
  const [follow, setFollow] = useState(true);
  const listRef = useRef<HTMLOListElement>(null);

  const filtered = useMemo(() => events.filter((e) => eventMatches(e.event_type, filter)), [events, filter]);
  const ordered = useMemo(() => (newestFirst ? [...filtered].reverse() : filtered), [filtered, newestFirst]);

  useEffect(() => {
    if (!follow || !listRef.current) return;
    const el = listRef.current;
    el.scrollTop = newestFirst ? 0 : el.scrollHeight;
  }, [ordered, follow, newestFirst]);

  const open = (e: AuditEvent) => {
    if (e.snapshot_id) void enterReplay(e.snapshot_id, e.seq);
  };

  return (
    <section className="panel timeline" aria-labelledby="tl-h">
      <header className="panel-head">
        <h2 id="tl-h">Audit timeline</h2>
        <div className="panel-head-right">
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => setNewestFirst((v) => !v)}
            aria-label={
              newestFirst
                ? "Order: newest first. Switch to chronological"
                : "Order: chronological. Switch to newest first"
            }
          >
            {newestFirst ? "Newest first" : "Chronological"}
          </button>
          <button
            type="button"
            className={`btn btn-xs ${follow ? "btn-on" : ""}`}
            aria-pressed={follow}
            onClick={() => setFollow((v) => !v)}
          >
            Follow live
          </button>
        </div>
      </header>
      <div className="tl-filters" role="group" aria-label="Filter events by type">
        {EVENT_FILTERS.map((f) => (
          <button
            key={f.id}
            type="button"
            className={`chip ${filter === f.id ? "chip-on" : ""}`}
            aria-pressed={filter === f.id}
            onClick={() => setFilter(f.id)}
          >
            {f.label}
          </button>
        ))}
        <span className="tl-count tnum muted">{filtered.length}</span>
      </div>
      {(replayLoading || replayError) && (
        <div className={`tl-status ${replayError ? "fb-bad" : ""}`} role="status">
          {replayLoading ? "Loading evidence snapshot…" : `Could not load snapshot: ${replayError}`}
        </div>
      )}
      <ol className="tl-list" ref={listRef} aria-label="Audit events">
        {ordered.length === 0 && <li className="tl-empty muted">No events yet.</li>}
        {ordered.map((e) => {
          const active = replay?.eventSeq === e.seq;
          const content = (
            <>
              <span className="tl-time tnum">{formatTime(e.timestamp)}</span>
              <span className={`tl-type tl-type-${e.event_type}`}>{EVENT_TYPE_LABEL[e.event_type]}</span>
              <SourceBadge source={e.source} compact />
              <span className="tl-summary">{e.summary}</span>
              {e.snapshot_id ? (
                <span className="tl-snap" title="Has evidence snapshot — click to replay">
                  <Icon name="replay" size={12} />
                </span>
              ) : (
                <span className="tl-snap" />
              )}
            </>
          );
          return (
            <li key={e.seq} className={active ? "is-active" : undefined}>
              {e.snapshot_id ? (
                <button
                  type="button"
                  className="tl-row tl-row-btn"
                  title={`${e.summary} — click to replay the evidence snapshot`}
                  onClick={() => open(e)}
                  aria-label={`Replay evidence for event ${e.seq}: ${e.summary}`}
                >
                  {content}
                </button>
              ) : (
                <div className="tl-row" title={e.summary}>
                  {content}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
