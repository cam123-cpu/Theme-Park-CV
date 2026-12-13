import { useApp, useAppState } from "../lib/AppContext";
import type { LooseArticleTrack, SeatView, StationSnapshot } from "../lib/contracts";
import { checksForSeat, formatConf, groupSeats, seatVerifying } from "../lib/format";
import { SECURED_STATE_META, checkMeta, humanize } from "../lib/status";
import { Icon } from "./Icon";

export function SeatCard({
  seat,
  snapshot,
  selected,
  onSelect,
}: {
  seat: SeatView;
  snapshot: StationSnapshot;
  selected: boolean;
  onSelect(): void;
}) {
  const checks = checksForSeat(snapshot, seat);
  const verifying = seatVerifying(checks);
  const meta = checkMeta(seat.status, { verifying: seat.status === "WARN" && !!verifying });
  const tracks: LooseArticleTrack[] = snapshot.articles.filter(
    (a) => seat.articles.includes(a.track_id) || (a.seat_id === seat.seat_id && a.status !== "CLEARED"),
  );
  const empty = seat.occupancy === "EMPTY";
  return (
    <button
      type="button"
      className={`seat-card tone-${meta.tone} pat-${meta.pattern} ${selected ? "is-selected" : ""} ${empty ? "is-empty" : ""}`}
      aria-pressed={selected}
      aria-label={`Seat ${seat.seat_id}: ${meta.label}. ${seat.summary}`}
      onClick={onSelect}
      data-seat={seat.seat_id}
    >
      <span className="sc-head">
        <span className="sc-id mono">{seat.seat_id}</span>
        <span className={`sc-status tone-${meta.tone}`}>
          <Icon name={meta.icon} size={13} />
          {meta.label}
        </span>
      </span>
      <span className="sc-rows">
        <span className="sc-k">Occ</span>
        <span className="sc-v">{humanize(seat.occupancy)}</span>
        <span className="sc-k">Bar</span>
        <span className={`sc-v ${seat.restraint === "OPEN" || seat.restraint === "PARTIAL" ? "v-bad" : ""}`}>
          {seat.restraint === "LOCKED" && <Icon name="lock" size={10} />} {humanize(seat.restraint)}
        </span>
        <span className="sc-k">Belt</span>
        <span className={`sc-v ${seat.belt === "UNBUCKLED" ? "v-bad" : ""}`}>{empty ? "—" : humanize(seat.belt)}</span>
        <span className="sc-k">Pose</span>
        <span className={`sc-v ${!empty && seat.posture !== "UPRIGHT" ? "v-bad" : ""}`}>{empty ? "—" : humanize(seat.posture)}</span>
        <span className="sc-k">Item</span>
        <span className="sc-v">
          {tracks.length === 0
            ? "none"
            : tracks.map((t) => (
                <span key={t.track_id} className={`sc-article tone-${SECURED_STATE_META[t.secured_state].tone}`}>
                  {t.article_class} · {SECURED_STATE_META[t.secured_state].label.split(" ")[0]}
                </span>
              ))}
        </span>
      </span>
      <span className="sc-foot">
        {verifying ? (
          <span className="sc-progress" aria-label={`Verifying ${verifying.k} of ${verifying.n} stable frames`}>
            <span className="sc-progress-bar">
              <span style={{ width: `${(verifying.k / verifying.n) * 100}%` }} />
            </span>
            <span className="tnum">
              verifying {verifying.k}/{verifying.n}
            </span>
          </span>
        ) : (
          <span className="sc-summary" title={seat.summary}>
            {seat.summary}
          </span>
        )}
        <span className="sc-conf tnum">{formatConf(seat.confidence)}</span>
      </span>
    </button>
  );
}

export function SeatGrid() {
  const { select } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const selection = useAppState((s) => s.selection);
  const snapshot = replay?.snapshot ?? live;
  if (!snapshot) return <section className="panel seat-grid-panel" aria-label="Seats" />;
  const groups = groupSeats(snapshot.seats);
  const selectedSeats = new Set<string>();
  if (selection?.kind === "seat") [selection.id, ...(selection.ids ?? [])].forEach((i) => selectedSeats.add(i));
  if (selection?.kind === "article") {
    const t = snapshot.articles.find((a) => a.track_id === selection.id);
    if (t?.seat_id) selectedSeats.add(t.seat_id);
    (selection.ids ?? []).forEach((i) => selectedSeats.add(i));
  }
  const passed = snapshot.seats.filter((s) => s.status === "PASS" || s.status === "NOT_APPLICABLE").length;
  return (
    <section className="panel seat-grid-panel" aria-labelledby="seats-h">
      <header className="panel-head">
        <h2 id="seats-h">Seats</h2>
        <div className="panel-head-right tnum">
          <span className="muted">
            {passed}/{snapshot.seats.length} verified
          </span>
        </div>
      </header>
      {snapshot.decision === "FAULT" && (
        <div className="seat-untrusted" role="note">
          <Icon name="bolt" size={13} /> System FAULT — seat results below come from untrusted imagery and are shown
          dimmed. They do not indicate a verified pass.
        </div>
      )}
      <div className={`seat-grid ${snapshot.decision === "FAULT" ? "is-untrusted" : ""}`} role="list">
        {groups.map((g) => (
          <div key={g.car} className="car-group" role="listitem" aria-label={`Car ${g.car}`}>
            <div className="car-title">
              CAR {g.car} <span className="car-rows-hint">R1 · R2 →</span>
            </div>
            <div className="car-rows">
              {g.rows.map((r) => (
                <div key={r.row} className="row-group" aria-label={`Car ${g.car} row ${r.row}`}>
                  {r.seats.map((s) => (
                    <SeatCard
                      key={s.seat_id}
                      seat={s}
                      snapshot={snapshot}
                      selected={selectedSeats.has(s.seat_id)}
                      onSelect={() => select({ kind: "seat", id: s.seat_id })}
                    />
                  ))}
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
