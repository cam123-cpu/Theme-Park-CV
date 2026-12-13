import { useApp, useAppState } from "../lib/AppContext";
import type { LooseArticleTrack, SeatView, StationCheck, StationSnapshot } from "../lib/contracts";
import { checksForSeat, formatConf, groupSeats, seatVerifying } from "../lib/format";
import {
  SECURED_SHORT,
  SECURED_STATE_META,
  checkMeta,
  humanize,
  isTrainAway,
  type StatusMeta,
} from "../lib/status";
import { Icon } from "./Icon";
import { useHoldPulse } from "./useHoldPulse";

const NOT_VERIFIED = new Set(["HOLD", "UNKNOWN", "FAULT"]);

/**
 * An empty seat whose only finding is a non-blocking WARN (e.g. its restraint is open).
 * Presentation only: the backend status (WARN) stays in the accessible name.
 */
function emptySeatWarnOnly(seat: SeatView, checks: StationCheck[]): boolean {
  if (seat.occupancy !== "EMPTY" || seat.status !== "WARN") return false;
  return checks.every(
    (c) =>
      !NOT_VERIFIED.has(c.status) && !(c.status === "WARN" && (c.blocks_dispatch || c.stability?.verifying)),
  );
}

const EMPTY_META: StatusMeta = { label: "EMPTY", icon: "dash", tone: "muted", pattern: "none" };

export function SeatCard({
  seat,
  snapshot,
  selected,
  pulse,
  onSelect,
}: {
  seat: SeatView;
  snapshot: StationSnapshot;
  selected: boolean;
  pulse?: boolean;
  onSelect(): void;
}) {
  const checks = checksForSeat(snapshot, seat);
  const verifyingRaw = seatVerifying(checks);
  const verifying = NOT_VERIFIED.has(seat.status) ? null : verifyingRaw;
  const emptyNote = emptySeatWarnOnly(seat, checks);
  const backendMeta = checkMeta(seat.status, { verifying: seat.status === "WARN" && !!verifying });
  const meta = emptyNote ? EMPTY_META : backendMeta;
  const tracks: LooseArticleTrack[] = snapshot.articles.filter(
    (a) => seat.articles.includes(a.track_id) || (a.seat_id === seat.seat_id && a.status !== "CLEARED"),
  );
  const empty = seat.occupancy === "EMPTY";
  const occCheck = checks.find((c) => c.kind === "occupancy");
  const occ = occCheck?.status === "UNKNOWN" ? "UNKNOWN" : humanize(seat.occupancy);
  const restraintOpen = seat.restraint === "OPEN" || seat.restraint === "PARTIAL";
  return (
    <button
      type="button"
      className={`seat-card tone-${meta.tone} pat-${meta.pattern} ${selected ? "is-selected" : ""} ${empty ? "is-empty" : ""} ${pulse ? "is-pulse" : ""}`}
      aria-pressed={selected}
      aria-label={`Seat ${seat.seat_id}: ${backendMeta.label}${emptyNote ? " (empty seat, non-blocking warning)" : ""}. ${seat.summary}`}
      onClick={onSelect}
      data-seat={seat.seat_id}
      data-testid={`seat-card-${seat.seat_id}`}
    >
      <span className="sc-head">
        <span className="sc-id mono">{seat.seat_id}</span>
        <span className={`sc-status tone-${meta.tone} ${meta.label.length > 6 ? "sc-status-long" : ""}`}>
          <Icon name={meta.icon} size={13} />
          {meta.label}
        </span>
      </span>
      <span className="sc-rows">
        <span className="sc-k">Occ</span>
        <span className={`sc-v ${occ === "UNKNOWN" ? "v-unk" : ""}`}>{occ}</span>
        <span className="sc-k">Bar</span>
        <span className={`sc-v ${restraintOpen ? (emptyNote ? "v-warn" : "v-bad") : ""}`}>
          {seat.restraint === "LOCKED" && <Icon name="lock" size={10} />} {humanize(seat.restraint)}
        </span>
        <span className="sc-k">Belt</span>
        <span className={`sc-v ${seat.belt === "UNBUCKLED" ? "v-bad" : ""}`}>
          {empty ? "—" : humanize(seat.belt)}
        </span>
        <span className="sc-k">Pose</span>
        <span className={`sc-v ${!empty && seat.posture !== "UPRIGHT" ? "v-bad" : ""}`}>
          {empty ? "—" : humanize(seat.posture)}
        </span>
        <span className="sc-k">Item</span>
        <span className="sc-v">
          {tracks.length === 0
            ? "none"
            : tracks.map((t) => (
                <span
                  key={t.track_id}
                  className={`sc-article tone-${SECURED_STATE_META[t.secured_state].tone}`}
                >
                  {t.article_class} · {SECURED_SHORT[t.secured_state]}
                </span>
              ))}
        </span>
      </span>
      <span className="sc-foot">
        {verifying ? (
          <span
            className="sc-progress"
            aria-label={`Verifying ${verifying.k} of ${verifying.n} stable frames`}
          >
            <span className="sc-progress-bar">
              <span style={{ width: `${(Math.min(verifying.k, verifying.n) / verifying.n) * 100}%` }} />
            </span>
            <span className="tnum">
              verifying {Math.min(verifying.k, verifying.n)}/{verifying.n}
            </span>
          </span>
        ) : emptyNote ? (
          <span className="sc-note-warn" title={seat.summary}>
            <Icon name="warn" size={10} />{" "}
            {restraintOpen ? "restraint open" : `restraint ${humanize(seat.restraint).toLowerCase()}`}
          </span>
        ) : (
          <span className="sc-summary" title={seat.summary}>
            {seat.summary}
          </span>
        )}
        {!emptyNote && <span className="sc-conf tnum">{formatConf(seat.confidence)}</span>}
      </span>
    </button>
  );
}

export function SeatGrid() {
  const { select } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const selection = useAppState((s) => s.selection);
  const isLiveFeed = useAppState((s) => s.replay === null && s.stream.status === "live");
  const snapshot = replay?.snapshot ?? live;
  const pulse = useHoldPulse(snapshot, isLiveFeed);
  if (!snapshot)
    return <section className="panel seat-grid-panel" aria-label="Seats" id="seats" tabIndex={-1} />;
  const groups = groupSeats(snapshot.seats);
  const selectedSeats = new Set<string>();
  if (selection?.kind === "seat")
    [selection.id, ...(selection.ids ?? [])].forEach((i) => selectedSeats.add(i));
  if (selection?.kind === "article") {
    const t = snapshot.articles.find((a) => a.track_id === selection.id);
    if (t?.seat_id) selectedSeats.add(t.seat_id);
    (selection.ids ?? []).forEach((i) => selectedSeats.add(i));
  }
  const passed = snapshot.seats.filter((s) => s.status === "PASS" || s.status === "NOT_APPLICABLE").length;
  const away = isTrainAway(snapshot.station_state);
  const untrusted = snapshot.decision === "FAULT";
  return (
    <section className="panel seat-grid-panel" aria-labelledby="seats-h" id="seats" tabIndex={-1}>
      <header className="panel-head">
        <h2 id="seats-h">Seats</h2>
        <div className="panel-head-right tnum">
          {away && (
            <span className="away-tag">
              {snapshot.station_state === "UNLOADING" ? "Unloading" : "Train away"}
            </span>
          )}
          <span className="muted">
            {passed}/{snapshot.seats.length} verified
          </span>
        </div>
      </header>
      {untrusted && (
        <div className="seat-untrusted" role="note">
          <Icon name="bolt" size={13} /> System FAULT — seat results below come from untrusted imagery and are
          shown dimmed. They do not indicate a verified pass.
        </div>
      )}
      <div
        className={`seat-grid ${untrusted ? "is-untrusted" : ""} ${away && !untrusted ? "is-away" : ""}`}
        role="list"
      >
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
                      pulse={!!pulse?.seats.has(s.seat_id)}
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
