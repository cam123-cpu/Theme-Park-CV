import { useApp, useAppState } from "../lib/AppContext";
import type { LooseArticleTrack, SeatView, StationCheck, StationSnapshot } from "../lib/contracts";
import { checksForSeat, groupSeats, seatVerifying } from "../lib/format";
import { SECURED_SHORT, checkMeta, humanize, isTrainAway, type StatusMeta } from "../lib/status";
import { Icon } from "./Icon";
import { useHoldPulse } from "./useHoldPulse";

const NOT_VERIFIED = new Set(["HOLD", "UNKNOWN", "FAULT"]);

/**
 * An empty seat whose only finding is a non-blocking WARN (e.g. its restraint is open).
 * Presentation only: the backend status (WARN) stays in the accessible name.
 */
export function emptySeatWarnOnly(seat: SeatView, checks: StationCheck[]): boolean {
  if (seat.occupancy !== "EMPTY" || seat.status !== "WARN") return false;
  return checks.every(
    (c) => !NOT_VERIFIED.has(c.status) && !(c.status === "WARN" && (c.blocks_dispatch || c.stability?.verifying)),
  );
}

const EMPTY_META: StatusMeta = { label: "EMPTY", icon: "dash", tone: "muted", pattern: "none" };

/** Short findings for a seat that is not a plain pass (field values come from SeatView). */
function seatFindings(seat: SeatView, checks: StationCheck[], tracks: LooseArticleTrack[]): string[] {
  const out: string[] = [];
  const empty = seat.occupancy === "EMPTY";
  const occCheck = checks.find((c) => c.kind === "occupancy");
  if (occCheck?.status === "UNKNOWN" || seat.occupancy === "UNKNOWN") out.push("Occ UNKNOWN");
  if (seat.restraint !== "LOCKED") out.push(`Bar ${humanize(seat.restraint)}`);
  if (!empty && seat.belt !== "BUCKLED" && seat.belt !== "NOT_APPLICABLE") out.push(`Belt ${humanize(seat.belt)}`);
  if (!empty && seat.posture !== "UPRIGHT") out.push(humanize(seat.posture));
  for (const t of tracks) out.push(`${t.article_class} ${SECURED_SHORT[t.secured_state]}`);
  return out;
}

export function SeatCard({
  seat,
  snapshot,
  selected,
  pulse,
  away = false,
  onSelect,
}: {
  seat: SeatView;
  snapshot: StationSnapshot;
  selected: boolean;
  pulse?: boolean;
  /** Train away (on circuit / unloading): results are paused, keep the card quiet. */
  away?: boolean;
  onSelect(): void;
}) {
  const checks = checksForSeat(snapshot, seat);
  const verifyingRaw = seatVerifying(checks);
  const verifying = NOT_VERIFIED.has(seat.status) ? null : verifyingRaw;
  const emptyNote = emptySeatWarnOnly(seat, checks);
  const backendMeta = checkMeta(seat.status, { verifying: seat.status === "WARN" && !!verifying });
  const meta = emptyNote ? EMPTY_META : backendMeta;
  const tracks = snapshot.articles.filter(
    (a) => seat.articles.includes(a.track_id) || (a.seat_id === seat.seat_id && a.status !== "CLEARED"),
  );
  const empty = seat.occupancy === "EMPTY";
  const findings = seat.status === "PASS" && tracks.length === 0 ? [] : seatFindings(seat, checks, tracks);
  return (
    <button
      type="button"
      className={`seat-card tone-${meta.tone} pat-${meta.pattern} ${selected ? "is-selected" : ""} ${empty ? "is-empty" : ""} ${pulse ? "is-pulse" : ""}`}
      aria-pressed={selected}
      aria-label={`Seat ${seat.seat_id}: ${backendMeta.label}${emptyNote ? " (empty seat, non-blocking warning)" : ""}. ${seat.summary}`}
      onClick={onSelect}
      data-seat={seat.seat_id}
      data-testid={`seat-card-${seat.seat_id}`}
      title={seat.summary}
    >
      <span className="sc-head">
        <span className="sc-id mono">{seat.seat_id}</span>
        <span className={`sc-status tone-${meta.tone} ${meta.label.length > 5 ? "sc-status-long" : ""}`}>
          <Icon name={meta.icon} size={12} strokeWidth={2.6} />
          {meta.label}
        </span>
      </span>
      <span className="sc-detail">
        {verifying ? (
          <span className="sc-progress" aria-label={`Verifying ${verifying.k} of ${verifying.n} stable frames`}>
            <span className="sc-progress-bar">
              <span style={{ width: `${(Math.min(verifying.k, verifying.n) / verifying.n) * 100}%` }} />
            </span>
            <span className="tnum">
              {Math.min(verifying.k, verifying.n)}/{verifying.n}
            </span>
          </span>
        ) : emptyNote ? (
          <span className="sc-note">
            <Icon name="warn" size={10} /> restraint {humanize(seat.restraint).toLowerCase()}
          </span>
        ) : away ? (
          <span className="sc-quiet">Paused</span>
        ) : findings.length ? (
          <span className="sc-findings">{findings.join(" · ")}</span>
        ) : (
          <span className="sc-quiet">{empty ? "Empty" : "Occupied"}</span>
        )}
      </span>
    </button>
  );
}

/** Compact seat strip under the station view (mirrors the train: S1 top, S2 bottom). */
export function SeatGrid() {
  const { select } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const selection = useAppState((s) => s.selection);
  const isLiveFeed = useAppState((s) => s.replay === null && s.stream.status === "live");
  const snapshot = replay?.snapshot ?? live;
  const pulse = useHoldPulse(snapshot, isLiveFeed);
  if (!snapshot) return <section className="seats" aria-label="Seats" id="seats" tabIndex={-1} />;
  const groups = groupSeats(snapshot.seats);
  const selectedSeats = new Set<string>();
  if (selection?.kind === "seat") [selection.id, ...(selection.ids ?? [])].forEach((i) => selectedSeats.add(i));
  if (selection?.kind === "article") {
    const t = snapshot.articles.find((a) => a.track_id === selection.id);
    if (t?.seat_id) selectedSeats.add(t.seat_id);
    (selection.ids ?? []).forEach((i) => selectedSeats.add(i));
  }
  const passed = snapshot.seats.filter((s) => s.status === "PASS" || s.status === "NOT_APPLICABLE").length;
  const away = isTrainAway(snapshot.station_state);
  const untrusted = snapshot.decision === "FAULT";
  return (
    <section className="seats" aria-labelledby="seats-h" id="seats" tabIndex={-1}>
      <header className="seats-head">
        <h2 id="seats-h">Seats</h2>
        <div className="panel-head-right tnum">
          {passed}/{snapshot.seats.length} verified
        </div>
        {away && (
          <span className="away-tag">{snapshot.station_state === "UNLOADING" ? "Unloading" : "Train away"}</span>
        )}
        {untrusted && (
          <span className="seat-untrusted" role="note">
            <Icon name="bolt" size={12} /> System FAULT — seat results come from untrusted imagery (dimmed), not a
            verified pass.
          </span>
        )}
      </header>
      <div
        className={`seat-strip ${untrusted ? "is-untrusted" : ""} ${away && !untrusted ? "is-away" : ""}`}
        role="list"
      >
        {groups.map((g) => (
          <div key={g.car} className="car-group" role="listitem" aria-label={`Car ${g.car}`}>
            <div className="car-title">Car {g.car}</div>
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
                      away={away}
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
