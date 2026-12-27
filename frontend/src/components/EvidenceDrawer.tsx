import { useEffect, useRef } from "react";
import { snapshotJpgUrl } from "../lib/api";
import { useApp, useAppState } from "../lib/AppContext";
import type { ConfidencePoint, LooseArticleTrack, StationCheck, StationSnapshot } from "../lib/contracts";
import { checksForSeat, evidenceForCheck, formatConf, formatTime, stabilityText } from "../lib/format";
import {
  ARTICLE_STATUS_META,
  CHECK_STATUS_META,
  SECURED_STATE_META,
  articleWhere,
  humanize,
  humanizeText,
  checkMeta,
  isInTransit,
} from "../lib/status";
import type { Selection } from "../lib/store";
import { CheckStatusPill, KV, Pill, SourceBadge } from "./common";
import { Icon } from "./Icon";

export function Sparkline({
  points,
  width = 260,
  height = 48,
  thresholds = [],
}: {
  points: ConfidencePoint[];
  width?: number;
  height?: number;
  thresholds?: { v: number; label: string }[];
}) {
  if (points.length === 0) return <div className="muted">No confidence history</div>;
  const t0 = points[0].t;
  const t1 = points[points.length - 1].t;
  const span = Math.max(1e-6, t1 - t0);
  const pad = 3;
  const x = (t: number) => pad + ((t - t0) / span) * (width - pad * 2);
  const y = (c: number) => height - pad - Math.max(0, Math.min(1, c)) * (height - pad * 2);
  const d = points
    .map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)} ${y(p.confidence).toFixed(1)}`)
    .join(" ");
  const last = points[points.length - 1];
  return (
    <svg
      className="sparkline"
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Confidence history, ${points.length} points, latest ${last.confidence.toFixed(2)}`}
    >
      <rect x={0} y={0} width={width} height={height} className="spark-bg" />
      {thresholds.map((th) => (
        <g key={th.label}>
          <line x1={0} x2={width} y1={y(th.v)} y2={y(th.v)} className="spark-th" />
          <text x={width - 3} y={y(th.v) - 2} textAnchor="end" className="spark-th-label">
            {th.label} {th.v}
          </text>
        </g>
      ))}
      <path d={d} className="spark-line" />
      <circle cx={x(last.t)} cy={y(last.confidence)} r={2.8} className="spark-dot" />
    </svg>
  );
}

/**
 * Evidence snapshot for a check: the check's own evidence snapshot if the backend set
 * one, else the snapshot stored with the latest audit event about the check.
 */
function CheckEvidence({ c }: { c: StationCheck }) {
  const { enterReplay } = useApp();
  const runId = useAppState((s) => s.runId);
  const events = useAppState((s) => s.events);
  const replaying = useAppState((s) => s.replay?.snapshotId ?? null);
  const mode = useAppState((s) => (s.replay?.snapshot ?? s.live)?.mode);
  const own = c.evidence?.snapshot_id ?? null;
  const ev = evidenceForCheck(events, c.check_id);
  const snapshotId = own ?? ev?.snapshotId ?? null;
  if (!snapshotId) {
    return (
      <div className="cc-evidence cc-evidence-none muted" data-testid="evidence-none">
        <Icon name="camera" size={12} /> Live frame — no stored snapshot yet
      </div>
    );
  }
  const current = replaying === snapshotId;
  const frame = own ? c.evidence?.frame_id : ev?.frameId;
  return (
    <div className="cc-evidence">
      <button
        type="button"
        className="btn btn-sm btn-evidence"
        disabled={current}
        onClick={() => void enterReplay(snapshotId, own ? null : (ev?.eventSeq ?? null))}
      >
        <Icon name="replay" size={13} /> {current ? "Showing evidence snapshot" : "Replay evidence snapshot"}
      </button>
      <span className="muted small tnum">
        {frame != null ? `frame ${frame}` : snapshotId}
        {!own && ev?.toStatus ? ` · when it went ${ev.toStatus}` : ""}
        {!own && ev && !ev.latest ? " (earlier event)" : ""}
      </span>
      {mode === "VIDEO" && runId && (
        <a className="link-btn" href={snapshotJpgUrl(runId, snapshotId)} target="_blank" rel="noreferrer">
          <Icon name="camera" size={12} /> frame JPEG
        </a>
      )}
    </div>
  );
}

export function CheckCard({ c, focus }: { c: StationCheck; focus?: boolean }) {
  return (
    <article
      className={`check-card ${focus ? "is-focus" : ""}`}
      aria-label={`Check ${c.check_id}`}
      data-focus={focus ? "true" : undefined}
    >
      <header>
        <CheckStatusPill status={c.status} check={c} size="sm" />
        <span className="cc-name">{c.name}</span>
      </header>
      <div className="cc-src">
        <SourceBadge source={c.source} />
      </div>
      <div className="cc-id mono">{c.check_id}</div>
      <p className="cc-expl">{humanizeText(c.explanation)}</p>
      {c.status !== "PASS" && c.status !== "NOT_APPLICABLE" && (
        <p className="cc-action">
          <Icon name="arrow" size={11} /> {humanizeText(c.recommended_action)}
        </p>
      )}
      <CheckEvidence c={c} />
      <dl className="kv-grid">
        <KV k="Confidence" v={formatConf(c.confidence)} mono />
        <KV k="Raw status" v={CHECK_STATUS_META[c.raw_status].label} />
        <KV k="Severity" v={c.severity} />
        <KV k="Blocks dispatch" v={c.blocks_dispatch ? "YES" : "no"} />
        <KV k="Rule" v={c.rule_id} mono />
        <KV k="Policy" v={c.policy_version} mono />
        <KV k="Stability" v={stabilityText(c.stability)} mono />
        <KV k="Frame" v={`${c.frame_id} @ ${formatTime(c.timestamp)}`} mono />
        {c.candidate_seats.length > 0 && <KV k="Candidates" v={c.candidate_seats.join(", ")} mono />}
      </dl>
      {c.views && c.views.length > 0 && (
        <table className="hist cc-views" aria-label={`Camera views for ${c.check_id}`}>
          <thead>
            <tr>
              <th>Camera</th>
              <th>Status</th>
              <th>Conf</th>
              <th>Usable</th>
              <th>Note</th>
            </tr>
          </thead>
          <tbody>
            {c.views.map((v) => {
              const vm = CHECK_STATUS_META[v.status] ?? CHECK_STATUS_META.UNKNOWN;
              return (
                <tr key={v.camera_id}>
                  <td className="mono">{v.camera_id}</td>
                  <td className={`txt-tone tone-${vm.tone}`}>
                    <Icon name={vm.icon} size={11} /> {vm.label}
                  </td>
                  <td className="tnum">{formatConf(v.confidence)}</td>
                  <td>{v.usable ? "yes" : "no"}</td>
                  <td>{v.note ?? "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {c.evidence?.note && <p className="cc-note">Note: {c.evidence.note}</p>}
    </article>
  );
}

export function ArticleDetail({ t }: { t: LooseArticleTrack }) {
  const { catalog } = useApp();
  const th = (
    catalog.config?.config as { loose_articles?: { thresholds?: Record<string, number> } } | undefined
  )?.loose_articles?.thresholds;
  const thresholds = [
    { v: th?.immediate_hold_conf ?? 0.75, label: "hold" },
    { v: th?.detect_min_conf ?? 0.25, label: "detect" },
  ];
  const sm = ARTICLE_STATUS_META[t.status];
  const sec = SECURED_STATE_META[t.secured_state];
  const ambiguous = t.candidate_seats.length > 1;
  return (
    <article className="article-detail" aria-label={`Article ${t.track_id}`}>
      <header>
        <Pill meta={sm} size="sm" />
        <span className="cc-name">
          {t.article_class} <span className="muted">({t.raw_label})</span>
        </span>
      </header>
      <div className="cc-src">
        <SourceBadge source={t.source} />
      </div>
      <div className="cc-id mono">{t.track_id}</div>
      <p className="cc-expl">{humanizeText(t.explanation)}</p>
      <dl className="kv-grid">
        <KV k="Secured" v={<span className={`txt-${sec.tone}`}>{sec.label}</span>} />
        <KV
          k="Location"
          v={isInTransit(t) ? <strong className="txt-warn">IN TRANSIT</strong> : articleWhere(t)}
        />
        <KV
          k="Association"
          v={
            ambiguous ? (
              <span className="txt-warn">AMBIGUOUS: {t.candidate_seats.join(" / ")}</span>
            ) : (
              (t.seat_id ?? "no seat")
            )
          }
          mono
        />
        <KV
          k="Zone"
          v={t.zone_id ? `${humanizeText(t.zone_id)} (${humanize(t.zone_type).toLowerCase()})` : "—"}
        />
        <KV k="Confidence" v={formatConf(t.confidence)} mono />
        <KV k="Blocks dispatch" v={t.blocks_dispatch ? "YES" : "no"} />
        <KV k="First seen" v={formatTime(t.first_seen)} mono />
        <KV k="Last seen" v={formatTime(t.last_seen)} mono />
        <KV k="Persistence" v={`${t.persistence_frames} frames`} mono />
        <KV k="Clear streak" v={`${t.stable_clear_frames} frames`} mono />
        <KV k="Policy rule" v={t.policy_rule} mono />
        <KV k="Resolution" v={t.operator_resolution ? humanize(t.operator_resolution) : "none"} />
        <KV k="Rider track" v={t.rider_track_id ?? "—"} mono />
        <KV k="Source object" v={t.source_object_id ?? "—"} mono />
      </dl>
      <div className="sub-h">Confidence history</div>
      <Sparkline points={t.confidence_history} thresholds={thresholds} />
      {t.clear_actions.length > 0 && (
        <>
          <div className="sub-h">What clears it</div>
          <ul className="bullets">
            {t.clear_actions.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
        </>
      )}
      {t.needs_human_confirmation && <p className="txt-warn">Needs human confirmation.</p>}
      <div className="sub-h">Transition history</div>
      {/* an object's first step has no "from"; without it, older steps were left out to keep the live messages small */}
      {t.history.length > 0 && t.history[0].from_status != null && (
        <div className="muted">Older steps are in the event log.</div>
      )}
      {t.history.length === 0 ? (
        <div className="muted">No transitions recorded.</div>
      ) : (
        <table className="hist">
          <thead>
            <tr>
              <th>Time</th>
              <th>Status</th>
              <th>State / location</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>
            {t.history.map((h, i) => (
              <tr key={i}>
                <td className="tnum">{formatTime(h.t)}</td>
                <td>
                  {h.from_status ? `${humanize(h.from_status)} → ` : ""}
                  <strong>{humanize(h.to_status)}</strong>
                </td>
                <td>
                  {humanize(h.to_state)} · {humanize(h.to_location).toLowerCase()}
                </td>
                <td>{h.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {t.evidence_frame_id != null && <div className="muted tnum">Evidence frame {t.evidence_frame_id}</div>}
    </article>
  );
}

const SEVERITY_ORDER: Record<string, number> = {
  FAULT: 0,
  HOLD: 1,
  UNKNOWN: 2,
  WARN: 3,
  PASS: 4,
  NOT_APPLICABLE: 5,
};

function isProblem(c: StationCheck): boolean {
  return c.status !== "PASS" && c.status !== "NOT_APPLICABLE";
}

/** Focused check first, then blocking checks, then by severity (stable otherwise). */
function sortChecks(checks: StationCheck[], focusId: string | undefined): StationCheck[] {
  const rank = (c: StationCheck) =>
    c.check_id === focusId ? -2 : c.blocks_dispatch && isProblem(c) ? -1 : (SEVERITY_ORDER[c.status] ?? 9);
  return checks
    .map((c, i) => ({ c, i }))
    .sort((a, b) => rank(a.c) - rank(b.c) || a.i - b.i)
    .map((x) => x.c);
}

function relatedChecks(sel: Selection, snap: StationSnapshot): StationCheck[] {
  const by = (pred: (c: StationCheck) => boolean) => snap.checks.filter(pred);
  switch (sel.kind) {
    case "check":
      return by((c) => c.check_id === sel.id);
    case "gate":
      return by((c) => c.kind === "gate" && c.subject_id === sel.id);
    case "zone":
      return by(
        (c) => c.kind === "restricted_zone" || c.kind === "platform_objects" || c.check_id === sel.checkId,
      );
    case "operator":
      return by((c) => c.kind === "operator");
    case "train":
      return by((c) => c.kind === "train_alignment");
    case "camera":
      return by((c) => c.scope === "CAMERA");
    default:
      return [];
  }
}

function DrawerBody({ sel, snap }: { sel: Selection; snap: StationSnapshot }) {
  if (sel.kind === "seat") {
    const seat = snap.seats.find((s) => s.seat_id === sel.id);
    if (!seat) return <p className="muted">Seat {sel.id} is not in this snapshot.</p>;
    const checks = checksForSeat(snap, seat);
    const tracks = snap.articles.filter(
      (a) =>
        seat.articles.includes(a.track_id) ||
        a.seat_id === seat.seat_id ||
        a.candidate_seats.includes(seat.seat_id),
    );
    const meta = checkMeta(seat.status, {
      verifying: checks.some((c) => c.stability.verifying) && seat.status === "WARN",
    });
    return (
      <>
        <div className="drawer-summary">
          <Pill meta={meta} size="md" />
          <span>{seat.summary}</span>
        </div>
        <dl className="kv-grid">
          <KV k="Occupancy" v={humanize(seat.occupancy)} />
          <KV k="Restraint" v={humanize(seat.restraint)} />
          <KV k="Belt" v={humanize(seat.belt)} />
          <KV k="Posture" v={humanize(seat.posture)} />
          <KV k="Min confidence" v={formatConf(seat.confidence)} mono />
          <KV k="Source" v={<SourceBadge source={seat.source} />} />
        </dl>
        <div className="sub-h">Checks ({checks.length})</div>
        {sortChecks(checks, sel.checkId).map((c, i) => (
          <CheckCard
            key={c.check_id}
            c={c}
            focus={c.check_id === sel.checkId || (!sel.checkId && i === 0 && isProblem(c))}
          />
        ))}
        {tracks.length > 0 && <div className="sub-h">Loose articles</div>}
        {tracks.map((t) => (
          <ArticleDetail key={t.track_id} t={t} />
        ))}
      </>
    );
  }
  if (sel.kind === "article") {
    const t = snap.articles.find((a) => a.track_id === sel.id);
    if (!t) return <p className="muted">Article track {sel.id} is not in this snapshot.</p>;
    const seatChecks = snap.checks.filter(
      (c) =>
        c.kind === "loose_article" &&
        (c.subject_id === t.seat_id || t.candidate_seats.includes(c.subject_id ?? "")),
    );
    return (
      <>
        <ArticleDetail t={t} />
        {seatChecks.length > 0 && <div className="sub-h">Related checks</div>}
        {seatChecks.map((c) => (
          <CheckCard key={c.check_id} c={c} />
        ))}
      </>
    );
  }
  const checks = relatedChecks(sel, snap);
  return (
    <>
      {sel.kind === "camera" && (
        <dl className="kv-grid">
          <KV k="Camera status" v={snap.health.camera_status} />
          <KV k="Frame age" v={`${Math.round(snap.health.frame_age_ms)} ms`} mono />
          <KV k="FPS" v={snap.health.fps.toFixed(1)} mono />
          <KV k="Inference" v={`${snap.health.inference_latency_ms.toFixed(1)} ms`} mono />
          <KV k="Model" v={`${snap.health.model_name} ${snap.health.model_version}`} mono />
          <KV k="Model available" v={snap.health.model_available ? "yes" : "NO"} />
        </dl>
      )}
      {checks.length === 0 ? <p className="muted">No checks for this selection.</p> : null}
      {sortChecks(checks, sel.checkId).map((c) => (
        <CheckCard key={c.check_id} c={c} focus={c.check_id === sel.checkId} />
      ))}
    </>
  );
}

function titleFor(sel: Selection): string {
  switch (sel.kind) {
    case "seat":
      return `Seat ${sel.id}`;
    case "article":
      return `Article ${sel.id}`;
    case "gate":
      return `Gate ${sel.id}`;
    case "check":
      return sel.id;
    case "zone":
      return `Zone ${sel.id}`;
    case "operator":
      return "Operator";
    case "train":
      return "Train";
    case "camera":
      return `Camera ${sel.id}`;
  }
}

export function EvidenceDrawer() {
  const { store } = useApp();
  const open = useAppState((s) => s.drawerOpen);
  const sel = useAppState((s) => s.selection);
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const snap = replay?.snapshot ?? live;
  const closeRef = useRef<HTMLButtonElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const opener = useRef<HTMLElement | null>(null);

  // Closing the drawer also clears the selection highlight.
  const close = () => store.dispatch({ type: "clearSelection" });

  useEffect(() => {
    if (!open) return;
    const active = document.activeElement;
    opener.current = active instanceof HTMLElement && active !== document.body ? active : null;
    closeRef.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector(".modal")) {
        e.stopPropagation();
        store.dispatch({ type: "clearSelection" });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      // Restore focus to whatever opened the drawer (if it is still on the page).
      const el = opener.current;
      opener.current = null;
      if (
        el &&
        el.isConnected &&
        (!document.activeElement ||
          document.activeElement === document.body ||
          bodyContains(document.activeElement))
      ) {
        el.focus({ preventScroll: true });
      }
    };
  }, [open, store]);

  // Bring the focused check into view when the selection changes.
  const focusKey = open && sel ? `${sel.kind}:${sel.id}:${sel.checkId ?? ""}` : null;
  useEffect(() => {
    if (!focusKey) return;
    const el = bodyRef.current?.querySelector<HTMLElement>('[data-focus="true"]');
    el?.scrollIntoView?.({ block: "nearest" });
  }, [focusKey]);

  if (!open || !sel || !snap) return null;
  return (
    <aside className="drawer open" role="dialog" aria-modal="false" aria-label={`Evidence: ${titleFor(sel)}`}>
      <header className="drawer-head">
        <div>
          <div className="drawer-kicker">EVIDENCE{replay ? " · REPLAY" : ""}</div>
          <h2 className="mono">{titleFor(sel)}</h2>
        </div>
        <button
          ref={closeRef}
          type="button"
          className="btn btn-icon"
          aria-label="Close evidence drawer"
          onClick={close}
        >
          <Icon name="close" size={16} />
        </button>
      </header>
      <div className="drawer-body" ref={bodyRef}>
        <DrawerBody sel={sel} snap={snap} />
        <div className="drawer-foot muted tnum">
          Snapshot frame {snap.frame_id} @ {formatTime(snap.timestamp)} · run {snap.run_id}
        </div>
      </div>
    </aside>
  );
}

function bodyContains(el: Element): boolean {
  return !!el.closest?.(".drawer") || !el.isConnected;
}
