import { useEffect, useRef, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import {
  CHECK_STATUSES,
  type LooseArticleTrack,
  type OperatorActionType,
  type StationCheck,
  type StationSnapshot,
} from "../lib/contracts";
import { formatConf, formatTime } from "../lib/format";
import { selectionForReason } from "../lib/highlight";
import {
  ARTICLE_STATUS_META,
  CHECK_STATUS_META,
  DECISION_META,
  STATION_STATE_META,
  articleClassLabel,
  articleWhere,
  humanizeText,
  isInTransit,
  isTrainAway,
} from "../lib/status";
import { actionsBlockedReason, type AppState } from "../lib/store";
import { useNewHold } from "./useHoldPulse";
import { useSwitching } from "./switching";
import { SourceBadge } from "./common";
import { Icon } from "./Icon";
import { ReasonModal } from "./ReasonModal";

export function StateBanner({
  snapshot,
  live,
  replay,
  streamStatus,
}: {
  snapshot: StationSnapshot | null;
  live: boolean;
  replay: boolean;
  streamStatus: string;
}) {
  if (!snapshot) {
    return (
      <div className="banner tone-muted" role="status" aria-live="polite">
        <div className="banner-main">
          <Icon name="signal" size={44} />
          <div className="banner-headline">NO DATA</div>
        </div>
        <div className="banner-sub">Waiting for station snapshot ({streamStatus})</div>
      </div>
    );
  }
  const m = STATION_STATE_META[snapshot.station_state];
  const d = DECISION_META[snapshot.decision];
  const stale = !live && !replay;
  return (
    <div
      className={`banner tone-${stale ? "stale" : m.tone} pat-${stale ? "none" : m.pattern} ${replay ? "banner-replay" : ""}`}
      role="status"
      aria-live="polite"
      aria-label={`Station state ${m.label}${stale ? " — stream lost, not live" : replay ? " — replay, not live" : ""}`}
    >
      {stale && (
        <div className="banner-flag banner-flag-stale">
          <Icon name="signal" size={14} /> STREAM LOST — LAST KNOWN STATE, NOT LIVE
        </div>
      )}
      {replay && (
        <div className="banner-flag banner-flag-replay">
          <Icon name="replay" size={14} /> REPLAY — STORED FRAME, NOT LIVE
        </div>
      )}
      <div className="banner-main">
        <span className="banner-icon">
          <Icon name={m.icon} size={52} strokeWidth={2.6} />
        </span>
        <div className="banner-head-text">
          <div
            className={`banner-headline ${m.headline.length > 8 ? "banner-headline-long" : ""}`}
            data-testid="state-headline"
          >
            {m.headline}
          </div>
          {m.headline !== m.label && (
            <div className="banner-state-raw" data-testid="state-raw">
              State {snapshot.station_state}
            </div>
          )}
        </div>
      </div>
      <div className="banner-sub">
        <span>
          Decision <strong>{d.label}</strong>
        </span>
        <span>
          Operator confirmed <strong>{snapshot.operator_confirmed ? "YES" : "NO"}</strong>
        </span>
        <span className="tnum">Frame {snapshot.frame_id}</span>
      </div>
    </div>
  );
}

function BlockingReasons({ snapshot }: { snapshot: StationSnapshot }) {
  const { select } = useApp();
  const selection = useAppState((s) => s.selection);
  const reasons = [...snapshot.blocking_reasons].sort((a, b) => a.rank - b.rank);
  if (reasons.length === 0) {
    const tally = CHECK_STATUSES.map((st) => ({
      st,
      n: snapshot.checks.filter((c) => c.status === st).length,
    })).filter((t) => t.n > 0);
    return (
      <>
        <div className="reasons-empty">
          {snapshot.decision === "CLEAR" ? (
            <>
              <Icon name="check" size={14} /> No blocking reasons
            </>
          ) : (
            <>No blocking reasons reported</>
          )}
        </div>
        <div className="tally" aria-label="Check status counts">
          {tally.map(({ st, n }) => {
            const m = CHECK_STATUS_META[st];
            return (
              <span key={st} className={`tally-item tone-${m.tone}`}>
                <Icon name={m.icon} size={13} /> <b className="tnum">{n}</b> {m.label}
              </span>
            );
          })}
          <span className="tally-total muted tnum">{snapshot.checks.length} checks evaluated</span>
        </div>
      </>
    );
  }
  return (
    <ol className="reasons" aria-label="Blocking reasons in priority order">
      {reasons.map((r) => {
        const meta = CHECK_STATUS_META[r.status];
        const selected = selection?.checkId === r.check_id;
        return (
          <li key={r.check_id}>
            <button
              type="button"
              className={`reason tone-${meta.tone} ${selected ? "is-selected" : ""}`}
              aria-pressed={selected}
              onClick={() => select(selectionForReason(r))}
            >
              <span className="reason-rank tnum">{r.rank}</span>
              <span className="reason-body">
                <span className="reason-title">
                  <span className={`reason-status tone-${meta.tone}`}>
                    <Icon name={meta.icon} size={13} />
                    {meta.label}
                  </span>
                  {humanizeText(r.title)}
                </span>
                <span className="reason-expl">{humanizeText(r.explanation)}</span>
                <span className="reason-action">
                  <Icon name="arrow" size={11} /> {humanizeText(r.recommended_action)}
                </span>
              </span>
              <span className="reason-meta">
                <SourceBadge source={r.source} compact />
                <span className="tnum conf">conf {formatConf(r.confidence)}</span>
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}

function TrainAwayPanel({ snapshot }: { snapshot: StationSnapshot }) {
  const unloading = snapshot.station_state === "UNLOADING";
  return (
    <div className="away-panel" role="note" data-testid="train-away">
      <Icon name={unloading ? "unload" : "cycle"} size={22} />
      <div>
        <div className="away-title">
          {unloading
            ? "Unloading — checks resume for the next load"
            : "Train on circuit — checks resume when the train returns"}
        </div>
        <div className="away-sub">
          Seat and station results are paused while the train is {unloading ? "unloading" : "away"}; nothing
          here needs action.
        </div>
      </div>
    </div>
  );
}

type ModalState =
  { kind: "override"; check: StationCheck } | { kind: "false-detection"; track: LooseArticleTrack } | null;

function activeArticle(
  snapshot: StationSnapshot,
  state: AppState,
  pinned: string | null,
): LooseArticleTrack | null {
  const sel = state.selection;
  if (sel?.kind === "article") {
    const t = snapshot.articles.find((a) => a.track_id === sel.id);
    if (t) return t;
  }
  if (sel?.kind === "seat") {
    const t = snapshot.articles.find(
      (a) => (a.seat_id === sel.id || a.candidate_seats.includes(sel.id)) && a.status !== "CLEARED",
    );
    if (t) return t;
  }
  // The article the operator last picked (selection is cleared when the drawer closes).
  if (pinned) {
    const t = snapshot.articles.find((a) => a.track_id === pinned && a.status !== "CLEARED");
    if (t) return t;
  }
  // Otherwise the highest-ranked blocking article.
  for (const r of [...snapshot.blocking_reasons].sort((a, b) => a.rank - b.rank)) {
    if (r.highlight.kind === "article") {
      const t = snapshot.articles.find((a) => r.highlight.ids.includes(a.track_id));
      if (t) return t;
    }
  }
  return snapshot.articles.find((a) => a.blocks_dispatch) ?? null;
}

export function ActionPanel({ snapshot }: { snapshot: StationSnapshot }) {
  const { sendAction, select } = useApp();
  const state = useAppState((s) => s);
  const feedback = state.feedback;
  const switching = useSwitching();
  const blocked =
    actionsBlockedReason(state) ??
    (switching
      ? switching.kind === "reset"
        ? "Resetting… waiting for the new frame"
        : "Switching scenario… waiting for the new run"
      : null);
  const [busy, setBusy] = useState<OperatorActionType | null>(null);
  const [modal, setModal] = useState<ModalState>(null);
  const [overrideId, setOverrideId] = useState<string>("");
  const [pendingOpen, setPendingOpen] = useState(false);
  const [pinned, setPinned] = useState<string | null>(null);
  const sel = state.selection;
  useEffect(() => {
    if (sel?.kind === "article") setPinned(sel.id);
  }, [sel]);

  const act = async (type: OperatorActionType, target_id?: string | null, reason?: string | null) => {
    setBusy(type);
    try {
      await sendAction({ action_type: type, target_id: target_id ?? null, reason: reason ?? null });
    } finally {
      setBusy(null);
    }
  };

  const a = snapshot.actions;
  const confirmReason = blocked ?? (a.can_confirm ? null : (a.confirm_disabled_reason ?? "Not available"));
  const dispatchReason = blocked ?? (a.can_dispatch ? null : (a.dispatch_disabled_reason ?? "Not available"));
  const article = activeArticle(snapshot, state, pinned);
  const articleActionable = article && (article.status === "HOLD" || article.status === "PENDING_WARNING");
  const articleReason =
    blocked ??
    (!article
      ? null
      : article.status === "RECHECK"
        ? "Resolution reported — awaiting stable fresh evidence (RECHECK)"
        : !articleActionable
          ? `Track is ${ARTICLE_STATUS_META[article.status].label} — no action needed`
          : null);
  const overrideState = snapshot.station_state === "CHECKING" || snapshot.station_state === "HOLD";
  const unknownChecks = overrideState
    ? snapshot.checks.filter((c) => c.status === "UNKNOWN" && c.blocks_dispatch)
    : [];
  const away = isTrainAway(snapshot.station_state);
  const overrideFeedback = feedback && feedback.label === "Override" ? feedback : null;
  const overrideTarget = unknownChecks.find((c) => c.check_id === overrideId) ?? unknownChecks[0] ?? null;
  const checkById = new Map(snapshot.checks.map((c) => [c.check_id, c]));

  return (
    <div className="actions" aria-label="Operator actions">
      <div className="actions-main">
        <div className="action-cell">
          <button
            type="button"
            className="btn btn-confirm btn-lg"
            disabled={!!confirmReason || busy !== null}
            aria-describedby="confirm-reason"
            onClick={() => void act("CONFIRM_CLEAR")}
          >
            <Icon name="shield" size={18} /> Confirm all clear
          </button>
          <div id="confirm-reason" className="disabled-reason">
            {confirmReason ?? "All checks pass — confirm after your own visual check"}
          </div>
        </div>
        <div className="action-cell">
          <button
            type="button"
            className="btn btn-dispatch btn-lg"
            disabled={!!dispatchReason || busy !== null}
            aria-describedby="dispatch-reason"
            onClick={() => void act("DISPATCH")}
          >
            <Icon name="arrow" size={18} /> Dispatch (simulated)
          </button>
          <div id="dispatch-reason" className="disabled-reason">
            {dispatchReason ?? "Simulated dispatch — no real ride control"}
          </div>
        </div>
      </div>

      {snapshot.pending_warnings.length > 0 && !away && (
        <div className={`pending ${pendingOpen ? "is-open" : ""}`} aria-label="Pending warnings">
          <button
            type="button"
            className="pending-h link-btn"
            aria-expanded={pendingOpen}
            onClick={() => setPendingOpen((v) => !v)}
          >
            <Icon name="warn" size={13} /> {snapshot.pending_warnings.length} pending warning
            {snapshot.pending_warnings.length > 1 ? "s" : ""} · dispatch refused
            <span className="caret" aria-hidden>
              {pendingOpen ? "▴" : "▾"}
            </span>
          </button>
          {pendingOpen && (
            <ul>
              {snapshot.pending_warnings.map((id) => {
                const c = checkById.get(id);
                return (
                  <li key={id}>
                    <button
                      type="button"
                      className="link-btn"
                      title={c?.explanation}
                      onClick={() => select({ kind: "check", id })}
                    >
                      <span className="mono">{id}</span>
                      {c ? <span className="muted"> — {humanizeText(c.explanation)}</span> : null}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}

      {article && (
        <div className="article-actions" aria-label="Loose article actions">
          <div className="sub-h">
            <Icon name="box" size={13} /> Loose article{" "}
            <button
              type="button"
              className="link-btn mono"
              onClick={() => select({ kind: "article", id: article.track_id })}
            >
              {article.track_id}
            </button>{" "}
            · {articleClassLabel(article.article_class)} ·{" "}
            {isInTransit(article) ? <strong className="txt-warn">IN TRANSIT</strong> : articleWhere(article)}{" "}
            · {article.seat_id ?? (article.candidate_seats.join(" / ") || "no seat")}
            <span className={`mini-status tone-${ARTICLE_STATUS_META[article.status].tone}`}>
              {ARTICLE_STATUS_META[article.status].label}
            </span>
          </div>
          <div className="actions-row">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!!articleReason || busy !== null}
              onClick={() => void act("GUEST_SECURED_ITEM", article.track_id)}
            >
              Guest secured item
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!!articleReason || busy !== null}
              onClick={() => void act("OPERATOR_REMOVED_ITEM", article.track_id)}
            >
              Operator removed item
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!!articleReason || busy !== null}
              onClick={() => setModal({ kind: "false-detection", track: article })}
            >
              False detection…
            </button>
          </div>
          <div className="disabled-reason">
            {articleReason ?? "Secured/removed → RECHECK until fresh frames confirm."}
          </div>
        </div>
      )}

      {unknownChecks.length > 0 && (
        <div className="override-area" aria-label="Override">
          <div className="actions-row">
            <span className="override-h">
              <Icon name="user" size={13} /> OVERRIDE
            </span>
            <select
              className="select select-sm"
              aria-label="UNKNOWN check to override"
              value={overrideTarget?.check_id ?? ""}
              onChange={(e) => setOverrideId(e.target.value)}
            >
              {unknownChecks.map((c) => (
                <option key={c.check_id} value={c.check_id}>
                  {c.check_id}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-sm btn-override"
              disabled={!!blocked || !overrideTarget || busy !== null}
              title={blocked ?? "UNKNOWN checks only — an override is not a vision pass"}
              onClick={() => overrideTarget && setModal({ kind: "override", check: overrideTarget })}
            >
              OVERRIDE…
            </button>
          </div>
          <div className="disabled-reason">
            {blocked ??
              "UNKNOWN checks only · typed reason required · not a vision pass · the backend may refuse"}
          </div>
          {overrideFeedback && !overrideFeedback.ok && (
            <div className="override-rejected" role="alert">
              <Icon name="stop" size={13} /> <strong>Override refused by backend:</strong>{" "}
              {overrideFeedback.message}
            </div>
          )}
        </div>
      )}

      <div className="feedback" aria-live="polite" role="status">
        {feedback ? (
          <span className={feedback.ok ? "fb-ok" : "fb-bad"}>
            <strong>{feedback.ok ? "ACCEPTED" : "REJECTED"}</strong> · {feedback.label}: {feedback.message}
            <span className="muted tnum"> ({formatTime(feedback.at / 1000, false)})</span>
          </span>
        ) : null}
      </div>

      {modal?.kind === "override" && (
        <ReasonModal
          variant="override"
          title="Override UNKNOWN check"
          subject={`${modal.check.check_id} — ${modal.check.explanation}`}
          confirmLabel="Submit override"
          onClose={() => setModal(null)}
          onSubmit={(reason) => act("OVERRIDE", modal.check.check_id, reason)}
        />
      )}
      {modal?.kind === "false-detection" && (
        <ReasonModal
          variant="false-detection"
          title="Confirm false detection"
          subject={`${modal.track.track_id} — ${modal.track.article_class} at ${modal.track.seat_id ?? "no seat"} (conf ${formatConf(modal.track.confidence)})`}
          confirmLabel="Confirm false detection"
          onClose={() => setModal(null)}
          onSubmit={(reason) => act("FALSE_DETECTION_CONFIRMED", modal.track.track_id, reason)}
        />
      )}
    </div>
  );
}

/** Begin checks (video, loading) and audit-only acknowledge (HOLD/FAULT). */
function StateActions({ snapshot }: { snapshot: StationSnapshot }) {
  const { sendAction } = useApp();
  const state = useAppState((s) => s);
  const switching = useSwitching();
  const blocked = actionsBlockedReason(state) ?? (switching ? "Switching scenario…" : null);
  const [busy, setBusy] = useState(false);
  const act = async (t: OperatorActionType) => {
    setBusy(true);
    try {
      await sendAction({ action_type: t });
    } finally {
      setBusy(false);
    }
  };
  const showBegin = snapshot.mode === "VIDEO" && snapshot.station_state === "LOADING";
  const showAck = snapshot.station_state === "HOLD" || snapshot.station_state === "FAULT";
  if (!showBegin && !showAck) return null;
  return (
    <span className="state-actions">
      {showBegin && (
        <button
          type="button"
          className="btn btn-xs"
          disabled={!!blocked || busy}
          title={blocked ?? undefined}
          onClick={() => void act("BEGIN_CHECKS")}
        >
          Begin checks
        </button>
      )}
      {showAck && (
        <button
          type="button"
          className="btn btn-xs"
          disabled={!!blocked || busy}
          title={blocked ?? "Acknowledge for the audit log — does not clear the condition"}
          onClick={() => void act("ACKNOWLEDGE")}
        >
          Acknowledge (audit only)
        </button>
      )}
    </span>
  );
}

export function DecisionPanel() {
  const { store } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const stream = useAppState((s) => s.stream.status);
  const snapshot = replay?.snapshot ?? live;
  const isLiveNow = !replay && !!live && stream === "live";
  const autoSel = useRef<string | null>(null);

  // New HOLD: highlight (do not open) the rank-1 target so the scene points at it.
  useNewHold(live, isLiveNow, (r) => {
    const st = store.getState();
    if (st.drawerOpen) return; // never steal an operator's open evidence view
    const sel = selectionForReason(r);
    autoSel.current = r.check_id;
    store.dispatch({ type: "select", selection: sel, openDrawer: false });
  });

  // Drop an auto-highlight once the hold it pointed at is gone.
  const holdGone = !!live && live.decision !== "HOLD";
  useEffect(() => {
    if (!holdGone || autoSel.current === null) return;
    const st = store.getState();
    if (!st.drawerOpen && st.selection?.checkId === autoSel.current)
      store.dispatch({ type: "clearSelection" });
    autoSel.current = null;
  }, [holdGone, store]);

  // New load cycle (UNLOADING → LOADING): previous selection no longer applies.
  const liveState = live?.station_state ?? null;
  const prevState = useRef<string | null>(null);
  useEffect(() => {
    if (prevState.current === "UNLOADING" && liveState === "LOADING")
      store.dispatch({ type: "clearSelection" });
    prevState.current = liveState;
  }, [liveState, store]);

  const away = !!snapshot && isTrainAway(snapshot.station_state);
  return (
    <section className="panel decision-panel" aria-label="Dispatch decision" id="decision" tabIndex={-1}>
      <StateBanner snapshot={snapshot} live={isLiveNow} replay={!!replay} streamStatus={stream} />
      {snapshot && (
        <>
          <p className="state-reason">{humanizeText(snapshot.state_reason)}</p>
          {away ? (
            <div className="reasons-wrap reasons-wrap-away">
              <TrainAwayPanel snapshot={snapshot} />
            </div>
          ) : (
            <div className="reasons-wrap">
              <div className="sub-h reasons-h">
                Blocking reasons <span className="count tnum">{snapshot.blocking_reasons.length}</span>
                <StateActions snapshot={snapshot} />
              </div>
              <BlockingReasons snapshot={snapshot} />
            </div>
          )}
          <ActionPanel snapshot={snapshot} />
        </>
      )}
    </section>
  );
}
