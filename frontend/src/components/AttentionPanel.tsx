import { Fragment, useEffect, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import type { BlockingReason, LooseArticleTrack, StationCheck, StationSnapshot } from "../lib/contracts";
import { formatConf, formatTime } from "../lib/format";
import { selectionForReason } from "../lib/highlight";
import {
  ARTICLE_STATUS_META,
  CHECK_STATUS_META,
  SOURCE_META,
  articleClassLabel,
  articleWhere,
  humanizeText,
  seatWords,
  isInTransit,
  isTrainAway,
} from "../lib/status";
import type { AppState } from "../lib/store";
import { Icon } from "./Icon";
import { ReasonModal } from "./ReasonModal";
import { useOperatorActions } from "./useActions";

const FULL_REASONS = 3;

type ModalState = { kind: "override"; check: StationCheck } | { kind: "false-detection"; track: LooseArticleTrack } | null;

/** The loose article the inline actions apply to (presentation choice, not safety logic). */
function activeArticle(snapshot: StationSnapshot, state: AppState, pinned: string | null): LooseArticleTrack | null {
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

function reasonIsAbout(r: BlockingReason, t: LooseArticleTrack): boolean {
  if (r.highlight.kind === "article" && r.highlight.ids.includes(t.track_id)) return true;
  return !!t.seat_id && r.check_id === `seat.${t.seat_id}.loose_article`;
}

function ArticleActions({
  article,
  blocked,
  busy,
  words,
  onAct,
  onFalseDetection,
}: {
  article: LooseArticleTrack;
  blocked: string | null;
  busy: boolean;
  words(text: string): string;
  onAct(type: "GUEST_SECURED_ITEM" | "OPERATOR_REMOVED_ITEM"): void;
  onFalseDetection(): void;
}) {
  const { select } = useApp();
  const actionable = article.status === "HOLD" || article.status === "PENDING_WARNING";
  const reason =
    blocked ??
    (article.status === "RECHECK"
      ? "Resolution reported — awaiting stable fresh evidence (RECHECK)"
      : !actionable
        ? `Track is ${ARTICLE_STATUS_META[article.status].label} — no action needed`
        : null);
  const sm = ARTICLE_STATUS_META[article.status];
  return (
    <div className="article-actions" role="group" aria-label="Loose article actions">
      <div className="aa-head">
        <button
          type="button"
          className="link-btn mono"
          onClick={() => select({ kind: "article", id: article.track_id })}
        >
          {article.track_id}
        </button>
        <span>
          {articleClassLabel(article.article_class)} ·{" "}
          {isInTransit(article) ? <strong className="txt-warn">IN TRANSIT</strong> : articleWhere(article)}
          {" · "}
          {words(article.seat_id ?? (article.candidate_seats.join(" / ") || "no seat"))}
        </span>
        <span className={`mini-status tone-${sm.tone}`}>
          <Icon name={sm.icon} size={11} /> {sm.label}
        </span>
      </div>
      <div className="aa-row">
        <button
          type="button"
          className="btn btn-sm"
          disabled={!!reason || busy}
          onClick={() => onAct("GUEST_SECURED_ITEM")}
        >
          Guest secured item
        </button>
        <button
          type="button"
          className="btn btn-sm"
          disabled={!!reason || busy}
          onClick={() => onAct("OPERATOR_REMOVED_ITEM")}
        >
          Operator removed item
        </button>
        <button type="button" className="btn btn-sm" disabled={!!reason || busy} onClick={onFalseDetection}>
          False detection…
        </button>
      </div>
      <div className="aa-note">{reason ?? "Secured or removed items are rechecked on fresh frames."}</div>
    </div>
  );
}

function Calm({ snapshot }: { snapshot: StationSnapshot }) {
  const passing = snapshot.checks.filter((c) => c.status === "PASS").length;
  const clear = snapshot.decision === "CLEAR";
  return (
    <div className={`calm ${clear ? "calm-clear" : ""}`}>
      <span className={`calm-icon tone-${clear ? "ok" : "muted"}`}>
        <Icon name={clear ? "check" : "dash"} size={28} strokeWidth={2.4} />
      </span>
      <div className="calm-title">{clear ? "No blocking reasons" : "No blocking reasons reported"}</div>
      <div className="calm-sub tnum" aria-label="Check status counts">
        {passing} of {snapshot.checks.length} checks pass
      </div>
      {clear && snapshot.actions.can_confirm && (
        <div className="calm-next">Next: your own visual check, then Confirm all clear.</div>
      )}
      {clear && snapshot.actions.can_dispatch && <div className="calm-next">Confirmed — ready to dispatch (simulated).</div>}
    </div>
  );
}

function TrainAway({ snapshot }: { snapshot: StationSnapshot }) {
  const unloading = snapshot.station_state === "UNLOADING";
  return (
    <div className="calm" role="note" data-testid="train-away">
      <span className="calm-icon tone-info">
        <Icon name={unloading ? "unload" : "cycle"} size={28} />
      </span>
      <div className="calm-title">
        {unloading
          ? "Unloading — checks resume for the next load"
          : "Train on circuit — checks resume when the train returns"}
      </div>
      <div className="calm-sub">Nothing here needs action.</div>
    </div>
  );
}

/** Begin checks (video, loading) and audit-only acknowledge (HOLD/FAULT). */
function StateActions({ snapshot, blocked }: { snapshot: StationSnapshot; blocked: string | null }) {
  const { busy, act } = useOperatorActions();
  const showBegin = snapshot.mode === "VIDEO" && snapshot.station_state === "LOADING";
  const showAck = snapshot.station_state === "HOLD" || snapshot.station_state === "FAULT";
  if (!showBegin && !showAck) return null;
  return (
    <span className="state-actions">
      {showBegin && (
        <button
          type="button"
          className="btn btn-sm btn-quiet"
          disabled={!!blocked || busy !== null}
          title={blocked ?? undefined}
          onClick={() => void act("BEGIN_CHECKS")}
        >
          Begin checks
        </button>
      )}
      {showAck && (
        <button
          type="button"
          className="btn btn-sm btn-quiet"
          disabled={!!blocked || busy !== null}
          title={blocked ?? "Acknowledge for the audit log — does not clear the condition"}
          onClick={() => void act("ACKNOWLEDGE")}
        >
          Acknowledge (audit only)
        </button>
      )}
    </span>
  );
}

/** Zone 3: ranked blocking reasons with recommended actions, or a calm confirmation. */
export function AttentionPanel() {
  const { select } = useApp();
  const state = useAppState((s) => s);
  const { blocked, busy, act } = useOperatorActions();
  const [modal, setModal] = useState<ModalState>(null);
  const [overrideId, setOverrideId] = useState("");
  const [pendingOpen, setPendingOpen] = useState(false);
  const [pinned, setPinned] = useState<string | null>(null);
  const sel = state.selection;
  useEffect(() => {
    if (sel?.kind === "article") setPinned(sel.id);
  }, [sel]);

  const snapshot = state.replay?.snapshot ?? state.live;
  const feedback = state.feedback;
  if (!snapshot) {
    return <aside className="attention" aria-label="What needs attention" />;
  }

  const reasons = [...snapshot.blocking_reasons].sort((a, b) => a.rank - b.rank);
  const away = isTrainAway(snapshot.station_state);
  const article = away ? null : activeArticle(snapshot, state, pinned);
  const articleReason = article ? reasons.find((r) => reasonIsAbout(r, article)) : undefined;
  const overrideState = snapshot.station_state === "CHECKING" || snapshot.station_state === "HOLD";
  const unknownChecks = overrideState
    ? snapshot.checks.filter((c) => c.status === "UNKNOWN" && c.blocks_dispatch)
    : [];
  const overrideTarget = unknownChecks.find((c) => c.check_id === overrideId) ?? unknownChecks[0] ?? null;
  const overrideFeedback = feedback && feedback.label === "Override" ? feedback : null;
  const checkById = new Map(snapshot.checks.map((c) => [c.check_id, c]));
  const words = (text: string) => seatWords(humanizeText(text), snapshot.seats);
  const selectedCheck = sel?.checkId ?? (sel?.kind === "check" ? sel.id : null);

  const articleActions = article ? (
    <ArticleActions
      article={article}
      blocked={blocked}
      busy={busy !== null}
      words={(text) => seatWords(text, snapshot.seats)}
      onAct={(t) => void act(t, article.track_id)}
      onFalseDetection={() => setModal({ kind: "false-detection", track: article })}
    />
  ) : null;

  return (
    <aside className="attention" aria-label="What needs attention">
      <header className="att-head reasons-h">
        <h2>What needs attention</h2>
        {!away && (
          <span className={`count tnum ${reasons.length ? "count-on" : ""}`} aria-label="Blocking reasons">
            {reasons.length}
          </span>
        )}
      </header>

      <div className="att-body">
        {away ? (
          <TrainAway snapshot={snapshot} />
        ) : reasons.length === 0 ? (
          <Calm snapshot={snapshot} />
        ) : (
          <ol className="reasons" aria-label="Blocking reasons in priority order">
            {reasons.map((r, i) => {
              const meta = CHECK_STATUS_META[r.status];
              const selected = selectedCheck === r.check_id;
              const src = SOURCE_META[r.source];
              // Top items get full detail; the long tail stays compact (detail is in the drawer).
              const compact = i >= FULL_REASONS && articleReason !== r;
              return (
                <Fragment key={r.check_id}>
                  {i === FULL_REASONS && (
                    <li className="more-h" aria-hidden>
                      {reasons.length - FULL_REASONS} more
                    </li>
                  )}
                  <li className={`reason-item tone-${meta.tone} ${compact ? "reason-compact" : ""} ${selected ? "is-selected" : ""}`}>
                    <button
                      type="button"
                      className="reason"
                      aria-pressed={selected}
                      onClick={() => select(selectionForReason(r))}
                    >
                      {compact ? (
                        <>
                          <span className={`reason-status tone-${meta.tone}`}>
                            <Icon name={meta.icon} size={13} strokeWidth={2.4} />
                            {meta.label}
                          </span>
                          <span className="reason-title">{words(r.title)}</span>
                          <span className="reason-rank tnum">#{r.rank}</span>
                        </>
                      ) : (
                        <>
                          <span className="reason-top">
                            <span className={`reason-status tone-${meta.tone}`}>
                              <Icon name={meta.icon} size={13} strokeWidth={2.4} />
                              {meta.label}
                            </span>
                            <span className="reason-rank tnum">#{r.rank}</span>
                          </span>
                          <span className="reason-title">{words(r.title)}</span>
                          <span className="reason-action">
                            <Icon name="arrow" size={12} /> {words(r.recommended_action)}
                          </span>
                          <span className="reason-src tnum" title={src.description}>
                            {src.label.toLowerCase()} · conf {formatConf(r.confidence)}
                          </span>
                        </>
                      )}
                    </button>
                    {articleReason === r && articleActions}
                  </li>
                </Fragment>
              );
            })}
          </ol>
        )}

        {article && !articleReason && articleActions}

        <StateActions snapshot={snapshot} blocked={blocked} />

        {snapshot.pending_warnings.length > 0 && !away && (
          <div className="pending" aria-label="Pending warnings">
            <button
              type="button"
              className="pending-h"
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

        {unknownChecks.length > 0 && (
          <div className="override-area" aria-label="Override">
            <div className="ov-title">
              <Icon name="user" size={13} /> Override an UNKNOWN check
            </div>
            <div className="aa-row">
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
            <div className="aa-note">{blocked ?? "Typed reason required · not a vision pass · the backend may refuse"}</div>
            {overrideFeedback && !overrideFeedback.ok && (
              <div className="override-rejected" role="alert">
                <Icon name="stop" size={13} /> <strong>Override refused by backend:</strong> {overrideFeedback.message}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="feedback" aria-live="polite" role="status">
        {feedback ? (
          <span className={feedback.ok ? "fb-ok" : "fb-bad"}>
            <Icon name={feedback.ok ? "check" : "stop"} size={12} />{" "}
            <strong>{feedback.ok ? "ACCEPTED" : "REJECTED"}</strong> · {feedback.label}: {feedback.message}
            <span className="muted tnum"> · {formatTime(feedback.at / 1000, false)}</span>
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
          subject={`${modal.track.track_id} — ${modal.track.article_class} at ${seatWords(modal.track.seat_id ?? "no seat", snapshot.seats)} (conf ${formatConf(modal.track.confidence)})`}
          confirmLabel="Confirm false detection"
          onClose={() => setModal(null)}
          onSubmit={(reason) => act("FALSE_DETECTION_CONFIRMED", modal.track.track_id, reason)}
        />
      )}
    </aside>
  );
}
