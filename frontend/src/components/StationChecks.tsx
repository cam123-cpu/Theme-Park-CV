import { useApp, useAppState } from "../lib/AppContext";
import type { StationCheck } from "../lib/contracts";
import { formatConf, seatTally, stationPanelChecks } from "../lib/format";
import {
  CHECK_KIND_SHORT,
  CHECK_STATUS_META,
  SOURCE_META,
  checkMeta,
  isOverridden,
  isTrainAway,
  type IconName,
} from "../lib/status";
import type { Selection } from "../lib/store";
import { Icon } from "./Icon";

const KIND_ICON: Record<string, IconName> = {
  gate: "gate",
  restricted_zone: "zone",
  platform_objects: "box",
  train_alignment: "train",
  operator: "eye",
  camera_freshness: "camera",
  camera_quality: "camera",
  model_health: "cpu",
};

export function stationCheckLabel(c: StationCheck): string {
  if (c.kind === "gate") return `Gate ${c.subject_id ?? ""}`;
  return CHECK_KIND_SHORT[c.kind] ?? c.name;
}

function selectionFor(c: StationCheck): Selection {
  if (c.kind === "gate" && c.subject_id) return { kind: "gate", id: c.subject_id, checkId: c.check_id };
  return { kind: "check", id: c.check_id };
}

/** Icon-only evidence source chip; the full label is in the tooltip / accessible name. */
function SourceChip({ source }: { source: StationCheck["source"] }) {
  const m = SOURCE_META[source];
  return (
    <span
      className={`src-chip ${m.cls}`}
      title={`${m.label} — ${m.description}`}
      aria-label={`Source: ${m.label}`}
      role="img"
    >
      <Icon name={m.icon} size={11} />
    </span>
  );
}

export function StationChecks() {
  const { select } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const selection = useAppState((s) => s.selection);
  const snapshot = replay?.snapshot ?? live;
  const checks = snapshot ? stationPanelChecks(snapshot) : [];
  const selectedId = selection?.kind === "check" ? selection.id : selection?.checkId;
  const away = isTrainAway(snapshot?.station_state);
  const tally = snapshot ? seatTally(snapshot.seats) : [];
  const worst = tally[0]?.status ?? "NOT_APPLICABLE";
  const seatTone = snapshot && snapshot.seats.length ? CHECK_STATUS_META[worst].tone : "muted";
  return (
    <section className={`station-checks ${away ? "is-away" : ""}`} aria-label="Station checks">
      {away && <p className="away-note">Train away — results are paused until the train returns.</p>}
      <ul className="stchk-list">
        {snapshot && snapshot.seats.length > 0 && (
          <li>
            <a
              href="#seats"
              className={`stchk stchk-seats tone-${seatTone}`}
              data-testid="seat-summary"
              onClick={(e) => {
                const el = document.getElementById("seats");
                if (!el) return;
                e.preventDefault();
                el.focus();
              }}
            >
              <span className="stchk-kind">
                <Icon name="user" size={13} />
              </span>
              <span className="stchk-name">
                Seats:{" "}
                {tally.map((t, i) => (
                  <span key={t.status} className={`seat-sum tone-${CHECK_STATUS_META[t.status].tone}`}>
                    {i > 0 ? " · " : ""}
                    {t.n} {CHECK_STATUS_META[t.status].label}
                  </span>
                ))}
              </span>
            </a>
          </li>
        )}
        {checks.map((c) => {
          const meta = checkMeta(c.status, { verifying: c.stability?.verifying, override: isOverridden(c) });
          const tipId = `tip-${c.check_id.replace(/[^a-zA-Z0-9]/g, "-")}`;
          return (
            <li key={c.check_id}>
              <button
                type="button"
                className={`stchk tone-${meta.tone} ${selectedId === c.check_id ? "is-selected" : ""}`}
                aria-describedby={tipId}
                onClick={() => select(selectionFor(c))}
              >
                <span className="stchk-kind">
                  <Icon name={KIND_ICON[c.kind] ?? "shield"} size={13} />
                </span>
                <span className="stchk-name">{stationCheckLabel(c)}</span>
                {c.views && c.views.length > 0 && (
                  <span className="stchk-views muted tnum" title={c.views.map((v) => `${v.camera_id}: ${v.status}`).join(", ")}>
                    {c.views.length} cam
                  </span>
                )}
                <SourceChip source={c.source} />
                <span className={`stchk-status tone-${meta.tone}`}>
                  <Icon name={meta.icon} size={12} />
                  {meta.label}
                </span>
                <span className="tip" role="tooltip" id={tipId}>
                  <strong>{c.name}</strong>
                  <span className="mono muted">{c.check_id}</span>
                  <span>{c.explanation}</span>
                  {c.status !== "PASS" && c.status !== "NOT_APPLICABLE" ? (
                    <span>→ {c.recommended_action}</span>
                  ) : null}
                  <span className="muted">
                    {SOURCE_META[c.source].label} · conf {formatConf(c.confidence)} · {c.rule_id}
                  </span>
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
