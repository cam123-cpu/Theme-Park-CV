import { useApp, useAppState } from "../lib/AppContext";
import type { StationCheck } from "../lib/contracts";
import { formatConf, stationPanelChecks } from "../lib/format";
import { checkMeta, isOverridden, SOURCE_META, type IconName } from "../lib/status";
import type { Selection } from "../lib/store";
import { Icon } from "./Icon";
import { SourceBadge } from "./common";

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

function label(c: StationCheck): string {
  switch (c.kind) {
    case "gate":
      return `Gate ${c.subject_id ?? ""}`;
    case "restricted_zone":
      return "Restricted zone";
    case "platform_objects":
      return "Platform objects";
    case "train_alignment":
      return "Train alignment";
    case "operator":
      return "Operator visual check";
    case "camera_freshness":
      return "Camera freshness";
    case "camera_quality":
      return "Camera quality";
    case "model_health":
      return "Model health";
    default:
      return c.name;
  }
}

function selectionFor(c: StationCheck): Selection {
  if (c.kind === "gate" && c.subject_id) return { kind: "gate", id: c.subject_id, checkId: c.check_id };
  return { kind: "check", id: c.check_id };
}

export function StationChecks() {
  const { select } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const selection = useAppState((s) => s.selection);
  const snapshot = replay?.snapshot ?? live;
  const checks = snapshot ? stationPanelChecks(snapshot) : [];
  const selectedId = selection?.kind === "check" ? selection.id : selection?.checkId;
  return (
    <section className="panel station-checks" aria-labelledby="stchk-h">
      <header className="panel-head">
        <h2 id="stchk-h">Station checks</h2>
      </header>
      <ul className="stchk-list">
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
                <span className="stchk-name">{label(c)}</span>
                <SourceBadge source={c.source} compact />
                <span className={`stchk-status tone-${meta.tone}`}>
                  <Icon name={meta.icon} size={12} />
                  {meta.label}
                </span>
                <span className="tip" role="tooltip" id={tipId}>
                  <strong>{c.check_id}</strong>
                  <span>{c.explanation}</span>
                  {c.status !== "PASS" && c.status !== "NOT_APPLICABLE" ? <span>→ {c.recommended_action}</span> : null}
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
