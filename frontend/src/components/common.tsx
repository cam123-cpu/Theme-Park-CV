import type { CheckStatus, EvidenceSource, StationCheck } from "../lib/contracts";
import { SOURCE_META, checkMeta, isOverridden, type StatusMeta } from "../lib/status";
import { Icon } from "./Icon";

export function Pill({ meta, size = "md", className }: { meta: StatusMeta; size?: "sm" | "md" | "lg"; className?: string }) {
  return (
    <span className={`pill pill-${size} tone-${meta.tone} pat-${meta.pattern} ${className ?? ""}`}>
      <Icon name={meta.icon} size={size === "lg" ? 18 : size === "sm" ? 12 : 14} />
      <span className="pill-label">{meta.label}</span>
    </span>
  );
}

export function CheckStatusPill({
  status,
  check,
  size = "md",
}: {
  status: CheckStatus;
  check?: StationCheck;
  size?: "sm" | "md" | "lg";
}) {
  const meta = checkMeta(status, {
    verifying: check?.stability?.verifying,
    override: check ? isOverridden(check) : false,
  });
  return <Pill meta={meta} size={size} />;
}

export function SourceBadge({ source, compact = false }: { source: EvidenceSource; compact?: boolean }) {
  const m = SOURCE_META[source];
  return (
    <span className={`src-badge ${m.cls}`} title={`${m.label} — ${m.description}`}>
      <Icon name={m.icon} size={11} />
      {compact ? m.short : m.label}
    </span>
  );
}

export function Panel({
  title,
  right,
  children,
  className,
  id,
}: {
  title: string;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  id?: string;
}) {
  return (
    <section className={`panel ${className ?? ""}`} aria-labelledby={id ? `${id}-h` : undefined}>
      <header className="panel-head">
        <h2 id={id ? `${id}-h` : undefined}>{title}</h2>
        {right ? <div className="panel-head-right">{right}</div> : null}
      </header>
      <div className="panel-body">{children}</div>
    </section>
  );
}

export function KV({ k, v, mono }: { k: string; v: React.ReactNode; mono?: boolean }) {
  return (
    <div className="kv">
      <dt>{k}</dt>
      <dd className={mono ? "mono" : undefined}>{v}</dd>
    </div>
  );
}
