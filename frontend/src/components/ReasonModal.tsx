import { useEffect, useId, useRef, useState } from "react";

export const MIN_REASON_LENGTH = 8;

export interface ReasonModalProps {
  title: string;
  subject: string;
  variant: "override" | "false-detection";
  confirmLabel: string;
  minLength?: number;
  onSubmit(reason: string): Promise<void> | void;
  onClose(): void;
}

export function ReasonModal({
  title,
  subject,
  variant,
  confirmLabel,
  minLength = MIN_REASON_LENGTH,
  onSubmit,
  onClose,
}: ReasonModalProps) {
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const ref = useRef<HTMLTextAreaElement>(null);
  const titleId = useId();
  const descId = useId();
  const trimmed = reason.trim();
  const valid = trimmed.length >= minLength;

  useEffect(() => {
    ref.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);

  const submit = async () => {
    if (!valid || busy) return;
    setBusy(true);
    try {
      await onSubmit(trimmed);
      onClose();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div
        className={`modal modal-${variant}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descId}
      >
        <header className="modal-head">
          <h2 id={titleId}>{title}</h2>
          <button type="button" className="btn btn-icon" aria-label="Close dialog" onClick={onClose}>
            ✕
          </button>
        </header>
        <div className="modal-body" id={descId}>
          <p className="modal-subject mono">{subject}</p>
          {variant === "override" ? (
            <div className="override-warning" role="note">
              <strong>OVERRIDE IS NOT A VISION PASS.</strong> It applies only to a check the system cannot see
              (UNKNOWN). The check will be recorded as OPERATOR_CONFIRMED / OVERRIDDEN in the audit log. HOLD
              and FAULT checks cannot be overridden. Only override after physically verifying the condition.
            </div>
          ) : (
            <div className="fd-warning" role="note">
              Marking a detection as false keeps all evidence and history in the audit log, attributed to the
              operator. Use only when you have physically confirmed there is no loose article.
            </div>
          )}
          <label className="field">
            <span>
              Reason (required, at least {minLength} characters)
            </span>
            <textarea
              ref={ref}
              value={reason}
              rows={3}
              onChange={(e) => setReason(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void submit();
              }}
              aria-invalid={!valid}
              placeholder={variant === "override" ? "e.g. Belt physically checked by operator — buckle occluded by jacket" : "e.g. Reflection on seat back, no object present"}
            />
          </label>
          <div className={`char-count ${valid ? "ok" : ""}`} aria-live="polite">
            {trimmed.length}/{minLength} characters {valid ? "— OK" : "minimum"}
          </div>
        </div>
        <footer className="modal-foot">
          <button type="button" className="btn" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className={`btn ${variant === "override" ? "btn-override" : "btn-primary"}`}
            disabled={!valid || busy}
            onClick={() => void submit()}
          >
            {busy ? "Sending…" : confirmLabel}
          </button>
        </footer>
      </div>
    </div>
  );
}
