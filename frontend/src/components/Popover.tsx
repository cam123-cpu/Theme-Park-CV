import { useEffect, useId, useRef, useState } from "react";
import type { ReactNode } from "react";

export function Popover({
  label,
  buttonClass,
  children,
  align = "left",
  disabled,
  title,
  width = 380,
}: {
  label: ReactNode;
  buttonClass?: string;
  children: (close: () => void) => ReactNode;
  align?: "left" | "right";
  disabled?: boolean;
  title?: string;
  width?: number;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const btnRef = useRef<HTMLButtonElement>(null);
  const id = useId();

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        btnRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className="popover-wrap" ref={ref}>
      <button
        ref={btnRef}
        type="button"
        className={`btn ${buttonClass ?? ""} ${open ? "btn-on" : ""}`}
        aria-expanded={open}
        aria-controls={id}
        aria-haspopup="dialog"
        disabled={disabled}
        title={title}
        onClick={() => setOpen((v) => !v)}
      >
        {label} <span className="caret" aria-hidden>▾</span>
      </button>
      {open && (
        <div id={id} className={`popover popover-${align}`} role="dialog" style={{ width }}>
          {children(() => setOpen(false))}
        </div>
      )}
    </div>
  );
}
