import type { IconName } from "../lib/status";

/** Inline SVG icons (24x24 grid, stroke-based). No external assets. */
export const ICON_PATHS: Record<IconName, string> = {
  check: "M4 12.5l5 5L20 6.5",
  warn: "M12 3L2 21h20L12 3z M12 10v5 M12 17.5v.5",
  stop: "M8 2h8l6 6v8l-6 6H8l-6-6V8z M7 12h10",
  bolt: "M13 2L4 14h7l-1 8 9-12h-7z",
  question: "M9 9a3 3 0 1 1 4.5 2.6c-1 .6-1.5 1.2-1.5 2.4 M12 17.5v.5 M12 2a10 10 0 1 0 0 20a10 10 0 1 0 0-20",
  dash: "M6 12h12",
  hourglass: "M6 2h12 M6 22h12 M7 2c0 6 10 6 10 10S7 16 7 22 M17 2c0 6-10 6-10 10s10 4 10 10",
  load: "M12 3v12 M7 10l5 5 5-5 M4 20h16",
  arrow: "M3 12h16 M13 6l6 6-6 6",
  cycle: "M20 12a8 8 0 1 1-2.3-5.7 M20 4v5h-5",
  unload: "M12 15V3 M7 8l5-5 5 5 M4 20h16",
  idle: "M8 12h8 M12 2a10 10 0 1 0 0 20a10 10 0 1 0 0-20",
  lock: "M6 11h12v10H6z M8 11V7a4 4 0 0 1 8 0v4",
  eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z M12 9a3 3 0 1 0 0 6a3 3 0 1 0 0-6",
  camera: "M3 7h4l2-3h6l2 3h4v13H3z M12 10a3.5 3.5 0 1 0 0 7a3.5 3.5 0 1 0 0-7",
  gate: "M3 4v16 M21 4v16 M3 12h18 M7 12V8 M11 12V8 M15 12V8 M19 12V8",
  person: "M12 3a3 3 0 1 0 0 6a3 3 0 1 0 0-6 M6 21v-6a6 6 0 0 1 12 0v6",
  train: "M5 4h14v12H5z M5 11h14 M8 20l2-4 M16 20l-2-4",
  cpu: "M7 7h10v10H7z M10 3v4 M14 3v4 M10 17v4 M14 17v4 M3 10h4 M3 14h4 M17 10h4 M17 14h4",
  zone: "M3 3h18v18H3z M3 9l6-6 M3 15L15 3 M3 21L21 3 M9 21l12-12 M15 21l6-6",
  box: "M3 7l9-4 9 4v10l-9 4-9-4z M3 7l9 4 9-4 M12 11v10",
  hand: "M8 13V5a1.5 1.5 0 0 1 3 0v6 M11 11V4a1.5 1.5 0 0 1 3 0v7 M14 11V6a1.5 1.5 0 0 1 3 0v8a7 7 0 0 1-7 7c-3 0-4-2-6-5l-1.5-2.5a1.5 1.5 0 0 1 2.5-1.5L8 14",
  user: "M12 3a4 4 0 1 0 0 8a4 4 0 1 0 0-8 M4 21c0-4 4-6 8-6s8 2 8 6",
  sim: "M4 4h16v12H4z M8 20h8 M12 16v4 M8 8h3 M8 11h6",
  chain: "M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1 M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1",
  play: "M7 4l13 8-13 8z",
  pause: "M7 4h3v16H7z M14 4h3v16h-3z",
  reset: "M4 12a8 8 0 1 0 2.3-5.7 M4 4v5h5",
  close: "M5 5l14 14 M19 5L5 19",
  chevronLeft: "M15 5l-7 7 7 7",
  chevronRight: "M9 5l7 7-7 7",
  download: "M12 3v12 M7 10l5 5 5-5 M4 20h16",
  file: "M6 2h8l5 5v15H6z M14 2v5h5 M9 13h7 M9 17h7",
  video: "M3 6h12v12H3z M15 10l6-4v12l-6-4",
  upload: "M12 15V3 M7 8l5-5 5 5 M4 20h16",
  replay: "M3 12a9 9 0 1 0 3-6.7 M3 3v6h6 M10 9l5 3-5 3z",
  shield: "M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6z M8 12l3 3 5-6",
  recheck: "M20 12a8 8 0 1 1-2.3-5.7 M20 4v5h-5 M9 12l2 2 4-4",
  signal: "M3 20h2v-4H3z M8 20h2v-8H8z M13 20h2V8h-2z M18 20h2V4h-2z",
};

export interface IconProps {
  name: IconName;
  size?: number;
  className?: string;
  title?: string;
  strokeWidth?: number;
  /** Position when nested inside another SVG. */
  x?: number;
  y?: number;
}

export function Icon({ name, size = 16, className, title, strokeWidth = 2.2, x, y }: IconProps) {
  return (
    <svg
      className={`icon ${className ?? ""}`}
      x={x}
      y={y}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden={title ? undefined : true}
      role={title ? "img" : undefined}
      aria-label={title}
      focusable="false"
    >
      <path d={ICON_PATHS[name]} />
    </svg>
  );
}

export const ICON_NAMES = Object.keys(ICON_PATHS) as IconName[];
