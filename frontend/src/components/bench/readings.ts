/** Turns raw model scores into words for the bench screen. Nothing here feeds a safety check. */
import type { OverlaySeat, VisionOverlay } from "../../lib/contracts";

/** "seen" is deliberately not green: an unvalidated model must never look like an all-clear. */
export type Tone = "alert" | "seen" | "none";

export interface Reading {
  text: string;
  tone: Tone;
  /** 0..1 score of the winning class, or null when there is no score. */
  score: number | null;
  note?: string;
}

const RESTRAINT: Record<string, [string, Tone]> = {
  OPEN: ["Bar up", "alert"],
  PARTIAL: ["Bar halfway", "alert"],
  CLOSED: ["Bar looks down", "seen"],
  LOCKED: ["Bar looks down and locked", "seen"],
  UNKNOWN: ["Not sure", "none"],
};
const BELT: Record<string, [string, Tone]> = {
  UNBUCKLED: ["Belt off", "alert"],
  BUCKLED: ["Belt looks buckled", "seen"],
  NOT_VISIBLE: ["Belt not visible", "none"],
};

/** After "Can't see", the view must stay clear this long before readings come back. */
export const CLEAR_MS = 1000;

export type BlockedMemory = Map<string, { why: string; until: number }>;

/**
 * On the edge of a limit the view can switch between blocked and clear many times a second. "Can't see" shows at
 * once and stays until the view has been clear for CLEAR_MS. It only ever hides readings, never adds one.
 */
export function holdBlocked(seats: OverlaySeat[], memory: BlockedMemory, now: number): OverlaySeat[] {
  return seats.map((s) => {
    const why = s.readings?.blocked;
    if (why) {
      memory.set(s.seat_id, { why, until: now + CLEAR_MS });
      return s;
    }
    const held = memory.get(s.seat_id);
    if (!s.readings || !held || now >= held.until) return s;
    return { ...s, readings: { ...s.readings, blocked: held.why } };
  });
}

function cannotSee(s: OverlaySeat): Reading | null {
  const why = s.readings?.blocked;
  return why ? { text: "Can't see", tone: "none", score: null, note: why } : null;
}

function fromProbs(
  probs: Record<string, number> | null | undefined,
  gate: string | null | undefined,
  words: Record<string, [string, Tone]>,
): Reading {
  if (!probs)
    return { text: gate ? "No reading on this frame" : "No model yet", tone: "none", score: null };
  const top = Object.entries(probs).reduce((a, b) => (b[1] > a[1] ? b : a));
  // Own names only: a class named "constructor" or "toString" would otherwise find a built-in part of every object
  // and crash the screen. (hasOwnProperty.call and not Object.hasOwn, which older browsers do not have.)
  const known = Object.prototype.hasOwnProperty.call(words, top[0]);
  const [text, tone] = known ? words[top[0]] : ["Not sure", "none" as Tone];
  return { text, tone, score: top[1], note: gate === "passed" ? undefined : "unvalidated model" };
}

export const restraintReading = (s: OverlaySeat): Reading =>
  cannotSee(s) ?? fromProbs(s.readings?.restraint_probs, s.readings?.restraint_gate, RESTRAINT);

export const beltReading = (s: OverlaySeat): Reading =>
  cannotSee(s) ?? fromProbs(s.readings?.belt_probs, s.readings?.belt_gate, BELT);

const detectorOff = (o: Pick<VisionOverlay, "model">) => o.model.detector.endsWith("(unavailable)");

/** "No person detected" only when the app really looked and saw nobody. */
export function personText(s: OverlaySeat, o: Pick<VisionOverlay, "model">): string {
  if (s.readings?.blocked) return "Can't see";
  if (detectorOff(o)) return "Can't check for people";
  if (s.readings?.unsure) return "Not sure if someone is here";
  return s.occupant ? "Person in seat" : "No person detected";
}

/** Phones are normal object detections: this seat's phone object, or its rider flagged as holding one. */
export function phoneReading(s: OverlaySeat, o: Pick<VisionOverlay, "tracks" | "model" | "notes">): Reading {
  const hidden = cannotSee(s);
  if (hidden) return hidden;
  if (detectorOff(o))
    return { text: "Can't check", tone: "none", score: null, note: "object detector not running" };
  // "new" boxes are one-frame guesses; "lost" ones are no longer in the picture.
  const live = o.tracks.filter((t) => !t.flags.includes("lost") && !t.flags.includes("new"));
  const phones = live.filter((t) => t.kind === "object" && t.article_class === "PHONE" && t.seat_id === s.seat_id);
  const held = live.some((t) => t.kind === "person" && t.seat_id === s.seat_id && t.flags.includes("phone_in_hand"));
  if (phones.length || held)
    return {
      text: held ? "Phone in hand" : "Phone seen",
      tone: "alert",
      score: phones.length ? Math.max(...phones.map((p) => p.conf)) : null,
    };
  // The app does not say which rider's hands it could not read, so no seat may claim "no phone".
  if (o.notes.includes("phone check failed"))
    return { text: "Can't check", tone: "none", score: null, note: "phone check failed: look for phones yourself" };
  return {
    text: "No phone detected",
    tone: "none",
    score: null,
    note: !o.model.pose
      ? "hand check off: pose model not installed"
      : o.notes.some((n) => /^load shedding level [23]/.test(n))
        ? "hand check paused: this computer is too slow"
        : undefined,
  };
}
