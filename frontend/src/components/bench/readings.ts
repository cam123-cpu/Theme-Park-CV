/** Turns raw model scores into words for the bench screen. Nothing here feeds a safety check. */
import type { OverlaySeat, OverlayTrack, VisionOverlay } from "../../lib/contracts";

/** "seen" is deliberately not green: an unvalidated model must never look like an all-clear. */
export type Tone = "alert" | "seen" | "none";

export interface Reading {
  text: string;
  tone: Tone;
  /** 0..1 score behind the words (for "not secured": those classes together), or null when there is none. */
  score: number | null;
  note?: string;
}

interface Kind {
  words: Record<string, [string, Tone]>;
  /** The classes that mean "not secured". The first one wins when two score the same. */
  hazards: readonly string[];
  /** The classes that mean "secured". The first one has the words that claim the least. */
  secure: readonly string[];
}
const RESTRAINT: Kind = {
  words: {
    OPEN: ["Bar up", "alert"],
    PARTIAL: ["Bar halfway", "alert"],
    CLOSED: ["Bar looks down", "seen"],
    LOCKED: ["Bar looks down and locked", "seen"],
    UNKNOWN: ["Not sure", "none"],
  },
  hazards: ["OPEN", "PARTIAL"],
  secure: ["CLOSED", "LOCKED"],
};
const BELT: Kind = {
  words: {
    UNBUCKLED: ["Belt off", "alert"],
    BUCKLED: ["Belt looks buckled", "seen"],
    NOT_VISIBLE: ["Belt not visible", "none"],
  },
  hazards: ["UNBUCKLED"],
  secure: ["BUCKLED"],
};

/**
 * The backend's own rule (decide() in backend/app/vision/restraint.py and belt.py): the classes that mean "not
 * secured" win when together they reach this score, whichever single class scores highest. A bar halfway splits
 * its score between OPEN and PARTIAL, so "down and locked" can be the highest single score while the app itself
 * calls the bar up. The scores arrive rounded to four places. That never takes a sum that reached 0.5 below 0.5
 * (backend/tests/bench/test_rehearse.py checks it), so the screen is never less strict than the backend here.
 */
export const HAZARD_MIN = 0.5;
/** A note of the live feed: the webcam was lost and came back, and nobody has begun checks since. */
export const WEBCAM_BACK = "webcam came back";
/** A note of the live feed: the pictures come from a file. The screen must never pass a clip off as the live camera. */
export const RECORDED = "recorded clip";
/** What every view that shows such a picture says on it. */
export const RECORDED_LABEL = "RECORDED CLIP, not the live camera";

/** "Seat 1" for C1-R1-S1: the words of the filming tool and on the picture (bench_seat_name in pipeline.py). */
export const seatName = (id: string) => `Seat ${/^C1-R1-S(\d+)$/.exec(id)?.[1] ?? id}`;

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

/** `state` is what the app itself decided from the same scores. The words here are never more reassuring than it. */
function fromProbs(
  probs: Record<string, number> | null | undefined,
  gate: string | null | undefined,
  state: string | null | undefined,
  notLoaded: boolean | undefined,
  { words, hazards, secure }: Kind,
): Reading {
  const note = gate === "passed" ? undefined : "unvalidated model";
  const of = (name: string) => probs?.[name] ?? 0;
  const risk = hazards.reduce((sum, name) => sum + of(name), 0);
  // 1. Not secured: the app decided so, or its rule says so for the scores that arrived.
  const decided = state && hazards.includes(state) ? state : null;
  if (decided || (probs && risk >= HAZARD_MIN)) {
    const [text, tone] = words[decided ?? hazards.reduce((a, b) => (of(b) > of(a) ? b : a))];
    return { text, tone, score: probs ? Math.min(1, risk) : null, note };
  }
  if (!probs) {
    if (notLoaded)
      return { text: "Model file did not load", tone: "none", score: null, note: "the Terminal says why" };
    return { text: gate ? "No reading on this frame" : "No model yet", tone: "none", score: null };
  }
  const top = Object.entries(probs).reduce((a, b) => (b[1] > a[1] ? b : a));
  // 2. Secured, said by a model that passed its gate: only when the app decided so too. Below the model's own
  //    limit the app says "unknown", and so does the screen. A message that does not say what the app decided
  //    is no decision either: the screen and the app ship together, so there is no older app to allow for.
  if (gate === "passed" && secure.includes(top[0]) && !(state && secure.includes(state)))
    return {
      text: "Not sure",
      tone: "none",
      score: top[1],
      note: state ? "score is below this model's limit" : "the app did not say what it decided",
    };
  // 3. Secured, but the model is less than half sure of it: no reassuring words. "And locked" needs half on its own.
  if (secure.includes(top[0]) && top[1] < HAZARD_MIN) {
    const sure = secure.reduce((sum, name) => sum + of(name), 0);
    if (sure < HAZARD_MIN)
      return { text: "Not sure", tone: "none", score: sure, note: "the model is less than half sure" };
    const [text, tone] = words[secure[0]];
    return { text, tone, score: sure, note };
  }
  // Own names only: a class named "constructor" or "toString" would otherwise find a built-in part of every object
  // and crash the screen. (hasOwnProperty.call and not Object.hasOwn, which older browsers do not have.)
  const known = Object.prototype.hasOwnProperty.call(words, top[0]);
  const [text, tone] = known ? words[top[0]] : ["Not sure", "none" as Tone];
  return { text, tone, score: top[1], note };
}

export const restraintReading = (s: OverlaySeat): Reading =>
  cannotSee(s) ??
  fromProbs(
    s.readings?.restraint_probs,
    s.readings?.restraint_gate,
    s.readings?.restraint_state,
    s.readings?.restraint_not_loaded,
    RESTRAINT,
  );

export const beltReading = (s: OverlaySeat): Reading =>
  cannotSee(s) ??
  fromProbs(
    s.readings?.belt_probs,
    s.readings?.belt_gate,
    s.readings?.belt_state,
    s.readings?.belt_not_loaded,
    BELT,
  );

const detectorOff = (o: Pick<VisionOverlay, "model">) => o.model.detector.endsWith("(unavailable)");

/** "No person detected" only when the app really looked and saw nobody. */
export function personText(s: OverlaySeat, o: Pick<VisionOverlay, "model">): string {
  if (s.readings?.blocked) return "Can't see";
  if (detectorOff(o)) return "Can't check for people";
  if (s.readings?.unsure) return "Not sure if someone is here";
  return s.occupant ? "Person in seat" : "No person detected";
}

/** Phones are normal object detections: this seat's phone object, or its rider flagged as holding one. */
export function phoneReading(
  s: OverlaySeat,
  o: Pick<VisionOverlay, "tracks" | "model" | "notes" | "seats">,
): Reading {
  const hidden = cannotSee(s);
  if (hidden) return hidden;
  if (detectorOff(o))
    return { text: "Can't check", tone: "none", score: null, note: "object detector not running" };
  // "new" boxes are one-frame guesses; "lost" ones are no longer in the picture.
  const live = o.tracks.filter((t) => !t.flags.includes("lost") && !t.flags.includes("new"));
  const isPhone = (t: OverlayTrack) => t.kind === "object" && t.article_class === "PHONE";
  const holdsOne = (t: OverlayTrack) => t.kind === "person" && t.flags.includes("phone_in_hand");
  const best = (boxes: OverlayTrack[]) => (boxes.length ? Math.max(...boxes.map((p) => p.conf)) : null);
  const phones = live.filter((t) => isPhone(t) && t.seat_id === s.seat_id);
  const held = live.some((t) => holdsOne(t) && t.seat_id === s.seat_id);
  const own = s.readings?.phone_score ?? null; // the phone model's own score for the hands at this seat
  if (phones.length || held) {
    // A box that comes from the phone model carries a capped score: show the model's own one when it is higher.
    const score = own === null ? best(phones) : Math.max(best(phones) ?? 0, own);
    return { text: held ? "Phone in hand" : "Phone seen", tone: "alert", score };
  }
  // A phone between the seat areas, or held out to the side, is in no seat. The app still saw a phone, so no seat
  // may say "No phone detected".
  const shown = new Set(o.seats.map((seat) => seat.seat_id));
  const near = live.filter((t) => (isPhone(t) || holdsOne(t)) && (t.seat_id === null || !shown.has(t.seat_id)));
  if (near.length)
    return {
      text: "Phone seen near the seats",
      tone: "alert",
      score: best(near.filter(isPhone)),
      note: "outside the seat areas",
    };
  // The app counts a phone only above a high limit, and only when two pictures in a row show it. From 0.5 up the
  // model's best guess is already "phone" (as for the bar and the belt), so the screen may not say "No phone detected".
  if (own !== null && own >= HAZARD_MIN)
    return {
      text: "Maybe a phone",
      tone: "alert",
      score: own,
      note: s.readings?.phone_gate === "passed" ? "not sure enough to count as a phone" : "unvalidated model",
    };
  // The detector often loses a phone that is still in the hand for some pictures. While the app still follows the
  // place where it was (at most ten pictures), "No phone detected" would be wrong and "Phone seen" too much.
  const lost = (t: OverlayTrack) => t.flags.includes("lost") && !t.flags.includes("new");
  if (o.tracks.some((t) => isPhone(t) && lost(t) && (t.seat_id === s.seat_id || !t.seat_id || !shown.has(t.seat_id))))
    return { text: "Phone seen a moment ago", tone: "alert", score: null, note: "the app has lost sight of it" };
  // The app does not say which rider's hands it could not read, so no seat may claim "no phone".
  if (o.notes.includes("phone check failed"))
    return { text: "Can't check", tone: "none", score: null, note: "phone check failed: look for phones yourself" };
  // Seen in a live run (2027-01-01): a phone was held up, and the seat said "No phone detected" because nobody looked at the hands.
  if (o.model.pose && o.notes.some((n) => /^load shedding level [23]/.test(n)))
    return { text: "Can't check", tone: "none", score: null, note: "hand check paused: this computer is too slow" };
  return { text: "No phone detected", tone: "none", score: null, note: whoLooks(s, o) };
}

/** What a "No phone detected" is worth: when nobody looked at the hands with the phone model, more phones are missed. */
function whoLooks(s: OverlaySeat, o: Pick<VisionOverlay, "model" | "notes">): string | undefined {
  if (!o.model.pose) return "hand check off: pose model not installed";
  if (s.readings?.phone_not_loaded) return "phone model did not load: only the general detector is looking";
  if (s.readings && s.readings.phone_gate === null) return "no phone model yet: only the general detector is looking";
  // The model is there, but it has not seen this person's hands lately. An empty chair has no hands to look at.
  if (s.readings && s.readings.phone_score === null && (s.occupant || s.readings.unsure))
    return "hands not seen: only the general detector is looking";
  if (s.readings?.phone_hands_unseen) return "not all hands seen: only the general detector looks for the rest";
  return undefined;
}
