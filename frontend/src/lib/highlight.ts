/** Maps the current selection to the scene elements that should be highlighted. */
import type { BlockingReason, StationCheck, StationSnapshot } from "./contracts";
import { parseSeatId } from "./contracts";
import type { Selection, SelectionKind } from "./store";

export interface HighlightSet {
  seats: Set<string>;
  gates: Set<string>;
  zones: Set<string>;
  articles: Set<string>;
  persons: Set<string>;
  train: boolean;
  camera: boolean;
}

export const emptyHighlight = (): HighlightSet => ({
  seats: new Set(),
  gates: new Set(),
  zones: new Set(),
  articles: new Set(),
  persons: new Set(),
  train: false,
  camera: false,
});

function addCheck(h: HighlightSet, c: StationCheck, snap: StationSnapshot) {
  switch (c.kind) {
    case "gate":
      if (c.subject_id) h.gates.add(c.subject_id);
      break;
    case "restricted_zone":
      for (const z of snap.scene?.zones ?? []) if (z.zone_type === "RESTRICTED") h.zones.add(z.zone_id);
      if (c.subject_id) h.zones.add(c.subject_id);
      break;
    case "platform_objects":
      for (const z of snap.scene?.zones ?? [])
        if (z.zone_type === "PLATFORM" || z.zone_type === "EXIT_PATH") h.zones.add(z.zone_id);
      for (const id of c.evidence?.object_ids ?? []) h.articles.add(id);
      break;
    case "train_alignment":
      h.train = true;
      break;
    case "operator":
      for (const p of snap.scene?.persons ?? []) if (p.role === "OPERATOR") h.persons.add(p.track_id);
      for (const z of snap.scene?.zones ?? []) if (z.zone_type === "OPERATOR_STATION") h.zones.add(z.zone_id);
      break;
    case "camera_freshness":
    case "camera_quality":
    case "model_health":
      h.camera = true;
      break;
    default:
      if (c.scope === "SEAT" && c.subject_id) h.seats.add(c.subject_id);
      for (const s of c.candidate_seats) h.seats.add(s);
      for (const id of c.evidence?.object_ids ?? []) h.articles.add(id);
  }
}

export function computeHighlight(sel: Selection | null, snap: StationSnapshot | null): HighlightSet {
  const h = emptyHighlight();
  if (!sel || !snap) return h;
  const ids = [sel.id, ...(sel.ids ?? [])];
  const addSeatLike = (id: string) => {
    if (parseSeatId(id)) h.seats.add(id);
  };
  switch (sel.kind) {
    case "seat":
      ids.forEach(addSeatLike);
      break;
    case "article": {
      for (const id of ids) {
        if (parseSeatId(id)) {
          h.seats.add(id);
          continue;
        }
        h.articles.add(id);
        const t = snap.articles.find((a) => a.track_id === id);
        if (t?.seat_id) h.seats.add(t.seat_id);
        t?.candidate_seats.forEach((s) => h.seats.add(s));
      }
      break;
    }
    case "gate":
      ids.forEach((id) => h.gates.add(id));
      break;
    case "zone":
      ids.forEach((id) => h.zones.add(id));
      break;
    case "train":
      h.train = true;
      break;
    case "camera":
      h.camera = true;
      break;
    case "operator":
      ids.forEach((id) => h.persons.add(id));
      if (h.persons.size === 0 || !snap.scene?.persons.some((p) => h.persons.has(p.track_id))) {
        for (const p of snap.scene?.persons ?? []) if (p.role === "OPERATOR") h.persons.add(p.track_id);
      }
      break;
    case "check": {
      const c = snap.checks.find((x) => x.check_id === sel.id);
      if (c) addCheck(h, c, snap);
      break;
    }
  }
  if (sel.checkId && sel.kind !== "check") {
    const c = snap.checks.find((x) => x.check_id === sel.checkId);
    if (c && sel.kind !== "seat" && sel.kind !== "article") addCheck(h, c, snap);
  }
  return h;
}

const KIND_MAP: Record<BlockingReason["highlight"]["kind"], SelectionKind> = {
  seat: "seat",
  zone: "zone",
  gate: "gate",
  camera: "camera",
  operator: "operator",
  article: "article",
  train: "train",
};

/** Selection produced by clicking a blocking reason. */
export function selectionForReason(r: BlockingReason): Selection {
  const ids = r.highlight.ids.length ? r.highlight.ids : r.subject_id ? [r.subject_id] : [r.check_id];
  return { kind: KIND_MAP[r.highlight.kind] ?? "check", id: ids[0], ids: ids.slice(1), checkId: r.check_id };
}
