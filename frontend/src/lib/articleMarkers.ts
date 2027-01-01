/**
 * Which loose-article markers to draw on the overhead station map.
 *
 * Every camera tracks an item separately and reports its box in its own pixels. Drawing all of them
 * shows one phone several times, partly on the wrong seat. Here each physical object gets one marker,
 * placed in overhead coordinates. An item only an angled camera sees is still drawn: never hidden.
 */
import type { ArticleTrackStatus, BBox, LooseArticleTrack, StationSnapshot } from "./contracts";

export interface ArticleMarker {
  /** The most serious report of this object, with its box in overhead coordinates. */
  track: LooseArticleTrack & { bbox: BBox };
  /** All reports of this object, so that selecting any of them highlights the marker. */
  trackIds: string[];
}

const SEVERITY: Record<ArticleTrackStatus, number> = {
  HOLD: 4,
  RECHECK: 3,
  PENDING_WARNING: 2,
  ALLOWED: 1,
  CLEARED: 0,
};

/** A box of the same size as `size`, in the middle of the seat. */
function boxOnSeat(snapshot: StationSnapshot, seatId: string | null, size: BBox): BBox | null {
  const polygon = seatId ? snapshot.scene?.seat_polygons[seatId] : undefined;
  if (!polygon?.length) return null;
  const xs = polygon.map((p) => p[0]);
  const ys = polygon.map((p) => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2 + (snapshot.scene?.train_offset_x ?? 0);
  const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const w = (size.x2 - size.x1) / 2;
  const h = (size.y2 - size.y1) / 2;
  return { x1: cx - w, y1: cy - h, x2: cx + w, y2: cy + h };
}

export function articleMarkers(snapshot: StationSnapshot): ArticleMarker[] {
  const cameras = snapshot.camera_ids ?? [];
  const multiCamera = cameras.length > 1;
  // With several cameras the backend names tracks "<camera_id>:<id>"; the first camera is the overhead one.
  const isOverhead = (t: LooseArticleTrack) => !multiCamera || t.track_id.startsWith(`${cameras[0]}:`);

  const groups = new Map<string, LooseArticleTrack[]>();
  for (const t of snapshot.articles) {
    if (!t.bbox || t.status === "CLEARED") continue;
    // No shared object id: we cannot know that two reports are one object, so draw both.
    const key = multiCamera && t.source_object_id ? `object:${t.source_object_id}` : `track:${t.track_id}`;
    groups.set(key, [...(groups.get(key) ?? []), t]);
  }

  return [...groups.values()].map((tracks) => {
    const overhead = tracks.find(isOverhead);
    const worst = tracks.reduce((a, b) => {
      const diff = SEVERITY[b.status] - SEVERITY[a.status];
      return diff > 0 || (diff === 0 && b === overhead) ? b : a;
    });
    const bbox =
      overhead?.bbox ??
      snapshot.scene?.articles.find((a) => a.object_id === worst.source_object_id)?.bbox ??
      boxOnSeat(snapshot, worst.seat_id, worst.bbox!) ??
      worst.bbox!;
    return { track: { ...worst, bbox }, trackIds: tracks.map((t) => t.track_id) };
  });
}
