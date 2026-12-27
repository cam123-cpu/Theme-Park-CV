/**
 * What the bench screen says for a message of the live feed, case by case.
 * scripts/rehearse.py is tested against the same file (backend/tests/bench/test_rehearse.py), so the rehearsal
 * always judges the words the screen really shows.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { normalizeOverlay } from "../../lib/vision";
import {
  beltReading,
  holdBlocked,
  personText,
  phoneReading,
  restraintReading,
  type BlockedMemory,
} from "./readings";

interface Case {
  name: string;
  /** `says` is null for a message that the screen does not show at all. */
  frames: { at: number; overlay: unknown; says: Record<string, Record<string, string>> | null }[];
}

const file = path.join(path.dirname(fileURLToPath(import.meta.url)), "readings.cases.json");
const { cases } = JSON.parse(readFileSync(file, "utf8")) as { cases: Case[] };

describe("bench screen words (cases shared with scripts/rehearse.py)", () => {
  it("has cases", () => expect(cases.length).toBeGreaterThan(10));

  it.each(cases)("$name", ({ frames }) => {
    const memory: BlockedMemory = new Map();
    for (const { at, overlay, says } of frames) {
      const o = normalizeOverlay(overlay);
      if (o === null || says === null) {
        expect(o, `at ${at} ms: only a message without a picture size is ignored`).toBe(says);
        continue;
      }
      const shown = { ...o, seats: holdBlocked(o.seats, memory, at) };
      const got = Object.fromEntries(
        shown.seats.map((s) => [
          s.seat_id,
          {
            person: personText(s, shown),
            bar: restraintReading(s).text,
            belt: beltReading(s).text,
            phone: phoneReading(s, shown).text,
          },
        ]),
      );
      expect(got, `at ${at} ms`).toEqual(says);
    }
  });
});
