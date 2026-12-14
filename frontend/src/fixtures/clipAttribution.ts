/**
 * Attribution for the openly licensed demo clips (copied from data/clips/manifest.json; see
 * docs/DATA_SOURCES.md). Used for the Live CV HUD "Footage:" line when a `sample:<id>` clip plays
 * and the backend overlay carries no attribution of its own. Regenerate if the manifest changes.
 */
import type { FootageAttribution } from "../lib/contracts";

export const CLIP_ATTRIBUTION: Record<string, FootageAttribution> = {
  cc_ttd_prestage: {
    title: "Top Thrill Dragster Off-Ride Footage, Cedar Point Strata Coaster",
    author: "Canobie Coaster",
    license: "CC BY 3.0",
    url: "https://commons.wikimedia.org/wiki/File:Top_Thrill_Dragster_Cedar_Point_Strata_Coaster_Off-Ride_Footage.webm",
  },
  cc_i305_station: {
    title: "Intimidator 305 Off-Ride Footage, Kings Dominion Intamin Giga Coaster",
    author: "Canobie Coaster",
    license: "CC BY 3.0",
    url: "https://commons.wikimedia.org/wiki/File:Intimidator_305_Kings_Dominion_Intamin_Giga_Coaster_Off-Ride_Footage.webm",
  },
  cc_gatekeeper_dispatch: {
    title: "Cedar Point GateKeeper first hill (1964)",
    author: "Gregory Varnum",
    license: "CC BY-SA 4.0",
    url: "https://commons.wikimedia.org/wiki/File:Cedar_Point_GateKeeper_first_hill_(1964).ogv",
  },
  cc_sf_cablecar_boarding: {
    title: "People Riding A Tram (San Francisco cable car)",
    author: "Ricky Esquivel",
    license: "Pexels License",
    url: "https://www.pexels.com/video/people-riding-a-tram-3062907/",
  },
  cc_subway_phones: {
    title: "People Using The Train For Public Transportation",
    author: "Eno Eltora",
    license: "Pexels License",
    url: "https://www.pexels.com/video/people-using-the-train-for-public-transportation-3335296/",
  },
  cc_phone_in_hand: {
    title: "Crowded subway with people using smartphones",
    author: "Daneswara Eka",
    license: "Pexels License",
    url: "https://www.pexels.com/video/crowded-subway-with-people-using-smartphones-37689041/",
  },
  cc_bleachers_rows: {
    title: "People Sitting on the Bleachers",
    author: "Kelly",
    license: "Pexels License",
    url: "https://www.pexels.com/video/people-sitting-on-the-bleachers-7353399/",
  },
};

/** Attribution for a run's video source ("sample:<id>", "<id>.mp4", …), or null. */
export function clipAttribution(videoSource: string | null | undefined): FootageAttribution | null {
  if (!videoSource) return null;
  const id = videoSource
    .replace(/^sample:/, "")
    .replace(/^.*[\\/]/, "")
    .replace(/\.[a-z0-9]+$/i, "");
  return CLIP_ATTRIBUTION[id] ?? null;
}
