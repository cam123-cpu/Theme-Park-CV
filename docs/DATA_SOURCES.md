# Data sources: real demo footage

ClearToDispatch ships no third-party video. `scripts/fetch_clips.py` downloads a small set of
**openly licensed** clips listed in [`data/clips/manifest.json`](../data/clips/manifest.json),
verifies them and derives short demo clips. Video mode can then show real people seated in rows,
boarding and unboarding, and holding phones. This file is the attribution source for the UI and for
anyone redistributing a derived clip.

```bash
.venv/Scripts/python scripts/fetch_clips.py          # ~330 MB of originals -> data/clips/, derived -> sample_data/cc_*.mp4
.venv/Scripts/python scripts/fetch_clips.py --check  # verify pinned SHA-256 / Commons SHA-1 only
```

Then use `video_source: "sample:<id>"` (for example `sample:cc_i305_station`). The backend already
resolves `sample:<name>` to `sample_data/<name>.mp4` (`backend/app/vision/pipeline.py::resolve_source`,
or `CTD_SAMPLE_DATA_DIR`), so no backend change is needed.

## Rules the selection follows

* Only clips with a clear, machine-readable license: CC0, CC BY, CC BY-SA or public domain
  (Wikimedia Commons, license read from the Commons API `extmetadata` and the file page wikitext),
  or the Pexels License. **No NC or ND licenses**, because trimming, scaling, blurring and
  annotating all count as modification. **No "editorial use only"** footage.
* **Never downloaded from YouTube.** Two Commons files were originally published on YouTube under
  CC BY. Commons license reviewers verified that license (`{{YouTubeReview}}`), and the files are
  fetched from `upload.wikimedia.org`.
* No clip that features children prominently. Faces are small or distant where possible. The app
  blurs faces at display time and does no facial recognition.
* Polite fetching: only `upload.wikimedia.org` and `videos.pexels.com` over verified TLS, one file at
  a time, a size cap per file, and a generic User-Agent (`ClearToDispatch-demo-fetcher/1.0`, no personal
  data). Wikimedia's User-Agent policy asks bots to add contact info. Set `CTD_FETCH_USER_AGENT` if
  you want to add yours.
* Attribution travels with every file: `<id>.LICENSE.txt` is written next to the original
  (`data/clips/`) and next to the derived clip (`sample_data/`). It holds the author, source, license,
  original SHA-256 and the changes made. Derivatives of the CC BY-SA clip are CC BY-SA 4.0.

## Attribution table

Retrieved 2026-12-13. Derived = what `fetch_clips.py` writes to `sample_data/<id>.mp4`: trimmed to at
most 60 s, at most 1280 px wide, at most 30 fps, MPEG-4 Part 2 (`mp4v`; `--h264` tries H.264 if
OpenH264 is installed), audio removed.

| id (`sample:<id>`) | Title / author | License | Source page | Derived clip | Why it is useful |
|---|---|---|---|---|---|
| `cc_ttd_prestage` | "Top Thrill Dragster Off-Ride Footage, Cedar Point Strata Coaster", **Canobie Coaster** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (YouTube CC BY, Commons license-reviewed) | [Commons](https://commons.wikimedia.org/wiki/File:Top_Thrill_Dragster_Cedar_Point_Strata_Coaster_Off-Ride_Footage.webm) | 0-15 s, 1280x720, 29.97 fps | Full coaster train held at the launch pre-stage, every seat occupied, lap bars down; fixed shot, small faces |
| `cc_i305_station` | "Intimidator 305 Off-Ride Footage, Kings Dominion Intamin Giga Coaster", **Canobie Coaster** | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (YouTube CC BY, Commons license-reviewed) | [Commons](https://commons.wikimedia.org/wiki/File:Intimidator_305_Kings_Dominion_Intamin_Giga_Coaster_Off-Ride_Footage.webm) | 214-254 s of the original (40 s), 1280x720, 29.97 fps | Load station from the platform: seated riders, an attendant checking restraints, dispatch, then the next train arriving. Has an approximate calibration (below) |
| `cc_gatekeeper_dispatch` | "Cedar Point GateKeeper first hill", **Gregory Varnum** | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (own work; derived clip also CC BY-SA 4.0; Commons flags personality rights) | [Commons](https://commons.wikimedia.org/wiki/File:Cedar_Point_GateKeeper_first_hill_(1964).ogv) | 0-16 s, 1280x720 (from 4K), 30 fps | Train leaving the station with seated riders, then climbing the lift hill: near-to-far scale range |
| `cc_sf_cablecar_boarding` | "People Riding A Tram", **Ricky Esquivel** | [Pexels License](https://www.pexels.com/license/) | [Pexels](https://www.pexels.com/video/people-riding-a-tram-3062907/) | 0-60 s, 1280x720, 23.98 fps | Fixed camera on a stopped open-sided San Francisco cable car: passengers boarding and getting off, seated on bench rows |
| `cc_subway_phones` | "People Using The Train For Public Transportation", **Eno Eltora** | [Pexels License](https://www.pexels.com/license/) | [Pexels](https://www.pexels.com/video/people-using-the-train-for-public-transportation-3335296/) | full 6.2 s, 1280x720, 29.97 fps | Adults seated in a row, several holding phones (phone-in-hand path) |
| `cc_phone_in_hand` | "Crowded subway with people using smartphones", **Daneswara Eka** | [Pexels License](https://www.pexels.com/license/) | [Pexels](https://www.pexels.com/video/crowded-subway-with-people-using-smartphones-37689041/) | full 15.4 s, 1080x1920 portrait, 25 fps | Close-up of a seated passenger's hands using a phone; almost no faces |
| `cc_bleachers_rows` | "People Sitting on the Bleachers", **Kelly** | [Pexels License](https://www.pexels.com/license/) | [Pexels](https://www.pexels.com/video/people-sitting-on-the-bleachers-7353399/) | full 7.2 s, 1280x720, 24 fps | Fallback "rows of seated people": a dense crowd with small faces |

Short attribution lines for an on-screen credit are in each clip's `attribution` field in the
manifest, for example: *"Intimidator 305 Off-Ride Footage" by Canobie Coaster, via Wikimedia Commons,
CC BY 3.0 (trimmed, scaled, re-encoded).*

### Original files (pinned)

| id | Direct file URL | Bytes | SHA-256 | Original format |
|---|---|---|---|---|
| `cc_ttd_prestage` | https://upload.wikimedia.org/wikipedia/commons/c/c4/Top_Thrill_Dragster_Cedar_Point_Strata_Coaster_Off-Ride_Footage.webm | 53,929,870 | `3852b88d6d8e4f52aa3e664a9ff4a05caf698aa85881b551731fee8bd115ebf8` | WebM 1920x1080, 59.94 fps, 149.4 s |
| `cc_i305_station` | https://upload.wikimedia.org/wikipedia/commons/b/bd/Intimidator_305_Kings_Dominion_Intamin_Giga_Coaster_Off-Ride_Footage.webm | 99,794,219 | `1d7e7dd0b30e91011f0c4fff864aa04bb557876d18c1a3a5875d04dbfd82a89f` | WebM 1920x1080, 59.94 fps, 271.6 s |
| `cc_gatekeeper_dispatch` | https://upload.wikimedia.org/wikipedia/commons/6/63/Cedar_Point_GateKeeper_first_hill_%281964%29.ogv | 88,839,799 | `ba1bfeb4f8052140bd794284557206e65c53d2fca94ecc1b51ddaf5c21b07767` | Ogg Theora 3840x2160, 30 fps, 32.6 s |
| `cc_sf_cablecar_boarding` | https://videos.pexels.com/video-files/3062907/3062907-hd_1920_1080_24fps.mp4 | 45,911,995 | `46863aa17a075f0528c014c10ea72fe8f4da56c76a73fa9b7a6b3e66ca32e7b4` | MP4 1920x1080, 23.98 fps, 64.4 s |
| `cc_subway_phones` | https://videos.pexels.com/video-files/3335296/3335296-hd_1920_1080_30fps.mp4 | 4,079,510 | `c38e853f828f86c666cf5f70f6be7993aab2e326e6e99a680570ddb858fca06f` | MP4 1920x1080, 29.97 fps, 6.2 s |
| `cc_phone_in_hand` | https://videos.pexels.com/video-files/37689041/15979750_1080_1920_50fps.mp4 | 6,125,642 | `44dd155fcd6c074fada2317c5ea7f942500a70c4d908310b63989cc9c5e1f39c` | MP4 1080x1920, 50 fps, 15.4 s |
| `cc_bleachers_rows` | https://videos.pexels.com/video-files/7353399/7353399-hd_1920_1080_24fps.mp4 | 4,581,599 | `02bae373ef8148c6428078627a59bfae3b78aa6cb4fd3ad765c9575310732274` | MP4 1920x1080, 24 fps, 7.2 s |

The Commons files are also checked against the SHA-1 that Commons publishes. If a host re-publishes
a file, verification fails and nothing is kept. Re-pin only after looking at the new file
(`--pin` refuses to overwrite an existing SHA-256).

## Calibration

`config/rides/clip_cc_i305_station.yaml` is an **approximate** calibration for `sample:cc_i305_station`:
one car, the 3 rows nearest the camera, 2 seats per row, drawn on one frame (~18 s). Run it with
`CTD_RIDE_CONFIG=config/rides/clip_cc_i305_station.yaml`. Expect it to fit roughly at 15-22 s and
33-40 s. Outside those windows (handheld intro, the train moving), seats read UNKNOWN or the station
HOLDs. That is the conservative, correct output for an uncalibrated view. No other clip has a fixed
camera on a stationary train, so the others have no seat zones. Use them for detector checks or with
your own calibration (`docs/DATA_LABELING_GUIDE.md`, `sample_data/README.md`).

## What the clips do and do not show

* These are demo inputs. They are **not** labelled evaluation data, and `eval/` accuracy claims
  still require labelled clips.
* YOLOX-Nano (the default model) finds the seated riders in every clip. It rarely fires on phones at
  this resolution. On `cc_i305_station` it also produces frequent `suitcase` false positives on the
  restraint/seat hardware, which the loose-article policy turns into HOLDs. Those are real model
  errors on real footage.
* The people, venues and brands shown have not endorsed ClearToDispatch. Personality and trademark
  rights are not covered by the copyright licenses.

## Considered and rejected

| Candidate | Reason |
|---|---|
| Pexels "People Riding on a Roller Coaster" (9610479) | Recognizable branded theme-park IP (Wizarding World / Hagrid ride theming); the Pexels License does not clear trademarks |
| Commons "Blue Streak ... Off-Ride Footage" | Only usable shot is a close-up of a station row with a young child prominent |
| Commons "Maxx Force ... off-ride footage" | Usable station shot is mostly empty seats plus a close single rider (possibly a minor) |
| Commons "Tatsu, Six Flags Magic Mountain, station platform" | 320x240, washed out, unusable for detection |
| Commons "Dragon Khan and Shambhala climbing up" (CC0) | Riders too distant (a few pixels) |
| Commons Thunderhawk / Steel Vengeance / Millennium Force off-ride | Mostly track and structure shots; riders tiny or fleeting |
| Pexels "People Sitting on the Bleachers" (7353109) | Too dark; mostly empty bleachers |
| Pexels "People sitting on bleachers while having conversation" (8571519) | Portrait close-up group; adds nothing beyond `cc_bleachers_rows` |
| Pixabay | API needs a key and the pages block automated access; not used |
| Anything on YouTube, or NC/ND/editorial-only licensed | Excluded by policy |

Removed: `cc_tagada_ring_ride` (Pexels) was dropped after review because riders may be minors; the brief excludes footage where children are prominent.
