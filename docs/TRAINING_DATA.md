# Real-image training data (restraint state, phone in hand)

This file covers the **real, openly licensed** crops used to train and test two classifiers. The
synthetic renderers (`training/synth/`) are covered elsewhere.

* **(R) restraint state.** One crop per seat or rider. Classes are `LOCKED`, `CLOSED_UNVERIFIED`,
  `PARTIAL` and `OPEN`, plus the dataset-only labels `no_restraint_visible` and `unsure`.
* **(P) phone in hand.** A crop of the hand or wrist region, labelled `phone`, `no_phone` or `unsure`.

Images are never committed. Only the scripts and the JSONL manifests are. A fresh checkout rebuilds
the image store under `data/train/` (gitignored) with the commands below.

> **Status of the labels.** Every restraint label and every clip-derived phone label was made
> **by an AI assistant looking at the crops** (`label_source: "ai_assisted"`). **None of them has been
> verified by a human yet.** The labels are conservative, but they are still unverified. Verify them
> with the label tool (below) before you rely on any metric computed from them. Phone labels for
> Open Images come from Open Images boxes (`open_images_bbox`). Each one follows a geometric rule,
> and none was looked at individually.

## Files

| Path | What it is |
|---|---|
| `training/data/restraint_manifest.jsonl`, `training/data/phone_manifest.jsonl` | One record per crop (committed) |
| `training/data/belt_manifest.jsonl` | Belt labels for our own footage; created by the first `import_footage.py` run |
| `training/data/common.py` | Shared helpers, label vocabularies, the manifest schema and polite HTTP |
| `training/data/fetch_commons.py` | Wikimedia Commons: search, then license filter, download, person / full / manual crops, manifest |
| `training/data/commons_manual_crops.json` | Hand-drawn seat boxes for Commons photos of empty trains, where the detector finds no rider |
| `training/data/fetch_open_images.py` | Open Images V7: streamed annotation filtering, selection, download, hand/wrist crops, coaster rider crops |
| `training/data/extract_clips.py` | Crops from the 7 licensed demo clips (YOLOX riders, i305 seat polygons, MediaPipe wrist crops) |
| `training/data/import_footage.py` | Your own footage to crops; see [OWN_FOOTAGE.md](OWN_FOOTAGE.md) |
| `training/data/dedupe_split.py` | Perceptual-hash near-duplicate removal, then group-aware splits |
| `training/data/ai_label.py` | Contact sheets for batch viewing, and `apply` for AI-assisted labels |
| `training/data/check_data.py` | Do we have enough of our own confirmed pictures? READY or NOT READY, with every reason |
| `training/data/whats_missing.py` | Counts bar x belt x light (and phone x light) in our own footage, and names the five emptiest combinations |
| `training/data/zip_images.py` | Zips our own pictures for Cam, and prints what Cam must delete and which numbers Cam's check should show |
| `training/data/stats.py` | Prints the count tables in this file |
| `training/label_tool/` | Local web tool for human verification (`server.py` and `index.html`, stdlib only) |
| `training/data/human_label_log.jsonl` | Append-only audit log of human label changes (created on first use) |
| `data/train/{restraint,phone}/<source>/*.jpg` | Crops, 160 px short side, JPEG q92 (gitignored) |
| `data/train/_raw/`, `data/train/_oi_meta/`, `data/train/_commons_meta/` | Downloaded originals and working files (gitignored, safe to delete after cropping) |

## Rebuild

Use the backend venv, which has OpenCV, onnxruntime, MediaPipe and PyYAML. Run one heavy step at a time.

```bash
P=.venv/Scripts/python
$P training/data/extract_clips.py                       # needs sample_data/cc_*.mp4 (scripts/fetch_clips.py)
$P training/data/fetch_open_images.py all               # streams ~8 GB of CSVs (nothing stored), fetches ~1.8 GB of images
$P training/data/fetch_commons.py all --interval 1.5    # ~1,400 thumbnails at <= 1 request / 1.5 s; honours 429 Retry-After
$P training/data/dedupe_split.py                        # phash, near-duplicate exclusion, groups, splits (see below)
$P training/data/stats.py                               # counts
```

Every builder merges into the manifests by `id`. A rebuild **keeps existing labels and splits**
(a `human` label is never overwritten). Do not run builders while the label tool is open, because
both rewrite the manifest.

## Manifest schema

One JSON object per line. Keys the training code can rely on:

| Key | Meaning |
|---|---|
| `id` | Unique crop id (`clip_…`, `cm_…` for Commons, `oi_…` for Open Images) |
| `path` | Repo-relative path of the 160-px JPEG crop |
| `task` | `restraint` or `phone` |
| `label` | Restraint: `LOCKED`, `CLOSED_UNVERIFIED`, `PARTIAL`, `OPEN`, `no_restraint_visible`, `unsure`, or `null`. Phone: `phone`, `no_phone`, `unsure`, or `null` |
| `label_source` | `open_images_bbox`, `ai_assisted`, `human`, or `null` |
| `source` | `clip`, `wikimedia_commons` or `open_images` |
| `source_url`, `image_url`, `author`, `license`, `license_url` | Per-item attribution. The license is read per item, never assumed |
| `split` | `train`, `val`, `test`, or `null` (excluded records) |
| `sha256` | Hash of the crop file |
| `parent_image_id` | `clip:<id>`, `commons:<file>` or `oi:<ImageID>`. Every crop of one parent shares it |
| `group_id`, `split_reason` | Split group (parent images joined with their perceptual near-duplicates) and why the group got its split |
| `excluded` | Present means **do not use**: `near_duplicate_of:<id>`, `child_subject`, `human_excluded`, `missing_file` |
| `phash` | 64-bit DCT perceptual hash (hex) |
| extras | `crop_method`, `label_note`, `labeled_at`, `label_rule`, `neg_kind`, `held_object`, `det_conf`, `clip_time_s`, `seat_id`, `commons_query_tags`, `oi_image_label`, ... |

**Trainable records** are those with no `excluded` key whose label is neither `null` nor `unsure`.
For restraint, map the labels onto the 5-score training contract of `training/synth`
(`common.RESTRAINT_TO_TRAIN_CLASS`): `OPEN`→OPEN, `PARTIAL`→PARTIAL, `CLOSED_UNVERIFIED`→CLOSED,
`LOCKED`→LOCKED, `no_restraint_visible`→NOT_VISIBLE.

### How the crops are made

* **Restraint, riders.** The YOLOX-Nano person box is padded 12 % on each side, 5 % above and
  25 % below, because the lap bar sits at or below the bottom of a seated person box. This
  approximates the seat-region crop the pipeline uses (seat-polygon bounding box).
* **Restraint, seats.** For `cc_i305_station` at clip time 15-22 s, the bounding boxes of the
  approximate seat polygons in `config/rides/clip_cc_i305_station.yaml`. For Commons photos of
  empty trains, hand-drawn seat boxes (`commons_manual_crops.json`).
* **Restraint, whole image.** For Commons close-up queries, and for any Commons image with no
  detected person, a centre square of the whole image. Most of these are track or scenery shots.
  They serve as `no_restraint_visible` negatives.
* **Phone, Open Images hand boxes.** A "Human hand" box that overlaps a "Mobile phone" box (≥15 %
  of either box) gives `phone`. The crop is the union of the two boxes, padded 25 %, squared.
  A hand box in an image with **no** phone box gives `no_phone`: `neg_kind` is `empty`, or
  `other_object` when the hand overlaps a bottle, cup, mug, remote, camera, microphone, book, pen,
  cutlery, tablet, drink, can, umbrella, handbag or similar. Hands far from a phone *in a phone
  image* are skipped as ambiguous.
* **Phone, wrist crops** (`crop_method: app.vision.augment.wrist_crop_regions`). The live
  pipeline's exact geometry: YOLOX person, then MediaPipe wrists, then one square per person
  around the visible wrists with side = max(48, 0.45 × person height, wrist spread + 24). On
  Open Images, `phone` means a phone box is ≥50 % inside the crop **and** a wrist lies within the
  phone box grown by half its longer side. `no_phone` means the image has no phone box at all.
  Anything in between is skipped.
* **Phone, phone-box crops** (`label_rule` says "not necessarily in hand"). Extra positives: a phone
  box ≥80 % inside a detected person box, cropped at the wrist-crop scale. A spot check of 30
  positives found most phones clearly in a hand, plus a few on a lanyard, a tablet, or a phone
  lying on a laptop. These crops are noisier than the other two rules.
* Every crop is resized to **160 px on the short side**. Upscaling is capped at 2×, and crops whose
  hand or person box is too small are dropped.

### Splits (`dedupe_split.py`)

It needs the public pictures on your computer. If any is missing it stops and changes nothing. After a rebuild, a few may no
longer be online: only then run it with `--drop-missing`, which takes them out of the lists.

1. Each crop gets a 64-bit DCT perceptual hash. Within a task, crops within 6 bits of a kept crop
   are excluded as near-duplicates (`near_duplicate_of:<id>`). Labelled and human-verified crops
   are kept in preference.
2. Groups are formed by union-find over the same `parent_image_id` **or** a hash distance of
   10 bits or less. Re-uploads and the same photo in two sources therefore land in one group.
3. Splits are assigned **per group**, from a deterministic SHA-1 of the group id:
   * restraint: **test** = every clip-derived group plus about 25 % of Wikimedia Commons groups
     (held out). Val is about 15 % of the rest, train is the remainder.
   * phone: **test** = every clip-derived group plus about 10 % of Open Images groups. Val is
     about 15 % of the rest, train is the remainder.

   No crop of a clip or parent image appears in two splits. The restraint test set is real ride
   imagery: the three coaster clips and held-out Commons photos.

## Sources and licenses

| Source | What | License handling |
|---|---|---|
| Demo clips (`data/clips/manifest.json`, `docs/DATA_SOURCES.md`) | `cc_i305_station`, `cc_ttd_prestage` (CC BY 3.0, Canobie Coaster, via Commons); `cc_gatekeeper_dispatch` (CC BY-SA 4.0, Gregory Varnum); `cc_sf_cablecar_boarding`, `cc_subway_phones`, `cc_phone_in_hand`, `cc_bleachers_rows` (Pexels License) | Copied per crop from the clip manifest, including the attribution string. Derivatives of the CC BY-SA clip stay CC BY-SA 4.0 |
| Wikimedia Commons (API, `extmetadata`) | Full-text file searches for coasters, lap bars, OTSR, stations, riders, dark rides, flumes, drop towers (German and French terms too), plus a second pass for empty trains in stations | Kept only if the license is CC0, PD, CC BY or CC BY-SA. Skipped: NC, ND, non-free, GFDL-only, unknown (29 files). Author is taken from `Artist`/`Credit` and the license URL is recorded per crop |
| Open Images V7 (Google) | Bounding boxes (Human hand, Mobile phone, everyday objects, Boy/Girl for exclusion) and human-verified image labels (Roller coaster, Amusement ride) | Images: each image's license URL, author and Flickr page are taken from the official image-ids CSVs (all CC BY 2.0). Annotations: CC BY 4.0. Images come from the CVDF mirror `open-images-dataset.s3.amazonaws.com`. That mirror does not host the non-boxable images, so for those (coaster images only) the fallback is the Flickr `Thumbnail300KURL` from the same official CSV |

Never used: YouTube, any NC or ND material, any source without a per-item license.

Fetching etiquette: the generic User-Agent `ClearToDispatch-demo-fetcher/1.0` (no personal data);
at least 1 s between Commons API and upload requests (the thumbnail pass ran at 1.5-3 s);
`Retry-After` and exponential backoff on 429/5xx. The large Open Images CSVs are streamed and
filtered line by line, never stored.

## Counts

Snapshot after the build of 2026-12-13. To regenerate, run `.venv/Scripts/python training/data/stats.py`.
"usable" means not `excluded`. Rows labelled `None` are crops that have not been labelled yet.

Restraint, summary. **2,344 real crops carry an (unverified) AI-assisted label.** 1,973 of them
are trainable (208 `CLOSED_UNVERIFIED`, 14 `OPEN`, 1,751 `no_restraint_visible`); the other 371 are
`unsure`. There are **0 `PARTIAL` and 0 `LOCKED`**. The restraint **test** split has 737 usable
crops: all three coaster clips (290 crops, of which 125 are `CLOSED_UNVERIFIED`, 71
`no_restraint_visible` and 93 `unsure`) and 447 held-out Commons crops (376 negatives, 7 `OPEN`,
6 `CLOSED_UNVERIFIED`, 58 `unsure`). The 365 unlabelled crops are Open Images "Amusement ride"
rider crops: mostly carousels and kiddie rides, low value, left unlabelled.

Phone, summary. Open Images crops by rule:

| Rule | phone | no_phone |
|---|---|---|
| Hand box overlaps phone box / hand box in an image without a phone | 254 | 3,389 empty + 1,538 other object |
| Live wrist-crop geometry (MediaPipe) | 169 | 3,278 |
| Phone box inside a person box (noisier) | 394 | 0 |

The clip wrist crops (all test) have 41 `phone`, 176 `no_phone` and 213 `unsure`, all
AI-assisted. 64 cable-car crops are still unlabelled.

### restraint: 2923 records, 2709 usable (not excluded); excluded: {'near_duplicate_of': 40, 'child_subject': 174}

restraint - label x split (usable crops)

| | train | val | test | None | total |
|---|---|---|---|---|---|
| CLOSED_UNVERIFIED | 67 | 10 | 131 | 0 | 208 |
| None | 321 | 43 | 1 | 0 | 365 |
| OPEN | 4 | 3 | 7 | 0 | 14 |
| no_restraint_visible | 1084 | 220 | 447 | 0 | 1751 |
| unsure | 192 | 28 | 151 | 0 | 371 |
| **total** | 1668 | 304 | 737 | 0 | 2709 |

restraint - label x source

| | clip | open_images | wikimedia_commons | total |
|---|---|---|---|---|
| CLOSED_UNVERIFIED | 125 | 37 | 46 | 208 |
| None | 1 | 364 | 0 | 365 |
| OPEN | 0 | 0 | 14 | 14 |
| no_restraint_visible | 71 | 114 | 1566 | 1751 |
| unsure | 93 | 76 | 202 | 371 |
| **total** | 290 | 591 | 1828 | 2709 |

restraint - label_source x split

| | train | val | test | None | total |
|---|---|---|---|---|---|
| None | 321 | 43 | 1 | 0 | 365 |
| ai_assisted | 1347 | 261 | 736 | 0 | 2344 |
| **total** | 1668 | 304 | 737 | 0 | 2709 |

restraint licenses: CC BY 4.0: 860, CC BY 2.0: 816, CC BY-SA 4.0: 321, CC BY 3.0: 250, CC BY-SA 3.0: 172, Public domain: 118, CC BY-SA 2.0: 86, CC0: 39, CC BY 2.5: 37, Attribution: 8, CC BY-SA 2.5: 2
restraint distinct parent images/clips by source: {'clip': 3, 'wikimedia_commons': 1337, 'open_images': 274}

### phone: 9720 records, 9516 usable (not excluded); excluded: {'child_subject': 112, 'near_duplicate_of': 92}

phone - label x split (usable crops)

| | train | val | test | None | total |
|---|---|---|---|---|---|
| None | 0 | 0 | 64 | 0 | 64 |
| no_phone | 6188 | 1219 | 974 | 0 | 8381 |
| phone | 626 | 124 | 108 | 0 | 858 |
| unsure | 0 | 0 | 213 | 0 | 213 |
| **total** | 6814 | 1343 | 1359 | 0 | 9516 |

phone - label x source

| | clip | open_images | total |
|---|---|---|---|
| None | 64 | 0 | 64 |
| no_phone | 176 | 8205 | 8381 |
| phone | 41 | 817 | 858 |
| unsure | 213 | 0 | 213 |
| **total** | 494 | 9022 | 9516 |

phone - label_source x split

| | train | val | test | None | total |
|---|---|---|---|---|---|
| None | 0 | 0 | 64 | 0 | 64 |
| ai_assisted | 0 | 0 | 430 | 0 | 430 |
| open_images_bbox | 6814 | 1343 | 865 | 0 | 9022 |
| **total** | 6814 | 1343 | 1359 | 0 | 9516 |

phone licenses: CC BY 2.0: 9022, Pexels License: 382, CC BY 3.0: 74, CC BY-SA 4.0: 38
phone distinct parent images/clips by source: {'clip': 7, 'open_images': 4019}

## Exclusions

* **Children.** Open Images images containing any `Boy` or `Girl` box are skipped (139,908
  images), as are images whose title contains a child word. Commons files whose title or
  description contains a child word are skipped (212 files). During AI-assisted viewing, every crop
  where a child or young teen looked like the clear subject was marked
  `excluded: "child_subject"` and its image file was deleted. Amusement-ride imagery is
  full of children (kiddie rides, carousels), so this removed a lot. Age cannot be judged reliably
  from a crop, so the rule leaned towards excluding.
* **Rotation.** Open Images images with a non-zero `Rotation` were skipped (197).
* **Depictions.** Open Images phone or hand boxes flagged `IsDepiction` (posters, screens,
  drawings) were skipped.
* **Near-duplicates.** Excluded by `dedupe_split.py`. Consecutive clip frames account for most of them.
* **Irrelevant Commons hits.** Full-text search also matches railway "trains" and "cars" (for
  example Toyota *Coaster* buses and Amtrak *Coaster* trains). Files with no ride word in the title
  or description are not downloaded. The rest are kept as `no_restraint_visible` negatives.

## Known biases and limitations

* **The restraint classes are badly imbalanced.** Real imagery is almost all
  `no_restraint_visible` (track shots, crowds, queues) or `CLOSED_UNVERIFIED` (riders on a
  moving or dispatching train). Real `OPEN` examples are a handful of empty-train close-ups.
  **No real `PARTIAL` or `LOCKED` example was found.** A lock indicator is essentially never
  visible in public photos, and photographers rarely catch a restraint half-way. These two classes
  must come from synthetic data or new footage. Without one of those, the real test set cannot
  measure them.
* `CLOSED_UNVERIFIED` was used for every restraint that looks down on a rider. Nothing in these
  images shows a verified lock.
* The AI-assisted restraint labels are **conservative but unverified**. Small, occluded or
  rear-view riders were mostly marked `unsure`. Some `CLOSED_UNVERIFIED` labels rest on context: a
  train on the lift hill or dispatching must have its restraints closed. The `label_note` field
  records that reasoning (for example `rear_view_OTSR_down`, `on-ride_POV_OTSR_down`).
* **Clip crops are highly correlated.** Most `cc_i305_station` crops are the same few riders a
  second apart. The test set therefore has fewer independent examples than its count suggests.
  Report per-clip metrics.
* **Open Images phone negatives may contain unannotated phones.** `no_phone` means "no phone box
  in the image". Open Images boxes are not exhaustive for every class. `other_object` negatives
  rely on object boxes that overlap the hand.
* **Few real phone positives** (Open Images has only ~4,800 boxable phone images, and most are
  product shots). Clip phone positives come mostly from `cc_phone_in_hand` and `cc_subway_phones`.
  The bleachers and cable-car wrist crops are mostly `unsure` or `no_phone` hard negatives:
  holding a cup, hat, ticket, bag, pole or a ride restraint.
* Crops from Open Images and Commons are consumer photos. Lighting, angles and resolution differ
  from a fixed station camera. Rider crops from the YOLOX-Nano box will drift from the seat-polygon
  crop the pipeline uses at inference.
* Faces appear in many crops. They are used only to train state classifiers. The project does no
  facial recognition or identification, and the app blurs faces at display time.

## Label tool (human verification)

```bash
.venv/Scripts/python training/label_tool/server.py      # then open http://127.0.0.1:8765/
```

* Choose the task (restraint, belt or phone), a filter (default "needs human": every crop no person has
  labelled yet) and optionally a source. "unsure only" lists the ones to look at again.
* The top line counts done, left and excluded crops for the chosen source. A person's `unsure` counts as done.
* Keys, restraint: `1` LOCKED, `2` CLOSED_UNVERIFIED, `3` PARTIAL, `4` OPEN,
  `5` no_restraint_visible, `0` unsure.
* Keys, belt: `1` UNBUCKLED, `2` BUCKLED, `3` no_belt_visible, `0` unsure.
* Keys, phone: `1` phone, `2` no_phone, `0` unsure.
* `Enter` accepts the shown label as human-verified. `←`/`→` move between crops. `x` excludes a
  crop (child subject, irrelevant or broken). `z` removes the exclusion.
  Both also apply to the same picture in the other lists (a seat crop is in the bar and the belt list).
* The panel shows the current `label`, its `label_source` (colour-coded), the crop method,
  attribution and a link to the source page.
* Every change is written to the manifest immediately (`label_source: "human"`, `labeled_at`) and
  appended to `training/data/human_label_log.jsonl`. The server listens on 127.0.0.1 only and
  serves only images listed in a manifest under `data/train/`.

After a labelling session, run `training/data/stats.py` for the new counts. Do not run `dedupe_split.py` then: it is only for
rebuilding the public pictures.
