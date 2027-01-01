# Model card: wrist-crop phone-in-hand classifier (`models/phone_classifier.onnx`)

**Status: trained locally, NOT gated.** It can only ADD phone-in-hand evidence at confidence ≤ 0.6.
It never removes or lowers a detector phone, so it can only make the station stricter. Nothing below is
a certified or field-validated accuracy claim.

## Summary

| | |
|---|---|
| Task | binary: is a phone held in this wrist crop? classes `(no_phone, phone)` |
| Architecture | MobileNetV3-Small (torchvision), last layer replaced (2 outputs) |
| Initialisation | torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1` (see Licenses) |
| Input | float32 `[1, 3, 128, 128]` RGB, ImageNet mean/std, `cv2.INTER_AREA` resize, no letterbox (`app.vision.phone_classifier.preprocess_phone_crop`, imported by the trainer) |
| Output | float32 `[1, 2]` probabilities = `softmax(logits / T)`, T = 0.92 fitted on real val |
| Runtime | onnxruntime CPU, opset 17, all weights embedded; the backend has no torch dependency |
| Built by | `training/train/train_phone.py --name p1` (recipe `training/train/recipe.json`, rebuild `training/train/build_models.py`) |
| File | locally built, gitignored, not downloadable. SHA-256 pinned in `backend/app/vision/model_table.py` `LOCAL_MODELS` |
| Gate | `training/eval/gate.json` entry `phone_classifier.onnx`: **not passed** (0 human-labelled test crops) |

## How the app uses it
`augment.detect_articles_in_crops` runs it on each wrist crop that the pipeline already cuts for the
detector (`wrist_crop_regions`: MediaPipe wrists, square side ≥ 0.45 × person height). If the detector found
no phone in that crop and P(phone) ≥ the threshold (0.9, chosen on real val; 0.9 also when the gate entry is
missing), one `"cell phone"` detection with `class_id = -1` and the crop box is added. Ungated, its confidence
is `min(P, 0.6)`. The loose-article engine treats it like any other phone evidence.

Gate criteria (re-computed by the backend from raw counts, for the exact pinned file): ≥ 200 HUMAN-labelled
real test crops, ≥ 50 of them positive, phone precision ≥ 95 %, and ≥ 50 % of the phones found (recall) at the threshold. Only then is the 0.6 cap
lifted. Even gated, the classifier only ever adds evidence. A gate entry that has not passed can lower the 0.9 threshold
(more evidence) but never raise it. The app also refuses an entry that the evaluation refused (`refused_because`), and one with impossible
counts, such as more phones than pictures.

**The recall rule is new (task 16) and a proposal: Joseph and Ryan still have to agree to the 50 %.** Before it, a model that finds 1
of 50 phones without a false alarm passed. The number is a judgement, not from a standard: 25 of 50 found shows a true rate of at least
37.6 % (one-sided 95 % limit) if the crops are independent, and frames of one clip are not. It stands in one place, `GATE_MIN_RECALL` in
`backend/app/vision/phone_classifier.py`. A model refused for this keeps its threshold (at most 0.9) and the cap, so no phone is
hidden.

**A limit above 0.9 does not pass either (task 16).** Without a passed gate the app uses at most 0.9. The test script may pick a limit up to
0.98, so passing the gate could have made the app find fewer phones than before. The app then stays at 0.9 with the cap and says why.

The shipped model finds 69 of 124 phones on val, whose labels no person checked. It stays not gated: no human-labelled test, and no
threshold reached 95 % precision on val.

**Two pins, both in `backend/app/vision/model_table.py`.** The model file (`sha256`) and its exact entry in `gate.json`
(`gate_entry_sha256`). After a passed gate `--write-gate` prints the second line; [models/README.md](../models/README.md) says who puts
it there and when. An entry that is not pinned, or in which any field was changed, added or removed, gates nothing. Today no entry is
pinned. `CTD_MODEL_GATE_FILE` alone gates nothing: the app then reads no evidence at all. With `CTD_MODEL_GATE_REVIEW=1` it reads
that file, for a review, and the entry must still be the pinned one. So a setup that sets only the first variable, to use a limit
below 0.9, goes back to 0.9 and reports fewer phones than it did before task 16. It never reports fewer than without any gate file.

**What the pin does not protect against.** It stops a stray, damaged or later edited `gate.json`. It does not stop somebody who can
change both files, or the app's code: only code review does. It also does not show that the counts were measured. To check an entry, run the eval script again with `--split test --write-gate` and compare `manifest_sha256`, `model_sha256`,
`seen_sha256` and `per_crop_results_sha256`. That alone is not enough: the run folder of the model with its `seen.json` (which real
pictures the model has seen) must also lie in `data/runs`. Get it from the team's private drive; it is never on GitHub. The app also refuses an entry without `seen_sha256`.

**`--write-gate` stops without an entry when**
* no `seen.json` belongs to exactly this model file, or it does not say everything the model has seen: made by older code, no list of the
  decoded pictures, a drawn set that does not name the photos inside it, or a start (`--init`) from a model without a list;
* a test picture, or another one of its filming day or photo, was a train or val picture of this model or lay inside its drawn sets;
* the val pictures or their labels are not the ones the model was made with, or it was trained on one of them;
* a val or test picture is a copy of another one, also when it was saved again (the decoded pictures are compared);
* one of our own listed pictures is missing (also a train picture), or a public val or test picture that a person confirmed;
* `gate.json` is damaged;
* a val or test crop is so small that the app would not even look at it;
* the model file names its classes in another order than the app, or its list of names is damaged.

The last line it prints is PASSED or NOT PASSED. When no threshold worked on val it is NOT PASSED, and the entry gets no
threshold, which the app also refuses.

## Data
From `training/data/phone_manifest.jsonl` (built by the data agent; "unsure" and unlabelled crops excluded,
splits are group-aware by parent image / near-duplicate group and re-checked for leaks before training).

| split | crops | phone | label source |
|---|---|---|---|
| train | 6,814 | 626 | `open_images_bbox` (Open Images V7 hand boxes overlapping / not overlapping a phone box) |
| val | 1,343 | 124 | `open_images_bbox` |
| test | 1,082 | 108 | 865 `open_images_bbox`, 217 `ai_assisted` (crops from our demo clips, labelled by an AI viewer; unverified) |

About 43 % of the training crops are cut like the runtime wrist crops; the rest are tighter Open Images hand
boxes. The `open_images_bbox` labels are derived from human-drawn Open Images boxes but were not checked
for this task (a phone box overlapping a hand box does not prove the phone is held). **No test label is
human-verified for this task.**

## Training
Class-balanced sampling, 6,000 samples per epoch, batch 64, AdamW (lr 1e-3, one-cycle), label smoothing 0.05,
augmentation on the uint8 crop (random resized crop, flip, small rotation, colour / gamma, blur, down-up
scaling, noise, JPEG). Early stopping on REAL val balanced accuracy (patience 3): best epoch 4 of 7,
val balanced accuracy 0.876. Temperature scaling on real val: NLL 0.214 → 0.213, ECE 0.016 → 0.009.
It gave T = 0.92, which makes the model surer of itself. The trainers no longer go below 1.0 unless a person asks for it
(`--allow-temperature-below-1`), so the same model trained again would be less sure, and find fewer phones at the same limit of 0.9.
torch vs onnxruntime max |Δp| = 4e-6 at export.

Two variants were trained and evaluated. Neither beat `p1` on real val, so `p1` is shipped.
All three runs are in `training/eval/history.jsonl`:

| run | change | val balanced acc (best epoch) | val P / R @0.9 | test TP / FP / FN @0.9 | clip positives found |
|---|---|---|---|---|---|
| `p1` (**shipped**) | baseline | **0.876** | 0.76 / 0.56 | 47 / 7 / 61 | 0 / 41 |
| `p2` | 3× weight on wrist-style crops, low-res augmentation p = 0.5 | 0.875 | 0.72 / 0.56 | 44 / 15 / 64 | 0 / 41 |
| `p3_noisy03` | **ablation**: the 395 noisier "phone box inside person box" positives at 0.3× weight (`--noisy-pos-weight 0.3`) | 0.867 | 0.74 / 0.66 | 45 / 14 / 63 | 0 / 41 |

Down-weighting the noisy positives raised val recall but doubled the test false positives. It did not help
on the clips, so those positives were kept at full weight.

## Evaluation (REAL test split only; `training/eval/reports/phone_p1.json`)
Threshold 0.9 (no threshold reached 95 % precision on real val).

| subset | n | positives | precision | recall | ECE |
|---|---|---|---|---|---|
| all test | 1,082 | 108 | 0.87 (47 / 54) | 0.44 (47 / 108) | 0.023 |
| `open_images_bbox` | 865 | 67 | 0.87 (47 / 54) | 0.70 (47 / 67) | 0.019 |
| `ai_assisted` (our clips, unverified labels) | 217 | 41 | — (0 predicted) | **0.00** (0 / 41) | 0.137 |

Real val at 0.9: precision 0.76, recall 0.56.

Clip crops are consecutive frames and strongly correlated, so results are also given per clip (`by_origin`
in the report):

| origin | n | positives | TP | FP | FN |
|---|---|---|---|---|---|
| open_images (held-out groups) | 865 | 67 | 47 | 7 | 20 |
| cc_phone_in_hand | 14 | 14 | 0 | 0 | 14 |
| cc_sf_cablecar_boarding | 94 | 23 | 0 | 0 | 23 |
| cc_subway_phones | 12 | 4 | 0 | 0 | 4 |
| cc_bleachers_rows / cc_gatekeeper_dispatch / cc_i305_station | 26 / 32 / 39 | 0 | 0 | 0 | 0 |

The model raised no false positives on any clip and also found no phone on any clip.

## Task 5 experiments
**Result: it did not get better. `p1` stays the phone model.** Nothing in `models/` or `gate.json` changed.
Every model was scored by the same script on the same REAL val crops (`training/eval/val_compare.py`): 1,343
crops, 124 with a phone; 563 are cut like the runtime wrist crops, 82 of those with a phone. All trained on
the same 6,814 crops (626 phone). Labels are `open_images_bbox`; **none was checked by a person for this task.**

"Score" is the selection score: the mean of the balanced accuracy on all val crops and on the wrist-style ones.
The last column compares with `p1` on the same crops, resampling 592 photo groups 5,000 times
(`training/eval/val_noise.py`, `reports/val_noise_phone.json`). An interval that contains 0 is not a real difference.

| run | one change from `p1` | score | TP / FP / FN @0.9 | precision / recall @0.9 | score difference to `p1` (95 % interval) |
|---|---|---|---|---|---|
| **before: `p1` (shipped)** | - | 0.872 | 69 / 22 / 55 | 0.76 / 0.56 | - |
| `p2` (earlier) | more weight on wrist crops, more low-res | 0.875 | 70 / 27 / 54 | 0.72 / 0.56 | +0.003 (-0.035 to +0.042) |
| `p3_noisy03` (earlier) | less weight on noisy positives | 0.860 | 82 / 29 / 42 | 0.74 / 0.66 | -0.012 (-0.046 to +0.022) |
| `t5_phone_base` | no intended change (but see the epoch rule below) | 0.873 | 68 / 12 / 56 | 0.85 / 0.55 | +0.001 (-0.030 to +0.033) |
| `t5_phone_deg` | camera degradation on half the crops (`--degrade-p 0.5`) | 0.875 | 71 / 14 / 53 | 0.84 / 0.57 | +0.003 (-0.025 to +0.031) |
| `t5_phone_lpft` | one warm-up epoch of the last layers only (`--lpft-epochs 1`) | 0.875 | 69 / 18 / 55 | 0.79 / 0.56 | +0.003 (-0.034 to +0.042) |
| `t5_phone_focal` | focal loss | - | - | - | **incomplete**: a Windows restart stopped it after 6 epochs; not exported or compared |
| `t5_phone_focal2` | focal loss (`--loss focal`), rerun from scratch | 0.860 | 66 / 11 / 58 | 0.86 / 0.53 | -0.012 (-0.047 to +0.023) |

* **No run can be told apart from `p1`.** Every interval contains 0. The largest gain (0.003) is about a tenth
  of the interval's half-width.
* **Fewer false alarms are not a win either.** `t5_phone_base`, trained again without an intended recipe change, went from
  22 to 12 false positives. The changed runs have 11 to 18, about the same range. This is not proven to be chance alone:
  the seed of `p1` was not recorded, and its best epoch was chosen by the balanced accuracy on all val crops, not by
  the score above. The augmentation is also not fully seeded. New runs record their seed.
* One repeat does not measure how much chance matters. No run with a different seed was made.
* These val scores are slightly too good for every run, because the best epoch was chosen on the same val set.
* **The test set was not used**, because the final pick is still the shipped model. Its test numbers above are
  unchanged. So it is also not known whether a Task 5 run finds any of the 41 phones in our own clips.
* The exact command of the interrupted run was not saved. The rerun used the trainer's defaults plus
  `--loss focal`, the same as the other Task 5 runs.
* Built but **not trained, so no result**: `--zoomout-p` (whole crop smaller and off-centre) and
  `--crop-min-area` (a gentler random crop that cuts fewer phones out of positives). Both are off by default.

What would help most is human-labelled wrist crops from our own camera, not another recipe.

## Honest conclusions
* On Open Images-style hand crops the model is useful (precision ≈ 0.87, recall ≈ 0.70 at 0.9).
* **On crops from our own demo clips it finds nothing.** At threshold 0.5 it recovers 1 of 41 positives
  (0.3: 5 of 41 with 7 false positives). The domain gap is large: the clips are low resolution, motion-blurred and
  show phones at a distance, while the training positives are mostly sharp, close photos. In the demo the
  classifier will therefore rarely add evidence. Because it is additive only, that leaves the system exactly as
  strict as the detector alone; it does not make anything less safe.
* Nothing here supports passing the gate: there are no human-labelled test crops.

## Limitations and risks
* False positives add a capped (0.6) phone article near the rider, which can cause a HOLD that an operator has
  to resolve. That costs availability, not safety.
* Not evaluated on children, gloves, night lighting or ride-vehicle viewpoints.
* Labels come from box overlap or an AI viewer. Verify them with `training/label_tool` before relying on any number.

## Licenses
* **Base weights:** torchvision ImageNet-1k weights (`mobilenet_v3_small-047dcff4.pth`). The torchvision code is
  BSD-3-Clause. The weights were trained on ImageNet, whose images are subject to the ImageNet terms of access
  (non-commercial research and education). PyTorch does not state a separate license for the weights. Treat the
  fine-tuned model as **research / demo only** until the weights' provenance is cleared for your use.
* **Training images:** Open Images V7. Images are listed as CC BY 2.0 (per-image author and license URL recorded in
  the manifest). Annotations are CC BY 4.0. Clip crops come from the CC BY demo clips (`docs/DATA_SOURCES.md`).
