# Model card: restraint-state crop classifier (`models/restraint_classifier.onnx`)

**Status: trained locally, NOT gated, NOT validated.** In the app it is strictness-only. It may report a
restraint OPEN or PARTIAL (confidence ≤ 0.6, which still reaches HOLD). Every other reading is reported
exactly like the placeholder, as `UNKNOWN` / 0.0. It never certifies CLOSED or LOCKED. The measured
**false-secure behaviour on the few real open restraints we have is bad** (see Evaluation), which is why
the gate exists. Nothing here is a certified or field-validated accuracy claim.

## Summary

| | |
|---|---|
| Task | restraint state of ONE seat / rider crop. 5 classes `(OPEN, PARTIAL, CLOSED, LOCKED, NOT_VISIBLE)` = backend contract `(OPEN, PARTIAL, CLOSED, LOCKED, UNKNOWN)`. CLOSED = down, latch / lock indicator not visible ("closed, unverified"). LOCKED = down with a visible engaged indicator |
| Architecture | MobileNetV3-Small (torchvision), last layer replaced (5 outputs), 1.5 M parameters, 6.1 MB ONNX |
| Initialisation | torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1` (see Licenses) |
| Input | float32 `[1, 3, 128, 128]` RGB, ImageNet mean/std, `cv2.INTER_AREA` resize of the crop, no letterbox: `app.vision.restraint.preprocess_restraint_crop`, **imported by the trainer**, so train / eval / runtime tensors come from the same function |
| Output | float32 `[1, 5]` probabilities = `softmax(logits / T)`, T = 0.871 |
| Runtime | onnxruntime CPU, opset 17, weights embedded (passes `onnx_guard`). torch vs onnxruntime max \|Δp\| = 2.7e-6 at export. Also checked by `backend/tests/vision/test_vision_trained_restraint.py` against `models/restraint_classifier.parity.npz` |
| Built by | training run `r3_hardneg` (best of 5 rounds, below). Rebuild with `training/train/build_models.py` (recipe `training/train/recipe.json`) |
| File | locally built, gitignored, not downloadable. SHA-256 `da1457ee…dd0d06a`, pinned in `model_table.LOCAL_MODELS` |
| Gate | `training/eval/gate.json`: **not passed**. It needs ≥ 200 HUMAN-labelled real test crops including ≥ 200 OPEN/PARTIAL, false-secure ≤ 0.5 %, and since task 16 ≥ 100 halfway and ≥ 100 covered bars with the same limit for each. There are 0 human-labelled test crops |

## How the app uses it (`backend/app/vision/restraint.py`)
hazard = p(OPEN) + p(PARTIAL), secure = p(CLOSED) + p(LOCKED).
1. hazard ≥ 0.5 → OPEN / PARTIAL, confidence = hazard (ungated: capped at 0.6). Hazards win over everything.
2. Gated only: top-1 secure and secure ≥ gate threshold (never below 0.8) → CLOSED / LOCKED.
3. Otherwise UNKNOWN. Ungated, the confidence is 0.0, the same as the placeholder. A non-zero value would make
   the reading an overridable "degraded" observation (the evaluator refuses overrides below 0.2). The model must
   not loosen video mode compared with having no model.

**Two pins, both in `backend/app/vision/model_table.py`.** The model file (`sha256`) and its exact entry in `gate.json`
(`gate_entry_sha256`). After a passed gate `--write-gate` prints the second line; [models/README.md](../models/README.md) says who puts
it there and when. An entry that is not pinned, or in which any field was changed, added or removed, gates nothing. Today no entry is
pinned. `CTD_MODEL_GATE_FILE` alone gates nothing: the app then reads no evidence at all. With `CTD_MODEL_GATE_REVIEW=1` it reads
that file, for a review, and the entry must still be the pinned one.

**What the pin does not protect against.** It stops a stray, damaged or later edited `gate.json`. It does not stop somebody who can
change both files, or the app's code: only code review does. It also does not show that the counts were measured. The
reading's detail shows `restraint_gate_file_override` when that variable is set. To check an entry, run the eval script again with `--split test --write-gate` and compare `manifest_sha256`, `model_sha256`,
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

`train_all.py --final-test` refuses a model of which nobody can tell what it has seen too, before the test is used up. That is so for every model made from the drawn sets r1 to r4, or with `--init` from r1_synth, r2_mixed or
r3_hardneg: those sets do not say which photos are inside them, and those runs have no `seen.json`.
A `seen.json` from older code, which did not look inside the drawn sets, is not trusted either. `train_all.py --check-only` and the
trainers warn before the training.
The last line that `--write-gate` prints is PASSED or NOT PASSED. It is NOT PASSED, and the entry gets no threshold (which the app also
refuses), when no threshold worked on val, when val has no OPEN or PARTIAL picture to try one on, or when the model recognised none of the human-labelled closed bars.

**Halfway and covered bars count apart (task 16).** Many easy open bars used to hide them: a model could pass without one halfway bar in
its test, or while it called every covered bar locked. Now the script and the app both also need, from human labels only:
* at least 100 halfway bars (`PARTIAL`), at most 0.5 % of them called closed or locked;
* at least 100 covered bars (`no_restraint_visible`), at most 0.5 % of them called closed or locked.

So between 100 and 199 pictures not one mistake is allowed. The old limits for open and halfway bars together stay as they were.
**The two numbers are a proposal: Joseph and Ryan still have to agree to them.** They are our own choice, not from a standard. They stand in one
place, `GATE_MIN_HUMAN_PARTIAL` and `GATE_MIN_HUMAN_COVERED` in `backend/app/vision/restraint.py`. **What they show is limited:** 0
mistakes in 100 still allow a true rate of 2.95 % (one-sided 95 % limit) if the pictures were independent. Pictures of one clip
are nearly copies, so the real limit is higher, and one filming day says nothing about another day. The check finds a model that is blind to such bars; it
does not prove 0.5 %. When the app refuses for one of these, `restraint_gate_reason` says which.
The app also checks again that at least one closed bar was recognised, and that the open, halfway, covered and closed bars add up to the
number of human test pictures.

`detail.restraint_probs` shows the raw probabilities. `detail.restraint_gate` / `restraint_gate_reason` show
why the model is ungated. A rebuilt file has a different SHA-256, so it is not the pinned file and stays
ungated until it is re-evaluated, and both the file and its new gate entry are pinned.

## Data

**Synthetic** (`training/synth/restraint_synth.py`, OpenCV/numpy procedural renderer, deterministic by seed,
20,000 crops per set at 160 px). Each crop is one seat with an optional rider and neighbours. Restraints are
lap bars (stem + pad / T-bar) and OTSR harnesses in side and front views, with perspective warps for
three-quarter views. States: LOCKED (down + lit / engaged indicator), CLOSED (down, indicator absent, off or
occluded), PARTIAL (raised 15–60°), OPEN (raised 75–115°), plus NOT_VISIBLE (no restraint, background only,
standing person, restraint ≥ 60 % occluded, very dark). Labels follow measured visibility of the deciding
parts after occlusion and cropping. Labels only ever move toward the less secure class: a hidden indicator
turns LOCKED into CLOSED, a hidden restraint becomes NOT_VISIBLE. Domain randomisation covers:
* colours and materials (flat, gradient, glossy, fabric, stripes; from r3 on also real-photo luminance
  textures), rider body shape, clothing, skin tones and hair;
* arm pose (on bar, raised, lap, holding a phone, at the side);
* camera and image: perspective, rotation and crop jitter (seat-box and rider-box framing), lighting
  gradients, gamma, colour cast, desaturation, cast shadows, glare, motion / defocus blur, resolution loss
  (32–170 px source), sensor noise, JPEG q25–95;
* occluders (neighbour heads and arms, operator torso);
* backgrounds: procedural, 1,098 patches of the demo clips (`training/synth/bg_patches.py`, YOLOX persons masked
  at score ≥ 0.10; the detector misses people, so some patches do contain people), and from r4 on real
  TRAIN-split crops labelled no-restraint.
* **Known leak:** four of those demo clips (i305, gatekeeper, ttd, bleachers) also supply real TEST crops. Sets
  r1–r4 used their patches as backgrounds, r3 and r4 also as photo textures, so the test numbers below may be
  too good. The size of the effect was not measured. The renderer now draws procedural backgrounds by default
  and refuses patches of any clip that a manifest tests on. All current demo clips are test clips, so
  `recipe.json` no longer asks for photo textures: `train_all.py --draw` makes r1, r2 and r3 without any photo, and they
  are not the sets this model was trained on. `"real_bg": 1.0, "allow_eval_bg": true` in the conditions rebuilds the
  old sets (r3 checked: the first 40 images are byte-identical).

Sets r1 (plain), r2 (+ rider framing and standing-person negatives), r3 (+ photo textures, up-weighted dark /
low-res / phone / hands-on-bar) and r4 (+ real train negatives as backgrounds, more OPEN / PARTIAL / empty).

**Real** (`training/data/restraint_manifest.jsonl`, built by the data agent. "unsure" and unlabelled crops
are excluded. Splits are group-aware by parent image / near-duplicate group and re-checked for leaks.)

Trainable crops in the final manifests (no `excluded` key, label not null and not "unsure"). The data agent
assigned the splits by group, and they are used unchanged:

| split | trainable crops | classes | label source |
|---|---|---|---|
| train | 1,155 (501 when r2–r4 were trained; r5 used all 1,155) | 4 OPEN, 67 CLOSED, 1,084 NOT_VISIBLE | ai_assisted (Wikimedia Commons, Open Images coaster photos) |
| val | 233 (92 for r2–r4) | 3 OPEN, 10 CLOSED, 220 NOT_VISIBLE | ai_assisted |
| test | 585 | **7 OPEN**, 131 CLOSED, 447 NOT_VISIBLE | **ai_assisted only (unverified)**: 196 rider crops of 3 demo clips (gatekeeper 42, i305 126, ttd 28) + 389 held-out Commons crops |

The manifest has 769 test records (316 clip, 453 Commons). After removing "unsure" and unlabelled records,
585 are trainable. **There is no real PARTIAL or LOCKED crop anywhere**, so PARTIAL and LOCKED come only from
synthesis. The real data has 14 OPEN crops in total and only 7 in test. It cannot measure the
safety-relevant error with any precision.

**Never cut background patches from our own footage** (`training/synth/bg_patches.py`). Such a patch is not linked to its filming day,
so nobody would notice that a day the model is tested on is inside its drawn training pictures.

## Training (`training/train/train_restraint.py`)
CPU only (6 torch threads), batch 64, 8,000 samples per epoch drawn class-balanced within each domain (real
share 30 % from r2 on), AdamW + one-cycle, label smoothing 0.05, augmentation on the uint8 crop before the
backend preprocessing (with a random crop up to round 5; without one since task 14). Selection and early stopping use REAL val only when it has ≥ 2 classes with ≥ 10 crops
AND ≥ 10 OPEN/PARTIAL crops. Real val never met that (3 OPEN), so selection was "mixed" = ½ real-val accuracy
+ ½ synthetic-val balanced accuracy. Temperature scaling used real val + synthetic val (flagged in the run
summary). It gave T = 0.871, which makes the model surer of itself. The trainers no longer go below 1.0 unless a person asks for it
(`--allow-temperature-below-1`), so a model trained again is less sure than the shipped one.

| round | data | init | epochs (best) | selection score | real val acc | real TEST acc / bal. acc (present classes) | test ECE | closed→hazard | NOT_VISIBLE→secure | test OPEN called secure (≥ 0.9), n = 7 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 `r1_synth` | synthetic r1 only | ImageNet | 10 (10) | 0.689 (synthetic val) | 0.48 | 0.42 / 0.30 | 0.12 | **42.7 %** | 19.0 % | 0 |
| 2 `r2_mixed` | r1+r2 + real (501) | r1 | 8 (8) | 0.852 | 0.97 | 0.82 / 0.43 | 0.115 | 0 % | 1.6 % | 0 |
| 3 `r3_hardneg` (**shipped**) | r1+r2+r3 + real (501) | r2 | 8 (7) | **0.862** | 0.97 | 0.84 / 0.45 | 0.096 | 0 % | 1.1 % | 2 |
| 4 `r4_realbg` | r2+r3+r4 + real (501) | r3 | 6, early stop (3) | 0.859 | 0.96 | 0.82 / 0.44 | 0.115 | 0 % | 2.0 % | 4 |
| 5 `r5_final_data` | r1+r2+r3 + final real (1,155) | r3 | 8 (7) | 0.854 | 0.97 | 0.85 / 0.47 | 0.080 | 0 % | 1.6 % | 2 |

All rows were re-evaluated on the final 585-crop test split (`training/eval/reports/restraint_<run>.json`; log
`training/eval/history.jsonl`; curve `training/eval/learning_curve.png`). After r3 the selection score
plateaued: r4 and r5 were lower, so r3 is shipped. **The choice was made on val, not on test.** r5 is slightly
better on test (+1 point accuracy, ECE 0.080). Promoting it because of that would select on test.
Hard-negative mining (`training/eval/mine_failures.py`) found the real train split fitted perfectly, so the
failure analysis used synthetic per-condition error. The highest synthetic error rates were dark, low
resolution, raised arms / phone, and NOT_VISIBLE / CLOSED. Mining the real test set would have leaked it, so
it was not done.

## Evaluation of the shipped model (REAL test only; `training/eval/reports/restraint_final_restraint.json`)
**All 585 test labels are AI-assisted (unverified). There is no human-labelled crop, so no number below is
gate evidence.**

| class | support | precision | recall |
|---|---|---|---|
| OPEN | 7 | — (never predicted) | 0.00 |
| PARTIAL | 0 | — | — |
| CLOSED | 131 | 0.83 | 0.37 |
| LOCKED | 0 | — | — |
| NOT_VISIBLE | 447 | 0.84 | 0.99 |

Confusion (rows true, cols predicted O/P/C/L/NV): OPEN `[0,0,5,0,2]`, CLOSED `[0,0,48,0,83]`,
NOT_VISIBLE `[0,0,5,0,442]`. Accuracy 0.84, ECE 0.096. Reliability: 484 crops with confidence ≥ 0.9 are
90 % correct, while the 0.6–0.9 bins are only 46–54 % correct (over-confident).

Clip crops are consecutive frames and strongly correlated, so results are also given per origin
(`by_origin` in the report):

| origin | n | classes | accuracy | notes |
|---|---|---|---|---|
| cc_gatekeeper_dispatch | 42 | 42 CLOSED | 0.81 | 8 CLOSED → NOT_VISIBLE |
| cc_i305_station | 126 | 83 CLOSED, 43 NV | **0.41** | 73 of 83 CLOSED called NOT_VISIBLE (distant, low-res riders) |
| cc_ttd_prestage | 28 | 28 NV | 1.00 | |
| commons (held-out groups) | 389 | 7 OPEN, 6 CLOSED, 376 NV | 0.97 | all 7 OPEN wrong: 5 → CLOSED, 2 → NV |

**Safety metric: false-secure rate** (truly OPEN/PARTIAL predicted CLOSED/LOCKED with secure ≥ threshold).
The threshold was 0.9, chosen on real val, which has 3 OPEN crops. Result: 2 of 7. At 0.5 it is 5 of 7.
**With n = 7 OPEN and 0 PARTIAL this is not a meaningful rate.** Showing 0.5 % needs 598 independent error-free unsafe crops (200 without an error still allow 1.49 %), and
PARTIAL cannot be measured at all. The qualitative finding still holds: every real open restraint (empty
seats with raised OTSRs, Commons photos) is either called CLOSED (5) or NOT_VISIBLE (2), never a hazard. On
truly closed crops the model never predicts a hazard (0 % spurious OPEN/PARTIAL).

**End-to-end on the 7 demo clips** (`training/eval/eval_clips.py`, 2 fps, the app's own classifier class;
report `training/eval/reports/clips_final.json`). There is no frame-level ground truth. Every visible restraint
in these clips appears closed, and the cable car / subway clips have none.
* Reported state: UNKNOWN on 100 % of 1,592 rider observations and 480 seat observations. The model raised no
  OPEN/PARTIAL anywhere, so it changes nothing versus the placeholder on these clips.
* Raw top-1: mostly NOT_VISIBLE (i305 seat crops: 444 NOT_VISIBLE, 36 CLOSED). On the cable car, which has no
  restraints, 10 % of rider crops are called CLOSED/LOCKED: a false "secure" signal.
* Stability: 0 to 31.6 raw top-1 flips per track-minute over the 7 clips (round 1: 37.9 to 80.0). Five clips lie between 1.2 and 11.6;
  the two ends rest on very few observations: 0 in `cc_bleachers_rows` (4 observations, 80.0 in round 1) and 31.6 in
  `cc_gatekeeper_dispatch` (19 observations). Reported-state flips: 0.

## Task 5 experiments
**Result: it did not get better. `r3_hardneg` stays the restraint model.** Nothing in `models/` or `gate.json` changed.

**The real val set cannot separate these runs.** It has 233 crops: 3 OPEN (**all cut from 1 photo**), **0 PARTIAL**,
10 CLOSED (from 5 photos), 0 LOCKED, 220 NOT_VISIBLE (176 photo groups). Crops of one photo are not independent, so this
is evidence from one open restraint, not three. All 233 labels are `ai_assisted`; **no person checked them.** All models were scored by `training/eval/val_compare.py` on the same crops. The three
Task 5 runs start from `r3_hardneg` and use the data of `r5_final_data` (57,000 synthetic and 1,155 real train crops),
so `r5_final_data` is the fair "nothing changed" comparison.

Real val, as counts of crops (PARTIAL and LOCKED: no data):

| run | one change | OPEN called a hazard | OPEN called secure at 0.9 / at 0.5 | CLOSED called CLOSED | NOT_VISIBLE called secure |
|---|---|---|---|---|---|
| **before: `r3_hardneg` (shipped)** | - | **0 of 3** | 0 of 3 / 2 of 3 | 7 of 10 | 1 of 220 |
| `r4_realbg` (earlier) | real photo backgrounds | **0 of 3** | 1 of 3 / 2 of 3 | 9 of 10 | 5 of 220 |
| `r5_final_data` (earlier) | more real crops | **0 of 3** | 0 of 3 / 1 of 3 | 8 of 10 | 2 of 220 |
| `t5_restraint_usp` | extra loss for calling OPEN / PARTIAL secure, weight 1 | **0 of 3** | 0 of 3 / 1 of 3 | 9 of 10 | 3 of 220 |
| `t5_restraint_usp3` | the same, weight 3 | **0 of 3** | 1 of 3 / 1 of 3 | 9 of 10 | 3 of 220 |
| `t5_restraint_deg` | camera degradation on half the crops | **0 of 3** | 0 of 3 / 1 of 3 | 8 of 10 | 2 of 220 |

Synthetic val, all 3,000 rendered val crops of sets r1, r2 and r3 (439 OPEN, 597 PARTIAL, 1,139 CLOSED / LOCKED, 825
NOT_VISIBLE). **This shows that the code runs, not that a model works on a ride.** OPEN and PARTIAL are shown apart,
because PARTIAL is mistaken for secure far more often:

| run | OPEN called a hazard | PARTIAL called a hazard | OPEN called secure at 0.9 / 0.5 | PARTIAL called secure at 0.9 / 0.5 | NOT_VISIBLE called secure at 0.9 | CLOSED / LOCKED called a hazard | balanced accuracy | score (real + synthetic) | eligible |
|---|---|---|---|---|---|---|---|---|---|
| **before: `r3_hardneg` (shipped)** | 389 of 439 | 488 of 597 | 0 / 13 | 3 / 48 | 13 of 825 | 69 of 1,139 | 0.737 | 0.853 | - |
| `r4_realbg` | 379 of 439 | 478 of 597 | 0 / 13 | 7 / 59 | 16 of 825 | 55 of 1,139 | 0.731 | 0.846 | no |
| `r5_final_data` | 388 of 439 | 495 of 597 | 0 / 11 | 8 / 45 | 15 of 825 | 73 of 1,139 | 0.735 | 0.852 | no |
| `t5_restraint_usp` | 396 of 439 | 517 of 597 | 0 / 5 | 3 / 33 | 9 of 825 | 87 of 1,139 | 0.742 | 0.856 | yes |
| `t5_restraint_usp3` | 397 of 439 | 520 of 597 | 0 / 4 | 0 / 17 | 8 of 825 | 112 of 1,139 | 0.743 | 0.857 | no |
| `t5_restraint_deg` | 383 of 439 | 483 of 597 | 0 / 12 | 8 / 57 | 18 of 825 | 47 of 1,139 | 0.739 | 0.854 | no |

**Eligible** means: calls no more OPEN and no more PARTIAL crops secure than `r3_hardneg`, on real and on synthetic val,
at 0.9 and at 0.5. The score alone must not choose a model: it hardly sees the 3 OPEN crops, so a model that calls all
of them CLOSED can still score higher. "Eligible" is not "better", and real PARTIAL has no data at all.

* **Every run missed the one real open-bar photo (3 crops of it).** The danger we care about did not improve at all.
* The only eligible new run, `t5_restraint_usp`, scores 0.003 higher from one seed, with more false alarms (87 against
  69). The largest gain of any run in this table is 0.003 (`t5_restraint_usp3`, 0.0033). That is no basis for a change.
* The extra loss did what it should on rendered crops (more hazards found, more false alarms). It did not carry
  over to real photos: with weight 3, one crop of the real open-bar photo was even called secure at 0.9.
* `r3_hardneg` scores 0.853 here and 0.862 in the older table. The real val set has since grown from 92 to 233 crops, and
  this table uses 3,000 synthetic val crops. An earlier version of this table used 1,500 (all of r1, half of r2, none
  of r3) and gave 0.858.
* While training, the trainer still judges each epoch on those first 1,500 synthetic crops only. New runs record this.
* **The test set was not used**, because the final pick is still the shipped model. Its test numbers above are unchanged.
* Not done: comparing square with true-shape rendered crops. The renderer options it needs were not ready.

What would help is real OPEN and PARTIAL crops from the target ride. No recipe can replace them.

**How many crops the gate really needs:** the gate's 200 OPEN / PARTIAL crops are a minimum, not proof of 0.5 %. With 0
errors in 200, the true error rate can still be 1.49 % (one-sided 95 % limit). Showing 0.5 % or less takes 598
independent crops without one error; frames of the same moment are not independent. (Task 16 later added minimums for halfway and covered bars, see above.)

## Task 14, point 8: no more random crop
Until now the trainer could cut away up to 40 % of a picture and keep its label, so it could learn "OPEN" from a picture
without the bar. It now keeps the whole picture in view. **This is a correction of the labels. It is not a better score.**

Two runs, one seed each, that differ only in this: from `r2_mixed`, with the settings of the last recipe stage (sets r1 to r3,
57,000 drawn and 1,155 real train crops). Scored by `val_compare.py`, val only; the test set was not used.

| val crops | with crop (`t14_crop_s0`) | without (`t14_nocrop_s0`) |
|---|---|---|
| real OPEN called secure at 0.9 / 0.5 (3 crops of 1 photo) | 1 / 2 | 0 / 1 |
| real OPEN called a hazard | 0 of 3 | 0 of 3 |
| real CLOSED called CLOSED (5 photos) | 9 of 10 | 9 of 10 |
| real NOT_VISIBLE called secure at 0.9 / 0.5 | 0 / 3 of 220 | 0 / 1 of 220 |
| drawn OPEN called a hazard | 399 of 439 | **362 of 439** |
| drawn PARTIAL called a hazard | 495 of 597 | **470 of 597** |
| drawn OPEN called secure at 0.9 / 0.5 | 0 / 9 of 439 | **1 / 14** of 439 |
| drawn PARTIAL called secure at 0.9 / 0.5 | 1 / 45 of 597 | **6 / 46** of 597 |
| drawn CLOSED / LOCKED called a hazard (false alarm) | 94 of 1,139 | 48 of 1,139 |
| balanced accuracy, drawn | 0.716 | 0.751 |

* **By our own rule the run without the crop is not eligible against the run with it:** it misses more drawn open and halfway
  bars. It also gives fewer false alarms. Watch the missed bars in the first real training.
* **Real val cannot tell the two apart.** It has one open bar (3 crops of 1 photo), no halfway bar, and no label that a person
  checked. Drawn pictures only show that the code runs.
* One run each, and the changes to the pictures are not repeatable even with the same seed, so part of any difference is
  chance. The run with the crop kept epoch 1 and stopped after 4 of 8; the other kept epoch 6. How large the chance part is was not measured.
* The shipped model is unchanged. Both runs are practice only: neither can pass the gate.

## Honest conclusions
* **The sim-to-real gap is not closed.** Synthetic-only training (r1) was near chance on real crops and called
  43 % of real closed restraints a hazard. Mixing in 501 real crops fixed most of that. The cause is the real
  crops, not better synthesis: r3, r4 and r5 (2.3× more real crops) moved real-test accuracy by ±2 points only.
* The model learned a **shortcut: "real photograph ⇒ never a hazard"**. Real training data has 4 open
  restraints and no partial one, so almost every hazard example is synthetic. Photo textures (r3), real
  backgrounds behind rendered seats (r4) and the final real data (r5) did not remove it: none of the 7 real
  open restraints is called a hazard. If this model were allowed to
  certify, it would be dangerous. The gate correctly keeps it strictness-only.
* It recognises "no restraint visible" well (recall 0.99) but under-calls CLOSED (recall 0.37) on clip rider crops.
* Next steps that would actually move the safety metric: human-labelled real crops of OPEN and PARTIAL
  restraints from the target ride (hundreds, from the target camera viewpoint), seat-polygon crops instead of
  person crops, and a human-verified test set of OPEN/PARTIAL crops: ≥ 200 so the gate can be evaluated at all, 598 independent error-free ones to show 0.5 %.

## Limitations and risks
* Not evaluated on the target ride, camera, lighting, children, night or rain. The class definitions follow
  `docs/DATA_LABELING_GUIDE.md`, but the 5-class contract (LOCKED as a class) extends that guide's 4-class
  advice. The guide should be updated by its owner.
* Synthetic LOCKED / CLOSED differ only by a small indicator. Real rides differ, and there is no real LOCKED data.
* Confidences between 0.6 and 0.9 are over-confident (reliability table above).
* A spurious OPEN/PARTIAL ≥ 0.5 would cause a HOLD that cannot be overridden. None was observed on the clips or on
  the 131 real closed test crops, but the hazard path was never validated on real open restraints.

## Licenses
* **Base weights:** torchvision ImageNet-1k weights (`mobilenet_v3_small-047dcff4.pth`). The torchvision code is
  BSD-3-Clause. The weights were trained on ImageNet, whose images are subject to the ImageNet terms of access
  (non-commercial research and education). PyTorch does not state a separate license for the weights. Treat
  the fine-tuned model as **research / demo only** until the weights' provenance is cleared for your use.
* **Real crops:** Wikimedia Commons (per-file CC BY / CC BY-SA / CC0 / PD, recorded per crop in the manifest),
  Open Images V7 (images CC BY 2.0, annotations CC BY 4.0), and the CC BY demo clips (`docs/DATA_SOURCES.md`).
  Synthetic crops contain patches of the demo clips (same licenses) and real train crops as backgrounds.
