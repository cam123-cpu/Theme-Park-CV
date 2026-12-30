# Model card: belt classifier (`belt_classifier.onnx`)

**Status: SYNTHETIC ONLY. Gate not passed. Not a usable model, and none is in `models/`.** There are 0 real belt crops so
far. Two short trial runs on drawn pictures show that the trainer, the export and the app fit together. They do not show
that the app can read a real belt. Synthetic data proves the code runs; it does not prove the model works.

| | |
|---|---|
| Task | belt state of ONE seat crop: `(UNBUCKLED, BUCKLED, NOT_VISIBLE)`, contract 2 order |
| Architecture | MobileNetV3-Small (torchvision, ImageNet start), 3 outputs, 6.1 MB ONNX, opset 17 |
| Input | float32 `[1, 3, 128, 128]`: `app.vision.belt.preprocess_belt_crop`, imported by the trainer |
| Output | `softmax(logits / T)`: probabilities |
| Gate | **not passed**: 0 of at least 200 human-labelled test crops, 0 of at least 200 UNBUCKLED |
| In the app | ungated: may raise UNBUCKLED (confidence at most 0.6), never reports BUCKLED. `belt_probs` is display only |

## Trial runs
Trained on `t3_b1`: 3,000 drawn crops (269 UNBUCKLED, 236 BUCKLED, 2,495 NOT_VISIBLE; 2,550 for training, 450 for choosing
the epoch). Classes are drawn equally often in training, because the set is lopsided. Scored on `t2_b2`: 1,000 drawn
crops from another seed and harder settings (30 UNBUCKLED, 36 BUCKLED, 934 NOT_VISIBLE), used for nothing else.

| Run | False buckled at threshold 0.95 | BUCKLED accepted at 0.95 | UNBUCKLED ranked BUCKLED (raw top score) | Balanced accuracy (guessing = 0.33) |
|---|---|---|---|---|
| `t3_b1` (stopped after 4 epochs, kept the 1st) | 0 of 30 crops, up to 9.50 % | 0 of 36 | 11 of 30 | 0.503 (1,000 crops) |
| `t3_b2` (15 epochs, kept the 2nd) | 0 of 30 crops, up to 9.50 % | 0 of 36 | 9 of 30 | 0.501 (1,000 crops) |

**The zero in the first column is not good news.** Neither model called any crop BUCKLED at that threshold, so neither
could make the mistake. The raw scores show the real picture: about a third of the drawn unbuckled belts look buckled
to the model. More epochs did not help; it memorised the few belt crops. It needs real pictures, not longer training.

Both reports (`training/eval/reports/belt_t3_b1_synth.json` and `belt_t3_b2_synth.json`) were made again on 2026-12-29 with today's
`eval_belt.py`, from the same two model files and the same 1,000 drawn crops. Every number is the same as in the first ones, which are
in the git history (commit `3d9d5ed`); the new ones also hold the counts that the results table needs.

## Test and gate
`training/eval/eval_belt.py` prints false buckled first (an UNBUCKLED belt the app would call BUCKLED), as a count, with
the highest rate that still fits it (exact one-sided 95 % limit) and per filming day. It uses val unless told
`--split test`; `--write-gate` needs test. The threshold is chosen on val: at least 0.90, or 0.95 without human-labelled
UNBUCKLED val crops. If no threshold works on val, or real val has no UNBUCKLED picture at all, the gate entry gets none
and the app refuses it. The app also refuses an entry without `seen_sha256`.
* Only `human` labels count for the gate. Repeated pictures (also a training picture saved again), missing files, a
  filming day in two splits ("day1" and "Day1" are one day) and a record without its hash or `group_id` stop it.
* The entry also gets no threshold when the test has no human-labelled hidden belts, when more than 0.5 % of those are
  called BUCKLED, or when more than 0.5 % of the UNBUCKLED crops with unchecked labels are. The app
  checks all of this again from the counts in the entry, and refuses an entry without them, or one whose counts do not add up to the number of test pictures.
* Records left out of the test (`excluded`, `unsure`, `staged`) are counted in the entry as `left_out`. **A reviewer must
  ask why** when that number is high: nobody can score a crop that was taken out.
* The same day filmed under two different names, or nearly identical frames with different `group_id`s, are not noticed.
* The gate's 200 crops are a minimum: 0 mistakes in 200 still allows a true rate of 1.49 %. Proving 0.5 % takes 598
  crops without a mistake, and more if they come from only a few days, because frames of one day look alike.
* The app needs two pins in `model_table.LOCAL_MODELS`: the SHA-256 of the model file, and `gate_entry_sha256`, the hash of its exact
  entry in `gate.json`. `--write-gate` prints the second after a passed gate; [models/README.md](../models/README.md) says who pins
  what and when. Neither exists for a belt model today. `CTD_MODEL_GATE_FILE` alone gates nothing, and never replaces the pin.
* The pins do not stop somebody who can change both files: only code review does. They do not show that the counts were measured.
* To check an entry, run `eval_belt.py --split test --write-gate` again and compare `manifest_sha256`, `model_sha256`, `seen_sha256` and
  `per_crop_results_sha256`. That alone is not enough: the run folder of the model with its `seen.json` (which real
  pictures the model has seen) must also lie in `data/runs`. Get it from the team's private drive; it is never on GitHub.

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

## Limits of the synthetic crops
* **Side views prove nothing.** A side view is never BUCKLED (the latch cannot be checked), and in practice almost
  every side view ends up NOT_VISIBLE. A model can learn "side view = NOT_VISIBLE" from the angle alone.
* **Near misses** (`belt_mode` = `near_miss`): the tongue stops 0.1 to 1.5 strap widths short of the housing. The label
  is UNBUCKLED only when the gap can be read, otherwise NOT_VISIBLE, never BUCKLED. Good scores on wide gaps say
  nothing about these, so report their error rate separately. A tongue that is partly inserted is not drawn.
* **Few BUCKLED crops.** BUCKLED needs a metal tongue that stands out from its surroundings, its strap and the
  housing, and covers at least 16 source pixels. Most fastened belts we draw fail that and become NOT_VISIBLE.
* Labels, limits and drawings come from the same program. Only real, human-labelled crops can show accuracy.
