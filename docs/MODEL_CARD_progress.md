# Progress log: Cam's track (the AI models)

Written 2026-12-24, checked against the branches. The task list is [team/CAM.md](team/CAM.md).

**In short:** tasks 1, 2 and 8 are merged (Cam still has to look at the drawn belts of task 2). Tasks 3 to 7 are built and
waiting for review. Tasks 9 to 13 have not started: 9 to 12 need our own footage. **No model has passed its safety gate, so the app cannot report a
bar as closed or a belt as buckled.** There is no usable belt model yet.

"Built, waiting for review" means: finished on a branch with an open pull request, not in `main`.
"val" is the set of pictures for choosing between models. Results on drawn pictures only show that the code runs.

## The 13 tasks

| Task | Status | What was done | Branch | Real results | What is left |
|---|---|---|---|---|---|
| 1. Load a belt model | **Merged** (pull requests 18 and 23) | The app can load a belt model. A missing, broken or wrong one gives the placeholder | `cam/task-1-belt-plug`, `cam/task-1b-model-hardening` | None: tested with tiny made-up models | A real belt model |
| 2. Draw fake belts | **Merged** (22). Cam's look is still open | A program draws labelled seats | `cam/task-2-synth-belts` | 1,000 drawn crops: 30 unbuckled, 36 buckled, 934 not visible. Same seed, same pictures | **Cam:** look at the contact sheet and agree with the labels |
| 3. Belt trainer and test | **Built, waiting for review** | `train_belt.py`, `eval_belt.py` with `--write-gate` | `cam/task-3-belt-trainer` | 0 real belt pictures. Trial model `t3_b2` on 1,000 drawn crops: 0 of 30 unbuckled called buckled, but it also accepted 0 of 36 buckled, so that zero is not good news | **Cam:** open the bench screen once with a trial belt model |
| 4. One command | **Built, waiting for review** | `train_all.py` checks the data, trains, tests and prints one table | `cam/task-4-train-all` | `--smoke` ran from start to finish on drawn pictures. The data check found all 1,973 lap-bar and 9,239 phone pictures | A full run with the real settings has not been done |
| 5. Better starting point | **Built, waiting for review. It did not get better** | 4 new phone runs and 3 new lap-bar runs compared on val; one more phone run was cut off and repeated | `cam/task-5-better-start` | Phone, 1,343 real val crops: best new run 0.875, today's model 0.872, which is no real difference. Lap bar, 233 real val crops: every run missed the only open bar (3 crops of 1 photo). The shipped models stay | Our own pictures. The public phone pictures were already on the laptop and were not downloaded again |
| 6. See the mistakes | **Built, waiting for review** | `mine_failures.py` works for all three models: a sheet with the worst first, and a summary | `cam/task-6-mistakes` | Real val: phone wrong on 130 of 1,343, lap bar wrong on 7 of 233 | Use it on our own footage (task 9) |
| 7. Fast enough? | **Built, waiting for review. Yes, for our models alone** | Timing and bad-picture scripts | `cam/task-7-speed` | LENOVO 83UL, two seats, 10 rounds a second, 1,791 rounds: 11 ms typical, 31 ms slowest. The slowest of any run was 33 ms. Target: 50 ms | Time it beside the person and hand finders, and on the demo computer |
| 8. Can we sell this? | **Merged** (19) | A register of weights, data and software, each with licence, link, date and verdict | `cam/task-8-licences` | **Not yet:** the ImageNet and YOLOX weights are "ask a lawyer" | A lawyer's answers. Links from the phone and lap-bar cards to the register |
| 9. First real training | Not started | - | - | - | Ryan's day 1 and day 2, labelled |
| 10. Improve it | Not started | - | - | - | Task 9 |
| 11. The final test, once | Not started | - | - | - | Ryan's day 3. The old test pictures were already used in earlier rounds, so only a new day is honest |
| 12. The safety gate | Not started | - | - | 0 human-labelled test pictures; at least 200 are needed per model | Task 11, **and the fix under "Known problems", number 1** |
| 13. Pick with Joseph | Not started | - | - | - | After the demo |

## Every point of tasks 1 to 8

| Point | Met? | Why |
|---|---|---|
| 1.1 Loader follows contracts 2, 3, 4 | Met | `backend/app/vision/belt.py` |
| 1.2 Same gate as the lap bar: 200 / 200 / 0.5 % | Met | The app counts again and ignores the "passed" flag |
| 1.3 `belt_probs` and `belt_gate` in `detail()` | Met | Tested with Joseph's overlay code |
| 1 Done when | Met | `test_models_belt_classifier.py` |
| 2.1 Buckled, unbuckled and hidden belts | Met | `belt_synth.py`, started from `restraint_synth.py` |
| 2.2 Light, blur, clothes, colour, angle, arms, bags | Met | All are varied |
| 2.3 1,000 crops and a sheet of 100 | Met | Local only, never committed |
| 2 Done when | **Partly met** | Same seed gives the same pictures (tested). Cam has not confirmed the labels |
| 3.1 Trainer and test script | Met | Both reuse `common.py` |
| 3.2 Reads the contract 1 manifest, fake one in a test | Met | `test_models_belt_trainer.py` |
| 3.3 `--write-gate` | Met | Only with `--split test`. See "Known problems", number 1 |
| 3.4 False buckled printed first | Met | With the count and the highest rate that still fits it |
| 3 Done when | **Partly met** | Fake pictures in, model out, and the running app sent its scores to the screen. Nobody opened the page itself |
| 4.1 Checks, trains and tests all three | Met | Run with `--smoke` only |
| 4.2 val by default, `--final-test` warns first | Met | Tested |
| 4.3 Stops when pictures are missing | Met | Prints listed, found and missing. If you start `train_phone.py` or `train_restraint.py` by hand, they still only warn |
| 4.4 One table, skips a task without enough data | Met | Tested |
| 4.5 `--smoke` | Met | About 2 to 3 minutes on this laptop |
| 4 Done when | Met | `test_models_train_all.py` |
| 5.1 Rebuild the phone data and retrain | **Partly met** | Retrained. The data was already there and was not rebuilt |
| 5.2 Compare, choose on val | Met | The test pictures were not used |
| 5.3 One change at a time, failures written down | Met | Including the run a restart cut off |
| 5 Done when | Met | Tables with picture counts are in both model cards |
| 6.1 Works for belt and phone | Met | Run on all three |
| 6.2 Sheet: true label, answer, confidence, worst first | Met | Dangerous mistakes have a red frame |
| 6.3 Short summary | Met | It says "too few to tell" instead of guessing |
| 6 Done when | Met | `train` by default, `val` on request, `test` refused, tested |
| 7.1 Times each model, and two seats | Met | `bench_models.py` |
| 7.2 Under 50 ms, typical and slowest | Met | Our three models only, not the whole app |
| 7.3 Dark, blurred, tiny, black, half covered | Met | `stress_models.py`, 8 ways at 5 strengths |
| 7 Done when | Met | In the new `MODEL_CARD_speed.md` on that branch |
| 8 List with licence, link, date, replacement | **Partly met** | Complete in [MODEL_CARD_licences.md](MODEL_CARD_licences.md). The phone and lap-bar cards do not link to it yet |
| 8 Done when: yes, no or "ask a lawyer" | Met | A test fails if a new weight or data source has no row |

## Main security and safety fixes

Merged:
* The app checks the exact model bytes it loads, so a file cannot be swapped after the check.
* A bad picture or a model error gives "unknown", never "closed" or "no phone".
* Models with loops (they could freeze the app), too-large files and links to outside files are refused.
* One picture listed 200 times, or the same picture in training and test, can no longer earn a gate.
* Two photo sheets with people were removed from `main` (pull request 21). **They are still in the public git history.**
  Removing them there is a decision for all three of us.

On the branches waiting for review:
* Broken or diverged training runs stop, and an earlier run or report is never overwritten.
* The belt gate gets no threshold if hidden belts are often called buckled.
* The final test is counted, and `train_all.py` refuses pictures the model was made with.
* The mistakes tool refuses to save a sheet where git could publish it.

## Known problems

1. **Fixed in the last branch, needed before task 12.** `eval_*.py --write-gate` could write a passing entry on pictures the
   model already knew, if a training day was later moved to "test". No real model has done this. With
   `cam/task-4b-gate-proof`, each trainer writes down every picture it saw, and the gate is refused when a test picture, its day
   or its photo is on that list, or when there is no list. So models trained before that branch cannot get a gate: train again.
   Still never move a day from one split to another after training.
2. **Phones are missed.** At the app's 0.9 limit the phone model misses 55 of 124 real val phones, and all 124 in the
   darkest version of the pictures. Silence never means "no phone". It needs better pictures, not a lower limit.
3. **Open bars.** The shipped lap-bar model's likeliest answer for 2 of the 3 open val crops is "closed". All 3 come from one photo, so
   this is too little to give a rate. There are no real halfway bars in val.
4. **Hidden belts.** On drawn pictures the trial belt model's likeliest answer was "buckled" for 27 of 137 hidden belts.
5. Fixed in the same branch: the mistakes tool could start a program called `git` that lies in the current folder.
6. Fixed in the same branch: the bad-picture script could count drawn pictures as new although an earlier version of the
   model had learned them.
7. `gate.json` is not signed. Only careful review protects it.

## How to run the new commands

Start them in the project folder. On Windows use `training\.venv\Scripts\python`; on a Mac use `training/.venv/bin/python`.
Except for the first one, they work only after the branches above are merged. Replace `RUN` and `NAME`.

| What | Command after `python` |
|---|---|
| Draw belts | `training/synth/belt_synth.py --n 1000 --seed 1 --out data/synth/belt/NAME` |
| Check the pictures only | `training/train/train_all.py --check-only` |
| Try everything on drawn pictures | `training/train/train_all.py --smoke` |
| Train all three, score on val | `training/train/train_all.py` |
| Go on after a stop | `training/train/train_all.py --resume RUN` |
| Final test, **once** (task 11) | `training/train/train_all.py --resume RUN --final-test` |
| Train a belt model alone | `training/train/train_belt.py --name NAME --synth data/synth/belt/t3_b1` |
| Test a belt model on val | `training/eval/eval_belt.py --model data/runs/NAME/belt_classifier.onnx --name NAME` |
| See the mistakes | `training/eval/mine_failures.py --task phone --model models/phone_classifier.onnx --name NAME --split val` |
| Time the models | `training/eval/bench_models.py --belt data/runs/NAME/belt_classifier.onnx --name NAME --pace-ms 100` |
| Bad pictures | `training/eval/stress_models.py --belt data/runs/NAME/belt_classifier.onnx --name NAME` |

`RUN` is the folder name that `train_all.py` made in `data/runs/`, such as `t4_20270102_101500`.

## What teammates need to know

**Joseph**
* Merge in this order: task 5 (pull request 34), 3 (35), 4 (36), 6 (37), 7 (38), then `cam/task-4b-gate-proof`. Use normal merge commits, not squash.
* All five together, with `main` as of `4ca4e37`: 2,409 backend tests passed, 9 skipped, 0 failed.
* No model is ready for the demo. Lap bar and belt readings are not to be trusted yet.

**Ryan**
* We need human-labelled pictures from our own camera most: open and halfway bars, unbuckled belts, phones in hands, and dark scenes.
* Give each filming day one `group_id` and one split, and never change the split after we have trained on it.
* Every listed picture must be in the zip. `train_all.py` stops if one is missing.
* The gate needs at least 200 human-labelled test pictures per model. For belts, 200 must be unbuckled; for lap bars, 200 must
  be open or halfway; for phones, 50 must show a phone. 200 without a mistake still allows a true error rate of 1.5 %.

**Everyone**
* Mistake sheets can show real people. Keep them on the private drive, never on GitHub.
