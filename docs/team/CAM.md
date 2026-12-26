# Cam: the AI models

**Your goal:** three small AI models (lap bar, belt, phone) that one command can train the day real footage arrives.

**Your files:** `training/train/`, `training/eval/`, `training/synth/`, `backend/tests/models/`, `docs/MODEL_CARD_*`, and in
`backend/app/vision/`: `belt.py`, `restraint.py`, `phone_classifier.py`, `model_table.py`, `onnx_guard.py`.
Anything else belongs to Joseph or Ryan: message them, do not edit it.

**You own the GitHub repo, so do "Repo settings" at the bottom today.**

## How this file works

1. Do **First steps** once.
2. Then do the numbered tasks in order, one at a time. Each says what to do, and most say **why** and **done when**.
3. Each day, open the project in Claude Code and paste the **daily message**.

You do not need to understand the code. Your job is to read your AI's explanations, run what it asks, and question anything
that sounds too good.

## First steps (once)

Paste this into Claude Code, opened in an empty folder:

> I'm Cam and I'm a beginner. Download https://github.com/cam123-cpu/Theme-Park-CV into this folder. Check that my computer has
> Git, Python 3.13 (3.12 or 3.14 also work; 3.15 is too new) and Node 22.12 or newer, and help me install anything missing. Help me sign in to GitHub so I can push. Then read
> AGENTS.md, docs/team/CAM.md and docs/team/CONTRACTS.md, and do the First steps for me. Explain everything in
> simple English and stop after each task.

What your agent runs (on Windows, type `python` instead of `python3`, and `scripts\setup.ps1` instead of `scripts/setup.sh`):
```bash
git clone https://github.com/cam123-cpu/Theme-Park-CV.git
```
```bash
cd Theme-Park-CV
```
```bash
python3 scripts/team.py setup cam
```
```bash
scripts/setup.sh
```
```bash
git switch -c cam/task-1-belt-plug origin/main
```
```bash
python3 -m venv training/.venv && training/.venv/bin/pip install -r training/requirements.txt
```
**Check your Mac first:** Apple menu > About This Mac. You need macOS 15 or newer (update it if it is older) and an M chip. "Processor: Intel" cannot install the
training versions, so tell Joseph before you go on: you will need another computer for training.

The last one is the training environment (about 1.5 GB). If its pinned versions do not install on your computer, stop and tell
Joseph. Then your agent runs the backend tests from AGENTS.md. They must pass before you start.

## Daily message

> I'm Cam. Run `git fetch origin`, then look at the merged pull requests (`git log --merges --oneline origin/main`) and tell me
> which tasks in docs/team/CAM.md are done. Do the next one on a new branch called `cam/task-<number>-<short-name>` made from
> origin/main. First explain the plan in simple English. Then build it, test it, show me the real test output, push it and
> open a pull request titled "Task <number>: ...". Stop there.

Send Joseph the pull request link. Never merge it yourself. While you wait, start the next task. If it needs work that is not
merged yet, make the new branch from your previous branch instead of origin/main.

**Before you open any pull request, ask your agent:**
1. "Explain what you changed as if I have never coded."
2. "What could still be wrong? What did you not test?"
3. "Did you use real footage or fake data?"
4. "Run `python3 scripts/team.py check` and the tests again and show me the output."

## The plan

| Stage | Tasks | When |
|---|---|---|
| A. Build the tools on fake data | 1 to 4 | days 1 to 5 |
| B. Make them better while you wait for footage | 5 to 8 | any spare time before footage |
| C. Train on real footage | 9 to 12 | from the first filming day |
| D. After the demo | 13 | later |

## Stage A: build the tools on fake data

There is no real footage yet, so low accuracy on real seats is expected. A crash or a wrong format is not.

### Task 1. Let the app load a belt model
**Why:** the app has a slot for a belt model, but nothing that can load one.
**What to do**
1. In `belt.py`, add an ONNX classifier behind `create_belt_classifier`. Follow contracts 2, 3 and 4 exactly.
2. Copy the safety pattern of `restraint.py`, including its gate: at least 200 human-labelled test crops, at least 200 of them
   UNBUCKLED, and at most 0.5 % of those called BUCKLED.
3. Report `belt_probs` and `belt_gate` in `detail()`, so Joseph's bench screen can show them.

**Done when:** tests show that a missing, broken or wrong-shape file gives the placeholder, and that a model without a passed
gate can never report BUCKLED.

### Task 2. Draw fake belts
**Why:** the trainer needs pictures before we have real ones.
**What to do**
1. Extend `training/synth/` to draw seats with a buckled, unbuckled or hidden belt. Start from `restraint_synth.py`.
2. Vary light, blur, clothes, belt colour, camera angle, and arms or bags covering the buckle.
3. Save 1,000 labelled crops under `data/synth/` (never committed) and make a contact sheet of 100.

**Done when:** you looked at the contact sheet yourself and agree with the labels, and the same seed gives the same images.

### Task 3. Belt trainer and belt test
**Why:** lap bar and phone have a trainer and a test script. Belt has neither.
**What to do**
1. Add `train_belt.py` and `eval_belt.py`, reusing `common.py`. Follow `train_restraint.py` and `eval_restraint.py`.
2. Read `belt_manifest.jsonl` in the format of contract 1. Make a small fake one inside a test; do not wait for Ryan.
3. Give `eval_belt.py` the same `--write-gate` option as the other two; task 12 needs it.
4. The number that matters is **false buckled**: an unbuckled belt called buckled. Print it first.

**Done when:** fake images go in, and out comes a `belt_classifier.onnx` that the app loads and shows on the bench screen.

### Task 4. One command to train everything
**Why:** on footage day nobody should be remembering ten commands.
**What to do**
1. Add `training/train/train_all.py`. It checks the data, trains all three models and tests them.
2. By default it tests on `val`. It touches the `test` split only with `--final-test`, and prints a warning first.
3. **Stop with a clear error if images are missing.** Today the loader silently skips a crop that is listed in the manifest
   but not on your disk, so you could train on far less than you think. Print listed, found and missing per task.
4. Print one table: images per class, accuracy, and the dangerous mistakes (open or halfway bar called closed, unbuckled
   called buckled, missed phone). Skip a task without enough data, and say so.
5. Add `--smoke` for a tiny run that takes a few minutes.

**Done when:** `--smoke` runs start to finish, and tests cover missing images, not enough data, and `test` staying untouched.

## Stage B: better while you wait

### Task 5. A better starting point
**Why:** the old phone model found 0 of 41 labelled phones in our demo clips, and the old lap-bar model caught 0 of 7 open bars.
**What to do**
1. Rebuild the public phone data (`docs/TRAINING_DATA.md`, about 1.8 GB of images) and retrain phone and lap bar.
2. Compare with `docs/MODEL_CARD_phone.md` and `docs/MODEL_CARD_restraint.md`. Choose the winner on `val`, never on `test`.
3. Change one thing at a time and write each try, including failures, in the model card.

**Done when:** the model cards have a before and after table with the number of images. "It did not get better" is a fine result.

### Task 6. See the mistakes
**Why:** a score says how often it is wrong. Pictures say why.
**What to do**
1. `mine_failures.py` works for lap bars only. Make it work for belt and phone too.
2. Produce a contact sheet: true label, model's answer, confidence, worst mistakes first.
3. Add a short summary, such as "wrong mostly in dark images" or "wrong when a hand covers the bar".

**Done when:** it runs for all three tasks, uses `train` or `val` by default, and a test covers it.
Contact sheets of real people go on the private drive, never on GitHub.

### Task 7. Is it fast enough?
**Why:** Joseph's screen runs live. A slow model makes it lag.
**What to do**
1. Write a script in `training/eval/` that times each ONNX model per crop, and all three for two seats.
2. Our target is under 50 ms for two seats on a normal laptop. Report the typical and the slowest time.
3. Also test bad pictures: dark, blurred, tiny, black, half covered. List where a model is confidently wrong.

**Done when:** the numbers and your computer's name (Mac model, not your name) are in the model cards.

### Task 8. Can we sell this?
**Why:** training starts from ImageNet weights, and their terms may not allow commercial use.
**What to do:** list every pre-trained weight and public dataset we use, its licence, a link and the date you checked. Suggest
a replacement for each risky one. Write it in the model cards.
**Done when:** each has yes, no or "ask a lawyer". Your agent must not guess: unclear means "ask a lawyer".

## Stage C: real footage

**Getting the images:** Ryan's labels arrive through GitHub. The images do **not**: Ryan puts a zip on the private drive.
1. Wait until Ryan's pull request with the labels is merged, then pick it up: `git fetch origin && git merge origin/main`.
   The check in step 4 only counts images that your labels list. With old labels it says "0 missing" without the new images.
2. Keep the zip in `data/handoff/` or outside the project. It holds pictures of people, and this repo is public.
3. Each zip holds every image of ours that may still be used. So delete the folders `data/train/restraint/own` and
   `data/train/phone/own` and your older copy of the zip, then unzip in the project folder so the files land in
   `data/train/`. An image that was excluded since the last zip (someone withdrew their consent) is then gone here too.
4. Run `train_all.py --check-only` and check that 0 are missing. Without `--check-only` it goes on and trains.

**Before the first real training (new on 2026-12-25):** your pull request 44 must be merged. Its trainers write down which
pictures a model has seen (`seen.json`). A model trained without that list can never get a gate, so it would have to be
trained again. For the same reason, train without `--init`, or use `--init` only with a model whose run folder has a
`seen.json`.

### Task 9. First real training
**Needs:** Ryan's day 1 (`train`) and day 2 (`val`), labelled. Do not wait for day 3.
1. Run `train_all.py` and look at the `val` results.
2. Run your mistakes tool on `val` and look at every dangerous mistake.
3. Send Ryan a short list of what to film more of, for example "10 more halfway bars with hands on them".
4. Put the `.onnx` files on the private drive for Joseph to try on the bench screen. Joseph also plays the clips of day 2
   through the demo with them (`scripts/check_clips.py`) and sends you a table and the dangerous mistakes, each with the clip
   and the second where it starts.

**Done when:** Joseph's screen shows readings from a model trained on our own seats.

### Task 10. Improve it
Repeat: look at the mistakes, change **one** thing, retrain, compare on `val`. Try in this order: fix wrong labels (Ryan), more
real images, more varied images, then training settings. Stop after about five rounds or when `val` stops improving.
Ask Ryan to finish fixing `val` labels before you train the final models. If a `val` picture or label changes after that,
the final test and the gate step refuse the run, and you must train again.
**Done when:** you have picked one final model per task and written why.

### Task 11. The final test, once
**Why:** day 3 is the only honest score. If you tune after seeing it, it is no longer honest.
1. Ask Ryan for day 3 and for `check_data.py` to say READY.
2. Run `train_all.py --resume <run> --final-test` one time. `<run>` is the folder of your final models in `data/runs/`.
   Without `--resume` it trains new models and tests those, not the ones you chose.
3. Write the real numbers in the model cards, good or bad, with image counts.

**Done when:** the numbers are in a pull request. If you change a model after this, we need a new test day.

### Task 12. The safety gate
**Why:** the app will not say "closed" or "buckled" until a model earns it.
1. Run each eval script with `--write-gate`. It fills in `gate.json`. **Never edit `gate.json` by hand.**
2. If a gate passes, add the file's size and hash to `model_table.py` and tell Joseph in the pull request: this one needs an
   extra careful review.
3. If it fails, say so. The demo still works: the bench screen shows raw readings either way.

**Done when:** the model cards say passed or not passed for each model, with the numbers.

## Stage D: after the demo

### Task 13. Pick with Joseph
Teach the models a second seat or a real ride, reduce flicker between frames, or replace any weights we cannot sell.

## Stop and ask Joseph if

- your agent wants to lower a limit, skip a test, or edit someone else's file or `CONTRACTS.md`
- a score looks amazing (above 99 %). That usually means the same images are in training and testing
- you are stuck for more than 30 minutes

## Repo settings (only you can do these)

On GitHub, open the repo's **Settings**:
1. **Collaborators:** add Joseph (`josephlongbui-stack`) and Ryan.
2. **Rules > Rulesets > New branch ruleset**, target the default branch, enforcement **Active**: require a pull request with 1
   approval, require the status checks `ownership` and `tests`, block force pushes, restrict deletions.
   (The two checks can be selected after they have run once on a pull request.)

Joseph approves and merges your pull requests and Ryan's. You approve Joseph's, because GitHub does not let people approve
their own.
