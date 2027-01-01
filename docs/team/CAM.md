# Cam: the AI models

**Your goal:** three small AI models (lap bar, belt, phone) that one command can train the day real footage arrives.

**Your files:** `training/train/`, `training/eval/`, `training/synth/`, `backend/tests/models/`, `docs/MODEL_CARD_*`, and in
`backend/app/vision/`: `belt.py`, `restraint.py`, `phone_classifier.py`, `model_table.py`, `onnx_guard.py`.
Anything else belongs to Joseph or Ryan: message them, do not edit it.

**You own the GitHub repo, so do "Repo settings" at the bottom today.**

## Where your list stands (2026-12-29)

**Who does what, and who waits for whom:** [STATUS.md](STATUS.md). Read it before you start a task.
"Done" means that it is in `main`: do not build it again.

| Task | Status |
|---|---|
| 1. Load a belt model | Done (pull requests 18 and 23) |
| 2. Draw fake belts | Done (22). **You:** look at the contact sheet yourself and say if the labels are right |
| 3. Belt trainer and test | Done (came in with 44) |
| 4. One command to train everything | Done (came in with 44) |
| 5. A better starting point | Done (34). It did not get better, which is a fine result |
| 6. See the mistakes | Done (37) |
| 7. Is it fast enough? | Done (38). Yes, for the three models alone |
| 8. Can we sell this? | Done (19). The answer is "not yet": a lawyer has to look at some licences |
| 14. Close the gaps a review found | Done (91 and 99 to 110) |
| 15. Open points from the reviews | Done, all 38 points (91, 103, 108 to 120) |
| 16. Close two blind spots of the lap-bar gate | **Your next task.** Agree on the numbers with Joseph and Ryan first |
| 9 to 12. Train, improve, final test, safety gate | Waiting for Ryan's filming days |
| 13. Pick with Joseph | After the demo |

**Also open for you:**
- Approve Joseph's pull requests. Only you or Ryan can.

**Already built by Joseph, so please do not build it:** `scripts/check_clips.py` plays filmed clips through the demo with your
models and lists the dangerous mistakes. The bench screen shows your models' answers as soon as the files are there.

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

What your agent runs (on Windows, type `python` instead of `python3`, and `scripts\setup.ps1` instead of `scripts/setup.sh`;
wherever this file says `.venv/bin/`, type `.venv\Scripts\`):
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
On Windows the last one is two lines: `python -m venv training\.venv`, then
`training\.venv\Scripts\pip install -r training\requirements.txt`.

**On a Mac, check it first:** Apple menu > About This Mac. You need macOS 15 or newer (update it if it is older) and an M chip. "Processor: Intel" cannot install the
training versions, so tell Joseph before you go on: you will need another computer for training.

The last one is the training environment (about 1.5 GB). If its pinned versions do not install on your computer, stop and tell
Joseph. Then your agent runs the backend tests from AGENTS.md. They must pass before you start.

## Daily message

> I'm Cam. Run `git fetch origin`. Read "Where your list stands" in docs/team/CAM.md on origin/main, then look at the
> merged pull requests (`git log --merges --oneline origin/main`) and my branches on GitHub, and tell me which tasks are done.
> Never build something again that is already there. Do the next one on a new branch called `cam/task-<number>-<short-name>` made from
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
| B. Make them better while you wait for footage | 14 first, then 15 (5 to 8 are done) | any spare time before footage |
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

### Task 14. Close the gaps a review found (new on 2026-12-26)
**Done (pull requests 91 and 99 to 110). Do not build it again.** What it asked for:

**Why:** as it is now, the first real training stops before it starts, the final test cannot finish, and some numbers can look
better than they are.
**What to do:** one small pull request per point, titled "Task 14, point 1: ..." and so on. The task is done when all ten are
merged.
1. **Done (pull request 91):** the dataset row `own footage, consented` in `docs/MODEL_CARD_licences.md`, which Ryan's first
   real labels need.
2. **Draw the practice pictures with one command.** `train_all.py` needs five drawn sets (in `recipe.json`: r1, r2 and r3 for
   the lap bar, t3_b1 and t2_b2 for the belt), and nothing says how to make them. Set r3 cannot be made at all: its
   `real_texture` needs photo textures from clips, and all our demo clips are test clips. Take `real_texture` out of r3, and
   add `train_all.py --draw`, which draws every set that is not there yet. Expect about half an hour (estimated from drawing
   300 pictures of each kind).
3. **Count our own pictures and the public ones separately.** Today one public picture that is no longer online stops the
   whole training and sends you to Ryan's zip, which never holds it. Three programs stop: the check of `train_all.py`, each
   trainer (`require_files`), and the safety gate of task 12 (`require_gate_data`). All three read the count of `load_real()` in
   `training/train/common.py`, so change it there: leave a public picture that cannot be fetched out, and print how many. What
   must still stop everywhere: a missing picture of our own, and a missing `val` or `test` picture whose label a person
   confirmed. `test_files()` in `training/train/data_checks.py` counts missing test pictures by itself, so change it there too.
   One test expects "phone: 1 missing" for a public picture: adapt it, do not delete it. `dedupe_split.py` may mark pictures on your computer, but never commit a change to Ryan's lists in
   `training/data/`.
4. **Let the final test finish.** Ryan's day 3 changes the lists. `--resume <run> --final-test` then scores `val` a second time
   under the same report name and stops with "choose another --name". Do not score `val` again for finished models. The
   report of the final test has the same problem when day 3 changes afterwards (somebody takes back their consent): a second
   final test on other pictures must save its report under a new name and keep the old one.
5. **Say PASSED or NOT PASSED.** With `--write-gate` only `eval_belt.py` prints it. Make it the last line of all three. For
   the lap bar also print "recognised N of M closed bars". Refuse when N is 0 (a model that never says closed passes today),
   and when no limit worked on `val` (today it writes the limit 0.9999 and "passed").
6. **Keep the test day closed.** Without `--split`, `eval_restraint.py` and `eval_phone.py` score the test day. Make `val` the
   default, as in `eval_belt.py`.
7. **Score phones at the limit the app uses.** The table uses the model's own limit, such as 0.5. The app uses 0.9 for every
   phone model that is not in `model_table.py` yet, so the table can say "0 missed" about phones that the app drops. Show both.
8. **Do not cut the bar out of the picture.** In `training/train/common.py`, `augment()` can cut away up to 40% of a lap-bar
   picture and keep its label. Give the lap-bar trainer its own version without the crop, as `augment_belt` in
   `train_belt.py` is for the belt. A milder crop is not enough: its random shape still cuts one side. Compare on `val`.
9. **End with the files to send.** Let `train_all.py` end with the paths of the three `.onnx` files for Joseph.
10. **Done (pull request 91):** the three lines in `models/README.md`.

**Done when:** in a fresh clone with the public pictures rebuilt, and one public `train` and one public `test` picture (not
confirmed by a person) deleted, `train_all.py --draw` and then `train_all.py --check-only` end with "Ready to train: restraint,
belt, phone", and neither a trainer nor a gate command of task 12 stops because of those two; with one of our own pictures
missing, all of them still stop; a lap-bar model that always says open is NOT PASSED; and points 2 to 8 each have a test. The smaller
points from earlier reviews are task 15: [CAM_OPEN_POINTS.md](CAM_OPEN_POINTS.md).

### Task 16. Close two blind spots of the lap-bar gate (new on 2026-12-29, Cam's own idea)
**Why:** the gate is what lets the app say "closed". Today a model can pass it without ever being tested on a halfway bar, or
while it calls a bar under a jacket "closed".
**Status on 2027-01-01:** built. **Do not build it again.** Pull requests 121 to 124 are merged, 124 before Ryan answered. That only makes the
gate stricter. **125 and 126 are drafts** and wait for Ryan. **Joseph said yes to all three numbers on 2027-01-01. Ryan still has to say yes or no to each:**

| On the test day a model needs | Proposed number | What one filming setup gives (day 3 is imported with `--every 2`) |
|---|---|---|
| confirmed pictures of a halfway bar | 100 | about 40 |
| confirmed pictures of a covered bar | 100 | about 20, so 5 setups at the very least. Film all 10 that are planned: unclear pictures do not count |
| phones that the phone model must find | half of them | depends on how many phones are filmed |

At most 0.5 % of the halfway bars, and of the covered bars, may be called closed. With 100 to 199 pictures that means not one.
When Ryan said yes too, Cam changes "not agreed yet" in the code and the model cards, and turns 125 and 126 into normal pull requests. If Ryan says no
to a number, Cam changes it in a new pull request (`GATE_MIN_HUMAN_PARTIAL` and `GATE_MIN_HUMAN_COVERED` in `backend/app/vision/restraint.py`).

**What to do**
1. Agree on the numbers with Joseph (said yes) and Ryan first: how many halfway and covered bars the test needs. Ryan has to film them.
2. Let the gate also need human-labelled halfway bars (`PARTIAL`) and covered bars (`no_restraint_visible`).
3. Refuse a model that calls covered bars closed or locked too often. Start from the rule of the belt gate.
4. Check the same things again in the app (`restraint.py`), as for the open bars. This only makes the gate stricter.

**Done when:** tests show that a model without halfway bars in its test, and one that calls covered bars closed, are both
refused by the script and by the app.

## Stage C: real footage

**Getting the images:** Ryan's labels arrive through GitHub. The images do **not**: Ryan puts a zip on the private drive.
1. Wait until Ryan's pull request with the labels is merged, then pick it up: `git fetch origin && git merge origin/main`.
   The check in step 4 only counts images that your labels list. With old labels it says "0 missing" without the new images.
   If git says that files in `training/data/` "would be overwritten by merge": `dedupe_split.py` changed Ryan's lists on your
   computer. Run `git checkout -- training/data` (it undoes only that), merge, and run `dedupe_split.py` again.
2. Keep the zip in `data/handoff/` or outside the project. It holds pictures of people, and this repo is public.
3. Each zip holds every image of ours that may still be used. So delete the folders `data/train/restraint/own` and
   `data/train/phone/own` and your older copy of the zip, then unzip in the project folder so the files land in
   `data/train/`. If you only unzip over the old folders, pictures that were taken out since then stay on your computer.
4. Run `train_all.py --check-only` and check that 0 are missing. Without `--check-only` it goes on and trains.
   Public pictures that are no longer online are left out and counted apart ("LEFT OUT"). The lines "that no ... label
   lists" must end in 0: above 0, you have pictures without Ryan's newest labels, or pictures that were taken back.

**Before the first real training (new on 2026-12-25):** your pull request 44 must be merged. Its trainers write down which
pictures a model has seen (`seen.json`). A model trained without that list can never get a gate, so it would have to be
trained again. For the same reason, train without `--init`, or use `--init` only with a model whose run folder has a
`seen.json`.

### Task 9. First real training
**Needs:** Ryan's day 1 (`train`) and day 2 (`val`), labelled. Do not wait for day 3.
1. Once: run `train_all.py --draw` (about half an hour). It never changes a set that is there: if it names your old r1, r2 or r3,
   rename those folders yourself and run it again. Models made from the old sets can never pass a gate.
   Then run `train_all.py` and look at the `val` results.
2. Run your mistakes tool on `val` and look at every dangerous mistake.
3. Send Ryan a short list of what to film more of, for example "10 more halfway bars with hands on them".
4. Put the three model files on the private drive for Joseph to try on the bench screen. `train_all.py` prints the name of its
   run, like `t4_20270110_153000`. With that name in place of `<run>`, the files are:
   `data/runs/<run>_r3_hardneg/restraint_classifier.onnx`, `data/runs/<run>_belt/belt_classifier.onnx` and
   `data/runs/<run>_phone/phone_classifier.onnx`. The other folders hold earlier steps (after a stop, the name can end in `_try2`). Joseph also plays the clips of day 2
   through the demo with them (`scripts/check_clips.py`) and sends you a table and the dangerous mistakes, each with the clip
   and the second where it starts. The last table says MET or NOT YET for each line, and better or worse than the models before.
   **Before you send the first models,** agree on the numbers with Joseph and Ryan (15 minutes, [DEMO_GOALS.md](../DEMO_GOALS.md)).

**Done when:** Joseph's screen shows readings from a model trained on our own seats.

### Task 10. Improve it
Repeat: look at the mistakes, change **one** thing, retrain, compare on `val`. Try in this order: fix wrong labels (Ryan), more
real images, more varied images, then training settings. Stop after about five rounds, when `val` stops improving, or when every line
in Joseph's table says MET.
Ask Ryan to finish fixing `val` labels before you train the final models. If a `val` picture or label changes after that,
the final test and the gate step refuse the run, and you must train again.
**Done when:** you have picked one final model per task and written why.

### Task 11. The final test, once
**Why:** day 3 is the only honest score. If you tune after seeing it, it is no longer honest.
1. Ask Ryan for day 3 and for `check_data.py` to say READY.
2. Run `train_all.py --resume <run> --final-test` one time. `<run>` is the name of the run you chose, like
   `t4_20270110_153000`, without anything behind it.
   Without `--resume` it trains new models and tests those, not the ones you chose.
   If the models you chose come from different runs, run it once per run and name only what you chose from that run, for example
   `--resume <run A> --final-test --tasks restraint` and `--resume <run B> --final-test --tasks belt phone`. Otherwise day 3 is
   also used up for models you did not choose.
3. Write the real numbers in the model cards, good or bad, with image counts.

**Done when:** the numbers are in a pull request. If you change a model after this, we need a new test day.

**When Ryan writes that somebody took back their consent:**
1. The same day, delete `data/train/restraint/own`, `data/train/phone/own`, every older zip and copies of what was in it, every
   contact sheet (the folders `data/runs/t6_...` and the ones you put on the private drive) and the `.parity.npz` files beside
   the models: they hold small copies of `val` pictures. For day 1 or 2 also delete the training runs and models that used
   those pictures. Empty the trash. Then write "deleted" to Ryan.
2. Wait until Ryan's pull request with the new lists is merged. Then do steps 1 to 4 of "Getting the images" again.
3. **If it was day 1 or 2:** train again and send Joseph the new models. If the final test was already done, its numbers and the
   safety gate belong to the deleted models: we need a new test day, and tasks 11 and 12 again.
   **If it was only day 3:** do not train again. The final test and the gate must be done again, on what is left if
   `check_data.py` still says READY, or on a new test day. Give the gate a new name then, such as `--name gate_restraint_2`: the
   tools never overwrite a report about other pictures. Do not delete old reports to get around that.

### Task 12. The safety gate
**Why:** the app will not say "closed" or "buckled" until a model earns it.
1. Run these three, with the name of your final run in place of `<run>` (it can be another run in each line). They fill in
   `gate.json`. **Never edit it by hand.**
```bash
training/.venv/bin/python training/eval/eval_restraint.py --model data/runs/<run>_r3_hardneg/restraint_classifier.onnx --name gate_restraint --split test --write-gate
```
```bash
training/.venv/bin/python training/eval/eval_belt.py --model data/runs/<run>_belt/belt_classifier.onnx --name gate_belt --split test --write-gate
```
```bash
training/.venv/bin/python training/eval/eval_phone.py --model data/runs/<run>_phone/phone_classifier.onnx --name gate_phone --split test --write-gate
```
   The last line of each says PASSED or NOT PASSED. For the lap bar, also read the line "recognised N of M closed bars": in a
   rehearsal a model that recognised only 7 of 538 passed. That is not dangerous, but the app would almost never say "closed".
2. **A passed gate is not yet proof.** It counts pictures, and all our test pictures come from one filming day with a few
   people. In a rehearsal, models trained for two minutes on cartoons passed the gates for the bar and the belt that way.
   Write next to the result how many test days it stands on (`n_human_groups` in `gate.json`) and how many of the closed
   bars and buckled belts the model accepted at all.
   Only after Joseph said yes in writing, add two things to `model_table.py`: the file's size and hash, and the line
   `gate_entry_sha256=...` that the gate run printed after PASSED. The app needs both
   ([models/README.md](../../models/README.md) says who does what). From then on the app says
   "closed" and "buckled". Without it the demo works the same and shows raw readings.
3. If it fails, say so. The demo still works: the bench screen shows raw readings either way.
4. Put the three final model files on the private drive, also when a gate failed, and tell Joseph that they are final. Joseph
   then plays the clips of day 3 through the demo, one time, and that number is the one we tell people. It must be the same
   files and the same limits as at the demo, so Joseph waits until your pull request of step 2 is merged, if there is one.

**Done when:** the model cards say passed or not passed for each model, with the numbers, and Joseph has the final files.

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
