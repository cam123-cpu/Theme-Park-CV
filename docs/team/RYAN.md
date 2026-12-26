# Ryan: the data

**Your goal:** the day we film, video goes in, and clean, labelled images come out for lap bar, belt and phone.
The models can only be as good as your images and labels.

**Your files:** `training/data/`, `training/label_tool/`, `backend/tests/training/`, `data/`, `sample_data/`,
`docs/FILMING.md`, `docs/OWN_FOOTAGE.md` and the other data docs.
Anything else belongs to Joseph or Cam: message them, do not edit it.

**This repo is public. Never put videos, photos of people, consent forms or anyone's name in it.** They go on the private drive.

## How this file works

1. Do **First steps** once.
2. Then do the numbered tasks in order, one at a time. Each says what to do, and most say **why** and **done when**.
3. Each day, open the project in Claude Code and paste the **daily message**.

You do not need to understand the code. Your job is to read your AI's explanations, run what it asks, and question anything
that sounds too good.

## First steps (once)

Paste this into Claude Code, opened in an empty folder:

> I'm Ryan and I'm a beginner. Download https://github.com/cam123-cpu/Theme-Park-CV into this folder. Check that my computer has
> Git, Python 3.13 (3.12 or 3.14 also work; 3.15 is too new) and Node 22.12 or newer, and help me install anything missing. Help me sign in to GitHub so I can push. Then read
> AGENTS.md, docs/team/RYAN.md, docs/team/CONTRACTS.md and docs/OWN_FOOTAGE.md, and do the First steps for me. Explain everything in
> simple English and stop after each task.

What your agent runs (on Windows, type `python` instead of `python3`, and `scripts\setup.ps1` instead of `scripts/setup.sh`):
```bash
git clone https://github.com/cam123-cpu/Theme-Park-CV.git
```
```bash
cd Theme-Park-CV
```
```bash
python3 scripts/team.py setup ryan
```
```bash
scripts/setup.sh
```
```bash
git switch -c ryan/task-1-belt-import origin/main
```
Then it runs the backend tests from AGENTS.md. They must pass before you start.

## Daily message

> I'm Ryan. Run `git fetch origin`, then look at the merged pull requests (`git log --merges --oneline origin/main`) and tell me
> which tasks in docs/team/RYAN.md are done. Do the next one on a new branch called `ryan/task-<number>-<short-name>` made from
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
| Mock seat | by hand | days 1 to 6, alongside the coding |
| A. Build the tools on fake clips | 1 to 4 | days 1 to 5 |
| B. Get ready to film | 5 to 7 | before day 7 |
| C. Film and label | 8 to 11 | days 7 to 11 |
| D. After the demo | 12 | later |

## Build the mock seat (by hand; start on day 1)

Your agent cannot do this part. Have it ready by **day 6**. Filming starts on day 7.

**Start with the cheap version:**
- **Seats:** two matching chairs side by side. Tape the floor so they always go back to the same place.
- **Lap bar:** one per seat, a pool noodle on a broomstick. It must rest in three positions: up, halfway, down. Pick a colour
  that stands out from the chairs and most clothes.
- **Seatbelt:** one per seat, any belt with a buckle that is easy to see buckled and unbuckled.
- **Camera:** fixed tripod, high and in front, angled down. Both seats, bars and buckles stay in view in every position.
- **Safety:** never lock anyone in. The rider must always be able to push the bar up with one hand and unbuckle alone.

**Better version, if you have time:** high-backed chairs fixed to a board, and hinged PVC bars with foam padding.
Pick one version before day 7. Changing the seat between filming days ruins the test.

**Done when:** a test clip of about 1 minute (bar up, halfway, down; belt off, on; phone in hand) is on the private drive, and
Joseph agrees every state is easy to see. Adults only, with signed consent.

## Stage A: build the tools on fake clips

Test with `sample_data/synthetic_station.mp4` and short made-up clips in a temporary folder.
**Never add test records to the real manifests** (the `*_manifest.jsonl` files, which list every image and its label).

### Task 1. Import belt images
**Why:** `import_footage.py` only handles lap bars.
**What to do**
1. Let one import also write `belt_manifest.jsonl` from the same seat crops. Labels: contract 1.
2. Add `--belt-state` to suggest a belt label, like `--state` does for the bar.
3. Keep the rule that one filming day lives in one split, across all manifests.

**Done when:** tests show the right crops, a day in two splits is refused, and a suggestion cannot be trained on until a person
confirms it.

### Task 2. Label belts
**Why:** a person must confirm every label.
**What to do**
1. Add the `belt` task to `training/label_tool/`, with number keys like the others.
2. Show how many are done and how many are left.

**Done when:** you labelled 50 fake crops with the keyboard, and importing the same clip again keeps your labels.

### Task 3. Import phone images
**Why:** the phone model looks at a small picture around the hands, not the whole seat.
**What to do**
1. Install pose, which finds the hands. Follow "Model setup and licenses" in the README.
2. Cut wrist crops exactly as the live app does (`wrist_crop_regions`; `extract_clips.py` is a working example) into
   `phone_manifest.jsonl`.
3. Make sure `dedupe_split.py` leaves our own footage in the split you chose.

**Done when:** tests cover it with a fake pose, including a frame where no hands are found.

### Task 4. The data check
**Why:** it tells everyone if we have enough images, before Cam spends hours training.
**What to do:** add `training/data/check_data.py`. For each task it prints:
1. images per label and split, how many a person confirmed, and the days and setups in each split
2. images listed in the manifest but missing on disk
3. **READY** or **NOT READY, because ...**

Ready needs train, val and test days. The test day needs at least 200 confirmed OPEN or PARTIAL, 200 confirmed UNBUCKLED, and
200 confirmed wrist crops with at least 50 phones.

**New on 2026-12-25:** the test day also needs confirmed pictures where the belt cannot be seen (`no_belt_visible`). Make the
check say NOT READY when there are none, and warn below 200. Cam's belt gate (pull requests 35 to 38) gives a model no
threshold without them, and below 200 a single wrong answer is already over its 0.5% limit.
**Done when:** tests cover ready, not ready, missing images and a day in two splits.

## Stage B: get ready to film

### Task 5. The filming guide
**Why:** we only get three filming days, so nobody should be deciding what to film on the day.
**What to do:** write `docs/FILMING.md`, one page we can hold while filming:
1. a shot list: 3 separate days, 10 setups per day, 20 seconds per state (bar up, halfway, down; belt off, on; phone in hand,
   no phone)
2. what to change between setups: people, clothes, light, hands on the bar, a bag on the lap, one empty seat
3. a drawing of the camera position, and file names such as `day1_setup03_bar-up.mp4` (never a person's name)
4. a consent form template with no real names in it
5. **mixed clips:** also film combinations, such as bar down with belt off. If the belt is only ever off when the bar is up,
   the AI learns the wrong clue
6. **covered clips (new on 2026-12-25):** add two clips to every setup, as clips 10 and 11. `bar-down_belt-covered`: bar
   down and in view, a jacket or hoodie over the whole belt. `lap-covered`: a jacket or bag over the lap covers the bar and
   the whole belt. Import them with `--belt-state no_belt_visible`, and `lap-covered` also with
   `--state no_restraint_visible`. Say in `docs/DATA_LABELING_GUIDE.md` that a fully covered belt is `no_belt_visible`.
   Keep these two names: `scripts/film_day.py` already films and imports them

**Done when:** someone who has never seen the project could film from it.

### Task 6. A full practice run
**Why:** find the problems now, not on filming day.
**What to do**
1. Take the 1-minute test clip. Draw the seats with `training/label_tool/seats.html`.
2. Import, label and run the data check, all in a temporary copy of the project.
3. Time each step and fix whatever is slow or confusing.
4. Update `docs/OWN_FOOTAGE.md` so the steps match the tools.

**Done when:** you did it start to finish using only the guide.

### Task 7. Handing images to Cam
**Why:** labels travel through GitHub, but images cannot, because the repo is public.
**What to do**
1. Write a small script in `training/data/` that zips our own crops (they are under `data/train/`) for the private drive.
2. Unzipping it in Cam's project folder must put every file in the right place.
3. It prints how many images are inside. It refuses if any listed image is missing.

**Done when:** a test zips, unzips into an empty folder, and finds every image.

## Stage C: film and label

| Filming day | Split | Rule |
|---|---|---|
| Day 1 | `train` | as much variety as possible |
| Day 2 | `val` | new clothes and light |
| Day 3 | `test` | include people the AI has never seen. Nobody trains on this |

### Task 8. Filming day 1
1. Check that everyone signed a consent form. Film from `docs/FILMING.md`.
2. Copy the videos to the private drive the same day. Do not delete them from the phone until you have checked the copy.
   Keep the project folder out of Desktop and Documents: a Mac can copy those two to iCloud by itself, with our clips in them.
   If you filmed with `scripts/film_day.py`, copy its `..._seats.json` files from `data/footage/` too, and keep all names as
   they are: Joseph checks the demo with these clips, and the names say what is true in them.
3. Draw the seats again if the camera moved even a little.
4. Import with `--split train`, label, zip the images for Cam, and open a pull request with the manifests.
5. On the private drive, replace the old zip with the new one. Each zip holds every image of ours that may still be used,
   so an old zip can still hold an image you excluded later.

**Done when:** Cam says 0 images are missing. Cam can only check this after your pull request is merged.

### Task 9. Filming day 2
The same, with `--split val`. Then Cam trains for the first time and tells you what to film more of.
**Done when:** Cam has both days.

### Task 10. Check your labels
**Why:** a wrong label teaches the AI the wrong thing.
1. Ask a teammate to label 100 of your images without seeing your answers. Keep their answers out of the real manifests.
2. Compare. Look at every one where you disagree, and fix the wrong ones.
3. If you disagree on more than 5, write a clearer rule in `docs/DATA_LABELING_GUIDE.md` and check again.
4. When a picture is unclear, choose "unsure". Never guess.
5. Finish this before Cam's final training. From then until Cam says the gate is written, do not add, remove or relabel
   `val` pictures. Cam's tools compare them with the ones the training started with (pull requests 38 and 44). A change
   means training again, and after the final test it also means a new test day.

**Done when:** the number of disagreements is in your pull request.

### Task 11. Filming day 3, the test day
1. Import with `--split test`, and label it as carefully as you can.
2. Run `check_data.py` until it says READY. If it is not, film more on a new day.
3. Tell Cam. Do not describe the pictures to Cam, so nobody tunes the models to them.
4. Do not skip the two covered clips on this day. The belt can only pass its gate with test pictures of a hidden belt.

**Done when:** it says READY and Cam has run the final test.

## Stage D: after the demo

### Task 12. Pick with Joseph
More people and lighting, a second mock seat, or a filming plan for a real ride with the park's written permission.

## Rules for the manifests

- Only you edit them. Two people editing at once breaks them.
- Do not run an import while the label tool is open.
- Never put a person's name in a ride, camera, file or consent id.

## Stop and ask Joseph if

- your agent wants to skip a test, or edit someone else's file or `CONTRACTS.md`
- anyone under 18 is in a video, or someone has not signed: do not use it
- you are stuck for more than 30 minutes
