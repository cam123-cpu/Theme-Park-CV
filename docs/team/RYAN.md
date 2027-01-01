# Ryan: the data

**Your goal:** the day we film, video goes in, and clean, labelled images come out for lap bar, belt and phone.
The models can only be as good as your images and labels.

**Your files:** `training/data/`, `training/label_tool/`, `backend/tests/training/`, `data/`, `sample_data/`,
`docs/FILMING.md`, `docs/OWN_FOOTAGE.md` and the other data docs.
Anything else belongs to Joseph or Cam: message them, do not edit it.

**This repo is public. Never put videos, photos of people, consent forms or anyone's name in it.** They go on the private drive.

## Where your list stands (2026-12-29)

**Who does what, and who waits for whom:** [STATUS.md](STATUS.md). Read it before you start a task.
"Done" means that it is in `main`: do not build it again.

| Task | Status |
|---|---|
| Mock seat | **You:** by hand. Tell Joseph how far it is |
| 1. Import belt images | Done (pull request 5) |
| 2. Label belts | Done (6) |
| 3. Import phone images | Done (27) |
| 4. The data check | Done (30) |
| 5. The filming guide | Done (31) |
| 6. A full practice run | Half done. Joseph's Claude went from drawn clips to import, undo and zip. **You:** do it once with your real 1-minute clip and only the guide |
| 7. Handing images to Cam | Done (32) |
| 13. Close the gaps a review found | Done (93), all 11 points |
| 15. Open points from the reviews | Points 1 to 16 are done (94, 95, 97). **Points 17 and 18 are new and small** (18 only after you said yes or no to the three numbers), in [RYAN_OPEN_POINTS.md](RYAN_OPEN_POINTS.md) |
| 16. What is still missing after a filming day | Done (96). **You:** run it after every filming day |
| 8, 9 and 11. The three filming days | After the mock seat |
| 10. Check your labels | The tool is done (7). The checking itself comes after filming |
| 12. Pick with Joseph | After the demo |

**All code before filming is done, except two small points** (task 15, points 17 and 18). Next, by hand: finish the mock seat, and do the practice run (task 6) with your real clip.
Tell Joseph how far the mock seat is: the first filming day waits for it.

You do not need your branches `ryan/same-video-twice` and `ryan/covered-belt-clips` any more (both came in with task 13), nor `ryan/task-10-label-check` (an older version of the same check).

**Already built by Joseph, so please do not build it:** `scripts/film_day.py` guides a whole filming day, names the clips,
checks each clip (hands found, picture not frozen) and imports the day with one command. Git already ignores zip files.

**Also open for you:** approve Joseph's pull requests. Only you or Cam can.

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

> I'm Ryan. Run `git fetch origin`. Read "Where your list stands" in docs/team/RYAN.md on origin/main, then look at the
> merged pull requests (`git log --merges --oneline origin/main`) and my branches on GitHub, and tell me which tasks are done.
> Never build something again that is already there. Do the next one on a new branch called `ryan/task-<number>-<short-name>` made from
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
| B. Get ready to film | 5 to 7, 13 and 15 | before day 7 |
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

**Done when:** tests cover ready, not ready, missing images and a day in two splits. (Task 13 adds two more rules.)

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

**Done when:** someone who has never seen the project could film from it. (Task 13 adds two clips to the list.)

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

### Task 13. Close the gaps a review found (done, pull request 93)
**Why:** as it is now, our filming would give few or no phone pictures, and the belt model could never pass its safety gate.
**What to do:** small pull requests, titled "Task 13, point 7: ..." and so on. Start with point 7, the consent form. The task is
done when all eleven points are merged.
1. **Phone pictures of our own seats.** In `import_footage.py`, `wrist_crops()` only counts a rider as seated when the bottom
   of their box lies inside the seat. We draw the seats around the chairs, so the legs of many riders hang below them, and those
   riders get no phone picture at all. Use the middle of the box, as the live app does (`seated_point: body` in
   `config/rides/webcam_bench.yaml`; `pipeline.py` hands it to `assign_seats` as `anchors`). Print a warning when people were
   seen and no phone picture was cut.
2. **Two covered clips in every setup.** Put them into `docs/FILMING.md` as clips 10 and 11. `bar-down_belt-covered`: bar down
   and in view, a jacket or hoodie over the whole belt. `lap-covered`: a jacket or bag over the lap covers the bar and the
   whole belt. Import them with `--belt-state no_belt_visible`, and `lap-covered` also with `--state no_restraint_visible`.
   Keep these two names: `scripts/film_day.py` already films and imports them.
3. **"Covered" is not "unsure".** Pictures marked "unsure" are thrown away, and the belt needs pictures of a hidden belt to
   pass its gate. Say in `docs/DATA_LABELING_GUIDE.md` and beside the keys of the label tool: the whole belt is covered or out
   of view = `no_belt_visible`; the whole bar is covered = `no_restraint_visible`; you see a part of it but cannot tell =
   "unsure".
4. **READY must be true.** Let `check_data.py` say NOT READY when the test day has no confirmed `no_belt_visible` (and warn
   below 200: one wrong answer is then already over the 0.5% limit), and when the same picture (`sha256`) is in a list twice.
   Cam's training refuses such a list. Let the import leave out exact copies of a picture that is already listed, and print
   how many.
5. **A way to undo an import.** Whoever types a wrong date or split has no way back today. Add a command that takes one day or
   one clip out of all three lists, and deletes the pictures that were cut from it. Name it in the error about a day in two
   splits, and in `docs/OWN_FOOTAGE.md`. It must be ready before day 1: "When somebody takes back their consent" below needs
   it. Let it take the clip file itself, because the lists know a clip by its content and not by its name.
6. **`dedupe_split.py` must not empty the lists.** On a computer without the public pictures it marks all of them as missing.
   Let it stop without writing anything then, unless it gets `--drop-missing`. Take the sentence that tells you to run it
   after labelling out of `docs/TRAINING_DATA.md`.
7. **The consent form is not true for the demo.** It says the video is "not shown in public". The live demo shows people on a
   screen in front of others and saves small pictures of them on Joseph's laptop. Add a line with its own yes/no box:
   "Live demo: you are shown live on a screen to the people in the room. The demo saves small pictures on the presenter's
   laptop. Heads are blurred when the software finds you. If it misses you, your face can be seen. We also record one backup
   clip of about 90 seconds, not blurred. It is shown only if the camera fails. The pictures and the clip are deleted after
   the demo."
8. **`docs/OWN_FOOTAGE.md`:** take the training commands out (they stop, or score the test day by accident) and write that Cam
   trains with `train_all.py`. Say that the import covers phones too, and that a whole filming day is imported with
   `scripts/film_day.py import` (task 8), so this page is for single clips.
9. **Excluded must mean gone.** When someone takes back their consent, their pictures are marked as excluded. If that happens
   in the lap-bar list only, `zip_images.py` still ships the phone picture that was cut out of the same seat. Leave out every
   phone record whose `seat_crop_id` is an excluded seat picture, and stop when a picture is excluded in one list only.
   Excluding is not enough for a consent that was taken back: a second import of the same clip with more pictures
   (`--every 1`) brings new pictures of that person that nobody excluded. So the clip itself must go (steps below). Let
   `import_footage.py` print a loud warning when a person excluded pictures of the clip it is about to import.
   Also in `import_footage.py`: a file named `day1_...` belongs to `train`, `day2_...` to `val` and `day3_...` to `test`.
   Refuse any other split for such a name.
10. A Mac has no plain `python`: write `.venv/bin/python` in `sample_data/README.md` and at the top of `scripts/fetch_clips.py`.
11. **`docs/FILMING.md` must say to film with the demo's webcam.** It says to use a phone and to import clip by clip. Joseph's
   check of the models (`scripts/check_clips.py`) and the import of a whole day need the clips and the seat map that
   `scripts/film_day.py` makes, and the AI should learn from the camera of the demo. Change the phone line in the checklist, the
   sentence about drawing the seats again, and the part "The same day, after filming" to the steps of task 8 below. Keep the
   phone way as a short emergency part. A test reads this page: leave the table of the 9 clips and the example
   `import_footage.py` command in it.

**Done when:** points 1, 4, 5, 6 and 9 each have a test, and someone followed `docs/FILMING.md` with a made-up clip up to READY or
to an honest NOT READY.

### Task 16. A report of what is still missing (done, pull request 96)
**Why:** there are only three filming days. `check_data.py` counts labels, but not combinations. If every halfway bar was filmed
in bright light, nobody notices until the model fails in the dark.
**When:** after tasks 13 and 15. Before filming day 1 if there is time, else before day 2.
**What to do**
1. Add one new script in `training/data/`. It only reads the lists and pictures, and changes nothing.
2. For each split, count bar (up, halfway, down, covered) x belt (off, on, covered) x light (dark, normal, bright, measured from
   the picture). For phones: phone or no phone x light.
3. End with the five emptiest combinations in plain words, such as "film more: bar halfway, belt off, dark".

**Done when:** tests on made-up pictures find the gap that was left on purpose, and the real lists are unchanged afterwards.

## Stage C: film and label

| Filming day | Split | Rule |
|---|---|---|
| Day 1 | `train` | as much variety as possible |
| Day 2 | `val` | new clothes and light |
| Day 3 | `test` | include people the AI has never seen. Nobody trains on this |

### Task 8. Filming day 1
1. Check that everyone signed a consent form. `docs/FILMING.md` is the plan of the day: who sits where, clothes, light.
   Before the first clip, make a list on the private drive: which rider code (R1, R2, ...) belongs to which consent number. Write
   the codes of every setup on the paper log. Without both, nobody can find a person's clips again.
   **A code belongs to one person for the whole project.** Never give it to somebody else, also not on another day: a new person
   gets the next free number (R3, R4, ...). R1 and R2 in the setup table of `docs/FILMING.md` only mean "one rider" and "the
   other". Somebody who comes on two days signs two forms: write both consent numbers in the same row of the list.
2. **Film with the demo's webcam on Joseph's laptop, not with a phone.** Joseph starts `scripts/film_day.py` ("Filming a whole
   day" in [JOSEPH.md](JOSEPH.md)). It says what to do in every clip, gives the clip its name and keeps the seat map beside it.
   If the camera moves even a little, Joseph draws the seats again and goes on with a new setup number.
3. Copy the day's files from `data/footage/` on Joseph's laptop to the private drive the same day: the clips **and** the
   `..._seats.json` files. Keep all names as they are: they say what is true in the clip, and Joseph checks the models with them.
   Do not delete anything from the laptop until you have checked the copy. On your own computer, keep the project folder out of
   Desktop and Documents: a Mac can copy those two to iCloud by itself, with our clips in them.
4. Put the files into `data/footage/` in your project folder and import the whole day with one command:
```bash
.venv/bin/python scripts/film_day.py import --day 1
```
   It puts day 1 into `train` and suggests labels from the clip names. A suggestion is not a label: confirm every picture in
   the label tool. It also writes `consent-` and the filming date beside every picture. So the numbers on the consent forms
   must begin with the date of that day, like `consent-2027-01-05-01`.
5. Zip the images for Cam, and open a pull request with the manifests.
6. On the private drive, replace the old zip with the new one. Each zip holds every image of ours that may still be used,
   so an old zip can still hold an image you excluded later. Send Cam the numbers and the delete list that the zip command prints.
7. Run `.venv/bin/python training/data/whats_missing.py` and send Joseph the last lines: they say what to film more of next time.
   What counts as dark or bright is a first guess. After day 1, look at some pictures and adjust the two numbers if needed.

**Only if the webcam or the laptop fails on the day:** film with a phone, with the clip names of `docs/FILMING.md`. Draw exactly
our two seats in `training/label_tool/seats.html`, seat 1 first, and save the file beside the clips as `day1_setup01_seats.json`
(with the right numbers). Then import clip by clip with `training/data/import_footage.py` (`docs/OWN_FOOTAGE.md`): on day 1 with
`--split train`, on day 2 with `--split val`, on day 3 with `--split test`. A wrong one spoils the final test. Joseph can still check the models with these clips.

**Done when:** Cam says 0 images are missing. Cam can only check this after your pull request is merged.

### Task 9. Filming day 2
The same with `--day 2`, which goes into `val`. Then Cam trains for the first time and tells you what to film more of.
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
1. Film like day 1, with `--day 3`. Import with `--day 3 --every 2` (it goes into `test`). `--every 2` takes twice as many
   pictures: for the belt's gate we want 200 confirmed pictures of a hidden belt. Label as carefully as you can.
2. Run `check_data.py` until it says READY. If it is not, film more on a new day.
3. Tell Cam. Do not describe the pictures to Cam, so nobody tunes the models to them.
4. Do not skip the two covered clips on this day. The belt can only pass its gate with test pictures of a hidden belt.

**Done when:** it says READY and Cam has run the final test.

### When somebody takes back their consent
Our consent form promises that their video is deleted. Do this the same day, in this order. Marking pictures as excluded is
not enough: the clip would still be there, and the next import would cut new pictures out of it.
**Before step 2, get the latest `main`,** so that nobody blocks clips in an old list.
1. Find the row of this consent number in the list on the private drive. It says the person's rider code (R1, R2, ...) and all
   their consent numbers. Look the code up in the paper log of every filming day: which setups was this person in? Every clip of those setups goes, also when a second person is in it.
2. Take each of those clips out of the lists, **with `--consent-withdrawn`.** Do this before you delete the clip, because the
   command needs the file. For setup 3 of day 1:
   ```bash
   .venv/bin/python training/data/undo_import.py --clip data/footage/day1_setup03_*.mp4 --consent-withdrawn
   ```
   It deletes the pictures that were cut from these clips, and the import refuses the clips from then on. If the import once said
   that pictures are "listed under clip ..." (copies), take that clip out too.
3. Delete the clips themselves (all files that begin with, for example, `day1_setup03_`): from the private drive, from
   `data/footage/` on Joseph's laptop and on every other computer that has them, and from phones. Also delete the 1-minute
   test clip and the temporary project copy of task 6 (you can do that for everybody as soon as task 6 is done). Empty the trash
   there too. A clip that another program cut or converted counts as a new file, and the import would accept it: delete those
   copies too.
4. Make a new zip, replace the old one on the private drive, and delete older copies. Open a pull request with the lists
   and `training/data/withdrawn_clips.txt`. That file holds only clip numbers, never a name. Never delete it.
5. Tell Cam and Joseph the days and setups, never the name. Their own steps are in CAM.md (after task 11) and JOSEPH.md. Cam
   also deletes the contact sheets on the private drive. Look there yourself: no old zip and no sheet may be left.
6. When both have answered "deleted", write the date on the signed form and tell the person that it is done.
7. Run `check_data.py` again. If a day lost too many clips, film more on a new day. Cam's guide says when that means a new test.

**Done when:** Cam and Joseph have both written "deleted", and nothing of these setups is left on the private drive.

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
