# Joseph: the live demo and merging

**Your goal:** a webcam pointed at two chairs shows, for each seat, what the AI thinks about the lap bar, belt and phone.

**Your files:** the app, screen, config and scripts: everything that is not listed for Cam or Ryan in
[CONTRACTS.md](CONTRACTS.md).

## Where your list stands

What the others do, and who waits for whom: [STATUS.md](STATUS.md). After every merge, your Claude updates that page.

| Task | Status |
|---|---|
| 1. Two-chair camera | Built and tested with a pretend webcam. **You:** try it with a real one |
| 2. Hand finder (pose) | Built. `run_bench` installs it |
| 3. Bench screen | Built. Lap bar and belt say "No model yet" until Cam's models arrive |
| 4. Seat map | Built. Draw seats in the app, download, load with one command |
| 5. Phone on the right seat | Built. Many real phones are missed; `--better-phones` helps. Cam's trained phone model should help more |
| 6. Demo script | Written: [DEMO_SCRIPT.md](../DEMO_SCRIPT.md). **You:** rehearse it |
| 7. Put Cam's models in | Waiting for Cam |
| 8. Write down what is good enough | Built. **You three:** agree on the numbers. See below |
| 9. Ride data (new on 2027-01-01) | **Built:** people seated now, rides sent off, people carried, a file for Excel, and a ride report per day and hour (seats filled, time between rides). Counts only. A camera that counts the train by itself and checks the shake: [RIDE_WATCH.md](../RIDE_WATCH.md). Its numbers are on the live screen too. **You:** film a real ride for 5 minutes with a phone that stands still (tripod or wall), then run it on that clip |
| 10. Simulator (new on 2027-01-01) | **Built:** simulated filming days and a 70-second demo clip, for the whole chain from import to live screen. Results and how to run it: [SIMULATION.md](../SIMULATION.md). Models trained on it never go into the real `models/` folder |

**Task 8.** Cam's task 10 trains up to five rounds, so write down first when a model is good enough for the demo.
1. **You, with Cam and Ryan (about 15 minutes):** read [DEMO_GOALS.md](../DEMO_GOALS.md) together and agree on one number per
   line. Do it after your first webcam try and before Cam's first real models. Then tell your Claude the numbers. It opens
   the pull request, and Cam or Ryan approves it.
2. **Built:** on the clips of day 2, `check_clips.py` prints MET, NOT YET or TOO FEW beside each line, and better or worse than
   the models before. Until you have agreed on a line, it says "no goal". It never does this for day 3.

## What only you can do

### Step 1. Try the webcam
**Once, before anything else:** the computer needs Git, Python 3.13 and Node 22.12 or newer. On a Mac this one line
installs all three (it needs Homebrew, from https://brew.sh):
```bash
brew install git python@3.13 node
```
Not plain `brew install python`, and not the big button on python.org: both give Python 3.15, which is too new for
some of the parts. Python 3.12 and 3.14 work too. If the Python or Node on your computer does not fit, the first run
stops and names the line that fixes it.

Run it yourself in **Terminal** or VS Code's terminal, not through your AI, the first time: a Mac asks for camera
permission there. One line at a time:
```bash
git clone https://github.com/cam123-cpu/Theme-Park-CV.git
```
```bash
cd Theme-Park-CV
```
```bash
python3 scripts/team.py setup joseph
```
```bash
scripts/run_bench.sh
```
(Windows: `python scripts\team.py setup joseph`, then `powershell -ExecutionPolicy Bypass -File scripts\run_bench.ps1`.)

The first run installs things. Click **Allow** when your Mac asks for the camera; the demo waits up to a
minute for you. Your browser opens on the bench screen. Stop it with Ctrl+C.
The first start also prints that it created an audit key and that you should back it up. That is normal, and for the
bench demo you do not need to do anything with it.
On an Intel Mac (Apple menu > About This Mac says "Processor: Intel") hand tracking cannot be installed, so the phone
check is weaker. Run the real demo on a Mac with an M chip, and update it to macOS 15 or newer first.

**It works when:**
1. you sit in the left half of the picture and one seat says "Person in seat"
2. you cover the camera and every line says "Can't see"
3. you uncover it and the readings come back

**From then on, a double-click is enough:** in Finder, open the folder `Theme-Park-CV` and double-click **start-demo.command**.
(From VS Code: right-click the file and choose **Reveal in Finder**.) It does the same as `scripts/run_bench.sh`, with the camera
and the seats from last time. Nobody has tried it on a real Mac yet. If it does not open, use the command above.

### Step 2. Fit the seats to your chairs
1. Put two chairs in view. Click **Live CV**, then **Edit seat zones**.
2. Drag the corners so each box fits one chair, then click **Download seats.json**. If a box is too small, its sides
   cross, or both boxes are on one chair, the app says so and the button stays grey until you fix it.
3. Stop the app with Ctrl+C and run (the app shows this command after the download):
```bash
scripts/run_bench.sh --seats
```
(Windows: `powershell -ExecutionPolicy Bypass -File scripts\run_bench.ps1 --seats`.)
It picks the seat map you downloaded last and prints when it was drawn, so check that time.
If your Mac asks whether Terminal may access the Downloads folder, say yes (**Allow**, or **OK** on an older Mac).
It remembers the seats. Do this again whenever the camera moves.

**Then check the camera itself, once.** Leave both chairs empty for a minute, with the light you will have at the demo,
and watch the screen. It must never say **FAULT, Camera fault**. If it does, look at Terminal. "the webcam keeps sending the
same picture" or "its picture is too slow for this demo" means that this camera sends too few new pictures while nothing
moves, or stops again and again. Give it more light, or use another camera with `--camera 1`. Do the same if Terminal says
nothing: then the camera only stops now and then, but the audience still sees the fault.

### Phones: try the larger detector
```bash
scripts/run_bench.sh --better-phones
```
It finds more phones without any training, but needs a faster computer. In the live app on one sample clip of a phone in a
hand, the screen showed the phone in 52% of looks instead of 4%. That is one clip, not an accuracy score. If the screen
says **FAULT, Camera fault**, first check that the camera is plugged in. If it is, your computer is too slow for it: run
without `--better-phones`.

**Is your computer fast enough?** Keep the demo running, let two people sit down, and run this in a second Terminal window:
```bash
.venv/bin/python scripts/speed.py
```
After 15 seconds it says FAST ENOUGH, ONLY JUST or TOO SLOW, and what to do. Do it once without `--better-phones` and once
with it.

### Filming with the demo's webcam
Best training pictures come from the camera and seat map the demo itself uses. Stop the demo, then for each clip:
```bash
.venv/bin/python scripts/record.py day1_setup01_bar-up
```
It films the camera the demo last used, and prints which camera and which seat map that is. To film another camera, add
`--camera 1`. It counts down, films 20 seconds without sound and saves to `data/footage/` (git ignores it). Ryan imports the
clips with the same `seats.json`, as long as nobody moved the camera. If it prints **WARNING**, the clip is too dark, too bright, covered,
or has too plain a wall or seat: fix that, delete the clip and film it again. Never put a person's name in the clip name.

### Filming a whole day
This walks you through the 11 clips of one setup from the filming guide (`docs/FILMING.md`). In the last 2, a jacket or bag
hides the belt. It tells you what to do, and you can film a clip again or stop and carry on later:
```bash
.venv/bin/python scripts/film_day.py film --day 1 --setup 1
```
Change people, clothes or light, then use `--setup 2`, and so on. Day 1 is for training, day 2 for checking and day 3 for the
final test. They must be three different dates, and it refuses to mix them. It keeps the seat map with each setup.

Before the first clip it looks through the camera once. It prints which camera it films and when the seats were drawn, and
it refuses to start when the seats do not fit that camera's picture. If you set the camera or the chairs up again since the
seats were drawn, draw them again first (Step 2): pictures cut with old seat boxes are wasted.

At the start of a new setup it asks who sits there. Press Enter when both chairs have a rider. In setups 06 and 07 of the
filming guide one chair stays empty: answer 1 or 2 there. Still move the bar and the belt of the empty chair for every clip.
Without that answer the clip check in Step 4 calls the empty chair a mistake. Wrong answer? Run the same command with
`--empty 1`, `--empty 2` or `--empty 0` (nobody missing).

**Why the 2 covered clips:** the AI must also see laps where nobody can see the belt or the bar. Without such pictures
nobody knows what it says then, and Cam's belt gate (pull requests 35 to 38) gives a model no threshold when the test day
has none. Bring a jacket or hoodie and a bag to every filming day.

After the phone clip and the no-phone clip it looks for the hands, which takes a few seconds, and says in how many pictures
it found them for each seat. If it prints **WARNING**, press `r` and film the clip again with head, shoulders and both hands
in the picture. The phone model learns only from pictures of hands, and at the import it is too late: everybody has gone home.

Ryan then imports the whole day with the right labels filled in, on the computer that has the clips:
```bash
.venv/bin/python scripts/film_day.py import --day 1
```
It skips a clip when the `..._seats.json` file of its setup is not next to it, and says so. If `film_day.py` filmed that
setup, copy the file from the shared folder. If the clip was filmed on its own with `record.py`, or with a phone (its seat map
was drawn by hand and has no date), import it by hand (`docs/OWN_FOOTAGE.md`).
Those labels are only suggestions. A person must still confirm every picture in the label tool, once for the bar and once for
the belt. At the end it says how many hand pictures the phone model gets, and warns when a phone clip gave none: film that
one again. It takes one picture every 4 seconds, about 1,100 per full day (10 setups, 2 seats). If Cam needs more, run it again
with `--every 1`: it adds pictures (about 4,400 per day) and keeps the labels you already confirmed. The new pictures come from
every clip that is still in the folder, so a clip of somebody who took back their consent must be deleted first (below).

**Day 3:** it takes one picture every 2 seconds by itself (add `--every 1` for more). Aim for 200 confirmed pictures with a
hidden belt: below 200, one wrong answer fails the belt gate. One picture every 4 seconds gives 200 at most.

**When somebody takes back their consent:** Ryan tells you the days and setups, never the name. The same day:
1. Wait until Ryan says the clips are out of the lists. Then delete every file of those setups in `data/footage/` on your laptop
   (their names begin with, for example, `day1_setup03_`).
2. You do not know who it is, so do this every time: run `scripts/delete_pictures.py`, delete `backup.mp4` and
   `backup.part.mp4` in `data/footage/`, and record a new backup clip later. Then empty the trash.
3. For day 1 or 2: stop using the models that were trained with these pictures. Cam sends new ones.
4. Write "deleted" to Ryan. Then review and merge Ryan's pull request with the new lists: Cam waits for it.

### Step 3. The people jobs
- Make a private shared folder for videos, consent forms and model files.
- Pick three filming days, and who brings the chairs, bars, belts and tripod.
- Be there on all three days with your laptop and the webcam: the clips are filmed with them.

### Step 4. When Cam sends models
1. Put the model files in the `models/` folder. Never commit them.
2. Run `scripts/run_bench.sh`. It lists each model as ready, missing, or there but not loading. On the screen,
   "No model yet" turns into readings.
3. Check the models on the clips of filming day 2. Copy the clips and their `..._seats.json` files from the shared folder
   into `data/footage/` (git ignores it), then:
```bash
.venv/bin/python scripts/check_clips.py --day 2
```
   It plays every clip through the demo's own AI and compares the screen's words with the clip's name. "bar-halfway_belt-on"
   already says what is true, so nobody has to label anything. You get a table (for example "Bar halfway: right in 14 of 20")
   and a list of **DANGEROUS MISTAKES**, with the clip and the second where each one starts. Watch those clips on the demo
   screen, for example `scripts/run_bench.sh --clip day2_setup01_bar-halfway_belt-on`. It plays the clip again and again with
   the seats it was filmed with, and the screen says RECORDED CLIP. Then send Cam the table and the list. The check needs no
   webcam and no running demo. One setup (11 clips of 20 seconds) takes about 10 minutes. It says how long is left, and
   Ctrl+C keeps what it has so far. `--setup 1` checks one setup only. Add `--better-phones` if the demo runs with it.
   At the end it compares the models with your goals (task 8) and with the models before. A MET needs clips of all 10 setups,
   so check the whole day (about 100 minutes the first time). The laptop stays awake for it: plug it in and leave the lid open.
   Send Cam that table too.
   **The next rounds are faster:** it keeps what the ready-made parts saw (people, phones and hands), because Cam's new models do
   not change that. After an update of the app, one round is slow again.
   **Day 3 only once,** when Cam says that task 12 is finished: the three final files are in your `models/` folder, and if one
   passed its gate, Cam's pull request for it is merged and you pulled it. Before that, the app still uses other limits than at
   the demo. The last lines say in how many checks the screen was right, and in how many it was dangerous (it looked fine while
   it was not, even if only for a moment). You may tell other people that line, always the whole line. If it lists something
   under **NOT CHECKED** (a model that did not load, clips that are missing), get that right first, or say it too.
4. Keep the demo running and rehearse it from a second Terminal window (if the demo runs on another port, add `--port`
   and its number):
```bash
.venv/bin/python scripts/rehearse.py
```
   It tells you when to move the bar and belt, lay a jacket over your lap, hold up a phone and cover the camera, twice. Have a
   jacket for each seat ready. Then it lists rows 2 to 9 of
   the demo script (`docs/DEMO_SCRIPT.md`) with a verdict each. Only **SHOW IT** means ready. Every other verdict says why
   not: **DO NOT SHOW**, **ONE MORE ROUND**, **NO MODEL YET**, **TOO FEW PICTURES**, **PROVES NOTHING** or **NOT REHEARSED**.
   It judges the same words the screen shows.
   Send Cam and Ryan the lines under **DANGEROUS MISTAKES** (there it looked fine while it was not), with the "Model files"
   line. That line names the files in your `models/` folder at that moment. The app reads them when it starts, so after you
   replace a model, restart `scripts/run_bench.sh` and rehearse again.
   A row is also not ready while its seat says "No person detected" with somebody sitting there, or "Bar looks down and
   locked": these chairs have no lock.
   Alone? Add `--seat C1-R1-S1 --auto --wait 10`: it needs no Enter and beeps, and a Mac says each step aloud. It then
   judges that seat only, and says so.
   Without Cam's models it still checks the person, phone and cover rows.
   It saves numbers only, no pictures. It is a rehearsal, not an accuracy score.
5. On demo day, after a last rehearsal in the room itself:
```bash
.venv/bin/python scripts/demo_day.py
```
   It says in one screen which rows to show, which to leave out, and what is still to do. It compares the demo with the one
   you rehearsed. If a model, the seat map, the camera or the app has changed since, it says which, and asks you to rehearse
   again. It also looks for the backup clip and for free disk space. It changes nothing, so run it as often as you like.

## If something goes wrong

| You see | Do this |
|---|---|
| "Could not get a picture from camera 0" (or another number) | Follow the steps it prints, or add `--camera 1` (or `--camera 0`) |
| "Port 8000 is busy" | Close the other copy, or add the `--port` number it suggests |
| "the seat map was drawn on a ... picture" | The camera changed. Run with `--reset-seats`, then draw again |
| "two seats cover the same place" | Both boxes are on one chair. Do Step 2 again and draw one box around each chair |
| "The computer's disk is full", or a warning about disk space at the start | Free up some space, 5 GB or more. The checks come back by themselves. Pictures of old demos: stop the demo, then `python3 scripts/delete_pictures.py` |
| The picture is from the wrong camera (the laptop's own, or your iPhone) | Stop, and start the demo with `--camera 1` (then 2). The next starts and the filming tools use that camera too, until you give another number. Draw the seats again |
| Filming says "you are filming camera 0, but the demo last used camera 1" | You gave `--camera` yourself. Leave it out to film the demo's camera |
| "No live readings. Waiting for the camera" | Plug the webcam back in. It comes back by itself in a few seconds. If it does not, look at Terminal: see the next two rows |
| Terminal: "webcam 0 was lost ..." or "webcam 0 did not open ... Trying again every 2 s." | It tries again by itself, and Terminal says "webcam 0 is back" when it works. If it stays, close other apps that use the camera (Zoom, FaceTime, Photo Booth), then press Ctrl+C and start again |
| Terminal: "the webcam keeps sending the same picture" | The camera sends one still picture: it is paused or frozen. Check the camera itself (wake it, or unplug it and plug it in), or use another camera with `--camera 1` |
| Terminal: "its picture is too slow for this demo" | Give the camera more light, close heavy apps, plug it straight into the computer (no hub), or use another one with `--camera 1`. A phone as webcam needs its cable. Until then the screen says "Camera fault" |
| A yellow line on the picture: "The webcam was lost and came back" | Look at the picture. Is it the right camera (a Mac can switch to the built-in one), and does it still point at the seats? Then click Begin checks. The line goes away |
| The webcam fails on demo day | Press Ctrl+C and run `scripts/run_bench.sh --clip backup`. Film that clip beforehand (`docs/DEMO_SCRIPT.md`) |
| "Paused. Press Play in Demo controls." | Someone pressed Pause. Open Demo controls and press Play |
| "IS THERE BUT DID NOT LOAD" in Terminal, or "Model file did not load" or "phone model did not load" on the screen | Get the latest `main`. If it stays, send Cam the Terminal line and ask for that model again |
| "Phone seen near the seats" | The app saw a phone, but outside both seat areas. Hold it in front of you. If it stays, do Step 2 again and make the seat boxes larger |
| "Phone seen a moment ago" | The app saw a phone and lost sight of it, which happens often while it is still in the hand. It stays for up to a few seconds: the slower the computer, the longer. Hold the phone still, with the screen to the camera |
| "Maybe a phone" | Cam's phone model thinks it sees one, but is not sure enough for the app to count it (a new model needs 90%). With a phone in the hand: hold it higher and closer, with more light. Without one: a false alarm, tell Cam |
| "No phone detected" with "only the general detector is looking" | There is no trained phone model, or its file did not load (Terminal says which). Many real phones are missed until Cam's model is in |
| "No phone detected" with "hands not seen" or "not all hands seen" | A hand is hidden, for example behind the bar or under a jacket, so Cam's phone model could not look at it. It also counts everybody else with a hand in this seat, like a helper or the rider next to it. Show both hands, or let the helper step back |
| "Not sure" with "score is below this model's limit" | A tested model was not sure enough to call the bar down or the belt buckled. That is the model's own limit working, not a fault |
| "Not sure" with "the model is less than half sure" | The model leans towards "down" or "buckled", but gives it less than 50%. The screen does not say something reassuring on such a weak guess. If it happens often, tell Cam |
| "Not sure" with "the app did not say what it decided" | The page and the app are not the same version. Press Ctrl+C, start the app again and reload the page |
| "camera looks covered, or the wall behind is too plain" and nothing covers it | A smooth wall looks like a covered lens to the app. Hang something patterned behind the chairs (a blanket, posters), or move the camera closer. Do this **before** drawing the seats and filming |
| "seat blocked from view" with nothing in the way | The seat area itself looks too smooth. Put something patterned on or behind that seat |
| "picture too dark or too bright" | Change the light |
| "Can't check" and "hand check paused: this computer is too slow" | Nobody looks at the hands now. Close other apps, and run without `--better-phones` |
| "Rider standing" about somebody who sits | Known, seen in the simulator: from the front, sitting looks like standing. It needs real people to fix it: see "What the simulator found" in [SIMULATION.md](../SIMULATION.md) |
| "FAULT, Camera fault" right after starting with `--better-phones` | Check that the camera is plugged in. If it is, this computer is too slow for the larger detector: run without it |
| "FAULT, Camera fault" while the picture still moves | The app gets too few pictures. It needs clearly more than 5 a second and no stop of over half a second. Add light (a webcam can slow down in a dim room), close other heavy apps (a video call, a game), and run without `--better-phones` |

The small grey "score 0.98" beside a reading is the model's raw score. It is not a chance of being right, so do not
read it as "98% sure". "Bar up" and "Bar halfway" show the two scores added together, as the app itself counts them.

No camera nearby? `scripts/run_bench.sh --sample synthetic_station` plays a sample clip. With the clip, both seats say
"No person detected", and every 8 seconds every line says "Can't see" for about 2 seconds. That is the clip, which has a
dark stretch. It means the app runs.

## Pictures the demo keeps
While it runs, the demo saves small pictures of what the camera saw on your computer, in `data/ctd.sqlite3`. The heads of
the people it finds are blurred. A person it misses is not blurred. A clip that somebody uploads in Demo controls is kept
too, in `data/uploads`, and is not blurred at all.

**Ask everyone who sits in the demo first.** They are shown live on a screen, and these pictures are kept until you delete
them. The consent form of the filming days promises the opposite ("not shown in public"), so it does not cover the demo
until Ryan has added a line for it.

When you stop the demo, Terminal says how many pictures and uploaded clips there are. To delete them all, together with the
event log:
```bash
python3 scripts/delete_pictures.py
```
(Windows: `python scripts\delete_pictures.py`.) It shows what it found and asks first. While a copy of the app still runs,
also the backup simulator, it deletes nothing and says so: that copy would keep the pictures. Do not delete
`data/ctd.sqlite3` by hand: a copy that still runs keeps the pictures then, and nothing can notice it.

The clip checker keeps body points of our filmed people in `data/bench/seen/`: numbers, no pictures. When somebody takes back
their consent and you delete their clips from `data/footage/`, the next run of `check_clips.py`, for any day, deletes their body points too.

**Keep the project folder out of Desktop and Documents.** A Mac can copy those two to iCloud by itself (System Settings >
your name > iCloud > Drive > Desktop & Documents Folders), and the pictures and our clips would go along. Your home folder
is fine.

## Merging (every pull request)

Paste this into your agent with the link:

> I'm Joseph. Review this pull request before I merge it: <link>. Explain it in simple English. Check that it only touches
> that person's files, that the tests really test the change, that no safety limit was lowered, and that no videos, photos,
> names or model files are in it. Tell me "merge" or "do not merge", and why.

Then, on GitHub: both checks green, **Create a merge commit** (not squash). Afterwards tell the others:
`git fetch origin && git merge origin/main`. Cam approves your pull requests, because GitHub does not let you approve your own.

## Later

After real footage and models: tune the screen with what you learn, then the Figma redesign.
Not now: gates, train position.
