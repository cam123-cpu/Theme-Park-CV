# Joseph: live demo app and merging

**Your goal:** point a webcam at two chairs and see, per seat, what the AI thinks about the lap bar, belt and phone.

**Your files:** the app, screen, config and scripts. Not `training/`, and not Cam's five files in `backend/app/vision/`.

## First steps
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
git switch -c joseph/work origin/main
```
(Windows: type `python` instead of `python3`.) If your agent makes its own branch, tell it to use a name starting with `joseph/`.

Then paste this to your agent:

> Read AGENTS.md, docs/team/JOSEPH.md and docs/team/CONTRACTS.md. I am Joseph. Run scripts/setup.sh (Windows:
> scripts\setup.ps1), run the tests, then start task 1. Do one task at a time and explain each change to me in plain English.

## Tasks, in order

**1. Two-chair camera works.** Run the app with `config/rides/webcam_bench.yaml` on your own computer (a cloud session has
no webcam). Fix what blocks it. Webcam access is off by default; keep it opt-in.
*Done when:* the live picture shows both seats and says a seat has a person when someone sits down.

**2. Pose installed.** The phone model only runs on wrist crops, and wrists need MediaPipe pose. Follow "Model setup" in the
README, then make it an opt-in flag of the setup scripts. On Linux it also needs `apt-get install libegl1 libgles2`.
*Done when:* `/api/health` shows `"pose_available": true`.

**3. Bench screen.** Add a "Bench demo" view for video mode. For each seat show the lap bar, belt and phone readings with
their scores, from contract 4. Show "no model yet" when a key is missing. A fixed banner says
**BENCH DEMO: UNVALIDATED MODEL, NOT A SAFETY DECISION**.
*Done when:* tests with made-up `restraint_probs` and `belt_probs` show the right text, and a test proves these scores
cannot change the station decision. You do not need Cam's models for this.

**4. Seat map import.** Load `seats.json` from Ryan's seat mapper into a two-seat ride config with one command.
*Done when:* a new camera position is running without editing YAML by hand.

**5. Phone alert.** A phone in a hand shows on the bench screen for the right seat, and clears when it is gone.
*Done when:* it works on webcam, and a test covers it using fake detections.

**6. Rehearsal script.** Rewrite `docs/DEMO_SCRIPT.md` for the bench: bar up, bar down, belt off, belt on, phone out, camera
covered (must go to UNKNOWN or FAULT, never "fine").

## Also yours: merging
Review each pull request before merging: checks green, only that person's files, tests explained. Use **Create a merge
commit**, not squash, so teammates' branches stay easy to update. After merging, tell the others to run
`git fetch origin && git merge origin/main`.

**Not now:** the Figma redesign (after the demo works), gates, train position.
