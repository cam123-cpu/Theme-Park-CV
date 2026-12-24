# Ryan: data

**Your goal:** the day we film, video goes in and clean, labelled images come out for lap bar, belt and phone.

**Your files:** `training/data/`, `training/label_tool/`, `backend/tests/training/`, `data/`, `sample_data/`,
`docs/FILMING.md`, `docs/OWN_FOOTAGE.md` and the other data docs.

## First steps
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
git switch -c ryan/work origin/main
```
(Windows: type `python` instead of `python3`.) If your agent makes its own branch, tell it to use a name starting with `ryan/`.

Then paste this to your agent:

> Read AGENTS.md, docs/team/RYAN.md, docs/team/CONTRACTS.md and docs/OWN_FOOTAGE.md. I am Ryan. Run scripts/setup.sh
> (Windows: scripts\setup.ps1), run the tests, then start task 1. Do one task at a time and explain each change to me in
> plain English.

## Build the mock seat (you, by hand; start on day 1)

Your agent cannot do this part. Do it alongside the numbered tasks and have it ready by **day 6**. Filming starts on day 7.

- **Seats:** two high-backed chairs side by side, fixed to a board so they cannot shift.
- **Lap bar:** one per seat, light PVC pipe with foam padding, hinged. It must hold in three positions: up, halfway, down.
  Pick a colour that stands out from the seats and most clothes.
- **Seatbelt:** one per seat, with a buckle that is easy to see buckled and unbuckled.
- **Safety:** never lock anyone in. The rider must always be able to push the bar up with one hand and unbuckle alone.
- **Camera:** fixed tripod, high and in front, angled down. Both seats, bars and buckles stay in view in every position.

*Done when:* a test clip of about 1 minute (bar up, halfway, down; belt off, on) is on the private drive, and Joseph agrees
every state is easy to see. Adults only, with signed consent.

## Tasks, in order

There is no real footage yet. Test with `sample_data/synthetic_station.mp4` and short made-up clips in a temporary folder.
**Never add test records to the real manifests.**

**1. Belt import.** `import_footage.py` handles lap bars only. Let one import also write `belt_manifest.jsonl` from the same seat
crops, with its own suggestion option (`--belt-state`). Labels: contract 1.
*Done when:* tests show the right crops, the one-day-one-split rule across both manifests, and that suggestions are not
trainable until a person confirms them.

**2. Label tool for belts.** Add the `belt` task to `training/label_tool/`, with number keys like the others.
*Done when:* you can label 50 crops by keyboard and re-importing keeps your labels.

**3. Phone import.** Cut wrist crops from our own footage exactly as the live app does (`wrist_crop_regions` with MediaPipe
pose; see `extract_clips.py` for a working example) into `phone_manifest.jsonl`.
*Done when:* tests cover it with a fake pose, and own footage keeps its chosen split.

**4. Data check.** `training/data/check_data.py` prints, per task: images per label and split, how many a person confirmed, days
and setups per split, and a clear **READY** or **NOT READY, because ...**. Ready needs train, val and test days, and for the
test day at least 200 confirmed OPEN/PARTIAL, 200 confirmed UNBUCKLED, and 200 confirmed wrist crops with 50 phones.
*Done when:* tests cover ready, not ready and a day in two splits.

**5. Filming kit.** Write `docs/FILMING.md`: a one-page shot list for the mock seat. Three separate days, 10 setups per day, 20
seconds per state. States: bar up, halfway, down; belt off, on; phone in hand, no phone. Include a camera position
drawing, a consent form template with no real names in it, and a rule that the rider can always lift the bar.
*Done when:* someone who has never seen the project could film from it.

**6. When we film:** import every clip, label it, get `check_data.py` to READY and tell Cam. Only you edit the manifests.
Videos and consent forms go on the private drive, never in this public repo.
