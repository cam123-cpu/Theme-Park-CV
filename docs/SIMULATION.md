# The simulator: our whole demo without a camera

`sim/` draws two people on two chairs in 3D, with a lap bar, a seatbelt, a phone and a jacket, and films them exactly as
[FILMING.md](FILMING.md) asks Ryan to: three days, 11 clips per setup, the official file names. Everything after that is the
**real** chain: Ryan's import, the data check, Cam's trainers, the test day, and the demo app.

**What it proves:** the chain works from the first clip to the live screen, before anybody films.
**What it does not prove:** how well the AI reads real people and a real bar. Simulated people are smooth and simple. Only real
footage can answer that. Never tell anybody a number from this page without the word "simulated".

Every picture says SIMULATION in the corner. Labels are true because the program knows what it drew, and it checks for every
picture, pixel by pixel, that the buckle, bar and phone are really in view and that a covered belt is really hidden.

## Run it
**Only in a copy of the project** (the import writes into the same lists as real footage). About an hour and a half on four processors.

```bash
git clone https://github.com/cam123-cpu/Theme-Park-CV.git sim-practice
```
```bash
cd sim-practice && scripts/setup.sh && echo "practice copy" > SIMULATION_ONLY.txt
```
```bash
.venv/bin/python -m sim.film --out data/footage
```
```bash
.venv/bin/python scripts/film_day.py import --day 1
```
The same for `--day 2` and `--day 3`. Then the program confirms its own labels. It refuses without `SIMULATION_ONLY.txt`, because
real pictures need a person:
```bash
.venv/bin/python -m sim.label --project .
```
Train as in Cam's list (`training/data/check_data.py`, then `training/train/train_all.py`). Put the three models into the
`models/` folder **of this copy only**. Then make the demo clip, check it, and watch it live:
```bash
.venv/bin/python -m sim.story --out data/footage/sim_demo.mp4
```
```bash
.venv/bin/python -m sim.check data/footage/sim_demo.mp4
```
```bash
scripts/run_bench.sh --clip sim_demo
```
Check that it counts people right (about a minute):
```bash
.venv/bin/python -m sim.people
```
`sim_demo` plays rows 2 to 9 of the demo script in 70 seconds, with people, a room and a camera place that are in no other clip.

## Results (2027-01-01, simulated pictures only)
Trained with Cam's own trainers in 15 minutes on four processors, with shorter rounds than his recipe (1,500 drawn pictures per
set instead of 20,000). Day 1 trains (12 setups), day 2 chooses the model (5), day 3 is the final test, scored once (6). Every
day has another room, camera place and other people, but the same mock seat.

| Simulated day 3 | Right | Dangerous mistakes at the app's limit |
|---|---|---|
| Lap bar | 1,050 of 1,056 | 0 of 528 open, halfway or hidden bars called closed |
| Belt | 1,051 of 1,056 | 0 of 528 open or hidden belts called buckled |
| Phone | 1,017 of 1,025 | 25 of 144 phones missed (5 by the model's best guess) |

Without the simulated filming day, on Cam's drawn pictures alone, the bar model got 56% of day 2 right; with it, 99.8%. So
**filming our own seat matters more than anything else**.

The demo clip through the real app: 66 of 72 readings were steady enough to show (right in at least 90% of the pictures) and none
was dangerous. Person and bar were right in all 1,130 pictures, the belt in 1,084, the phone in 1,093.

**Counting people:** 630 of 630 chairs right, with three pairs of people who get on and off. A jacket on an empty chair was not
counted as a person.

## What the simulator found in the app
1. **Fixed:** on a slow computer the app stops looking at the hands, and the seat still said "No phone detected" while somebody
   held one up. It now says "Can't check".
2. **Open, check it on filming day 1:** the list on the right says "Rider standing" about people who sit. Seen from the front, the
   thighs of a sitting person look vertical. It happened with 24 of 24 simulated people. It is a safety rule, so the new limit
   must come from real people, sitting and standing, not from a guess. Film somebody standing in front of each chair too.
3. **Open:** the general phone detector sometimes takes a dark buckle on the lap for a phone ("Phone seen a moment ago"). That is a
   false alarm, never a missed one.
