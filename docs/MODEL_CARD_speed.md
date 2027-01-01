# Model card: speed and bad pictures (all three crop models)

**Speed: on this laptop, busy with other programs, the three models take 9 to 14 ms for two seats typically, and 1 of 54,675 rounds missed the 50 ms
target (52.8 ms).** On a calmer day (2026-12-24) it was 8 to 11 ms typically and 33 ms at the slowest. That is the cost of our models only, not
of the whole live screen.
**Bad pictures: the phone model is the weak one, and it already misses many phones in normal ones.** Of 124 real phones the
app adds, from this model, **no phone for 55 before anything is spoiled**, because it needs the model to be 0.9 sure. In very dark pictures it
adds none for all 124, and for 120 of them the model is confident there is no phone. It has no way to say "I cannot tell".
The lap-bar model mostly falls back to "not visible".
Nothing was changed because of these results: no model, threshold or gate.

| Model | File | SHA-256 (start) |
|---|---|---|
| Lap bar (shipped) | `models/restraint_classifier.onnx` | `da1457ee` |
| Phone (shipped) | `models/phone_classifier.onnx` | `ad3295d5` |
| Belt (**trial**, drawn pictures only, not shipped) | `data/runs/t3_b2/belt_classifier.onnx` | `e38702df` |

## Speed
Computer: **LENOVO 83UL**, Intel Core Ultra 7 355, 8 logical processors, no graphics card used, plugged in, Windows 11,
onnxruntime 1.32.0, one thread per model (as in the app). Measured with `training/eval/bench_models.py` on 2026-12-29.
**Other programs were running on the laptop**, tests and other work: they used 37 to 70 % of the processor, depending on the run
(`other_programs_cpu_percent` in the reports). So this is a busy computer, not the best it can do.

Time in milliseconds for **two seats** (2 lap-bar + 2 belt + 2 phone answers, with cutting out, resizing and the app's decision):

| Run | Rounds | Typical (median) | 95 % within | 99 % within | Slowest | Rounds of 50 ms or more |
|---|---|---|---|---|---|---|
| Back to back, 3 fresh starts of 60 s | 10,593 | 13.7 | 16.5 | 23.2 | 37.5 | 0 |
| **10 rounds a second, like the app**, 3 fresh starts of 60 s | 1,789 | **12.9** | 15.4 | 16.7 | **28.9** | 0 |
| One 10-minute run without a pause | 42,293 | 9.4 | 15.5 | 22.6 | **52.8** | **1** |

Time in milliseconds for **one crop**:

| Model | Typical / slowest, back to back (21,186 crops) | Typical / slowest, 10 rounds a second (3,578 crops) | Typical / slowest, 10-minute run (84,586 crops) | Model alone without preparing the crop: typical / slowest in any run |
|---|---|---|---|---|
| Lap bar | 2.5 / 18.1 | 2.4 / 8.6 | 1.7 / 24.1 | 0.9 to 1.4 / 17.1 |
| Belt (trial) | 2.5 / 24.6 | 2.4 / 7.8 | 1.7 / 23.6 | 0.9 to 1.4 / 22.2 |
| Phone | 2.0 / 18.6 | 1.9 / 8.5 | 1.3 / **26.7** | 0.8 to 1.4 / 16.4 |

The earlier runs of 2026-12-24, two seats, with the same three model files (their reports are kept too, but they are older than the last fix of the script):

| Run | Rounds | Typical (median) | 95 % within | 99 % within | Slowest | Rounds of 50 ms or more | Other programs |
|---|---|---|---|---|---|---|---|
| Back to back | 15,941 | 7.9 | 14.2 | 15.4 | 26.0 | 0 | 10 to 49 % |
| 10 rounds a second | 1,791 | 11.0 | 18.8 | 25.8 | 31.0 | 0 | 5 to 43 % |
| 10 minutes | 57,327 | 7.6 | 12.3 | 15.1 | 32.9 | 0 | 13 % |

* **Use the "10 rounds a second" row for planning, and expect 9 to 15 ms.** The three starts had medians of 11.5, 13.0 and 13.7 ms; on
  2026-12-24 they were 9.1, 11.0 and 15.0. All starts are in the totals.
* **The one round of 52.8 ms counts.** We do not know why it was slow. A busy computer can sometimes need more than 50 ms for our models alone.
* What other programs do matters, but not in a simple way: in the new runs at 10 rounds a second the quietest start was the
  fastest, in the old ones it was the slowest. A quiet computer was not measured again.
* Every round counts, also the first (9 to 15 ms). Loading all three models once took 0.4 to 0.6 seconds.
* The 10-minute run got faster after about 4 minutes (from 13 to 14 ms down to 9 ms), so there is no sign of a slowdown from heat.
* Crops are the largest possible (each seat half of the 960 x 540 picture, wrist crops of 243 x 243) and filled with noise.
* **Not included:** person detector, body pose, tracking, reading and drawing the video. They share the same processor, so
  the models may be slower beside them. This was not measured. Neither were battery power or any other computer.

## Bad pictures
`training/eval/stress_models.py` spoils every usable **val** picture (never test) in 8 ways at 5 strengths and reads it through the
app's own classes. "Confident" is 0.9 or more, the lowest value at which a gated model may ever certify. The tables show the
**model's own answers**. The app itself reported no CLOSED, LOCKED or BUCKLED at all, because no model has passed its gate:
that is the gate working, not proof that the models are right.

| Set | Pictures | Labels |
|---|---|---|
| Phone, real | 1,343 (124 phone from 104 photo groups, 1,219 no phone; 592 groups in all) | from Open Images boxes, not checked by our team |
| Lap bar, real | 233 (**only 3 open, all cut from one photo**, 10 closed, 220 no bar visible; 181 groups) | AI-assisted, not checked by a person |
| Lap bar, drawn | 1,000 (325 open or partial, 384 closed or locked, 291 not visible) | drawn by our program |
| Belt, drawn | 450 (46 unbuckled, 31 buckled, 373 not visible) | drawn by our program. **No real belt pictures exist yet** |

Drawn pictures show how the code behaves, not how well a model works on a real ride.

**Left out:** 71 of the 304 real lap-bar val pictures (28 labelled "unsure", 43 without a label) and 8 phone val pictures
marked "excluded". The "unsure" ones are probably the hard ones, so the lap-bar results may look better than they should.
**Not tested:** real belt pictures and drawn phone pictures, because there are none.

**These val pictures are not new to the models.** The phone model was picked and its confidence adjusted on the same 1,343
pictures, and the 0.9 limit was chosen there too. The trial belt model was picked and adjusted on the same 450 drawn ones.
The lap-bar model used an earlier val set of 92 real pictures, plus drawn ones. So new pictures may give worse results.

### Where the models are confidently wrong
**Phone: missed real phones, of 124.** Each cell has three counts: **the app adds no phone** / the model says "no phone" / it is
0.9 or more sure of that. The first is what matters on the screen: a phone the model is not sure about is missed too.
This is the phone model alone. The app's general object detector may still find some of these phones; that was not tested here.
**Before spoiling: 55 / 23 / 8.**

| Way | Level 1 | 2 | 3 | 4 | 5 | What level 1 to 5 means |
|---|---|---|---|---|---|---|
| Dark and grainy | **56** / 24 / 10 | **62** / 31 / 17 | **74** / 41 / 21 | **112** / 82 / 54 | **124** / 124 / 120 | 50, 30, 20, 10, 5 % of the light |
| Low contrast | **56** / 21 / 9 | **60** / 26 / 11 | **70** / 34 / 12 | **95** / 66 / 41 | **124** / 122 / 115 | 60, 40, 25, 12, 5 % of the contrast |
| Glare | **56** / 22 / 9 | **58** / 29 / 12 | **76** / 42 / 17 | **92** / 72 / 45 | **116** / 100 / 88 | a small spot up to most of the picture |
| Motion blur | **55** / 26 / 10 | **62** / 26 / 17 | **89** / 45 / 19 | **103** / 71 / 37 | **120** / 106 / 73 | 5, 9, 15, 23, 35 pixels at 128 pixels wide |
| Tiny | **80** / 33 / 13 | **81** / 42 / 16 | **111** / 71 / 24 | **120** / 86 / 30 | **124** / 114 / 56 | long side 48, 32, 20, 12, 6 pixels |
| Out of focus | **53** / 22 / 7 | **55** / 25 / 6 | **56** / 27 / 8 | **80** / 38 / 18 | **101** / 72 / 45 | radius 1, 2, 4, 6, 9 pixels at 128 pixels wide |
| Strong JPEG | **56** / 23 / 9 | **58** / 27 / 11 | **58** / 27 / 12 | **59** / 34 / 10 | **80** / 35 / 15 | quality 50, 30, 15, 8, 3 |

At the strongest levels a person might not see the phone either. The mistake is that the model still sounds sure. It also saw a
phone that was not there, confidently, in 22 of 1,219 pictures before spoiling and in at most 24 after.

**Phone, empty pictures:** "no phone" at 0.95 or more for black, white, grey, plain colours, stripes and noise (14 of the 15
pictures it accepted; the other, 2 x 2 pixels, gave "phone" at 0.62). So **silence from the phone model never means "no phone"**.
In the app this model can only add a phone warning. It cannot remove one.

**Lap bar, real:** an open bar was called closed, confidently, at five settings: dark levels 1 and 2 (1 of 3 each), low contrast
levels 1 and 2 (1 of 3 each) and motion blur level 1 (**2 of 3**). With 20 % of the picture covered it was 1 of 3 again. Before
spoiling it already called 2 of the 3 closed, but less surely. All three are cut from one photo, so this is evidence from **one** open bar, and says nothing about a rate. It also called a
hidden bar closed, confidently, in 1 of 220 pictures at each of six settings: motion blur 4, out of focus 3, 4 and 5,
covered 1 and glare 3.

**Lap bar, drawn** (these numbers can no longer be made again, see the end of this card)**:** open or partial called closed, confidently, in 2 of 325 before spoiling and at most 8 of 325 after (motion
blur level 4). Counting unsure answers too, it was 30 before and at most 70 after (motion blur level 4), 68 in strong
glare. A hidden bar was called closed, confidently, in 5 of 291 before and at most 9 after. Mistakes in the safer direction (a bar
called open or partial when it was not), confidently: 15 of 675 before and at most 28 after (tiny, level 4). On the real pictures
that was at most 1 of 230.

**Belt, drawn (trial model):** never confidently wrong about an unbuckled belt (0 of 46 at every setting), but only because it is
almost never sure of anything. Without the 0.9 limit it called 13 of 46 unbuckled belts buckled before spoiling, and at most
15 after. It called a hidden belt buckled, confidently, in 1 or 2 of 373 at five settings.

**Lap bar and belt, empty pictures:** never confidently wrong. The lap-bar model said "not visible" for all 15 pictures it
accepted. The belt model did for 14; for stripes it guessed "buckled" at 0.44. All three models refused pictures
with a side of 1 pixel or none ("unknown"), and nothing crashed, also at 4000 x 4000.

### Half covered
A plain block covers 20 to 60 % of the picture. It may hide the bar, buckle or phone, and nobody re-labelled the pictures, so
the old answer is not scored as right or wrong. At 50 % covered:
* Lap bar, drawn: 677 of 1,000 "not visible"; 0 of 325 open bars confidently called closed (30 less surely). In 69 of 1,000 it
  confidently kept its old answer, which may or may not still be visible.
* Lap bar, real: 225 of 233 "not visible"; 0 confidently wrong. One of the 3 open bars was called closed, less surely.
* Belt, drawn: 372 of 450 "not visible"; 0 confidently wrong.
* Phone: 10 confident false alarms in 1,219. The 124 phone pictures cannot be scored, because the cover may hide the phone. That does
  **not** mean nothing was missed: the app adds no phone for 98 of them, and the model is confident there is none for 35. With only
  20 % covered it is 67 and 13.

## How to read this
* The spoiled pictures are made by a program. Real darkness, rain or a dirty lens can look different.
* Many levels go beyond what training showed the models: `beyond_training` in the report marks them (roughly, from the training
  code). Mild JPEG, blur, small sizes (down to about 32 pixels; 20 or less almost never) and low contrast were part of training.
* All 40 ways and levels, also the harmless ones, are in `training/eval/reports/stress_t7_2.json`; times are in `bench_t15_*.json` (new) and `bench_t7_*.json` (2026-12-24).
* Pictures of one group look alike, so the counts say less than the same number of separate pictures.

Neither script replaces an earlier report, so choose a new name each time. Run it again (first line with the app's Python, second with the training one):
```bash
python training/eval/bench_models.py --belt data/runs/t3_b2/belt_classifier.onnx --name my_laptop --pace-ms 100
python training/eval/stress_models.py --belt data/runs/t3_b2/belt_classifier.onnx --name my_check --synth-belt data/synth/belt/t3_b1
```
**The "Lap bar, drawn" numbers cannot be made again for the shipped model.** They stand in `stress_t7_2.json`, which an earlier version
of the script wrote. The script now stops when `--synth-restraint` is given for this model ("what that one kept apart is not
known"). The model was trained in three steps, each going on from the one before, and the older training summaries do not hold the
file hash (`init_sha256`) of the step before. So nobody can prove that the 1,000 drawn pictures were new to all three steps, and
those numbers may look better than they should. Without `--synth-restraint` everything else is tested, and the report lists
"restraint, drawn" as not tested. A lap-bar model that is trained again with today's trainers has no such gap.
