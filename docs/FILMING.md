# Filming guide

Print this page and hold it while filming. Everything is decided here, so nobody has to decide on the day.
We film **3 separate days**, **10 setups per day**, **11 clips per setup**, **20 seconds per clip**.
The consent form at the end is printed separately, one per person.

## Before anyone sits down

- [ ] **Adults only.** Everyone in the picture is 18 or older, also people walking past in the background.
- [ ] Every person in the picture has **signed the consent form**. No form, no filming. If someone under 18 or without a
      form ends up in a clip, do not use that clip and tell Joseph.
- [ ] **Safety:** nobody is ever locked in. The rider can push the bar up with one hand and unbuckle alone. Anyone can stop
      at any time, no reason needed.
- [ ] Chairs and tripod sit on their **tape marks**. The seat is the same one as on every other filming day.
- [ ] **No plain wall behind the chairs.** The app can mistake a plain wall for a covered camera. Hang a patterned
      blanket or posters behind the chairs **before** drawing the seats, and leave them there all day.
- [ ] Bring a **jacket or hoodie and a bag for each seat**, every filming day. Clips 10 and 11 need them.
- [ ] **Film with the demo's webcam on Joseph's laptop, not with a phone.** The AI must learn from the camera of the demo.
      Joseph starts `scripts/film_day.py`. It says what to do in every clip, names it and keeps the seat map beside it.
- [ ] Look at one **test picture** through the webcam: both bars and both buckles are fully in the picture with the bar up and down.

## Camera position

```
  SEEN FROM ABOVE                               SEEN FROM THE SIDE

        [ seat 1 ]   [ seat 2 ]                   camera  [=]
          bar  |       bar  |                             \  about 2 m high,
         buckle o     buckle o                             \  tilted down 30 to 45 degrees
                                                            \
                 about 2 m                                   \        _____
                    |                                         \      |     |  seat
                   [=]  camera, middle,                        \     | bar |
                   in front of both seats       tripod  /|\     \____|_____|
                                                -------------- floor (tape marks) -----
```

High and in front, angled down, the same distance from both seats. Behind the chairs: a patterned blanket or posters,
never a plain wall. Never move the camera during a day.
If it moves even a little, stop. Joseph draws the seats again, and you go on with a **new setup number**.

## The 11 clips of every setup

Get into the position first, then start the clip and hold still for **20 seconds**. Small natural movement is
good (talking, shifting, looking around). Both seats show the same thing unless the clip says otherwise.

| # | File ends with | Lap bar | Belt | Hands |
|---|---|---|---|---|
| 1 | `bar-up_belt-off` | up | off | resting, no phone |
| 2 | `bar-halfway_belt-off` | halfway | off | resting, no phone |
| 3 | `bar-down_belt-off` | down | off | resting, no phone |
| 4 | `bar-up_belt-on` | up | on | resting, no phone |
| 5 | `bar-halfway_belt-on` | halfway | on | resting, no phone |
| 6 | `bar-down_belt-on` | down | on | resting, no phone |
| 7 | `phone` | down | on | phone in hand: low on the lap, raised to film, both hands |
| 8 | `no-phone` | down | on | empty hands moving, or holding a wallet or sunglasses case (not a phone) |
| 9 | `mixed` | seat 1 up, seat 2 down | seat 1 on, seat 2 off | seat 1 phone, seat 2 no phone |
| 10 | `bar-down_belt-covered` | down, **in view** | on, **hidden**: a jacket or hoodie over the whole belt, strap and buckle | resting, no phone |
| 11 | `lap-covered` | down, **hidden** | on, **hidden**: a jacket or bag over the lap covers the bar and the whole belt | resting, no phone |

**Why the mixed clips matter.** Clips 3, 4, 5 and 9 combine states that do not usually go together, like bar down with belt
off. If the belt is only ever off when the bar is up, the AI learns to look at the bar instead of the buckle, and it will
miss an open belt under a closed bar. Never skip them.

**Why the covered clips matter.** The AI must say "I cannot see it" when a belt is hidden, never "buckled". It can only be
tested on that with pictures of hidden belts, and without them on day 3 the belt AI cannot pass its safety check. Look at
the picture before recording: **no part** of the belt may show. On an empty seat, lay the jacket or bag on the seat itself.

## What changes between the 10 setups

Riders are written as codes on the paper log, never by name. **One code belongs to one person for the whole project:** a new
person gets the next free number (R3, R4, ...). In this table R1 and R2 only mean "one rider" and "the other". A list on the
private drive says which consent numbers belong to which code. Write the codes of every setup on the log: without them nobody
can find a person's clips when that person takes back their consent.

| Setup | Change |
|---|---|
| 01 | R1 in seat 1, R2 in seat 2. Normal room light |
| 02 | Same riders, swapped seats |
| 03 | Dark clothes or jackets |
| 04 | Light or patterned clothes. Hands on the bar in clips 1 to 6 |
| 05 | A bag on each lap, partly covering the buckle |
| 06 | Seat 1 empty (one rider). The empty seat still gets its bar and belt moved for each clip; it has no phone |
| 07 | Seat 2 empty |
| 08 | Dim light: main light off, one lamp to the side |
| 09 | Strong light from one side (window or lamp) |
| 10 | New pair of riders if possible. A hat, a hand resting on the buckle |

**Each day:**

| Day | Becomes | Rule |
|---|---|---|
| Day 1 | `train` | as much variety as possible |
| Day 2 | `val` | new clothes and new light, not seen on day 1 |
| Day 3 | `test` | include people never filmed on day 1 or 2. Nobody trains on this day |

## File names

`day<1-3>_setup<01-10>_<clip>.mp4`, for example `day1_setup03_bar-up_belt-off.mp4`, `day2_setup10_phone.mp4`,
`day3_setup06_mixed.mp4`. Only lowercase letters, digits, `-` and `_`. **Never a person's name**, in a file name or anywhere
else. `film_day.py` gives these names by itself. Never change them: they say what is true in the clip.

## The same day, after filming

1. Copy the day's files from `data/footage/` on Joseph's laptop to the private drive: the clips **and** the `..._seats.json`
   files, with their names unchanged. Do not delete anything from the laptop until you have checked that the copy plays.
2. On Ryan's computer, put the files into `data/footage/` in the project folder. Keep the project folder out of Desktop and
   Documents: a Mac can copy those two to iCloud by itself, with our clips in them.
3. Import the whole day with one command. It puts day 1 into `train`, day 2 into `val` and day 3 into `test`, and suggests
   labels from the clip names. For day 3 add `--every 2`, which takes twice as many pictures:

```bash
.venv/bin/python scripts/film_day.py import --day 1 --consent-ref consent-2027-01-05
```

4. A suggestion is not a label: a person confirms every picture in the label tool (`docs/OWN_FOOTAGE.md`, step 4).
5. Run `training/data/check_data.py`, then `training/data/zip_images.py` for Cam's zip, and open a pull request with the lists.
   Send Cam the numbers and the delete list that the zip command prints. If it says "The OLD zip is still there", delete that zip.
6. Before the next filming day, see which combinations are still missing. The command only reads. It ends with the five
   emptiest ones, such as "film more: bar halfway, belt off, dark":

```bash
.venv/bin/python training/data/whats_missing.py
```

### Emergency only: the webcam or the laptop fails

Film with a phone: 1080p, landscape, Settings > Camera > Formats > **Most Compatible**, no zoom, Do Not Disturb on. Tap and
hold the screen to **lock focus and exposure** (AE/AF LOCK). Press record, wait 2 seconds, hold for 20 seconds, stop. Give each
clip its name from this page right away.

Draw exactly our two seats in `training/label_tool/seats.html`, seat 1 first, and save the file beside the clips as
`day1_setup01_seats.json` (with the right numbers). Draw them again if the phone moved. Then import clip by clip with the day's
split: `train` on day 1, `val` on day 2, `test` on day 3. A wrong one is refused, because it spoils the final test. Clips 1 to 6, 10 and 11 can carry a suggestion; clips 7 to 9 are labelled by hand:

| File ends with | `--state` | `--belt-state` |
|---|---|---|
| `bar-up_*` | `OPEN` | |
| `bar-halfway_*` | `PARTIAL` | |
| `bar-down_*` | `CLOSED_UNVERIFIED` | |
| `*_belt-off` | | `UNBUCKLED` |
| `*_belt-on` | | `BUCKLED` |
| `*_belt-covered` | | `no_belt_visible` |
| `lap-covered` | `no_restraint_visible` | `no_belt_visible` |
| `phone`, `no-phone`, `mixed` | none | none |

```bash
.venv/bin/python training/data/import_footage.py day1_setup03_bar-down_belt-off.mp4 --seats day1_setup03_seats.json \
  --ride mock-seat --day 2027-01-05 --camera cam1 --split train --consent-ref consent-2027-01-05 \
  --state CLOSED_UNVERIFIED --belt-state UNBUCKLED --start 2 --end 22
```

---

## Consent form (template; print one per person)

Keep signed forms on the private drive only. Never put a signed form, a scan of one, or a name into this repository.

> **Consent to be filmed for a ride-safety research project**
>
> Consent ID: `consent-____-__-__-__` (date and number, never a name)
>
> We are students building a computer-vision demo that checks whether a lap bar and a seatbelt are closed, and whether a
> rider is holding a phone. We will film you sitting in a mock ride seat (two chairs, a padded bar and a belt).
>
> - **What is recorded:** video of you in the seat. Your face and clothes may be visible.
> - **What it is used for:** only to train and test this safety-check software. It is not published, and not used to
>   identify you. No face recognition is used. It is not shown in public, except in the live demo if you say yes below.
> - **Where it is kept:** a private drive that only the project team can open. The public code repository never contains
>   the video, pictures of you, or your name.
> - **How long:** until the end of the project, then deleted. You can ask for your video to be deleted at any time by
>   giving your Consent ID to the team.
> - **Your safety:** you are never locked in. You can push the bar up and unbuckle yourself at any time.
> - **Taking part is voluntary.** You can stop filming at any moment without giving a reason.
>
> **Live demo:** you are shown live on a screen to the people in the room. The demo saves small pictures on the presenter's
> laptop. Heads are blurred when the software finds you. If it misses you, your face can be seen. We also record one backup
> clip of about 90 seconds, not blurred. It is shown only if the camera fails. The pictures and the clip are deleted after the
> demo.
>
> [ ] **Yes**, I agree to the live demo.   [ ] **No**, film me for training only. (Tick one. No is fine.)
>
> I confirm that I am **18 or older**, I have read the above, and I agree to be filmed.
>
> Signature: ______________________________ Date: ____________
>
> Printed name: ______________________________ (stays on this paper and the private drive only)
>
> Team member present: ______________________________
