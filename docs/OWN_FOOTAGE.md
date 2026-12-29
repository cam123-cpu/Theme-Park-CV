# Import your own footage, clip by clip

**A whole filming day** that was filmed with `scripts/film_day.py` is imported with one command, `scripts/film_day.py import`
(task 8 in [team/RYAN.md](team/RYAN.md)). This page is for single clips: filmed with a phone in an emergency, or with
`scripts/record.py`.

Windows users: replace `.venv/bin/python` with `.venv\Scripts\python` in every command. What to film, and the consent form:
[FILMING.md](FILMING.md). What each label means: [DATA_LABELING_GUIDE.md](DATA_LABELING_GUIDE.md).

## 1. Film

- Fixed tripod, 1080p, landscape, bright even light. iPhone: Settings > Camera > Formats > **Most Compatible**.
- The whole lap bar and its latch must be visible for every seat. Do not move the camera during a clip.
- Film each state as its own stretch: all bars **open**, all **partly closed**, all **closed**. Then film mixed, natural loading.
- Vary riders, clothes, bar height, light, hands on the bar, bags and phones. Adults with signed consent only.
- Film on **at least 3 separate days**: one for `train`, one for `val`, one for `test`. A whole day goes into one split.

## 2. Map the seats

Open `training/label_tool/seats.html` in a browser, choose the clip, click the 4 corners of each seat and download
`seats.json`. Redo this whenever the camera moves. Draw each seat around the chair and the
upper body: the middle of the rider must lie inside. The legs may hang below it.

## 3. Import

```bash
.venv/bin/python training/data/import_footage.py open.mp4 --seats seats.json --ride mock-seat --day 2027-01-05 \
  --camera cam1 --split train --consent-ref consent-01 --state OPEN --start 5 --end 40
```

`--state` suggests one lap-bar label for every seat in that time range. `--belt-state` (`UNBUCKLED`, `BUCKLED` or
`no_belt_visible`) does the same for the belt. Leave them out for mixed footage.

Each seat picture is saved once and listed in two files, `restraint_manifest.jsonl` and `belt_manifest.jsonl`, so the bar and
the belt are labelled separately. The import also cuts a picture around the hands of each rider for the phone AI
(`phone_manifest.jsonl`). It warns when it saw people but cut no such picture.

An exact copy of a picture that is already listed is left out. The import prints how many, and which clip holds them. **Keep
that line:** undoing the new clip does not take out pictures that are listed under the other one. The last line of the import
names the clip id, which `undo_import.py --clip` also takes instead of the file.

One filming date goes into one split, also when you type another ride name. A file named `day1_...` only goes into `train`,
`day2_...` into `val` and `day3_...` into `test`, also when it is called `Copy of day1_...`.

### Wrong date, split or seat map? Undo the import

This takes one day, or one or more clips, out of all three lists, and deletes the pictures that were cut from them. It shows
what goes and asks first. Labels that a person confirmed for those pictures go too. The clips themselves stay:

```bash
.venv/bin/python training/data/undo_import.py --day 2027-01-05 --ride mock-seat
```

```bash
.venv/bin/python training/data/undo_import.py --clip open.mp4
```

Then import again the right way. If it prints pictures that a person had excluded, exclude them again.

**Somebody took back their consent?** Excluding pictures is not enough. Run this for every clip of the setups the person was in,
**before** you delete the clips, because the command needs the files. It takes many at once, on Windows too:

```bash
.venv/bin/python training/data/undo_import.py --clip data/footage/day1_setup03_*.mp4 --consent-withdrawn
```

`--consent-withdrawn` also writes the ids of these clips, never a name, into `training/data/withdrawn_clips.txt`. The import
refuses those clips from then on, also under another file name. Put that file into the pull request together with the lists. It
also works when you took the pictures out earlier and only the clip is left. It knows the exact file only: a clip that was cut or
converted by another program is a new file, so delete those copies too. If you marked a clip by mistake, take its line out again.

Without `--consent-withdrawn`, an undone clip can be imported again. That is right for a wrong date.

Then delete the clips and the old zips, and tell Cam and Joseph: the other steps are in [team/RYAN.md](team/RYAN.md).

## 4. Label

```bash
.venv/bin/python training/label_tool/server.py
```

Open http://127.0.0.1:8765, set Source to `own_footage`. Label the `restraint` task, then switch Task to `belt` and label the
same pictures again, then `phone`. The top line shows how many are done and how many are left. `Enter` accepts the suggestion; number keys correct it; `0`
means unsure. `x` excludes a picture for both the bar and the belt. **Only confirmed crops are used for training.** Have one person own the manifest at a time: it is a single
file, and two people labelling on separate branches will conflict.

## 5. Check, and hand over to Cam

```bash
.venv/bin/python training/data/check_data.py
```

It says READY, or NOT READY with every reason. Then make the zip of the pictures for Cam and put it on the private drive:

```bash
.venv/bin/python training/data/zip_images.py
```

The labels go to Cam through a pull request with the three lists in `training/data/`. Cam trains with
`training/train/train_all.py` (tasks 9 to 12 in [team/CAM.md](team/CAM.md)). Do not train or test here: running a test on day 3
by accident uses up our only honest score.

Crops and videos stay out of git (`data/` is ignored). Share them through private storage, never this repository.
