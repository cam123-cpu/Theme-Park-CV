# Train on your own footage

The loop: film, map seats, import, label, train, check. Windows users: replace `.venv/bin/python` with
`.venv\Scripts\python` in every command. Rules on consent and class definitions: [DATA_LABELING_GUIDE.md](DATA_LABELING_GUIDE.md).

## 1. Film

- Fixed tripod, 1080p, landscape, bright even light. iPhone: Settings > Camera > Formats > **Most Compatible**.
- The whole lap bar and its latch must be visible for every seat. Do not move the camera during a clip.
- Film each state as its own stretch: all bars **open**, all **partly closed**, all **closed**. Then film mixed, natural loading.
- Vary riders, clothes, bar height, light, hands on the bar, bags and phones. Adults with signed consent only.
- Film on **at least 3 separate days**: one for `train`, one for `val`, one for `test`. A whole day goes into one split.

## 2. Map the seats

Open `training/label_tool/seats.html` in a browser, choose the clip, click the 4 corners of each seat and download
`seats.json`. Redo this whenever the camera moves.

## 3. Import

```bash
.venv/bin/python training/data/import_footage.py open.mp4 --seats seats.json --ride mock-seat --day 2027-01-05 \
  --camera cam1 --split train --consent-ref consent-01 --state OPEN --start 5 --end 40
```

`--state` suggests one lap-bar label for every seat in that time range. `--belt-state` (`UNBUCKLED`, `BUCKLED` or
`no_belt_visible`) does the same for the belt. Leave them out for mixed footage.

Each seat picture is saved once and listed in two files, `restraint_manifest.jsonl` and `belt_manifest.jsonl`, so the bar and
the belt are labelled separately.

## 4. Label

```bash
.venv/bin/python training/label_tool/server.py
```

Open http://127.0.0.1:8765, set Source to `own_footage`. Label the `restraint` task, then switch Task to `belt` and label the
same pictures again. The top line shows how many are done and how many are left. `Enter` accepts the suggestion; number keys correct it; `0`
means unsure. `x` excludes a picture for both the bar and the belt. **Only confirmed crops are used for training.** Have one person own the manifest at a time: it is a single
file, and two people labelling on separate branches will conflict.

## 5. Train

Once, to create the training environment (about 1.5 GB):

```bash
python3 -m venv training/.venv && training/.venv/bin/pip install -r training/requirements.txt
```

Then:

```bash
training/.venv/bin/python training/synth/restraint_synth.py --n 20000 --seed 1 --out data/synth/restraint/r1
training/.venv/bin/python training/train/train_restraint.py --name own1 --synth data/synth/restraint/r1 --real
training/.venv/bin/python training/eval/eval_restraint.py --model data/runs/own1/restraint_classifier.onnx --name own1
```

The number that matters is **false_secure**: open or partly closed bars the model called closed. It must be near zero.
Never tune the model on the `test` day.

## 6. Use it in the app

Copy the `.onnx` file into `models/`. The app may then report bars as open, but it will not certify a bar as closed until
the gate passes: at least 200 human-labelled OPEN/PARTIAL test crops, false-secure at most 0.5 %, and the file's hash
pinned in `backend/app/vision/model_table.py`. Do not bypass the gate.

Not covered by this importer: phones and loose articles (the general detector handles those today) and gates.

Crops and videos stay out of git (`data/` is ignored). Share them through private storage, never this repository.
