# Cam: models (the CNNs)

**Your goal:** three small CNNs (lap bar, belt, phone) that can be trained with one command the day real footage arrives.

**Your files:** `training/train/`, `training/eval/`, `training/synth/`, `backend/tests/models/`, and in
`backend/app/vision/`: `belt.py`, `restraint.py`, `phone_classifier.py`, `model_table.py`, `onnx_guard.py`.

## First steps
```bash
git clone https://github.com/cam123-cpu/Theme-Park-CV.git
```
```bash
cd Theme-Park-CV
```
```bash
python3 scripts/team.py setup cam
```
```bash
git switch -c cam/work origin/main
```
(Windows: type `python` instead of `python3`.) If your agent makes its own branch, tell it to use a name starting with `cam/`.

Then paste this to your agent:

> Read AGENTS.md, docs/team/CAM.md and docs/team/CONTRACTS.md. I am Cam. Run scripts/setup.sh (Windows:
> scripts\setup.ps1), create training/.venv from training/requirements.txt, run the tests, then start task 1. Do one task
> at a time and explain each change to me in plain English.

**You own the GitHub repo, so also do the settings in "Repo settings" below. Do them today.**

## Tasks, in order

There is no real data yet. Build and test everything on synthetic images. Low real-world accuracy is expected for now;
a crash or a wrong format is not.

**1. Belt model plug.** In `belt.py`, add the ONNX classifier behind `create_belt_classifier` (contracts 2, 3 and 4). Copy the
safety pattern of `restraint.py`, including its gate: at least 200 human-labelled test crops, at least 200 of them
UNBUCKLED, and at most 0.5 % of those called BUCKLED.
*Done when:* tests show that a missing, broken or wrong-shape file gives the placeholder, and an ungated model can never
report BUCKLED.

**2. Synthetic belts.** Extend `training/synth/` to draw seats with a buckled, unbuckled or hidden belt.
*Done when:* it makes 1,000 labelled crops, and you looked at a contact sheet and agree with the labels.

**3. Belt trainer and test script.** Add `train_belt.py` and `eval_belt.py`, reusing `common.py`. Read `belt_manifest.jsonl` in
the format of contract 1; make your own small fake one in a test, do not wait for Ryan.
*Done when:* synthetic images go in and a valid `belt_classifier.onnx` that the app loads comes out.

**4. One command.** `training/train/train_all.py`: checks the data, trains all three, tests all three on the `test` split and
prints one table with the number of images per class, accuracy, and the dangerous mistakes (open bar called closed,
unbuckled called buckled, missed phone). A task without enough data is skipped with a clear message.
*Done when:* it runs start to finish with a small `--smoke` option in a few minutes.

**5. Better lap-bar and phone starting point.** Rebuild the public phone data (`docs/TRAINING_DATA.md`, about 1.8 GB of images),
retrain, and compare with the scores in `docs/MODEL_CARD_phone.md`. Choose on `val`, never on `test`.

**6. When real footage arrives:** run `train_all.py`, send Joseph the `.onnx` files through the private drive, and write the
real numbers in the model cards. If a gate fails, say so. Never edit `gate.json` by hand.

**Licence to sort out before selling:** training starts from ImageNet weights. Find out whether we may use them commercially.

## Repo settings (only you can do these)

On GitHub, open the repo's **Settings**:
1. **Collaborators:** add Joseph (`josephlongbui-stack`) and Ryan.
2. **Rules > Rulesets > New branch ruleset**, target the default branch, enforcement **Active**: require a pull request with 1
   approval, require the status checks `ownership` and `tests`, block force pushes, restrict deletions.
   (The two checks can be selected after they have run once on a pull request.)

Joseph approves and merges your pull requests and Ryan's. You approve Joseph's, because GitHub does not let people approve
their own.
