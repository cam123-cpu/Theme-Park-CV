# Cam: open points from the reviews (task 15)

Everything here was still open in `main` on 2026-12-28. Only Cam works on this list: every file in it is Cam's.
Task 14 in [CAM.md](CAM.md) comes first. Then do A, C, D and E in this order (B is done in pull request 91).

**How:** one small pull request per point (small ones of the same file can go together), with a test, titled "Task 15, point 1: ...".
Look at the code first: if a point is already fixed, say so in the pull request and go on. Line numbers are from 2026-12-25 and can have
moved. "44" and "45" are pull requests that are merged.

## A. Before the first real training (task 9)

1. **`training/train/run_record.py:89`**: the list of seen pictures leaves out real pictures that sit inside drawn sets.
   - How it fails: a drawn lap-bar set made with `real_crop_bg` puts a whole real train crop behind each drawn bar. Later that day is moved to test and a new model is trained with `--synth <that folder>`. The list holds only today's train and val pictures, so `--write-gate` writes `passed=true` on pictures the model has seen.
   - Reproduced with the real generator, trainer and gate script on made-up pictures: the control model was refused, and the model trained on the drawn folder got `passed true`.
   - Second case: the recipe trains on the old sets r1 to r3, whose backgrounds are patches of the demo clips (the card calls it a "Known leak"). 290 test records come from exactly those clips. Their labels are all `ai_assisted`, so they do not count for a gate today.
   - Change: give `write_seen` the run's `--synth` folders. For each `labels.jsonl` row with `bg` `real_train_negative`, add the record of `bg_source` to the list. For folders made with `real_bg` or `real_texture`, add `clip:<clip>` of every patch to the groups. Write `"known": false` when a folder has real backgrounds whose source is not recorded.
   - Test: a day moved to test, plus a model trained on a `real_crop_bg` folder, must be refused.
   - How likely: it needs a drawn set with real backgrounds and a later change of a day's split. `recipe.json` does not use `real_crop_bg` today. So it guards against a mistake, and merging 44 as it is makes nothing worse than `main`.
2. **`training/train/run_record.py:94`**: a model that continues from a model without a list trains to the end without a word.
   - How it fails: `train_belt.py --name D --init data/runs/old/best.pt`, where `old` has no `seen.json` (like today's r1_synth, r2_mixed, r3_hardneg and p1). The trainer exits 0 and writes `"known": false`. Only `--write-gate` refuses, after the one-time final test may already be spent on that model.
   - The advice in the refusal ("Train it again, or copy its whole run folder") cannot work in this case.
   - Also: the earlier list is looked up at the very end by reading the `--init` file again. If that file was moved meanwhile, the run ends with `FileNotFoundError` after the whole training.
   - Change: look the earlier list up right after `load_init`, with the hash of the bytes that were loaded. Stop there, or print a loud WARNING and store it in `summary.json`. Let `train_all.py --final-test` refuse a model whose list says `known=false`. Give that refusal its own advice: train without `--init`, or from a model made after this change.
3. **`training/train/train_all.py:473`** (the "0 missing" check): it only counts pictures that the labels list. With old labels it says "0 missing" while new pictures sit on disk unused.
   - Change: print per task `own footage: listed N, found N` and `pictures under data/train/<task>/own that no label lists: M`, with a WARNING when M is above 0.

## B. Correct the progress log (`docs/MODEL_CARD_progress.md`)

**Done in pull request 91 (points 4 to 12).** They stay here until it is merged.

4. **Line 88**: "each trainer writes down every picture it saw" is not true for drawn sets with real backgrounds (point 1 of this list), and a model continued from an older model cannot get a gate either (point 2 of this list). Reword it, or fix points 1 and 2 of this list first.
5. **Line 86**: "needed before task 12" should be "needed before the first real training (task 9)". Say the same in row 12 of the table and in the list for Joseph.
6. **Line 88**: add the two other ways to lose the gate.
    - Changing a val picture or a val label after the final training: `--write-gate` then says "start a new run".
    - Starting from an old model with `--init`.
    - For Ryan: "After the final training, do not add, remove or relabel val pictures until the gate is written."
7. **Line 133**: it tells Ryan the belt gate needs 200 unbuckled test pictures. It also needs human-labelled test pictures where the belt cannot be seen (`no_belt_visible`), or the entry gets no threshold. Reproduced: 200 UNBUCKLED and 3 BUCKLED human test crops with no hidden ones gave `passed=False`.
8. **Line 95**: "27 of 137" has no source anywhere in the repo. The committed report `belt_t3_b2_synth.json` says 214 of 934. Write the committed number, or commit the file that holds 27 of 137 and name the model and the 150 crops.
9. Line 49: the phone and lap-bar trainers do not "still only warn" when started by hand. They stop, unless `--allow-missing` is given.
10. Line 108: the "Draw belts" command does not produce the set that row 2 reports. That set was drawn with `--conditions '{"buckled": 4.0}'`.
11. Line 114: `data/synth/belt/t3_b1` exists only on your laptop, and no command in the table makes it. Write `NAME`, or say how it is made.
12. Line 20: say that "real val" means public photos whose labels no person checked, not our camera. Say what the scores 0.875 and 0.872 are.

## C. Before the safety gate (task 12)

13. **`backend/tests/models/test_models_training_data_safety.py:471`**: no test runs a trainer and then the gate.
   - `test_every_trainer_writes_the_list` only counts one line of text. With `real = dict(real, train=[])` inserted before the `write_seen` call in `train_belt.py`, every test still passes and the original attack works again.
   - Change: extend the real-training test in `test_models_belt_trainer.py`. After training, assert that `seen.json` names the model's hash and all training pictures. Add test records of a new day and expect a gate entry. Then mark the training pictures as test and expect the refusal.
14. **`training/eval/stress_models.py:306`**: the stress test now stops for today's shipped lap-bar model as soon as its drawn pictures are given.
   - The "Run it again" command in `docs/MODEL_CARD_speed.md:140` ends with "what that one kept apart is not known; nothing written", exit 1, and no report at all. The card's "Lap bar, drawn" numbers can no longer be reproduced.
   - Cause: the summary of run r3_hardneg has `init` but no `init_sha256`. All 7 chained runs in `history.jsonl` lack it.
   - Change: either accept an earlier run without `init_sha256` when its recorded `n_synth_train` fits the same share, or keep the stop and say what to do in the message, correct the card, and say it in the pull request description.
15. `backend/app/vision/restraint.py:120`: the app accepts a gate entry without `seen_sha256` exactly like one with it. An entry written by older code would still gate a model. In the three gate readers, answer "not gated" unless the entry has a 64-character `seen_sha256`, and test the committed `gate.json` for it. Today no passing entry exists.
16. `backend/tests/models/test_models_task7.py:335`: the new check of the stress test is tested only as a function. No test notices if the stress test stops calling it. Add `"init": "data/runs/first/best.pt"` without a matching earlier run and expect `SystemExit` matching "not known" from `S.main()`.
17. `backend/tests/models/test_models_training_data_safety.py:418`: the rule "the same picture file" (its hash) is not pinned by a test. With that rule removed, all tests still pass. Give the moved record a new `group_id` as well.
18. `training/eval/eval_restraint.py:83`: the new field `seen_sha256` of a gate entry is not tested. Add `assert len(e["seen_sha256"]) == 64` to the lap-bar and belt gate tests.

## D. Small things, any time

19. **`backend/tests/models/test_models_mine_failures.py:187`** (`test_a_sheet_never_lands_where_git_would_pick_it_up`): it compares every file under pytest's shared temp folder (`mine.dir.parent`), not only its own folder.
   - What happened: 50 older tests in Joseph's area left a database open. Python closed it at a later moment, and that rewrote the database file and removed two helper files. When this landed between your two snapshots, your test failed.
   - Seen: on `main` + 34 to 38 + 32, the run `pytest tests/api tests/audit tests/models tests/domain tests/training` failed on it in 2 of 2 tries (`[_ignore_taken_back]`). GitHub's own runs passed.
   - Joseph's side is fixed in pull request 47: those tests now close their databases. With it, the same run passes (`1295 passed, 3 skipped`).
   - Your side: compare only the files under `mine.dir`, plus the exact folders where a sheet could land. Any other test that writes a file late would still trip it.
20. `backend/tests/models/test_models_task5_safety.py:53`: `test_val_scripts_refuse_a_name_that_is_a_path` cannot fail, because the scripts stop anyway for lack of val pictures. Assert the reason (exit code 2).
21. `training/train/build_models.py:86`: the gate evaluation is always named `final_<task>_<8 hash characters>`, so the gate of the same model cannot be refreshed after the manifest changed. Put the manifest hash in the name, or add `--name`.
22. `training/train/common.py:165`: a record counts as excluded only when `excluded` has a value. The contract and Ryan's tools go by the key being present. Use `if "excluded" in r:` and test an empty value.
23. `training/train/safe_io.py:57`: your manifest reader splits lines on more characters than Ryan's tools do. One invisible character in a text field makes your loader refuse a manifest that Ryan's tools accept. Use `raw.decode("utf-8").split("\n")`.
24. `training/eval/metrics.py:123`: the temperature search returns the edge of its range (0.25 or 10) without a word, and that number is built into the exported model. Warn or stop at the edge, and do not go below 1.0 unless a person decides it.
25. `training/train/train_belt.py:236`: the belt trainer does not record its seed, learning rate, epochs or batch size. Add the same `recipe` block as `train_restraint.py:229-230`.
26. `training/train/train_restraint.py:212`, `train_phone.py:139` and `train_belt.py:232`: when the export check fails, the failed `.onnx` stays in the run folder under its final name. Export to a temporary name and rename after the check.
27. `training/eval/reports/belt_t3_b1_synth.json` and `belt_t3_b2_synth.json`: an older `eval_belt.py` made them. The committed script refuses to write them again, and the results table crashes on them (`KeyError: 'danger'`). Re-run both and commit the new reports, or name the commit that made them in the card.
28. `docs/MODEL_CARD_speed.md:42`: "up to 16 ms" rests on a run whose report was not kept. The kept reports support "up to 15 ms", and all three are older than the last fix of `bench_models.py`. Re-run and quote only kept reports.
29. `docs/MODEL_CARD_restraint.md:195`: "The largest gain of any run is 0.004". The reports give 0.0033, so write 0.003.
30. `docs/MODEL_CARD_restraint.md:154`: "8-12 flips per track-minute (round 1: 38-56)" leaves out clips at 0.0, 1.23, 31.58 and 80.0. Give the full range, or name the clips it covers.
31. `training/eval/plot_history.py:29`: a `--split val` run with a round number replaces that run's test result in the "REAL test" panels. Add `and r.get("split", "test") == "test"`.
32. `training/train/train_all.py:32`: started with a plain Python, it ends in a traceback about `cv2`, also for `--help`. Move the imports of lines 32 to 35 into the guarded block, so the one-line hint shows.
33. `training/train/train_all.py:197`: "After fixing the cause: --resume <run>" is not true when the fix or a `git pull` touches a Python file under `training/train`, `training/eval` or `backend/app/vision`. Say so in the message.
34. `backend/tests/models/test_models_train_all.py:470`: `test_missing_torch_is_explained` asserts nothing when pytest's own Python has torch, and it has no time limit.
35. `training/train/train_all.py:272`: a last lap-bar stage named `..._synth`, `..._val` or `..._test` is trained and then cannot be scored. Check the name before training starts.
36. `docs/MODEL_CARD_restraint.md:33` and the other two cards: they still say a gate entry can be checked by running the eval script again. That now also needs the run folder with `seen.json` from the private drive. Add two sentences and list the new refusals.

## E. Two things a full practice run showed (2026-12-27)

37. **Say how many test days a gate rests on.** Both gates said `passed: true` for models trained for two minutes on cartoons: all
   test pictures came from one day (`n_human_groups: 1`). When there are fewer than 2 groups, let the three eval scripts print a clear
   warning next to "passed". It changes no limit.
38. **The app does not check the order of a model's classes.** `restraint.py` and `belt.py` only count the answers. A model trained with its
   classes in another order is accepted, and the screen then says "Belt looks buckled" for an open belt. (The station itself still
   says UNKNOWN, because such a model has not passed its gate.) Let `export_onnx` in `training/train/common.py` write the class names
   into the file (`metadata_props`), compare them when the app loads it (`session.get_modelmeta().custom_metadata_map`), refuse the model when they
   differ, and say "class order not confirmed" when there are none.
