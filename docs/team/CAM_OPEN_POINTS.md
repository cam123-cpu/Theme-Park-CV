# Cam: open points from the reviews (task 15)

Parts A and B are done. The rest was still open in `main` on 2026-12-29. Only Cam works on this list: every file in it is Cam's.
Do C first, then task 16 in [CAM.md](CAM.md), then D and E.

**How:** one small pull request per point (small ones of the same file can go together), with a test, titled "Task 15, point 1: ...".
Look at the code first: if a point is already fixed, say so in the pull request and go on. Line numbers are from 2026-12-25 and can have
moved. "44" and "45" are pull requests that are merged.

## A. Before the first real training (task 9)

**Done** (points 1 to 3, pull requests 103 and 108 to 110). The other points keep their numbers.

## B. Correct the progress log (`docs/MODEL_CARD_progress.md`)

**Done** (points 4 to 12, pull request 91). The other points keep their numbers.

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
