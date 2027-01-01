# Ryan: open points from the reviews (task 15)

**Points 1 to 16 are done: do not build them again. Points 17 and 18 are new and small (at the end).** Points 1 and 2 are pull request 94, points 3, 10 and 12 to 15 are 95, and points
4 to 9, 11 and 16 are 97. The list below stays as the record of what was asked.

**How:** one small pull request per point (small ones of the same file can go together), with a test, titled "Task 15, point 1: ...".
Look at the code first: if a point is already fixed, say so in the pull request and go on. Line numbers can have moved.

## A. Before filming day 1: people who take back their consent

1. **After an undo, the next import brings the pictures back without a warning** when the clips are still in `data/footage/` (tried with `--every 1`: all 40 came back). Add an option such as `--consent-withdrawn` that saves the clip ids, never a name, in a small list that `import_footage.py` refuses. An undo because of a wrong date must stay importable.
2. **`undo_import.py --clip ...*.mp4` does not work on Windows**, because Windows does not fill in the `*`. Fill it in inside `main()` with `glob.glob`, and stop when nothing matches.
3. **The old zip stays when a new one is refused** (`zip_images.py:122,171`): undo the only day and zip again, and the old zip still holds all pictures. Print "The OLD zip is still there: delete it".

## B. Before filming day 1, if there is time

4. **Copies:** when the same film is imported from two different files, the second one's pictures are left out as copies. Undoing the second file then says "Nothing found", although its pictures are still listed under the first. When copies are left out, print which clip holds them.
5. `import_footage.py:138`: take out `or r.get("excluded")`. A single clip whose pictures are all excluded can otherwise be imported into another split. Clips named `day1_` to `day3_` are protected.
6. One date can be in two splits under two ride names (`mock-seat` and `mockseat`), and `Copy of day1_setup01_phone.mp4` is not recognised as day 1. Compare `capture_day` too, and look for `day1_` also after a space.
7. `import_footage.py:362`: one exact copy hides the "NO PHONE CROPS" warning. Suppress it only when the copies are phone pictures.
8. Print the clip id in the "imported N seat crops" line. The help of `undo_import.py` says it is there.
9. The printed undo command breaks when the project folder has a space in its name. Print `.venv/bin/python` instead of the whole path.
10. `check_data.py`: do not count a phone picture whose seat picture is excluded, as the zip does.
11. Add a test for the copy check of phone pictures. Switched off, all 55 tests still pass.

## C. From the review of the zip tool (pull request 32)

12. **`training/data/zip_images.py:189`**: the closing instruction says "Cam unzips it in the project folder". Say where the zip itself belongs: in `data/handoff/` or outside the project. Only the pictures are extracted into the project folder.
   - Joseph's pull request 43 already makes Git ignore zip files and corrects both task files.
13. **`training/data/zip_images.py:132`** (`git_could_commit`): the check lets the zip through whenever git fails for any reason, because exit code 128 is read as "not a git repository". It also only asks the repository at `--root`.
   - Change: ask git from the folder the zip goes to. Allow only when git says "not a git repository". Refuse on any other failure. Inside a work tree, require `check-ignore -q` to exit 0.
   - Test: a work tree in which git fails.
14. **`training/data/zip_images.py:189`**: pictures excluded after a handoff (for example after someone withdraws consent) stay on Cam's disk and inside the older zip.
   - Change: print the excluded paths as a delete list for Cam.
   - Joseph's pull request 43 adds the steps to the task files: Cam deletes the `own` folders and the old zip before unzipping, and you replace the old zip on the drive.
15. **`training/data/zip_images.py`**: print the own-footage records per task and split, the same numbers that Cam's check prints. Then both of you compare one number.
16. **`training/data/import_footage.py:149`** (already on `main`): `--day` is checked to be a valid date but stored as typed. The same filming day written another way is accepted into a second split, and no check notices.
   - Change: `day = date.fromisoformat(day).isoformat()` before the group id and the paths are built.

## New on 2026-12-29

17. **`training/data/import_footage.py:277`**: `import_clip` opens the video before it checks the consent, and does not close it when it refuses the clip. Nothing is imported, so nobody is at risk.
   But on Windows an open file cannot be renamed, so `test_a_withdrawn_clip_cannot_come_back` fails on Cam's computer (seen by Cam on `main`; the open file was measured on Linux).
   - Change: work out `clip` and call `check_consent`, `check_clip_is_new` and `warn_if_excluded` before `cv2.VideoCapture`, or close the video on every way out.
   - Test: after a refusal the video is closed. Ask Cam to run that one test on Windows.
18. **`training/data/check_data.py:48`** (`TEST_DAY_NEEDS`): **start after you said yes or no to the three numbers in [CAM.md](CAM.md), task 16.** Since pull request 124 a lap-bar model needs 100 confirmed halfway bars and 100
   confirmed covered bars on the test day. The data check asks for neither, so it can say READY for a day on which no lap-bar model can pass.
   - Change: the test day also needs `PARTIAL` and `no_restraint_visible`, with the numbers of `GATE_MIN_HUMAN_PARTIAL` and `GATE_MIN_HUMAN_COVERED` in `backend/app/vision/restraint.py`.
     Let a test compare them, so that they never differ.
   - Test: 200 open bars without a halfway one are NOT READY, 99 covered bars are NOT READY, 100 of each are READY.
