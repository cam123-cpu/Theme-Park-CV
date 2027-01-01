# Who does what: the shared board

**Every AI agent reads this page before it starts anything.** Last checked against GitHub: 2027-01-01.

Three people, three separate lists. **A task has one owner, and nobody else works on it, not even to help or while waiting.**

| Person | Works on | Never touches | Task list |
|---|---|---|---|
| **Joseph** | the demo app and its screen, the scripts, these team files, merging | training code, data tools | [JOSEPH.md](JOSEPH.md) |
| **Cam** | the three AI models: training, testing, safety gates | the app, data tools, filming | [CAM.md](CAM.md), [CAM_OPEN_POINTS.md](CAM_OPEN_POINTS.md) |
| **Ryan** | the data: mock seat, filming, importing, labelling | the app, training code | [RYAN.md](RYAN.md), [RYAN_OPEN_POINTS.md](RYAN_OPEN_POINTS.md) |

You cannot break somebody else's work by accident. Every person has their own files, and GitHub refuses a pull request that changes
the files of somebody else (the check `ownership`). The exact list is in [CONTRACTS.md](CONTRACTS.md).

## Done: do not build these again

| Who | What is in `main` |
|---|---|
| Joseph | Live screen for two chairs, seat map editor, face blur, phone on the right seat, demo script, filming helper (`film_day.py`), clip checker (`check_clips.py`), rehearsal (`rehearse.py`), demo-day check (`demo_day.py`), speed check (`speed.py`), backup clip, goals of the demo in the clip checker (task 8: MET or NOT YET, better or worse), start with a double-click on a Mac, deleting pictures (`delete_pictures.py`). The rehearsal has a step with a jacket over the lap. Day 3 imports twice as many pictures by itself. Closing the window or one broken clip no longer loses results. The long tools keep the laptop awake. Ride data: people seated now, rides sent off, people carried, file for Excel. Ride report per day and hour. Pass counter and shake check (`ride_watch.py`), also on the live screen. Simulator that films two chairs and plays the demo script, to test the whole chain before we film (`sim/`, [SIMULATION.md](../SIMULATION.md)). It replaces no filming day and no real training |
| Cam | Tasks 1 to 8: belt model plug, drawn belts, trainers and tests for all three models, one command that trains everything (`train_all.py`), "see the mistakes" tool, speed test, licence list. Task 14 (all ten points: drawing the practice pictures with one command, final test that finishes, PASSED or NOT PASSED). Task 15, all 38 points. Of task 16: a model passes only with the exact test result that was reviewed (pull request 121), the app checks hidden belts again (122), newer training libraries (123) |
| Ryan | Tasks 1 to 5, 7, 13, 15 and 16: import of belt and phone pictures, belt labelling, data check, filming guide with 11 clips, zip for Cam, undo of an import (`undo_import.py`), a clip of somebody who took back their consent can never be imported again, report of what is still missing after a filming day (`whats_missing.py`), consent form with the live demo. The tool of task 10 |

## Still to do

| Order | Joseph | Cam | Ryan |
|---|---|---|---|
| **1. Now** | Try the demo with a real webcam | Task 16: all built. The last two parts wait as drafts (pull requests 125 and 126) until Ryan agrees to three numbers (Joseph said yes on 2027-01-01). Do not build it again | By hand: the mock seat. Task 6: practice run with one real clip |
| **2. Before filming** | Fit the seat map to the mock seat, set the filming dates | Draw the practice pictures (`train_all.py --draw`, half an hour) | Say yes or no to the three numbers of task 16 (in [CAM.md](CAM.md)). Finish the mock seat. Two small code tasks: task 15, point 17, and point 18 once the numbers are agreed |
| **3. While waiting** | Task 8: all three agree on the numbers in [DEMO_GOALS.md](../DEMO_GOALS.md) (15 minutes). The three numbers of task 16 (in [CAM.md](CAM.md)) only need Ryan's yes. Rehearse the demo script | Nothing: tell Joseph | Print the consent forms, find people for the filming days |
| **4. Filming days** | Bring laptop and webcam, start the filming helper | Task 9: first real training, after day 2 | Tasks 8, 9, 11: film, import, label. Task 10: check labels |
| **5. Final** | Put Cam's models in, rehearse, demo day | Tasks 10 to 12: improve, final test, safety gates | Fix labels that Cam finds wrong |
| **Last** | Figma redesign | Task 13 | Task 12 |

## Who waits for whom

| Waiting | For | Until then |
|---|---|---|
| Filming day 1 | The mock seat, and a date from Joseph | Cam draws the practice pictures |
| Cam's task 9 | Ryan's filming days 1 and 2, labelled | Cam draws the practice pictures |
| Joseph's models on the screen | Cam's task 9 | Joseph rehearses with "No model yet" |

## Five rules against double work

1. **Look before you start:** this page, the open pull requests, and the branches on GitHub (`git ls-remote origin`). Is it there
   already? Then do not build it.
2. **Say that you started:** push your new branch at the beginning, with the task number in its name (`ryan/task-15-consent`).
3. **Something in another person's files needs a change?** Do not change it. Write that person a message.
4. **Out of tasks?** Tell Joseph. Never take one from another list. **Only Joseph hands out new tasks**, so that there is one list and
   not three. Ideas for somebody else's tasks go to Joseph.
5. **One Claude per person at a time.** Two of them on the same list do the same task twice.

## The message that keeps your Claude working

Open the project in Claude Code and paste this. It works for all three:

> Run `git config ctd.member` to see who I am, and `git fetch origin`. Read AGENTS.md, and `docs/team/STATUS.md` and my task list on
> `origin/main`. Tell me in simple English which task is next and why nobody else is doing it. Then do my tasks one after another in the
> order of the board: a new branch for each, with tests, the real test output, and its own pull request. Do not wait for the merge: go on
> with the next task. Start its branch from `origin/main`, or from your previous branch if it needs that work. Change only my files.
> Never merge anything. Stop when only things are left that a person must do, and list them for me.

## Keeping this page true

Joseph's Claude updates it after every merge. Cam and Ryan do not edit `docs/team/`: the title of a pull request ("Task 15, point 1: ...")
says what is done. Cam also keeps the results in `docs/MODEL_CARD_progress.md`.
