# Rules for every AI agent in this repo (Claude Code, Codex, Cursor)

Three people work here in parallel, each with their own agent. **First find out who you are working for:**
run `git config ctd.member`. If it prints nothing, ask the person, then run `python3 scripts/team.py setup <joseph|cam|ryan>`
(on Windows the command is `python`, not `python3`: a Mac has no `python` command).

Then read, in this order:
1. `docs/team/STATUS.md` (on `origin/main`): what is done, who does what, and who waits for whom.
2. Your person's file: `docs/team/JOSEPH.md`, `docs/team/CAM.md` or `docs/team/RYAN.md`. It is your task list.
3. `docs/team/CONTRACTS.md`: the names and formats all three tracks rely on.

## Hard rules
- **Own branch only.** Branches start with your person's name (`cam/...`). Never check out, commit to, merge, rebase,
  delete or push a teammate's branch. Never push to `main`. Never force-push.
- **Own files only.** `python3 scripts/team.py check` lists violations. If you need a change in someone else's file, stop
  and give your person a message to send them. Do not work around it, and never use `git push --no-verify`.
- **Own tasks only.** A task has one owner. Before you start one, look at `docs/team/STATUS.md`, the open pull requests and the
  branches on GitHub (`git ls-remote origin`): if it exists already, do not build it again. Never take a task from another person's
  list. Only Joseph hands out new tasks.
- **Contracts are frozen.** Changing `docs/team/CONTRACTS.md` needs all three people to agree; Joseph makes the edit.
- **Only Joseph merges.** Open a pull request and stop there.
- **Never weaken a safety check** to make a demo look good: no lowering of gates or thresholds, no turning UNKNOWN into
  PASS, no `CTD_ALLOW_UNSAFE_CONFIG`, no deleting or skipping a failing test.
- **Never invent results.** Report accuracy only from a script you ran, with the number of images. Synthetic data proves
  the code runs; it does not prove the model works.
- **This repo is public.** Never commit videos, photos of people, consent forms, names of people filmed, keys or models.

## How to work
- Do one numbered task at a time, in order. Write a test for it. Explain the change to your person in plain English.
- Before each pull request: `python3 scripts/team.py check`, then the backend tests
  (`cd backend && ../.venv/bin/python -m pytest -q`; Windows: `..\.venv\Scripts\python`), plus `npm test` and
  `npm run typecheck` in `frontend/` if you touched it. Paste the real output into the pull request.
- To pick up merged work: `git fetch origin && git merge origin/main`.
