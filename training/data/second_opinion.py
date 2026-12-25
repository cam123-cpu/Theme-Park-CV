"""Check your labels: a teammate labels the same pictures without seeing your answers, then you compare.

    .venv/bin/python training/data/second_opinion.py start --task belt     # teammate labels 100 pictures
    .venv/bin/python training/data/second_opinion.py compare --task belt   # how often did you disagree?
    .venv/bin/python training/data/second_opinion.py fix --task belt       # look at each disagreement

(Windows: .venv\\Scripts\\python.) Tasks: restraint, belt, phone. ``--round 2`` starts a new check with new pictures.

  * ``start`` picks random pictures of our own footage that a person labelled, and opens the label tool on a copy
    without your answers. It can be stopped and started again; nothing is lost.
  * The teammate's answers stay in data/second_opinion/ (never committed). They never reach the real manifests.
  * ``compare`` changes nothing. ``fix`` opens the label tool on the real manifest, showing only the pictures you
    still disagree on. Do not run it while an import or another label tool is open.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.parse
from http.server import ThreadingHTTPServer
from pathlib import Path

import common as C

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "label_tool"))
import server  # noqa: E402

FOLDER = C.REPO / "data" / "second_opinion"
MAX_DISAGREE = 0.05  # docs/team/RYAN.md, task 10: more than 5 in 100 means the rule is not clear enough
#: Mixing up a label from one group with one from the other is the worst kind of mistake.
UNSAFE = {"OPEN", "PARTIAL", "UNBUCKLED", "phone"}
SAFE = {"CLOSED_UNVERIFIED", "LOCKED", "BUCKLED", "no_phone"}


def blind_path(task: str, round_no: int) -> Path:
    return FOLDER / f"round{round_no}" / f"{task}_manifest.jsonl"


def read_blind(task: str, round_no: int) -> list[dict]:
    p = blind_path(task, round_no)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def pick(task: str, round_no: int, n: int = 100) -> list[dict]:
    """The blind copy for this round: made once, then reused so that answers are never lost."""
    if rows := read_blind(task, round_no):
        return rows
    pool = [r for r in C.read_manifest(task) if r.get("source") == "own_footage" and r.get("label")
            and r.get("label_source") == "human" and not r.get("excluded") and (C.REPO / r["path"]).is_file()]  # fmt: skip
    if not pool:
        raise SystemExit(f"no {task} pictures of our own footage have been labelled by a person on this computer yet")
    chosen = random.Random(f"{task}:{round_no}").sample(sorted(pool, key=lambda r: r["id"]), min(n, len(pool)))
    # Only what is needed to show the picture. The label tool never sends own_label to the page.
    rows = [C.make_record(id=r["id"], path=r["path"], task=task, source=r["source"], own_label=r["label"]) for r in chosen]
    p = blind_path(task, round_no)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def compare(task: str, round_no: int) -> dict:
    """``disagreed`` uses your answers from when the check began; ``open`` is what still differs now."""
    rows = read_blind(task, round_no)
    if not rows:
        raise SystemExit(f"no {task} check found for round {round_no}. Run 'start' first.")
    now = {r["id"]: r for r in C.read_manifest(task)}
    answered = [r for r in rows if r.get("label_source") == "human" and not r.get("excluded")]
    live = lambda r: r["id"] in now and not now[r["id"]].get("excluded")  # noqa: E731
    return {
        "asked": len(rows),
        "answered": len(answered),
        "left": sum(r.get("label_source") != "human" and not r.get("excluded") for r in rows),
        "disagreed": [r for r in answered if r["label"] != r["own_label"]],
        "open": [{"id": r["id"], "yours": now[r["id"]].get("label"), "theirs": r["label"]}
                 for r in answered if live(r) and now[r["id"]].get("label") != r["label"]],
        "excluded": [r["id"] for r in rows if r.get("excluded") and live(r)],
    }  # fmt: skip


def serious(a: str | None, b: str | None) -> bool:
    return (a in UNSAFE and b in SAFE) or (a in SAFE and b in UNSAFE)


def report(task: str, round_no: int) -> None:
    c = compare(task, round_no)
    n, bad = c["answered"], len(c["disagreed"])
    print(f"{task}, round {round_no}: your teammate labelled {n} of {c['asked']} pictures.")
    if n:
        worst = sum(serious(r["own_label"], r["label"]) for r in c["disagreed"])
        print(f"You disagreed on {bad} ({bad / n:.0%}). {worst} of those mix up safe and unsafe.")
        print("Put these numbers in your pull request.")
    if c["left"]:
        print(f"NOT FINISHED: {c['left']} left.")
    if bad > MAX_DISAGREE * n:
        print("That is too many. Write a clearer rule in docs/DATA_LABELING_GUIDE.md, fix the labels, then run --round "
              f"{round_no + 1}.")  # fmt: skip
    if c["open"]:
        print(f"\nStill different ({len(c['open'])}). '!!' mixes up safe and unsafe. Run 'fix' to look at them:")
        for r in sorted(c["open"], key=lambda r: not serious(r["yours"], r["theirs"])):
            print(f"  {'!!' if serious(r['yours'], r['theirs']) else '  '} you: {r['yours']}  teammate: {r['theirs']}  {r['id']}")
    if c["excluded"]:
        print(f"\nYour teammate excluded {len(c['excluded'])} picture(s) you still use. Run 'fix' to look at them:")
        for i in c["excluded"]:
            print(f"     {i}")


def fix_handler(round_no: int) -> type[server.Handler]:
    class FixHandler(server.Handler):
        """The normal label tool on the real manifest, listing only the open disagreements."""

        def do_GET(self) -> None:
            u = urllib.parse.urlparse(self.path)
            task = urllib.parse.parse_qs(u.query).get("task", [""])[0]
            if u.path != "/api/items" or task not in server.TASKS:
                return super().do_GET()
            notes = {}
            if read_blind(task, round_no):
                c = compare(task, round_no)
                notes = {r["id"]: f"teammate said {r['theirs']}" for r in c["open"]}
                notes |= dict.fromkeys(c["excluded"], "teammate excluded this picture")
            items = [{**server._summary(r), "label_note": notes[r["id"]]} for r in C.read_manifest(task) if r["id"] in notes]
            return self._json({"task": task, "labels": list(server.TASKS[task]), "items": items})

    return FixHandler


def serve(handler: type[server.Handler], port: int, hint: str) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Open http://127.0.0.1:{port}/ and {hint}. Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("start", "compare", "fix"))
    ap.add_argument("--task", choices=tuple(server.TASKS), required=True)
    ap.add_argument("--round", type=int, default=1, choices=range(1, 100), metavar="N")
    ap.add_argument("--n", type=int, default=100, help="how many pictures (only when a round begins)")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("--n must be at least 1")
    if a.command == "compare":
        return report(a.task, a.round)
    if a.command == "fix":
        compare(a.task, a.round)  # stops here with a clear message if there is nothing to fix
        return serve(fix_handler(a.round), a.port, f"set Task to {a.task} and Show to all")
    rows = pick(a.task, a.round, a.n)
    print(f"{len(rows)} pictures. Hand the computer to your teammate, and do not tell them your answers.")
    # From here on the label tool reads and writes the blind copy only.
    C.MANIFEST_DIR = blind_path(a.task, a.round).parent
    server.LOG = C.MANIFEST_DIR / "log.jsonl"
    serve(server.Handler, a.port, f"set Task to {a.task}")


if __name__ == "__main__":
    main()
