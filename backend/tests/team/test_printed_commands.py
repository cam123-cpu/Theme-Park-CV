"""Every command that our guides print is one that its script really takes.

Cam and Ryan follow the guides word for word, and a wrong option shows only on the day it is needed. No script runs here:
each one only reads its options, and is stopped right after that. A sentence that names an option without its script
("import with `--split test`") cannot be checked.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = {
    p.stem: p.relative_to(REPO).as_posix()
    for folder in ("scripts", "training/data", "training/label_tool")
    for p in sorted((REPO / folder).glob("*.py"))
    if "argparse" in p.read_text(encoding="utf-8")
}
SCRIPTS["run_bench"] = SCRIPTS["bench"]  # run_bench.sh hands everything on to bench.py
GUIDES = ["*.md", "docs/*.md", "docs/team/*.md", "models/*.md", "sample_data/*.md", "training/*.md"]
BLOCK = re.compile(r"^[ ]*```[^\n]*\n(.*?)^[ ]*```[ ]*$", re.S | re.M)
CALL = re.compile(r"(?:^|[\s/])(\w+)\.(?:py|sh)(?=\s|$)(.*)")

# Reads [[script, words, whole], ...] and answers with what each script says about them: "" = it takes them.
CHILD = """
import argparse, contextlib, io, json, runpy, sys
real = argparse.ArgumentParser.parse_args

class Read(BaseException):
    pass

def known(parser):
    out = set(parser._option_string_actions)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            out = out.union(*map(known, action.choices.values()))
    return out

def parse_args(self, args=None, namespace=None):
    if whole:
        real(self, words)
        raise Read("")
    raise Read(", ".join(f"unknown option {w}" for w in words if w.startswith("--") and w.split("=")[0] not in known(self)))

argparse.ArgumentParser.parse_args = parse_args
answers = []
for script, words, whole in json.load(sys.stdin):
    said = io.StringIO()
    sys.path[0] = script.rpartition("/")[0]  # as when the file itself is started
    try:
        with contextlib.redirect_stderr(said):
            runpy.run_path(script, run_name="__main__")
        answers.append("it never read its options")
    except Read as e:
        answers.append(str(e))
    except SystemExit:
        answers.append(said.getvalue().strip().splitlines()[-1])
print(json.dumps(answers))
"""


def printed(text: str) -> list[tuple[str, list[str], bool]]:
    """(script, its words, whether that is the whole command). In a sentence often only a part of it is printed."""
    text = text.replace("\r\n", "\n")
    lines = [(line, True) for block in BLOCK.findall(text) for line in re.sub(r"\\\n\s*", " ", block).splitlines()]
    lines += [(" ".join(span.split()), False) for span in re.findall(r"`([^`]+)`", BLOCK.sub("", text))]
    out = []
    for line, whole in lines:
        call = CALL.search(line.split(" #")[0])
        if call and call[1] in SCRIPTS and "training/.venv" not in line and not line.lstrip().startswith("#"):
            words = shlex.split(call[2])
            out.append((SCRIPTS[call[1]], words, whole and not re.search(r"<\w+>|\.\.\.", call[2])))
    return out


def ask(calls: list[tuple[str, list[str], bool]]) -> list[str]:
    done = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps(calls), capture_output=True, text=True, cwd=REPO)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_scripts_take_every_command_the_guides_print():
    found = [(guide.relative_to(REPO).as_posix(), *call) for pattern in GUIDES for guide in sorted(REPO.glob(pattern))
             for call in printed(guide.read_text(encoding="utf-8"))]  # fmt: skip
    wrong = [f"{guide}: {script} {shlex.join(words)}\n    {said}"
             for (guide, script, words, _), said in zip(found, ask([f[1:] for f in found]), strict=True) if said]  # fmt: skip
    assert not wrong, "these commands do not work as printed:\n" + "\n".join(wrong)
    whole = [f"{script} {shlex.join(words)}" for _, script, words, whole in found if whole]
    assert "scripts/film_day.py import --day 1 --consent-ref consent-2027-01-05" in whole and len(whole) >= 20


def test_a_wrong_command_is_found():
    text = """
Run `scripts/film_day.py import --split test`, or `film_day.py film --day 2` (only a part of the command), or
`scripts/run_bench.sh
   --clip backup`.
```bash
.venv/bin/python scripts/film_day.py film \\
  --day 4 --setup 1   # there is no day 4
training/.venv/bin/python training/data/import_footage.py --not-looked-at
.venv/bin/python scripts/check_clips.py --day <day>
```
"""
    calls = printed(text)
    assert calls == [
        ("scripts/film_day.py", ["film", "--day", "4", "--setup", "1"], True),
        ("scripts/check_clips.py", ["--day", "<day>"], False),
        ("scripts/film_day.py", ["import", "--split", "test"], False),
        ("scripts/film_day.py", ["film", "--day", "2"], False),
        ("scripts/bench.py", ["--clip", "backup"], False),
    ]
    day_4, *fine, split, part, clip = ask(calls)
    assert "argument --day" in day_4 and split == "unknown option --split"
    assert [*fine, part, clip] == ["", "", ""]
