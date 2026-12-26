"""Keep the three tracks apart: who owns which file, and who may push which branch. Stdlib only.

    python3 scripts/team.py setup cam     # once per clone: remembers you, installs the pre-push guard
    python3 scripts/team.py check         # is my branch mine, and did I touch only my files?

(Windows: python instead of python3.)

The same check runs before every push (.githooks/pre-push) and on every pull request (CI).
It stops accidents, not someone determined to get around it. Docs: docs/team/CONTRACTS.md.
"""

from __future__ import annotations

import subprocess
import sys

MEMBERS = ("joseph", "cam", "ryan")
PYTHON = "python" if sys.platform == "win32" else "python3"  # a Mac has no "python" command
# Longest matching prefix wins. Anything not listed (app, UI, config, README, scripts) is Joseph's.
OWNERS = {
    "cam": (
        "backend/app/vision/belt.py", "backend/app/vision/restraint.py", "backend/app/vision/phone_classifier.py",
        "backend/app/vision/model_table.py", "backend/app/vision/onnx_guard.py", "backend/tests/models/",
        "backend/tests/vision/test_vision_trained_", "backend/tests/vision/test_vision_onnx_guard.py",
        "training/train/", "training/eval/", "training/synth/", "training/requirements.txt", "docs/MODEL_CARD_",
        "models/README.md",
    ),
    "ryan": (
        "training/data/", "training/label_tool/", "backend/tests/training/", "data/", "sample_data/",
        "scripts/fetch_clips.py", "docs/OWN_FOOTAGE.md", "docs/FILMING.md", "docs/TRAINING_DATA.md",
        "docs/DATA_LABELING_GUIDE.md", "docs/DATA_SOURCES.md",
    ),
}  # fmt: skip


def owner(path: str) -> str:
    hits = [(len(p), who) for who, prefixes in OWNERS.items() for p in prefixes if path.startswith(p)]
    return max(hits)[1] if hits else "joseph"


def problems(member: str, branch: str, files: list[str]) -> list[str]:
    out = []
    if member not in MEMBERS:
        return [f"branch '{branch}' must start with one of: " + ", ".join(f"{m}/" for m in MEMBERS)]
    if not branch.startswith(f"{member}/") or branch == f"{member}/":
        out.append(f"branch '{branch}' is not yours. {member} may only push branches starting with '{member}/'")
    out += [f"{f} belongs to {owner(f)}, not {member}" for f in files if owner(f) != member]
    return out


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def changed(commit: str, base: str = "origin/main") -> list[str]:
    # --no-renames: moving a teammate's file must show up as deleting it
    return [f for f in git("diff", "--name-only", "--no-renames", "-z", f"{base}...{commit}").split("\0") if f]


def me() -> str:
    r = subprocess.run(["git", "config", "ctd.member"], capture_output=True, text=True)
    if r.stdout.strip() not in MEMBERS:
        raise SystemExit(f"Who are you? Run: {PYTHON} scripts/team.py setup joseph|cam|ryan")
    return r.stdout.strip()


def report(found: list[str]) -> int:
    if found:
        print("STOPPED by scripts/team.py:\n  - " + "\n  - ".join(found), file=sys.stderr)
        print("Need a change in someone else's file? Ask them. Do not edit it yourself.", file=sys.stderr)
        return 1
    print("team check: OK")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "setup" and len(argv) == 2 and argv[1] in MEMBERS:
        git("config", "ctd.member", argv[1])
        git("config", "core.hooksPath", ".githooks")
        print(f"You are {argv[1]}. Start with: git switch -c {argv[1]}/work origin/main")
        print(f"Then read docs/team/{argv[1].upper()}.md")
        return 0
    if cmd == "check":
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        return report(problems(me(), branch, changed("HEAD")))
    if cmd == "pre-push":  # stdin: <local ref> <local sha> <remote ref> <remote sha>
        member, found = me(), []
        for line in sys.stdin:
            _, sha, remote_ref, _ = line.split()
            branch = remote_ref.removeprefix("refs/heads/")
            deleting = set(sha) == {"0"}
            found += problems(member, branch, [] if deleting else changed(sha))
        return report(found)
    if cmd == "ci" and len(argv) == 3:  # ci <branch> <base sha>
        return report(problems(argv[1].split("/")[0], argv[1], changed("HEAD", argv[2])))
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
