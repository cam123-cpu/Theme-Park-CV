"""start-demo.command: the file that starts the bench demo with a double-click on a Mac."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
STARTER = REPO / "start-demo.command"


@pytest.mark.skipif(sys.platform == "win32", reason="the file is for a Mac")
def test_it_starts_the_demo_of_its_own_folder_from_anywhere(tmp_path):
    """Finder starts it in the home folder, not in the project, and a folder name may have spaces."""
    project = tmp_path / "my projects" / "Theme-Park-CV"
    (project / "scripts").mkdir(parents=True)
    shutil.copy(STARTER, project)
    fake = project / "scripts" / "run_bench.sh"
    fake.write_text('#!/bin/bash\necho "in $PWD with $*"\nexit 7\n', encoding="utf-8")
    fake.chmod(0o755)
    done = subprocess.run([project / STARTER.name, "--camera", "1"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert done.stdout.strip() == f"in {os.path.realpath(project)} with --camera 1" or done.stdout.strip() == f"in {project} with --camera 1"
    assert done.returncode == 7


def test_a_mac_can_run_it_after_a_clone():
    """Without the permission in git, or with Windows line ends, a double-click only shows an error."""
    listed = subprocess.run(["git", "ls-files", "-s", STARTER.name], cwd=REPO, capture_output=True, text=True).stdout
    if not listed:
        pytest.skip("not a git checkout")
    assert listed.startswith("100755 ")
    said = subprocess.run(["git", "check-attr", "eol", STARTER.name], cwd=REPO, capture_output=True, text=True).stdout
    assert said.strip().endswith("eol: lf")
