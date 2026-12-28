"""scripts/delete_pictures.py: the pictures the demo saved really go, and only those."""

from __future__ import annotations

import ast
import builtins
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.api.routes_video import STORED_NAME_RE, _unique_upload_name
from app.domain.models import RunMode, RunSummary
from app.storage.db import Database

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import delete_pictures as dp  # noqa: E402
import record  # noqa: E402

UPLOAD = "20261226-101500-0a1b2c3d-queue.mp4"


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data folder like the real one after a demo: a log with 3 pictures, an upload, a filmed clip, the keys."""
    monkeypatch.setattr(dp, "FOOTAGE", tmp_path / "footage")
    monkeypatch.setenv("CTD_DB_PATH", str(tmp_path / "ctd.sqlite3"))
    monkeypatch.setenv("CTD_UPLOAD_DIR", str(tmp_path / "uploads"))
    for name in (f"uploads/{UPLOAD}", "uploads/my own clip.mp4", "footage/day1_setup01_bar-up.mp4", "keys/audit.key", "bench/camera.json"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x" * 1000)
    db = Database(tmp_path / "ctd.sqlite3")
    run = RunSummary(run_id="r1", mode=RunMode.VIDEO, scenario_id=None, started_at=1.0, config_hash="h", source_version="v")
    db.insert_run(run, {})
    for i in range(3):
        db.insert_snapshot(f"s{i}", "r1", i, float(i), "{}", b"picture" * 1000)
    db.insert_snapshot("s3", "r1", 3, 3.0, "{}", None)  # a simulator snapshot has no picture
    db.close()
    return tmp_path


def files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def answer(monkeypatch, what):
    def reply(_question):
        if isinstance(what, type):
            raise what
        return what() if callable(what) else what

    monkeypatch.setattr(builtins, "input", reply)


def test_yes_deletes_the_log_and_the_uploads_and_nothing_else(data, monkeypatch, capsys):
    before = files(data)
    answer(monkeypatch, " Yes ")
    assert dp.main([]) == 0
    assert before - files(data) == {"ctd.sqlite3", f"uploads/{UPLOAD}"}
    said = capsys.readouterr().out
    assert "3 pictures from 1 run, with the event log" in said and f"1 uploaded clip, not blurred: {UPLOAD}" in said
    assert "Not touched: 1 file" in said and "Not touched: 1 filmed clip" in said
    assert dp.main([]) == 0
    said = capsys.readouterr().out  # where it looked, because the demo may have used another place or still run
    assert f"No saved pictures in {data / 'ctd.sqlite3'} and no uploaded clips in {data / 'uploads'}" in said
    assert "press Ctrl+C in every window that runs it" in said and "Deleted" not in said
    assert "ctd.sqlite3" not in files(data), "looking must not make a new empty log"


@pytest.mark.parametrize("name", [f"{record.BACKUP}.mp4", f"{record.BACKUP}.part.mp4"])
def test_the_backup_clip_is_named_until_it_is_gone(data, capsys, name):
    """The consent form says that it is deleted after the demo. This command may also run after a rehearsal, so it only
    says so. When the computer went off while it was filmed, half a clip with people in it is left (".part")."""
    clip = data / "footage" / name
    clip.write_bytes(b"x")
    for _ in range(2):  # also when there is nothing else to delete any more
        assert dp.main(["--yes"]) == 0
        said = capsys.readouterr().out
        assert f"Still there: the backup clip {clip}. After the demo, delete this file too." in said
        assert "Not touched: 1 filmed clip in" in said, "the backup clip is not one of the filming days"
        assert clip.is_file()
    clip.unlink()
    assert dp.main(["--yes"]) == 0
    assert "Still there" not in capsys.readouterr().out


@pytest.mark.parametrize("what", ["", "y", "no", "yes please", EOFError, KeyboardInterrupt])
def test_anything_but_yes_deletes_nothing(data, monkeypatch, capsys, what):
    before = files(data)
    answer(monkeypatch, what)
    assert dp.main([]) == 1
    assert files(data) == before and "Nothing was deleted" in capsys.readouterr().out
    assert dp.count(data / "ctd.sqlite3") == (3, 1)


def test_pictures_that_a_crash_left_in_the_wal_file_go_too(data, monkeypatch):
    """The app was killed: its newest pictures are only in the "-wal" file."""
    kill = (
        "import os, sys; from app.storage.db import Database; db = Database(sys.argv[1]);"
        "db.insert_snapshot('new', 'r1', 9, 9.0, '{}', b'newest' * 1000); os._exit(9)"
    )
    subprocess.run([sys.executable, "-c", kill, str(data / "ctd.sqlite3")], cwd=REPO / "backend")
    assert "ctd.sqlite3-wal" in files(data)
    answer(monkeypatch, "yes")
    assert dp.main([]) == 0
    assert not [f for f in files(data) if f.startswith("ctd.sqlite3")]


def test_what_is_left_of_a_log_without_its_main_file_goes_too(data, capsys):
    (data / "ctd.sqlite3").rename(data / "ctd.sqlite3-wal")  # after deleting only "ctd.sqlite3" by hand
    assert dp.main(["--yes"]) == 0
    assert not [f for f in files(data) if f.startswith("ctd.sqlite3")]
    said = capsys.readouterr().out
    assert "cannot be counted" in said and "0 pictures" not in said


@pytest.mark.parametrize("left", ["the rest of the log", "an upload"])
def test_without_the_main_file_it_does_not_promise_that_every_picture_is_gone(data, capsys, left):
    """Somebody deleted "ctd.sqlite3" by hand while the app ran. The app goes on showing its pictures, and nothing on the
    disk tells. It said "0 pictures from 0 runs" and "Deleted."."""
    (data / "ctd.sqlite3").unlink()
    if left == "the rest of the log":
        (data / "ctd.sqlite3-wal").write_bytes(b"newest pictures")
        (data / "uploads" / UPLOAD).unlink()
    assert dp.main(["--yes"]) == 0
    said = capsys.readouterr().out
    assert f"Deleted. {dp.MAY_STILL_RUN}" in said and "press Ctrl+C in every window" in dp.MAY_STILL_RUN
    assert not [f for f in files(data) if f.startswith("ctd.sqlite3") or f == f"uploads/{UPLOAD}"]


def test_after_a_normal_deletion_there_is_no_such_doubt(data, capsys):
    assert dp.main(["--yes"]) == 0
    assert "Deleted.\n" in capsys.readouterr().out


def test_a_damaged_log_can_still_be_deleted(data, capsys):
    (data / "ctd.sqlite3").write_bytes(b"no database " * 1000)
    assert dp.main(["--yes"]) == 0
    assert "damaged" in capsys.readouterr().out and "ctd.sqlite3" not in files(data)


def test_a_copy_started_while_the_question_stood_there_is_noticed(data, monkeypatch, capsys):
    started = []
    before = files(data)
    answer(monkeypatch, lambda: started.append(Database(data / "ctd.sqlite3")) or "yes")
    assert dp.main([]) == 1
    started[0].close()
    assert before <= files(data) and "still running" in capsys.readouterr().err


def test_what_was_saved_while_the_question_stood_there_is_shown_first(data, monkeypatch, capsys):
    """The demo ran again in another window, and somebody uploaded a clip there. It said "Deleted.", but the new clip
    stayed on the disk."""
    late = data / "uploads" / UPLOAD.replace("queue", "late")
    questions = []

    def reply():
        questions.append(files(data))
        if len(questions) == 1:
            late.write_bytes(b"x")
        return "yes"

    answer(monkeypatch, reply)
    assert dp.main([]) == 0
    said = capsys.readouterr().out
    assert len(questions) == 2 and f"uploads/{UPLOAD}" in questions[1], "nothing goes before the second yes"
    assert said.index("ran again in the meantime") < said.index(late.name) < said.index("Deleted.")
    assert not {"ctd.sqlite3", f"uploads/{UPLOAD}", f"uploads/{late.name}"} & files(data)


def test_no_to_the_second_question_deletes_nothing(data, monkeypatch, capsys):
    late = data / "uploads" / UPLOAD.replace("queue", "late")
    answers = iter(["yes", "no"])
    answer(monkeypatch, lambda: late.write_bytes(b"x") and next(answers))
    before = files(data) | {f"uploads/{late.name}"}
    assert dp.main([]) == 1 and files(data) == before and "Nothing was deleted" in capsys.readouterr().out


def test_a_new_demo_starts_with_the_old_key(data):
    """The key and its signed list of runs stay, so the next run can still be signed."""
    db = Database(data / "ctd.sqlite3")
    key = db.audit_key().key_id
    db.close()
    assert dp.main(["--yes"]) == 0
    db = Database(data / "ctd.sqlite3")
    assert db.audit_key().key_id == key and db.list_run_ids() == []
    db.close()


def test_the_launcher_line(data, monkeypatch):
    """It names an uploaded clip too: that one is a whole video, and nobody in it is blurred."""
    line = dp.saved_line()
    assert line.startswith("Saved on this computer: 3 pictures of what the camera saw and 1 uploaded clip, not blurred (")
    assert line.endswith(f"). To delete them: {dp.COMMAND}")
    (data / "uploads" / UPLOAD).rename(data / "clip.mp4")
    assert dp.saved_line().startswith("Saved on this computer: 3 pictures of what the camera saw (")
    db = Database(data / "ctd.sqlite3")
    db.delete_run("r1", reason="retention")
    db.close()
    assert dp.saved_line() is None, "nothing saved: nothing to say"
    monkeypatch.setenv("CTD_DB_PATH", str(data / "none.sqlite3"))
    assert dp.saved_line() is None and "none.sqlite3" not in files(data)
    (data / "clip.mp4").rename(data / "uploads" / UPLOAD)
    assert dp.saved_line() == f"Saved on this computer: 1 uploaded clip, not blurred (0.0 MB). To delete them: {dp.COMMAND}"


def test_the_launcher_line_when_the_log_is_damaged(data):
    (data / "ctd.sqlite3").write_bytes(b"not a database, with pictures" * 1000)
    line = dp.saved_line()
    assert "damaged event log, which cannot be counted and 1 uploaded clip, not blurred" in line


@pytest.mark.skipif(sys.platform == "win32", reason="links need a special right on Windows")
def test_a_link_to_the_log_deletes_the_real_one(data, capsys):
    """It said "Deleted." and had only removed the link."""
    real = data / "elsewhere.sqlite3"
    (data / "ctd.sqlite3").rename(real)
    (data / "ctd.sqlite3").symlink_to(real)
    assert dp.main(["--yes"]) == 0 and "Deleted." in capsys.readouterr().out
    assert not real.exists() and dp.saved_line() is None


def test_paths_and_names_are_the_ones_the_app_uses(monkeypatch):
    assert dp.UPLOADED.pattern == STORED_NAME_RE.pattern and dp.UPLOADED.match(_unique_upload_name("a.mp4"))
    monkeypatch.delenv("CTD_DB_PATH", raising=False)
    monkeypatch.delenv("CTD_UPLOAD_DIR", raising=False)
    assert dp.database() == REPO / "data" / "ctd.sqlite3" and dp.upload_folder() == REPO / "data" / "uploads"
    monkeypatch.setenv("CTD_DB_PATH", "../data/second.sqlite3")  # the app itself runs in backend/
    assert dp.database().resolve() == REPO / "data" / "second.sqlite3"


def test_the_python_that_a_mac_brings_along_can_run_it():
    ast.parse((REPO / "scripts" / "delete_pictures.py").read_text(encoding="utf-8"), feature_version=(3, 9))


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_the_real_demo_blocks_the_deletion_until_it_is_stopped(tmp_path):
    if not (REPO / "sample_data" / "synthetic_station.mp4").is_file():
        pytest.skip("sample clip missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "CTD_DB_PATH": str(tmp_path / "t.sqlite3"), "CTD_UPLOAD_DIR": str(tmp_path / "uploads")}

    def delete():
        return subprocess.run([sys.executable, "scripts/delete_pictures.py", "--yes"], cwd=REPO, env=env, capture_output=True, text=True)

    log = tmp_path / "log.txt"
    with log.open("w") as out:
        p = subprocess.Popen(
            [sys.executable, "scripts/bench.py", "--sample", "synthetic_station", "--port", str(port), "--no-browser"],
            cwd=REPO, stdout=out, stderr=out, start_new_session=True, env=env,
        )  # fmt: skip
    try:
        end = time.monotonic() + 60
        while "Bench demo:" not in log.read_text() or not dp.count(tmp_path / "t.sqlite3")[0]:
            assert p.poll() is None and time.monotonic() < end, log.read_text()
            time.sleep(0.2)
        refused = delete()
        assert refused.returncode == 1 and "still running" in refused.stderr
        assert (tmp_path / "t.sqlite3").is_file() and p.poll() is None
        p.send_signal(signal.SIGINT)
        assert p.wait(20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    assert "Saved on this computer: " in log.read_text() and dp.COMMAND in log.read_text(), log.read_text()
    done = delete()
    assert done.returncode == 0 and "Deleted." in done.stdout, done.stdout + done.stderr
    assert not list(tmp_path.glob("t.sqlite3*"))
