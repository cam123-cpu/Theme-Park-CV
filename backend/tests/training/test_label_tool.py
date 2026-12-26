"""Label tool (training/label_tool/server.py): belt task, re-import, exclusions shared by one picture."""

from __future__ import annotations

import importlib
import json
import re
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

TRAINING = Path(__file__).resolve().parents[3] / "training"
MODULES = ("common", "import_footage", "server")
META = {"ride": "mock", "day": "2027-01-05", "camera_name": "cam1", "split": "train", "consent_ref": "c-1"}


RIDERS = {"S1": (60.0, 30.0, 240.0, 248.0), "S2": (360.0, 30.0, 540.0, 248.0)}  # fake people, 640x360 frame


class FakeDetector:
    """Stands in for the person detector: one rider in each seat."""

    def detect(self, frame):
        from app.vision.detectors import Detection

        return [Detection("person", 0, 0.9, b) for b in RIDERS.values()]


class FakePose:
    """Stands in for MediaPipe: both wrists in front of the rider, well inside the seat."""

    name = "fake-pose"

    def estimate(self, frame, bbox):
        from app.domain.models import Keypoint

        x = bbox[0]
        return [Keypoint(name="left_wrist", x=x + 60, y=180, confidence=0.9),
                Keypoint(name="right_wrist", x=x + 120, y=190, confidence=0.9)]  # fmt: skip


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """The server on a free port, with 8 imported fake seat crops in a temporary folder."""
    for d in ("data", "label_tool"):
        monkeypatch.syspath_prepend(str(TRAINING / d))
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    srv, imp = importlib.import_module("server"), importlib.import_module("import_footage")
    imp.C.add_backend_to_path()
    monkeypatch.setattr(imp.C, "REPO", tmp_path)
    monkeypatch.setattr(imp.C, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(srv, "REPO", tmp_path)
    monkeypatch.setattr(srv, "DATA_ROOT", tmp_path / "data" / "train")
    monkeypatch.setattr(srv, "LOG", tmp_path / "log.jsonl")

    clip, seats = tmp_path / "clip.mp4", tmp_path / "seats.json"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for i in range(40):  # every picture is different: exact copies are not listed
        frame = np.full((360, 640, 3), 60 + 2 * i, np.uint8)
        frame[:, 300:] += 90
        w.write(frame)
    w.release()
    box = [[50, 50], [250, 50], [250, 250], [50, 250]]
    seats.write_text(json.dumps({"width": 640, "height": 360, "seats": {"S1": box, "S2": [[x + 300, y] for x, y in box]}}))
    camera = imp.load_camera(seats, None)

    http = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    class Tool:
        url = f"http://127.0.0.1:{http.server_port}"
        read = staticmethod(imp.C.read_manifest)
        write = staticmethod(imp.C.write_manifest)

        def run_import(self, phone=False):
            tools = {"detector": FakeDetector(), "pose": FakePose()} if phone else {}
            imp.import_clip(clip, camera, state="LOCKED", belt_state="BUCKLED", **META, **tools)

        def get(self, path):
            with urllib.request.urlopen(self.url + path) as r:
                return r.read()

        def post(self, **body):
            req = urllib.request.Request(self.url + "/api/label", data=json.dumps(body).encode())
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())

        def log(self):
            return [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]

    t = Tool()
    t.run_import()
    yield t
    http.shutdown()
    http.server_close()
    for name in MODULES:
        sys.modules.pop(name, None)


def test_belt_labels_are_saved_and_survive_a_second_import(tool):
    d = json.loads(tool.get("/api/items?task=belt"))
    assert d["labels"] == ["UNBUCKLED", "BUCKLED", "no_belt_visible", "unsure"] and len(d["items"]) == 8
    ids = [i["id"] for i in d["items"]]
    assert tool.get(f"/img?task=belt&id={ids[0]}")[:4] == b"\x89PNG"
    answers = dict(zip(ids, d["labels"] * 2, strict=True))
    for rid, label in answers.items():
        assert tool.post(task="belt", id=rid, label=label)["ok"]
    tool.run_import()
    rows = tool.read("belt")
    assert {r["id"]: r["label"] for r in rows} == answers and {r["label_source"] for r in rows} == {"human"}
    assert {r["label_source"] for r in tool.read("restraint")} == {"staged"}  # the bar was not touched


def test_a_bar_label_is_refused_for_a_belt(tool):
    with pytest.raises(urllib.error.HTTPError) as e:
        tool.post(task="belt", id=tool.read("belt")[0]["id"], label="LOCKED")
    assert e.value.code == 400


@pytest.mark.parametrize(("task", "other"), [("restraint", "belt"), ("belt", "restraint")])
def test_excluding_a_picture_holds_in_both_lists(tool, task, other):
    rid = tool.read(task)[0]["id"]
    excluded = lambda t: {r["id"]: r["excluded"] for r in tool.read(t) if "excluded" in r}  # noqa: E731
    tool.post(task=task, id=rid, exclude="human_excluded")
    assert excluded(task) == excluded(other) == {rid: "human_excluded"}
    tool.run_import()
    assert excluded(task) == excluded(other) == {rid: "human_excluded"}
    tool.post(task=task, id=rid, exclude="")
    assert excluded(task) == excluded(other) == {}
    assert [(e["task"], e["exclude"]) for e in tool.log()] == [
        (task, "human_excluded"), (other, "human_excluded"), (task, ""), (other, "")]  # fmt: skip


def test_unexcluding_keeps_a_different_exclusion_in_the_other_list(tool):
    rows = tool.read("belt")
    rows[0]["excluded"] = "child_subject"
    tool.write("belt", rows)
    tool.post(task="restraint", id=rows[0]["id"], exclude="human_excluded")
    tool.post(task="restraint", id=rows[0]["id"], exclude="")
    assert tool.read("belt")[0]["excluded"] == "child_subject"


def test_page_offers_exactly_the_labels_the_server_accepts(tool):
    page = tool.get("/").decode()
    keys = page.split("const KEYS = {")[1].split("};")[0]
    for task in ("restraint", "belt", "phone"):
        shown = re.findall(r'\["\d","(\w+)"\]', re.search(rf"^  {task}: (.*)$", keys, re.M)[1])
        assert sorted(shown) == sorted(json.loads(tool.get(f"/api/items?task={task}"))["labels"])
        assert f"<option>{task}</option>" in page


@pytest.mark.parametrize("task", ["restraint", "belt"])
def test_excluding_a_seat_picture_excludes_the_wrist_pictures_of_that_seat_and_frame(tool, task):
    """The person in that seat may not have given consent: their hands must go too, and nothing else."""
    tool.run_import(phone=True)
    phone = tool.read("phone")
    assert len(phone) == 8 and {r["seat_id"] for r in phone} == {"S1", "S2"}
    seat = next(r for r in tool.read(task) if r["seat_id"] == "S1" and r["clip_time_s"] == 1.0)
    wrist = next(r["id"] for r in phone if r["seat_crop_id"] == seat["id"])
    excluded = lambda t: {r["id"]: r["excluded"] for r in tool.read(t) if "excluded" in r}  # noqa: E731

    tool.post(task=task, id=seat["id"], exclude="human_excluded")
    assert excluded("phone") == {wrist: "human_excluded"}  # not S2 in that frame, not S1 in other frames
    assert excluded("restraint") == excluded("belt") == {seat["id"]: "human_excluded"}
    assert not any(i["id"] == wrist for i in json.loads(tool.get("/api/items?task=phone"))["items"]
                   if not i["excluded"])  # fmt: skip
    tool.run_import(phone=True)  # importing again keeps it excluded
    assert excluded("phone") == {wrist: "human_excluded"}
    assert ("phone", wrist, "human_excluded", task) in [(e["task"], e["id"], e["exclude"], e.get("via")) for e in tool.log()]

    tool.post(task=task, id=seat["id"], exclude="")
    assert excluded("phone") == excluded("restraint") == excluded("belt") == {}


def test_excluding_a_wrist_picture_leaves_the_seat_picture(tool):
    tool.run_import(phone=True)
    wrist = tool.read("phone")[0]
    tool.post(task="phone", id=wrist["id"], exclude="human_excluded")
    assert not any("excluded" in r for t in ("restraint", "belt") for r in tool.read(t))
    assert [r["id"] for r in tool.read("phone") if "excluded" in r] == [wrist["id"]]


def test_unexcluding_a_seat_keeps_a_different_exclusion_on_the_wrist(tool):
    tool.run_import(phone=True)
    phone = tool.read("phone")
    phone[0]["excluded"] = "broken_crop"
    tool.write("phone", phone)
    seat_id = phone[0]["seat_crop_id"]
    tool.post(task="restraint", id=seat_id, exclude="human_excluded")
    assert tool.read("phone")[0]["excluded"] == "broken_crop"
    tool.post(task="restraint", id=seat_id, exclude="")
    assert tool.read("phone")[0]["excluded"] == "broken_crop"


def test_phone_labels_survive_a_second_import(tool):
    tool.run_import(phone=True)
    ids = [i["id"] for i in json.loads(tool.get("/api/items?task=phone"))["items"]]
    assert tool.get(f"/img?task=phone&id={ids[0]}")[:4] == b"\x89PNG"
    answers = dict(zip(ids, ["phone", "no_phone"] * 4, strict=True))
    for rid, label in answers.items():
        assert tool.post(task="phone", id=rid, label=label)["ok"]
    tool.run_import(phone=True)
    rows = tool.read("phone")
    assert {r["id"]: r["label"] for r in rows} == answers and {r["label_source"] for r in rows} == {"human"}
