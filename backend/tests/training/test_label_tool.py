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


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """The server on a free port, with 8 imported fake seat crops in a temporary folder."""
    for d in ("data", "label_tool"):
        monkeypatch.syspath_prepend(str(TRAINING / d))
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    srv, imp = importlib.import_module("server"), importlib.import_module("import_footage")
    monkeypatch.setattr(imp.C, "REPO", tmp_path)
    monkeypatch.setattr(imp.C, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(srv, "REPO", tmp_path)
    monkeypatch.setattr(srv, "DATA_ROOT", tmp_path / "data" / "train")
    monkeypatch.setattr(srv, "LOG", tmp_path / "log.jsonl")

    clip, seats = tmp_path / "clip.mp4", tmp_path / "seats.json"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(40):
        w.write(np.full((360, 640, 3), 90, np.uint8))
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

        def run_import(self):
            imp.import_clip(clip, camera, state="LOCKED", belt_state="BUCKLED", **META)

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
