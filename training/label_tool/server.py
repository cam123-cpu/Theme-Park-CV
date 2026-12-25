"""Tiny local label-verification tool for the training-data manifests (stdlib only).

    .venv/Scripts/python training/label_tool/server.py [--port 8765]
    then open http://127.0.0.1:8765/

Shows the crops of training/data/{restraint,belt,phone}_manifest.jsonl one by one; a keypress
sets the label and writes it back with label_source "human" (plus labeled_at). Every change is
also appended to training/data/human_label_log.jsonl (audit trail). Binds to 127.0.0.1 only and
serves only image files that are listed in a manifest and live under data/train/.

Do not run the dataset builders (training/data/*.py) while labelling: both rewrite the manifest.
The server re-reads the manifest before every write, so labels made in another tab survive.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import urllib.parse
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
from common import (  # noqa: E402
    BELT_LABELS,
    DATA_ROOT,
    MANIFEST_DIR,
    PHONE_LABELS,
    REPO,
    RESTRAINT_LABELS,
    read_manifest,
    write_manifest,
)

TASKS = {"restraint": RESTRAINT_LABELS, "belt": BELT_LABELS, "phone": PHONE_LABELS}
LOG = MANIFEST_DIR / "human_label_log.jsonl"
_lock = threading.Lock()


def _summary(rec: dict) -> dict:
    keys = ("id", "path", "label", "label_source", "source", "source_url", "author", "license", "split",
            "parent_image_id", "excluded", "label_note", "crop_method", "neg_kind", "held_object")  # fmt: skip
    return {k: rec.get(k) for k in keys}


def _log(entry: dict) -> None:
    with LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")


def _same_picture(task: str, rec: dict, other: str, r: dict) -> bool:
    """The same picture in another list, or a wrist crop cut from this seat picture (same seat, same frame)."""
    if r["path"] == rec["path"]:
        return True
    return other == "phone" and task != "phone" and r.get("seat_crop_id") == rec["id"]


def _exclude_same_picture(task: str, rec: dict, was: str | None, now: str) -> None:
    """A seat crop is one picture listed for both the bar and the belt, and its rider's wrist crop comes
    from the same frame. Excluding it (for example, the person may not be used) must hold for all of
    them; un-excluding undoes only that same exclusion. Excluding a wrist crop leaves the seat crop."""
    new = rec.get("excluded")
    for other in TASKS:
        if other == task:
            continue
        rows = read_manifest(other)
        hits = [r for r in rows if _same_picture(task, rec, other, r) and r.get("excluded") == (None if new else was)]
        if not hits or new == was:
            continue
        for r in hits:
            if new:
                r["excluded"] = new
            else:
                r.pop("excluded")
        write_manifest(other, rows)
        for r in hits:
            before = {"label": r.get("label"), "label_source": r.get("label_source"), "excluded": None if new else was}
            _log({"at": now, "task": other, "id": r["id"], "before": before, "label": None, "exclude": new or "",
                  "via": task})  # fmt: skip


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter console
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"))

    def do_GET(self) -> None:
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/items":
            task = q.get("task", ["restraint"])[0]
            if task not in TASKS:
                return self._json({"error": "unknown task"}, 400)
            recs = read_manifest(task)
            return self._json(
                {"task": task, "labels": list(TASKS[task]), "items": [_summary(r) for r in recs]}
            )
        if u.path == "/img":
            task = q.get("task", [""])[0]
            rid = q.get("id", [""])[0]
            if task not in TASKS:
                return self._json({"error": "unknown task"}, 400)
            rec = next((r for r in read_manifest(task) if r["id"] == rid), None)
            if rec is None:
                return self._json({"error": "not found"}, 404)
            p = (REPO / rec["path"]).resolve()
            if DATA_ROOT.resolve() not in p.parents or not p.is_file():
                return self._json({"error": "image missing"}, 404)
            return self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "image/jpeg")
        return self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if urllib.parse.urlparse(self.path).path != "/api/label":
            return self._json({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length") or 0)
        if n > 10_000:
            return self._json({"error": "too large"}, 413)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        task, rid = body.get("task"), body.get("id")
        if task not in TASKS:
            return self._json({"error": "unknown task"}, 400)
        label = body.get("label")
        exclude = body.get("exclude")  # string reason, or "" to un-exclude
        if label is not None and label not in TASKS[task]:
            return self._json({"error": f"label must be one of {TASKS[task]}"}, 400)
        with _lock:
            recs = read_manifest(task)
            rec = next((r for r in recs if r["id"] == rid), None)
            if rec is None:
                return self._json({"error": "not found"}, 404)
            before = {
                "label": rec.get("label"),
                "label_source": rec.get("label_source"),
                "excluded": rec.get("excluded"),
            }
            now = datetime.now(UTC).isoformat(timespec="seconds")
            if label is not None:
                rec["label"] = label
                rec["label_source"] = "human"
                rec["labeled_at"] = now
            if exclude is not None:
                if exclude:
                    rec["excluded"] = str(exclude)[:60]
                else:
                    rec.pop("excluded", None)
            write_manifest(task, recs)
            _log({"at": now, "task": task, "id": rid, "before": before, "label": label, "exclude": exclude})
            if exclude is not None:
                _exclude_same_picture(task, rec, before["excluded"], now)
        return self._json({"ok": True, "item": _summary(rec)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"ClearToDispatch label tool on http://127.0.0.1:{a.port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
