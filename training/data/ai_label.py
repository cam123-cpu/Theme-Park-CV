"""Helpers for AI-assisted labelling (an assistant viewing crops) of manifest records.

  sheet  render numbered contact sheets of unlabelled crops so they can be viewed in batches:
         ai_label.py sheet --task restraint --source clip --out DIR [--per 20] [--tile 200]
         writes DIR/sheet_000.jpg ... and DIR/sheet_000.json (tile number -> record id)
  apply  write labels from a JSON file {"<id>": "<label>" | ["<label>", "<note>"] | {"exclude": "<reason>"}}
         with label_source "ai_assisted" (never overwrites a "human" label):
         ai_label.py apply --task restraint --file labels.json

ai_assisted labels are UNVERIFIED: verify them with training/label_tool before relying on them.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from common import PHONE_LABELS, REPO, RESTRAINT_LABELS, read_manifest, write_manifest


def sheet(
    task: str,
    source: str | None,
    out: Path,
    per: int,
    tile: int,
    cols: int,
    ids_file: str | None,
    include_labelled: bool,
) -> None:
    recs = read_manifest(task)
    if ids_file:
        want = json.loads(Path(ids_file).read_text(encoding="utf-8"))
        by = {r["id"]: r for r in recs}
        recs = [by[i] for i in want if i in by]
    else:
        recs = [r for r in recs if (include_labelled or r.get("label") is None) and not r.get("excluded")
                and (source is None or r["source"] == source)]  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    rows = (per + cols - 1) // cols
    for s in range(0, len(recs), per):
        batch = recs[s : s + per]
        canvas = np.full((rows * tile, cols * tile, 3), 40, np.uint8)
        mapping = {}
        for k, r in enumerate(batch):
            img = cv2.imread(str(REPO / r["path"]))
            if img is None:
                continue
            h, w = img.shape[:2]
            sc = (tile - 4) / max(h, w)
            img = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
            y0, x0 = (k // cols) * tile + 2, (k % cols) * tile + 2
            canvas[y0 : y0 + img.shape[0], x0 : x0 + img.shape[1]] = img
            cv2.rectangle(canvas, (x0, y0), (x0 + 30, y0 + 22), (0, 0, 0), -1)
            cv2.putText(canvas, str(k), (x0 + 3, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            mapping[k] = r["id"]
        n = s // per
        cv2.imwrite(str(out / f"sheet_{n:03d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / f"sheet_{n:03d}.json").write_text(json.dumps(mapping), encoding="utf-8")
    print(f"{len(recs)} crops -> {(len(recs) + per - 1) // per} sheets in {out}")


def apply(task: str, file: str) -> None:
    allowed = RESTRAINT_LABELS if task == "restraint" else PHONE_LABELS
    labels = json.loads(Path(file).read_text(encoding="utf-8"))
    recs = read_manifest(task)
    by = {r["id"]: r for r in recs}
    now = datetime.now(UTC).isoformat(timespec="seconds")
    n = skipped = 0
    for rid, v in labels.items():
        r = by.get(rid)
        if r is None or r.get("label_source") == "human":
            skipped += 1
            continue
        if isinstance(v, dict) and "exclude" in v:
            r["excluded"] = v["exclude"]
            n += 1
            continue
        lab, note = (v, None) if isinstance(v, str) else (v[0], v[1])
        if lab not in allowed:
            raise SystemExit(f"{rid}: bad label {lab!r}")
        r["label"], r["label_source"], r["labeled_at"] = lab, "ai_assisted", now
        if note:
            r["label_note"] = note
        n += 1
    write_manifest(task, recs)
    print(f"applied {n}, skipped {skipped}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--task", required=True)
    s.add_argument("--source")
    s.add_argument("--out", required=True)
    s.add_argument("--per", type=int, default=20)
    s.add_argument("--tile", type=int, default=200)
    s.add_argument("--cols", type=int, default=5)
    s.add_argument("--ids", help="JSON list of ids (instead of the unlabelled filter)")
    s.add_argument("--include-labelled", action="store_true")
    p = sub.add_parser("apply")
    p.add_argument("--task", required=True)
    p.add_argument("--file", required=True)
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet(a.task, a.source, Path(a.out), a.per, a.tile, a.cols, a.ids, a.include_labelled)
    else:
        apply(a.task, a.file)


if __name__ == "__main__":
    main()
