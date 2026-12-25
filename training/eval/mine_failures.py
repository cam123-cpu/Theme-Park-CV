"""Hard-negative mining helper: where does a restraint model fail?

    training/.venv/Scripts/python training/eval/mine_failures.py --model data/runs/r2/restraint_classifier.onnx \
        --name r2 [--split train]

* REAL crops of --split (default train: mining on val/test would leak the selection / test sets):
  confusion + a contact sheet of the misclassified crops (true -> predicted) at
  training/eval/reports/failures_<name>.png, to decide which synthetic conditions to up-weight.
* SYNTHETIC val crops: error rate per render condition (view, restraint type, arm pose, dark,
  glare, low resolution, occlusion ...), from the generator's labels.jsonl metadata.
Output JSON: training/eval/reports/failures_<name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402
from eval_restraint import REPORTS, onnx_probs  # noqa: E402

from eval.metrics import confusion  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--split", choices=C.SPLITS, default="train")
    ap.add_argument("--synth", type=Path, default=C.REPO / "data" / "synth" / "restraint" / "r1")
    a = ap.parse_args()
    model = a.model if a.model.is_absolute() else C.REPO / a.model
    net = C.load_onnx(model)
    out: dict = {"name": a.name, "real_split": a.split}
    stats: dict = {}
    real = C.load_real("restraint", splits=(a.split,), stats=stats)[a.split]
    if real and a.split == "test":  # noted before anything is scored, so a crash cannot hide it
        print("WARNING: this looks at the TEST pictures and is counted as a use of the test split. If you change a model "
              "after seeing the mistakes, you need a new test day.", flush=True)
        C.append_history({"kind": "test_use", "by": "mine_failures.py", "task": "restraint", "name": a.name,
                          "model_sha256": net.sha256, "manifest_sha256": stats["manifest"]["sha256"],
                          "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if real:
        y = np.array([s.y for s in real])
        p = onnx_probs(net, real)
        pred = p.argmax(1)
        out["real_confusion"] = confusion(y, pred, len(C.R_CLASSES)).tolist()
        bad = [i for i in np.argsort(-p.max(1)) if pred[i] != y[i]][:60]
        tiles = []
        for i in bad:
            t = cv2.resize(C.read_image(real[i]), (128, 128))
            cv2.putText(t, f"{C.R_CLASSES[y[i]][:4]}>{C.R_CLASSES[pred[i]][:4]} {p[i].max():.2f}", (2, 12), 0, 0.38, (0, 255, 255), 1)
            tiles.append(t)
        if tiles:
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 10)
            sheet = np.vstack([np.hstack(tiles[r : r + 10]) for r in range(0, len(tiles), 10)])
            cv2.imwrite(str(REPORTS / f"failures_{a.name}.png"), sheet)
        out["real_failures"] = [{"id": real[i].rid, "true": C.R_CLASSES[y[i]], "pred": C.R_CLASSES[pred[i]],
                                 "p": round(float(p[i].max()), 3)} for i in bad]
    _, syn_va = C.load_synth([a.synth if a.synth.is_absolute() else C.REPO / a.synth])
    syn_va = syn_va[:1000]
    meta = {json.loads(x)["path"]: json.loads(x) for x in (Path(syn_va[0].path).parent / "labels.jsonl").read_text().splitlines()} if syn_va else {}
    if syn_va:
        ps = onnx_probs(net, syn_va)
        err = ps.argmax(1) != np.array([s.y for s in syn_va])
        by: dict[str, list] = defaultdict(list)
        for s, e in zip(syn_va, err, strict=False):
            m = meta[s.rid]
            for key in ("view", "restraint", "arm_pose", "label", "bg"):
                by[f"{key}={m.get(key)}"].append(e)
            by[f"dark={bool(m.get('dark'))}"].append(e)
            by[f"glare={bool(m.get('glare'))}"].append(e)
            by[f"lowres={m.get('src_px', 999) < 70}"].append(e)
            by[f"occluded={m.get('restraint_visible_frac', 1) < 0.8}"].append(e)
        out["synthetic_val_error_by_condition"] = {k: {"n": len(v), "err": round(float(np.mean(v)), 3)} for k, v in sorted(by.items())}
        out["synthetic_val_error"] = float(err.mean())
    (REPORTS / f"failures_{a.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "real_failures"}, indent=1))


if __name__ == "__main__":
    main()
