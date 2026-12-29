"""Reproduce models/restraint_classifier.onnx and models/phone_classifier.onnx from scratch.

    training/.venv/Scripts/python training/train/build_models.py            # full rebuild (hours on CPU)
    training/.venv/Scripts/python training/train/build_models.py --promote-only   # copy existing run outputs

A full rebuild stops if data/runs already holds a run of the same name: the trainers never overwrite one.

Steps (recipe: training/train/recipe.json, the stages that produced the shipped models, now without photo textures):
  1. synthetic restraint datasets (as train_all.py --draw: only those that are not there, and it stops at one that was
     drawn with other settings than the recipe, such as the sets the shipped models were trained on)
  2. restraint training stages (train_restraint.py; later stages initialise from earlier ones)
  3. phone training (train_phone.py)
  4. copy the final ONNX files to models/ (gitignored), write <model>.parity.npz (torch reference
     probabilities for fixed real crops; checked by backend/tests/vision/test_vision_trained_*.py),
     run training/eval/eval_*.py --split test --write-gate on the copies (updates training/eval/gate.json)
  5. print the sha256 / size lines for backend/app/vision/model_table.py LOCAL_MODELS.
CPU training is not bit-reproducible across machines / thread counts: a rebuilt file gets a new
sha256, so it is NOT the pinned file and the backend runs it strictness-only (ungated) until the
table and gate.json are updated with a fresh evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import torch  # noqa: E402
from train import draw as W  # noqa: E402

PY = sys.executable
RECIPE = C.REPO / "training" / "train" / "recipe.json"


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=C.REPO, check=True)


def parity_reference(run_dir: Path, task: str, dest: Path, n: int = 16) -> None:
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    k = len(C.R_CLASSES) if task == "restraint" else len(C.P_CLASSES)
    net = C.make_model(k, pretrained=False)
    net.load_state_dict(C.load_ckpt(run_dir / "best.pt")["state_dict"])
    m = C.Calibrated(net, summ["temperature"]).eval()
    val = C.load_real(task, splits=("val",))["val"]  # never test
    pool = val[:: max(1, len(val) // n)][:n]
    pre = C.preprocess_restraint_crop if task == "restraint" else C.preprocess_phone_crop
    crops = np.stack([cv2.resize(C.read_image(s), (96, 96), interpolation=cv2.INTER_AREA) for s in pool])
    inputs = np.concatenate([pre(c) for c in crops])
    with torch.no_grad():
        probs = m(torch.from_numpy(inputs)).numpy()
    np.savez_compressed(dest, crops=crops, inputs=inputs, torch_probs=probs)


def gate_report_name(task: str, model_sha256: str, manifest: Path) -> str:
    """The report of a gate run is named by the model AND the list of pictures: when the list has changed, the same model gets a new
    report next to the old one (eval_*.py never replaces a report about other data)."""
    return f"final_{task}_{model_sha256[:8]}_{C.sha256_file(manifest)[:8]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote-only", action="store_true", help="skip data generation / training")
    a = ap.parse_args()
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
    if not a.promote_only:
        W.draw(C, recipe, ["restraint"])  # stops when a set that is there was drawn with other settings
        for st in recipe["restraint_stages"]:
            run("training/train/train_restraint.py", *st["args"])
        run("training/train/train_phone.py", *recipe["phone"]["args"])
    models = C.REPO / "models"
    lines = []
    for task, run_name, fname in (("restraint", recipe["restraint_final_run"], "restraint_classifier.onnx"),
                                  ("phone", recipe["phone_final_run"], "phone_classifier.onnx")):
        src = C.RUNS / run_name / fname
        dst = models / fname
        data = src.read_bytes()
        dst.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        parity_reference(C.RUNS / run_name, task, dst.with_suffix(".parity.npz"))
        run(f"training/eval/eval_{task}.py", "--model", str(dst.relative_to(C.REPO)), "--name",
            gate_report_name(task, sha, C.MANIFESTS / f"{task}_manifest.jsonl"), "--split", "test", "--write-gate")
        gate = json.loads((C.REPO / "training" / "eval" / "gate.json").read_text(encoding="utf-8"))["models"][fname]
        if gate["model_sha256"] != sha or C.sha256_file(dst) != sha:
            raise SystemExit(f"{fname} changed while it was being evaluated; run this again")
        lines.append(f'    ModelSpec("{fname}", "", {len(data):_}, "{sha}", ...)')
    print("model_table.LOCAL_MODELS entries:\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
