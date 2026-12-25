"""What a model was trained on, as far as the summary.json of its run can tell (stdlib only).

"Not known" is never read as "not trained on it": every doubt gives None, and the caller has to say so.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from train.safe_io import UnsafeData, json_records

FRESH = ("imagenet", "random")  # "init" of a run that did not start from another model of ours


def read_record(model: Path, model_sha256: str, runs: Path | None = None) -> dict | None:
    """The summary.json about exactly this file: beside the model, else in ``runs`` (models/ holds plain copies).
    One that names another model is not used."""
    for p in [model.parent / "summary.json", *(sorted(runs.glob("*/summary.json")) if runs else [])]:
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        # a file beside the model without a hash may only make us more careful, see trained_on
        if isinstance(s, dict) and (s.get("onnx_sha256") == model_sha256 or
                                    (p.parent == model.parent and "onnx_sha256" not in s)):
            return s
    return None


def _folders(record: dict, repo: Path) -> list[Path]:
    return [(repo / str(d).replace("\\", "/")).resolve() for d in record["data"]["synth_dirs"]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trained_on(record: dict | None, folder: Path, labels_sha256: str, repo: Path) -> bool | None:
    """Was the model trained on this synthetic folder, or on a copy of it? None when that cannot be known."""
    try:
        dirs, hashes = _folders(record, repo), record["data"].get("synth_labels_sha256")
        if folder.resolve() in dirs:
            return True
        if hashes is None:  # the lap bar trainer did not write them down: look at the folders themselves
            hashes = [_sha256(d / "labels.jsonl") for d in dirs]
        if labels_sha256 in hashes:
            return True
        # training that went on from another model of ours: this record does not say what that one saw
        return False if "onnx_sha256" in record and record.get("init", "imagenet") in FRESH else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def held_out_share(record: dict, default: float, folder_sha256: str, repo: Path) -> tuple[float, bool]:
    """(share of a folder kept out of training, was that checked). The number of crops the run trained on must fit the
    share, or crops the model has learned would be reported as new to it."""
    data = record["data"]
    share = data.get("synth_val_frac", default)
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 1:
        raise SystemExit("the summary.json of this model has no usable synth_val_frac; nothing scored")
    hashes = data.get("synth_labels_sha256")
    if hashes and folder_sha256 not in hashes:
        raise SystemExit("this synthetic folder has changed since the model was trained on it, so nobody can tell which "
                         "crops were kept out of training; nothing scored")
    if type(data.get("n_synth_train")) is not int:
        return share, False
    kept = used = 0
    try:
        for d in _folders(record, repo):
            for r in json_records((d / "labels.jsonl").read_bytes(), "labels.jsonl"):
                out = r["idx"] % 100 < share * 100  # the rule of common.load_synth
                kept, used = kept + out, used + (not out)
    except (OSError, UnsafeData, KeyError, TypeError):
        return share, False  # a folder is not on this computer any more
    if used != data["n_synth_train"] or data.get("n_synth_val", kept) != kept:
        raise SystemExit(f"the model was trained on {data['n_synth_train']} drawn crops, but keeping out {share:.0%} would leave {used}: "
                         "the run kept another part out, so some crops here would be ones it has learned; nothing scored")
    return share, "onnx_sha256" in record
