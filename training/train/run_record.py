"""What a model was trained on, as far as the summary.json of its run can tell (no torch).

"Not known" is never read as "not trained on it": every doubt gives None, and the caller has to say so.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from train import data_checks as D
from train.safe_io import UnsafeData, json_records, picture_size, read_verified

FRESH = ("imagenet", "random")  # "init" of a run that did not start from another model of ours
SEEN = "seen.json"  # in the run's private folder, never in history.jsonl: it holds the ids of the pictures
KEYS = ("sha256", "groups", "parents")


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


def picture_pixels(real: dict[str, list], earlier: dict | None, went_on: bool) -> dict | None:
    """{train, val: hashes of the decoded pictures}, so that a copy with another file hash is still found when the picture
    itself is gone. None when one cannot be read, or when the earlier model has no such list."""
    out = {}
    try:
        for split in ("train", "val"):
            out[split] = set()
            for s in real[split]:
                data = read_verified(Path(s.path), s.sha256)
                picture_size(data)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # as common.read_image
                if img is None:
                    raise UnsafeData("unreadable")
                out[split].add(D.pixels_sha256(img))
        if went_on:
            for split in out:
                out[split] |= set(earlier["pixels"][split])
    except (OSError, UnsafeData, KeyError, TypeError) as e:
        print(f"WARNING: {SEEN} has no list of decoded pictures ({type(e).__name__}); --write-gate refuses this model when one of its "
              "train pictures is gone", flush=True)
        return None
    return {k: sorted(v) for k, v in out.items()}


def write_seen(out: Path, real: dict[str, list], onnx: Path, runs: Path, init: Path | None = None) -> None:
    """Writes down every real picture this model has seen, together with those of the model it went on from (--init).
    "known" is false when that earlier model has no such list; then nobody can say what this one has learned."""
    seen = D.used_pictures({"samples": real})
    trained = D.used_pictures({"samples": {"train": real["train"], "val": []}})
    known, earlier = True, None
    if init is not None:
        earlier = find_seen(init, _sha256(init), runs, "checkpoint_sha256")
        known = earlier is not None and earlier["known"]
        for k in KEYS if earlier else ():
            seen[k] = sorted({*seen[k], *earlier[k]})
            trained[k] = sorted({*trained[k], *earlier["trained"][k]})
    record = {"known": known, "onnx_sha256": _sha256(onnx), "checkpoint_sha256": _sha256(out / "best.pt"),
              **seen, "trained": {k: trained[k] for k in KEYS}, "pixels": picture_pixels(real, earlier, init is not None)}
    (out / SEEN).write_text(json.dumps(record, indent=1), encoding="utf-8")


def find_seen(model: Path, model_sha256: str, runs: Path, key: str = "onnx_sha256") -> dict | None:
    """The list of write_seen about exactly this file, or None. It must name the file's hash: a list beside the model
    that is about another one proves nothing."""
    for p in [model.parent / SEEN, *sorted(runs.glob(f"*/{SEEN}"))]:
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            if s[key] == model_sha256 and type(s["known"]) is bool and isinstance(s["val"], dict) and all(
                    isinstance(part[k], list) for part in (s, s["trained"]) for k in KEYS):
                return s
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue
    return None


def require_honest_test(task: str, model: Path, model_sha256: str, real: dict[str, list], runs: Path) -> dict:
    """--write-gate only: stop unless it is known that the model never saw a test picture, nor another picture of the
    same photo or filming day, and that the limit is chosen on the val pictures of its own run. The manifest cannot show this:
    a day can be moved to another split after training."""
    seen = find_seen(model, model_sha256, runs)
    if seen is None or not seen["known"]:
        why = "it went on from a model without such a list" if seen else "no list belongs to this exact file"
        raise SystemExit(f"--write-gate refused: nobody can tell which pictures {model.name} was trained on ({why}). "
                         f"Train it again, or copy its whole run folder, with {SEEN}, into data/runs")
    try:
        D.require_unseen(task, real["test"], seen)
        D.require_same_val(task, real["val"], seen)
        D.require_unseen(task, real["val"], seen["trained"], "val")
    except SystemExit as e:
        raise SystemExit(f"--write-gate refused: {e}") from None
    return seen
