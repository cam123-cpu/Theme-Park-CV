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
OLD_LIST = "its list was made before drawn sets were checked for real pictures"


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


def _fold(text: object) -> str:
    return str(text).strip().casefold()  # as common.py folds the groups and photos of the manifest


def drawn_sources(folders: list[Path], manifests: Path) -> dict:
    """The real pictures inside drawn sets: whole train crops behind the drawn bars (``real_crop_bg``), and patches of
    clips (``real_bg``, ``real_texture``). {known, why, sha256, groups, parents}. "known" is false when a set has, or can
    have, a real picture whose source is not recorded, as in every set drawn before the generator wrote it down."""
    found: dict[str, set] = {k: set() for k in KEYS}
    why: list[str] = []
    records = _by_hash(manifests / "restraint_manifest.jsonl") if folders else {}
    for d in folders:
        try:
            rows = json_records((d / "labels.jsonl").read_bytes(), "labels.jsonl")
            meta = _meta(d)
            unknown = sum(not _sources_known(r, meta, records, found) for r in rows)
        except (OSError, UnsafeData, TypeError, AttributeError) as e:
            why.append(f"the drawn set {d.name} has labels or a meta.json that cannot be read ({type(e).__name__})")
            continue
        if unknown:
            why.append(f"{unknown} of {len(rows)} pictures in the drawn set {d.name} can have a real photo in them whose source is not recorded")
    return {"known": not why, "why": why, **{k: sorted(v) for k, v in found.items()}}


def _meta(folder: Path) -> dict:
    """What the generator wrote about the whole set; nothing when there is no such file, so that no photo in it is known."""
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        meta = {}
    return {"cond": meta.get("conditions") or {}, "clips": (meta.get("background_photos") or {}).get("clips") or {},
            "crops": meta.get("background_crops") or {}}


def _sources_known(r: dict, meta: dict, records: dict[str, list[dict]], found: dict[str, set]) -> bool:
    """Adds the real pictures inside one drawn picture to ``found``. False when there is, or can be, one that is not named."""
    bg, textures, photo = r.get("bg"), r.get("texture_sources") or [], r.get("photo_content")
    clips = [meta["clips"].get(p) for p in [*textures, *([r.get("bg_source")] if bg == "real" else [])]]
    # as group and as photo: crops of two clips that look alike share the group of one of them, and keep their own photo
    for k in ("groups", "parents"):
        found[k] |= {_fold(f"clip:{c}") for c in clips if c}
    if bg == "real_train_negative":
        sha = _fold(meta["crops"].get(r.get("bg_source")))
        same = records.get(sha, [])
        if not same or not all(m.get("group_id") for m in same):
            return False
        found["sha256"].add(sha)
        found["groups"] |= {_fold(m["group_id"]) for m in same}
        found["parents"] |= {_fold(m["parent_image_id"]) for m in same if m.get("parent_image_id") is not None}
    elif bg not in ("procedural", "real"):
        return False
    if type(photo) is not bool:  # an older generator did not write down whether a part has a photo texture
        return all(clips) and meta["cond"].get("real_texture") == 0
    return all(clips) and photo == (bg != "procedural" or bool(textures))


def _by_hash(manifest: Path) -> dict[str, list[dict]]:
    """Every record, also one that was left out since: the picture is in the drawn set all the same."""
    out: dict[str, list[dict]] = {}
    try:
        for r in json_records(manifest.read_bytes(), manifest.name):
            if r.get("sha256"):
                out.setdefault(_fold(r["sha256"]), []).append(r)
    except (OSError, UnsafeData):
        return {}
    return out


def warn_unknown(why: list[str]) -> None:
    if why:
        print("\nWARNING: this model can never pass a safety gate, because nobody can tell which real pictures it has seen:\n"
              + "".join(f"  - {w}\n" for w in why) + "  Draw the set again with training/synth/ of today (a new folder), and train on that.\n", flush=True)


def picture_pixels(real: dict[str, list], earlier: dict | None, went_on: bool, drawn: dict | None = None) -> dict | None:
    """{train, val: hashes of the decoded pictures}, so that a copy with another file hash is still found when the picture
    itself is gone. None when one cannot be read, when a whole picture inside a drawn set (``drawn``) is not among them, or when the
    earlier model has no such list."""
    out = {}
    try:
        if drawn is not None and not set(drawn["sha256"]) <= {s.sha256.lower() for s in real["train"]}:
            raise UnsafeData("a picture inside a drawn set is not among the train pictures")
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


def write_seen(out: Path, real: dict[str, list], onnx: Path, runs: Path, init: Path | None = None, drawn: dict | None = None) -> None:
    """Writes down every real picture this model has seen, together with those inside its drawn sets (``drawn``, from
    ``drawn_sources``) and those of the model it went on from (--init). "known" is false when one of these cannot be
    told; then nobody can say what this model has learned."""
    seen = D.used_pictures({"samples": real})
    trained = D.used_pictures({"samples": {"train": real["train"], "val": []}})
    known, why, earlier = True, [], None
    if drawn is not None:
        known, why = drawn["known"], list(drawn["why"])
        for k in KEYS:
            seen[k] = sorted({*seen[k], *drawn[k]})
            trained[k] = sorted({*trained[k], *drawn[k]})
    if init is not None:
        earlier = find_seen(init, _sha256(init), runs, "checkpoint_sha256")
        if earlier is None or not earlier["known"]:
            known = False
            why += (earlier or {}).get("why") or ["it went on from a model without such a list"]
        for k in KEYS if earlier else ():
            seen[k] = sorted({*seen[k], *earlier[k]})
            trained[k] = sorted({*trained[k], *earlier["trained"][k]})
    record = {"known": known, "why": why, "onnx_sha256": _sha256(onnx), "checkpoint_sha256": _sha256(out / "best.pt"),
              **seen, "trained": {k: trained[k] for k in KEYS},
              "pixels": picture_pixels(real, earlier, init is not None, drawn)}
    (out / SEEN).write_text(json.dumps(record, indent=1), encoding="utf-8")


def find_seen(model: Path, model_sha256: str, runs: Path, key: str = "onnx_sha256") -> dict | None:
    """The list of write_seen about exactly this file, or None. It must name the file's hash: a list beside the model
    that is about another one proves nothing. A list without "why" comes from older code, which wrote "known" without
    looking inside the drawn sets, so it is not known."""
    for p in [model.parent / SEEN, *sorted(runs.glob(f"*/{SEEN}"))]:
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            if s[key] == model_sha256 and type(s["known"]) is bool and isinstance(s["val"], dict) and all(
                    isinstance(part[k], list) for part in (s, s["trained"]) for k in KEYS):
                return s if isinstance(s.get("why"), list) else {**s, "known": False, "why": [OLD_LIST]}
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue
    return None


def require_honest_test(task: str, model: Path, model_sha256: str, real: dict[str, list], runs: Path) -> dict:
    """--write-gate only: stop unless it is known that the model never saw a test picture, nor another picture of the
    same photo or filming day, and that the limit is chosen on the val pictures of its own run. The manifest cannot show this:
    a day can be moved to another split after training."""
    seen = find_seen(model, model_sha256, runs)
    if seen is None or not seen["known"]:
        why = "; ".join(seen.get("why") or ["it went on from a model without such a list"]) if seen else "no list belongs to this exact file"
        raise SystemExit(f"--write-gate refused: nobody can tell which pictures {model.name} was trained on ({why}). "
                         f"Train it again, or copy its whole run folder, with {SEEN}, into data/runs")
    try:
        D.require_unseen(task, real["test"], seen)
        D.require_same_val(task, real["val"], seen)
        D.require_unseen(task, real["val"], seen["trained"], "val")
    except SystemExit as e:
        raise SystemExit(f"--write-gate refused: {e}") from None
    return seen
