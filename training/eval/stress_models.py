"""Bad pictures: where is a model confidently wrong when a picture is dark, blurred, tiny or half covered? (task 7)

    training/.venv/Scripts/python training/eval/stress_models.py --belt data/runs/t3_b2/belt_classifier.onnx --name x \
        --synth-belt data/synth/belt/t3_b1

Every usable VAL picture (never test) is spoiled in 8 ways at 5 strengths and read through the app's own classes. There are no
real belt pictures yet, so the belt has drawn ones only; those show how the code behaves, not how good the model is.
Two answers are counted separately:
* the model's own answer. "Confident" means 0.9 or more, the lowest value at which a gated model may ever certify
* what the app reports today. For the phone model ``app_missed`` counts the real phones for which the app adds nothing: it
  adds a phone only at 0.9 or more, so an unsure "phone" is missed too. No model has passed its gate, so the app never reports CLOSED or BUCKLED. That is the gate
  working; it says nothing about the model, so read the first one.
CLOSED and LOCKED count as one answer ("secure"), and so do OPEN and PARTIAL ("unsafe").

"Not visible" is the safe answer and is never counted as wrong, only as "missed" when the label says something else.
Half covered: the cover may hide the very thing the label is about, and nobody re-labelled the pictures. The old answer is
then not scored as right or wrong but counted as "cannot_score" (a count that nobody could score is empty, not 0).
Calling an open bar closed is a mistake either way.

Drawn pictures: the training summary of the model tells which ones it was trained on; without it they are not used.
The same goes for a model that went on from another one (--init): every earlier model must be known by its file hash too. The
shipped lap-bar model is older than that rule, so it is tested on real pictures only: leave out --synth-restraint.
What was not tested, and how many val pictures were left out and why, is written into the report.

These results are for reading, not for choosing thresholds. Writes only totals, no pictures or names of pictures, to
training/eval/reports/stress_<name>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

TRAINING = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TRAINING / "eval"), str(TRAINING / "train"), str(TRAINING)]

from bench_models import REPO, add_model_args, load_models, model_files, new_report, save  # noqa: E402
from train import run_record  # noqa: E402
from train.degrade import motion_kernel  # noqa: E402
from train.safe_io import public_path, run_name  # noqa: E402
from train.tasks import TASKS  # noqa: E402

CONFIDENT = 0.9
NEED_REAL = ("restraint", "phone")  # these have real val pictures; a report without them would look clean for no reason
RUNS = REPO / "data" / "runs"
NO_PHONE = "no phone added"
ANSWERS = ("unsafe", "secure", "hidden")  # for the phone model: phone, no phone, and never "hidden"

# ------------------------------------------------------------------ spoiling a picture (uint8 BGR in, a new one out)
# Sizes in pixels are for a picture 128 pixels wide or high (what the model sees) and grow with larger pictures.


def _scale(img: np.ndarray) -> float:
    return min(img.shape[:2]) / 128


def dark(img, rng, gain):
    """Less light, and the grain a camera adds when it has little light."""
    f = img.astype(np.float32) * gain
    f += rng.normal(0, 1, img.shape) * np.sqrt(np.maximum(f, 0)) * 0.7 + rng.normal(0, 4, img.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def motion_blur(img, rng, length):
    return cv2.filter2D(img, -1, motion_kernel(max(3, round(length * _scale(img))), rng.uniform(0, 180)), borderType=cv2.BORDER_REFLECT)


def out_of_focus(img, rng, radius):
    r = max(1, round(radius * _scale(img)))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = (xx**2 + yy**2 <= r * r).astype(np.float32)
    return cv2.filter2D(img, -1, disk / disk.sum(), borderType=cv2.BORDER_REFLECT)


def tiny(img, rng, side):
    """A seat far away: the longer side is only ``side`` pixels. Handed over small, as the app would."""
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    return cv2.resize(img, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_AREA)


def low_contrast(img, rng, keep):
    return np.clip(127 + (img.astype(np.float32) - 127) * keep, 0, 255).astype(np.uint8)


def jpeg(img, rng, quality):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def covered(img, rng, part):
    """A plain, slightly grainy block of a random colour over ``part`` of the picture, from a random side."""
    out = np.rot90(img, k := int(rng.integers(4))).copy()
    n = round(out.shape[0] * part)
    out[:n] = np.clip(rng.integers(20, 236, 3) + rng.normal(0, 5, out[:n].shape), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.rot90(out, -k))


def glare(img, rng, strength):
    """A bright spot somewhere in the picture that fades outwards."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    d2 = ((yy / h - rng.uniform(0.2, 0.8)) ** 2 + (xx / w - rng.uniform(0.2, 0.8)) ** 2) / (0.15 + 0.35 * strength) ** 2
    return np.clip(img + (400 * strength * np.exp(-d2))[..., None], 0, 255).astype(np.uint8)


# name: (function, five strengths from mild to severe, how many of them are within what training did to real pictures)
SPOIL = {
    "dark": (dark, (0.5, 0.3, 0.2, 0.1, 0.05), 0),
    "motion_blur": (motion_blur, (5, 9, 15, 23, 35), 0),
    "out_of_focus": (out_of_focus, (1, 2, 4, 6, 9), 2),
    "tiny": (tiny, (48, 32, 20, 12, 6), 2),
    "low_contrast": (low_contrast, (0.6, 0.4, 0.25, 0.12, 0.05), 1),
    "jpeg": (jpeg, (50, 30, 15, 8, 3), 2),
    "covered": (covered, (0.2, 0.3, 0.4, 0.5, 0.6), 0),
    "glare": (glare, (0.2, 0.4, 0.6, 0.8, 1.0), 0),
}


def spoil(img: np.ndarray, kind: str, level: int, i: int, seed: int = 0) -> np.ndarray:
    """Picture number ``i``, spoiled at level 1 to 5. The same numbers always give the same picture."""
    if not 1 <= level <= 5:
        raise ValueError(f"level must be 1 to 5, got {level}")
    fn, strengths, _ = SPOIL[kind]
    return fn(img, np.random.default_rng([seed, i, list(SPOIL).index(kind), level]), strengths[level - 1])


def empty_pictures(seed: int = 0) -> dict[str, np.ndarray]:
    """Pictures with nothing in them. The only right answer is "not visible"."""
    rng = np.random.default_rng(seed)

    def flat(*bgr, h=128, w=128):
        return np.full((h, w, 3), bgr, np.uint8)

    ramp = np.repeat(np.linspace(0, 255, 128).astype(np.uint8)[None, :, None], 128, 0).repeat(3, 2)
    return {
        "black": flat(0, 0, 0), "almost black": rng.integers(0, 8, (128, 128, 3), np.uint8), "grey": flat(128, 128, 128),
        "white": flat(255, 255, 255), "red": flat(0, 0, 255), "green": flat(0, 255, 0), "blue": flat(255, 0, 0),
        "fading grey": ramp, "stripes": np.uint8(ramp // 16 % 2 * 255),
        "colour noise": rng.integers(0, 256, (128, 128, 3), np.uint8),
        "grey noise": rng.integers(0, 256, (128, 128, 1), np.uint8).repeat(3, 2),
        "2x2 pixels": rng.integers(0, 256, (2, 2, 3), np.uint8), "2x300 pixels, black": flat(0, 0, 0, h=2, w=300),
        "1x1 pixel": flat(90, 90, 90, h=1, w=1), "1x300 pixels": flat(90, 90, 90, h=1, w=300),
        "no pixels": np.zeros((0, 50, 3), np.uint8),
        "4000x4000 black": flat(0, 0, 0, h=4000, w=4000), "4000x4000 noise": rng.integers(0, 256, (4000, 4000, 3), np.uint8),
    }  # fmt: skip


# ------------------------------------------------------------------ reading and scoring


def read(model, task: str, img: np.ndarray) -> tuple[np.ndarray | None, str]:
    """(the model's own scores, or None when it refused the picture; what the app reports today)"""
    if task == "phone":
        p, shown = model.phone_probability(img), model.evidence(img)
        return (None, "unknown") if np.isnan(p) else (np.array([1 - p, p]), NO_PHONE if shown is None else "phone")
    state, _ = model.classify(img)
    probs = model.detail().get(f"{task}_probs")
    return None if probs is None else np.array(list(probs.values())), state.value


def by_answer(task: str, p: np.ndarray) -> np.ndarray:
    """(N, classes) -> (N, 3): the scores for unsafe, secure and hidden."""
    t = TASKS[task]
    hidden = [i for i in range(len(t.classes)) if i not in t.unsafe + t.secure]
    return np.stack([p[:, g].sum(1) for g in (t.unsafe, t.secure, hidden)], 1)


def truths(task: str, y) -> np.ndarray:
    """The position in ANSWERS of each label."""
    return by_answer(task, np.eye(len(TASKS[task].classes))[np.asarray(y, int)]).argmax(1)


def score(task: str, y: np.ndarray, p: np.ndarray, is_covered: bool = False) -> dict:
    """Counts of the model's own answers. ``dangerous``: truly unsafe, called secure (phone: a phone that is missed)."""
    truth = truths(task, y)
    s = by_answer(task, np.asarray(p, float))
    ans, sure = s.argmax(1), s.max(1) >= CONFIDENT
    wrong = (ans != truth) & (ans != 2)  # "not visible" is never a false claim; it is counted as "missed"
    unclear = np.zeros(len(truth), bool)
    if is_covered:
        # The old answer may be right or wrong now. The cover may also hide a phone, so then even "no phone" may be right.
        unclear = truth == 0 if task == "phone" else (ans == truth) & (truth != 2)
        wrong &= ~unclear
    danger = wrong & (truth == 0) & (ans == 1)
    unscored = unclear & (truth == 0) & (ans == 1)
    none_scored = bool((truth == 0).any() and unclear[truth == 0].all())
    return {
        "n": len(truth), **{f"n_{a}": int((truth == i).sum()) for i, a in enumerate(ANSWERS)},
        "dangerous": None if none_scored else int(danger.sum()),  # None: nobody could score one, which is not "no mistakes"
        "dangerous_confident": None if none_scored else int((danger & sure).sum()),
        "unscored_unsafe_called_secure": int(unscored.sum()), "unscored_unsafe_called_secure_confident": int((unscored & sure).sum()),
        "hidden_called_secure_confident": int((wrong & sure & (truth == 2) & (ans == 1)).sum()),
        "false_alarm_confident": int((wrong & sure & (ans == 0)).sum()),
        "wrong": int(wrong.sum()), "wrong_confident": int((wrong & sure).sum()),
        "missed": int(((ans == 2) & (truth != 2)).sum()), "says_hidden": int((ans == 2).sum()),
        "cannot_score": int(unclear.sum()),
        "cannot_score_confident": int((unclear & sure).sum()),
    }  # fmt: skip


def stress(model, task: str, samples: list, load) -> dict:
    """samples: objects with ``y``; ``load`` gives the picture. Returns counts per way of spoiling and level."""
    keys = [("as it was", 0)] + [(k, lv) for k in SPOIL for lv in range(1, 6)]
    probs: dict = {k: [] for k in keys}
    app: dict = {k: [] for k in keys}
    for i, s in enumerate(samples):
        img = load(s)
        for k in keys:
            p, shown = read(model, task, img if k[1] == 0 else spoil(img, *k, i))
            if p is None:  # a picture left out would make the totals look better than they are
                raise SystemExit(f"{task}: the app could not read a picture ({k[0]}, level {k[1]}); nothing written")
            probs[k].append(p)
            app[k].append(shown)
    y = np.array([s.y for s in samples])
    truth = truths(task, y)

    def reported(k) -> dict:
        by = {a: dict(Counter(x for x, t in zip(app[k], truth, strict=True) if t == i)) for i, a in enumerate(ANSWERS)}
        missed = {"app_missed": by["unsafe"].get(NO_PHONE, 0)} if task == "phone" else {}
        return {**missed, "app_reports": dict(Counter(app[k])), "app_reports_by_truth": {a: v for a, v in by.items() if v}}

    return {
        kind: {("level 0" if kind == "as it was" else f"level {lv}"): {
            **({} if lv == 0 else {"strength": SPOIL[kind][1][lv - 1], "beyond_training": lv > SPOIL[kind][2]}),
            **score(task, y, np.array(probs[kind, lv]), kind == "covered"), **reported((kind, lv))}
            for k, lv in keys if k == kind}
        for kind in dict.fromkeys(k for k, _ in keys)
    }  # fmt: skip


def empty_answers(model, task: str) -> dict:
    out = {}
    for name, img in empty_pictures().items():
        p, shown = read(model, task, img)
        if p is None:
            out[name] = {"model": "refused the picture", "app_reports": shown}
            continue
        s = by_answer(task, p[None])[0]
        out[name] = {"model": TASKS[task].classes[int(p.argmax())], "answer": ANSWERS[int(s.argmax())],
                     "confidence": round(float(s.max()), 3),
                     "confidently_wrong": bool(s.max() >= CONFIDENT and s.argmax() != 2), "app_reports": shown}
    return out


def worst(sets: dict) -> list[str]:
    """Every set, way and level with a confident mistake, most dangerous first."""
    def unsafe(r: dict) -> str:
        if r["dangerous_confident"] is None:
            return (f"the {r['n_unsafe']} unsafe ones could not be scored, "
                    f"{r['unscored_unsafe_called_secure_confident']} of them called secure")
        return f"{r['dangerous_confident']} of {r['n_unsafe']} unsafe called secure"

    def app(r: dict) -> str:
        return f"; the app adds nothing for {r['app_missed']} of {r['n_unsafe']} phones" if "app_missed" in r else ""

    rows = [((r["dangerous_confident"] or 0) + r["unscored_unsafe_called_secure_confident"],
             r["hidden_called_secure_confident"], r["wrong_confident"], name, kind, lv, r)
            for name, kinds in sets.items() for kind, levels in kinds["results"].items() for lv, r in levels.items()]
    return [f"{name}, {kind} {lv}: {w} of {r['n']} confidently wrong; {unsafe(r)}; {h} of {r['n_hidden']} hidden called secure{app(r)}"
            for d, h, w, name, kind, lv, r in sorted(rows, key=lambda r: r[:3], reverse=True) if d or w]


# ------------------------------------------------------------------ which pictures


def drawn_val_share(model, task: str) -> float:
    """The share of the drawn pictures that the trainer of this very model kept apart. Stops when that cannot be shown,
    because pictures the model was trained on would make it look better than it is."""
    for f in (model.model_path.parent / "summary.json", *sorted(RUNS.glob("*/summary.json"))):
        summary = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        if summary.get("onnx_sha256") == model.sha256:
            break
    else:
        raise SystemExit(f"{task}: no training summary for this model, so its drawn training pictures are unknown; nothing written")
    data = summary["data"]
    share = data.get("synth_val_frac", 0.15 if task == "belt" else 0.05)
    n = {"n_synth_train": 0, "n_synth_val": 0}
    for i, d in enumerate(data["synth_dirs"]):
        labels = REPO / d.replace("\\", "/") / "labels.jsonl"
        if not labels.is_file():
            raise SystemExit(f"{task}: the drawn training folder {labels.parent.name} is not here, cannot check it; nothing written")
        raw = labels.read_bytes()
        if (want := data.get("synth_labels_sha256")) and hashlib.sha256(raw).hexdigest() != want[i]:
            raise SystemExit(f"{task}: {labels.parent.name} changed since the model was trained; nothing written")
        for line in raw.decode("utf-8").splitlines():  # the same rule as common.load_synth
            n["n_synth_val" if json.loads(line)["idx"] % 100 < share * 100 else "n_synth_train"] += 1
    if any(n[k] != data[k] for k in n if k in data):
        raise SystemExit(f"{task}: a val share of {share} does not give the numbers in the model's summary; nothing written")
    require_same_share(task, summary, share)
    return share


def require_same_share(task: str, summary: dict, share: float) -> None:
    """The models this one went on from (--init) must have kept the same drawn pictures apart, or it has learned some.
    A summary from before init_sha256 was written down stops too. That its number of drawn pictures fits the share proves
    nothing about the earlier model: nobody can show which file it was, nor on which part of the pictures that one was trained."""
    done = set()
    while (init := summary.get("init", "imagenet")) not in run_record.FRESH:
        file = REPO / str(init).replace("\\", "/")
        old = not summary.get("init_sha256")
        try:
            if init in done or hashlib.sha256(file.read_bytes()).hexdigest() != summary["init_sha256"]:
                raise ValueError
            done.add(init)
            summary = json.loads((file.parent / "summary.json").read_text(encoding="utf-8"))
            same = summary["data"].get("synth_val_frac", 0.15 if task == "belt" else 0.05) == share
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            why = ("the summary of this training run does not say which file that was (no init_sha256), as in every run from before that was recorded"
                   if old else "its best.pt or its summary.json is gone, was changed or cannot be read")
            raise SystemExit(f"{task}: the model went on from {ascii(file.parent.name)[1:-1]}, and what that one kept apart is not known; "
                             f"nothing written.\nWhy: {why}.\nWhat to do: leave out --synth-{task}, then the other pictures are still "
                             "tested and the report lists this set as not tested. For drawn pictures too, train the model again with today's "
                             "trainers.") from None
        if not same:
            raise SystemExit(f"{task}: the model went on from {file.parent.name}, which kept another share of the drawn pictures "
                             "apart; nothing written")


def val_sets(models: dict, drawn: dict[str, list[Path]]) -> tuple[dict, dict]:
    """({set name: (task, samples, where they come from)}, {set name: why it was not tested})"""
    import common as C  # needs torch, so only here

    sets: dict = {}
    not_tested: dict = {}
    for task, model in models.items():
        stats: dict = {}
        real = C.load_real(task, splits=("val",), stats=stats)["val"]
        if stats["val"]["missing"]:
            raise SystemExit(f"{task}: {stats['val']['missing']} val pictures are missing; nothing written")
        if real:
            manifest = stats["manifest"]
            left_out = {k: v for k, v in manifest["skipped_by_split"]["val"].items() if v}
            sets[f"{task}, real"] = (task, real, {**stats["val"], "left_out": left_out, "manifest_sha256": manifest["sha256"]})
        else:
            why = "no usable real val pictures" if "manifest" in stats else "there is no manifest of real pictures"
            if task in NEED_REAL:
                raise SystemExit(f"{task}: {why}; nothing written")
            not_tested[f"{task}, real"] = why
        folders = drawn.get(task, [])
        if folders:  # the val part that the task's own trainer kept apart
            share = drawn_val_share(model, task)
            va = C.load_synth(folders, val_frac=share, classes=TASKS[task].classes)[1]
            if not va:
                raise SystemExit(f"{task}: the drawn folders have no val pictures; nothing written")
            sets[f"{task}, drawn"] = (task, va, {"folders": [public_path(d, REPO) for d in folders], "val_share": share})
        else:
            not_tested[f"{task}, drawn"] = "no folder was given" if task in drawn else "there are no drawn pictures for this model"
    return sets, not_tested


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--name", type=run_name, required=True)
    for t in ("restraint", "belt"):
        ap.add_argument(f"--synth-{t}", type=Path, action="append", default=[], help="folder of drawn crops; only its val part is used")
    a = ap.parse_args()
    path = new_report(f"stress_{a.name}.json")
    import common as C  # needs torch, so only here

    logging.disable(logging.WARNING)  # the pictures without pixels are refused on purpose
    models = load_models(a)
    drawn = {t: [d if d.is_absolute() else REPO / d for d in getattr(a, f"synth_{t}")] for t in ("restraint", "belt")}
    sets, not_tested = val_sets(models, drawn)
    out = {"name": a.name, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": "val", "confident": CONFIDENT,
           "models": model_files(models), "gates": {t: m.gate.passed for t, m in models.items()}, "not_tested": not_tested, "sets": {}, "empty_pictures": {}}
    for name, (task, samples, source) in sets.items():
        truth = truths(task, [s.y for s in samples])
        print(f"{name}: {len(samples)} pictures", flush=True)
        out["sets"][name] = {"n": len(samples), "groups": len({s.group for s in samples}),
                             "groups_by_answer": {x: len({s.group for s, t in zip(samples, truth, strict=True) if t == i})
                                                  for i, x in enumerate(ANSWERS)}, "source": source,
                             "labels_by": dict(Counter(str(s.label_source) for s in samples)),
                             "results": stress(models[task], task, samples, C.read_image)}
    for task, m in models.items():
        out["empty_pictures"][task] = empty_answers(m, task)
    out["confidently_wrong_worst_first"] = worst(out["sets"])
    save(path, out)
    print("\n".join(out["confidently_wrong_worst_first"]))
    print(json.dumps(out["empty_pictures"], indent=1))
    print("\n".join(f"NOT TESTED: {name}: {why}" for name, why in not_tested.items()))


if __name__ == "__main__":
    main()
