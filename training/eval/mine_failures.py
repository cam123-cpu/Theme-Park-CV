"""See the mistakes of a lap bar, belt or phone model: pictures of them, worst first, and a summary with counts.

    training/.venv/Scripts/python training/eval/mine_failures.py --task phone --name p2 \
        --model data/runs/p2/phone_classifier.onnx [--split train|val] [--synth data/synth/belt/t2_b2 [--synth-all]]

* Real crops of --split, "train" by default. "test" is refused: it is for one final check (task 11), not for tuning.
* Synthetic crops: the part of the folder the run kept out of training, or all of a folder the model never saw. What is
  not known about the training is said (training/train/run_record.py).

Writes sheet_real.png, sheet_synthetic.png, summary.txt and mistakes.json to data/runs/t6_<task>_<name>_<split>/, and
nowhere else. The mistakes of another model are never replaced: it needs its own --name. The sheets can show REAL
PEOPLE. This repo is public, so before every write git is asked whether it would ever pick the file up; if so, nothing
is written. Labels are never changed here.

Order of the pictures: dangerous mistakes (an open or partly closed bar or an open belt called secured, a phone the app
would miss; red frame), then "secured" where nothing can be seen (orange frame; phone: an alarm the app would raise),
then the rest; each group by confidence. Confidence is added up as the app does it: OPEN + PARTIAL, CLOSED + LOCKED.

A pattern such as "more often wrong in dark pictures" is only claimed when both sides have at least 10 pictures from 10
different photos or clips, and the gap holds within the same true answer and is too big for luck, given how many patterns
were tried. For the same reason a real rate gets no percentage below 10 different photos or clips. A hand over the bar is
only reported where the generator recorded it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402
from train import run_record  # noqa: E402
from train.run_files import find_git  # noqa: E402

from app.vision.phone_classifier import phone_gate  # noqa: E402
from eval.metrics import confusion, upper95  # noqa: E402

MIN_N = 10  # pictures, and different photos, on each side of a comparison
DEFAULT_SYNTH = {"restraint": "data/synth/restraint/r1", "belt": "data/synth/belt/t3_b1"}  # used if present
HELD_OUT = {"restraint": 0.05, "belt": 0.15}  # the trainers' default share, for runs that did not write theirs down
MAX_RARE = 40  # conditions with fewer than MIN_N pictures that are still listed by name
OURS = {"sheet_real.png", "sheet_synthetic.png", "summary.txt", "mistakes.json"}
PRIVACY = ("PRIVATE: sheets can show real people. Keep them on this computer or the team's private drive, "
           "never on GitHub and never in a pull request.")  # fmt: skip
SIDE = 152  # pixels of one picture on the sheet
RED, ORANGE = (60, 60, 255), (0, 165, 255)
SOURCE_TEXT = {"human": "human label", "ai_assisted": "AI label", "open_images_bbox": "Open Images", "synthetic": "drawn"}


# ------------------------------------------------------------------ where files may go


def refuse_if_git_sees(path: Path) -> None:
    """Stop unless git ignores ``path`` and does not track it. Both the path as written and the place it really leads to
    are checked, because data/runs may be a link."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"LC_ALL": "C"}
    for q in {Path(os.path.abspath(path)), path.resolve()}:
        top = next((d for d in q.parents if (d / ".git").exists()), None)
        if top is None:
            continue
        git = find_git(top)  # never a program called git that lies in the current folder or in the repo
        if git is None:
            raise SystemExit(f"cannot ask git whether {path.name} would be published (no git found); nothing written")
        try:
            r = subprocess.run([str(git), "-C", str(top), "check-ignore", "-q", "--", q.relative_to(top).as_posix()],
                               env=env, capture_output=True, text=True, errors="replace")
        except OSError as e:
            raise SystemExit(f"cannot ask git whether {path.name} would be published ({e}); nothing written") from e
        if r.returncode != 0 and "beyond a symbolic link" not in r.stderr:  # git never follows a link: the other path counts
            raise SystemExit(f"REFUSED: git would pick up {C.public_path(q, C.REPO)}, and this repo is public. Nothing written.")


def output_folder(task: str, name: str, split: str) -> Path:
    """data/runs/t6_<task>_<name>_<split>, checked. An earlier folder is reused only if this tool alone wrote in it."""
    try:
        out = C.RUNS / C.run_name(f"t6_{task}_{name}_{split}")
    except C.UnsafeData:
        raise SystemExit(f"the folder name t6_{task}_<name>_{split} would be over 64 characters: choose a shorter --name") from None
    for f in sorted(OURS):
        refuse_if_git_sees(out / f)
    if out.exists() and (other := {f.name for f in out.iterdir()} - OURS):
        raise SystemExit(f"data/runs/{out.name} holds files this tool did not write ({len(other)}): choose another --name")
    return out


def keep_other_model(out: Path, model_sha256: str) -> None:
    """Stop if the folder holds the mistakes of another model, or of nobody knows which."""
    if not out.exists() or not any(out.iterdir()):
        return
    try:
        same = json.loads((out / "mistakes.json").read_text(encoding="utf-8"))["model_sha256"] == model_sha256
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        same = False
    if not same:
        raise SystemExit(f"data/runs/{out.name} holds the mistakes of another model, or it is not known which: choose another --name")


def write_private(path: Path, data: bytes) -> None:
    refuse_if_git_sees(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)  # a new file, never through a link left there
    with path.open("xb") as f:
        f.write(data)


# ------------------------------------------------------------------ what counts as a mistake


def judge(task: str, y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, np.ndarray]:
    """Per crop: top answer, its confidence, wrong or not, rank (0 = dangerous, 1, 2) and the order for the sheet.
    ``thr`` is the app's phone threshold: a phone scored below it is missed, even if "phone" is the top answer."""
    t = C.TASKS[task]
    pred = p.argmax(1)
    conf = p[np.arange(len(p)), pred]
    if task == "phone":
        missed = (y == 1) & (p[:, 1] < thr)
        wrong = missed | ((y == 0) & (pred == 1))
        rank = np.where(missed, 0, np.where(p[:, 1] >= thr, 1, 2))
        key = np.where(missed, p[:, 0], conf)
    else:
        for group in (t.unsafe, t.secure):
            conf = np.where(np.isin(pred, group), p[:, group].sum(1), conf)
        wrong, claims = pred != y, np.isin(pred, t.secure)
        rank = np.where(claims & np.isin(y, t.unsafe), 0, np.where(claims & ~np.isin(y, t.secure), 1, 2))
        key = conf
    order = np.array([i for i in np.lexsort((-key, rank)) if wrong[i]], int)
    return {"pred": pred, "conf": conf, "wrong": wrong, "rank": rank, "order": order}


# ------------------------------------------------------------------ patterns


def fisher(k1: int, n1: int, k2: int, n2: int) -> float:
    """Chance of at least k1 mistakes among the n1, if the k1 + k2 mistakes fell on the n1 + n2 crops at random."""
    def lc(n: int, k: int) -> float:
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    k, n = k1 + k2, n1 + n2
    return min(1.0, sum(math.exp(lc(n1, i) + lc(n2, k - i) - lc(n, k)) for i in range(max(k1, k - n2), min(n1, k) + 1)))


def n_groups(groups: np.ndarray) -> int:
    return len(np.unique(groups))


def gap_z(e: np.ndarray, a: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """How many standard errors more often ``e`` happens inside ``a`` than outside. Each crop is compared with the
    average of its own true answer, or "dark" would be blamed only because dark crops are of a harder class; crops of
    one photo are added up first, because they are not independent."""
    e = e.astype(float)
    for c in set(y.tolist()):
        e[y == c] -= e[y == c].mean()
    diff = e[a].mean() - e[~a].mean()
    parts = np.where(a, (e - e[a].mean()) / a.sum(), -(e - e[~a].mean()) / (~a).sum())
    se = math.sqrt((np.bincount(np.unique(groups, return_inverse=True)[1], parts) ** 2).sum())
    return 0.0 if diff <= 1e-9 else diff / se if se > 1e-9 else math.inf


def limit(k: int, n: int, g: int) -> float | None:
    """Upper limit of the true rate; None below MIN_N pictures or photos, where it would promise too much."""
    return upper95(k, n) if min(n, g) >= MIN_N else None


def compare(event: np.ndarray, y: np.ndarray, groups: np.ndarray, conds: dict[str, np.ndarray]) -> list[dict]:
    """One row per condition: counts inside and outside, and a verdict: "more often", "no clear difference" or "too few"."""
    rows = []
    for name, a in conds.items():
        n, n2 = int(a.sum()), int((~a).sum())
        g, g2 = n_groups(groups[a]), n_groups(groups[~a])
        k, k2 = int(event[a].sum()), int(event[~a].sum())
        rows.append({"condition": name, "wrong": k, "n": n, "upper95": limit(k, n, g), "others_wrong": k2, "others_n": n2,
                     "others_upper95": limit(k2, n2, g2), "verdict": "too few" if min(n, n2, g, g2) < MIN_N else None})
    alpha = 0.05 / max(sum(r["verdict"] is None for r in rows), 1)
    for r in rows:
        if r["verdict"] is None:
            a = conds[r["condition"]]
            photos = [n_groups(groups[m]) for m in (event & a, a, event & ~a, ~a)]  # one bad photo is no pattern
            real = (fisher(r["wrong"], r["n"], r["others_wrong"], r["others_n"]) < alpha and fisher(*photos) < alpha
                    and gap_z(event, a, y, groups) > NormalDist().inv_cdf(1 - alpha))
            r["verdict"] = "more often" if real else "no clear difference"
    return sorted(rows, key=lambda r: -r["wrong"] / max(r["n"], 1))


def plain(v: object) -> str:
    """Text from a data file, safe to print."""
    return re.sub(r"[^ -~]", "?", str(v))[:40]


def picture_facts(img: np.ndarray) -> dict[str, bool]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    sharp = cv2.Laplacian(cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA), cv2.CV_64F).var()
    return {"dark picture": g.mean() < 70, "bright picture": g.mean() > 150, "blurred or without detail": sharp < 100,
            "small picture (under 100 px)": min(h, w) < 100, "tall and narrow picture": w / h < 0.6}


def recorded_facts(r: dict, synth: bool) -> dict[str, bool]:
    """What the manifest or the generator wrote down about a crop. Nothing is guessed from the picture."""
    if not synth:
        out = {f"{k}: {plain(r[k])}": True for k in ("source", "neg_kind", "held_object") if r.get(k)}
        if r.get("crop_method"):
            out["cut like the app's wrist crops" if "wrist" in str(r["crop_method"]) else f"cut: {plain(r['crop_method'])}"] = True
        return out | ({"label: " + SOURCE_TEXT.get(str(r["label_source"]), "?"): True} if r.get("label_source") else {})
    keys = ("view", "restraint", "belt_mode", "nv_mode", "bg", "framing", "arm_pose", "occluder")
    out = {f"{k}: {plain(r[k])}": True for k in keys if r.get(k) not in (None, "none")}
    if r.get("arm_pose") == "on_bar":
        out["hand on the bar"] = out.pop("arm_pose: on_bar")
    vis, px = (v if isinstance(v := r.get(k), (int, float)) else None for k in ("restraint_visible_frac", "src_px"))
    return out | {
        "drawn dark": bool(r.get("dark")), "glare": bool(r.get("glare")), "motion blur": bool(r.get("motion_blur")),
        "low resolution (under 70 px)": (px or 999) < 70, "empty seat": r.get("rider") is False,
        "part of the bar covered": vis is not None and 0 < vis < 0.8, "bag on lap": bool(r.get("bag_on_lap")),
        "shirt edge over the belt": bool(r.get("hem")), "lap bar over the belt": bool(r.get("lapbar")),
        "drawn, but then hidden from view": r.get("label") == "NOT_VISIBLE" and bool(r.get("label_changed_from")),
    }


def condition_masks(facts: list[dict[str, bool]], wrong: np.ndarray, danger: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
    """(crops per condition, conditions left out). Every condition with MIN_N pictures is kept; of the rarer ones, those
    with the most dangerous mistakes, then the most mistakes."""
    names, bad, worst = (Counter(k for f, use in zip(facts, m, strict=True) if use for k, v in f.items() if v)
                         for m in (np.ones(len(facts), bool), wrong, danger))
    names = {k: n for k, n in names.most_common() if n < len(facts)}  # a condition of every crop has nothing to compare with
    rare = sorted((k for k, n in names.items() if n < MIN_N), key=lambda k: (-worst[k], -bad[k], -names[k]))
    keep = [k for k, n in names.items() if n >= MIN_N] + rare[:MAX_RARE]
    return {k: np.array([bool(f.get(k)) for f in facts], bool) for k in keep}, len(rare[MAX_RARE:])


# ------------------------------------------------------------------ pictures


def shrink(img: np.ndarray) -> np.ndarray:
    """The picture at the size of a tile, so that no full-size picture stays in memory."""
    h, w = img.shape[:2]
    s = SIDE / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def sheet(crops: list[tuple[np.ndarray, list[str], tuple | None]], title: str) -> bytes:
    """PNG: 8 shrunk pictures a row, text under each, and a frame if one is given."""
    def write(img, text, xy, color=(255, 255, 255)):
        cv2.putText(img, re.sub(r"[^ -~]", "?", text), xy, 0, 0.4, color, 1, cv2.LINE_AA)

    tile_w, tile_h = 160, 216
    rows = (len(crops) + 7) // 8
    out = np.full((44 + rows * tile_h, 8 * tile_w, 3), 40, np.uint8)
    write(out, title, (6, 16))
    write(out, "PRIVATE: can show real people. Private drive only, never GitHub.", (6, 34), (120, 200, 255))
    for i, (t, lines, frame) in enumerate(crops):
        y0, x0 = 44 + i // 8 * tile_h, i % 8 * tile_w
        out[y0 + 4 : y0 + 4 + t.shape[0], x0 + 4 : x0 + 4 + t.shape[1]] = t
        if frame:
            cv2.rectangle(out, (x0 + 1, y0 + 1), (x0 + tile_w - 2, y0 + tile_h - 3), frame, 2)
        for j, line in enumerate(lines):
            write(out, line, (x0 + 5, y0 + SIDE + 18 + 14 * j), (130, 130, 255) if frame == RED and j == 1 else (255, 255, 255))
    return cv2.imencode(".png", out)[1].tobytes()


# ------------------------------------------------------------------ summary


def rate(k: int, n: int, g: int | None = None) -> str:
    """``g`` = different photos or clips behind the n pictures; None for drawn ones, where each stands alone."""
    top = limit(k, n, n if g is None else g)
    text = f"{k} of {n}" + (" (no data)" if not n else " (too few to tell)" if top is None else
                            f" ({k / n:.1%}; the true rate could be up to {top:.1%})")
    return text + (f", from {g} " + ("photo or clip" if g == 1 else "different photos or clips") if g and n else "")


def by_label(task: str, ys) -> str:
    return ", ".join(f"{C.TASKS[task].classes[c]} {n}" for c, n in sorted(Counter(map(int, ys)).items()))


def pattern_lines(what: str, rows: list[dict]) -> list[str]:
    out = [f"  {what} more often: {r['condition']}: {rate(r['wrong'], r['n'])}, others {rate(r['others_wrong'], r['others_n'])}"
           for r in rows if r["verdict"] == "more often"]
    none = [r for r in rows if r["verdict"] == "no clear difference"]
    few = sorted((r for r in rows if r["verdict"] == "too few"), key=lambda r: (-r["wrong"], -min(r["n"], r["others_n"])))
    if not out and none:
        out = [f"  {what}: no pattern found in {len(none)} conditions with enough pictures. That does not prove there is none."]
    if few:
        out.append(f"  {what}: too few pictures or photos to tell: "
                   + ", ".join(f"{r['condition']} (n={r['n']}, {r['wrong']} mistakes)" for r in few[:8]) + (f", and {len(few) - 8} more" if len(few) > 8 else ""))
    return out


def analyse(task: str, where: str, synth: bool, samples: list, net, thr: float, meta: dict, max_tiles: int) -> tuple[list[str], dict, bytes | None]:
    """(summary lines, numbers, sheet or None) for one set of crops."""
    t = C.TASKS[task]
    ok, facts, broken = [], [], []
    for s in samples:
        try:
            img = C.read_image(s)
        except (C.UnsafeData, OSError):
            broken.append(s.y)
            continue
        ok.append(s)
        facts.append(({} if synth else picture_facts(img)) | recorded_facts(meta.get(s.rid, {}), synth))
    lines = [f"{task}, {where}:"]
    if broken:
        lines.append(f"  WARNING: {len(broken)} of {len(samples)} pictures cannot be read and are not scored ({by_label(task, broken)}); mistakes on them are not counted")
    if not ok:
        return [*lines, "  no pictures to score"], {"n": 0, "unreadable": len(broken)}, None
    y = np.array([s.y for s in ok], int)
    p = C.onnx_scores(net, ok, C.PREPROCESS[task], len(t.classes))
    number: dict[str, int] = {}  # numbers, not text: an array of text gives every row the room of the longest one
    groups = np.array([number.setdefault(str(s.rid if synth else s.group), len(number)) for s in ok], int)
    j = judge(task, y, p, thr)
    wrong, danger, order = j["wrong"], j["wrong"] & (j["rank"] == 0), j["order"]
    cm = confusion(y, j["pred"], len(t.classes))
    unseen = wrong & (j["rank"] == 1) & (task != "phone")

    def count(event: np.ndarray, m: np.ndarray) -> tuple[str, dict]:
        k, n, g = int(event[m].sum()), int(m.sum()), n_groups(groups[m])
        return rate(k, n, None if synth else g), {"wrong": k, "n": n, "n_groups": g, "upper95": limit(k, n, g)}

    lines.append(f"  wrong: {count(wrong, y >= 0)[0]}")
    if not synth:
        lines.append("  Pictures of one photo are alike, so the true rates can be higher than these limits.")
    unsafe_text = f"missed by the app (phone score below {thr:g})" if task == "phone" else "called " + " or ".join(t.classes[i] for i in t.secure)
    by_class, secured_unseen = {}, None
    for c in t.unsafe:
        text, by_class[t.classes[c]] = count(danger, y == c)
        lines.append(f"  DANGEROUS, {t.classes[c]} {unsafe_text}: {text}")
    if task != "phone":
        hidden = ~np.isin(y, (*t.unsafe, *t.secure))
        text, secured_unseen = count(unseen, hidden)
        lines.append(f"  NOT_VISIBLE {unsafe_text} (secured although nothing can be seen): {text}")
    for c in range(len(t.classes)):
        if (y == c).any():
            said = ", ".join(f"{t.classes[i]} {cm[c, i]}" for i in np.argsort(-cm[c], kind="stable") if cm[c, i])
            lines.append(f"  true {t.classes[c]} ({(y == c).sum()}): top answer {said}")
    conds, unchecked_conds = condition_masks(facts, wrong, danger)
    patterns = {"all mistakes": compare(wrong, y, groups, conds)}
    lines += pattern_lines("wrong", patterns["all mistakes"])
    if unchecked_conds:
        lines.append(f"  {unchecked_conds} more conditions with fewer than {MIN_N} pictures each were not checked")
    for c in t.unsafe:  # OPEN and PARTIAL are never pooled
        m = y == c
        if m.sum() >= 2 * MIN_N:
            what = f"{t.classes[c]} {'missed' if task == 'phone' else 'called secured'}"
            patterns[what] = compare(danger[m], y[m], groups[m], {k: v[m] for k, v in conds.items() if 0 < v[m].sum() < m.sum()})
            lines += pattern_lines(what, patterns[what])
    unchecked = sum(ok[i].label_source != "human" for i in order)
    if not synth and unchecked:
        lines.append(f"  {unchecked} of the {len(order)} mistakes are on labels no person has checked: some may be wrong labels. "
                     "The confident ones are the first to check by hand. Nothing here changes a label.")
    tiles, listed = [], []
    for rank, i in enumerate(order, 1):
        s, says = ok[i], f"says {t.classes[j['pred'][i]]} {math.floor(j['conf'][i] * 100) / 100:.2f}"
        if rank <= max_tiles:
            note = f" < {thr:g}" if task == "phone" and y[i] == 1 and j["pred"][i] == 1 else ""
            tiles.append((shrink(C.read_image(s)), [f"true {t.classes[y[i]]}", says + note, f"#{rank} {SOURCE_TEXT.get(s.label_source, '?')}"],
                          RED if danger[i] else ORANGE if unseen[i] else None))
        listed.append({"n": rank, "id": s.rid, "true": t.classes[y[i]], "says": t.classes[j["pred"][i]], "confidence": round(float(j["conf"][i]), 3),
                       "dangerous": bool(danger[i]), "secured_unseen": bool(unseen[i]), "label_source": s.label_source, "scores": [round(float(v), 3) for v in p[i]]})
    title = f"{task}, {where}: {len(order)} mistakes in {len(y)} pictures, {int(danger.sum())} dangerous (red){'' if task == 'phone' else f', {int(unseen.sum())} secured unseen (orange)'}. Worst first, showing {len(tiles)}."
    lines.append(f"  {'sheet shows ' + str(len(tiles)) + ' of ' + str(len(order)) + ' mistakes, worst first' if tiles else 'no mistakes, so no sheet'}")
    numbers = {"n": len(y), "unreadable": len(broken), "wrong": int(wrong.sum()), "dangerous": int(danger.sum()), "n_groups": len(number),
               "dangerous_by_class": by_class, "secured_unseen": secured_unseen, "conditions_not_checked": unchecked_conds,
               "confusion": {"rows_true_cols_top_answer": list(t.classes), "matrix": cm.tolist()}, "patterns": patterns, "mistakes": listed}
    return lines, numbers, sheet(tiles, title) if tiles else None


def rows_by(key: str, path: Path) -> dict:
    """Records by id or path. Read after common.py has checked the same file."""
    return {r[key]: r for r in C.json_records(path.read_bytes(), path.name) if isinstance(r.get(key), str)} if path.is_file() else {}


def left_out(task: str, split: str, stats: dict, real: list, rows: dict) -> tuple[list[str], dict]:
    """What the manifest lists for this split but nobody scored: lines for the summary, and the numbers."""
    t, found, skipped = C.TASKS[task], {s.rid for s in real}, stats.get("manifest", {}).get("skipped_by_split", {})
    missing = [t.label_map[r["label"]] for i, r in rows.items() if i not in found and r.get("split") == split and not r.get("excluded")
               and isinstance(r.get("label"), str) and r["label"] in t.label_map and r.get("label_source") in C.REAL_LABEL_SOURCES]
    lines = []
    if out := skipped.get(split, {}):
        lines.append("  left out: " + ", ".join(f"{k} {v}" for k, v in out.items()))
    if loose := skipped.get("no split", {}):
        lines.append("  left out, in no split: " + ", ".join(f"{k} {v}" for k, v in loose.items()))
    if n := stats[split]["missing"] + stats[split].get("public_missing", 0):
        lines.append(f"  WARNING: {n} of {stats[split]['listed']} listed pictures are missing on this computer ({by_label(task, missing)}); "
                     "mistakes on them are not counted")
    return lines, {"listed": stats[split]["listed"], "missing": n, "left_out": out, "left_out_no_split": loose,
                   "missing_by_label": {t.classes[c]: k for c, k in sorted(Counter(missing).items())}}


def synth_samples(task: str, folder: Path, everything: bool, model: Path, model_sha256: str) -> tuple[list, str]:
    root = (C.REPO / "data" / "synth" / task).resolve()
    if not folder.resolve().is_relative_to(root):
        raise SystemExit(f"--synth must be a folder in data/synth/{task}")
    if not (folder / "labels.jsonl").is_file():
        raise SystemExit(f"no labels.jsonl in data/synth/{task}/{folder.name}")
    record, labels = run_record.read_record(model, model_sha256, C.RUNS), C.sha256_file(folder / "labels.jsonl")
    seen = run_record.trained_on(record, folder, labels, C.REPO)
    if everything and seen:
        raise SystemExit(f"--synth-all: the model was trained on {folder.name}, so most of it would look too good")
    share, checked = run_record.held_out_share(record, HELD_OUT[task], labels, C.REPO) if seen else (HELD_OUT[task], False)
    part = C.load_synth([folder], val_frac=1.0 if everything else share, classes=C.TASKS[task].classes)[1]
    if everything:
        what = "every crop" + (" (no record of what this model was trained on)" if seen is None else "")
    elif seen is False:
        what = f"{share:.0%} of it; the model was not trained on this folder"
    elif seen is None:
        what = "the part the trainer keeps out by default; no record of what this model was trained on"
    elif not checked:
        what = "the part the trainer keeps out; it could not be checked that this run did so"
    else:
        what = "the part kept out of training"
        if record.get("init", "imagenet") not in run_record.FRESH:
            what += " in this run (it went on from an earlier model, which was not checked)"
    return part, f"DRAWN pictures of {folder.name}, {what}; shows the tool runs, not how good the model is"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=tuple(C.TASKS), default="restraint")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--split", choices=("train", "val"), default="train", help="real crops; the test split is refused on purpose")
    ap.add_argument("--synth", type=Path, help="synthetic folder (lap bar and belt have a default)")
    ap.add_argument("--synth-all", action="store_true", help="score the whole folder: only if the model never trained on it")
    ap.add_argument("--max-tiles", type=int, default=64)
    a = ap.parse_args()
    if not 1 <= a.max_tiles <= 400:
        ap.error("--max-tiles must be 1 to 400")
    if a.task == "phone" and (a.synth or a.synth_all):
        ap.error("there are no synthetic phone pictures")
    out = output_folder(a.task, a.name, a.split)
    model = C.REPO / a.model
    if not model.is_file():
        raise SystemExit(f"no model file at {C.public_path(model, C.REPO)}")
    net = C.load_onnx(model)
    keep_other_model(out, net.sha256)
    thr = phone_gate(model, file_sha256=net.sha256).threshold if a.task == "phone" else 0.0

    head = [f"Mistakes of {a.task} model {C.public_path(model, C.REPO)} (sha256 {net.sha256[:12]})"]
    numbers: dict = {"task": a.task, "name": a.name, "split": a.split, "model_sha256": net.sha256}
    sheets: dict[str, bytes | None] = {}
    stats: dict = {}
    manifest = C.MANIFESTS / f"{a.task}_manifest.jsonl"
    real = C.load_real(a.task, splits=(a.split,), stats=stats)[a.split]
    rows = rows_by("id", manifest)
    out_lines, out_numbers = left_out(a.task, a.split, stats, real, rows)
    numbers["real"] = {"n": 0} | out_numbers
    if real:
        lines, scored, sheets["sheet_real.png"] = analyse(a.task, f"REAL {a.split} pictures", False, real, net, thr, rows, a.max_tiles)
        numbers["real"] = scored | out_numbers
        head += ["", *lines]
        if a.split == "train":
            head.append("  A model has usually learned its train pictures, so few mistakes here says nothing about new pictures.")
    else:
        head += ["", f"{a.task}: no usable real {a.split} pictures"
                 + ("" if manifest.is_file() else f" (training/data/{manifest.name} does not exist yet)")]
    head += out_lines
    folder = C.REPO / (a.synth or DEFAULT_SYNTH.get(a.task, ""))
    if a.synth or (a.task in DEFAULT_SYNTH and (folder / "labels.jsonl").is_file()):
        part, where = synth_samples(a.task, folder, a.synth_all, model, net.sha256)
        lines, numbers["synthetic"], sheets["sheet_synthetic.png"] = analyse(
            a.task, where, True, part, net, thr, rows_by("path", folder / "labels.jsonl"), a.max_tiles)
        head += ["", *lines]
    if not any(numbers.get(k, {}).get("n") for k in ("real", "synthetic")):
        raise SystemExit("\n".join([*head, "", "Nothing to look at: no pictures could be scored. Nothing written."]))

    text = "\n".join([*head, "", "A pattern is a hint where to look, not a proven cause.", PRIVACY])
    for f in OURS:
        refuse_if_git_sees(out / f)
        (out / f).unlink(missing_ok=True)  # a sheet of an earlier run must not pass for this one
    for f, png in sheets.items():
        if png:
            write_private(out / f, png)
    write_private(out / "summary.txt", (text + "\n").encode())
    write_private(out / "mistakes.json", json.dumps(numbers, indent=1).encode())
    print(text)
    print(f"Written to data/runs/{out.name}/: {', '.join(sorted(f.name for f in out.iterdir()))}")


if __name__ == "__main__":
    main()
