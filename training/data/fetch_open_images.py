"""Open Images V7 -> phone-in-hand crops (task "phone") and roller-coaster rider crops (task "restraint").

Licenses: Google lists the images as CC BY 2.0 (each image's own license URL, author and Flickr
landing page are read from the official image-ids CSV and recorded per crop); the annotations
are CC BY 4.0 (https://storage.googleapis.com/openimages/web/factsfigures_v7.html).

Stages (run in order; each is resumable and writes into data/train/_oi_meta/, gitignored):
  annotations  stream the official bbox CSVs (train/validation/test) and keep only the classes
               below -> filtered_bbox.csv (no 2 GB file is ever stored)
  imagelabels  stream the human-verified image-level labels and keep positive "Roller coaster" /
               "Amusement ride" images -> coaster_images.txt
  select       choose hand crops: positives = human-hand box overlapping a mobile-phone box;
               negatives = hand boxes in images with NO phone box ("empty" hand, or a hand
               overlapping a bottle/cup/remote/... box = "other_object"). Images with Boy/Girl
               boxes are skipped (child subjects). Caps per bucket -> selection.json
  imageids     stream the image-ids CSVs for license/author/URLs of the selected images
  download     fetch each selected image from the CVDF public mirror
               (open-images-dataset.s3.amazonaws.com), crop, resize to 160 px short side,
               write JPEG under data/train/phone/open_images/ (originals are not kept), and
               coaster images under data/train/_raw/oi_coaster/ for detector-based rider crops
  pose         YOLOX person + MediaPipe wrists on every downloaded image -> wrist crops with the
               live-pipeline geometry, labelled from the phone boxes (see stage_pose)
  phonebox     extra positives: phone box inside a detected person box (see stage_phonebox)
  coaster      run YOLOX person detection on the coaster images -> rider crops under
               data/train/restraint/open_images/ (label null: to be labelled by viewing)
  manifest     write records into training/data/{phone,restraint}_manifest.jsonl

Usage:  .venv/Scripts/python training/data/fetch_open_images.py all [--max-pos 3000]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import threading
import urllib.error
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from common import (
    DATA_ROOT,
    REPO,
    Http,
    decode_image,
    expand_box,
    log,
    make_record,
    merge_records,
    rel,
    save_crop,
    stream_lines,
)  # fmt: skip

META = DATA_ROOT / "_oi_meta"
BASE = "https://storage.googleapis.com/openimages"
BBOX_CSVS = {
    "train": f"{BASE}/v6/oidv6-train-annotations-bbox.csv",
    "validation": f"{BASE}/v5/validation-annotations-bbox.csv",
    "test": f"{BASE}/v5/test-annotations-bbox.csv",
}
IMAGEID_CSVS = {
    "train": f"{BASE}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": f"{BASE}/2018_04/validation/validation-images-with-rotation.csv",
    "test": f"{BASE}/2018_04/test/test-images-with-rotation.csv",
}
IMAGELABEL_CSVS = {
    "train": f"{BASE}/v7/oidv7-train-annotations-human-imagelabels.csv",
    "validation": f"{BASE}/v7/oidv7-val-annotations-human-imagelabels.csv",
    "test": f"{BASE}/v7/oidv7-test-annotations-human-imagelabels.csv",
}
FULL_TRAIN_IDS = f"{BASE}/2018_04/train/train-images-with-labels-with-rotation.csv"
MIRROR = "https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg"
OI_LICENSE_NOTE = "Open Images V7: image CC BY 2.0 (per image-ids CSV); annotations CC BY 4.0 (Google)"

HAND = "/m/0k65p"
PHONE = "/m/050k8"
CHILD = {"/m/01bl7v", "/m/05r655"}  # Boy, Girl
OTHER_OBJECTS = {
    "/m/04dr76w": "Bottle", "/m/02p5f1q": "Coffee cup", "/m/02jvh9": "Mug", "/m/0qjjc": "Remote control",
    "/m/0dv5r": "Camera", "/m/0hg7b": "Microphone", "/m/0bt_c3": "Book", "/m/01_5g": "Chopsticks",
    "/m/09tvcd": "Wine glass", "/m/02vqfm": "Coffee", "/m/071p9": "Ski", "/m/0cmx8": "Spoon",
    "/m/0dt3t": "Fork", "/m/04ctx": "Knife", "/m/0hdln": "Ruler", "/m/0k1tl": "Pen",
    "/m/02rgn06": "Volleyball", "/m/0wdt60w": "Rugby ball", "/m/01226z": "Football",
    "/m/0bh9flk": "Tablet computer", "/m/0cdn1": "Hamburger", "/m/0cxn2": "Ice cream", "/m/01599": "Beer",
    "/m/0271t": "Drink", "/m/02jnhm": "Tin can", "/m/0hnnb": "Umbrella", "/m/080hkjn": "Handbag",
}  # fmt: skip
COASTER_LABELS = {"/m/010l12": "Roller coaster", "/m/017rnr": "Amusement ride"}
CHILD_WORDS = (
    "boy",
    "girl",
    "kid",
    "child",
    "baby",
    "toddler",
    "son ",
    "daughter",
    "infant",
    "niece",
    "nephew",
)


def _keep_mids() -> set[str]:
    return {HAND, PHONE} | CHILD | set(OTHER_OBJECTS)


# --------------------------------------------------------------------------- stages


def stage_annotations() -> None:
    out = META / "filtered_bbox.csv"
    if out.is_file():
        log(f"annotations: {out} exists, skipping")
        return
    keep = _keep_mids()
    tmp = out.with_suffix(".tmp")
    n_in = n_out = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write("Subset,ImageID,LabelName,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction\n")
        for subset, url in BBOX_CSVS.items():
            log(f"annotations: streaming {url}")
            it = stream_lines(url)
            header = next(it).split(",")
            ix = {k: header.index(k) for k in ("ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax",
                                                "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction")}  # fmt: skip
            for line in it:
                n_in += 1
                p = line.split(",")
                if len(p) < 13 or p[ix["LabelName"]] not in keep:
                    continue
                f.write(",".join([subset] + [p[ix[k]] for k in ix]) + "\n")
                n_out += 1
                if n_out % 200000 == 0:
                    log(f"  kept {n_out} of {n_in}")
    tmp.replace(out)
    log(f"annotations: kept {n_out} boxes of {n_in}")


def stage_imagelabels() -> None:
    out = META / "coaster_images.txt"
    if out.is_file():
        log(f"imagelabels: {out} exists, skipping")
        return
    found: dict[str, str] = {}
    for subset, url in IMAGELABEL_CSVS.items():
        log(f"imagelabels: streaming {url}")
        it = stream_lines(url)
        next(it)
        for line in it:
            p = line.split(",")
            if len(p) >= 4 and p[2] in COASTER_LABELS and p[3].startswith("1"):
                found[p[0]] = f"{subset},{COASTER_LABELS[p[2]]}"
    out.write_text("".join(f"{k},{v}\n" for k, v in sorted(found.items())), encoding="utf-8")
    log(f"imagelabels: {len(found)} roller-coaster/amusement-ride images (all subsets, boxable or not)")


def _overlap(a, b) -> float:
    """Intersection area / area(a) for normalized (x1,y1,x2,y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def stage_select(max_pos: int, max_empty: int, max_other: int, max_pose: int = 3000, seed: int = 7) -> None:
    out = META / "selection.json"
    imgs: dict[str, dict] = defaultdict(lambda: {"subset": None, "boxes": []})
    with (META / "filtered_bbox.csv").open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            d = imgs[row["ImageID"]]
            d["subset"] = row["Subset"]
            box = (float(row["XMin"]), float(row["YMin"]), float(row["XMax"]), float(row["YMax"]))
            d["boxes"].append((row["LabelName"], box, row["IsGroupOf"] == "1", row["IsDepiction"] == "1"))
    log(f"select: {len(imgs)} images with any kept class")
    buckets: dict[str, list] = {"phone": [], "empty": [], "other_object": []}
    pose_phone: list[tuple[str, str]] = []
    skipped_child = 0
    for iid, d in imgs.items():
        labels = {b[0] for b in d["boxes"]}
        if labels & CHILD:
            skipped_child += 1
            continue
        phone_boxes = [b for b in d["boxes"] if b[0] == PHONE]
        if phone_boxes and not any(b[3] for b in phone_boxes):
            pose_phone.append((iid, d["subset"]))
        if HAND not in labels:
            continue
        if any(b[3] for b in d["boxes"] if b[0] in (HAND, PHONE)):
            continue  # depictions (drawings, screens, posters)
        hands = [b[1] for b in d["boxes"] if b[0] == HAND and not b[2]]
        hands = [h for h in hands if (h[2] - h[0]) * (h[3] - h[1]) >= 0.003]
        phones = [b[1] for b in d["boxes"] if b[0] == PHONE]
        others = [(b[0], b[1]) for b in d["boxes"] if b[0] in OTHER_OBJECTS]
        crops = []
        if phones:
            for h in hands:
                best = max(phones, key=lambda p: _overlap(p, h))
                if _overlap(best, h) >= 0.15 or _overlap(h, best) >= 0.15:
                    crops.append(("phone", _union(h, best), h))
            # hands far from any phone in a phone image are ambiguous (phone may be off-box): skipped
        else:
            for h in hands:
                obj = [o for o in others if _overlap(o[1], h) >= 0.15 or _overlap(h, o[1]) >= 0.15]
                if obj:
                    crops.append(("other_object", _union(h, obj[0][1]), h, OTHER_OBJECTS[obj[0][0]]))
                elif not others:
                    crops.append(("empty", h, h))
        if not crops:
            continue
        by = defaultdict(list)
        for c in crops:
            by[c[0]].append(c)
        for kind, cs in by.items():
            buckets[kind].append((iid, d["subset"], cs[:2]))
    rng = random.Random(seed)
    caps = {"phone": max_pos, "empty": max_empty, "other_object": max_other}
    sel = {}
    for kind, items in buckets.items():
        rng.shuffle(items)
        log(f"select: bucket {kind}: {len(items)} candidate images, taking {min(len(items), caps[kind])}")
        for iid, subset, cs in items[: caps[kind]]:
            sel.setdefault(iid, {"subset": subset, "crops": []})
            for c in cs:
                sel[iid]["crops"].append(
                    {"kind": c[0], "box": c[1], "hand": c[2], "object": c[3] if len(c) > 3 else None}
                )
    rng.shuffle(pose_phone)
    log(
        f"select: {len(pose_phone)} images with (non-depiction) phone boxes for pose-based wrist crops, taking {min(len(pose_phone), max_pose)}"
    )
    for iid, subset in pose_phone[:max_pose]:
        sel.setdefault(iid, {"subset": subset, "crops": []})
    for iid, s in sel.items():  # every selected image also gets pose-based wrist crops (stage "pose")
        s["phone_boxes"] = [b[1] for b in imgs[iid]["boxes"] if b[0] == PHONE and not b[3]]
    log(f"select: skipped {skipped_child} images with Boy/Girl boxes; selected {len(sel)} images")
    out.write_text(json.dumps(sel), encoding="utf-8")


def stage_imageids() -> None:
    out = META / "imageids.json"
    sel = json.loads((META / "selection.json").read_text(encoding="utf-8"))
    want = set(sel)
    coaster = {}
    cp = META / "coaster_images.txt"
    if cp.is_file():
        for line in cp.read_text(encoding="utf-8").splitlines():
            iid, subset, lab = line.split(",", 2)
            coaster[iid] = lab
    want |= set(coaster)
    meta = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    if want <= set(meta):
        log("imageids: all present")
        return
    for url in IMAGEID_CSVS.values():
        log(f"imageids: streaming {url}")
        it = stream_lines(url)
        header = next(it)
        cols = next(csv.reader([header]))
        for row in csv.reader(it):
            if not row or row[0] not in want:
                continue
            m = dict(zip(cols, row, strict=False))
            m["coaster_label"] = coaster.get(row[0])
            meta[row[0]] = m
    missing = (set(coaster) | set(sel)) - set(meta)
    if missing:
        log(f"imageids: {len(missing)} ids not in the boxable lists; streaming {FULL_TRAIN_IDS}")
        it = stream_lines(FULL_TRAIN_IDS)
        cols = next(csv.reader([next(it)]))
        for row in csv.reader(it):
            if row and row[0] in missing:
                m = dict(zip(cols, row, strict=False))
                m["coaster_label"] = coaster.get(row[0])
                meta[row[0]] = m
    out.write_text(json.dumps(meta), encoding="utf-8")
    log(
        f"imageids: metadata for {len(meta)} of {len(want)} wanted images "
        f"({len(set(coaster) & set(meta))} coaster images are in the boxable set)"
    )


def _child_title(m: dict) -> bool:
    t = " " + (m.get("Title") or "").lower() + " "
    return any(w in t for w in CHILD_WORDS)


def stage_download(threads: int = 4, max_coaster: int = 1500) -> None:
    sel = json.loads((META / "selection.json").read_text(encoding="utf-8"))
    meta = json.loads((META / "imageids.json").read_text(encoding="utf-8"))
    done_path = META / "downloaded.jsonl"
    done = {}
    if done_path.is_file():
        for line in done_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["image_id"]] = rec
    done = {k: v for k, v in done.items() if not v["status"].startswith("error")}  # retry failures
    coaster_ids = [k for k, m in meta.items() if m.get("coaster_label")][:max_coaster]
    jobs = [k for k in sel if k in meta] + [k for k in coaster_ids if k not in sel]
    jobs = [k for k in jobs if k not in done]
    log(f"download: {len(jobs)} images to fetch ({len(done)} already done)")
    lock = threading.Lock()
    http = Http(min_interval=0.0, timeout=60)
    flickr = Http(min_interval=1.0, timeout=60)
    total_bytes = [0]

    def work(iid: str) -> None:
        m = meta[iid]
        rec = {"image_id": iid, "status": "ok", "crops": []}
        try:
            if m.get("Rotation") not in ("0.0", "0", "", None):
                rec["status"] = "skip_rotation"
            elif not m.get("License", "").startswith("https://creativecommons.org/licenses/by/"):
                rec["status"] = "skip_license"
            elif _child_title(m):
                rec["status"] = "skip_child_title"
            else:
                try:
                    b = http.get(MIRROR.format(subset=m["Subset"], image_id=iid))
                    rec["fetched_from"] = "cvdf_mirror"
                except urllib.error.HTTPError as e:
                    # The CVDF mirror only hosts the boxable subset; fall back to the Flickr copy
                    # listed in the official image-ids CSV (same image, same CC BY 2.0 license).
                    if e.code != 404 or not (m.get("Thumbnail300KURL") or m.get("OriginalURL")):
                        raise
                    b = flickr.get(m.get("Thumbnail300KURL") or m["OriginalURL"], retries=2)
                    rec["fetched_from"] = "flickr_thumbnail300k"
                total_bytes[0] += len(b)
                img = decode_image(b)
                if img is None:
                    rec["status"] = "decode_error"
                else:
                    H, W = img.shape[:2]
                    for ci, c in enumerate(sel.get(iid, {}).get("crops", [])):
                        x1, y1, x2, y2 = c["box"]
                        hx1, hy1, hx2, hy2 = c["hand"]
                        if min((hx2 - hx1) * W, (hy2 - hy1) * H) < 28:
                            continue
                        box = expand_box((x1 * W, y1 * H, x2 * W, y2 * H), W, H, pad=0.25, square=True)
                        rp = f"data/train/phone/open_images/{iid}_{ci}.jpg"
                        sha = save_crop(img, box, rp)
                        if sha:
                            rec["crops"].append(
                                {**c, "path": rp, "sha256": sha, "pix_box": box, "img_wh": [W, H]}
                            )
                    if iid in sel:
                        p = DATA_ROOT / "_raw" / "oi" / f"{iid}.jpg"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        s = 1280 / max(H, W)
                        small = (
                            cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
                            if s < 1
                            else img
                        )
                        cv2.imwrite(str(p), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if m.get("coaster_label"):
                        p = DATA_ROOT / "_raw" / "oi_coaster" / f"{iid}.jpg"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        s = 1280 / max(H, W)
                        small = (
                            cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
                            if s < 1
                            else img
                        )
                        cv2.imwrite(str(p), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        rec["coaster_raw"] = rel(p)
        except Exception as e:  # network/404: record and move on
            rec["status"] = f"error:{type(e).__name__}:{str(e)[:80]}"
        with lock:
            with done_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(max_workers=threads) as ex:
        for i, _ in enumerate(ex.map(work, jobs)):
            if i % 200 == 0:
                log(f"  {i}/{len(jobs)} images, {total_bytes[0] / 1e9:.2f} GB")
    log(f"download: done, {total_bytes[0] / 1e9:.2f} GB fetched this run")


def _inside_frac(obj, box) -> float:
    ix = max(0.0, min(obj[2], box[2]) - max(obj[0], box[0]))
    iy = max(0.0, min(obj[3], box[3]) - max(obj[1], box[1]))
    return ix * iy / max(1e-9, (obj[2] - obj[0]) * (obj[3] - obj[1]))


def stage_pose() -> None:
    """Wrist crops with the live-pipeline geometry (app.vision.augment.wrist_crop_regions) on the
    downloaded images; labelled from the Open Images phone boxes:
      phone    a phone box is >= 50 % inside the crop AND a wrist lies within the phone box
               grown by 50 % of its longer side
      no_phone the image has NO phone box at all
      (skip)   anything in between (phone partly in the crop, or not near a wrist)"""
    from common import add_backend_to_path

    add_backend_to_path()
    from app.vision.augment import wrist_crop_regions
    from app.vision.detectors import YoloxOnnxDetector
    from app.vision.pose import MEDIAPIPE_LANDMARKS, MediaPipePose

    sel = json.loads((META / "selection.json").read_text(encoding="utf-8"))
    det = YoloxOnnxDetector(REPO / "models" / "yolox_nano.onnx", keep_labels=frozenset({"person"}),
                            score_threshold=0.45, person_score_threshold=0.45, num_threads=2)  # fmt: skip
    pose = MediaPipePose(REPO / "models" / "pose_landmarker_lite.task")
    li, ri = MEDIAPIPE_LANDMARKS.index("left_wrist"), MEDIAPIPE_LANDMARKS.index("right_wrist")
    out = META / "pose_crops.jsonl"
    raws = sorted((DATA_ROOT / "_raw" / "oi").glob("*.jpg"))
    stats = defaultdict(int)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for n, p in enumerate(raws):
            s = sel.get(p.stem)
            if s is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            phones = [(b[0] * W, b[1] * H, b[2] * W, b[3] * H) for b in s.get("phone_boxes", [])]
            persons = [d for d in det.detect(img) if d.label == "person" and d.confidence >= 0.45]
            persons.sort(key=lambda d: -(d.bbox[3] - d.bbox[1]))
            plist = []
            wr = {}
            for k, d in enumerate(persons[:4]):
                if d.bbox[3] - d.bbox[1] < 80:
                    continue
                kps = pose.estimate(img, d.bbox)
                if not kps:
                    continue
                pts = [(0.0, 0.0, 0.0)] * 17
                pts[9] = (kps[li].x, kps[li].y, kps[li].confidence)
                pts[10] = (kps[ri].x, kps[ri].y, kps[ri].confidence)
                plist.append((str(k), d.bbox, pts))
                wr[str(k)] = [(x, y) for x, y, c in (pts[9], pts[10]) if c >= 0.5]
            for tid, box in wrist_crop_regions(plist, (W, H)):
                if min(box[2] - box[0], box[3] - box[1]) < 48:
                    stats["too_small"] += 1
                    continue
                label = None
                if not phones:
                    label = "no_phone"
                else:
                    for ph in phones:
                        g = 0.5 * max(ph[2] - ph[0], ph[3] - ph[1])
                        near = any(
                            ph[0] - g <= x <= ph[2] + g and ph[1] - g <= y <= ph[3] + g for x, y in wr[tid]
                        )
                        if _inside_frac(ph, box) >= 0.5 and near:
                            label = "phone"
                            break
                if label is None:
                    stats["ambiguous"] += 1
                    continue
                rp = f"data/train/phone/open_images/{p.stem}_w{tid}.jpg"
                bi = tuple(int(v) for v in box)
                sha = save_crop(img, bi, rp)
                if sha:
                    stats[label] += 1
                    f.write(
                        json.dumps(
                            {"image_id": p.stem, "path": rp, "sha256": sha, "label": label, "pix_box": bi}
                        )
                        + "\n"
                    )
            if n % 500 == 0:
                log(f"  pose {n}/{len(raws)} {dict(stats)}")
    pose.close()
    log(f"pose: {dict(stats)}")


def stage_phonebox() -> None:
    """Extra positives: a (non-depiction, non-group) phone box lying >= 80 % inside a detected person
    box (person >= 120 px tall) -> square crop centred on the phone, side = max(0.45 * person height,
    2.2 * phone size) - the scale of the live wrist crop. Images that already gave a pose/hand-box
    positive are skipped. Label "phone" (rule recorded); noisier than the hand-box rule, because a
    phone in front of a person is not always in their hand."""
    from common import add_backend_to_path

    add_backend_to_path()
    from app.vision.detectors import YoloxOnnxDetector

    sel = json.loads((META / "selection.json").read_text(encoding="utf-8"))
    have = set()
    for line in (META / "pose_crops.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if c["label"] == "phone":
            have.add(c["image_id"])
    for line in (META / "downloaded.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if any(c["kind"] == "phone" for c in rec.get("crops", [])):
            have.add(rec["image_id"])
    det = YoloxOnnxDetector(REPO / "models" / "yolox_nano.onnx", keep_labels=frozenset({"person"}),
                            score_threshold=0.45, person_score_threshold=0.45, num_threads=2)  # fmt: skip
    out = META / "phonebox_crops.jsonl"
    n = 0
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for p in sorted((DATA_ROOT / "_raw" / "oi").glob("*.jpg")):
            s_ = sel.get(p.stem)
            if not s_ or not s_.get("phone_boxes") or p.stem in have:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            persons = [
                d.bbox for d in det.detect(img) if d.label == "person" and d.bbox[3] - d.bbox[1] >= 120
            ]
            k = 0
            for b in s_["phone_boxes"]:
                ph = (b[0] * W, b[1] * H, b[2] * W, b[3] * H)
                if min(ph[2] - ph[0], ph[3] - ph[1]) < 10:
                    continue
                owner = [q for q in persons if _inside_frac(ph, q) >= 0.8]
                if not owner or k >= 2:
                    continue
                q = max(owner, key=lambda q: q[3] - q[1])
                side = max(0.45 * (q[3] - q[1]), 2.2 * max(ph[2] - ph[0], ph[3] - ph[1]))
                cx, cy = (ph[0] + ph[2]) / 2, (ph[1] + ph[3]) / 2
                box = (
                    max(0, int(cx - side / 2)),
                    max(0, int(cy - side / 2)),
                    min(W, int(cx + side / 2)),
                    min(H, int(cy + side / 2)),
                )
                if min(box[2] - box[0], box[3] - box[1]) < 48:
                    continue
                rp = f"data/train/phone/open_images/{p.stem}_b{k}.jpg"
                sha = save_crop(img, box, rp)
                if sha:
                    f.write(
                        json.dumps(
                            {"image_id": p.stem, "path": rp, "sha256": sha, "label": "phone", "pix_box": box}
                        )
                        + "\n"
                    )
                    n += 1
                    k += 1
    log(f"phonebox: {n} extra phone crops")


def stage_coaster(min_conf: float = 0.45) -> None:
    from common import add_backend_to_path

    add_backend_to_path()
    from app.vision.detectors import YoloxOnnxDetector

    det = YoloxOnnxDetector(REPO / "models" / "yolox_nano.onnx", keep_labels=frozenset({"person"}),
                            score_threshold=min_conf, person_score_threshold=min_conf, num_threads=2)  # fmt: skip
    out = META / "coaster_crops.jsonl"
    raw = sorted((DATA_ROOT / "_raw" / "oi_coaster").glob("*.jpg"))
    n = 0
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for p in raw:
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            dets = [d for d in det.detect(img) if d.label == "person" and d.confidence >= min_conf]
            dets.sort(key=lambda d: -(d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            for k, d in enumerate(dets[:4]):
                x1, y1, x2, y2 = d.bbox
                if min(x2 - x1, y2 - y1) < 48:
                    continue
                box = expand_box(d.bbox, W, H, pad=0.12)
                rp = f"data/train/restraint/open_images/{p.stem}_p{k}.jpg"
                sha = save_crop(img, box, rp)
                if sha:
                    f.write(json.dumps({"image_id": p.stem, "path": rp, "sha256": sha, "det_conf": round(d.confidence, 3),
                                        "pix_box": box}) + "\n")  # fmt: skip
                    n += 1
    log(f"coaster: {n} rider crops from {len(raw)} coaster images")


def _base_record(iid: str, m: dict) -> dict:
    return dict(
        source="open_images",
        source_url=m.get("OriginalLandingURL"),
        image_url=m.get("OriginalURL"),
        author=m.get("Author"),
        license="CC BY 2.0" if "/by/2.0" in (m.get("License") or "") else m.get("License"),
        license_url=m.get("License"),
        parent_image_id=f"oi:{iid}",
        oi_image_id=iid,
        oi_subset=m.get("Subset"),
        annotations_license="CC BY 4.0 (Open Images annotations)",
    )


def stage_manifest() -> None:
    meta = json.loads((META / "imageids.json").read_text(encoding="utf-8"))
    phone_recs, rest_recs = [], []
    for line in (META / "downloaded.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["status"] != "ok":
            continue
        m = meta[rec["image_id"]]
        for c in rec["crops"]:
            cid = "oi_" + Path(c["path"]).stem
            label = "phone" if c["kind"] == "phone" else "no_phone"
            phone_recs.append(make_record(
                id=cid, path=c["path"], task="phone", label=label, label_source="open_images_bbox", split=None,
                sha256=c["sha256"], crop_method="Open Images hand box (union with phone/object box) +25%, square", neg_kind=None if label == "phone" else c["kind"], held_object=c.get("object"),
                **_base_record(rec["image_id"], m)))  # fmt: skip
    pp = META / "pose_crops.jsonl"
    if pp.is_file():
        for line in pp.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            phone_recs.append(make_record(
                id="oi_" + Path(c["path"]).stem, path=c["path"], task="phone", label=c["label"], label_source="open_images_bbox",
                split=None, sha256=c["sha256"], crop_method="app.vision.augment.wrist_crop_regions (YOLOX person + MediaPipe wrists)",
                label_rule="phone box >=50% inside crop and near a wrist; no_phone = image has no phone box",
                **_base_record(c["image_id"], meta[c["image_id"]])))  # fmt: skip
    bp = META / "phonebox_crops.jsonl"
    if bp.is_file():
        for line in bp.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            phone_recs.append(make_record(
                id="oi_" + Path(c["path"]).stem, path=c["path"], task="phone", label="phone", label_source="open_images_bbox",
                split=None, sha256=c["sha256"], crop_method="square around Open Images phone box, side max(0.45*person h, 2.2*phone)",
                label_rule="phone box >=80% inside a detected person box (not necessarily in hand)",
                **_base_record(c["image_id"], meta[c["image_id"]])))  # fmt: skip
    cp = META / "coaster_crops.jsonl"
    if cp.is_file():
        for line in cp.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            m = meta.get(c["image_id"])
            if not m:
                continue
            rest_recs.append(make_record(
                id="oi_" + Path(c["path"]).stem, path=c["path"], task="restraint", label=None, label_source=None,
                split=None, sha256=c["sha256"], crop_method="yolox_nano person box +12%", det_conf=c["det_conf"],
                oi_image_label=m.get("coaster_label"), **_base_record(c["image_id"], m)))  # fmt: skip
    merge_records("phone", phone_recs, replace_source="open_images")
    if rest_recs:
        merge_records("restraint", rest_recs, replace_source="open_images")
    log(
        f"manifest: {len(phone_recs)} phone-task crops, {len(rest_recs)} restraint-task crops from Open Images"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "annotations",
            "imagelabels",
            "select",
            "imageids",
            "download",
            "pose",
            "phonebox",
            "coaster",
            "manifest",
            "all",
        ],
    )
    ap.add_argument("--max-pos", type=int, default=3000)
    ap.add_argument("--max-empty", type=int, default=2200)
    ap.add_argument("--max-other", type=int, default=1300)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    META.mkdir(parents=True, exist_ok=True)
    st = a.stage
    if st in ("annotations", "all"):
        stage_annotations()
    if st in ("imagelabels", "all"):
        stage_imagelabels()
    if st in ("select", "all"):
        stage_select(a.max_pos, a.max_empty, a.max_other)
    if st in ("imageids", "all"):
        stage_imageids()
    if st in ("download", "all"):
        stage_download(a.threads)
    if st in ("pose", "all"):
        stage_pose()
    if st in ("phonebox", "all"):
        stage_phonebox()
    if st in ("coaster", "all"):
        stage_coaster()
    if st in ("manifest", "all"):
        stage_manifest()


if __name__ == "__main__":
    main()
