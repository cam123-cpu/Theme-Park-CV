"""Wikimedia Commons -> real ride imagery for the restraint task (plus incidental phone negatives).

Only freely licensed files are kept: CC0, public domain marks, CC BY, CC BY-SA. Anything NC/ND,
non-free, GFDL-only or with an unclear license is skipped. License, author and file page are
recorded per crop from the Commons API (extmetadata).

Stages (resumable; working files under data/train/_commons_meta/, gitignored):
  search    full-text file searches (namespace 6, bitmaps) for ride / restraint / station terms
  info      imageinfo + extmetadata in batches of 50; license filter; child-subject keyword filter
  download  1280 px thumbnails (upload.wikimedia.org) -> data/train/_raw/commons/
  crop      YOLOX-Nano person boxes (+12 % sides, +25 % below, where the lap bar sits) ->
            data/train/restraint/commons/<file>_p<k>.jpg; for "close-up" queries (seat / lap bar /
            restraint) and for images without any detected person also a centre square crop
            of the whole image (<file>_full.jpg)
  manifest  records into training/data/restraint_manifest.jsonl (label null until labelled)

Politeness: generic User-Agent, >= 1 s between requests, Retry-After / exponential backoff on 429.

Usage: .venv/Scripts/python training/data/fetch_commons.py all [--max-files 2500]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import urllib.parse
from pathlib import Path

import cv2
from common import DATA_ROOT, REPO, Http, expand_box, log, make_record, merge_records, save_crop

META = DATA_ROOT / "_commons_meta"
RAW = DATA_ROOT / "_raw" / "commons"
API = "https://commons.wikimedia.org/w/api.php?"
THUMB_W = 1280

# (query, tag). Tag "closeup" = the subject is likely a seat/restraint itself (also keep a full crop).
QUERIES: list[tuple[str, str]] = [
    ('"lap bar"', "closeup"),
    ('"lap bars"', "closeup"),
    ('"over-the-shoulder" restraint', "closeup"),
    ('"shoulder harness" coaster', "closeup"),
    ('"roller coaster" restraint', "closeup"),
    ('"roller coaster" restraints', "closeup"),
    ("coaster restraint", "closeup"),
    ('"roller coaster" seat', "closeup"),
    ('"roller coaster" seats', "closeup"),
    ("coaster seats", "closeup"),
    ('"lap restraint"', "closeup"),
    ('"ride vehicle" seats', "closeup"),
    ('"roller coaster" train station', "scene"),
    ("coaster station train", "scene"),
    ('"roller coaster" riders', "scene"),
    ('"roller coaster" passengers', "scene"),
    ('"roller coaster" people riding', "scene"),
    ('"roller coaster" car', "scene"),
    ('"roller coaster" train', "scene"),
    ("coaster train loading", "scene"),
    ('"wooden coaster" train', "scene"),
    ('"inverted coaster" train', "scene"),
    ('"mine train" coaster', "scene"),
    ('"wild mouse" car', "scene"),
    ('"dark ride" vehicle', "scene"),
    ('"log flume" boat', "scene"),
    ('"amusement ride" riders', "scene"),
    ('"amusement ride" seats', "closeup"),
    ('"drop tower" seats', "closeup"),
    ('"Achterbahn" Bügel', "closeup"),
    ("Achterbahn Zug Station", "scene"),
    ("Achterbahn Fahrgäste", "scene"),
    ('"montagnes russes" train', "scene"),
    # second pass: empty trains in stations (raised restraints -> OPEN examples)
    ('coaster train "in the station"', "closeup"),
    ("coaster train waiting station empty", "closeup"),
    ('"roller coaster" train station loading platform', "closeup"),
    ("coaster car seats harness", "closeup"),
]
FREE_RE = re.compile(
    r"^(cc0|cc-zero|public domain|pd\b|pd-|cc[ -]by(-sa)?[ -]?\d|cc[ -]by(-sa)?$|attribution$|attribution-sharealike)",
    re.I,
)
BAD_RE = re.compile(r"(\bnc\b|non-?commercial|\bnd\b|no-?deriv|fair use|non-free|gfdl$)", re.I)
# Full-text search also matches railway "trains"/"cars": require a ride word in title/description.
RIDE_RE = re.compile(
    r"(coaster|achterbahn|montagnes? russes|monta[nñ]a rusa|ottovolante|ride|flume|amusement|theme park|"
    r"freizeitpark|kirmes|fun ?fair|attraction|lunapark|parque|vergn[uü]gungspark|kermis|park)",
    re.I,
)
CHILD_RE = re.compile(
    r"\b(kid|kids|kiddie|kiddy|child|children|boy|boys|girl|girls|baby|toddler|son|daughter|kinder|enfants?)\b",
    re.I,
)


def _strip_html(s: str | None) -> str | None:
    if not s:
        return s
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip() or None


def stage_search(http: Http, per_query: int = 500) -> None:
    out = META / "candidates.json"
    cand: dict[str, list[str]] = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    done_q = (
        set(json.loads((META / "queries_done.json").read_text(encoding="utf-8")))
        if (META / "queries_done.json").is_file()
        else set()
    )
    for q, tag in QUERIES:
        if q in done_q:
            continue
        got = 0
        offset = 0
        while got < per_query:
            params = {"action": "query", "list": "search", "srnamespace": 6, "srsearch": f"{q} filetype:bitmap",
                      "srlimit": 100, "sroffset": offset, "format": "json", "srinfo": "", "srprop": ""}  # fmt: skip
            d = http.json(API + urllib.parse.urlencode(params))
            hits = d.get("query", {}).get("search", [])
            for x in hits:
                cand.setdefault(x["title"], [])
                if f"{tag}:{q}" not in cand[x["title"]]:
                    cand[x["title"]].append(f"{tag}:{q}")
            got += len(hits)
            if "continue" not in d or not hits:
                break
            offset = d["continue"]["sroffset"]
        log(f"search: {q!r}: {got} hits (total unique {len(cand)})")
        done_q.add(q)
        out.write_text(json.dumps(cand), encoding="utf-8")
        (META / "queries_done.json").write_text(json.dumps(sorted(done_q)), encoding="utf-8")


def stage_info(http: Http) -> None:
    cand = json.loads((META / "candidates.json").read_text(encoding="utf-8"))
    out = META / "info.json"
    info: dict[str, dict] = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    todo = [t for t in cand if t not in info]
    log(f"info: {len(todo)} titles to query")
    for i in range(0, len(todo), 50):
        batch = todo[i : i + 50]
        params = {"action": "query", "prop": "imageinfo", "titles": "|".join(batch), "iiprop": "url|size|mime|extmetadata",
                  "iiurlwidth": THUMB_W, "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|NonFree|UsageTerms|Restrictions",
                  "format": "json"}  # fmt: skip
        d = http.json(API + urllib.parse.urlencode(params))
        norm = {n["to"]: n["from"] for n in d.get("query", {}).get("normalized", [])}
        for p in d.get("query", {}).get("pages", {}).values():
            title = norm.get(p["title"], p["title"])
            ii = (p.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata", {})
            g = lambda k, em=em: (em.get(k) or {}).get("value")  # noqa: E731
            lic = _strip_html(g("LicenseShortName")) or ""
            desc = _strip_html(g("ImageDescription")) or ""
            rec = {
                "title": p["title"], "pageid": p.get("pageid"), "mime": ii.get("mime"), "width": ii.get("width"),
                "height": ii.get("height"), "url": ii.get("url"), "thumburl": ii.get("thumburl"),
                "descriptionurl": ii.get("descriptionurl"), "license": lic, "license_url": g("LicenseUrl"),
                "author": (_strip_html(g("Artist")) or "")[:200] or None, "credit": (_strip_html(g("Credit")) or "")[:200] or None,
                "description": desc[:400], "nonfree": g("NonFree"), "restrictions": g("Restrictions"), "tags": cand.get(title, []),
            }  # fmt: skip
            ok = (
                bool(FREE_RE.search(lic))
                and not BAD_RE.search(lic)
                and str(rec["nonfree"]).lower() not in ("true", "1")
            )
            if not ok:
                rec["skip"] = f"license:{lic or 'unknown'}"
            elif rec["mime"] not in ("image/jpeg", "image/png", "image/webp", "image/tiff"):
                rec["skip"] = f"mime:{rec['mime']}"
            elif CHILD_RE.search(p["title"] + " " + desc):
                rec["skip"] = "child_keyword"
            elif (rec["width"] or 0) < 400 or (rec["height"] or 0) < 300:
                rec["skip"] = "too_small"
            info[title] = rec
        if (i // 50) % 10 == 0:
            log(f"  info {i + len(batch)}/{len(todo)}")
            out.write_text(json.dumps(info), encoding="utf-8")
    out.write_text(json.dumps(info), encoding="utf-8")
    skips: dict[str, int] = {}
    for r in info.values():
        k = (r.get("skip") or "ok").split(":")[0]
        skips[k] = skips.get(k, 0) + 1
    log(f"info: {len(info)} files; {skips}")


def _fname(title: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", title.removeprefix("File:").rsplit(".", 1)[0]).strip("_")[:60]
    import hashlib

    return f"{stem}_{hashlib.sha1(title.encode()).hexdigest()[:8]}"


def stage_download(http: Http, max_files: int) -> None:
    info = json.loads((META / "info.json").read_text(encoding="utf-8"))
    RAW.mkdir(parents=True, exist_ok=True)
    ok = [
        r
        for r in info.values()
        if not r.get("skip") and RIDE_RE.search(r["title"] + " " + (r.get("description") or ""))
    ]
    # closeups first, then scenes with the most query hits
    ok.sort(key=lambda r: (not any(t.startswith("closeup") for t in r["tags"]), -len(r["tags"]), r["title"]))
    ok = ok[:max_files]
    n_new = 0
    for i, r in enumerate(ok):
        p = RAW / f"{_fname(r['title'])}.jpg"
        if p.is_file():
            continue
        # The API appends "?utm_source=..." tracking parameters; the bare URL is the cached one.
        url = (r.get("thumburl") or r["url"]).split("?", 1)[0]
        try:
            b = http.get(url)
        except Exception as e:
            log(f"  download failed {r['title']}: {e}")
            continue
        import numpy as np

        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        n_new += 1
        if i % 100 == 0:
            log(f"  download {i}/{len(ok)}")
    log(f"download: {n_new} new files, {len(list(RAW.glob('*.jpg')))} on disk")


def stage_crop(min_conf: float = 0.4) -> None:
    from common import add_backend_to_path

    add_backend_to_path()
    from app.vision.detectors import YoloxOnnxDetector

    det = YoloxOnnxDetector(REPO / "models" / "yolox_nano.onnx", keep_labels=frozenset({"person"}),
                            score_threshold=min_conf, person_score_threshold=min_conf, num_threads=2)  # fmt: skip
    info = json.loads((META / "info.json").read_text(encoding="utf-8"))
    by_f = {_fname(t): r for t, r in info.items() if not r.get("skip")}
    out = META / "crops.jsonl"
    n = 0
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for p in sorted(RAW.glob("*.jpg")):
            r = by_f.get(p.stem)
            if r is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            dets = [d for d in det.detect(img) if d.label == "person" and d.confidence >= min_conf]
            dets.sort(key=lambda d: -(d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            n_person = 0
            for k, d in enumerate(dets[:6]):
                x1, y1, x2, y2 = d.bbox
                if min(x2 - x1, y2 - y1) < 56:
                    continue
                bw, bh = x2 - x1, y2 - y1
                box = (
                    max(0, int(x1 - 0.12 * bw)),
                    max(0, int(y1 - 0.05 * bh)),
                    min(W, int(x2 + 0.12 * bw)),
                    min(H, int(y2 + 0.25 * bh)),
                )
                rp = f"data/train/restraint/commons/{p.stem}_p{k}.jpg"
                sha = save_crop(img, box, rp)
                if sha:
                    f.write(json.dumps({"stem": p.stem, "title": r["title"], "path": rp, "sha256": sha, "kind": "person",
                                        "det_conf": round(d.confidence, 3), "pix_box": box}) + "\n")  # fmt: skip
                    n += 1
                    n_person += 1
            # whole-image crop for close-ups, and for scenes without riders (empty trains: open/closed bars)
            if n_person == 0 or any(t.startswith("closeup") for t in r["tags"]):
                s = min(H, W)
                box = expand_box(((W - s) / 2, (H - s) / 2, (W + s) / 2, (H + s) / 2), W, H, pad=0.0)
                rp = f"data/train/restraint/commons/{p.stem}_full.jpg"
                sha = save_crop(img, box, rp)
                if sha:
                    f.write(
                        json.dumps(
                            {
                                "stem": p.stem,
                                "title": r["title"],
                                "path": rp,
                                "sha256": sha,
                                "kind": "full",
                                "pix_box": box,
                            }
                        )
                        + "\n"
                    )
                    n += 1
        manual = json.loads((REPO / "training/data/commons_manual_crops.json").read_text(encoding="utf-8"))[
            "crops"
        ]
        for stem, boxes in manual.items():
            r = by_f.get(stem)
            img = cv2.imread(str(RAW / f"{stem}.jpg")) if r else None
            if img is None:
                continue
            for k, box in enumerate(boxes):
                rp = f"data/train/restraint/commons/{stem}_m{k}.jpg"
                sha = save_crop(img, box, rp)
                if sha:
                    f.write(
                        json.dumps(
                            {
                                "stem": stem,
                                "title": r["title"],
                                "path": rp,
                                "sha256": sha,
                                "kind": "manual",
                                "pix_box": box,
                            }
                        )
                        + "\n"
                    )
                    n += 1
    log(f"crop: {n} crops")


def stage_manifest() -> None:
    info = json.loads((META / "info.json").read_text(encoding="utf-8"))
    recs = []
    for line in (META / "crops.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        r = (
            info[c["title"]]
            if c["title"] in info
            else next(v for v in info.values() if v["title"] == c["title"])
        )
        recs.append(make_record(
            id="cm_" + Path(c["path"]).stem, path=c["path"], task="restraint", label=None, label_source=None,
            source="wikimedia_commons", source_url=r["descriptionurl"], image_url=r["url"], author=r["author"] or r["credit"],
            license=r["license"], license_url=r["license_url"], split=None, sha256=c["sha256"],
            parent_image_id="commons:" + r["title"].removeprefix("File:"),
            crop_method={"person": "yolox_nano person box (+12% sides, +25% below)", "manual": "hand-drawn seat box (commons_manual_crops.json)"}.get(
                c["kind"], "centre square of whole image"),
            commons_query_tags=r["tags"]))  # fmt: skip
    merge_records("restraint", recs, replace_source="wikimedia_commons")
    log(f"manifest: {len(recs)} Commons restraint-task crops")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["search", "info", "download", "crop", "manifest", "all"])
    ap.add_argument("--max-files", type=int, default=2500)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between requests (>= 1)")
    a = ap.parse_args()
    META.mkdir(parents=True, exist_ok=True)
    http = Http(min_interval=max(1.0, a.interval))
    if a.stage in ("search", "all"):
        stage_search(http)
    if a.stage in ("info", "all"):
        stage_info(http)
    if a.stage in ("download", "all"):
        stage_download(http, a.max_files)
    if a.stage in ("crop", "all"):
        stage_crop()
    if a.stage in ("manifest", "all"):
        stage_manifest()


if __name__ == "__main__":
    main()
