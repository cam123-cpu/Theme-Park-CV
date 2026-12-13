"""Score a VideoSource run against per-frame labels (eval/labels/*.labels.json).

    python eval/score_video.py [--labels FILE ...] [--iou 0.5] [--out eval/reports/video_score.json]

For each label file the clip is decoded frame by frame and every frame up to the last labelled one
is fed through the real per-frame video pipeline (detector + trackers + seat logic) and the real
StationEvaluator (loose-article association). The run is offline and deterministic: frames are not
dropped by real-time pacing, so ``frame_idx`` maps exactly onto decoded frames.

Metrics (per clip and pooled over NON-synthetic clips only):
  * confirmed-track P/R (not raw detector P/R) at IoU >= --iou per class: predictions are the
    pipeline's per-frame OUTPUT (confirmed person tracks = seated riders + platform persons, and
    confirmed article tracks), so tentative first-frame tracks and sub-threshold detections are
    never counted. This measures the pipeline, not the raw YOLOX detector.
  * seat-association accuracy of loose-article tracks vs ``seat_association``
  * restraint confusion matrix (truth x predicted) incl. false-closed count, occupancy confusion
    (an EMPTY observation below confidence.occupancy_min_conf is counted as UNKNOWN, because that
    is what the domain concludes from it)
  * station level: missed holds (decision CLEAR while ``should_hold`` is true)

Synthetic clips are scored to exercise the code path, but their numbers are never accuracy claims.
When no real (non-synthetic) labelled clip was evaluated this prints:
"no labeled real clips evaluated; no accuracy claims".
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import REPO_ROOT, ensure_backend_on_path  # noqa: E402

ensure_backend_on_path()

NO_CLAIM = "no labeled real clips evaluated; no accuracy claims"
SCHEMA_PATH = REPO_ROOT / "eval" / "labels" / "labels.schema.json"


# ---------------------------------------------------------------- schema validation


class LabelError(ValueError):
    pass


def _validate(node, schema, root, path="$"):
    """Small JSON-Schema subset validator (the keywords labels.schema.json uses)."""
    if "$ref" in schema:
        ref = schema["$ref"]
        target = root
        for part in ref.lstrip("#/").split("/"):
            target = target[part]
        return _validate(node, target, root, path)
    if "oneOf" in schema:
        ok = 0
        for sub in schema["oneOf"]:
            try:
                _validate(node, sub, root, path)
                ok += 1
            except LabelError:
                pass
        if ok != 1:
            raise LabelError(f"{path}: must match exactly one alternative")
        return
    if "const" in schema and node != schema["const"]:
        raise LabelError(f"{path}: must be {schema['const']!r}")
    if "enum" in schema and node not in schema["enum"]:
        raise LabelError(f"{path}: {node!r} not in {schema['enum']}")
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        pyt = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
               "integer": int, "number": (int, float)}
        if not any(isinstance(node, pyt[x]) and not (x in ("integer", "number") and isinstance(node, bool))
                   for x in types):
            raise LabelError(f"{path}: expected {t}")
    if isinstance(node, dict):
        for k in schema.get("required", []):
            if k not in node:
                raise LabelError(f"{path}: missing required {k!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(node) - set(props)
            if extra:
                raise LabelError(f"{path}: unknown keys {sorted(extra)}")
        for k, v in node.items():
            if k in props:
                _validate(v, props[k], root, f"{path}.{k}")
    if isinstance(node, list):
        if "minItems" in schema and len(node) < schema["minItems"]:
            raise LabelError(f"{path}: too few items")
        if "maxItems" in schema and len(node) > schema["maxItems"]:
            raise LabelError(f"{path}: too many items")
        if "items" in schema:
            for i, v in enumerate(node):
                _validate(v, schema["items"], root, f"{path}[{i}]")
    if isinstance(node, str):
        if "minLength" in schema and len(node) < schema["minLength"]:
            raise LabelError(f"{path}: too short")
        if "pattern" in schema and not re.search(schema["pattern"], node):
            raise LabelError(f"{path}: does not match {schema['pattern']}")
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        if "minimum" in schema and node < schema["minimum"]:
            raise LabelError(f"{path}: below minimum")
        if "maximum" in schema and node > schema["maximum"]:
            raise LabelError(f"{path}: above maximum")
        if "exclusiveMinimum" in schema and node <= schema["exclusiveMinimum"]:
            raise LabelError(f"{path}: must be > {schema['exclusiveMinimum']}")


def validate_labels(doc: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    try:
        import jsonschema  # optional
    except ImportError:
        _validate(doc, schema, schema)
    else:  # pragma: no cover - depends on environment
        try:
            jsonschema.validate(doc, schema)
        except jsonschema.ValidationError as e:
            raise LabelError(str(e)) from e
    seen = set()
    for fr in doc["frames"]:
        if fr["frame_idx"] in seen:
            raise LabelError(f"duplicate frame_idx {fr['frame_idx']}")
        seen.add(fr["frame_idx"])
        for o in fr["objects"]:
            x1, y1, x2, y2 = o["bbox"]
            if not (x2 > x1 and y2 > y1):
                raise LabelError(f"frame {fr['frame_idx']} object {o['object_id']}: degenerate bbox")


# ---------------------------------------------------------------- matching


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def greedy_match(gts: list, preds: list, thr: float) -> list[tuple[int, int]]:
    pairs = sorted(((iou(g, p), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)), reverse=True)
    used_g, used_p, out = set(), set(), []
    for v, gi, pi in pairs:
        if v < thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi))
    return out


def _bb(b) -> list[float]:
    return [b.x1, b.y1, b.x2, b.y2]


# ---------------------------------------------------------------- scoring

METRIC_LABEL = "confirmed-track P/R (not raw detector P/R)"


def predicted_occupancy(seat, occupancy_min_conf: float) -> str:
    """Occupancy as the domain will read it: EMPTY below ``occupancy_min_conf`` is UNKNOWN."""
    if seat is None:
        return "NO_OBSERVATION"
    occ = seat.occupancy.value
    if occ == "EMPTY" and seat.occupancy_conf < occupancy_min_conf:
        return "UNKNOWN"
    return occ


def score_clip(doc: dict, config, thr: float) -> dict:
    import cv2

    from app.domain.evaluator import StationEvaluator
    from app.domain.models import RunMode
    from app.vision.pipeline import VideoSource, resolve_source

    kind, target = resolve_source(doc["source"]) if doc["source"].startswith(("sample:", "webcam:")) \
        else ("file", REPO_ROOT / doc["source"])
    if kind != "file" or not Path(target).is_file():
        return {"clip_id": doc["clip_id"], "error": f"clip not found: {doc['source']}"}
    labels = {fr["frame_idx"]: fr for fr in doc["frames"]}
    last = max(labels) if labels else -1
    fps = float(doc.get("fps") or 15.0)
    cam = doc["camera_id"]
    vs = VideoSource(config, cam, "sample:..", loop=False)  # invalid sample name => no capture thread
    ev = StationEvaluator(config, cam, RunMode.VIDEO)
    vs.apply_control({"type": "begin_checks"}, 0.0)

    det = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    assoc = {"scored": 0, "correct": 0, "wrong": 0, "unmatched_gt": 0, "ambiguous_gt": 0, "ambiguous_ok": 0}
    restraint = defaultdict(lambda: defaultdict(int))
    occupancy = defaultdict(lambda: defaultdict(int))
    station = {"frames": 0, "should_hold": 0, "missed_holds": 0, "false_holds": 0}
    occ_min = config.confidence.occupancy_min_conf
    cap = cv2.VideoCapture(str(target))
    idx = -1
    t0 = time.perf_counter()
    try:
        while idx < last:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            ts = idx / fps
            sf = vs._process(frame, ts, ts, time.monotonic())
            obs = sf.observation
            result = ev.evaluate(obs, ts)
            lab = labels.get(idx)
            if lab is None:
                continue
            # ---- detection P/R per class
            preds: dict[str, list] = defaultdict(list)
            for p in obs.persons:
                preds["PERSON"].append(_bb(p.bbox))
            for s in obs.seats:
                if s.rider_bbox is not None:
                    preds["PERSON"].append(_bb(s.rider_bbox))
            for a in obs.articles:
                preds[a.article_class.value].append(_bb(a.bbox))
            gts: dict[str, list] = defaultdict(list)
            for o in lab["objects"]:
                gts[o["class"]].append(o["bbox"])
            for cls in set(preds) | set(gts):
                m = greedy_match(gts[cls], preds[cls], thr)
                det[cls]["tp"] += len(m)
                det[cls]["fp"] += len(preds[cls]) - len(m)
                det[cls]["fn"] += len(gts[cls]) - len(m)
            # ---- association (articles only)
            tracks = [t for t in result.articles if t.bbox is not None and abs(t.last_seen - ts) < 1e-6]
            for o in lab["objects"]:
                if o["class"] == "PERSON" or "seat_association" not in o:
                    continue
                cand = [t for t in tracks if t.article_class.value == o["class"]]
                m = greedy_match([o["bbox"]], [_bb(t.bbox) for t in cand], thr)
                if not m:
                    assoc["unmatched_gt"] += 1
                    continue
                tr = cand[m[0][1]]
                assoc["scored"] += 1
                gt_seat = o["seat_association"]
                if gt_seat == "AMBIGUOUS":
                    assoc["ambiguous_gt"] += 1
                    ok_amb = tr.seat_id is None and set(o.get("candidate_seats", [])) <= set(tr.candidate_seats)
                    assoc["ambiguous_ok"] += int(ok_amb)
                    assoc["correct" if ok_amb else "wrong"] += 1
                else:
                    assoc["correct" if tr.seat_id == gt_seat else "wrong"] += 1
            # ---- seats
            pred_seats = {s.seat_id: s for s in obs.seats}
            for s in lab["seats"]:
                p = pred_seats.get(s["seat_id"])
                restraint[s["restraint"]][p.restraint.value if p else "NO_OBSERVATION"] += 1
                occupancy[s["occupancy"]][predicted_occupancy(p, occ_min)] += 1
            # ---- station
            if "should_hold" in lab:
                station["frames"] += 1
                if lab["should_hold"]:
                    station["should_hold"] += 1
                    station["missed_holds"] += int(result.decision.value == "CLEAR")
                else:
                    station["false_holds"] += int(result.decision.value in ("HOLD", "FAULT"))
    finally:
        cap.release()
        vs.close()
    per_class = {}
    for cls, c in sorted(det.items()):
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else None
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else None
        per_class[cls] = {**c, "precision": p, "recall": r}
    false_closed = sum(restraint.get(t, {}).get(p, 0) for t in ("OPEN", "PARTIAL") for p in ("CLOSED", "LOCKED"))
    return {
        "clip_id": doc["clip_id"], "synthetic": doc["synthetic"], "frames_decoded": idx + 1,
        "frames_labelled": len(labels), "iou_threshold": thr, "detector": vs.detector.name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "detection_metric": METRIC_LABEL,
        "detection": per_class,
        "association": {**assoc, "accuracy": (assoc["correct"] / assoc["scored"]) if assoc["scored"] else None},
        "restraint_confusion": {k: dict(v) for k, v in restraint.items()},
        "restraint_false_closed": false_closed,
        "occupancy_confusion": {k: dict(v) for k, v in occupancy.items()},
        "station": station,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="*", help="label files (default: eval/labels/*.labels.json)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default=str(REPO_ROOT / "eval" / "reports" / "video_score.json"))
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args(argv)

    from app.config import load_ride_config
    config = load_ride_config().config
    files = [Path(f) for f in args.labels] if args.labels else sorted((REPO_ROOT / "eval" / "labels").glob("*.labels.json"))
    if not files:
        print("no label files found")
        print(NO_CLAIM)
        return 0
    clips = []
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        try:
            validate_labels(doc)
        except LabelError as e:
            print(f"{f}: INVALID labels: {e}", file=sys.stderr)
            return 2
        print(f"{f.name}: valid ({len(doc['frames'])} labelled frames, synthetic={doc['synthetic']})")
        if not args.validate_only:
            clips.append(score_clip(doc, config, args.iou))
    if args.validate_only:
        return 0

    real = [c for c in clips if not c.get("synthetic") and "error" not in c]
    for c in clips:
        tag = "SYNTHETIC - not an accuracy claim" if c.get("synthetic") else "real clip"
        print(f"\n== {c['clip_id']} ({tag})")
        if "error" in c:
            print(f"   error: {c['error']}")
            continue
        print(f"   {METRIC_LABEL}:")
        for cls, d in c["detection"].items():
            prec = "-" if d["precision"] is None else f"{d['precision']:.2f}"
            rec = "-" if d["recall"] is None else f"{d['recall']:.2f}"
            print(f"   {cls:18} tp {d['tp']:>3} fp {d['fp']:>3} fn {d['fn']:>3} P {prec} R {rec}")
        print(f"   association: {c['association']}")
        print(f"   restraint confusion (truth -> predicted): {c['restraint_confusion']}  false-closed {c['restraint_false_closed']}")
        print(f"   occupancy confusion: {c['occupancy_confusion']}")
        print(f"   station: {c['station']}")
    summary = {"clips": clips, "real_clips_evaluated": len(real),
               "claim": "pooled metrics over real clips" if real else NO_CLAIM}
    if real:
        pooled = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
        for c in real:
            for cls, d in c["detection"].items():
                for k in ("tp", "fp", "fn"):
                    pooled[cls][k] += d[k]
        summary["pooled_detection_real"] = dict(pooled)
        summary["pooled_detection_metric"] = METRIC_LABEL
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out}")
    if not real:
        print(NO_CLAIM)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
