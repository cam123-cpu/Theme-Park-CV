"""Turn YOUR OWN consented ride footage into lap-bar, belt and phone crops ready for labelling and training.

    .venv/bin/python training/data/import_footage.py clip.mp4 --seats seats.json \
        --ride mock-seat --day 2027-01-05 --camera cam1 --split train \
        --consent-ref consent-2027-01-05 [--state OPEN] [--belt-state UNBUCKLED] [--start 5 --end 40] [--no-phone]

(Windows: .venv\\Scripts\\python.) Draw seats.json with training/label_tool/seats.html, or pass
a ride config (config/rides/*.yaml) as --seats and its camera id as --config-camera.

Each seat crop is saved once and listed in two manifests, restraint and belt, so each gets its own label.

Phone (wrist) crops: the person detector finds people, ``CameraCalibration.assign_seats`` gives each seat
its rider (the middle of the person's box lies in the seat, as for the demo's webcam: legs may hang below), pose runs on the rider's box, and ``app.vision.augment.wrist_crop_regions`` cuts one square
around the visible wrists, exactly as the live app does (``pipeline._hand_crop_detections``). Each one is
listed in phone_manifest.jsonl with ``seat_crop_id`` = the seat crop of the same seat and frame, so
excluding that seat picture excludes its wrist picture too. No rider or no visible wrist: no wrist crop.
Pose needs MediaPipe (README, "Model setup and licenses"). Without it (or without the person detector) the
import still cuts bar and belt crops, skips the wrist crops and says so loudly; import again once pose is
installed and the wrist crops are added (confirmed labels are kept). --no-phone skips them on purpose.

What it guarantees:
  * Crops are cut by the live pipeline's own code (960 px downscale, calibration, ``_crop``) and stored
    as unscaled PNG, so the model trains on what it will see in the app.
  * One filming day of one ride is one group, and a group lives in exactly ONE split. You choose it;
    a second import of that day into another split is refused (it would leak test data into training).
    All manifests are checked, not only the ones written here, and one date is one day, also under two ride names.
    A file named day1_... only goes into train, day2_... into val and day3_... into test.
  * A confirmed label never moves to a different picture: once a person has labelled or excluded a seat of a
    clip, importing that clip again with that seat drawn differently is refused.
  * One video is imported under one ride, day and camera only. The same file under another name is refused.
  * No picture is listed twice: an exact copy of a listed picture is left out (training refuses copies), and the import
    prints which clip holds it.
  * A clip whose people took back their consent (undo_import.py --consent-withdrawn) is refused, under any file name.
  * A wrong date or split can be undone: training/data/undo_import.py takes one day or one clip out of all lists.
  * Nothing is trainable until a person confirms it. ``--state`` and ``--belt-state`` only
    pre-fill a suggestion (label_source "staged"); press Enter in the label tool to confirm or a number key to correct.

Only metadata goes into the committed manifest; crops stay under data/train/ (gitignored). Do not put
people's names in --ride, --camera or --consent-ref.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import common as C
import cv2
import numpy as np

SOURCE = "own_footage"
STATES = ("LOCKED", "CLOSED_UNVERIFIED", "PARTIAL", "OPEN", "no_restraint_visible")
BELT_STATES = ("UNBUCKLED", "BUCKLED", "no_belt_visible")
ALL_TASKS = ("restraint", "belt", "phone")  # every manifest that can hold own footage
MAX_FPS = 2.0  # docs/DATA_LABELING_GUIDE.md 2.1: denser sampling only adds near-copies
SMALL_PX = 48
DAY_SPLIT = {"1": "train", "2": "val", "3": "test"}  # docs/FILMING.md: what each filming day is for
SAFE = re.compile(r"[A-Za-z0-9-]{1,40}")
CLIP_ID = re.compile(r"[0-9a-f]{10}")  # the start of the video file's sha256


def load_camera(path: Path, camera_id: str | None):
    """CameraConfig from a seats.json (seats.html) or from one camera of a ride config."""
    from app.domain.models import CameraConfig

    if path.suffix.lower() == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        return CameraConfig(camera_id="own", name="own footage", kind="video", width=d["width"], height=d["height"],
                            seat_regions=d["seats"], zones=[], gates=[], seated_point="body")  # fmt: skip
    import yaml

    cams = yaml.safe_load(path.read_text(encoding="utf-8"))["cameras"]
    cam = next((c for c in cams if c["camera_id"] == camera_id), None)
    if cam is None:
        raise SystemExit(f"--config-camera must be one of {[c['camera_id'] for c in cams]}")
    return CameraConfig(**cam)


def command(script_and_options: str) -> str:
    """To copy into a terminal in the project folder. sys.executable breaks when that folder has a space in its name."""
    return (".venv\\Scripts\\python " if sys.platform == "win32" else ".venv/bin/python ") + script_and_options


def check_name(video: Path, split: str) -> None:
    m = re.search(r"(?<![a-z0-9])day([123])_", video.name, re.IGNORECASE)  # also "Copy of day1_...", not "holiday1_"
    if m and DAY_SPLIT[m[1]] != split:
        raise SystemExit(f"{video.name} is from filming day {m[1]}, which belongs to '{DAY_SPLIT[m[1]]}', not '{split}'. "
                         "A wrong split spoils the final test.")  # fmt: skip


def withdrawn_path() -> Path:
    return C.MANIFEST_DIR / "withdrawn_clips.txt"


def withdrawn_clips() -> set[str]:
    """Clip ids that must never be imported again (written by undo_import.py --consent-withdrawn). No file: nobody took
    back their consent yet. A file that cannot be read completely stops everything, because an id could be lost."""
    p = withdrawn_path()
    if not p.exists():
        return set()
    try:
        lines = [x.strip().lower() for x in p.read_text(encoding="utf-8-sig").splitlines()]
    except (OSError, UnicodeDecodeError):
        lines = []
    ids = [x for x in lines if x and not x.startswith("#")]
    if not ids or not all(CLIP_ID.fullmatch(x) for x in ids):
        raise SystemExit(f"{p} is broken. It lists the clips of people who took back their consent, one clip id of 10 "
                         "characters per line. Nothing was imported or changed. Repair the file first (its older versions "
                         "are in git). Do not delete it: then those clips could be imported again.")  # fmt: skip
    return set(ids)


def check_consent(video: Path, clip: str) -> None:
    if clip in withdrawn_clips():
        raise SystemExit(f"{video.name} is refused: somebody in it took back their consent (clip {clip} is in "
                         f"{withdrawn_path().name}). Nothing was imported from it. Delete this file, and every other clip "
                         "of the same setup (docs/team/RYAN.md).")  # fmt: skip


def warn_if_excluded(video: Path, clip: str) -> None:
    """Someone may have taken back their consent: more pictures of the same clip would show that person again."""
    n = len({r["path"] for task in ALL_TASKS for r in C.read_manifest(task) if r.get("source") == SOURCE
             and r.get("clip_id") == clip and r.get("excluded")})  # fmt: skip
    if n:
        C.log(f"WARNING: A PERSON EXCLUDED {n} PICTURES OF {video.name}. New pictures of this clip are NOT excluded. If "
              "somebody took back their consent, stop here: take the clip out (training/data/undo_import.py --clip "
              f"{clip} --consent-withdrawn) and delete it.")  # fmt: skip


def undo_command(group: str, clip: str | None = None) -> str:
    _, ride, day = group.split(":")
    what = f"--clip {clip}" if clip else f"--day {day} --ride {ride}"
    return command(f"training/data/undo_import.py {what}")


def check_split(group: str, split: str) -> None:
    day = group.rsplit(":", 1)[1]
    for task in ALL_TASKS:
        for r in C.read_manifest(task):
            same_date = r.get("source") == SOURCE and r.get("capture_day") == day  # also under another ride name
            if (r.get("group_id") == group or same_date) and r.get("split") != split:
                raise SystemExit(f"{r['group_id']} is already in split '{r.get('split')}' ({task} manifest). "
                                 "A filming day cannot be in two splits. If the earlier import was the mistake, "
                                 f"undo it: {undo_command(r['group_id'])}")  # fmt: skip


def check_seats_unchanged(group: str, camera_name: str, clip: str, polygons: dict[str, list]) -> None:
    """Record ids name the frame and the seat, not the pixels, so redrawn seats would put old answers on new crops."""
    for task in ALL_TASKS:
        for r in C.read_manifest(task):
            if (r.get("group_id"), r.get("camera_id"), r.get("clip_id")) != (group, camera_name, clip):
                continue
            decided = r.get("label_source") in ("human", "ai_assisted") or r.get("excluded")
            seat = r.get("seat_id")
            if decided and seat in polygons and r.get("seat_polygon", polygons[seat]) != polygons[seat]:
                raise SystemExit(f"seat {seat} is drawn differently than when this clip was labelled ({task} manifest). "
                                 "Import it with the same seats file as before.")  # fmt: skip


def check_clip_is_new(group: str, camera_name: str, clip: str) -> None:
    """The same video under two names gives the same pictures twice, and training refuses that."""
    for task in ALL_TASKS:
        for r in C.read_manifest(task):
            if r.get("source") != SOURCE or r.get("clip_id") != clip:
                continue
            if (r.get("group_id"), r.get("camera_id")) != (group, camera_name):
                raise SystemExit(f"this video is already imported as {r.get('group_id')}, camera {r.get('camera_id')} "
                                 f"({task} manifest). Check --ride, --day and --camera. If the earlier import was the "
                                 f"mistake, undo it: {undo_command(str(r.get('group_id')), clip)}")  # fmt: skip


def listed_pictures(group: str, camera_name: str, clip: str, polygons: dict[str, list]) -> dict[str, dict[str, dict]]:
    """{"seat" or "phone": {sha256: record}}. An exact copy of one of these, also of an excluded one, is never
    listed again. Pictures of this clip with seats drawn differently do not count: this import replaces them."""
    out: dict[str, dict[str, dict]] = {"seat": {}, "phone": {}}
    for task in ALL_TASKS:
        for r in C.read_manifest(task):
            same_clip = (r.get("group_id"), r.get("camera_id"), r.get("clip_id")) == (group, camera_name, clip)
            seat = r.get("seat_id")
            if not r.get("sha256") or (same_clip and r.get("seat_polygon") != polygons.get(seat)):
                continue
            out["phone" if task == "phone" else "seat"][r["sha256"]] = r
    return out


def report_copies(holders: list[dict], clip: str) -> None:
    """Whoever undoes this clip later must know that some of its pictures are listed under another one."""
    C.log(f"{len(holders)} pictures left out: exact copies of a picture that is already listed.")
    per_clip = Counter(r.get("clip_id") for r in holders)
    groups = {r.get("clip_id"): r for r in holders}
    for other, n in per_clip.items():
        r = groups[other]
        if other == clip:
            C.log(f"  {n} are listed under this clip (nothing moved, or it was imported before).")
        elif r.get("source") == SOURCE and other:
            C.log(f"  {n} are listed under clip {other} ({r.get('group_id')}, camera {r.get('camera_id')}). Undoing this clip "
                  "leaves them there. If somebody takes back their consent, take that clip out too:\n"
                  f"    {undo_command(str(r.get('group_id')), other)} --consent-withdrawn")  # fmt: skip
        else:
            C.log(f"  {n} are listed as pictures from {r.get('source')}.")


def phone_tools(no_phone: bool = False) -> tuple[object, object, str | None]:
    """(person detector, pose estimator, None) for wrist crops, or (None, None, why they are skipped).
    Never fakes wrists: a missing model means no wrist crops, and the reason is shown to the person."""
    if no_phone:
        return None, None, "skipped (--no-phone)"
    from app.vision.detectors import create_detector
    from app.vision.pose import create_pose_estimator

    pose = create_pose_estimator()
    if not pose.available:
        return None, None, f"pose is not available ({pose.error})"
    det = create_detector()
    if not getattr(det, "available", True):
        pose.close()
        return None, None, f"no person detector ({det.error})"
    return det, pose, None


def wrist_crops(frame, calib, detector, pose) -> tuple[dict[str, tuple[float, float, float, float]], int]:
    """({seat_id: wrist box}, people seen) for this processed frame, by the live pipeline's own steps:
    persons -> assign_seats -> pose on the seated rider's box -> COCO-17 -> wrist_crop_regions."""
    from app.vision.augment import wrist_crop_regions
    from app.vision.motion import to_coco17
    from app.vision.pipeline import PipelineSettings

    s = PipelineSettings()
    persons = [(str(k), d.bbox) for k, d in enumerate(detector.detect(frame))
               if d.label == "person" and d.confidence >= s.person_min_conf]  # fmt: skip
    anchors = None  # default: the bottom of the box must be inside the seat
    if calib.camera.seated_point == "body":  # as pipeline.py: the legs of a rider may hang below the seat
        anchors = {pid: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for pid, b in persons}
    assigned = calib.assign_seats(persons, s.seat_min_overlap, anchors)
    boxes = dict(persons)
    cands = []
    for seat, (pid, _) in sorted(assigned.items()):
        pts = to_coco17(pose.estimate(frame, boxes[pid]))  # seated riders: tight box, like _run_pose
        if pts is not None:
            cands.append((seat, boxes[pid], pts))
    h, w = frame.shape[:2]
    return dict(wrist_crop_regions(cands, (w, h))), len(persons)


def _human_excluded(task: str) -> dict[str, str]:
    return {r["id"]: r["excluded"] for r in C.read_manifest(task)
            if r.get("excluded") and not str(r["excluded"]).startswith(("near_duplicate_of:", "missing_file"))}  # fmt: skip


def import_clip(video: Path, camera, *, ride: str, day: str, camera_name: str, split: str, consent_ref: str,
                state: str | None = None, belt_state: str | None = None, fps: float = 1.0, start: float = 0.0,
                end: float | None = None, detector=None, pose=None) -> dict[str, list[dict]]:  # fmt: skip
    """Cut the crops and list each one in the manifests. Returns the new records per task.
    Wrist (phone) crops are cut only when both ``detector`` and ``pose`` are given (see phone_tools)."""
    from app.vision.calibration import CameraCalibration
    from app.vision.pipeline import PipelineSettings, VideoSource

    for name, v in (("--ride", ride), ("--camera", camera_name), ("--consent-ref", consent_ref)):
        if not SAFE.fullmatch(v):
            raise SystemExit(f"{name} may only use letters, digits and '-' (max 40)")
    day = date.fromisoformat(day).isoformat()  # 20270105 is the same day as 2027-01-05
    if not 0 < fps <= MAX_FPS:
        raise SystemExit(f"--fps must be above 0 and at most {MAX_FPS:g}")
    if not camera.seat_regions:
        raise SystemExit("no seats defined")
    if bad := [s for s in camera.seat_regions if not SAFE.fullmatch(s)]:
        raise SystemExit(f"seat names may only use letters, digits and '-': {bad}")
    group = f"own:{ride}:{day}"
    check_name(video, split)
    check_split(group, split)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video} (iPhone: Settings > Camera > Formats > Most Compatible)")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= src_fps <= 1000:
        src_fps = 30.0
    clip = C.sha256_bytes(video.read_bytes())[:10]  # scripts/check_clips.py finds a clip by the same id
    check_consent(video, clip)
    check_clip_is_new(group, camera_name, clip)
    warn_if_excluded(video, clip)
    max_w = PipelineSettings().max_width
    recs: dict[str, list[dict]] = {"restraint": [], "belt": [], "phone": []}
    with_phone = detector is not None and pose is not None
    listed: dict[str, dict[str, dict]] = {}
    copies: list[dict] = []  # the listed records that hold the pictures left out here
    people = hand_copies = 0
    small: set[str] = set()
    checked = False
    fi, next_t = 0, start
    try:
        while True:
            if not cap.grab():  # sequential: seeking is unreliable on phone (variable frame rate) video
                break
            t = fi / src_fps
            fi += 1
            if end is not None and t > end:
                break
            if t + 1e-6 < next_t:
                continue
            next_t += 1.0 / fps
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > max_w:  # same downscale as VideoSource._process
                frame = cv2.resize(frame, (max_w, int(round(h * max_w / w))), interpolation=cv2.INTER_AREA)
            calib = CameraCalibration(camera, frame.shape[1], frame.shape[0])
            if calib.aspect_mismatch:
                raise SystemExit(calib.mismatch_message((w, h)) + "; redraw the seats on a frame of this video")
            polygons = {s: [[round(float(v), 1) for v in pt] for pt in poly] for s, poly in calib.seat_polygons.items()}
            if not checked:  # before the first picture is written
                check_seats_unchanged(group, camera_name, clip, polygons)
                listed = listed_pictures(group, camera_name, clip, polygons)
                checked = True
            wrists, seen = wrist_crops(frame, calib, detector, pose) if with_phone else ({}, 0)
            people += seen
            for seat, poly in calib.seat_polygons.items():
                crop = VideoSource._crop(frame, poly)
                if crop.size == 0:
                    raise SystemExit(f"seat {seat} lies outside the picture")
                if min(crop.shape[:2]) < SMALL_PX:
                    small.add(seat)
                rid = f"own_{ride}_{day}_{camera_name}_{clip}_f{fi - 1:06d}_{seat}"
                rel = f"data/train/restraint/own/{ride}_{day}/{rid}.png"
                png = cv2.imencode(".png", crop)[1].tobytes()
                sha = C.sha256_bytes(png)
                me = dict(source=SOURCE, clip_id=clip)
                if (holder := listed["seat"].setdefault(sha, {"id": rid, **me}))["id"] != rid:
                    copies.append(holder)  # and no wrist picture: it would have no seat picture to follow
                    hand_copies += seat in wrists
                    continue
                out = C.REPO / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(png)
                common = dict(source=SOURCE, license="own footage, consented", split=split, parent_image_id=group,
                              group_id=group, split_reason="chosen at import (whole filming day)", ride_id=ride,
                              capture_day=day, camera_id=camera_name, clip_id=clip, clip_time_s=round(t, 2),
                              seat_id=seat, seat_polygon=polygons[seat], consent_ref=consent_ref)  # fmt: skip
                for task, label in (("restraint", state), ("belt", belt_state)):
                    recs[task].append(C.make_record(
                        id=rid, path=rel, task=task, label=label, label_source="staged" if label else None,
                        sha256=sha, crop_method="app.vision.pipeline.VideoSource._crop", **common))  # fmt: skip
                if seat in wrists:
                    x1, y1, x2, y2 = wrists[seat]  # cut exactly like augment.detect_articles_in_crops
                    wcrop = frame[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))]
                    wpng = cv2.imencode(".png", wcrop)[1].tobytes()
                    wid = f"{rid}_wrist"
                    wsha = C.sha256_bytes(wpng)
                    if (holder := listed["phone"].setdefault(wsha, {"id": wid, **me}))["id"] != wid:
                        copies.append(holder)
                        hand_copies += 1
                        continue
                    wrel = f"data/train/phone/own/{ride}_{day}/{wid}.png"
                    (C.REPO / wrel).parent.mkdir(parents=True, exist_ok=True)
                    (C.REPO / wrel).write_bytes(wpng)
                    recs["phone"].append(C.make_record(
                        id=wid, path=wrel, task="phone", label=None, label_source=None, sha256=wsha,
                        seat_crop_id=rid, wrist_box=[round(v, 1) for v in wrists[seat]], pose=pose.name,
                        crop_method="app.vision.augment.wrist_crop_regions (seated rider, pose wrists)", **common))  # fmt: skip
    finally:
        cap.release()
    if not checked:
        raise SystemExit("no frames in that time range")
    if copies:
        report_copies(copies, clip)
    for task in ("restraint", "belt"):
        C.merge_records(task, recs[task])
    if recs["phone"]:
        # A seat picture a person excluded (e.g. no consent) also excludes the wrist picture of that seat and frame.
        gone = {**_human_excluded("belt"), **_human_excluded("restraint")}
        recs["phone"] = [{**r, "excluded": gone[r["seat_crop_id"]]} if r["seat_crop_id"] in gone else r
                         for r in recs["phone"]]  # fmt: skip
        C.merge_records("phone", recs["phone"])
    if people and not recs["phone"] and not hand_copies:
        C.log(f"WARNING: NO PHONE (WRIST) CROPS, although people were seen in {video.name}. Check that each seat is drawn "
              "around its rider and that the hands are in the picture.")  # fmt: skip
    if small:
        C.log(f"WARNING: seats {sorted(small)} are under {SMALL_PX} px in the processed frame. Move the camera closer.")
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--seats", type=Path, required=True, help="seats.json from seats.html, or a ride config YAML")
    ap.add_argument("--config-camera", help="camera_id inside a ride config YAML")
    ap.add_argument("--ride", required=True)
    ap.add_argument("--day", required=True, help="filming day, YYYY-MM-DD")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--split", choices=("train", "val", "test"), required=True)
    ap.add_argument("--consent-ref", required=True, help="id of the signed consent forms, never a name")
    ap.add_argument("--state", choices=STATES, help="suggest one lap-bar label for EVERY seat in this time range")
    ap.add_argument("--belt-state", choices=BELT_STATES, help="the same for the belt")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--no-phone", action="store_true", help="skip the wrist (phone) crops; no pose needed")
    a = ap.parse_args()
    C.add_backend_to_path()
    detector, pose, skipped = phone_tools(a.no_phone)
    if skipped and not a.no_phone:
        C.log(f"WARNING: NO PHONE (WRIST) CROPS: {skipped}. Install pose from the README, 'Model setup and "
              "licenses', then import this clip again: the wrist crops are added and confirmed labels are kept. "
              "Pass --no-phone to skip them on purpose.")  # fmt: skip
    try:
        recs = import_clip(a.video, load_camera(a.seats, a.config_camera), ride=a.ride, day=a.day,
                           camera_name=a.camera, split=a.split, consent_ref=a.consent_ref, state=a.state,
                           belt_state=a.belt_state, fps=a.fps, start=a.start, end=a.end, detector=detector,
                           pose=pose)  # fmt: skip
    finally:
        if pose is not None:
            pose.close()
    phones = f"SKIPPED, {skipped}" if skipped else f"{len(recs['phone'])} wrist crops"
    clip = C.sha256_bytes(a.video.read_bytes())[:10]
    C.log(f"imported {len(recs['restraint'])} seat crops of clip {clip} into '{a.split}' (lap bar and belt "
          f"manifests); phone: {phones}. Next: {command('training/label_tool/server.py')}")  # fmt: skip


if __name__ == "__main__":
    main()
