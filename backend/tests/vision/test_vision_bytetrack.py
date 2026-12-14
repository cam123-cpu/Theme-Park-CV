"""ByteTrack-style tracker on synthetic boxes: assignment, Kalman velocity, two-stage
association, birth/death hysteresis and id stability (crossing paths, occlusion gaps)."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from app.vision.bytetrack import ByteTracker, KalmanBoxFilter, hungarian
from app.vision.tracking import TrackInput

DT = 0.1  # 10 fps


def box(cx, cy, w=60.0, h=160.0):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def person(cx, cy, conf=0.9, **kw):
    return TrackInput(box(cx, cy, **kw), conf, "person")


def run(tracker, frames, t0=0.0):
    """frames: list of lists of (key, TrackInput). Returns per-frame {key: track_id} for matched dets."""
    out = []
    for f, dets in enumerate(frames):
        tracker.update([d for _, d in dets], t0 + f * DT)
        vis = tracker.visible(confirmed_only=False)
        ids = {}
        for key, d in dets:
            for t in vis:
                if t.bbox == tuple(float(v) for v in d.bbox):
                    ids[key] = t.track_id
        out.append(ids)
    return out


def id_switches(per_frame):
    """Count id switches per ground-truth key (CLEAR-MOT style) and distinct ids per key."""
    last, switches, ids = {}, 0, {}
    for frame in per_frame:
        for key, tid in frame.items():
            ids.setdefault(key, set()).add(tid)
            if key in last and last[key] != tid:
                switches += 1
            last[key] = tid
    return switches, ids


# ---------------------------------------------------------------- assignment


def test_hungarian_matches_brute_force():
    rng = random.Random(3)
    for n, m in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 3), (3, 6)]:
        for _ in range(20):
            cost = [[rng.random() for _ in range(m)] for _ in range(n)]
            pairs = hungarian(cost)
            assert len(pairs) == min(n, m)
            got = sum(cost[i][j] for i, j in pairs)
            k = min(n, m)
            if n <= m:
                best = min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(m), k))
            else:
                best = min(sum(cost[p[j]][j] for j in range(m)) for p in itertools.permutations(range(n), k))
            assert got == pytest.approx(best)


def test_hungarian_empty():
    assert hungarian([]) == [] and hungarian([[]]) == []


def test_kalman_estimates_velocity_in_px_per_second():
    kf = KalmanBoxFilter(box(100, 200))
    for i in range(1, 15):
        kf.predict(DT)
        kf.update(box(100 + 12.0 * i, 200))  # 12 px per 0.1 s = 120 px/s
    vx, vy = kf.velocity
    assert vx == pytest.approx(120.0, rel=0.1) and abs(vy) < 10


# ---------------------------------------------------------------- lifecycle


def test_ids_format_confirmation_and_no_reuse():
    tr = ByteTracker("P-", min_hits=2, max_age=2)
    tr.update([person(100, 200)], 0.0)
    (t,) = tr.live()
    assert t.track_id == "P-1" and not t.confirmed and t.state == "tentative"
    tr.update([person(102, 200)], 0.1)
    assert t.confirmed and t.state == "tracked"
    for k in range(3):  # misses: lost, then removed after max_age
        tr.update([], 0.2 + 0.1 * k)
        if k < 2:
            assert tr.live()[0].state == "lost"
    assert tr.live() == []
    tr.update([person(400, 200)], 0.6)
    assert tr.live()[0].track_id == "P-2"  # never reused
    tr.reset()
    tr.update([person(400, 200)], 0.7)
    assert tr.live()[0].track_id == "P-1"  # session-ephemeral: a reset starts again


def test_tentative_track_dies_fast():
    tr = ByteTracker("P-", tentative_max_misses=1, max_age=10)
    tr.update([person(100, 200)], 0.0)
    tr.update([], 0.1)
    assert len(tr.live()) == 1
    tr.update([], 0.2)
    assert tr.live() == []  # a confirmed track would have survived max_age=10 misses


def test_low_confidence_boxes_continue_but_never_start_tracks():
    tr = ByteTracker("P-", high_thresh=0.5, low_thresh=0.1, birth_thresh=0.3)
    tr.update([person(100, 200, 0.9)], 0.0)
    tr.update([person(104, 200, 0.9)], 0.1)
    tid = tr.live()[0].track_id
    # stage 2: a 0.15 box continues the tracked person (partial occlusion dip)
    tr.update([person(108, 200, 0.15), person(500, 200, 0.15)], 0.2)
    vis = tr.visible(confirmed_only=False)
    assert [t.track_id for t in vis] == [tid] and vis[0].confidence == pytest.approx(0.15)
    assert len(tr.live()) == 1  # the lone faint box did not start a track


def test_mid_confidence_box_can_start_and_confirm():
    """Boxes between birth_thresh and high_thresh still confirm (same behaviour as IouTracker)."""
    tr = ByteTracker("P-", high_thresh=0.5, birth_thresh=0.3)
    for i in range(3):
        tr.update([person(100 + i, 200, 0.4)], i * DT)
    assert [t.confirmed for t in tr.live()] == [True]


def test_label_aware_matching_and_vote():
    tr = ByteTracker("O-", min_hits=1)
    b = (10.0, 10.0, 40.0, 40.0)
    tr.update([TrackInput(b, 0.8, "BOTTLE", vote_label="bottle")], 0.0)
    tr.update([TrackInput(b, 0.6, "BOTTLE", vote_label="cup")], 0.1)
    tr.update([TrackInput(b, 0.7, "PHONE", vote_label="cell phone")], 0.2)
    labels = sorted((t.track_id, t.label) for t in tr.live())
    assert labels == [("O-1", "BOTTLE"), ("O-2", "PHONE")]
    assert next(t for t in tr.live() if t.label == "BOTTLE").voted_label == "bottle"


# ---------------------------------------------------------------- id stability


def test_crossing_paths_keep_ids():
    """Two people walk through each other (boxes overlap up to IoU ~0.6); the Kalman
    prediction keeps them apart: zero id switches, one id per person."""
    frames = []
    for f in range(40):
        a = person(100 + 15 * f, 300)
        b = person(700 - 15 * f, 320)
        frames.append([("A", a), ("B", b)])
    per = run(ByteTracker("P-"), frames)
    switches, ids = id_switches(per)
    assert switches == 0
    assert len(ids["A"]) == 1 and len(ids["B"]) == 1 and ids["A"] != ids["B"]


def test_occlusion_gap_reacquires_same_id():
    """A walking person disappears behind a pillar for 6 frames (0.6 s) and reappears where
    the constant-velocity prediction expects them: same id."""
    frames = []
    for f in range(30):
        dets = [("A", person(100 + 10 * f, 300))] if not (10 <= f < 16) else []
        frames.append(dets)
    tr = ByteTracker("P-", max_age=10)
    per = run(tr, frames)
    switches, ids = id_switches(per)
    assert switches == 0 and len(ids["A"]) == 1
    # while hidden the track was reported lost (not visible), not dropped
    assert all("A" not in per[f] for f in range(10, 16))


def test_occlusion_longer_than_max_age_gets_new_id():
    frames = [[("A", person(100, 300))] if f < 5 or f >= 20 else [] for f in range(25)]
    per = run(ByteTracker("P-", max_age=5), frames)
    _, ids = id_switches(per)
    assert len(ids["A"]) == 2  # no re-identification beyond max_age (by design)


def _noisy_scene(seed, n=6, frames_n=80):
    rng = np.random.default_rng(seed)
    pos = np.column_stack([np.linspace(80, 880, n), rng.uniform(150, 450, n)])
    vel = rng.uniform(-60, 60, (n, 2))  # px/s
    frames = []
    for _ in range(frames_n):
        vel += rng.normal(0, 10, (n, 2))
        pos += vel * DT
        dets = []
        for k in range(n):
            if rng.random() < 0.1:
                continue  # missed detection
            cx, cy = pos[k] + rng.normal(0, 3, 2)
            conf = float(np.clip(rng.normal(0.75, 0.15), 0.12, 0.99))
            dets.append((k, person(cx, cy, conf)))
        frames.append(dets)
    return frames


def test_multi_target_noisy_scene_id_metrics():
    """6 targets x 80 frames x 8 seeds: random-walk velocities, 3 px box jitter, 10 % missed
    detections, confidence noise with low-confidence dips. Targets sometimes pass within a
    few px of each other while one of them is missed, which is genuinely ambiguous, so the
    bound is a rate, not zero."""
    switches = matched = total = 0
    for seed in range(1, 9):
        frames = _noisy_scene(seed)
        per = run(ByteTracker("P-"), frames)
        sw, _ = id_switches(per)
        switches += sw
        matched += sum(len(f) for f in per)
        total += sum(len(f) for f in frames)
    assert matched / total > 0.95
    assert switches / matched < 0.002, f"{switches} id switches in {matched} matched detections"


def test_noisy_scene_seed7_is_switch_free():
    per = run(ByteTracker("P-"), _noisy_scene(7))
    switches, ids = id_switches(per)
    assert switches == 0 and max(len(v) for v in ids.values()) == 1
