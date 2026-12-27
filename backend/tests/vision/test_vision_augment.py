"""Extra detector passes: tiled inference for crowds and wrist crops for phones.
Input-aware fake detectors check coordinates and that these passes only ADD boxes."""

from __future__ import annotations

import time

import numpy as np
import pytest
from _overlay_fakes import PLATFORM_1, RIDER_A, FakePose, textured_frame

from app.config import load_ride_config
from app.domain.evaluator import StationEvaluator
from app.domain.models import RunMode
from app.vision.augment import detect_articles_in_crops, merge_detections, tiled_detect, wrist_crop_regions
from app.vision.detectors import Detection
from app.vision.paths import REPO_ROOT
from app.vision.pipeline import PipelineSettings, VideoSource

FULL_W = 640


def test_merge_keeps_base_and_adds_only_new_boxes():
    base = [Detection("person", 0, 0.6, (0, 0, 100, 200)), Detection("cell phone", 67, 0.4, (300, 300, 320, 320))]
    extra = [
        Detection("person", 0, 0.9, (2, 2, 101, 199)),  # duplicate (IoU) -> raises the base score
        Detection("person", 0, 0.7, (0, 0, 50, 200)),  # half a person cut at a tile edge -> contained, dropped
        Detection("person", 0, 0.5, (400, 0, 480, 200)),  # new person -> added
        Detection("cup", 41, 0.5, (300, 300, 320, 320)),  # other class group -> added
    ]
    out = merge_detections(base, extra)
    assert len(out) == 4
    assert out[0].bbox == (0, 0, 100, 200) and out[0].confidence == 0.9
    assert out[1] == base[1]  # base boxes are never removed
    assert {d.bbox for d in out[2:]} == {(400, 0, 480, 200), (300, 300, 320, 320)}


def test_tiled_detect_maps_tile_boxes_to_frame_coordinates():
    class TileEcho:
        def __init__(self):
            self.widths = []

        def detect(self, img):
            self.widths.append(img.shape[1])
            return [Detection("person", 0, 0.8, (10.0, 20.0, 30.0, 60.0))]  # tile-local

    det = TileEcho()
    out = tiled_detect(det, np.zeros((360, 640, 3), np.uint8), cols=2, overlap=0.15)
    tw = det.widths[0]
    assert det.widths == [tw, tw] and 320 < tw < 640
    assert [d.bbox for d in out] == [(10.0, 20.0, 30.0, 60.0), (640 - tw + 10.0, 20.0, 640 - tw + 30.0, 60.0)]


def test_wrist_crop_regions():
    pts = [(0.0, 0.0, 0.0)] * 17
    pts[9] = (100.0, 200.0, 0.9)
    pts[10] = (0.0, 0.0, 0.1)  # invisible wrist ignored
    (r,) = wrist_crop_regions([("P-1", (50, 100, 150, 300), pts)], (640, 360))
    assert r[0] == "P-1"
    x1, y1, x2, y2 = r[1]
    assert x1 < 100 < x2 and y1 < 200 < y2 and (x2 - x1) == 90  # 0.45 x person height
    none = [(0.0, 0.0, 0.0)] * 17
    assert wrist_crop_regions([("P-2", (0, 0, 10, 10), none)], (640, 360)) == []


class CropAwareDetector:
    """Full frame: the rider only (the phone is "too small"). Any narrower input (a crop): a
    phone wherever the pure-red marker pixels are, in that input's own coordinates."""

    name, version, available, error = "crop-fake", "test", True, None
    PHONE_FRAME = (112.0, 200.0, 124.0, 212.0)

    def detect(self, img):
        if img.shape[1] >= FULL_W:
            return [RIDER_A]
        ys, xs = np.where((img[:, :, 2] == 255) & (img[:, :, 1] == 0) & (img[:, :, 0] == 0))
        if not len(xs):
            return []
        return [Detection("cell phone", 67, 0.55, (float(xs.min()), float(ys.min()), xs.max() + 1.0, ys.max() + 1.0))]


def test_wrist_crop_finds_phone_in_hand_in_frame_coordinates(ride_config):
    frame = textured_frame()
    x1, y1, x2, y2 = (int(v) for v in CropAwareDetector.PHONE_FRAME)
    frame[y1:y2, x1:x2] = (0, 0, 255)
    det = CropAwareDetector()
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=det, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off"))  # fmt: skip
    try:
        for i in range(4):
            sf = vs._process(frame.copy(), i / 10, i / 10, time.monotonic())
        ov = vs.latest_overlay
        objs = [t for t in ov.tracks if t.kind == "object"]
        assert len(objs) == 1 and objs[0].bbox == CropAwareDetector.PHONE_FRAME and objs[0].label == "cell phone"
        rider = next(t for t in ov.tracks if t.track_id == "P-1")
        assert "phone_in_hand" in rider.flags
        assert any(n.startswith("wrist crops: 1") for n in ov.notes)
        art = sf.observation.articles
        assert len(art) == 1 and art[0].article_class.value == "PHONE"
    finally:
        vs.close()


class BrokenPhoneModel:
    """Fails the way the phone classifier can: by raising, or by saying why it could not judge."""

    def __init__(self, raises):
        self.raises, self.broken, self.read_error = raises, True, None

    def evidence(self, crop):
        if self.broken and self.raises:
            raise RuntimeError("inference failed")
        self.read_error = "inference failed" if self.broken else None
        return None


@pytest.mark.parametrize("raises", [True, False])
def test_failed_phone_check_blocks_and_is_never_read_as_no_phone(ride_config, monkeypatch, raises):
    model = BrokenPhoneModel(raises)
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: model)
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=CropAwareDetector(), pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip

    def step(i):
        obs = vs._process(textured_frame(), i / 10, i / 10, time.monotonic()).observation
        ev = StationEvaluator(ride_config, "platform_cam_1", RunMode.VIDEO).evaluate(obs, i / 10)
        return obs, next(c for c in ev.checks if c.check_id == "model.health")

    try:
        for i in range(4):
            obs, check = step(i)
        assert obs.articles == []  # nothing was seen, but only because nobody could look
        assert check.status.value == "FAULT" and "hands could not be read" in check.explanation
        assert "phone check failed" in vs.latest_overlay.notes  # exact text: readings.ts looks for it

        vs.settings.hand_crops_max = 0  # no new check: the old failure still counts
        assert step(4)[1].status.value == "FAULT"

        vs.settings.hand_crops_max, model.broken = 4, False
        obs, check = step(5)
        # WARN first, not PASS: a fresh evaluator wants a steady run of good frames
        assert check.status.value != "FAULT" and obs.health.model_available and "hands" not in (obs.health.error or "")
        assert "phone check failed" not in vs.latest_overlay.notes
    finally:
        vs.close()


def test_failed_phone_check_is_dropped_when_the_person_leaves(ride_config, monkeypatch):
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: BrokenPhoneModel(True))
    det = CropAwareDetector()
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=det, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
    try:
        for i in range(4):
            sf = vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert not sf.observation.health.model_available
        det.detect = lambda img: []
        for i in range(4, 100):
            sf = vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert sf.observation.health.model_available
    finally:
        vs.close()


class UnsurePhoneModel:
    """Has an own score for every hand, and like the real one counts a phone only from its limit up."""

    read_error, limit = None, 0.9

    def __init__(self, p):
        self.p, self.looks = p, 0

    def phone_probability(self, crop):
        self.looks += 1
        return self.p

    def evidence(self, crop):
        return 0.6 if self.p >= self.limit else None


def test_a_score_below_the_phone_models_limit_is_shown_but_never_counted(ride_config, monkeypatch):
    """85% sure of a phone and a limit of 90%: the bench screen said a plain "No phone detected"."""
    model = UnsurePhoneModel(0.85)
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: model)
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=CropAwareDetector(), pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip

    def step(i, frame=None):
        obs = vs._process(textured_frame() if frame is None else frame, i / 10, i / 10, time.monotonic()).observation
        return obs, {s.seat_id: s.readings for s in vs.latest_overlay.seats}

    try:
        for i in range(4):
            obs, seats = step(i)
        rider = next(s.seat_id for s in vs.latest_overlay.seats if s.occupant)
        assert [sid for sid, r in seats.items() if r.phone_score is not None] == [rider]  # not on the empty seats
        assert seats[rider].phone_score == 0.85 and seats[rider].phone_gate == "not passed"
        assert obs.articles == [] and not [t for t in vs.latest_overlay.tracks if t.kind == "object"]
        assert "phone" not in str([o.detail for o in obs.seats])  # display only: no check gets to read it

        dark = step(4, np.zeros_like(textured_frame()))[1]
        assert dark[rider].blocked and dark[rider].phone_score is None  # a seat nobody can see has no score

        vs.settings.hand_crops_max = 0  # the hands are not looked at any more: the old answer runs out
        kept = vs.settings.overlay_kp_max_age
        shown = [step(i)[1][rider].phone_score for i in range(5, 5 + kept + 2)]
        assert shown == [0.85] * kept + [None, None]

        vs.settings.hand_crops_max, model.p = 4, 0.95
        for i in range(20, 24):
            obs, seats = step(i)
        assert len(obs.articles) == 1 and seats[rider].phone_score == 0.95  # sure enough: now it counts
        model.p = float("nan")
        assert step(24)[1][rider].phone_score is None
    finally:
        vs.close()


def with_a_phone_in_the_hand():
    frame = textured_frame()
    x1, y1, x2, y2 = (int(v) for v in CropAwareDetector.PHONE_FRAME)
    frame[y1:y2, x1:x2] = (0, 0, 255)
    return frame


def test_the_score_stays_in_the_picture_in_which_the_detector_itself_sees_the_phone(ride_config, monkeypatch):
    """The detector's box counts from its second picture on. In the first one the phone model was not asked, so
    "Maybe a phone" turned into a plain "No phone detected" exactly when somebody saw the phone."""
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: UnsurePhoneModel(0.85))
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=CropAwareDetector(), pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
    try:
        for i in range(6):
            vs._process(with_a_phone_in_the_hand() if i == 5 else textured_frame(), i / 10, i / 10, time.monotonic())
        (box,) = (t for t in vs.latest_overlay.tracks if t.kind == "object")
        assert "new" in box.flags and box.bbox == CropAwareDetector.PHONE_FRAME  # it does not count yet
        rider = next(s for s in vs.latest_overlay.seats if s.occupant)
        assert rider.readings.phone_score == 0.85
    finally:
        vs.close()


def test_the_phone_model_never_replaces_the_detectors_box_and_a_failed_look_is_still_said():
    region = [("P-1", (100.0, 190.0, 140.0, 230.0))]
    scores, unread = {}, set()
    (found,) = detect_articles_in_crops(CropAwareDetector(), with_a_phone_in_the_hand(), region, UnsurePhoneModel(0.95), unread, scores)
    assert found.bbox == CropAwareDetector.PHONE_FRAME and found.class_id == 67  # one phone, not two
    assert scores == {"P-1": 0.95} and not unread
    for raises in (True, False):
        scores, unread = {}, set()
        out = detect_articles_in_crops(CropAwareDetector(), with_a_phone_in_the_hand(), region, BrokenPhoneModel(raises), unread, scores)
        assert out == [found] and unread == {"P-1"} and scores == {}


BEHIND = Detection("person", 0, 0.8, (232.0, 170.0, 302.0, 330.0))  # shorter, in front of the same seat


@pytest.mark.parametrize("people", [[PLATFORM_1, BEHIND], [BEHIND, PLATFORM_1]])
def test_a_seat_that_is_not_sure_about_the_person_still_shows_what_their_hands_hold(ride_config, monkeypatch, people):
    """Somebody leans out of the seat: "Not sure if someone is here", and right below it a plain "No phone detected",
    although the phone model was 85% sure about the hands of that very person."""

    class ByHeight(UnsurePhoneModel):
        def phone_probability(self, crop):
            return 0.85 if crop.shape[0] > 80 else 0.1  # only the taller one holds a phone

    class People:
        name, version, available, error = "people", "test", True, None

        def detect(self, img):
            return list(people) if img.shape[1] >= FULL_W else []

    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: ByHeight(0.85))
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=People(), pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
    try:
        for i in range(4):
            obs = vs._process(textured_frame(), i / 10, i / 10, time.monotonic()).observation
        seats = {s.seat_id: s for s in vs.latest_overlay.seats}
        assert seats["C1-R1-S2"].readings.unsure and not any(s.occupant for s in seats.values())
        assert {k: s.readings.phone_score for k, s in seats.items() if s.readings.phone_score} == {"C1-R1-S2": 0.85}
        assert obs.articles == []  # display only
        vs.settings.hand_crops_max = 0  # nobody looks at the hands any more: the old answer runs out here too
        for i in range(4, 4 + vs.settings.overlay_kp_max_age + 2):
            vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert not any(s.readings.phone_score for s in vs.latest_overlay.seats)
    finally:
        vs.close()


HELPER = Detection("person", 0, 0.8, (60.0, 120.0, 140.0, 355.0))  # stands in front of rider A: the feet are below the seats
LEANING = Detection("person", 0, 0.8, (100.0, 110.0, 300.0, 300.0))  # rides in C1-R1-S2 and has one hand in rider A's seat
CLOSE = Detection("person", 0, 0.8, (120.0, 110.0, 310.0, 300.0))  # rides there too, just as close, with both hands at home
BETWEEN = Detection("person", 0, 0.8, (84.5, 105.0, 192.5, 330.0))  # stands in front of both seats, with the hands in rider A's


class HiddenHands(FakePose):
    """The pose model cannot see these wrists. The helper is the one who stands (a tall and narrow box)."""

    rider = helper = ()

    def estimate(self, frame_bgr, bbox):
        gone = self.helper if (bbox[3] - bbox[1]) > 2 * (bbox[2] - bbox[0]) else self.rider
        return [k.model_copy(update={"confidence": 0.1}) if k.name in gone else k for k in super().estimate(frame_bgr, bbox)]


class LargeHandPicture(UnsurePhoneModel):
    """Its score for the larger picture of hands (the helper's, the leaning rider's), and 0.1 for rider A's."""

    def phone_probability(self, crop):
        return self.p if crop.shape[0] > 95 else 0.1


@pytest.fixture
def watch(ride_config, monkeypatch):
    """watch(people, pose, model) -> step(): one more picture of these people, and what the bench screen is told."""
    sources = []

    def start(people, pose=None, model=None):
        class People:
            name, version, available, error = "people", "test", True, None

            def detect(self, img):
                return list(people) if img.shape[1] >= FULL_W else []

        monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: model)
        vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=People(), pose=pose or FakePose(),
                         settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
        sources.append(vs)

        def step(times=1, frame=None):
            for _ in range(times):
                step.number += 1
                t = step.number / 10
                step.seen = vs._process(textured_frame() if frame is None else frame, t, t, time.monotonic()).observation
            return {s.seat_id: s for s in vs.latest_overlay.seats}

        step.number, step.source = 0, vs
        return step

    yield start
    for vs in sources:
        vs.close()


def test_a_phone_in_the_hands_of_a_helper_counts_at_the_seat_they_reach_into(watch):
    """The rider's hands are empty (0.1). A helper leans over the same seat, and the phone model is 85% sure about the
    helper's hands. The seat said a plain "No phone detected"."""
    step = watch([RIDER_A, HELPER], model=LargeHandPicture(0.85))
    seats = step(8)
    assert seats["C1-R1-S1"].occupant and not seats["C1-R1-S1"].readings.unsure
    assert {k: s.readings.phone_score for k, s in seats.items()} == {"C1-R1-S1": 0.85, "C1-R1-S2": None, "C1-R2-S1": None, "C1-R2-S2": None}
    assert not any(s.readings.phone_hands_unseen for s in seats.values())
    assert step.seen.articles == [] and "phone" not in str([o.detail for o in step.seen.seats])  # display only


def test_the_rider_of_the_next_seat_has_a_line_there(watch):
    """People in two chairs overlap all the time: one phone must not light up both seats."""
    seats = watch([RIDER_A, CLOSE], model=LargeHandPicture(0.85))(8)
    assert seats["C1-R1-S1"].occupant and seats["C1-R1-S2"].occupant
    assert (seats["C1-R1-S1"].readings.phone_score, seats["C1-R1-S2"].readings.phone_score) == (0.1, 0.85)


def test_a_hand_in_the_next_seat_counts_there_too(watch):
    """Whoever stands in front of an empty chair is its rider for the app. With the phone in the other seat, that seat
    said a plain "No phone detected"."""
    seats = watch([RIDER_A, LEANING], model=LargeHandPicture(0.85))(8)
    assert seats["C1-R1-S1"].occupant and seats["C1-R1-S2"].occupant
    assert (seats["C1-R1-S1"].readings.phone_score, seats["C1-R1-S2"].readings.phone_score) == (0.85, 0.85)


def test_a_helper_between_the_seats_counts_where_the_hands_are(watch):
    pose = HiddenHands()
    step = watch([RIDER_A, BETWEEN], pose, LargeHandPicture(0.85))
    assert {k: s.readings.phone_score for k, s in step(8).items() if s.readings.phone_score} == {"C1-R1-S1": 0.85}
    assert not any(s.readings.phone_hands_unseen for s in step().values())
    for hidden in (("right_wrist",), ("left_wrist", "right_wrist")):  # it may hold a phone in either seat
        pose.helper = hidden
        assert {k for k, s in step(8).items() if s.readings.phone_hands_unseen} == {"C1-R1-S1", "C1-R1-S2"}


def test_a_hand_that_moves_to_the_other_seat_takes_its_phone_along(watch):
    """Both hands were in seat 1. Then one is hidden and the other is in seat 2, with a phone: for half a second the
    phone was shown at seat 1, and seat 2 said a plain "No phone detected"."""

    class Moving(FakePose):
        moved = False

        def estimate(self, frame_bgr, bbox):
            points = super().estimate(frame_bgr, bbox)
            if not self.moved or (bbox[3] - bbox[1]) <= 2 * (bbox[2] - bbox[0]):
                return points
            new = {"left_wrist": {"confidence": 0.1}, "right_wrist": {"x": 200.0}}
            return [k.model_copy(update=new.get(k.name, {})) for k in points]

    pose, model = Moving(), LargeHandPicture(0.1)
    step = watch([RIDER_A, BETWEEN], pose, model)
    step(8)
    pose.moved, model.p = True, 0.85
    assert [step()["C1-R1-S2"].readings.phone_score for _ in range(8)] == [0.85] * 8


def test_a_helper_the_detector_misses_for_a_moment_still_counts(watch):
    people = [RIDER_A, HELPER]
    step = watch(people, model=LargeHandPicture(0.85))
    kept = step.source.settings.overlay_kp_max_age

    def told():
        said = step()["C1-R1-S1"].readings
        return said.phone_score, said.phone_hands_unseen

    step(8)
    people.remove(HELPER)
    assert [told() for _ in range(kept + 2)] == [(0.85, False)] * kept + [(0.1, False)] * 2  # then the helper has really gone


def test_the_screen_is_told_when_a_hand_at_the_seat_is_hidden(watch):
    """"No phone detected" while one hand is behind the back: just what somebody tries out in front of the screen."""
    pose = HiddenHands()
    step = watch([RIDER_A], pose, UnsurePhoneModel(0.1))
    kept = step.source.settings.overlay_kp_max_age

    def told(times=1):
        r = step(times)["C1-R1-S1"].readings
        return r.phone_score, r.phone_hands_unseen

    assert told(8) == (0.1, False)
    pose.rider = ("right_wrist",)
    assert [told() for _ in range(kept + 2)] == [(0.1, False)] * kept + [(0.1, True)] * 2  # no flicker when it is gone for a moment
    pose.rider = ("left_wrist", "right_wrist")
    assert told(kept + 1) == (None, True)
    pose.rider = ()
    assert told() == (0.1, False)
    pose.rider = ("left_wrist",)
    assert told(kept + 1) == (0.1, True)
    dark = step(1, np.zeros_like(textured_frame()))["C1-R1-S1"].readings
    assert dark.blocked and (dark.phone_score, dark.phone_hands_unseen) == (None, False)  # "Can't see" says it all


@pytest.mark.parametrize(("rider", "helper"), [((), ("left_wrist", "right_wrist")), (("left_wrist", "right_wrist"), ())])
def test_one_person_with_empty_hands_does_not_speak_for_the_other(watch, rider, helper):
    pose = HiddenHands()
    pose.rider, pose.helper = rider, helper
    seats = watch([RIDER_A, HELPER], pose, UnsurePhoneModel(0.1))(8)
    said = seats["C1-R1-S1"].readings
    assert (said.phone_score, said.phone_hands_unseen) == (0.1, True)
    assert not any(s.readings.phone_hands_unseen for k, s in seats.items() if k != "C1-R1-S1")  # nobody is there


def test_a_look_that_failed_is_no_look(watch):
    """The phone model could not read the picture of the hands, although both were in it."""
    step = watch([RIDER_A], model=UnsurePhoneModel(float("nan")))
    said = step(8)["C1-R1-S1"].readings
    assert (said.phone_score, said.phone_hands_unseen) == (None, True)


def test_without_a_phone_model_nothing_is_said_about_hands(watch):
    said = watch([RIDER_A, HELPER], HiddenHands(), model=None)(8)["C1-R1-S1"].readings
    assert (said.phone_gate, said.phone_score, said.phone_hands_unseen) == (None, None, False)


def test_a_phone_model_without_a_score_of_its_own_changes_nothing(monkeypatch):
    region, frame = [("P-1", (0.0, 0.0, 64.0, 64.0))], np.zeros((64, 64, 3), np.uint8)

    class NoScore(UnsurePhoneModel):
        def phone_probability(self, crop):
            raise RuntimeError("inference failed")

    for model in (NoScore(0.95), BrokenPhoneModel(False), UnsurePhoneModel(1.5), UnsurePhoneModel(float("nan"))):
        scores, unread = {}, set()
        found = detect_articles_in_crops(CropAwareDetector(), frame, region, model, unread, scores)
        assert scores == {} and len(found) == int(getattr(model, "p", 0) >= 0.9), type(model)
    model, scores = UnsurePhoneModel(0.2), {}
    detect_articles_in_crops(CropAwareDetector(), frame, region, model)
    assert model.looks == 0  # nobody asked for the score: no second look
    detect_articles_in_crops(CropAwareDetector(), frame, region, model, scores=scores)
    assert scores == {"P-1": 0.2}


def test_auto_tiling_turns_on_for_crowds_only(ride_config):
    crowd = [Detection("person", 0, 0.8, (20.0 + 100 * i, 120.0, 90.0 + 100 * i, 300.0)) for i in range(6)]

    class Counting:
        name, version, available, error = "count", "test", True, None

        def __init__(self, dets):
            self.dets, self.widths = dets, []

        def detect(self, img):
            self.widths.append(img.shape[1])
            return list(self.dets) if img.shape[1] >= FULL_W else []

    few = Counting(crowd[:2])
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=few, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, hand_crops_max=0))  # fmt: skip
    try:
        for i in range(3):
            vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert few.widths == [640, 640, 640] and not vs.last_tiled
    finally:
        vs.close()
    many = Counting(crowd)
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=many, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, hand_crops_max=0))  # fmt: skip
    try:
        for i in range(3):
            vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        # frame 1 full only; frames 2-3 add two tiles each
        assert many.widths[:2] == [640, 640] and len(many.widths) == 7 and vs.last_tiled
        assert any(n.startswith("crowd: 2-tile") for n in vs.latest_overlay.notes)
        # the tiles saw nothing new here, so nothing changed
        assert len([t for t in vs.latest_overlay.tracks if t.kind == "person"]) == 6
    finally:
        vs.close()


def test_the_empty_seat_next_to_a_rider_stays_empty_when_the_rider_is_missed():
    """The rider reaches a little into the other seat. That one went to "Not sure" with every picture that missed them."""
    config = load_ride_config(REPO_ROOT / "config" / "rides" / "webcam_bench.yaml").config
    here = [True]

    class People:
        name, version, available, error = "people", "test", True, None

        def detect(self, img):
            return [Detection("person", 0, 0.9, (60.0, 60.0, 390.0, 470.0))] if here[0] else []

    vs = VideoSource(config, "webcam_bench", "sample:..", detector=People(), enable_pose=False,
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
    rng = np.random.default_rng(1)
    try:
        for i in range(24):
            here[0] = i < 6 or i % 4 != 0
            picture = rng.integers(60, 190, (480, 640, 3), np.uint8)
            obs = vs._process(picture, i / 10, i / 10, time.monotonic()).observation
            if i >= 5:
                first, second = (s.occupancy.value for s in sorted(obs.seats, key=lambda s: s.seat_id))
                assert (first, second) == ("OCCUPIED" if here[0] else "UNKNOWN", "EMPTY"), i
    finally:
        vs.close()


def test_a_seat_is_not_called_empty_while_the_app_still_follows_the_rider(ride_config):
    """The detector misses a seated person for a moment. The seat said "No person detected" for those pictures, while the
    same message still held that person's track. When the tracker gives them up, the seat is empty again."""
    here = [True]

    class People:
        name, version, available, error = "people", "test", True, None

        def detect(self, img):
            return [RIDER_A] if here[0] and img.shape[1] >= FULL_W else []

    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=People(), pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
    try:
        def look(i):
            obs = vs._process(textured_frame(), i / 10, i / 10, time.monotonic()).observation
            seat = next(s for s in vs.latest_overlay.seats if s.seat_id == "C1-R1-S1")
            return next(s for s in obs.seats if s.seat_id == "C1-R1-S1").occupancy.value, seat.readings.unsure

        assert [look(i) for i in range(5)][-1] == ("OCCUPIED", None)
        here[0] = False
        for i in range(5, 5 + vs.settings.track_max_age):
            occupancy, unsure = look(i)
            assert occupancy == "UNKNOWN" and "a moment ago" in unsure
        assert look(5 + vs.settings.track_max_age) == ("EMPTY", None)
        here[0] = True
        assert [look(i) for i in range(30, 34)][-1] == ("OCCUPIED", None)
    finally:
        vs.close()
