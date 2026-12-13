"""Builders for loose-article tests (demo config camera ``sim_overhead``)."""

from __future__ import annotations

from typing import Any

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleObservation,
    BBox,
    CameraHealth,
    CameraStatus,
    EvidenceSource,
    FrameObservation,
    Keypoint,
    Occupancy,
    RideConfig,
    RunMode,
    SeatObservation,
    TrainObservation,
    parse_seat_id,
)
from app.loose_articles import LooseArticleEngineImpl

SRC = EvidenceSource.SIMULATED_GROUND_TRUTH
CAM = "sim_overhead"


def seat_rect(sid: str) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of a seat on the simulated overhead camera (ARCHITECTURE §10)."""
    c, r, s = parse_seat_id(sid)
    x0 = 140 + (c - 1) * 350 + (r - 1) * 150
    y0, y1 = (285, 365) if s == 1 else (375, 455)
    return x0, y0, x0 + 130, y1


def box_at(cx: float, cy: float, w: float = 20, h: float = 20) -> BBox:
    return BBox(x1=cx - w / 2, y1=cy - h / 2, x2=cx + w / 2, y2=cy + h / 2)


def seat_obs(
    config: RideConfig,
    occupied: set[str] | None = None,
    occluded: dict[str, float] | None = None,
    wrists: dict[str, tuple[float, float]] | None = None,
) -> list[SeatObservation]:
    """All seats; ``occupied=None`` means every seat occupied. Rider bbox = seat rect."""
    out = []
    occluded = occluded or {}
    wrists = wrists or {}
    for sid in config.seat_ids():
        occ = occupied is None or sid in occupied
        x0, y0, x1, y1 = seat_rect(sid)
        kps = []
        if sid in wrists:
            kps = [Keypoint(name="right_wrist", x=wrists[sid][0], y=wrists[sid][1], confidence=0.9)]
        out.append(
            SeatObservation(
                seat_id=sid,
                occupancy=Occupancy.OCCUPIED if occ else Occupancy.EMPTY,
                occupancy_conf=0.95,
                rider_track_id=f"rider-{sid}" if occ else None,
                rider_bbox=BBox(x1=x0, y1=y0, x2=x1, y2=y1) if occ else None,
                keypoints=kps,
                occluded=sid in occluded,
                occlusion_fraction=occluded.get(sid, 0.0),
                source=SRC,
            )
        )
    return out


def art(
    oid: str,
    cls: ArticleClass,
    bbox: BBox,
    conf: float = 0.93,
    loc: ArticleLocation = ArticleLocation.UNKNOWN,
    cconf: float = 0.0,
    hint: str | None = "auto",
    occluded: bool = False,
    gt: str | None = None,
) -> ArticleObservation:
    return ArticleObservation(
        observation_id=f"obs-{oid}",
        track_hint=oid if hint == "auto" else hint,
        article_class=cls,
        raw_label=cls.value.lower(),
        raw_confidence=conf,
        confidence=conf,
        bbox=bbox,
        observed_location=loc,
        containment_conf=cconf,
        occluded=occluded,
        source=SRC,
        ground_truth_seat_id=gt,
    )


def frame(
    config: RideConfig,
    frame_id: int,
    articles: list[ArticleObservation],
    seats: list[SeatObservation] | None = None,
    camera_id: str = CAM,
) -> FrameObservation:
    t = frame_id * 0.1
    return FrameObservation(
        frame_id=frame_id,
        timestamp=t,
        camera_id=camera_id,
        mode=RunMode.SIMULATOR,
        source=SRC,
        source_version="test/1.0",
        seats=seat_obs(config) if seats is None else seats,
        articles=articles,
        train=TrainObservation(present=True, aligned=True, confidence=0.99, source=SRC),
        health=CameraHealth(
            camera_id=camera_id,
            status=CameraStatus.OK,
            frame_timestamp=t,
            fps=10,
            inference_latency_ms=1,
            model_name="sim",
            model_version="1",
        ),
    )


class Runner:
    """Drive an engine frame by frame like the evaluator does."""

    def __init__(self, config: RideConfig, camera_id: str = CAM) -> None:
        self.config = config
        self.camera_id = camera_id
        self.engine = LooseArticleEngineImpl(config, camera_id)
        self.frame_id = 0
        self.tracks: list = []
        self.checks: dict[str, Any] = {}
        self.last_obs: FrameObservation | None = None

    def step(
        self, articles: list[ArticleObservation], seats: list[SeatObservation] | None = None, n: int = 1
    ):
        for _ in range(n):
            self.frame_id += 1
            obs = frame(self.config, self.frame_id, articles, seats, self.camera_id)
            self._run(obs)
        return self

    def reevaluate(self):
        """Re-run update/checks for the *same* frame id with a later ``now``."""
        assert self.last_obs is not None
        self.tracks = self.engine.update(self.last_obs, self.last_obs.timestamp + 1.0)
        self.checks = {
            c.check_id: c for c in self.engine.checks(self.last_obs, self.last_obs.timestamp + 1.0)
        }
        return self

    def _run(self, obs: FrameObservation) -> None:
        self.last_obs = obs
        self.tracks = self.engine.update(obs, obs.timestamp)
        self.checks = {c.check_id: c for c in self.engine.checks(obs, obs.timestamp)}

    def track(self, idx: int = 0):
        return self.tracks[idx]

    def by_hint(self, hint: str):
        return next(t for t in self.tracks if t.source_object_id == hint)

    def seat(self, sid: str):
        return self.checks[f"seat.{sid}.loose_article"]

    @property
    def platform(self):
        return self.checks["station.platform_objects"]


def config_with(config: RideConfig, **loose_updates: Any) -> RideConfig:
    """Copy of the ride config with ``loose_articles`` fields replaced (validated)."""
    raw = config.model_dump(mode="json")
    la = raw["loose_articles"]
    for k, v in loose_updates.items():
        if k == "thresholds":
            la["thresholds"].update(v)
        else:
            la[k] = v
    return RideConfig.model_validate(raw)
