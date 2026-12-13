"""Loose-article verification subsystem (ARCHITECTURE §5).

Public API:
    LooseArticleEngineImpl(config, camera_id)   engine.py (implements interfaces.LooseArticleEngine)
    map_detector_label(label, conf)             taxonomy.py
    associate(obs, camera, seat_obs, thresholds) association.py
    assess(obs, association, policy)            policy.py
"""

from .association import Association, SeatScore, associate, find_zone
from .engine import LooseArticleEngineImpl
from .policy import Assessment, assess, class_action, derive_location, secured_state
from .taxonomy import (
    article_observation_from_detection,
    display_name,
    map_detector_label,
    plural_name,
)
from .tracker import TrackState, TrackStore

__all__ = [
    "Assessment",
    "Association",
    "LooseArticleEngineImpl",
    "SeatScore",
    "TrackState",
    "TrackStore",
    "article_observation_from_detection",
    "assess",
    "associate",
    "class_action",
    "derive_location",
    "display_name",
    "find_zone",
    "map_detector_label",
    "plural_name",
    "secured_state",
]
