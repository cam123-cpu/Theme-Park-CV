"""Loose-article taxonomy: ArticleClass display names and detector/simulator label mapping.

``map_detector_label`` turns a raw label (COCO detector name or simulator class
name) into an ``ArticleClass`` plus an adjusted confidence. Labels that are not
loose articles (person, chair, car ...) map to ``None``. Mappings to
``UNKNOWN_HANDHELD`` (and other loose semantic mappings) carry a confidence
penalty because the class is a guess. The raw label is always preserved by the
caller in ``ArticleObservation.raw_label`` / ``raw_confidence``.

COCO has no hat or keys class; those come from the simulator only.
"""

from __future__ import annotations

from app.domain.models import ArticleClass, ArticleObservation, BBox, EvidenceSource

#: Multiplier applied when the detector label only loosely implies the class.
UNKNOWN_MAPPING_PENALTY = 0.8
#: Multiplier for semantically related but not identical labels (cup -> bottle, food -> container).
RELATED_MAPPING_PENALTY = 0.9

ALL_ARTICLE_CLASSES: tuple[ArticleClass, ...] = tuple(ArticleClass)

_DISPLAY: dict[ArticleClass, tuple[str, str]] = {
    ArticleClass.PHONE: ("phone", "phones"),
    ArticleClass.HAT: ("hat", "hats"),
    ArticleClass.BAG: ("bag", "bags"),
    ArticleClass.BOTTLE: ("bottle", "bottles"),
    ArticleClass.CAMERA: ("camera", "cameras"),
    ArticleClass.KEYS: ("keys", "keys"),
    ArticleClass.SUNGLASSES: ("sunglasses", "sunglasses"),
    ArticleClass.PLUSH: ("plush toy", "plush toys"),
    ArticleClass.FOOD_CONTAINER: ("food container", "food containers"),
    ArticleClass.UMBRELLA: ("umbrella", "umbrellas"),
    ArticleClass.CLOTHING: ("clothing item", "loose clothing"),
    ArticleClass.UNKNOWN_HANDHELD: ("unknown handheld object", "unknown handheld objects"),
}

# label -> (class, confidence multiplier)
COCO_LABEL_MAP: dict[str, tuple[ArticleClass, float]] = {
    "cell phone": (ArticleClass.PHONE, 1.0),
    "handbag": (ArticleClass.BAG, 1.0),
    "backpack": (ArticleClass.BAG, 1.0),
    "suitcase": (ArticleClass.BAG, 1.0),
    "bottle": (ArticleClass.BOTTLE, 1.0),
    "cup": (ArticleClass.BOTTLE, RELATED_MAPPING_PENALTY),
    "wine glass": (ArticleClass.BOTTLE, RELATED_MAPPING_PENALTY),
    "umbrella": (ArticleClass.UMBRELLA, 1.0),
    "teddy bear": (ArticleClass.PLUSH, 1.0),
    "tie": (ArticleClass.CLOTHING, RELATED_MAPPING_PENALTY),
    "banana": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "apple": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "sandwich": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "orange": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "hot dog": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "pizza": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "donut": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "cake": (ArticleClass.FOOD_CONTAINER, RELATED_MAPPING_PENALTY),
    "sports ball": (ArticleClass.UNKNOWN_HANDHELD, UNKNOWN_MAPPING_PENALTY),
    "frisbee": (ArticleClass.UNKNOWN_HANDHELD, UNKNOWN_MAPPING_PENALTY),
    "remote": (ArticleClass.UNKNOWN_HANDHELD, UNKNOWN_MAPPING_PENALTY),
    "book": (ArticleClass.UNKNOWN_HANDHELD, UNKNOWN_MAPPING_PENALTY),
}

#: Simulator class names (lower-case ArticleClass values) map 1:1 without penalty.
SIMULATOR_LABEL_MAP: dict[str, tuple[ArticleClass, float]] = {c.value.lower(): (c, 1.0) for c in ArticleClass}


def display_name(cls: ArticleClass) -> str:
    return _DISPLAY[cls][0]


def plural_name(cls: ArticleClass) -> str:
    return _DISPLAY[cls][1]


def _normalise(label: str) -> str:
    return " ".join(label.strip().lower().replace("-", " ").split())


def map_detector_label(label: str, conf: float) -> tuple[ArticleClass | None, float]:
    """Map a raw detector/simulator label to (ArticleClass | None, adjusted confidence).

    Non-article labels return ``(None, conf)``. Confidence is clamped to 0..1.
    """
    conf = max(0.0, min(1.0, float(conf)))
    norm = _normalise(label)
    underscored = norm.replace(" ", "_")
    for key in (underscored, norm):
        if key in SIMULATOR_LABEL_MAP:
            cls, mult = SIMULATOR_LABEL_MAP[key]
            return cls, round(conf * mult, 6)
    if norm in COCO_LABEL_MAP:
        cls, mult = COCO_LABEL_MAP[norm]
        return cls, round(conf * mult, 6)
    return None, conf


def article_observation_from_detection(
    observation_id: str,
    label: str,
    conf: float,
    bbox: BBox,
    source: EvidenceSource,
    track_hint: str | None = None,
    occluded: bool = False,
) -> ArticleObservation | None:
    """Convenience for detector pipelines: build an ArticleObservation or None for non-articles."""
    cls, mapped = map_detector_label(label, conf)
    if cls is None:
        return None
    return ArticleObservation(
        observation_id=observation_id,
        track_hint=track_hint,
        article_class=cls,
        raw_label=label,
        raw_confidence=float(conf),
        confidence=mapped,
        bbox=bbox,
        occluded=occluded,
        source=source,
    )
