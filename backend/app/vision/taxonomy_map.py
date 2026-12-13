"""COCO detector label -> ArticleClass mapping (ARCHITECTURE §5.1).

Kept local so the vision package has no hard dependency on app.loose_articles.
The raw detector label and confidence are always preserved by the caller.
COCO has no hat / keys / sunglasses class; those exist only in the simulator.
"""

from __future__ import annotations

from app.domain.models import ArticleClass

# label -> (class, confidence factor applied after mapping)
COCO_TO_ARTICLE: dict[str, tuple[ArticleClass, float]] = {
    "cell phone": (ArticleClass.PHONE, 1.0),
    "handbag": (ArticleClass.BAG, 1.0),
    "backpack": (ArticleClass.BAG, 1.0),
    "suitcase": (ArticleClass.BAG, 1.0),
    "bottle": (ArticleClass.BOTTLE, 1.0),
    "cup": (ArticleClass.BOTTLE, 1.0),
    "wine glass": (ArticleClass.BOTTLE, 1.0),
    "umbrella": (ArticleClass.UMBRELLA, 1.0),
    "teddy bear": (ArticleClass.PLUSH, 1.0),
    # Generic handhelds: the class itself is a weaker statement, so discount it.
    "sports ball": (ArticleClass.UNKNOWN_HANDHELD, 0.8),
    "frisbee": (ArticleClass.UNKNOWN_HANDHELD, 0.8),
    "remote": (ArticleClass.UNKNOWN_HANDHELD, 0.8),
}

ARTICLE_LABELS = frozenset(COCO_TO_ARTICLE)


def map_coco_label(label: str, confidence: float) -> tuple[ArticleClass, float] | None:
    """Return (article_class, mapped_confidence) or None when the label is not an article."""
    entry = COCO_TO_ARTICLE.get(label.strip().lower())
    if entry is None:
        return None
    cls, factor = entry
    return cls, float(max(0.0, min(1.0, confidence * factor)))
