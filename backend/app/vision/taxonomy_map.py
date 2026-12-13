"""Thin compatibility shim: COCO label -> ArticleClass.

The single source of truth is ``app.loose_articles.taxonomy.map_detector_label``;
this module only re-exports it in the older ``(class, conf) | None`` shape. The raw
detector label and confidence are always preserved by the caller.
"""

from __future__ import annotations

from app.domain.models import ArticleClass
from app.loose_articles.taxonomy import map_detector_label

from .detectors import ARTICLE_LABELS

__all__ = ["ARTICLE_LABELS", "map_coco_label", "map_detector_label"]


def map_coco_label(label: str, confidence: float) -> tuple[ArticleClass, float] | None:
    """Return (article_class, mapped_confidence) or None when the label is not an article."""
    cls, conf = map_detector_label(label, confidence)
    return None if cls is None else (cls, conf)
