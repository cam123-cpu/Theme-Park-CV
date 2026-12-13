import pytest

from app.domain.models import ArticleClass, BBox, EvidenceSource
from app.loose_articles import (
    article_observation_from_detection,
    display_name,
    map_detector_label,
    plural_name,
)
from app.loose_articles.geometry import (
    bbox_polygon_overlap,
    iou,
    point_in_polygon,
    polygon_area,
    polygon_bbox,
    polygon_centroid,
)
from app.loose_articles.taxonomy import UNKNOWN_MAPPING_PENALTY

# ----------------------------------------------------------------------------- taxonomy


@pytest.mark.parametrize(
    "label,cls",
    [
        ("cell phone", ArticleClass.PHONE),
        ("handbag", ArticleClass.BAG),
        ("backpack", ArticleClass.BAG),
        ("suitcase", ArticleClass.BAG),
        ("bottle", ArticleClass.BOTTLE),
        ("umbrella", ArticleClass.UMBRELLA),
        ("teddy bear", ArticleClass.PLUSH),
    ],
)
def test_coco_direct_mappings_keep_confidence(label, cls):
    got, conf = map_detector_label(label, 0.8)
    assert got == cls
    assert conf == pytest.approx(0.8)


@pytest.mark.parametrize("label", ["cup", "wine glass"])
def test_cup_and_glass_map_to_bottle_with_small_penalty(label):
    got, conf = map_detector_label(label, 0.8)
    assert got == ArticleClass.BOTTLE
    assert 0.6 < conf < 0.8


@pytest.mark.parametrize("label", ["sports ball", "frisbee", "remote", "book"])
def test_unknown_handheld_mapping_is_penalised(label):
    got, conf = map_detector_label(label, 0.9)
    assert got == ArticleClass.UNKNOWN_HANDHELD
    assert conf == pytest.approx(0.9 * UNKNOWN_MAPPING_PENALTY)


@pytest.mark.parametrize("cls", list(ArticleClass))
def test_simulator_lowercase_labels_map_exactly(cls):
    got, conf = map_detector_label(cls.value.lower(), 0.77)
    assert got == cls
    assert conf == pytest.approx(0.77)


@pytest.mark.parametrize("label", ["person", "chair", "car", "dog", "", "  "])
def test_non_article_labels_map_to_none(label):
    got, conf = map_detector_label(label, 0.9)
    assert got is None
    assert conf == pytest.approx(0.9)


def test_label_normalisation_case_and_spacing():
    assert map_detector_label("  Cell   Phone ", 0.5)[0] == ArticleClass.PHONE
    assert map_detector_label("FOOD_CONTAINER", 0.5)[0] == ArticleClass.FOOD_CONTAINER
    assert map_detector_label("food container", 0.5)[0] == ArticleClass.FOOD_CONTAINER
    assert map_detector_label("cell phone", 1.7)[1] == 1.0  # clamped


def test_display_names_cover_every_class():
    for cls in ArticleClass:
        assert display_name(cls)
        assert plural_name(cls)
    assert display_name(ArticleClass.PHONE) == "phone"
    assert plural_name(ArticleClass.PHONE) == "phones"


def test_detection_helper_preserves_raw_label_and_confidence():
    box = BBox(x1=0, y1=0, x2=10, y2=10)
    o = article_observation_from_detection("d1", "frisbee", 0.9, box, EvidenceSource.MODEL_INFERENCE, "trk-3")
    assert o is not None
    assert o.raw_label == "frisbee"
    assert o.raw_confidence == pytest.approx(0.9)
    assert o.confidence == pytest.approx(0.72)
    assert o.article_class == ArticleClass.UNKNOWN_HANDHELD
    assert o.track_hint == "trk-3"
    assert (
        article_observation_from_detection("d2", "person", 0.9, box, EvidenceSource.MODEL_INFERENCE) is None
    )


# ----------------------------------------------------------------------------- geometry

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
# L-shape (concave): the square minus its top-right quadrant
L_SHAPE = [(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)]


def test_point_in_polygon_including_edges_and_concave():
    assert point_in_polygon(5, 5, SQUARE)
    assert point_in_polygon(10, 5, SQUARE)  # on edge
    assert not point_in_polygon(11, 5, SQUARE)
    assert point_in_polygon(2, 8, L_SHAPE)
    assert not point_in_polygon(8, 8, L_SHAPE)


def test_polygon_area_bbox_centroid():
    assert polygon_area(SQUARE) == pytest.approx(100)
    assert polygon_area(L_SHAPE) == pytest.approx(75)
    b = polygon_bbox(L_SHAPE)
    assert (b.x1, b.y1, b.x2, b.y2) == (0, 0, 10, 10)
    assert polygon_centroid(SQUARE) == pytest.approx((5, 5))


def test_bbox_polygon_overlap_rectangular_and_concave():
    assert bbox_polygon_overlap(BBox(x1=5, y1=0, x2=15, y2=10), SQUARE) == pytest.approx(0.5)
    assert bbox_polygon_overlap(BBox(x1=20, y1=20, x2=30, y2=30), SQUARE) == 0.0
    # box covering the whole L bbox: 75% of it is inside the L
    assert bbox_polygon_overlap(BBox(x1=0, y1=0, x2=10, y2=10), L_SHAPE) == pytest.approx(0.75)
    # box in the missing quadrant
    assert bbox_polygon_overlap(BBox(x1=6, y1=6, x2=9, y2=9), L_SHAPE) == pytest.approx(0.0)
    # degenerate box -> centre test
    assert bbox_polygon_overlap(BBox(x1=2, y1=2, x2=2, y2=2), SQUARE) == 1.0


def test_iou():
    a = BBox(x1=0, y1=0, x2=10, y2=10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, BBox(x1=5, y1=0, x2=15, y2=10)) == pytest.approx(50 / 150)
    assert iou(a, BBox(x1=20, y1=0, x2=30, y2=10)) == 0.0
