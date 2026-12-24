"""Task 8: the licence register (docs/MODEL_CARD_licences.md) stays complete and honest.

It fails when a pinned model, a torchvision weight enum, a manifest licence or a demo clip is
added without a row, when a row lacks a verdict / link / date / replacement, or when anything
that relies on ImageNet is marked commercially "yes".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.vision import model_table

REPO = Path(__file__).resolve().parents[3]
REGISTER = REPO / "docs" / "MODEL_CARD_licences.md"
VERDICTS = {"yes", "no", "ask a lawyer"}
COLUMNS = ["#", "Item", "Used where", "Licence", "Link", "Checked", "Commercial use", "Replacement if risky"]


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_register(text: str) -> list[dict[str, str]]:
    """Rows of every table whose header has the register columns."""
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = _split_row(line)
        if header is None:
            if cells and cells[0] == "#":
                header = [re.sub(r"\s*\(.*\)$", "", c) for c in cells]
                assert header == COLUMNS, f"register table has wrong columns: {cells}"
            continue
        if set("".join(cells)) <= set("-: "):
            continue  # separator line
        assert len(cells) == len(header), f"row has {len(cells)} cells, expected {len(header)}: {line}"
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


@pytest.fixture(scope="module")
def text() -> str:
    return REGISTER.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def rows(text: str) -> list[dict[str, str]]:
    r = parse_register(text)
    assert len(r) >= 20
    return r


def test_every_row_has_verdict_link_date_and_replacement(rows):
    ids = [r["#"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate row ids"
    for r in rows:
        assert r["Commercial use"] in VERDICTS, (
            f"{r['#']}: verdict must be one of {VERDICTS}, got {r['Commercial use']!r}"
        )
        assert re.fullmatch(r"https://\S+", r["Link"]), f"{r['#']}: link must be one https URL"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["Checked"]), f"{r['#']}: date checked must be YYYY-MM-DD"
        assert r["Licence"] and r["Used where"], f"{r['#']}: licence and usage must be filled in"
        if r["Commercial use"] != "yes":
            assert len(r["Replacement if risky"]) > 20, (
                f"{r['#']}: a risky row needs a replacement suggestion"
            )


def test_imagenet_is_never_a_yes(rows):
    """ImageNet terms are non-commercial: nothing that relies on them may be marked 'yes'."""
    for r in rows:
        if "ImageNet" in r["Licence"] or "from W1" in r["Licence"]:
            assert r["Commercial use"] != "yes", f"{r['#']} relies on ImageNet but says yes"


def test_shipped_classifiers_are_not_cleared(rows):
    by_item = {r["Item"]: r for r in rows}
    for f in ("restraint_classifier.onnx", "phone_classifier.onnx"):
        hits = [r for item, r in by_item.items() if f in item]
        assert hits, f"no row for {f}"
        assert all(r["Commercial use"] != "yes" for r in hits)


def test_every_pinned_model_has_a_row(text):
    for spec in (*model_table.MODELS, *model_table.LOCAL_MODELS):
        assert f"`{spec.filename}`" in text, (
            f"{spec.filename} is pinned in model_table.py but not in the register"
        )


def test_every_torchvision_weight_in_training_code_has_a_row(text):
    found = set()
    for py in (REPO / "training").rglob("*.py"):
        if ".venv" in py.parts:
            continue
        found |= set(re.findall(r"\b(\w+_Weights\.\w+)", py.read_text(encoding="utf-8", errors="replace")))
    assert found, "expected at least the MobileNetV3-Small ImageNet weights"
    for w in found:
        assert w in text, f"{w} is used in training/ but not in the register"


def _manifest_licences() -> set[str]:
    out = set()
    for task in ("phone", "restraint"):
        p = REPO / "training" / "data" / f"{task}_manifest.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if "excluded" not in rec and rec.get("license"):
                    out.add(rec["license"])
    return out


def test_every_manifest_licence_is_covered(rows):
    """Each licence string in the manifests must be named in a dataset row (D*), not just anywhere."""
    lic = _manifest_licences()
    assert "CC BY 2.0" in lic
    dataset_text = " ".join(r["Item"] + " " + r["Licence"] for r in rows if r["#"].startswith("D"))
    for name in lic:
        assert re.search(rf"(?<![\w-]){re.escape(name)}(?![\w.-])", dataset_text), (
            f"manifest licence {name!r} has no dataset row in the register"
        )


def test_share_alike_and_pexels_are_not_a_plain_yes(rows):
    for r in rows:
        if "Pexels" in r["Item"] or "share-alike" in r["Item"] or "CC BY-SA" in r["Item"]:
            assert r["Commercial use"] != "yes", f"{r['#']}: share-alike / Pexels ML terms are unclear"


def test_every_demo_clip_has_a_row(text):
    clips = json.loads((REPO / "data" / "clips" / "manifest.json").read_text(encoding="utf-8"))["clips"]
    assert clips
    for c in clips:
        assert f"`{c['id']}`" in text, f"demo clip {c['id']} not in register"


def test_parser_rejects_bad_rows():
    bad = "| # | Item | Used where | Licence | Link | Checked | Commercial use | Replacement if risky |\n|---|---|\n| X1 | a | b |\n"
    with pytest.raises(AssertionError):
        parse_register(bad)
