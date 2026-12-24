"""Seat-belt state classification: the plug the pipeline calls (contract: docs/team/CONTRACTS.md).

There is no trained belt model yet, so ``create_belt_classifier`` returns the placeholder, which always
says NOT_VISIBLE / 0.0 (never a PASS). Cam's track adds an ONNX classifier behind the same interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from app.domain.models import BeltState

BELT_MODEL_FILE = "belt_classifier.onnx"


class BeltClassifier(Protocol):
    name: str
    trained: bool

    def classify(self, crop_bgr: np.ndarray) -> tuple[BeltState, float]: ...

    def detail(self) -> dict: ...


class PlaceholderBeltClassifier:
    name = "none"  # domain/policies.py reads detail["belt_model"] == "none" as "not observed"
    trained = False

    def classify(self, crop_bgr: np.ndarray) -> tuple[BeltState, float]:
        return BeltState.NOT_VISIBLE, 0.0

    def detail(self) -> dict:
        return {"belt_model": self.name}


def create_belt_classifier(directory: Path | None = None) -> BeltClassifier:
    return PlaceholderBeltClassifier()
