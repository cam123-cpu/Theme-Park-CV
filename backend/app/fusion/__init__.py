"""Multi-camera fusion (ARCHITECTURE §11): several simulated camera angles, one decision."""

from __future__ import annotations

from app.domain.interfaces import Evaluator
from app.domain.models import RideConfig, RunMode

from .evaluator import MultiCameraEvaluator


def fusion_camera_ids(config: RideConfig, camera_id: str, mode: RunMode) -> list[str]:
    """Cameras an evaluator for ``camera_id`` should fuse (one entry = single camera)."""
    if mode != RunMode.SIMULATOR or camera_id != config.primary_camera_simulator:
        return [camera_id]
    return config.simulator_camera_ids()


def create_evaluator(config: RideConfig, camera_id: str, mode: RunMode) -> Evaluator:
    """The evaluator the runtime uses: StationEvaluator, or MultiCameraEvaluator when the ride
    config lists several simulated cameras (simulator mode on the primary camera)."""
    ids = fusion_camera_ids(config, camera_id, mode)
    if len(ids) > 1:
        return MultiCameraEvaluator(config, ids, mode)
    from app.domain.evaluator import StationEvaluator

    return StationEvaluator(config, camera_id, mode)


__all__ = ["MultiCameraEvaluator", "create_evaluator", "fusion_camera_ids"]
