"""ClearToDispatch computer-vision pipeline (video mode).

Everything produced here is labelled MODEL_INFERENCE. Components that have no
trained model (restraint, belt, gates, train alignment, operator gesture) report
UNKNOWN / NOT_VISIBLE honestly instead of guessing. See docs/CV_PIPELINE.md.
"""

from .status import vision_status

__all__ = ["vision_status", "VideoSource"]


def __getattr__(name: str):  # lazy: importing app.vision must not open cameras or load models
    if name == "VideoSource":
        from .pipeline import VideoSource

        return VideoSource
    raise AttributeError(name)
