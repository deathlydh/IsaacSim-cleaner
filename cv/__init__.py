"""Independent pixel-only CV package for CleanBot S1 (zero simulator/truth dependencies)."""
from __future__ import annotations

from cv.annotator import annotate_frame
from cv.backends import DebrisDetectorBackend, OnnxYoloDebrisBackend, OpenCVDebrisBackend
from cv.cleanliness_eval import compare_before_after
from cv.pipeline import analyze_floor_frame

__all__ = [
    "DebrisDetectorBackend",
    "OnnxYoloDebrisBackend",
    "OpenCVDebrisBackend",
    "analyze_floor_frame",
    "annotate_frame",
    "compare_before_after",
]
