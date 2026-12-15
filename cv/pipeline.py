"""Public pixel-only CV pipeline entrypoint for CleanBot S1 (Contract 2)."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from cv.annotator import annotate_frame
from cv.backends import DebrisDetectorBackend, OpenCVDebrisBackend
from cv.cleanliness_eval import (
    compare_before_after,
    compute_cleanliness_score,
    determine_recommended_action,
)

_DEFAULT_BACKEND = OpenCVDebrisBackend()


def analyze_floor_frame(
    image_rgb: np.ndarray,
    site_id: str = "street_plaza",
    camera_role: str = "front",
    lighting: str = "day",
    save_annotated_path: str | None = None,
    backend: DebrisDetectorBackend | None = None,
) -> dict[str, Any]:
    """Analyze a raw RGB uint8 camera frame using strictly pixel-only CV.

    Returns exact Contract 2 schema:
        ok, engine, processing_ms, cleanliness_score, is_clean,
        sensor_occlusion_pct, sensor_fouled, recommended_action,
        detections, frame_quality, annotated_path.
    """
    t0 = time.perf_counter()
    active_backend = backend if backend is not None else _DEFAULT_BACKEND

    raw = active_backend.detect(
        image_rgb,
        site_id=site_id,
        camera_role=camera_role,
        lighting=lighting,
    )

    detections = list(raw["detections"])
    sensor_occlusion_pct = float(raw["sensor_occlusion_pct"])
    sensor_fouled = bool(raw["sensor_fouled"])
    frame_quality = dict(raw["frame_quality"])
    engine = str(raw["engine"])

    cleanliness_score, is_clean = compute_cleanliness_score(
        detections=detections,
        site_id=site_id,
        sensor_occlusion_pct=sensor_occlusion_pct,
    )
    recommended_action = determine_recommended_action(
        detections=detections,
        sensor_fouled=sensor_fouled,
        site_id=site_id,
    )

    processing_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result: dict[str, Any] = {
        "ok": True,
        "engine": engine,
        "processing_ms": processing_ms,
        "cleanliness_score": cleanliness_score,
        "is_clean": is_clean,
        "sensor_occlusion_pct": sensor_occlusion_pct,
        "sensor_fouled": sensor_fouled,
        "recommended_action": recommended_action,
        "detections": detections,
        "frame_quality": frame_quality,
        "annotated_path": None,
    }

    if save_annotated_path:
        out_path = Path(save_annotated_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated_rgb = annotate_frame(image_rgb, result)
        Image.fromarray(annotated_rgb, mode="RGB").save(out_path)
        result["annotated_path"] = str(out_path)

    return result


__all__ = [
    "analyze_floor_frame",
    "compare_before_after",
]
