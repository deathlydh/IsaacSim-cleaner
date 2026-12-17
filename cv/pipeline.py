"""Public pixel-only CV pipeline entrypoint for CleanBot S1 (Contract 2)."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from cv.annotator import annotate_frame
from cv.backends import DebrisDetectorBackend, OnnxYoloDebrisBackend, OpenCVDebrisBackend
from cv.cleanliness_eval import (
    compare_before_after,
    compute_cleanliness_score,
    determine_recommended_action,
)


def create_default_backend(model_path: str | Path | None = None) -> DebrisDetectorBackend:
    """Create default CV backend: OnnxYoloDebrisBackend when weights + onnxruntime exist, else OpenCV."""
    onnx_candidate = OnnxYoloDebrisBackend(model_path=model_path, fallback_to_opencv=True)
    if onnx_candidate.is_available() and onnx_candidate.load_model():
        return onnx_candidate
    return OpenCVDebrisBackend()


_DEFAULT_BACKEND: DebrisDetectorBackend = create_default_backend()


def get_active_cv_backend_name(backend: DebrisDetectorBackend | None = None) -> str:
    """Return active CV backend identifier ('onnx_yolo' or 'opencv_pixel_v1')."""
    target = backend if backend is not None else _DEFAULT_BACKEND
    if isinstance(target, OnnxYoloDebrisBackend):
        if target._session is not None or target.is_available():
            return target.name
        return OpenCVDebrisBackend.name
    return str(getattr(target, "name", OpenCVDebrisBackend.name))


def analyze_floor_frame(
    image_rgb: np.ndarray,
    site_id: str = "street_plaza",
    camera_role: str = "front",
    lighting: str = "day",
    save_annotated_path: str | None = None,
    backend: DebrisDetectorBackend | None = None,
) -> dict[str, Any]:
    """Analyze a raw RGB uint8 camera frame using strictly pixel-only CV.

    Returns exact Contract 2 schema (11 top-level keys):
        ok, engine, processing_ms, cleanliness_score, is_clean,
        sensor_occlusion_pct, sensor_fouled, recommended_action,
        detections, frame_quality, annotated_path.

    Stage 6 backend metadata (backend_name, cv_backend_active, inference_ms)
    is embedded inside frame_quality while engine reflects the active backend.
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
    backend_name = str(raw.get("backend_name", engine))
    cv_backend_active = str(raw.get("cv_backend_active", backend_name))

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
    inference_ms = round(float(raw.get("inference_ms", processing_ms)), 2)

    frame_quality["backend_name"] = backend_name
    frame_quality["cv_backend_active"] = cv_backend_active
    frame_quality["inference_ms"] = inference_ms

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
    "create_default_backend",
    "get_active_cv_backend_name",
]
