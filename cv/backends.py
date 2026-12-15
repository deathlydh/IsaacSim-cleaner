"""Pluggable detector backends for CleanBot S1 CV pipeline (OpenCV CPU default + ONNX/YOLO slot)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cv.debris_detector import (
    AVOID_CONTACT_CLASSES,
    CLASS_LABELS_RU,
    assess_frame_quality,
    detect_debris_and_snow,
    estimate_sensor_occlusion,
)


class DebrisDetectorBackend(ABC):
    """Abstract interface for pixel-only floor/snow detection engines."""

    name: str = "abstract_backend"

    @abstractmethod
    def detect(
        self,
        image_rgb: np.ndarray,
        site_id: str = "street_plaza",
        camera_role: str = "front",
        lighting: str = "day",
    ) -> dict[str, Any]:
        """Run detection & lens-occlusion analysis on a raw RGB uint8 frame."""


class OpenCVDebrisBackend(DebrisDetectorBackend):
    """Default CPU pixel-only OpenCV detector (~10-35 ms per 720p frame)."""

    name: str = "opencv_pixel_v1"

    def detect(
        self,
        image_rgb: np.ndarray,
        site_id: str = "street_plaza",
        camera_role: str = "front",
        lighting: str = "day",
    ) -> dict[str, Any]:
        frame_quality = assess_frame_quality(image_rgb, lighting=lighting)
        occ_pct, sensor_fouled, occ_mask = estimate_sensor_occlusion(image_rgb, lighting=lighting)
        detections = detect_debris_and_snow(
            image_rgb,
            site_id=site_id,
            camera_role=camera_role,
            lighting=lighting,
            occlusion_mask=occ_mask,
        )
        return {
            "engine": self.name,
            "detections": detections,
            "sensor_occlusion_pct": occ_pct,
            "sensor_fouled": sensor_fouled,
            "frame_quality": frame_quality,
        }


class OnnxYoloDebrisBackend(DebrisDetectorBackend):
    """Drop-in ONNX/YOLO inference backend with automatic OpenCV fallback when weights are absent."""

    name: str = "onnx_yolo_v1"
    CLASS_NAMES: tuple[str, ...] = (
        "dry_snow",
        "wet_snow",
        "ice_patch",
        "dry_trash",
        "wet_hazard",
        "large_obstacle",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
        fallback_to_opencv: bool = True,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.fallback_to_opencv = bool(fallback_to_opencv)
        self._session: Any = None
        self._fallback_backend = OpenCVDebrisBackend()

    def is_available(self) -> bool:
        """Return True iff onnxruntime is installed and model_path points to an existing .onnx file."""
        if self.model_path is None or not self.model_path.is_file():
            return False
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def load_model(self) -> bool:
        """Lazily initialize onnxruntime.InferenceSession if weights and runtime are available."""
        if self._session is not None:
            return True
        if not self.is_available():
            return False
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        return True

    def preprocess(self, image_rgb: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Letterbox-resize RGB image to NCHW float32 [0, 1] tensor for YOLO ONNX models."""
        h, w = image_rgb.shape[:2]
        in_w, in_h = self.input_size
        scale = min(in_w / float(w), in_h / float(h))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_x = (in_w - new_w) // 2
        pad_y = (in_h - new_h) // 2
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        tensor = canvas.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # (1, 3, H, W)
        return tensor, scale, (pad_x, pad_y)

    def postprocess(
        self,
        raw_output: np.ndarray,
        scale: float,
        pad_xy: tuple[int, int],
        orig_shape: tuple[int, int],
    ) -> list[dict[str, Any]]:
        """Decode YOLOv8-style (1, 4+C, N) or (1, N, 4+C) predictions with OpenCV NMS."""
        arr = np.asarray(raw_output, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            return []
        expected_cols = 4 + len(self.CLASS_NAMES)
        if arr.shape[0] == expected_cols and arr.shape[1] != expected_cols:
            arr = arr.T
        if arr.shape[1] < expected_cols:
            return []

        orig_h, orig_w = orig_shape
        pad_x, pad_y = pad_xy
        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        class_ids: list[int] = []

        for row in arr:
            cls_scores = row[4 : 4 + len(self.CLASS_NAMES)]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < self.conf_threshold:
                continue
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = (cx - bw * 0.5 - pad_x) / scale
            y1 = (cy - bh * 0.5 - pad_y) / scale
            boxes_xywh.append([x1, y1, bw / scale, bh / scale])
            scores.append(conf)
            class_ids.append(cls_id)

        if not boxes_xywh:
            return []

        keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_threshold, self.iou_threshold)
        indices = keep.flatten().tolist() if len(keep) > 0 else []

        detections: list[dict[str, Any]] = []
        frame_area = float(max(1, orig_w * orig_h))
        for idx in indices:
            bx, by, bw, bh = boxes_xywh[idx]
            x1 = max(0, min(orig_w - 1, int(round(bx))))
            y1 = max(0, min(orig_h - 1, int(round(by))))
            x2 = max(x1 + 1, min(orig_w, int(round(bx + bw))))
            y2 = max(y1 + 1, min(orig_h, int(round(by + bh))))
            kind = self.CLASS_NAMES[class_ids[idx]]
            area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
            detections.append(
                {
                    "kind": kind,
                    "label_ru": CLASS_LABELS_RU[kind],
                    "confidence": round(float(scores[idx]), 3),
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(float(area_ratio), 5),
                    "ground_offset_m": [2.0, 0.0],
                    "avoid_contact": bool(kind in AVOID_CONTACT_CLASSES),
                }
            )
        return detections

    def detect(
        self,
        image_rgb: np.ndarray,
        site_id: str = "street_plaza",
        camera_role: str = "front",
        lighting: str = "day",
    ) -> dict[str, Any]:
        if self.load_model() and self._session is not None:
            frame_quality = assess_frame_quality(image_rgb, lighting=lighting)
            occ_pct, sensor_fouled, _ = estimate_sensor_occlusion(image_rgb, lighting=lighting)
            tensor, scale, pad_xy = self.preprocess(image_rgb)
            input_name = self._session.get_inputs()[0].name
            outputs = self._session.run(None, {input_name: tensor})
            detections = self.postprocess(outputs[0], scale, pad_xy, image_rgb.shape[:2])
            return {
                "engine": self.name,
                "detections": detections,
                "sensor_occlusion_pct": occ_pct,
                "sensor_fouled": sensor_fouled,
                "frame_quality": frame_quality,
            }

        if not self.fallback_to_opencv:
            raise RuntimeError(
                f"ONNX model unavailable (model_path={self.model_path}) and fallback_to_opencv=False"
            )

        res = self._fallback_backend.detect(
            image_rgb,
            site_id=site_id,
            camera_role=camera_role,
            lighting=lighting,
        )
        res["engine"] = "onnx_yolo_fallback_opencv"
        return res
