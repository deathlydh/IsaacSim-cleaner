"""Pluggable detector backends for CleanBot S1 CV pipeline (OpenCV CPU default + ONNX YOLO)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from cv.debris_detector import (
    AVOID_CONTACT_CLASSES,
    CLASS_LABELS_RU,
    _project_pixel_to_ground_offset,
    assess_frame_quality,
    detect_debris_and_snow,
    estimate_sensor_occlusion,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ONNX_MODEL_CANDIDATES: tuple[str, ...] = (
    "assets/models/yolov8n.onnx",
    "assets/models/yolo11n.onnx",
    "assets/models/cleanbot_yolo.onnx",
)

# Selective mapping from 80-class detection IDs into CleanBot S1 operational categories:
# class_id -> (source_name, cleanbot_kind, semantic_category, label_ru_override)
_COCO_TO_CLEANBOT: dict[int, tuple[str, str, str, str | None]] = {
    # Pedestrians
    0: ("person", "large_obstacle", "person", "Пешеход (ONNX)"),
    # Vehicles, street fixtures, bulky obstacles, and animals -> avoid_contact obstacle
    1: ("bicycle", "large_obstacle", "cone_obstacle", None),
    2: ("car", "large_obstacle", "cone_obstacle", None),
    3: ("motorcycle", "large_obstacle", "cone_obstacle", None),
    5: ("bus", "large_obstacle", "cone_obstacle", None),
    7: ("truck", "large_obstacle", "cone_obstacle", None),
    9: ("traffic light", "large_obstacle", "cone_obstacle", None),
    10: ("fire hydrant", "large_obstacle", "cone_obstacle", None),
    11: ("stop sign", "large_obstacle", "cone_obstacle", None),
    12: ("parking meter", "large_obstacle", "cone_obstacle", None),
    13: ("bench", "large_obstacle", "cone_obstacle", None),
    15: ("cat", "large_obstacle", "cone_obstacle", None),
    16: ("dog", "large_obstacle", "cone_obstacle", None),
    24: ("backpack", "large_obstacle", "cone_obstacle", None),
    28: ("suitcase", "large_obstacle", "cone_obstacle", None),
    56: ("chair", "large_obstacle", "cone_obstacle", None),
    57: ("couch", "large_obstacle", "cone_obstacle", None),
    58: ("potted plant", "large_obstacle", "cone_obstacle", None),
    60: ("dining table", "large_obstacle", "cone_obstacle", None),
    # Small litter / debris -> dry_trash
    25: ("umbrella", "dry_trash", "debris", None),
    26: ("handbag", "dry_trash", "debris", None),
    29: ("frisbee", "dry_trash", "debris", None),
    32: ("sports ball", "dry_trash", "debris", None),
    39: ("bottle", "dry_trash", "debris", None),
    40: ("wine glass", "dry_trash", "debris", None),
    41: ("cup", "dry_trash", "debris", None),
    42: ("fork", "dry_trash", "debris", None),
    43: ("knife", "dry_trash", "debris", None),
    44: ("spoon", "dry_trash", "debris", None),
    45: ("bowl", "dry_trash", "debris", None),
    46: ("banana", "dry_trash", "debris", None),
    47: ("apple", "dry_trash", "debris", None),
    48: ("sandwich", "dry_trash", "debris", None),
    49: ("orange", "dry_trash", "debris", None),
    73: ("book", "dry_trash", "debris", None),
}

_CLEANBOT_SEMANTIC_CATEGORIES: dict[str, str] = {
    "dry_snow": "snow",
    "wet_snow": "snow",
    "ice_patch": "ice",
    "dry_trash": "debris",
    "wet_hazard": "wet_hazard",
    "large_obstacle": "cone_obstacle",
}


def discover_onnx_model_path(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve an ONNX model path from explicit arg, env var, or standard local model slots."""
    if explicit_path is not None:
        text = str(explicit_path).strip()
        return Path(text) if text else None

    env_path = os.environ.get("CLEANBOT_CV_ONNX_MODEL", "").strip()
    if env_path:
        return Path(env_path)

    for rel_path in DEFAULT_ONNX_MODEL_CANDIDATES:
        repo_candidate = _REPO_ROOT / rel_path
        if repo_candidate.is_file():
            return repo_candidate
        cwd_candidate = Path(rel_path)
        if cwd_candidate.is_file():
            return cwd_candidate
    return None


def _nms_xywh(
    boxes_xywh: list[list[float]],
    scores: list[float],
    conf_threshold: float,
    iou_threshold: float,
) -> list[int]:
    """Run OpenCV NMS with clean index normalization across OpenCV builds."""
    if not boxes_xywh:
        return []
    keep = cv2.dnn.NMSBoxes(
        boxes_xywh,
        scores,
        float(conf_threshold),
        float(iou_threshold),
    )
    if keep is None or len(keep) == 0:
        return []
    return [int(idx) for idx in np.asarray(keep).reshape(-1).tolist()]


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
        t0 = time.perf_counter()
        frame_quality = assess_frame_quality(image_rgb, lighting=lighting)
        occ_pct, sensor_fouled, occ_mask = estimate_sensor_occlusion(image_rgb, lighting=lighting)
        detections = detect_debris_and_snow(
            image_rgb,
            site_id=site_id,
            camera_role=camera_role,
            lighting=lighting,
            occlusion_mask=occ_mask,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "engine": self.name,
            "backend_name": self.name,
            "cv_backend_active": self.name,
            "inference_ms": inference_ms,
            "detections": detections,
            "sensor_occlusion_pct": occ_pct,
            "sensor_fouled": sensor_fouled,
            "frame_quality": frame_quality,
        }


class OnnxYoloDebrisBackend(DebrisDetectorBackend):
    """Production ONNX/YOLO inference backend (YOLOv8n/YOLO11n + 6-class CleanBot) with silent OpenCV fallback."""

    name: str = "onnx_yolo"
    CLASS_NAMES: tuple[str, ...] = (
        "dry_snow",
        "wet_snow",
        "ice_patch",
        "dry_trash",
        "wet_hazard",
        "large_obstacle",
    )
    COCO_CLASS_COUNT: int = 80

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
        fallback_to_opencv: bool = True,
        class_schema: str = "auto",
    ) -> None:
        self._explicit_model_path: Path | None = Path(model_path) if model_path is not None else None
        self.model_path: Path | None = discover_onnx_model_path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.fallback_to_opencv = bool(fallback_to_opencv)
        self.class_schema = str(class_schema)
        self._session: Any = None
        self._fallback_backend = OpenCVDebrisBackend()

    def resolve_model_path(self) -> Path | None:
        """Return currently resolved model path, re-checking auto-discovery when no explicit path was set."""
        if self._explicit_model_path is not None:
            self.model_path = self._explicit_model_path
        elif self.model_path is None or not self.model_path.is_file():
            self.model_path = discover_onnx_model_path(None)
        return self.model_path

    def is_available(self) -> bool:
        """Return True iff onnxruntime is installed and resolved model_path points to an existing .onnx file."""
        resolved = self.resolve_model_path()
        if resolved is None or not resolved.is_file():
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
        try:
            import onnxruntime as ort

            available_providers = ort.get_available_providers()
            providers = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in available_providers
            ] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(
                str(self.model_path),
                providers=providers,
            )
            return True
        except Exception:
            self._session = None
            return False

    def preprocess(self, image_rgb: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Letterbox-resize RGB image to NCHW float32 [0, 1] tensor for YOLO ONNX models."""
        arr = np.asarray(image_rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        h, w = arr.shape[:2]
        in_w, in_h = self.input_size
        scale = min(in_w / float(w), in_h / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_x = (in_w - new_w) // 2
        pad_y = (in_h - new_h) // 2
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        tensor = canvas.astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(np.transpose(tensor, (2, 0, 1))[None, ...])
        return tensor, float(scale), (int(pad_x), int(pad_y))

    def _map_class_metadata(
        self,
        cls_id: int,
        schema: str,
    ) -> dict[str, Any] | None:
        if schema == "cleanbot":
            if not (0 <= cls_id < len(self.CLASS_NAMES)):
                return None
            kind = self.CLASS_NAMES[cls_id]
            return {
                "kind": kind,
                "label_ru": CLASS_LABELS_RU[kind],
                "avoid_contact": bool(kind in AVOID_CONTACT_CLASSES),
                "semantic_category": _CLEANBOT_SEMANTIC_CATEGORIES.get(kind, kind),
                "source_class": kind,
            }

        mapped = _COCO_TO_CLEANBOT.get(cls_id)
        if mapped is None:
            return None
        coco_name, kind, semantic_category, label_override = mapped
        return {
            "kind": kind,
            "label_ru": label_override or CLASS_LABELS_RU[kind],
            "avoid_contact": bool(kind in AVOID_CONTACT_CLASSES),
            "semantic_category": semantic_category,
            "coco_class": coco_name,
            "source_class": coco_name,
        }

    def postprocess(
        self,
        raw_output: np.ndarray,
        scale: float,
        pad_xy: tuple[int, int],
        orig_shape: tuple[int, int],
        camera_role: str = "front",
    ) -> list[dict[str, Any]]:
        """Decode YOLOv8/YOLO11 COCO (1, 84, N), end-to-end (1, N, 6), or 6-class CleanBot (1, 10, N) outputs."""
        arr = np.asarray(raw_output, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.size == 0:
            return []

        orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
        pad_x, pad_y = float(pad_xy[0]), float(pad_xy[1])
        eff_scale = max(1e-6, float(scale))

        custom_cols = 4 + len(self.CLASS_NAMES)  # 10
        coco_cols = 4 + self.COCO_CLASS_COUNT  # 84

        mode: str | None = None
        rows: np.ndarray = arr

        # 1. End-to-end NMS exported YOLO: (N, 6) -> [x1, y1, x2, y2, conf, class_id]
        if arr.shape[1] == 6:
            mode = "e2e"
            rows = arr
        elif arr.shape[0] == 6 and arr.shape[1] not in (custom_cols, coco_cols):
            mode = "e2e"
            rows = arr.T
        # 2. Standard YOLOv8 / YOLO11 COCO 80-class: (84, N) or (N, 84)
        elif arr.shape[0] == coco_cols and arr.shape[1] != coco_cols:
            mode = "coco"
            rows = arr.T
        elif arr.shape[1] == coco_cols:
            mode = "coco"
            rows = arr
        # 3. Custom CleanBot 6-class: (10, N) or (N, 10)
        elif arr.shape[0] == custom_cols and arr.shape[1] != custom_cols:
            mode = "cleanbot"
            rows = arr.T
        elif arr.shape[1] == custom_cols:
            mode = "cleanbot"
            rows = arr
        else:
            return []

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        metas: list[dict[str, Any]] = []

        if mode == "e2e":
            schema = "cleanbot" if self.class_schema == "cleanbot" else "coco"
            for row in rows:
                conf = float(row[4])
                if conf < self.conf_threshold:
                    continue
                cls_id = int(round(float(row[5])))
                meta = self._map_class_metadata(cls_id, schema)
                if meta is None:
                    continue
                x1 = (float(row[0]) - pad_x) / eff_scale
                y1 = (float(row[1]) - pad_y) / eff_scale
                x2 = (float(row[2]) - pad_x) / eff_scale
                y2 = (float(row[3]) - pad_y) / eff_scale
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    continue
                boxes_xywh.append([x1, y1, bw, bh])
                scores.append(conf)
                metas.append(meta)
        else:
            num_classes = self.COCO_CLASS_COUNT if mode == "coco" else len(self.CLASS_NAMES)
            schema = mode
            cls_matrix = rows[:, 4 : 4 + num_classes]
            cls_ids = np.argmax(cls_matrix, axis=1)
            confs = cls_matrix[np.arange(rows.shape[0]), cls_ids]
            valid_indices = np.flatnonzero(confs >= self.conf_threshold)

            for i in valid_indices.tolist():
                cls_id = int(cls_ids[i])
                meta = self._map_class_metadata(cls_id, schema)
                if meta is None:
                    continue
                cx = float(rows[i, 0])
                cy = float(rows[i, 1])
                bw_in = float(rows[i, 2])
                bh_in = float(rows[i, 3])
                if bw_in <= 1.0 or bh_in <= 1.0:
                    continue
                x1 = (cx - bw_in * 0.5 - pad_x) / eff_scale
                y1 = (cy - bh_in * 0.5 - pad_y) / eff_scale
                boxes_xywh.append([x1, y1, bw_in / eff_scale, bh_in / eff_scale])
                scores.append(float(confs[i]))
                metas.append(meta)

        if not boxes_xywh:
            return []

        keep_indices = _nms_xywh(boxes_xywh, scores, self.conf_threshold, self.iou_threshold)
        detections: list[dict[str, Any]] = []
        frame_area = float(max(1, orig_w * orig_h))

        for idx in keep_indices:
            bx, by, bw, bh = boxes_xywh[idx]
            x1 = max(0, min(orig_w - 1, int(round(bx))))
            y1 = max(0, min(orig_h - 1, int(round(by))))
            x2 = max(x1 + 1, min(orig_w, int(round(bx + bw))))
            y2 = max(y1 + 1, min(orig_h, int(round(by + bh))))
            area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
            offset_m = _project_pixel_to_ground_offset(
                0.5 * (x1 + x2),
                float(y2),
                orig_w,
                orig_h,
                camera_role,
            )
            meta = metas[idx]
            det: dict[str, Any] = {
                "kind": meta["kind"],
                "label_ru": meta["label_ru"],
                "confidence": round(float(scores[idx]), 3),
                "bbox": [x1, y1, x2, y2],
                "area_ratio": round(float(area_ratio), 5),
                "ground_offset_m": offset_m,
                "avoid_contact": bool(meta["avoid_contact"]),
                "semantic_category": meta["semantic_category"],
                "source_class": meta["source_class"],
            }
            if "coco_class" in meta:
                det["coco_class"] = meta["coco_class"]
            detections.append(det)

        detections.sort(key=lambda d: (d["confidence"], d["area_ratio"]), reverse=True)
        return detections

    def detect(
        self,
        image_rgb: np.ndarray,
        site_id: str = "street_plaza",
        camera_role: str = "front",
        lighting: str = "day",
    ) -> dict[str, Any]:
        if self.load_model() and self._session is not None:
            t0 = time.perf_counter()
            frame_quality = assess_frame_quality(image_rgb, lighting=lighting)
            occ_pct, sensor_fouled, _ = estimate_sensor_occlusion(image_rgb, lighting=lighting)
            tensor, scale, pad_xy = self.preprocess(image_rgb)
            input_name = self._session.get_inputs()[0].name
            outputs = self._session.run(None, {input_name: tensor})
            detections = self.postprocess(
                outputs[0],
                scale,
                pad_xy,
                image_rgb.shape[:2],
                camera_role=camera_role,
            )
            inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "engine": self.name,
                "backend_name": self.name,
                "cv_backend_active": self.name,
                "inference_ms": inference_ms,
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
        res["engine"] = OpenCVDebrisBackend.name
        res["backend_name"] = OpenCVDebrisBackend.name
        res["cv_backend_active"] = OpenCVDebrisBackend.name
        return res
