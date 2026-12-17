"""Live Camera Stream manager: JPEG snapshot and MJPEG stream with optional CV overlay.

Supports all 4 CleanBot S1 cameras (`front`, `left`, `right`, `floor`) without collapsing
lateral cameras into `front`.
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, AsyncGenerator, Callable

import cv2
import numpy as np

from mission._fallbacks import analyze_floor_frame, annotate_frame


VALID_CAMERAS: tuple[str, ...] = ("front", "left", "right", "floor")


def normalize_camera_role(camera: str | None) -> str:
    cam = str(camera or "front").strip().lower()
    return cam if cam in VALID_CAMERAS else "front"


class CameraStreamManager:
    """Thread-safe camera frame server for /api/v1/camera/latest.jpg and /api/v1/camera/stream."""

    def __init__(self, adapter_getter: Callable[[], Any]) -> None:
        self._adapter_getter = adapter_getter
        self._lock = threading.RLock()
        self._held_frames: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
        self._hold_s: float = 3.0
        self._overlay_cache: dict[str, tuple[float, np.ndarray]] = {}
        self._last_analysis_by_cam: dict[str, dict[str, Any]] = {}
        self._last_analysis: dict[str, Any] | None = None

    def get_last_analysis(self, camera: str | None = None) -> dict[str, Any] | None:
        """Return latest live CV analysis summary from camera stream (per-camera if available, else latest overall)."""
        with self._lock:
            if camera is not None:
                cam_role = normalize_camera_role(camera)
                entry = self._last_analysis_by_cam.get(cam_role)
                if entry is not None:
                    return dict(entry)
            return dict(self._last_analysis) if self._last_analysis is not None else None

    def update_frames(
        self,
        raw_rgb: np.ndarray,
        annotated_rgb: np.ndarray | None = None,
        camera: str = "front",
    ) -> None:
        cam_role = normalize_camera_role(camera)
        raw_copy = raw_rgb.copy()
        ann_copy = annotated_rgb.copy() if annotated_rgb is not None else raw_rgb.copy()
        with self._lock:
            self._held_frames[cam_role] = (time.monotonic(), raw_copy, ann_copy)

    def _get_held(self, overlay: bool, camera: str) -> np.ndarray | None:
        cam_role = normalize_camera_role(camera)
        with self._lock:
            entry = self._held_frames.get(cam_role)
            if entry is None:
                return None
            held_ts, raw_rgb, ann_rgb = entry
            if (time.monotonic() - held_ts) <= self._hold_s:
                chosen = ann_rgb if (overlay and ann_rgb is not None) else raw_rgb
                return chosen.copy()
        return None

    def get_frame_rgb(self, *, overlay: bool = True, camera: str = "front") -> np.ndarray:
        cam_role = normalize_camera_role(camera)
        held = self._get_held(overlay=overlay, camera=cam_role)
        if held is not None:
            return held

        adapter = self._adapter_getter()
        rgb: np.ndarray | None = None
        lighting = str(getattr(adapter, "get_lighting", lambda: "day")())
        site_id = str(getattr(adapter, "_site_id", "street_plaza"))

        capture_fn = getattr(adapter, "capture_frame", None)
        if callable(capture_fn):
            try:
                frame = capture_fn(camera_role=cam_role, lighting=lighting)
                img = getattr(frame, "image_rgb", None)
                if isinstance(img, np.ndarray) and img.ndim == 3 and img.size > 0:
                    rgb = img
                    site_id = str(getattr(frame, "site_id", site_id))
            except Exception:
                rgb = None

        if rgb is None:
            rgb = np.full((720, 1280, 3), (15, 23, 38), dtype=np.uint8)
            cv2.putText(
                rgb,
                f"CLEANBOT S1 CAMERA ({cam_role.upper()}) STANDBY",
                (310, 365),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (125, 242, 255),
                2,
                cv2.LINE_AA,
            )
            return rgb

        if not overlay:
            return rgb

        # Cache annotated frame briefly (~0.18s) per camera so MJPEG stays fast on CPU
        now = time.monotonic()
        with self._lock:
            cached = self._overlay_cache.get(cam_role)
            if cached is not None and (now - cached[0]) <= 0.18:
                return cached[1].copy()

        try:
            analysis = analyze_floor_frame(rgb, site_id=site_id, camera_role=cam_role, lighting=lighting)
            ann = annotate_frame(rgb, analysis)
            summary: dict[str, Any] = {
                "camera_role": cam_role,
                "site_id": site_id,
                "ts_mono": time.monotonic(),
                "last_cleanliness_score": round(float(analysis.get("cleanliness_score", 100.0)), 2),
                "sensor_occlusion_pct": round(float(analysis.get("sensor_occlusion_pct", 0.0)), 2),
                "processing_ms": round(float(analysis.get("processing_ms", 0.0)), 2),
                "active_detections": len(analysis.get("detections", [])),
                "engine": str(analysis.get("engine", "opencv_pixel_v1")),
                "recommended_action": str(analysis.get("recommended_action", "continue")),
                "sensor_fouled": bool(analysis.get("sensor_fouled", False)),
            }
            with self._lock:
                self._overlay_cache[cam_role] = (now, ann.copy())
                self._last_analysis_by_cam[cam_role] = summary
                self._last_analysis = summary
            return ann
        except Exception:
            return rgb

    def get_latest_jpeg(self, *, overlay: bool = True, camera: str = "front", quality: int = 84) -> bytes:
        cam_role = normalize_camera_role(camera)
        if not overlay:
            adapter = self._adapter_getter()
            live_jpeg_fn = getattr(adapter, "get_live_camera_jpeg", None)
            if callable(live_jpeg_fn):
                try:
                    jpeg = live_jpeg_fn(camera_role=cam_role)
                    if isinstance(jpeg, (bytes, bytearray)) and len(jpeg) > 0:
                        return bytes(jpeg)
                except Exception:
                    pass

        rgb = self.get_frame_rgb(overlay=overlay, camera=cam_role)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("Failed to encode JPEG camera frame")
        return enc.tobytes()

    async def mjpeg_generator(
        self,
        *,
        overlay: bool = True,
        camera: str = "front",
        fps: float | None = None,
        request: Any = None,
        max_frames: int | None = None,
    ) -> AsyncGenerator[bytes, None]:
        cam_role = normalize_camera_role(camera)
        target_fps = max(1.0, min(float(fps or 8.0), 20.0))
        sent = 0
        try:
            while max_frames is None or sent < max_frames:
                if request is not None and await request.is_disconnected():
                    break
                t0 = time.monotonic()
                jpeg = await asyncio.to_thread(self.get_latest_jpeg, overlay=overlay, camera=cam_role)
                if request is not None and await request.is_disconnected():
                    break
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"
                sent += 1
                if max_frames is not None and sent >= max_frames:
                    break
                sleep_s = max(0.01, (1.0 / target_fps) - (time.monotonic() - t0))
                await asyncio.sleep(sleep_s)
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            return
