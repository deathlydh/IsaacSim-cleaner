"""Live Camera Stream manager: JPEG snapshot and MJPEG stream with optional CV overlay."""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, AsyncGenerator, Callable

import cv2
import numpy as np

from mission._fallbacks import analyze_floor_frame, annotate_frame


class CameraStreamManager:
    """Thread-safe camera frame server for /api/v1/camera/latest.jpg and /api/v1/camera/stream."""

    def __init__(self, adapter_getter: Callable[[], Any]) -> None:
        self._adapter_getter = adapter_getter
        self._lock = threading.RLock()
        self._held_raw_rgb: np.ndarray | None = None
        self._held_ann_rgb: np.ndarray | None = None
        self._held_ts: float = 0.0
        self._hold_s: float = 3.0
        self._overlay_cache: dict[str, tuple[float, np.ndarray]] = {}

    def update_frames(
        self,
        raw_rgb: np.ndarray,
        annotated_rgb: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self._held_raw_rgb = raw_rgb.copy()
            self._held_ann_rgb = annotated_rgb.copy() if annotated_rgb is not None else raw_rgb.copy()
            self._held_ts = time.monotonic()

    def _get_held(self, overlay: bool, camera: str) -> np.ndarray | None:
        if camera != "front":
            return None
        with self._lock:
            if self._held_raw_rgb is None:
                return None
            if (time.monotonic() - self._held_ts) <= self._hold_s:
                chosen = self._held_ann_rgb if (overlay and self._held_ann_rgb is not None) else self._held_raw_rgb
                return chosen.copy()
        return None

    def get_frame_rgb(self, *, overlay: bool = True, camera: str = "front") -> np.ndarray:
        cam_role = "floor" if camera == "floor" else "front"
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

        # Cache annotated frame briefly (~0.18s) so MJPEG stays fast on CPU
        now = time.monotonic()
        with self._lock:
            cached = self._overlay_cache.get(cam_role)
            if cached is not None and (now - cached[0]) <= 0.18:
                return cached[1].copy()

        try:
            analysis = analyze_floor_frame(rgb, site_id=site_id, camera_role=cam_role, lighting=lighting)
            ann = annotate_frame(rgb, analysis)
            with self._lock:
                self._overlay_cache[cam_role] = (now, ann.copy())
            return ann
        except Exception:
            return rgb

    def get_latest_jpeg(self, *, overlay: bool = True, camera: str = "front", quality: int = 84) -> bytes:
        cam_role = "floor" if camera == "floor" else "front"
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
        target_fps = max(1.0, min(float(fps or 8.0), 20.0))
        sent = 0
        try:
            while max_frames is None or sent < max_frames:
                if request is not None and await request.is_disconnected():
                    break
                t0 = time.monotonic()
                jpeg = await asyncio.to_thread(self.get_latest_jpeg, overlay=overlay, camera=camera)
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
