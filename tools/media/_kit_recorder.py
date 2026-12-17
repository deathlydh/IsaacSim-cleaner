"""Lightweight, non-destructive Isaac Sim 6.1 live viewport recorder for showcase media.

Runs inside a live Kit session via `isaacsim_send.py`.
Strictly follows NVIDIA Isaac Sim 6.1 safety rules:
  - NEVER pauses the viewport or timeline.
  - NEVER closes, modifies, or recreates camera RenderProducts.
  - Captures read-only LdrColor frames via `capture_viewport_to_buffer` and encodes JPEG
    on a background Python worker thread so Kit physics/RTX remain responsive.
"""
import ctypes
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import omni.kit.app
import omni.kit.viewport.utility as vpu
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

_SYS_ATTR = "_cleanbot_showcase_recorder"
_ANNOT_ATTR = "_cleanbot_showcase_vp_annot"


def _make_lookat_matrix(eye: tuple[float, float, float], target: tuple[float, float, float]) -> Gf.Matrix4d:
    e = Gf.Vec3d(float(eye[0]), float(eye[1]), float(eye[2]))
    t = Gf.Vec3d(float(target[0]), float(target[1]), float(target[2]))
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    view = Gf.Matrix4d().SetLookAt(e, t, up)
    return view.GetInverse()


class LiveViewportRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recording = False
        self._in_flight = False
        self._in_flight_since = 0.0
        self._active_cap = None
        self._out_dir: Path | None = None
        self._target_fps = 15.0
        self._max_frames = 360
        self._frame_idx = 0
        self._start_ts = 0.0
        self._last_cap_ts = 0.0
        self._jpeg_quality = 93

        self._q: queue.Queue[tuple[int, np.ndarray, float] | None] = queue.Queue(maxsize=48)
        self._writer_thread: threading.Thread | None = None
        self._update_sub = None
        self._stage_closing_sub = None
        self._timestamps: list[float] = []

        # Optional smooth camera tracking
        self._cam_path = "/World/Review/Overview"
        self._saved_cams: dict[str, tuple[Any, Any]] = {}
        self._track_enabled = False
        self._track_offset = np.array([3.4, -2.8, 1.8], dtype=np.float64)
        self._track_look_offset = np.array([0.35, 0.0, 0.42], dtype=np.float64)
        self._track_smoothing = 0.16
        self._track_eye_curr: np.ndarray | None = None
        self._track_tgt_curr: np.ndarray | None = None
        self._track_orbit_dps = 0.0
        self._track_start_ts = 0.0
        self._ensure_stage_closing_hook()

    def _ensure_stage_closing_hook(self) -> None:
        if self._stage_closing_sub is not None:
            return
        try:
            ctx = omni.usd.get_context()
            stream = ctx.get_stage_event_stream()

            def _on_stage_evt(evt: Any) -> None:
                if evt.type == int(omni.usd.StageEventType.CLOSING):
                    self.stop_recording()
                    # Clear cached annotator reference strictly on stage close (never destroy RP mid-session)
                    setattr(sys, _ANNOT_ATTR, None)

            self._stage_closing_sub = stream.create_subscription_to_pop(_on_stage_evt, name="cleanbot_showcase_stage_close")
        except Exception:
            pass

    def _get_vp_annotator(self) -> Any | None:
        vp = vpu.get_active_viewport()
        if vp is None:
            return None
        rp = str(getattr(vp, "render_product_path", "") or "")
        if not rp:
            return None
        cached = getattr(sys, _ANNOT_ATTR, None)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == rp and cached[1] is not None:
            return cached[1]
        try:
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach([rp])
            setattr(sys, _ANNOT_ATTR, (rp, annot))
            return annot
        except Exception:
            return None

    def _get_stage(self) -> Any:
        return omni.usd.get_context().get_stage()

    def _save_camera_default(self, cam_path: str) -> None:
        if cam_path in self._saved_cams:
            return
        stage = self._get_stage()
        if stage is None:
            return
        prim = stage.GetPrimAtPath(cam_path)
        if not prim or not prim.IsValid():
            return
        xf = UsdGeom.Xformable(prim)
        mat = None
        for op in xf.GetOrderedXformOps():
            if op.GetOpName() == "xformOp:transform":
                mat = op.Get()
                break
        fl_attr = prim.GetAttribute("focalLength")
        fl = fl_attr.Get() if fl_attr else None
        self._saved_cams[cam_path] = (mat, fl)

    def set_camera_lookat(
        self,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        *,
        focal_length: float | None = None,
        cam_path: str = "/World/Review/Overview",
    ) -> bool:
        self._track_enabled = False
        self._cam_path = str(cam_path)
        stage = self._get_stage()
        if stage is None:
            return False
        prim = stage.GetPrimAtPath(self._cam_path)
        if not prim or not prim.IsValid():
            return False
        self._save_camera_default(self._cam_path)

        vp = vpu.get_active_viewport()
        if vp is not None and str(vp.camera_path) != self._cam_path:
            vp.camera_path = self._cam_path

        session = stage.GetSessionLayer() or stage.GetRootLayer()
        with Usd.EditContext(stage, session):
            xf = UsdGeom.Xformable(prim)
            mat = _make_lookat_matrix(eye, target)
            op = None
            for existing in xf.GetOrderedXformOps():
                if existing.GetOpName() == "xformOp:transform":
                    op = existing
                    break
            if op is None:
                op = xf.AddTransformOp()
            op.Set(mat)
            if focal_length is not None:
                prim.CreateAttribute("focalLength", Sdf.ValueTypeNames.Float).Set(float(focal_length))
            prim.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(5.0)
            prim.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(100.0)
            prim.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float).Set(0.02)
        return True

    def enable_robot_tracking(
        self,
        *,
        offset_world: tuple[float, float, float] = (3.4, -2.8, 1.85),
        look_offset: tuple[float, float, float] = (0.35, 0.0, 0.42),
        focal_length: float = 24.0,
        smoothing: float = 0.16,
        orbit_deg_per_sec: float = 0.0,
        cam_path: str = "/World/Review/Overview",
    ) -> bool:
        self._cam_path = str(cam_path)
        self._save_camera_default(self._cam_path)
        self._track_offset = np.array([float(v) for v in offset_world], dtype=np.float64)
        self._track_look_offset = np.array([float(v) for v in look_offset], dtype=np.float64)
        self._track_smoothing = max(0.03, min(1.0, float(smoothing)))
        self._track_orbit_dps = float(orbit_deg_per_sec)
        self._track_start_ts = time.monotonic()
        self._track_eye_curr = None
        self._track_tgt_curr = None

        stage = self._get_stage()
        if stage is not None:
            prim = stage.GetPrimAtPath(self._cam_path)
            if prim and prim.IsValid():
                session = stage.GetSessionLayer() or stage.GetRootLayer()
                with Usd.EditContext(stage, session):
                    prim.CreateAttribute("focalLength", Sdf.ValueTypeNames.Float).Set(float(focal_length))
                    prim.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(5.0)
                    prim.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(100.0)
                    prim.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float).Set(0.02)
        vp = vpu.get_active_viewport()
        if vp is not None and str(vp.camera_path) != self._cam_path:
            vp.camera_path = self._cam_path

        self._track_enabled = True
        self._update_tracking_once(snap=True)
        return True

    def disable_robot_tracking(self) -> None:
        self._track_enabled = False

    def restore_camera(self, cam_path: str = "/World/Review/Overview") -> bool:
        self._track_enabled = False
        saved = self._saved_cams.pop(cam_path, None)
        if saved is None:
            return False
        mat, fl = saved
        stage = self._get_stage()
        if stage is None:
            return False
        prim = stage.GetPrimAtPath(cam_path)
        if not prim or not prim.IsValid():
            return False
        session = stage.GetSessionLayer() or stage.GetRootLayer()
        with Usd.EditContext(stage, session):
            if mat is not None:
                xf = UsdGeom.Xformable(prim)
                for op in xf.GetOrderedXformOps():
                    if op.GetOpName() == "xformOp:transform":
                        op.Set(mat)
                        break
            if fl is not None:
                prim.CreateAttribute("focalLength", Sdf.ValueTypeNames.Float).Set(float(fl))
        return True

    def _get_robot_pos(self) -> np.ndarray | None:
        ctrl = getattr(sys, "_cleanbot_live_controller", None)
        if ctrl is not None and hasattr(ctrl, "pose"):
            try:
                p = ctrl.pose
                return np.array([float(p[0]), float(p[1]), 0.0], dtype=np.float64)
            except Exception:
                pass
        stage = self._get_stage()
        if stage is None:
            return None
        prim = stage.GetPrimAtPath("/World/Robot")
        if not prim or not prim.IsValid():
            return None
        m = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        t = m.ExtractTranslation()
        return np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float64)

    def _update_tracking_once(self, *, snap: bool = False) -> None:
        if not self._track_enabled:
            return
        rpos = self._get_robot_pos()
        if rpos is None:
            return
        off = self._track_offset.copy()
        if abs(self._track_orbit_dps) > 1e-4:
            ang = np.deg2rad(self._track_orbit_dps * (time.monotonic() - self._track_start_ts))
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            ox, oy = float(off[0]), float(off[1])
            off[0] = ox * ca - oy * sa
            off[1] = ox * sa + oy * ca
        desired_eye = rpos + off
        desired_tgt = rpos + self._track_look_offset
        if snap or self._track_eye_curr is None or self._track_tgt_curr is None:
            self._track_eye_curr = desired_eye
            self._track_tgt_curr = desired_tgt
        else:
            a = self._track_smoothing
            self._track_eye_curr = (1.0 - a) * self._track_eye_curr + a * desired_eye
            self._track_tgt_curr = (1.0 - a) * self._track_tgt_curr + a * desired_tgt

        stage = self._get_stage()
        if stage is None:
            return
        prim = stage.GetPrimAtPath(self._cam_path)
        if not prim or not prim.IsValid():
            return
        session = stage.GetSessionLayer() or stage.GetRootLayer()
        with Usd.EditContext(stage, session):
            xf = UsdGeom.Xformable(prim)
            mat = _make_lookat_matrix(tuple(self._track_eye_curr), tuple(self._track_tgt_curr))
            for op in xf.GetOrderedXformOps():
                if op.GetOpName() == "xformOp:transform":
                    op.Set(mat)
                    break

    def _writer_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            idx, arr, rel_t = item
            try:
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                    if self._out_dir is not None:
                        out_path = self._out_dir / f"frame_{idx:05d}.jpg"
                        cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self._jpeg_quality)])
                        self._timestamps.append(round(rel_t, 4))
            except Exception:
                pass
            finally:
                self._q.task_done()

    def _on_update(self, _evt: Any) -> None:
        if self._track_enabled:
            try:
                self._update_tracking_once(snap=False)
            except Exception:
                pass

        if not self._recording:
            return
        if self._frame_idx >= self._max_frames:
            return
        now = time.monotonic()
        min_dt = 1.0 / max(1.0, self._target_fps)
        if (now - self._last_cap_ts) < min_dt:
            return

        annot = self._get_vp_annotator()
        if annot is None:
            return
        try:
            data = annot.get_data()
        except Exception:
            return
        if data is None:
            return
        arr = np.asarray(data)
        if arr.ndim != 3 or arr.shape[0] < 64 or arr.shape[1] < 64:
            return
        self._last_cap_ts = now
        frame_num = self._frame_idx
        rel_t = now - self._start_ts
        try:
            self._q.put_nowait((frame_num, np.array(arr, dtype=np.uint8, copy=True), rel_t))
            self._frame_idx += 1
        except queue.Full:
            pass

    def start_recording(
        self,
        out_dir: str,
        *,
        fps: float = 15.0,
        max_frames: int = 450,
        jpeg_quality: int = 93,
    ) -> dict[str, Any]:
        self.stop_recording()
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        for old in p.glob("frame_*.jpg"):
            try:
                old.unlink()
            except Exception:
                pass

        self._out_dir = p
        self._target_fps = max(1.0, min(30.0, float(fps)))
        self._max_frames = max(1, int(max_frames))
        self._jpeg_quality = max(60, min(98, int(jpeg_quality)))
        self._frame_idx = 0
        self._timestamps = []
        self._start_ts = time.monotonic()
        self._last_cap_ts = 0.0
        self._in_flight = False
        self._recording = True

        self._q = queue.Queue(maxsize=64)
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        app = omni.kit.app.get_app()
        self._update_sub = app.get_update_event_stream().create_subscription_to_pop(
            self._on_update, name="cleanbot_showcase_recorder"
        )
        return {"ok": True, "out_dir": str(p), "fps": self._target_fps, "max_frames": self._max_frames}

    def stop_recording(self) -> dict[str, Any]:
        was_rec = self._recording
        self._recording = False
        if self._update_sub is not None:
            try:
                self._update_sub.unsubscribe()
            except Exception:
                pass
            self._update_sub = None
        if self._writer_thread is not None:
            try:
                self._q.put(None, timeout=2.0)
                self._writer_thread.join(timeout=8.0)
            except Exception:
                pass
            self._writer_thread = None

        elapsed = max(0.001, time.monotonic() - self._start_ts) if was_rec else 0.0
        count = len(self._timestamps)
        if was_rec and self._out_dir is not None:
            meta = {
                "frames": count,
                "elapsed_s": round(elapsed, 3),
                "actual_fps": round(count / elapsed, 2) if elapsed > 0 else 0.0,
                "target_fps": self._target_fps,
                "timestamps": self._timestamps,
            }
            (self._out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return {"ok": True, **meta}
        return {"ok": True, "frames": 0, "elapsed_s": 0.0, "actual_fps": 0.0}

    def restore_pristine_snow(self) -> dict[str, Any]:
        ctrl = getattr(sys, "_cleanbot_live_controller", None)
        stage = self._get_stage()
        if ctrl is None or stage is None:
            return {"ok": False, "error": "no ctrl or stage"}
        root = stage.GetRootLayer()
        spec = root.GetPrimAtPath("/World/SnowField/Surface")
        if not spec or "points" not in spec.attributes:
            return {"ok": False, "error": "no SnowField points in root layer"}
        root_pts = np.asarray(spec.attributes["points"].default, dtype=np.float32)
        ny, nx = int(getattr(ctrl, "_snow_ny", 113)), int(getattr(ctrl, "_snow_nx", 161))
        if root_pts.shape != (ny * nx, 3):
            return {"ok": False, "error": f"shape mismatch {root_pts.shape}"}
        grid3 = root_pts.reshape(ny, nx, 3)
        with ctrl._lock:
            ctrl._snow_H0 = np.ascontiguousarray(grid3[:, :, 2], dtype=np.float32)
            ctrl._snow_H = ctrl._snow_H0.copy()
            ctrl._snow_initial_mask = ctrl._snow_H0 > 0.02
            ctrl._snow_initial_count = int(np.count_nonzero(ctrl._snow_initial_mask))
            ctrl._snow_points_buf = np.ascontiguousarray(root_pts.copy(), dtype=np.float32)
            ctrl._snow_cut_m3 = 0.0
            ctrl._piles_m3 = 0.0
            ctrl._snow_dirty = True
            ctrl._snow_dirty_bbox = None
            ctrl._flush_snow_heightfield_to_usd(stage, full_normals=True)
        return {"ok": True, "initial_count": int(ctrl._snow_initial_count)}

    def snapshot_once(self, out_path: str) -> dict[str, Any]:
        vp = vpu.get_active_viewport()
        if vp is None:
            return {"ok": False, "error": "no active viewport"}
        done = threading.Event()
        holder: dict[str, Any] = {}

        def _cb(buf: Any, buf_size: int, w: int, h: int, _fmt: Any) -> None:
            try:
                ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
                ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
                ptr = ctypes.pythonapi.PyCapsule_GetPointer(buf, None)
                raw = ctypes.string_at(ptr, int(buf_size))
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((int(h), int(w), 4))
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                holder["ok"] = True
                holder["size"] = [int(w), int(h)]
            except Exception as exc:
                holder["ok"] = False
                holder["error"] = repr(exc)
            finally:
                done.set()

        vpu.capture_viewport_to_buffer(vp, _cb)
        return {"ok": True, "scheduled": out_path}


def get_recorder(*, replace: bool = False) -> LiveViewportRecorder:
    rec = getattr(sys, _SYS_ATTR, None)
    if rec is None or replace:
        if rec is not None:
            try:
                rec.stop_recording()
                rec.disable_robot_tracking()
            except Exception:
                pass
        rec = LiveViewportRecorder()
        setattr(sys, _SYS_ATTR, rec)
    return rec


_rec_inst = get_recorder(replace=True)
print("KIT_RECORDER_READY:", type(_rec_inst).__name__)
