"""Live Isaac Sim 6.1 Scene Controller (TCP :8227 JSON) & 4-Camera HTTP Server (:8765).

Design invariants (NVIDIA Isaac Sim 6.1):
  - All USD mutations are written strictly on `stage.GetSessionLayer()` so base `.usda`
    files stay pristine and are never reloaded mid-mission.
  - NEVER pauses the viewport or closes/recreates active camera render products during runtime.
  - Registers cleanup hooks on `omni.usd.StageEventType.CLOSING` when running inside Kit.
  - Works seamlessly BOTH inside live Isaac Sim 6.1 AND completely offline against any
    `pxr.Usd.Stage` for deterministic unit testing.

Locked TCP `:8227` newline-delimited JSON commands:
  `ping`, `get_state`, `set_robot_velocity`, `drive_to_pose`, `set_site`, `set_attachment`,
  `set_cleaning_deck`, `clear_target`, `spawn_target`, `reset_snow_blanket`, `set_lighting`,
  `start_pedestrian_patrol`, `stop_pedestrian_patrol`, `spawn_crowd`, `clear_crowd`,
  `spawn_deep_snow`, `clear_deep_snow`, `set_active_camera`, `safe_stop`, `clear_safe_stop`.

Locked HTTP `:8765` endpoints:
  `GET /frame.jpg?camera=front|left|right|floor` (alias `/latest.jpg`),
  `GET /stream.mjpg?camera=front|left|right|floor`,
  `GET /health` (alias `/status`).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import io
import json
import math
from pathlib import Path
import queue
import socket
import socketserver
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse

import numpy as np
from PIL import Image, ImageDraw

ISAAC_DIR = Path(__file__).resolve().parent
ROOT = ISAAC_DIR.parents[1]
for _p in (str(ROOT), str(ISAAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cleanbot import (
    LED_COLOR_PALETTE,
    VALID_ATTACHMENTS,
    camera_orientation_wxyz,
    focal_length_for_hfov,
    set_robot_attachment,
)
from humanoid_actor import (
    CROWD_ACTOR_IDS,
    DEFAULT_PEDESTRIAN_PRIM_PATH,
    MAX_CROWD_SIZE,
    SKELETON_REL_PATH,
    STREET_PLAZA_CROWD_PARK_POSES,
    WaypointPatrolAnimator,
    add_pedestrian_actor,
    build_crowd_patrol_routes,
    load_retargeted_anims,
    set_pedestrian_animation,
    set_pedestrian_visibility_and_collision,
)
from usd_env import import_pxr
from usd_helpers import textured_disc_mesh, uv_box_mesh

DEFAULT_TCP_HOST = "127.0.0.1"
DEFAULT_TCP_PORT = 8227
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8765

VALID_LIGHTING_PRESETS = ("day", "dusk", "night")
VALID_SITES = ("street_plaza", "campus_hall")
VALID_CAMERAS: tuple[str, ...] = ("front", "left", "right", "floor")
DEFAULT_WATCHDOG_TIMEOUT_S: float = 0.5
STREET_PLAZA_PED_PARK_POS: tuple[float, float, float] = (-7.2, 12.2, 0.0)
STREET_PLAZA_PED_PARK_YAW_DEG: float = -90.0

_CAMERA_SPECS: dict[str, dict[str, Any]] = {
    "front": {
        "name": "FrontCamera",
        "mount_xyz": (0.46, 0.25, 0.725),
        "yaw_deg": 0.0,
        "pitch_deg": -18.0,
        "hfov_deg": 78.0,
        "resolution": (1280, 720),
    },
    "left": {
        "name": "LeftCamera",
        "mount_xyz": (0.12, 0.34, 0.72),
        "yaw_deg": 90.0,
        "pitch_deg": -15.0,
        "hfov_deg": 92.0,
        "resolution": (640, 360),
    },
    "right": {
        "name": "RightCamera",
        "mount_xyz": (0.12, -0.34, 0.72),
        "yaw_deg": -90.0,
        "pitch_deg": -15.0,
        "hfov_deg": 92.0,
        "resolution": (640, 360),
    },
    "floor": {
        "name": "FloorCamera",
        "mount_xyz": (0.94, 0.24, 0.56),
        "yaw_deg": 0.0,
        "pitch_deg": -42.0,
        "hfov_deg": 74.0,
        "resolution": (640, 360),
    },
}

LOCKED_COMMANDS = (
    "ping",
    "get_state",
    "set_robot_velocity",
    "drive_to_pose",
    "set_site",
    "set_attachment",
    "set_cleaning_deck",
    "clear_target",
    "spawn_target",
    "reset_snow_blanket",
    "set_lighting",
    "start_pedestrian_patrol",
    "stop_pedestrian_patrol",
    "spawn_crowd",
    "clear_crowd",
    "spawn_deep_snow",
    "clear_deep_snow",
    "set_active_camera",
    "safe_stop",
    "clear_safe_stop",
)

_CTRL_SYS_ATTR = "_cleanbot_live_controller"
_CAM_HTTP_SYS_ATTR = "_cleanbot_camera_http_server"


def _encode_rgb_to_jpeg(rgb: np.ndarray, quality: int = 84) -> bytes:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = np.ascontiguousarray(arr[:, :, :3])
    q = max(10, min(98, int(quality)))
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=q)
    return buf.getvalue()


def render_synthetic_camera_frame(
    camera_role: str = "front",
    *,
    site_id: str = "street_plaza",
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lighting: str = "day",
    width: int = 640,
    height: int = 360,
) -> np.ndarray:
    """Synthesize a clean, clearly labeled fallback RGB frame for any of the 4 camera roles."""
    cam = str(camera_role).strip().lower()
    if cam not in VALID_CAMERAS:
        cam = "front"
    w = max(160, int(width))
    h = max(90, int(height))

    palettes: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], str]] = {
        "front": ((28, 42, 66), (62, 72, 86), (56, 152, 248), "CAM: FRONT (0 deg)"),
        "left": ((22, 54, 62), (52, 78, 84), (34, 211, 238), "CAM: LEFT (+90 deg)"),
        "right": ((56, 40, 26), (78, 66, 56), (251, 191, 36), "CAM: RIGHT (-90 deg)"),
        "floor": ((36, 30, 56), (70, 68, 82), (168, 85, 247), "CAM: FLOOR (-42 deg)"),
    }
    sky_c, gnd_c, accent_c, label = palettes[cam]
    light_mul = 1.0 if lighting == "day" else (0.72 if lighting == "dusk" else 0.54)
    if site_id == "campus_hall":
        gnd_c = (min(235, gnd_c[0] + 92), min(230, gnd_c[1] + 88), min(225, gnd_c[2] + 82))

    sky = tuple(int(max(8, min(255, round(c * light_mul)))) for c in sky_c)
    gnd = tuple(int(max(10, min(255, round(c * light_mul)))) for c in gnd_c)

    img = Image.new("RGB", (w, h), gnd)
    draw = ImageDraw.Draw(img)
    horizon_y = int(h * (0.10 if cam == "floor" else (0.34 if cam == "front" else 0.30)))
    if horizon_y > 0:
        draw.rectangle([0, 0, w, horizon_y], fill=sky)
        draw.line([0, horizon_y, w, horizon_y], fill=accent_c, width=2)

    # Perspective ground grid lines distinct per camera viewpoint
    vanish_x = int(w * (0.50 if cam in ("front", "floor") else (0.30 if cam == "left" else 0.70)))
    grid_col = tuple(max(0, c - 20) for c in gnd)
    for k in range(-6, 7):
        bx = int(vanish_x + k * (w * 0.14))
        draw.line([vanish_x, horizon_y, bx, h], fill=grid_col, width=1)
    for gy in range(horizon_y + 24, h, max(18, (h - horizon_y) // 6)):
        draw.line([0, gy, w, gy], fill=grid_col, width=1)

    # Subtle chassis / wheel-arch perspective cue on side cameras and scoop lip on front/floor
    if cam == "left":
        draw.polygon([(w - 115, h), (w, h - 120), (w, h)], fill=(120, 28, 36))
    elif cam == "right":
        draw.polygon([(0, h - 120), (115, h), (0, h)], fill=(120, 28, 36))
    elif cam == "front":
        draw.rectangle([int(w * 0.22), h - 22, int(w * 0.78), h], fill=(92, 42, 148))
    elif cam == "floor":
        draw.rectangle([int(w * 0.12), h - 28, int(w * 0.88), h], fill=(82, 38, 134))

    # Crisp HUD badge
    badge_h = 34
    badge_w = min(w - 24, 330)
    bx0, by0 = 12, h - badge_h - 10
    draw.rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], fill=(12, 18, 28), outline=accent_c, width=1)
    draw.rectangle([bx0, by0, bx0 + 6, by0 + badge_h], fill=accent_c)
    draw.text((bx0 + 14, by0 + 5), label, fill=(242, 248, 255))
    draw.text(
        (bx0 + 14, by0 + 19),
        f"{site_id} | x={pose[0]:.1f} y={pose[1]:.1f} yaw={pose[2]:.0f}",
        fill=(158, 178, 204),
    )
    return np.asarray(img, dtype=np.uint8)


def _wrap_angle_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def _ray_aabb_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> float | None:
    tmin = 0.0
    tmax = 1e9
    if abs(dx) < 1e-9:
        if ox < min_x or ox > max_x:
            return None
    else:
        inv_d = 1.0 / dx
        t1 = (min_x - ox) * inv_d
        t2 = (max_x - ox) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    if abs(dy) < 1e-9:
        if oy < min_y or oy > max_y:
            return None
    else:
        inv_d = 1.0 / dy
        t1 = (min_y - oy) * inv_d
        t2 = (max_y - oy) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin if tmin >= 0.0 else None


def _ray_circle_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    radius: float,
) -> float | None:
    fx = ox - cx
    fy = oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    sqrt_d = math.sqrt(disc)
    t1 = (-b - sqrt_d) * 0.5
    if t1 >= 0.0:
        return t1
    t2 = (-b + sqrt_d) * 0.5
    return t2 if t2 >= 0.0 else None


@dataclass
class _QueuedCommand:
    request: dict[str, Any]
    done: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: Exception | None = None
    cancelled: bool = False


@dataclass
class _DeferredCommandResponse:
    awaitable: Any
    on_complete: Callable[[Any], dict[str, Any]]
    cmd: str = ""


# ---------------------------------------------------------------------------
# 101-Joint Cyclic SLERP Sampler for Live Pedestrian Patrol
# ---------------------------------------------------------------------------
class _PedestrianSkelSampler:
    def __init__(self, stage: Any, ped_path: str = DEFAULT_PEDESTRIAN_PRIM_PATH) -> None:
        Gf, _Sdf, _Usd, _UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, UsdSkel, _UsdUtils, Vt = import_pxr()
        self.fps = float(stage.GetTimeCodesPerSecond() or 24.0)
        raw = load_retargeted_anims()
        joints_list = raw["joints"]
        self.joints = Vt.TokenArray(joints_list)
        self.unit_scales = Vt.Vec3hArray([Gf.Vec3h(1.0, 1.0, 1.0)] * len(joints_list))
        self.clips: dict[str, dict[str, Any]] = {}

        for clip_name, key in (("Idle", "idle"), ("Walk", "walk")):
            prim = stage.GetPrimAtPath(f"{ped_path}/Animations/{clip_name}")
            if prim and prim.IsValid() and prim.GetTypeName() == "SkelAnimation":
                sa = UsdSkel.Animation(prim)
                j_attr = sa.GetJointsAttr().Get()
                t_attr = sa.GetTranslationsAttr()
                r_attr = sa.GetRotationsAttr()
                samples = sorted(set(r_attr.GetTimeSamples()) | set(t_attr.GetTimeSamples()))
                if j_attr and samples and len(j_attr) == len(joints_list):
                    ft = [float(t) for t in samples]
                    self.clips[clip_name] = {
                        "t0": ft[0],
                        "duration_tc": max(1.0, ft[-1] - ft[0]),
                        "times": ft,
                        "translations": [t_attr.Get(t) for t in samples],
                        "rotations": [r_attr.Get(t) for t in samples],
                    }
                    continue
            cdata = raw[key]
            base_tr = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in cdata["base_trans"]]
            ft, ftr, frq = [], [], []
            for fr in cdata["frames"]:
                ft.append(float(fr["t"]))
                tr = list(base_tr)
                hip = fr["hip"]
                tr[1] = Gf.Vec3f(float(hip[0]), float(hip[1]), float(hip[2]))
                ftr.append(Vt.Vec3fArray(tr))
                frq.append(
                    Vt.QuatfArray([Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))) for q in fr["q"]])
                )
            self.clips[clip_name] = {
                "t0": ft[0],
                "duration_tc": max(1.0, ft[-1] - ft[0]),
                "times": ft,
                "translations": ftr,
                "rotations": frq,
            }

    def sample(self, clip_name: str, clip_time_s: float) -> tuple[Any, Any]:
        Gf, _Sdf, _Usd, _UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, Vt = import_pxr()
        clip = self.clips.get(clip_name) or self.clips["Idle"]
        times = clip["times"]
        n = len(times)
        if n <= 1:
            return clip["translations"][0], clip["rotations"][0]
        tc = clip["t0"] + ((max(0.0, float(clip_time_s)) * self.fps) % clip["duration_tc"])
        i0 = 0
        for idx in range(n - 1):
            if times[idx] <= tc <= times[idx + 1]:
                i0 = idx
                break
            if tc > times[idx + 1]:
                i0 = idx + 1
        i1 = (i0 + 1) % n
        t_a = times[i0]
        t_b = times[i1] if i1 > i0 else (clip["t0"] + clip["duration_tc"])
        alpha = max(0.0, min(1.0, (tc - t_a) / max(1e-6, t_b - t_a)))
        out_tr, out_rq = [], []
        for a_t, b_t, a_q, b_q in zip(
            clip["translations"][i0], clip["translations"][i1], clip["rotations"][i0], clip["rotations"][i1]
        ):
            out_tr.append(a_t + (b_t - a_t) * alpha)
            dot = (
                a_q.GetReal() * b_q.GetReal()
                + a_q.GetImaginary()[0] * b_q.GetImaginary()[0]
                + a_q.GetImaginary()[1] * b_q.GetImaginary()[1]
                + a_q.GetImaginary()[2] * b_q.GetImaginary()[2]
            )
            out_rq.append(Gf.Slerp(alpha, a_q, -b_q if dot < 0.0 else b_q))
        return Vt.Vec3fArray(out_tr), Vt.QuatfArray(out_rq)


# ---------------------------------------------------------------------------
# 4-Camera HTTP JPEG / MJPEG Server (port 8765: front, left, right, floor)
# ---------------------------------------------------------------------------
class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class CleanerCameraHttpServer:
    """Thread-safe 4-camera HTTP server (`front`, `left`, `right`, `floor`) on `:8765`.

    Strictly non-destructive with respect to Isaac Sim 6.1 camera render products:
    NEVER pauses the viewport and NEVER destroys/closes/recreates active RenderProducts.
    """

    def __init__(
        self,
        *,
        host: str = DEFAULT_HTTP_HOST,
        port: int = DEFAULT_HTTP_PORT,
        fps: float = 10.0,
        quality: int = 84,
        camera_providers: dict[str, Callable[[], Any]] | None = None,
        synthetic_fallback: bool = False,
        rtx_attach_cooldown_s: float = 5.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.target_fps = max(1.0, min(30.0, float(fps)))
        self.quality = max(10, min(98, int(quality)))
        self._providers: dict[str, Callable[[], Any]] = dict(camera_providers or {})
        self._synthetic_fallback: bool = bool(synthetic_fallback)
        self._rtx_attach_cooldown_s: float = max(0.0, float(rtx_attach_cooldown_s))

        self._lock = threading.Lock()
        self._buffers: dict[str, dict[str, Any]] = {
            cam: {"jpeg": None, "width": 0, "height": 0, "frames": 0, "ts": None, "synthetic": False}
            for cam in VALID_CAMERAS
        }
        self._active_camera: str = "front"
        self._requested_cameras: set[str] = set()
        self._rtx_attach_attempted: dict[str, float] = {}
        self._kit_attached: bool = False
        self._last_poll_ts = 0.0
        self._poll_toggle = 0
        self._pending_rgb: dict[str, np.ndarray] = {}
        self._enc_event = threading.Event()
        self._enc_thread: threading.Thread | None = None
        self._running = False
        self._switching_stage = False
        self._httpd: _ReuseThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._update_sub = None
        self._stage_closing_sub = None

    def begin_stage_switch(self) -> None:
        """Pause read-only camera polling during a planned scene switch without closing HTTP :8765."""
        self._switching_stage = True
        with self._lock:
            self._rtx_attach_attempted.clear()
        setattr(sys, "_cleanbot_cameras", {})

    def end_stage_switch(self) -> None:
        """Resume read-only camera polling after the new stage and RTX cameras are ready."""
        self._switching_stage = False
        self.poll_cameras_once(force=True)

    @property
    def running(self) -> bool:
        return bool(self._running and self._httpd is not None)

    def set_active_camera(self, camera: str) -> str:
        cam_key = str(camera).strip().lower()
        if cam_key not in VALID_CAMERAS:
            raise ValueError(f"Unsupported camera {camera!r}; expected one of {VALID_CAMERAS}")
        with self._lock:
            self._active_camera = cam_key
            self._requested_cameras.add(cam_key)
        return cam_key

    def get_active_camera(self) -> str:
        with self._lock:
            return self._active_camera

    def update_frame(self, rgb: np.ndarray, camera: str = "front", *, synthetic: bool = False) -> bool:
        cam_key = str(camera).strip().lower()
        if cam_key not in VALID_CAMERAS:
            return False
        if rgb is None:
            return False
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return False
        jpeg = _encode_rgb_to_jpeg(arr, quality=self.quality)
        now = time.monotonic()
        with self._lock:
            slot = self._buffers[cam_key]
            slot["jpeg"] = jpeg
            slot["width"] = int(arr.shape[1])
            slot["height"] = int(arr.shape[0])
            slot["frames"] += 1
            slot["ts"] = now
            slot["synthetic"] = bool(synthetic)
        return True

    def get_latest_jpeg(self, camera: str = "front") -> bytes | None:
        cam_key = str(camera).strip().lower()
        if cam_key not in VALID_CAMERAS:
            return None
        with self._lock:
            self._requested_cameras.add(cam_key)
            jpeg = self._buffers[cam_key]["jpeg"]
            synth_ok = self._synthetic_fallback
        if jpeg is None and synth_ok:
            ctrl = getattr(sys, _CTRL_SYS_ATTR, None)
            site_id = str(getattr(ctrl, "site_id", "street_plaza")) if ctrl is not None else "street_plaza"
            lighting = str(getattr(ctrl, "lighting", "day")) if ctrl is not None else "day"
            raw_pose = getattr(ctrl, "pose", [0.0, 0.0, 0.0]) if ctrl is not None else [0.0, 0.0, 0.0]
            pose_t = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
            rgb = render_synthetic_camera_frame(cam_key, site_id=site_id, pose=pose_t, lighting=lighting)
            self.update_frame(rgb, camera=cam_key, synthetic=True)
            with self._lock:
                jpeg = self._buffers[cam_key]["jpeg"]
        return jpeg

    def is_latest_synthetic(self, camera: str = "front") -> bool:
        cam_key = str(camera).strip().lower()
        if cam_key not in VALID_CAMERAS:
            return True
        with self._lock:
            return bool(self._buffers[cam_key].get("synthetic", False))

    def health(self) -> dict[str, Any]:
        now = time.monotonic()
        cams: dict[str, Any] = {}
        with self._lock:
            active_cam = self._active_camera
            for k in VALID_CAMERAS:
                slot = self._buffers[k]
                age = round(max(0.0, now - slot["ts"]), 3) if slot["ts"] is not None else None
                is_synth = bool(slot.get("synthetic", False))
                cams[k] = {
                    "frames": int(slot["frames"]),
                    "width": int(slot["width"]),
                    "height": int(slot["height"]),
                    "age_s": age,
                    "ready": slot["jpeg"] is not None,
                    "live_rtx": bool(slot["jpeg"] is not None and not is_synth),
                }
        return {
            "ok": True,
            "running": self.running,
            "host": self.host,
            "port": int(self.port),
            "fps": float(self.target_fps),
            "active_camera": active_cam,
            "valid_cameras": list(VALID_CAMERAS),
            "cameras": cams,
        }

    def _encode_worker(self) -> None:
        while self._running:
            self._enc_event.wait(timeout=0.25)
            self._enc_event.clear()
            while self._running:
                with self._lock:
                    if not self._pending_rgb:
                        break
                    cam_key, arr = self._pending_rgb.popitem()
                try:
                    self.update_frame(arr, camera=cam_key)
                except Exception:
                    pass

    def _maybe_attach_live_rtx_camera(
        self,
        cam_key: str,
        *,
        stage: Any | None = None,
        prim_path: str | None = None,
    ) -> Any | None:
        """Lazily attach a lightweight RTX Camera on Kit's main thread (never destroys RenderProducts).

        If a transient error occurs, retries after `_rtx_attach_cooldown_s` while `frames == 0`
        (or only synthetic frames exist) instead of permanently banning the camera.
        """
        if cam_key not in VALID_CAMERAS or self._switching_stage:
            return None
        live_reg = getattr(sys, "_cleanbot_cameras", None)
        if isinstance(live_reg, dict) and cam_key in live_reg:
            return live_reg[cam_key]
        now = time.monotonic()
        with self._lock:
            slot = self._buffers[cam_key]
            if int(slot["frames"]) > 0 and not bool(slot.get("synthetic", False)):
                return None
            last_attempt = self._rtx_attach_attempted.get(cam_key)
            if last_attempt is not None and (now - last_attempt) < self._rtx_attach_cooldown_s:
                return None
            self._rtx_attach_attempted[cam_key] = now

        spec = _CAMERA_SPECS[cam_key]
        ctrl = getattr(sys, _CTRL_SYS_ATTR, None)
        st = stage
        if st is None and ctrl is not None and callable(getattr(ctrl, "get_stage", None)):
            st = ctrl.get_stage()
        if st is None:
            try:
                import omni.usd

                st = omni.usd.get_context().get_stage()
            except Exception:
                st = None

        target_path = prim_path
        if target_path is None and st is not None:
            if ctrl is not None and callable(getattr(ctrl, "_ensure_camera_prim", None)):
                target_path = ctrl._ensure_camera_prim(st, cam_key)
            else:
                cand = f"/World/Robot/PerceptionDeck/Sensors/{spec['name']}"
                if st.GetPrimAtPath(cand).IsValid():
                    target_path = cand

        if st is not None and target_path and st.GetPrimAtPath(target_path).IsValid():
            try:
                from isaacsim.sensors.camera import Camera

                # Author canonical physical exposure on session layer before RTX attach
                try:
                    _Gf, Sdf, Usd, *_ = import_pxr()
                    session = st.GetSessionLayer() or st.GetRootLayer()
                    with Usd.EditContext(st, session):
                        cprim = st.GetPrimAtPath(target_path)
                        if cprim and cprim.IsValid():
                            cprim.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(5.0)
                            cprim.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(100.0)
                            cprim.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float).Set(0.02)
                            cprim.CreateAttribute("exposure:responsivity", Sdf.ValueTypeNames.Float).Set(1.1026709)
                except Exception:
                    pass

                cam_obj = Camera(prim_path=target_path, resolution=tuple(spec["resolution"]))
                cam_obj.initialize()
                if not isinstance(live_reg, dict):
                    live_reg = {}
                    setattr(sys, "_cleanbot_cameras", live_reg)
                live_reg[cam_key] = cam_obj
                with self._lock:
                    self._rtx_attach_attempted.pop(cam_key, None)
                return cam_obj
            except Exception as exc:
                try:
                    import carb

                    carb.log_warn(
                        f"CleanBot RTX camera '{cam_key}' ({target_path}) attach failed "
                        f"(retry in {self._rtx_attach_cooldown_s:.1f}s): {exc!r}"
                    )
                except Exception:
                    pass

        # Clean labeled synthetic fallback only when explicitly enabled
        if cam_key in ("left", "right") and self._synthetic_fallback:
            site_id = str(getattr(ctrl, "site_id", "street_plaza")) if ctrl is not None else "street_plaza"
            lighting = str(getattr(ctrl, "lighting", "day")) if ctrl is not None else "day"
            raw_pose = getattr(ctrl, "pose", [0.0, 0.0, 0.0]) if ctrl is not None else [0.0, 0.0, 0.0]
            self.update_frame(
                render_synthetic_camera_frame(
                    cam_key,
                    site_id=site_id,
                    pose=(float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2])),
                    lighting=lighting,
                ),
                camera=cam_key,
                synthetic=True,
            )
        return None

    def poll_cameras_once(self, *, force: bool = False) -> None:
        if not self._running or self._switching_stage:
            return
        now = time.monotonic()
        step_interval = (0.5 / self.target_fps) if not force else 0.0
        if not force and (now - self._last_poll_ts) < step_interval:
            return
        self._last_poll_ts = now
        live_reg = getattr(sys, "_cleanbot_cameras", None)
        with self._lock:
            active_cam = self._active_camera
            req_cams = set(self._requested_cameras)

        # Build ordered candidate list of active/available cameras across all 4 roles
        available: list[str] = []
        for k in VALID_CAMERAS:
            has_prov = k in self._providers
            has_live = isinstance(live_reg, dict) and (k in live_reg)
            is_base = k in ("front", "floor")
            is_wanted = (k == active_cam) or (k in req_cams)
            if has_prov or has_live or is_base or is_wanted:
                available.append(k)
        if not available:
            available = ["front", "floor"]

        if force:
            keys: tuple[str, ...] = tuple(available)
        else:
            # Poll active camera on even ticks, round-robin remaining cameras on odd ticks
            if (self._poll_toggle % 2 == 0) and (active_cam in available):
                keys = (active_cam,)
            else:
                others = [k for k in available if k != active_cam] or available
                keys = (others[(self._poll_toggle // 2) % len(others)],)
            self._poll_toggle += 1

        for cam_key in keys:
            cam = None
            if cam_key in self._providers:
                try:
                    cam = self._providers[cam_key]()
                except Exception:
                    cam = None
            elif isinstance(live_reg, dict) and cam_key in live_reg:
                cam = live_reg.get(cam_key)
            elif self._kit_attached and (cam_key in ("front", "floor") or cam_key == active_cam or cam_key in req_cams):
                cam = self._maybe_attach_live_rtx_camera(cam_key)
                live_reg = getattr(sys, "_cleanbot_cameras", None)

            if cam is not None and callable(getattr(cam, "get_rgb", None)):
                try:
                    rgb = cam.get_rgb()
                except Exception:
                    # Self-heal if Replicator detached rgb annotator during async stage open (read-only, never closes RP)
                    rgb = None
                    try:
                        rp = cam.get_render_product_path() if callable(getattr(cam, "get_render_product_path", None)) else None
                        ann_map = getattr(cam, "_custom_annotators", None)
                        if rp and isinstance(ann_map, dict) and "rgb" in ann_map:
                            ann_map["rgb"].attach([rp])
                    except Exception:
                        pass
                if rgb is not None:
                    try:
                        arr = np.asarray(rgb)
                        if arr.ndim == 3 and arr.shape[2] >= 3 and arr.shape[0] > 0 and arr.shape[1] > 0:
                            if force or self._enc_thread is None or not self._enc_thread.is_alive():
                                self.update_frame(arr, camera=cam_key)
                            else:
                                arr_copy = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
                                with self._lock:
                                    self._pending_rgb[cam_key] = arr_copy
                                self._enc_event.set()
                    except Exception:
                        pass

    def _make_handler(self):
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)
                cam = (qs.get("camera") or ["front"])[0].strip().lower()
                try:
                    if path in ("/frame.jpg", "/latest.jpg"):
                        if cam not in VALID_CAMERAS:
                            body = json.dumps(
                                {"ok": False, "error": f"invalid_camera:{cam}", "cameras": list(VALID_CAMERAS)}
                            ).encode("utf-8")
                            self.send_response(400)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Cache-Control", "no-store")
                            self.send_header("Content-Length", str(len(body)))
                            self.send_header("Access-Control-Allow-Origin", "*")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        jpeg = owner.get_latest_jpeg(cam)
                        if jpeg is None:
                            body = json.dumps({"ok": False, "error": "no_frame_yet", "camera": cam}).encode("utf-8")
                            self.send_response(503)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Cache-Control", "no-store")
                            self.send_header("Content-Length", str(len(body)))
                            self.send_header("Access-Control-Allow-Origin", "*")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(jpeg)))
                        self.send_header("X-CleanBot-Live-RTX", "0" if owner.is_latest_synthetic(cam) else "1")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(jpeg)
                        return

                    if path == "/stream.mjpg":
                        if cam not in VALID_CAMERAS:
                            body = json.dumps(
                                {"ok": False, "error": f"invalid_camera:{cam}", "cameras": list(VALID_CAMERAS)}
                            ).encode("utf-8")
                            self.send_response(400)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Cache-Control", "no-store")
                            self.send_header("Content-Length", str(len(body)))
                            self.send_header("Access-Control-Allow-Origin", "*")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        period = 1.0 / owner.target_fps
                        while owner.running:
                            jpeg = owner.get_latest_jpeg(cam)
                            if jpeg is not None:
                                header = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(header + jpeg + b"\r\n")
                                self.wfile.flush()
                            time.sleep(period)
                        return

                    if path in ("/health", "/status"):
                        body = json.dumps(owner.health()).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return

                    body = json.dumps({"ok": False, "error": "not_found"}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        return _Handler

    def _attach_kit_hooks(self) -> None:
        import carb.eventdispatcher
        import omni.kit.app
        import omni.usd

        app = omni.kit.app.get_app()
        ctx = omni.usd.get_context()

        def _on_update(_event) -> None:
            if self._running and not self._switching_stage:
                self.poll_cameras_once()

        def _on_stage_closing(_event) -> None:
            if self._switching_stage:
                # Planned site switch: keep HTTP :8765 alive; never touch render products manually
                return
            # Manual stage close: stop HTTP server without touching camera render products
            self.stop()

        self._update_sub = app.get_update_event_stream().create_subscription_to_pop(
            _on_update, name="cleanbot.camera_http.update"
        )
        self._stage_closing_sub = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=ctx.stage_event_name(omni.usd.StageEventType.CLOSING),
            on_event=_on_stage_closing,
            observer_name="cleanbot.camera_http.stage_closing",
        )

    def start(self, *, attach_kit_stream: bool = True) -> dict[str, Any]:
        if self.running:
            st = self.health()
            st["already_running"] = True
            return st
        if attach_kit_stream:
            try:
                import omni.kit.app  # noqa: F401
                import omni.usd  # noqa: F401
            except ImportError as exc:
                return {"ok": False, "running": False, "port": self.port, "error": f"Kit unavailable: {exc}"}
        httpd = _ReuseThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._httpd = httpd
        self.port = int(httpd.server_address[1])
        self._running = True
        self._enc_event.clear()
        self._enc_thread = threading.Thread(
            target=self._encode_worker, name=f"cleanbot-cam-enc-{self.port}", daemon=True
        )
        self._enc_thread.start()
        self._thread = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.15}, name=f"cleanbot-cam-http-{self.port}", daemon=True
        )
        self._thread.start()
        self._kit_attached = bool(attach_kit_stream)
        if attach_kit_stream:
            self._attach_kit_hooks()
        self.poll_cameras_once(force=True)
        st = self.health()
        st["already_running"] = False
        return st

    def stop(self) -> dict[str, Any]:
        was_running = self._running or self._httpd is not None
        self._running = False
        self._kit_attached = False
        self._enc_event.set()
        self._update_sub = None
        self._stage_closing_sub = None
        et = self._enc_thread
        self._enc_thread = None
        if et is not None and et.is_alive() and et is not threading.current_thread():
            et.join(timeout=1.0)
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        if getattr(sys, _CAM_HTTP_SYS_ATTR, None) is self:
            setattr(sys, _CAM_HTTP_SYS_ATTR, None)
        return {"ok": True, "running": False, "stopped": bool(was_running), "port": int(self.port)}


# ---------------------------------------------------------------------------
# Live Session-Layer Scene Controller + TCP :8227 Newline-JSON Server
# ---------------------------------------------------------------------------
class _ReuseThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class LiveCleanerController:
    """Session-layer controller for CleanBot S1 + winter/campus OpenUSD scenes.

    Supports two cleanly separated locomotion modes (zero PhysX double-write conflict):
      - Dynamic 4WD PhysX mode (live Isaac Sim with playing timeline): drives ONLY
        `RevoluteJoint` angular `DriveAPI.targetVelocity` and reads actual world pose
        and twist from `/World/Robot/DriveBase`. NEVER calls `SetTranslate` on the
        articulation root during driving.
      - Kinematic offline mode (unit tests / paused stage without PhysX stepping):
        smoothly integrates `(x, y, yaw_deg)` in `step(dt)` and spins all 4 wheel
        visuals (`omega = v / R`).
    """

    WHEEL_RADIUS_M: float = 0.19
    WHEEL_HALF_TRACK_M: float = 0.34
    # Skid-steer effective half-track accounts for real PhysX 4WD lateral tire scrub (calibrated live at ~1.0x wz gain)
    SKID_STEER_HALF_TRACK_M: float = 1.12
    MAX_VX_MPS: float = 1.85
    MAX_WZ_RPS: float = 2.40
    TURN_IN_PLACE_ERR_DEG: float = 72.0
    TURN_IN_PLACE_NEAR_ERR_DEG: float = 32.0
    TURN_IN_PLACE_NEAR_DIST_M: float = 0.90
    TURN_IN_PLACE_EXIT_DEG: float = 25.0
    TURN_IN_PLACE_NEAR_EXIT_DEG: float = 14.0
    MAX_WHEEL_JOINT_VEL_DEG_S: float = 1800.0
    SNOW_CUT_MIN_VX_MPS: float = 0.08
    SNOW_BUCKET_X_MIN_M: float = -0.72
    SNOW_BUCKET_X_MAX_M: float = 1.12
    SNOW_BUCKET_HALF_WIDTH_M: float = 0.58
    SNOW_BUCKET_SHOULDER_WIDTH_M: float = 0.18
    SNOW_THROW_DIST_M: float = 3.20
    SNOW_THROW_SIGMA_M: float = 0.65
    SNOW_THROW_FLUFF_FACTOR: float = 1.45
    SNOW_PILE_MAX_Z_M: float = 0.65
    SNOW_EJECTA_TAIL_S: float = 0.25
    SNOW_FLUSH_INTERVAL_S: float = 0.14
    CHUTE_MOUNT_LOCAL_XYZ: tuple[float, float, float] = (0.68, -0.22, 0.48)
    CHUTE_NOZZLE_OFFSET_LOCAL_XYZ: tuple[float, float, float] = (0.12, 0.0, 0.52)
    LIDAR_NUM_RAYS: int = 90
    LIDAR_MIN_RANGE_M: float = 0.25
    LIDAR_MAX_RANGE_M: float = 20.0
    OBSTACLE_STOP_DIST_M: float = 1.20
    PEDESTRIAN_STOP_DIST_M: float = 1.40
    FORWARD_CONE_HALF_DEG: float = 42.0

    def __init__(
        self,
        stage: Any | None = None,
        *,
        root: Path = ROOT,
        robot_path: str = "/World/Robot",
        pedestrian_path: str = DEFAULT_PEDESTRIAN_PRIM_PATH,
        site_switch_callback: Callable[[str], Any] | None = None,
        physics_mode: bool | None = None,
        command_dispatch_timeout_s: float = 10.0,
        watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
    ) -> None:
        self.root = Path(root).resolve()
        self.robot_path = robot_path
        self.pedestrian_path = pedestrian_path
        self._explicit_stage = stage
        self._site_switch_callback = site_switch_callback
        self._physics_mode_override = physics_mode
        self.command_dispatch_timeout_s = max(0.2, float(command_dispatch_timeout_s))
        self.watchdog_timeout_s = max(0.05, float(watchdog_timeout_s))
        self._lock = threading.RLock()

        # Main-thread command dispatch queue (enabled when attach_kit_stream=True)
        self._cmd_queue: queue.Queue[_QueuedCommand] = queue.Queue()
        self._use_main_thread_queue: bool = False
        self._kit_attached: bool = False
        self._switching_stage: bool = False
        self._site_cfg_cache: dict[str, dict[str, Any]] = {}

        # Runtime state
        self.site_id: str = "street_plaza"
        self.attachment_type: str = "snow_plow_auger"
        self.attachment_coupled: bool = True
        self.lighting: str = "day"
        self.pose: list[float] = [-17.2, -10.8, 0.0]  # [x, y, yaw_deg]
        self.vx: float = 0.0
        self.wz: float = 0.0
        self._cmd_vx: float = 0.0
        self._cmd_wz: float = 0.0
        self._prev_physx_pose: tuple[float, float, float] | None = None
        self.cleaning_mode: str = "idle"
        self.cleaning_requested_active: bool = False
        self._last_attachment_active: bool = False
        self.chute_angle_deg: float = 35.0
        self.led_color: str = "blue"
        self.estop_active: bool = False
        self.active_camera: str = "front"
        self._watchdog_armed: bool = False
        self._watchdog_tripped: bool = False
        self._watchdog_ok: bool = True
        self._watchdog_last_feed_mono: float | None = None
        self._watchdog_age_ms: float = 0.0
        self._auger_angle_deg: float = 0.0
        self._brush_angle_deg: float = 0.0
        self._wheel_angle_left_deg: float = 0.0
        self._wheel_angle_right_deg: float = 0.0

        # Deformable 3D Snow Heightfield (`/World/SnowField/Surface`) & Ballistic Ejecta Particles
        self._snow_nx: int = 0
        self._snow_ny: int = 0
        self._snow_step_m: float = 0.25
        self._snow_x_min: float = -20.0
        self._snow_y_min: float = -14.0
        self._snow_cleared_z: float = -0.025
        self._snow_X: np.ndarray | None = None
        self._snow_Y: np.ndarray | None = None
        self._snow_H0: np.ndarray | None = None
        self._snow_H: np.ndarray | None = None
        self._snow_initial_mask: np.ndarray | None = None
        self._snow_initial_count: int = 0
        self._snow_points_buf: np.ndarray | None = None
        self._snow_normals_buf: np.ndarray | None = None
        self._snow_no_deposit_mask: np.ndarray | None = None
        self._snow_cut_m3: float = 0.0
        self._piles_m3: float = 0.0
        self._snow_dirty: bool = False
        self._snow_dirty_bbox: tuple[int, int, int, int] | None = None
        self._snow_flush_interval_s: float = self.SNOW_FLUSH_INTERVAL_S
        self._snow_flush_accum_s: float = 0.0
        self._last_snow_cut_elapsed_s: float = 999.0
        self._ejecta_count: int = 72
        self._ejecta_visible: bool = False
        self._ejecta_usd_accum_s: float = 999.0
        self._deck_usd_accum_s: float = 999.0
        self._last_wheel_vel_lr: tuple[float, float] | None = None
        self._last_chute_usd: float | None = None
        self._last_blade_z_usd: float | None = None
        self._ejecta_phase_s: float = 0.0
        self._ejecta_last_land_xyz: tuple[float, float, float] | None = None
        self._init_ejecta_seeds(self._ejecta_count)

        # Closed-loop Pure Pursuit `drive_to_pose` controller state (no instant teleportation)
        self._drive_goal: tuple[float, float, float | None] | None = None
        self._drive_status: str = "idle"  # idle|driving|reached|obstacle_waiting|manual|estop
        self._drive_max_speed_mps: float = 1.25
        self._drive_pos_tol_m: float = 0.22
        self._drive_yaw_tol_deg: float = 10.0
        self._drive_pass_through: bool = False
        self._drive_pivoting: bool = False
        self._drive_aligning_yaw: bool = False
        self._pass_through_coast_s: float = 0.0
        self._pass_through_coast_vx: float = 0.0
        self._drive_prev_heading_err: float | None = None

        # 360-degree 90-ray LiDAR cache
        self._last_lidar_scan: dict[str, Any] = {
            "lidar_points": [],
            "obstacle_detected": False,
            "obstacle_distance_m": None,
            "obstacle_xy": None,
            "source": "uninitialized",
        }
        self._last_lidar_pose: tuple[float, float, float] | None = None
        self._last_lidar_ts: float = 0.0

        # Pedestrian patrol state (synchronized sidewalk parking pose on street_plaza)
        self._ped_running: bool = False
        self._ped_loop: bool = True
        self._ped_elapsed_s: float = 0.0
        self._ped_clip_time_s: float = 0.0
        self._ped_phase: str = "parked"
        self._ped_clip: str = "Idle"
        self._ped_park_pos: list[float] = list(STREET_PLAZA_PED_PARK_POS)
        self._ped_park_yaw_deg: float = STREET_PLAZA_PED_PARK_YAW_DEG
        self._ped_pos: list[float] = list(STREET_PLAZA_PED_PARK_POS)
        self._ped_yaw_deg: float = STREET_PLAZA_PED_PARK_YAW_DEG
        self._ped_animator: WaypointPatrolAnimator | None = None
        self._ped_sampler: _PedestrianSkelSampler | None = None
        # Multi-pedestrian crowd (1..5 actors: Pedestrian01..Pedestrian05) & deep snow hazards
        self._crowd: dict[str, dict[str, Any]] = {}
        self._deep_snow_hazards: dict[str, dict[str, Any]] = {}
        self._deep_snow_seq: int = 0

        # TCP server & Kit hooks
        self._tcp_server: _ReuseThreadingTCPServer | None = None
        self._tcp_thread: threading.Thread | None = None
        self.tcp_host: str = DEFAULT_TCP_HOST
        self.tcp_port: int = DEFAULT_TCP_PORT
        self._update_sub = None
        self._stage_closing_sub = None
        self._last_wall_s: float | None = None

        if stage is not None:
            self._sync_from_stage(stage)

    def _init_ejecta_seeds(self, count: int) -> None:
        n = max(1, int(count))
        rng = np.random.default_rng(202604)
        self._ejecta_count = n
        self._ejecta_u0 = (np.arange(n, dtype=np.float32) + rng.uniform(-0.35, 0.35, size=n).astype(np.float32)) / float(n)
        self._ejecta_u0 = np.mod(self._ejecta_u0, 1.0)
        self._ejecta_speed_mul = rng.uniform(0.90, 1.12, size=n).astype(np.float32)
        self._ejecta_lat_seed = rng.normal(0.0, 0.45, size=n).astype(np.float32)
        self._ejecta_lat_seed = np.clip(self._ejecta_lat_seed, -1.0, 1.0)
        self._ejecta_vert_seed = rng.normal(0.0, 0.40, size=n).astype(np.float32)
        self._ejecta_vert_seed = np.clip(self._ejecta_vert_seed, -0.85, 0.85)
        self._ejecta_lon_seed = rng.uniform(-0.5, 0.5, size=n).astype(np.float32)
        self._ejecta_size_seed = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        self._ejecta_tumble_axis = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
        norms = np.maximum(1e-6, np.linalg.norm(self._ejecta_tumble_axis, axis=1, keepdims=True))
        self._ejecta_tumble_axis /= norms
        self._ejecta_tumble_rate = rng.uniform(4.0, 10.0, size=n).astype(np.float32)

    def _clear_snow_field_buffers(self) -> None:
        self._snow_nx = 0
        self._snow_ny = 0
        self._snow_X = None
        self._snow_Y = None
        self._snow_H0 = None
        self._snow_H = None
        self._snow_initial_mask = None
        self._snow_initial_count = 0
        self._snow_points_buf = None
        self._snow_normals_buf = None
        self._snow_no_deposit_mask = None
        self._snow_cut_m3 = 0.0
        self._piles_m3 = 0.0
        self._snow_dirty = False
        self._snow_dirty_bbox = None
        self._snow_flush_accum_s = 0.0
        self._last_snow_cut_elapsed_s = 999.0
        self._ejecta_visible = False
        self._ejecta_usd_accum_s = 999.0
        self._deck_usd_accum_s = 999.0
        self._last_wheel_vel_lr = None
        self._last_chute_usd = None
        self._last_blade_z_usd = None
        self._ejecta_last_land_xyz = None
        self._deep_snow_hazards = {}

    def set_site_switch_callback(self, callback: Callable[[str], Any] | None) -> None:
        with self._lock:
            self._site_switch_callback = callback

    def begin_stage_switch(self) -> None:
        """Suspend stepping & preserve Kit hooks during an intentional `set_site` scene reload."""
        with self._lock:
            self._switching_stage = True
            self._drive_goal = None
            self._drive_status = "idle"
            self._drive_pass_through = False
            self._drive_pivoting = False
            self._drive_aligning_yaw = False
            self._pass_through_coast_s = 0.0
            self._pass_through_coast_vx = 0.0
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._reset_watchdog_unlocked()
            self._prev_physx_pose = None
            self._ped_running = False
            self._ped_sampler = None
            self._crowd = {}
            self._clear_snow_field_buffers()
            self._explicit_stage = None

    def end_stage_switch(self, new_stage: Any | None = None) -> None:
        """Resume stepping after a scene reload and sync state from `new_stage`."""
        with self._lock:
            if new_stage is not None:
                self._explicit_stage = new_stage
                self._ped_sampler = None
                self._sync_from_stage(new_stage)
            self._switching_stage = False

    def get_stage(self) -> Any | None:
        if self._switching_stage:
            return None
        if self._explicit_stage is not None:
            return self._explicit_stage
        try:
            import omni.usd

            return omni.usd.get_context().get_stage()
        except Exception:
            return None

    def set_stage(self, stage: Any) -> None:
        with self._lock:
            self._explicit_stage = stage
            self._ped_sampler = None
            self._prev_physx_pose = None
            self._drive_goal = None
            self._drive_status = "idle"
            self._drive_pass_through = False
            self._drive_pivoting = False
            self._drive_aligning_yaw = False
            self._pass_through_coast_s = 0.0
            self._pass_through_coast_vx = 0.0
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._reset_watchdog_unlocked()
            self._last_lidar_pose = None
            self._crowd = {}
            self._clear_snow_field_buffers()
            if stage is not None:
                self._sync_from_stage(stage)

    def _load_site_cfg(self, site_id: str) -> dict[str, Any]:
        if site_id in self._site_cfg_cache:
            return self._site_cfg_cache[site_id]
        path = self.root / "sites" / site_id / "site.json"
        if path.is_file():
            try:
                cfg = json.loads(path.read_text(encoding="utf-8"))
                self._site_cfg_cache[site_id] = cfg
                return cfg
            except Exception:
                pass
        return {
            "site_id": site_id,
            "bounds_m": {"x_min": -20.0, "x_max": 20.0, "y_min": -14.0, "y_max": 14.0},
            "static_obstacles": [],
        }

    def _is_physx_active(self) -> bool:
        if self._physics_mode_override is not None:
            return bool(self._physics_mode_override)
        if not self._kit_attached:
            return False
        try:
            import omni.timeline

            return bool(omni.timeline.get_timeline_interface().is_playing())
        except Exception:
            return False

    def _read_robot_world_pose(self, stage: Any) -> tuple[float, float, float] | None:
        """Read world `(x, y, yaw_deg)` from `/World/Robot/DriveBase` (or `/World/Robot` fallback)."""
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        for path in (f"{self.robot_path}/DriveBase", self.robot_path):
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                try:
                    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    tr = mat.ExtractTranslation()
                    fwd = mat.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
                    yaw_deg = _wrap_angle_deg(math.degrees(math.atan2(float(fwd[1]), float(fwd[0]))))
                    return (float(tr[0]), float(tr[1]), yaw_deg)
                except Exception:
                    continue
        return None

    def _sync_from_stage(self, stage: Any) -> None:
        _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
        world = stage.GetPrimAtPath("/World")
        if world and world.IsValid():
            sa = world.GetAttribute("cleaner:siteId")
            if sa and sa.Get():
                self.site_id = str(sa.Get())
            if world.GetVariantSets().HasVariantSet("lighting"):
                sel = world.GetVariantSet("lighting").GetVariantSelection()
                if sel:
                    self.lighting = str(sel)
        robot = stage.GetPrimAtPath(self.robot_path)
        if robot and robot.IsValid():
            aa = robot.GetAttribute("cleaner:activeAttachment")
            if aa and aa.Get():
                self.attachment_type = str(aa.Get())
            wp = self._read_robot_world_pose(stage)
            if wp is not None:
                self.pose = [round(wp[0], 4), round(wp[1], 4), round(wp[2], 2)]
                self._prev_physx_pose = wp
            else:
                tr, rot, _sc, _pv, _ord = UsdGeom.XformCommonAPI(robot).GetXformVectors(0)
                self.pose = [round(float(tr[0]), 4), round(float(tr[1]), 4), round(float(rot[2]), 2)]
        ped = stage.GetPrimAtPath(self.pedestrian_path)
        if ped and ped.IsValid():
            tr, rot, _sc, _pv, _ord = UsdGeom.XformCommonAPI(ped).GetXformVectors(0)
            self._ped_pos = [round(float(tr[0]), 4), round(float(tr[1]), 4), round(float(tr[2]), 4)]
            self._ped_yaw_deg = round(float(rot[2]), 2)
            park_attr = ped.GetAttribute("cleaner:parkPosition")
            park_yaw_attr = ped.GetAttribute("cleaner:parkYawDeg")
            if park_attr and park_attr.Get() is not None:
                pv = park_attr.Get()
                self._ped_park_pos = [round(float(pv[0]), 4), round(float(pv[1]), 4), round(float(pv[2]), 4)]
            elif self.site_id == "street_plaza":
                self._ped_park_pos = list(STREET_PLAZA_PED_PARK_POS)
            else:
                self._ped_park_pos = list(self._ped_pos)
            if park_yaw_attr and park_yaw_attr.Get() is not None:
                self._ped_park_yaw_deg = round(float(park_yaw_attr.Get()), 2)
            elif self.site_id == "street_plaza":
                self._ped_park_yaw_deg = STREET_PLAZA_PED_PARK_YAW_DEG
            else:
                self._ped_park_yaw_deg = self._ped_yaw_deg
        elif self.site_id == "street_plaza":
            self._ped_park_pos = list(STREET_PLAZA_PED_PARK_POS)
            self._ped_park_yaw_deg = STREET_PLAZA_PED_PARK_YAW_DEG
            self._ped_pos = list(STREET_PLAZA_PED_PARK_POS)
            self._ped_yaw_deg = STREET_PLAZA_PED_PARK_YAW_DEG

        self._load_snow_heightfield(stage)
        self._apply_cleaning_deck_visuals(stage, attachment_active=self._compute_module_status()["attachment_active"])

    # ------------------------------------------------------------------
    # Deformable 3D Snow Heightfield (`/World/SnowField/Surface`) &
    # Ballistic Ejecta Particles (`/World/SnowField/EjectaParticles`)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_full_heightfield_normals(height_grid: np.ndarray, step_m: float) -> np.ndarray:
        dH_dy, dH_dx = np.gradient(height_grid.astype(np.float32, copy=False), float(step_m))
        inv_len = 1.0 / np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy + 1.0)
        normals = np.empty((height_grid.shape[0], height_grid.shape[1], 3), dtype=np.float32)
        normals[:, :, 0] = -dH_dx * inv_len
        normals[:, :, 1] = -dH_dy * inv_len
        normals[:, :, 2] = inv_len
        return normals

    def _load_snow_heightfield(self, stage: Any) -> int:
        """Load `/World/SnowField/Surface` heightfield & `/World/SnowField/EjectaParticles` metadata."""
        _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
        self._clear_snow_field_buffers()
        if stage is None:
            return 0
        surf_prim = stage.GetPrimAtPath("/World/SnowField/Surface")
        if not surf_prim or not surf_prim.IsValid():
            return 0
        mesh = UsdGeom.Mesh(surf_prim)
        pts_attr = mesh.GetPointsAttr().Get()
        if pts_attr is None:
            return 0
        pts_np = np.asarray(pts_attr, dtype=np.float32)
        nx_attr = surf_prim.GetAttribute("cleaner:nx")
        ny_attr = surf_prim.GetAttribute("cleaner:ny")
        step_attr = surf_prim.GetAttribute("cleaner:stepM")
        xmin_attr = surf_prim.GetAttribute("cleaner:xMin")
        ymin_attr = surf_prim.GetAttribute("cleaner:yMin")
        cz_attr = surf_prim.GetAttribute("cleaner:clearedZ")
        nx = int(nx_attr.Get()) if (nx_attr and nx_attr.Get() is not None) else 161
        ny = int(ny_attr.Get()) if (ny_attr and ny_attr.Get() is not None) else 113
        if pts_np.shape != (nx * ny, 3):
            return 0
        step_m = float(step_attr.Get()) if (step_attr and step_attr.Get() is not None) else 0.25
        x_min = float(xmin_attr.Get()) if (xmin_attr and xmin_attr.Get() is not None) else float(pts_np[0, 0])
        y_min = float(ymin_attr.Get()) if (ymin_attr and ymin_attr.Get() is not None) else float(pts_np[0, 1])
        cleared_z = float(cz_attr.Get()) if (cz_attr and cz_attr.Get() is not None) else -0.025

        grid3 = pts_np.reshape(ny, nx, 3)
        self._snow_nx = nx
        self._snow_ny = ny
        self._snow_step_m = step_m
        self._snow_x_min = x_min
        self._snow_y_min = y_min
        self._snow_cleared_z = cleared_z
        self._snow_X = np.ascontiguousarray(grid3[:, :, 0], dtype=np.float32)
        self._snow_Y = np.ascontiguousarray(grid3[:, :, 1], dtype=np.float32)
        self._snow_H0 = np.ascontiguousarray(grid3[:, :, 2], dtype=np.float32)
        self._snow_H = self._snow_H0.copy()
        self._snow_initial_mask = self._snow_H0 > 0.02
        self._snow_initial_count = int(np.count_nonzero(self._snow_initial_mask))
        self._snow_points_buf = np.ascontiguousarray(pts_np.copy(), dtype=np.float32)

        nrm_attr = mesh.GetNormalsAttr().Get()
        if nrm_attr is not None and len(nrm_attr) == nx * ny:
            self._snow_normals_buf = np.array(nrm_attr, dtype=np.float32, copy=True).reshape(ny, nx, 3)
        else:
            self._snow_normals_buf = self._compute_full_heightfield_normals(self._snow_H, step_m)

        # Build no-deposit mask protecting DOCK_WINTER, EntranceLanding/EntranceStep, parked Pedestrian01, and outer rim
        X, Y = self._snow_X, self._snow_Y
        no_dep = (X < -19.25) | (X > 19.25) | (Y < -13.25) | (Y > 13.25)
        site_cfg = self._load_site_cfg(self.site_id)
        dock = site_cfg.get("dock_station", {})
        if "x" in dock and "y" in dock:
            dx, dy = float(dock["x"]), float(dock["y"])
            no_dep |= np.hypot(X - dx, Y - dy) <= 3.15
            ax = float(dock.get("approach_x", dx + 2.4))
            ay = float(dock.get("approach_y", dy))
            no_dep |= np.hypot(X - ax, Y - ay) <= 1.95
        # Protect campus entrance portico landing & steps (`x in [-4.4, 2.0], y >= 12.2`) and parked pedestrian
        no_dep |= (X >= -4.4) & (X <= 2.0) & (Y >= 12.2)
        no_dep |= np.hypot(X - self._ped_park_pos[0], Y - self._ped_park_pos[1]) <= 0.95
        self._snow_no_deposit_mask = no_dep

        # Sync EjectaParticles count if present
        ej_prim = stage.GetPrimAtPath("/World/SnowField/EjectaParticles")
        if ej_prim and ej_prim.IsValid():
            cnt_attr = ej_prim.GetAttribute("cleaner:particleCount")
            if cnt_attr and cnt_attr.Get():
                c_val = int(cnt_attr.Get())
                if c_val != self._ejecta_count:
                    self._init_ejecta_seeds(c_val)
            self._hide_ejecta_particles(stage, force=True)

        return self._snow_initial_count

    def _snow_blanket_summary(self) -> dict[str, Any]:
        total = int(self._snow_initial_count)
        if self._snow_H is not None and self._snow_initial_mask is not None and total > 0:
            cleared = int(np.count_nonzero(self._snow_initial_mask & (self._snow_H <= 0.01)))
            pct = round((100.0 * cleared / total), 2)
        else:
            cleared = 0
            pct = 0.0
        return {
            "total": total,
            "cleared": cleared,
            "pct": pct,
            "snow_cut_m3": round(float(self._snow_cut_m3), 4),
            "piles_m3": round(float(self._piles_m3), 4),
        }

    def _mark_snow_dirty(self, iy0: int, iy1: int, ix0: int, ix1: int) -> None:
        self._snow_dirty = True
        if self._snow_dirty_bbox is None:
            self._snow_dirty_bbox = (iy0, iy1, ix0, ix1)
        else:
            b0, b1, c0, c1 = self._snow_dirty_bbox
            self._snow_dirty_bbox = (min(b0, iy0), max(b1, iy1), min(c0, ix0), max(c1, ix1))

    def _relax_snow_pile_region(self, iy0: int, iy1: int, ix0: int, ix1: int, *, iterations: int = 2) -> None:
        """Vectorized local angle-of-repose relaxation so deposited snow forms smooth natural mounds."""
        if self._snow_H is None:
            return
        H = self._snow_H
        ny, nx = self._snow_ny, self._snow_nx
        r0 = max(1, iy0)
        r1 = min(ny - 2, iy1)
        c0 = max(1, ix0)
        c1 = min(nx - 2, ix1)
        if r0 > r1 or c0 > c1:
            return
        max_diff = 0.72 * self._snow_step_m  # ~36 deg natural angle of repose
        no_dep = self._snow_no_deposit_mask
        for _ in range(iterations):
            sub = H[r0 : r1 + 1, c0 : c1 + 1]
            up = H[r0 + 1 : r1 + 2, c0 : c1 + 1]
            dn = H[r0 - 1 : r1, c0 : c1 + 1]
            rt = H[r0 : r1 + 1, c0 + 1 : c1 + 2]
            lt = H[r0 : r1 + 1, c0 - 1 : c1]
            nb_avg = 0.25 * (up + dn + rt + lt)
            # Gentle repose transfer when steeper than max_diff
            excess = np.maximum(0.0, sub - nb_avg - max_diff)
            delta = 0.22 * excess
            # Very mild smoothing on raised piles (>0.16 m) for sculpted rounded crests
            smooth_delta = np.where(sub > 0.16, 0.05 * (nb_avg - sub), 0.0)
            max_z = max(self.SNOW_PILE_MAX_Z_M, float(np.max(sub)))
            updated = np.clip(sub - delta + smooth_delta, self._snow_cleared_z, max_z)
            preserve = sub < 0.0
            if no_dep is not None:
                preserve = preserve | no_dep[r0 : r1 + 1, c0 : c1 + 1]
            updated = np.where(preserve, sub, updated)
            H[r0 : r1 + 1, c0 : c1 + 1] = updated
        self._mark_snow_dirty(max(0, r0 - 1), min(ny - 1, r1 + 1), max(0, c0 - 1), min(nx - 1, c1 + 1))

    def _deposit_snow_gaussian(
        self,
        cx: float,
        cy: float,
        volume_m3: float,
        sigma_m: float,
        *,
        max_z_m: float = 0.55,
        keep_clear_track: tuple[float, float, float, float, float] | None = None,
        protect_cleared: bool = False,
    ) -> tuple[float, float]:
        """Deposit real 3D snow volume around `(cx, cy)` as a smooth Gaussian mound; returns `(added_m3, h_center)`."""
        if self._snow_H is None or self._snow_X is None or self._snow_Y is None or volume_m3 <= 0.0:
            return (0.0, 0.05)
        step = self._snow_step_m
        nx, ny = self._snow_nx, self._snow_ny
        x_min, y_min = self._snow_x_min, self._snow_y_min
        r_dep = max(0.9, 3.0 * float(sigma_m))

        ix0 = max(0, int(math.floor((cx - r_dep - x_min) / step)))
        ix1 = min(nx - 1, int(math.ceil((cx + r_dep - x_min) / step)))
        iy0 = max(0, int(math.floor((cy - r_dep - y_min) / step)))
        iy1 = min(ny - 1, int(math.ceil((cy + r_dep - y_min) / step)))
        if ix0 > ix1 or iy0 > iy1:
            return (0.0, 0.05)

        sub_X = self._snow_X[iy0 : iy1 + 1, ix0 : ix1 + 1]
        sub_Y = self._snow_Y[iy0 : iy1 + 1, ix0 : ix1 + 1]
        sub_H = self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1]

        r2 = (sub_X - float(cx)) ** 2 + (sub_Y - float(cy)) ** 2
        K = np.exp(-r2 / (2.0 * float(sigma_m) * float(sigma_m))).astype(np.float32)
        # Prevent chute overspray (especially during 180 deg U-turns) from re-coating already-cleared cobblestone
        if protect_cleared:
            K = np.where(sub_H <= -0.015, 0.0, K)
        else:
            K = np.where((sub_H <= -0.015) & (K < 0.30), 0.0, K)
        if self._snow_no_deposit_mask is not None:
            K = np.where(self._snow_no_deposit_mask[iy0 : iy1 + 1, ix0 : ix1 + 1], 0.0, K)
        if keep_clear_track is not None:
            trx, try_, tcos, tsin, thw = keep_clear_track
            tdx = sub_X - trx
            tdy = sub_Y - try_
            ty_loc = -tdx * tsin + tdy * tcos
            K = np.where(np.abs(ty_loc) <= thw, 0.0, K)
        K_sum = float(np.sum(K))
        if K_sum <= 1e-6:
            return (0.0, 0.05)

        dz_scale = float(volume_m3) / (K_sum * step * step)
        dz = K * dz_scale
        h_before_pos = np.maximum(0.0, sub_H)
        # If depositing onto bare cleared cobblestone (H < 0), smoothly emerge above z=0
        eff_base = np.where(sub_H < 0.0, np.maximum(sub_H, np.minimum(0.0, sub_H + 2.5 * dz)), sub_H)
        h_after = np.minimum(float(max_z_m), eff_base + dz).astype(np.float32)
        self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1] = h_after
        self._mark_snow_dirty(iy0, iy1, ix0, ix1)
        self._relax_snow_pile_region(iy0, iy1, ix0, ix1, iterations=2)

        h_after_pos = np.maximum(0.0, self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1])
        added_m3 = float(np.sum(np.maximum(0.0, h_after_pos - h_before_pos))) * (step * step)

        c_ix = max(0, min(nx - 1, int(round((cx - x_min) / step))))
        c_iy = max(0, min(ny - 1, int(round((cy - y_min) / step))))
        h_center = float(self._snow_H[c_iy, c_ix])
        return (added_m3, max(0.05, h_center))

    def _compute_chute_nozzle_world_xyz(self, stage: Any) -> tuple[float, float, float]:
        """Return world `(x, y, z)` of `ChuteNozzle` via Xformable.ComputeLocalToWorldTransform."""
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        if stage is not None:
            nozzle_prim = stage.GetPrimAtPath(f"{self.robot_path}/CleaningAttachment/DischargeChute/ChuteNozzle")
            if nozzle_prim and nozzle_prim.IsValid():
                try:
                    mat = UsdGeom.Xformable(nozzle_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    tr = mat.ExtractTranslation()
                    return (float(tr[0]), float(tr[1]), float(tr[2]))
                except Exception:
                    pass
        rx, ry, yaw_deg = self.pose[0], self.pose[1], self.pose[2]
        yaw_rad = math.radians(yaw_deg)
        ca = math.radians(self.chute_angle_deg)
        mx, my, mz = self.CHUTE_MOUNT_LOCAL_XYZ
        ox, oy, oz = self.CHUTE_NOZZLE_OFFSET_LOCAL_XYZ
        lx = mx + ox * math.cos(ca) - oy * math.sin(ca)
        ly = my + ox * math.sin(ca) + oy * math.cos(ca)
        lz = mz + oz
        wx = rx + lx * math.cos(yaw_rad) - ly * math.sin(yaw_rad)
        wy = ry + lx * math.sin(yaw_rad) + ly * math.cos(yaw_rad)
        return (wx, wy, lz)

    def _hide_ejecta_particles(self, stage: Any, *, force: bool = False) -> None:
        if not self._ejecta_visible and not force:
            return
        self._ejecta_visible = False
        if stage is None:
            return
        _Gf, _Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, Vt = import_pxr()
        ej_prim = stage.GetPrimAtPath("/World/SnowField/EjectaParticles")
        if not ej_prim or not ej_prim.IsValid():
            return
        inst = UsdGeom.PointInstancer(ej_prim)
        parked = np.zeros((self._ejecta_count, 3), dtype=np.float32)
        parked[:, 2] = -5.0
        with Usd.EditContext(stage, self._session_layer(stage)):
            UsdGeom.Imageable(ej_prim).MakeInvisible()
            inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(parked))

    def _update_ejecta_particles(
        self,
        stage: Any,
        dt: float,
        nozzle_xyz: tuple[float, float, float],
        land_xyz: tuple[float, float, float],
    ) -> None:
        if stage is None:
            return
        Gf, _Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, Vt = import_pxr()
        ej_prim = stage.GetPrimAtPath("/World/SnowField/EjectaParticles")
        if not ej_prim or not ej_prim.IsValid():
            return

        jet_freq = 2.35 if self.cleaning_mode == "turbo" else 1.85
        self._ejecta_phase_s = (self._ejecta_phase_s + max(0.0, float(dt)) * jet_freq) % 1000.0
        self._ejecta_usd_accum_s += max(0.0, float(dt))
        # Throttle PointInstancer USD mutations to ~18 Hz once visible (preserves smooth 3D arc & high RTX FPS)
        if self._ejecta_visible and self._ejecta_usd_accum_s < 0.055 and dt > 0.0:
            return
        self._ejecta_usd_accum_s = 0.0
        u = np.mod(self._ejecta_u0 + self._ejecta_phase_s * self._ejecta_speed_mul, 1.0).astype(np.float32)

        p0 = np.asarray(nozzle_xyz, dtype=np.float32)
        p1 = np.asarray(land_xyz, dtype=np.float32)
        pos = p0[None, :] * (1.0 - u[:, None]) + p1[None, :] * u[:, None]

        # Parabolic ballistic arc with +0.85 m apex above the chord
        arc_z = (4.0 * 0.85 * u * (1.0 - u)).astype(np.float32)
        pos[:, 2] += arc_z

        # Turbulent fan spread widening from chute nozzle (u=0) toward landing mound (u=1)
        dx_h = float(p1[0] - p0[0])
        dy_h = float(p1[1] - p0[1])
        h_len = math.hypot(dx_h, dy_h) or 1.0
        fwd_x, fwd_y = dx_h / h_len, dy_h / h_len
        side_x, side_y = -fwd_y, fwd_x
        spread = (0.03 + 0.34 * (u ** 1.25)).astype(np.float32)
        lat = spread * self._ejecta_lat_seed
        lon = 0.14 * spread * self._ejecta_lon_seed
        vert = 0.50 * spread * self._ejecta_vert_seed
        pos[:, 0] += side_x * lat + fwd_x * lon
        pos[:, 1] += side_y * lat + fwd_y * lon
        pos[:, 2] = np.maximum(0.02, pos[:, 2] + vert)

        # Clump scales in [0.036, 0.062] m (crisp 7-12 cm diameter snow clumps within contract <= 0.062 m)
        r_clump = np.clip(0.036 + 0.018 * (u ** 0.75) + 0.008 * self._ejecta_size_seed, 0.036, 0.062).astype(np.float32)
        scales = np.empty((self._ejecta_count, 3), dtype=np.float32)
        scales[:, 0] = r_clump
        scales[:, 1] = r_clump * 0.92
        scales[:, 2] = r_clump * 0.86

        # Tumbling clump orientations
        ang = (u * self._ejecta_tumble_rate).astype(np.float32)
        half = 0.5 * ang
        c_h = np.cos(half)
        s_h = np.sin(half)
        quats = [
            Gf.Quath(
                float(c_h[i]),
                float(self._ejecta_tumble_axis[i, 0] * s_h[i]),
                float(self._ejecta_tumble_axis[i, 1] * s_h[i]),
                float(self._ejecta_tumble_axis[i, 2] * s_h[i]),
            )
            for i in range(self._ejecta_count)
        ]

        bmin = pos.min(axis=0) - 0.12
        bmax = pos.max(axis=0) + 0.12
        inst = UsdGeom.PointInstancer(ej_prim)
        with Usd.EditContext(stage, self._session_layer(stage)):
            UsdGeom.Imageable(ej_prim).MakeVisible()
            inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(pos))
            inst.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))
            inst.GetOrientationsAttr().Set(Vt.QuathArray(quats))
            inst.GetExtentAttr().Set(
                Vt.Vec3fArray([
                    Gf.Vec3f(float(bmin[0]), float(bmin[1]), float(bmin[2])),
                    Gf.Vec3f(float(bmax[0]), float(bmax[1]), float(bmax[2])),
                ])
            )
        self._ejecta_visible = True

    def _flush_snow_heightfield_to_usd(self, stage: Any, *, full_normals: bool = False) -> bool:
        """Vectorized batched flush of modified heightfield points & local normals to USD session layer."""
        if stage is None or self._snow_H is None or self._snow_points_buf is None or self._snow_normals_buf is None:
            return False
        if not self._snow_dirty and not full_normals:
            return False
        Gf, _Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, Vt = import_pxr()
        surf_prim = stage.GetPrimAtPath("/World/SnowField/Surface")
        if not surf_prim or not surf_prim.IsValid():
            return False

        H = self._snow_H
        nx, ny, step = self._snow_nx, self._snow_ny, self._snow_step_m
        self._snow_points_buf[:, 2] = H.ravel()

        if full_normals or self._snow_dirty_bbox is None:
            self._snow_normals_buf = self._compute_full_heightfield_normals(H, step)
        else:
            iy0, iy1, ix0, ix1 = self._snow_dirty_bbox
            r0 = max(0, iy0 - 1)
            r1 = min(ny - 1, iy1 + 1)
            c0 = max(0, ix0 - 1)
            c1 = min(nx - 1, ix1 + 1)

            cols = np.arange(c0, c1 + 1, dtype=np.int32)
            c_left = np.maximum(0, cols - 1)
            c_right = np.minimum(nx - 1, cols + 1)
            dx_span = np.maximum(1e-5, (c_right - c_left) * step).astype(np.float32)[None, :]
            dH_dx = (H[r0 : r1 + 1, c_right] - H[r0 : r1 + 1, c_left]) / dx_span

            rows = np.arange(r0, r1 + 1, dtype=np.int32)
            r_down = np.maximum(0, rows - 1)
            r_up = np.minimum(ny - 1, rows + 1)
            dy_span = np.maximum(1e-5, (r_up - r_down) * step).astype(np.float32)[:, None]
            dH_dy = (H[r_up, c0 : c1 + 1] - H[r_down, c0 : c1 + 1]) / dy_span

            inv_len = 1.0 / np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy + 1.0)
            n_sub = self._snow_normals_buf[r0 : r1 + 1, c0 : c1 + 1]
            n_sub[:, :, 0] = -dH_dx * inv_len
            n_sub[:, :, 1] = -dH_dy * inv_len
            n_sub[:, :, 2] = inv_len

        mesh = UsdGeom.Mesh(surf_prim)
        z_min = float(np.min(H))
        z_max = max(0.60, float(np.max(H)))
        x_max = self._snow_x_min + (nx - 1) * step
        y_max = self._snow_y_min + (ny - 1) * step
        with Usd.EditContext(stage, self._session_layer(stage)):
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(self._snow_points_buf))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(self._snow_normals_buf.reshape(-1, 3)))
            mesh.GetExtentAttr().Set(
                Vt.Vec3fArray([
                    Gf.Vec3f(float(self._snow_x_min), float(self._snow_y_min), z_min),
                    Gf.Vec3f(float(x_max), float(y_max), z_max),
                ])
            )
        self._snow_dirty = False
        self._snow_dirty_bbox = None
        self._snow_flush_accum_s = 0.0
        return True

    def _step_snow_heightfield_and_ejecta(self, stage: Any, dt: float, *, att_active: bool) -> float:
        """Carve snow track under front bucket, deposit real 3D snow piles / berms, and animate ejecta stream.

        Strict forward-motion interlock: snow is cut and thrown ONLY when `att_active == True`
        AND the robot is moving forward (`self.vx > 0.08 m/s`). Turning in place (`vx <= 0.08`)
        or standing still cuts 0 snow, grows 0 piles, and immediately hides `EjectaParticles`.
        """
        if self.site_id != "street_plaza" or stage is None:
            self._hide_ejecta_particles(stage)
            return 0.0
        if self._snow_H is None:
            if stage.GetPrimAtPath("/World/SnowField/Surface").IsValid():
                self._load_snow_heightfield(stage)
            if self._snow_H is None:
                self._hide_ejecta_particles(stage)
                return 0.0

        forward_clearing = bool(
            att_active
            and self.attachment_type == "snow_plow_auger"
            and self.cleaning_mode in ("snow_plow", "snow_blower", "turbo")
            and self.vx > self.SNOW_CUT_MIN_VX_MPS
        )
        if not forward_clearing:
            self._last_snow_cut_elapsed_s = 999.0
            self._hide_ejecta_particles(stage)
            if self._snow_dirty:
                self._flush_snow_heightfield_to_usd(stage)
            return 0.0

        rx, ry, yaw_deg = self.pose[0], self.pose[1], self.pose[2]
        yaw_rad = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        step = self._snow_step_m
        nx, ny = self._snow_nx, self._snow_ny
        x_min, y_min = self._snow_x_min, self._snow_y_min
        cleared_z = self._snow_cleared_z

        # Local grid sub-window covering robot+bucket [-0.58..1.12] x [-0.76..0.76]
        bx = rx + 0.27 * cos_y
        by = ry + 0.27 * sin_y
        r_win = 1.45
        ix0 = max(0, int(math.floor((bx - r_win - x_min) / step)))
        ix1 = min(nx - 1, int(math.ceil((bx + r_win - x_min) / step)))
        iy0 = max(0, int(math.floor((by - r_win - y_min) / step)))
        iy1 = min(ny - 1, int(math.ceil((by + r_win - y_min) / step)))

        dV = 0.0
        if ix0 <= ix1 and iy0 <= iy1:
            sub_X = self._snow_X[iy0 : iy1 + 1, ix0 : ix1 + 1]
            sub_Y = self._snow_Y[iy0 : iy1 + 1, ix0 : ix1 + 1]
            sub_H = self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1]

            dx = sub_X - rx
            dy = sub_Y - ry
            x_loc = dx * cos_y + dy * sin_y
            y_loc = -dx * sin_y + dy * cos_y
            abs_y = np.abs(y_loc)

            in_x = (x_loc >= self.SNOW_BUCKET_X_MIN_M) & (x_loc <= self.SNOW_BUCKET_X_MAX_M)
            has_snow = sub_H > 0.0
            # Never accidentally carve impassable snow walls (> 0.65 m)
            wall_guard = np.zeros_like(has_snow, dtype=bool)
            for haz in self._deep_snow_hazards.values():
                if haz.get("kind") == "wall" or float(haz.get("depth_m", 0.0)) > 0.65:
                    hr = float(haz.get("radius_m", 1.35))
                    wall_guard |= ((sub_X - float(haz["x"])) ** 2 + (sub_Y - float(haz["y"])) ** 2) <= (hr * hr)
            has_snow = has_snow & (~wall_guard)
            hw = self.SNOW_BUCKET_HALF_WIDTH_M
            sh_w = self.SNOW_BUCKET_SHOULDER_WIDTH_M
            center_mask = in_x & (abs_y <= hw) & has_snow
            shoulder_mask = in_x & (abs_y > hw) & (abs_y <= (hw + sh_w)) & has_snow

            if np.any(center_mask) or np.any(shoulder_mask):
                h_old_pos = np.maximum(0.0, sub_H)
                h_updated = sub_H.copy()
                h_updated[center_mask] = cleared_z
                if np.any(shoulder_mask):
                    u_sh = (abs_y[shoulder_mask] - hw) / max(1e-4, sh_w)
                    s_sh = u_sh * u_sh * (3.0 - 2.0 * u_sh)
                    h_sh = cleared_z + s_sh * (sub_H[shoulder_mask] - cleared_z)
                    h_updated[shoulder_mask] = np.minimum(sub_H[shoulder_mask], h_sh)
                h_new_pos = np.maximum(0.0, h_updated)
                dV = float(np.sum(np.maximum(0.0, h_old_pos - h_new_pos))) * (step * step)
                self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1] = h_updated
                self._mark_snow_dirty(iy0, iy1, ix0, ix1)
                self._snow_cut_m3 += dV

        # Compute landing coordinates for snow_blower / turbo
        throw_ang = yaw_rad + math.radians(self.chute_angle_deg)
        x_land = max(-19.2, min(19.2, rx + self.SNOW_THROW_DIST_M * math.cos(throw_ang)))
        y_land = max(-13.2, min(13.2, ry + self.SNOW_THROW_DIST_M * math.sin(throw_ang)))
        # Keep landing center off EntranceLanding & DOCK_WINTER pad
        if -4.5 <= x_land <= 2.1 and y_land > 12.0:
            y_land = 11.95
        site_cfg = self._load_site_cfg(self.site_id)
        dock = site_cfg.get("dock_station", {})
        if "x" in dock and "y" in dock:
            ddx = x_land - float(dock["x"])
            ddy = y_land - float(dock["y"])
            ddist = math.hypot(ddx, ddy)
            if ddist < 3.25:
                scale_push = 3.45 / max(0.05, ddist)
                x_land = max(-19.2, min(19.2, float(dock["x"]) + ddx * scale_push))
                y_land = max(-13.2, min(13.2, float(dock["y"]) + ddy * scale_push))

        if dV > 1e-4:
            self._last_snow_cut_elapsed_s = 0.0
            if self.cleaning_mode in ("snow_blower", "turbo"):
                # During sharp U-turns, if nominal chute throw aims at already-cleared pavement, deflect to snow side
                c_ix0 = max(0, min(nx - 1, int(round((x_land - x_min) / step))))
                c_iy0 = max(0, min(ny - 1, int(round((y_land - y_min) / step))))
                if float(self._snow_H[c_iy0, c_ix0]) <= -0.015:
                    alt_ang = yaw_rad - math.radians(self.chute_angle_deg)
                    ax_land = max(-19.2, min(19.2, rx + self.SNOW_THROW_DIST_M * math.cos(alt_ang)))
                    ay_land = max(-13.2, min(13.2, ry + self.SNOW_THROW_DIST_M * math.sin(alt_ang)))
                    a_ix = max(0, min(nx - 1, int(round((ax_land - x_min) / step))))
                    a_iy = max(0, min(ny - 1, int(round((ay_land - y_min) / step))))
                    if float(self._snow_H[a_iy, a_ix]) > -0.015:
                        x_land, y_land = ax_land, ay_land
                added_m3, h_land = self._deposit_snow_gaussian(
                    x_land,
                    y_land,
                    dV * self.SNOW_THROW_FLUFF_FACTOR,
                    self.SNOW_THROW_SIGMA_M,
                    max_z_m=self.SNOW_PILE_MAX_Z_M,
                    protect_cleared=True,
                )
                self._piles_m3 += added_m3
                self._ejecta_last_land_xyz = (x_land, y_land, max(0.05, h_land))
            elif self.cleaning_mode == "snow_plow":
                # Push cut snow into real lateral berms alongside the plow track (y_local ~ ±0.82 m)
                total_berm_vol = dV * 1.30
                if abs(self.chute_angle_deg) > 10.0:
                    # Directional sidecast: push 100% toward the uncleared side (never re-bury cleared lanes!)
                    pref_sign = 1.0 if self.chute_angle_deg > 0.0 else -1.0
                    sides = ((pref_sign * 0.82, 1.0),)
                else:
                    sides = ((0.78, 0.50), (-0.78, 0.50))
                track_guard = (rx, ry, cos_y, sin_y, self.SNOW_BUCKET_HALF_WIDTH_M + 0.03)
                for y_side, frac in sides:
                    bx_side = max(-19.2, min(19.2, rx + 0.65 * cos_y - y_side * sin_y))
                    by_side = max(-13.2, min(13.2, ry + 0.65 * sin_y + y_side * cos_y))
                    added_side, _ = self._deposit_snow_gaussian(
                        bx_side,
                        by_side,
                        total_berm_vol * frac,
                        0.24,
                        max_z_m=0.48,
                        keep_clear_track=track_guard,
                    )
                    self._piles_m3 += added_side
        else:
            self._last_snow_cut_elapsed_s += max(0.0, float(dt))

        # Animate or hide ballistic snow ejecta particles
        show_ejecta = bool(
            self.cleaning_mode in ("snow_blower", "turbo")
            and self._last_snow_cut_elapsed_s <= self.SNOW_EJECTA_TAIL_S
        )
        if show_ejecta:
            nozzle_xyz = self._compute_chute_nozzle_world_xyz(stage)
            if self._ejecta_last_land_xyz is not None:
                land_xyz = self._ejecta_last_land_xyz
            else:
                c_ix = max(0, min(nx - 1, int(round((x_land - x_min) / step))))
                c_iy = max(0, min(ny - 1, int(round((y_land - y_min) / step))))
                land_xyz = (x_land, y_land, max(0.05, float(self._snow_H[c_iy, c_ix])))
            self._update_ejecta_particles(stage, dt, nozzle_xyz, land_xyz)
        else:
            self._hide_ejecta_particles(stage)

        # Batched ~9 Hz USD heightfield flush (only when dirty!)
        self._snow_flush_accum_s += max(0.0, float(dt))
        if self._snow_dirty and self._snow_flush_accum_s >= self._snow_flush_interval_s:
            self._flush_snow_heightfield_to_usd(stage)
        return dV

    # ------------------------------------------------------------------
    # Stage 5: Deep Snow Hazards (drift 0.50m / wall 0.95m) & Crowd (1..5)
    # ------------------------------------------------------------------
    def _deep_snow_hazards_list(self) -> list[dict[str, Any]]:
        return [
            {
                "id": str(h["id"]),
                "x": round(float(h["x"]), 3),
                "y": round(float(h["y"]), 3),
                "radius_m": round(float(h["radius_m"]), 3),
                "depth_m": round(float(h["depth_m"]), 3),
                "kind": str(h["kind"]),
            }
            for h in self._deep_snow_hazards.values()
        ]

    def _apply_deep_snow_hazard_to_grid(self, hazard: dict[str, Any]) -> bool:
        """Raise snow directly on the 161x113 heightfield for a drift (0.50m) or wall (0.95m)."""
        if self._snow_H is None or self._snow_X is None or self._snow_Y is None:
            return False
        cx = float(hazard["x"])
        cy = float(hazard["y"])
        rad = max(0.55, float(hazard["radius_m"]))
        depth = max(0.18, min(1.80, float(hazard["depth_m"])))
        kind = str(hazard.get("kind", "drift"))
        step = self._snow_step_m
        nx, ny = self._snow_nx, self._snow_ny
        x_min, y_min = self._snow_x_min, self._snow_y_min

        r_ext = rad * 1.45
        ix0 = max(0, int(math.floor((cx - r_ext - x_min) / step)))
        ix1 = min(nx - 1, int(math.ceil((cx + r_ext - x_min) / step)))
        iy0 = max(0, int(math.floor((cy - r_ext - y_min) / step)))
        iy1 = min(ny - 1, int(math.ceil((cy + r_ext - y_min) / step)))
        if ix0 > ix1 or iy0 > iy1:
            return False

        sub_X = self._snow_X[iy0 : iy1 + 1, ix0 : ix1 + 1]
        sub_Y = self._snow_Y[iy0 : iy1 + 1, ix0 : ix1 + 1]
        sub_H = self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1]
        r = np.hypot(sub_X - cx, sub_Y - cy)

        if kind == "wall" or depth > 0.65:
            # Steep flat-topped snow wall / embankment exceeding robot height
            u = r / max(0.25, rad * 0.82)
            profile = np.exp(-np.power(u, 4.0)).astype(np.float32)
        else:
            # Sculpted wind-packed deep snow drift (0.30..0.65 m)
            sigma = max(0.30, rad * 0.65)
            profile = np.exp(-(r * r) / (2.0 * sigma * sigma)).astype(np.float32)

        target_h = np.maximum(sub_H, (self._snow_cleared_z + profile * (depth - self._snow_cleared_z)).astype(np.float32))
        if self._snow_no_deposit_mask is not None:
            # Protect heated dock pad & entrance stairs while still raising plaza snow
            target_h = np.where(self._snow_no_deposit_mask[iy0 : iy1 + 1, ix0 : ix1 + 1], sub_H, target_h)
        self._snow_H[iy0 : iy1 + 1, ix0 : ix1 + 1] = target_h
        self._mark_snow_dirty(iy0, iy1, ix0, ix1)
        return True

    def _sync_deep_snow_wall_collider(self, stage: Any, hazard: dict[str, Any], *, remove: bool = False) -> None:
        if stage is None:
            return
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        hid = str(hazard["id"])
        col_path = f"/World/SnowField/DeepSnowColliders/{hid}"
        session = self._session_layer(stage)
        with Usd.EditContext(stage, session):
            if remove:
                if session.GetPrimAtPath(col_path):
                    stage.RemovePrim(col_path)
                return
            if hazard.get("kind") == "wall" or float(hazard.get("depth_m", 0.0)) > 0.65:
                stage.DefinePrim("/World/SnowField/DeepSnowColliders", "Scope")
                rad = max(0.5, float(hazard.get("radius_m", 1.35)))
                depth = max(0.70, float(hazard.get("depth_m", 0.95)))
                col = uv_box_mesh(
                    stage,
                    col_path,
                    (float(hazard["x"]), float(hazard["y"]), depth * 0.5),
                    (rad * 1.45, rad * 1.45, depth),
                    None,
                    solid=True,
                )
                UsdGeom.Imageable(col).MakeInvisible()

    def _ensure_crowd_actor_prim(self, stage: Any, actor_id: str) -> Any:
        prim_path = f"/World/Actors/{actor_id}"
        prim = stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            return prim
        _Gf, Sdf, Usd, *_ = import_pxr()
        park_pos, park_yaw = STREET_PLAZA_CROWD_PARK_POSES.get(actor_id, ((-7.2, 12.2, 0.0), -90.0))
        shared_anims = f"{self.pedestrian_path}/Animations"
        with Usd.EditContext(stage, self._session_layer(stage)):
            stage.DefinePrim("/World/Actors", "Scope")
            prim = add_pedestrian_actor(
                stage,
                prim_path=prim_path,
                position=park_pos,
                yaw_deg=park_yaw,
                active=False,
                animation="idle",
                shared_anims_scope=shared_anims,
                visible=False,
                collision_enabled=False,
            )
            prim.CreateAttribute("cleaner:parkPosition", Sdf.ValueTypeNames.Double3, custom=True).Set(
                import_pxr()[0].Vec3d(*park_pos)
            )
            prim.CreateAttribute("cleaner:parkYawDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(park_yaw))
        return prim

    def _crowd_pedestrians_snapshot(self) -> list[dict[str, Any]]:
        rx, ry = float(self.pose[0]), float(self.pose[1])
        out: list[dict[str, Any]] = []
        if self._crowd:
            for actor_id in sorted(self._crowd.keys()):
                rec = self._crowd[actor_id]
                pos = rec["pos"]
                px, py = float(pos[0]), float(pos[1])
                active = bool(rec.get("active", True))
                dist = round(math.hypot(px - rx, py - ry), 3) if active else None
                out.append({
                    "id": actor_id,
                    "x": round(px, 3),
                    "y": round(py, 3),
                    "yaw_deg": round(float(rec.get("yaw_deg", 0.0)), 2),
                    "distance_m": dist,
                    "active": active,
                })
            return out
        if self._ped_running:
            px, py = float(self._ped_pos[0]), float(self._ped_pos[1])
            out.append({
                "id": Path(self.pedestrian_path).name or "Pedestrian01",
                "x": round(px, 3),
                "y": round(py, 3),
                "yaw_deg": round(float(self._ped_yaw_deg), 2),
                "distance_m": round(math.hypot(px - rx, py - ry), 3),
                "active": True,
            })
        return out

    def _min_active_pedestrian_distance(self) -> float | None:
        rx, ry = float(self.pose[0]), float(self.pose[1])
        best: float | None = None
        if self._crowd:
            for rec in self._crowd.values():
                if not rec.get("active", True):
                    continue
                d = math.hypot(float(rec["pos"][0]) - rx, float(rec["pos"][1]) - ry)
                if best is None or d < best:
                    best = d
        elif self._ped_running:
            best = math.hypot(float(self._ped_pos[0]) - rx, float(self._ped_pos[1]) - ry)
        return best

    def _has_rear_pedestrian_within(self, max_dist_m: float | None = None) -> bool:
        limit = self.PEDESTRIAN_STOP_DIST_M if max_dist_m is None else float(max_dist_m)
        rx, ry, yaw_deg = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
        positions: list[tuple[float, float]] = []
        if self._crowd:
            for rec in self._crowd.values():
                if rec.get("active", True):
                    positions.append((float(rec["pos"][0]), float(rec["pos"][1])))
        elif self._ped_running:
            positions.append((float(self._ped_pos[0]), float(self._ped_pos[1])))
        for px, py in positions:
            d = math.hypot(px - rx, py - ry)
            if d < limit:
                rel_deg = _wrap_angle_deg(math.degrees(math.atan2(py - ry, px - rx)) - yaw_deg)
                if abs(rel_deg) >= 90.0 or d < 0.85:
                    return True
        return False

    def _clear_crowd_unlocked(self, stage: Any | None) -> None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        self._crowd = {}
        self._ped_running = False
        self._ped_phase = "parked"
        self._ped_clip = "Idle"
        self._ped_pos = list(self._ped_park_pos)
        self._ped_yaw_deg = float(self._ped_park_yaw_deg)
        if stage is not None:
            session = self._session_layer(stage)
            with Usd.EditContext(stage, session):
                for idx, actor_id in enumerate(CROWD_ACTOR_IDS):
                    p_path = f"/World/Actors/{actor_id}"
                    ped = stage.GetPrimAtPath(p_path)
                    if not ped or not ped.IsValid():
                        continue
                    live_anim_path = f"{p_path}/Animations/LivePose"
                    skel_path = f"{p_path}/{SKELETON_REL_PATH}"
                    if session.GetPrimAtPath(live_anim_path):
                        stage.RemovePrim(live_anim_path)
                    skel_spec = session.GetPrimAtPath(skel_path)
                    if skel_spec is not None and "skel:animationSource" in skel_spec.properties:
                        skel_spec.RemoveProperty(skel_spec.properties["skel:animationSource"])
                    if idx == 0:
                        park_pos = tuple(self._ped_park_pos)
                        park_yaw = float(self._ped_park_yaw_deg)
                        vis, col = True, True
                    else:
                        park_pos, park_yaw = STREET_PLAZA_CROWD_PARK_POSES.get(actor_id, ((-8.2, 12.2, 0.0), -90.0))
                        vis, col = False, False
                    xf = UsdGeom.XformCommonAPI(ped)
                    xf.SetTranslate(Gf.Vec3d(float(park_pos[0]), float(park_pos[1]), 0.0))
                    xf.SetRotate(Gf.Vec3f(0.0, 0.0, park_yaw))
                    a_attr = ped.GetAttribute("cleaner:active")
                    if a_attr:
                        a_attr.Set(False)
                    set_pedestrian_visibility_and_collision(stage, p_path, visible=vis, collision_enabled=col)
                    try:
                        set_pedestrian_animation(stage, "idle", prim_path=p_path)
                    except Exception:
                        pass
        self._last_lidar_pose = None

    def _session_layer(self, stage: Any) -> Any:
        return stage.GetSessionLayer() or stage.GetRootLayer()

    # ------------------------------------------------------------------
    # Stage 6: 4-Camera USD Prim Helper, 0.5 s Safety Watchdog, 4WD Wheel Slip
    # ------------------------------------------------------------------
    @property
    def watchdog_ok(self) -> bool:
        with self._lock:
            return bool(self._watchdog_ok)

    @property
    def watchdog_age_ms(self) -> float:
        with self._lock:
            return float(self._watchdog_age_ms)

    def _reset_watchdog_unlocked(self) -> None:
        self._watchdog_armed = False
        self._watchdog_tripped = False
        self._watchdog_ok = True
        self._watchdog_last_feed_mono = None
        self._watchdog_age_ms = 0.0

    def _feed_watchdog_unlocked(
        self,
        now_monotonic: float | None = None,
        *,
        arm: bool | None = None,
    ) -> None:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        self._watchdog_tripped = False
        self._watchdog_ok = True
        self._watchdog_age_ms = 0.0
        if arm is not None:
            self._watchdog_armed = bool(arm)
        if self._watchdog_armed:
            self._watchdog_last_feed_mono = now
        else:
            self._watchdog_last_feed_mono = None

    def feed_watchdog(
        self,
        now_monotonic: float | None = None,
        *,
        arm: bool | None = None,
    ) -> dict[str, Any]:
        """Reset/feed the 0.5 s hardware safety watchdog (accepts injectable monotonic clock)."""
        with self._lock:
            self._feed_watchdog_unlocked(now_monotonic=now_monotonic, arm=arm)
            return {
                "watchdog_ok": bool(self._watchdog_ok),
                "watchdog_age_ms": float(self._watchdog_age_ms),
                "armed": bool(self._watchdog_armed),
            }

    def check_watchdog(
        self,
        now_monotonic: float | None = None,
        *,
        stage: Any | None = None,
    ) -> bool:
        """Evaluate 0.5 s streaming-velocity watchdog; trips hard STOP & disengages attachment on timeout."""
        with self._lock:
            now = time.monotonic() if now_monotonic is None else float(now_monotonic)
            if self._watchdog_tripped:
                self._watchdog_ok = False
                if self._watchdog_last_feed_mono is not None:
                    elapsed_ms = max(0.0, (now - self._watchdog_last_feed_mono) * 1000.0)
                    self._watchdog_age_ms = round(
                        max(self._watchdog_age_ms, self.watchdog_timeout_s * 1000.0, elapsed_ms), 1
                    )
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0
                return False

            if not self._watchdog_armed:
                self._watchdog_ok = True
                self._watchdog_age_ms = 0.0
                return True

            ref_mono = self._watchdog_last_feed_mono if self._watchdog_last_feed_mono is not None else now
            elapsed_s = max(0.0, now - ref_mono)
            self._watchdog_age_ms = round(elapsed_s * 1000.0, 1)
            if elapsed_s >= self.watchdog_timeout_s:
                self._watchdog_tripped = True
                self._watchdog_armed = False
                self._watchdog_ok = False
                self._watchdog_age_ms = round(max(self.watchdog_timeout_s * 1000.0, elapsed_s * 1000.0), 1)
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0
                self._drive_goal = None
                self._drive_pass_through = False
                self._drive_pivoting = False
                self._drive_aligning_yaw = False
                self._pass_through_coast_s = 0.0
                self._pass_through_coast_vx = 0.0
                self._drive_status = "watchdog_stop"
                self._last_attachment_active = False
                st = stage if stage is not None else self.get_stage()
                if st is not None:
                    self._apply_wheel_drives(st, 0.0, 0.0, use_skid_steer_scale=self._is_physx_active())
                    self._apply_cleaning_deck_visuals(st, attachment_active=False, force=True)
                    self._apply_led_color(st, "red")
                    self._hide_ejecta_particles(st)
                else:
                    self.led_color = "red"
                return False

            self._watchdog_ok = True
            return True

    def _ensure_camera_prim(self, stage: Any | None, cam_role: str) -> str | None:
        """Ensure PerceptionDeck USD Camera prim exists on session layer without touching any RenderProduct."""
        cam = str(cam_role).strip().lower()
        if cam not in VALID_CAMERAS:
            return None
        spec = _CAMERA_SPECS[cam]
        sensors_path = f"{self.robot_path}/PerceptionDeck/Sensors/{spec['name']}"
        direct_path = f"{self.robot_path}/PerceptionDeck/{spec['name']}"
        if stage is None:
            return sensors_path
        for cand in (sensors_path, direct_path):
            prim = stage.GetPrimAtPath(cand)
            if prim and prim.IsValid():
                return cand
        pd_prim = stage.GetPrimAtPath(f"{self.robot_path}/PerceptionDeck")
        if not pd_prim or not pd_prim.IsValid():
            return None
        Gf, Sdf, Usd, UsdGeom, *_ = import_pxr()
        with Usd.EditContext(stage, self._session_layer(stage)):
            stage.DefinePrim(f"{self.robot_path}/PerceptionDeck/Sensors", "Xform")
            cam_prim = UsdGeom.Camera.Define(stage, sensors_path)
            xf = UsdGeom.Xformable(cam_prim)
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Vec3d(*[float(v) for v in spec["mount_xyz"]])
            )
            qw, qx, qy, qz = camera_orientation_wxyz(float(spec["pitch_deg"]), float(spec["yaw_deg"]))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
            h_ap = 36.0
            w_px, h_px = int(spec["resolution"][0]), int(spec["resolution"][1])
            v_ap = h_ap * (float(h_px) / max(1.0, float(w_px)))
            focal = focal_length_for_hfov(float(spec["hfov_deg"]), h_ap)
            cam_prim.CreateProjectionAttr("perspective")
            cam_prim.CreateHorizontalApertureAttr(h_ap)
            cam_prim.CreateVerticalApertureAttr(v_ap)
            cam_prim.CreateFocalLengthAttr(focal)
            cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.05, 80.0))
            p = cam_prim.GetPrim()
            p.CreateAttribute("cleaner:yawDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(spec["yaw_deg"]))
            p.CreateAttribute("cleaner:pitchDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(spec["pitch_deg"]))
            p.CreateAttribute("cleaner:hfovDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(spec["hfov_deg"]))
            p.CreateAttribute("cleaner:resolution", Sdf.ValueTypeNames.Int2, custom=True).Set(Gf.Vec2i(w_px, h_px))
            p.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(5.0)
            p.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(100.0)
            p.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float).Set(0.02)
            p.CreateAttribute("exposure:responsivity", Sdf.ValueTypeNames.Float).Set(1.1026709)
        return sensors_path

    def _compute_wheel_slip_pct(self, stage: Any | None = None) -> float:
        """Compute 4WD wheel slip percentage strictly clamped in [0.0, 45.0]%."""
        if self.estop_active or (not self._watchdog_ok) or (abs(self.vx) <= 0.03 and abs(self.wz) <= 0.05):
            return 0.0
        speed_ratio = min(1.0, abs(self.vx) / 1.5)
        turn_ratio = min(1.0, abs(self.wz) / 2.0)
        motion_factor = min(1.0, 0.55 * speed_ratio + 0.45 * turn_ratio + 0.20)

        rx, ry = float(self.pose[0]), float(self.pose[1])
        on_ice = False
        on_wet = False
        on_deep_bite = False

        for haz in self._deep_snow_hazards.values():
            depth = float(haz.get("depth_m", 0.50))
            rad = float(haz.get("radius_m", 1.25))
            if 0.30 < depth <= 0.65 and math.hypot(float(haz["x"]) - rx, float(haz["y"]) - ry) <= rad + 1.1:
                on_deep_bite = True
                break

        st = stage if stage is not None else self.get_stage()
        if st is not None:
            _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
            t_root = st.GetPrimAtPath("/World/Targets")
            if t_root and t_root.IsValid():
                for child in t_root.GetChildren():
                    c_attr = child.GetAttribute("cleaner:cleared")
                    if c_attr and bool(c_attr.Get()):
                        continue
                    k_attr = child.GetAttribute("cleaner:kind")
                    kind = str(k_attr.Get()) if (k_attr and k_attr.Get()) else ""
                    if kind not in ("ice_patch", "wet_snow", "wet_hazard"):
                        continue
                    tr, *_ = UsdGeom.XformCommonAPI(child).GetXformVectors(0)
                    r_attr = child.GetAttribute("cleaner:radiusM")
                    rad = float(r_attr.Get()) if (r_attr and r_attr.Get()) else 0.9
                    if math.hypot(float(tr[0]) - rx, float(tr[1]) - ry) <= rad + 0.65:
                        if kind == "ice_patch":
                            on_ice = True
                        else:
                            on_wet = True

        if on_ice:
            slip = 30.0 + 13.5 * motion_factor
        elif on_deep_bite:
            slip = 21.0 + 11.5 * motion_factor
        elif on_wet:
            slip = 15.0 + 8.0 * motion_factor
        elif self.site_id == "campus_hall":
            slip = 1.2 + 1.6 * motion_factor
        else:
            slip = 2.4 + 4.0 * motion_factor
        return round(max(0.0, min(45.0, slip)), 2)

    def _compute_module_status(self) -> dict[str, Any]:
        """Strict 3-module hardware interlock (DriveBase -> PerceptionDeck -> CleaningAttachment)."""
        healthy = (not self.estop_active) and bool(self._watchdog_ok)
        moving = (abs(self.vx) > 0.03 or abs(self.wz) > 0.05) and healthy
        interlock_ok = bool(
            moving
            and (self.vx >= -0.05)
            and self.attachment_coupled
            and self.cleaning_mode != "idle"
            and healthy
        )
        attachment_active = bool(self.cleaning_requested_active and interlock_ok)
        return {
            "drive_base_moving": moving,
            "drive_base_ok": healthy,
            "perception_analyzing": bool(moving and healthy),
            "perception_ok": True,
            "perception_snow_fouled": False,
            "attachment_type": self.attachment_type,
            "attachment_coupled": self.attachment_coupled,
            "attachment_interlock_ok": interlock_ok,
            "attachment_active": attachment_active,
        }

    def _apply_led_color(self, stage: Any, color_name: str) -> None:
        Gf, _Sdf, Usd, _UsdGeom, _UsdLux, _UsdPhysics, UsdShade, *_ = import_pxr()
        col_key = str(color_name).lower()
        if col_key not in LED_COLOR_PALETTE:
            col_key = "blue"
        diff, em = LED_COLOR_PALETTE[col_key]
        self.led_color = col_key
        with Usd.EditContext(stage, self._session_layer(stage)):
            surf_prim = stage.GetPrimAtPath(f"{self.robot_path}/Materials/LedStatusMat/Surface")
            if surf_prim and surf_prim.IsValid():
                sh = UsdShade.Shader(surf_prim)
                inp_d = sh.GetInput("diffuseColor")
                if inp_d:
                    inp_d.Set(Gf.Vec3f(*diff))
                inp_e = sh.GetInput("emissiveColor")
                if inp_e:
                    inp_e.Set(Gf.Vec3f(*em))
            led_prim = stage.GetPrimAtPath(f"{self.robot_path}/PerceptionDeck/LedStatusBar")
            if led_prim and led_prim.IsValid():
                attr = led_prim.GetAttribute("cleaner:ledColor")
                if attr:
                    attr.Set(col_key)

    def _apply_wheel_drives(
        self,
        stage: Any,
        vx: float,
        wz: float,
        *,
        use_skid_steer_scale: bool = False,
    ) -> None:
        _Gf, _Sdf, Usd, _UsdGeom, _UsdLux, UsdPhysics, *_ = import_pxr()
        wheel_r = self.WHEEL_RADIUS_M
        half_track = self.SKID_STEER_HALF_TRACK_M if use_skid_steer_scale else self.WHEEL_HALF_TRACK_M
        v_left = (vx - wz * half_track) / wheel_r
        v_right = (vx + wz * half_track) / wheel_r
        max_vel = self.MAX_WHEEL_JOINT_VEL_DEG_S
        deg_l = max(-max_vel, min(max_vel, math.degrees(v_left)))
        deg_r = max(-max_vel, min(max_vel, math.degrees(v_right)))
        if (
            self._last_wheel_vel_lr is not None
            and abs(deg_l - self._last_wheel_vel_lr[0]) < 0.4
            and abs(deg_r - self._last_wheel_vel_lr[1]) < 0.4
        ):
            return
        self._last_wheel_vel_lr = (deg_l, deg_r)
        mapping = {
            "FrontLeftWheelJoint": deg_l,
            "RearLeftWheelJoint": deg_l,
            "FrontRightWheelJoint": deg_r,
            "RearRightWheelJoint": deg_r,
        }
        with Usd.EditContext(stage, self._session_layer(stage)):
            for j_name, vel_deg in mapping.items():
                j_prim = stage.GetPrimAtPath(f"{self.robot_path}/Joints/{j_name}")
                if j_prim and j_prim.IsValid():
                    drive = UsdPhysics.DriveAPI.Get(j_prim, "angular")
                    if drive:
                        drive.GetTargetVelocityAttr().Set(float(vel_deg))

    def _apply_wheel_visuals_kinematic(self, stage: Any, dt: float, vx: float, wz: float) -> None:
        """Rotate the 4 wheel Visuals in offline kinematic mode (`omega = v / R`). Never called in PhysX mode."""
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        if dt <= 0.0:
            return
        wheel_r = self.WHEEL_RADIUS_M
        half_track = self.WHEEL_HALF_TRACK_M
        omega_l = (vx - wz * half_track) / wheel_r
        omega_r = (vx + wz * half_track) / wheel_r
        self._wheel_angle_left_deg = (self._wheel_angle_left_deg + math.degrees(omega_l) * dt) % 360.0
        self._wheel_angle_right_deg = (self._wheel_angle_right_deg + math.degrees(omega_r) * dt) % 360.0
        wheel_angles = {
            "FrontLeftWheel": self._wheel_angle_left_deg,
            "RearLeftWheel": self._wheel_angle_left_deg,
            "FrontRightWheel": self._wheel_angle_right_deg,
            "RearRightWheel": self._wheel_angle_right_deg,
        }
        with Usd.EditContext(stage, self._session_layer(stage)):
            for w_name, angle_deg in wheel_angles.items():
                vis_prim = stage.GetPrimAtPath(f"{self.robot_path}/DriveBase/{w_name}/Visuals")
                if vis_prim and vis_prim.IsValid():
                    xf = UsdGeom.Xformable(vis_prim)
                    ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateY]
                    op = ops[0] if ops else xf.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble)
                    op.Set(float(angle_deg))

    def _apply_robot_pose_kinematic(self, stage: Any, x: float, y: float, yaw_deg: float) -> None:
        """Write robot root Xform ONLY in offline kinematic mode (or explicit spawn teleport when paused)."""
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        self.pose = [round(float(x), 4), round(float(y), 4), round(_wrap_angle_deg(yaw_deg), 2)]
        robot = stage.GetPrimAtPath(self.robot_path)
        if robot and robot.IsValid():
            with Usd.EditContext(stage, self._session_layer(stage)):
                api = UsdGeom.XformCommonAPI(robot)
                api.SetTranslate(Gf.Vec3d(self.pose[0], self.pose[1], 0.0))
                api.SetRotate(Gf.Vec3f(0.0, 0.0, self.pose[2]))

    def teleport_to_pose(self, stage: Any, x: float, y: float, yaw_deg: float) -> None:
        """Explicit kinematic teleport strictly for spawn/reset when physics is stopped (never during driving)."""
        with self._lock:
            self._drive_goal = None
            self._drive_status = "idle"
            self._drive_pass_through = False
            self._drive_pivoting = False
            self._drive_aligning_yaw = False
            self._pass_through_coast_s = 0.0
            self._pass_through_coast_vx = 0.0
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._reset_watchdog_unlocked()
            self._prev_physx_pose = (float(x), float(y), _wrap_angle_deg(yaw_deg))
            self._last_lidar_pose = None
            self._last_lidar_ts = 0.0
            self._last_wheel_vel_lr = None
            if stage is not None:
                self._apply_wheel_drives(stage, 0.0, 0.0)
                self._apply_robot_pose_kinematic(stage, x, y, yaw_deg)
                self._hide_ejecta_particles(stage)
            else:
                self.pose = [round(float(x), 4), round(float(y), 4), round(_wrap_angle_deg(yaw_deg), 2)]

    def _apply_cleaning_deck_visuals(
        self,
        stage: Any,
        *,
        attachment_active: bool | None = None,
        dt: float = 0.0,
        force: bool = False,
    ) -> None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        att_path = f"{self.robot_path}/CleaningAttachment"
        eff_active = self._compute_module_status()["attachment_active"] if attachment_active is None else bool(attachment_active)
        blade_z = 0.016 if (eff_active and self.cleaning_mode in ("snow_plow", "snow_blower", "turbo")) else 0.056
        chute_changed = self._last_chute_usd is None or abs(float(self.chute_angle_deg) - self._last_chute_usd) > 0.25
        blade_changed = self._last_blade_z_usd is None or abs(blade_z - self._last_blade_z_usd) > 1e-4
        self._deck_usd_accum_s += max(0.0, float(dt))
        spin_due = force or dt <= 0.0 or (eff_active and self._deck_usd_accum_s >= 0.065)

        if force or chute_changed or blade_changed or spin_due:
            if spin_due:
                self._deck_usd_accum_s = 0.0
            with Usd.EditContext(stage, self._session_layer(stage)):
                # Rotate DischargeChute only when chute_angle_deg changed
                if force or chute_changed:
                    chute = stage.GetPrimAtPath(f"{att_path}/DischargeChute")
                    if chute and chute.IsValid():
                        xf = UsdGeom.Xformable(chute)
                        ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateZ]
                        op = ops[0] if ops else xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
                        op.Set(float(self.chute_angle_deg))
                    self._last_chute_usd = float(self.chute_angle_deg)

                # Raise/lower PlowBlade only when interlock state changed
                if force or blade_changed:
                    blade = stage.GetPrimAtPath(f"{att_path}/PlowBlade")
                    if blade and blade.IsValid():
                        xf = UsdGeom.Xformable(blade)
                        ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
                        op = ops[0] if ops else xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
                        op.Set(Gf.Vec3d(0.72, 0.0, blade_z))
                    self._last_blade_z_usd = blade_z

                # Auger & Side brush rotations (~15 Hz throttled USD writes when spinning)
                if spin_due:
                    auger = stage.GetPrimAtPath(f"{att_path}/SnowAuger")
                    if auger and auger.IsValid():
                        xf = UsdGeom.Xformable(auger)
                        ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateY]
                        op = ops[0] if ops else xf.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble)
                        op.Set(float(self._auger_angle_deg % 360.0))

                    for b_name, sign in (("LeftSideBrush", 1.0), ("RightSideBrush", -1.0)):
                        br = stage.GetPrimAtPath(f"{att_path}/{b_name}")
                        if br and br.IsValid():
                            xf = UsdGeom.Xformable(br)
                            ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateZ]
                            op = ops[0] if ops else xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
                            op.Set(float((sign * self._brush_angle_deg) % 360.0))

        # Immediately extinguish ballistic ejecta if forward-motion snow blower interlock is broken
        can_eject = bool(
            eff_active
            and self.attachment_type == "snow_plow_auger"
            and self.cleaning_mode in ("snow_blower", "turbo")
            and self.vx > self.SNOW_CUT_MIN_VX_MPS
        )
        if not can_eject:
            self._last_snow_cut_elapsed_s = 999.0
            self._hide_ejecta_particles(stage)

    # ------------------------------------------------------------------
    # 360-Degree 90-Ray LiDAR (PhysX raycast in Kit + geometric fallback)
    # ------------------------------------------------------------------
    def _get_physx_query_interface(self) -> Any | None:
        if not self._kit_attached and self._physics_mode_override is not True:
            return None
        try:
            import omni.physx

            return omni.physx.get_physx_scene_query_interface()
        except Exception:
            return None

    def compute_lidar_scan(self, stage: Any | None = None, *, force: bool = False) -> dict[str, Any]:
        """Compute 90-ray 360-degree LiDAR scan in world XY coordinates around the robot.

        Uses `omni.physx.get_physx_scene_query_interface().raycast_closest` inside live Kit
        (dual height band `z=0.55 m` + outer `z=0.22 m` to catch curbs, backpacks, cones,
        and `Pedestrian01` without robot self-hits) with a deterministic geometric fallback
        against `site.json` (`bounds_m`, `static_obstacles`), active `large_obstacle` targets,
        and `Pedestrian01` when offline.
        """
        now = time.monotonic()
        cur_pose = (self.pose[0], self.pose[1], self.pose[2])
        # In live Kit mode, throttle 180-ray PhysX LiDAR to ~10 Hz (0.095 s) for >=25 FPS;
        # offline geometric fallback refreshes immediately whenever pose changes.
        cache_hit = (
            (now - self._last_lidar_ts) < 0.095
            if self._kit_attached
            else (self._last_lidar_pose == cur_pose and (now - self._last_lidar_ts) < 0.08)
        )
        if (
            not force
            and len(self._last_lidar_scan.get("lidar_points", [])) == self.LIDAR_NUM_RAYS
            and cache_hit
            and not self._ped_running
            and not self._crowd
        ):
            return self._last_lidar_scan

        num_rays = self.LIDAR_NUM_RAYS
        r_min = self.LIDAR_MIN_RANGE_M
        r_max = self.LIDAR_MAX_RANGE_M
        ox, oy, yaw_deg = cur_pose
        yaw_rad = math.radians(yaw_deg)

        site_cfg = self._load_site_cfg(self.site_id)
        bounds = site_cfg.get("bounds_m", {})
        bx0 = float(bounds.get("x_min", -20.0))
        bx1 = float(bounds.get("x_max", 20.0))
        by0 = float(bounds.get("y_min", -14.0))
        by1 = float(bounds.get("y_max", 14.0))

        physx_query = self._get_physx_query_interface()
        points: list[list[float]] = []
        min_front_dist: float | None = None
        min_front_xy: list[float] | None = None
        source = "geometric_fallback"

        if physx_query is not None:
            source = "physx"
            robot_prefix = self.robot_path + "/"
            low_start_offset = 0.68
            for i in range(num_rays):
                rel_rad = (2.0 * math.pi * i) / num_rays
                ang = yaw_rad + rel_rad
                dx = math.cos(ang)
                dy = math.sin(ang)
                best_d = r_max

                # Clamp to site perimeter bounds as upper bound
                if dx > 1e-9:
                    best_d = min(best_d, (bx1 - ox) / dx)
                elif dx < -1e-9:
                    best_d = min(best_d, (bx0 - ox) / dx)
                if dy > 1e-9:
                    best_d = min(best_d, (by1 - oy) / dy)
                elif dy < -1e-9:
                    best_d = min(best_d, (by0 - oy) / dy)

                # Band 1: z = 0.55 m (above chassis collider 0.50 m & wheels 0.38 m -> zero self-hit)
                try:
                    hit1 = physx_query.raycast_closest((ox, oy, 0.55), (dx, dy, 0.0), best_d, True)
                    if hit1 and hit1.get("hit", False):
                        d1 = float(hit1["distance"])
                        cpath = str(hit1.get("collision") or "")
                        pos_z = float(hit1["position"][2]) if "position" in hit1 else 0.55
                        nrm_z = abs(float(hit1["normal"][2])) if "normal" in hit1 else 0.0
                        self_hit = cpath == self.robot_path or cpath.startswith(robot_prefix)
                        floor_hit = pos_z <= 0.05 and nrm_z >= 0.85
                        if not self_hit and not floor_hit and r_min <= d1 < best_d:
                            best_d = d1
                except Exception:
                    pass

                # Band 2: z = 0.22 m starting outside robot footprint (curbs 0.24 m, backpack 0.48 m)
                if best_d > low_start_offset + 0.05:
                    try:
                        rem = best_d - low_start_offset
                        hit2 = physx_query.raycast_closest(
                            (ox + dx * low_start_offset, oy + dy * low_start_offset, 0.22),
                            (dx, dy, 0.0),
                            rem,
                            True,
                        )
                        if hit2 and hit2.get("hit", False):
                            d2 = low_start_offset + float(hit2["distance"])
                            cpath = str(hit2.get("collision") or "")
                            pos_z = float(hit2["position"][2]) if "position" in hit2 else 0.22
                            nrm_z = abs(float(hit2["normal"][2])) if "normal" in hit2 else 0.0
                            self_hit = cpath == self.robot_path or cpath.startswith(robot_prefix)
                            floor_hit = pos_z <= 0.05 and nrm_z >= 0.85
                            if not self_hit and not floor_hit and r_min <= d2 < best_d:
                                best_d = d2
                    except Exception:
                        pass

                best_d = max(r_min, min(r_max, best_d))
                hx = round(ox + dx * best_d, 3)
                hy = round(oy + dy * best_d, 3)
                points.append([hx, hy])

                rel_deg = _wrap_angle_deg(math.degrees(rel_rad))
                if abs(rel_deg) <= self.FORWARD_CONE_HALF_DEG:
                    if min_front_dist is None or best_d < min_front_dist:
                        min_front_dist = best_d
                        min_front_xy = [hx, hy]
        else:
            # Offline geometric raycast against site bounds, static_obstacles, large_obstacle targets, and Pedestrian01
            boxes: list[tuple[float, float, float, float]] = []
            for obs in site_cfg.get("static_obstacles", []):
                cx, cy = float(obs["x"]), float(obs["y"])
                hw, hh = float(obs["w"]) * 0.5, float(obs["h"]) * 0.5
                boxes.append((cx - hw, cx + hw, cy - hh, cy + hh))

            circles: list[tuple[float, float, float]] = []
            st = stage or self.get_stage()
            if st is not None:
                _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
                t_root = st.GetPrimAtPath("/World/Targets")
                if t_root and t_root.IsValid():
                    for child in t_root.GetChildren():
                        k_attr = child.GetAttribute("cleaner:kind")
                        c_attr = child.GetAttribute("cleaner:cleared")
                        kind = str(k_attr.Get()) if k_attr and k_attr.Get() else ""
                        is_clr = bool(c_attr.Get()) if c_attr else False
                        if kind == "large_obstacle" and not is_clr:
                            tr, *_ = UsdGeom.XformCommonAPI(child).GetXformVectors(0)
                            r_attr = child.GetAttribute("cleaner:radiusM")
                            cr = max(0.35, float(r_attr.Get())) if r_attr and r_attr.Get() else 0.40
                            circles.append((float(tr[0]), float(tr[1]), cr))
            # Include active crowd pedestrians (or parked Pedestrian01) and impassable snow walls
            if self._crowd:
                for rec in self._crowd.values():
                    if rec.get("active", True):
                        p = rec["pos"]
                        circles.append((float(p[0]), float(p[1]), 0.42))
            elif self._ped_pos is not None and len(self._ped_pos) >= 2:
                circles.append((float(self._ped_pos[0]), float(self._ped_pos[1]), 0.42))
            for haz in self._deep_snow_hazards.values():
                if haz.get("kind") == "wall" or float(haz.get("depth_m", 0.0)) > 0.65:
                    circles.append((float(haz["x"]), float(haz["y"]), max(0.55, float(haz.get("radius_m", 1.35)))))

            for i in range(num_rays):
                rel_rad = (2.0 * math.pi * i) / num_rays
                ang = yaw_rad + rel_rad
                dx = math.cos(ang)
                dy = math.sin(ang)
                best_d = r_max

                if dx > 1e-9:
                    best_d = min(best_d, (bx1 - ox) / dx)
                elif dx < -1e-9:
                    best_d = min(best_d, (bx0 - ox) / dx)
                if dy > 1e-9:
                    best_d = min(best_d, (by1 - oy) / dy)
                elif dy < -1e-9:
                    best_d = min(best_d, (by0 - oy) / dy)

                for min_x, max_x, min_y, max_y in boxes:
                    d = _ray_aabb_distance(ox, oy, dx, dy, min_x, max_x, min_y, max_y)
                    if d is not None and 0.12 <= d < best_d:
                        best_d = d

                for cx, cy, cr in circles:
                    d = _ray_circle_distance(ox, oy, dx, dy, cx, cy, cr)
                    if d is not None and 0.08 <= d < best_d:
                        best_d = d

                best_d = max(r_min, min(r_max, best_d))
                hx = round(ox + dx * best_d, 3)
                hy = round(oy + dy * best_d, 3)
                points.append([hx, hy])

                rel_deg = _wrap_angle_deg(math.degrees(rel_rad))
                if abs(rel_deg) <= self.FORWARD_CONE_HALF_DEG:
                    if min_front_dist is None or best_d < min_front_dist:
                        min_front_dist = best_d
                        min_front_xy = [hx, hy]

        obstacle_detected = bool(min_front_dist is not None and min_front_dist < self.OBSTACLE_STOP_DIST_M)
        scan = {
            "lidar_points": points,
            "obstacle_detected": obstacle_detected,
            "obstacle_distance_m": round(float(min_front_dist), 3) if min_front_dist is not None else None,
            "obstacle_xy": min_front_xy if obstacle_detected else None,
            "source": source,
        }
        self._last_lidar_scan = scan
        self._last_lidar_pose = cur_pose
        self._last_lidar_ts = now
        return scan

    def _grow_nearest_snow_dump(self, stage: Any, tx: float, ty: float) -> str | None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        dumps_prim = stage.GetPrimAtPath("/World/SnowDumps")
        if not dumps_prim or not dumps_prim.IsValid():
            return None
        best_dump = None
        best_dist = float("inf")
        for child in dumps_prim.GetChildren():
            tr, *_ = UsdGeom.XformCommonAPI(child).GetXformVectors(0)
            dist = math.hypot(float(tr[0]) - tx, float(tr[1]) - ty)
            if dist < best_dist:
                best_dist = dist
                best_dump = child
        if best_dump is None:
            return None
        bank_prim = stage.GetPrimAtPath(f"{best_dump.GetPath()}/SnowBank")
        if not bank_prim or not bank_prim.IsValid():
            return None
        with Usd.EditContext(stage, self._session_layer(stage)):
            api = UsdGeom.XformCommonAPI(bank_prim)
            _tr, _rot, sc, _pv, _ord = api.GetXformVectors(0)
            new_z = min(4.5, float(sc[2]) + 0.18)
            api.SetScale(Gf.Vec3f(float(sc[0]), float(sc[1]), new_z))
            cnt_attr = best_dump.GetAttribute("cleaner:clearedSnowCount")
            if cnt_attr:
                cnt_attr.Set(int(cnt_attr.Get() or 0) + 1)
        return best_dump.GetName()

    def _target_summary(self, stage: Any | None) -> dict[str, Any]:
        if stage is None:
            return {"total": 0, "cleared": 0, "remaining_ids": []}
        t_root = stage.GetPrimAtPath("/World/Targets")
        if not t_root or not t_root.IsValid():
            return {"total": 0, "cleared": 0, "remaining_ids": []}
        total = 0
        cleared = 0
        remaining: list[str] = []
        for child in t_root.GetChildren():
            total += 1
            c_attr = child.GetAttribute("cleaner:cleared")
            is_clr = bool(c_attr.Get()) if c_attr else False
            if is_clr:
                cleared += 1
            else:
                remaining.append(child.GetName())
        return {"total": total, "cleared": cleared, "remaining_ids": remaining}

    def step(self, dt_s: float, stage: Any | None = None) -> None:
        """Advance closed-loop 4WD drive, interlocked auger/brushes, LiDAR, and 101-joint pedestrian."""
        Gf, Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, UsdSkel, *_ = import_pxr()
        with self._lock:
            if self._switching_stage:
                return
            st = stage or self.get_stage()
            if st is None:
                return
            dt = max(0.0, min(0.25, float(dt_s)))
            physx_active = self._is_physx_active()

            # 1. In dynamic PhysX mode, read real simulated chassis pose & twist from DriveBase
            if physx_active:
                wp = self._read_robot_world_pose(st)
                if wp is not None:
                    self.pose = [round(wp[0], 4), round(wp[1], 4), round(wp[2], 2)]
                    if self._prev_physx_pose is not None and dt > 1e-4:
                        dx_m = wp[0] - self._prev_physx_pose[0]
                        dy_m = wp[1] - self._prev_physx_pose[1]
                        dyaw_deg = _wrap_angle_deg(wp[2] - self._prev_physx_pose[2])
                        yaw_r = math.radians(wp[2])
                        vx_meas = (dx_m * math.cos(yaw_r) + dy_m * math.sin(yaw_r)) / dt
                        wz_meas = math.radians(dyaw_deg) / dt
                        # Smooth and zero microscopic PhysX solver jitter when commanded stopped
                        if abs(self._cmd_vx) < 1e-3 and abs(self._cmd_wz) < 1e-3 and abs(vx_meas) < 0.05 and abs(wz_meas) < 0.08:
                            self.vx = 0.0
                            self.wz = 0.0
                        else:
                            self.vx = 0.45 * vx_meas + 0.55 * self.vx
                            self.wz = 0.45 * wz_meas + 0.55 * self.wz
                            if abs(self.vx) < 0.005:
                                self.vx = 0.0
                            if abs(self.wz) < 0.005:
                                self.wz = 0.0
                    self._prev_physx_pose = wp

            # 2. Step 101-joint pedestrian(s) (crowd or single patrol) BEFORE LiDAR scan
            if self._crowd:
                if self._ped_sampler is None:
                    self._ped_sampler = _PedestrianSkelSampler(st, self.pedestrian_path)
                with Usd.EditContext(st, self._session_layer(st)):
                    for actor_id, rec in self._crowd.items():
                        if not rec.get("active", True):
                            continue
                        p_path = rec["prim_path"]
                        ped = st.GetPrimAtPath(p_path)
                        if not ped or not ped.IsValid():
                            continue
                        rec["elapsed_s"] = float(rec["elapsed_s"]) + dt
                        prev_clip = str(rec.get("clip", "Idle"))
                        sample = rec["animator"].sample_pose(rec["elapsed_s"])
                        rec["phase"] = sample.phase
                        rec["clip"] = sample.clip
                        rec["pos"] = [sample.x, sample.y, 0.0]
                        rec["yaw_deg"] = sample.yaw_deg
                        if sample.clip != prev_clip:
                            rec["clip_time_s"] = 0.0
                        else:
                            rec["clip_time_s"] = float(rec.get("clip_time_s", 0.0)) + dt
                        if actor_id == Path(self.pedestrian_path).name:
                            self._ped_pos = list(rec["pos"])
                            self._ped_yaw_deg = float(rec["yaw_deg"])
                            self._ped_phase = sample.phase
                            self._ped_clip = sample.clip
                        tr_arr, rq_arr = self._ped_sampler.sample(rec["clip"], rec["clip_time_s"])
                        live_anim_path = f"{p_path}/Animations/LivePose"
                        skel_path = f"{p_path}/{SKELETON_REL_PATH}"
                        xf = UsdGeom.XformCommonAPI(ped)
                        xf.SetTranslate(Gf.Vec3d(sample.x, sample.y, 0.0))
                        xf.SetRotate(Gf.Vec3f(0.0, 0.0, sample.yaw_deg))
                        a_attr = ped.GetAttribute("cleaner:active")
                        if a_attr:
                            a_attr.Set(True)
                        live_anim = UsdSkel.Animation.Define(st, live_anim_path)
                        live_anim.CreateJointsAttr().Set(self._ped_sampler.joints)
                        live_anim.CreateScalesAttr().Set(self._ped_sampler.unit_scales)
                        live_anim.CreateTranslationsAttr().Set(tr_arr)
                        live_anim.CreateRotationsAttr().Set(rq_arr)
                        skel_over = st.OverridePrim(skel_path)
                        UsdSkel.BindingAPI.Apply(skel_over).CreateAnimationSourceRel().SetTargets([Sdf.Path(live_anim_path)])
            elif self._ped_running and self._ped_animator is not None:
                ped = st.GetPrimAtPath(self.pedestrian_path)
                if ped and ped.IsValid():
                    self._ped_elapsed_s += dt
                    prev_clip = self._ped_clip
                    sample = self._ped_animator.sample_pose(self._ped_elapsed_s)
                    self._ped_phase = sample.phase
                    self._ped_clip = sample.clip
                    self._ped_pos = [sample.x, sample.y, sample.z]
                    self._ped_yaw_deg = sample.yaw_deg
                    if sample.clip != prev_clip:
                        self._ped_clip_time_s = 0.0
                    else:
                        self._ped_clip_time_s += dt

                    if self._ped_sampler is None:
                        self._ped_sampler = _PedestrianSkelSampler(st, self.pedestrian_path)
                    tr_arr, rq_arr = self._ped_sampler.sample(self._ped_clip, self._ped_clip_time_s)
                    live_anim_path = f"{self.pedestrian_path}/Animations/LivePose"
                    skel_path = f"{self.pedestrian_path}/{SKELETON_REL_PATH}"
                    with Usd.EditContext(st, self._session_layer(st)):
                        xf = UsdGeom.XformCommonAPI(ped)
                        xf.SetTranslate(Gf.Vec3d(*self._ped_pos))
                        xf.SetRotate(Gf.Vec3f(0.0, 0.0, self._ped_yaw_deg))
                        a_attr = ped.GetAttribute("cleaner:active")
                        if a_attr:
                            a_attr.Set(True)
                        live_anim = UsdSkel.Animation.Define(st, live_anim_path)
                        live_anim.CreateJointsAttr().Set(self._ped_sampler.joints)
                        live_anim.CreateScalesAttr().Set(self._ped_sampler.unit_scales)
                        live_anim.CreateTranslationsAttr().Set(tr_arr)
                        live_anim.CreateRotationsAttr().Set(rq_arr)
                        skel_over = st.OverridePrim(skel_path)
                        UsdSkel.BindingAPI.Apply(skel_over).CreateAnimationSourceRel().SetTargets([Sdf.Path(live_anim_path)])

            # 3. Refresh 360-degree 90-ray LiDAR scan
            scan = self.compute_lidar_scan(st)

            # 4. Hardware Safety Watchdog (0.5 s) + Smooth Pure Pursuit / direct velocity control
            self.check_watchdog(stage=st)
            if self.estop_active or (not self._watchdog_ok):
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0
                self._drive_goal = None
                self._drive_pass_through = False
                self._drive_pivoting = False
                self._drive_aligning_yaw = False
                self._pass_through_coast_s = 0.0
                self._pass_through_coast_vx = 0.0
                self._drive_status = "estop" if self.estop_active else "watchdog_stop"
                self._apply_wheel_drives(st, 0.0, 0.0, use_skid_steer_scale=physx_active)
            elif self._drive_goal is not None:
                self._pass_through_coast_s = 0.0
                gx, gy, gyaw_opt = self._drive_goal
                dx = gx - self.pose[0]
                dy = gy - self.pose[1]
                dist = math.hypot(dx, dy)
                vx_cmd = 0.0
                wz_cmd = 0.0
                eff_pos_tol = max(self._drive_pos_tol_m, 0.42) if self._drive_pass_through else self._drive_pos_tol_m

                if dist > eff_pos_tol and not (self._drive_aligning_yaw and dist <= eff_pos_tol + 0.22):
                    self._drive_aligning_yaw = False
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    err_deg = _wrap_angle_deg(target_yaw - self.pose[2])
                    err_rad = math.radians(err_deg)
                    self._drive_prev_heading_err = err_rad

                    # Pivot-in-place ONLY on sharp heading divergence (>72 deg far, >32 deg within 0.9 m)
                    # with soft hysteresis exiting back into smooth Pure Pursuit once aligned
                    is_near = dist < self.TURN_IN_PLACE_NEAR_DIST_M
                    pivot_enter_deg = (
                        self.TURN_IN_PLACE_NEAR_ERR_DEG if is_near else self.TURN_IN_PLACE_ERR_DEG
                    )
                    pivot_exit_deg = (
                        self.TURN_IN_PLACE_NEAR_EXIT_DEG if is_near else self.TURN_IN_PLACE_EXIT_DEG
                    )
                    if self._drive_pivoting:
                        if abs(err_deg) < pivot_exit_deg:
                            self._drive_pivoting = False
                    elif abs(err_deg) > pivot_enter_deg:
                        self._drive_pivoting = True

                    if self._drive_pivoting:
                        vx_cmd = 0.0
                        wz_cmd = max(-self.MAX_WZ_RPS, min(self.MAX_WZ_RPS, 2.35 * err_rad))
                        if abs(wz_cmd) < 0.50:
                            wz_cmd = math.copysign(0.50, err_rad)
                    else:
                        # Smooth Pure Pursuit curvature steering (zero jerky stops or close-range orbiting)
                        min_la = 0.65 if self._drive_pass_through else 0.40
                        lookahead_m = max(min_la, min(1.80, dist))
                        curvature = 2.0 * math.sin(err_rad) / lookahead_m
                        cos_e = max(0.0, math.cos(err_rad))
                        align = max(0.15, cos_e * cos_e) if is_near else max(0.30, cos_e)
                        if self._drive_pass_through:
                            approach_v = self._drive_max_speed_mps
                        else:
                            approach_v = (
                                min(self._drive_max_speed_mps, max(0.18, 1.15 * dist))
                                if dist < 1.15
                                else self._drive_max_speed_mps
                            )
                        vx_cmd = max(0.14, min(self._drive_max_speed_mps, approach_v * align))
                        kp_yaw = 1.45
                        wz_cmd = max(
                            -self.MAX_WZ_RPS,
                            min(self.MAX_WZ_RPS, vx_cmd * curvature + kp_yaw * err_rad),
                        )
                        if not physx_active and dt > 0.0 and not self._drive_pass_through:
                            vx_cmd = min(vx_cmd, dist / dt)

                    if not physx_active and dt > 0.0:
                        max_step_wz = abs(err_rad) / dt
                        if abs(wz_cmd) > max_step_wz:
                            wz_cmd = math.copysign(max_step_wz, err_rad)

                    # Forward obstacle & pedestrian (< 1.4 m) safety hold during driving
                    front_obs = bool(scan.get("obstacle_detected"))
                    front_dist = scan.get("obstacle_distance_m")
                    ped_min_d = self._min_active_pedestrian_distance()
                    ped_too_close = ped_min_d is not None and ped_min_d < self.PEDESTRIAN_STOP_DIST_M
                    front_blocked = front_obs and front_dist is not None and float(front_dist) < 1.15
                    if ped_too_close:
                        vx_cmd = 0.0
                        wz_cmd = 0.0
                        self._drive_status = "obstacle_waiting"
                    elif vx_cmd > 0.05 and front_blocked:
                        if abs(err_deg) > 25.0:
                            # Static obstacle ahead (no close pedestrian) & detour goal off-axis > 25 deg:
                            # allow in-place pivot away from obstacle instead of freezing wz_cmd=0.0.
                            vx_cmd = 0.0
                            wz_cmd = max(-self.MAX_WZ_RPS, min(self.MAX_WZ_RPS, 2.35 * err_rad))
                            if abs(wz_cmd) < 0.50:
                                wz_cmd = math.copysign(0.50, err_rad)
                            if not physx_active and dt > 0.0:
                                max_step_wz = abs(err_rad) / dt
                                if abs(wz_cmd) > max_step_wz:
                                    wz_cmd = math.copysign(max_step_wz, err_rad)
                            self._drive_pivoting = True
                            self._drive_status = "driving"
                        else:
                            vx_cmd = 0.0
                            wz_cmd = 0.0
                            self._drive_status = "obstacle_waiting"
                    else:
                        self._drive_status = "driving"
                else:
                    self._drive_pivoting = False
                    # Within position tolerance: smooth pass-through, immediate finish (yaw=None), or final yaw align
                    if self._drive_pass_through and gyaw_opt is None:
                        self._drive_aligning_yaw = False
                        self._drive_goal = None
                        self._drive_status = "reached"
                        coast_v = min(self._drive_max_speed_mps, max(0.35, self.vx * 0.85))
                        vx_cmd = coast_v
                        wz_cmd = 0.0
                        self._pass_through_coast_s = 0.22
                        self._pass_through_coast_vx = coast_v
                    elif gyaw_opt is None:
                        self._drive_aligning_yaw = False
                        self._drive_goal = None
                        self._drive_status = "reached"
                        vx_cmd = 0.0
                        wz_cmd = 0.0
                    else:
                        self._drive_aligning_yaw = True
                        yaw_err_deg = _wrap_angle_deg(gyaw_opt - self.pose[2])
                        if abs(yaw_err_deg) <= self._drive_yaw_tol_deg:
                            self._drive_aligning_yaw = False
                            self._drive_goal = None
                            self._drive_status = "reached"
                            vx_cmd = 0.0
                            wz_cmd = 0.0
                        else:
                            yaw_err_rad = math.radians(yaw_err_deg)
                            max_align_wz = min(1.80, self.MAX_WZ_RPS)
                            wz_cmd = max(-max_align_wz, min(max_align_wz, 2.20 * yaw_err_rad))
                            if abs(wz_cmd) < 0.42:
                                wz_cmd = math.copysign(0.42, yaw_err_rad)
                            if not physx_active and dt > 0.0:
                                max_step_wz = abs(yaw_err_rad) / dt
                                if abs(wz_cmd) > max_step_wz:
                                    wz_cmd = math.copysign(max_step_wz, yaw_err_rad)
                            vx_cmd = 0.0
                            self._drive_status = "driving"

                self._cmd_vx = vx_cmd
                self._cmd_wz = wz_cmd
                self._apply_wheel_drives(st, vx_cmd, wz_cmd, use_skid_steer_scale=physx_active)

                if not physx_active:
                    self.vx = vx_cmd
                    self.wz = wz_cmd
                    if dt > 0.0 and (abs(vx_cmd) > 1e-4 or abs(wz_cmd) > 1e-4):
                        yaw_rad = math.radians(self.pose[2])
                        bounds = self._load_site_cfg(self.site_id).get("bounds_m", {})
                        nx = self.pose[0] + vx_cmd * math.cos(yaw_rad) * dt
                        ny = self.pose[1] + vx_cmd * math.sin(yaw_rad) * dt
                        nx = max(float(bounds.get("x_min", -20.0)) + 0.6, min(float(bounds.get("x_max", 20.0)) - 0.6, nx))
                        ny = max(float(bounds.get("y_min", -14.0)) + 0.6, min(float(bounds.get("y_max", 14.0)) - 0.6, ny))
                        nyaw = _wrap_angle_deg(self.pose[2] + math.degrees(wz_cmd) * dt)
                        self._apply_robot_pose_kinematic(st, nx, ny, nyaw)
                        self._apply_wheel_visuals_kinematic(st, dt, vx_cmd, wz_cmd)
            else:
                # Direct velocity command mode (teleop / idle / reverse escape / brief pass-through coast grace window)
                ped_min_d_direct = self._min_active_pedestrian_distance()
                ped_too_close_direct = ped_min_d_direct is not None and ped_min_d_direct < self.PEDESTRIAN_STOP_DIST_M
                is_reversing = self._cmd_vx < -0.05
                if is_reversing:
                    # Reverse motion (vx < -0.05) is NEVER blocked by front LiDAR obstacle;
                    # halt only when an active pedestrian is behind the robot (< 1.4 m).
                    if self._has_rear_pedestrian_within(self.PEDESTRIAN_STOP_DIST_M):
                        self._cmd_vx = 0.0
                        self._cmd_wz = 0.0
                        self.vx = 0.0
                        self.wz = 0.0
                        self._drive_status = "obstacle_waiting"
                        self._apply_wheel_drives(st, 0.0, 0.0, use_skid_steer_scale=physx_active)
                elif ped_too_close_direct and abs(self._cmd_vx) > 0.01:
                    self._cmd_vx = 0.0
                    self._cmd_wz = 0.0
                    self.vx = 0.0
                    self.wz = 0.0
                    self._drive_status = "obstacle_waiting"
                    self._apply_wheel_drives(st, 0.0, 0.0, use_skid_steer_scale=physx_active)
                if self._pass_through_coast_s > 0.0:
                    self._pass_through_coast_s = max(0.0, self._pass_through_coast_s - dt)
                    if self._pass_through_coast_s <= 0.0:
                        self._pass_through_coast_vx = 0.0
                        self._cmd_vx = 0.0
                        self._cmd_wz = 0.0
                if not physx_active:
                    self.vx = self._cmd_vx
                    self.wz = self._cmd_wz
                    if dt > 0.0 and (abs(self.vx) > 1e-4 or abs(self.wz) > 1e-4):
                        yaw_rad = math.radians(self.pose[2])
                        bounds = self._load_site_cfg(self.site_id).get("bounds_m", {})
                        nx = self.pose[0] + self.vx * math.cos(yaw_rad) * dt
                        ny = self.pose[1] + self.vx * math.sin(yaw_rad) * dt
                        nx = max(float(bounds.get("x_min", -20.0)) + 0.6, min(float(bounds.get("x_max", 20.0)) - 0.6, nx))
                        ny = max(float(bounds.get("y_min", -14.0)) + 0.6, min(float(bounds.get("y_max", 14.0)) - 0.6, ny))
                        nyaw = _wrap_angle_deg(self.pose[2] + math.degrees(self.wz) * dt)
                        self._apply_robot_pose_kinematic(st, nx, ny, nyaw)
                        self._apply_wheel_visuals_kinematic(st, dt, self.vx, self.wz)
                else:
                    self._apply_wheel_drives(st, self._cmd_vx, self._cmd_wz, use_skid_steer_scale=True)

            # 5. Strict 3-Module Hardware Interlock: spin auger/brushes & physical snow heightfield + ejecta!
            modules = self._compute_module_status()
            ped_min_d_interlock = self._min_active_pedestrian_distance()
            ped_interlock_blocked = ped_min_d_interlock is not None and ped_min_d_interlock < self.PEDESTRIAN_STOP_DIST_M
            att_active = bool(modules["attachment_active"]) and (not ped_interlock_blocked)
            if att_active:
                if self.attachment_type == "snow_plow_auger":
                    if self.cleaning_mode in ("snow_blower", "turbo"):
                        rpm = 260.0 if self.cleaning_mode == "turbo" else 180.0
                        self._auger_angle_deg = (self._auger_angle_deg + rpm * 6.0 * dt) % 360.0
                else:
                    if self.cleaning_mode in ("vacuum_eco", "vacuum_turbo", "turbo"):
                        rpm = 145.0 if self.cleaning_mode in ("vacuum_turbo", "turbo") else 95.0
                        self._brush_angle_deg = (self._brush_angle_deg + rpm * 6.0 * dt) % 360.0
                self._apply_cleaning_deck_visuals(st, attachment_active=True, dt=dt)
            elif self._last_attachment_active:
                # Immediately lift blade and freeze auger/brushes when DriveBase stops!
                self._apply_cleaning_deck_visuals(st, attachment_active=False, force=True)
            self._last_attachment_active = att_active

            # Physical snow cutting, 3D pile/berm growth, ballistic ejecta stream, and batched USD flush
            if self.site_id == "street_plaza":
                self._step_snow_heightfield_and_ejecta(st, dt, att_active=att_active)
            elif self._ejecta_visible:
                self._hide_ejecta_particles(st)

    # ------------------------------------------------------------------
    # Thread-Safe Main-Thread Command Queue (Kit) & Dispatcher
    # ------------------------------------------------------------------
    def dispatch_command(self, request: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        """Execute command via Kit main-thread queue when `attach_kit_stream=True`, else synchronously."""
        if not self._use_main_thread_queue:
            res = self.handle_command(request, allow_deferred=False)
            if isinstance(res, _DeferredCommandResponse):
                return res.on_complete(False)
            return res

        cmd_name = str(
            request.get("cmd") or request.get("command") or request.get("action") or request.get("method") or ""
        ).strip()
        if timeout_s is not None:
            eff_timeout = max(0.05, float(timeout_s))
        elif cmd_name == "set_site":
            eff_timeout = max(25.0, self.command_dispatch_timeout_s)
        else:
            eff_timeout = self.command_dispatch_timeout_s

        item = _QueuedCommand(request=request)
        self._cmd_queue.put(item)
        if not item.done.wait(timeout=eff_timeout):
            item.cancelled = True
            return {
                "ok": False,
                "cmd": cmd_name,
                "error": f"main_thread_dispatch_timeout:{eff_timeout:.2f}s",
            }
        if item.error is not None:
            return {"ok": False, "cmd": cmd_name, "error": f"internal_error:{item.error}"}
        return item.result if item.result is not None else {"ok": False, "cmd": cmd_name, "error": "empty_result"}

    def process_pending_commands(self, max_commands: int = 32) -> int:
        """Drain queued TCP commands strictly on Kit's main thread inside `_on_update`."""
        processed = 0
        for _ in range(max(1, int(max_commands))):
            try:
                item = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if item.cancelled:
                continue
            processed += 1
            try:
                res = self.handle_command(item.request, allow_deferred=True)
                if isinstance(res, _DeferredCommandResponse):
                    def _wire_async(deferred: _DeferredCommandResponse, qitem: _QueuedCommand) -> None:
                        try:
                            fut = asyncio.ensure_future(deferred.awaitable)
                        except RuntimeError as exc:
                            qitem.result = {"ok": False, "cmd": deferred.cmd, "error": f"no_asyncio_loop:{exc}"}
                            qitem.done.set()
                            return

                        def _on_done(f: Any) -> None:
                            try:
                                exc = f.exception()
                                if exc is not None:
                                    qitem.result = {"ok": False, "cmd": deferred.cmd, "error": f"async_failed:{exc}"}
                                else:
                                    qitem.result = deferred.on_complete(f.result())
                            except Exception as cb_exc:
                                qitem.error = cb_exc
                            finally:
                                qitem.done.set()

                        fut.add_done_callback(_on_done)

                    _wire_async(res, item)
                else:
                    item.result = res
                    item.done.set()
            except Exception as exc:
                item.error = exc
                item.done.set()
        return processed

    def _drain_pending_commands_with_error(self, error_msg: str) -> None:
        while True:
            try:
                item = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if not item.done.is_set():
                item.result = {"ok": False, "error": error_msg}
                item.done.set()

    # ------------------------------------------------------------------
    # Command Dispatcher (all 15 locked JSON commands)
    # ------------------------------------------------------------------
    def handle_command(self, request: dict[str, Any], *, allow_deferred: bool = False) -> Any:
        Gf, Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, *_ = import_pxr()
        with self._lock:
            cmd = str(
                request.get("cmd") or request.get("command") or request.get("action") or request.get("method") or ""
            ).strip()
            params: dict[str, Any] = {}
            for nested_key in ("params", "args", "data"):
                if isinstance(request.get(nested_key), dict):
                    params.update(request[nested_key])
            for k, v in request.items():
                if k not in ("cmd", "command", "action", "method", "params", "args", "data"):
                    params[k] = v

            stage = self.get_stage()
            now_iso = datetime.now(timezone.utc).isoformat()

            if cmd == "ping":
                return {
                    "ok": True,
                    "cmd": "ping",
                    "pong": True,
                    "service": "cleanbot_live_controller",
                    "site_id": self.site_id,
                    "attachment_type": self.attachment_type,
                    "stage_open": stage is not None,
                    "physics_mode": self._is_physx_active(),
                    "main_thread_queue": self._use_main_thread_queue,
                    "ts": now_iso,
                }

            if cmd == "get_state":
                self.check_watchdog(stage=stage)
                if stage is not None and self._is_physx_active():
                    wp = self._read_robot_world_pose(stage)
                    if wp is not None:
                        self.pose = [round(wp[0], 4), round(wp[1], 4), round(wp[2], 2)]
                scan = self.compute_lidar_scan(stage)
                modules = self._compute_module_status()
                return {
                    "ok": True,
                    "cmd": "get_state",
                    "ts": now_iso,
                    "site_id": self.site_id,
                    "attachment_type": self.attachment_type,
                    "lighting": self.lighting,
                    "active_camera": self.active_camera,
                    "cameras": list(VALID_CAMERAS),
                    "pose": {"x": self.pose[0], "y": self.pose[1], "yaw_deg": self.pose[2]},
                    "vx": round(self.vx, 4),
                    "wz": round(self.wz, 4),
                    "drive_status": self._drive_status,
                    "drive_goal": (
                        {"x": self._drive_goal[0], "y": self._drive_goal[1], "yaw_deg": self._drive_goal[2]}
                        if self._drive_goal is not None
                        else None
                    ),
                    "cleaning_mode": self.cleaning_mode,
                    "attachment_active": bool(modules["attachment_active"]),
                    "chute_angle_deg": round(self.chute_angle_deg, 2),
                    "led_color": self.led_color,
                    "estop_active": self.estop_active,
                    "watchdog_ok": bool(self._watchdog_ok),
                    "watchdog_age_ms": float(self._watchdog_age_ms),
                    "wheel_slip_pct": float(self._compute_wheel_slip_pct(stage)),
                    "modules": modules,
                    "lidar_points": scan["lidar_points"],
                    "lidar_source": scan["source"],
                    "obstacle_detected": bool(scan["obstacle_detected"]),
                    "obstacle_distance_m": scan["obstacle_distance_m"],
                    "obstacle_xy": scan["obstacle_xy"],
                    "pedestrian": {
                        "running": self._ped_running or bool(self._crowd),
                        "position": list(self._ped_pos),
                        "yaw_deg": self._ped_yaw_deg,
                        "phase": self._ped_phase,
                        "clip": self._ped_clip,
                    },
                    "crowd_count": len([p for p in self._crowd_pedestrians_snapshot() if p.get("active", True)]),
                    "pedestrians": self._crowd_pedestrians_snapshot(),
                    "deep_snow_hazards": self._deep_snow_hazards_list(),
                    "targets": self._target_summary(stage),
                    "snow_blanket": self._snow_blanket_summary(),
                }

            if cmd == "set_active_camera":
                cam = str(params.get("camera", "")).strip().lower()
                if cam not in VALID_CAMERAS:
                    return {
                        "ok": False,
                        "cmd": cmd,
                        "error": f"invalid_camera:{cam}",
                        "cameras": list(VALID_CAMERAS),
                    }
                self.active_camera = cam
                cam_prim = self._ensure_camera_prim(stage, cam)
                cam_srv = getattr(sys, _CAM_HTTP_SYS_ATTR, None)
                if cam_srv is not None and isinstance(cam_srv, CleanerCameraHttpServer):
                    cam_srv.set_active_camera(cam)
                    if self._kit_attached:
                        cam_srv._maybe_attach_live_rtx_camera(cam, stage=stage, prim_path=cam_prim)
                return {
                    "ok": True,
                    "cmd": cmd,
                    "active_camera": self.active_camera,
                    "camera_prim": cam_prim,
                    "cameras": list(VALID_CAMERAS),
                }

            if cmd == "set_robot_velocity":
                vx = float(params.get("vx", 0.0))
                wz = float(params.get("wz", 0.0))
                self._drive_goal = None
                self._drive_pass_through = False
                self._drive_pivoting = False
                self._drive_aligning_yaw = False
                self._pass_through_coast_s = 0.0
                self._pass_through_coast_vx = 0.0
                if self.estop_active:
                    self._cmd_vx, self._cmd_wz = 0.0, 0.0
                    self.vx, self.wz = 0.0, 0.0
                    self._drive_status = "estop"
                    if stage is not None:
                        self._apply_wheel_drives(stage, 0.0, 0.0, use_skid_steer_scale=self._is_physx_active())
                        self._apply_cleaning_deck_visuals(stage, attachment_active=False)
                    return {"ok": False, "cmd": cmd, "error": "estop_active", "vx": 0.0, "wz": 0.0}
                self._cmd_vx = max(-self.MAX_VX_MPS, min(self.MAX_VX_MPS, vx))
                self._cmd_wz = max(-self.MAX_WZ_RPS, min(self.MAX_WZ_RPS, wz))
                is_moving_cmd = abs(self._cmd_vx) > 1e-3 or abs(self._cmd_wz) > 1e-3
                if is_moving_cmd:
                    self._feed_watchdog_unlocked(arm=True)
                else:
                    self._reset_watchdog_unlocked()
                physx_active = self._is_physx_active()
                if not physx_active:
                    self.vx = self._cmd_vx
                    self.wz = self._cmd_wz
                elif not is_moving_cmd:
                    self.vx = 0.0
                    self.wz = 0.0
                self._drive_status = "manual" if is_moving_cmd else "idle"
                if stage is not None:
                    self._apply_wheel_drives(stage, self._cmd_vx, self._cmd_wz, use_skid_steer_scale=physx_active)
                    mods = self._compute_module_status()
                    att_now = bool(mods["attachment_active"])
                    self._apply_cleaning_deck_visuals(stage, attachment_active=att_now)
                    self._last_attachment_active = att_now
                return {
                    "ok": True,
                    "cmd": cmd,
                    "vx": self._cmd_vx,
                    "wz": self._cmd_wz,
                    "drive_status": self._drive_status,
                    "watchdog_ok": bool(self._watchdog_ok),
                    "watchdog_age_ms": float(self._watchdog_age_ms),
                }

            if cmd == "drive_to_pose":
                if self.estop_active:
                    return {"ok": False, "cmd": cmd, "error": "estop_active", "pose": {"x": self.pose[0], "y": self.pose[1], "yaw_deg": self.pose[2]}}
                self._reset_watchdog_unlocked()
                x = float(params.get("x", self.pose[0]))
                y = float(params.get("y", self.pose[1]))
                yaw_raw = params.get("yaw_deg", None)
                yaw_opt = _wrap_angle_deg(float(yaw_raw)) if (yaw_raw is not None and str(yaw_raw).strip() != "") else None
                max_speed = max(0.15, min(self.MAX_VX_MPS, float(params.get("max_speed_mps", 1.25))))
                pos_tol = max(0.05, min(0.45, float(params.get("pos_tol_m", 0.22))))
                yaw_tol = max(2.0, min(45.0, float(params.get("yaw_tol_deg", 10.0))))
                pass_through = bool(params.get("pass_through", False))

                self._pass_through_coast_s = 0.0
                self._pass_through_coast_vx = 0.0
                eff_pos_tol = max(pos_tol, 0.42) if pass_through else pos_tol
                dist = math.hypot(x - self.pose[0], y - self.pose[1])
                yaw_ok = yaw_opt is None or abs(_wrap_angle_deg(yaw_opt - self.pose[2])) <= yaw_tol
                if dist <= eff_pos_tol and (pass_through or yaw_ok):
                    self._drive_goal = None
                    self._drive_pass_through = pass_through
                    self._drive_pivoting = False
                    self._drive_aligning_yaw = False
                    self._drive_status = "reached"
                    if not pass_through:
                        self._cmd_vx = 0.0
                        self._cmd_wz = 0.0
                        self.vx = 0.0
                        self.wz = 0.0
                        if stage is not None:
                            self._apply_wheel_drives(stage, 0.0, 0.0, use_skid_steer_scale=self._is_physx_active())
                            self._apply_cleaning_deck_visuals(stage, attachment_active=False)
                            self._last_attachment_active = False
                else:
                    self._drive_goal = (x, y, yaw_opt)
                    self._drive_max_speed_mps = max_speed
                    self._drive_pos_tol_m = pos_tol
                    self._drive_yaw_tol_deg = yaw_tol
                    self._drive_pass_through = pass_through
                    self._drive_pivoting = False
                    self._drive_aligning_yaw = False
                    self._drive_prev_heading_err = None
                    self._drive_status = "driving"
                return {
                    "ok": True,
                    "cmd": cmd,
                    "drive_status": self._drive_status,
                    "max_speed_mps": round(max_speed, 3),
                    "pass_through": pass_through,
                    "goal": {"x": x, "y": y, "yaw_deg": yaw_opt},
                    "pose": {"x": self.pose[0], "y": self.pose[1], "yaw_deg": self.pose[2]},
                }

            if cmd == "set_site":
                site_id = str(params.get("site_id", "")).strip()
                if site_id not in VALID_SITES:
                    return {"ok": False, "cmd": cmd, "error": f"Unknown site_id {site_id!r}"}
                force_reload = bool(params.get("force_reload", False))
                default_att = "snow_plow_auger" if site_id == "street_plaza" else "indoor_vacuum"
                current_stage_site = self.site_id
                if stage is not None:
                    world = stage.GetPrimAtPath("/World")
                    if world and world.IsValid():
                        sa = world.GetAttribute("cleaner:siteId")
                        if sa and sa.Get():
                            current_stage_site = str(sa.Get())

                needs_reload = force_reload or (stage is None) or (site_id != current_stage_site)
                self.site_id = site_id
                self.attachment_type = default_att
                self._drive_goal = None
                self._drive_status = "idle"
                self._drive_pass_through = False
                self._drive_pivoting = False
                self._drive_aligning_yaw = False
                self._pass_through_coast_s = 0.0
                self._pass_through_coast_vx = 0.0
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0
                self._reset_watchdog_unlocked()

                def _build_site_resp(reloaded: bool) -> dict[str, Any]:
                    return {
                        "ok": True,
                        "cmd": cmd,
                        "site_id": self.site_id,
                        "attachment_type": self.attachment_type,
                        "stage_reloaded": bool(reloaded),
                    }

                if self._site_switch_callback is not None and needs_reload:
                    cb_res = self._site_switch_callback(site_id)
                    if inspect.isawaitable(cb_res):
                        def _finish_async(res_val: Any) -> dict[str, Any]:
                            ok_reloaded = bool(res_val.get("ok", True)) if isinstance(res_val, dict) else bool(res_val)
                            out = _build_site_resp(ok_reloaded)
                            if isinstance(res_val, dict) and not ok_reloaded:
                                out["ok"] = False
                                out["error"] = str(res_val.get("error") or "site_switch_failed")
                            return out

                        if allow_deferred:
                            return _DeferredCommandResponse(awaitable=cb_res, on_complete=_finish_async, cmd=cmd)
                        try:
                            asyncio.get_running_loop()
                            asyncio.ensure_future(cb_res)
                            out = _build_site_resp(True)
                            out["stage_switch_pending"] = True
                            return out
                        except RuntimeError:
                            return _finish_async(asyncio.run(cb_res))
                    ok_reloaded = bool(cb_res.get("ok", True)) if isinstance(cb_res, dict) else bool(cb_res)
                    return _build_site_resp(ok_reloaded)

                if stage is not None:
                    with Usd.EditContext(stage, self._session_layer(stage)):
                        world = stage.GetPrimAtPath("/World")
                        if world and world.IsValid():
                            sa = world.GetAttribute("cleaner:siteId")
                            if sa:
                                sa.Set(site_id)
                        set_robot_attachment(stage, default_att, robot_root_path=self.robot_path)
                    self._apply_cleaning_deck_visuals(stage, attachment_active=False)
                    self._last_attachment_active = False
                return _build_site_resp(False)

            if cmd == "set_attachment":
                att = str(params.get("attachment_type", "")).strip()
                if att not in VALID_ATTACHMENTS:
                    return {"ok": False, "cmd": cmd, "error": f"Unknown attachment_type {att!r}"}
                self.attachment_type = att
                if stage is not None:
                    with Usd.EditContext(stage, self._session_layer(stage)):
                        set_robot_attachment(stage, att, robot_root_path=self.robot_path)
                    self._apply_cleaning_deck_visuals(stage)
                return {"ok": True, "cmd": cmd, "attachment_type": self.attachment_type}

            if cmd == "set_cleaning_deck":
                mode = str(params.get("mode", self.cleaning_mode)).strip()
                active = bool(params.get("active", mode != "idle"))
                if "chute_angle_deg" in params and params["chute_angle_deg"] is not None:
                    self.chute_angle_deg = max(-75.0, min(75.0, float(params["chute_angle_deg"])))
                led = str(params.get("led_color", self.led_color)).strip().lower()
                if self.estop_active:
                    self.cleaning_mode = "idle"
                    self.cleaning_requested_active = False
                    led = "red"
                else:
                    self.cleaning_mode = mode
                    self.cleaning_requested_active = bool(active and mode != "idle")
                modules = self._compute_module_status()
                if stage is not None:
                    self._apply_cleaning_deck_visuals(stage, attachment_active=bool(modules["attachment_active"]))
                    self._apply_led_color(stage, led)
                else:
                    self.led_color = led
                return {
                    "ok": True,
                    "cmd": cmd,
                    "mode": self.cleaning_mode,
                    "active": bool(modules["attachment_active"]),
                    "requested_active": self.cleaning_requested_active,
                    "chute_angle_deg": self.chute_angle_deg,
                    "led_color": self.led_color,
                    "modules": modules,
                }

            if cmd == "clear_target":
                tid = str(params.get("target_id", "")).strip()
                if not tid:
                    return {"ok": False, "cmd": cmd, "error": "target_id is required"}
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                t_prim = stage.GetPrimAtPath(f"/World/Targets/{tid}")
                if not t_prim or not t_prim.IsValid():
                    return {"ok": False, "cmd": cmd, "error": f"target_not_found:{tid}"}
                tr, *_ = UsdGeom.XformCommonAPI(t_prim).GetXformVectors(0)
                kind_attr = t_prim.GetAttribute("cleaner:kind")
                kind = str(kind_attr.Get()) if kind_attr and kind_attr.Get() else ""
                with Usd.EditContext(stage, self._session_layer(stage)):
                    UsdGeom.Imageable(t_prim).MakeInvisible()
                    c_attr = t_prim.GetAttribute("cleaner:cleared")
                    if c_attr:
                        c_attr.Set(True)
                self._last_lidar_pose = None
                grown_dump = None
                if self.site_id == "street_plaza" and kind in ("dry_snow", "wet_snow", ""):
                    grown_dump = self._grow_nearest_snow_dump(stage, float(tr[0]), float(tr[1]))
                return {"ok": True, "cmd": cmd, "target_id": tid, "cleared": True, "snow_dump_grown": grown_dump}

            if cmd == "spawn_target":
                tid = str(params.get("target_id", "")).strip()
                kind = str(params.get("kind", "dry_snow")).strip()
                x = float(params.get("x", 0.0))
                y = float(params.get("y", 0.0))
                radius_m = max(0.15, float(params.get("radius_m", 0.8)))
                if not tid:
                    return {"ok": False, "cmd": cmd, "error": "target_id is required"}
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                t_path = f"/World/Targets/{tid}"
                mesh_dir = self.root / "assets" / "meshes"
                with Usd.EditContext(stage, self._session_layer(stage)):
                    stage.DefinePrim("/World/Targets", "Scope")
                    t_xf = UsdGeom.Xform.Define(stage, t_path)
                    UsdGeom.XformCommonAPI(t_xf).SetTranslate(Gf.Vec3d(x, y, 0.0))
                    UsdGeom.Imageable(t_xf).MakeVisible()
                    tp = t_xf.GetPrim()
                    tp.CreateAttribute("cleaner:targetId", Sdf.ValueTypeNames.String, custom=True).Set(tid)
                    tp.CreateAttribute("cleaner:kind", Sdf.ValueTypeNames.String, custom=True).Set(kind)
                    tp.CreateAttribute("cleaner:radiusM", Sdf.ValueTypeNames.Double, custom=True).Set(radius_m)
                    tp.CreateAttribute("cleaner:cleared", Sdf.ValueTypeNames.Bool, custom=True).Set(False)
                    if not list(tp.GetChildren()):
                        if kind in ("dry_snow", "wet_snow"):
                            m = UsdGeom.Xform.Define(stage, f"{t_path}/Mesh")
                            UsdGeom.XformCommonAPI(m).SetScale(Gf.Vec3f(radius_m, radius_m, 0.55))
                            m.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
                            mat_p = stage.GetPrimAtPath(f"/World/Materials/{kind}")
                            if mat_p and mat_p.IsValid():
                                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(UsdShade.Material(mat_p))
                        elif kind in ("ice_patch", "wet_hazard"):
                            mat_name = "ice_patch" if kind == "ice_patch" else "wet_puddle"
                            mat_p = stage.GetPrimAtPath(f"/World/Materials/{mat_name}")
                            mat = UsdShade.Material(mat_p) if mat_p and mat_p.IsValid() else None
                            if mat is not None:
                                textured_disc_mesh(stage, f"{t_path}/Disc", (0.0, 0.0, 0.004), radius_m, 0.012, mat)
                        elif kind == "dry_trash":
                            m = UsdGeom.Xform.Define(stage, f"{t_path}/DebrisMesh")
                            m.GetPrim().GetReferences().AddReference((mesh_dir / "debris_cluster.usdc").resolve().as_posix())
                        else:
                            mesh_file = "traffic_cone.usdc" if self.site_id == "street_plaza" else "backpack.usdc"
                            m = UsdGeom.Xform.Define(stage, f"{t_path}/ObstacleMesh")
                            m.GetPrim().GetReferences().AddReference((mesh_dir / mesh_file).resolve().as_posix())
                            col = uv_box_mesh(stage, f"{t_path}/Collider", (0.0, 0.0, 0.35), (radius_m * 1.2, radius_m * 1.2, 0.70), None, solid=True)
                            UsdGeom.Imageable(col).MakeInvisible()
                self._last_lidar_pose = None
                return {"ok": True, "cmd": cmd, "target_id": tid, "kind": kind, "x": x, "y": y, "radius_m": radius_m}

            if cmd == "reset_snow_blanket":
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                vertices_restored = 0
                targets_restored = 0
                if self._snow_H0 is None and stage.GetPrimAtPath("/World/SnowField/Surface").IsValid():
                    self._load_snow_heightfield(stage)
                if self._snow_H0 is not None:
                    for haz in list(self._deep_snow_hazards.values()):
                        self._sync_deep_snow_wall_collider(stage, haz, remove=True)
                    self._deep_snow_hazards = {}
                    self._snow_H = self._snow_H0.copy()
                    self._snow_cut_m3 = 0.0
                    self._piles_m3 = 0.0
                    self._last_snow_cut_elapsed_s = 999.0
                    self._ejecta_last_land_xyz = None
                    self._snow_dirty = True
                    self._snow_dirty_bbox = None
                    self._flush_snow_heightfield_to_usd(stage, full_normals=True)
                    vertices_restored = int(self._snow_initial_count)
                self._hide_ejecta_particles(stage, force=True)

                with Usd.EditContext(stage, self._session_layer(stage)):
                    t_root = stage.GetPrimAtPath("/World/Targets")
                    if t_root and t_root.IsValid():
                        for child in t_root.GetChildren():
                            UsdGeom.Imageable(child).MakeVisible()
                            c_attr = child.GetAttribute("cleaner:cleared")
                            if c_attr:
                                c_attr.Set(False)
                            targets_restored += 1
                self._last_lidar_pose = None
                return {
                    "ok": True,
                    "cmd": cmd,
                    "tiles_restored": vertices_restored,
                    "vertices_restored": vertices_restored,
                    "targets_restored": targets_restored,
                    "snow_blanket": self._snow_blanket_summary(),
                    "targets": self._target_summary(stage),
                }

            if cmd == "set_lighting":
                preset = str(params.get("preset", "day")).strip().lower()
                if preset not in VALID_LIGHTING_PRESETS:
                    return {"ok": False, "cmd": cmd, "error": f"Unknown lighting preset {preset!r}"}
                self.lighting = preset
                if stage is not None:
                    world = stage.GetPrimAtPath("/World")
                    if world and world.IsValid() and world.GetVariantSets().HasVariantSet("lighting"):
                        with Usd.EditContext(stage, self._session_layer(stage)):
                            world.GetVariantSet("lighting").SetVariantSelection(preset)
                return {"ok": True, "cmd": cmd, "preset": self.lighting}

            if cmd == "start_pedestrian_patrol":
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                ped = stage.GetPrimAtPath(self.pedestrian_path)
                if not ped or not ped.IsValid():
                    return {"ok": False, "cmd": cmd, "error": f"pedestrian_not_found:{self.pedestrian_path}"}
                wp_attr = ped.GetAttribute("cleaner:waypointsJson")
                waypoints = params.get("waypoints")
                if not waypoints and wp_attr and wp_attr.Get():
                    waypoints = json.loads(str(wp_attr.Get()))
                if not waypoints:
                    waypoints = [[-8.0, 8.0], [8.0, 8.0], [8.0, -1.0], [-8.0, -1.0]]
                speed_mps = float(params.get("speed_mps", 1.0))
                hold_s = float(params.get("hold_s", 2.5))
                loop = bool(params.get("loop", True))
                self._crowd = {}
                self._ped_loop = loop
                self._ped_animator = WaypointPatrolAnimator(waypoints, speed_mps=speed_mps, hold_s=hold_s, loop=loop)
                self._ped_sampler = _PedestrianSkelSampler(stage, self.pedestrian_path)
                self._ped_elapsed_s = 0.0
                self._ped_clip_time_s = 0.0
                self._ped_running = True
                self.step(0.0, stage=stage)
                return {
                    "ok": True,
                    "cmd": cmd,
                    "running": True,
                    "position": list(self._ped_pos),
                    "phase": self._ped_phase,
                    "clip": self._ped_clip,
                }

            if cmd == "stop_pedestrian_patrol":
                if self._crowd:
                    self._clear_crowd_unlocked(stage)
                self._ped_running = False
                self._ped_phase = "parked"
                self._ped_clip = "Idle"
                self._ped_pos = list(self._ped_park_pos)
                self._ped_yaw_deg = float(self._ped_park_yaw_deg)
                if stage is not None:
                    session = self._session_layer(stage)
                    live_anim_path = f"{self.pedestrian_path}/Animations/LivePose"
                    skel_path = f"{self.pedestrian_path}/{SKELETON_REL_PATH}"
                    with Usd.EditContext(stage, session):
                        if session.GetPrimAtPath(live_anim_path):
                            stage.RemovePrim(live_anim_path)
                        skel_spec = session.GetPrimAtPath(skel_path)
                        if skel_spec is not None and "skel:animationSource" in skel_spec.properties:
                            skel_spec.RemoveProperty(skel_spec.properties["skel:animationSource"])
                        ped = stage.GetPrimAtPath(self.pedestrian_path)
                        if ped and ped.IsValid():
                            xf = UsdGeom.XformCommonAPI(ped)
                            xf.SetTranslate(Gf.Vec3d(*self._ped_pos))
                            xf.SetRotate(Gf.Vec3f(0.0, 0.0, self._ped_yaw_deg))
                            a_attr = ped.GetAttribute("cleaner:active")
                            if a_attr:
                                a_attr.Set(False)
                            set_pedestrian_animation(stage, "idle", prim_path=self.pedestrian_path)
                self._last_lidar_pose = None
                return {
                    "ok": True,
                    "cmd": cmd,
                    "running": False,
                    "phase": "parked",
                    "clip": "Idle",
                    "position": list(self._ped_pos),
                    "yaw_deg": self._ped_yaw_deg,
                }

            if cmd == "spawn_crowd":
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                count = max(1, min(MAX_CROWD_SIZE, int(params.get("count", 4))))
                zone_id = params.get("zone_id", "E1")
                speed_mps = float(params.get("speed_mps", 0.9))
                hold_s = float(params.get("hold_s", 2.0))
                loop = bool(params.get("loop", True))
                self._clear_crowd_unlocked(stage)
                site_cfg = self._load_site_cfg(self.site_id)
                routes = build_crowd_patrol_routes(
                    site_cfg,
                    count=count,
                    zone_id=str(zone_id) if zone_id is not None else None,
                    speed_mps=speed_mps,
                    hold_s=hold_s,
                    loop=loop,
                )
                custom_wps = params.get("waypoints_list")
                if isinstance(custom_wps, list):
                    for idx_w, r in enumerate(routes):
                        if idx_w < len(custom_wps) and isinstance(custom_wps[idx_w], list) and len(custom_wps[idx_w]) >= 2:
                            r["waypoints"] = [[float(pt[0]), float(pt[1])] for pt in custom_wps[idx_w]]
                self._ped_sampler = _PedestrianSkelSampler(stage, self.pedestrian_path)
                with Usd.EditContext(stage, self._session_layer(stage)):
                    for r in routes:
                        actor_id = str(r["id"])
                        p_path = str(r["prim_path"])
                        self._ensure_crowd_actor_prim(stage, actor_id)
                        set_pedestrian_visibility_and_collision(stage, p_path, visible=True, collision_enabled=True)
                        anim = WaypointPatrolAnimator(
                            r["waypoints"],
                            speed_mps=float(r["speed_mps"]),
                            hold_s=float(r["hold_s"]),
                            loop=bool(r["loop"]),
                        )
                        t0_off = float(r.get("t_offset_s", 0.0))
                        sample0 = anim.sample_pose(t0_off)
                        self._crowd[actor_id] = {
                            "id": actor_id,
                            "prim_path": p_path,
                            "zone_id": r["zone_id"],
                            "animator": anim,
                            "elapsed_s": t0_off,
                            "clip_time_s": 0.0,
                            "pos": [sample0.x, sample0.y, 0.0],
                            "yaw_deg": sample0.yaw_deg,
                            "phase": sample0.phase,
                            "clip": sample0.clip,
                            "active": True,
                        }
                self._ped_running = True
                self._last_lidar_pose = None
                self.step(0.0, stage=stage)
                peds = self._crowd_pedestrians_snapshot()
                return {
                    "ok": True,
                    "cmd": cmd,
                    "crowd_count": len(peds),
                    "pedestrians": peds,
                }

            if cmd == "clear_crowd":
                self._clear_crowd_unlocked(stage)
                return {
                    "ok": True,
                    "cmd": cmd,
                    "crowd_count": 0,
                    "pedestrians": [],
                }

            if cmd == "spawn_deep_snow":
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                kind = str(params.get("kind", "drift")).strip().lower()
                if kind not in ("drift", "wall"):
                    return {"ok": False, "cmd": cmd, "error": f"Unknown deep snow kind {kind!r}; expected 'drift' or 'wall'"}
                if self._snow_H is None and stage.GetPrimAtPath("/World/SnowField/Surface").IsValid():
                    self._load_snow_heightfield(stage)
                default_depth = 0.95 if kind == "wall" else 0.50
                default_radius = 1.45 if kind == "wall" else 1.25
                default_x, default_y = (-10.0, -1.5) if kind == "wall" else (-12.5, -4.5)
                depth_m = max(0.18, min(1.80, float(params.get("depth_m") if params.get("depth_m") is not None else default_depth)))
                radius_m = max(0.55, min(3.50, float(params.get("radius_m") if params.get("radius_m") is not None else default_radius)))
                x = float(params.get("x") if params.get("x") is not None else default_x)
                y = float(params.get("y") if params.get("y") is not None else default_y)
                self._deep_snow_seq += 1
                hid = str(params.get("hazard_id") or f"deep_snow_{kind}_{self._deep_snow_seq}").strip()
                hazard = {
                    "id": hid,
                    "kind": kind,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "depth_m": round(depth_m, 3),
                    "radius_m": round(radius_m, 3),
                }
                self._deep_snow_hazards[hid] = hazard
                self._apply_deep_snow_hazard_to_grid(hazard)
                self._sync_deep_snow_wall_collider(stage, hazard, remove=False)
                self._flush_snow_heightfield_to_usd(stage, full_normals=False)
                self._last_lidar_pose = None
                return {
                    "ok": True,
                    "cmd": cmd,
                    "hazard_id": hid,
                    "kind": kind,
                    "x": hazard["x"],
                    "y": hazard["y"],
                    "depth_m": hazard["depth_m"],
                    "radius_m": hazard["radius_m"],
                    "hazards": self._deep_snow_hazards_list(),
                }

            if cmd == "clear_deep_snow":
                if stage is None:
                    return {"ok": False, "cmd": cmd, "error": "no_stage"}
                hid_opt = params.get("hazard_id")
                removed_list: list[dict[str, Any]] = []
                if hid_opt is None or str(hid_opt).strip() == "":
                    removed_list = list(self._deep_snow_hazards.values())
                    self._deep_snow_hazards = {}
                else:
                    hid_key = str(hid_opt).strip()
                    rem = self._deep_snow_hazards.pop(hid_key, None)
                    if rem is not None:
                        removed_list.append(rem)
                for rem_h in removed_list:
                    self._sync_deep_snow_wall_collider(stage, rem_h, remove=True)
                    if self._snow_H is not None and self._snow_H0 is not None and self._snow_X is not None and self._snow_Y is not None:
                        r_clr = max(0.75, float(rem_h["radius_m"]) * 1.55)
                        mask_clr = np.hypot(self._snow_X - float(rem_h["x"]), self._snow_Y - float(rem_h["y"])) <= r_clr
                        self._snow_H = np.where(mask_clr, self._snow_H0, self._snow_H)
                        self._snow_dirty = True
                        self._snow_dirty_bbox = None
                # Re-apply any remaining hazards
                for keep_h in self._deep_snow_hazards.values():
                    self._apply_deep_snow_hazard_to_grid(keep_h)
                if self._snow_dirty:
                    self._flush_snow_heightfield_to_usd(stage, full_normals=True)
                self._last_lidar_pose = None
                return {
                    "ok": True,
                    "cmd": cmd,
                    "remaining": len(self._deep_snow_hazards),
                    "hazards": self._deep_snow_hazards_list(),
                }

            if cmd == "safe_stop":
                self.estop_active = True
                self._reset_watchdog_unlocked()
                self._drive_goal = None
                self._drive_status = "estop"
                self._drive_pass_through = False
                self._drive_pivoting = False
                self._drive_aligning_yaw = False
                self._pass_through_coast_s = 0.0
                self._pass_through_coast_vx = 0.0
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0
                self.cleaning_mode = "idle"
                self.cleaning_requested_active = False
                self._last_attachment_active = False
                if stage is not None:
                    self._apply_wheel_drives(stage, 0.0, 0.0, use_skid_steer_scale=self._is_physx_active())
                    self._apply_cleaning_deck_visuals(stage, attachment_active=False)
                    self._apply_led_color(stage, "red")
                else:
                    self.led_color = "red"
                return {"ok": True, "cmd": cmd, "estop_active": True, "led_color": "red"}

            if cmd == "clear_safe_stop":
                self.estop_active = False
                self._reset_watchdog_unlocked()
                if self._drive_status in ("estop", "watchdog_stop"):
                    self._drive_status = "idle"
                if stage is not None:
                    self._apply_led_color(stage, "blue")
                else:
                    self.led_color = "blue"
                return {"ok": True, "cmd": cmd, "estop_active": False, "watchdog_ok": True, "led_color": "blue"}

            return {"ok": False, "cmd": cmd, "error": f"unknown_command:{cmd}", "supported": list(LOCKED_COMMANDS)}

    # ------------------------------------------------------------------
    # TCP Newline-Delimited JSON Server Lifecycle
    # ------------------------------------------------------------------
    def _make_tcp_handler(self):
        controller = self

        class _TcpHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        req = json.loads(line)
                        if not isinstance(req, dict):
                            resp = {"ok": False, "error": "request_must_be_json_object"}
                        else:
                            # Thread-safe: routes through Kit main-thread queue when attach_kit_stream=True
                            resp = controller.dispatch_command(req)
                    except json.JSONDecodeError as exc:
                        resp = {"ok": False, "error": f"invalid_json:{exc}"}
                    except Exception as exc:
                        resp = {"ok": False, "error": f"internal_error:{exc}"}
                    out = (json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8")
                    try:
                        self.wfile.write(out)
                        self.wfile.flush()
                    except OSError:
                        break

        return _TcpHandler

    def _attach_kit_hooks(self) -> None:
        import carb.eventdispatcher
        import omni.kit.app
        import omni.usd

        app = omni.kit.app.get_app()
        ctx = omni.usd.get_context()
        self._last_wall_s = time.monotonic()

        def _on_update(event) -> None:
            # Always drain queued TCP commands on Kit's main thread first!
            self.process_pending_commands()
            if self._switching_stage:
                return
            now = time.monotonic()
            dt = None
            try:
                payload = getattr(event, "payload", None)
                if payload is not None and "dt" in payload:
                    dt = float(payload["dt"])
            except Exception:
                dt = None
            if dt is None or not math.isfinite(dt) or dt <= 0.0:
                dt = 0.0 if self._last_wall_s is None else (now - self._last_wall_s)
            self._last_wall_s = now
            self.step(dt)

        def _on_stage_closing(_event) -> None:
            self._ped_running = False
            self._ped_sampler = None
            self._drive_goal = None
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._prev_physx_pose = None
            if self._switching_stage:
                # Planned site switch: keep Kit update subscription & TCP :8227 alive!
                self._explicit_stage = None
                return
            self._update_sub = None
            self._stage_closing_sub = None
            self._drain_pending_commands_with_error("stage_closing")

        self._update_sub = app.get_update_event_stream().create_subscription_to_pop(
            _on_update, name="cleanbot.live_controller.update"
        )
        self._stage_closing_sub = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=ctx.stage_event_name(omni.usd.StageEventType.CLOSING),
            on_event=_on_stage_closing,
            observer_name="cleanbot.live_controller.stage_closing",
        )

    def start_tcp_server(
        self,
        *,
        host: str = DEFAULT_TCP_HOST,
        port: int = DEFAULT_TCP_PORT,
        attach_kit_stream: bool = True,
    ) -> dict[str, Any]:
        if self._tcp_server is not None:
            return {"ok": True, "running": True, "host": self.tcp_host, "port": self.tcp_port, "already_running": True}
        self.tcp_host = str(host)
        self._use_main_thread_queue = bool(attach_kit_stream)
        self._kit_attached = bool(attach_kit_stream)
        if attach_kit_stream:
            try:
                self._attach_kit_hooks()
            except Exception as exc:
                self._use_main_thread_queue = False
                self._kit_attached = False
                return {"ok": False, "running": False, "host": self.tcp_host, "port": int(port), "error": f"Kit hook attach failed: {exc}"}
        srv = _ReuseThreadingTCPServer((self.tcp_host, int(port)), self._make_tcp_handler())
        self._tcp_server = srv
        self.tcp_port = int(srv.server_address[1])
        self._tcp_thread = threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.15}, name=f"cleanbot-tcp-{self.tcp_port}", daemon=True
        )
        self._tcp_thread.start()
        return {"ok": True, "running": True, "host": self.tcp_host, "port": self.tcp_port, "already_running": False}

    def stop_tcp_server(self) -> dict[str, Any]:
        self._ped_running = False
        self._drive_goal = None
        self._use_main_thread_queue = False
        self._kit_attached = False
        self._switching_stage = False
        self._update_sub = None
        self._stage_closing_sub = None
        self._drain_pending_commands_with_error("server_stopping")
        srv = self._tcp_server
        self._tcp_server = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        t = self._tcp_thread
        self._tcp_thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        if getattr(sys, _CTRL_SYS_ATTR, None) is self:
            setattr(sys, _CTRL_SYS_ATTR, None)
        return {"ok": True, "running": False, "port": self.tcp_port}


def send_tcp_command(
    payload: dict[str, Any],
    *,
    host: str = DEFAULT_TCP_HOST,
    port: int = DEFAULT_TCP_PORT,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Client helper to send a single newline-delimited JSON command to `:8227`."""
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(raw)
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in chunk:
                break
    line = buf.decode("utf-8", errors="replace").splitlines()[0]
    return json.loads(line)


def start_live_services(
    *,
    tcp_port: int = DEFAULT_TCP_PORT,
    http_port: int = DEFAULT_HTTP_PORT,
    host: str = DEFAULT_TCP_HOST,
    stage: Any | None = None,
    attach_kit_stream: bool = True,
    site_switch_callback: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Idempotently start singleton TCP `:8227` controller and HTTP `:8765` camera server."""
    ctrl = getattr(sys, _CTRL_SYS_ATTR, None)
    if ctrl is None or not isinstance(ctrl, LiveCleanerController):
        ctrl = LiveCleanerController(stage=stage, site_switch_callback=site_switch_callback)
        setattr(sys, _CTRL_SYS_ATTR, ctrl)
    else:
        if stage is not None:
            ctrl.set_stage(stage)
        if site_switch_callback is not None:
            ctrl.set_site_switch_callback(site_switch_callback)
    tcp_res = ctrl.start_tcp_server(host=host, port=tcp_port, attach_kit_stream=attach_kit_stream)

    cam_srv = getattr(sys, _CAM_HTTP_SYS_ATTR, None)
    if cam_srv is None or not isinstance(cam_srv, CleanerCameraHttpServer):
        cam_srv = CleanerCameraHttpServer(host=host, port=http_port)
        setattr(sys, _CAM_HTTP_SYS_ATTR, cam_srv)
    http_res = cam_srv.start(attach_kit_stream=attach_kit_stream)
    return {"ok": bool(tcp_res.get("ok") and http_res.get("ok")), "tcp": tcp_res, "http": http_res}


def stop_live_services() -> dict[str, Any]:
    ctrl = getattr(sys, _CTRL_SYS_ATTR, None)
    cam_srv = getattr(sys, _CAM_HTTP_SYS_ATTR, None)
    tcp_res = ctrl.stop_tcp_server() if ctrl is not None else {"ok": True, "running": False}
    http_res = cam_srv.stop() if cam_srv is not None else {"ok": True, "running": False}
    return {"ok": True, "tcp": tcp_res, "http": http_res}
