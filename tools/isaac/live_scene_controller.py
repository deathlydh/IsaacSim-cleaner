"""Live Isaac Sim 6.1 Scene Controller (TCP :8227 JSON) & Dual-Camera HTTP Server (:8765).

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
  `start_pedestrian_patrol`, `stop_pedestrian_patrol`, `safe_stop`, `clear_safe_stop`.

Locked HTTP `:8765` endpoints:
  `GET /frame.jpg?camera=front|floor` (alias `/latest.jpg`),
  `GET /stream.mjpg?camera=front|floor`,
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
from PIL import Image

ISAAC_DIR = Path(__file__).resolve().parent
ROOT = ISAAC_DIR.parents[1]
for _p in (str(ROOT), str(ISAAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cleanbot import LED_COLOR_PALETTE, VALID_ATTACHMENTS, set_robot_attachment
from humanoid_actor import (
    DEFAULT_PEDESTRIAN_PRIM_PATH,
    SKELETON_REL_PATH,
    WaypointPatrolAnimator,
    load_retargeted_anims,
    set_pedestrian_animation,
)
from usd_env import import_pxr
from usd_helpers import textured_disc_mesh, uv_box_mesh

DEFAULT_TCP_HOST = "127.0.0.1"
DEFAULT_TCP_PORT = 8227
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8765

VALID_LIGHTING_PRESETS = ("day", "dusk", "night")
VALID_SITES = ("street_plaza", "campus_hall")
STREET_PLAZA_PED_PARK_POS: tuple[float, float, float] = (-1.2, 12.6, 0.0)
STREET_PLAZA_PED_PARK_YAW_DEG: float = -90.0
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
# Dual-Camera HTTP JPEG / MJPEG Server (port 8765)
# ---------------------------------------------------------------------------
class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class CleanerCameraHttpServer:
    """Thread-safe dual-camera HTTP server (`front` & `floor`) on `:8765`.

    Strictly read-only with respect to Isaac Sim camera render products.
    """

    def __init__(
        self,
        *,
        host: str = DEFAULT_HTTP_HOST,
        port: int = DEFAULT_HTTP_PORT,
        fps: float = 10.0,
        quality: int = 84,
        camera_providers: dict[str, Callable[[], Any]] | None = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.target_fps = max(1.0, min(30.0, float(fps)))
        self.quality = max(10, min(98, int(quality)))
        self._providers: dict[str, Callable[[], Any]] = dict(camera_providers or {})

        self._lock = threading.Lock()
        self._buffers: dict[str, dict[str, Any]] = {
            "front": {"jpeg": None, "width": 0, "height": 0, "frames": 0, "ts": None},
            "floor": {"jpeg": None, "width": 0, "height": 0, "frames": 0, "ts": None},
        }
        self._last_poll_ts = 0.0
        self._running = False
        self._switching_stage = False
        self._httpd: _ReuseThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._update_sub = None
        self._stage_closing_sub = None

    def begin_stage_switch(self) -> None:
        """Pause read-only camera polling during a planned scene switch without closing HTTP :8765."""
        self._switching_stage = True
        setattr(sys, "_cleanbot_cameras", {})

    def end_stage_switch(self) -> None:
        """Resume read-only camera polling after the new stage and RTX cameras are ready."""
        self._switching_stage = False
        self.poll_cameras_once(force=True)

    @property
    def running(self) -> bool:
        return bool(self._running and self._httpd is not None)

    def update_frame(self, rgb: np.ndarray, camera: str = "front") -> bool:
        cam_key = "floor" if str(camera).lower() == "floor" else "front"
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
        return True

    def get_latest_jpeg(self, camera: str = "front") -> bytes | None:
        cam_key = "floor" if str(camera).lower() == "floor" else "front"
        with self._lock:
            return self._buffers[cam_key]["jpeg"]

    def health(self) -> dict[str, Any]:
        now = time.monotonic()
        cams: dict[str, Any] = {}
        with self._lock:
            for k, slot in self._buffers.items():
                age = round(max(0.0, now - slot["ts"]), 3) if slot["ts"] is not None else None
                cams[k] = {
                    "frames": int(slot["frames"]),
                    "width": int(slot["width"]),
                    "height": int(slot["height"]),
                    "age_s": age,
                    "ready": slot["jpeg"] is not None,
                }
        return {
            "ok": True,
            "running": self.running,
            "host": self.host,
            "port": int(self.port),
            "fps": float(self.target_fps),
            "cameras": cams,
        }

    def poll_cameras_once(self, *, force: bool = False) -> None:
        if not self._running or self._switching_stage:
            return
        now = time.monotonic()
        if not force and (now - self._last_poll_ts) < (1.0 / self.target_fps):
            return
        self._last_poll_ts = now
        live_reg = getattr(sys, "_cleanbot_cameras", None)
        for cam_key in ("front", "floor"):
            cam = None
            if cam_key in self._providers:
                try:
                    cam = self._providers[cam_key]()
                except Exception:
                    cam = None
            elif isinstance(live_reg, dict):
                cam = live_reg.get(cam_key)
            if cam is not None and callable(getattr(cam, "get_rgb", None)):
                try:
                    rgb = cam.get_rgb()
                    if rgb is not None:
                        self.update_frame(rgb, camera=cam_key)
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
                cam = (qs.get("camera") or ["front"])[0]
                try:
                    if path in ("/frame.jpg", "/latest.jpg"):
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
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(jpeg)
                        return

                    if path == "/stream.mjpg":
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
        self._thread = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.15}, name=f"cleanbot-cam-http-{self.port}", daemon=True
        )
        self._thread.start()
        if attach_kit_stream:
            self._attach_kit_hooks()
        self.poll_cameras_once(force=True)
        st = self.health()
        st["already_running"] = False
        return st

    def stop(self) -> dict[str, Any]:
        was_running = self._running or self._httpd is not None
        self._running = False
        self._update_sub = None
        self._stage_closing_sub = None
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
    # Skid-steer effective half-track accounts for lateral tire scrub on 4WD rovers
    SKID_STEER_HALF_TRACK_M: float = 0.56
    MAX_VX_MPS: float = 1.85
    MAX_WZ_RPS: float = 2.40
    TURN_IN_PLACE_ERR_DEG: float = 75.0
    MAX_WHEEL_JOINT_VEL_DEG_S: float = 1800.0
    BLADE_FORWARD_OFFSET_M: float = 0.75
    BLADE_CLEAR_RADIUS_M: float = 1.05
    LIDAR_NUM_RAYS: int = 90
    LIDAR_MIN_RANGE_M: float = 0.25
    LIDAR_MAX_RANGE_M: float = 20.0
    OBSTACLE_STOP_DIST_M: float = 1.20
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
    ) -> None:
        self.root = Path(root).resolve()
        self.robot_path = robot_path
        self.pedestrian_path = pedestrian_path
        self._explicit_stage = stage
        self._site_switch_callback = site_switch_callback
        self._physics_mode_override = physics_mode
        self.command_dispatch_timeout_s = max(0.2, float(command_dispatch_timeout_s))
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
        self._last_plume_visible: bool | None = None
        self.chute_angle_deg: float = 35.0
        self.led_color: str = "blue"
        self.estop_active: bool = False
        self._auger_angle_deg: float = 0.0
        self._brush_angle_deg: float = 0.0
        self._wheel_angle_left_deg: float = 0.0
        self._wheel_angle_right_deg: float = 0.0

        # Indexed clearable 3D snow blanket tiles (`/World/SnowBlanket/*`)
        self._snow_tiles: list[dict[str, Any]] = []
        self._snow_cleared_count: int = 0

        # Closed-loop drive_to_pose controller state (no instant teleportation)
        self._drive_goal: tuple[float, float, float | None] | None = None
        self._drive_status: str = "idle"  # idle|driving|reached|obstacle_waiting|manual|estop
        self._drive_max_speed_mps: float = 1.25
        self._drive_pos_tol_m: float = 0.22
        self._drive_yaw_tol_deg: float = 10.0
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

    def set_site_switch_callback(self, callback: Callable[[str], Any] | None) -> None:
        with self._lock:
            self._site_switch_callback = callback

    def begin_stage_switch(self) -> None:
        """Suspend stepping & preserve Kit hooks during an intentional `set_site` scene reload."""
        with self._lock:
            self._switching_stage = True
            self._drive_goal = None
            self._drive_status = "idle"
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._prev_physx_pose = None
            self._ped_running = False
            self._ped_sampler = None
            self._snow_tiles = []
            self._snow_cleared_count = 0
            self._last_plume_visible = None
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
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._last_lidar_pose = None
            self._snow_tiles = []
            self._snow_cleared_count = 0
            self._last_plume_visible = None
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

        self._index_snow_blanket(stage)
        self._apply_cleaning_deck_visuals(stage, attachment_active=self._compute_module_status()["attachment_active"])

    def _index_snow_blanket(self, stage: Any) -> int:
        """Index all `/World/SnowBlanket/*` tile prim paths, world `(x, y)` centers, and cleared status."""
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        tiles: list[dict[str, Any]] = []
        cleared_cnt = 0
        blanket = stage.GetPrimAtPath("/World/SnowBlanket") if stage is not None else None
        if blanket and blanket.IsValid():
            for child in blanket.GetChildren():
                cx: float | None = None
                cy: float | None = None
                cxy_attr = child.GetAttribute("cleaner:centerXY")
                if cxy_attr and cxy_attr.Get() is not None:
                    v = cxy_attr.Get()
                    cx, cy = float(v[0]), float(v[1])
                else:
                    try:
                        tr, *_ = UsdGeom.XformCommonAPI(child).GetXformVectors(0)
                        cx, cy = float(tr[0]), float(tr[1])
                    except Exception:
                        try:
                            mat = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                            tr = mat.ExtractTranslation()
                            cx, cy = float(tr[0]), float(tr[1])
                        except Exception:
                            continue
                c_attr = child.GetAttribute("cleaner:cleared")
                is_cleared = bool(c_attr.Get()) if c_attr and c_attr.Get() is not None else False
                if not is_cleared:
                    try:
                        if UsdGeom.Imageable(child).ComputeVisibility() == UsdGeom.Tokens.invisible:
                            is_cleared = True
                    except Exception:
                        pass
                if is_cleared:
                    cleared_cnt += 1
                tiles.append(
                    {
                        "path": str(child.GetPath()),
                        "x": float(cx),
                        "y": float(cy),
                        "cleared": bool(is_cleared),
                    }
                )
        self._snow_tiles = tiles
        self._snow_cleared_count = cleared_cnt
        return len(tiles)

    def _snow_blanket_summary(self) -> dict[str, Any]:
        total = len(self._snow_tiles)
        cleared = int(self._snow_cleared_count)
        pct = round((100.0 * cleared / total), 2) if total > 0 else 0.0
        return {"total": total, "cleared": cleared, "pct": pct}

    def _clear_snow_blanket_under_blade(self, stage: Any) -> int:
        """Hide visible `/World/SnowBlanket/*` tiles swept by CleanBot's front plow/auger blade."""
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        if self.site_id != "street_plaza" or stage is None:
            return 0
        if not self._snow_tiles:
            blanket = stage.GetPrimAtPath("/World/SnowBlanket")
            if blanket and blanket.IsValid():
                self._index_snow_blanket(stage)
            if not self._snow_tiles:
                return 0

        yaw_rad = math.radians(self.pose[2])
        x_blade = self.pose[0] + self.BLADE_FORWARD_OFFSET_M * math.cos(yaw_rad)
        y_blade = self.pose[1] + self.BLADE_FORWARD_OFFSET_M * math.sin(yaw_rad)
        r2 = self.BLADE_CLEAR_RADIUS_M * self.BLADE_CLEAR_RADIUS_M

        hits = [
            tile
            for tile in self._snow_tiles
            if (not tile["cleared"])
            and ((tile["x"] - x_blade) ** 2 + (tile["y"] - y_blade) ** 2) <= r2
        ]
        if not hits:
            return 0

        with Usd.EditContext(stage, self._session_layer(stage)):
            for tile in hits:
                prim = stage.GetPrimAtPath(tile["path"])
                if prim and prim.IsValid():
                    UsdGeom.Imageable(prim).MakeInvisible()
                    c_attr = prim.GetAttribute("cleaner:cleared")
                    if c_attr:
                        c_attr.Set(True)
                tile["cleared"] = True
                self._snow_cleared_count += 1
        return len(hits)

    def _session_layer(self, stage: Any) -> Any:
        return stage.GetSessionLayer() or stage.GetRootLayer()

    def _compute_module_status(self) -> dict[str, Any]:
        """Strict 3-module hardware interlock (DriveBase -> PerceptionDeck -> CleaningAttachment)."""
        moving = (abs(self.vx) > 0.03 or abs(self.wz) > 0.05) and not self.estop_active
        interlock_ok = bool(
            moving
            and self.attachment_coupled
            and self.cleaning_mode != "idle"
            and not self.estop_active
        )
        attachment_active = bool(self.cleaning_requested_active and interlock_ok)
        return {
            "drive_base_moving": moving,
            "drive_base_ok": not self.estop_active,
            "perception_analyzing": bool(moving and not self.estop_active),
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
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
            self.vx = 0.0
            self.wz = 0.0
            self._prev_physx_pose = (float(x), float(y), _wrap_angle_deg(yaw_deg))
            if stage is not None:
                self._apply_wheel_drives(stage, 0.0, 0.0)
                self._apply_robot_pose_kinematic(stage, x, y, yaw_deg)
            else:
                self.pose = [round(float(x), 4), round(float(y), 4), round(_wrap_angle_deg(yaw_deg), 2)]

    def _apply_cleaning_deck_visuals(self, stage: Any, *, attachment_active: bool | None = None) -> None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        att_path = f"{self.robot_path}/CleaningAttachment"
        eff_active = self._compute_module_status()["attachment_active"] if attachment_active is None else bool(attachment_active)
        with Usd.EditContext(stage, self._session_layer(stage)):
            # Rotate DischargeChute to chute_angle_deg
            chute = stage.GetPrimAtPath(f"{att_path}/DischargeChute")
            if chute and chute.IsValid():
                xf = UsdGeom.Xformable(chute)
                ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateZ]
                op = ops[0] if ops else xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
                op.Set(float(self.chute_angle_deg))

            # 3D SnowThrowPlume visibility: strictly ON only when snow_blower/turbo AND base moving (interlock)
            plume = stage.GetPrimAtPath(f"{att_path}/DischargeChute/SnowThrowPlume")
            show_plume = bool(
                eff_active
                and self.attachment_type == "snow_plow_auger"
                and self.cleaning_mode in ("snow_blower", "turbo")
            )
            if plume and plume.IsValid():
                plume_img = UsdGeom.Imageable(plume)
                if show_plume:
                    plume_img.MakeVisible()
                else:
                    plume_img.MakeInvisible()
                self._last_plume_visible = show_plume
            else:
                self._last_plume_visible = None

            # Raise/lower PlowBlade strictly gated by hardware interlock (attachment_active)
            blade = stage.GetPrimAtPath(f"{att_path}/PlowBlade")
            if blade and blade.IsValid():
                blade_z = 0.016 if (eff_active and self.cleaning_mode in ("snow_plow", "snow_blower", "turbo")) else 0.056
                xf = UsdGeom.Xformable(blade)
                ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
                op = ops[0] if ops else xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
                op.Set(Gf.Vec3d(0.72, 0.0, blade_z))

            # Auger & Side brush rotations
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
        if (
            not force
            and len(self._last_lidar_scan.get("lidar_points", [])) == self.LIDAR_NUM_RAYS
            and self._last_lidar_pose == cur_pose
            and (now - self._last_lidar_ts) < 0.08
            and not self._ped_running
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
            # Include Pedestrian01 collider footprint
            if self._ped_pos is not None and len(self._ped_pos) >= 2:
                circles.append((float(self._ped_pos[0]), float(self._ped_pos[1]), 0.42))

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

            # 2. Step 101-joint pedestrian patrol BEFORE LiDAR scan so scan sees latest pedestrian pose
            if self._ped_running and self._ped_animator is not None:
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

            # 4. Closed-loop P/PD controller for `drive_to_pose` (or direct velocity control)
            if self.estop_active:
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0
                self._drive_goal = None
                self._drive_status = "estop"
                self._apply_wheel_drives(st, 0.0, 0.0, use_skid_steer_scale=physx_active)
            elif self._drive_goal is not None:
                gx, gy, gyaw_opt = self._drive_goal
                dx = gx - self.pose[0]
                dy = gy - self.pose[1]
                dist = math.hypot(dx, dy)
                vx_cmd = 0.0
                wz_cmd = 0.0

                if dist > self._drive_pos_tol_m:
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    err_deg = _wrap_angle_deg(target_yaw - self.pose[2])
                    err_rad = math.radians(err_deg)
                    d_err = (
                        0.0
                        if (self._drive_prev_heading_err is None or dt <= 0.0)
                        else (err_rad - self._drive_prev_heading_err) / max(dt, 0.01)
                    )
                    self._drive_prev_heading_err = err_rad
                    wz_cmd = max(-self.MAX_WZ_RPS, min(self.MAX_WZ_RPS, 2.35 * err_rad + 0.14 * d_err))
                    # Prevent close-range limit-cycle orbiting around waypoints in 1.0x real-time 4WD skid-steer:
                    # keep wide sweeping arcs (<= 75 deg) far from goal, but pivot cleanly if misaligned within 1.25 m.
                    eff_turn_deg = 28.0 if dist < 1.25 else self.TURN_IN_PLACE_ERR_DEG
                    if abs(err_deg) > eff_turn_deg:
                        # Turn in place for sharp heading errors (> 75 deg far, > 28 deg near goal)
                        vx_cmd = 0.0
                        if abs(wz_cmd) < 0.45:
                            wz_cmd = math.copysign(0.45, err_rad)
                    else:
                        # Smoothly arc toward waypoint while driving forward with proportional close-range braking
                        align = max(0.25, math.cos(err_rad))
                        approach_v = (
                            min(self._drive_max_speed_mps, max(0.14, 1.05 * dist))
                            if dist < 1.25
                            else self._drive_max_speed_mps
                        )
                        vx_cmd = max(0.14, approach_v * align)
                        vx_cmd = min(self._drive_max_speed_mps, vx_cmd)
                        if not physx_active and dt > 0.0:
                            vx_cmd = min(vx_cmd, dist / dt)
                    if not physx_active and dt > 0.0:
                        max_step_wz = abs(err_rad) / dt
                        if abs(wz_cmd) > max_step_wz:
                            wz_cmd = math.copysign(max_step_wz, err_rad)

                    # Forward obstacle safety hold during forward driving (allows turning away)
                    front_obs = bool(scan.get("obstacle_detected"))
                    front_dist = scan.get("obstacle_distance_m")
                    if vx_cmd > 0.05 and front_obs and front_dist is not None and float(front_dist) < 1.15:
                        vx_cmd = 0.0
                        wz_cmd = 0.0
                        self._drive_status = "obstacle_waiting"
                    else:
                        self._drive_status = "driving"
                else:
                    # Within position tolerance: finish immediately if yaw_deg is None, else align final yaw
                    if gyaw_opt is None:
                        self._drive_goal = None
                        self._drive_status = "reached"
                        vx_cmd = 0.0
                        wz_cmd = 0.0
                    else:
                        yaw_err_deg = _wrap_angle_deg(gyaw_opt - self.pose[2])
                        if abs(yaw_err_deg) <= self._drive_yaw_tol_deg:
                            self._drive_goal = None
                            self._drive_status = "reached"
                            vx_cmd = 0.0
                            wz_cmd = 0.0
                        else:
                            yaw_err_rad = math.radians(yaw_err_deg)
                            max_align_wz = min(1.80, self.MAX_WZ_RPS)
                            wz_cmd = max(-max_align_wz, min(max_align_wz, 2.10 * yaw_err_rad))
                            if abs(wz_cmd) < 0.32:
                                wz_cmd = math.copysign(0.32, yaw_err_rad)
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
                # Direct velocity command mode (teleop / idle)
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

            # 5. Strict 3-Module Hardware Interlock: spin auger/brushes & clear snow blanket ONLY when active!
            modules = self._compute_module_status()
            att_active = bool(modules["attachment_active"])
            if att_active:
                if self.attachment_type == "snow_plow_auger":
                    if self.cleaning_mode in ("snow_blower", "turbo"):
                        rpm = 260.0 if self.cleaning_mode == "turbo" else 180.0
                        self._auger_angle_deg = (self._auger_angle_deg + rpm * 6.0 * dt) % 360.0
                else:
                    if self.cleaning_mode in ("vacuum_eco", "vacuum_turbo", "turbo"):
                        rpm = 145.0 if self.cleaning_mode in ("vacuum_turbo", "turbo") else 95.0
                        self._brush_angle_deg = (self._brush_angle_deg + rpm * 6.0 * dt) % 360.0
                self._apply_cleaning_deck_visuals(st, attachment_active=True)
                if self.site_id == "street_plaza":
                    self._clear_snow_blanket_under_blade(st)
            elif self._last_attachment_active or self._last_plume_visible is True:
                # Immediately lift blade, freeze auger/brushes, and extinguish SnowThrowPlume when DriveBase stops!
                self._apply_cleaning_deck_visuals(st, attachment_active=False)
            self._last_attachment_active = att_active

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
                    "modules": modules,
                    "lidar_points": scan["lidar_points"],
                    "lidar_source": scan["source"],
                    "obstacle_detected": bool(scan["obstacle_detected"]),
                    "obstacle_distance_m": scan["obstacle_distance_m"],
                    "obstacle_xy": scan["obstacle_xy"],
                    "pedestrian": {
                        "running": self._ped_running,
                        "position": list(self._ped_pos),
                        "yaw_deg": self._ped_yaw_deg,
                        "phase": self._ped_phase,
                        "clip": self._ped_clip,
                    },
                    "targets": self._target_summary(stage),
                    "snow_blanket": self._snow_blanket_summary(),
                }

            if cmd == "set_robot_velocity":
                vx = float(params.get("vx", 0.0))
                wz = float(params.get("wz", 0.0))
                self._drive_goal = None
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
                physx_active = self._is_physx_active()
                if not physx_active:
                    self.vx = self._cmd_vx
                    self.wz = self._cmd_wz
                elif abs(self._cmd_vx) < 1e-3 and abs(self._cmd_wz) < 1e-3:
                    self.vx = 0.0
                    self.wz = 0.0
                self._drive_status = "manual" if (abs(self._cmd_vx) > 1e-3 or abs(self._cmd_wz) > 1e-3) else "idle"
                if stage is not None:
                    self._apply_wheel_drives(stage, self._cmd_vx, self._cmd_wz, use_skid_steer_scale=physx_active)
                    mods = self._compute_module_status()
                    att_now = bool(mods["attachment_active"])
                    self._apply_cleaning_deck_visuals(stage, attachment_active=att_now)
                    self._last_attachment_active = att_now
                return {"ok": True, "cmd": cmd, "vx": self._cmd_vx, "wz": self._cmd_wz, "drive_status": self._drive_status}

            if cmd == "drive_to_pose":
                if self.estop_active:
                    return {"ok": False, "cmd": cmd, "error": "estop_active", "pose": {"x": self.pose[0], "y": self.pose[1], "yaw_deg": self.pose[2]}}
                x = float(params.get("x", self.pose[0]))
                y = float(params.get("y", self.pose[1]))
                yaw_raw = params.get("yaw_deg", None)
                yaw_opt = _wrap_angle_deg(float(yaw_raw)) if (yaw_raw is not None and str(yaw_raw).strip() != "") else None
                max_speed = max(0.15, min(self.MAX_VX_MPS, float(params.get("max_speed_mps", 1.25))))
                pos_tol = max(0.05, min(0.45, float(params.get("pos_tol_m", 0.22))))
                yaw_tol = max(2.0, min(45.0, float(params.get("yaw_tol_deg", 10.0))))

                dist = math.hypot(x - self.pose[0], y - self.pose[1])
                yaw_ok = yaw_opt is None or abs(_wrap_angle_deg(yaw_opt - self.pose[2])) <= yaw_tol
                if dist <= pos_tol and yaw_ok:
                    self._drive_goal = None
                    self._cmd_vx = 0.0
                    self._cmd_wz = 0.0
                    self.vx = 0.0
                    self.wz = 0.0
                    self._drive_status = "reached"
                    if stage is not None:
                        self._apply_wheel_drives(stage, 0.0, 0.0, use_skid_steer_scale=self._is_physx_active())
                        self._apply_cleaning_deck_visuals(stage, attachment_active=False)
                        self._last_attachment_active = False
                else:
                    self._drive_goal = (x, y, yaw_opt)
                    self._drive_max_speed_mps = max_speed
                    self._drive_pos_tol_m = pos_tol
                    self._drive_yaw_tol_deg = yaw_tol
                    self._drive_prev_heading_err = None
                    self._drive_status = "driving"
                return {
                    "ok": True,
                    "cmd": cmd,
                    "drive_status": self._drive_status,
                    "max_speed_mps": round(max_speed, 3),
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
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                self.vx = 0.0
                self.wz = 0.0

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
                tiles_restored = 0
                targets_restored = 0
                with Usd.EditContext(stage, self._session_layer(stage)):
                    blanket = stage.GetPrimAtPath("/World/SnowBlanket")
                    if blanket and blanket.IsValid():
                        if not self._snow_tiles:
                            self._index_snow_blanket(stage)
                        for child in blanket.GetChildren():
                            UsdGeom.Imageable(child).MakeVisible()
                            c_attr = child.GetAttribute("cleaner:cleared")
                            if c_attr:
                                c_attr.Set(False)
                            tiles_restored += 1
                    for tile in self._snow_tiles:
                        tile["cleared"] = False
                    self._snow_cleared_count = 0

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
                    "tiles_restored": tiles_restored,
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

            if cmd == "safe_stop":
                self.estop_active = True
                self._drive_goal = None
                self._drive_status = "estop"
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
                if self._drive_status == "estop":
                    self._drive_status = "idle"
                if stage is not None:
                    self._apply_led_color(stage, "blue")
                else:
                    self.led_color = "blue"
                return {"ok": True, "cmd": cmd, "estop_active": False, "led_color": "blue"}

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
