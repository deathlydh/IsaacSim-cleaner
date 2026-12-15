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
  `set_cleaning_deck`, `clear_target`, `spawn_target`, `set_lighting`,
  `start_pedestrian_patrol`, `stop_pedestrian_patrol`, `safe_stop`, `clear_safe_stop`.

Locked HTTP `:8765` endpoints:
  `GET /frame.jpg?camera=front|floor` (alias `/latest.jpg`),
  `GET /stream.mjpg?camera=front|floor`,
  `GET /health` (alias `/status`).
"""
from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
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
        self._httpd: _ReuseThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._update_sub = None
        self._stage_closing_sub = None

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
        if not self._running:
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
            if self._running:
                self.poll_cameras_once()

        def _on_stage_closing(_event) -> None:
            # Stop HTTP server without touching camera render products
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
    """Session-layer controller for CleanBot S1 + winter/campus OpenUSD scenes."""

    def __init__(
        self,
        stage: Any | None = None,
        *,
        root: Path = ROOT,
        robot_path: str = "/World/Robot",
        pedestrian_path: str = DEFAULT_PEDESTRIAN_PRIM_PATH,
        site_switch_callback: Callable[[str], bool] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.robot_path = robot_path
        self.pedestrian_path = pedestrian_path
        self._explicit_stage = stage
        self._site_switch_callback = site_switch_callback
        self._lock = threading.RLock()

        # Runtime state
        self.site_id: str = "street_plaza"
        self.attachment_type: str = "snow_plow_auger"
        self.lighting: str = "day"
        self.pose: list[float] = [-17.2, -10.8, 0.0]  # [x, y, yaw_deg]
        self.vx: float = 0.0
        self.wz: float = 0.0
        self.cleaning_mode: str = "idle"
        self.cleaning_requested_active: bool = False
        self.chute_angle_deg: float = 35.0
        self.led_color: str = "blue"
        self.estop_active: bool = False
        self._auger_angle_deg: float = 0.0
        self._brush_angle_deg: float = 0.0

        # Pedestrian patrol state
        self._ped_running: bool = False
        self._ped_loop: bool = True
        self._ped_elapsed_s: float = 0.0
        self._ped_clip_time_s: float = 0.0
        self._ped_phase: str = "parked"
        self._ped_clip: str = "Idle"
        self._ped_pos: list[float] = [-8.0, 8.0, 0.0]
        self._ped_yaw_deg: float = 0.0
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

    def get_stage(self) -> Any | None:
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
            if stage is not None:
                self._sync_from_stage(stage)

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
            tr, rot, _sc, _pv, _ord = UsdGeom.XformCommonAPI(robot).GetXformVectors(0)
            self.pose = [round(float(tr[0]), 4), round(float(tr[1]), 4), round(float(rot[2]), 2)]
        ped = stage.GetPrimAtPath(self.pedestrian_path)
        if ped and ped.IsValid():
            tr, rot, _sc, _pv, _ord = UsdGeom.XformCommonAPI(ped).GetXformVectors(0)
            self._ped_pos = [round(float(tr[0]), 4), round(float(tr[1]), 4), round(float(tr[2]), 4)]
            self._ped_yaw_deg = round(float(rot[2]), 2)

    def _session_layer(self, stage: Any) -> Any:
        return stage.GetSessionLayer() or stage.GetRootLayer()

    def _compute_module_status(self) -> dict[str, Any]:
        moving = (abs(self.vx) > 0.03 or abs(self.wz) > 0.05) and not self.estop_active
        interlock_ok = bool(moving and self.cleaning_mode != "idle" and not self.estop_active)
        active = bool(self.cleaning_requested_active and not self.estop_active and self.cleaning_mode != "idle")
        return {
            "drive_base_moving": moving,
            "drive_base_ok": not self.estop_active,
            "perception_analyzing": moving or active,
            "perception_ok": True,
            "perception_snow_fouled": False,
            "attachment_type": self.attachment_type,
            "attachment_coupled": True,
            "attachment_interlock_ok": interlock_ok,
            "attachment_active": active and (interlock_ok or self.cleaning_requested_active),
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

    def _apply_wheel_drives(self, stage: Any, vx: float, wz: float) -> None:
        _Gf, _Sdf, Usd, _UsdGeom, _UsdLux, UsdPhysics, *_ = import_pxr()
        wheel_r = 0.19
        half_track = 0.34
        v_left = (vx - wz * half_track) / wheel_r
        v_right = (vx + wz * half_track) / wheel_r
        deg_l = math.degrees(v_left)
        deg_r = math.degrees(v_right)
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

    def _apply_robot_pose(self, stage: Any, x: float, y: float, yaw_deg: float) -> None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        self.pose = [round(float(x), 4), round(float(y), 4), round(float(yaw_deg), 2)]
        robot = stage.GetPrimAtPath(self.robot_path)
        if robot and robot.IsValid():
            with Usd.EditContext(stage, self._session_layer(stage)):
                api = UsdGeom.XformCommonAPI(robot)
                api.SetTranslate(Gf.Vec3d(self.pose[0], self.pose[1], 0.0))
                api.SetRotate(Gf.Vec3f(0.0, 0.0, self.pose[2]))

    def _apply_cleaning_deck_visuals(self, stage: Any) -> None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        att_path = f"{self.robot_path}/CleaningAttachment"
        with Usd.EditContext(stage, self._session_layer(stage)):
            # Rotate DischargeChute to chute_angle_deg
            chute = stage.GetPrimAtPath(f"{att_path}/DischargeChute")
            if chute and chute.IsValid():
                xf = UsdGeom.Xformable(chute)
                ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeRotateZ]
                op = ops[0] if ops else xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
                op.Set(float(self.chute_angle_deg))

            # Raise/lower PlowBlade depending on active snow mode
            blade = stage.GetPrimAtPath(f"{att_path}/PlowBlade")
            if blade and blade.IsValid():
                blade_z = 0.016 if (self.cleaning_requested_active and self.cleaning_mode in ("snow_plow", "snow_blower", "turbo")) else 0.056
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
        """Advance kinematic pose, spinning auger/brushes, and 101-joint pedestrian patrol by `dt_s`."""
        Gf, Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, UsdSkel, *_ = import_pxr()
        with self._lock:
            st = stage or self.get_stage()
            if st is None:
                return
            dt = max(0.0, min(0.25, float(dt_s)))
            if not self.estop_active and (abs(self.vx) > 1e-4 or abs(self.wz) > 1e-4):
                yaw_rad = math.radians(self.pose[2])
                nx = self.pose[0] + self.vx * math.cos(yaw_rad) * dt
                ny = self.pose[1] + self.vx * math.sin(yaw_rad) * dt
                nyaw = ((self.pose[2] + math.degrees(self.wz) * dt + 180.0) % 360.0) - 180.0
                self._apply_robot_pose(st, nx, ny, nyaw)

            # Spin active snow auger or indoor side brushes
            if self.cleaning_requested_active and not self.estop_active and self.cleaning_mode != "idle":
                if self.attachment_type == "snow_plow_auger":
                    rpm = 260.0 if self.cleaning_mode == "turbo" else 180.0
                    self._auger_angle_deg = (self._auger_angle_deg + rpm * 6.0 * dt) % 360.0
                else:
                    rpm = 145.0 if self.cleaning_mode in ("vacuum_turbo", "turbo") else 95.0
                    self._brush_angle_deg = (self._brush_angle_deg + rpm * 6.0 * dt) % 360.0
                self._apply_cleaning_deck_visuals(st)

            # Step 101-joint pedestrian patrol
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

    # ------------------------------------------------------------------
    # Command Dispatcher (all 14 locked JSON commands)
    # ------------------------------------------------------------------
    def handle_command(self, request: dict[str, Any]) -> dict[str, Any]:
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
                    "ts": now_iso,
                }

            if cmd == "get_state":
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
                    "cleaning_mode": self.cleaning_mode,
                    "attachment_active": bool(self.cleaning_requested_active and not self.estop_active and self.cleaning_mode != "idle"),
                    "chute_angle_deg": round(self.chute_angle_deg, 2),
                    "led_color": self.led_color,
                    "estop_active": self.estop_active,
                    "modules": self._compute_module_status(),
                    "pedestrian": {
                        "running": self._ped_running,
                        "position": list(self._ped_pos),
                        "yaw_deg": self._ped_yaw_deg,
                        "phase": self._ped_phase,
                        "clip": self._ped_clip,
                    },
                    "targets": self._target_summary(stage),
                }

            if cmd == "set_robot_velocity":
                vx = float(params.get("vx", 0.0))
                wz = float(params.get("wz", 0.0))
                if self.estop_active:
                    self.vx, self.wz = 0.0, 0.0
                    if stage is not None:
                        self._apply_wheel_drives(stage, 0.0, 0.0)
                    return {"ok": False, "cmd": cmd, "error": "estop_active", "vx": 0.0, "wz": 0.0}
                self.vx = max(-1.2, min(1.2, vx))
                self.wz = max(-1.5, min(1.5, wz))
                if stage is not None:
                    self._apply_wheel_drives(stage, self.vx, self.wz)
                return {"ok": True, "cmd": cmd, "vx": self.vx, "wz": self.wz}

            if cmd == "drive_to_pose":
                if self.estop_active:
                    return {"ok": False, "cmd": cmd, "error": "estop_active", "pose": self.pose}
                x = float(params.get("x", self.pose[0]))
                y = float(params.get("y", self.pose[1]))
                yaw_deg = float(params.get("yaw_deg", self.pose[2]))
                if stage is not None:
                    self._apply_robot_pose(stage, x, y, yaw_deg)
                else:
                    self.pose = [round(x, 4), round(y, 4), round(yaw_deg, 2)]
                return {"ok": True, "cmd": cmd, "pose": {"x": self.pose[0], "y": self.pose[1], "yaw_deg": self.pose[2]}}

            if cmd == "set_site":
                site_id = str(params.get("site_id", "")).strip()
                if site_id not in VALID_SITES:
                    return {"ok": False, "cmd": cmd, "error": f"Unknown site_id {site_id!r}"}
                self.site_id = site_id
                default_att = "snow_plow_auger" if site_id == "street_plaza" else "indoor_vacuum"
                self.attachment_type = default_att
                switched_stage = False
                if self._site_switch_callback is not None:
                    switched_stage = bool(self._site_switch_callback(site_id))
                elif stage is not None:
                    with Usd.EditContext(stage, self._session_layer(stage)):
                        world = stage.GetPrimAtPath("/World")
                        if world and world.IsValid():
                            sa = world.GetAttribute("cleaner:siteId")
                            if sa:
                                sa.Set(site_id)
                        set_robot_attachment(stage, default_att, robot_root_path=self.robot_path)
                return {
                    "ok": True,
                    "cmd": cmd,
                    "site_id": self.site_id,
                    "attachment_type": self.attachment_type,
                    "stage_reloaded": switched_stage,
                }

            if cmd == "set_attachment":
                att = str(params.get("attachment_type", "")).strip()
                if att not in VALID_ATTACHMENTS:
                    return {"ok": False, "cmd": cmd, "error": f"Unknown attachment_type {att!r}"}
                self.attachment_type = att
                if stage is not None:
                    with Usd.EditContext(stage, self._session_layer(stage)):
                        set_robot_attachment(stage, att, robot_root_path=self.robot_path)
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
                if stage is not None:
                    self._apply_cleaning_deck_visuals(stage)
                    self._apply_led_color(stage, led)
                else:
                    self.led_color = led
                return {
                    "ok": True,
                    "cmd": cmd,
                    "mode": self.cleaning_mode,
                    "active": self.cleaning_requested_active,
                    "chute_angle_deg": self.chute_angle_deg,
                    "led_color": self.led_color,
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
                return {"ok": True, "cmd": cmd, "target_id": tid, "kind": kind, "x": x, "y": y, "radius_m": radius_m}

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
                self._ped_phase = "stopped"
                self._ped_clip = "Idle"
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
                            a_attr = ped.GetAttribute("cleaner:active")
                            if a_attr:
                                a_attr.Set(False)
                            set_pedestrian_animation(stage, "idle", prim_path=self.pedestrian_path)
                return {"ok": True, "cmd": cmd, "running": False, "clip": "Idle"}

            if cmd == "safe_stop":
                self.estop_active = True
                self.vx = 0.0
                self.wz = 0.0
                self.cleaning_mode = "idle"
                self.cleaning_requested_active = False
                if stage is not None:
                    self._apply_wheel_drives(stage, 0.0, 0.0)
                    self._apply_cleaning_deck_visuals(stage)
                    self._apply_led_color(stage, "red")
                else:
                    self.led_color = "red"
                return {"ok": True, "cmd": cmd, "estop_active": True, "led_color": "red"}

            if cmd == "clear_safe_stop":
                self.estop_active = False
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
                            resp = controller.handle_command(req)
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
            self._update_sub = None
            self._stage_closing_sub = None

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
        srv = _ReuseThreadingTCPServer((self.tcp_host, int(port)), self._make_tcp_handler())
        self._tcp_server = srv
        self.tcp_port = int(srv.server_address[1])
        self._tcp_thread = threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.15}, name=f"cleanbot-tcp-{self.tcp_port}", daemon=True
        )
        self._tcp_thread.start()
        if attach_kit_stream:
            self._attach_kit_hooks()
        return {"ok": True, "running": True, "host": self.tcp_host, "port": self.tcp_port, "already_running": False}

    def stop_tcp_server(self) -> dict[str, Any]:
        self._ped_running = False
        self._update_sub = None
        self._stage_closing_sub = None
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
) -> dict[str, Any]:
    """Idempotently start singleton TCP `:8227` controller and HTTP `:8765` camera server."""
    ctrl = getattr(sys, _CTRL_SYS_ATTR, None)
    if ctrl is None or not isinstance(ctrl, LiveCleanerController):
        ctrl = LiveCleanerController(stage=stage)
        setattr(sys, _CTRL_SYS_ATTR, ctrl)
    elif stage is not None:
        ctrl.set_stage(stage)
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
