"""Live NVIDIA Isaac Sim 6.1 CleanerHAL adapter (TCP :8227 JSON + HTTP :8765 camera).

Never connects to Isaac Sim in ``__init__``; reports clean offline probe status when Kit
is closed. Enforces the exact same 3-module hardware interlock as MockCleanerAdapter and
RealCleanerAdapter before commanding ``set_cleaning_deck`` over TCP :8227.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import socket
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

from adapters.base import (
    VALID_CAMERAS,
    AttachmentType,
    CapturedFrame,
    CleanerHAL,
    CleanerTelemetry,
    CleaningMode,
    ModuleStatus,
    NavigationResult,
    RobotPose,
    ServiceActionResult,
)
from adapters.resource_sim import ResourceSimulator
from mission._fallbacks import (
    DebrisSceneSimulator,
    ObstacleAvoider,
    SocialSafetySupervisor,
    classify_deep_snow,
    load_robot_config,
    load_site_config,
)


def _wrap_angle_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def _point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _simplify_waypoints(
    waypoints: list[tuple[float, float]],
    *,
    collinear_tol_m: float = 0.08,
    min_spacing_m: float = 0.25,
) -> list[tuple[float, float]]:
    """Remove redundant collinear or micro-spaced intermediate A* waypoints."""
    if len(waypoints) <= 2:
        return list(waypoints)
    out: list[tuple[float, float]] = [waypoints[0]]
    for i in range(1, len(waypoints) - 1):
        prev = out[-1]
        cur = waypoints[i]
        nxt = waypoints[i + 1]
        if math.hypot(cur[0] - prev[0], cur[1] - prev[1]) < min_spacing_m:
            continue
        if _point_to_segment_distance(cur[0], cur[1], prev[0], prev[1], nxt[0], nxt[1]) < collinear_tol_m:
            continue
        out.append(cur)
    if math.hypot(waypoints[-1][0] - out[-1][0], waypoints[-1][1] - out[-1][1]) >= 1e-3 or len(out) == 1:
        out.append(waypoints[-1])
    return out


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _validate_camera_role(camera_role: str) -> str:
    role = str(camera_role).strip().lower()
    if role not in VALID_CAMERAS:
        raise ValueError(f"Unsupported camera_role {camera_role!r}; expected one of {VALID_CAMERAS}")
    return role


def _stylize_4cam_rgb(
    base_rgb: np.ndarray,
    *,
    camera_role: str,
    site_id: str,
    pose: tuple[float, float, float],
) -> np.ndarray:
    """Apply distinct side-camera perspective/palette styling and non-ROI bottom-left HUD label."""
    img = base_rgb.copy()
    h, w = img.shape[:2]

    if camera_role == "left":
        # Distinct port-side (+90 deg) perspective cue: horizontal shift, cool cyan balance, right-edge red shoulder
        shift_x = int(w * 0.06)
        mat = np.float32([[1.0, -0.05, shift_x], [0.0, 1.0, 0.0]])
        img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        f = img.astype(np.float32)
        f[:, :, 0] *= 0.88
        f[:, :, 1] = np.clip(f[:, :, 1] * 1.04 + 6.0, 0.0, 255.0)
        f[:, :, 2] = np.clip(f[:, :, 2] * 1.12 + 12.0, 0.0, 255.0)
        img = np.clip(f, 0.0, 255.0).astype(np.uint8)
        pts = np.array([[w - int(w * 0.14), h], [w, h - int(h * 0.28)], [w, h]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (118, 28, 36))
    elif camera_role == "right":
        # Distinct starboard-side (-90 deg) perspective cue: opposite shift, warm amber balance, left-edge shoulder
        shift_x = -int(w * 0.06)
        mat = np.float32([[1.0, 0.05, shift_x], [0.0, 1.0, 0.0]])
        img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        f = img.astype(np.float32)
        f[:, :, 0] = np.clip(f[:, :, 0] * 1.12 + 12.0, 0.0, 255.0)
        f[:, :, 1] = np.clip(f[:, :, 1] * 1.03 + 5.0, 0.0, 255.0)
        f[:, :, 2] *= 0.86
        img = np.clip(f, 0.0, 255.0).astype(np.uint8)
        pts = np.array([[0, h - int(h * 0.28)], [int(w * 0.14), h], [0, h]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (118, 28, 36))

    # Compact bottom-left HUD badge positioned strictly below CV ROI (bottom 11.5% is excluded by CV)
    hud_meta = {
        "front": ("CAM: FRONT (0 deg)", (56, 152, 248)),
        "left": ("CAM: LEFT (+90 deg)", (34, 211, 238)),
        "right": ("CAM: RIGHT (-90 deg)", (251, 191, 36)),
        "floor": ("CAM: FLOOR (-42 deg)", (168, 85, 247)),
    }
    label, accent = hud_meta[camera_role]
    by1 = h - 8
    by0 = max(int(h * 0.90), by1 - 44)
    bx0, bx1 = 14, min(w - 14, 370)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), (12, 18, 28), thickness=-1)
    cv2.rectangle(img, (bx0, by0), (bx0 + 6, by1), accent, thickness=-1)
    cv2.rectangle(img, (bx0, by0), (bx1, by1), accent, thickness=1)
    cv2.putText(
        img,
        label,
        (bx0 + 14, by0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (242, 248, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"{site_id} | x={pose[0]:.1f} y={pose[1]:.1f} yaw={pose[2]:.0f}",
        (bx0 + 14, by1 - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (164, 184, 210),
        1,
        cv2.LINE_AA,
    )
    return img


LOCKED_KIT_COMMANDS = (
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
    "spawn_crowd",
    "clear_crowd",
    "spawn_deep_snow",
    "clear_deep_snow",
    "set_active_camera",
    "safe_stop",
    "clear_safe_stop",
    "reset_snow_blanket",
)

# Stage 3 fast-kinematics floor defaults (works seamlessly before & after robots/cleanbot_s1.json merge)
STAGE3_SPEED_DEFAULTS: dict[str, float] = {
    "max_vx_mps": 1.85,
    "snow_plow_vx_mps": 1.25,
    "snow_blower_vx_mps": 1.15,
    "vacuum_vx_mps": 1.35,
    "transit_vx_mps": 1.80,
    "max_wz_rps": 2.20,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class SimCleanerConfig:
    host: str = "127.0.0.1"
    kit_port: int = 8227
    camera_port: int = 8765
    timeout_s: float = 1.5
    camera_timeout_s: float = 1.2
    site_switch_timeout_s: float = 25.0
    nav_poll_interval_s: float = 0.08
    obstacle_wait_limit_s: float = 8.0
    static_obstacle_wait_limit_s: float = 1.6
    stuck_window_s: float = 2.5
    stuck_min_progress_m: float = 0.08
    reverse_escape_speed_mps: float = -0.38
    reverse_escape_duration_s: float = 1.5
    reverse_escape_distance_m: float = 0.60
    remembered_obstacle_radius_m: float = 0.85
    remembered_obstacle_ttl_s: float = 30.0
    watchdog_timeout_s: float = 0.5
    nav2_closed_loop: bool = False


class LiveKitBridgeClient:
    """Newline-delimited JSON TCP client for Isaac Sim live_scene_controller (:8227)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8227, timeout_s: float = 1.5) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.connected = False
        self.last_error: str | None = None

    def send_command(
        self,
        cmd: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        eff_timeout = self.timeout_s if timeout_s is None else max(0.1, float(timeout_s))
        payload: dict[str, Any] = {"cmd": cmd}
        if params:
            payload.update(params)
        wire = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with socket.create_connection((self.host, self.port), timeout=eff_timeout) as sock:
                sock.settimeout(eff_timeout)
                sock.sendall(wire)
                buf = bytearray()
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if b"\n" in chunk:
                        break
            raw = bytes(buf).decode("utf-8", errors="replace").strip()
            if not raw:
                self.connected = False
                self.last_error = f"Empty JSON reply from {self.host}:{self.port} for cmd={cmd}"
                return {"ok": False, "error": self.last_error}
            first_line = raw.splitlines()[0].strip()
            parsed = json.loads(first_line)
            if not isinstance(parsed, dict):
                parsed = {"ok": True, "result": parsed}
            ok = bool(parsed.get("ok", parsed.get("status") == "ok"))
            parsed["ok"] = ok
            self.connected = True
            self.last_error = None if ok else str(parsed.get("error") or f"cmd {cmd} failed")
            return parsed
        except (OSError, TimeoutError, json.JSONDecodeError) as exc:
            self.connected = False
            self.last_error = f"Isaac Sim TCP {self.host}:{self.port} unreachable: {exc}"
            return {"ok": False, "error": self.last_error}


class IsaacCameraClient:
    """HTTP JPEG camera client for Isaac Sim :8765 (/frame.jpg?camera=front|left|right|floor & /health)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, timeout_s: float = 1.2) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.last_error: str | None = None
        self.last_fetch_live_rtx: bool = False

    def check_health(self) -> dict[str, Any]:
        url = f"http://{self.host}:{self.port}/health"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                data = json.loads(body) if body.strip().startswith("{") else {"ok": resp.status == 200}
                data["ok"] = bool(data.get("ok", resp.status == 200))
                self.last_error = None
                return data
        except Exception as exc:
            self.last_error = f"Camera HTTP {self.host}:{self.port} unreachable: {exc}"
            return {"ok": False, "error": self.last_error}

    def fetch_jpeg(self, camera_role: str = "front") -> bytes | None:
        role = _validate_camera_role(camera_role)
        q = urllib.parse.urlencode({"camera": role})
        url = f"http://{self.host}:{self.port}/frame.jpg?{q}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    self.last_fetch_live_rtx = False
                    return None
                data = resp.read()
                if data:
                    self.last_error = None
                    live_hdr = resp.headers.get("X-CleanBot-Live-RTX") if hasattr(resp, "headers") else None
                    self.last_fetch_live_rtx = live_hdr != "0"
                    return data
                self.last_fetch_live_rtx = False
                return None
        except Exception as exc:
            self.last_error = f"Camera HTTP fetch failed: {exc}"
            self.last_fetch_live_rtx = False
            return None

    def fetch_rgb(self, camera_role: str = "front") -> np.ndarray | None:
        jpeg = self.fetch_jpeg(camera_role=camera_role)
        if not jpeg:
            return None
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class SimCleanerAdapter(CleanerHAL):
    """Isaac Sim 6.1 CleanerHAL adapter communicating with LiveCleanerController."""

    mode_name: str = "isaac"

    def __init__(
        self,
        config: SimCleanerConfig | None = None,
        *,
        site_id: str = "street_plaza",
        kit_client: LiveKitBridgeClient | None = None,
        camera_client: IsaacCameraClient | None = None,
        nav2_closed_loop: bool | None = None,
        watchdog_timeout_s: float | None = None,
    ) -> None:
        self.cfg = config or SimCleanerConfig()
        self._lock = threading.RLock()
        self.kit = kit_client or LiveKitBridgeClient(self.cfg.host, self.cfg.kit_port, self.cfg.timeout_s)
        self.cam = camera_client or IsaacCameraClient(self.cfg.host, self.cfg.camera_port, self.cfg.camera_timeout_s)

        self.robot_cfg = load_robot_config()
        self._site_id = site_id
        self._site_cfg = load_site_config(site_id)
        self._attachment_type = str(self._site_cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
        self._lighting = "day"
        self._active_camera = "front"
        self._camera_live_rtx = False
        self._camera_live_rtx_by_role: dict[str, bool] = {cam: False for cam in VALID_CAMERAS}
        self._cleaning_mode = CleaningMode.IDLE.value
        self._nominal_chute_angle_deg = 45.0
        self._chute_angle_deg = 45.0
        self._chute_safety_override = False
        self._auger_load_pct = 0.0
        self._deep_snow_mode = "normal"
        self._nav_engine = "python_a_star"
        self._nav2_bridge: Any = None
        self._nav2_wsl_connected = False
        resolved_cl = (
            bool(nav2_closed_loop)
            if nav2_closed_loop is not None
            else (True if self.cfg.nav2_closed_loop else _env_bool("CLEANBOT_NAV2_CLOSED_LOOP", False))
        )
        self._nav2_closed_loop = resolved_cl
        self._nav2_closed_loop_explicit = nav2_closed_loop is not None
        self._nav2_closed_loop_active = False
        self.cfg.nav2_closed_loop = resolved_cl
        self.watchdog_timeout_s = max(
            0.05, float(self.cfg.watchdog_timeout_s if watchdog_timeout_s is None else watchdog_timeout_s)
        )
        self._watchdog_armed = False
        self._watchdog_tripped = False
        self._watchdog_ok = True
        self._watchdog_last_feed_mono: float | None = None
        self._watchdog_age_ms = 0.0
        self._kit_wheel_slip_pct: float | None = None
        self._attachment_coupled = True
        self._connected = False
        self._estop_active = False
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0

        spawn = self._site_cfg.get("robot_spawn", {})
        self._pose = RobotPose(
            x=float(spawn.get("x", -17.2)),
            y=float(spawn.get("y", -10.8)),
            yaw_deg=float(spawn.get("yaw_deg", 0.0)),
        )
        dock = self._site_cfg.get("dock_station", {})
        self._dock_xy = (float(dock.get("x", self._pose.x)), float(dock.get("y", self._pose.y)))
        self._docked = True
        self._servicing = False
        self._service_stage: str | None = None
        self._cleaned_area_m2 = 0.0
        self._coverage_pct = 0.0
        self._active_path: list[list[float]] = []
        self._swept_path: list[tuple[float, float]] = []
        self._on_swept_progress: Callable[[str], None] | None = None

        # Live 360-degree LiDAR, social safety supervisor, crowd (1..5), and deep snow hazards from Kit :8227
        self._avoider = ObstacleAvoider(self._site_cfg)
        self._safety = SocialSafetySupervisor(
            stop_distance_m=1.2,
            wait_limit_s=self.cfg.obstacle_wait_limit_s,
            occlusion_threshold_pct=45.0,
            pedestrian_stop_distance_m=1.4,
            pedestrian_slow_distance_m=4.0,
            social_slow_speed_mps=0.45,
            crowd_defer_count=3,
            crowd_defer_wait_s=6.0,
        )
        self._last_lidar_points: list[list[float]] = []
        self._obstacle_detected: bool = False
        self._obstacle_distance_m: float | None = None
        self._obstacle_xy: tuple[float, float] | None = None
        self._obstacle_wait_elapsed_s: float = 0.0
        self._rerouting: bool = False
        self._reversing_escape: bool = False
        self._remembered_obstacles: list[dict[str, Any]] = []
        self._pedestrian_running: bool = False
        self._pedestrian_xy: tuple[float, float] | None = None
        self._crowd_pedestrians: list[dict[str, Any]] = []
        self._crowd_block_elapsed_s: float = 0.0
        self._chute_deflection_events: int = 0
        self._social_slowdown_events: int = 0
        self._pedestrian_stop_events: int = 0
        self._deep_snow_hazards: list[dict[str, Any]] = []
        self._deep_snow_seq: int = 0
        self._drive_status: str = "idle"
        self._last_deck_signature: tuple[str, bool, float, str] | None = None

        self._res = ResourceSimulator(
            attachment_type=self._attachment_type,
            environment=str(self._site_cfg.get("environment", "outdoor_winter")),
        )
        self._fallback_sim = DebrisSceneSimulator(site_id=site_id, seed=42)
        self._targets = [dict(t, cleared=False, flagged=False, bypassed=False) for t in self._site_cfg.get("default_targets", [])]

    def probe(self) -> dict[str, Any]:
        """Non-throwing connectivity check against live Kit :8227 and Camera HTTP :8765."""
        ping = self.kit.send_command("ping", timeout_s=min(0.8, self.cfg.timeout_s))
        kit_ok = bool(ping.get("ok"))
        cam_health = self.cam.check_health() if kit_ok else {"ok": False, "error": "Kit offline"}
        cam_ok = bool(cam_health.get("ok"))
        cam_live_rtx = False
        cams_map = cam_health.get("cameras") if isinstance(cam_health, dict) else None
        if isinstance(cams_map, dict):
            with self._lock:
                for role_k in VALID_CAMERAS:
                    slot = cams_map.get(role_k)
                    if isinstance(slot, dict):
                        is_live = bool(slot.get("live_rtx", slot.get("ready") and int(slot.get("frames", 0)) > 0))
                        self._camera_live_rtx_by_role[role_k] = is_live
                cam_live_rtx = bool(self._camera_live_rtx_by_role.get(self._active_camera, False))
                self._camera_live_rtx = cam_live_rtx
        state = self.kit.send_command("get_state", timeout_s=min(0.8, self.cfg.timeout_s)) if kit_ok else {}
        return {
            "reachable": kit_ok,
            "kit_tcp_ok": kit_ok,
            "camera_http_ok": cam_ok,
            "camera_live_rtx": cam_live_rtx,
            "host": self.cfg.host,
            "kit_port": self.cfg.kit_port,
            "camera_port": self.cfg.camera_port,
            "state": state if kit_ok else None,
            "error": None if kit_ok else (ping.get("error") or "Isaac Sim не запущен"),
        }

    def _compute_modules_unlocked(self) -> tuple[ModuleStatus, bool, bool, bool, str]:
        healthy = (not self._estop_active) and bool(self._watchdog_ok)
        moving = healthy and (abs(self._vx) > 0.03 or abs(self._wz) > 0.05)
        interlock_ok = bool(
            moving
            and (not self._reversing_escape)
            and (self._vx >= -0.05)
            and self._attachment_coupled
            and self._cleaning_mode != CleaningMode.IDLE.value
            and healthy
        )
        attachment_active = interlock_ok
        auger_active = bool(
            attachment_active
            and self._attachment_type == AttachmentType.SNOW_PLOW_AUGER.value
            and self._cleaning_mode in (CleaningMode.SNOW_BLOWER.value, CleaningMode.TURBO.value)
        )
        plow_down = bool(
            attachment_active
            and self._attachment_type == AttachmentType.SNOW_PLOW_AUGER.value
            and self._cleaning_mode in (CleaningMode.SNOW_PLOW.value, CleaningMode.SNOW_BLOWER.value, CleaningMode.TURBO.value)
        )
        brushes_active = bool(
            attachment_active
            and self._attachment_type == AttachmentType.INDOOR_VACUUM.value
            and self._cleaning_mode in (CleaningMode.VACUUM_ECO.value, CleaningMode.VACUUM_TURBO.value, CleaningMode.TURBO.value)
        )
        fouled = self._res.is_sensor_fouled()
        led = (
            "red"
            if (self._estop_active or (not self._watchdog_ok))
            else (
                "amber"
                if (fouled or self._obstacle_detected)
                else (
                    "cyan"
                    if (self._servicing or self._res.snapshot().sensor_heater_active)
                    else ("violet" if attachment_active else ("green" if moving else "blue"))
                )
            )
        )
        mods = ModuleStatus(
            drive_base_moving=moving,
            drive_base_ok=healthy,
            perception_analyzing=moving and healthy,
            perception_ok=not fouled,
            perception_snow_fouled=fouled,
            attachment_type=self._attachment_type,
            attachment_coupled=self._attachment_coupled,
            attachment_interlock_ok=interlock_ok,
            attachment_active=attachment_active,
        )
        return mods, auger_active, plow_down, brushes_active, led

    # ------------------------------------------------------------------
    # Stage 6: 0.5 s Safety Watchdog, 4WD Wheel Slip Model, 4 Cameras & Nav2 Closed-Loop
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
        """Reset/feed the 0.5 s safety watchdog (accepts injectable monotonic clock)."""
        with self._lock:
            self._feed_watchdog_unlocked(now_monotonic=now_monotonic, arm=arm)
            return {
                "watchdog_ok": bool(self._watchdog_ok),
                "watchdog_age_ms": float(self._watchdog_age_ms),
                "armed": bool(self._watchdog_armed),
            }

    def _check_watchdog_unlocked(self, now_monotonic: float | None = None) -> bool:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if self._watchdog_tripped:
            self._watchdog_ok = False
            if self._watchdog_last_feed_mono is not None:
                elapsed_ms = max(0.0, (now - self._watchdog_last_feed_mono) * 1000.0)
                self._watchdog_age_ms = round(
                    max(self._watchdog_age_ms, self.watchdog_timeout_s * 1000.0, elapsed_ms), 1
                )
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._auger_load_pct = 0.0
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
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._auger_load_pct = 0.0
            if self._connected:
                self.kit.send_command("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
                self._sync_deck_to_kit_unlocked(force=True)
            return False

        self._watchdog_ok = True
        return True

    def check_watchdog(self, now_monotonic: float | None = None) -> bool:
        """Check 0.5 s safety watchdog; trips STOP & disengages front attachment on timeout."""
        with self._lock:
            return self._check_watchdog_unlocked(now_monotonic=now_monotonic)

    def _compute_wheel_slip_pct_unlocked(self) -> float:
        """4WD wheel slip model clamped strictly in [0.0, 45.0]%."""
        if self._estop_active or (not self._watchdog_ok) or (abs(self._vx) <= 0.03 and abs(self._wz) <= 0.05):
            return 0.0
        speed_ratio = min(1.0, abs(self._vx) / 1.5)
        turn_ratio = min(1.0, abs(self._wz) / 2.0)
        motion_factor = min(1.0, 0.55 * speed_ratio + 0.45 * turn_ratio + 0.20)

        on_ice = self._near_target_kind_unlocked("ice_patch", radius_extra=0.65)
        on_wet = self._near_target_kind_unlocked("wet_snow", radius_extra=0.65) or self._near_target_kind_unlocked(
            "wet_hazard", radius_extra=0.65
        )
        ds_mode = self._deep_snow_mode
        if ds_mode != "deep_snow_bite":
            eval_mode, _, _ = self._evaluate_local_deep_snow_unlocked()
            if eval_mode == "deep_snow_bite":
                ds_mode = "deep_snow_bite"

        if on_ice:
            slip = 30.0 + 13.5 * motion_factor
        elif ds_mode == "deep_snow_bite":
            slip = 21.0 + 11.5 * motion_factor
        elif on_wet:
            slip = 15.0 + 8.0 * motion_factor
        elif self._site_id == "campus_hall" or str(self._site_cfg.get("environment", "")) == "indoor":
            slip = 1.2 + 1.6 * motion_factor
        else:
            slip = 2.4 + 4.0 * motion_factor

        if self._kit_wheel_slip_pct is not None:
            slip = max(slip, float(self._kit_wheel_slip_pct))
        return round(max(0.0, min(45.0, slip)), 2)

    @property
    def nav2_closed_loop(self) -> bool:
        with self._lock:
            return self._is_nav2_closed_loop_enabled_unlocked()

    def _is_nav2_closed_loop_enabled_unlocked(self) -> bool:
        if self._nav2_closed_loop_explicit:
            return bool(self._nav2_closed_loop)
        bridge_cl = bool(getattr(self._nav2_bridge, "nav2_closed_loop", False)) if self._nav2_bridge is not None else False
        return bool(self._nav2_closed_loop or bridge_cl)

    def set_nav2_closed_loop(self, enabled: bool) -> bool:
        """Enable/disable direct WSL2 Nav2 `/cmd_vel` -> Kit `set_robot_velocity` closed-loop mode."""
        with self._lock:
            self._nav2_closed_loop = bool(enabled)
            self._nav2_closed_loop_explicit = True
            self.cfg.nav2_closed_loop = self._nav2_closed_loop
            if self._nav2_bridge is not None and callable(getattr(self._nav2_bridge, "set_nav2_closed_loop", None)):
                try:
                    self._nav2_bridge.set_nav2_closed_loop(self._nav2_closed_loop)
                except Exception:
                    pass
            return self._nav2_closed_loop

    def _try_nav2_closed_loop_cmd_unlocked(
        self,
        wx: float,
        wy: float,
        goal_yaw: float,
        max_speed: float,
    ) -> tuple[float, float] | None:
        """Query fresh Nav2 `/cmd_vel` when `nav_engine == 'ros2_nav2'` & `nav2_closed_loop` is enabled."""
        if self._nav_engine != "ros2_nav2" or not self._is_nav2_closed_loop_enabled_unlocked():
            return None
        bridge = self._nav2_bridge
        if bridge is None:
            self._nav2_wsl_connected = False
            return None
        is_conn = getattr(bridge, "is_connected", None)
        connected = bool(callable(is_conn) and is_conn())
        self._nav2_wsl_connected = connected
        if not connected:
            return None

        pose_t = (self._pose.x, self._pose.y, self._pose.yaw_deg)
        goal_t = (wx, wy, goal_yaw)
        max_vx = min(self._resolve_kinematic_speed("max_vx_mps"), max(0.15, float(max_speed)))
        max_wz = self._resolve_kinematic_speed("max_wz_rps")

        try:
            cl_fn = getattr(bridge, "get_closed_loop_cmd_vel", None)
            if callable(cl_fn):
                res = cl_fn(
                    pose_t,
                    goal_t,
                    self._last_lidar_points,
                    vx=self._vx,
                    wz=self._wz,
                    crowd_pedestrians=self._pedestrians_snapshot_unlocked(),
                    site_id=self._site_id,
                )
                if isinstance(res, dict) and res.get("use_closed_loop") and res.get("vx") is not None:
                    vx_c = max(-max_vx, min(max_vx, float(res["vx"])))
                    wz_c = max(-max_wz, min(max_wz, float(res.get("wz", 0.0))))
                    return (round(vx_c, 4), round(wz_c, 4))
                self._nav2_wsl_connected = bool(res.get("connected", False)) if isinstance(res, dict) else False
                return None

            cmd_fn = getattr(bridge, "compute_cmd_vel", None)
            if callable(cmd_fn):
                nv = cmd_fn(pose_t, goal_t, self._last_lidar_points)
                if isinstance(nv, dict) and nv.get("source") == "ros2_nav2":
                    vx_c = max(-max_vx, min(max_vx, float(nv.get("vx", 0.0))))
                    wz_c = max(-max_wz, min(max_wz, float(nv.get("wz", 0.0))))
                    return (round(vx_c, 4), round(wz_c, 4))
        except Exception:
            self._nav2_wsl_connected = False
        return None

    def set_active_camera(self, camera: str) -> str:
        """Select active PerceptionDeck camera ('front', 'left', 'right', or 'floor') and forward to Kit :8227."""
        cam = _validate_camera_role(camera)
        with self._lock:
            self._active_camera = cam
            if self._connected:
                self.kit.send_command("set_active_camera", {"camera": cam})
            return cam

    def get_active_camera(self) -> str:
        with self._lock:
            return self._active_camera

    @property
    def camera_live_rtx(self) -> bool:
        with self._lock:
            return bool(self._camera_live_rtx_by_role.get(self._active_camera, self._camera_live_rtx))

    def is_camera_live_rtx(self, camera_role: str | None = None) -> bool:
        with self._lock:
            role = _validate_camera_role(camera_role) if camera_role is not None else self._active_camera
            return bool(self._camera_live_rtx_by_role.get(role, False))

    def _sync_deck_to_kit_unlocked(self, *, force: bool = True) -> None:
        mods, _, _, _, led = self._compute_modules_unlocked()
        if not self._connected:
            return
        sig = (self._cleaning_mode, bool(mods.attachment_active), round(self._chute_angle_deg, 1), led)
        if not force and self._last_deck_signature == sig:
            return
        self._last_deck_signature = sig
        self.kit.send_command(
            "set_cleaning_deck",
            {
                "mode": self._cleaning_mode,
                "active": mods.attachment_active,
                "chute_angle_deg": self._chute_angle_deg,
                "led_color": led,
            },
        )

    def _near_target_kind_unlocked(self, kind: str, radius_extra: float = 0.65) -> bool:
        for t in self._targets:
            if t.get("cleared"):
                continue
            if t.get("kind") == kind:
                if math.hypot(self._pose.x - float(t["x"]), self._pose.y - float(t["y"])) <= float(t.get("radius_m", 0.9)) + radius_extra:
                    return True
        return False

    def _prune_remembered_obstacles_unlocked(self, now_mono: float | None = None) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        if self._remembered_obstacles:
            self._remembered_obstacles = [
                rec for rec in self._remembered_obstacles if float(rec.get("expires_at", 0.0)) > now
            ]

    def _remember_obstacle_unlocked(
        self,
        xy: tuple[float, float] | None,
        *,
        radius_m: float | None = None,
        ttl_s: float | None = None,
        now_mono: float | None = None,
    ) -> tuple[float, float]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        self._prune_remembered_obstacles_unlocked(now)
        eff_rad = max(0.35, float(self.cfg.remembered_obstacle_radius_m if radius_m is None else radius_m))
        eff_ttl = max(1.0, float(self.cfg.remembered_obstacle_ttl_s if ttl_s is None else ttl_s))

        if xy is None:
            if self._obstacle_xy is not None:
                xy = (float(self._obstacle_xy[0]), float(self._obstacle_xy[1]))
            else:
                d_est = (
                    float(self._obstacle_distance_m)
                    if (self._obstacle_distance_m is not None and 0.25 <= float(self._obstacle_distance_m) <= 2.5)
                    else 1.0
                )
                yaw_r = math.radians(self._pose.yaw_deg)
                xy = (self._pose.x + d_est * math.cos(yaw_r), self._pose.y + d_est * math.sin(yaw_r))

        ox, oy = round(float(xy[0]), 3), round(float(xy[1]), 3)
        expires = now + eff_ttl
        for rec in self._remembered_obstacles:
            if math.hypot(float(rec["x"]) - ox, float(rec["y"]) - oy) <= 0.45:
                rec["x"] = ox
                rec["y"] = oy
                rec["radius_m"] = max(float(rec["radius_m"]), eff_rad)
                rec["expires_at"] = max(float(rec["expires_at"]), expires)
                return (ox, oy)
        self._remembered_obstacles.append({
            "x": ox,
            "y": oy,
            "radius_m": eff_rad,
            "expires_at": expires,
        })
        if len(self._remembered_obstacles) > 24:
            self._remembered_obstacles = self._remembered_obstacles[-24:]
        return (ox, oy)

    def _dynamic_obstacles_unlocked(self) -> list[dict[str, Any]]:
        dyn: list[dict[str, Any]] = []
        for t in self._targets:
            if t.get("cleared"):
                continue
            if t.get("kind") in ("large_obstacle", "wet_hazard"):
                dyn.append({"x": float(t["x"]), "y": float(t["y"]), "radius_m": float(t.get("radius_m", 0.45))})
        if self._crowd_pedestrians:
            for p in self._crowd_pedestrians:
                if p.get("active", True):
                    dyn.append({"x": float(p["x"]), "y": float(p["y"]), "radius_m": 0.60})
        elif self._pedestrian_xy is not None and self._pedestrian_running:
            dyn.append({"x": self._pedestrian_xy[0], "y": self._pedestrian_xy[1], "radius_m": 0.60})
        for h in self._deep_snow_hazards:
            if h.get("cleared"):
                continue
            if h.get("kind") == "wall" or float(h.get("depth_m", 0.0)) > 0.65:
                dyn.append({"x": float(h["x"]), "y": float(h["y"]), "radius_m": max(1.25, float(h.get("radius_m", 1.35)) + 0.75)})
        self._prune_remembered_obstacles_unlocked()
        for rec in self._remembered_obstacles:
            dyn.append({
                "x": float(rec["x"]),
                "y": float(rec["y"]),
                "radius_m": float(rec["radius_m"]),
            })
        if self._obstacle_detected and self._obstacle_xy is not None:
            dyn.append({"x": self._obstacle_xy[0], "y": self._obstacle_xy[1], "radius_m": 0.55})
        return dyn

    def _zone_rect_unlocked(self, zone_id: str | None) -> tuple[float, float, float, float] | None:
        if not zone_id:
            return None
        for z in self._site_cfg.get("zones", []):
            if str(z.get("id")) == str(zone_id):
                r = z.get("rect_m")
                if isinstance(r, (list, tuple)) and len(r) == 4:
                    return (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
        return None

    def _pedestrians_snapshot_unlocked(self) -> list[dict[str, Any]]:
        rx, ry = self._pose.x, self._pose.y
        if self._crowd_pedestrians:
            out: list[dict[str, Any]] = []
            for p in self._crowd_pedestrians:
                px, py = float(p["x"]), float(p["y"])
                active = bool(p.get("active", True))
                out.append({
                    "id": str(p["id"]),
                    "x": round(px, 3),
                    "y": round(py, 3),
                    "yaw_deg": round(float(p.get("yaw_deg", 0.0)), 2),
                    "distance_m": round(math.hypot(px - rx, py - ry), 3) if active else None,
                    "active": active,
                })
            return out
        if self._pedestrian_running and self._pedestrian_xy is not None:
            px, py = self._pedestrian_xy
            return [{
                "id": "Pedestrian01",
                "x": round(px, 3),
                "y": round(py, 3),
                "yaw_deg": 0.0,
                "distance_m": round(math.hypot(px - rx, py - ry), 3),
                "active": True,
            }]
        return []

    def _deep_snow_hazards_snapshot_unlocked(self) -> list[dict[str, Any]]:
        return [
            {
                "id": str(h["id"]),
                "x": round(float(h["x"]), 3),
                "y": round(float(h["y"]), 3),
                "radius_m": round(float(h["radius_m"]), 3),
                "depth_m": round(float(h["depth_m"]), 3),
                "kind": str(h["kind"]),
            }
            for h in self._deep_snow_hazards
            if not h.get("cleared")
        ]

    def _evaluate_local_deep_snow_unlocked(self) -> tuple[str, float, dict[str, Any] | None]:
        best_wall: dict[str, Any] | None = None
        best_drift: dict[str, Any] | None = None
        rx, ry = self._pose.x, self._pose.y
        for h in self._deep_snow_hazards:
            if h.get("cleared"):
                continue
            d = math.hypot(float(h["x"]) - rx, float(h["y"]) - ry)
            rad = float(h.get("radius_m", 1.25))
            depth = float(h.get("depth_m", 0.50))
            if h.get("kind") == "wall" or depth > 0.65:
                if d <= rad + 2.4:
                    best_wall = h
            elif d <= rad + 1.1:
                if best_drift is None or depth > float(best_drift.get("depth_m", 0.0)):
                    best_drift = h
        if best_wall is not None:
            return ("deep_snow_wall", float(best_wall["depth_m"]), best_wall)
        if best_drift is not None:
            tier = classify_deep_snow(float(best_drift["depth_m"]), self._auger_load_pct)
            return (str(tier["mode"]), float(best_drift["depth_m"]), best_drift)
        return ("normal", 0.11, None)

    def _update_auger_load_unlocked(self, *, auger_active: bool, in_wet_snow: bool, local_depth_m: float) -> None:
        if not auger_active or self._estop_active or self._attachment_type != AttachmentType.SNOW_PLOW_AUGER.value:
            self._auger_load_pct = 0.0
            return
        speed_factor = min(1.3, max(0.3, abs(self._vx) / 1.0))
        base = 24.0 + local_depth_m * 110.0 * speed_factor
        if self._cleaning_mode == CleaningMode.TURBO.value:
            base += 10.0
        if in_wet_snow:
            base += 14.0
        self._auger_load_pct = round(max(0.0, min(100.0, base)), 2)

    # ------------------------------------------------------------------
    # Stage 5 Shared Cross-Worker Contract Helpers
    # ------------------------------------------------------------------
    def set_nav_engine(
        self,
        nav_engine: str,
        nav2_bridge: Any = None,
        *,
        nav2_closed_loop: bool | None = None,
    ) -> dict[str, Any]:
        eng = str(nav_engine).strip()
        if eng not in ("python_a_star", "ros2_nav2"):
            raise ValueError(f"Unsupported nav_engine {eng!r}; expected 'python_a_star' or 'ros2_nav2'")
        with self._lock:
            self._nav_engine = eng
            if nav2_bridge is not None:
                self._nav2_bridge = nav2_bridge
            if nav2_closed_loop is not None:
                self.set_nav2_closed_loop(nav2_closed_loop)
            elif self._nav2_closed_loop_explicit and self._nav2_bridge is not None:
                if callable(getattr(self._nav2_bridge, "set_nav2_closed_loop", None)):
                    try:
                        self._nav2_bridge.set_nav2_closed_loop(self._nav2_closed_loop)
                    except Exception:
                        pass
            connected = False
            if self._nav2_bridge is not None and callable(getattr(self._nav2_bridge, "is_connected", None)):
                try:
                    connected = bool(self._nav2_bridge.is_connected())
                except Exception:
                    connected = False
            self._nav2_wsl_connected = bool(connected)
            return {
                "ok": True,
                "nav_engine": self._nav_engine,
                "nav2_wsl_connected": self._nav2_wsl_connected,
                "nav2_closed_loop": self._is_nav2_closed_loop_enabled_unlocked(),
                "fallback_active": bool(self._nav_engine == "ros2_nav2" and not self._nav2_wsl_connected),
            }

    def spawn_crowd(
        self,
        count: int = 4,
        zone_id: str | None = "E1",
        speed_mps: float = 0.9,
        hold_s: float = 2.0,
        loop: bool = True,
    ) -> dict[str, Any]:
        n = max(1, min(5, int(count)))
        with self._lock:
            self._crowd_block_elapsed_s = 0.0
            isaac_synced = False
            peds: list[dict[str, Any]] = []
            if self._connected:
                resp = self.kit.send_command(
                    "spawn_crowd",
                    {
                        "count": n,
                        "zone_id": zone_id,
                        "speed_mps": float(speed_mps),
                        "hold_s": float(hold_s),
                        "loop": bool(loop),
                    },
                )
                if resp.get("ok"):
                    isaac_synced = True
                    if isinstance(resp.get("pedestrians"), list):
                        peds = [dict(p) for p in resp["pedestrians"]]
            if not peds:
                curated_e1 = (
                    (-14.2, -5.8),
                    (-11.4, -4.4),
                    (-13.0, -2.1),
                    (-15.4, -0.8),
                    (-9.6, 1.6),
                )
                for idx in range(n):
                    px, py = curated_e1[idx]
                    peds.append({
                        "id": f"Pedestrian0{idx + 1}",
                        "x": px,
                        "y": py,
                        "yaw_deg": 0.0,
                        "distance_m": round(math.hypot(px - self._pose.x, py - self._pose.y), 3),
                        "active": True,
                    })
            self._crowd_pedestrians = peds
            self._pedestrian_running = bool(peds)
            if peds:
                self._pedestrian_xy = (float(peds[0]["x"]), float(peds[0]["y"]))
            snap = self._pedestrians_snapshot_unlocked()
            return {"ok": True, "crowd_count": len(snap), "pedestrians": snap, "isaac_synced": isaac_synced}

    def clear_crowd(self) -> dict[str, Any]:
        with self._lock:
            isaac_synced = False
            if self._connected:
                resp = self.kit.send_command("clear_crowd")
                isaac_synced = bool(resp.get("ok"))
            self._crowd_pedestrians = []
            self._crowd_block_elapsed_s = 0.0
            self._pedestrian_running = False
            self._pedestrian_xy = None
            self._chute_safety_override = False
            self._chute_angle_deg = self._nominal_chute_angle_deg
            self._sync_deck_to_kit_unlocked(force=False)
            return {"ok": True, "crowd_count": 0, "pedestrians": [], "isaac_synced": isaac_synced}

    def spawn_deep_snow(
        self,
        kind: str = "drift",
        x: float | None = None,
        y: float | None = None,
        depth_m: float | None = None,
        radius_m: float | None = None,
        hazard_id: str | None = None,
    ) -> dict[str, Any]:
        k = str(kind).strip().lower()
        if k not in ("drift", "wall"):
            raise ValueError(f"Unsupported deep snow kind {k!r}; expected 'drift' or 'wall'")
        with self._lock:
            default_depth = 0.95 if k == "wall" else 0.50
            default_rad = 1.45 if k == "wall" else 1.25
            default_x, default_y = (-10.0, -1.5) if k == "wall" else (-12.5, -4.5)
            eff_depth = max(0.18, min(1.80, float(depth_m if depth_m is not None else default_depth)))
            eff_rad = max(0.55, min(3.50, float(radius_m if radius_m is not None else default_rad)))
            eff_x = float(x if x is not None else default_x)
            eff_y = float(y if y is not None else default_y)
            self._deep_snow_seq += 1
            hid = str(hazard_id or f"deep_snow_{k}_{self._deep_snow_seq}").strip()
            isaac_synced = False
            if self._connected:
                resp = self.kit.send_command(
                    "spawn_deep_snow",
                    {
                        "kind": k,
                        "x": eff_x,
                        "y": eff_y,
                        "depth_m": eff_depth,
                        "radius_m": eff_rad,
                        "hazard_id": hid,
                    },
                )
                if resp.get("ok"):
                    isaac_synced = True
                    hid = str(resp.get("hazard_id") or hid)
            self._deep_snow_hazards = [h for h in self._deep_snow_hazards if h["id"] != hid]
            rec = {
                "id": hid,
                "kind": k,
                "x": round(eff_x, 3),
                "y": round(eff_y, 3),
                "depth_m": round(eff_depth, 3),
                "radius_m": round(eff_rad, 3),
                "handled": False,
                "cleared": False,
            }
            self._deep_snow_hazards.append(rec)
            return {
                "ok": True,
                "hazard_id": hid,
                "kind": k,
                "x": rec["x"],
                "y": rec["y"],
                "depth_m": rec["depth_m"],
                "radius_m": rec["radius_m"],
                "hazards": self._deep_snow_hazards_snapshot_unlocked(),
                "isaac_synced": isaac_synced,
            }

    def clear_deep_snow(self, hazard_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            isaac_synced = False
            if self._connected:
                params = {"hazard_id": hazard_id} if hazard_id else {}
                resp = self.kit.send_command("clear_deep_snow", params)
                isaac_synced = bool(resp.get("ok"))
            if hazard_id is None or str(hazard_id).strip() == "":
                self._deep_snow_hazards = []
            else:
                self._deep_snow_hazards = [h for h in self._deep_snow_hazards if h["id"] != str(hazard_id).strip()]
            if not self._deep_snow_hazards:
                self._deep_snow_mode = "normal"
            hazards = self._deep_snow_hazards_snapshot_unlocked()
            return {"ok": True, "remaining": len(hazards), "hazards": hazards, "isaac_synced": isaac_synced}

    def get_deep_snow_hazards(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(h) for h in self._deep_snow_hazards]

    def mark_deep_snow_hazard(
        self,
        hazard_id: str,
        *,
        handled: bool | None = None,
        cleared: bool | None = None,
        depth_m: float | None = None,
    ) -> None:
        with self._lock:
            for h in self._deep_snow_hazards:
                if h["id"] == hazard_id:
                    if handled is not None:
                        h["handled"] = bool(handled)
                    if cleared is not None:
                        h["cleared"] = bool(cleared)
                    if depth_m is not None:
                        h["depth_m"] = round(max(0.0, float(depth_m)), 3)
                    break

    def get_social_metrics(self) -> dict[str, int]:
        with self._lock:
            return {
                "chute_deflections": self._chute_deflection_events,
                "social_slowdowns": self._social_slowdown_events,
                "pedestrian_stops": self._pedestrian_stop_events,
            }

    def execute_bite_and_retract(
        self,
        hazard_id: str,
        *,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        """Tier 2 deep snow (0.30..0.65 m) Bite & Retract via Kit TCP :8227."""
        with self._lock:
            haz = next((h for h in self._deep_snow_hazards if h["id"] == hazard_id and not h.get("cleared")), None)
            if haz is None:
                return {"ok": False, "hazard_id": hazard_id, "bites": 0, "unload_reliefs": 0, "peak_auger_load_pct": 0.0, "cleared": False}
            hx, hy = float(haz["x"]), float(haz["y"])
            rem_depth = float(haz["depth_m"])
            if rem_depth > 0.65 or haz.get("kind") == "wall":
                self._deep_snow_mode = "deep_snow_wall"
                return {"ok": False, "hazard_id": hazard_id, "bites": 0, "unload_reliefs": 0, "peak_auger_load_pct": 0.0, "cleared": False, "wall_refused": True}

        bites = 0
        unload_reliefs = 0
        peak_load = 0.0
        for _ in range(3):
            if rem_depth <= 0.22:
                break
            if callable(cancel_check) and cancel_check() in ("cancelled", "paused"):
                break
            bites += 1
            with self._lock:
                self._deep_snow_mode = "deep_snow_bite"
                self._cleaning_mode = CleaningMode.TURBO.value
                self._vx = 0.25
                self._wz = 0.0
                bite_load = min(98.0, 56.0 + rem_depth * 74.0)
                self._auger_load_pct = round(bite_load, 2)
                peak_load = max(peak_load, self._auger_load_pct)
                if self._connected:
                    self._sync_deck_to_kit_unlocked(force=True)
                    rad = math.radians(self._pose.yaw_deg)
                    self.kit.send_command("drive_to_pose", {"x": round(self._pose.x + 0.45 * math.cos(rad), 3), "y": round(self._pose.y + 0.45 * math.sin(rad), 3), "yaw_deg": None, "max_speed_mps": 0.25})
            if self._connected and self.cfg.nav_poll_interval_s >= 0.02:
                time.sleep(0.95)
            with self._lock:
                if self._connected:
                    self._refresh_state_from_kit_unlocked()
                tier = classify_deep_snow(rem_depth, self._auger_load_pct)
                if tier["auger_unload_required"]:
                    unload_reliefs += 1
                if self._connected:
                    self.kit.send_command("set_robot_velocity", {"vx": -0.25, "wz": 0.0})
            if self._connected and self.cfg.nav_poll_interval_s >= 0.02:
                time.sleep(0.65)
            with self._lock:
                self._auger_load_pct = round(max(18.0, self._auger_load_pct - 48.0), 2)
                rem_depth = max(0.10, round(rem_depth - 0.16, 3))
                haz["depth_m"] = rem_depth
            time.sleep(min(0.05, self.cfg.nav_poll_interval_s))

        with self._lock:
            self.stop()
            self._auger_load_pct = 0.0
            cleared = rem_depth <= 0.22
            if cleared:
                haz["cleared"] = True
                haz["handled"] = True
                self._res.record_target_cleared("dry_snow", radius_m=float(haz["radius_m"]), depth_cm=50.0)
            self._deep_snow_mode = "normal"
            return {
                "ok": True,
                "hazard_id": hazard_id,
                "bites": bites,
                "unload_reliefs": unload_reliefs,
                "peak_auger_load_pct": round(peak_load, 2),
                "remaining_depth_m": rem_depth,
                "cleared": cleared,
            }

    def _record_swept_segment_unlocked(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        sample_step_m: float = 0.20,
    ) -> int:
        """Record real traversed bucket trajectory points (~0.20 m spacing) for honest coverage."""
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-4:
            return 0
        added = 0
        step = max(0.05, float(sample_step_m))
        if not self._swept_path or math.hypot(x0 - self._swept_path[-1][0], y0 - self._swept_path[-1][1]) >= step * 0.75:
            self._swept_path.append((round(x0, 3), round(y0, 3)))
            added += 1
        ux = (x1 - x0) / dist
        uy = (y1 - y0) / dist
        s = step
        while s < dist:
            px = round(x0 + ux * s, 3)
            py = round(y0 + uy * s, 3)
            if math.hypot(px - self._swept_path[-1][0], py - self._swept_path[-1][1]) >= step * 0.75:
                self._swept_path.append((px, py))
                added += 1
            s += step
        end_pt = (round(x1, 3), round(y1, 3))
        if math.hypot(end_pt[0] - self._swept_path[-1][0], end_pt[1] - self._swept_path[-1][1]) >= step * 0.5:
            self._swept_path.append(end_pt)
            added += 1
        return added

    def set_swept_callback(self, callback: Callable[[str], None] | None) -> None:
        """Register optional live callback fired as the active cleaning bucket moves in 3D."""
        with self._lock:
            self._on_swept_progress = callback

    def consume_swept_path(self) -> list[tuple[float, float]]:
        """Atomically return and clear real (x, y) bucket path samples accumulated during active cleaning."""
        with self._lock:
            pts = list(self._swept_path)
            self._swept_path.clear()
            return pts

    def get_swept_path(self) -> list[tuple[float, float]]:
        """Non-destructive copy of currently buffered active bucket path samples."""
        with self._lock:
            return list(self._swept_path)

    def get_pedestrian_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": bool(self._pedestrian_running),
                "position": [self._pedestrian_xy[0], self._pedestrian_xy[1]] if self._pedestrian_xy is not None else None,
            }

    def connect(self) -> bool:
        with self._lock:
            res = self.kit.send_command("ping")
            self._connected = bool(res.get("ok"))
            if self._connected:
                self._refresh_state_from_kit_unlocked()
            return self._connected

    def disconnect(self) -> None:
        with self._lock:
            if self._connected:
                self.stop()
            self._connected = False
            self._camera_live_rtx = False
            self._camera_live_rtx_by_role = {cam: False for cam in VALID_CAMERAS}

    def _refresh_state_from_kit_unlocked(self) -> dict[str, Any] | None:
        if not self._connected:
            return None
        st = self.kit.send_command("get_state")
        if not st.get("ok"):
            return None
        pose = st.get("pose")
        if isinstance(pose, dict):
            self._pose = RobotPose(
                x=float(pose.get("x", self._pose.x)),
                y=float(pose.get("y", self._pose.y)),
                yaw_deg=float(pose.get("yaw_deg", self._pose.yaw_deg)),
            )
        if "vx" in st:
            self._vx = float(st["vx"])
        if "wz" in st:
            self._wz = float(st["wz"])
        if "estop_active" in st:
            self._estop_active = bool(st["estop_active"])
        if "drive_status" in st:
            self._drive_status = str(st["drive_status"])
        if "active_camera" in st:
            raw_cam = str(st["active_camera"]).strip().lower()
            if raw_cam in VALID_CAMERAS:
                self._active_camera = raw_cam
        if "watchdog_ok" in st:
            kit_wd_ok = bool(st["watchdog_ok"])
            if not kit_wd_ok:
                self._watchdog_tripped = True
                self._watchdog_armed = False
                self._watchdog_ok = False
                self._vx = 0.0
                self._vy = 0.0
                self._wz = 0.0
                if "watchdog_age_ms" in st:
                    self._watchdog_age_ms = round(
                        max(self._watchdog_age_ms, float(st.get("watchdog_age_ms", 500.0))), 1
                    )
        if "wheel_slip_pct" in st and st["wheel_slip_pct"] is not None:
            try:
                self._kit_wheel_slip_pct = max(0.0, min(45.0, float(st["wheel_slip_pct"])))
            except (TypeError, ValueError):
                self._kit_wheel_slip_pct = None
        else:
            self._kit_wheel_slip_pct = None

        raw_lidar = st.get("lidar_points")
        if isinstance(raw_lidar, list):
            parsed_pts: list[list[float]] = []
            for pt in raw_lidar:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    parsed_pts.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
            self._last_lidar_points = parsed_pts

        if "obstacle_detected" in st:
            self._obstacle_detected = bool(st["obstacle_detected"])
        if "obstacle_distance_m" in st:
            raw_od = st.get("obstacle_distance_m")
            self._obstacle_distance_m = round(float(raw_od), 3) if raw_od is not None else None
        raw_oxy = st.get("obstacle_xy")
        if isinstance(raw_oxy, (list, tuple)) and len(raw_oxy) >= 2:
            self._obstacle_xy = (float(raw_oxy[0]), float(raw_oxy[1]))
        elif not self._obstacle_detected:
            self._obstacle_xy = None

        raw_peds = st.get("pedestrians")
        if isinstance(raw_peds, list):
            parsed_peds: list[dict[str, Any]] = []
            for p_item in raw_peds:
                if isinstance(p_item, dict) and "x" in p_item and "y" in p_item:
                    parsed_peds.append({
                        "id": str(p_item.get("id", f"Pedestrian0{len(parsed_peds)+1}")),
                        "x": float(p_item["x"]),
                        "y": float(p_item["y"]),
                        "yaw_deg": float(p_item.get("yaw_deg", 0.0)),
                        "distance_m": p_item.get("distance_m"),
                        "active": bool(p_item.get("active", True)),
                    })
            self._crowd_pedestrians = parsed_peds
            active_peds = [p for p in parsed_peds if p.get("active", True)]
            if active_peds:
                self._pedestrian_running = True
                nearest_p = min(active_peds, key=lambda p: math.hypot(p["x"] - self._pose.x, p["y"] - self._pose.y))
                self._pedestrian_xy = (nearest_p["x"], nearest_p["y"])
                ped_d = math.hypot(nearest_p["x"] - self._pose.x, nearest_p["y"] - self._pose.y)
                if ped_d < self._safety.pedestrian_stop_distance_m and (
                    not self._obstacle_detected
                    or self._obstacle_distance_m is None
                    or ped_d < self._obstacle_distance_m
                ):
                    self._obstacle_detected = True
                    self._obstacle_distance_m = round(ped_d, 3)
                    self._obstacle_xy = self._pedestrian_xy

        raw_haz = st.get("deep_snow_hazards")
        if isinstance(raw_haz, list):
            existing_flags = {h["id"]: (bool(h.get("handled")), bool(h.get("cleared"))) for h in self._deep_snow_hazards}
            synced_haz: list[dict[str, Any]] = []
            for h_item in raw_haz:
                if isinstance(h_item, dict) and "id" in h_item:
                    hid = str(h_item["id"])
                    handled_f, cleared_f = existing_flags.get(hid, (False, False))
                    synced_haz.append({
                        "id": hid,
                        "kind": str(h_item.get("kind", "drift")),
                        "x": float(h_item.get("x", 0.0)),
                        "y": float(h_item.get("y", 0.0)),
                        "radius_m": float(h_item.get("radius_m", 1.25)),
                        "depth_m": float(h_item.get("depth_m", 0.50)),
                        "handled": handled_f,
                        "cleared": cleared_f,
                    })
            self._deep_snow_hazards = synced_haz

        ped = st.get("pedestrian")
        if isinstance(ped, dict) and not self._crowd_pedestrians:
            self._pedestrian_running = bool(ped.get("running", False))
            ppos = ped.get("position")
            if isinstance(ppos, (list, tuple)) and len(ppos) >= 2:
                self._pedestrian_xy = (float(ppos[0]), float(ppos[1]))
                if self._pedestrian_running:
                    ped_d = math.hypot(self._pedestrian_xy[0] - self._pose.x, self._pedestrian_xy[1] - self._pose.y)
                    if ped_d < self._safety.pedestrian_stop_distance_m and (
                        not self._obstacle_detected
                        or self._obstacle_distance_m is None
                        or ped_d < self._obstacle_distance_m
                    ):
                        self._obstacle_detected = True
                        self._obstacle_distance_m = round(ped_d, 3)
                        self._obstacle_xy = self._pedestrian_xy

        self._docked = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) <= 0.65
        return st

    def set_site(self, site_id: str) -> bool:
        with self._lock:
            cfg = load_site_config(site_id)
            self._site_id = site_id
            self._site_cfg = cfg
            self._avoider = ObstacleAvoider(cfg)
            spawn = cfg.get("robot_spawn", {})
            self._pose = RobotPose(float(spawn.get("x", 0.0)), float(spawn.get("y", 0.0)), float(spawn.get("yaw_deg", 0.0)))
            dock = cfg.get("dock_station", {})
            self._dock_xy = (float(dock.get("x", self._pose.x)), float(dock.get("y", self._pose.y)))
            self._docked = True
            self._active_path = []
            self._swept_path.clear()
            self._last_lidar_points = []
            self._obstacle_detected = False
            self._obstacle_distance_m = None
            self._obstacle_xy = None
            self._obstacle_wait_elapsed_s = 0.0
            self._rerouting = False
            self._reversing_escape = False
            self._remembered_obstacles = []
            self._pedestrian_running = False
            self._pedestrian_xy = None
            self._crowd_pedestrians = []
            self._crowd_block_elapsed_s = 0.0
            self._chute_safety_override = False
            self._auger_load_pct = 0.0
            self._deep_snow_mode = "normal"
            self._deep_snow_hazards = []
            self._fallback_sim = DebrisSceneSimulator(site_id=site_id, seed=42)
            self._targets = [dict(t, cleared=False, flagged=False, bypassed=False) for t in cfg.get("default_targets", [])]
            att = str(cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
            self._attachment_type = att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._last_deck_signature = None
            self._camera_live_rtx = False
            self._camera_live_rtx_by_role = {cam: False for cam in VALID_CAMERAS}
            self._reset_watchdog_unlocked()
            self._res.reset(battery_pct=96.0, attachment_type=att, environment=str(cfg.get("environment", "outdoor_winter")))
            if self._connected:
                self.kit.send_command("set_site", {"site_id": site_id}, timeout_s=self.cfg.site_switch_timeout_s)
                self.kit.send_command("set_attachment", {"attachment_type": att})
                self._sync_deck_to_kit_unlocked(force=True)
                self._refresh_state_from_kit_unlocked()
            return True

    def set_attachment(self, attachment_type: AttachmentType | str) -> bool:
        att = attachment_type.value if isinstance(attachment_type, AttachmentType) else str(attachment_type)
        if att not in (AttachmentType.SNOW_PLOW_AUGER.value, AttachmentType.INDOOR_VACUUM.value):
            raise ValueError(f"Unsupported attachment_type: {att!r}")
        with self._lock:
            self._attachment_type = att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._res.configure_for_attachment(att, environment=str(self._site_cfg.get("environment", "outdoor_winter")))
            if self._connected:
                self.kit.send_command("set_attachment", {"attachment_type": att})
                self._sync_deck_to_kit_unlocked()
            return True

    def set_lighting(self, preset: str) -> bool:
        if preset not in ("day", "dusk", "night"):
            raise ValueError(f"Invalid lighting preset: {preset!r}")
        with self._lock:
            self._lighting = preset
            if self._connected:
                self.kit.send_command("set_lighting", {"preset": preset})
            return True

    def get_lighting(self) -> str:
        with self._lock:
            return self._lighting

    def get_site_config(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._site_cfg)

    def get_targets(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(t) for t in self._targets]

    def _resolve_kinematic_speed(self, key: str) -> float:
        kin = self.robot_cfg.get("modules", {}).get("drive_base", {}).get("kinematics", {})
        default_val = STAGE3_SPEED_DEFAULTS[key]
        raw = kin.get(key)
        if raw is None:
            return default_val
        return max(float(raw), default_val)

    def get_mode_speed_mps(self, mode: CleaningMode | str | None = None) -> float:
        """Resolve Stage 3 cruise linear speed (m/s) for a cleaning/transit mode."""
        mode_s = (
            self._cleaning_mode
            if mode is None
            else (mode.value if isinstance(mode, CleaningMode) else str(mode))
        )
        if mode_s == CleaningMode.SNOW_PLOW.value:
            speed = self._resolve_kinematic_speed("snow_plow_vx_mps")
        elif mode_s in (CleaningMode.SNOW_BLOWER.value, CleaningMode.TURBO.value):
            speed = self._resolve_kinematic_speed("snow_blower_vx_mps")
        elif mode_s in (CleaningMode.VACUUM_ECO.value, CleaningMode.VACUUM_TURBO.value):
            speed = self._resolve_kinematic_speed("vacuum_vx_mps")
        else:
            speed = self._resolve_kinematic_speed("transit_vx_mps")
        return min(speed, self._resolve_kinematic_speed("max_vx_mps"))

    def reset_site_state(self) -> None:
        """Reset site targets, lighting, resources, robot pose, and 3D SnowBlanket on Kit :8227."""
        with self._lock:
            self.clear_safe_stop()
            self.set_site(self._site_id)
            self.set_lighting("day")
            self.clear_faults()

    def set_coverage_progress(self, cleaned_area_m2: float, coverage_pct: float) -> None:
        with self._lock:
            self._cleaned_area_m2 = round(float(cleaned_area_m2), 2)
            self._coverage_pct = round(float(coverage_pct), 2)

    def mark_target_status(
        self,
        target_id: str,
        *,
        cleared: bool | None = None,
        flagged: bool | None = None,
        bypassed: bool | None = None,
    ) -> None:
        with self._lock:
            for t in self._targets:
                if t.get("id") == target_id:
                    if cleared is not None:
                        t["cleared"] = bool(cleared)
                    if flagged is not None:
                        t["flagged"] = bool(flagged)
                    if bypassed is not None:
                        t["bypassed"] = bool(bypassed)
                    break
            if cleared is True and self._connected:
                self.kit.send_command("clear_target", {"target_id": target_id})

    def clear_target(self, target_id: str) -> bool:
        with self._lock:
            for t in self._targets:
                if t.get("id") == target_id:
                    t["cleared"] = True
                    break
            if self._connected:
                resp = self.kit.send_command("clear_target", {"target_id": target_id})
                return bool(resp.get("ok"))
            return True

    def spawn_target(self, target_id: str, kind: str, x: float, y: float, radius_m: float = 0.6) -> bool:
        with self._lock:
            self._targets = [t for t in self._targets if t.get("id") != target_id]
            self._targets.append({
                "id": target_id,
                "zone_id": self._site_cfg["zones"][0]["id"],
                "kind": kind,
                "label": target_id,
                "x": float(x),
                "y": float(y),
                "radius_m": float(radius_m),
                "cleared": False,
                "flagged": False,
                "bypassed": False,
            })
            if self._connected:
                resp = self.kit.send_command(
                    "spawn_target",
                    {"target_id": target_id, "kind": kind, "x": float(x), "y": float(y), "radius_m": float(radius_m)},
                )
                return bool(resp.get("ok"))
            return True

    def get_telemetry(self) -> CleanerTelemetry:
        with self._lock:
            self._check_watchdog_unlocked()
            if self._connected:
                self._refresh_state_from_kit_unlocked()
                if self._watchdog_tripped:
                    self._vx = 0.0
                    self._vy = 0.0
                    self._wz = 0.0
            mods, auger_active, plow_down, brushes_active, led = self._compute_modules_unlocked()
            res = self._res.snapshot()
            peds_snap = self._pedestrians_snapshot_unlocked()
            haz_snap = self._deep_snow_hazards_snapshot_unlocked()
            if not auger_active:
                auger_load = 0.0
            else:
                if self._auger_load_pct <= 0.0:
                    _, loc_d, _ = self._evaluate_local_deep_snow_unlocked()
                    self._update_auger_load_unlocked(
                        auger_active=True,
                        in_wet_snow=self._near_target_kind_unlocked("wet_snow", radius_extra=0.65),
                        local_depth_m=loc_d,
                    )
                auger_load = self._auger_load_pct
            if self._nav2_bridge is not None and callable(getattr(self._nav2_bridge, "is_connected", None)):
                try:
                    self._nav2_wsl_connected = bool(self._nav2_bridge.is_connected())
                except Exception:
                    self._nav2_wsl_connected = False
            wheel_slip = self._compute_wheel_slip_pct_unlocked()
            return CleanerTelemetry(
                pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                resources=res,
                modules=mods,
                site_id=self._site_id,
                attachment_type=self._attachment_type,
                vx=round(self._vx, 3),
                vy=round(self._vy, 3),
                wz=round(self._wz, 3),
                connected=self._connected,
                docked=self._docked,
                servicing=self._servicing,
                service_stage=self._service_stage,
                dock_xy=self._dock_xy,
                cleaning_mode=self._cleaning_mode,
                auger_active=auger_active,
                plow_down=plow_down,
                chute_angle_deg=round(self._chute_angle_deg, 1),
                brushes_active=brushes_active,
                led_color=led,
                estop_active=self._estop_active,
                obstacle_detected=self._obstacle_detected,
                obstacle_distance_m=self._obstacle_distance_m,
                obstacle_xy=self._obstacle_xy,
                obstacle_wait_elapsed_s=round(self._obstacle_wait_elapsed_s, 2),
                obstacle_wait_limit_s=self.cfg.obstacle_wait_limit_s,
                rerouting=self._rerouting,
                lidar_points=list(self._last_lidar_points),
                active_path=list(self._active_path),
                cleaned_area_m2=self._cleaned_area_m2,
                coverage_pct=self._coverage_pct,
                mode=self.mode_name,
                auger_load_pct=round(float(auger_load), 2),
                deep_snow_mode=self._deep_snow_mode,
                crowd_count=len([p for p in peds_snap if p.get("active", True)]),
                chute_safety_override=bool(self._chute_safety_override),
                nav_engine=self._nav_engine,
                nav2_wsl_connected=bool(self._nav2_wsl_connected),
                pedestrians=peds_snap,
                deep_snow_hazards=haz_snap,
                active_camera=self._active_camera,
                watchdog_ok=bool(self._watchdog_ok),
                watchdog_age_ms=float(self._watchdog_age_ms),
                wheel_slip_pct=float(wheel_slip),
            )

    def set_cleaning_mode(self, mode: CleaningMode | str, chute_angle_deg: float | None = None) -> bool:
        mode_s = mode.value if isinstance(mode, CleaningMode) else str(mode)
        if mode_s not in {m.value for m in CleaningMode}:
            raise ValueError(f"Unsupported cleaning mode: {mode_s!r}")
        with self._lock:
            self._cleaning_mode = mode_s
            if chute_angle_deg is not None:
                clamped_c = max(-75.0, min(75.0, float(chute_angle_deg)))
                self._nominal_chute_angle_deg = clamped_c
                if not self._chute_safety_override:
                    self._chute_angle_deg = clamped_c
            self._sync_deck_to_kit_unlocked()
            return True

    def activate_sensor_heater(self, enabled: bool = True) -> bool:
        with self._lock:
            return self._res.set_sensor_heater(enabled)

    def run_heater_step(self, dt_s: float = 0.5) -> float:
        with self._lock:
            self._vx = 0.0
            self._wz = 0.0
            self._sync_deck_to_kit_unlocked()
            self._res.step(dt_s, vx=0.0, wz=0.0, cleaning_mode=CleaningMode.IDLE.value, attachment_active=False)
            return self._res.snapshot().sensor_occlusion_pct

    def _has_rear_pedestrian_unlocked(self, max_dist_m: float = 1.4) -> bool:
        rx, ry, yaw_deg = self._pose.x, self._pose.y, self._pose.yaw_deg
        for p in self._pedestrians_snapshot_unlocked():
            if not p.get("active", True):
                continue
            px, py = float(p["x"]), float(p["y"])
            d = math.hypot(px - rx, py - ry)
            if d < max_dist_m:
                rel_deg = _wrap_angle_deg(math.degrees(math.atan2(py - ry, px - rx)) - yaw_deg)
                if abs(rel_deg) >= 90.0 or d < 0.85:
                    return True
        return False

    def _plan_detour_waypoints_unlocked(
        self,
        goal_xy: tuple[float, float],
        obs_xy: tuple[float, float] | None = None,
    ) -> list[tuple[float, float]]:
        dyn_obs = self._dynamic_obstacles_unlocked()
        start_xy = (self._pose.x, self._pose.y)
        waypoints = _simplify_waypoints(
            self._avoider.plan_path(
                start_xy,
                goal_xy,
                dynamic_obstacles=dyn_obs,
            )
        )
        if len(waypoints) >= 3:
            return waypoints
        if obs_xy is not None:
            seg_dist = _point_to_segment_distance(
                obs_xy[0], obs_xy[1], start_xy[0], start_xy[1], goal_xy[0], goal_xy[1]
            )
            if (not waypoints) or seg_dist < 0.90:
                dx = obs_xy[0] - start_xy[0]
                dy = obs_xy[1] - start_xy[1]
                norm = math.hypot(dx, dy)
                if norm < 1e-3:
                    yaw_r = math.radians(self._pose.yaw_deg)
                    ux, uy = math.cos(yaw_r), math.sin(yaw_r)
                else:
                    ux, uy = dx / norm, dy / norm
                bounds = self._site_cfg.get("bounds_m", {})
                bx0 = float(bounds.get("x_min", -20.0)) + 1.0
                bx1 = float(bounds.get("x_max", 20.0)) - 1.0
                by0 = float(bounds.get("y_min", -14.0)) + 1.0
                by1 = float(bounds.get("y_max", 14.0)) - 1.0
                grid = self._avoider.build_occupancy_grid(dyn_obs)
                best_side: tuple[float, float] | None = None
                best_score = float("inf")
                for sign in (1.0, -1.0):
                    sx = max(bx0, min(bx1, start_xy[0] - uy * sign * 1.45))
                    sy = max(by0, min(by1, start_xy[1] + ux * sign * 1.45))
                    gx_c, gy_c = self._avoider._world_to_grid(sx, sy)
                    blocked_pen = 50.0 if bool(grid[gy_c, gx_c]) else 0.0
                    score = blocked_pen + math.hypot(goal_xy[0] - sx, goal_xy[1] - sy)
                    if score < best_score:
                        best_score = score
                        best_side = (round(sx, 3), round(sy, 3))
                if best_side is not None:
                    return [start_xy, best_side, goal_xy]
        return waypoints if waypoints else [start_xy, goal_xy]

    def _execute_reverse_escape(
        self,
        *,
        cancel_check: Any = None,
        timeout_deadline: float | None = None,
    ) -> str:
        """Back away ~0.55-0.65 m from a static obstacle with watchdog heartbeats and auger OFF."""
        with self._lock:
            if self._estop_active:
                return "estop"
            if not self._connected:
                return "disconnected"
            if self._has_rear_pedestrian_unlocked(self._safety.pedestrian_stop_distance_m):
                return "ok"
            start_x, start_y = self._pose.x, self._pose.y
            self._reversing_escape = True
            self._auger_load_pct = 0.0
            self._last_deck_signature = None
            self.kit.send_command(
                "set_cleaning_deck",
                {
                    "mode": CleaningMode.IDLE.value,
                    "active": False,
                    "chute_angle_deg": self._chute_angle_deg,
                    "led_color": "amber",
                },
            )

        rev_vx = -abs(float(self.cfg.reverse_escape_speed_mps))
        rev_dur_s = max(0.25, float(self.cfg.reverse_escape_duration_s))
        rev_target_m = max(0.35, float(self.cfg.reverse_escape_distance_m))
        hb_sleep = min(0.12, max(0.015, float(self.cfg.nav_poll_interval_s)))
        t_rev0 = time.monotonic()

        try:
            while True:
                if callable(cancel_check):
                    sig = cancel_check()
                    if sig in ("cancelled", "paused"):
                        return str(sig)
                now_t = time.monotonic()
                if timeout_deadline is not None and now_t > timeout_deadline:
                    return "timeout"

                with self._lock:
                    if self._estop_active:
                        return "estop"
                    if not self._connected:
                        return "disconnected"
                    if self._has_rear_pedestrian_unlocked(self._safety.pedestrian_stop_distance_m):
                        break
                    self._vx = rev_vx
                    self._wz = 0.0
                    self._auger_load_pct = 0.0
                    self._feed_watchdog_unlocked(arm=True)
                    self.kit.send_command("set_robot_velocity", {"vx": rev_vx, "wz": 0.0})
                    st_rev = self._refresh_state_from_kit_unlocked()
                    if st_rev is None:
                        return "disconnected"
                    if self._estop_active:
                        return "estop"
                    backed_m = math.hypot(self._pose.x - start_x, self._pose.y - start_y)
                    if backed_m >= rev_target_m:
                        break

                if (time.monotonic() - t_rev0) >= rev_dur_s:
                    break
                time.sleep(hb_sleep)
            return "ok"
        finally:
            with self._lock:
                self._reversing_escape = False
                self._vx = 0.0
                self._wz = 0.0
                self._auger_load_pct = 0.0
                self._reset_watchdog_unlocked()
                if self._connected:
                    self.kit.send_command("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
                    self._refresh_state_from_kit_unlocked()
                    self._last_deck_signature = None

    def navigate_to(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        zone_id: str | None = None,
        cleaning_mode: CleaningMode | str | None = None,
        timeout_s: float = 60.0,
        cancel_check: Any = None,
        *,
        align_yaw: bool | None = None,
        pass_through: bool = False,
    ) -> NavigationResult:
        """Closed-loop 3D navigation via Kit `drive_to_pose` + continuous `get_state` polling.

        Never teleports in 1 call: follows simplified A* waypoints smoothly with ``yaw_deg=None`` on
        intermediate/coverage points (aligning final yaw only when parking at the dock station
        or when ``align_yaw=True``), supports optional ``pass_through=True`` for fluid lane turns,
        records real ~0.20 m swept bucket trajectory samples for honest coverage accounting, while
        checking ``cancel_check``, E-STOP, live 360-degree LiDAR / pedestrian obstacles, real-time
        resource consumption, and clearing snow/debris targets as the robot physically reaches them.
        """
        t0 = time.monotonic()
        cleared_ids: list[str] = []
        rerouted = False
        goal_xy = (float(x), float(y))
        goal_yaw = float(yaw_deg)

        with self._lock:
            if self._estop_active:
                return NavigationResult(
                    status="estop",
                    final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                    error_code="ESTOP_ACTIVE",
                    error_message="Активирован аппаратный E-STOP",
                )
            if not self._connected:
                return NavigationResult(
                    status="failed",
                    final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                    error_code="KIT_OFFLINE",
                    error_message="Isaac Sim (:8227) не подключён",
                )
            if cleaning_mode is not None:
                self._cleaning_mode = cleaning_mode.value if isinstance(cleaning_mode, CleaningMode) else str(cleaning_mode)

            self._refresh_state_from_kit_unlocked()
            waypoints = _simplify_waypoints(
                self._avoider.plan_path(
                    (self._pose.x, self._pose.y),
                    goal_xy,
                    dynamic_obstacles=self._dynamic_obstacles_unlocked(),
                )
            )
            if not waypoints:
                waypoints = [(self._pose.x, self._pose.y), goal_xy]
            self._active_path = [[round(px, 3), round(py, 3)] for px, py in waypoints]
            self._docked = False
            self._obstacle_wait_elapsed_s = 0.0
            self._rerouting = False

            cruise_v = self.get_mode_speed_mps(self._cleaning_mode)
            is_dock_goal = math.hypot(goal_xy[0] - self._dock_xy[0], goal_xy[1] - self._dock_xy[1]) <= 0.75
            should_align_final_yaw = bool(is_dock_goal if align_yaw is None else align_yaw)
            use_pass_through = bool(pass_through and (not is_dock_goal) and (not should_align_final_yaw))
            if is_dock_goal and math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) > 1.8:
                dock_cfg = self._site_cfg.get("dock_station", {})
                if "approach_x" in dock_cfg and "approach_y" in dock_cfg:
                    app_xy = (float(dock_cfg["approach_x"]), float(dock_cfg["approach_y"]))
                    if math.hypot(self._pose.x - app_xy[0], self._pose.y - app_xy[1]) > 0.65:
                        w_to_app = _simplify_waypoints(
                            self._avoider.plan_path(
                                (self._pose.x, self._pose.y),
                                app_xy,
                                dynamic_obstacles=self._dynamic_obstacles_unlocked(),
                            )
                        )
                        waypoints = list(w_to_app) + [goal_xy]
                        self._active_path = [[round(px, 3), round(py, 3)] for px, py in waypoints]

        wp_idx = 1 if len(waypoints) > 1 else 0
        reroute_count = 0
        max_reroutes = 6
        poll_sleep = max(0.005, float(self.cfg.nav_poll_interval_s))
        swept_since_cb = 0.0
        zone_rect = self._zone_rect_unlocked(zone_id)

        while wp_idx < len(waypoints):
            wx, wy = float(waypoints[wp_idx][0]), float(waypoints[wp_idx][1])
            is_final = wp_idx == len(waypoints) - 1
            wp_yaw: float | None = goal_yaw if (is_final and should_align_final_yaw) else None
            wp_pass_through = bool(use_pass_through or (pass_through and not is_final))

            with self._lock:
                if self._estop_active:
                    return NavigationResult(
                        status="estop",
                        final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                        error_code="ESTOP_ACTIVE",
                    )
                leg_speed = cruise_v
                ds_mode_init, _, _ = self._evaluate_local_deep_snow_unlocked()
                self._deep_snow_mode = ds_mode_init
                if ds_mode_init == "deep_snow_bite":
                    leg_speed = min(leg_speed, 0.25)

                # Stage 6: Optional Nav2 closed-loop direct /cmd_vel -> Kit set_robot_velocity
                nav2_cl_cmd = self._try_nav2_closed_loop_cmd_unlocked(wx, wy, goal_yaw, leg_speed)
                using_nav2_closed_loop = nav2_cl_cmd is not None
                self._nav2_closed_loop_active = using_nav2_closed_loop

                if not using_nav2_closed_loop and self._nav_engine == "ros2_nav2" and self._nav2_bridge is not None:
                    is_conn = getattr(self._nav2_bridge, "is_connected", None)
                    self._nav2_wsl_connected = bool(callable(is_conn) and is_conn())
                    if self._nav2_wsl_connected and callable(getattr(self._nav2_bridge, "compute_cmd_vel", None)):
                        try:
                            nv = self._nav2_bridge.compute_cmd_vel(
                                (self._pose.x, self._pose.y, self._pose.yaw_deg),
                                (wx, wy, goal_yaw),
                                self._last_lidar_points,
                                fallback_fn=lambda *_args, **_kw: (leg_speed, 0.0),
                            )
                            if isinstance(nv, dict) and nv.get("source") == "ros2_nav2":
                                leg_speed = min(leg_speed, max(0.15, abs(float(nv.get("vx", leg_speed)))))
                            elif isinstance(nv, (tuple, list)) and len(nv) >= 2:
                                leg_speed = min(leg_speed, max(0.15, abs(float(nv[0]))))
                        except Exception:
                            self._nav2_wsl_connected = False

                # Arm cleaning deck mode before motion; Kit hardware interlock engages auger ONLY once base moves!
                deck_req_active = self._cleaning_mode != CleaningMode.IDLE.value
                self.kit.send_command(
                    "set_cleaning_deck",
                    {
                        "mode": self._cleaning_mode,
                        "active": deck_req_active,
                        "chute_angle_deg": self._chute_angle_deg,
                        "led_color": "violet" if deck_req_active else "green",
                    },
                )
                drive_params: dict[str, Any] = {
                    "x": wx,
                    "y": wy,
                    "yaw_deg": wp_yaw,
                    "max_speed_mps": leg_speed,
                    "pos_tol_m": (
                        0.38
                        if (is_final and is_dock_goal)
                        else (0.20 if (is_final and should_align_final_yaw) else (0.18 if wp_pass_through else 0.22))
                    ),
                }
                if wp_pass_through:
                    drive_params["pass_through"] = True

                if using_nav2_closed_loop and nav2_cl_cmd is not None:
                    nav_vx, nav_wz = nav2_cl_cmd
                    self._vx = nav_vx
                    self._wz = nav_wz
                    self._feed_watchdog_unlocked(arm=(abs(nav_vx) > 1e-3 or abs(nav_wz) > 1e-3))
                    resp = self.kit.send_command("set_robot_velocity", {"vx": nav_vx, "wz": nav_wz})
                    self._sync_deck_to_kit_unlocked(force=True)
                else:
                    self._reset_watchdog_unlocked()
                    resp = self.kit.send_command("drive_to_pose", drive_params)
                if not resp.get("ok"):
                    self.stop()
                    return NavigationResult(
                        status="failed",
                        final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                        error_code="KIT_DRIVE_FAILED",
                        error_message=str(resp.get("error") or "drive_to_pose failed"),
                    )

            last_poll_t = time.monotonic()
            progress_anchor_xy = (self._pose.x, self._pose.y)
            progress_anchor_t = last_poll_t
            last_static_obs_xy: tuple[float, float] | None = None
            paused_for_obstacle = False
            replanned_this_leg = False
            active_drive_speed = leg_speed

            while True:
                if callable(cancel_check):
                    sig = cancel_check()
                    if sig == "cancelled":
                        self.stop()
                        return NavigationResult(
                            status="cancelled",
                            final_pose=self.get_telemetry().pose,
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                        )
                    if sig == "paused":
                        self.stop()
                        return NavigationResult(
                            status="paused",
                            final_pose=self.get_telemetry().pose,
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                        )

                if (time.monotonic() - t0) > float(timeout_s):
                    self.stop()
                    return NavigationResult(
                        status="unreachable",
                        final_pose=self.get_telemetry().pose,
                        duration_s=round(time.monotonic() - t0, 3),
                        rerouted=rerouted,
                        cleared_target_ids=cleared_ids,
                        error_code="NAV_TIMEOUT",
                        error_message=f"Таймаут навигации ({timeout_s:.1f} с) до ({wx:.2f}, {wy:.2f})",
                    )

                fire_cb: Callable[[str], None] | None = None
                fire_mode = self._cleaning_mode
                leg_done = False
                trigger_reroute = False
                reroute_do_reverse = False
                reroute_obs_xy: tuple[float, float] | None = None

                with self._lock:
                    if self._estop_active:
                        self._vx = 0.0
                        self._wz = 0.0
                        self._active_path = []
                        return NavigationResult(
                            status="estop",
                            final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                            error_code="ESTOP_ACTIVE",
                        )

                    prev_x, prev_y = self._pose.x, self._pose.y
                    st = self._refresh_state_from_kit_unlocked()
                    if st is None:
                        self._vx = 0.0
                        self._wz = 0.0
                        return NavigationResult(
                            status="failed",
                            final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                            error_code="KIT_DISCONNECTED",
                            error_message="Потеряна связь с Isaac Sim (:8227)",
                        )
                    if self._estop_active:
                        self._active_path = []
                        return NavigationResult(
                            status="estop",
                            final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                            error_code="ESTOP_ACTIVE",
                        )

                    now_t = time.monotonic()
                    dt_step = max(0.01, min(0.5, now_t - last_poll_t))
                    last_poll_t = now_t
                    moved_m = math.hypot(self._pose.x - prev_x, self._pose.y - prev_y)
                    dt_res = max(dt_step, min(1.5, moved_m / max(0.25, abs(self._vx), cruise_v)))

                    mods, auger_now, _, _, _ = self._compute_modules_unlocked()
                    in_wet = self._near_target_kind_unlocked("wet_snow", radius_extra=0.75)
                    ds_mode_now, local_depth_m, _ = self._evaluate_local_deep_snow_unlocked()
                    self._deep_snow_mode = ds_mode_now
                    self._update_auger_load_unlocked(
                        auger_active=auger_now,
                        in_wet_snow=in_wet,
                        local_depth_m=local_depth_m,
                    )
                    self._res.step(
                        dt_res,
                        vx=self._vx,
                        wz=self._wz,
                        cleaning_mode=self._cleaning_mode,
                        attachment_active=mods.attachment_active,
                        in_wet_snow=in_wet,
                        environment=str(self._site_cfg.get("environment", "outdoor_winter")),
                    )

                    # Auto-unload plow blade near snow_dump_zones
                    for dz in self._site_cfg.get("snow_dump_zones", []):
                        rx0, ry0, rx1, ry1 = [float(v) for v in dz["rect_m"]]
                        cx = max(rx0, min(self._pose.x, rx1))
                        cy = max(ry0, min(self._pose.y, ry1))
                        if math.hypot(self._pose.x - cx, self._pose.y - cy) <= 1.8:
                            self._res.dump_blade_snow()

                    drive_status = str(st.get("drive_status") or "")
                    active_sweeping = bool(
                        (not self._estop_active)
                        and self._cleaning_mode != CleaningMode.IDLE.value
                        and (mods.attachment_active or moved_m >= 0.02)
                    )

                    # Record real swept bucket trajectory (~0.20 m samples) during active cleaning
                    if active_sweeping and moved_m >= 0.015:
                        self._record_swept_segment_unlocked(prev_x, prev_y, self._pose.x, self._pose.y)
                        swept_since_cb += moved_m
                        if swept_since_cb >= 0.45 and self._on_swept_progress is not None:
                            swept_since_cb = 0.0
                            fire_cb = self._on_swept_progress
                            fire_mode = self._cleaning_mode

                    # Real-time target clearing as the robot physically drives over snow/trash targets
                    if active_sweeping:
                        for t in self._targets:
                            if t.get("cleared"):
                                continue
                            tkind = str(t.get("kind", ""))
                            if tkind in ("large_obstacle", "wet_hazard", "ice_patch"):
                                continue
                            if self._attachment_type == AttachmentType.SNOW_PLOW_AUGER.value and tkind not in ("dry_snow", "wet_snow"):
                                continue
                            if self._attachment_type == AttachmentType.INDOOR_VACUUM.value and tkind != "dry_trash":
                                continue
                            td = _point_to_segment_distance(
                                float(t["x"]),
                                float(t["y"]),
                                prev_x,
                                prev_y,
                                self._pose.x,
                                self._pose.y,
                            )
                            if td <= max(0.95, float(t.get("radius_m", 0.9)) + 0.35):
                                t["cleared"] = True
                                cleared_ids.append(str(t["id"]))
                                self._res.record_target_cleared(
                                    tkind,
                                    radius_m=float(t.get("radius_m", 0.9)),
                                    depth_cm=float(t.get("depth_cm", 10.0)),
                                )
                                self.kit.send_command("clear_target", {"target_id": str(t["id"])})

                    # Check wet-snow optical fouling & low resource return triggers
                    res_snap = self._res.snapshot()
                    if res_snap.sensor_occlusion_pct >= 45.0:
                        self.stop()
                        return NavigationResult(
                            status="sensor_fouled",
                            final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                            error_code="SENSOR_SNOW_FOULED",
                            error_message=f"Залепление оптики мокрым снегом ({res_snap.sensor_occlusion_pct:.1f}%)",
                        )

                    need_dock, dock_reason = self._res.needs_dock_return()
                    if need_dock and math.hypot(goal_xy[0] - self._dock_xy[0], goal_xy[1] - self._dock_xy[1]) > 1.5:
                        self.stop()
                        return NavigationResult(
                            status="resource_low",
                            final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                            duration_s=round(time.monotonic() - t0, 3),
                            rerouted=rerouted,
                            cleared_target_ids=cleared_ids,
                            error_code=dock_reason,
                            error_message=f"Требуется возврат на станцию: {dock_reason}",
                        )

                    # Waypoint arrival check (skip yaw check when wp_yaw is None)
                    dist_wp = math.hypot(wx - self._pose.x, wy - self._pose.y)
                    arrive_tol = 0.20 if wp_pass_through else 0.22
                    yaw_ok = (wp_yaw is None) or (abs(_wrap_angle_deg(wp_yaw - self._pose.yaw_deg)) <= 15.0) or (drive_status == "reached")
                    if drive_status == "reached" or (dist_wp <= arrive_tol and yaw_ok):
                        self._obstacle_wait_elapsed_s = 0.0
                        self._rerouting = False
                        leg_done = True
                    else:
                        # Social safety supervisor: crowd 1..5, chute auto-deflection, <1.4m stop, >6s zone_deferred, A* reroute
                        peds_now = self._pedestrians_snapshot_unlocked()
                        eff_obs_dist = (
                            self._obstacle_distance_m
                            if (self._obstacle_detected and self._obstacle_distance_m is not None and self._obstacle_distance_m < self._safety.stop_distance_m)
                            else None
                        )
                        prev_chute_angle = self._chute_angle_deg
                        prev_chute_override = self._chute_safety_override
                        sup = self._safety.evaluate_social(
                            robot_pose=(self._pose.x, self._pose.y, self._pose.yaw_deg),
                            pedestrians=peds_now,
                            nominal_chute_angle_deg=self._nominal_chute_angle_deg,
                            zone_rect=zone_rect,
                            crowd_block_elapsed_s=self._crowd_block_elapsed_s,
                            obstacle_distance_m=eff_obs_dist,
                            wait_elapsed_s=self._obstacle_wait_elapsed_s,
                            sensor_occlusion_pct=res_snap.sensor_occlusion_pct,
                            estop_active=self._estop_active,
                        )
                        self._chute_safety_override = bool(sup["chute_safety_override"])
                        self._chute_angle_deg = float(sup["safe_chute_angle_deg"])
                        if self._chute_safety_override and not prev_chute_override:
                            self._chute_deflection_events += 1
                        if abs(self._chute_angle_deg - prev_chute_angle) >= 2.0:
                            self._sync_deck_to_kit_unlocked(force=True)

                        if sup["action"] == "zone_deferred":
                            self.stop()
                            self._crowd_block_elapsed_s = 0.0
                            self._active_path = []
                            return NavigationResult(
                                status="zone_deferred",
                                final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                                duration_s=round(time.monotonic() - t0, 3),
                                rerouted=rerouted,
                                cleared_target_ids=cleared_ids,
                                error_code="CROWD_ZONE_DEFERRED",
                                error_message=str(sup["reason"]),
                            )

                        nearest_ped_m = sup.get("nearest_pedestrian_m")
                        ped_nearby = (nearest_ped_m is not None) and (float(nearest_ped_m) < 2.5)
                        if ped_nearby:
                            progress_anchor_xy = (self._pose.x, self._pose.y)
                            progress_anchor_t = now_t
                        elif (
                            math.hypot(self._pose.x - progress_anchor_xy[0], self._pose.y - progress_anchor_xy[1])
                            >= float(self.cfg.stuck_min_progress_m)
                        ):
                            progress_anchor_xy = (self._pose.x, self._pose.y)
                            progress_anchor_t = now_t

                        if (not ped_nearby) and self._obstacle_xy is not None:
                            last_static_obs_xy = self._obstacle_xy

                        obstacle_blocked = (sup["action"] == "stop_wait") or (drive_status == "obstacle_waiting")
                        static_wait_exceeded = (
                            (not ped_nearby)
                            and obstacle_blocked
                            and ((self._obstacle_wait_elapsed_s + dt_step) >= float(self.cfg.static_obstacle_wait_limit_s))
                        )
                        progress_stuck = (
                            (not ped_nearby)
                            and (dist_wp > arrive_tol)
                            and ((now_t - progress_anchor_t) >= float(self.cfg.stuck_window_s))
                        )
                        need_reroute = (sup["action"] == "reroute") or static_wait_exceeded or progress_stuck

                        # PRIORITY 1: Reroute (+ Reverse Escape for static obstacles) MUST precede stop_wait / obstacle_waiting!
                        if need_reroute and reroute_count < max_reroutes:
                            reroute_count += 1
                            rerouted = True
                            self._rerouting = True
                            self._obstacle_wait_elapsed_s = 0.0
                            paused_for_obstacle = False
                            trigger_reroute = True
                            reroute_do_reverse = not ped_nearby
                            reroute_obs_xy = self._obstacle_xy or last_static_obs_xy
                            if reroute_do_reverse and reroute_obs_xy is None:
                                d_est = (
                                    float(self._obstacle_distance_m)
                                    if (
                                        self._obstacle_distance_m is not None
                                        and 0.25 <= float(self._obstacle_distance_m) <= 2.5
                                    )
                                    else 1.0
                                )
                                yaw_r = math.radians(self._pose.yaw_deg)
                                reroute_obs_xy = (
                                    self._pose.x + d_est * math.cos(yaw_r),
                                    self._pose.y + d_est * math.sin(yaw_r),
                                )
                        elif obstacle_blocked:
                            if not paused_for_obstacle:
                                if ped_nearby:
                                    self._pedestrian_stop_events += 1
                                if ped_nearby or drive_status != "obstacle_waiting":
                                    self.kit.send_command("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
                                self._vx = 0.0
                                self._wz = 0.0
                                self._auger_load_pct = 0.0
                                self._reset_watchdog_unlocked()
                                self._sync_deck_to_kit_unlocked(force=True)
                                paused_for_obstacle = True
                            self._obstacle_wait_elapsed_s += dt_step
                            if int(sup.get("crowd_in_zone", 0)) >= self._safety.crowd_defer_count:
                                self._crowd_block_elapsed_s += dt_step
                        else:
                            if moved_m >= 0.025 or (not paused_for_obstacle and not self._obstacle_detected):
                                self._obstacle_wait_elapsed_s = 0.0
                            if int(sup.get("crowd_in_zone", 0)) >= self._safety.crowd_defer_count:
                                self._crowd_block_elapsed_s += dt_step
                            else:
                                self._crowd_block_elapsed_s = max(0.0, self._crowd_block_elapsed_s - dt_step * 0.5)

                            desired_speed = cruise_v
                            if sup["action"] == "slow_deflect" and sup.get("max_speed_mps") is not None:
                                desired_speed = min(desired_speed, float(sup["max_speed_mps"]))
                                self._social_slowdown_events += 1
                            if self._deep_snow_mode == "deep_snow_bite":
                                desired_speed = min(desired_speed, 0.25)

                            if self._nav_engine == "ros2_nav2" and self._is_nav2_closed_loop_enabled_unlocked():
                                cl_tick = self._try_nav2_closed_loop_cmd_unlocked(wx, wy, goal_yaw, desired_speed)
                                if cl_tick is not None:
                                    nav_vx, nav_wz = cl_tick
                                    nav_vx = math.copysign(min(abs(nav_vx), desired_speed), nav_vx)
                                    self._vx = round(nav_vx, 4)
                                    self._wz = round(nav_wz, 4)
                                    self._feed_watchdog_unlocked(arm=(abs(self._vx) > 1e-3 or abs(self._wz) > 1e-3))
                                    self.kit.send_command("set_robot_velocity", {"vx": self._vx, "wz": self._wz})
                                    self._sync_deck_to_kit_unlocked(force=False)
                                    using_nav2_closed_loop = True
                                    self._nav2_closed_loop_active = True
                                    paused_for_obstacle = False
                                else:
                                    # Automatic safe fallback to Pure Pursuit / Python A* when Nav2 goes stale or offline
                                    fell_back = using_nav2_closed_loop
                                    using_nav2_closed_loop = False
                                    self._nav2_closed_loop_active = False
                                    self._reset_watchdog_unlocked()
                                    if fell_back or paused_for_obstacle or abs(desired_speed - active_drive_speed) >= 0.12:
                                        paused_for_obstacle = False
                                        active_drive_speed = desired_speed
                                        drive_params["max_speed_mps"] = active_drive_speed
                                        self.kit.send_command("drive_to_pose", drive_params)
                            elif paused_for_obstacle or abs(desired_speed - active_drive_speed) >= 0.12:
                                paused_for_obstacle = False
                                active_drive_speed = desired_speed
                                drive_params["max_speed_mps"] = active_drive_speed
                                self.kit.send_command("drive_to_pose", drive_params)

                if trigger_reroute:
                    if reroute_do_reverse:
                        rev_status = self._execute_reverse_escape(
                            cancel_check=cancel_check,
                            timeout_deadline=t0 + float(timeout_s),
                        )
                        if rev_status == "cancelled":
                            self.stop()
                            return NavigationResult(
                                status="cancelled",
                                final_pose=self.get_telemetry().pose,
                                duration_s=round(time.monotonic() - t0, 3),
                                rerouted=rerouted,
                                cleared_target_ids=cleared_ids,
                            )
                        if rev_status == "paused":
                            self.stop()
                            return NavigationResult(
                                status="paused",
                                final_pose=self.get_telemetry().pose,
                                duration_s=round(time.monotonic() - t0, 3),
                                rerouted=rerouted,
                                cleared_target_ids=cleared_ids,
                            )
                        if rev_status == "estop":
                            return NavigationResult(
                                status="estop",
                                final_pose=self.get_telemetry().pose,
                                duration_s=round(time.monotonic() - t0, 3),
                                rerouted=rerouted,
                                cleared_target_ids=cleared_ids,
                                error_code="ESTOP_ACTIVE",
                            )
                        if rev_status == "disconnected":
                            return NavigationResult(
                                status="failed",
                                final_pose=self.get_telemetry().pose,
                                duration_s=round(time.monotonic() - t0, 3),
                                rerouted=rerouted,
                                cleared_target_ids=cleared_ids,
                                error_code="KIT_DISCONNECTED",
                                error_message="Потеряна связь с Isaac Sim (:8227)",
                            )
                    with self._lock:
                        recorded_obs = None
                        if reroute_do_reverse:
                            recorded_obs = self._remember_obstacle_unlocked(
                                reroute_obs_xy,
                                radius_m=self.cfg.remembered_obstacle_radius_m,
                                ttl_s=self.cfg.remembered_obstacle_ttl_s,
                            )
                        waypoints = self._plan_detour_waypoints_unlocked(goal_xy, recorded_obs)
                        self._active_path = [[round(px, 3), round(py, 3)] for px, py in waypoints]
                        wp_idx = 1 if len(waypoints) > 1 else 0
                        replanned_this_leg = True
                        leg_done = True

                if fire_cb is not None:
                    try:
                        fire_cb(fire_mode)
                    except Exception:
                        pass

                if leg_done:
                    break

                time.sleep(poll_sleep)

            if not replanned_this_leg:
                wp_idx += 1

        final_cb: Callable[[str], None] | None = None
        final_mode = self._cleaning_mode
        with self._lock:
            if not use_pass_through:
                self.stop()
            self._active_path = []
            self._docked = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) <= 0.65
            if self._swept_path and self._on_swept_progress is not None:
                final_cb = self._on_swept_progress
                final_mode = self._cleaning_mode
            nav_out = NavigationResult(
                status="blocked_rerouted" if rerouted else "reached",
                final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                duration_s=round(time.monotonic() - t0, 3),
                rerouted=rerouted,
                cleared_target_ids=cleared_ids,
            )

        if final_cb is not None:
            try:
                final_cb(final_mode)
            except Exception:
                pass
        return nav_out

    def stop(self) -> None:
        with self._lock:
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._auger_load_pct = 0.0
            self._nav2_closed_loop_active = False
            self._reset_watchdog_unlocked()
            if self._connected:
                self.kit.send_command("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
                self._sync_deck_to_kit_unlocked()

    def safe_stop(self) -> None:
        with self._lock:
            self._estop_active = True
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._auger_load_pct = 0.0
            self._nav2_closed_loop_active = False
            self._reset_watchdog_unlocked()
            if self._connected:
                self.kit.send_command("safe_stop")
                self._sync_deck_to_kit_unlocked()

    def clear_safe_stop(self) -> None:
        with self._lock:
            self._estop_active = False
            self._reset_watchdog_unlocked()
            if self._connected:
                self.kit.send_command("clear_safe_stop")

    def set_velocity(self, vx: float, vy: float, wz: float, duration_s: float = 0.3) -> bool:
        with self._lock:
            if self._estop_active:
                return False
            max_vx = self._resolve_kinematic_speed("max_vx_mps")
            max_wz = self._resolve_kinematic_speed("max_wz_rps")
            self._vx = max(-max_vx, min(max_vx, float(vx)))
            self._vy = max(-0.4, min(0.4, float(vy)))
            self._wz = max(-max_wz, min(max_wz, float(wz)))
            is_moving_cmd = abs(self._vx) > 1e-3 or abs(self._vy) > 1e-3 or abs(self._wz) > 1e-3
            if is_moving_cmd:
                self._feed_watchdog_unlocked(arm=True)
                self._docked = False
            else:
                self._reset_watchdog_unlocked()
            if self._connected:
                resp = self.kit.send_command("set_robot_velocity", {"vx": self._vx, "wz": self._wz})
                self._sync_deck_to_kit_unlocked()
                return bool(resp.get("ok"))
            return True

    def get_live_camera_jpeg(self, camera_role: str = "front") -> bytes | None:
        role = _validate_camera_role(camera_role)
        data = self.cam.fetch_jpeg(camera_role=role)
        live_rtx = bool(data) and bool(getattr(self.cam, "last_fetch_live_rtx", True))
        with self._lock:
            self._camera_live_rtx_by_role[role] = live_rtx
            if role == self._active_camera:
                self._camera_live_rtx = live_rtx
        return data

    def capture_frame(
        self,
        camera_role: str = "front",
        zone_id: str | None = None,
        lighting: str = "day",
    ) -> CapturedFrame:
        role = _validate_camera_role(camera_role)
        rgb = self.cam.fetch_rgb(camera_role=role)
        live_rtx = (rgb is not None) and bool(getattr(self.cam, "last_fetch_live_rtx", True))
        with self._lock:
            self._camera_live_rtx_by_role[role] = live_rtx
            if role == self._active_camera:
                self._camera_live_rtx = live_rtx
            res = self._res.snapshot()
            if rgb is None:
                base_role = "floor" if role == "floor" else "front"
                yaw_off = 90.0 if role == "left" else (-90.0 if role == "right" else 0.0)
                eff_pose = (self._pose.x, self._pose.y, _wrap_angle_deg(self._pose.yaw_deg + yaw_off))
                base_rgb = self._fallback_sim.render_frame(
                    site_id=self._site_id,
                    camera_role=base_role,
                    lighting=lighting or self._lighting,
                    sensor_occlusion_pct=res.sensor_occlusion_pct,
                    robot_pose=eff_pose,
                )
                rgb = _stylize_4cam_rgb(
                    base_rgb,
                    camera_role=role,
                    site_id=self._site_id,
                    pose=(self._pose.x, self._pose.y, self._pose.yaw_deg),
                )
            return CapturedFrame(
                image_rgb=rgb,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                timestamp_utc=_utc_now_iso(),
                source="isaac",
                camera_role=role,
                site_id=self._site_id,
                lighting=lighting or self._lighting,
                pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                zone_id=zone_id,
                sensor_occlusion_pct=res.sensor_occlusion_pct,
            )

    def dock_and_service(
        self,
        target_battery_pct: float = 85.0,
        empty_hopper: bool = True,
        deice_sensors: bool = True,
        cancel_check: Any = None,
    ) -> ServiceActionResult:
        t0 = time.monotonic()
        with self._lock:
            self.stop()
            self._cleaning_mode = CleaningMode.IDLE.value
            dock_cfg = self._site_cfg.get("dock_station", {})
            dock_yaw = float(dock_cfg.get("yaw_deg", 0.0))
            dist_dock = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1])
            connected = self._connected

        if connected and dist_dock > 0.65:
            dock_timeout_s = max(75.0, dist_dock / 0.25 + 35.0)
            nav = self.navigate_to(
                self._dock_xy[0],
                self._dock_xy[1],
                dock_yaw,
                cleaning_mode=CleaningMode.IDLE,
                timeout_s=dock_timeout_s,
                cancel_check=cancel_check,
                align_yaw=True,
            )
            if nav.status in ("cancelled", "estop"):
                snap = self._res.snapshot()
                return ServiceActionResult(
                    ok=False,
                    battery_pct=snap.battery_pct,
                    hopper_fill_pct=snap.hopper_fill_pct,
                    sensor_occlusion_pct=snap.sensor_occlusion_pct,
                    duration_s=round(time.monotonic() - t0, 3),
                    message=f"Возврат на станцию прерван ({nav.status})",
                )

        with self._lock:
            self.stop()
            self._servicing = True
            self._docked = True
            self._sync_deck_to_kit_unlocked(force=True)
            for _ in range(120):
                if callable(cancel_check) and cancel_check() == "cancelled":
                    self._servicing = False
                    self._service_stage = None
                    snap = self._res.snapshot()
                    return ServiceActionResult(
                        ok=False,
                        battery_pct=snap.battery_pct,
                        hopper_fill_pct=snap.hopper_fill_pct,
                        sensor_occlusion_pct=snap.sensor_occlusion_pct,
                        duration_s=round(time.monotonic() - t0, 3),
                        message="Обслуживание прервано оператором",
                    )
                done, stage = self._res.service_step(
                    0.6,
                    target_battery_pct=target_battery_pct,
                    empty_hopper=empty_hopper,
                    deice_sensors=deice_sensors,
                )
                self._service_stage = None if done else stage
                if done:
                    break
            self._servicing = False
            self._service_stage = None
            self._sync_deck_to_kit_unlocked(force=True)
            snap = self._res.snapshot()
            return ServiceActionResult(
                ok=True,
                battery_pct=snap.battery_pct,
                hopper_fill_pct=snap.hopper_fill_pct,
                sensor_occlusion_pct=snap.sensor_occlusion_pct,
                duration_s=round(time.monotonic() - t0, 3),
                message="Обслуживание в Isaac Sim завершено",
            )

    def inject_fault(self, fault_type: str, params: dict[str, Any] | None = None) -> None:
        p = params or {}
        with self._lock:
            if fault_type == "pedestrian_crossing" and self._connected:
                self.kit.send_command("start_pedestrian_patrol")
            elif fault_type == "wet_snow_fouling":
                self._res.set_sensor_occlusion(float(p.get("occlusion_pct", 62.0)), heater_blocked=bool(p.get("heater_blocked", False)))
            elif fault_type == "low_battery":
                self._res.set_battery_pct(float(p.get("battery_pct", 19.0)))
            elif fault_type == "hopper_full":
                self._res.set_hopper_fill_pct(float(p.get("hopper_fill_pct", 96.0)))
            elif fault_type == "spawn_target":
                self.spawn_target(
                    str(p.get("id", "dyn_1")),
                    str(p.get("kind", "large_obstacle")),
                    float(p.get("x", 0.0)),
                    float(p.get("y", 0.0)),
                    float(p.get("radius_m", 0.5)),
                )
            elif fault_type == "set_lighting":
                self.set_lighting(str(p.get("lighting", p.get("preset", "night"))))
            elif fault_type == "spawn_crowd":
                self.spawn_crowd(
                    count=int(p.get("count", 4)),
                    zone_id=p.get("zone_id", "E1"),
                    speed_mps=float(p.get("speed_mps", 0.9)),
                    hold_s=float(p.get("hold_s", 2.0)),
                    loop=bool(p.get("loop", True)),
                )
            elif fault_type == "clear_crowd":
                self.clear_crowd()
            elif fault_type == "spawn_deep_snow":
                self.spawn_deep_snow(
                    kind=str(p.get("kind", "drift")),
                    x=p.get("x"),
                    y=p.get("y"),
                    depth_m=p.get("depth_m"),
                    radius_m=p.get("radius_m"),
                    hazard_id=p.get("hazard_id"),
                )
            elif fault_type == "clear_deep_snow":
                self.clear_deep_snow(hazard_id=p.get("hazard_id"))
            elif fault_type == "estop":
                self.safe_stop()

    def clear_faults(self) -> None:
        with self._lock:
            if self._connected:
                self.kit.send_command("stop_pedestrian_patrol")
                if self._crowd_pedestrians:
                    self.kit.send_command("clear_crowd")
                if self._deep_snow_hazards:
                    self.kit.send_command("clear_deep_snow")
                self.kit.send_command("reset_snow_blanket")
            self._crowd_pedestrians = []
            self._crowd_block_elapsed_s = 0.0
            self._chute_safety_override = False
            self._chute_angle_deg = self._nominal_chute_angle_deg
            self._chute_deflection_events = 0
            self._social_slowdown_events = 0
            self._pedestrian_stop_events = 0
            self._deep_snow_hazards = []
            self._deep_snow_mode = "normal"
            self._auger_load_pct = 0.0
            self._reversing_escape = False
            self._remembered_obstacles = []
            self._res.set_drain_multiplier(1.0)
            self._res.set_sensor_occlusion(0.0, heater_blocked=False)
            self._res.set_sensor_heater(False)
