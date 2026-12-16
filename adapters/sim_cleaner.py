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
    SafetySupervisor,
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
    """HTTP JPEG camera client for Isaac Sim :8765 (/frame.jpg?camera=front|floor & /health)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, timeout_s: float = 1.2) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.last_error: str | None = None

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
        q = urllib.parse.urlencode({"camera": camera_role})
        url = f"http://{self.host}:{self.port}/frame.jpg?{q}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    return None
                data = resp.read()
                if data:
                    self.last_error = None
                    return data
                return None
        except Exception as exc:
            self.last_error = f"Camera HTTP fetch failed: {exc}"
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
        self._cleaning_mode = CleaningMode.IDLE.value
        self._chute_angle_deg = 45.0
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

        # Live 360-degree LiDAR, obstacle supervisor, and pedestrian state from Kit :8227
        self._avoider = ObstacleAvoider(self._site_cfg)
        self._safety = SafetySupervisor(
            stop_distance_m=1.2,
            wait_limit_s=self.cfg.obstacle_wait_limit_s,
            occlusion_threshold_pct=45.0,
        )
        self._last_lidar_points: list[list[float]] = []
        self._obstacle_detected: bool = False
        self._obstacle_distance_m: float | None = None
        self._obstacle_xy: tuple[float, float] | None = None
        self._obstacle_wait_elapsed_s: float = 0.0
        self._rerouting: bool = False
        self._pedestrian_running: bool = False
        self._pedestrian_xy: tuple[float, float] | None = None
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
        state = self.kit.send_command("get_state", timeout_s=min(0.8, self.cfg.timeout_s)) if kit_ok else {}
        return {
            "reachable": kit_ok,
            "kit_tcp_ok": kit_ok,
            "camera_http_ok": cam_ok,
            "host": self.cfg.host,
            "kit_port": self.cfg.kit_port,
            "camera_port": self.cfg.camera_port,
            "state": state if kit_ok else None,
            "error": None if kit_ok else (ping.get("error") or "Isaac Sim не запущен"),
        }

    def _compute_modules_unlocked(self) -> tuple[ModuleStatus, bool, bool, bool, str]:
        moving = (not self._estop_active) and (abs(self._vx) > 0.03 or abs(self._wz) > 0.05)
        interlock_ok = bool(
            moving
            and self._attachment_coupled
            and self._cleaning_mode != CleaningMode.IDLE.value
            and (not self._estop_active)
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
            if self._estop_active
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
            drive_base_ok=not self._estop_active,
            perception_analyzing=moving and not self._estop_active,
            perception_ok=not fouled,
            perception_snow_fouled=fouled,
            attachment_type=self._attachment_type,
            attachment_coupled=self._attachment_coupled,
            attachment_interlock_ok=interlock_ok,
            attachment_active=attachment_active,
        )
        return mods, auger_active, plow_down, brushes_active, led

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

    def _dynamic_obstacles_unlocked(self) -> list[dict[str, Any]]:
        dyn: list[dict[str, Any]] = []
        for t in self._targets:
            if t.get("cleared"):
                continue
            if t.get("kind") in ("large_obstacle", "wet_hazard"):
                dyn.append({"x": float(t["x"]), "y": float(t["y"]), "radius_m": float(t.get("radius_m", 0.45))})
        if self._pedestrian_xy is not None and self._pedestrian_running:
            dyn.append({"x": self._pedestrian_xy[0], "y": self._pedestrian_xy[1], "radius_m": 0.60})
        if self._obstacle_detected and self._obstacle_xy is not None:
            dyn.append({"x": self._obstacle_xy[0], "y": self._obstacle_xy[1], "radius_m": 0.55})
        return dyn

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

        ped = st.get("pedestrian")
        if isinstance(ped, dict):
            self._pedestrian_running = bool(ped.get("running", False))
            ppos = ped.get("position")
            if isinstance(ppos, (list, tuple)) and len(ppos) >= 2:
                self._pedestrian_xy = (float(ppos[0]), float(ppos[1]))
                if self._pedestrian_running:
                    ped_d = math.hypot(self._pedestrian_xy[0] - self._pose.x, self._pedestrian_xy[1] - self._pose.y)
                    if ped_d < self._safety.stop_distance_m and (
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
            self._pedestrian_running = False
            self._pedestrian_xy = None
            self._fallback_sim = DebrisSceneSimulator(site_id=site_id, seed=42)
            self._targets = [dict(t, cleared=False, flagged=False, bypassed=False) for t in cfg.get("default_targets", [])]
            att = str(cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
            self._attachment_type = att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._last_deck_signature = None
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
            if self._connected:
                self._refresh_state_from_kit_unlocked()
            mods, auger_active, plow_down, brushes_active, led = self._compute_modules_unlocked()
            res = self._res.snapshot()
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
            )

    def set_cleaning_mode(self, mode: CleaningMode | str, chute_angle_deg: float | None = None) -> bool:
        mode_s = mode.value if isinstance(mode, CleaningMode) else str(mode)
        if mode_s not in {m.value for m in CleaningMode}:
            raise ValueError(f"Unsupported cleaning mode: {mode_s!r}")
        with self._lock:
            self._cleaning_mode = mode_s
            if chute_angle_deg is not None:
                self._chute_angle_deg = max(-75.0, min(75.0, float(chute_angle_deg)))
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
        max_reroutes = 4
        poll_sleep = max(0.005, float(self.cfg.nav_poll_interval_s))
        swept_since_cb = 0.0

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
                    "max_speed_mps": cruise_v,
                    "pos_tol_m": (
                        0.38
                        if (is_final and is_dock_goal)
                        else (0.22 if (is_final and should_align_final_yaw) else (0.34 if wp_pass_through else 0.30))
                    ),
                }
                if wp_pass_through:
                    drive_params["pass_through"] = True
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
            paused_for_obstacle = False
            replanned_this_leg = False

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

                    mods, _, _, _, _ = self._compute_modules_unlocked()
                    in_wet = self._near_target_kind_unlocked("wet_snow", radius_extra=0.75)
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
                    arrive_tol = 0.34 if wp_pass_through else 0.25
                    yaw_ok = (wp_yaw is None) or (abs(_wrap_angle_deg(wp_yaw - self._pose.yaw_deg)) <= 15.0) or (drive_status == "reached")
                    if drive_status == "reached" or (dist_wp <= arrive_tol and yaw_ok):
                        self._obstacle_wait_elapsed_s = 0.0
                        self._rerouting = False
                        leg_done = True
                    else:
                        # Safety supervisor: forward LiDAR / pedestrian stop, wait, and A* reroute
                        eff_obs_dist = (
                            self._obstacle_distance_m
                            if (self._obstacle_detected and self._obstacle_distance_m is not None and self._obstacle_distance_m < self._safety.stop_distance_m)
                            else None
                        )
                        sup = self._safety.evaluate(
                            obstacle_distance_m=eff_obs_dist,
                            wait_elapsed_s=self._obstacle_wait_elapsed_s,
                            sensor_occlusion_pct=res_snap.sensor_occlusion_pct,
                            estop_active=self._estop_active,
                        )
                        if sup["action"] == "stop_wait" or drive_status == "obstacle_waiting":
                            if not paused_for_obstacle:
                                self.kit.send_command("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
                                self._vx = 0.0
                                self._wz = 0.0
                                self._sync_deck_to_kit_unlocked(force=True)
                                paused_for_obstacle = True
                            self._obstacle_wait_elapsed_s += dt_step
                        elif sup["action"] == "reroute" and reroute_count < max_reroutes:
                            reroute_count += 1
                            rerouted = True
                            self._rerouting = True
                            self._obstacle_wait_elapsed_s = 0.0
                            paused_for_obstacle = False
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
                            wp_idx = 1 if len(waypoints) > 1 else 0
                            replanned_this_leg = True
                            leg_done = True
                        else:
                            self._obstacle_wait_elapsed_s = 0.0
                            if paused_for_obstacle:
                                paused_for_obstacle = False
                                self.kit.send_command("drive_to_pose", drive_params)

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
            if self._connected:
                self.kit.send_command("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
                self._sync_deck_to_kit_unlocked()

    def safe_stop(self) -> None:
        with self._lock:
            self._estop_active = True
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            if self._connected:
                self.kit.send_command("safe_stop")
                self._sync_deck_to_kit_unlocked()

    def clear_safe_stop(self) -> None:
        with self._lock:
            self._estop_active = False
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
            self._docked = False
            if self._connected:
                resp = self.kit.send_command("set_robot_velocity", {"vx": self._vx, "wz": self._wz})
                self._sync_deck_to_kit_unlocked()
                return bool(resp.get("ok"))
            return True

    def get_live_camera_jpeg(self, camera_role: str = "front") -> bytes | None:
        return self.cam.fetch_jpeg(camera_role=camera_role)

    def capture_frame(
        self,
        camera_role: str = "front",
        zone_id: str | None = None,
        lighting: str = "day",
    ) -> CapturedFrame:
        rgb = self.cam.fetch_rgb(camera_role=camera_role)
        with self._lock:
            res = self._res.snapshot()
            if rgb is None:
                rgb = self._fallback_sim.render_frame(
                    site_id=self._site_id,
                    camera_role=camera_role,
                    lighting=lighting or self._lighting,
                    sensor_occlusion_pct=res.sensor_occlusion_pct,
                    robot_pose=(self._pose.x, self._pose.y, self._pose.yaw_deg),
                )
            return CapturedFrame(
                image_rgb=rgb,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                timestamp_utc=_utc_now_iso(),
                source="isaac",
                camera_role=camera_role,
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
            elif fault_type == "estop":
                self.safe_stop()

    def clear_faults(self) -> None:
        with self._lock:
            if self._connected:
                self.kit.send_command("stop_pedestrian_patrol")
                self.kit.send_command("reset_snow_blanket")
            self._res.set_drain_multiplier(1.0)
            self._res.set_sensor_occlusion(0.0, heater_blocked=False)
            self._res.set_sensor_heater(False)
