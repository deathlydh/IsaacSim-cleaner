"""Autonomous Mock CleanerHAL stand for CleanBot S1 (0-GPU, both street_plaza & campus_hall).

Implements:
  - Default winter snow clearing on street_plaza (snow_plow_auger) + 1-click swap to campus_hall (indoor_vacuum)
  - HARD 3-module hardware interlock:
      * DriveBase (Black): moving iff |vx| > 0.03 or |wz| > 0.05 (and not E-STOP)
      * PerceptionDeck (Red): analyzes while moving/scanning; detects wet-snow lens fouling (>= 45%)
      * CleaningAttachment (Violet): active STRICTLY iff drive_base_moving & coupled & mode != idle & not estop
  - 90-ray 360-degree LiDAR raycast against bounds, static obstacles, large_obstacle targets, and pedestrian
  - Realistic motion, target clearing, wet-snow occlusion, optical heater recovery, dock servicing, and fault injections
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import threading
import time
from typing import Any, Callable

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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _wrap_angle_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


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

    # Bottom-left HUD badge strictly outside CV ground ROI (bottom 11.5% is excluded by CV)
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


class MockCleanerAdapter(CleanerHAL):
    """Fully autonomous zero-GPU digital twin stand for CleanBot S1."""

    mode_name: str = "mock"

    def __init__(
        self,
        *,
        site_id: str = "street_plaza",
        seed: int = 42,
        step_sleep_s: float = 0.008,
        obstacle_wait_limit_s: float = 8.0,
        fast_wait_scale: float = 0.05,
        fast_sim: bool | None = None,
        watchdog_timeout_s: float = 0.5,
    ) -> None:
        self._lock = threading.RLock()
        self.seed = int(seed)
        self.step_sleep_s = max(0.0, float(step_sleep_s))
        self.obstacle_wait_limit_s = float(obstacle_wait_limit_s)
        self.fast_wait_scale = max(0.005, min(1.0, float(fast_wait_scale)))
        self.fast_sim = (self.step_sleep_s == 0.0) if fast_sim is None else bool(fast_sim)
        self.watchdog_timeout_s = max(0.05, float(watchdog_timeout_s))

        self.robot_cfg = load_robot_config()
        self._site_id = site_id
        self._site_cfg = load_site_config(site_id)
        self._attachment_type = str(self._site_cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
        self._lighting = "day"
        self._active_camera = "front"

        self._connected = True
        self._estop_active = False
        self._watchdog_armed = False
        self._watchdog_tripped = False
        self._watchdog_ok = True
        self._watchdog_last_feed_mono: float | None = None
        self._watchdog_age_ms = 0.0
        self._attachment_coupled = True
        self._scanning_active = False
        self._cleaning_mode = CleaningMode.IDLE.value
        self._nominal_chute_angle_deg = 45.0
        self._chute_angle_deg = 45.0
        self._chute_safety_override = False
        self._auger_load_pct = 0.0
        self._deep_snow_mode = "normal"
        self._nav_engine = "python_a_star"
        self._nav2_bridge: Any = None
        self._nav2_wsl_connected = False

        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0
        self._vel_until_mono: float = 0.0
        self._last_vel_tick: float = time.monotonic()
        self._manual_mode = False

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

        self._res = ResourceSimulator(
            attachment_type=self._attachment_type,
            environment=str(self._site_cfg.get("environment", "outdoor_winter")),
        )
        self._scene_sim = DebrisSceneSimulator(site_id=site_id, seed=self.seed)
        self._avoider = ObstacleAvoider(self._site_cfg)
        self._safety = SocialSafetySupervisor(
            stop_distance_m=1.2,
            wait_limit_s=self.obstacle_wait_limit_s,
            occlusion_threshold_pct=45.0,
            pedestrian_stop_distance_m=1.4,
            pedestrian_slow_distance_m=4.0,
            social_slow_speed_mps=0.45,
            crowd_defer_count=3,
            crowd_defer_wait_s=6.0,
        )

        self._targets: list[dict[str, Any]] = []
        self._active_path: list[list[float]] = []
        self._cleaned_area_m2: float = 0.0
        self._coverage_pct: float = 0.0
        self._swept_path: list[tuple[float, float]] = []
        self._on_swept_progress: Callable[[str], None] | None = None
        self._lidar_dirty: bool = True

        # Pedestrian, multi-pedestrian crowd (1..5), deep snow hazards & obstacle fault state
        self._pedestrian_active: bool = False
        self._pedestrian_xy: tuple[float, float] | None = None
        self._pedestrian_until_sim_s: float = 0.0
        self._pedestrian_persistent: bool = False
        self._crowd_pedestrians: list[dict[str, Any]] = []
        self._crowd_zone_id: str | None = None
        self._crowd_block_elapsed_s: float = 0.0
        self._crowd_sim_t: float = 0.0
        self._chute_deflection_events: int = 0
        self._social_slowdown_events: int = 0
        self._pedestrian_stop_events: int = 0
        self._deep_snow_hazards: list[dict[str, Any]] = []
        self._deep_snow_seq: int = 0
        self._obstacle_detected: bool = False
        self._obstacle_distance_m: float | None = None
        self._obstacle_xy: tuple[float, float] | None = None
        self._obstacle_wait_elapsed_s: float = 0.0
        self._rerouting: bool = False

        self._last_lidar_points: list[list[float]] = []
        self._reset_targets_from_site()
        self._update_lidar_unlocked()

    # ------------------------------------------------------------------
    # Internal helpers & HARD 3-module interlock
    # ------------------------------------------------------------------
    def _reset_targets_from_site(self) -> None:
        self._targets = []
        for t in self._site_cfg.get("default_targets", []):
            item = dict(t)
            item.setdefault("radius_m", 0.9)
            item.setdefault("depth_cm", 10.0)
            item["cleared"] = False
            item["flagged"] = False
            item["bypassed"] = False
            self._targets.append(item)

    def _compute_modules_unlocked(self) -> tuple[ModuleStatus, bool, bool, bool]:
        """Compute exact 3-module hardware status & enforce HARD motion interlock."""
        healthy = (not self._estop_active) and bool(self._watchdog_ok)
        moving = healthy and (abs(self._vx) > 0.03 or abs(self._wz) > 0.05)
        interlock_ok = bool(
            moving
            and self._attachment_coupled
            and (self._cleaning_mode != CleaningMode.IDLE.value)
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
        mods = ModuleStatus(
            drive_base_moving=moving,
            drive_base_ok=healthy,
            perception_analyzing=bool((moving or self._scanning_active) and healthy),
            perception_ok=not fouled,
            perception_snow_fouled=fouled,
            attachment_type=self._attachment_type,
            attachment_coupled=self._attachment_coupled,
            attachment_interlock_ok=interlock_ok,
            attachment_active=attachment_active,
        )
        return mods, auger_active, plow_down, brushes_active

    def _compute_led_color_unlocked(self, mods: ModuleStatus) -> str:
        if self._estop_active or (not self._watchdog_ok):
            return "red"
        if mods.perception_snow_fouled or self._obstacle_detected:
            return "amber"
        if self._servicing or self._res.snapshot().sensor_heater_active:
            return "cyan"
        if mods.attachment_active:
            return "violet"
        if mods.drive_base_moving:
            return "green"
        return "blue"

    # ------------------------------------------------------------------
    # Stage 6: 0.5 s Safety Watchdog, 4WD Wheel Slip Model, and 4 Cameras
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
            self._vel_until_mono = 0.0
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
            self._vel_until_mono = 0.0
            self._auger_load_pct = 0.0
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

        return round(max(0.0, min(45.0, slip)), 2)

    def set_active_camera(self, camera: str) -> str:
        cam = _validate_camera_role(camera)
        with self._lock:
            self._active_camera = cam
            return cam

    def get_active_camera(self) -> str:
        with self._lock:
            return self._active_camera

    def _tick_manual_velocity_unlocked(self) -> None:
        if self._vel_until_mono <= 0.0:
            return
        now = time.monotonic()
        if self._estop_active:
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._vel_until_mono = 0.0
            return
        effective_now = min(now, self._vel_until_mono)
        dt = max(0.0, effective_now - self._last_vel_tick)
        if dt > 0.0:
            self._advance_kinematics_unlocked(dt)
            self._last_vel_tick = effective_now
        if now >= self._vel_until_mono:
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._vel_until_mono = 0.0

    def _advance_kinematics_unlocked(self, dt: float) -> None:
        bounds = self._site_cfg.get("bounds_m", {})
        x_min = float(bounds.get("x_min", -20.0)) + 0.6
        x_max = float(bounds.get("x_max", 20.0)) - 0.6
        y_min = float(bounds.get("y_min", -14.0)) + 0.6
        y_max = float(bounds.get("y_max", 14.0)) - 0.6

        rad = math.radians(self._pose.yaw_deg)
        prev_x_kin, prev_y_kin = self._pose.x, self._pose.y
        nx = self._pose.x + (self._vx * math.cos(rad) - self._vy * math.sin(rad)) * dt
        ny = self._pose.y + (self._vx * math.sin(rad) + self._vy * math.cos(rad)) * dt
        nx = max(x_min, min(x_max, nx))
        ny = max(y_min, min(y_max, ny))
        self._pose.x = nx
        self._pose.y = ny
        self._pose.yaw_deg = _wrap_angle_deg(self._pose.yaw_deg + math.degrees(self._wz * dt))
        self._docked = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) <= 0.65

        mods, _, _, _ = self._compute_modules_unlocked()
        if mods.attachment_active and math.hypot(nx - prev_x_kin, ny - prev_y_kin) >= 0.02:
            self._record_swept_segment_unlocked(prev_x_kin, prev_y_kin, nx, ny)
        in_wet = self._near_target_kind_unlocked("wet_snow", radius_extra=0.65)
        self._res.step(
            dt,
            vx=self._vx,
            wz=self._wz,
            cleaning_mode=self._cleaning_mode,
            attachment_active=mods.attachment_active,
            in_wet_snow=in_wet,
            environment=str(self._site_cfg.get("environment", "outdoor_winter")),
        )
        # Auto-unload plow blade if close to any snow_dump_zone
        for dz in self._site_cfg.get("snow_dump_zones", []):
            rx0, ry0, rx1, ry1 = [float(v) for v in dz["rect_m"]]
            cx = max(rx0, min(self._pose.x, rx1))
            cy = max(ry0, min(self._pose.y, ry1))
            if math.hypot(self._pose.x - cx, self._pose.y - cy) <= 1.8:
                self._res.dump_blade_snow()
        self._lidar_dirty = True
        if not self.fast_sim or self._pedestrian_active:
            self._update_lidar_unlocked()

    def _near_target_kind_unlocked(self, kind: str, radius_extra: float = 0.5) -> bool:
        for t in self._targets:
            if t.get("cleared"):
                continue
            if t.get("kind") == kind:
                d = math.hypot(self._pose.x - float(t["x"]), self._pose.y - float(t["y"]))
                if d <= float(t.get("radius_m", 0.9)) + radius_extra:
                    return True
        return False

    def _update_lidar_unlocked(self) -> None:
        """Compute 90-ray 360-degree LiDAR scan against bounds, static obstacles, large targets, and pedestrian."""
        num_rays = 90
        max_range = 20.0
        ox, oy = self._pose.x, self._pose.y
        yaw_rad = math.radians(self._pose.yaw_deg)

        bounds = self._site_cfg.get("bounds_m", {})
        bx0 = float(bounds.get("x_min", -20.0))
        bx1 = float(bounds.get("x_max", 20.0))
        by0 = float(bounds.get("y_min", -14.0))
        by1 = float(bounds.get("y_max", 14.0))

        boxes: list[tuple[float, float, float, float]] = []
        for obs in self._site_cfg.get("static_obstacles", []):
            cx, cy = float(obs["x"]), float(obs["y"])
            hw, hh = float(obs["w"]) * 0.5, float(obs["h"]) * 0.5
            boxes.append((cx - hw, cx + hw, cy - hh, cy + hh))

        circles: list[tuple[float, float, float, str]] = []
        for t in self._targets:
            if t.get("cleared"):
                continue
            if t.get("kind") == "large_obstacle":
                circles.append((float(t["x"]), float(t["y"]), max(0.35, float(t.get("radius_m", 0.4))), "obstacle"))
        if self._crowd_pedestrians:
            for p in self._crowd_pedestrians:
                if p.get("active", True):
                    circles.append((float(p["x"]), float(p["y"]), 0.42, "pedestrian"))
        elif self._pedestrian_active and self._pedestrian_xy is not None:
            circles.append((self._pedestrian_xy[0], self._pedestrian_xy[1], 0.42, "pedestrian"))
        for h in self._deep_snow_hazards:
            if h.get("cleared"):
                continue
            if h.get("kind") == "wall" or float(h.get("depth_m", 0.0)) > 0.65:
                circles.append((float(h["x"]), float(h["y"]), max(0.55, float(h.get("radius_m", 1.35))), "deep_snow_wall"))

        points: list[list[float]] = []
        min_front_dist: float | None = None
        min_front_xy: tuple[float, float] | None = None

        for i in range(num_rays):
            rel_rad = (2.0 * math.pi * i) / num_rays
            ang = yaw_rad + rel_rad
            dx = math.cos(ang)
            dy = math.sin(ang)
            best_d = max_range

            # Intersect site perimeter walls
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

            for cx, cy, cr, _ in circles:
                d = _ray_circle_distance(ox, oy, dx, dy, cx, cy, cr)
                if d is not None and 0.08 <= d < best_d:
                    best_d = d

            best_d = max(0.25, min(max_range, best_d))
            hx = round(ox + dx * best_d, 3)
            hy = round(oy + dy * best_d, 3)
            points.append([hx, hy])

            # Check forward safety cone (±42 deg)
            rel_deg = _wrap_angle_deg(math.degrees(rel_rad))
            if abs(rel_deg) <= 42.0:
                if min_front_dist is None or best_d < min_front_dist:
                    min_front_dist = best_d
                    min_front_xy = (hx, hy)

        self._last_lidar_points = points
        self._lidar_dirty = False
        if min_front_dist is not None and min_front_dist < self._safety.stop_distance_m:
            self._obstacle_detected = True
            self._obstacle_distance_m = round(min_front_dist, 3)
            self._obstacle_xy = min_front_xy
        else:
            self._obstacle_detected = False
            self._obstacle_distance_m = round(min_front_dist, 3) if min_front_dist is not None else None
            self._obstacle_xy = None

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
        """Register optional live callback fired as the active cleaning bucket moves."""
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

    def _direct_path_clear_unlocked(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        dynamic_obstacles: list[dict[str, Any]],
    ) -> bool:
        """Fast O(K) straight-line obstacle clearance check to skip full A* on unobstructed lanes."""
        sx, sy = start_xy
        gx, gy = goal_xy
        bounds = self._site_cfg.get("bounds_m", {})
        margin = 0.45
        x_min = float(bounds.get("x_min", -20.0)) + margin
        x_max = float(bounds.get("x_max", 20.0)) - margin
        y_min = float(bounds.get("y_min", -14.0)) + margin
        y_max = float(bounds.get("y_max", 14.0)) - margin
        if not (x_min <= sx <= x_max and y_min <= sy <= y_max and x_min <= gx <= x_max and y_min <= gy <= y_max):
            return False
        infl = float(getattr(self._avoider, "inflation_m", 0.92))
        for obs in self._site_cfg.get("static_obstacles", []):
            if obs.get("passable") is True:
                continue
            ox, oy = float(obs["x"]), float(obs["y"])
            hw = float(obs.get("w", 0.6)) * 0.5 + infl
            hh = float(obs.get("h", 0.6)) * 0.5 + infl
            # Conservative circle check first, then sample segment against inflated AABB
            if _point_to_segment_distance(ox, oy, sx, sy, gx, gy) <= math.hypot(hw, hh) + 0.05:
                seg_len = math.hypot(gx - sx, gy - sy)
                n_chk = max(2, int(math.ceil(seg_len / 0.35)))
                for k in range(n_chk + 1):
                    t = k / float(n_chk)
                    px = sx + (gx - sx) * t
                    py = sy + (gy - sy) * t
                    if abs(px - ox) <= hw and abs(py - oy) <= hh:
                        return False
        for dob in dynamic_obstacles:
            ox, oy = float(dob["x"]), float(dob["y"])
            rad = float(dob.get("radius_m", 0.5)) + infl
            if _point_to_segment_distance(ox, oy, sx, sy, gx, gy) <= rad:
                return False
        return True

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
                    dyn.append({"x": float(p["x"]), "y": float(p["y"]), "radius_m": 0.55})
        elif self._pedestrian_active and self._pedestrian_xy is not None:
            dyn.append({"x": self._pedestrian_xy[0], "y": self._pedestrian_xy[1], "radius_m": 0.55})
        for h in self._deep_snow_hazards:
            if h.get("cleared"):
                continue
            if h.get("kind") == "wall" or float(h.get("depth_m", 0.0)) > 0.65:
                dyn.append({
                    "x": float(h["x"]),
                    "y": float(h["y"]),
                    "radius_m": max(0.75, float(h.get("radius_m", 1.35)) + 0.25),
                })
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
        out: list[dict[str, Any]] = []
        if self._crowd_pedestrians:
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
        if self._pedestrian_active and self._pedestrian_xy is not None:
            px, py = self._pedestrian_xy
            out.append({
                "id": "Pedestrian01",
                "x": round(px, 3),
                "y": round(py, 3),
                "yaw_deg": 0.0,
                "distance_m": round(math.hypot(px - rx, py - ry), 3),
                "active": True,
            })
        return out

    def _deep_snow_hazards_snapshot_unlocked(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for h in self._deep_snow_hazards:
            if h.get("cleared"):
                continue
            out.append({
                "id": str(h["id"]),
                "x": round(float(h["x"]), 3),
                "y": round(float(h["y"]), 3),
                "radius_m": round(float(h["radius_m"]), 3),
                "depth_m": round(float(h["depth_m"]), 3),
                "kind": str(h["kind"]),
            })
        return out

    def _step_crowd_unlocked(self, dt_s: float) -> None:
        if not self._crowd_pedestrians:
            return
        self._crowd_sim_t += max(0.0, float(dt_s))
        for p in self._crowd_pedestrians:
            if not p.get("active", True):
                continue
            wps = p.get("waypoints")
            if not wps or len(wps) < 2:
                continue
            speed = max(0.25, float(p.get("speed_mps", 0.9)))
            seg_lengths = [
                max(0.1, math.hypot(wps[(i + 1) % len(wps)][0] - wps[i][0], wps[(i + 1) % len(wps)][1] - wps[i][1]))
                for i in range(len(wps))
            ]
            total_len = sum(seg_lengths)
            if total_len <= 1e-6:
                continue
            s = (self._crowd_sim_t * speed + float(p.get("phase_m", 0.0))) % total_len
            acc = 0.0
            for i, sl in enumerate(seg_lengths):
                if s <= acc + sl + 1e-6:
                    u = max(0.0, min(1.0, (s - acc) / sl))
                    a = wps[i]
                    b = wps[(i + 1) % len(wps)]
                    p["x"] = round(a[0] + (b[0] - a[0]) * u, 3)
                    p["y"] = round(a[1] + (b[1] - a[1]) * u, 3)
                    p["yaw_deg"] = round(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), 2)
                    break
                acc += sl

    def _evaluate_local_deep_snow_unlocked(self) -> tuple[str, float, dict[str, Any] | None]:
        """Return (deep_snow_mode, local_depth_m, nearest_hazard) at/ahead of robot pose."""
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
    def set_nav_engine(self, nav_engine: str, nav2_bridge: Any = None) -> dict[str, Any]:
        eng = str(nav_engine).strip()
        if eng not in ("python_a_star", "ros2_nav2"):
            raise ValueError(f"Unsupported nav_engine {eng!r}; expected 'python_a_star' or 'ros2_nav2'")
        with self._lock:
            self._nav_engine = eng
            if nav2_bridge is not None:
                self._nav2_bridge = nav2_bridge
            connected = False
            if self._nav2_bridge is not None:
                is_conn = getattr(self._nav2_bridge, "is_connected", None)
                if callable(is_conn):
                    try:
                        connected = bool(is_conn())
                    except Exception:
                        connected = False
            self._nav2_wsl_connected = bool(connected)
            return {
                "ok": True,
                "nav_engine": self._nav_engine,
                "nav2_wsl_connected": self._nav2_wsl_connected,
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
            self._crowd_zone_id = zone_id
            self._crowd_block_elapsed_s = 0.0
            self._crowd_sim_t = 0.0
            zone_rect = self._zone_rect_unlocked(zone_id) or (-18.0, -8.0, -7.5, 3.0)
            x0, y0, x1, y1 = zone_rect
            curated_e1 = (
                [[-13.4, -6.4], [-10.2, -6.4], [-10.2, -5.0], [-13.4, -5.0]],
                [[-11.4, -4.4], [-15.2, -4.4], [-15.2, -2.4], [-11.4, -2.4]],
                [[-13.0, -2.1], [-9.2, -2.1], [-9.2, -0.4], [-13.0, -0.4]],
                [[-15.4, -0.8], [-10.4, -0.8], [-10.4, 1.1], [-15.4, 1.1]],
                [[-9.6, 1.6], [-14.8, 1.6], [-14.8, -0.1], [-9.6, -0.1]],
            )
            peds: list[dict[str, Any]] = []
            for idx in range(n):
                if self._site_id == "street_plaza" and (zone_id is None or str(zone_id) == "E1"):
                    wps = [list(pt) for pt in curated_e1[idx]]
                else:
                    frac = (idx + 0.5) / float(n + 0.5)
                    ya = y0 + 1.0 + (max(1.0, (y1 - y0) - 2.0)) * frac
                    yb = min(y1 - 0.8, ya + 1.2)
                    xa = x0 + 1.2 if idx % 2 == 0 else x1 - 1.2
                    xb = x1 - 1.2 if idx % 2 == 0 else x0 + 1.2
                    wps = [[round(xa, 3), round(ya, 3)], [round(xb, 3), round(ya, 3)], [round(xb, 3), round(yb, 3)], [round(xa, 3), round(yb, 3)]]
                peds.append({
                    "id": f"Pedestrian0{idx + 1}",
                    "x": round(float(wps[0][0]), 3),
                    "y": round(float(wps[0][1]), 3),
                    "yaw_deg": 0.0,
                    "active": True,
                    "waypoints": wps,
                    "speed_mps": round(max(0.3, float(speed_mps)) * (0.92 + 0.04 * idx), 3),
                    "hold_s": float(hold_s),
                    "loop": bool(loop),
                    "phase_m": round(idx * 1.1, 2),
                })
            self._crowd_pedestrians = peds
            self._pedestrian_active = True
            self._pedestrian_xy = (peds[0]["x"], peds[0]["y"])
            self._update_lidar_unlocked()
            snap = self._pedestrians_snapshot_unlocked()
            return {"ok": True, "crowd_count": len(snap), "pedestrians": snap}

    def clear_crowd(self) -> dict[str, Any]:
        with self._lock:
            self._crowd_pedestrians = []
            self._crowd_zone_id = None
            self._crowd_block_elapsed_s = 0.0
            self._pedestrian_active = False
            self._pedestrian_xy = None
            self._chute_safety_override = False
            self._chute_angle_deg = self._nominal_chute_angle_deg
            self._obstacle_wait_elapsed_s = 0.0
            self._update_lidar_unlocked()
            return {"ok": True, "crowd_count": 0, "pedestrians": []}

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
            self._update_lidar_unlocked()
            return {
                "ok": True,
                "hazard_id": hid,
                "kind": k,
                "x": rec["x"],
                "y": rec["y"],
                "depth_m": rec["depth_m"],
                "radius_m": rec["radius_m"],
                "hazards": self._deep_snow_hazards_snapshot_unlocked(),
            }

    def clear_deep_snow(self, hazard_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if hazard_id is None or str(hazard_id).strip() == "":
                self._deep_snow_hazards = []
            else:
                self._deep_snow_hazards = [h for h in self._deep_snow_hazards if h["id"] != str(hazard_id).strip()]
            if not self._deep_snow_hazards:
                self._deep_snow_mode = "normal"
            self._update_lidar_unlocked()
            hazards = self._deep_snow_hazards_snapshot_unlocked()
            return {"ok": True, "remaining": len(hazards), "hazards": hazards}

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
        """Tier 2 deep snow (0.30..0.65 m) Bite & Retract: 0.25 m/s turbo, +0.45 m / -0.35 m, >85% unload relief."""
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
        max_bites = 4

        while rem_depth > 0.22 and bites < max_bites:
            if callable(cancel_check) and cancel_check() in ("cancelled", "paused"):
                break
            bites += 1
            with self._lock:
                self._deep_snow_mode = "deep_snow_bite"
                self._cleaning_mode = CleaningMode.TURBO.value
                # Aim toward drift center
                dx, dy = hx - self._pose.x, hy - self._pose.y
                if math.hypot(dx, dy) > 0.05:
                    self._pose.yaw_deg = _wrap_angle_deg(math.degrees(math.atan2(dy, dx)))
                rad = math.radians(self._pose.yaw_deg)
                # 1. Bite advance 0.45 m at 0.25 m/s in turbo mode
                prev_x, prev_y = self._pose.x, self._pose.y
                self._vx = 0.25
                self._wz = 0.0
                adv = 0.45
                self._pose.x += math.cos(rad) * adv
                self._pose.y += math.sin(rad) * adv
                self._record_swept_segment_unlocked(prev_x, prev_y, self._pose.x, self._pose.y)
                # Auger load surges into >85% on deep drift (>0.40 m) -> triggers unload/reverse relief
                bite_load = min(98.0, 56.0 + rem_depth * 74.0)
                self._auger_load_pct = round(bite_load, 2)
                peak_load = max(peak_load, self._auger_load_pct)
                self._res.step(
                    adv / 0.25,
                    vx=0.25,
                    wz=0.0,
                    cleaning_mode=CleaningMode.TURBO.value,
                    attachment_active=True,
                    in_wet_snow=False,
                    environment=str(self._site_cfg.get("environment", "outdoor_winter")),
                )

                # 2. Check overload (>85%) & Retract reverse 0.35 m to collapse overhang and unload auger
                tier = classify_deep_snow(rem_depth, self._auger_load_pct)
                if tier["auger_unload_required"]:
                    unload_reliefs += 1
                self._vx = -0.25
                rev = 0.35
                self._pose.x -= math.cos(rad) * rev
                self._pose.y -= math.sin(rad) * rev
                self._auger_load_pct = round(max(18.0, self._auger_load_pct - 48.0), 2)
                rem_depth = max(0.10, round(rem_depth - 0.14, 3))
                haz["depth_m"] = rem_depth
                self._update_lidar_unlocked()
            if self.step_sleep_s > 0.0:
                time.sleep(self.step_sleep_s)

        with self._lock:
            self._vx = 0.0
            self._wz = 0.0
            self._auger_load_pct = 0.0
            cleared = rem_depth <= 0.22
            if cleared:
                haz["cleared"] = True
                haz["handled"] = True
                self._res.record_target_cleared("dry_snow", radius_m=float(haz["radius_m"]), depth_cm=50.0)
            self._deep_snow_mode = "normal"
            self._update_lidar_unlocked()
            return {
                "ok": True,
                "hazard_id": hazard_id,
                "bites": bites,
                "unload_reliefs": unload_reliefs,
                "peak_auger_load_pct": round(peak_load, 2),
                "remaining_depth_m": rem_depth,
                "cleared": cleared,
            }

    # ------------------------------------------------------------------
    # CleanerHAL interface implementation
    # ------------------------------------------------------------------
    def connect(self) -> bool:
        with self._lock:
            self._connected = True
            return True

    def disconnect(self) -> None:
        with self._lock:
            self.stop()
            self._connected = False

    def set_site(self, site_id: str) -> bool:
        with self._lock:
            cfg = load_site_config(site_id)
            self._site_id = site_id
            self._site_cfg = cfg
            self._avoider = ObstacleAvoider(cfg)
            self._scene_sim = DebrisSceneSimulator(site_id=site_id, seed=self.seed)

            spawn = cfg.get("robot_spawn", {})
            self._pose = RobotPose(
                x=float(spawn.get("x", 0.0)),
                y=float(spawn.get("y", 0.0)),
                yaw_deg=float(spawn.get("yaw_deg", 0.0)),
            )
            dock = cfg.get("dock_station", {})
            self._dock_xy = (float(dock.get("x", self._pose.x)), float(dock.get("y", self._pose.y)))
            self._docked = True
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._vel_until_mono = 0.0
            self._reset_watchdog_unlocked()
            self._active_path = []
            self._swept_path.clear()
            self._cleaned_area_m2 = 0.0
            self._coverage_pct = 0.0
            self._pedestrian_active = False
            self._pedestrian_xy = None
            self._crowd_pedestrians = []
            self._crowd_zone_id = None
            self._crowd_block_elapsed_s = 0.0
            self._chute_safety_override = False
            self._auger_load_pct = 0.0
            self._deep_snow_mode = "normal"
            self._deep_snow_hazards = []
            self._obstacle_wait_elapsed_s = 0.0
            self._rerouting = False

            matching_att = str(cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
            self._attachment_type = matching_att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._res.reset(
                battery_pct=96.0,
                attachment_type=matching_att,
                environment=str(cfg.get("environment", "outdoor_winter")),
            )
            self._reset_targets_from_site()
            self._update_lidar_unlocked()
            return True

    def set_attachment(self, attachment_type: AttachmentType | str) -> bool:
        att = attachment_type.value if isinstance(attachment_type, AttachmentType) else str(attachment_type)
        if att not in (AttachmentType.SNOW_PLOW_AUGER.value, AttachmentType.INDOOR_VACUUM.value):
            raise ValueError(f"Unsupported attachment_type: {att!r}")
        with self._lock:
            self._attachment_type = att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._res.configure_for_attachment(att, environment=str(self._site_cfg.get("environment", "outdoor_winter")))
            return True

    def set_lighting(self, preset: str) -> bool:
        if preset not in ("day", "dusk", "night"):
            raise ValueError(f"Invalid lighting preset: {preset!r}")
        with self._lock:
            self._lighting = preset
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

    def mark_target_status(self, target_id: str, *, cleared: bool | None = None, flagged: bool | None = None, bypassed: bool | None = None) -> None:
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

    def set_coverage_progress(self, cleaned_area_m2: float, coverage_pct: float) -> None:
        with self._lock:
            self._cleaned_area_m2 = round(float(cleaned_area_m2), 2)
            self._coverage_pct = round(float(coverage_pct), 2)

    def reset_site_state(self) -> None:
        with self._lock:
            self.clear_faults()
            self.clear_safe_stop()
            self.set_site(self._site_id)
            self._lighting = "day"

    def get_telemetry(self) -> CleanerTelemetry:
        with self._lock:
            self._check_watchdog_unlocked()
            self._tick_manual_velocity_unlocked()
            if self._lidar_dirty or not self._last_lidar_points:
                self._update_lidar_unlocked()
            mods, auger_active, plow_down, brushes_active = self._compute_modules_unlocked()
            res = self._res.snapshot()
            led = self._compute_led_color_unlocked(mods)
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
                localization_ok=True,
                localization_cov=0.02,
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
                obstacle_wait_limit_s=self.obstacle_wait_limit_s,
                rerouting=self._rerouting,
                manual_mode=self._manual_mode,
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
            return True

    def activate_sensor_heater(self, enabled: bool = True) -> bool:
        with self._lock:
            return self._res.set_sensor_heater(enabled)

    def run_heater_step(self, dt_s: float = 0.5) -> float:
        """Advance optical heater de-icing while base is stationary (interlock stays disengaged)."""
        with self._lock:
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._res.step(
                dt_s,
                vx=0.0,
                wz=0.0,
                cleaning_mode=CleaningMode.IDLE.value,
                attachment_active=False,
                in_wet_snow=False,
                environment=str(self._site_cfg.get("environment", "outdoor_winter")),
            )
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
        t0 = time.monotonic()
        cleared_ids: list[str] = []
        rerouted = False

        with self._lock:
            if self._estop_active:
                return NavigationResult(
                    status="estop",
                    final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                    error_code="ESTOP_ACTIVE",
                    error_message="Активирован аппаратный E-STOP",
                )
            self._manual_mode = False
            self._vel_until_mono = 0.0
            self._reset_watchdog_unlocked()
            if cleaning_mode is not None:
                self.set_cleaning_mode(cleaning_mode)
            start_xy = (self._pose.x, self._pose.y)
            goal_xy = (float(x), float(y))
            dyn_obs = self._dynamic_obstacles_unlocked()
            if self._direct_path_clear_unlocked(start_xy, goal_xy, dyn_obs):
                waypoints = [start_xy, goal_xy]
            else:
                waypoints = _simplify_waypoints(
                    self._avoider.plan_path(start_xy, goal_xy, dynamic_obstacles=dyn_obs)
                )
            if not waypoints:
                waypoints = [start_xy, goal_xy]
            self._active_path = [[round(px, 3), round(py, 3)] for px, py in waypoints]

        kin = self.robot_cfg.get("modules", {}).get("drive_base", {}).get("kinematics", {})
        mode_s = self._cleaning_mode
        if mode_s == CleaningMode.SNOW_PLOW.value:
            cruise_v = float(kin.get("snow_plow_vx_mps", 0.45))
        elif mode_s in (CleaningMode.SNOW_BLOWER.value, CleaningMode.TURBO.value):
            cruise_v = float(kin.get("snow_blower_vx_mps", 0.35))
        elif mode_s in (CleaningMode.VACUUM_ECO.value, CleaningMode.VACUUM_TURBO.value):
            cruise_v = float(kin.get("vacuum_vx_mps", 0.55))
        else:
            cruise_v = float(kin.get("transit_vx_mps", 0.85))

        dt_sim = 0.35
        wp_idx = 1 if len(waypoints) > 1 else 0
        steps = 0
        max_steps = max(40, int(timeout_s / 0.15))
        swept_since_cb = 0.0

        while wp_idx < len(waypoints) and steps < max_steps:
            steps += 1
            if callable(cancel_check):
                sig = cancel_check()
                if sig == "cancelled":
                    self.stop()
                    return NavigationResult(
                        status="cancelled",
                        final_pose=self.get_telemetry().pose,
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                    )
                if sig == "paused":
                    self.stop()
                    return NavigationResult(
                        status="paused",
                        final_pose=self.get_telemetry().pose,
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                    )

            fire_cb: Callable[[str], None] | None = None
            fire_mode = self._cleaning_mode
            with self._lock:
                if self._estop_active:
                    self._vx = 0.0
                    self._wz = 0.0
                    self._active_path = []
                    return NavigationResult(
                        status="estop",
                        final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                        error_code="ESTOP_ACTIVE",
                        error_message="Аварийная остановка E-STOP",
                    )

                # Resource & sensor fouling checks
                res_snap = self._res.snapshot()
                if res_snap.sensor_occlusion_pct >= 45.0:
                    self._vx = 0.0
                    self._wz = 0.0
                    return NavigationResult(
                        status="sensor_fouled",
                        final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                        error_code="SENSOR_SNOW_FOULED",
                        error_message=f"Залепление оптики мокрым снегом ({res_snap.sensor_occlusion_pct:.1f}%)",
                    )

                need_dock, dock_reason = self._res.needs_dock_return()
                if need_dock and (math.hypot(goal_xy[0] - self._dock_xy[0], goal_xy[1] - self._dock_xy[1]) > 1.5):
                    self._vx = 0.0
                    self._wz = 0.0
                    return NavigationResult(
                        status="resource_low",
                        final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                        duration_s=round(time.monotonic() - t0, 3),
                        cleared_target_ids=cleared_ids,
                        error_code=dock_reason,
                        error_message=f"Требуется возврат на станцию: {dock_reason}",
                    )

                # Step animated crowd (if active) and update heading toward current waypoint
                if self._crowd_pedestrians:
                    self._step_crowd_unlocked(dt_sim)
                tx, ty = waypoints[wp_idx]
                dx = tx - self._pose.x
                dy = ty - self._pose.y
                dist = math.hypot(dx, dy)
                if dist > 1e-4:
                    self._pose.yaw_deg = _wrap_angle_deg(math.degrees(math.atan2(dy, dx)))
                if self._pedestrian_active or self._crowd_pedestrians or not self.fast_sim:
                    self._update_lidar_unlocked()
                else:
                    self._lidar_dirty = True

                # Social safety supervisor evaluation (crowd 1..5, chute auto-deflection, <1.4m stop, >6s zone_deferred)
                peds_now = self._pedestrians_snapshot_unlocked()
                zone_rect = self._zone_rect_unlocked(zone_id)
                nearest_ped_d: float | None = None
                nearest_ped_xy: tuple[float, float] | None = None
                for p_item in peds_now:
                    if not p_item.get("active", True):
                        continue
                    pd = p_item.get("distance_m")
                    if pd is not None and (nearest_ped_d is None or float(pd) < nearest_ped_d):
                        nearest_ped_d = float(pd)
                        nearest_ped_xy = (float(p_item["x"]), float(p_item["y"]))
                if nearest_ped_d is not None and nearest_ped_d < self._safety.pedestrian_stop_distance_m:
                    self._obstacle_detected = True
                    self._obstacle_distance_m = round(nearest_ped_d, 3)
                    self._obstacle_xy = nearest_ped_xy

                eff_dist = nearest_ped_d if (nearest_ped_d is not None and nearest_ped_d < self._safety.stop_distance_m) else None
                prev_chute_override = self._chute_safety_override
                sup = self._safety.evaluate_social(
                    robot_pose=(self._pose.x, self._pose.y, self._pose.yaw_deg),
                    pedestrians=peds_now,
                    nominal_chute_angle_deg=self._nominal_chute_angle_deg,
                    zone_rect=zone_rect,
                    crowd_block_elapsed_s=self._crowd_block_elapsed_s,
                    obstacle_distance_m=eff_dist,
                    wait_elapsed_s=self._obstacle_wait_elapsed_s,
                    sensor_occlusion_pct=res_snap.sensor_occlusion_pct,
                    estop_active=self._estop_active,
                )
                self._chute_safety_override = bool(sup["chute_safety_override"])
                self._chute_angle_deg = float(sup["safe_chute_angle_deg"])
                if self._chute_safety_override and not prev_chute_override:
                    self._chute_deflection_events += 1

                if sup["action"] == "zone_deferred":
                    self._vx = 0.0
                    self._wz = 0.0
                    self._auger_load_pct = 0.0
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

                if sup["action"] == "stop_wait":
                    # HARD INTERLOCK: base stops -> attachment & auger immediately disengage
                    if abs(self._vx) > 0.03 or self._obstacle_wait_elapsed_s <= 0.01:
                        self._pedestrian_stop_events += 1
                    self._vx = 0.0
                    self._wz = 0.0
                    self._auger_load_pct = 0.0
                    self._obstacle_wait_elapsed_s += 1.0
                    if int(sup.get("crowd_in_zone", 0)) >= self._safety.crowd_defer_count:
                        self._crowd_block_elapsed_s += 1.5
                    if (
                        (not self._crowd_pedestrians)
                        and (not self._pedestrian_persistent)
                        and self._pedestrian_until_sim_s > 0
                        and self._obstacle_wait_elapsed_s >= self._pedestrian_until_sim_s
                    ):
                        self._pedestrian_active = False
                        self._pedestrian_xy = None
                        self._obstacle_wait_elapsed_s = 0.0
                        self._obstacle_detected = False
                    sleep_now = max(0.0, self.step_sleep_s * 2.0)
                elif sup["action"] == "reroute":
                    self._rerouting = True
                    rerouted = True
                    self._obstacle_wait_elapsed_s = 0.0
                    self._auger_load_pct = 0.0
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
                    # Clear temporary single pedestrian after reroute begins if it was blocking the path
                    if not self._crowd_pedestrians:
                        if self._pedestrian_xy is not None and math.hypot(self._pedestrian_xy[0] - goal_xy[0], self._pedestrian_xy[1] - goal_xy[1]) < 1.2:
                            self._pedestrian_active = False
                            self._pedestrian_xy = None
                        else:
                            perp_rad = math.radians(self._pose.yaw_deg + 90.0)
                            self._pose.x += math.cos(perp_rad) * 1.15
                            self._pose.y += math.sin(perp_rad) * 1.15
                            self._pedestrian_active = False
                            self._pedestrian_xy = None
                    wp_idx = 1 if len(waypoints) > 1 else 0
                    sleep_now = self.step_sleep_s
                else:
                    self._obstacle_wait_elapsed_s = 0.0
                    self._rerouting = False
                    eff_cruise_v = cruise_v
                    if sup["action"] == "slow_deflect" and sup.get("max_speed_mps") is not None:
                        eff_cruise_v = min(eff_cruise_v, float(sup["max_speed_mps"]))
                        self._social_slowdown_events += 1
                        if int(sup.get("crowd_in_zone", 0)) >= self._safety.crowd_defer_count:
                            self._crowd_block_elapsed_s += 0.45
                    elif int(sup.get("crowd_in_zone", 0)) >= self._safety.crowd_defer_count:
                        # Crowd present in zone, keep accumulated timer from decaying rapidly
                        self._crowd_block_elapsed_s = max(0.0, self._crowd_block_elapsed_s)
                    else:
                        self._crowd_block_elapsed_s = max(0.0, self._crowd_block_elapsed_s - 0.5)

                    # Deep snow 3-tier speed & mode check
                    ds_mode, local_depth_m, _ds_haz = self._evaluate_local_deep_snow_unlocked()
                    self._deep_snow_mode = ds_mode
                    if ds_mode == "deep_snow_bite":
                        eff_cruise_v = min(eff_cruise_v, 0.25)

                    # Optional ROS 2 Nav2 bridge velocity consultation (graceful fallback to Python A*)
                    nav2_wz = 0.0
                    if self._nav_engine == "ros2_nav2" and self._nav2_bridge is not None:
                        is_conn = getattr(self._nav2_bridge, "is_connected", None)
                        self._nav2_wsl_connected = bool(callable(is_conn) and is_conn())
                        if self._nav2_wsl_connected and callable(getattr(self._nav2_bridge, "compute_cmd_vel", None)):
                            try:
                                nv = self._nav2_bridge.compute_cmd_vel(
                                    (self._pose.x, self._pose.y, self._pose.yaw_deg),
                                    (tx, ty, yaw_deg),
                                    self._last_lidar_points,
                                    fallback_fn=lambda *_args, **_kw: (eff_cruise_v, 0.0),
                                )
                                if isinstance(nv, dict) and nv.get("source") == "ros2_nav2":
                                    eff_cruise_v = min(eff_cruise_v, max(0.15, abs(float(nv.get("vx", eff_cruise_v)))))
                                    nav2_wz = float(nv.get("wz", 0.0))
                                elif isinstance(nv, (tuple, list)) and len(nv) >= 2:
                                    eff_cruise_v = min(eff_cruise_v, max(0.15, abs(float(nv[0]))))
                                    nav2_wz = float(nv[1])
                            except Exception:
                                self._nav2_wsl_connected = False

                    prev_x, prev_y = self._pose.x, self._pose.y
                    if self.fast_sim and not self._pedestrian_active and not self._crowd_pedestrians and ds_mode == "normal":
                        max_step_m = max(2.2, eff_cruise_v * 1.8)
                        step_dist = min(dist, max_step_m)
                        dt_res = max(0.05, step_dist / max(0.35, eff_cruise_v * 2.8))
                    else:
                        step_dist = min(dist, eff_cruise_v * dt_sim * 2.8)
                        dt_res = dt_sim
                    self._vx = eff_cruise_v
                    self._wz = nav2_wz
                    if dist <= step_dist + 0.12:
                        self._pose.x = tx
                        self._pose.y = ty
                        wp_idx += 1
                    elif dist > 1e-4:
                        self._pose.x += (dx / dist) * step_dist
                        self._pose.y += (dy / dist) * step_dist
                    moved_m = math.hypot(self._pose.x - prev_x, self._pose.y - prev_y)
                    self._docked = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) <= 0.65

                    mods, auger_now, _, _ = self._compute_modules_unlocked()
                    in_wet = self._near_target_kind_unlocked("wet_snow", radius_extra=0.75)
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

                    # Record real swept bucket trajectory (~0.20 m samples) ONLY when attachment is active
                    if mods.attachment_active:
                        if moved_m >= 0.01:
                            self._record_swept_segment_unlocked(prev_x, prev_y, self._pose.x, self._pose.y)
                            swept_since_cb += moved_m
                            if swept_since_cb >= 0.45 and self._on_swept_progress is not None:
                                swept_since_cb = 0.0
                                fire_cb = self._on_swept_progress
                                fire_mode = self._cleaning_mode

                        # Clear non-avoid targets within attachment clearing swath along traversed segment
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

                    if not self.fast_sim or self._pedestrian_active or self._crowd_pedestrians:
                        self._update_lidar_unlocked()
                    else:
                        self._lidar_dirty = True
                    sleep_now = self.step_sleep_s

            if fire_cb is not None:
                try:
                    fire_cb(fire_mode)
                except Exception:
                    pass

            if sleep_now > 0.0:
                time.sleep(sleep_now)

        final_cb: Callable[[str], None] | None = None
        final_mode = self._cleaning_mode
        with self._lock:
            if not pass_through:
                self._pose.yaw_deg = _wrap_angle_deg(yaw_deg)
                self._vx = 0.0
                self._vy = 0.0
                self._wz = 0.0
            self._rerouting = False
            self._active_path = []
            self._docked = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) <= 0.65
            self._update_lidar_unlocked()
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
            self._vel_until_mono = 0.0
            self._reset_watchdog_unlocked()
            self._active_path = []

    def safe_stop(self) -> None:
        with self._lock:
            self._estop_active = True
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._auger_load_pct = 0.0
            self._vel_until_mono = 0.0
            self._reset_watchdog_unlocked()
            self._active_path = []

    def clear_safe_stop(self) -> None:
        with self._lock:
            self._estop_active = False
            self._reset_watchdog_unlocked()

    def set_velocity(self, vx: float, vy: float, wz: float, duration_s: float = 0.3) -> bool:
        with self._lock:
            if self._estop_active:
                return False
            kin = self.robot_cfg.get("modules", {}).get("drive_base", {}).get("kinematics", {})
            max_vx = float(kin.get("max_vx_mps", 0.95))
            max_wz = float(kin.get("max_wz_rps", 1.15))
            self._vx = max(-max_vx, min(max_vx, float(vx)))
            self._vy = max(-0.4, min(0.4, float(vy)))
            self._wz = max(-max_wz, min(max_wz, float(wz)))
            is_moving_cmd = abs(self._vx) > 1e-3 or abs(self._vy) > 1e-3 or abs(self._wz) > 1e-3
            self._manual_mode = is_moving_cmd
            now = time.monotonic()
            if is_moving_cmd:
                self._feed_watchdog_unlocked(now_monotonic=now, arm=True)
                dur = max(0.05, min(5.0, float(duration_s)))
                self._vel_until_mono = now + dur
                self._last_vel_tick = now
                # Immediate micro-step so pose updates right away while velocity remains active until deadline
                self._advance_kinematics_unlocked(min(0.05, dur))
            else:
                self._vel_until_mono = 0.0
                self._reset_watchdog_unlocked()
            return True

    def capture_frame(
        self,
        camera_role: str = "front",
        zone_id: str | None = None,
        lighting: str | None = None,
        *,
        override_targets: list[dict[str, Any]] | None = None,
        cleaned: bool = False,
    ) -> CapturedFrame:
        role = _validate_camera_role(camera_role)
        with self._lock:
            self._scanning_active = True
            eff_light = lighting or self._lighting
            res = self._res.snapshot()
            if override_targets is not None:
                visible_targets = override_targets
            else:
                # Pick closest active targets within 6 m of robot
                visible_targets = [
                    dict(t)
                    for t in self._targets
                    if (not t.get("cleared"))
                    and math.hypot(float(t["x"]) - self._pose.x, float(t["y"]) - self._pose.y) <= 6.5
                ]
                visible_targets.sort(
                    key=lambda t: math.hypot(float(t["x"]) - self._pose.x, float(t["y"]) - self._pose.y)
                )
            base_role = "floor" if role == "floor" else "front"
            yaw_off = 90.0 if role == "left" else (-90.0 if role == "right" else 0.0)
            eff_pose = (self._pose.x, self._pose.y, _wrap_angle_deg(self._pose.yaw_deg + yaw_off))
            base_rgb = self._scene_sim.render_frame(
                site_id=self._site_id,
                camera_role=base_role,
                lighting=eff_light,
                targets=visible_targets[:3],
                cleaned=cleaned,
                sensor_occlusion_pct=res.sensor_occlusion_pct,
                robot_pose=eff_pose,
                pedestrian_visible=bool(self._pedestrian_active),
            )
            rgb = _stylize_4cam_rgb(
                base_rgb,
                camera_role=role,
                site_id=self._site_id,
                pose=(self._pose.x, self._pose.y, self._pose.yaw_deg),
            )
            self._scanning_active = False
            return CapturedFrame(
                image_rgb=rgb,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                timestamp_utc=_utc_now_iso(),
                source="mock_sim",
                camera_role=role,
                site_id=self._site_id,
                lighting=eff_light,
                pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                zone_id=zone_id,
                sensor_occlusion_pct=res.sensor_occlusion_pct,
            )

    def get_live_camera_rgb(self, camera_role: str = "front") -> np.ndarray:
        role = _validate_camera_role(camera_role)
        return self.capture_frame(camera_role=role, lighting=self._lighting).image_rgb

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
            self._pose.x, self._pose.y = self._dock_xy
            dock_cfg = self._site_cfg.get("dock_station", {})
            self._pose.yaw_deg = float(dock_cfg.get("yaw_deg", 0.0))
            self._docked = True
            self._servicing = True
            self._service_stage = "docking"

        for _ in range(160):
            if callable(cancel_check) and cancel_check() == "cancelled":
                with self._lock:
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
            with self._lock:
                done, stage = self._res.service_step(
                    0.6,
                    target_battery_pct=target_battery_pct,
                    empty_hopper=empty_hopper,
                    deice_sensors=deice_sensors,
                )
                self._service_stage = None if done else stage
                if done:
                    self._servicing = False
                    snap = self._res.snapshot()
                    break
            if self.step_sleep_s > 0.0:
                time.sleep(self.step_sleep_s)

        with self._lock:
            self._servicing = False
            self._service_stage = None
            snap = self._res.snapshot()
            self._update_lidar_unlocked()
            return ServiceActionResult(
                ok=True,
                battery_pct=snap.battery_pct,
                hopper_fill_pct=snap.hopper_fill_pct,
                sensor_occlusion_pct=snap.sensor_occlusion_pct,
                duration_s=round(time.monotonic() - t0, 3),
                message="Станция завершила зарядку и обслуживание",
            )

    # ------------------------------------------------------------------
    # Simulation Fault Injection Hook
    # ------------------------------------------------------------------
    def inject_fault(self, fault_type: str, params: dict[str, Any] | None = None) -> None:
        p = params or {}
        with self._lock:
            if fault_type == "pedestrian_crossing":
                dist = float(p.get("distance_m", 0.85))
                if "x" in p and "y" in p:
                    self._pedestrian_xy = (float(p["x"]), float(p["y"]))
                else:
                    rad = math.radians(self._pose.yaw_deg)
                    self._pedestrian_xy = (
                        round(self._pose.x + math.cos(rad) * dist, 3),
                        round(self._pose.y + math.sin(rad) * dist, 3),
                    )
                self._pedestrian_active = True
                self._pedestrian_persistent = bool(p.get("persistent", True))
                self._pedestrian_until_sim_s = float(p.get("hold_s", 10.0))
                self._obstacle_wait_elapsed_s = 0.0
                self._update_lidar_unlocked()
            elif fault_type == "wet_snow_fouling":
                pct = float(p.get("occlusion_pct", 62.0))
                heater_blocked = bool(p.get("heater_blocked", False))
                self._res.set_sensor_occlusion(pct, heater_blocked=heater_blocked)
            elif fault_type == "low_battery":
                if "battery_pct" in p:
                    self._res.set_battery_pct(float(p["battery_pct"]))
                if "drain_multiplier" in p:
                    self._res.set_drain_multiplier(float(p["drain_multiplier"]))
                elif "battery_pct" not in p:
                    self._res.set_battery_pct(19.0)
            elif fault_type == "hopper_full":
                pct = float(p.get("hopper_fill_pct", 96.0))
                self._res.set_hopper_fill_pct(pct)
            elif fault_type == "spawn_target":
                tid = str(p.get("id", f"dyn_{len(self._targets) + 1}"))
                self._targets = [t for t in self._targets if t.get("id") != tid]
                self._targets.append({
                    "id": tid,
                    "zone_id": str(p.get("zone_id", self._site_cfg["zones"][0]["id"])),
                    "kind": str(p.get("kind", "large_obstacle")),
                    "label": str(p.get("label", "Динамический объект")),
                    "x": float(p.get("x", self._pose.x + 1.5)),
                    "y": float(p.get("y", self._pose.y)),
                    "radius_m": float(p.get("radius_m", 0.5)),
                    "depth_cm": float(p.get("depth_cm", 10.0)),
                    "cleared": False,
                    "flagged": False,
                    "bypassed": False,
                })
                self._update_lidar_unlocked()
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
            elif fault_type == "set_lighting":
                self.set_lighting(str(p.get("lighting", p.get("preset", "night"))))
            elif fault_type == "estop":
                self.safe_stop()
            else:
                raise ValueError(f"Unknown mock fault_type: {fault_type!r}")

    def clear_faults(self) -> None:
        with self._lock:
            self._pedestrian_active = False
            self._pedestrian_xy = None
            self._pedestrian_persistent = False
            self._crowd_pedestrians = []
            self._crowd_zone_id = None
            self._crowd_block_elapsed_s = 0.0
            self._chute_safety_override = False
            self._chute_angle_deg = self._nominal_chute_angle_deg
            self._chute_deflection_events = 0
            self._social_slowdown_events = 0
            self._pedestrian_stop_events = 0
            self._auger_load_pct = 0.0
            self._deep_snow_mode = "normal"
            self._deep_snow_hazards = []
            self._obstacle_wait_elapsed_s = 0.0
            self._rerouting = False
            self._res.set_drain_multiplier(1.0)
            self._res.set_sensor_occlusion(0.0, heater_blocked=False)
            self._res.set_sensor_heater(False)
            self._update_lidar_unlocked()
