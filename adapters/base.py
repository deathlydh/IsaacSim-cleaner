"""Shared CleanerHAL protocol for Sim-to-Real parity across Mock, Isaac Sim, and Real CleanBot S1.

Implements the 3-module swappable hardware architecture (docs/concept_sketch.jpg):
  1. DriveBase (black 4WD rover chassis)        -> locomotion only (cmd_vel, odom, battery, E-STOP)
  2. PerceptionDeck (top red sensor/ECU rack)   -> analyzes environment while base moves + monitors
                                                   wet-snow sensor occlusion & optical heater
  3. CleaningAttachment (front violet L-unit)   -> quick-swap front implement with strict motion interlock:
       - snow_plow_auger (priority #1, street winter): plow blade / rotary auger + discharge chute (NO vacuum)
       - indoor_vacuum   (module #2, campus indoor):   side brushes + dry vacuum + debris hopper
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


VALID_CAMERAS: tuple[str, ...] = ("front", "left", "right", "floor")


class AttachmentType(str, Enum):
    SNOW_PLOW_AUGER = "snow_plow_auger"  # Priority #1: Outdoor winter snow plow + rotary auger blower
    INDOOR_VACUUM = "indoor_vacuum"      # Module #2: Indoor campus brushes + vacuum + hopper


class CleaningMode(str, Enum):
    IDLE = "idle"                  # attachment disengaged (transit / docked)
    SNOW_PLOW = "snow_plow"        # blade down, pushes snow to edge / dump zone
    SNOW_BLOWER = "snow_blower"    # rotary auger spinning, throws snow via discharge chute
    VACUUM_ECO = "vacuum_eco"      # indoor campus dry sweeping + vacuum
    VACUUM_TURBO = "vacuum_turbo"  # indoor campus heavy debris turbo pass
    TURBO = "turbo"                # high-power snow blower or vacuum pass for heavy buildup


@dataclass
class RobotPose:
    x: float
    y: float
    yaw_deg: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "yaw_deg": round(self.yaw_deg, 2),
        }


@dataclass
class ResourceState:
    battery_pct: float = 96.0
    voltage_v: float = 51.2
    remaining_min: float = 82.0
    charging: bool = False
    # Outdoor snow metrics (snow_plow_auger)
    snow_cleared_m3: float = 0.0
    snow_pushed_kg: float = 0.0
    blade_snow_load_pct: float = 0.0
    # Sensor winter health (wet snow sticking to camera/LiDAR)
    sensor_occlusion_pct: float = 0.0
    sensor_heater_active: bool = False
    # Indoor vacuum metrics (indoor_vacuum)
    hopper_fill_pct: float = 0.0
    hopper_collected_kg: float = 0.0
    uses_hopper: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "battery_pct": round(self.battery_pct, 2),
            "voltage_v": round(self.voltage_v, 2),
            "remaining_min": round(self.remaining_min, 1),
            "charging": bool(self.charging),
            "snow_cleared_m3": round(self.snow_cleared_m3, 3),
            "snow_pushed_kg": round(self.snow_pushed_kg, 2),
            "blade_snow_load_pct": round(self.blade_snow_load_pct, 2),
            "sensor_occlusion_pct": round(self.sensor_occlusion_pct, 2),
            "sensor_heater_active": bool(self.sensor_heater_active),
            "hopper_fill_pct": round(self.hopper_fill_pct, 2),
            "hopper_collected_kg": round(self.hopper_collected_kg, 3),
            "uses_hopper": bool(self.uses_hopper),
        }


@dataclass
class ModuleStatus:
    """Explicit Sim-to-Real status of the 3 decoupled hardware modules."""

    drive_base_moving: bool = False        # Black module: 4WD wheels moving (|vx| > 0.03 or |wz| > 0.05)
    drive_base_ok: bool = True
    perception_analyzing: bool = False     # Red module: active analysis gated on motion / scan
    perception_ok: bool = True
    perception_snow_fouled: bool = False   # True when wet snow sticks to camera/LiDAR (>45%)
    attachment_type: str = AttachmentType.SNOW_PLOW_AUGER.value
    attachment_coupled: bool = True        # Violet module: front quick-hitch locked
    attachment_interlock_ok: bool = False  # True only when drive_base_moving & mode != idle & not estop
    attachment_active: bool = False        # Auger/plow or vacuum/brushes physically running

    def to_dict(self) -> dict[str, Any]:
        return {
            "drive_base_moving": bool(self.drive_base_moving),
            "drive_base_ok": bool(self.drive_base_ok),
            "perception_analyzing": bool(self.perception_analyzing),
            "perception_ok": bool(self.perception_ok),
            "perception_snow_fouled": bool(self.perception_snow_fouled),
            "attachment_type": str(self.attachment_type),
            "attachment_coupled": bool(self.attachment_coupled),
            "attachment_interlock_ok": bool(self.attachment_interlock_ok),
            "attachment_active": bool(self.attachment_active),
        }


@dataclass
class CleanerTelemetry:
    pose: RobotPose
    resources: ResourceState = field(default_factory=ResourceState)
    modules: ModuleStatus = field(default_factory=ModuleStatus)
    site_id: str = "street_plaza"
    attachment_type: str = AttachmentType.SNOW_PLOW_AUGER.value
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    connected: bool = True
    localization_ok: bool = True
    localization_cov: float = 0.02
    docked: bool = True
    servicing: bool = False
    service_stage: str | None = None  # None|docking|deicing_sensors|emptying_hopper|charging
    dock_xy: tuple[float, float] = (-17.2, -10.8)
    cleaning_mode: str = CleaningMode.IDLE.value
    auger_active: bool = False
    plow_down: bool = False
    chute_angle_deg: float = 45.0
    brushes_active: bool = False
    led_color: str = "blue"  # green|cyan|violet|blue|amber|red
    estop_active: bool = False
    obstacle_detected: bool = False
    obstacle_distance_m: float | None = None
    obstacle_xy: tuple[float, float] | None = None
    obstacle_wait_elapsed_s: float = 0.0
    obstacle_wait_limit_s: float = 8.0
    rerouting: bool = False
    manual_mode: bool = False
    lidar_points: list[list[float]] = field(default_factory=list)
    active_path: list[list[float]] = field(default_factory=list)
    cleaned_area_m2: float = 0.0
    coverage_pct: float = 0.0
    mode: str = "mock"  # mock|isaac|real_cleanbot
    # Stage 5: Deep snow 3-tier, social crowd safety, and ROS 2 Nav2 bridge status
    auger_load_pct: float = 0.0
    deep_snow_mode: str = "normal"  # normal|deep_snow_bite|deep_snow_wall
    crowd_count: int = 0
    chute_safety_override: bool = False
    nav_engine: str = "python_a_star"  # python_a_star|ros2_nav2
    nav2_wsl_connected: bool = False
    pedestrians: list[dict[str, Any]] = field(default_factory=list)
    deep_snow_hazards: list[dict[str, Any]] = field(default_factory=list)
    # Stage 6: 4-camera selector, 0.5 s hardware safety watchdog, and 4WD wheel slip model
    active_camera: str = "front"
    watchdog_ok: bool = True
    watchdog_age_ms: float = 0.0
    wheel_slip_pct: float = 0.0


@dataclass
class NavigationResult:
    status: str  # reached|blocked_rerouted|unreachable|paused|cancelled|estop|sensor_fouled|localization_lost|resource_low|failed
    final_pose: RobotPose
    duration_s: float = 0.0
    rerouted: bool = False
    cleared_target_ids: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class ServiceActionResult:
    ok: bool
    battery_pct: float
    hopper_fill_pct: float
    sensor_occlusion_pct: float
    duration_s: float = 0.0
    message: str = ""


@dataclass
class CapturedFrame:
    image_rgb: np.ndarray
    width: int
    height: int
    timestamp_utc: str
    source: str  # mock_sim|isaac|real_cleanbot
    camera_role: str = "front"  # front|left|right|floor
    site_id: str = "street_plaza"
    lighting: str = "day"  # day|dusk|night
    pose: RobotPose | None = None
    zone_id: str | None = None
    sensor_occlusion_pct: float = 0.0


class CleanerHAL(ABC):
    """Abstract robot interface decoupling mission/planning logic from simulator/hardware backend."""

    mode_name: str = "abstract"

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to robot or simulation backend."""

    @abstractmethod
    def disconnect(self) -> None:
        """Gracefully stop motion, disengage front attachment, and release backend resources."""

    @abstractmethod
    def set_site(self, site_id: str) -> bool:
        """Switch active site preset ('street_plaza' winter snow or 'campus_hall' indoor vacuum)."""

    @abstractmethod
    def set_attachment(self, attachment_type: AttachmentType | str) -> bool:
        """Swap front violet quick-hitch module ('snow_plow_auger' or 'indoor_vacuum')."""

    @abstractmethod
    def get_telemetry(self) -> CleanerTelemetry:
        """Return latest snapshot of pose, 3-module states, resources, safety, and LiDAR."""

    @abstractmethod
    def set_cleaning_mode(self, mode: CleaningMode | str, chute_angle_deg: float | None = None) -> bool:
        """Request mode on active front CleaningAttachment (actual engagement honors motion interlock)."""

    @abstractmethod
    def activate_sensor_heater(self, enabled: bool = True) -> bool:
        """Engage/disengage PerceptionDeck optical heater/wiper to clear stuck wet snow."""

    @abstractmethod
    def navigate_to(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        zone_id: str | None = None,
        cleaning_mode: CleaningMode | str | None = None,
        timeout_s: float = 60.0,
        cancel_check: Any = None,
    ) -> NavigationResult:
        """Drive base to target pose; honor motion interlocks, snow occlusion, safety supervisor, and resource rules."""

    @abstractmethod
    def stop(self) -> None:
        """Normal soft stop (zero velocity, front attachment auto-disengages via motion interlock)."""

    @abstractmethod
    def safe_stop(self) -> None:
        """Latched E-STOP (immediate zero velocity + attachment disabled until clear_safe_stop)."""

    @abstractmethod
    def clear_safe_stop(self) -> None:
        """Release latched E-STOP after operator verification."""

    @abstractmethod
    def set_velocity(self, vx: float, vy: float, wz: float, duration_s: float = 0.3) -> bool:
        """Manual teleoperation velocity command on DriveBase; rejected if E-STOP is latched."""

    @abstractmethod
    def capture_frame(
        self,
        camera_role: str = "front",
        zone_id: str | None = None,
        lighting: str = "day",
    ) -> CapturedFrame:
        """Capture a fresh RGB uint8 frame from PerceptionDeck camera (front|left|right|floor)."""

    def set_active_camera(self, camera: str) -> str:
        """Select active PerceptionDeck camera viewpoint ('front', 'left', 'right', or 'floor')."""
        cam = str(camera).strip().lower()
        if cam not in VALID_CAMERAS:
            raise ValueError(f"Unsupported camera {camera!r}; expected one of {VALID_CAMERAS}")
        self._active_camera = cam
        return cam

    def get_active_camera(self) -> str:
        """Return currently selected PerceptionDeck camera viewpoint."""
        cam = str(getattr(self, "_active_camera", "front")).strip().lower()
        return cam if cam in VALID_CAMERAS else "front"

    @abstractmethod
    def dock_and_service(
        self,
        target_battery_pct: float = 85.0,
        empty_hopper: bool = True,
        deice_sensors: bool = True,
        cancel_check: Any = None,
    ) -> ServiceActionResult:
        """Dock at station for charging, sensor de-icing/cleaning, and (in indoor mode) hopper dump."""

    def inject_fault(self, fault_type: str, params: dict[str, Any] | None = None) -> None:
        """Optional simulation-only fault/scenario injection hook (no-op on real hardware)."""

    def clear_faults(self) -> None:
        """Clear all active simulated fault injections."""
