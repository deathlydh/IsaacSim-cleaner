"""Shared CleanerHAL protocol for Sim-to-Real parity across Mock, Isaac Sim, and Real CleanBot S1.

Implements the 3-module hardware architecture (docs/concept_sketch.jpg):
  1. DriveBase (black wheeled chassis)        -> locomotion only (cmd_vel, odom, battery, E-STOP)
  2. PerceptionDeck (top red sensor/ECU rack) -> analyzes environment while base moves (LiDAR, cameras, CV)
  3. CleaningAttachment (front violet L-unit) -> cleans ONLY when base is moving + enabled (interlock)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class CleaningMode(str, Enum):
    IDLE = "idle"          # brushes off, squeegee up (transit / docked)
    DRY = "dry"            # side brushes + roller + vacuum (street & campus dry)
    WET = "wet"            # dry + water spray + squeegee down (campus scrubbing)
    TURBO = "turbo"        # high brush RPM + slow pass for spot-cleaning spills/heavy debris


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
    remaining_min: float = 78.0
    charging: bool = False
    hopper_fill_pct: float = 8.0
    hopper_collected_kg: float = 0.6
    clean_water_pct: float = 94.0
    dirty_water_pct: float = 4.0
    water_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "battery_pct": round(self.battery_pct, 2),
            "voltage_v": round(self.voltage_v, 2),
            "remaining_min": round(self.remaining_min, 1),
            "charging": bool(self.charging),
            "hopper_fill_pct": round(self.hopper_fill_pct, 2),
            "hopper_collected_kg": round(self.hopper_collected_kg, 3),
            "clean_water_pct": round(self.clean_water_pct, 2),
            "dirty_water_pct": round(self.dirty_water_pct, 2),
            "water_enabled": bool(self.water_enabled),
        }


@dataclass
class ModuleStatus:
    """Explicit Sim-to-Real status of the 3 decoupled hardware modules."""

    drive_base_moving: bool = False        # Black module: wheels moving (|vx| > 0.03 or |wz| > 0.05)
    drive_base_ok: bool = True
    perception_analyzing: bool = False     # Red module: active analysis gated on drive_base_moving / scan
    perception_ok: bool = True
    attachment_coupled: bool = True        # Violet module: front hitch locked
    attachment_interlock_ok: bool = False  # True only when drive_base_moving and mode != idle and not estop
    attachment_cleaning: bool = False      # Physical brushes/suction actually spinning

    def to_dict(self) -> dict[str, bool]:
        return {
            "drive_base_moving": bool(self.drive_base_moving),
            "drive_base_ok": bool(self.drive_base_ok),
            "perception_analyzing": bool(self.perception_analyzing),
            "perception_ok": bool(self.perception_ok),
            "attachment_coupled": bool(self.attachment_coupled),
            "attachment_interlock_ok": bool(self.attachment_interlock_ok),
            "attachment_cleaning": bool(self.attachment_cleaning),
        }


@dataclass
class CleanerTelemetry:
    pose: RobotPose
    resources: ResourceState = field(default_factory=ResourceState)
    modules: ModuleStatus = field(default_factory=ModuleStatus)
    site_id: str = "campus_hall"
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    connected: bool = True
    localization_ok: bool = True
    localization_cov: float = 0.02
    docked: bool = True
    servicing: bool = False
    service_stage: str | None = None  # None|docking|emptying_hopper|refilling_water|charging
    dock_xy: tuple[float, float] = (-13.8, -9.6)
    cleaning_mode: str = CleaningMode.IDLE.value
    brushes_active: bool = False
    squeegee_down: bool = False
    led_color: str = "blue"  # green|cyan|blue|amber|red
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


@dataclass
class NavigationResult:
    status: str  # reached|blocked_rerouted|unreachable|paused|cancelled|estop|localization_lost|resource_low|failed
    final_pose: RobotPose
    duration_s: float = 0.0
    rerouted: bool = False
    collected_debris_ids: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class ServiceActionResult:
    ok: bool
    battery_pct: float
    hopper_fill_pct: float
    clean_water_pct: float
    dirty_water_pct: float
    duration_s: float = 0.0
    message: str = ""


@dataclass
class CapturedFrame:
    image_rgb: np.ndarray
    width: int
    height: int
    timestamp_utc: str
    source: str  # mock_sim|isaac|real_cleanbot
    camera_role: str = "front"  # front|floor
    site_id: str = "campus_hall"
    lighting: str = "day"  # day|dusk|night
    pose: RobotPose | None = None
    zone_id: str | None = None


class CleanerHAL(ABC):
    """Abstract robot interface decoupling mission/planning logic from simulator/hardware backend."""

    mode_name: str = "abstract"

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to robot or simulation backend."""

    @abstractmethod
    def disconnect(self) -> None:
        """Gracefully stop motion, disengage brushes, and release backend resources."""

    @abstractmethod
    def set_site(self, site_id: str) -> bool:
        """Switch active site preset ('campus_hall' or 'street_plaza')."""

    @abstractmethod
    def get_telemetry(self) -> CleanerTelemetry:
        """Return latest snapshot of robot pose, 3-module states, resources, safety, and LiDAR."""

    @abstractmethod
    def set_cleaning_mode(self, mode: CleaningMode | str) -> bool:
        """Request cleaning mode on CleaningAttachment (actual brushes respect motion interlock)."""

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
        """Drive base to target pose; honor motion interlocks, safety supervisor, stop, and resource rules."""

    @abstractmethod
    def stop(self) -> None:
        """Normal soft stop (zero velocity, attachment brushes auto-disengage via interlock)."""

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
        """Capture a fresh RGB uint8 frame from PerceptionDeck front or floor camera."""

    @abstractmethod
    def dock_and_service(
        self,
        target_battery_pct: float = 85.0,
        empty_hopper: bool = True,
        refill_water: bool = True,
        cancel_check: Any = None,
    ) -> ServiceActionResult:
        """Dock at service station and execute hopper dump, water exchange, and charging."""

    def inject_fault(self, fault_type: str, params: dict[str, Any] | None = None) -> None:
        """Optional simulation-only fault/scenario injection hook (no-op on real hardware)."""

    def clear_faults(self) -> None:
        """Clear all active simulated fault injections."""
