"""Realistic Sim-to-Real resource & energy simulator for CleanBot S1.

Models:
  - Traction battery drain (elevated in outdoor winter cold, heavy wet snow, and turbo modes)
  - Outdoor winter snow metrics (snow_cleared_m3, snow_pushed_kg, blade_snow_load_pct)
  - PerceptionDeck wet-snow sensor occlusion buildup & optical heater clearing (18%/s)
  - Indoor campus vacuum debris hopper fill (hopper_fill_pct, hopper_collected_kg)
  - Automatic dock return triggers (battery <= 20%, hopper >= 95%, unrecovered occlusion >= 45%)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any

from adapters.base import AttachmentType, CleaningMode, ResourceState
from mission._fallbacks import load_robot_config


@dataclass
class ResourceConfig:
    battery_capacity_wh: float = 1920.0
    battery_nominal_v: float = 48.0
    battery_return_pct: float = 20.0
    battery_resume_pct: float = 85.0
    hopper_capacity_liters: float = 35.0
    hopper_return_pct: float = 95.0
    blade_snow_load_return_pct: float = 95.0
    sensor_occlusion_pause_pct: float = 45.0
    sensor_heater_clear_rate_pct_per_s: float = 18.0
    charge_rate_pct_per_s: float = 18.0  # fast sim-time service charging
    dock_deice_rate_pct_per_s: float = 35.0
    hopper_empty_rate_pct_per_s: float = 45.0

    @classmethod
    def from_robot_config(cls, robot_cfg: dict[str, Any] | None = None) -> "ResourceConfig":
        cfg = robot_cfg or load_robot_config()
        res = cfg.get("resources", {})
        perc = cfg.get("modules", {}).get("perception_deck", {})
        return cls(
            battery_capacity_wh=float(res.get("battery_capacity_wh", 1920.0)),
            battery_nominal_v=float(res.get("battery_nominal_v", 48.0)),
            battery_return_pct=float(res.get("battery_return_pct", 20.0)),
            battery_resume_pct=float(res.get("battery_resume_pct", 85.0)),
            hopper_capacity_liters=float(res.get("hopper_capacity_liters", 35.0)),
            hopper_return_pct=float(res.get("hopper_return_pct", 95.0)),
            blade_snow_load_return_pct=float(res.get("blade_snow_load_return_pct", 95.0)),
            sensor_occlusion_pause_pct=float(res.get("sensor_occlusion_pause_pct", 45.0)),
            sensor_heater_clear_rate_pct_per_s=float(perc.get("sensor_heater_clear_rate_pct_per_s", 18.0)),
        )


class ResourceSimulator:
    """Thread-safe resource dynamics model shared by Mock, Isaac Sim, and Real dry-run adapters."""

    def __init__(
        self,
        config: ResourceConfig | None = None,
        attachment_type: str = AttachmentType.SNOW_PLOW_AUGER.value,
        environment: str = "outdoor_winter",
    ) -> None:
        self.cfg = config or ResourceConfig.from_robot_config()
        self._lock = threading.RLock()
        self._attachment_type = attachment_type
        self._environment = environment
        self._drain_multiplier: float = 1.0
        self._heater_blocked: bool = False
        self._state = ResourceState(
            battery_pct=96.0,
            voltage_v=self._pct_to_voltage(96.0),
            remaining_min=82.0,
            charging=False,
            snow_cleared_m3=0.0,
            snow_pushed_kg=0.0,
            blade_snow_load_pct=0.0,
            sensor_occlusion_pct=0.0,
            sensor_heater_active=False,
            hopper_fill_pct=0.0,
            hopper_collected_kg=0.0,
            uses_hopper=(attachment_type == AttachmentType.INDOOR_VACUUM.value),
        )

    @staticmethod
    def _pct_to_voltage(pct: float) -> float:
        clamped = max(0.0, min(100.0, float(pct)))
        # 48V LiFePO4 / Li-Ion pack: 43.2V @ 0% -> 51.6V @ 100%
        return round(43.2 + 0.084 * clamped, 2)

    def configure_for_attachment(
        self,
        attachment_type: AttachmentType | str,
        environment: str | None = None,
    ) -> ResourceState:
        att = attachment_type.value if isinstance(attachment_type, AttachmentType) else str(attachment_type)
        with self._lock:
            self._attachment_type = att
            if environment is not None:
                self._environment = environment
            uses_hopper = att == AttachmentType.INDOOR_VACUUM.value
            self._state.uses_hopper = uses_hopper
            if uses_hopper:
                self._state.blade_snow_load_pct = 0.0
            else:
                self._state.hopper_fill_pct = 0.0
            return self.snapshot()

    def reset(
        self,
        *,
        battery_pct: float = 96.0,
        attachment_type: str | None = None,
        environment: str | None = None,
    ) -> ResourceState:
        with self._lock:
            if attachment_type is not None:
                self._attachment_type = attachment_type
            if environment is not None:
                self._environment = environment
            self._drain_multiplier = 1.0
            self._heater_blocked = False
            uses_hopper = self._attachment_type == AttachmentType.INDOOR_VACUUM.value
            self._state = ResourceState(
                battery_pct=max(0.0, min(100.0, float(battery_pct))),
                voltage_v=self._pct_to_voltage(battery_pct),
                remaining_min=round(max(1.0, battery_pct * 0.85), 1),
                charging=False,
                snow_cleared_m3=0.0,
                snow_pushed_kg=0.0,
                blade_snow_load_pct=0.0,
                sensor_occlusion_pct=0.0,
                sensor_heater_active=False,
                hopper_fill_pct=0.0,
                hopper_collected_kg=0.0,
                uses_hopper=uses_hopper,
            )
            return self.snapshot()

    def snapshot(self) -> ResourceState:
        with self._lock:
            s = self._state
            return ResourceState(
                battery_pct=round(s.battery_pct, 2),
                voltage_v=round(s.voltage_v, 2),
                remaining_min=round(s.remaining_min, 1),
                charging=bool(s.charging),
                snow_cleared_m3=round(s.snow_cleared_m3, 3),
                snow_pushed_kg=round(s.snow_pushed_kg, 2),
                blade_snow_load_pct=round(s.blade_snow_load_pct, 2),
                sensor_occlusion_pct=round(s.sensor_occlusion_pct, 2),
                sensor_heater_active=bool(s.sensor_heater_active),
                hopper_fill_pct=round(s.hopper_fill_pct, 2),
                hopper_collected_kg=round(s.hopper_collected_kg, 3),
                uses_hopper=bool(s.uses_hopper),
            )

    def set_drain_multiplier(self, multiplier: float) -> None:
        with self._lock:
            self._drain_multiplier = max(0.1, float(multiplier))

    def set_battery_pct(self, pct: float) -> None:
        with self._lock:
            clamped = max(0.0, min(100.0, float(pct)))
            self._state.battery_pct = clamped
            self._state.voltage_v = self._pct_to_voltage(clamped)
            self._state.remaining_min = round(max(0.5, clamped * 0.8), 1)

    def set_hopper_fill_pct(self, pct: float) -> None:
        with self._lock:
            clamped = max(0.0, min(100.0, float(pct)))
            self._state.hopper_fill_pct = clamped
            self._state.hopper_collected_kg = round(clamped * 0.14, 3)

    def set_sensor_occlusion(self, pct: float, *, heater_blocked: bool = False) -> None:
        with self._lock:
            self._state.sensor_occlusion_pct = max(0.0, min(100.0, float(pct)))
            self._heater_blocked = bool(heater_blocked)

    def set_sensor_heater(self, enabled: bool) -> bool:
        with self._lock:
            self._state.sensor_heater_active = bool(enabled)
            return self._state.sensor_heater_active

    def dump_blade_snow(self) -> None:
        with self._lock:
            self._state.blade_snow_load_pct = 0.0

    def step(
        self,
        dt_s: float,
        *,
        vx: float = 0.0,
        wz: float = 0.0,
        cleaning_mode: CleaningMode | str = CleaningMode.IDLE.value,
        attachment_active: bool = False,
        in_wet_snow: bool = False,
        environment: str | None = None,
    ) -> ResourceState:
        """Advance battery, snow/hopper load, and wet-snow sensor occlusion by dt_s."""
        dt = max(0.0, float(dt_s))
        mode_s = cleaning_mode.value if isinstance(cleaning_mode, CleaningMode) else str(cleaning_mode)
        with self._lock:
            env = environment or self._environment
            s = self._state
            s.charging = False
            speed = abs(float(vx))
            turn = abs(float(wz))

            # Power model in Watts (base ECU + locomotion + cold factor + attachment + heater)
            base_w = 85.0
            drive_w = speed * 290.0 + turn * 95.0
            att_w = 0.0
            if attachment_active:
                if mode_s == CleaningMode.SNOW_PLOW.value:
                    att_w = 240.0
                elif mode_s == CleaningMode.SNOW_BLOWER.value:
                    att_w = 480.0
                elif mode_s == CleaningMode.TURBO.value:
                    att_w = 720.0
                elif mode_s == CleaningMode.VACUUM_ECO.value:
                    att_w = 220.0
                elif mode_s == CleaningMode.VACUUM_TURBO.value:
                    att_w = 430.0
            if in_wet_snow and attachment_active:
                att_w *= 1.38
                drive_w *= 1.25
            heater_w = 165.0 if s.sensor_heater_active else 0.0

            cold_factor = 1.32 if env == "outdoor_winter" else 1.0
            total_w = (base_w + drive_w + att_w + heater_w) * cold_factor * self._drain_multiplier
            wh_used = total_w * (dt / 3600.0)
            pct_used = (wh_used / max(1.0, self.cfg.battery_capacity_wh)) * 100.0

            s.battery_pct = max(0.0, s.battery_pct - pct_used)
            s.voltage_v = self._pct_to_voltage(s.battery_pct)
            est_w = max(85.0, total_w)
            rem_wh = (s.battery_pct / 100.0) * self.cfg.battery_capacity_wh
            s.remaining_min = round(max(0.0, (rem_wh / est_w) * 60.0), 1)

            # Outdoor snow vs indoor vacuum material throughput while physically active
            if attachment_active and speed > 0.03:
                dist_m = speed * dt
                if not s.uses_hopper:
                    # 0.92 m scoop width * ~0.09 m average snow layer
                    depth_m = 0.13 if in_wet_snow else 0.08
                    vol_m3 = dist_m * 0.92 * depth_m
                    density = 320.0 if in_wet_snow else 175.0
                    s.snow_cleared_m3 += vol_m3
                    s.snow_pushed_kg += vol_m3 * density
                    if mode_s == CleaningMode.SNOW_PLOW.value:
                        s.blade_snow_load_pct = min(100.0, s.blade_snow_load_pct + dist_m * (9.5 if in_wet_snow else 5.5))
                    else:
                        # Rotary blower discharges snow through chute -> lower blade buildup
                        s.blade_snow_load_pct = max(0.0, min(65.0, s.blade_snow_load_pct + dist_m * 2.0 - dt * 3.0))
                else:
                    # Indoor vacuum continuous dust pickup
                    fill_rate = 1.35 if mode_s in (CleaningMode.VACUUM_TURBO.value, CleaningMode.TURBO.value) else 0.75
                    s.hopper_fill_pct = min(100.0, s.hopper_fill_pct + dist_m * fill_rate)
                    s.hopper_collected_kg += dist_m * 0.032

            # Wet-snow sensor occlusion buildup & optical heater clearing
            if in_wet_snow and (speed > 0.03 or attachment_active):
                build_rate = 9.5 if mode_s in (CleaningMode.SNOW_BLOWER.value, CleaningMode.TURBO.value) else 5.0
                s.sensor_occlusion_pct = min(100.0, s.sensor_occlusion_pct + build_rate * dt)

            if s.sensor_heater_active and s.sensor_occlusion_pct > 0.0:
                if self._heater_blocked:
                    # Heavy freezing rain/ice crust: heater alone clears very slowly -> requires warm dock
                    s.sensor_occlusion_pct = max(
                        self.cfg.sensor_occlusion_pause_pct + 2.0,
                        s.sensor_occlusion_pct - 1.5 * dt,
                    )
                else:
                    s.sensor_occlusion_pct = max(
                        0.0,
                        s.sensor_occlusion_pct - self.cfg.sensor_heater_clear_rate_pct_per_s * dt,
                    )

            return self.snapshot()

    def record_target_cleared(
        self,
        kind: str,
        radius_m: float = 1.0,
        depth_cm: float = 10.0,
    ) -> dict[str, float]:
        """Credit snow volume/weight or vacuum hopper fill when a discrete target is cleared."""
        with self._lock:
            s = self._state
            area_m2 = math.pi * (max(0.15, float(radius_m)) ** 2)
            if kind in ("dry_snow", "wet_snow") and not s.uses_hopper:
                depth_m = max(0.04, float(depth_cm) / 100.0)
                vol_m3 = area_m2 * depth_m
                density = 330.0 if kind == "wet_snow" else 185.0
                kg = vol_m3 * density
                s.snow_cleared_m3 += vol_m3
                s.snow_pushed_kg += kg
                s.blade_snow_load_pct = min(100.0, s.blade_snow_load_pct + (16.0 if kind == "wet_snow" else 9.0))
                if kind == "wet_snow":
                    # Passing wet snow spray risks partial lens sticking
                    s.sensor_occlusion_pct = min(100.0, s.sensor_occlusion_pct + 14.0)
                return {"snow_m3": round(vol_m3, 3), "kg": round(kg, 2)}
            if kind == "dry_trash" and s.uses_hopper:
                fill_delta = max(4.5, min(22.0, area_m2 * 18.0))
                kg = round(fill_delta * 0.11, 3)
                s.hopper_fill_pct = min(100.0, s.hopper_fill_pct + fill_delta)
                s.hopper_collected_kg += kg
                return {"hopper_delta_pct": round(fill_delta, 2), "kg": kg}
            return {"kg": 0.0}

    def is_sensor_fouled(self) -> bool:
        with self._lock:
            return self._state.sensor_occlusion_pct >= self.cfg.sensor_occlusion_pause_pct

    def is_heater_blocked(self) -> bool:
        with self._lock:
            return self._heater_blocked

    def needs_dock_return(self) -> tuple[bool, str | None]:
        """Check whether CleanBot S1 must return to station."""
        with self._lock:
            s = self._state
            if s.battery_pct <= self.cfg.battery_return_pct:
                return True, "low_battery"
            if s.uses_hopper and s.hopper_fill_pct >= self.cfg.hopper_return_pct:
                return True, "hopper_full"
            if s.sensor_occlusion_pct >= self.cfg.sensor_occlusion_pause_pct and self._heater_blocked:
                return True, "sensor_fouled"
            return False, None

    def service_step(
        self,
        dt_s: float,
        *,
        target_battery_pct: float = 85.0,
        empty_hopper: bool = True,
        deice_sensors: bool = True,
    ) -> tuple[bool, str]:
        """Advance dock servicing (de-icing -> hopper dump -> charging). Returns (done, stage)."""
        dt = max(0.01, float(dt_s))
        with self._lock:
            s = self._state
            s.blade_snow_load_pct = 0.0

            # Stage 1: Warm station sensor & auger de-icing
            if deice_sensors and s.sensor_occlusion_pct > 0.0:
                s.sensor_heater_active = True
                self._heater_blocked = False
                s.sensor_occlusion_pct = max(0.0, s.sensor_occlusion_pct - self.cfg.dock_deice_rate_pct_per_s * dt)
                if s.sensor_occlusion_pct > 0.0:
                    return False, "deicing_sensors"
                s.sensor_heater_active = False

            # Stage 2: Indoor vacuum automatic hopper dump
            if empty_hopper and s.uses_hopper and s.hopper_fill_pct > 0.0:
                s.hopper_fill_pct = max(0.0, s.hopper_fill_pct - self.cfg.hopper_empty_rate_pct_per_s * dt)
                if s.hopper_fill_pct > 0.0:
                    return False, "emptying_hopper"

            # Stage 3: Traction battery charging
            target = min(100.0, float(target_battery_pct))
            if s.battery_pct < target:
                s.charging = True
                s.battery_pct = min(target, s.battery_pct + self.cfg.charge_rate_pct_per_s * dt)
                s.voltage_v = self._pct_to_voltage(s.battery_pct)
                s.remaining_min = round(max(1.0, s.battery_pct * 0.85), 1)
                if s.battery_pct < target:
                    return False, "charging"

            s.charging = False
            s.sensor_heater_active = False
            self._heater_blocked = False
            return True, "complete"
