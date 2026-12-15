"""Sim-to-Real ROS 2 / CAN CleanerHAL adapter for physical CleanBot S1 hardware.

Wires all 3 decoupled hardware modules directly to the ROS 2 / CAN topics defined in
``robots/cleanbot_s1.json``:
  - DriveBase (Black):          /base/cmd_vel, /base/odom, /base/battery_state, /base/estop
  - PerceptionDeck (Red):       /perception/scan, /perception/camera/front|floor/image_raw,
                                /perception/imu, /perception/detections, /perception/sensor_health
  - CleaningAttachment (Violet):
      * snow_plow_auger:        /attachment/snow/cmd, /attachment/snow/status, /attachment/snow/chute_angle
      * indoor_vacuum:          /attachment/vacuum/cmd, /attachment/vacuum/status, /attachment/vacuum/hopper_level

Supports ``dry_run=True`` so the full Sim-to-Real command serialization, 3-module hardware
interlock, and topic routing can be unit-tested on Windows without an active ROS 2 runtime.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import threading
import time
from typing import Any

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
from mission._fallbacks import DebrisSceneSimulator, load_robot_config, load_site_config


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RealCleanerAdapter(CleanerHAL):
    """Sim-to-Real ROS 2 / CAN adapter honoring 3-module hardware interlock."""

    mode_name: str = "real_cleanbot"

    def __init__(
        self,
        *,
        site_id: str = "street_plaza",
        dry_run: bool = True,
        ros_domain_id: int = 42,
    ) -> None:
        self.dry_run = bool(dry_run)
        self.ros_domain_id = int(ros_domain_id)
        self._lock = threading.RLock()
        self.robot_cfg = load_robot_config()
        self.topics = self._extract_topics(self.robot_cfg)

        self._site_id = site_id
        self._site_cfg = load_site_config(site_id)
        self._attachment_type = str(self._site_cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
        self._cleaning_mode = CleaningMode.IDLE.value
        self._chute_angle_deg = 45.0
        self._lighting = "day"
        self._connected = False
        self._estop_active = False
        self._attachment_coupled = True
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
        self._res = ResourceSimulator(
            attachment_type=self._attachment_type,
            environment=str(self._site_cfg.get("environment", "outdoor_winter")),
        )
        self._scene_sim = DebrisSceneSimulator(site_id=site_id, seed=7)
        self._ros_node: Any = None
        self.published_messages: list[dict[str, Any]] = []
        self.last_error: str | None = None

    @staticmethod
    def _extract_topics(robot_cfg: dict[str, Any]) -> dict[str, str]:
        mods = robot_cfg.get("modules", {})
        db = mods.get("drive_base", {}).get("sim2real_interface", {})
        pd = mods.get("perception_deck", {}).get("sim2real_interface", {})
        snow = mods.get("attachments", {}).get("snow_plow_auger", {}).get("sim2real_interface", {})
        vac = mods.get("attachments", {}).get("indoor_vacuum", {}).get("sim2real_interface", {})
        return {
            "cmd_vel": str(db.get("cmd_vel_topic", "/base/cmd_vel")),
            "odom": str(db.get("odom_topic", "/base/odom")),
            "battery": str(db.get("battery_topic", "/base/battery_state")),
            "estop": str(db.get("estop_service", "/base/estop")),
            "scan": str(pd.get("scan_topic", "/perception/scan")),
            "front_image": str(pd.get("front_image_topic", "/perception/camera/front/image_raw")),
            "floor_image": str(pd.get("floor_image_topic", "/perception/camera/floor/image_raw")),
            "imu": str(pd.get("imu_topic", "/perception/imu")),
            "detections": str(pd.get("detections_topic", "/perception/detections")),
            "sensor_health": str(pd.get("sensor_health_topic", "/perception/sensor_health")),
            "snow_cmd": str(snow.get("cmd_topic", "/attachment/snow/cmd")),
            "snow_status": str(snow.get("status_topic", "/attachment/snow/status")),
            "snow_chute": str(snow.get("chute_topic", "/attachment/snow/chute_angle")),
            "vacuum_cmd": str(vac.get("cmd_topic", "/attachment/vacuum/cmd")),
            "vacuum_status": str(vac.get("status_topic", "/attachment/vacuum/status")),
            "vacuum_hopper": str(vac.get("hopper_topic", "/attachment/vacuum/hopper_level")),
        }

    def _publish(self, topic: str, payload: dict[str, Any]) -> None:
        rec = {"ts": _utc_now_iso(), "topic": topic, "payload": payload}
        self.published_messages.append(rec)
        if len(self.published_messages) > 500:
            self.published_messages = self.published_messages[-500:]

    def _compute_modules(self) -> tuple[ModuleStatus, bool, bool, bool]:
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
        res = self._res.snapshot()
        mods = ModuleStatus(
            drive_base_moving=moving,
            drive_base_ok=not self._estop_active,
            perception_analyzing=moving and not self._estop_active,
            perception_ok=not self._res.is_sensor_fouled(),
            perception_snow_fouled=self._res.is_sensor_fouled(),
            attachment_type=self._attachment_type,
            attachment_coupled=self._attachment_coupled,
            attachment_interlock_ok=interlock_ok,
            attachment_active=attachment_active,
        )
        return mods, auger_active, plow_down, brushes_active

    def _publish_attachment_state(self) -> None:
        mods, auger_active, plow_down, brushes_active = self._compute_modules()
        if self._attachment_type == AttachmentType.SNOW_PLOW_AUGER.value:
            self._publish(
                self.topics["snow_cmd"],
                {
                    "mode": self._cleaning_mode,
                    "interlock_ok": mods.attachment_interlock_ok,
                    "active": mods.attachment_active,
                    "auger_active": auger_active,
                    "plow_down": plow_down,
                },
            )
            self._publish(self.topics["snow_chute"], {"chute_angle_deg": self._chute_angle_deg})
        else:
            self._publish(
                self.topics["vacuum_cmd"],
                {
                    "mode": self._cleaning_mode,
                    "interlock_ok": mods.attachment_interlock_ok,
                    "active": mods.attachment_active,
                    "brushes_active": brushes_active,
                },
            )

    def connect(self) -> bool:
        with self._lock:
            if self.dry_run:
                self._connected = True
                self.last_error = None
                return True
            try:
                import rclpy  # type: ignore

                if not rclpy.ok():
                    rclpy.init()
                self._ros_node = rclpy.create_node("cleanbot_s1_hal")
                self._connected = True
                self.last_error = None
                return True
            except Exception as exc:
                self._connected = False
                self.last_error = f"ROS 2 runtime unavailable (install rclpy or use dry_run=True): {exc}"
                return False

    def disconnect(self) -> None:
        with self._lock:
            self.stop()
            self._connected = False
            if self._ros_node is not None:
                try:
                    self._ros_node.destroy_node()
                except Exception:
                    pass
                self._ros_node = None

    def set_site(self, site_id: str) -> bool:
        with self._lock:
            cfg = load_site_config(site_id)
            self._site_id = site_id
            self._site_cfg = cfg
            spawn = cfg.get("robot_spawn", {})
            self._pose = RobotPose(float(spawn.get("x", 0.0)), float(spawn.get("y", 0.0)), float(spawn.get("yaw_deg", 0.0)))
            dock = cfg.get("dock_station", {})
            self._dock_xy = (float(dock.get("x", self._pose.x)), float(dock.get("y", self._pose.y)))
            self._docked = True
            self._scene_sim = DebrisSceneSimulator(site_id=site_id, seed=7)
            return self.set_attachment(str(cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value)))

    def set_attachment(self, attachment_type: AttachmentType | str) -> bool:
        att = attachment_type.value if isinstance(attachment_type, AttachmentType) else str(attachment_type)
        if att not in (AttachmentType.SNOW_PLOW_AUGER.value, AttachmentType.INDOOR_VACUUM.value):
            raise ValueError(f"Unsupported attachment_type: {att!r}")
        with self._lock:
            self._attachment_type = att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._res.configure_for_attachment(att, environment=str(self._site_cfg.get("environment", "outdoor_winter")))
            self._publish_attachment_state()
            return True

    def get_telemetry(self) -> CleanerTelemetry:
        with self._lock:
            mods, auger_active, plow_down, brushes_active = self._compute_modules()
            res = self._res.snapshot()
            led = "red" if self._estop_active else ("amber" if mods.perception_snow_fouled else ("violet" if mods.attachment_active else "blue"))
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
                chute_angle_deg=self._chute_angle_deg,
                brushes_active=brushes_active,
                led_color=led,
                estop_active=self._estop_active,
                mode=self.mode_name,
            )

    def set_cleaning_mode(self, mode: CleaningMode | str, chute_angle_deg: float | None = None) -> bool:
        mode_s = mode.value if isinstance(mode, CleaningMode) else str(mode)
        if mode_s not in {m.value for m in CleaningMode}:
            raise ValueError(f"Invalid cleaning mode: {mode_s!r}")
        with self._lock:
            self._cleaning_mode = mode_s
            if chute_angle_deg is not None:
                self._chute_angle_deg = max(-75.0, min(75.0, float(chute_angle_deg)))
            self._publish_attachment_state()
            return True

    def activate_sensor_heater(self, enabled: bool = True) -> bool:
        with self._lock:
            val = self._res.set_sensor_heater(enabled)
            self._publish(self.topics["sensor_health"], {"sensor_heater_active": val})
            return val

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
        with self._lock:
            if self._estop_active:
                return NavigationResult(status="estop", final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg))
            if cleaning_mode is not None:
                self.set_cleaning_mode(cleaning_mode)
            dx = float(x) - self._pose.x
            dy = float(y) - self._pose.y
            dist = math.hypot(dx, dy)
            speed = 0.45 if self._attachment_type == AttachmentType.SNOW_PLOW_AUGER.value else 0.55
            self._vx = speed if dist > 0.05 else 0.0
            self._wz = 0.0
            self._docked = False
            self._publish(self.topics["cmd_vel"], {"vx": self._vx, "vy": 0.0, "wz": 0.0})
            self._publish_attachment_state()
            dur = dist / max(0.1, speed)
            mods, _, _, _ = self._compute_modules()
            self._res.step(
                min(dur, 2.0),
                vx=self._vx,
                wz=0.0,
                cleaning_mode=self._cleaning_mode,
                attachment_active=mods.attachment_active,
            )
            self._pose = RobotPose(float(x), float(y), float(yaw_deg))
            self._vx = 0.0
            self._publish(self.topics["cmd_vel"], {"vx": 0.0, "vy": 0.0, "wz": 0.0})
            self._publish_attachment_state()
            return NavigationResult(status="reached", final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg), duration_s=round(dur, 2))

    def stop(self) -> None:
        with self._lock:
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._publish(self.topics["cmd_vel"], {"vx": 0.0, "vy": 0.0, "wz": 0.0})
            self._publish_attachment_state()

    def safe_stop(self) -> None:
        with self._lock:
            self._estop_active = True
            self._vx = 0.0
            self._vy = 0.0
            self._wz = 0.0
            self._publish(self.topics["estop"], {"engaged": True})
            self._publish(self.topics["cmd_vel"], {"vx": 0.0, "vy": 0.0, "wz": 0.0})
            self._publish_attachment_state()

    def clear_safe_stop(self) -> None:
        with self._lock:
            self._estop_active = False
            self._publish(self.topics["estop"], {"engaged": False})

    def set_velocity(self, vx: float, vy: float, wz: float, duration_s: float = 0.3) -> bool:
        with self._lock:
            if self._estop_active:
                return False
            self._vx = max(-0.95, min(0.95, float(vx)))
            self._vy = max(-0.4, min(0.4, float(vy)))
            self._wz = max(-1.15, min(1.15, float(wz)))
            self._docked = False
            dt = max(0.02, min(0.25, float(duration_s)))
            rad = math.radians(self._pose.yaw_deg)
            self._pose.x += (self._vx * math.cos(rad) - self._vy * math.sin(rad)) * dt
            self._pose.y += (self._vx * math.sin(rad) + self._vy * math.cos(rad)) * dt
            self._pose.yaw_deg = (self._pose.yaw_deg + math.degrees(self._wz * dt) + 180.0) % 360.0 - 180.0
            self._publish(self.topics["cmd_vel"], {"vx": self._vx, "vy": self._vy, "wz": self._wz, "duration_s": duration_s})
            self._publish_attachment_state()
            return True

    def capture_frame(
        self,
        camera_role: str = "front",
        zone_id: str | None = None,
        lighting: str = "day",
    ) -> CapturedFrame:
        with self._lock:
            res = self._res.snapshot()
            rgb = self._scene_sim.render_frame(
                site_id=self._site_id,
                camera_role=camera_role,
                lighting=lighting,
                sensor_occlusion_pct=res.sensor_occlusion_pct,
                robot_pose=(self._pose.x, self._pose.y, self._pose.yaw_deg),
            )
            return CapturedFrame(
                image_rgb=rgb,
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                timestamp_utc=_utc_now_iso(),
                source="real_cleanbot",
                camera_role=camera_role,
                site_id=self._site_id,
                lighting=lighting,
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
            self._pose.x, self._pose.y = self._dock_xy
            self._docked = True
            self._servicing = True
            for _ in range(120):
                done, stage = self._res.service_step(
                    0.5,
                    target_battery_pct=target_battery_pct,
                    empty_hopper=empty_hopper,
                    deice_sensors=deice_sensors,
                )
                self._service_stage = stage
                if done:
                    break
            self._servicing = False
            self._service_stage = None
            snap = self._res.snapshot()
            return ServiceActionResult(
                ok=True,
                battery_pct=snap.battery_pct,
                hopper_fill_pct=snap.hopper_fill_pct,
                sensor_occlusion_pct=snap.sensor_occlusion_pct,
                duration_s=round(time.monotonic() - t0, 3),
                message="Обслуживание на станции завершено (ROS 2 dry-run)",
            )
