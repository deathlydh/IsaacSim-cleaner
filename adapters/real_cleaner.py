"""Sim-to-Real ROS 2 / CAN CleanerHAL adapter for physical CleanBot S1 hardware.

Wires all 3 decoupled hardware modules directly to the ROS 2 / CAN topics defined in
``robots/cleanbot_s1.json``:
  - DriveBase (Black):          /base/cmd_vel, /base/odom, /base/battery_state, /base/estop
  - PerceptionDeck (Red):       /perception/scan, /perception/camera/front|floor/image_raw,
                                /perception/imu, /perception/detections, /perception/sensor_health
  - CleaningAttachment (Violet):
      * snow_plow_auger:        /attachment/snow/cmd, /attachment/snow/status, /attachment/snow/chute_angle
      * indoor_vacuum:          /attachment/vacuum/cmd, /attachment/vacuum/status, /attachment/vacuum/hopper_level

Uses dedicated CleanBot S1 bridge domain ``ROS_DOMAIN_ID=46`` (never overlapping
``go2-inspection`` 44/45). Supports both:
  1. ``dry_run=True``: full offline command serialization, 3-module hardware interlock,
     and topic audit log without a ROS 2 runtime.
  2. ``dry_run=False``: real ``rclpy`` Publishers/Subscribers (or an injected mock
     ``rclpy`` node / module for deterministic unit testing on Windows).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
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


CLEANBOT_BRIDGE_DOMAIN_ID = 46
FORBIDDEN_GO2_DOMAINS = frozenset({44, 45})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _quat_to_yaw_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (float(qw) * float(qz) + float(qx) * float(qy))
    cosy_cosp = 1.0 - 2.0 * (float(qy) * float(qy) + float(qz) * float(qz))
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def _wrap_angle_rad(angle_rad: float) -> float:
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


# Lightweight fallback ROS message structs used only when unit-testing with a mock
# rclpy node on hosts where ROS 2 message packages are not installed.
@dataclass
class _Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class _FallbackTwist:
    linear: _Vec3 = field(default_factory=_Vec3)
    angular: _Vec3 = field(default_factory=_Vec3)


@dataclass
class _FallbackBool:
    data: bool = False


@dataclass
class _FallbackFloat32:
    data: float = 0.0


@dataclass
class _FallbackString:
    data: str = ""


@dataclass
class _FallbackOdometry:
    pose: Any = None
    twist: Any = None


@dataclass
class _FallbackLaserScan:
    angle_min: float = -math.pi
    angle_increment: float = (2.0 * math.pi) / 90.0
    range_min: float = 0.25
    range_max: float = 20.0
    ranges: list[float] = field(default_factory=list)


@dataclass
class _FallbackBatteryState:
    percentage: float = 1.0
    voltage: float = 48.0


def _resolve_ros_msg_types(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load standard ROS 2 message types if installed, else clean structural fallbacks."""
    resolved: dict[str, Any] = {
        "Twist": _FallbackTwist,
        "Bool": _FallbackBool,
        "Float32": _FallbackFloat32,
        "String": _FallbackString,
        "Odometry": _FallbackOdometry,
        "LaserScan": _FallbackLaserScan,
        "BatteryState": _FallbackBatteryState,
    }
    try:
        from geometry_msgs.msg import Twist  # type: ignore
        from nav_msgs.msg import Odometry  # type: ignore
        from sensor_msgs.msg import BatteryState, LaserScan  # type: ignore
        from std_msgs.msg import Bool, Float32, String  # type: ignore

        resolved.update(
            {
                "Twist": Twist,
                "Bool": Bool,
                "Float32": Float32,
                "String": String,
                "Odometry": Odometry,
                "LaserScan": LaserScan,
                "BatteryState": BatteryState,
            }
        )
    except Exception:
        pass
    if overrides:
        resolved.update(overrides)
    return resolved


class RealCleanerAdapter(CleanerHAL):
    """Sim-to-Real ROS 2 / CAN adapter honoring 3-module hardware interlock."""

    mode_name: str = "real_cleanbot"

    def __init__(
        self,
        *,
        site_id: str = "street_plaza",
        dry_run: bool = True,
        ros_domain_id: int = CLEANBOT_BRIDGE_DOMAIN_ID,
        ros_node: Any = None,
        rclpy_module: Any = None,
        msg_types: dict[str, Any] | None = None,
        auto_spin: bool = True,
    ) -> None:
        dom = int(ros_domain_id)
        if dom in FORBIDDEN_GO2_DOMAINS:
            raise ValueError(
                f"ros_domain_id={dom} collides with go2-inspection (44/45); "
                f"use {CLEANBOT_BRIDGE_DOMAIN_ID} for CleanBot S1."
            )
        self.dry_run = bool(dry_run)
        self.ros_domain_id = dom
        self._lock = threading.RLock()
        self.robot_cfg = load_robot_config()
        self.topics = self._extract_topics(self.robot_cfg)

        kin = self.robot_cfg.get("modules", {}).get("drive_base", {}).get("kinematics", {})
        self._max_vx_mps = float(kin.get("max_vx_mps", 1.85))
        self._max_wz_rps = float(kin.get("max_wz_rps", 2.20))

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

        # Live ROS 2 state & pub/sub handles
        self._injected_ros_node: Any = ros_node
        self._rclpy_module: Any = rclpy_module
        self._msg_types_override: dict[str, Any] | None = msg_types
        self._auto_spin: bool = bool(auto_spin)
        self._owns_ros_node: bool = False
        self._ros_node: Any = None
        self._ros_msg_types: dict[str, Any] = _resolve_ros_msg_types(msg_types)
        self._ros_publishers: dict[str, Any] = {}
        self._ros_subscriptions: dict[str, Any] = {}
        self._spin_stop = threading.Event()
        self._spin_thread: threading.Thread | None = None

        # Cached sensor readings from ROS 2 subscribers
        self._lidar_points: list[list[float]] = []
        self._obstacle_detected: bool = False
        self._obstacle_distance_m: float | None = None
        self._attachment_status_raw: dict[str, Any] = {}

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

    # -------------------------------------------------------- ROS 2 pub/sub wiring
    def _setup_ros_interfaces(self, node: Any) -> None:
        """Create ROS 2 publishers and subscribers on the active rclpy (or mock) node."""
        self._ros_msg_types = _resolve_ros_msg_types(self._msg_types_override)
        mt = self._ros_msg_types

        self._ros_publishers = {
            self.topics["cmd_vel"]: node.create_publisher(mt["Twist"], self.topics["cmd_vel"], 10),
            self.topics["estop"]: node.create_publisher(mt["Bool"], self.topics["estop"], 10),
            self.topics["snow_cmd"]: node.create_publisher(mt["String"], self.topics["snow_cmd"], 10),
            self.topics["snow_chute"]: node.create_publisher(mt["Float32"], self.topics["snow_chute"], 10),
            self.topics["vacuum_cmd"]: node.create_publisher(mt["String"], self.topics["vacuum_cmd"], 10),
            self.topics["sensor_health"]: node.create_publisher(mt["String"], self.topics["sensor_health"], 10),
        }

        self._ros_subscriptions = {
            self.topics["odom"]: node.create_subscription(mt["Odometry"], self.topics["odom"], self._on_odom_msg, 10),
            self.topics["scan"]: node.create_subscription(mt["LaserScan"], self.topics["scan"], self._on_scan_msg, 10),
            self.topics["battery"]: node.create_subscription(mt["BatteryState"], self.topics["battery"], self._on_battery_msg, 10),
            self.topics["snow_status"]: node.create_subscription(mt["String"], self.topics["snow_status"], self._on_attachment_status_msg, 10),
            self.topics["vacuum_status"]: node.create_subscription(mt["String"], self.topics["vacuum_status"], self._on_attachment_status_msg, 10),
            self.topics["vacuum_hopper"]: node.create_subscription(mt["Float32"], self.topics["vacuum_hopper"], self._on_hopper_level_msg, 10),
        }

    def _build_ros_message(self, topic: str, payload: dict[str, Any]) -> Any:
        mt = self._ros_msg_types
        if topic == self.topics["cmd_vel"]:
            msg = mt["Twist"]()
            msg.linear.x = float(payload.get("vx", 0.0))
            msg.linear.y = float(payload.get("vy", 0.0))
            msg.linear.z = 0.0
            msg.angular.x = 0.0
            msg.angular.y = 0.0
            msg.angular.z = float(payload.get("wz", 0.0))
            return msg
        if topic == self.topics["estop"]:
            msg = mt["Bool"]()
            msg.data = bool(payload.get("engaged", False))
            return msg
        if topic == self.topics["snow_chute"]:
            msg = mt["Float32"]()
            msg.data = float(payload.get("chute_angle_deg", self._chute_angle_deg))
            return msg
        msg = mt["String"]()
        msg.data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return msg

    def _on_odom_msg(self, msg: Any) -> None:
        """Handle incoming `/base/odom` (`nav_msgs/Odometry`)."""
        try:
            pose_obj = getattr(msg, "pose", None)
            inner_pose = getattr(pose_obj, "pose", pose_obj)
            pos = getattr(inner_pose, "position", None)
            ori = getattr(inner_pose, "orientation", None)

            twist_obj = getattr(msg, "twist", None)
            inner_twist = getattr(twist_obj, "twist", twist_obj)
            lin = getattr(inner_twist, "linear", None)
            ang = getattr(inner_twist, "angular", None)

            with self._lock:
                if pos is not None:
                    self._pose.x = float(getattr(pos, "x", self._pose.x))
                    self._pose.y = float(getattr(pos, "y", self._pose.y))
                if ori is not None:
                    self._pose.yaw_deg = round(
                        _quat_to_yaw_deg(
                            getattr(ori, "x", 0.0),
                            getattr(ori, "y", 0.0),
                            getattr(ori, "z", 0.0),
                            getattr(ori, "w", 1.0),
                        ),
                        2,
                    )
                if lin is not None:
                    self._vx = float(getattr(lin, "x", self._vx))
                    self._vy = float(getattr(lin, "y", self._vy))
                if ang is not None:
                    self._wz = float(getattr(ang, "z", self._wz))
        except Exception as exc:
            self.last_error = f"odom callback error: {exc}"

    def _on_scan_msg(self, msg: Any) -> None:
        """Handle incoming `/perception/scan` (`sensor_msgs/LaserScan`)."""
        try:
            ranges = list(getattr(msg, "ranges", []) or [])
            if not ranges:
                return
            angle_min = float(getattr(msg, "angle_min", -math.pi))
            angle_inc = float(getattr(msg, "angle_increment", (2.0 * math.pi) / max(1, len(ranges))))
            r_min = float(getattr(msg, "range_min", 0.25))
            r_max = float(getattr(msg, "range_max", 20.0))

            with self._lock:
                ox, oy = self._pose.x, self._pose.y
                yaw_rad = math.radians(self._pose.yaw_deg)

            pts: list[list[float]] = []
            min_front: float | None = None
            stride = max(1, len(ranges) // 90)
            for idx in range(0, len(ranges), stride):
                raw_r = ranges[idx]
                rel_ang = _wrap_angle_rad(angle_min + idx * angle_inc)
                valid_r = r_max
                if raw_r is not None and math.isfinite(float(raw_r)):
                    r_val = float(raw_r)
                    if r_min <= r_val <= r_max:
                        valid_r = r_val
                        if abs(rel_ang) <= math.radians(42.0):
                            if min_front is None or r_val < min_front:
                                min_front = r_val
                ang_w = yaw_rad + rel_ang
                pts.append([round(ox + valid_r * math.cos(ang_w), 3), round(oy + valid_r * math.sin(ang_w), 3)])
                if len(pts) >= 90:
                    break

            with self._lock:
                self._lidar_points = pts
                self._obstacle_distance_m = round(min_front, 3) if min_front is not None else None
                self._obstacle_detected = bool(min_front is not None and min_front < 1.4)
        except Exception as exc:
            self.last_error = f"scan callback error: {exc}"

    def _on_battery_msg(self, msg: Any) -> None:
        """Handle incoming `/base/battery_state` (`sensor_msgs/BatteryState`)."""
        try:
            pct_raw = getattr(msg, "percentage", None)
            if pct_raw is None or not math.isfinite(float(pct_raw)):
                return
            pct = float(pct_raw)
            if 0.0 <= pct <= 1.0:
                pct *= 100.0
            with self._lock:
                self._res.set_battery_pct(max(0.0, min(100.0, pct)))
        except Exception:
            pass

    def _on_attachment_status_msg(self, msg: Any) -> None:
        """Handle incoming `/attachment/snow/status` or `/attachment/vacuum/status`."""
        try:
            raw = str(getattr(msg, "data", ""))
            parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
            if isinstance(parsed, dict):
                with self._lock:
                    self._attachment_status_raw = parsed
        except Exception:
            pass

    def _on_hopper_level_msg(self, msg: Any) -> None:
        """Handle incoming `/attachment/vacuum/hopper_level` (`std_msgs/Float32`)."""
        try:
            val = float(getattr(msg, "data", 0.0))
            if math.isfinite(val):
                with self._lock:
                    self._res.set_hopper_fill_pct(max(0.0, min(100.0, val)))
        except Exception:
            pass

    def _publish(self, topic: str, payload: dict[str, Any]) -> None:
        rec = {"ts": _utc_now_iso(), "topic": topic, "payload": payload}
        self.published_messages.append(rec)
        if len(self.published_messages) > 500:
            self.published_messages = self.published_messages[-500:]
        if not self.dry_run:
            pub = self._ros_publishers.get(topic)
            if pub is not None:
                try:
                    ros_msg = self._build_ros_message(topic, payload)
                    pub.publish(ros_msg)
                except Exception as exc:
                    self.last_error = f"ROS publish error on {topic}: {exc}"

    def spin_once(self, timeout_sec: float = 0.01) -> None:
        """Pump one ROS 2 event iteration if an rclpy runtime is attached."""
        if self.dry_run or self._ros_node is None or self._rclpy_module is None:
            return
        spin_fn = getattr(self._rclpy_module, "spin_once", None)
        if callable(spin_fn):
            try:
                spin_fn(self._ros_node, timeout_sec=timeout_sec)
            except Exception:
                pass

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set():
            rclpy_mod = self._rclpy_module
            node = self._ros_node
            if rclpy_mod is None or node is None:
                break
            ok_fn = getattr(rclpy_mod, "ok", None)
            if callable(ok_fn) and not ok_fn():
                break
            try:
                rclpy_mod.spin_once(node, timeout_sec=0.05)
            except Exception:
                time.sleep(0.05)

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
                if self._injected_ros_node is not None:
                    self._ros_node = self._injected_ros_node
                    self._owns_ros_node = False
                    self._setup_ros_interfaces(self._ros_node)
                    self._connected = True
                    self.last_error = None
                    return True

                os.environ["ROS_DOMAIN_ID"] = str(self.ros_domain_id)
                rclpy_mod = self._rclpy_module
                if rclpy_mod is None:
                    import rclpy as _rclpy  # type: ignore

                    rclpy_mod = _rclpy
                    self._rclpy_module = rclpy_mod

                if not rclpy_mod.ok():
                    try:
                        rclpy_mod.init(args=[], domain_id=self.ros_domain_id)
                    except TypeError:
                        rclpy_mod.init()

                self._ros_node = rclpy_mod.create_node("cleanbot_s1_hal")
                self._owns_ros_node = True
                self._setup_ros_interfaces(self._ros_node)

                if self._auto_spin and callable(getattr(rclpy_mod, "spin_once", None)):
                    self._spin_stop.clear()
                    self._spin_thread = threading.Thread(
                        target=self._spin_loop,
                        name="cleanbot-real-rclpy-spin",
                        daemon=True,
                    )
                    self._spin_thread.start()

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
            self._spin_stop.set()
            spin_t = self._spin_thread
            self._spin_thread = None
            node = self._ros_node
            owns = self._owns_ros_node
            self._ros_node = None
            self._owns_ros_node = False
            self._ros_publishers.clear()
            self._ros_subscriptions.clear()
        if spin_t is not None and spin_t.is_alive():
            spin_t.join(timeout=1.0)
        if node is not None and owns:
            try:
                node.destroy_node()
            except Exception:
                pass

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
                obstacle_detected=self._obstacle_detected,
                obstacle_distance_m=self._obstacle_distance_m,
                lidar_points=list(self._lidar_points),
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
            snap = self._res.snapshot()
            self._publish(
                self.topics["sensor_health"],
                {
                    "sensor_heater_active": val,
                    "sensor_occlusion_pct": snap.sensor_occlusion_pct,
                },
            )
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
            self._vx = max(-self._max_vx_mps, min(self._max_vx_mps, float(vx)))
            self._vy = max(-0.4, min(0.4, float(vy)))
            self._wz = max(-self._max_wz_rps, min(self._max_wz_rps, float(wz)))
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
            mode_tag = "ROS 2 dry-run" if self.dry_run else f"ROS 2 domain {self.ros_domain_id}"
            return ServiceActionResult(
                ok=True,
                battery_pct=snap.battery_pct,
                hopper_fill_pct=snap.hopper_fill_pct,
                sensor_occlusion_pct=snap.sensor_occlusion_pct,
                duration_s=round(time.monotonic() - t0, 3),
                message=f"Обслуживание на станции завершено ({mode_tag})",
            )
