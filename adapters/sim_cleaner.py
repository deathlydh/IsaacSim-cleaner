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
from typing import Any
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
from mission._fallbacks import DebrisSceneSimulator, load_robot_config, load_site_config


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
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class SimCleanerConfig:
    host: str = "127.0.0.1"
    kit_port: int = 8227
    camera_port: int = 8765
    timeout_s: float = 1.5
    camera_timeout_s: float = 1.2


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
        led = "red" if self._estop_active else ("amber" if fouled else ("cyan" if self._servicing else ("violet" if attachment_active else ("green" if moving else "blue"))))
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

    def _sync_deck_to_kit_unlocked(self) -> None:
        mods, _, _, _, led = self._compute_modules_unlocked()
        if not self._connected:
            return
        self.kit.send_command(
            "set_cleaning_deck",
            {
                "mode": self._cleaning_mode,
                "active": mods.attachment_active,
                "chute_angle_deg": self._chute_angle_deg,
                "led_color": led,
            },
        )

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

    def _refresh_state_from_kit_unlocked(self) -> None:
        if not self._connected:
            return
        st = self.kit.send_command("get_state")
        if not st.get("ok"):
            return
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
            self._fallback_sim = DebrisSceneSimulator(site_id=site_id, seed=42)
            self._targets = [dict(t, cleared=False, flagged=False, bypassed=False) for t in cfg.get("default_targets", [])]
            att = str(cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
            self._attachment_type = att
            self._cleaning_mode = CleaningMode.IDLE.value
            self._res.reset(battery_pct=96.0, attachment_type=att, environment=str(cfg.get("environment", "outdoor_winter")))
            if self._connected:
                self.kit.send_command("set_site", {"site_id": site_id})
                self.kit.send_command("set_attachment", {"attachment_type": att})
                self._sync_deck_to_kit_unlocked()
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

    def set_coverage_progress(self, cleaned_area_m2: float, coverage_pct: float) -> None:
        with self._lock:
            self._cleaned_area_m2 = round(float(cleaned_area_m2), 2)
            self._coverage_pct = round(float(coverage_pct), 2)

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
    ) -> NavigationResult:
        t0 = time.monotonic()
        with self._lock:
            if self._estop_active:
                return NavigationResult(status="estop", final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg))
            if cleaning_mode is not None:
                self._cleaning_mode = cleaning_mode.value if isinstance(cleaning_mode, CleaningMode) else str(cleaning_mode)
            dist = math.hypot(float(x) - self._pose.x, float(y) - self._pose.y)
            self._vx = 0.45 if dist > 0.05 else 0.0
            self._wz = 0.0
            self._docked = False
            self._sync_deck_to_kit_unlocked()

            if self._connected:
                resp = self.kit.send_command("drive_to_pose", {"x": float(x), "y": float(y), "yaw_deg": float(yaw_deg)}, timeout_s=min(10.0, timeout_s))
                if not resp.get("ok"):
                    self._vx = 0.0
                    self._sync_deck_to_kit_unlocked()
                    return NavigationResult(
                        status="failed",
                        final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                        error_code="KIT_DRIVE_FAILED",
                        error_message=str(resp.get("error") or "drive_to_pose failed"),
                    )

            mods, _, _, _, _ = self._compute_modules_unlocked()
            self._res.step(
                max(0.2, dist / 0.45),
                vx=self._vx,
                wz=0.0,
                cleaning_mode=self._cleaning_mode,
                attachment_active=mods.attachment_active,
            )
            self._pose = RobotPose(float(x), float(y), float(yaw_deg))
            cleared_ids: list[str] = []
            if mods.attachment_active:
                for t in self._targets:
                    if t.get("cleared"):
                        continue
                    tkind = str(t.get("kind", ""))
                    if tkind in ("large_obstacle", "wet_hazard", "ice_patch"):
                        continue
                    if math.hypot(self._pose.x - float(t["x"]), self._pose.y - float(t["y"])) <= float(t.get("radius_m", 0.9)) + 0.45:
                        t["cleared"] = True
                        cleared_ids.append(str(t["id"]))
                        self._res.record_target_cleared(tkind, float(t.get("radius_m", 0.9)), float(t.get("depth_cm", 10.0)))
                        if self._connected:
                            self.kit.send_command("clear_target", {"target_id": str(t["id"])})

            self._vx = 0.0
            self._sync_deck_to_kit_unlocked()
            self._docked = math.hypot(self._pose.x - self._dock_xy[0], self._pose.y - self._dock_xy[1]) <= 0.65
            return NavigationResult(
                status="reached",
                final_pose=RobotPose(self._pose.x, self._pose.y, self._pose.yaw_deg),
                duration_s=round(time.monotonic() - t0, 3),
                cleared_target_ids=cleared_ids,
            )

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
            self._vx = max(-0.95, min(0.95, float(vx)))
            self._vy = max(-0.4, min(0.4, float(vy)))
            self._wz = max(-1.15, min(1.15, float(wz)))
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
            self._servicing = True
            self._sync_deck_to_kit_unlocked()
            if self._connected:
                self.kit.send_command("drive_to_pose", {"x": self._dock_xy[0], "y": self._dock_xy[1], "yaw_deg": 0.0})
            self._pose.x, self._pose.y = self._dock_xy
            self._docked = True
            for _ in range(120):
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
            self._res.set_drain_multiplier(1.0)
            self._res.set_sensor_occlusion(0.0, heater_blocked=False)
            self._res.set_sensor_heater(False)
