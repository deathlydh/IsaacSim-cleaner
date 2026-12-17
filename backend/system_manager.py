"""SystemManager: coordinates active HAL mode, site/module swaps, lighting, and Isaac Sim auto-watch."""
from __future__ import annotations

import inspect
import math
import os
import socket
import threading
from typing import Any
import uuid

from adapters.base import AttachmentType, CleanerHAL
from adapters.mock_cleaner import MockCleanerAdapter
from adapters.real_cleaner import RealCleanerAdapter
from adapters.sim_cleaner import SimCleanerAdapter
from backend.blackbox import MissionBlackbox
from backend.database import DataService
from backend.process_orchestrator import ProcessOrchestrator, VALID_SERVICES
from mission._fallbacks import CV_REAL_LOADED, PLANNER_REAL_LOADED, SIM_REAL_LOADED, load_site_config
from mission.manager import MissionManager

try:
    from adapters.ros2_nav2_bridge import Ros2Nav2Bridge  # type: ignore[import-not-found]
except ImportError:
    Ros2Nav2Bridge = None  # type: ignore[assignment]


VALID_NAV_ENGINES = ("python_a_star", "ros2_nav2")
VALID_DEEP_SNOW_MODES = ("normal", "deep_snow_bite", "deep_snow_wall")
VALID_CAMERAS = ("front", "left", "right", "floor")


def _call_adapter_hook(fn: Any, **kwargs: Any) -> Any:
    """Call an optional adapter/bridge method passing only kwargs accepted by its signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def _wrap_angle_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


class SystemManager:
    """Manages Mock / Isaac Sim / Real CleanBot adapter lifecycle, site swaps, and :8227 auto-switch."""

    def __init__(
        self,
        *,
        db: DataService,
        mission_manager: MissionManager,
        mock_adapter: MockCleanerAdapter,
        sim_adapter: SimCleanerAdapter | None = None,
        real_adapter: RealCleanerAdapter | None = None,
        auto_isaac: bool = False,
        auto_monitor_interval_s: float = 2.0,
        probe_timeout_s: float = 0.35,
        initial_nav_engine: str | None = None,
        process_orchestrator: ProcessOrchestrator | None = None,
        blackbox: MissionBlackbox | None = None,
        camera_manager: Any | None = None,
        allow_real_spawn: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.db = db
        self.mission_manager = mission_manager
        self.mock_adapter = mock_adapter
        self.sim_adapter = sim_adapter or SimCleanerAdapter(site_id=mock_adapter.get_telemetry().site_id)
        self.real_adapter = real_adapter or RealCleanerAdapter(site_id=mock_adapter.get_telemetry().site_id, dry_run=True)
        self.blackbox: MissionBlackbox | None = blackbox
        self.camera_manager: Any | None = camera_manager

        self._active_mode: str = "mock"
        self._active_camera: str = "front"
        self._isaac_connected: bool = False
        self._auto_isaac_enabled: bool = bool(auto_isaac)
        self._auto_monitor_interval_s: float = max(0.05, float(auto_monitor_interval_s))
        self._probe_timeout_s: float = max(0.05, float(probe_timeout_s))
        self._user_pinned_mock: bool = False
        self._isaac_starting: bool = bool(auto_isaac)
        self._isaac_auto_switched: bool = False
        self._auto_switch_attempted_online: bool = False
        self._pedestrian_running: bool = False

        raw_nav = (initial_nav_engine or os.environ.get("CLEANBOT_NAV_ENGINE", "python_a_star")).strip().lower()
        eff_nav = raw_nav if raw_nav in VALID_NAV_ENGINES else "python_a_star"
        self._nav_engine: str = eff_nav
        self._requested_nav_engine: str = eff_nav
        self._nav2_wsl_connected: bool = False
        self._auto_nav2_enabled: bool = bool(eff_nav == "ros2_nav2")
        self._nav2_starting: bool = False
        self._nav2_auto_switched: bool = False
        self._nav2_bridge: Any | None = None
        if Ros2Nav2Bridge is not None:
            try:
                self._nav2_bridge = Ros2Nav2Bridge()
            except Exception:
                self._nav2_bridge = None

        self._crowd_pedestrians: list[dict[str, Any]] = []
        self._crowd_managed_locally: bool = False
        self._deep_snow_hazards: list[dict[str, Any]] = []
        self._deep_snow_managed_locally: bool = False

        self._apply_nav_engine_to_adapters(eff_nav)

        if process_orchestrator is not None:
            self.process_orchestrator = process_orchestrator
            self.process_orchestrator.set_callbacks(
                on_service_started=self._on_service_started,
                on_service_stopped=self._on_service_stopped,
                auto_attach_provider=self._get_auto_attach_state,
                nav2_probe=self._probe_nav2_for_orchestrator,
                isaac_host=self.sim_adapter.cfg.host,
                isaac_kit_port=self.sim_adapter.cfg.kit_port,
                isaac_camera_port=self.sim_adapter.cfg.camera_port,
            )
        else:
            self.process_orchestrator = ProcessOrchestrator(
                allow_real_spawn=allow_real_spawn,
                isaac_host=self.sim_adapter.cfg.host,
                isaac_kit_port=self.sim_adapter.cfg.kit_port,
                isaac_camera_port=self.sim_adapter.cfg.camera_port,
                nav2_probe=self._probe_nav2_for_orchestrator,
                probe_timeout_s=self._probe_timeout_s,
                on_service_started=self._on_service_started,
                on_service_stopped=self._on_service_stopped,
                auto_attach_provider=self._get_auto_attach_state,
            )

        self._last_probe: dict[str, Any] = {
            "reachable": False,
            "kit_tcp_ok": False,
            "camera_http_ok": False,
            "host": self.sim_adapter.cfg.host,
            "kit_port": self.sim_adapter.cfg.kit_port,
            "camera_port": self.sim_adapter.cfg.camera_port,
            "error": "Ожидание запуска NVIDIA Isaac Sim 6.1 (:8227)..." if auto_isaac else "Not probed yet",
        }

        self._monitor_stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        if self._auto_isaac_enabled:
            self._ensure_monitor_thread_unlocked()

    @property
    def active_adapter(self) -> CleanerHAL:
        with self._lock:
            return self.mission_manager.adapter

    def _ensure_monitor_thread_unlocked(self) -> None:
        if self._monitor_stop_event.is_set():
            return
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self._monitor_thread = threading.Thread(
            target=self._monitor_isaac_loop,
            name="cleanbot-isaac-watcher",
            daemon=True,
        )
        self._monitor_thread.start()

    def _get_auto_attach_state(self) -> dict[str, bool]:
        with self._lock:
            return {
                "isaac_active": bool(self._active_mode == "isaac" and self._isaac_connected),
                "nav2_active": bool(self._nav_engine == "ros2_nav2" and self._nav2_wsl_connected),
            }

    def _on_service_started(self, service: str) -> None:
        with self._lock:
            if service == "isaac_sim":
                self._user_pinned_mock = False
                self._auto_isaac_enabled = True
                self._isaac_starting = True
                self._auto_switch_attempted_online = False
                self._ensure_monitor_thread_unlocked()
            elif service == "wsl_nav2":
                self._auto_nav2_enabled = True
                self._nav2_starting = True
                self._ensure_monitor_thread_unlocked()

    def _on_service_stopped(self, service: str) -> None:
        with self._lock:
            if service == "isaac_sim":
                self._isaac_starting = False
            elif service == "wsl_nav2":
                self._nav2_starting = False
                self._auto_nav2_enabled = False
                self._nav2_wsl_connected = False

    def _is_watcher_alive_unlocked(self) -> bool:
        return bool(
            self._auto_isaac_enabled
            and self._monitor_thread is not None
            and self._monitor_thread.is_alive()
            and not self._monitor_stop_event.is_set()
        )

    def _quick_camera_tcp_check(self) -> bool:
        timeout_s = min(0.15, self._probe_timeout_s)
        try:
            with socket.create_connection(
                (self.sim_adapter.cfg.host, int(self.sim_adapter.cfg.camera_port)),
                timeout=timeout_s,
            ):
                return True
        except OSError:
            return False

    def _monitor_isaac_loop(self) -> None:
        initial_delay = min(0.25, self._auto_monitor_interval_s)
        if self._monitor_stop_event.wait(timeout=initial_delay):
            return
        while not self._monitor_stop_event.is_set():
            try:
                with self._lock:
                    watch_isaac = bool(self._auto_isaac_enabled)
                    watch_nav2 = bool(self._auto_nav2_enabled or self._nav2_starting)
                if watch_isaac:
                    self._monitor_isaac_once()
                if watch_nav2:
                    self._monitor_nav2_once()
            except Exception:
                pass
            if self._monitor_stop_event.wait(timeout=self._auto_monitor_interval_s):
                break

    def _check_nav2_health_for_monitor(self) -> bool:
        if self.process_orchestrator.has_custom_probe("wsl_nav2"):
            return bool(self.process_orchestrator.probe_service_health("wsl_nav2"))
        return bool(self._probe_nav2_bridge())

    def _monitor_nav2_once(self) -> dict[str, Any]:
        """Single non-blocking health probe for WSL2 ROS 2 Nav2; auto-switches nav_engine when online."""
        connected = self._check_nav2_health_for_monitor()
        if not connected:
            with self._lock:
                self._nav2_wsl_connected = False
                starting = bool(self._nav2_starting)
            return {"connected": False, "auto_switched": False, "nav2_starting": starting}

        if self._nav2_bridge is not None and not self.process_orchestrator.has_custom_probe("wsl_nav2"):
            start_fn = getattr(self._nav2_bridge, "start", None)
            if callable(start_fn):
                try:
                    start_fn()
                except Exception:
                    pass

        auto_switched = False
        with self._lock:
            if self._monitor_stop_event.is_set() or not (self._auto_nav2_enabled or self._nav2_starting):
                return {"connected": True, "auto_switched": False, "nav2_starting": False}
            already_active = bool(self._nav_engine == "ros2_nav2" and self._nav2_wsl_connected)
            self._nav2_wsl_connected = True
            self._nav2_starting = False
            if not already_active:
                self._requested_nav_engine = "ros2_nav2"
                self._nav_engine = "ros2_nav2"
                self._nav2_auto_switched = True
                self._apply_nav_engine_to_adapters("ros2_nav2")
                auto_switched = True

        if auto_switched and not self._monitor_stop_event.is_set():
            self.db.record_event(
                category="system",
                severity="info",
                code="NAV2_AUTO_CONNECTED",
                message=(
                    "WSL2 ROS 2 Nav2 (UDP :19610/:19611) онлайн — навигационный движок "
                    "автоматически переключён на ROS 2 Nav2"
                ),
                actor="system_auto",
                payload={
                    "nav_engine": "ros2_nav2",
                    "requested_nav_engine": "ros2_nav2",
                    "nav2_wsl_connected": True,
                    "auto_switched": True,
                },
            )
        return {"connected": True, "auto_switched": auto_switched, "nav2_starting": False}

    def _monitor_isaac_once(self) -> dict[str, Any]:
        """Single non-blocking ping check on :8227; auto-switches mock -> isaac when Kit comes online."""
        ping = self.sim_adapter.kit.send_command("ping", timeout_s=self._probe_timeout_s)
        reachable = isinstance(ping, dict) and bool(ping.get("ok"))

        if not reachable:
            with self._lock:
                self._isaac_connected = False
                self._auto_switch_attempted_online = False
                self._isaac_starting = bool(
                    self._auto_isaac_enabled and not self._user_pinned_mock and self._active_mode == "mock"
                )
                self._last_probe = {
                    "reachable": False,
                    "kit_tcp_ok": False,
                    "camera_http_ok": False,
                    "host": self.sim_adapter.cfg.host,
                    "kit_port": self.sim_adapter.cfg.kit_port,
                    "camera_port": self.sim_adapter.cfg.camera_port,
                    "error": (ping.get("error") if isinstance(ping, dict) else None)
                    or "Isaac Sim (:8227) ещё запускается",
                }
                starting = self._isaac_starting
            return {"reachable": False, "auto_switched": False, "isaac_starting": starting}

        with self._lock:
            self._isaac_connected = True
            self._isaac_starting = False
            self._last_probe = {
                "reachable": True,
                "kit_tcp_ok": True,
                "camera_http_ok": bool(self._last_probe.get("camera_http_ok", False)),
                "host": self.sim_adapter.cfg.host,
                "kit_port": self.sim_adapter.cfg.kit_port,
                "camera_port": self.sim_adapter.cfg.camera_port,
                "error": None,
            }
            should_auto_switch = (
                self._auto_isaac_enabled
                and self._active_mode == "mock"
                and not self._user_pinned_mock
                and not self._auto_switch_attempted_online
                and not self.mission_manager.is_running()
                and not self._monitor_stop_event.is_set()
            )
            if should_auto_switch:
                self._auto_switch_attempted_online = True

        auto_switched = False
        if should_auto_switch:
            auto_switched = self._auto_switch_to_isaac()

        return {"reachable": True, "auto_switched": auto_switched, "isaac_starting": False}

    def _auto_switch_to_isaac(self) -> bool:
        """Connect SimCleanerAdapter, sync active site/attachment/lighting, and emit ISAAC_AUTO_CONNECTED."""
        if self._monitor_stop_event.is_set():
            return False

        connected = bool(self.sim_adapter.connect())
        if not connected:
            with self._lock:
                self._isaac_connected = False
                self._auto_switch_attempted_online = False
                self._isaac_starting = bool(
                    self._auto_isaac_enabled and not self._user_pinned_mock and self._active_mode == "mock"
                )
            return False

        cam_ok = self._quick_camera_tcp_check()

        with self._lock:
            if (
                self._monitor_stop_event.is_set()
                or self._user_pinned_mock
                or self._active_mode != "mock"
                or self.mission_manager.is_running()
            ):
                if self._active_mode != "isaac":
                    try:
                        self.sim_adapter.disconnect()
                    except Exception:
                        pass
                return False

            cur_tel = self.active_adapter.get_telemetry()
            cur_site = cur_tel.site_id
            cur_att = cur_tel.attachment_type
            cur_lighting = str(getattr(self.active_adapter, "get_lighting", lambda: "day")())

            self.sim_adapter.set_site(cur_site)
            self.sim_adapter.set_attachment(cur_att)
            self.sim_adapter.set_lighting(cur_lighting)
            self._sync_camera_to_adapter_unlocked(self.sim_adapter, self._active_camera)

            self._active_mode = "isaac"
            self._isaac_connected = True
            self._isaac_starting = False
            self._isaac_auto_switched = True
            self._last_probe = {
                "reachable": True,
                "kit_tcp_ok": True,
                "camera_http_ok": cam_ok,
                "host": self.sim_adapter.cfg.host,
                "kit_port": self.sim_adapter.cfg.kit_port,
                "camera_port": self.sim_adapter.cfg.camera_port,
                "error": None,
            }
            self.mission_manager.set_adapter(self.sim_adapter)

        if not self._monitor_stop_event.is_set():
            self.db.record_event(
                category="system",
                severity="info",
                code="ISAAC_AUTO_CONNECTED",
                message=(
                    f"Isaac Sim 6.1 ({self.sim_adapter.cfg.host}:{self.sim_adapter.cfg.kit_port}) онлайн — "
                    f"SCADA автоматически переключена в режим 3D (локация: {cur_site}, модуль: {cur_att})"
                ),
                actor="system_auto",
                payload={
                    "mode": "isaac",
                    "auto_switched": True,
                    "isaac_connected": True,
                    "camera_http_ok": cam_ok,
                    "site_id": cur_site,
                    "attachment_type": cur_att,
                    "lighting": cur_lighting,
                    "host": self.sim_adapter.cfg.host,
                    "kit_port": self.sim_adapter.cfg.kit_port,
                },
            )
        return True

    def _apply_nav_engine_to_adapters(self, nav_engine: str) -> None:
        for obj in (self.mock_adapter, self.sim_adapter, self.real_adapter, self.mission_manager):
            fn = getattr(obj, "set_nav_engine", None)
            if callable(fn):
                try:
                    _call_adapter_hook(
                        fn,
                        nav_engine=nav_engine,
                        engine=nav_engine,
                        nav2_bridge=self._nav2_bridge,
                    )
                except Exception:
                    pass

    def _probe_nav2_for_orchestrator(self) -> bool:
        """Safe Nav2 healthcheck for ProcessOrchestrator: avoids wsl.exe subprocess when real spawn is disabled."""
        if self.process_orchestrator.allow_real_spawn:
            return self._probe_nav2_bridge()
        # In test/offline mode (allow_real_spawn=False), honor injected mock bridges without invoking wsl.exe
        if self._nav2_bridge is not None and (
            Ros2Nav2Bridge is None or not isinstance(self._nav2_bridge, Ros2Nav2Bridge)
        ):
            return self._probe_nav2_bridge()
        if self._nav2_bridge is not None and callable(getattr(self._nav2_bridge, "is_connected", None)):
            try:
                return bool(self._nav2_bridge.is_connected())
            except Exception:
                return False
        return False

    def _probe_nav2_bridge(self) -> bool:
        """Probe optional WSL2 ROS 2 Nav2 bridge without crashing when module or relay is absent."""
        candidates: list[Any] = []
        ad = self.active_adapter
        for attr in ("probe_nav2", "probe_nav2_bridge"):
            fn = getattr(ad, attr, None)
            if callable(fn):
                candidates.append(fn)
        ad_bridge = getattr(ad, "nav2_bridge", None)
        if ad_bridge is not None and callable(getattr(ad_bridge, "probe", None)):
            candidates.append(ad_bridge.probe)
        if self._nav2_bridge is not None and callable(getattr(self._nav2_bridge, "probe", None)):
            candidates.append(self._nav2_bridge.probe)

        for probe_fn in candidates:
            try:
                res = _call_adapter_hook(probe_fn, timeout_s=self._probe_timeout_s)
                if isinstance(res, bool):
                    return res
                if isinstance(res, dict):
                    return bool(res.get("connected", res.get("reachable", res.get("ok", False))))
                return bool(res)
            except Exception:
                continue
        return False

    @staticmethod
    def _normalize_pedestrians(raw_items: Any, pose: Any | None = None) -> list[dict[str, Any]]:
        if not isinstance(raw_items, (list, tuple)):
            return []
        rx = float(getattr(pose, "x", 0.0)) if pose is not None else None
        ry = float(getattr(pose, "y", 0.0)) if pose is not None else None
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_items):
            if isinstance(item, dict):
                pid = str(item.get("id") or f"ped_{idx + 1}")
                px = float(item.get("x", 0.0))
                py = float(item.get("y", 0.0))
                yaw = float(item.get("yaw_deg", 0.0))
                dist_raw = item.get("distance_m")
                active = bool(item.get("active", True))
            else:
                pid = str(getattr(item, "id", f"ped_{idx + 1}"))
                px = float(getattr(item, "x", 0.0))
                py = float(getattr(item, "y", 0.0))
                yaw = float(getattr(item, "yaw_deg", 0.0))
                dist_raw = getattr(item, "distance_m", None)
                active = bool(getattr(item, "active", True))
            if dist_raw is not None:
                dist: float | None = round(float(dist_raw), 2)
            elif rx is not None and ry is not None:
                dist = round(math.hypot(px - rx, py - ry), 2)
            else:
                dist = None
            out.append({
                "id": pid,
                "x": round(px, 3),
                "y": round(py, 3),
                "yaw_deg": round(yaw, 2),
                "distance_m": dist,
                "active": active,
            })
        return out

    @staticmethod
    def _normalize_deep_snow_hazards(raw_items: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_items, (list, tuple)):
            return []
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_items):
            if isinstance(item, dict):
                hid = str(item.get("id") or f"deep_snow_{idx + 1}")
                hx = float(item.get("x", 0.0))
                hy = float(item.get("y", 0.0))
                radius_m = float(item.get("radius_m", 1.15))
                depth_m = float(item.get("depth_m", 0.50))
                raw_kind = str(item.get("kind") or ("wall" if depth_m >= 0.80 else "drift")).strip().lower()
            else:
                hid = str(getattr(item, "id", f"deep_snow_{idx + 1}"))
                hx = float(getattr(item, "x", 0.0))
                hy = float(getattr(item, "y", 0.0))
                radius_m = float(getattr(item, "radius_m", 1.15))
                depth_m = float(getattr(item, "depth_m", 0.50))
                raw_kind = str(getattr(item, "kind", "wall" if depth_m >= 0.80 else "drift")).strip().lower()
            kind = "wall" if raw_kind in ("wall", "deep_snow_wall") else "drift"
            out.append({
                "id": hid,
                "x": round(hx, 3),
                "y": round(hy, 3),
                "radius_m": round(max(0.2, radius_m), 2),
                "depth_m": round(max(0.05, depth_m), 2),
                "kind": kind,
            })
        return out

    def _collect_stage5_telemetry_unlocked(
        self,
        tel: Any,
        robot_dict: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Defensively resolve all Stage 5 telemetry fields from adapter/telemetry + local SystemManager state."""
        r = robot_dict or {}
        pose = getattr(tel, "pose", None)
        ad = self.active_adapter

        # 1. Pedestrians & crowd_count
        raw_peds = r.get("pedestrians")
        if not isinstance(raw_peds, list) or len(raw_peds) == 0:
            tel_peds = getattr(tel, "pedestrians", None)
            if isinstance(tel_peds, (list, tuple)) and len(tel_peds) > 0:
                raw_peds = tel_peds
            else:
                getter = getattr(ad, "get_pedestrians", None)
                if callable(getter):
                    try:
                        got = getter()
                        if isinstance(got, (list, tuple)) and len(got) > 0:
                            raw_peds = got
                    except Exception:
                        pass

        if isinstance(raw_peds, (list, tuple)) and len(raw_peds) > 0:
            pedestrians = self._normalize_pedestrians(raw_peds, pose)
            peds_from_adapter = True
        elif self._crowd_managed_locally and self._crowd_pedestrians:
            # Recompute distance_m dynamically against current robot pose
            peds_copy = [dict(p, distance_m=None) for p in self._crowd_pedestrians]
            pedestrians = self._normalize_pedestrians(peds_copy, pose)
            peds_from_adapter = False
        else:
            pedestrians = []
            peds_from_adapter = False

        raw_crowd = r.get("crowd_count") if "crowd_count" in r else getattr(tel, "crowd_count", None)
        active_ped_count = sum(1 for p in pedestrians if p.get("active", True))
        if peds_from_adapter and raw_crowd is not None:
            crowd_count = max(0, min(5, int(raw_crowd)))
        elif not peds_from_adapter and active_ped_count > 0:
            crowd_count = max(0, min(5, active_ped_count))
        elif raw_crowd is not None:
            crowd_count = max(0, min(5, int(raw_crowd)))
        else:
            crowd_count = max(0, min(5, active_ped_count))

        # 2. Deep snow hazards
        raw_hazards = r.get("deep_snow_hazards")
        if not isinstance(raw_hazards, list) or len(raw_hazards) == 0:
            tel_hazards = getattr(tel, "deep_snow_hazards", None)
            if isinstance(tel_hazards, (list, tuple)) and len(tel_hazards) > 0:
                raw_hazards = tel_hazards
            else:
                h_getter = getattr(ad, "get_deep_snow_hazards", None)
                if callable(h_getter):
                    try:
                        got_h = h_getter()
                        if isinstance(got_h, (list, tuple)) and len(got_h) > 0:
                            raw_hazards = got_h
                    except Exception:
                        pass

        if isinstance(raw_hazards, (list, tuple)) and len(raw_hazards) > 0:
            deep_snow_hazards = self._normalize_deep_snow_hazards(raw_hazards)
        elif self._deep_snow_managed_locally and self._deep_snow_hazards:
            deep_snow_hazards = self._normalize_deep_snow_hazards(self._deep_snow_hazards)
        else:
            deep_snow_hazards = []

        # 3. deep_snow_mode
        raw_dsm = r.get("deep_snow_mode") if "deep_snow_mode" in r else getattr(tel, "deep_snow_mode", None)
        if isinstance(raw_dsm, str) and raw_dsm in VALID_DEEP_SNOW_MODES:
            deep_snow_mode = raw_dsm
        else:
            deep_snow_mode = "normal"
            if pose is not None and deep_snow_hazards:
                for hz in deep_snow_hazards:
                    dist_h = math.hypot(float(hz["x"]) - float(pose.x), float(hz["y"]) - float(pose.y))
                    if dist_h <= float(hz["radius_m"]) + 1.2:
                        if hz["kind"] == "wall" or float(hz["depth_m"]) >= 0.80:
                            deep_snow_mode = "deep_snow_wall"
                            break
                        deep_snow_mode = "deep_snow_bite"

        # 4. auger_load_pct
        raw_auger_load = r.get("auger_load_pct") if "auger_load_pct" in r else getattr(tel, "auger_load_pct", None)
        if raw_auger_load is not None:
            auger_load_pct = round(max(0.0, min(100.0, float(raw_auger_load))), 1)
        else:
            if getattr(tel, "attachment_type", "") == "snow_plow_auger" and bool(getattr(tel, "auger_active", False)):
                base_load = float(getattr(getattr(tel, "resources", None), "blade_snow_load_pct", 0.0))
                if deep_snow_mode == "deep_snow_wall":
                    base_load = max(base_load, 92.0)
                elif deep_snow_mode == "deep_snow_bite":
                    base_load = max(base_load, 78.0)
                auger_load_pct = round(max(0.0, min(100.0, base_load)), 1)
            else:
                auger_load_pct = 0.0

        # 5. chute_safety_override
        raw_chute_ovr = (
            r.get("chute_safety_override")
            if "chute_safety_override" in r
            else getattr(tel, "chute_safety_override", None)
        )
        if isinstance(raw_chute_ovr, bool):
            chute_safety_override = raw_chute_ovr
        else:
            chute_safety_override = False
            if (
                pose is not None
                and getattr(tel, "attachment_type", "") == "snow_plow_auger"
                and pedestrians
            ):
                throw_world_deg = float(pose.yaw_deg) + float(getattr(tel, "chute_angle_deg", 45.0))
                for ped in pedestrians:
                    if not ped.get("active", True):
                        continue
                    dx = float(ped["x"]) - float(pose.x)
                    dy = float(ped["y"]) - float(pose.y)
                    dist_p = math.hypot(dx, dy)
                    if dist_p <= 4.5:
                        bearing_deg = math.degrees(math.atan2(dy, dx))
                        if abs(_wrap_angle_deg(bearing_deg - throw_world_deg)) <= 35.0:
                            chute_safety_override = True
                            break

        # 6. nav_engine & nav2_wsl_connected
        raw_nav = r.get("nav_engine") if "nav_engine" in r else getattr(tel, "nav_engine", None)
        if isinstance(raw_nav, str) and raw_nav in VALID_NAV_ENGINES:
            nav_engine = raw_nav
        else:
            nav_engine = self._nav_engine

        raw_wsl = (
            r.get("nav2_wsl_connected")
            if "nav2_wsl_connected" in r
            else getattr(tel, "nav2_wsl_connected", None)
        )
        if isinstance(raw_wsl, bool):
            nav2_wsl_connected = raw_wsl or self._nav2_wsl_connected
        else:
            nav2_wsl_connected = bool(self._nav2_wsl_connected)

        return {
            "auger_load_pct": auger_load_pct,
            "deep_snow_mode": deep_snow_mode,
            "crowd_count": crowd_count,
            "chute_safety_override": chute_safety_override,
            "nav_engine": nav_engine,
            "nav2_wsl_connected": nav2_wsl_connected,
            "pedestrians": pedestrians,
            "deep_snow_hazards": deep_snow_hazards,
        }

    def _resolve_cv_backend_active(self) -> str:
        """Defensively determine active CV backend name ('onnx_yolo' vs 'opencv_pixel_v1')."""
        try:
            import cv.pipeline as cv_pipe  # type: ignore[import-not-found]

            getter = getattr(cv_pipe, "get_active_cv_backend_name", None)
            if callable(getter):
                val = str(getter() or "").strip()
                if val:
                    return val
        except Exception:
            pass
        last_cv = getattr(self.mission_manager, "_last_cv", None)
        if isinstance(last_cv, dict):
            for key in ("cv_backend_active", "backend_active", "backend_name", "engine"):
                val = str(last_cv.get(key) or "").strip()
                if val:
                    return val
        return "opencv_pixel_v1"

    def _sync_camera_to_adapter_unlocked(self, adapter: Any, camera: str) -> bool:
        """Forward active camera to an adapter (and Kit :8227 for SimCleanerAdapter if connected)."""
        fn = getattr(adapter, "set_active_camera", None)
        if adapter is self.sim_adapter:
            overridden = callable(fn) and (
                getattr(type(adapter), "set_active_camera", None)
                is not getattr(CleanerHAL, "set_active_camera", None)
            )
            if overridden and callable(fn):
                try:
                    res = fn(camera)
                    if isinstance(res, dict):
                        return bool(res.get("isaac_synced", res.get("ok", False)))
                    return bool(self._isaac_connected or getattr(self.sim_adapter.kit, "connected", False))
                except Exception:
                    return False
            if self._isaac_connected or self._active_mode == "isaac":
                try:
                    resp = self.sim_adapter.kit.send_command("set_active_camera", {"camera": camera})
                    ok = bool(isinstance(resp, dict) and resp.get("ok"))
                    if ok:
                        self._isaac_connected = True
                    return ok
                except Exception:
                    return False
            return False

        if callable(fn):
            try:
                fn(camera)
            except Exception:
                pass
        return False

    def _collect_stage6_telemetry_unlocked(
        self,
        tel: Any,
        robot_dict: dict[str, Any] | None = None,
        mission_id: int | None = None,
    ) -> dict[str, Any]:
        """Defensively resolve Stage 6 telemetry fields (4 cameras, watchdog, 4WD slip, blackbox, CV engine)."""
        r = robot_dict or {}
        ad = self.active_adapter

        raw_cam = r.get("active_camera") if "active_camera" in r else getattr(tel, "active_camera", None)
        if isinstance(raw_cam, str) and raw_cam in VALID_CAMERAS:
            active_camera = raw_cam
        else:
            getter_cam = getattr(ad, "get_active_camera", None)
            got_cam = None
            if callable(getter_cam):
                try:
                    got_cam = getter_cam()
                except Exception:
                    got_cam = None
            active_camera = got_cam if (isinstance(got_cam, str) and got_cam in VALID_CAMERAS) else self._active_camera

        raw_wd_ok = r.get("watchdog_ok") if "watchdog_ok" in r else getattr(tel, "watchdog_ok", None)
        watchdog_ok = bool(raw_wd_ok) if raw_wd_ok is not None else True

        raw_wd_age = r.get("watchdog_age_ms") if "watchdog_age_ms" in r else getattr(tel, "watchdog_age_ms", None)
        watchdog_age_ms = round(max(0.0, float(raw_wd_age)), 1) if raw_wd_age is not None else 0.0

        raw_slip = r.get("wheel_slip_pct") if "wheel_slip_pct" in r else getattr(tel, "wheel_slip_pct", None)
        wheel_slip_pct = round(max(0.0, min(45.0, float(raw_slip))), 1) if raw_slip is not None else 0.0

        eff_mid = mission_id
        if eff_mid is None:
            eff_mid = self.mission_manager.get_active_mission_id()
        if eff_mid is None:
            eff_mid = getattr(self.mission_manager, "_active_mission_id", None)
        blackbox_frames = (
            self.blackbox.get_frame_count(eff_mid)
            if (self.blackbox is not None and eff_mid is not None)
            else 0
        )

        camera_live_rtx = False
        if self._active_mode == "isaac" and self._isaac_connected:
            live_fn = getattr(ad, "is_camera_live_rtx", None)
            if callable(live_fn):
                try:
                    camera_live_rtx = bool(live_fn(active_camera))
                except Exception:
                    camera_live_rtx = False
            else:
                camera_live_rtx = bool(getattr(ad, "camera_live_rtx", False))

        cv_backend_active = self._resolve_cv_backend_active()
        return {
            "active_camera": active_camera,
            "camera_live_rtx": camera_live_rtx,
            "watchdog_ok": watchdog_ok,
            "watchdog_age_ms": watchdog_age_ms,
            "wheel_slip_pct": wheel_slip_pct,
            "blackbox_frames": int(blackbox_frames),
            "cv_backend_active": cv_backend_active,
        }

    def get_telemetry_payload(self) -> dict[str, Any]:
        """Return enriched WS/REST telemetry payload guaranteed to include Stage 5 & Stage 6 fields."""
        payload = self.mission_manager.get_telemetry_payload()
        with self._lock:
            tel = self.active_adapter.get_telemetry()
            robot_dict = payload.setdefault("robot", {})
            stage5 = self._collect_stage5_telemetry_unlocked(tel, robot_dict)
            robot_dict.update(stage5)

            mid = payload.get("mission_id")
            stage6 = self._collect_stage6_telemetry_unlocked(tel, robot_dict, mission_id=mid)
            robot_dict.update({
                "active_camera": stage6["active_camera"],
                "camera_live_rtx": stage6["camera_live_rtx"],
                "watchdog_ok": stage6["watchdog_ok"],
                "watchdog_age_ms": stage6["watchdog_age_ms"],
                "wheel_slip_pct": stage6["wheel_slip_pct"],
                "blackbox_frames": stage6["blackbox_frames"],
            })
            payload["camera_live_rtx"] = stage6["camera_live_rtx"]

            mission_block = payload.setdefault("mission", {})
            if isinstance(mission_block, dict):
                mission_block["id"] = mid
                mission_block["state"] = payload.get("mission_state", "idle")
                mission_block["blackbox_frames"] = stage6["blackbox_frames"]

            cv_dict = payload.setdefault("cv", {})
            if isinstance(cv_dict, dict):
                cam_cv: dict[str, Any] | None = None
                if self.camera_manager is not None and callable(getattr(self.camera_manager, "get_last_analysis", None)):
                    try:
                        cam_cv = self.camera_manager.get_last_analysis(stage6["active_camera"])
                    except Exception:
                        cam_cv = None
                mission_cv_ts_getter = getattr(self.mission_manager, "get_last_cv_timestamp", None)
                if callable(mission_cv_ts_getter):
                    mission_cv_ts = float(mission_cv_ts_getter() or 0.0)
                else:
                    mission_cv_ts = float(getattr(self.mission_manager, "_last_cv_ts", 0.0) or 0.0)
                if isinstance(cam_cv, dict) and float(cam_cv.get("ts_mono", 0.0)) >= mission_cv_ts:
                    cv_dict["last_cleanliness_score"] = float(cam_cv["last_cleanliness_score"])
                    cv_dict["sensor_occlusion_pct"] = round(
                        max(float(cam_cv["sensor_occlusion_pct"]), float(tel.resources.sensor_occlusion_pct)),
                        2,
                    )
                    cv_dict["processing_ms"] = float(cam_cv["processing_ms"])
                    cv_dict["active_detections"] = int(cam_cv["active_detections"])
                    if cam_cv.get("engine"):
                        cv_dict["engine"] = str(cam_cv["engine"])
                cv_dict["backend_active"] = stage6["cv_backend_active"]
                cv_dict["cv_backend_active"] = stage6["cv_backend_active"]
                if not cv_dict.get("engine"):
                    cv_dict["engine"] = stage6["cv_backend_active"]
        return payload

    def clear_local_stage5_hazards(self) -> None:
        """Clear locally managed crowd & deep snow hazards (e.g. on demo reset or site switch)."""
        with self._lock:
            self._crowd_pedestrians = []
            self._crowd_managed_locally = False
            self._deep_snow_hazards = []
            self._deep_snow_managed_locally = False
            self._pedestrian_running = False

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            tel = self.active_adapter.get_telemetry()
            lighting = str(getattr(self.active_adapter, "get_lighting", lambda: "day")())
            active_user = self.db.get_active_user()
            watching = self._is_watcher_alive_unlocked()
            starting = bool(
                self._isaac_starting
                and not self._isaac_connected
                and not self._user_pinned_mock
                and self._active_mode == "mock"
            )
            stage5 = self._collect_stage5_telemetry_unlocked(tel)
            stage6 = self._collect_stage6_telemetry_unlocked(tel)
            nav_fallback_active = bool(
                self._requested_nav_engine == "ros2_nav2" and not stage5["nav2_wsl_connected"]
            )
            return {
                "ok": True,
                "backend_ready": True,
                "cv_ready": True,
                "cv_real_loaded": CV_REAL_LOADED,
                "cv_backend_active": stage6["cv_backend_active"],
                "sim_real_loaded": SIM_REAL_LOADED,
                "planner_real_loaded": PLANNER_REAL_LOADED,
                "isaac_connected": bool(self._isaac_connected),
                "isaac_starting": starting,
                "auto_isaac_watching": watching,
                "isaac_auto_switched": bool(self._isaac_auto_switched),
                "user_pinned_mock": bool(self._user_pinned_mock),
                "pedestrian_running": bool(self._pedestrian_running or stage5["crowd_count"] > 0),
                "active_mode": self._active_mode,
                "active_site_id": tel.site_id,
                "active_attachment_type": tel.attachment_type,
                "active_camera": stage6["active_camera"],
                "camera_live_rtx": stage6["camera_live_rtx"],
                "lighting": lighting,
                "active_user": active_user,
                "outbox_pending": self.mission_manager.outbox.pending_count(),
                "active_mission_id": self.mission_manager.get_active_mission_id(),
                "isaac_probe": dict(self._last_probe),
                "nav_engine": stage5["nav_engine"],
                "requested_nav_engine": self._requested_nav_engine,
                "nav2_wsl_connected": stage5["nav2_wsl_connected"],
                "nav_fallback_active": nav_fallback_active,
                "nav2_starting": bool(self._nav2_starting and not stage5["nav2_wsl_connected"]),
                "nav2_auto_switched": bool(self._nav2_auto_switched),
                "auger_load_pct": stage5["auger_load_pct"],
                "deep_snow_mode": stage5["deep_snow_mode"],
                "crowd_count": stage5["crowd_count"],
                "chute_safety_override": stage5["chute_safety_override"],
                "pedestrians": stage5["pedestrians"],
                "deep_snow_hazards": stage5["deep_snow_hazards"],
                "watchdog_ok": stage6["watchdog_ok"],
                "watchdog_age_ms": stage6["watchdog_age_ms"],
                "wheel_slip_pct": stage6["wheel_slip_pct"],
                "blackbox_frames": stage6["blackbox_frames"],
            }

    def set_active_camera(self, camera: str) -> dict[str, Any]:
        """Switch active camera view across ('front', 'left', 'right', 'floor') and sync with Kit."""
        cam = str(camera or "").strip().lower()
        if cam not in VALID_CAMERAS:
            raise ValueError(f"Unsupported camera: {camera!r}. Valid: {VALID_CAMERAS}")

        with self._lock:
            self._active_camera = cam
            isaac_synced = False
            if self._isaac_connected or self._active_mode == "isaac":
                isaac_synced = self._sync_camera_to_adapter_unlocked(self.sim_adapter, cam)
            if self.active_adapter is not self.sim_adapter:
                self._sync_camera_to_adapter_unlocked(self.active_adapter, cam)
            if self.mock_adapter is not self.active_adapter:
                self._sync_camera_to_adapter_unlocked(self.mock_adapter, cam)

            self.db.record_event(
                category="operator",
                code="CAMERA_SWITCHED",
                message=f"Активная камера переключена на {cam}",
                actor=self.db.get_active_user()["username"],
                payload={"active_camera": cam, "isaac_synced": isaac_synced},
            )
            return {
                "ok": True,
                "active_camera": self._active_camera,
                "cameras": list(VALID_CAMERAS),
                "isaac_synced": isaac_synced,
            }

    def get_services_status(self) -> dict[str, Any]:
        """Return local service orchestrator status (isaac_sim, wsl_nav2, rviz2)."""
        return self.process_orchestrator.get_services_status()

    def start_service(self, service: str) -> dict[str, Any]:
        """Start a local companion service via ProcessOrchestrator and arm background auto-pickup."""
        svc = str(service or "").strip().lower()
        if svc not in VALID_SERVICES:
            raise ValueError(f"Unsupported service: {service!r}. Valid: {VALID_SERVICES}")
        res = self.process_orchestrator.start_service(svc)
        actor = self.db.get_active_user()["username"]
        self.db.record_event(
            category="operator",
            severity="info" if res.get("ok") else "warning",
            code="SERVICE_START_REQUESTED" if res.get("ok") else "SERVICE_START_FAILED",
            message=str(res.get("message") or f"Запуск службы {svc}"),
            actor=actor,
            payload={"service": svc, "ok": bool(res.get("ok"))},
        )
        return res

    def stop_service(self, service: str) -> dict[str, Any]:
        """Stop a local companion service managed by ProcessOrchestrator."""
        svc = str(service or "").strip().lower()
        if svc not in VALID_SERVICES:
            raise ValueError(f"Unsupported service: {service!r}. Valid: {VALID_SERVICES}")
        res = self.process_orchestrator.stop_service(svc)
        actor = self.db.get_active_user()["username"]
        self.db.record_event(
            category="operator",
            severity="info",
            code="SERVICE_STOPPED",
            message=str(res.get("message") or f"Остановка службы {svc}"),
            actor=actor,
            payload={"service": svc, "stopped": bool(res.get("stopped"))},
        )
        return res

    def set_mode(self, mode: str, *, manual: bool = True, actor: str | None = None) -> dict[str, Any]:
        if mode not in ("mock", "isaac", "real_cleanbot"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        with self._lock:
            prev_adapter = self.active_adapter
            cur_site = prev_adapter.get_telemetry().site_id
            cur_att = prev_adapter.get_telemetry().attachment_type
            cur_lighting = str(getattr(prev_adapter, "get_lighting", lambda: "day")())

            if self.mission_manager.is_running() and self.mission_manager.get_active_mission_id() is not None:
                self.mission_manager.cancel_mission(self.mission_manager.get_active_mission_id())  # type: ignore[arg-type]
                self.mission_manager.wait_for_mission(timeout_s=5.0)

            if mode == "mock":
                if prev_adapter is self.sim_adapter and self._isaac_connected:
                    try:
                        self.sim_adapter.disconnect()
                    except Exception:
                        pass
                target: CleanerHAL = self.mock_adapter
                target.connect()
                self._isaac_connected = False
                self._isaac_starting = False
                self._isaac_auto_switched = False
                if manual:
                    self._user_pinned_mock = True
            elif mode == "isaac":
                self._user_pinned_mock = False
                self._isaac_starting = False
                probe = self.sim_adapter.probe()
                self._last_probe = probe
                self._isaac_connected = bool(probe.get("reachable"))
                if self._isaac_connected:
                    self.sim_adapter.connect()
                self._isaac_auto_switched = bool((not manual) and self._isaac_connected)
                target = self.sim_adapter
            else:
                if prev_adapter is self.sim_adapter and self._isaac_connected:
                    try:
                        self.sim_adapter.disconnect()
                    except Exception:
                        pass
                self.real_adapter.connect()
                self._isaac_connected = False
                self._isaac_starting = False
                self._isaac_auto_switched = False
                target = self.real_adapter

            target.set_site(cur_site)
            target.set_attachment(cur_att)
            set_light = getattr(target, "set_lighting", None)
            if callable(set_light):
                set_light(cur_lighting)
            self._sync_camera_to_adapter_unlocked(target, self._active_camera)
            set_nav = getattr(target, "set_nav_engine", None)
            if callable(set_nav):
                try:
                    _call_adapter_hook(
                        set_nav,
                        nav_engine=self._nav_engine,
                        engine=self._nav_engine,
                        nav2_bridge=self._nav2_bridge,
                    )
                except Exception:
                    pass
            self._active_mode = mode
            self.mission_manager.set_adapter(target)
            eff_actor = actor or self.db.get_active_user()["username"]
            self.db.record_event(
                category="system",
                code="SYSTEM_MODE_CHANGED",
                message=f"Режим работы переключён на {mode}",
                actor=eff_actor,
                payload={"mode": mode, "isaac_connected": self._isaac_connected, "manual": manual},
            )
            return self.get_status()

    def set_site(self, site_id: str) -> dict[str, Any]:
        cfg = load_site_config(site_id)
        with self._lock:
            if self.mission_manager.is_running() and self.mission_manager.get_active_mission_id() is not None:
                self.mission_manager.cancel_mission(self.mission_manager.get_active_mission_id())  # type: ignore[arg-type]
                self.mission_manager.wait_for_mission(timeout_s=5.0)

            self.active_adapter.set_site(site_id)
            matching_att = str(cfg.get("attachment_type", AttachmentType.SNOW_PLOW_AUGER.value))
            self.active_adapter.set_attachment(matching_att)
            self._crowd_pedestrians = []
            self._crowd_managed_locally = False
            self._deep_snow_hazards = []
            self._deep_snow_managed_locally = False
            self._pedestrian_running = False
            self.db.set_active_site(site_id)
            self.db.record_event(
                category="system",
                code="SITE_SWITCHED",
                message=f"Активная локация: {cfg['name']} (модуль: {matching_att})",
                actor=self.db.get_active_user()["username"],
                payload={"site_id": site_id, "attachment_type": matching_att},
            )
            return self.get_status()

    def set_attachment(self, attachment_type: str) -> dict[str, Any]:
        with self._lock:
            self.active_adapter.set_attachment(attachment_type)
            self.db.record_event(
                category="system",
                code="ATTACHMENT_SWAPPED",
                message=f"Установлен передний навесной модуль: {attachment_type}",
                actor=self.db.get_active_user()["username"],
                payload={"attachment_type": attachment_type},
            )
            return self.get_status()

    def set_lighting(self, preset: str) -> dict[str, Any]:
        if preset not in ("day", "dusk", "night"):
            raise ValueError(f"Unsupported lighting preset: {preset!r}")
        with self._lock:
            fn = getattr(self.active_adapter, "set_lighting", None)
            if callable(fn):
                fn(preset)
            self.db.update_settings({"lighting": preset}, actor=self.db.get_active_user()["username"])
            self.db.record_event(
                category="system",
                code="LIGHTING_CHANGED",
                message=f"Режим освещения сцены: {preset}",
                actor=self.db.get_active_user()["username"],
                payload={"lighting": preset},
            )
            return self.get_status()

    def probe_isaac(self) -> dict[str, Any]:
        res = dict(self.sim_adapter.probe())
        reachable = bool(res.get("reachable"))
        with self._lock:
            self._last_probe = res
            self._isaac_connected = reachable
            if reachable:
                self._isaac_starting = False
            res["connected"] = reachable
            res["isaac_starting"] = bool(
                self._isaac_starting and not reachable and not self._user_pinned_mock and self._active_mode == "mock"
            )
            res["auto_isaac_watching"] = self._is_watcher_alive_unlocked()
            res.setdefault(
                "message",
                "Isaac Sim 6.1 (:8227) и камера (:8765) отвечают"
                if reachable
                else "Мост Isaac Sim 6.1 (:8227) не обнаружен — запустите Cleaner_Full_3D_Start.bat или start_cleaner_3d.bat",
            )
            st_block = res.get("state")
            if isinstance(st_block, dict) and isinstance(st_block.get("pedestrian"), dict):
                self._pedestrian_running = bool(st_block["pedestrian"].get("running", False))
            res["pedestrian_running"] = bool(self._pedestrian_running)
            return res

    def control_isaac_pedestrian(
        self,
        action: str,
        *,
        speed_mps: float | None = None,
        hold_s: float | None = None,
        loop: bool = True,
    ) -> dict[str, Any]:
        """Start or stop 101-joint Pedestrian01 patrol in live Isaac Sim (:8227) or Mock fallback."""
        act = str(action).strip().lower()
        if act not in ("start", "stop"):
            raise ValueError(f"Unsupported pedestrian action: {action!r}")

        with self._lock:
            isaac_synced = False
            kit_resp: dict[str, Any] | None = None
            if self._isaac_connected or self._active_mode == "isaac":
                if act == "start":
                    params: dict[str, Any] = {"loop": bool(loop)}
                    if speed_mps is not None:
                        params["speed_mps"] = float(speed_mps)
                    if hold_s is not None:
                        params["hold_s"] = float(hold_s)
                    kit_resp = self.sim_adapter.kit.send_command("start_pedestrian_patrol", params)
                else:
                    kit_resp = self.sim_adapter.kit.send_command("stop_pedestrian_patrol")
                isaac_synced = bool(kit_resp.get("ok"))
                if isaac_synced:
                    self._isaac_connected = True

            # Keep Mock stand in sync when Isaac Sim is offline or active_mode == mock
            if self._active_mode == "mock" or not isaac_synced:
                if act == "start":
                    self.mock_adapter.inject_fault("pedestrian_crossing", {"persistent": True, "distance_m": 1.05})
                else:
                    self.mock_adapter.clear_faults()

            self._pedestrian_running = act == "start"
            actor = self.db.get_active_user()["username"]
            self.db.record_event(
                category="operator",
                code="ISAAC_PEDESTRIAN_STARTED" if self._pedestrian_running else "ISAAC_PEDESTRIAN_STOPPED",
                message=(
                    f"Пешеход 3D {'запущен' if self._pedestrian_running else 'остановлен'} "
                    f"({'Isaac Sim :8227' if isaac_synced else 'Mock-стенд'})"
                ),
                actor=actor,
                payload={"action": act, "running": self._pedestrian_running, "isaac_synced": isaac_synced},
            )
            return {
                "ok": True,
                "action": act,
                "running": self._pedestrian_running,
                "isaac_synced": isaac_synced,
                "kit_response": kit_resp,
                "message": (
                    "101-суставный пешеход запущен в 3D-сцене Isaac Sim"
                    if (self._pedestrian_running and isaac_synced)
                    else (
                        "Пешеход остановлен в 3D-сцене Isaac Sim"
                        if ((not self._pedestrian_running) and isaac_synced)
                        else (
                            "Пешеход активирован на карте Mock-стенда (Isaac Sim :8227 офлайн)"
                            if self._pedestrian_running
                            else "Пешеход остановлен на Mock-стенде"
                        )
                    )
                ),
            }

    def spawn_isaac_target(
        self,
        kind: str,
        *,
        x: float | None = None,
        y: float | None = None,
        radius_m: float | None = None,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """Spawn a live snowdrift, ice patch, puddle, or obstacle in Isaac Sim (:8227) & active adapter."""
        valid_kinds = ("dry_snow", "wet_snow", "ice_patch", "large_obstacle", "wet_hazard", "dry_trash")
        kind_s = str(kind).strip()
        if kind_s not in valid_kinds:
            raise ValueError(f"Unsupported target kind: {kind!r}")

        with self._lock:
            tel = self.active_adapter.get_telemetry()
            site_cfg = load_site_config(tel.site_id)
            bounds = site_cfg.get("bounds_m", {})
            x_min = float(bounds.get("x_min", -18.0)) + 1.2
            x_max = float(bounds.get("x_max", 18.0)) - 1.2
            y_min = float(bounds.get("y_min", -12.0)) + 1.2
            y_max = float(bounds.get("y_max", 12.0)) - 1.2

            if x is None or y is None:
                yaw_rad = math.radians(tel.pose.yaw_deg)
                fx = tel.pose.x + math.cos(yaw_rad) * 2.4
                fy = tel.pose.y + math.sin(yaw_rad) * 2.4
                eff_x = round(max(x_min, min(x_max, fx)), 2)
                eff_y = round(max(y_min, min(y_max, fy)), 2)
            else:
                eff_x = round(max(x_min, min(x_max, float(x))), 2)
                eff_y = round(max(y_min, min(y_max, float(y))), 2)

            default_r = 0.45 if kind_s == "large_obstacle" else (0.55 if kind_s in ("wet_hazard", "dry_trash") else 0.90)
            eff_r = max(0.15, min(2.5, float(radius_m) if radius_m is not None else default_r))
            eff_tid = (str(target_id).strip() if target_id else "") or f"live_{kind_s}_{uuid.uuid4().hex[:6]}"

            isaac_synced = False
            if self._isaac_connected or self._active_mode == "isaac":
                resp = self.sim_adapter.kit.send_command(
                    "spawn_target",
                    {"target_id": eff_tid, "kind": kind_s, "x": eff_x, "y": eff_y, "radius_m": eff_r},
                )
                isaac_synced = bool(resp.get("ok"))
                if isaac_synced:
                    self._isaac_connected = True
                # Keep SimCleanerAdapter local target list synchronized
                self.sim_adapter._targets = [t for t in self.sim_adapter._targets if t.get("id") != eff_tid]
                self.sim_adapter._targets.append({
                    "id": eff_tid,
                    "zone_id": site_cfg["zones"][0]["id"],
                    "kind": kind_s,
                    "label": f"Live {kind_s}",
                    "x": eff_x,
                    "y": eff_y,
                    "radius_m": eff_r,
                    "cleared": False,
                    "flagged": False,
                    "bypassed": False,
                })

            if self._active_mode == "mock" or not isaac_synced:
                self.mock_adapter.inject_fault(
                    "spawn_target",
                    {"id": eff_tid, "kind": kind_s, "x": eff_x, "y": eff_y, "radius_m": eff_r, "label": f"Live {kind_s}"},
                )

            actor = self.db.get_active_user()["username"]
            self.db.record_event(
                category="operator",
                code="ISAAC_TARGET_SPAWNED",
                message=(
                    f"Создан объект {kind_s} ({eff_tid}) в ({eff_x:.1f}, {eff_y:.1f}) "
                    f"({'Isaac Sim :8227' if isaac_synced else 'Mock-стенд'})"
                ),
                actor=actor,
                payload={
                    "target_id": eff_tid,
                    "kind": kind_s,
                    "x": eff_x,
                    "y": eff_y,
                    "radius_m": eff_r,
                    "site_id": tel.site_id,
                    "isaac_synced": isaac_synced,
                },
            )
            return {
                "ok": True,
                "target_id": eff_tid,
                "kind": kind_s,
                "x": eff_x,
                "y": eff_y,
                "radius_m": eff_r,
                "site_id": tel.site_id,
                "isaac_synced": isaac_synced,
                "message": (
                    f"Объект {kind_s} добавлен в 3D-сцену Isaac Sim ({eff_x:.1f}, {eff_y:.1f})"
                    if isaac_synced
                    else f"Объект {kind_s} добавлен на карту Mock-стенда ({eff_x:.1f}, {eff_y:.1f})"
                ),
            }

    def set_nav_engine(self, nav_engine: str) -> dict[str, Any]:
        """Switch navigation engine between built-in Python A* and WSL2 ROS 2 Nav2 with clean fallback."""
        req = str(nav_engine).strip().lower()
        if req not in VALID_NAV_ENGINES:
            raise ValueError(f"Unsupported nav_engine: {nav_engine!r}. Valid: {VALID_NAV_ENGINES}")

        connected = self._probe_nav2_bridge()
        if req == "ros2_nav2" and connected and self._nav2_bridge is not None:
            start_fn = getattr(self._nav2_bridge, "start", None)
            if callable(start_fn):
                try:
                    start_fn()
                except Exception:
                    pass
        with self._lock:
            self._nav2_wsl_connected = bool(connected)
            self._requested_nav_engine = req
            self._nav_engine = req
            if req == "python_a_star":
                self._auto_nav2_enabled = False
                self._nav2_starting = False
            else:
                self._auto_nav2_enabled = True
                if connected:
                    self._nav2_starting = False
                else:
                    self._ensure_monitor_thread_unlocked()
            self._apply_nav_engine_to_adapters(req)

            fallback_active = bool(req == "ros2_nav2" and not connected)
            if req == "python_a_star":
                msg = "Навигационный движок переключён на встроенный Python A*"
            elif connected:
                msg = "Активен навигационный стек ROS 2 Nav2 (WSL2 подключён)"
            else:
                msg = (
                    "ROS 2 Nav2 (WSL2) недоступен — выбран режим ros2_nav2 "
                    "с автоматическим резервом Python A*"
                )

            actor = self.db.get_active_user()["username"]
            self.db.record_event(
                category="system",
                severity="warning" if fallback_active else "info",
                code="NAV_ENGINE_CHANGED",
                message=msg,
                actor=actor,
                payload={
                    "nav_engine": self._nav_engine,
                    "requested_nav_engine": self._requested_nav_engine,
                    "nav2_wsl_connected": bool(connected),
                    "fallback_active": fallback_active,
                },
            )
            return {
                "ok": True,
                "nav_engine": self._nav_engine,
                "requested_nav_engine": self._requested_nav_engine,
                "nav2_wsl_connected": bool(connected),
                "fallback_active": fallback_active,
                "message": msg,
            }

    def control_isaac_crowd(
        self,
        action: str,
        *,
        count: int = 4,
        zone_id: str | None = "E1",
        speed_mps: float | None = 0.9,
    ) -> dict[str, Any]:
        """Spawn (1..5 pedestrians) or clear campus crowd in Isaac Sim (:8227) and/or Mock stand."""
        act = str(action).strip().lower()
        if act not in ("spawn", "clear"):
            raise ValueError(f"Unsupported crowd action: {action!r}")

        with self._lock:
            tel = self.active_adapter.get_telemetry()
            site_cfg = load_site_config(tel.site_id)
            zones = site_cfg.get("zones", [])
            eff_zone_cfg = next((z for z in zones if z.get("id") == zone_id), None) or (zones[0] if zones else None)
            eff_zone_id = str(eff_zone_cfg["id"]) if eff_zone_cfg else (zone_id or "E1")
            eff_count = max(1, min(5, int(count))) if act == "spawn" else 0
            eff_speed = round(max(0.2, min(2.5, float(speed_mps))), 2) if speed_mps is not None else 0.9

            isaac_synced = False
            adapter_handled_crowd = False

            if act == "spawn":
                # Build deterministic well-spaced pedestrians inside target zone for fallback/UI parity
                rect = eff_zone_cfg.get("rect_m", [-14.0, -5.0, -8.0, 2.0]) if eff_zone_cfg else [-14.0, -5.0, -8.0, 2.0]
                cx = (float(rect[0]) + float(rect[2])) * 0.5
                cy = (float(rect[1]) + float(rect[3])) * 0.5
                span_x = max(2.0, (float(rect[2]) - float(rect[0])) * 0.34)
                span_y = max(1.8, (float(rect[3]) - float(rect[1])) * 0.34)
                offsets = (
                    (0.0, 0.0, 15.0),
                    (-0.65, 0.45, -45.0),
                    (0.65, -0.45, 135.0),
                    (-0.55, -0.55, 60.0),
                    (0.55, 0.55, -120.0),
                )
                generated_peds: list[dict[str, Any]] = []
                for idx in range(eff_count):
                    ox_f, oy_f, yaw = offsets[idx % len(offsets)]
                    px = round(cx + ox_f * span_x, 2)
                    py = round(cy + oy_f * span_y, 2)
                    dist_m = round(math.hypot(px - float(tel.pose.x), py - float(tel.pose.y)), 2)
                    generated_peds.append({
                        "id": f"ped_{idx + 1}",
                        "x": px,
                        "y": py,
                        "yaw_deg": yaw,
                        "distance_m": dist_m,
                        "active": True,
                    })

                if self._isaac_connected or self._active_mode == "isaac":
                    sim_fn = getattr(self.sim_adapter, "spawn_crowd", None)
                    if callable(sim_fn):
                        res = _call_adapter_hook(
                            sim_fn,
                            count=eff_count,
                            zone_id=eff_zone_id,
                            speed_mps=eff_speed,
                        )
                        adapter_handled_crowd = True
                        if isinstance(res, dict):
                            isaac_synced = bool(res.get("isaac_synced", res.get("ok", False)))
                        else:
                            isaac_synced = bool(res)
                        if isaac_synced:
                            self._isaac_connected = True
                    else:
                        kit_resp = self.sim_adapter.kit.send_command(
                            "spawn_crowd",
                            {"count": eff_count, "zone_id": eff_zone_id, "speed_mps": eff_speed},
                        )
                        isaac_synced = bool(isinstance(kit_resp, dict) and kit_resp.get("ok"))
                        if isaac_synced:
                            self._isaac_connected = True

                if self._active_mode == "mock" or not isaac_synced:
                    mock_fn = getattr(self.mock_adapter, "spawn_crowd", None)
                    if callable(mock_fn):
                        _call_adapter_hook(
                            mock_fn,
                            count=eff_count,
                            zone_id=eff_zone_id,
                            speed_mps=eff_speed,
                        )
                        adapter_handled_crowd = True

                # Check if active adapter already publishes live pedestrians; else use local fallback list
                live_tel = self.active_adapter.get_telemetry()
                live_peds = self._normalize_pedestrians(getattr(live_tel, "pedestrians", None), live_tel.pose)
                if adapter_handled_crowd and live_peds:
                    self._crowd_pedestrians = live_peds
                    self._crowd_managed_locally = False
                    eff_peds = live_peds
                else:
                    self._crowd_pedestrians = generated_peds
                    self._crowd_managed_locally = True
                    eff_peds = generated_peds

                self._pedestrian_running = True
                eff_crowd_count = max(0, min(5, len([p for p in eff_peds if p.get("active", True)])))
                msg = (
                    f"Толпа из {eff_crowd_count} пешеходов добавлена в зону {eff_zone_id} "
                    f"({'Isaac Sim :8227' if isaac_synced else 'Mock-стенд'})"
                )
                self.db.record_event(
                    category="operator",
                    code="ISAAC_CROWD_SPAWNED",
                    message=msg,
                    zone_id=eff_zone_id,
                    actor=self.db.get_active_user()["username"],
                    payload={
                        "action": "spawn",
                        "crowd_count": eff_crowd_count,
                        "zone_id": eff_zone_id,
                        "speed_mps": eff_speed,
                        "isaac_synced": isaac_synced,
                    },
                )
                return {
                    "ok": True,
                    "action": "spawn",
                    "crowd_count": eff_crowd_count,
                    "pedestrians": eff_peds,
                    "isaac_synced": isaac_synced,
                    "message": msg,
                }

            # action == "clear"
            if self._isaac_connected or self._active_mode == "isaac":
                sim_clear = getattr(self.sim_adapter, "clear_crowd", None)
                if callable(sim_clear):
                    res = _call_adapter_hook(sim_clear)
                    if isinstance(res, dict):
                        isaac_synced = bool(res.get("isaac_synced", res.get("ok", False)))
                    else:
                        isaac_synced = bool(res)
                else:
                    kit_resp = self.sim_adapter.kit.send_command("clear_crowd")
                    isaac_synced = bool(isinstance(kit_resp, dict) and kit_resp.get("ok"))
                    if isaac_synced:
                        self._isaac_connected = True

            if self._active_mode == "mock" or not isaac_synced:
                mock_clear = getattr(self.mock_adapter, "clear_crowd", None)
                if callable(mock_clear):
                    _call_adapter_hook(mock_clear)

            self._crowd_pedestrians = []
            self._crowd_managed_locally = False
            self._pedestrian_running = False
            msg = (
                "Толпа пешеходов убрана из 3D-сцены Isaac Sim"
                if isaac_synced
                else "Толпа пешеходов очищена на Mock-стенде"
            )
            self.db.record_event(
                category="operator",
                code="ISAAC_CROWD_CLEARED",
                message=msg,
                actor=self.db.get_active_user()["username"],
                payload={"action": "clear", "crowd_count": 0, "isaac_synced": isaac_synced},
            )
            return {
                "ok": True,
                "action": "clear",
                "crowd_count": 0,
                "pedestrians": [],
                "isaac_synced": isaac_synced,
                "message": msg,
            }

    def control_isaac_deep_snow(
        self,
        action: str,
        *,
        kind: str = "drift",
        x: float | None = None,
        y: float | None = None,
        depth_m: float | None = None,
        radius_m: float | None = None,
    ) -> dict[str, Any]:
        """Spawn or clear deep snow drift (0.50 m) or impassable wall (0.95 m) in Isaac Sim / Mock."""
        act = str(action).strip().lower()
        if act not in ("spawn", "clear"):
            raise ValueError(f"Unsupported deep-snow action: {action!r}")
        kind_s = str(kind).strip().lower()
        if kind_s not in ("drift", "wall"):
            raise ValueError(f"Unsupported deep-snow kind: {kind!r}")

        with self._lock:
            tel = self.active_adapter.get_telemetry()
            site_cfg = load_site_config(tel.site_id)
            bounds = site_cfg.get("bounds_m", {})
            x_min = float(bounds.get("x_min", -18.0)) + 1.2
            x_max = float(bounds.get("x_max", 18.0)) - 1.2
            y_min = float(bounds.get("y_min", -12.0)) + 1.2
            y_max = float(bounds.get("y_max", 12.0)) - 1.2

            isaac_synced = False
            adapter_handled_snow = False

            if act == "spawn":
                default_depth = 0.95 if kind_s == "wall" else 0.50
                default_radius = 1.35 if kind_s == "wall" else 1.15
                eff_depth = round(max(0.15, min(2.0, float(depth_m) if depth_m is not None else default_depth)), 2)
                eff_radius = round(max(0.30, min(3.0, float(radius_m) if radius_m is not None else default_radius)), 2)

                if x is None or y is None:
                    yaw_rad = math.radians(tel.pose.yaw_deg)
                    fx = float(tel.pose.x) + math.cos(yaw_rad) * 2.6
                    fy = float(tel.pose.y) + math.sin(yaw_rad) * 2.6
                    eff_x = round(max(x_min, min(x_max, fx)), 2)
                    eff_y = round(max(y_min, min(y_max, fy)), 2)
                else:
                    eff_x = round(max(x_min, min(x_max, float(x))), 2)
                    eff_y = round(max(y_min, min(y_max, float(y))), 2)

                hazard_id = f"deep_{kind_s}_{uuid.uuid4().hex[:6]}"
                hazard_entry = {
                    "id": hazard_id,
                    "x": eff_x,
                    "y": eff_y,
                    "radius_m": eff_radius,
                    "depth_m": eff_depth,
                    "kind": kind_s,
                }

                if self._isaac_connected or self._active_mode == "isaac":
                    sim_fn = getattr(self.sim_adapter, "spawn_deep_snow", None)
                    if callable(sim_fn):
                        res = _call_adapter_hook(
                            sim_fn,
                            kind=kind_s,
                            x=eff_x,
                            y=eff_y,
                            depth_m=eff_depth,
                            radius_m=eff_radius,
                            hazard_id=hazard_id,
                        )
                        adapter_handled_snow = True
                        if isinstance(res, dict):
                            isaac_synced = bool(res.get("isaac_synced", res.get("ok", False)))
                        else:
                            isaac_synced = bool(res)
                        if isaac_synced:
                            self._isaac_connected = True
                    else:
                        kit_resp = self.sim_adapter.kit.send_command(
                            "spawn_deep_snow",
                            {
                                "id": hazard_id,
                                "kind": kind_s,
                                "x": eff_x,
                                "y": eff_y,
                                "depth_m": eff_depth,
                                "radius_m": eff_radius,
                            },
                        )
                        isaac_synced = bool(isinstance(kit_resp, dict) and kit_resp.get("ok"))
                        if isaac_synced:
                            self._isaac_connected = True

                if self._active_mode == "mock" or not isaac_synced:
                    mock_fn = getattr(self.mock_adapter, "spawn_deep_snow", None)
                    if callable(mock_fn):
                        _call_adapter_hook(
                            mock_fn,
                            kind=kind_s,
                            x=eff_x,
                            y=eff_y,
                            depth_m=eff_depth,
                            radius_m=eff_radius,
                            hazard_id=hazard_id,
                        )
                        adapter_handled_snow = True

                live_tel = self.active_adapter.get_telemetry()
                live_hazards = self._normalize_deep_snow_hazards(getattr(live_tel, "deep_snow_hazards", None))
                if adapter_handled_snow and live_hazards:
                    self._deep_snow_hazards = live_hazards
                    self._deep_snow_managed_locally = False
                    eff_hazards = live_hazards
                else:
                    self._deep_snow_hazards = [h for h in self._deep_snow_hazards if h["id"] != hazard_id]
                    self._deep_snow_hazards.append(hazard_entry)
                    if len(self._deep_snow_hazards) > 20:
                        self._deep_snow_hazards = self._deep_snow_hazards[-20:]
                    self._deep_snow_managed_locally = True
                    eff_hazards = list(self._deep_snow_hazards)

                kind_ru = "Снежный завал (стена)" if kind_s == "wall" else "Глубокий сугроб"
                msg = (
                    f"{kind_ru} {eff_depth:.2f} м создан в ({eff_x:.1f}, {eff_y:.1f}) "
                    f"({'Isaac Sim :8227' if isaac_synced else 'Mock-стенд'})"
                )
                self.db.record_event(
                    category="operator",
                    severity="warning" if kind_s == "wall" else "info",
                    code="ISAAC_DEEP_SNOW_SPAWNED",
                    message=msg,
                    actor=self.db.get_active_user()["username"],
                    payload={
                        "action": "spawn",
                        "kind": kind_s,
                        "depth_m": eff_depth,
                        "radius_m": eff_radius,
                        "x": eff_x,
                        "y": eff_y,
                        "isaac_synced": isaac_synced,
                    },
                )
                return {
                    "ok": True,
                    "action": "spawn",
                    "kind": kind_s,
                    "depth_m": eff_depth,
                    "x": eff_x,
                    "y": eff_y,
                    "hazards": eff_hazards,
                    "isaac_synced": isaac_synced,
                    "message": msg,
                }

            # action == "clear"
            if self._isaac_connected or self._active_mode == "isaac":
                sim_clear = getattr(self.sim_adapter, "clear_deep_snow", None)
                if callable(sim_clear):
                    res = _call_adapter_hook(sim_clear)
                    if isinstance(res, dict):
                        isaac_synced = bool(res.get("isaac_synced", res.get("ok", False)))
                    else:
                        isaac_synced = bool(res)
                else:
                    kit_resp = self.sim_adapter.kit.send_command("clear_deep_snow")
                    isaac_synced = bool(isinstance(kit_resp, dict) and kit_resp.get("ok"))
                    if isaac_synced:
                        self._isaac_connected = True

            if self._active_mode == "mock" or not isaac_synced:
                mock_clear = getattr(self.mock_adapter, "clear_deep_snow", None)
                if callable(mock_clear):
                    _call_adapter_hook(mock_clear)

            self._deep_snow_hazards = []
            self._deep_snow_managed_locally = False
            msg = (
                "Глубокие сугробы и снежные завалы очищены в 3D-сцене Isaac Sim"
                if isaac_synced
                else "Глубокие сугробы и снежные завалы очищены на Mock-стенде"
            )
            self.db.record_event(
                category="operator",
                code="ISAAC_DEEP_SNOW_CLEARED",
                message=msg,
                actor=self.db.get_active_user()["username"],
                payload={"action": "clear", "isaac_synced": isaac_synced},
            )
            return {
                "ok": True,
                "action": "clear",
                "kind": kind_s,
                "depth_m": 0.0,
                "x": None,
                "y": None,
                "hazards": [],
                "isaac_synced": isaac_synced,
                "message": msg,
            }

    def shutdown(self) -> None:
        """Stop background watcher thread cleanly, finalize orchestrator, and disconnect SimCleanerAdapter."""
        self._monitor_stop_event.set()
        mon = self._monitor_thread
        if mon is not None and mon.is_alive() and mon is not threading.current_thread():
            mon.join(timeout=2.0)
        self._monitor_thread = None
        try:
            self.process_orchestrator.shutdown(stop_managed=False)
        except Exception:
            pass
        with self._lock:
            self._isaac_starting = False
            self._nav2_starting = False
            if self._nav2_bridge is not None:
                close_fn = getattr(self._nav2_bridge, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            if self._active_mode == "isaac" and self._isaac_connected:
                try:
                    self.sim_adapter.disconnect()
                except Exception:
                    pass
