"""SystemManager: coordinates active HAL mode, site/module swaps, lighting, and Isaac Sim auto-watch."""
from __future__ import annotations

import socket
import threading
from typing import Any

from adapters.base import AttachmentType, CleanerHAL
from adapters.mock_cleaner import MockCleanerAdapter
from adapters.real_cleaner import RealCleanerAdapter
from adapters.sim_cleaner import SimCleanerAdapter
from backend.database import DataService
from mission._fallbacks import CV_REAL_LOADED, PLANNER_REAL_LOADED, SIM_REAL_LOADED, load_site_config
from mission.manager import MissionManager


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
    ) -> None:
        self._lock = threading.RLock()
        self.db = db
        self.mission_manager = mission_manager
        self.mock_adapter = mock_adapter
        self.sim_adapter = sim_adapter or SimCleanerAdapter(site_id=mock_adapter.get_telemetry().site_id)
        self.real_adapter = real_adapter or RealCleanerAdapter(site_id=mock_adapter.get_telemetry().site_id, dry_run=True)

        self._active_mode: str = "mock"
        self._isaac_connected: bool = False
        self._auto_isaac_enabled: bool = bool(auto_isaac)
        self._auto_monitor_interval_s: float = max(0.05, float(auto_monitor_interval_s))
        self._probe_timeout_s: float = max(0.05, float(probe_timeout_s))
        self._user_pinned_mock: bool = False
        self._isaac_starting: bool = bool(auto_isaac)
        self._isaac_auto_switched: bool = False
        self._auto_switch_attempted_online: bool = False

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
            self._monitor_thread = threading.Thread(
                target=self._monitor_isaac_loop,
                name="cleanbot-isaac-watcher",
                daemon=True,
            )
            self._monitor_thread.start()

    @property
    def active_adapter(self) -> CleanerHAL:
        with self._lock:
            return self.mission_manager.adapter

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
                self._monitor_isaac_once()
            except Exception:
                pass
            if self._monitor_stop_event.wait(timeout=self._auto_monitor_interval_s):
                break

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
            return {
                "ok": True,
                "backend_ready": True,
                "cv_ready": True,
                "cv_real_loaded": CV_REAL_LOADED,
                "sim_real_loaded": SIM_REAL_LOADED,
                "planner_real_loaded": PLANNER_REAL_LOADED,
                "isaac_connected": bool(self._isaac_connected),
                "isaac_starting": starting,
                "auto_isaac_watching": watching,
                "isaac_auto_switched": bool(self._isaac_auto_switched),
                "user_pinned_mock": bool(self._user_pinned_mock),
                "active_mode": self._active_mode,
                "active_site_id": tel.site_id,
                "active_attachment_type": tel.attachment_type,
                "lighting": lighting,
                "active_user": active_user,
                "outbox_pending": self.mission_manager.outbox.pending_count(),
                "active_mission_id": self.mission_manager.get_active_mission_id(),
                "isaac_probe": dict(self._last_probe),
            }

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
            return res

    def shutdown(self) -> None:
        """Stop background :8227 watcher thread cleanly and disconnect SimCleanerAdapter if active."""
        self._monitor_stop_event.set()
        mon = self._monitor_thread
        if mon is not None and mon.is_alive() and mon is not threading.current_thread():
            mon.join(timeout=2.0)
        self._monitor_thread = None
        with self._lock:
            self._isaac_starting = False
            if self._active_mode == "isaac" and self._isaac_connected:
                try:
                    self.sim_adapter.disconnect()
                except Exception:
                    pass
