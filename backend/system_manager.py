"""SystemManager: coordinates active HAL mode, site/module swaps, lighting, and Isaac Sim probe."""
from __future__ import annotations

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
    """Manages Mock / Isaac Sim / Real CleanBot adapter lifecycle and site/attachment switching."""

    def __init__(
        self,
        *,
        db: DataService,
        mission_manager: MissionManager,
        mock_adapter: MockCleanerAdapter,
        sim_adapter: SimCleanerAdapter | None = None,
        real_adapter: RealCleanerAdapter | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.db = db
        self.mission_manager = mission_manager
        self.mock_adapter = mock_adapter
        self.sim_adapter = sim_adapter or SimCleanerAdapter(site_id=mock_adapter.get_telemetry().site_id)
        self.real_adapter = real_adapter or RealCleanerAdapter(site_id=mock_adapter.get_telemetry().site_id, dry_run=True)

        self._active_mode: str = "mock"
        self._isaac_connected: bool = False
        self._last_probe: dict[str, Any] = {
            "reachable": False,
            "kit_tcp_ok": False,
            "camera_http_ok": False,
            "error": "Not probed yet",
        }

    @property
    def active_adapter(self) -> CleanerHAL:
        with self._lock:
            return self.mission_manager.adapter

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            tel = self.active_adapter.get_telemetry()
            lighting = str(getattr(self.active_adapter, "get_lighting", lambda: "day")())
            active_user = self.db.get_active_user()
            return {
                "ok": True,
                "backend_ready": True,
                "cv_ready": True,
                "cv_real_loaded": CV_REAL_LOADED,
                "sim_real_loaded": SIM_REAL_LOADED,
                "planner_real_loaded": PLANNER_REAL_LOADED,
                "isaac_connected": bool(self._isaac_connected),
                "active_mode": self._active_mode,
                "active_site_id": tel.site_id,
                "active_attachment_type": tel.attachment_type,
                "lighting": lighting,
                "active_user": active_user,
                "outbox_pending": self.mission_manager.outbox.pending_count(),
                "active_mission_id": self.mission_manager.get_active_mission_id(),
                "isaac_probe": dict(self._last_probe),
            }

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in ("mock", "isaac", "real_cleanbot"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        with self._lock:
            cur_site = self.active_adapter.get_telemetry().site_id
            cur_att = self.active_adapter.get_telemetry().attachment_type

            if self.mission_manager.is_running() and self.mission_manager.get_active_mission_id() is not None:
                self.mission_manager.cancel_mission(self.mission_manager.get_active_mission_id())  # type: ignore[arg-type]
                self.mission_manager.wait_for_mission(timeout_s=5.0)

            if mode == "mock":
                target: CleanerHAL = self.mock_adapter
                target.connect()
                self._isaac_connected = False
            elif mode == "isaac":
                probe = self.sim_adapter.probe()
                self._last_probe = probe
                self._isaac_connected = bool(probe.get("reachable"))
                if self._isaac_connected:
                    self.sim_adapter.connect()
                target = self.sim_adapter
            else:
                self.real_adapter.connect()
                self._isaac_connected = False
                target = self.real_adapter

            target.set_site(cur_site)
            target.set_attachment(cur_att)
            self._active_mode = mode
            self.mission_manager.set_adapter(target)
            self.db.record_event(
                category="system",
                code="SYSTEM_MODE_CHANGED",
                message=f"Режим работы переключён на {mode}",
                actor=self.db.get_active_user()["username"],
                payload={"mode": mode, "isaac_connected": self._isaac_connected},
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
        with self._lock:
            res = dict(self.sim_adapter.probe())
            reachable = bool(res.get("reachable"))
            self._last_probe = res
            self._isaac_connected = reachable
            res["connected"] = reachable
            res.setdefault(
                "message",
                "Isaac Sim 6.1 (:8227) и камера (:8765) отвечают"
                if reachable
                else "Мост Isaac Sim 6.1 (:8227) не обнаружен — запустите сцену и tools/isaac/start_cleaner.py",
            )
            return res
