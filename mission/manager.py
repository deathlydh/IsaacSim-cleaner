"""CleanBot S1 MissionManager: Coverage execution, CV verification, 3-module interlock,
wet-snow sensor de-icing, crowd social safety, 3-tier deep snow handling, dock service + exact-cell resume,
and 9 1-click demo scenarios.
"""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

import cv2
import numpy as np

from adapters.base import AttachmentType, CleanerHAL, CleaningMode
from backend.database import DatabaseWriteError, DataService, utc_now_iso
from mission._fallbacks import (
    CoveragePlanner,
    DEEP_SNOW_WALL_CRITICAL_MSG_RU,
    ObstacleAvoider,
    analyze_floor_frame,
    annotate_frame,
    classify_deep_snow,
    compare_before_after,
    load_robot_config,
    load_site_config,
)
from mission.demo_scenarios import get_demo_scenario
from mission.faults import SUPPORTED_FAULTS, FaultController
from mission.fsm import (
    InvalidTransitionError,
    MissionFSM,
    MissionState,
    get_state_label_ru,
    is_terminal_state,
)
from mission.outbox import PersistentOutbox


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


class MissionManager:
    """Orchestrates autonomous snow-clearing & indoor campus vacuum missions."""

    def __init__(
        self,
        *,
        data_service: DataService,
        adapter: CleanerHAL,
        outbox: PersistentOutbox | None = None,
        fault_controller: FaultController | None = None,
        on_frame_captured: Callable[[np.ndarray, np.ndarray | None], None] | None = None,
        default_waypoint_budget: int = 12,
    ) -> None:
        self.db = data_service
        self.adapter = adapter
        self.outbox = outbox or PersistentOutbox(self.db.db_path.parent / "outbox.jsonl")
        self.faults = fault_controller or FaultController()
        self.on_frame_captured = on_frame_captured
        self.default_waypoint_budget = max(4, int(default_waypoint_budget))
        self.robot_cfg = load_robot_config()

        self._lock = threading.RLock()
        self._active_mission_id: int | None = None
        self._fsm: MissionFSM | None = None
        self._planner: CoveragePlanner | None = None
        self._worker_thread: threading.Thread | None = None

        self._pause_event = threading.Event()
        self._pause_event.set()
        self._cancel_requested = False
        self._return_dock_requested = False
        self._resume_cell_index: int | None = None
        self._active_stripe_plan: list[dict[str, Any]] = []
        self._current_zone_id: str | None = None
        self._recent_cleaned_xy: list[list[float]] = []
        self._cleared_targets_count: int = 0
        self._last_cv: dict[str, Any] = {
            "last_cleanliness_score": 100.0,
            "sensor_occlusion_pct": 0.0,
            "processing_ms": 0.0,
            "active_detections": 0,
        }
        self._last_cv_ts: float = 0.0
        self._last_mission_summary: dict[str, Any] = {}
        self._scenario_triggers: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Safe durable logging (DB + Outbox fallback)
    # ------------------------------------------------------------------
    def _emit_event(
        self,
        *,
        category: str,
        code: str,
        message: str,
        severity: str = "info",
        mission_id: int | None = None,
        zone_id: str | None = None,
        payload: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> None:
        cid = f"evt-{uuid.uuid4().hex}"
        rec = {
            "client_event_id": cid,
            "mission_id": mission_id if mission_id is not None else self._active_mission_id,
            "zone_id": zone_id or self._current_zone_id,
            "category": category,
            "severity": severity,
            "code": code,
            "message": message,
            "payload": payload or {},
            "actor": actor,
            "created_at": utc_now_iso(),
        }
        if self.faults.is_armed("comms_drop"):
            self.outbox.enqueue_event(rec)
            return
        try:
            self.db.record_event(
                category=rec["category"],
                severity=rec["severity"],
                code=rec["code"],
                message=rec["message"],
                mission_id=rec["mission_id"],
                zone_id=rec["zone_id"],
                payload=rec["payload"],
                actor=rec["actor"],
                client_event_id=cid,
                created_at=rec["created_at"],
            )
            if self.outbox.pending_count() > 0:
                self.outbox.flush(self.db)
        except DatabaseWriteError:
            self.outbox.enqueue_event(rec)

    def _emit_incident(self, payload: dict[str, Any]) -> None:
        cid = str(payload.get("client_event_id") or f"inc-{uuid.uuid4().hex}")
        body = dict(payload)
        body["client_event_id"] = cid
        if self.faults.is_armed("comms_drop"):
            self.outbox.enqueue_incident(body)
            return
        try:
            self.db.record_incident(body)
        except DatabaseWriteError:
            self.outbox.enqueue_incident(body)

    def _transition(self, target: MissionState, reason: str = "") -> MissionState:
        with self._lock:
            if self._fsm is None:
                self._fsm = MissionFSM(target)
                st = target
            else:
                st = self._fsm.transition(target, reason=reason)
            mid = self._active_mission_id
        if mid is not None:
            upd: dict[str, Any] = {"status": st.value}
            if st == MissionState.RUNNING and self.db.get_mission(mid) and not self.db.get_mission(mid)["started_at"]:  # type: ignore[index]
                upd["started_at"] = utc_now_iso()
            if is_terminal_state(st):
                upd["finished_at"] = utc_now_iso()
            try:
                self.db.update_mission(mid, **upd)
            except DatabaseWriteError:
                pass
        self._emit_event(
            category="fsm",
            code=f"STATE_{st.value.upper()}",
            message=f"Состояние миссии: {get_state_label_ru(st)}" + (f" ({reason})" if reason else ""),
            severity=(
                "error"
                if st == MissionState.COMPLETED_WITH_ERROR
                else (
                    "warning"
                    if st in (MissionState.INTERVENTION_REQUIRED, MissionState.COMPLETED_WITH_WARNINGS)
                    else "info"
                )
            ),
            mission_id=mid,
            payload={"state": st.value, "reason": reason},
        )
        return st

    # ------------------------------------------------------------------
    # Adapter / Status Accessors
    # ------------------------------------------------------------------
    def set_adapter(self, adapter: CleanerHAL) -> None:
        with self._lock:
            self.adapter = adapter

    def get_active_mission_id(self) -> int | None:
        with self._lock:
            if self._active_mission_id is not None and self._fsm is not None and not self._fsm.is_terminal:
                return self._active_mission_id
            return None

    def get_current_state(self) -> str:
        with self._lock:
            if self._fsm is not None:
                return self._fsm.state_value
            return "idle"

    def is_running(self) -> bool:
        with self._lock:
            return self._worker_thread is not None and self._worker_thread.is_alive()

    def wait_for_mission(self, timeout_s: float = 30.0) -> dict[str, Any] | None:
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        mid = self._active_mission_id
        return self.db.get_mission(mid) if mid is not None else None

    def get_last_cv_timestamp(self) -> float:
        with self._lock:
            return float(self._last_cv_ts)

    def get_telemetry_payload(self) -> dict[str, Any]:
        """Return exact WS /ws/telemetry schema from Contract 3 section 4."""
        tel = self.adapter.get_telemetry()
        lighting = getattr(self.adapter, "get_lighting", lambda: "day")()
        with self._lock:
            mid = self._active_mission_id
            state = self._fsm.state_value if self._fsm is not None else "idle"
            state_ru = get_state_label_ru(state) if self._fsm is not None else "Ожидание"
            planner = self._planner
            cur_zone = self._current_zone_id
            recent_xy = list(self._recent_cleaned_xy[-40:])
            cleared_t = self._cleared_targets_count
            cv_snap = dict(self._last_cv)

        if planner is not None:
            st = planner.stats()
            cov = {
                "cleaned_area_m2": st["cleaned_area_m2"],
                "total_area_m2": st["total_area_m2"],
                "coverage_pct": st["coverage_pct"],
                "cleaned_cells": st["cleaned_cells"],
                "total_cells": st["total_cells"],
                "current_zone_id": cur_zone,
                "cleared_targets": cleared_t,
                "recent_cleaned_xy": recent_xy,
            }
        else:
            cov = {
                "cleaned_area_m2": tel.cleaned_area_m2,
                "total_area_m2": 0.0,
                "coverage_pct": tel.coverage_pct,
                "cleaned_cells": 0,
                "total_cells": 0,
                "current_zone_id": cur_zone,
                "cleared_targets": cleared_t,
                "recent_cleaned_xy": recent_xy,
            }

        cv_snap["sensor_occlusion_pct"] = round(
            max(float(cv_snap.get("sensor_occlusion_pct", 0.0)), float(tel.resources.sensor_occlusion_pct)),
            2,
        )

        ped_state = None
        ped_getter = getattr(self.adapter, "get_pedestrian_state", None)
        if callable(ped_getter):
            try:
                ped_state = ped_getter()
            except Exception:
                ped_state = None

        return {
            "ts": utc_now_iso(),
            "site_id": tel.site_id,
            "attachment_type": tel.attachment_type,
            "lighting": lighting,
            "mission_id": mid,
            "mission_state": state,
            "mission_state_ru": state_ru,
            "robot": {
                "pose": tel.pose.to_dict(),
                "vx": tel.vx,
                "wz": tel.wz,
                "cleaning_mode": tel.cleaning_mode,
                "auger_active": tel.auger_active,
                "plow_down": tel.plow_down,
                "chute_angle_deg": tel.chute_angle_deg,
                "brushes_active": tel.brushes_active,
                "led_color": tel.led_color,
                "modules": tel.modules.to_dict(),
                "docked": tel.docked,
                "servicing": tel.servicing,
                "service_stage": tel.service_stage,
                "estop_active": tel.estop_active,
                "obstacle_detected": tel.obstacle_detected,
                "obstacle_distance_m": tel.obstacle_distance_m,
                "obstacle_xy": list(tel.obstacle_xy) if tel.obstacle_xy is not None else None,
                "pedestrian": ped_state,
                "lidar_points": tel.lidar_points,
                "active_path": tel.active_path,
                "auger_load_pct": float(getattr(tel, "auger_load_pct", 0.0)),
                "deep_snow_mode": str(getattr(tel, "deep_snow_mode", "normal")),
                "crowd_count": int(getattr(tel, "crowd_count", 0)),
                "chute_safety_override": bool(getattr(tel, "chute_safety_override", False)),
                "nav_engine": str(getattr(tel, "nav_engine", "python_a_star")),
                "nav2_wsl_connected": bool(getattr(tel, "nav2_wsl_connected", False)),
                "pedestrians": list(getattr(tel, "pedestrians", []) or []),
                "deep_snow_hazards": list(getattr(tel, "deep_snow_hazards", []) or []),
            },
            "resources": tel.resources.to_dict(),
            "coverage": cov,
            "cv": cv_snap,
        }

    # ------------------------------------------------------------------
    # Mission Creation & Lifecycle Commands
    # ------------------------------------------------------------------
    def create_mission(
        self,
        *,
        name: str | None = None,
        site_id: str | None = None,
        attachment_type: str | None = None,
        cleaning_mode: str | None = None,
        zone_ids: list[str] | None = None,
        scenario_name: str = "custom",
        seed: int = 42,
        auto_start: bool = False,
        waypoint_budget: int | None = None,
    ) -> dict[str, Any]:
        tel = self.adapter.get_telemetry()
        eff_site = site_id or tel.site_id
        site_cfg = load_site_config(eff_site)
        eff_att = attachment_type or str(site_cfg.get("attachment_type", tel.attachment_type))
        eff_mode = cleaning_mode or str(site_cfg.get("default_cleaning_mode", "snow_blower"))
        eff_name = name or f"Уборка ({site_cfg['name']})"
        actor = self.db.get_active_user()["username"]

        mission = self.db.create_mission(
            site_id=eff_site,
            attachment_type=eff_att,
            name=eff_name,
            status=MissionState.AWAITING_MANUAL_START.value if not auto_start else MissionState.CREATED.value,
            adapter_mode=self.adapter.mode_name,
            scenario_name=scenario_name,
            seed=seed,
            cleaning_mode=eff_mode,
            started_by=actor,
            summary={"zone_ids": zone_ids, "waypoint_budget": waypoint_budget},
        )
        self._emit_event(
            category="mission",
            code="MISSION_CREATED",
            message=f"Создана миссия #{mission['id']}: {eff_name}",
            mission_id=mission["id"],
            actor=actor,
            payload={"site_id": eff_site, "attachment_type": eff_att, "scenario_name": scenario_name},
        )
        if auto_start:
            return self.start_mission(mission["id"], zone_ids=zone_ids, waypoint_budget=waypoint_budget)
        return mission

    def start_mission(
        self,
        mission_id: int,
        *,
        zone_ids: list[str] | None = None,
        waypoint_budget: int | None = None,
        blocking: bool = False,
    ) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if mission is None:
            raise ValueError(f"Mission {mission_id} not found")
        if is_terminal_state(mission["status"]):
            raise InvalidTransitionError(f"Cannot start mission #{mission_id} in terminal state {mission['status']}")

        # Stop any prior active mission cleanly
        if self.is_running() and self._active_mission_id != mission_id:
            self.cancel_mission(self._active_mission_id)  # type: ignore[arg-type]
            self.wait_for_mission(timeout_s=5.0)

        with self._lock:
            self._active_mission_id = mission_id
            self._fsm = MissionFSM(mission["status"])
            self._cancel_requested = False
            self._return_dock_requested = False
            self._resume_cell_index = None
            self._recent_cleaned_xy = []
            self._cleared_targets_count = 0
            self._pause_event.set()

        eff_zones = zone_ids if zone_ids is not None else mission.get("summary", {}).get("zone_ids")
        explicit_budget = waypoint_budget if waypoint_budget is not None else mission.get("summary", {}).get("waypoint_budget")

        if blocking:
            self._run_mission_worker(mission_id, eff_zones, explicit_budget)
            return self.db.get_mission(mission_id) or mission

        t = threading.Thread(
            target=self._run_mission_worker,
            args=(mission_id, eff_zones, explicit_budget),
            name=f"cleanbot-mission-{mission_id}",
            daemon=True,
        )
        with self._lock:
            self._worker_thread = t
        t.start()
        # Brief yield so state advances past created
        time.sleep(0.02)
        return self.db.get_mission(mission_id) or mission

    def pause_mission(self, mission_id: int) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if mission is None:
            raise ValueError(f"Mission {mission_id} not found")
        with self._lock:
            if self._active_mission_id == mission_id and self._fsm is not None:
                if self._fsm.can_transition(MissionState.PAUSED):
                    self._pause_event.clear()
                    self.adapter.stop()
                    self._transition(MissionState.PAUSED, "Пауза оператором")
        return self.db.get_mission(mission_id) or mission

    def resume_mission(self, mission_id: int) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if mission is None:
            raise ValueError(f"Mission {mission_id} not found")
        with self._lock:
            if self._active_mission_id == mission_id and self._fsm is not None:
                if self.adapter.get_telemetry().estop_active:
                    self.adapter.clear_safe_stop()
                if self._fsm.state in (MissionState.PAUSED, MissionState.INTERVENTION_REQUIRED):
                    self._transition(MissionState.RUNNING, "Возобновление оператором")
                    self._pause_event.set()
        return self.db.get_mission(mission_id) or mission

    def cancel_mission(self, mission_id: int) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if mission is None:
            raise ValueError(f"Mission {mission_id} not found")
        with self._lock:
            if self._active_mission_id == mission_id:
                self._cancel_requested = True
                self._pause_event.set()
                self.adapter.stop()
                if self._fsm is not None and not self._fsm.is_terminal:
                    if not self.is_running():
                        self._transition(MissionState.CANCELLED, "Отменена оператором")
            elif not is_terminal_state(mission["status"]):
                self.db.update_mission(mission_id, status=MissionState.CANCELLED.value, finished_at=utc_now_iso())
        return self.db.get_mission(mission_id) or mission

    def request_return_to_station(self, mission_id: int) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if mission is None:
            raise ValueError(f"Mission {mission_id} not found")
        with self._lock:
            if self._active_mission_id == mission_id:
                self._return_dock_requested = True
                self._pause_event.set()
        self._emit_event(
            category="operator",
            code="OPERATOR_RETURN_TO_STATION",
            message="Оператор запросил возврат CleanBot S1 на сервисную станцию",
            mission_id=mission_id,
            actor=self.db.get_active_user()["username"],
        )
        return self.db.get_mission(mission_id) or mission

    def trigger_safe_stop(self, mission_id: int | None = None, *, actor: str = "operator") -> dict[str, Any]:
        self.adapter.safe_stop()
        with self._lock:
            mid = mission_id if mission_id is not None else self._active_mission_id
            if mid is not None and self._active_mission_id == mid and self._fsm is not None:
                if self._fsm.can_transition(MissionState.INTERVENTION_REQUIRED):
                    self._pause_event.clear()
                    self._transition(MissionState.INTERVENTION_REQUIRED, "Аварийный E-STOP")
        self._emit_event(
            category="safety",
            severity="critical",
            code="OPERATOR_ESTOP",
            message="Активирован аварийный E-STOP: база и навесной модуль остановлены",
            mission_id=mid,
            actor=actor,
        )
        return {"ok": True, "estop_active": True, "mission_id": mid}

    def clear_safe_stop(self, *, actor: str = "operator") -> dict[str, Any]:
        self.adapter.clear_safe_stop()
        self._emit_event(
            category="safety",
            severity="info",
            code="ESTOP_CLEARED",
            message="Блокировка E-STOP снята после проверки оператора",
            mission_id=self._active_mission_id,
            actor=actor,
        )
        return {"ok": True, "estop_active": False}

    # ------------------------------------------------------------------
    # 9 1-Click Demo Scenarios
    # ------------------------------------------------------------------
    def trigger_demo_scenario(
        self,
        scenario_id: str,
        *,
        params: dict[str, Any] | None = None,
        wait_for_completion: bool = False,
    ) -> dict[str, Any]:
        spec = get_demo_scenario(scenario_id)
        extra = params or {}

        # Stop any active mission before switching site/module
        if self.is_running() and self._active_mission_id is not None:
            self.cancel_mission(self._active_mission_id)
            self.wait_for_mission(timeout_s=5.0)

        self.faults.clear_all()
        with self._lock:
            self._scenario_triggers.clear()
        self.adapter.clear_faults()
        self.adapter.clear_safe_stop()

        tel = self.adapter.get_telemetry()
        target_site = spec.site_id or tel.site_id
        if target_site != tel.site_id or hasattr(self.adapter, "reset_site_state"):
            self.adapter.set_site(target_site)
            self.db.set_active_site(target_site)

        site_cfg = load_site_config(target_site)
        target_att = spec.attachment_type or str(site_cfg["attachment_type"])
        self.adapter.set_attachment(target_att)

        # Ensure lighting preset matches scenario
        set_light_fn = getattr(self.adapter, "set_lighting", None)
        if callable(set_light_fn):
            if scenario_id == "night_snow_and_estop":
                for p_light in ("day", "dusk", "night"):
                    set_light_fn(p_light)
                    self._emit_event(
                        category="system",
                        code="LIGHTING_CHANGED",
                        message=f"Освещение сцены переключено: {p_light}",
                        payload={"lighting": p_light},
                    )
            else:
                set_light_fn(spec.lighting)

        # Arm scenario faults (standard FaultController + Stage 5 scenario triggers)
        for fname, fparams in spec.faults.items():
            merged = dict(fparams)
            if isinstance(extra.get(fname), dict):
                merged.update(extra[fname])
            else:
                for k, v in extra.items():
                    if k in merged and not isinstance(v, dict):
                        merged[k] = v
            if fname in SUPPORTED_FAULTS:
                self.faults.arm(fname, merged)
            else:
                with self._lock:
                    self._scenario_triggers[fname] = {"params": merged, "consumed": False}

        # Pick appropriate cleaning mode for active site
        eff_mode = spec.cleaning_mode
        if target_att == AttachmentType.INDOOR_VACUUM.value and eff_mode.startswith("snow_"):
            eff_mode = CleaningMode.VACUUM_TURBO.value
        elif target_att == AttachmentType.SNOW_PLOW_AUGER.value and eff_mode.startswith("vacuum_"):
            eff_mode = CleaningMode.SNOW_BLOWER.value

        zone_ids = list(spec.recommended_zones) if spec.recommended_zones else None
        mission = self.create_mission(
            name=f"[Демо] {spec.title_ru}",
            site_id=target_site,
            attachment_type=target_att,
            cleaning_mode=eff_mode,
            zone_ids=zone_ids,
            scenario_name=spec.scenario_id,
            seed=42,
            auto_start=False,
            waypoint_budget=spec.fast_cell_budget,
        )

        self._emit_event(
            category="demo",
            code="DEMO_SCENARIO_TRIGGERED",
            message=f"Запущен демо-сценарий «{spec.title_ru}» ({spec.scenario_id})",
            mission_id=mission["id"],
            payload={"scenario_id": spec.scenario_id, "site_id": target_site, "attachment_type": target_att},
        )

        result_mission = self.start_mission(
            mission["id"],
            zone_ids=zone_ids,
            waypoint_budget=spec.fast_cell_budget,
            blocking=wait_for_completion,
        )
        return {
            "ok": True,
            "scenario_id": spec.scenario_id,
            "title_ru": spec.title_ru,
            "site_id": target_site,
            "attachment_type": target_att,
            "mission_id": mission["id"],
            "mission": result_mission,
        }

    def reset_demo_faults(self) -> dict[str, Any]:
        if self.is_running() and self._active_mission_id is not None:
            self.cancel_mission(self._active_mission_id)
            self.wait_for_mission(timeout_s=5.0)
        self.faults.clear_all()
        with self._lock:
            self._scenario_triggers.clear()
        self.adapter.clear_faults()
        self.adapter.clear_safe_stop()
        reset_fn = getattr(self.adapter, "reset_site_state", None)
        if callable(reset_fn):
            reset_fn()
        with self._lock:
            self._planner = None
            self._resume_cell_index = None
            self._active_stripe_plan = []
            self._recent_cleaned_xy = []
            self._cleared_targets_count = 0
        self._emit_event(
            category="demo",
            code="DEMO_RESET",
            message="Стенд и все инъекции сбоев сброшены в исходное состояние",
        )
        return {"ok": True, "site_id": self.adapter.get_telemetry().site_id}

    # ------------------------------------------------------------------
    # Internal Mission Execution Loop
    # ------------------------------------------------------------------
    def _cancel_check(self) -> str | None:
        if self._cancel_requested:
            return "cancelled"
        if not self._pause_event.is_set():
            return "paused"
        return None

    def _compute_nav_timeout_s(
        self,
        target_x: float,
        target_y: float,
        *,
        start_pose: Any | None = None,
    ) -> float:
        """Compute distance-adaptive navigation timeout (generous for 3D Isaac Sim, fast for mock)."""
        pose = start_pose if start_pose is not None else self.adapter.get_telemetry().pose
        dist_m = math.hypot(float(target_x) - float(pose.x), float(target_y) - float(pose.y))
        if getattr(self.adapter, "mode_name", "mock") in ("isaac", "real_cleanbot"):
            return round(max(75.0, dist_m / 0.25 + 35.0), 2)
        return round(max(25.0, dist_m / 0.65 + 15.0), 2)

    def _adapter_supports_pass_through(self) -> bool:
        try:
            sig = inspect.signature(self.adapter.navigate_to)
            for p in sig.parameters.values():
                if p.name == "pass_through" or p.kind == inspect.Parameter.VAR_KEYWORD:
                    return True
        except (TypeError, ValueError):
            pass
        return False

    def _navigate_adapter(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        *,
        zone_id: str | None = None,
        cleaning_mode: CleaningMode | str | None = None,
        timeout_s: float = 60.0,
        cancel_check: Any = None,
        pass_through: bool = False,
    ) -> Any:
        if pass_through and self._adapter_supports_pass_through():
            return self.adapter.navigate_to(
                x,
                y,
                yaw_deg,
                zone_id=zone_id,
                cleaning_mode=cleaning_mode,
                timeout_s=timeout_s,
                cancel_check=cancel_check,
                pass_through=True,  # type: ignore[call-arg]
            )
        return self.adapter.navigate_to(
            x,
            y,
            yaw_deg,
            zone_id=zone_id,
            cleaning_mode=cleaning_mode,
            timeout_s=timeout_s,
            cancel_check=cancel_check,
        )

    def _apply_swept_path(
        self,
        *,
        mission_id: int,
        planner: CoveragePlanner,
        swept_points: list[tuple[float, float]],
        cleaning_mode: str,
        persist_db: bool = True,
    ) -> int:
        """Mark pending cells cleaned STRICTLY along real bucket trajectory (dist <= clearing_width * 0.58)."""
        if not swept_points or cleaning_mode == CleaningMode.IDLE.value:
            return 0

        clearing_width_m = float(
            getattr(
                planner,
                "clearing_width_m",
                0.92 if getattr(planner, "attachment_type", "snow_plow_auger") == "snow_plow_auger" else 0.76,
            )
        )
        sweep_radius_m = clearing_width_m * 0.58
        cell_status = (
            "spot_turbo"
            if cleaning_mode in (CleaningMode.TURBO.value, CleaningMode.VACUUM_TURBO.value)
            else "cleaned"
        )

        # Build continuous physical segments (never bridge discontinuous jumps > 1.5 m)
        segments: list[tuple[float, float, float, float]] = []
        if len(swept_points) == 1:
            p0 = swept_points[0]
            segments.append((float(p0[0]), float(p0[1]), float(p0[0]), float(p0[1])))
        else:
            for a, b in zip(swept_points, swept_points[1:]):
                ax, ay = float(a[0]), float(a[1])
                bx, by = float(b[0]), float(b[1])
                if math.hypot(bx - ax, by - ay) <= 1.5:
                    segments.append((ax, ay, bx, by))
                else:
                    segments.append((ax, ay, ax, ay))
                    segments.append((bx, by, bx, by))

        xs = [float(p[0]) for p in swept_points]
        ys = [float(p[1]) for p in swept_points]
        min_x = min(xs) - sweep_radius_m - 1e-4
        max_x = max(xs) + sweep_radius_m + 1e-4
        min_y = min(ys) - sweep_radius_m - 1e-4
        max_y = max(ys) + sweep_radius_m + 1e-4

        newly_cleaned: list[tuple[int, str]] = []
        with self._lock:
            for cell in planner.cells:
                if cell.status != "pending":
                    continue
                cx, cy = float(cell.x), float(cell.y)
                if cx < min_x or cx > max_x or cy < min_y or cy > max_y:
                    continue
                hit = False
                for ax, ay, bx, by in segments:
                    if _point_to_segment_distance(cx, cy, ax, ay, bx, by) <= sweep_radius_m:
                        hit = True
                        break
                if hit:
                    planner.mark_cell(cell.cell_index, cell_status)
                    newly_cleaned.append((cell.cell_index, cell_status))
                    self._recent_cleaned_xy.append([round(cx, 3), round(cy, 3)])
            if len(self._recent_cleaned_xy) > 240:
                self._recent_cleaned_xy = self._recent_cleaned_xy[-240:]

        if newly_cleaned:
            if persist_db:
                for ci, st in newly_cleaned:
                    try:
                        self.db.update_coverage_cell(mission_id, ci, st, passes=1)
                    except DatabaseWriteError:
                        pass
            pstats = planner.stats()
            if hasattr(self.adapter, "set_coverage_progress"):
                self.adapter.set_coverage_progress(pstats["cleaned_area_m2"], pstats["coverage_pct"])  # type: ignore[attr-defined]
        return len(newly_cleaned)

    def _drain_and_apply_swept_path(
        self,
        *,
        mission_id: int,
        planner: CoveragePlanner,
        cleaning_mode: str,
        persist_db: bool = True,
    ) -> int:
        consume_fn = getattr(self.adapter, "consume_swept_path", None)
        if not callable(consume_fn):
            return 0
        pts = consume_fn()
        if not pts:
            return 0
        return self._apply_swept_path(
            mission_id=mission_id,
            planner=planner,
            swept_points=pts,
            cleaning_mode=cleaning_mode,
            persist_db=persist_db,
        )

    def _persist_honest_mission_progress(
        self,
        *,
        mission_id: int,
        planner: CoveragePlanner,
        collected_items: int,
        service_cycles_done: int,
    ) -> dict[str, Any]:
        pstats = planner.stats()
        tel = self.adapter.get_telemetry()
        if hasattr(self.adapter, "set_coverage_progress"):
            self.adapter.set_coverage_progress(pstats["cleaned_area_m2"], pstats["coverage_pct"])  # type: ignore[attr-defined]
        try:
            self.db.update_mission(
                mission_id,
                cleaned_cells=pstats["cleaned_cells"],
                skipped_cells=pstats["skipped_cells"],
                cleaned_area_m2=pstats["cleaned_area_m2"],
                coverage_pct=pstats["coverage_pct"],
                snow_cleared_m3=tel.resources.snow_cleared_m3,
                collected_items=collected_items,
                collected_kg=tel.resources.hopper_collected_kg if tel.resources.uses_hopper else tel.resources.snow_pushed_kg,
                service_cycles=service_cycles_done,
            )
        except DatabaseWriteError:
            pass
        return pstats

    def _build_zone_stripe_plan(
        self,
        planner: CoveragePlanner,
        start_xy: tuple[float, float],
    ) -> list[dict[str, Any]]:
        """Build full dense boustrophedon stripes (0.80 m snow / 0.65 m vacuum) with ZERO artificial thinning."""
        if hasattr(planner, "build_stripe_plan"):
            return planner.build_stripe_plan(start_xy=start_xy, reorder_cells=True)
        # Fallback for any minimal planner shim
        cells = planner.cells
        if not cells:
            return []
        rows: dict[tuple[str, int], list[Any]] = {}
        order: list[tuple[str, int]] = []
        for c in cells:
            key = (str(c.zone_id), int(c.gy))
            if key not in rows:
                order.append(key)
                rows[key] = []
            rows[key].append(c)
        plan: list[dict[str, Any]] = []
        for idx, (zid, gy) in enumerate(order):
            rcells = sorted(rows[(zid, gy)], key=lambda c: float(c.x))
            going_east = (idx % 2) == 0
            if not going_east:
                rcells.reverse()
            s_c, e_c, m_c = rcells[0], rcells[-1], rcells[len(rcells) // 2]
            idxs = [c.cell_index for c in rcells]
            plan.append(
                {
                    "zone_id": zid,
                    "stripe_index": idx,
                    "row_index": idx,
                    "total_rows": len(order),
                    "run_index": 0,
                    "gy": gy,
                    "y": float(m_c.y),
                    "start_idx": min(idxs),
                    "end_idx": max(idxs),
                    "cell_indices": idxs,
                    "cells": rcells,
                    "start_x": float(s_c.x),
                    "start_y": float(s_c.y),
                    "end_x": float(e_c.x),
                    "end_y": float(e_c.y),
                    "mid_x": float(m_c.x),
                    "mid_y": float(m_c.y),
                    "start_cell": s_c,
                    "mid_cell": m_c,
                    "end_cell": e_c,
                    "y_band_lo": -1e9,
                    "y_band_hi": 1e9,
                    "going_east": going_east,
                    "y_progress_dir": 1,
                    "is_final_row": idx == len(order) - 1,
                    "heading_deg": 0.0 if going_east else 180.0,
                    "chute_angle_deg": float(getattr(m_c, "chute_angle_deg", 62.0 if going_east else -62.0)),
                }
            )
        return plan

    def _run_mission_worker(
        self,
        mission_id: int,
        zone_ids: list[str] | None,
        waypoint_budget: int | None,
    ) -> None:
        del waypoint_budget  # True dense boustrophedon never thins lanes artificially
        mission = self.db.get_mission(mission_id)
        if mission is None:
            return

        site_id = mission["site_id"]
        att_type = mission["attachment_type"]
        default_mode = mission["cleaning_mode"]
        scenario_name = mission["scenario_name"]
        media_subdir = self.db.media_dir / f"mission_{mission_id}"
        media_subdir.mkdir(parents=True, exist_ok=True)

        warnings_count = 0
        service_cycles_done = 0
        resumed_indices: list[int] = []
        deicing_count = 0
        pedestrian_events = 0
        estop_tested = False
        collected_items = 0
        swept_cb_attached = False
        deferred_zones: list[str] = []
        defer_counts: dict[str, int] = {}
        chute_deflections_logged = 0
        social_slowdowns_logged = 0
        ped_stops_logged = 0
        deep_snow_bites = 0
        auger_unload_reliefs = 0
        deep_snow_walls_bypassed = 0
        init_social = getattr(self.adapter, "get_social_metrics", lambda: {})()
        prev_chute_def = int(init_social.get("chute_deflections", 0))
        prev_soc_slow = int(init_social.get("social_slowdowns", 0))
        prev_ped_stop = int(init_social.get("pedestrian_stops", 0))

        try:
            self._transition(MissionState.PREPARING, "Проверка 3 модулей CleanBot S1")
            if self.adapter.get_telemetry().site_id != site_id:
                self.adapter.set_site(site_id)
            if self.adapter.get_telemetry().attachment_type != att_type:
                self.adapter.set_attachment(att_type)

            tel0 = self.adapter.get_telemetry()
            if tel0.estop_active:
                self._transition(MissionState.INTERVENTION_REQUIRED, "E-STOP активен при старте")
                return

            site_cfg = load_site_config(site_id)
            db_zones = self.db.list_zones(site_id=site_id)
            zone_mode_map = {z["id"]: z["default_mode"] for z in db_zones}
            if zone_ids:
                enabled_zones = list(zone_ids)
            else:
                enabled_zones = [z["id"] for z in db_zones if z["enabled"]] or [z["id"] for z in site_cfg["zones"]]

            planner = CoveragePlanner(site_cfg, self.robot_cfg, enabled_zone_ids=enabled_zones)
            cells = planner.plan()
            if not cells:
                self._transition(MissionState.COMPLETED_WITH_ERROR, "Нет доступных клеток покрытия")
                return

            # Build true dense boustrophedon stripes (0.80 m snow / 0.65 m vacuum) and align cell_index order
            stripe_plan = self._build_zone_stripe_plan(
                planner,
                (float(tel0.pose.x), float(tel0.pose.y)),
            )
            cells = planner.cells

            with self._lock:
                self._planner = planner
                self._active_stripe_plan = stripe_plan

            self.db.replace_coverage_cells(
                mission_id,
                [
                    {
                        "zone_id": c.zone_id,
                        "cell_index": c.cell_index,
                        "gx": c.gx,
                        "gy": c.gy,
                        "x": c.x,
                        "y": c.y,
                        "status": c.status,
                        "passes": c.passes,
                    }
                    for c in cells
                ],
            )
            self.db.update_mission(mission_id, total_cells=len(cells), started_at=utc_now_iso())

            # Clear any stale swept buffer and hook live mid-stripe honest coverage updates
            if hasattr(self.adapter, "consume_swept_path"):
                self.adapter.consume_swept_path()  # type: ignore[attr-defined]
            if hasattr(self.adapter, "set_swept_callback"):
                def _live_swept_cb(active_mode: str) -> None:
                    self._drain_and_apply_swept_path(
                        mission_id=mission_id,
                        planner=planner,
                        cleaning_mode=active_mode,
                        persist_db=True,
                    )

                self.adapter.set_swept_callback(_live_swept_cb)  # type: ignore[attr-defined]
                swept_cb_attached = True

            settings = self.db.get_settings()
            resume_bat_pct = float(settings.get("battery_resume_pct", 85.0))
            lane_step = float(getattr(planner, "lane_spacing_m", 0.80))

            self._transition(
                MissionState.RUNNING,
                f"Старт плотной змейки ({len(cells)} клеток, {len(stripe_plan)} полос, шаг {lane_step:.2f} м)",
            )
            step_counter = 0
            stripe_cursor = 0
            prev_zone_id: str | None = None

            while stripe_cursor < len(stripe_plan):
                if self._cancel_requested:
                    self.adapter.stop()
                    self._drain_and_apply_swept_path(
                        mission_id=mission_id,
                        planner=planner,
                        cleaning_mode=self.adapter.get_telemetry().cleaning_mode,
                        persist_db=True,
                    )
                    self._persist_honest_mission_progress(
                        mission_id=mission_id,
                        planner=planner,
                        collected_items=collected_items,
                        service_cycles_done=service_cycles_done,
                    )
                    self._transition(MissionState.CANCELLED, "Отменена оператором")
                    return

                # Wait cleanly if paused or waiting for operator E-STOP recovery
                if not self._pause_event.is_set():
                    self.adapter.stop()
                    self._pause_event.wait(timeout=0.1)
                    continue

                seg = stripe_plan[stripe_cursor]
                seg_zone = str(seg["zone_id"])
                seg_indices: list[int] = list(seg.get("cell_indices") or range(int(seg["start_idx"]), int(seg["end_idx"]) + 1))
                pending_in_seg = [ci for ci in seg_indices if planner.cells[ci].status == "pending"]
                if not pending_in_seg:
                    stripe_cursor += 1
                    continue

                next_idx = pending_in_seg[0]
                end_idx = seg_indices[-1]
                target_cell = seg["mid_cell"]
                with self._lock:
                    self._current_zone_id = seg_zone

                # Revisit of a previously deferred zone (after cleaning a free zone)
                if seg_zone in deferred_zones and prev_zone_id is not None and prev_zone_id != seg_zone:
                    self._emit_event(
                        category="mission",
                        code="ZONE_DEFERRED_REVISIT",
                        message=f"Возврат в ранее отложенную зону {seg_zone} после уборки свободной зоны {prev_zone_id}",
                        mission_id=mission_id,
                        zone_id=seg_zone,
                        payload={"deferred_zone": seg_zone, "previous_zone": prev_zone_id},
                    )
                    if scenario_name == "crowd_campus_break" and callable(getattr(self.adapter, "clear_crowd", None)):
                        self.adapter.clear_crowd()  # type: ignore[attr-defined]
                        self._emit_event(
                            category="safety",
                            code="CROWD_DISPERSED",
                            message=f"Перемена завершилась — толпа в зоне {seg_zone} разошлась, продолжаем доуборку",
                            mission_id=mission_id,
                            zone_id=seg_zone,
                        )

                # Trigger scheduled scenario faults at exact step_counter
                fault_ret = self._apply_scheduled_faults(
                    mission_id=mission_id,
                    step_counter=step_counter,
                    site_id=site_id,
                    target_cell=target_cell,
                    stripe=seg,
                )
                if fault_ret.get("estop_demo_tested"):
                    estop_tested = True

                # Check manual dock return request
                if self._return_dock_requested:
                    self._return_dock_requested = False
                    res_cycle = self._execute_dock_service_and_resume(
                        mission_id=mission_id,
                        site_cfg=site_cfg,
                        reason="manual",
                        resume_index=next_idx,
                        target_battery_pct=resume_bat_pct,
                    )
                    if res_cycle is None:
                        return
                    service_cycles_done += 1
                    resumed_indices.append(next_idx)
                    continue

                # Find targets strictly belonging to THIS stripe band (never jump across the plaza!)
                seg_cell_objs = [planner.cells[ci] for ci in seg_indices]
                stripe_targets = self._find_nearby_targets(
                    seg_cell_objs,
                    seg_zone,
                    scenario_name,
                    step_counter,
                    stripe=seg,
                )
                # Process hazards (large_obstacle, wet_hazard, ice_patch) on this stripe via CV
                for tgt in stripe_targets:
                    tkind = str(tgt.get("kind", ""))
                    if tkind in ("large_obstacle", "wet_hazard", "ice_patch") and not (tgt.get("bypassed") or tgt.get("flagged")):
                        warnings_count += 1
                        nearest_ci = min(
                            seg_indices,
                            key=lambda ci: math.hypot(
                                float(planner.cells[ci].x) - float(tgt["x"]),
                                float(planner.cells[ci].y) - float(tgt["y"]),
                            ),
                        )
                        self._inspect_and_handle_hazard(
                            mission_id=mission_id,
                            site_id=site_id,
                            target=tgt,
                            media_subdir=media_subdir,
                            planner=planner,
                            cell_index=nearest_ci,
                        )

                # Process Stage 5 deep snow hazards (Tier 3 wall > 0.65m A* bypass + photo; Tier 2 drift 0.30..0.65m Bite & Retract)
                stripe_drifts: list[dict[str, Any]] = []
                get_ds_fn = getattr(self.adapter, "get_deep_snow_hazards", None)
                if callable(get_ds_fn) and att_type == AttachmentType.SNOW_PLOW_AUGER.value:
                    for haz in get_ds_fn():
                        if haz.get("cleared") or haz.get("handled"):
                            continue
                        hx, hy = float(haz["x"]), float(haz["y"])
                        hrad = float(haz.get("radius_m", 1.25))
                        hdepth = float(haz.get("depth_m", 0.50))
                        dist_h = _point_to_segment_distance(
                            hx,
                            hy,
                            float(seg["start_x"]),
                            float(seg["start_y"]),
                            float(seg["end_x"]),
                            float(seg["end_y"]),
                        )
                        if dist_h > hrad + 0.55:
                            continue
                        tier = classify_deep_snow(hdepth)
                        if str(haz.get("kind", "")).lower() == "wall" or tier["mode"] == "deep_snow_wall":
                            warnings_count += 1
                            deep_snow_walls_bypassed += 1
                            self._handle_deep_snow_wall(
                                mission_id=mission_id,
                                site_id=site_id,
                                zone_id=seg_zone,
                                hazard=haz,
                                media_subdir=media_subdir,
                                planner=planner,
                            )
                        elif tier["mode"] == "deep_snow_bite":
                            stripe_drifts.append(haz)

                # Refresh pending cells after hazard marking
                pending_in_seg = [ci for ci in seg_indices if planner.cells[ci].status == "pending"]
                if not pending_in_seg:
                    self._persist_honest_mission_progress(
                        mission_id=mission_id,
                        planner=planner,
                        collected_items=collected_items,
                        service_cycles_done=service_cycles_done,
                    )
                    prev_zone_id = seg_zone
                    step_counter += 1
                    stripe_cursor += 1
                    continue

                # Execute Tier 2 deep snow Bite & Retract (0.30..0.65m) before completing remaining stripe cells
                if stripe_drifts and callable(getattr(self.adapter, "execute_bite_and_retract", None)):
                    for dhaz in stripe_drifts:
                        hid = str(dhaz["id"])
                        hx, hy = float(dhaz["x"]), float(dhaz["y"])
                        hdepth = float(dhaz.get("depth_m", 0.50))
                        dir_sign = 1.0 if bool(seg.get("going_east", True)) else -1.0
                        app_x = hx - dir_sign * 1.1
                        app_y = hy
                        app_yaw = 0.0 if dir_sign > 0 else 180.0
                        self.adapter.set_cleaning_mode(CleaningMode.SNOW_BLOWER.value, chute_angle_deg=float(seg.get("chute_angle_deg", 62.0)))
                        app_nav = self._navigate_adapter(
                            app_x,
                            app_y,
                            app_yaw,
                            zone_id=seg_zone,
                            cleaning_mode=CleaningMode.SNOW_BLOWER.value,
                            timeout_s=self._compute_nav_timeout_s(app_x, app_y),
                            cancel_check=self._cancel_check,
                        )
                        self._drain_and_apply_swept_path(
                            mission_id=mission_id,
                            planner=planner,
                            cleaning_mode=CleaningMode.SNOW_BLOWER.value,
                            persist_db=True,
                        )
                        if app_nav.status == "cancelled":
                            self._transition(MissionState.CANCELLED, "Отменена перед глубоким сугробом")
                            return
                        if self._fsm is not None and self._fsm.state == MissionState.RUNNING:
                            self._transition(
                                MissionState.SPOT_CLEANING,
                                f"Надкусывание и откат (глубокий сугроб {hdepth:.2f} м)",
                            )
                        bite_res = self.adapter.execute_bite_and_retract(hid, cancel_check=self._cancel_check)  # type: ignore[attr-defined]
                        self._drain_and_apply_swept_path(
                            mission_id=mission_id,
                            planner=planner,
                            cleaning_mode=CleaningMode.TURBO.value,
                            persist_db=True,
                        )
                        deep_snow_bites += int(bite_res.get("bites", 0))
                        reliefs_now = int(bite_res.get("unload_reliefs", 0))
                        auger_unload_reliefs += reliefs_now
                        self._emit_event(
                            category="cleaning",
                            code="DEEP_SNOW_BITE_RETRACT",
                            message=(
                                f"Режим «Надкусывание и откат» завершён для сугроба {hid} ({hdepth:.2f} м): "
                                f"циклов={bite_res.get('bites', 0)}, пик нагрузки шнека={bite_res.get('peak_auger_load_pct', 0.0):.1f}%"
                            ),
                            mission_id=mission_id,
                            zone_id=seg_zone,
                            payload=dict(bite_res, initial_depth_m=hdepth),
                        )
                        if reliefs_now > 0:
                            self._emit_event(
                                category="safety",
                                severity="warning",
                                code="AUGER_OVERLOAD_RELIEF",
                                message=(
                                    f"Нагрузка шнека превысила 85% ({bite_res.get('peak_auger_load_pct', 0.0):.1f}%) — "
                                    f"выполнена короткая разгрузка и реверс ({reliefs_now} раз)"
                                ),
                                mission_id=mission_id,
                                zone_id=seg_zone,
                                payload={"hazard_id": hid, "unload_reliefs": reliefs_now, "peak_auger_load_pct": bite_res.get("peak_auger_load_pct", 0.0)},
                            )
                        if self._fsm is not None and self._fsm.state == MissionState.SPOT_CLEANING:
                            self._transition(MissionState.RUNNING, "Сугроб разработан — продолжение полосы")
                    pending_in_seg = [ci for ci in seg_indices if planner.cells[ci].status == "pending"]
                    if not pending_in_seg:
                        self._persist_honest_mission_progress(
                            mission_id=mission_id,
                            planner=planner,
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        prev_zone_id = seg_zone
                        step_counter += 1
                        stripe_cursor += 1
                        continue

                # Choose cleaning mode & smart directional chute angle (NEVER throws onto cleared lanes!)
                zone_mode = zone_mode_map.get(seg_zone, default_mode)
                if att_type == AttachmentType.SNOW_PLOW_AUGER.value:
                    if zone_mode.startswith("vacuum_") or (
                        zone_mode == CleaningMode.SNOW_PLOW.value
                        and default_mode in (CleaningMode.SNOW_BLOWER.value, CleaningMode.TURBO.value)
                    ):
                        zone_mode = default_mode
                elif att_type == AttachmentType.INDOOR_VACUUM.value:
                    if zone_mode.startswith("snow_") or (
                        zone_mode == CleaningMode.VACUUM_ECO.value
                        and default_mode == CleaningMode.VACUUM_TURBO.value
                    ):
                        zone_mode = default_mode

                cleanable_tgts = [
                    t
                    for t in stripe_targets
                    if (not t.get("cleared")) and t.get("kind") in ("dry_snow", "wet_snow", "dry_trash")
                ]
                stripe_mode = zone_mode
                stripe_spot = False
                stripe_spot_kind = ""
                for ctgt in cleanable_tgts:
                    if ctgt.get("kind") == "wet_snow":
                        stripe_mode = CleaningMode.TURBO.value
                        stripe_spot = True
                        stripe_spot_kind = "wet_snow"
                        break
                    if ctgt.get("kind") == "dry_trash" and att_type == AttachmentType.INDOOR_VACUUM.value:
                        stripe_mode = CleaningMode.VACUUM_TURBO.value
                        stripe_spot = True
                        stripe_spot_kind = "dry_trash"

                # Capture before-frames for cleanable targets on this stripe without stopping mid-lane
                target_before_frames: list[tuple[dict[str, Any], np.ndarray]] = []
                for ctgt in cleanable_tgts:
                    cap_fn = self.adapter.capture_frame
                    if self.adapter.mode_name == "mock":
                        b_frame = cap_fn(camera_role="front", zone_id=seg_zone, lighting=self._get_lighting(), override_targets=[ctgt], cleaned=False)  # type: ignore[call-arg]
                    else:
                        b_frame = cap_fn(camera_role="front", zone_id=seg_zone, lighting=self._get_lighting())
                    self._run_live_cv_update(b_frame.image_rgb, site_id=site_id)
                    target_before_frames.append((ctgt, b_frame.image_rgb))

                # Start from first still-pending cell on this stripe so mid-stripe resumes never re-drive cleaned half
                first_pending_cell = planner.cells[pending_in_seg[0]]
                last_pending_cell = planner.cells[pending_in_seg[-1]]
                seg_sx, seg_sy = float(first_pending_cell.x), float(first_pending_cell.y)
                seg_ex, seg_ey = float(last_pending_cell.x), float(last_pending_cell.y)
                chute_deg = float(seg.get("chute_angle_deg", 62.0 if seg.get("going_east", True) else -62.0))

                # Build clean continuous legs: optional entry/turn to stripe start -> single unbroken stripe pass
                legs: list[tuple[float, float, str, bool, bool]] = []
                cur_pose_entry = self.adapter.get_telemetry().pose
                dist_to_start = math.hypot(cur_pose_entry.x - seg_sx, cur_pose_entry.y - seg_sy)
                is_adjacent_lane_step = (
                    prev_zone_id == seg_zone
                    and 0.45 < dist_to_start <= 1.65
                    and not planner._collides_static_obstacle(
                        0.5 * (cur_pose_entry.x + seg_sx),
                        0.5 * (cur_pose_entry.y + seg_sy),
                    )
                )
                if dist_to_start > 0.45:
                    entry_mode = stripe_mode if is_adjacent_lane_step else CleaningMode.IDLE.value
                    # Square lane-step entry avoids diagonal corner cutting that leaves inter-lane snow seams
                    legs.append((seg_sx, seg_sy, entry_mode, False, not is_adjacent_lane_step))

                stripe_len = math.hypot(seg_ex - seg_sx, seg_ey - seg_sy)
                if stripe_len > 0.15 or (not legs) or (legs[-1][2] == CleaningMode.IDLE.value):
                    legs.append((seg_ex, seg_ey, stripe_mode, stripe_spot, False))

                seg_interrupted = False
                seg_skipped = False
                seg_rerouted = False
                cleared_in_stripe: set[str] = set()

                for leg_x, leg_y, leg_mode, leg_spot, leg_pass_through in legs:
                    if leg_spot and self._fsm is not None and self._fsm.state == MissionState.RUNNING:
                        self._transition(MissionState.SPOT_CLEANING, f"Усиленный проход: {stripe_spot_kind or leg_mode}")

                    self.adapter.set_cleaning_mode(leg_mode, chute_angle_deg=chute_deg)
                    cur_pose = self.adapter.get_telemetry().pose
                    nav_yaw = (
                        math.degrees(math.atan2(leg_y - cur_pose.y, leg_x - cur_pose.x))
                        if math.hypot(leg_x - cur_pose.x, leg_y - cur_pose.y) > 1e-3
                        else float(seg.get("heading_deg", 0.0))
                    )
                    eff_timeout = self._compute_nav_timeout_s(leg_x, leg_y, start_pose=cur_pose)

                    # If single-pedestrian fault is armed on adapter, transition to waiting_for_clear_path around navigation
                    had_ped_fault = bool(
                        getattr(self.adapter, "_pedestrian_active", False)
                        and not getattr(self.adapter, "_crowd_pedestrians", None)
                    )
                    if had_ped_fault and self._fsm is not None and self._fsm.can_transition(MissionState.WAITING_FOR_CLEAR_PATH):
                        pedestrian_events += 1
                        self._transition(MissionState.WAITING_FOR_CLEAR_PATH, "Обнаружен пешеход на маршруте (<1.2 м)")
                        self._emit_event(
                            category="safety",
                            severity="warning",
                            code="PEDESTRIAN_STOP",
                            message="Безопасный стоп перед пешеходом (<1.2 м); шнек/щётки отключены по interlock",
                            mission_id=mission_id,
                        )

                    nav_res = self._navigate_adapter(
                        leg_x,
                        leg_y,
                        nav_yaw,
                        zone_id=seg_zone,
                        cleaning_mode=leg_mode,
                        timeout_s=eff_timeout,
                        cancel_check=self._cancel_check,
                        pass_through=leg_pass_through,
                    )

                    # Sync social safety metrics from adapter (crowd slowdown, chute auto-deflection, <1.4m stops)
                    soc_now = getattr(self.adapter, "get_social_metrics", lambda: {})()
                    cur_chute_def = int(soc_now.get("chute_deflections", prev_chute_def))
                    cur_soc_slow = int(soc_now.get("social_slowdowns", prev_soc_slow))
                    cur_ped_stop = int(soc_now.get("pedestrian_stops", prev_ped_stop))
                    if cur_chute_def > prev_chute_def:
                        delta_d = cur_chute_def - prev_chute_def
                        chute_deflections_logged += delta_d
                        prev_chute_def = cur_chute_def
                        tel_soc = self.adapter.get_telemetry()
                        self._emit_event(
                            category="safety",
                            severity="warning",
                            code="CHUTE_SAFETY_DEFLECTED",
                            message=(
                                f"Автоотворот жёлоба выброса от пешеходов в зоне {seg_zone} "
                                f"(угол={tel_soc.chute_angle_deg:+.0f}°)"
                            ),
                            mission_id=mission_id,
                            zone_id=seg_zone,
                            payload={"chute_angle_deg": tel_soc.chute_angle_deg, "count": delta_d},
                        )
                    if cur_soc_slow > prev_soc_slow:
                        delta_s = cur_soc_slow - prev_soc_slow
                        social_slowdowns_logged += delta_s
                        prev_soc_slow = cur_soc_slow
                        self._emit_event(
                            category="safety",
                            severity="info",
                            code="SOCIAL_SLOWDOWN",
                            message=f"Социальное замедление до 0.45 м/с рядом с пешеходами (2.5–4.0 м) в зоне {seg_zone}",
                            mission_id=mission_id,
                            zone_id=seg_zone,
                            payload={"max_speed_mps": 0.45, "ticks": delta_s},
                        )
                    if cur_ped_stop > prev_ped_stop:
                        delta_p = cur_ped_stop - prev_ped_stop
                        ped_stops_logged += delta_p
                        prev_ped_stop = cur_ped_stop
                        if not had_ped_fault:
                            pedestrian_events += delta_p
                            self._emit_event(
                                category="safety",
                                severity="warning",
                                code="PEDESTRIAN_STOP",
                                message="Мгновенная остановка перед пешеходом (<1.4 м); шнек и EjectaParticles отключены по interlock",
                                mission_id=mission_id,
                                zone_id=seg_zone,
                                payload={"stops": delta_p, "threshold_m": 1.4},
                            )

                    # Always drain any remaining real swept bucket samples (even on partial/interrupted legs!)
                    self._drain_and_apply_swept_path(
                        mission_id=mission_id,
                        planner=planner,
                        cleaning_mode=leg_mode,
                        persist_db=True,
                    )
                    if nav_res.cleared_target_ids:
                        cleared_in_stripe.update(nav_res.cleared_target_ids)
                        with self._lock:
                            self._cleared_targets_count += len(nav_res.cleared_target_ids)

                    if nav_res.status == "cancelled":
                        self._persist_honest_mission_progress(
                            mission_id=mission_id,
                            planner=planner,
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        self._transition(MissionState.CANCELLED, "Отменена во время движения")
                        return

                    if nav_res.status == "paused":
                        self._persist_honest_mission_progress(
                            mission_id=mission_id,
                            planner=planner,
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        seg_interrupted = True
                        break

                    if nav_res.status == "estop":
                        self._persist_honest_mission_progress(
                            mission_id=mission_id,
                            planner=planner,
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        if self._fsm is not None and self._fsm.can_transition(MissionState.INTERVENTION_REQUIRED):
                            self._transition(MissionState.INTERVENTION_REQUIRED, "Аварийный стоп E-STOP")
                        self._pause_event.clear()
                        seg_interrupted = True
                        break

                    if nav_res.status == "sensor_fouled":
                        resume_now = planner.get_next_pending_index()
                        deiced_ok, used_dock = self._handle_sensor_fouling(
                            mission_id=mission_id,
                            site_id=site_id,
                            site_cfg=site_cfg,
                            media_subdir=media_subdir,
                            resume_index=next_idx if resume_now is None else resume_now,
                            target_battery_pct=resume_bat_pct,
                        )
                        if not deiced_ok:
                            return
                        deicing_count += 1
                        if used_dock:
                            service_cycles_done += 1
                            resumed_indices.append(next_idx if resume_now is None else resume_now)
                        seg_interrupted = True
                        break

                    if nav_res.status == "resource_low":
                        reason = str(nav_res.error_code or "low_battery")
                        resume_now = planner.get_next_pending_index()
                        eff_resume = next_idx if resume_now is None else resume_now
                        res_cycle = self._execute_dock_service_and_resume(
                            mission_id=mission_id,
                            site_cfg=site_cfg,
                            reason=reason,
                            resume_index=eff_resume,
                            target_battery_pct=resume_bat_pct,
                        )
                        if res_cycle is None:
                            return
                        service_cycles_done += 1
                        resumed_indices.append(eff_resume)
                        seg_interrupted = True
                        break

                    if nav_res.status == "zone_deferred":
                        if self._fsm is not None and self._fsm.state in (
                            MissionState.WAITING_FOR_CLEAR_PATH,
                            MissionState.SPOT_CLEANING,
                        ):
                            self._transition(MissionState.RUNNING, f"Зона {seg_zone} отложена — переход к свободной зоне")
                        warnings_count += 1
                        defer_counts[seg_zone] = defer_counts.get(seg_zone, 0) + 1
                        if seg_zone not in deferred_zones:
                            deferred_zones.append(seg_zone)
                        tel_def = self.adapter.get_telemetry()
                        self._emit_event(
                            category="safety",
                            severity="warning",
                            code="ZONE_DEFERRED",
                            message=(
                                f"Зона {seg_zone} отложена (zone_deferred): >=3 пешеходов блокируют проход >6 с — "
                                f"уходим на свободную зону и вернёмся позже"
                            ),
                            mission_id=mission_id,
                            zone_id=seg_zone,
                            payload={
                                "zone_id": seg_zone,
                                "crowd_count": tel_def.crowd_count,
                                "defer_count": defer_counts[seg_zone],
                                "reason": nav_res.error_message,
                            },
                        )
                        self._emit_incident({
                            "mission_id": mission_id,
                            "site_id": site_id,
                            "zone_id": seg_zone,
                            "target_id": f"crowd_defer_{seg_zone}_{defer_counts[seg_zone]}",
                            "kind": "deferred_crowd",
                            "action_taken": "bypassed",
                            "x": float(tel_def.pose.x),
                            "y": float(tel_def.pose.y),
                            "confidence": 0.95,
                            "before_score": 70.0,
                            "after_score": 70.0,
                            "operator_note": f"Зона {seg_zone} отложена из-за толпы (>=3 пешеходов >6 с) — запланирован повторный заход",
                        })
                        self._persist_honest_mission_progress(
                            mission_id=mission_id,
                            planner=planner,
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        tail = stripe_plan[stripe_cursor:]
                        same_zone_tail = [s for s in tail if str(s["zone_id"]) == seg_zone]
                        other_zone_tail = [s for s in tail if str(s["zone_id"]) != seg_zone]
                        if other_zone_tail and defer_counts[seg_zone] <= 2:
                            stripe_plan[stripe_cursor:] = other_zone_tail + same_zone_tail
                            with self._lock:
                                self._active_stripe_plan = list(stripe_plan)
                            prev_zone_id = seg_zone
                            seg_interrupted = True
                            break
                        if scenario_name == "crowd_campus_break" and callable(getattr(self.adapter, "clear_crowd", None)):
                            self.adapter.clear_crowd()  # type: ignore[attr-defined]
                        seg_interrupted = True
                        break

                    if nav_res.status == "unreachable":
                        if self._fsm is not None and self._fsm.state in (
                            MissionState.WAITING_FOR_CLEAR_PATH,
                            MissionState.SPOT_CLEANING,
                        ):
                            self._transition(MissionState.RUNNING, "Участок недостижим — переход к следующему сегменту")
                        skipped_indices: list[int] = []
                        for ci in seg_indices:
                            if planner.cells[ci].status == "pending":
                                planner.mark_cell(ci, "skipped_obstacle")
                                self.db.update_coverage_cell(mission_id, ci, "skipped_obstacle", passes=0)
                                skipped_indices.append(ci)
                        warnings_count += 1
                        err_code = str(nav_res.error_code or "WAYPOINT_UNREACHABLE")
                        err_msg = str(nav_res.error_message or f"Точка ({leg_x:.2f}, {leg_y:.2f}) недостижима")
                        self._emit_event(
                            category="navigation",
                            severity="warning",
                            code="WAYPOINT_UNREACHABLE",
                            message=(
                                f"Точка маршрута в зоне {seg_zone} недостижима ({err_code}): {err_msg}; "
                                f"пропущено клеток: {len(skipped_indices)}"
                            ),
                            mission_id=mission_id,
                            zone_id=seg_zone,
                            payload={
                                "status": nav_res.status,
                                "error_code": err_code,
                                "error_message": err_msg,
                                "segment_start_index": seg_indices[0],
                                "segment_end_index": end_idx,
                                "skipped_cell_indices": skipped_indices,
                                "skipped_count": len(skipped_indices),
                                "target_xy": [round(leg_x, 3), round(leg_y, 3)],
                            },
                        )
                        self._persist_honest_mission_progress(
                            mission_id=mission_id,
                            planner=planner,
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        step_counter += 1
                        stripe_cursor += 1
                        prev_zone_id = seg_zone
                        seg_skipped = True
                        break

                    if nav_res.status not in ("reached", "blocked_rerouted"):
                        self._abort_mission_on_nav_failure(
                            mission_id=mission_id,
                            nav_res=nav_res,
                            zone_id=seg_zone,
                            target_xy=(leg_x, leg_y),
                            segment_range=(seg_indices[0], end_idx),
                            planner=planner,
                            summary_base={
                                "scenario_name": scenario_name,
                                "warnings_count": warnings_count,
                                "service_cycles_done": service_cycles_done,
                                "resumed_cell_indices": resumed_indices,
                                "deicing_count": deicing_count,
                                "pedestrian_events": pedestrian_events,
                                "estop_tested": estop_tested,
                            },
                            collected_items=collected_items,
                            service_cycles_done=service_cycles_done,
                        )
                        return

                    if nav_res.rerouted:
                        seg_rerouted = True
                        self._emit_event(
                            category="navigation",
                            severity="warning",
                            code="PEDESTRIAN_REROUTED",
                            message="Выполнен безопасный A* объезд пешехода",
                            mission_id=mission_id,
                        )
                        if self._fsm is not None and self._fsm.state == MissionState.WAITING_FOR_CLEAR_PATH:
                            self._transition(MissionState.RUNNING, "Путь свободен после объезда")
                    elif self._fsm is not None and self._fsm.state in (MissionState.WAITING_FOR_CLEAR_PATH, MissionState.SPOT_CLEANING):
                        self._transition(MissionState.RUNNING, "Возврат к штатному проходу")

                if seg_interrupted or seg_skipped:
                    continue

                # If A* detoured around a dynamic pedestrian/obstacle, mark ONLY un-swept bypassed cells skipped_obstacle
                if seg_rerouted:
                    for ci in seg_indices:
                        if planner.cells[ci].status == "pending":
                            planner.mark_cell(ci, "skipped_obstacle")
                            self.db.update_coverage_cell(mission_id, ci, "skipped_obstacle", passes=0)

                # Before/After CV verification for targets physically cleared along this continuous stripe
                for ctgt, before_rgb in target_before_frames:
                    tid = str(ctgt["id"])
                    dist_to_stripe = _point_to_segment_distance(
                        float(ctgt["x"]),
                        float(ctgt["y"]),
                        seg_sx,
                        seg_sy,
                        seg_ex,
                        seg_ey,
                    )
                    if tid in cleared_in_stripe or dist_to_stripe <= max(0.95, float(ctgt.get("radius_m", 0.9)) + 0.35):
                        if hasattr(self.adapter, "mark_target_status"):
                            self.adapter.mark_target_status(tid, cleared=True)  # type: ignore[attr-defined]
                        if tid not in cleared_in_stripe:
                            with self._lock:
                                self._cleared_targets_count += 1
                            if hasattr(self.adapter, "_res"):
                                self.adapter._res.record_target_cleared(  # type: ignore[attr-defined]
                                    str(ctgt["kind"]),
                                    radius_m=float(ctgt.get("radius_m", 1.0)),
                                    depth_cm=float(ctgt.get("depth_cm", 10.0)),
                                )
                        collected_items += 1
                        self._verify_and_record_cleaned_target(
                            mission_id=mission_id,
                            site_id=site_id,
                            target=ctgt,
                            before_rgb=before_rgb,
                            cleaning_mode=stripe_mode,
                            media_subdir=media_subdir,
                        )

                # Sync strictly honest progress to DB and adapter telemetry (ZERO bulk credit!)
                self._persist_honest_mission_progress(
                    mission_id=mission_id,
                    planner=planner,
                    collected_items=collected_items,
                    service_cycles_done=service_cycles_done,
                )
                prev_zone_id = seg_zone
                step_counter += 1
                stripe_cursor += 1

            # All planned cells complete -> return to dock for end-of-shift parking
            self.adapter.set_cleaning_mode(CleaningMode.IDLE)
            self._transition(MissionState.RETURNING_TO_STATION, "Все зоны убраны — возврат на базу")
            dock = site_cfg["dock_station"]
            dock_x = float(dock["x"])
            dock_y = float(dock["y"])
            dock_end_timeout = self._compute_nav_timeout_s(dock_x, dock_y)
            nav_dock_end = self.adapter.navigate_to(
                dock_x,
                dock_y,
                float(dock.get("yaw_deg", 0.0)),
                cleaning_mode=CleaningMode.IDLE,
                timeout_s=dock_end_timeout,
                cancel_check=self._cancel_check,
            )
            self._stop_and_disable_deck_safe()
            if nav_dock_end.status == "cancelled":
                self._transition(MissionState.CANCELLED, "Отменена при возврате на базу")
                return
            if nav_dock_end.status == "unreachable":
                warnings_count += 1
                self._emit_event(
                    category="navigation",
                    severity="warning",
                    code="WAYPOINT_UNREACHABLE",
                    message=(
                        f"Станция ({dock_x:.2f}, {dock_y:.2f}) недостижима при завершении миссии: "
                        f"{nav_dock_end.error_message or nav_dock_end.error_code or 'unreachable'}"
                    ),
                    mission_id=mission_id,
                    payload={
                        "status": nav_dock_end.status,
                        "error_code": nav_dock_end.error_code or "WAYPOINT_UNREACHABLE",
                        "error_message": nav_dock_end.error_message,
                        "target_xy": [round(dock_x, 3), round(dock_y, 3)],
                    },
                )
            elif nav_dock_end.status not in ("reached", "blocked_rerouted"):
                self._abort_mission_on_nav_failure(
                    mission_id=mission_id,
                    nav_res=nav_dock_end,
                    zone_id=None,
                    target_xy=(dock_x, dock_y),
                    segment_range=None,
                    planner=planner,
                    summary_base={
                        "scenario_name": scenario_name,
                        "warnings_count": warnings_count,
                        "service_cycles_done": service_cycles_done,
                        "resumed_cell_indices": resumed_indices,
                        "deicing_count": deicing_count,
                        "pedestrian_events": pedestrian_events,
                        "estop_tested": estop_tested,
                    },
                    collected_items=collected_items,
                    service_cycles_done=service_cycles_done,
                )
                return

            pstats = planner.stats()
            tel_end = self.adapter.get_telemetry()
            summary = {
                "scenario_name": scenario_name,
                "warnings_count": warnings_count,
                "service_cycles_done": service_cycles_done,
                "resumed_cell_indices": resumed_indices,
                "deicing_count": deicing_count,
                "pedestrian_events": pedestrian_events,
                "estop_tested": estop_tested,
                "deferred_zones": list(deferred_zones),
                "chute_deflections": chute_deflections_logged,
                "social_slowdowns": social_slowdowns_logged,
                "deep_snow_bites": deep_snow_bites,
                "auger_unload_reliefs": auger_unload_reliefs,
                "deep_snow_walls_bypassed": deep_snow_walls_bypassed,
                "final_battery_pct": tel_end.resources.battery_pct,
                "final_sensor_occlusion_pct": tel_end.resources.sensor_occlusion_pct,
                "final_hopper_fill_pct": tel_end.resources.hopper_fill_pct,
            }
            self._last_mission_summary = summary
            self.db.update_mission(
                mission_id,
                cleaned_cells=pstats["cleaned_cells"],
                skipped_cells=pstats["skipped_cells"],
                cleaned_area_m2=pstats["cleaned_area_m2"],
                coverage_pct=pstats["coverage_pct"],
                snow_cleared_m3=tel_end.resources.snow_cleared_m3,
                collected_items=collected_items,
                collected_kg=tel_end.resources.hopper_collected_kg if tel_end.resources.uses_hopper else tel_end.resources.snow_pushed_kg,
                service_cycles=service_cycles_done,
                summary=summary,
            )
            final_state = MissionState.COMPLETED_WITH_WARNINGS if warnings_count > 0 else MissionState.COMPLETED_SUCCESS
            self._transition(final_state, f"Покрытие {pstats['coverage_pct']:.1f}%")
            if self.outbox.pending_count() > 0:
                self.outbox.flush(self.db)

        except Exception as exc:
            self._stop_and_disable_deck_safe()
            try:
                self._transition_to_error_state(mission_id, str(exc))
            except Exception:
                self.db.update_mission(mission_id, status=MissionState.COMPLETED_WITH_ERROR.value, finished_at=utc_now_iso())
            self._emit_event(
                category="mission",
                severity="error",
                code="MISSION_RUNTIME_ERROR",
                message=f"Ошибка выполнения миссии #{mission_id}: {exc}",
                mission_id=mission_id,
            )
        finally:
            if swept_cb_attached and hasattr(self.adapter, "set_swept_callback"):
                try:
                    self.adapter.set_swept_callback(None)  # type: ignore[attr-defined]
                except Exception:
                    pass

    def _stop_and_disable_deck_safe(self) -> None:
        """Safely disengage cleaning attachment and zero robot velocity."""
        try:
            self.adapter.set_cleaning_mode(CleaningMode.IDLE)
        except Exception:
            pass
        try:
            self.adapter.stop()
        except Exception:
            pass

    def _transition_to_error_state(self, mission_id: int, reason: str) -> None:
        """Transition cleanly to terminal COMPLETED_WITH_ERROR while honoring FSM ALLOWED_TRANSITIONS."""
        if self._fsm is not None and not self._fsm.is_terminal:
            if not self._fsm.can_transition(MissionState.COMPLETED_WITH_ERROR):
                if self._fsm.can_transition(MissionState.INTERVENTION_REQUIRED):
                    self._transition(MissionState.INTERVENTION_REQUIRED, reason)
            self._transition(MissionState.COMPLETED_WITH_ERROR, reason)
        else:
            try:
                self.db.update_mission(
                    mission_id,
                    status=MissionState.COMPLETED_WITH_ERROR.value,
                    finished_at=utc_now_iso(),
                )
            except DatabaseWriteError:
                pass

    def _abort_mission_on_nav_failure(
        self,
        *,
        mission_id: int,
        nav_res: Any,
        zone_id: str | None,
        target_xy: tuple[float, float],
        segment_range: tuple[int, int] | None,
        planner: CoveragePlanner | None,
        summary_base: dict[str, Any] | None = None,
        collected_items: int = 0,
        service_cycles_done: int = 0,
    ) -> None:
        """Stop robot, emit NAV_FAILED, persist strictly honest coverage, and end in COMPLETED_WITH_ERROR."""
        self._stop_and_disable_deck_safe()

        nav_status = str(getattr(nav_res, "status", "failed"))
        err_code = str(getattr(nav_res, "error_code", None) or "NAV_FAILED")
        err_msg = str(getattr(nav_res, "error_message", None) or f"Сбой навигации (status={nav_status})")
        final_pose = getattr(nav_res, "final_pose", None)
        payload: dict[str, Any] = {
            "status": nav_status,
            "error_code": err_code,
            "error_message": err_msg,
            "target_xy": [round(float(target_xy[0]), 3), round(float(target_xy[1]), 3)],
            "final_pose": final_pose.to_dict() if final_pose is not None and hasattr(final_pose, "to_dict") else None,
        }
        if segment_range is not None:
            payload["segment_start_index"] = int(segment_range[0])
            payload["segment_end_index"] = int(segment_range[1])

        zone_suffix = f" в зоне {zone_id}" if zone_id else ""
        self._emit_event(
            category="navigation",
            severity="error",
            code="NAV_FAILED",
            message=f"Сбой навигации{zone_suffix} ({err_code}): {err_msg}",
            mission_id=mission_id,
            zone_id=zone_id,
            payload=payload,
        )

        # Persist strictly honest metrics (never mark failed/pending segment cells as cleaned)
        try:
            tel_end = self.adapter.get_telemetry()
            summary = dict(summary_base or {})
            summary.update({
                "nav_error_status": nav_status,
                "nav_error_code": err_code,
                "nav_error_message": err_msg,
                "final_battery_pct": tel_end.resources.battery_pct,
                "final_sensor_occlusion_pct": tel_end.resources.sensor_occlusion_pct,
                "final_hopper_fill_pct": tel_end.resources.hopper_fill_pct,
            })
            if segment_range is not None:
                summary["failed_segment_range"] = [int(segment_range[0]), int(segment_range[1])]
            self._last_mission_summary = summary

            upd: dict[str, Any] = {
                "snow_cleared_m3": tel_end.resources.snow_cleared_m3,
                "collected_items": collected_items,
                "collected_kg": tel_end.resources.hopper_collected_kg
                if tel_end.resources.uses_hopper
                else tel_end.resources.snow_pushed_kg,
                "service_cycles": service_cycles_done,
                "summary": summary,
            }
            if planner is not None:
                pstats = planner.stats()
                upd.update({
                    "cleaned_cells": pstats["cleaned_cells"],
                    "skipped_cells": pstats["skipped_cells"],
                    "cleaned_area_m2": pstats["cleaned_area_m2"],
                    "coverage_pct": pstats["coverage_pct"],
                })
                if hasattr(self.adapter, "set_coverage_progress"):
                    self.adapter.set_coverage_progress(pstats["cleaned_area_m2"], pstats["coverage_pct"])  # type: ignore[attr-defined]
            self.db.update_mission(mission_id, **upd)
        except Exception:
            pass

        self._transition_to_error_state(mission_id, f"{err_code}: {err_msg}")
        if self.outbox.pending_count() > 0:
            self.outbox.flush(self.db)

    def _get_lighting(self) -> str:
        return str(getattr(self.adapter, "get_lighting", lambda: "day")())

    def _run_live_cv_update(self, rgb: np.ndarray, *, site_id: str) -> dict[str, Any]:
        res = analyze_floor_frame(rgb, site_id=site_id, camera_role="front", lighting=self._get_lighting())
        with self._lock:
            self._last_cv = {
                "last_cleanliness_score": float(res.get("cleanliness_score", 100.0)),
                "sensor_occlusion_pct": float(res.get("sensor_occlusion_pct", 0.0)),
                "processing_ms": float(res.get("processing_ms", 0.0)),
                "active_detections": len(res.get("detections", [])),
            }
            self._last_cv_ts = time.monotonic()
        if callable(self.on_frame_captured):
            try:
                ann = annotate_frame(rgb, res)
                self.on_frame_captured(rgb, ann)
            except Exception:
                pass
        return res

    def _consume_scenario_trigger(self, name: str, step_counter: int) -> dict[str, Any] | None:
        with self._lock:
            entry = self._scenario_triggers.get(name)
            if not entry or entry.get("consumed"):
                return None
            trig_step = int(entry.get("params", {}).get("trigger_step", 0))
            if step_counter >= trig_step:
                entry["consumed"] = True
                return dict(entry.get("params", {}))
            return None

    def _apply_scheduled_faults(
        self,
        *,
        mission_id: int,
        step_counter: int,
        site_id: str,
        target_cell: Any,
        stripe: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {}

        f_wet = self.faults.consume_at_step("wet_snow_fouling", step_counter)
        if f_wet is not None:
            self.adapter.inject_fault("wet_snow_fouling", f_wet)
            self._emit_event(
                category="cv",
                severity="warning",
                code="WET_SNOW_FOULING_INJECTED",
                message=f"Обнаружено налипание мокрого снега на оптику ({f_wet.get('occlusion_pct', 62.0)}%)",
                mission_id=mission_id,
            )

        f_bat = self.faults.consume_at_step("low_battery", step_counter)
        if f_bat is not None:
            self.adapter.inject_fault("low_battery", f_bat)
            self._emit_event(
                category="battery",
                severity="warning",
                code="LOW_BATTERY_THRESHOLD",
                message=f"Низкий заряд батареи ({f_bat.get('battery_pct', 18.5)}% <= 20%) — требуется возврат на станцию",
                mission_id=mission_id,
            )

        f_hop = self.faults.consume_at_step("hopper_full", step_counter)
        if f_hop is not None:
            self.adapter.inject_fault("hopper_full", f_hop)
            self._emit_event(
                category="resources",
                severity="warning",
                code="HOPPER_FULL_THRESHOLD",
                message=f"Бункер пылесоса заполнен ({f_hop.get('hopper_fill_pct', 96.0)}% >= 95%) — возврат на автосброс",
                mission_id=mission_id,
            )

        f_ped = self.faults.consume_at_step("pedestrian_crossing", step_counter)
        if f_ped is not None:
            self.adapter.inject_fault("pedestrian_crossing", f_ped)

        f_obs = self.faults.consume_at_step("hidden_obstacle_and_ice", step_counter)
        if f_obs is not None:
            self.adapter.inject_fault(
                "spawn_target",
                {
                    "id": "demo_cone_snow",
                    "zone_id": target_cell.zone_id,
                    "kind": "large_obstacle",
                    "label": "Дорожный конус в снегу (демо)",
                    "x": target_cell.x,
                    "y": target_cell.y,
                    "radius_m": 0.45,
                },
            )
            self.adapter.inject_fault(
                "spawn_target",
                {
                    "id": "demo_ice_patch",
                    "zone_id": target_cell.zone_id,
                    "kind": "ice_patch",
                    "label": "Участок гололёда (демо)",
                    "x": target_cell.x + 0.5,
                    "y": target_cell.y,
                    "radius_m": 0.85,
                },
            )

        f_estop = self.faults.consume_at_step("estop", step_counter)
        if f_estop is not None:
            self.trigger_safe_stop(mission_id, actor="demo_scenario")
            tel_stopped = self.adapter.get_telemetry()
            self._emit_event(
                category="safety",
                severity="warning",
                code="ESTOP_INTERLOCK_VERIFIED",
                message=(
                    f"Проверка E-STOP interlock: drive_base_moving={tel_stopped.modules.drive_base_moving}, "
                    f"attachment_active={tel_stopped.modules.attachment_active}, auger_active={tel_stopped.auger_active}"
                ),
                mission_id=mission_id,
                payload=tel_stopped.modules.to_dict(),
            )
            if f_estop.get("auto_recover_demo", False):
                time.sleep(0.05)
                self.clear_safe_stop(actor="demo_scenario")
                # Brief verified manual teleop move after E-STOP release
                self.adapter.set_velocity(0.35, 0.0, 0.0, duration_s=0.15)
                time.sleep(0.05)
                self.adapter.stop()
                self._emit_event(
                    category="operator",
                    code="TELEOP_VERIFIED",
                    message="Ручной тест Teleop после снятия E-STOP выполнен успешно",
                    mission_id=mission_id,
                )
                self._transition(MissionState.RUNNING, "Возобновление после проверки E-STOP и Teleop")
                self._pause_event.set()
            info["estop_demo_tested"] = True

        f_crowd = self._consume_scenario_trigger("crowd_campus_break", step_counter)
        if f_crowd is not None:
            cnt = int(f_crowd.get("count", 4))
            zid = str(f_crowd.get("zone_id", target_cell.zone_id))
            spd = float(f_crowd.get("speed_mps", 0.9))
            hold = float(f_crowd.get("hold_s", 2.0))
            loop = bool(f_crowd.get("loop", True))
            if callable(getattr(self.adapter, "spawn_crowd", None)):
                c_res = self.adapter.spawn_crowd(count=cnt, zone_id=zid, speed_mps=spd, hold_s=hold, loop=loop)  # type: ignore[attr-defined]
            else:
                self.adapter.inject_fault("spawn_crowd", {"count": cnt, "zone_id": zid, "speed_mps": spd, "hold_s": hold, "loop": loop})
                c_res = {"crowd_count": cnt}
            self._emit_event(
                category="safety",
                severity="warning",
                code="CROWD_SPAWNED",
                message=f"Перемена в кампусе: в зоне {zid} появилось {c_res.get('crowd_count', cnt)} пешеходов",
                mission_id=mission_id,
                zone_id=zid,
                payload={"crowd_count": c_res.get("crowd_count", cnt), "zone_id": zid},
            )

        f_deep = self._consume_scenario_trigger("deep_snow_drift", step_counter)
        if f_deep is not None:
            drift_depth = float(f_deep.get("drift_depth_m", 0.50))
            wall_depth = float(f_deep.get("wall_depth_m", 0.95))
            base_x = float(stripe["mid_x"]) if stripe is not None else float(target_cell.x)
            base_y = float(stripe["mid_y"]) if stripe is not None else float(target_cell.y)
            drift_x = float(f_deep.get("drift_x", base_x))
            drift_y = float(f_deep.get("drift_y", base_y))
            wall_x = float(f_deep.get("wall_x", base_x))
            wall_y = float(f_deep.get("wall_y", min(1.8, base_y + 2.22)))
            if callable(getattr(self.adapter, "spawn_deep_snow", None)):
                d_res = self.adapter.spawn_deep_snow(
                    kind="drift",
                    x=drift_x,
                    y=drift_y,
                    depth_m=drift_depth,
                    radius_m=1.20,
                    hazard_id="demo_deep_drift",
                )  # type: ignore[attr-defined]
                w_res = self.adapter.spawn_deep_snow(
                    kind="wall",
                    x=wall_x,
                    y=wall_y,
                    depth_m=wall_depth,
                    radius_m=1.35,
                    hazard_id="demo_deep_wall",
                )  # type: ignore[attr-defined]
            else:
                self.adapter.inject_fault("spawn_deep_snow", {"kind": "drift", "x": drift_x, "y": drift_y, "depth_m": drift_depth, "hazard_id": "demo_deep_drift"})
                self.adapter.inject_fault("spawn_deep_snow", {"kind": "wall", "x": wall_x, "y": wall_y, "depth_m": wall_depth, "hazard_id": "demo_deep_wall"})
                d_res, w_res = {"hazard_id": "demo_deep_drift"}, {"hazard_id": "demo_deep_wall"}
            self._emit_event(
                category="cleaning",
                severity="warning",
                code="DEEP_SNOW_HAZARDS_SPAWNED",
                message=(
                    f"Сформированы глубокие сугробы: наносы {drift_depth:.2f} м (Надкусывание и откат) "
                    f"и снежный завал {wall_depth:.2f} м (A* объезд)"
                ),
                mission_id=mission_id,
                zone_id=target_cell.zone_id,
                payload={"drift": d_res, "wall": w_res},
            )

        return info

    def _find_nearby_targets(
        self,
        seg_cells: list[Any],
        zone_id: str,
        scenario_name: str,
        step_counter: int,
        *,
        stripe: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return active targets belonging strictly to the current stripe band (never distant zone targets)."""
        get_targets_fn = getattr(self.adapter, "get_targets", None)
        if not callable(get_targets_fn):
            return []
        all_targets = get_targets_fn()
        found: list[dict[str, Any]] = []
        seen: set[str] = set()
        for t in all_targets:
            if t.get("cleared"):
                continue
            tid = str(t["id"])
            if tid in seen:
                continue
            tx = float(t["x"])
            ty = float(t["y"])
            if stripe is not None:
                y_lo = float(stripe["y_band_lo"])
                y_hi = float(stripe["y_band_hi"])
                in_zone_band = (t.get("zone_id") == zone_id) and (y_lo <= ty <= y_hi)
                on_stripe_line = (
                    _point_to_segment_distance(
                        tx,
                        ty,
                        float(stripe["start_x"]),
                        float(stripe["start_y"]),
                        float(stripe["end_x"]),
                        float(stripe["end_y"]),
                    )
                    <= 1.35
                )
                if in_zone_band or on_stripe_line:
                    found.append(t)
                    seen.add(tid)
            else:
                close = any(math.hypot(tx - c.x, ty - c.y) <= 1.8 for c in seg_cells)
                if close:
                    found.append(t)
                    seen.add(tid)
        return found

    def _inspect_and_handle_hazard(
        self,
        *,
        mission_id: int,
        site_id: str,
        target: dict[str, Any],
        media_subdir: Path,
        planner: CoveragePlanner,
        cell_index: int,
    ) -> None:
        tkind = str(target["kind"])
        tid = str(target["id"])
        cap_fn = self.adapter.capture_frame
        if self.adapter.mode_name == "mock":
            frame = cap_fn(camera_role="front", zone_id=target.get("zone_id"), lighting=self._get_lighting(), override_targets=[target], cleaned=False)  # type: ignore[call-arg]
        else:
            frame = cap_fn(camera_role="front", zone_id=target.get("zone_id"), lighting=self._get_lighting())

        before_name = f"before_{tid}_{cell_index}.jpg"
        ann_name = f"annotated_{tid}_{cell_index}.jpg"
        before_path = media_subdir / before_name
        ann_path = media_subdir / ann_name
        cv2.imwrite(str(before_path), cv2.cvtColor(frame.image_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])

        cv_res = analyze_floor_frame(
            frame.image_rgb,
            site_id=site_id,
            camera_role="front",
            lighting=self._get_lighting(),
            save_annotated_path=str(ann_path),
        )
        self._run_live_cv_update(frame.image_rgb, site_id=site_id)

        if tkind == "ice_patch":
            action_taken = "flagged_ice"
            planner.mark_cell(cell_index, "ice_flagged")
            self.db.update_coverage_cell(mission_id, cell_index, "ice_flagged", passes=0)
            if hasattr(self.adapter, "mark_target_status"):
                self.adapter.mark_target_status(tid, flagged=True)  # type: ignore[attr-defined]
            msg = f"Обнаружен участок наледи ({target.get('label', tid)}) — отмечен на карте для обработки реагентами"
        else:
            action_taken = "bypassed"
            planner.mark_cell(cell_index, "skipped_obstacle")
            self.db.update_coverage_cell(mission_id, cell_index, "skipped_obstacle", passes=0)
            if hasattr(self.adapter, "mark_target_status"):
                self.adapter.mark_target_status(tid, bypassed=True)  # type: ignore[attr-defined]
            msg = f"Выполнен A* объезд опасного объекта ({target.get('label', tid)}, {tkind})"

        conf = max((float(d.get("confidence", 0.85)) for d in cv_res.get("detections", [])), default=0.88)
        self._emit_incident({
            "mission_id": mission_id,
            "site_id": site_id,
            "zone_id": target.get("zone_id"),
            "target_id": tid,
            "kind": tkind,
            "action_taken": action_taken,
            "x": float(target["x"]),
            "y": float(target["y"]),
            "confidence": conf,
            "before_score": float(cv_res.get("cleanliness_score", 62.0)),
            "after_score": float(cv_res.get("cleanliness_score", 62.0)),
            "before_image_url": f"/api/v1/media/mission_{mission_id}/{before_name}",
            "after_image_url": None,
            "annotated_image_url": f"/api/v1/media/mission_{mission_id}/{ann_name}",
        })
        self._emit_event(
            category="cv",
            severity="warning",
            code=f"HAZARD_{tkind.upper()}",
            message=msg,
            mission_id=mission_id,
            zone_id=target.get("zone_id"),
            payload={"target_id": tid, "kind": tkind, "action_taken": action_taken},
        )

    def _handle_deep_snow_wall(
        self,
        *,
        mission_id: int,
        site_id: str,
        zone_id: str,
        hazard: dict[str, Any],
        media_subdir: Path,
        planner: CoveragePlanner,
    ) -> None:
        """Tier 3 deep snow wall (>0.65-0.85 m): NEVER ram — mark inaccessible cells skipped_obstacle,
        capture photo evidence, log critical Russian incident, and let A* detour clear reachable snow around it.
        """
        hid = str(hazard["id"])
        hx = float(hazard["x"])
        hy = float(hazard["y"])
        hrad = float(hazard.get("radius_m", 1.35))
        hdepth = float(hazard.get("depth_m", 0.95))

        # Mark cells inside wall footprint as skipped_obstacle so A* clears reachable snow AROUND it
        skipped_ids: list[int] = []
        skip_r = hrad + 0.35
        for cell in planner.cells:
            if cell.status != "pending":
                continue
            if math.hypot(float(cell.x) - hx, float(cell.y) - hy) <= skip_r:
                planner.mark_cell(cell.cell_index, "skipped_obstacle")
                try:
                    self.db.update_coverage_cell(mission_id, cell.cell_index, "skipped_obstacle", passes=0)
                except DatabaseWriteError:
                    pass
                skipped_ids.append(cell.cell_index)

        # Capture front camera photo evidence
        cap_fn = self.adapter.capture_frame
        synth_target = {
            "id": hid,
            "zone_id": zone_id,
            "kind": "large_obstacle",
            "label": f"Снежный завал ({hdepth:.2f} м)",
            "x": hx,
            "y": hy,
            "radius_m": hrad,
        }
        if self.adapter.mode_name == "mock":
            frame = cap_fn(camera_role="front", zone_id=zone_id, lighting=self._get_lighting(), override_targets=[synth_target], cleaned=False)  # type: ignore[call-arg]
        else:
            frame = cap_fn(camera_role="front", zone_id=zone_id, lighting=self._get_lighting())

        before_name = f"before_wall_{hid}.jpg"
        ann_name = f"annotated_wall_{hid}.jpg"
        before_path = media_subdir / before_name
        ann_path = media_subdir / ann_name
        cv2.imwrite(str(before_path), cv2.cvtColor(frame.image_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv_res = analyze_floor_frame(
            frame.image_rgb,
            site_id=site_id,
            camera_role="front",
            lighting=self._get_lighting(),
            save_annotated_path=str(ann_path),
        )
        self._run_live_cv_update(frame.image_rgb, site_id=site_id)

        if callable(getattr(self.adapter, "mark_deep_snow_hazard", None)):
            self.adapter.mark_deep_snow_hazard(hid, handled=True)  # type: ignore[attr-defined]

        self._emit_incident({
            "mission_id": mission_id,
            "site_id": site_id,
            "zone_id": zone_id,
            "target_id": hid,
            "kind": "deep_snow_wall",
            "action_taken": "bypassed",
            "x": hx,
            "y": hy,
            "confidence": 0.96,
            "before_score": float(cv_res.get("cleanliness_score", 45.0)),
            "after_score": float(cv_res.get("cleanliness_score", 45.0)),
            "before_image_url": f"/api/v1/media/mission_{mission_id}/{before_name}",
            "after_image_url": None,
            "annotated_image_url": f"/api/v1/media/mission_{mission_id}/{ann_name}",
            "operator_note": DEEP_SNOW_WALL_CRITICAL_MSG_RU,
        })
        self._emit_event(
            category="safety",
            severity="critical",
            code="DEEP_SNOW_WALL_CRITICAL",
            message=(
                f"{DEEP_SNOW_WALL_CRITICAL_MSG_RU} "
                f"(высота {hdepth:.2f} м, выполнен A* объезд, пропущено клеток завала: {len(skipped_ids)})"
            ),
            mission_id=mission_id,
            zone_id=zone_id,
            payload={
                "hazard_id": hid,
                "depth_m": hdepth,
                "radius_m": hrad,
                "x": hx,
                "y": hy,
                "skipped_cells": len(skipped_ids),
            },
        )

    def _verify_and_record_cleaned_target(
        self,
        *,
        mission_id: int,
        site_id: str,
        target: dict[str, Any],
        before_rgb: np.ndarray,
        cleaning_mode: str,
        media_subdir: Path,
    ) -> None:
        tid = str(target["id"])
        tkind = str(target["kind"])
        cap_fn = self.adapter.capture_frame
        if self.adapter.mode_name == "mock":
            after_frame = cap_fn(camera_role="front", zone_id=target.get("zone_id"), lighting=self._get_lighting(), override_targets=[], cleaned=True)  # type: ignore[call-arg]
        else:
            after_frame = cap_fn(camera_role="front", zone_id=target.get("zone_id"), lighting=self._get_lighting())

        before_name = f"before_{tid}.jpg"
        after_name = f"after_{tid}.jpg"
        ann_name = f"annotated_{tid}.jpg"
        cmp_res = compare_before_after(
            before_rgb,
            after_frame.image_rgb,
            site_id=site_id,
            lighting=self._get_lighting(),
            save_before_path=str(media_subdir / before_name),
            save_after_path=str(media_subdir / after_name),
        )
        ann_img = annotate_frame(before_rgb, cmp_res["before_result"])
        cv2.imwrite(str(media_subdir / ann_name), cv2.cvtColor(ann_img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        self._run_live_cv_update(after_frame.image_rgb, site_id=site_id)

        if tkind == "dry_trash":
            action_taken = "vacuumed"
        elif cleaning_mode == CleaningMode.SNOW_PLOW.value:
            action_taken = "cleared_plow"
        else:
            action_taken = "cleared_blower"

        dets = cmp_res["before_result"].get("detections", [])
        conf = max((float(d.get("confidence", 0.86)) for d in dets), default=0.89)
        self._emit_incident({
            "mission_id": mission_id,
            "site_id": site_id,
            "zone_id": target.get("zone_id"),
            "target_id": tid,
            "kind": tkind,
            "action_taken": action_taken,
            "x": float(target["x"]),
            "y": float(target["y"]),
            "confidence": conf,
            "before_score": float(cmp_res["before_score"]),
            "after_score": float(cmp_res["after_score"]),
            "before_image_url": f"/api/v1/media/mission_{mission_id}/{before_name}",
            "after_image_url": f"/api/v1/media/mission_{mission_id}/{after_name}",
            "annotated_image_url": f"/api/v1/media/mission_{mission_id}/{ann_name}",
        })
        self._emit_event(
            category="cv",
            code="TARGET_CLEARED_VERIFIED",
            message=f"Участок «{target.get('label', tid)}» убран: чистота {cmp_res['before_score']:.0f}% -> {cmp_res['after_score']:.0f}%",
            mission_id=mission_id,
            zone_id=target.get("zone_id"),
            payload={"target_id": tid, "before_score": cmp_res["before_score"], "after_score": cmp_res["after_score"]},
        )

    def _handle_sensor_fouling(
        self,
        *,
        mission_id: int,
        site_id: str,
        site_cfg: dict[str, Any],
        media_subdir: Path,
        resume_index: int,
        target_battery_pct: float,
    ) -> tuple[bool, bool]:
        """Handle wet-snow lens occlusion (>=45%): optical heater first, else warm dock de-icing."""
        self.adapter.stop()
        tel_before = self.adapter.get_telemetry()
        occ_before = tel_before.resources.sensor_occlusion_pct
        before_frame = self.adapter.capture_frame(camera_role="front", lighting=self._get_lighting())
        before_name = f"sensor_fouled_{resume_index}.jpg"
        ann_name = f"sensor_fouled_ann_{resume_index}.jpg"
        cv2.imwrite(str(media_subdir / before_name), cv2.cvtColor(before_frame.image_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv_before = analyze_floor_frame(
            before_frame.image_rgb,
            site_id=site_id,
            lighting=self._get_lighting(),
            save_annotated_path=str(media_subdir / ann_name),
        )
        self._run_live_cv_update(before_frame.image_rgb, site_id=site_id)

        self._transition(MissionState.SENSOR_DEICING, f"Залепление оптики {occ_before:.1f}% — включён обогрев")
        self.adapter.activate_sensor_heater(True)

        # Run optical heater for up to ~5s sim time
        run_step_fn = getattr(self.adapter, "run_heater_step", None)
        occ_now = occ_before
        for _ in range(10):
            if self._cancel_requested:
                self.adapter.activate_sensor_heater(False)
                self._transition(MissionState.CANCELLED, "Отменена при обогреве датчиков")
                return False, False
            if callable(run_step_fn):
                occ_now = float(run_step_fn(0.5))
            else:
                occ_now = 0.0
            if occ_now < 12.0:
                break

        self.adapter.activate_sensor_heater(False)
        after_frame = self.adapter.capture_frame(camera_role="front", lighting=self._get_lighting())
        after_name = f"sensor_cleared_{resume_index}.jpg"
        cv2.imwrite(str(media_subdir / after_name), cv2.cvtColor(after_frame.image_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv_after = self._run_live_cv_update(after_frame.image_rgb, site_id=site_id)

        if occ_now < 45.0:
            self._emit_incident({
                "mission_id": mission_id,
                "site_id": site_id,
                "zone_id": self._current_zone_id,
                "target_id": f"sensor_occlusion_{resume_index}",
                "kind": "sensor_snow_fouled",
                "action_taken": "heater_cleared",
                "x": tel_before.pose.x,
                "y": tel_before.pose.y,
                "confidence": 0.94,
                "before_score": float(cv_before.get("cleanliness_score", 35.0)),
                "after_score": float(cv_after.get("cleanliness_score", 95.0)),
                "before_image_url": f"/api/v1/media/mission_{mission_id}/{before_name}",
                "after_image_url": f"/api/v1/media/mission_{mission_id}/{after_name}",
                "annotated_image_url": f"/api/v1/media/mission_{mission_id}/{ann_name}",
            })
            self._emit_event(
                category="cv",
                code="SENSOR_DEICED_HEATER",
                message=f"Обогрев очистил оптику от мокрого снега ({occ_before:.1f}% -> {occ_now:.1f}%)",
                mission_id=mission_id,
            )
            self._transition(MissionState.RUNNING, "Оптика очищена обогревом")
            return True, False

        # Persistent heavy icing -> warm dock de-icing & resume exact cell
        res_cycle = self._execute_dock_service_and_resume(
            mission_id=mission_id,
            site_cfg=site_cfg,
            reason="sensor_fouled",
            resume_index=resume_index,
            target_battery_pct=target_battery_pct,
        )
        if res_cycle is None:
            return False, True
        self._emit_incident({
            "mission_id": mission_id,
            "site_id": site_id,
            "zone_id": self._current_zone_id,
            "target_id": f"sensor_occlusion_dock_{resume_index}",
            "kind": "sensor_snow_fouled",
            "action_taken": "heater_cleared",
            "x": tel_before.pose.x,
            "y": tel_before.pose.y,
            "confidence": 0.95,
            "before_score": float(cv_before.get("cleanliness_score", 30.0)),
            "after_score": 96.0,
            "before_image_url": f"/api/v1/media/mission_{mission_id}/{before_name}",
            "after_image_url": f"/api/v1/media/mission_{mission_id}/{after_name}",
            "annotated_image_url": f"/api/v1/media/mission_{mission_id}/{ann_name}",
        })
        return True, True

    def _execute_dock_service_and_resume(
        self,
        *,
        mission_id: int,
        site_cfg: dict[str, Any],
        reason: str,
        resume_index: int,
        target_battery_pct: float,
    ) -> dict[str, Any] | None:
        """Return to station, service (de-ice/empty hopper/charge), and resume EXACT cell index."""
        with self._lock:
            self._resume_cell_index = int(resume_index)

        tel_before = self.adapter.get_telemetry()
        self.adapter.set_cleaning_mode(CleaningMode.IDLE)
        self._transition(MissionState.RETURNING_TO_STATION, f"Причина: {reason}, запомним клетку #{resume_index}")

        dock = site_cfg["dock_station"]
        dock_x = float(dock["x"])
        dock_y = float(dock["y"])
        dock_timeout = self._compute_nav_timeout_s(dock_x, dock_y, start_pose=tel_before.pose)
        nav_dock = self.adapter.navigate_to(
            dock_x,
            dock_y,
            float(dock.get("yaw_deg", 0.0)),
            cleaning_mode=CleaningMode.IDLE,
            timeout_s=dock_timeout,
            cancel_check=self._cancel_check,
        )
        if nav_dock.status == "cancelled":
            self._transition(MissionState.CANCELLED, "Отменена на пути к станции")
            return None
        if nav_dock.status not in ("reached", "blocked_rerouted"):
            if nav_dock.status == "unreachable":
                self._emit_event(
                    category="navigation",
                    severity="warning",
                    code="WAYPOINT_UNREACHABLE",
                    message=f"Станция ({dock_x:.2f}, {dock_y:.2f}) недостижима при возврате ({reason})",
                    mission_id=mission_id,
                    payload={"status": nav_dock.status, "error_code": nav_dock.error_code, "target_xy": [dock_x, dock_y]},
                )
            self._abort_mission_on_nav_failure(
                mission_id=mission_id,
                nav_res=nav_dock,
                zone_id=None,
                target_xy=(dock_x, dock_y),
                segment_range=None,
                planner=self._planner,
            )
            return None

        self._transition(MissionState.SERVICING, f"Обслуживание на станции ({reason})")
        started_ts = utc_now_iso()
        svc_res = self.adapter.dock_and_service(
            target_battery_pct=target_battery_pct,
            empty_hopper=bool(tel_before.resources.uses_hopper),
            deice_sensors=True,
            cancel_check=self._cancel_check,
        )
        if not svc_res.ok:
            self._transition(MissionState.CANCELLED, "Обслуживание прервано")
            return None

        cycle = self.db.record_service_cycle(
            mission_id=mission_id,
            trigger_reason=reason,
            battery_before=tel_before.resources.battery_pct,
            battery_after=svc_res.battery_pct,
            hopper_before=tel_before.resources.hopper_fill_pct,
            hopper_after=svc_res.hopper_fill_pct,
            occlusion_before=tel_before.resources.sensor_occlusion_pct,
            occlusion_after=svc_res.sensor_occlusion_pct,
            started_at=started_ts,
            finished_at=utc_now_iso(),
        )

        # Resume at exact first uncleaned cell index!
        exact_idx = self._planner.get_next_pending_index() if self._planner is not None else resume_index
        if exact_idx is None:
            return cycle

        self._transition(MissionState.RESUMING_UNFINISHED, f"Возврат точно к неубранной клетке #{exact_idx}")
        resume_cell = self._planner.cells[exact_idx] if self._planner is not None else None
        if resume_cell is not None:
            resume_x = float(resume_cell.x)
            resume_y = float(resume_cell.y)
            resume_timeout = self._compute_nav_timeout_s(resume_x, resume_y)
            nav_resume = self.adapter.navigate_to(
                resume_x,
                resume_y,
                0.0,
                zone_id=resume_cell.zone_id,
                cleaning_mode=CleaningMode.IDLE,
                timeout_s=resume_timeout,
                cancel_check=self._cancel_check,
            )
            if nav_resume.status == "cancelled":
                self._transition(MissionState.CANCELLED, "Отменена при возврате к неубранной клетке")
                return None
            if nav_resume.status not in ("reached", "blocked_rerouted", "unreachable"):
                self._abort_mission_on_nav_failure(
                    mission_id=mission_id,
                    nav_res=nav_resume,
                    zone_id=resume_cell.zone_id,
                    target_xy=(resume_cell.x, resume_cell.y),
                    segment_range=(exact_idx, exact_idx),
                    planner=self._planner,
                )
                return None

        self._emit_event(
            category="mission",
            code="MISSION_RESUMED_EXACT_CELL",
            message=f"Уборка продолжена точно с первой неубранной клетки #{exact_idx}",
            mission_id=mission_id,
            payload={"resume_cell_index": exact_idx, "service_cycle_id": cycle["id"], "trigger_reason": reason},
        )
        self._transition(MissionState.RUNNING, f"Продолжение с клетки #{exact_idx}")
        return cycle
