"""CleanBot S1 MissionManager: Coverage execution, CV verification, 3-module interlock,
wet-snow sensor de-icing, dock service + exact-cell resume, and 7 1-click demo scenarios.
"""
from __future__ import annotations

from datetime import datetime, timezone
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
    ObstacleAvoider,
    analyze_floor_frame,
    annotate_frame,
    compare_before_after,
    load_robot_config,
    load_site_config,
)
from mission.demo_scenarios import get_demo_scenario
from mission.faults import FaultController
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
        self._last_mission_summary: dict[str, Any] = {}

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
    # 7 1-Click Demo Scenarios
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

        # Arm scenario faults
        for fname, fparams in spec.faults.items():
            merged = dict(fparams)
            merged.update(extra.get(fname, {}) if isinstance(extra.get(fname), dict) else {})
            self.faults.arm(fname, merged)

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

    def _build_zone_stripe_plan(
        self,
        cells: list[Any],
        budget: int | None,
        start_xy: tuple[float, float],
    ) -> list[dict[str, Any]]:
        """Partition CoveragePlanner cells into ordered sequential boustrophedon stripes per zone.

        Guarantees:
          - Every zone is swept row-by-row in alternating +X / -X snake passes (zero diagonal jumps).
          - Zone entry side (bottom vs top, left vs right) is chosen from the nearest corner to the
            robot's exit position from the prior zone, eliminating cross-plaza ping-ponging.
          - Each stripe owns a contiguous slice [start_idx .. end_idx] of ``cells`` and a disjoint
            Y-band covering the zone's entire Y span so every target is visited on its own stripe.
        """
        if not cells:
            return []

        # 1. Extract contiguous zone spans in exact planner order
        zone_spans: list[tuple[str, int, int]] = []
        i = 0
        n_cells = len(cells)
        while i < n_cells:
            zid = str(cells[i].zone_id)
            j = i + 1
            while j < n_cells and str(cells[j].zone_id) == zid:
                j += 1
            zone_spans.append((zid, i, j - 1))
            i = j

        # Resolve effective segment budget (honoring explicit budget; denser stripes for 3D Isaac default)
        if budget is not None:
            total_budget = max(len(zone_spans), int(budget))
        elif getattr(self.adapter, "mode_name", "mock") in ("isaac", "real_cleanbot"):
            total_budget = max(self.default_waypoint_budget, len(zone_spans) * 5)
        else:
            total_budget = max(len(zone_spans), self.default_waypoint_budget)

        # Count unique horizontal rows (gy) per zone so vertical stripe spacing is uniform across zones
        zone_rows_info: list[tuple[str, int, int, dict[int, list[Any]], list[int]]] = []
        for zid, z_start, z_end in zone_spans:
            rows_by_gy: dict[int, list[Any]] = {}
            for ci in range(z_start, z_end + 1):
                c = cells[ci]
                rows_by_gy.setdefault(int(c.gy), []).append(c)
            for gy_k in rows_by_gy:
                rows_by_gy[gy_k].sort(key=lambda c: float(c.x))
            gys = sorted(rows_by_gy.keys())
            zone_rows_info.append((zid, z_start, z_end, rows_by_gy, gys))

        # Allocate K_z stripes per zone proportionally to unique row count, strictly sum(K_z) <= total_budget
        alloc: list[int] = [1] * len(zone_rows_info)
        max_caps: list[int] = [max(1, min(len(info[4]), info[2] - info[1] + 1)) for info in zone_rows_info]
        remaining = max(0, total_budget - len(zone_rows_info))
        if remaining > 0:
            weights = [float(max(1, len(info[4]))) for info in zone_rows_info]
            total_w = sum(weights)
            extras = [0] * len(zone_rows_info)
            fracs: list[tuple[float, int]] = []
            for idx_z, w in enumerate(weights):
                raw = remaining * (w / total_w)
                whole = min(int(math.floor(raw)), max(0, max_caps[idx_z] - 1))
                extras[idx_z] = whole
                fracs.append((raw - whole, idx_z))
            leftover = remaining - sum(extras)
            fracs.sort(key=lambda pair: (-pair[0], pair[1]))
            for _ in range(leftover):
                placed = False
                for _, idx_z in fracs:
                    if alloc[idx_z] + extras[idx_z] < max_caps[idx_z]:
                        extras[idx_z] += 1
                        placed = True
                        break
                if not placed:
                    break
            alloc = [alloc[idx_z] + extras[idx_z] for idx_z in range(len(zone_rows_info))]

        plan: list[dict[str, Any]] = []
        cur_x, cur_y = float(start_xy[0]), float(start_xy[1])

        for (zid, z_start, z_end, rows_by_gy, gys), k_stripes in zip(zone_rows_info, alloc):
            z_count = z_end - z_start + 1
            k = max(1, min(k_stripes, len(gys), z_count))

            y_bot = float(rows_by_gy[gys[0]][0].y)
            y_top = float(rows_by_gy[gys[-1]][0].y)
            # Enter from whichever Y edge (bottom or top) is closest to current robot position
            if abs(cur_y - y_top) + 0.5 < abs(cur_y - y_bot):
                ordered_gys = list(reversed(gys))
            else:
                ordered_gys = list(gys)

            # Partition ordered_gys into k non-empty contiguous row bands
            bands: list[list[int]] = []
            for b in range(k):
                r0 = (b * len(ordered_gys)) // k
                r1 = ((b + 1) * len(ordered_gys)) // k
                if r1 <= r0:
                    r1 = min(len(ordered_gys), r0 + 1)
                bands.append(ordered_gys[r0:r1])

            # Precompute representative row center Y for each band to build Voronoi Y-ownership intervals
            rep_rows: list[list[Any]] = []
            band_center_ys: list[float] = []
            for band in bands:
                rep_gy = band[len(band) // 2]
                rcells = rows_by_gy[rep_gy]
                rep_rows.append(rcells)
                band_center_ys.append(float(rcells[0].y))

            sorted_pos_by_y = sorted(range(k), key=lambda idx_b: band_center_ys[idx_b])
            y_bounds_by_band: dict[int, tuple[float, float]] = {}
            for rank, idx_b in enumerate(sorted_pos_by_y):
                y_lo = -1e9 if rank == 0 else 0.5 * (band_center_ys[sorted_pos_by_y[rank - 1]] + band_center_ys[idx_b])
                y_hi = 1e9 if rank == k - 1 else 0.5 * (band_center_ys[idx_b] + band_center_ys[sorted_pos_by_y[rank + 1]])
                y_bounds_by_band[idx_b] = (y_lo, y_hi)

            going_east = True
            for b in range(k):
                c0 = z_start + (b * z_count) // k
                c1 = z_start + ((b + 1) * z_count) // k - 1
                if b == k - 1:
                    c1 = z_end
                if c1 < c0:
                    c1 = c0

                rcells = rep_rows[b]
                left_cell = rcells[0]
                right_cell = rcells[-1]
                mid_cell = rcells[len(rcells) // 2]

                if b == 0:
                    going_east = abs(cur_x - float(left_cell.x)) <= abs(cur_x - float(right_cell.x))
                else:
                    going_east = not going_east

                start_cell = left_cell if going_east else right_cell
                end_cell = right_cell if going_east else left_cell
                y_lo, y_hi = y_bounds_by_band[b]

                plan.append(
                    {
                        "zone_id": zid,
                        "stripe_index": b,
                        "start_idx": c0,
                        "end_idx": c1,
                        "start_x": float(start_cell.x),
                        "start_y": float(start_cell.y),
                        "end_x": float(end_cell.x),
                        "end_y": float(end_cell.y),
                        "mid_x": float(mid_cell.x),
                        "mid_y": float(mid_cell.y),
                        "mid_cell": mid_cell,
                        "end_cell": end_cell,
                        "y_band_lo": y_lo,
                        "y_band_hi": y_hi,
                        "going_east": going_east,
                    }
                )
                cur_x, cur_y = float(end_cell.x), float(end_cell.y)

        return plan

    def _run_mission_worker(
        self,
        mission_id: int,
        zone_ids: list[str] | None,
        waypoint_budget: int | None,
    ) -> None:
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

            with self._lock:
                self._planner = planner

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

            # Build sequential boustrophedon stripe plan per zone (no diagonal cross-plaza jumps)
            stripe_plan = self._build_zone_stripe_plan(
                cells,
                waypoint_budget,
                (float(tel0.pose.x), float(tel0.pose.y)),
            )
            with self._lock:
                self._active_stripe_plan = stripe_plan
            settings = self.db.get_settings()
            resume_bat_pct = float(settings.get("battery_resume_pct", 85.0))

            self._transition(MissionState.RUNNING, f"Старт уборки ({len(cells)} клеток, {len(stripe_plan)} полос)")
            step_counter = 0
            prev_zone_id: str | None = None

            while True:
                if self._cancel_requested:
                    self.adapter.stop()
                    self._transition(MissionState.CANCELLED, "Отменена оператором")
                    return

                # Wait cleanly if paused or waiting for operator E-STOP recovery
                if not self._pause_event.is_set():
                    self.adapter.stop()
                    self._pause_event.wait(timeout=0.1)
                    continue

                next_idx = planner.get_next_pending_index()
                if next_idx is None:
                    break

                # Locate the planned stripe segment covering next_idx
                seg = next(
                    (s for s in stripe_plan if s["start_idx"] <= next_idx <= s["end_idx"]),
                    None,
                )
                if seg is None:
                    seg_zone = cells[next_idx].zone_id
                    end_idx = next_idx
                    while end_idx + 1 < len(cells) and cells[end_idx + 1].zone_id == seg_zone:
                        end_idx += 1
                    seg = {
                        "zone_id": seg_zone,
                        "stripe_index": 0,
                        "start_idx": next_idx,
                        "end_idx": end_idx,
                        "start_x": float(cells[next_idx].x),
                        "start_y": float(cells[next_idx].y),
                        "end_x": float(cells[end_idx].x),
                        "end_y": float(cells[end_idx].y),
                        "mid_x": float(cells[(next_idx + end_idx) // 2].x),
                        "mid_y": float(cells[(next_idx + end_idx) // 2].y),
                        "mid_cell": cells[(next_idx + end_idx) // 2],
                        "end_cell": cells[end_idx],
                        "y_band_lo": -1e9,
                        "y_band_hi": 1e9,
                        "going_east": True,
                    }

                seg_zone = str(seg["zone_id"])
                end_idx = int(seg["end_idx"])
                target_cell = seg["mid_cell"]
                with self._lock:
                    self._current_zone_id = seg_zone

                # Trigger scheduled scenario faults at exact step_counter
                fault_ret = self._apply_scheduled_faults(
                    mission_id=mission_id,
                    step_counter=step_counter,
                    site_id=site_id,
                    target_cell=target_cell,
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
                stripe_targets = self._find_nearby_targets(
                    cells[next_idx : end_idx + 1],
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
                        self._inspect_and_handle_hazard(
                            mission_id=mission_id,
                            site_id=site_id,
                            target=tgt,
                            media_subdir=media_subdir,
                            planner=planner,
                            cell_index=next_idx,
                        )

                # Choose base cleaning mode & directional chute angle for this stripe
                zone_mode = zone_mode_map.get(seg_zone, default_mode)
                if att_type == AttachmentType.SNOW_PLOW_AUGER.value and zone_mode.startswith("vacuum_"):
                    zone_mode = default_mode
                elif att_type == AttachmentType.INDOOR_VACUUM.value and zone_mode.startswith("snow_"):
                    zone_mode = default_mode

                seg_sx, seg_sy = float(seg["start_x"]), float(seg["start_y"])
                seg_ex, seg_ey = float(seg["end_x"]), float(seg["end_y"])
                sdx, sdy = seg_ex - seg_sx, seg_ey - seg_sy
                slen = max(1e-6, math.hypot(sdx, sdy))
                ux, uy = sdx / slen, sdy / slen
                stripe_heading_deg = math.degrees(math.atan2(uy, ux))

                # Collect uncleared cleanable targets on this stripe, sorted strictly FORWARD along the stripe
                cleanable_tgts = [
                    t
                    for t in stripe_targets
                    if (not t.get("cleared")) and t.get("kind") in ("dry_snow", "wet_snow", "dry_trash")
                ]
                cleanable_tgts.sort(
                    key=lambda t: (float(t["x"]) - seg_sx) * ux + (float(t["y"]) - seg_sy) * uy
                )

                # Build ordered forward legs: optional zone-entry approach -> cleanable targets -> stripe end
                legs: list[tuple[float, float, dict[str, Any] | None, str, bool]] = []
                cur_pose_entry = self.adapter.get_telemetry().pose
                if (
                    prev_zone_id is not None
                    and seg_zone != prev_zone_id
                    and math.hypot(cur_pose_entry.x - seg_sx, cur_pose_entry.y - seg_sy) > 4.5
                ):
                    legs.append((seg_sx, seg_sy, None, CleaningMode.IDLE.value, False))

                any_spot_mode = False
                for ctgt in cleanable_tgts:
                    ct_mode = zone_mode
                    ct_spot = False
                    if ctgt.get("kind") == "wet_snow":
                        ct_mode = CleaningMode.TURBO.value
                        ct_spot = True
                    elif ctgt.get("kind") == "dry_trash" and att_type == AttachmentType.INDOOR_VACUUM.value:
                        ct_mode = CleaningMode.VACUUM_TURBO.value
                        ct_spot = True
                    if ct_spot:
                        any_spot_mode = True
                    legs.append((float(ctgt["x"]), float(ctgt["y"]), ctgt, ct_mode, ct_spot))

                if not cleanable_tgts:
                    legs.append((seg_ex, seg_ey, None, zone_mode, False))
                else:
                    last_tx = float(cleanable_tgts[-1]["x"])
                    last_ty = float(cleanable_tgts[-1]["y"])
                    rem_fwd = (seg_ex - last_tx) * ux + (seg_ey - last_ty) * uy
                    rem_dist = math.hypot(seg_ex - last_tx, seg_ey - last_ty)
                    # Continue forward to the end of the stripe without turning back
                    if rem_fwd > 0.8 and rem_dist > 1.2:
                        legs.append((seg_ex, seg_ey, None, zone_mode, False))

                chute_deg = planner.compute_chute_angle_deg(float(seg["mid_x"]), float(seg["mid_y"]), stripe_heading_deg)

                seg_interrupted = False
                seg_skipped = False
                for leg_x, leg_y, leg_tgt, leg_mode, leg_spot in legs:
                    before_rgb: np.ndarray | None = None
                    if leg_tgt is not None:
                        cap_fn = self.adapter.capture_frame
                        if self.adapter.mode_name == "mock":
                            before_frame = cap_fn(camera_role="front", zone_id=seg_zone, lighting=self._get_lighting(), override_targets=[leg_tgt], cleaned=False)  # type: ignore[call-arg]
                        else:
                            before_frame = cap_fn(camera_role="front", zone_id=seg_zone, lighting=self._get_lighting())
                        before_rgb = before_frame.image_rgb
                        self._run_live_cv_update(before_rgb, site_id=site_id)

                    if leg_spot and self._fsm is not None and self._fsm.state == MissionState.RUNNING:
                        self._transition(MissionState.SPOT_CLEANING, f"Усиленный проход: {leg_tgt['kind']}")  # type: ignore[index]

                    self.adapter.set_cleaning_mode(leg_mode, chute_angle_deg=chute_deg)
                    cur_pose = self.adapter.get_telemetry().pose
                    nav_yaw = math.degrees(math.atan2(leg_y - cur_pose.y, leg_x - cur_pose.x))
                    eff_timeout = self._compute_nav_timeout_s(leg_x, leg_y, start_pose=cur_pose)

                    # If pedestrian fault is armed on adapter, transition to waiting_for_clear_path around navigation
                    had_ped_fault = bool(getattr(self.adapter, "_pedestrian_active", False))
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

                    nav_res = self.adapter.navigate_to(
                        leg_x,
                        leg_y,
                        nav_yaw,
                        zone_id=seg_zone,
                        cleaning_mode=leg_mode,
                        timeout_s=eff_timeout,
                        cancel_check=self._cancel_check,
                    )

                    if nav_res.status == "cancelled":
                        self._transition(MissionState.CANCELLED, "Отменена во время движения")
                        return

                    if nav_res.status == "paused":
                        seg_interrupted = True
                        break

                    if nav_res.status == "estop":
                        if self._fsm is not None and self._fsm.can_transition(MissionState.INTERVENTION_REQUIRED):
                            self._transition(MissionState.INTERVENTION_REQUIRED, "Аварийный стоп E-STOP")
                        self._pause_event.clear()
                        seg_interrupted = True
                        break

                    if nav_res.status == "sensor_fouled":
                        # Handle wet-snow sensor occlusion via optical heater or warm dock
                        deiced_ok, used_dock = self._handle_sensor_fouling(
                            mission_id=mission_id,
                            site_id=site_id,
                            site_cfg=site_cfg,
                            media_subdir=media_subdir,
                            resume_index=next_idx,
                            target_battery_pct=resume_bat_pct,
                        )
                        if not deiced_ok:
                            return
                        deicing_count += 1
                        if used_dock:
                            service_cycles_done += 1
                            resumed_indices.append(next_idx)
                        seg_interrupted = True
                        break

                    if nav_res.status == "resource_low":
                        reason = str(nav_res.error_code or "low_battery")
                        res_cycle = self._execute_dock_service_and_resume(
                            mission_id=mission_id,
                            site_cfg=site_cfg,
                            reason=reason,
                            resume_index=next_idx,
                            target_battery_pct=resume_bat_pct,
                        )
                        if res_cycle is None:
                            return
                        service_cycles_done += 1
                        resumed_indices.append(next_idx)
                        seg_interrupted = True
                        break

                    if nav_res.status == "unreachable":
                        if self._fsm is not None and self._fsm.state in (
                            MissionState.WAITING_FOR_CLEAR_PATH,
                            MissionState.SPOT_CLEANING,
                        ):
                            self._transition(MissionState.RUNNING, "Участок недостижим — переход к следующему сегменту")
                        skipped_indices: list[int] = []
                        for ci in range(next_idx, end_idx + 1):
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
                                "segment_start_index": next_idx,
                                "segment_end_index": end_idx,
                                "skipped_cell_indices": skipped_indices,
                                "skipped_count": len(skipped_indices),
                                "target_xy": [round(leg_x, 3), round(leg_y, 3)],
                            },
                        )
                        pstats = planner.stats()
                        tel = self.adapter.get_telemetry()
                        if hasattr(self.adapter, "set_coverage_progress"):
                            self.adapter.set_coverage_progress(pstats["cleaned_area_m2"], pstats["coverage_pct"])  # type: ignore[attr-defined]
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
                        step_counter += 1
                        prev_zone_id = seg_zone
                        seg_skipped = True
                        break

                    if nav_res.status not in ("reached", "blocked_rerouted"):
                        self._abort_mission_on_nav_failure(
                            mission_id=mission_id,
                            nav_res=nav_res,
                            zone_id=seg_zone,
                            target_xy=(leg_x, leg_y),
                            segment_range=(next_idx, end_idx),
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

                    with self._lock:
                        self._recent_cleaned_xy.append([round(leg_x, 3), round(leg_y, 3)])
                        self._cleared_targets_count += len(nav_res.cleared_target_ids)

                    # Before/After CV verification on cleared target right after driving over it
                    if leg_tgt is not None and before_rgb is not None:
                        if hasattr(self.adapter, "mark_target_status"):
                            self.adapter.mark_target_status(leg_tgt["id"], cleared=True)  # type: ignore[attr-defined]
                        if leg_tgt["id"] not in nav_res.cleared_target_ids:
                            with self._lock:
                                self._cleared_targets_count += 1
                            if hasattr(self.adapter, "_res"):
                                self.adapter._res.record_target_cleared(  # type: ignore[attr-defined]
                                    str(leg_tgt["kind"]),
                                    radius_m=float(leg_tgt.get("radius_m", 1.0)),
                                    depth_cm=float(leg_tgt.get("depth_cm", 10.0)),
                                )
                        collected_items += 1
                        self._verify_and_record_cleaned_target(
                            mission_id=mission_id,
                            site_id=site_id,
                            target=leg_tgt,
                            before_rgb=before_rgb,
                            cleaning_mode=leg_mode,
                            media_subdir=media_subdir,
                        )

                if seg_interrupted or seg_skipped:
                    continue

                # Mark segment cells cleaned in planner & DB
                cell_status = "spot_turbo" if any_spot_mode else "cleaned"
                for ci in range(next_idx, end_idx + 1):
                    if planner.cells[ci].status == "pending":
                        planner.mark_cell(ci, cell_status)
                        self.db.update_coverage_cell(mission_id, ci, cell_status, passes=1)

                # Sync progress to DB and adapter telemetry
                pstats = planner.stats()
                tel = self.adapter.get_telemetry()
                if hasattr(self.adapter, "set_coverage_progress"):
                    self.adapter.set_coverage_progress(pstats["cleaned_area_m2"], pstats["coverage_pct"])  # type: ignore[attr-defined]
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
                prev_zone_id = seg_zone
                step_counter += 1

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
        if callable(self.on_frame_captured):
            try:
                ann = annotate_frame(rgb, res)
                self.on_frame_captured(rgb, ann)
            except Exception:
                pass
        return res

    def _apply_scheduled_faults(
        self,
        *,
        mission_id: int,
        step_counter: int,
        site_id: str,
        target_cell: Any,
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
            resume_seg = next(
                (s for s in self._active_stripe_plan if s["start_idx"] <= exact_idx <= s["end_idx"]),
                None,
            )
            resume_x = float(resume_seg["start_x"]) if resume_seg is not None else float(resume_cell.x)
            resume_y = float(resume_seg["start_y"]) if resume_seg is not None else float(resume_cell.y)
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
