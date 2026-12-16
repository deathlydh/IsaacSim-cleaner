"""Unit tests for 16-state Mission FSM, PersistentOutbox deduplication, and exact-cell resume."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from adapters.base import CleaningMode, NavigationResult, RobotPose
from adapters.mock_cleaner import MockCleanerAdapter
from backend.database import DataService
from backend.seed import seed_database_if_empty
from mission.faults import FaultController
from mission.fsm import (
    ALLOWED_TRANSITIONS,
    STATE_LABELS_RU,
    TERMINAL_STATES,
    InvalidTransitionError,
    MissionFSM,
    MissionState,
)
from mission.manager import MissionManager
from mission.outbox import PersistentOutbox


class TestMissionFSM(unittest.TestCase):
    def test_all_16_states_and_labels_present(self) -> None:
        self.assertEqual(len(MissionState), 16)
        for st in MissionState:
            self.assertIn(st, ALLOWED_TRANSITIONS)
            self.assertIn(st.value, STATE_LABELS_RU)
            self.assertTrue(len(STATE_LABELS_RU[st.value]) > 2)

    def test_valid_operational_lifecycle_and_invalid_transitions(self) -> None:
        fsm = MissionFSM(MissionState.CREATED)
        for nxt in (
            MissionState.AWAITING_MANUAL_START,
            MissionState.PREPARING,
            MissionState.RUNNING,
            MissionState.SPOT_CLEANING,
            MissionState.SENSOR_DEICING,
            MissionState.RETURNING_TO_STATION,
            MissionState.SERVICING,
            MissionState.RESUMING_UNFINISHED,
            MissionState.RUNNING,
            MissionState.WAITING_FOR_CLEAR_PATH,
            MissionState.RUNNING,
            MissionState.PAUSED,
            MissionState.RUNNING,
            MissionState.INTERVENTION_REQUIRED,
            MissionState.RUNNING,
            MissionState.COMPLETED_WITH_WARNINGS,
        ):
            fsm.transition(nxt)
        self.assertTrue(fsm.is_terminal)

        # Terminal states cannot transition anywhere else
        for term in TERMINAL_STATES:
            tfsm = MissionFSM(term)
            with self.assertRaises(InvalidTransitionError):
                tfsm.transition(MissionState.RUNNING)

        # Illegal jump from created -> servicing
        bad = MissionFSM(MissionState.CREATED)
        with self.assertRaises(InvalidTransitionError):
            bad.transition(MissionState.SERVICING)


class TestPersistentOutboxAndResume(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.db = DataService(db_path=root / "test.db", media_dir=root / "media")
        seed_database_if_empty(self.db, include_historical=False)
        self.outbox_path = root / "outbox.jsonl"

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_outbox_durability_failure_recovery_and_idempotency(self) -> None:
        ob = PersistentOutbox(self.outbox_path)
        self.assertEqual(self.db.get_journal_mode(), "wal")

        cid1 = ob.enqueue_event({
            "client_event_id": "evt-idemp-1",
            "category": "mission",
            "severity": "info",
            "code": "TEST_EVT",
            "message": "Тестовое событие 1",
        })
        # Enqueuing same client_event_id again must not duplicate in queue
        cid1_dup = ob.enqueue_event({
            "client_event_id": "evt-idemp-1",
            "category": "mission",
            "severity": "info",
            "code": "TEST_EVT",
            "message": "Дубликат",
        })
        self.assertEqual(cid1, cid1_dup)
        self.assertEqual(ob.pending_count(), 1)

        # Reload from disk preserves queue
        ob_reloaded = PersistentOutbox(self.outbox_path)
        self.assertEqual(ob_reloaded.pending_count(), 1)

        # Simulate DB write error -> item stays queued
        self.db.set_write_failure_simulation(True)
        res_err = ob_reloaded.flush(self.db)
        self.assertEqual(res_err["flushed"], 0)
        self.assertEqual(res_err["remaining"], 1)
        self.assertEqual(res_err["errors"], 1)

        # Restore DB -> flush succeeds cleanly
        self.db.set_write_failure_simulation(False)
        res_ok = ob_reloaded.flush(self.db)
        self.assertEqual(res_ok["flushed"], 1)
        self.assertEqual(res_ok["remaining"], 0)

        # Re-delivering same client_event_id directly creates 0 duplicates in SQLite
        self.db.record_event(
            category="mission",
            code="TEST_EVT",
            message="Повторная доставка",
            client_event_id="evt-idemp-1",
        )
        evts = [e for e in self.db.list_events() if e["client_event_id"] == "evt-idemp-1"]
        self.assertEqual(len(evts), 1)

    def test_exact_cell_resume_after_dock_return(self) -> None:
        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        ob = PersistentOutbox(self.outbox_path)
        fc = FaultController()
        fc.arm("low_battery", {"trigger_step": 2, "battery_pct": 18.0})
        mm = MissionManager(data_service=self.db, adapter=ad, outbox=ob, fault_controller=fc, default_waypoint_budget=8)

        mission = mm.create_mission(name="Тест точного возобновления", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=8, blocking=True)

        self.assertIn(finished["status"], ("completed_success", "completed_with_warnings"))
        cycles = self.db.list_service_cycles(mission["id"])
        self.assertGreaterEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["trigger_reason"], "low_battery")
        self.assertLessEqual(cycles[0]["battery_before"], 20.0)
        self.assertGreaterEqual(cycles[0]["battery_after"], 85.0)

        events = self.db.list_events(mission_id=mission["id"])
        resumed_evts = [e for e in events if e["code"] == "MISSION_RESUMED_EXACT_CELL"]
        self.assertEqual(len(resumed_evts), 1)
        resume_idx = resumed_evts[0]["payload"]["resume_cell_index"]
        self.assertGreater(resume_idx, 0)

        # Every cell in E1 must be either cleaned/spot_turbo/skipped/ice_flagged (0 left pending!)
        cells = self.db.list_coverage_cells(mission["id"])
        pending_left = [c for c in cells if c["status"] == "pending"]
        self.assertEqual(len(pending_left), 0)
        self.assertIn(resume_idx, finished["summary"]["resumed_cell_indices"])


class _ScriptedNavAdapter(MockCleanerAdapter):
    """Offline MockCleanerAdapter subclass returning scripted NavigationResult outcomes per call."""

    def __init__(self, outcomes: list[NavigationResult | None], **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._outcomes = list(outcomes)
        self.nav_calls: list[dict[str, object]] = []
        self.stop_calls: int = 0
        self.cleaning_mode_history: list[str] = []

    def set_cleaning_mode(self, mode: CleaningMode | str, chute_angle_deg: float | None = None) -> bool:
        mode_s = mode.value if isinstance(mode, CleaningMode) else str(mode)
        self.cleaning_mode_history.append(mode_s)
        return super().set_cleaning_mode(mode, chute_angle_deg=chute_angle_deg)

    def stop(self) -> None:
        self.stop_calls += 1
        super().stop()

    def navigate_to(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        zone_id: str | None = None,
        cleaning_mode: CleaningMode | str | None = None,
        timeout_s: float = 60.0,
        cancel_check: object = None,
    ) -> NavigationResult:
        idx = len(self.nav_calls)
        self.nav_calls.append({"idx": idx, "x": x, "y": y, "zone_id": zone_id, "cleaning_mode": cleaning_mode})
        if idx < len(self._outcomes) and self._outcomes[idx] is not None:
            return self._outcomes[idx]  # type: ignore[return-value]
        return super().navigate_to(
            x,
            y,
            yaw_deg,
            zone_id=zone_id,
            cleaning_mode=cleaning_mode,
            timeout_s=timeout_s,
            cancel_check=cancel_check,
        )


class TestNavigationFailureAndUnreachableGuards(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.db = DataService(db_path=root / "nav_guard.db", media_dir=root / "media")
        seed_database_if_empty(self.db, include_historical=False)
        self.outbox_path = root / "outbox.jsonl"

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_nav_failed_on_first_segment_logs_event_marks_zero_cleaned_and_aborts_honestly(self) -> None:
        fail_res = NavigationResult(
            status="failed",
            final_pose=RobotPose(-17.2, -10.8, 0.0),
            error_code="KIT_OFFLINE",
            error_message="Isaac Sim (:8227) не подключён",
        )
        ad = _ScriptedNavAdapter([fail_res], site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        mission = mm.create_mission(name="Тест сбоя Kit", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)

        # Must terminate cleanly in canonical error state without falsely completing remaining segments
        self.assertEqual(finished["status"], MissionState.COMPLETED_WITH_ERROR.value)
        self.assertIsNotNone(finished["finished_at"])
        self.assertEqual(mm.get_current_state(), MissionState.COMPLETED_WITH_ERROR.value)
        self.assertIsNone(mm.get_active_mission_id())
        self.assertEqual(len(ad.nav_calls), 1, "Worker loop must stop immediately after NAV_FAILED")

        # Robot must be stopped and cleaning deck explicitly disabled
        self.assertGreaterEqual(ad.stop_calls, 1)
        self.assertEqual(ad.cleaning_mode_history[-1], CleaningMode.IDLE.value)
        tel_after = ad.get_telemetry()
        self.assertEqual(tel_after.cleaning_mode, CleaningMode.IDLE.value)
        self.assertFalse(tel_after.auger_active)
        self.assertFalse(tel_after.modules.attachment_active)

        # Strictly 0 cells marked cleaned / honest 0.0% coverage
        self.assertEqual(finished["cleaned_cells"], 0)
        self.assertEqual(finished["coverage_pct"], 0.0)
        self.assertEqual(finished["cleaned_area_m2"], 0.0)
        cells = self.db.list_coverage_cells(mission["id"])
        self.assertGreater(len(cells), 0)
        cleaned_cells = [c for c in cells if c["status"] in ("cleaned", "spot_turbo")]
        self.assertEqual(len(cleaned_cells), 0)
        self.assertGreater(sum(1 for c in cells if c["status"] == "pending"), 0)

        # NAV_FAILED event must be logged with error details
        events = self.db.list_events(mission_id=mission["id"])
        nav_failed_evts = [e for e in events if e["code"] == "NAV_FAILED"]
        self.assertEqual(len(nav_failed_evts), 1)
        self.assertEqual(nav_failed_evts[0]["severity"], "error")
        self.assertEqual(nav_failed_evts[0]["payload"]["error_code"], "KIT_OFFLINE")
        self.assertIn("Isaac Sim", nav_failed_evts[0]["payload"]["error_message"])
        self.assertEqual(finished["summary"]["nav_error_code"], "KIT_OFFLINE")

    def test_nav_failed_mid_mission_preserves_honest_partial_coverage_and_stops(self) -> None:
        fail_res = NavigationResult(
            status="failed",
            final_pose=RobotPose(-12.0, -5.0, 0.0),
            error_code="KIT_DISCONNECTED",
            error_message="Потеряна связь с Isaac Sim (:8227)",
        )
        # Segment 0 succeeds (None -> default MockCleanerAdapter nav), segment 1 fails
        ad = _ScriptedNavAdapter([None, fail_res], site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        mission = mm.create_mission(name="Тест обрыва на 2-м сегменте", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)

        self.assertEqual(finished["status"], MissionState.COMPLETED_WITH_ERROR.value)
        self.assertEqual(len(ad.nav_calls), 2, "Must stop immediately on segment 1 failure")

        cells = self.db.list_coverage_cells(mission["id"])
        cleaned_db = [c for c in cells if c["status"] in ("cleaned", "spot_turbo")]
        pending_db = [c for c in cells if c["status"] == "pending"]
        self.assertGreater(len(cleaned_db), 0)
        self.assertGreater(len(pending_db), 0)
        self.assertEqual(finished["cleaned_cells"], len(cleaned_db))
        self.assertGreater(finished["coverage_pct"], 0.0)
        self.assertLess(finished["coverage_pct"], 50.0)

        # Failed segment range must remain pending (never cleaned)
        events = self.db.list_events(mission_id=mission["id"])
        nav_evts = [e for e in events if e["code"] == "NAV_FAILED"]
        self.assertEqual(len(nav_evts), 1)
        seg_start = nav_evts[0]["payload"]["segment_start_index"]
        seg_end = nav_evts[0]["payload"]["segment_end_index"]
        for c in cells:
            if seg_start <= c["cell_index"] <= seg_end:
                self.assertNotIn(c["status"], ("cleaned", "spot_turbo"))

    def test_nav_failed_from_waiting_for_clear_path_transitions_cleanly_without_fsm_error(self) -> None:
        fail_res = NavigationResult(
            status="failed",
            final_pose=RobotPose(-17.2, -10.8, 0.0),
            error_code="KIT_DRIVE_FAILED",
            error_message="drive_to_pose failed",
        )
        ad = _ScriptedNavAdapter([fail_res], site_id="street_plaza", step_sleep_s=0.0)
        # Force WAITING_FOR_CLEAR_PATH entry right before navigate_to
        ad._pedestrian_active = True
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        mission = mm.create_mission(name="Тест сбоя из WAITING_FOR_CLEAR_PATH", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)

        self.assertEqual(finished["status"], MissionState.COMPLETED_WITH_ERROR.value)
        self.assertEqual(finished["cleaned_cells"], 0)
        events = self.db.list_events(mission_id=mission["id"])
        codes = [e["code"] for e in events]
        self.assertIn("NAV_FAILED", codes)
        self.assertNotIn("MISSION_RUNTIME_ERROR", codes)

    def test_nav_unreachable_marks_skipped_obstacle_increments_warnings_and_logs_event(self) -> None:
        unreach_res = NavigationResult(
            status="unreachable",
            final_pose=RobotPose(-10.0, -4.0, 0.0),
            error_code="NAV_TIMEOUT",
            error_message="Таймаут навигации до заблокированной точки",
        )
        # Segment 0 succeeds, segment 1 is unreachable, remaining segments succeed
        ad = _ScriptedNavAdapter([None, unreach_res], site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        mission = mm.create_mission(name="Тест недостижимого сегмента", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)

        # Must finish with warnings (warnings_count >= 1) and honest reduced coverage
        self.assertEqual(finished["status"], MissionState.COMPLETED_WITH_WARNINGS.value)
        self.assertGreaterEqual(finished["summary"]["warnings_count"], 1)

        events = self.db.list_events(mission_id=mission["id"])
        unreach_evts = [e for e in events if e["code"] == "WAYPOINT_UNREACHABLE"]
        self.assertEqual(len(unreach_evts), 1)
        self.assertEqual(unreach_evts[0]["severity"], "warning")
        skipped_indices = unreach_evts[0]["payload"]["skipped_cell_indices"]
        self.assertGreater(len(skipped_indices), 0)

        cells = self.db.list_coverage_cells(mission["id"])
        cell_by_idx = {c["cell_index"]: c for c in cells}
        for idx in skipped_indices:
            self.assertEqual(cell_by_idx[idx]["status"], "skipped_obstacle")
            self.assertEqual(cell_by_idx[idx]["passes"], 0)

        cleaned_db = [c for c in cells if c["status"] in ("cleaned", "spot_turbo")]
        skipped_db = [c for c in cells if c["status"] in ("skipped_obstacle", "ice_flagged")]
        self.assertEqual(finished["cleaned_cells"], len(cleaned_db))
        self.assertEqual(finished["skipped_cells"], len(skipped_db))
        self.assertGreaterEqual(finished["skipped_cells"], len(skipped_indices))
        self.assertLess(finished["coverage_pct"], 100.0)
        self.assertEqual(sum(1 for c in cells if c["status"] == "pending"), 0)

    def test_all_segments_unreachable_reports_zero_cleaned_and_warnings(self) -> None:
        unreach_res = NavigationResult(
            status="unreachable",
            final_pose=RobotPose(-17.2, -10.8, 0.0),
            error_code="NAV_TIMEOUT",
            error_message="Все участки перекрыты",
        )
        # Return unreachable for every segment (leave final dock return as default reached)
        ad = _ScriptedNavAdapter([unreach_res] * 6, site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        mission = mm.create_mission(name="Тест полной недостижимости", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)

        self.assertEqual(finished["status"], MissionState.COMPLETED_WITH_WARNINGS.value)
        self.assertEqual(finished["cleaned_cells"], 0)
        self.assertEqual(finished["coverage_pct"], 0.0)
        self.assertEqual(finished["skipped_cells"], finished["total_cells"])
        self.assertGreaterEqual(finished["summary"]["warnings_count"], 1)
        events = self.db.list_events(mission_id=mission["id"])
        self.assertGreaterEqual(sum(1 for e in events if e["code"] == "WAYPOINT_UNREACHABLE"), 1)


if __name__ == "__main__":
    unittest.main()
