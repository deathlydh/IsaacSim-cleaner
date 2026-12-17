"""Unit tests for 16-state Mission FSM, PersistentOutbox deduplication, and exact-cell resume."""
from __future__ import annotations

from pathlib import Path
import math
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
        pose_before = self.get_telemetry().pose
        self.nav_calls.append(
            {
                "idx": idx,
                "from_x": pose_before.x,
                "from_y": pose_before.y,
                "x": x,
                "y": y,
                "yaw_deg": yaw_deg,
                "zone_id": zone_id,
                "cleaning_mode": cleaning_mode,
                "timeout_s": timeout_s,
            }
        )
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
        # Call 0: dock -> E1 start transit (IDLE), Call 1: stripe 0 sweep (cleaned!), Call 2: fails before stripe 1
        ad = _ScriptedNavAdapter([None, None, fail_res], site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        mission = mm.create_mission(name="Тест обрыва на 2-м сегменте", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        finished = mm.start_mission(mission["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)

        self.assertEqual(finished["status"], MissionState.COMPLETED_WITH_ERROR.value)
        self.assertEqual(len(ad.nav_calls), 3, "Must stop immediately on stripe 1 failure")

        cells = self.db.list_coverage_cells(mission["id"])
        cleaned_db = [c for c in cells if c["status"] in ("cleaned", "spot_turbo")]
        pending_db = [c for c in cells if c["status"] == "pending"]
        self.assertGreater(len(cleaned_db), 0)
        self.assertGreater(len(pending_db), 0)
        self.assertEqual(finished["cleaned_cells"], len(cleaned_db))
        self.assertGreater(finished["coverage_pct"], 0.0)
        self.assertLess(finished["coverage_pct"], 25.0)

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
        # Return unreachable for every dense E1 stripe (15 rows; north row split around lamp_1 -> 16 stripes),
        # leaving final dock return as reached
        ad = _ScriptedNavAdapter([unreach_res] * 16, site_id="street_plaza", step_sleep_s=0.0)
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

    def test_adaptive_nav_timeout_scales_with_distance_for_isaac_and_mock(self) -> None:
        ad_isaac = _ScriptedNavAdapter([], site_id="street_plaza", step_sleep_s=0.0)
        ad_isaac.mode_name = "isaac"
        mm_isaac = MissionManager(
            data_service=self.db,
            adapter=ad_isaac,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )

        # Direct formula check: eff_timeout = max(75.0, dist_m / 0.25 + 35.0)
        p0 = RobotPose(0.0, 0.0, 0.0)
        self.assertEqual(mm_isaac._compute_nav_timeout_s(5.0, 0.0, start_pose=p0), 75.0)
        self.assertEqual(mm_isaac._compute_nav_timeout_s(20.0, 0.0, start_pose=p0), 115.0)
        self.assertEqual(mm_isaac._compute_nav_timeout_s(40.0, 0.0, start_pose=p0), 195.0)

        # End-to-end mission on isaac mode: EVERY navigate_to call (coverage & dock return) uses adaptive timeout >= 75s
        mission = mm_isaac.create_mission(
            name="Тест адаптивного таймаута 3D",
            site_id="street_plaza",
            zone_ids=["E1", "P1"],
            auto_start=False,
        )
        finished = mm_isaac.start_mission(mission["id"], zone_ids=["E1", "P1"], waypoint_budget=6, blocking=True)
        self.assertIn(finished["status"], ("completed_success", "completed_with_warnings"))
        self.assertGreater(len(ad_isaac.nav_calls), 4)
        for call in ad_isaac.nav_calls:
            dist_m = math.hypot(
                float(call["x"]) - float(call["from_x"]),  # type: ignore[arg-type]
                float(call["y"]) - float(call["from_y"]),  # type: ignore[arg-type]
            )
            expected = round(max(75.0, dist_m / 0.25 + 35.0), 2)
            self.assertGreaterEqual(float(call["timeout_s"]), 75.0)  # type: ignore[arg-type]
            self.assertAlmostEqual(float(call["timeout_s"]), expected, delta=0.5)  # type: ignore[arg-type]

        # Mock mode keeps fast bounded timeouts while scaling safely with distance
        ad_mock = _ScriptedNavAdapter([], site_id="street_plaza", step_sleep_s=0.0)
        mm_mock = MissionManager(
            data_service=self.db,
            adapter=ad_mock,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=6,
        )
        self.assertEqual(mm_mock._compute_nav_timeout_s(5.0, 0.0, start_pose=p0), 25.0)
        self.assertGreater(mm_mock._compute_nav_timeout_s(40.0, 0.0, start_pose=p0), 60.0)

    def test_sequential_boustrophedon_stripes_without_diagonal_jumping(self) -> None:
        ad = _ScriptedNavAdapter([], site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=12,
        )

        # 1. Single-zone E1 dense boustrophedon (0.74 m lane spacing -> 15 stripes, NO fake thinning!)
        m_e1 = mm.create_mission(name="Змейка E1", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        fin_e1 = mm.start_mission(m_e1["id"], zone_ids=["E1"], waypoint_budget=6, blocking=True)
        self.assertIn(fin_e1["status"], ("completed_success", "completed_with_warnings"))
        self.assertGreaterEqual(fin_e1["coverage_pct"], 95.0)

        plan_e1 = mm._active_stripe_plan
        self.assertEqual(
            len(plan_e1),
            16,
            "E1 (10.5x11.0 m) at 0.74 m spacing must generate 15 rows (16 stripes with north row split around lamp_1)",
        )
        stripe_ys = [round(float(s["mid_y"]), 3) for s in plan_e1]
        self.assertEqual(stripe_ys, sorted(stripe_ys), "E1 stripes must progress monotonically bottom-to-top")
        # Group by distinct row_index to verify exact 0.74 m row spacing and +X/-X + chute sign alternation
        rows_e1: list[dict[str, Any]] = []
        for s in plan_e1:
            if not rows_e1 or rows_e1[-1]["row_index"] != s["row_index"]:
                rows_e1.append(s)
        self.assertEqual(len(rows_e1), 15)
        for i in range(1, len(rows_e1)):
            self.assertAlmostEqual(float(rows_e1[i]["mid_y"]) - float(rows_e1[i - 1]["mid_y"]), 0.74, places=3)
            self.assertNotEqual(
                rows_e1[i]["going_east"],
                rows_e1[i - 1]["going_east"],
                "Consecutive boustrophedon rows must alternate +X / -X",
            )
            # Dynamic chute angle flips sign with East<->West so snow always flies NORTH (+Y) away from cleared lanes
            self.assertLess(
                float(rows_e1[i]["chute_angle_deg"]) * float(rows_e1[i - 1]["chute_angle_deg"]),
                0.0,
            )

        # Every E1 stripe must be a continuous end-to-end pass (zero mid-stripe stops), clearing snow_01 & snow_02
        targets_after = {t["id"]: t for t in ad.get_targets()}
        self.assertTrue(targets_after["snow_01"]["cleared"], "snow_01 must be cleared during continuous dense pass")
        self.assertTrue(targets_after["snow_02"]["cleared"], "snow_02 must be cleared during continuous dense pass")

        # 2. Full 4-zone mission: strict zone order E1 -> S1 -> G1 -> P1, no diagonal cross-plaza jumps
        ad_full = _ScriptedNavAdapter([], site_id="street_plaza", step_sleep_s=0.0)
        mm_full = MissionManager(
            data_service=self.db,
            adapter=ad_full,
            outbox=PersistentOutbox(self.outbox_path),
            default_waypoint_budget=12,
        )
        m_full = mm_full.create_mission(name="Полная площадь по полосам", site_id="street_plaza", auto_start=False)
        fin_full = mm_full.start_mission(m_full["id"], blocking=True)
        self.assertIn(fin_full["status"], ("completed_success", "completed_with_warnings"))
        self.assertGreaterEqual(fin_full["coverage_pct"], 95.0)

        zone_seq: list[str] = []
        for c in ad_full.nav_calls:
            z = c["zone_id"]
            if z is not None and (not zone_seq or zone_seq[-1] != z):
                zone_seq.append(str(z))
        self.assertEqual(zone_seq, ["E1", "S1", "G1", "P1"], "Zones must be traversed strictly sequentially")

        # Entering P1 from G1 (east side) must begin from P1's EAST end (going west), NOT jumping diagonally to west
        p1_stripes = [s for s in mm_full._active_stripe_plan if s["zone_id"] == "P1"]
        self.assertTrue(p1_stripes)
        self.assertFalse(p1_stripes[0]["going_east"], "P1 entry after G1 must start from the closer east end")

    def test_honest_coverage_cancel_after_two_stripes_vs_full_e1(self) -> None:
        # 1. Cancel mission right after 2 real stripes on E1 -> coverage MUST honestly equal ~14-25% (NEVER 99%!)
        class _CancelAfterTwoStripesAdapter(MockCleanerAdapter):
            def __init__(self, **kwargs: object) -> None:
                super().__init__(**kwargs)  # type: ignore[arg-type]
                self.mm_ref: MissionManager | None = None
                self.mission_id_ref: int | None = None
                self.long_sweeps_done: int = 0

            def navigate_to(
                self,
                x: float,
                y: float,
                yaw_deg: float,
                zone_id: str | None = None,
                cleaning_mode: CleaningMode | str | None = None,
                timeout_s: float = 60.0,
                cancel_check: object = None,
                *,
                align_yaw: bool | None = None,
                pass_through: bool = False,
            ) -> NavigationResult:
                start_pose = self.get_telemetry().pose
                res = super().navigate_to(
                    x,
                    y,
                    yaw_deg,
                    zone_id=zone_id,
                    cleaning_mode=cleaning_mode,
                    timeout_s=timeout_s,
                    cancel_check=cancel_check,
                    align_yaw=align_yaw,
                    pass_through=pass_through,
                )
                mode_s = cleaning_mode.value if isinstance(cleaning_mode, CleaningMode) else str(cleaning_mode or "idle")
                dist = math.hypot(x - start_pose.x, y - start_pose.y)
                if mode_s != CleaningMode.IDLE.value and dist > 4.0 and res.status == "reached":
                    self.long_sweeps_done += 1
                    if self.long_sweeps_done >= 2 and self.mm_ref is not None and self.mission_id_ref is not None:
                        self.mm_ref.cancel_mission(self.mission_id_ref)
                return res

        ad_cancel = _CancelAfterTwoStripesAdapter(site_id="street_plaza", step_sleep_s=0.0)
        mm_cancel = MissionManager(
            data_service=self.db,
            adapter=ad_cancel,
            outbox=PersistentOutbox(self.outbox_path),
        )
        m_cancel = mm_cancel.create_mission(name="Честное покрытие (отмена после 2 полос)", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        ad_cancel.mm_ref = mm_cancel
        ad_cancel.mission_id_ref = m_cancel["id"]

        fin_cancel = mm_cancel.start_mission(m_cancel["id"], zone_ids=["E1"], blocking=True)
        self.assertEqual(fin_cancel["status"], MissionState.CANCELLED.value)
        self.assertEqual(ad_cancel.long_sweeps_done, 2)
        self.assertGreaterEqual(fin_cancel["coverage_pct"], 10.0)
        self.assertLessEqual(fin_cancel["coverage_pct"], 26.0, f"Expected honest ~14-22% after 2/14 stripes, got {fin_cancel['coverage_pct']}%")

        db_cells = self.db.list_coverage_cells(m_cancel["id"])
        cleaned_cnt = sum(1 for c in db_cells if c["status"] in ("cleaned", "spot_turbo"))
        pending_cnt = sum(1 for c in db_cells if c["status"] == "pending")
        self.assertEqual(fin_cancel["cleaned_cells"], cleaned_cnt)
        self.assertGreater(pending_cnt, len(db_cells) * 0.70, "Uncleaned 12 stripes must strictly remain pending")

        # 2. Full dense snake pass on E1 -> >= 95% honestly swept by the physical bucket!
        ad_full_e1 = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        mm_full_e1 = MissionManager(
            data_service=self.db,
            adapter=ad_full_e1,
            outbox=PersistentOutbox(self.outbox_path),
        )
        m_full_e1 = mm_full_e1.create_mission(name="Полная честная змейка E1", site_id="street_plaza", zone_ids=["E1"], auto_start=False)
        fin_full_e1 = mm_full_e1.start_mission(m_full_e1["id"], zone_ids=["E1"], blocking=True)
        self.assertIn(fin_full_e1["status"], ("completed_success", "completed_with_warnings"))
        self.assertGreaterEqual(fin_full_e1["coverage_pct"], 95.0)
        full_cells = self.db.list_coverage_cells(m_full_e1["id"])
        self.assertEqual(sum(1 for c in full_cells if c["status"] == "pending"), 0)

    def test_stage5_telemetry_payload_and_zone_deferred_revisit(self) -> None:
        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        mm = MissionManager(
            data_service=self.db,
            adapter=ad,
            outbox=PersistentOutbox(self.outbox_path),
        )
        # Check Stage 5 telemetry keys in MissionManager.get_telemetry_payload()
        payload = mm.get_telemetry_payload()
        robot = payload["robot"]
        for key in (
            "auger_load_pct",
            "deep_snow_mode",
            "crowd_count",
            "chute_safety_override",
            "nav_engine",
            "nav2_wsl_connected",
            "pedestrians",
            "deep_snow_hazards",
        ):
            self.assertIn(key, robot)

        # Script a zone_deferred status on stripe 0 of E1 -> must leave for S1 and return to finish E1
        def_res = NavigationResult(
            status="zone_deferred",
            final_pose=RobotPose(-14.0, -6.5, 0.0),
            error_code="CROWD_ZONE_DEFERRED",
            error_message="Толпа >=3 пешеходов >6 с",
        )
        ad_def = _ScriptedNavAdapter([None, def_res], site_id="street_plaza", step_sleep_s=0.0)
        mm_def = MissionManager(
            data_service=self.db,
            adapter=ad_def,
            outbox=PersistentOutbox(self.outbox_path),
        )
        m = mm_def.create_mission(name="Отложенная зона E1", site_id="street_plaza", zone_ids=["E1", "S1"], auto_start=False)
        fin = mm_def.start_mission(m["id"], zone_ids=["E1", "S1"], blocking=True)
        self.assertEqual(fin["status"], MissionState.COMPLETED_WITH_WARNINGS.value)
        self.assertIn("E1", fin["summary"]["deferred_zones"])
        self.assertGreaterEqual(fin["coverage_pct"], 95.0)
        codes = {e["code"] for e in self.db.list_events(mission_id=m["id"], limit=300)}
        self.assertIn("ZONE_DEFERRED", codes)
        self.assertIn("ZONE_DEFERRED_REVISIT", codes)


if __name__ == "__main__":
    unittest.main()
