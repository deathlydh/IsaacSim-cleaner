"""Unit tests for 16-state Mission FSM, PersistentOutbox deduplication, and exact-cell resume."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
