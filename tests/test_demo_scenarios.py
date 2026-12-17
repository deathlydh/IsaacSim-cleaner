"""End-to-end tests for all 9 1-click Demo Scenarios on MockCleanerAdapter."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from adapters.base import AttachmentType
from adapters.mock_cleaner import MockCleanerAdapter
from backend.database import DataService
from backend.seed import seed_database_if_empty
from mission.demo_scenarios import DEMO_SCENARIOS, list_demo_scenarios
from mission.faults import FaultController
from mission.manager import MissionManager
from mission.outbox import PersistentOutbox


EXPECTED_SCENARIO_IDS = {
    "winter_snow_clear",
    "wet_snow_sensor_fouling",
    "low_battery_return",
    "pedestrian_crossing",
    "hidden_obstacle_and_ice",
    "campus_vacuum_swap",
    "night_snow_and_estop",
    "crowd_campus_break",
    "deep_snow_drift",
}


class TestSevenDemoScenarios(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = DataService(db_path=self.root / "demo.db", media_dir=self.root / "media")
        seed_database_if_empty(self.db, include_historical=False)
        self.adapter = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        self.outbox = PersistentOutbox(self.root / "outbox.jsonl")
        self.faults = FaultController()
        self.mm = MissionManager(
            data_service=self.db,
            adapter=self.adapter,
            outbox=self.outbox,
            fault_controller=self.faults,
        )

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_exact_9_scenario_ids_present(self) -> None:
        items = list_demo_scenarios()
        self.assertEqual(len(items), 9)
        self.assertEqual({it["scenario_id"] for it in items}, EXPECTED_SCENARIO_IDS)
        self.assertEqual(DEMO_SCENARIOS[0].scenario_id, "winter_snow_clear")

    def test_01_winter_snow_clear(self) -> None:
        self.assertEqual(DEMO_SCENARIOS[0].recommended_zones, ("E1",))
        res = self.mm.trigger_demo_scenario("winter_snow_clear", wait_for_completion=True)
        self.assertTrue(res["ok"])
        m = res["mission"]
        self.assertEqual(m["site_id"], "street_plaza")
        self.assertEqual(m["attachment_type"], AttachmentType.SNOW_PLOW_AUGER.value)
        self.assertIn(m["status"], ("completed_success", "completed_with_warnings"))
        self.assertGreater(m["snow_cleared_m3"], 0.0)
        self.assertGreater(m["cleaned_cells"], 0)
        self.assertGreaterEqual(m["coverage_pct"], 95.0)
        # 15 dense rows at 0.74 m spacing; north row splits safely around lamp_1 (-11.0, 3.8) -> 16 stripes
        self.assertIn(len(self.mm._active_stripe_plan), (15, 16))
        incidents = self.db.list_incidents(mission_id=m["id"])
        self.assertTrue(any(i["kind"] in ("dry_snow", "wet_snow") for i in incidents))

    def test_02_wet_snow_sensor_fouling(self) -> None:
        res = self.mm.trigger_demo_scenario("wet_snow_sensor_fouling", wait_for_completion=True)
        m = res["mission"]
        self.assertIn(m["status"], ("completed_success", "completed_with_warnings"))
        self.assertGreaterEqual(m["summary"].get("deicing_count", 0), 1)
        incidents = self.db.list_incidents(mission_id=m["id"])
        self.assertTrue(any(i["kind"] == "sensor_snow_fouled" and i["action_taken"] == "heater_cleared" for i in incidents))

    def test_03_low_battery_return(self) -> None:
        res = self.mm.trigger_demo_scenario("low_battery_return", wait_for_completion=True)
        m = res["mission"]
        self.assertIn(m["status"], ("completed_success", "completed_with_warnings"))
        cycles = self.db.list_service_cycles(m["id"])
        self.assertGreaterEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["trigger_reason"], "low_battery")
        self.assertGreaterEqual(cycles[0]["battery_after"], 85.0)
        self.assertTrue(len(m["summary"].get("resumed_cell_indices", [])) >= 1)

    def test_04_pedestrian_crossing(self) -> None:
        res = self.mm.trigger_demo_scenario("pedestrian_crossing", wait_for_completion=True)
        m = res["mission"]
        self.assertIn(m["status"], ("completed_success", "completed_with_warnings"))
        codes = {e["code"] for e in self.db.list_events(mission_id=m["id"])}
        self.assertIn("PEDESTRIAN_STOP", codes)
        self.assertIn("PEDESTRIAN_REROUTED", codes)

    def test_05_hidden_obstacle_and_ice(self) -> None:
        res = self.mm.trigger_demo_scenario("hidden_obstacle_and_ice", wait_for_completion=True)
        m = res["mission"]
        self.assertEqual(m["status"], "completed_with_warnings")
        incidents = self.db.list_incidents(mission_id=m["id"])
        self.assertTrue(any(i["kind"] == "large_obstacle" and i["action_taken"] == "bypassed" for i in incidents))
        self.assertTrue(any(i["kind"] == "ice_patch" and i["action_taken"] == "flagged_ice" for i in incidents))

    def test_06_campus_vacuum_swap(self) -> None:
        res = self.mm.trigger_demo_scenario("campus_vacuum_swap", wait_for_completion=True)
        m = res["mission"]
        self.assertEqual(m["site_id"], "campus_hall")
        self.assertEqual(m["attachment_type"], AttachmentType.INDOOR_VACUUM.value)
        self.assertEqual(m["status"], "completed_with_warnings")
        incidents = self.db.list_incidents(mission_id=m["id"])
        self.assertTrue(any(i["kind"] == "wet_hazard" and i["action_taken"] == "bypassed" for i in incidents))
        cycles = self.db.list_service_cycles(m["id"])
        self.assertGreaterEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["trigger_reason"], "hopper_full")
        self.assertEqual(cycles[0]["hopper_after"], 0.0)

    def test_07_night_snow_and_estop(self) -> None:
        res = self.mm.trigger_demo_scenario("night_snow_and_estop", wait_for_completion=True)
        m = res["mission"]
        self.assertIn(m["status"], ("completed_success", "completed_with_warnings"))
        self.assertEqual(self.adapter.get_lighting(), "night")
        codes = {e["code"] for e in self.db.list_events(mission_id=m["id"])}
        self.assertIn("ESTOP_INTERLOCK_VERIFIED", codes)
        self.assertIn("TELEOP_VERIFIED", codes)
        self.assertTrue(m["summary"].get("estop_tested"))

    def test_08_crowd_campus_break(self) -> None:
        res = self.mm.trigger_demo_scenario("crowd_campus_break", wait_for_completion=True)
        self.assertTrue(res["ok"])
        m = res["mission"]
        self.assertEqual(m["site_id"], "street_plaza")
        self.assertEqual(m["status"], "completed_with_warnings")
        self.assertGreaterEqual(m["coverage_pct"], 95.0)
        summary = m["summary"]
        self.assertIn("E1", summary.get("deferred_zones", []))
        self.assertGreaterEqual(summary.get("chute_deflections", 0), 1)
        self.assertGreaterEqual(summary.get("social_slowdowns", 0), 1)
        self.assertGreaterEqual(summary.get("pedestrian_events", 0), 1)
        codes = {e["code"] for e in self.db.list_events(mission_id=m["id"], limit=400)}
        for expected_code in (
            "CROWD_SPAWNED",
            "SOCIAL_SLOWDOWN",
            "CHUTE_SAFETY_DEFLECTED",
            "PEDESTRIAN_STOP",
            "ZONE_DEFERRED",
            "ZONE_DEFERRED_REVISIT",
            "CROWD_DISPERSED",
        ):
            self.assertIn(expected_code, codes, f"Missing expected crowd event {expected_code}")

    def test_09_deep_snow_drift(self) -> None:
        res = self.mm.trigger_demo_scenario("deep_snow_drift", wait_for_completion=True)
        self.assertTrue(res["ok"])
        m = res["mission"]
        self.assertEqual(m["site_id"], "street_plaza")
        self.assertEqual(m["status"], "completed_with_warnings")
        # Reachable snow around the 0.95 m snow wall must be cleared while wall cells are honestly skipped
        self.assertGreaterEqual(m["coverage_pct"], 65.0)
        self.assertLess(m["coverage_pct"], 99.0)
        summary = m["summary"]
        self.assertGreaterEqual(summary.get("deep_snow_bites", 0), 1)
        self.assertGreaterEqual(summary.get("auger_unload_reliefs", 0), 1)
        self.assertGreaterEqual(summary.get("deep_snow_walls_bypassed", 0), 1)
        codes = {e["code"] for e in self.db.list_events(mission_id=m["id"], limit=400)}
        for expected_code in (
            "DEEP_SNOW_HAZARDS_SPAWNED",
            "DEEP_SNOW_BITE_RETRACT",
            "AUGER_OVERLOAD_RELIEF",
            "DEEP_SNOW_WALL_CRITICAL",
        ):
            self.assertIn(expected_code, codes, f"Missing expected deep snow event {expected_code}")
        incidents = self.db.list_incidents(mission_id=m["id"])
        wall_incs = [i for i in incidents if i["kind"] == "deep_snow_wall"]
        self.assertGreaterEqual(len(wall_incs), 1)
        self.assertEqual(wall_incs[0]["action_taken"], "bypassed")
        self.assertEqual(wall_incs[0]["operator_note"], "Снежный завал > 0.8 м — требуется тяжёлая техника")
        self.assertTrue(wall_incs[0]["before_image_url"])
        # Verify photo evidence file was actually saved to media directory
        photo_rel = str(wall_incs[0]["before_image_url"]).split("/api/v1/media/", 1)[-1]
        self.assertTrue((self.root / "media" / photo_rel).is_file())


if __name__ == "__main__":
    unittest.main()
