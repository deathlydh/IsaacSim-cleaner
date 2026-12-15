"""Comprehensive FastAPI TestClient & WebSocket tests for CleanBot S1 backend."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from adapters.mock_cleaner import MockCleanerAdapter
from backend.main import create_app
import launcher


EXPECTED_TABLES = {
    "users",
    "sites",
    "zones",
    "missions",
    "coverage_cells",
    "incidents",
    "service_cycles",
    "events",
    "system_settings",
}


class TestBackendAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.adapter = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        self.app = create_app(
            db_path=root / "cleaner.db",
            media_dir=root / "media",
            outbox_path=root / "outbox.jsonl",
            adapter=self.adapter,
            seed_historical=True,
        )
        self._client_cm = TestClient(self.app)
        self.client = self._client_cm.__enter__()

    def tearDown(self) -> None:
        self._client_cm.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_seeded_defaults_tables_and_real_media_files(self) -> None:
        # Check all 9 SQLite WAL tables exist
        db = self.app.state.services()["db"]
        self.assertEqual(db.get_journal_mode(), "wal")
        self.assertTrue(EXPECTED_TABLES.issubset(set(db.list_tables())))

        # Default site MUST be street_plaza + snow_plow_auger
        r = self.client.get("/api/v1/system/status")
        self.assertEqual(r.status_code, 200)
        st = r.json()
        for key in (
            "ok",
            "backend_ready",
            "cv_ready",
            "isaac_connected",
            "active_mode",
            "active_site_id",
            "active_attachment_type",
            "lighting",
            "active_user",
            "outbox_pending",
            "active_mission_id",
        ):
            self.assertIn(key, st)
        self.assertEqual(st["active_site_id"], "street_plaza")
        self.assertEqual(st["active_attachment_type"], "snow_plow_auger")

        # 2 historical completed missions (1 street_plaza + 1 campus_hall)
        rm = self.client.get("/api/v1/missions")
        self.assertEqual(rm.status_code, 200)
        missions = rm.json()["items"]
        self.assertEqual(len(missions), 2)
        self.assertEqual({m["site_id"] for m in missions}, {"street_plaza", "campus_hall"})

        # Every seeded incident image URL MUST serve valid JPEG bytes
        ri = self.client.get("/api/v1/incidents")
        self.assertEqual(ri.status_code, 200)
        incidents = ri.json()["items"]
        self.assertGreaterEqual(len(incidents), 8)
        checked_imgs = 0
        for inc in incidents:
            for field in ("before_image_url", "after_image_url", "annotated_image_url"):
                url = inc.get(field)
                if url:
                    resp_img = self.client.get(url)
                    self.assertEqual(resp_img.status_code, 200, f"Missing seeded media: {url}")
                    self.assertTrue(resp_img.content.startswith(b"\xff\xd8\xff"))
                    checked_imgs += 1
        self.assertGreaterEqual(checked_imgs, 14)

    def test_system_switches_map_zones_and_settings(self) -> None:
        # Switch site to campus_hall -> auto-selects indoor_vacuum
        r_site = self.client.post("/api/v1/system/site", json={"site_id": "campus_hall"})
        self.assertEqual(r_site.status_code, 200)
        self.assertEqual(r_site.json()["active_site_id"], "campus_hall")
        self.assertEqual(r_site.json()["active_attachment_type"], "indoor_vacuum")

        # Manual attachment swap & lighting change
        r_att = self.client.post("/api/v1/system/attachment", json={"attachment_type": "snow_plow_auger"})
        self.assertEqual(r_att.status_code, 200)
        self.assertEqual(r_att.json()["active_attachment_type"], "snow_plow_auger")

        r_light = self.client.post("/api/v1/system/lighting", json={"lighting": "dusk"})
        self.assertEqual(r_light.status_code, 200)
        self.assertEqual(r_light.json()["lighting"], "dusk")

        # Switch back to street_plaza
        self.client.post("/api/v1/system/site", json={"site_id": "street_plaza"})

        # Mode switch mock -> real_cleanbot -> mock and Isaac probe (non-crashing)
        self.assertEqual(self.client.post("/api/v1/system/mode", json={"mode": "real_cleanbot"}).status_code, 200)
        self.assertEqual(self.client.post("/api/v1/system/mode", json={"mode": "mock"}).status_code, 200)
        r_probe = self.client.post("/api/v1/system/isaac/probe")
        self.assertEqual(r_probe.status_code, 200)
        self.assertIn("reachable", r_probe.json())

        # Map & zones config
        r_map = self.client.get("/api/v1/map?site_id=street_plaza")
        self.assertEqual(r_map.status_code, 200)
        mp = r_map.json()
        for k in ("site", "bounds_m", "dock_station", "snow_dump_zones", "zones", "static_obstacles", "targets", "coverage_cells", "heatmap"):
            self.assertIn(k, mp)
        self.assertEqual(len(mp["zones"]), 4)
        self.assertEqual(len(mp["snow_dump_zones"]), 2)

        r_z = self.client.get("/api/v1/zones?site_id=street_plaza")
        self.assertEqual(r_z.status_code, 200)
        self.assertEqual(len(r_z.json()["items"]), 4)

        r_zput = self.client.put(
            "/api/v1/zones/config",
            json={
                "site_id": "street_plaza",
                "zones": [{"id": "E1", "enabled": True, "priority": 1, "default_mode": "turbo", "order_index": 0}],
            },
        )
        self.assertEqual(r_zput.status_code, 200)
        e1 = next(z for z in r_zput.json()["items"] if z["id"] == "E1")
        self.assertEqual(e1["default_mode"], "turbo")

        # Settings GET / PUT
        r_set = self.client.get("/api/v1/settings")
        self.assertEqual(r_set.status_code, 200)
        r_set_put = self.client.put("/api/v1/settings", json={"battery_return_pct": 22.0})
        self.assertEqual(r_set_put.status_code, 200)
        self.assertEqual(r_set_put.json()["battery_return_pct"], 22.0)

    def test_robot_controls_camera_and_reports_pdf_csv(self) -> None:
        # Cleaning mode + teleop interlock + heater + E-STOP
        r_cm = self.client.post("/api/v1/robot/cleaning-mode", json={"mode": "snow_blower", "chute_angle_deg": 30.0})
        self.assertEqual(r_cm.status_code, 200)
        self.assertFalse(r_cm.json()["auger_active"])  # stationary -> interlocked OFF

        r_tel = self.client.post("/api/v1/robot/teleop", json={"vx": 0.4, "vy": 0.0, "wz": 0.0, "duration_s": 0.6})
        self.assertEqual(r_tel.status_code, 200)
        self.assertTrue(r_tel.json()["ok"])
        self.assertTrue(r_tel.json()["modules"]["attachment_interlock_ok"])

        r_es = self.client.post("/api/v1/robot/safe-stop")
        self.assertEqual(r_es.status_code, 200)
        self.assertTrue(r_es.json()["estop_active"])
        r_tel_blk = self.client.post("/api/v1/robot/teleop", json={"vx": 0.4, "vy": 0.0, "wz": 0.0, "duration_s": 0.3})
        self.assertFalse(r_tel_blk.json()["ok"])
        self.assertEqual(self.client.post("/api/v1/robot/clear-estop").status_code, 200)

        r_ht = self.client.post("/api/v1/robot/sensor-heater", json={"enabled": True})
        self.assertEqual(r_ht.status_code, 200)
        self.assertTrue(r_ht.json()["sensor_heater_active"])

        # Camera latest.jpg (front & floor) + MJPEG stream
        for cam_role in ("front", "floor"):
            r_jpg = self.client.get(f"/api/v1/camera/latest.jpg?overlay=1&camera={cam_role}")
            self.assertEqual(r_jpg.status_code, 200)
            self.assertTrue(r_jpg.content.startswith(b"\xff\xd8\xff"))

        r_mjpeg = self.client.get("/api/v1/camera/stream?overlay=1&camera=front&max_frames=2")
        self.assertEqual(r_mjpeg.status_code, 200)
        self.assertIn(b"--frame", r_mjpeg.content)
        self.assertIn(b"Content-Type: image/jpeg", r_mjpeg.content)

        # Incident review
        inc_id = self.client.get("/api/v1/incidents").json()["items"][0]["id"]
        r_rev = self.client.patch(
            f"/api/v1/incidents/{inc_id}/review",
            json={"operator_status": "resolved", "operator_note": "Реагент нанесён"},
        )
        self.assertEqual(r_rev.status_code, 200)
        self.assertEqual(r_rev.json()["operator_status"], "resolved")
        self.assertEqual(r_rev.json()["operator_note"], "Реагент нанесён")

        # Mission Report JSON + Cyrillic PDF + UTF-8 BOM CSV on seeded mission #1
        m1_id = self.client.get("/api/v1/missions").json()["items"][-1]["id"]
        r_rep = self.client.get(f"/api/v1/reports/mission/{m1_id}")
        self.assertEqual(r_rep.status_code, 200)
        self.assertEqual(r_rep.json()["mission_id"], m1_id)

        r_pdf = self.client.get(f"/api/v1/reports/mission/{m1_id}/pdf")
        self.assertEqual(r_pdf.status_code, 200)
        self.assertEqual(r_pdf.headers["content-type"], "application/pdf")
        self.assertTrue(r_pdf.content.startswith(b"%PDF-"))
        self.assertGreater(len(r_pdf.content), 2000)

        r_csv = self.client.get(f"/api/v1/reports/mission/{m1_id}/csv")
        self.assertEqual(r_csv.status_code, 200)
        self.assertTrue(r_csv.content.startswith(b"\xef\xbb\xbf"))
        decoded_csv = r_csv.content.decode("utf-8-sig")
        self.assertIn("Миссия", decoded_csv)
        self.assertIn("Покрытие (%)", decoded_csv)

    def test_missions_lifecycle_demo_and_websockets(self) -> None:
        # Mission CRUD + lifecycle endpoints
        r_cr = self.client.post(
            "/api/v1/missions",
            json={"name": "Ручная проверка", "site_id": "street_plaza", "zone_ids": ["E1"], "auto_start": False},
        )
        self.assertEqual(r_cr.status_code, 200)
        mid = r_cr.json()["id"]
        self.assertEqual(self.client.get(f"/api/v1/missions/{mid}").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/missions/{mid}/start").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/missions/{mid}/pause").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/missions/{mid}/resume").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/missions/{mid}/return-to-station").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/missions/{mid}/safe-stop").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/missions/{mid}/cancel").status_code, 200)
        self.client.post("/api/v1/robot/clear-estop")

        # Demo scenarios endpoints
        r_sc = self.client.get("/api/v1/demo/scenarios")
        self.assertEqual(r_sc.status_code, 200)
        self.assertEqual(len(r_sc.json()["items"]), 7)

        r_tr = self.client.post(
            "/api/v1/demo/trigger",
            json={"scenario_id": "winter_snow_clear", "wait_for_completion": True},
        )
        self.assertEqual(r_tr.status_code, 200)
        self.assertTrue(r_tr.json()["ok"])

        r_rst = self.client.post("/api/v1/demo/reset")
        self.assertEqual(r_rst.status_code, 200)
        self.assertTrue(r_rst.json()["ok"])

        # Events endpoint
        r_ev = self.client.get("/api/v1/events")
        self.assertEqual(r_ev.status_code, 200)
        self.assertGreater(len(r_ev.json()["items"]), 0)

        # WS /ws/telemetry exact Contract 3 section 4 schema
        with self.client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            for top_key in ("ts", "site_id", "attachment_type", "lighting", "mission_id", "mission_state", "mission_state_ru", "robot", "resources", "coverage", "cv"):
                self.assertIn(top_key, msg)
            for mod_key in (
                "drive_base_moving",
                "drive_base_ok",
                "perception_analyzing",
                "perception_ok",
                "perception_snow_fouled",
                "attachment_type",
                "attachment_coupled",
                "attachment_interlock_ok",
                "attachment_active",
            ):
                self.assertIn(mod_key, msg["robot"]["modules"])
            for res_key in (
                "battery_pct",
                "voltage_v",
                "remaining_min",
                "charging",
                "snow_cleared_m3",
                "snow_pushed_kg",
                "blade_snow_load_pct",
                "sensor_occlusion_pct",
                "sensor_heater_active",
                "hopper_fill_pct",
                "hopper_collected_kg",
                "uses_hopper",
            ):
                self.assertIn(res_key, msg["resources"])
            for cov_key in ("cleaned_area_m2", "total_area_m2", "coverage_pct", "cleaned_cells", "total_cells", "current_zone_id", "cleared_targets", "recent_cleaned_xy"):
                self.assertIn(cov_key, msg["coverage"])
            for cv_key in ("last_cleanliness_score", "sensor_occlusion_pct", "processing_ms", "active_detections"):
                self.assertIn(cv_key, msg["cv"])

        # WS /ws/events receives live event on POST /api/v1/system/lighting
        with self.client.websocket_connect("/ws/events") as ws_ev:
            self.client.post("/api/v1/system/lighting", json={"lighting": "night"})
            evt = ws_ev.receive_json()
            self.assertEqual(evt["code"], "LIGHTING_CHANGED")

        # Verify launcher check-only
        self.assertEqual(launcher.main(["--check-only", "--mode", "mock"]), 0)


if __name__ == "__main__":
    unittest.main()
