"""Comprehensive FastAPI TestClient & WebSocket tests for CleanBot S1 backend."""
from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from adapters.mock_cleaner import MockCleanerAdapter
from adapters.sim_cleaner import SimCleanerAdapter, SimCleanerConfig
from backend.main import create_app
from backend.process_orchestrator import ProcessOrchestrator
import launcher
from tools.isaac import run_in_kit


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
        # Use unused ephemeral ports so unit tests NEVER touch a live Isaac Sim (:8227/:8765)
        self.sim_adapter = SimCleanerAdapter(
            SimCleanerConfig(
                host="127.0.0.1",
                kit_port=_pick_unused_local_port(),
                camera_port=_pick_unused_local_port(),
                timeout_s=0.15,
                camera_timeout_s=0.15,
            ),
            site_id="street_plaza",
        )
        self.app = create_app(
            db_path=root / "cleaner.db",
            media_dir=root / "media",
            outbox_path=root / "outbox.jsonl",
            blackbox_dir=root / "blackbox",
            adapter=self.adapter,
            sim_adapter=self.sim_adapter,
            allow_real_spawn=False,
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

        # Demo scenarios endpoints (7 pre-merge, 9 post-merge with Stage 5 scenarios)
        r_sc = self.client.get("/api/v1/demo/scenarios")
        self.assertEqual(r_sc.status_code, 200)
        self.assertIn(len(r_sc.json()["items"]), (7, 9))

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
            for s5_key in (
                "auger_load_pct",
                "deep_snow_mode",
                "crowd_count",
                "chute_safety_override",
                "nav_engine",
                "nav2_wsl_connected",
                "pedestrians",
                "deep_snow_hazards",
            ):
                self.assertIn(s5_key, msg["robot"])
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

    def test_isaac_3d_control_endpoints_pedestrian_and_spawn_target(self) -> None:
        # 1. Offline/Mock fallback works cleanly for pedestrian start/stop
        r_start = self.client.post("/api/v1/system/isaac/pedestrian", json={"action": "start"})
        self.assertEqual(r_start.status_code, 200)
        d_start = r_start.json()
        self.assertTrue(d_start["ok"])
        self.assertTrue(d_start["running"])
        self.assertFalse(d_start["isaac_synced"])
        self.assertTrue(self.client.get("/api/v1/system/status").json()["pedestrian_running"])

        r_stop = self.client.post("/api/v1/system/isaac/pedestrian", json={"action": "stop"})
        self.assertEqual(r_stop.status_code, 200)
        self.assertFalse(r_stop.json()["running"])

        # 2. Spawn all 5 required target kinds (explicit XY + omitted XY default)
        for kind, coords in (
            ("dry_snow", {"x": -11.5, "y": -5.5}),
            ("wet_snow", {"x": -8.0, "y": -2.0}),
            ("ice_patch", {"x": 2.0, "y": -1.0}),
            ("large_obstacle", {"x": 4.5, "y": 2.5}),
            ("wet_hazard", {}),
        ):
            payload = {"kind": kind, **coords}
            r_sp = self.client.post("/api/v1/system/isaac/spawn-target", json=payload)
            self.assertEqual(r_sp.status_code, 200, f"spawn failed for {kind}: {r_sp.text}")
            body = r_sp.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["kind"], kind)
            self.assertTrue(body["target_id"])

        # Newly spawned targets appear in /api/v1/map
        mp_targets = self.client.get("/api/v1/map?site_id=street_plaza").json()["targets"]
        self.assertTrue(any(str(t["id"]).startswith("live_dry_snow_") for t in mp_targets))
        self.assertTrue(any(str(t["id"]).startswith("live_large_obstacle_") for t in mp_targets))

        # Validation rejects invalid action / kind
        self.assertEqual(self.client.post("/api/v1/system/isaac/pedestrian", json={"action": "fly"}).status_code, 422)
        self.assertEqual(self.client.post("/api/v1/system/isaac/spawn-target", json={"kind": "lava"}).status_code, 422)

        # 3. Verify live forwarding to Isaac Sim :8227 when connected
        kit_port = _pick_unused_local_port()
        unused_cam_port = _pick_unused_local_port()
        kit_cmds: list[dict[str, object]] = []

        class _LiveForwardHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    kit_cmds.append(req)
                    self.wfile.write((json.dumps({"ok": True, "cmd": req.get("cmd")}) + "\n").encode("utf-8"))
                    self.wfile.flush()

        srv = _ReuseMockKitTcpServer(("127.0.0.1", kit_port), _LiveForwardHandler)
        t_srv = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp2:
                root2 = Path(tmp2)
                sim2 = SimCleanerAdapter(
                    SimCleanerConfig(host="127.0.0.1", kit_port=kit_port, camera_port=unused_cam_port, timeout_s=0.5, camera_timeout_s=0.15),
                    site_id="street_plaza",
                )
                app2 = create_app(
                    db_path=root2 / "c2.db",
                    media_dir=root2 / "m2",
                    outbox_path=root2 / "o2.jsonl",
                    sim_adapter=sim2,
                    seed_historical=False,
                )
                with TestClient(app2) as c2:
                    self.assertEqual(c2.post("/api/v1/system/mode", json={"mode": "isaac"}).status_code, 200)
                    r1 = c2.post("/api/v1/system/isaac/pedestrian", json={"action": "start"})
                    self.assertTrue(r1.json()["isaac_synced"])
                    r2 = c2.post("/api/v1/system/isaac/pedestrian", json={"action": "stop"})
                    self.assertTrue(r2.json()["isaac_synced"])
                    r3 = c2.post(
                        "/api/v1/system/isaac/spawn-target",
                        json={"kind": "large_obstacle", "x": 1.5, "y": -2.5},
                    )
                    self.assertTrue(r3.json()["isaac_synced"])
                sent = [str(c.get("cmd")) for c in kit_cmds]
                self.assertIn("start_pedestrian_patrol", sent)
                self.assertIn("stop_pedestrian_patrol", sent)
                self.assertIn("spawn_target", sent)
        finally:
            srv.shutdown()
            srv.server_close()
            t_srv.join(timeout=1.5)

    def test_stage5_nav_engine_crowd_deep_snow_and_telemetry(self) -> None:
        from backend.models import INCIDENT_KIND_RU

        # 1. Russian labels for Stage 5 incidents
        self.assertIn("deep_snow_wall", INCIDENT_KIND_RU)
        self.assertIn("deferred_crowd", INCIDENT_KIND_RU)

        # 2. Initial /api/v1/system/status and /api/v1/telemetry contain all Stage 5 fields
        st0 = self.client.get("/api/v1/system/status").json()
        for key in (
            "nav_engine",
            "nav2_wsl_connected",
            "auger_load_pct",
            "deep_snow_mode",
            "crowd_count",
            "chute_safety_override",
            "pedestrians",
            "deep_snow_hazards",
        ):
            self.assertIn(key, st0)
        self.assertEqual(st0["nav_engine"], "python_a_star")
        self.assertEqual(st0["crowd_count"], 0)
        self.assertEqual(st0["deep_snow_mode"], "normal")
        self.assertEqual(st0["pedestrians"], [])
        self.assertEqual(st0["deep_snow_hazards"], [])

        r_tel0 = self.client.get("/api/v1/telemetry")
        self.assertEqual(r_tel0.status_code, 200)
        tel_robot0 = r_tel0.json()["robot"]
        self.assertEqual(tel_robot0["nav_engine"], "python_a_star")
        self.assertEqual(tel_robot0["crowd_count"], 0)

        # 3. POST /api/v1/system/nav-engine (offline fallback + python_a_star + online bridge mock)
        sys_mgr = self.app.state.services()["system_manager"]
        old_bridge = sys_mgr._nav2_bridge
        try:
            sys_mgr._nav2_bridge = types.SimpleNamespace(
                probe=lambda timeout_s=0.35: {"connected": False},
                is_connected=lambda: False,
            )
            r_nav_ros = self.client.post("/api/v1/system/nav-engine", json={"nav_engine": "ros2_nav2"})
            self.assertEqual(r_nav_ros.status_code, 200)
            d_nav_ros = r_nav_ros.json()
            self.assertTrue(d_nav_ros["ok"])
            self.assertEqual(d_nav_ros["requested_nav_engine"], "ros2_nav2")
            self.assertEqual(d_nav_ros["nav_engine"], "ros2_nav2")
            self.assertFalse(d_nav_ros["nav2_wsl_connected"])
            self.assertTrue(d_nav_ros["fallback_active"])
            self.assertTrue(d_nav_ros["message"])

            # Mocked online WSL2 bridge reports connected=True and fallback_active=False
            sys_mgr._nav2_bridge = types.SimpleNamespace(
                probe=lambda timeout_s=0.35: {"connected": True},
                is_connected=lambda: True,
            )
            r_nav_online = self.client.post("/api/v1/system/nav-engine", json={"nav_engine": "ros2_nav2"})
            self.assertEqual(r_nav_online.status_code, 200)
            self.assertTrue(r_nav_online.json()["nav2_wsl_connected"])
            self.assertFalse(r_nav_online.json()["fallback_active"])
        finally:
            sys_mgr._nav2_bridge = old_bridge

        r_nav_py = self.client.post("/api/v1/system/nav-engine", json={"nav_engine": "python_a_star"})
        self.assertEqual(r_nav_py.status_code, 200)
        self.assertEqual(r_nav_py.json()["nav_engine"], "python_a_star")
        self.assertFalse(r_nav_py.json()["fallback_active"])

        # Invalid nav_engine rejected with 422
        self.assertEqual(self.client.post("/api/v1/system/nav-engine", json={"nav_engine": "warp_drive"}).status_code, 422)

        # 4. CLEANBOT_NAV_ENGINE env var initializes nav_engine seamlessly
        with mock.patch.dict(os.environ, {"CLEANBOT_NAV_ENGINE": "ros2_nav2"}):
            with tempfile.TemporaryDirectory() as tmp_env:
                root_env = Path(tmp_env)
                app_env = create_app(
                    db_path=root_env / "env.db",
                    media_dir=root_env / "m",
                    outbox_path=root_env / "o.jsonl",
                    seed_historical=False,
                )
                with TestClient(app_env) as c_env:
                    self.assertEqual(c_env.get("/api/v1/system/status").json()["nav_engine"], "ros2_nav2")

        # 5. POST /api/v1/system/isaac/crowd (spawn + clamp 1..5 + WS reflection + clear)
        r_cr_max = self.client.post(
            "/api/v1/system/isaac/crowd",
            json={"action": "spawn", "count": 12, "zone_id": "E1", "speed_mps": 0.9},
        )
        self.assertEqual(r_cr_max.status_code, 200)
        d_cr_max = r_cr_max.json()
        self.assertTrue(d_cr_max["ok"])
        self.assertEqual(d_cr_max["action"], "spawn")
        self.assertEqual(d_cr_max["crowd_count"], 5)
        self.assertEqual(len(d_cr_max["pedestrians"]), 5)
        for p in d_cr_max["pedestrians"]:
            for pk in ("id", "x", "y", "yaw_deg", "distance_m", "active"):
                self.assertIn(pk, p)

        r_cr_min = self.client.post(
            "/api/v1/system/isaac/crowd",
            json={"action": "spawn", "count": 0, "zone_id": "E1"},
        )
        self.assertEqual(r_cr_min.status_code, 200)
        self.assertEqual(r_cr_min.json()["crowd_count"], 1)

        # Spawn 4 pedestrians and confirm reflected in status + WS /ws/telemetry
        r_cr4 = self.client.post("/api/v1/system/isaac/crowd", json={"action": "spawn", "count": 4})
        self.assertEqual(r_cr4.status_code, 200)
        self.assertEqual(r_cr4.json()["crowd_count"], 4)
        self.assertEqual(self.client.get("/api/v1/system/status").json()["crowd_count"], 4)

        # 6. POST /api/v1/system/isaac/deep-snow (drift default 0.50 m, wall default 0.95 m, WS reflection, clear)
        r_ds_drift = self.client.post(
            "/api/v1/system/isaac/deep-snow",
            json={"action": "spawn", "kind": "drift", "x": -10.0, "y": -4.0},
        )
        self.assertEqual(r_ds_drift.status_code, 200)
        d_drift = r_ds_drift.json()
        self.assertTrue(d_drift["ok"])
        self.assertEqual(d_drift["kind"], "drift")
        self.assertAlmostEqual(d_drift["depth_m"], 0.50, places=2)
        self.assertEqual(len(d_drift["hazards"]), 1)

        r_ds_wall = self.client.post(
            "/api/v1/system/isaac/deep-snow",
            json={"action": "spawn", "kind": "wall", "x": -6.0, "y": -2.0},
        )
        self.assertEqual(r_ds_wall.status_code, 200)
        d_wall = r_ds_wall.json()
        self.assertTrue(d_wall["ok"])
        self.assertEqual(d_wall["kind"], "wall")
        self.assertAlmostEqual(d_wall["depth_m"], 0.95, places=2)
        self.assertEqual(len(d_wall["hazards"]), 2)
        for hz in d_wall["hazards"]:
            for hk in ("id", "x", "y", "radius_m", "depth_m", "kind"):
                self.assertIn(hk, hz)

        # WS /ws/telemetry delivers active crowd pedestrians + deep snow hazards
        with self.client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            rob = msg["robot"]
            self.assertEqual(rob["crowd_count"], 4)
            self.assertEqual(len(rob["pedestrians"]), 4)
            self.assertEqual(len(rob["deep_snow_hazards"]), 2)

        # Clear both crowd and deep snow
        r_cr_clr = self.client.post("/api/v1/system/isaac/crowd", json={"action": "clear"})
        self.assertEqual(r_cr_clr.status_code, 200)
        self.assertEqual(r_cr_clr.json()["crowd_count"], 0)
        self.assertEqual(r_cr_clr.json()["pedestrians"], [])

        r_ds_clr = self.client.post("/api/v1/system/isaac/deep-snow", json={"action": "clear"})
        self.assertEqual(r_ds_clr.status_code, 200)
        self.assertEqual(r_ds_clr.json()["hazards"], [])

        # Invalid payload validation for crowd & deep-snow
        self.assertEqual(self.client.post("/api/v1/system/isaac/crowd", json={"action": "scatter"}).status_code, 422)
        self.assertEqual(self.client.post("/api/v1/system/isaac/deep-snow", json={"action": "melt"}).status_code, 422)
        self.assertEqual(
            self.client.post("/api/v1/system/isaac/deep-snow", json={"action": "spawn", "kind": "glacier"}).status_code,
            422,
        )

        # 8. Defensive passthrough of live Stage 5 fields populated on adapter telemetry post-merge
        orig_get_tel = self.adapter.get_telemetry

        def _fake_stage5_tel():
            base_tel = orig_get_tel()
            base_tel.auger_load_pct = 91.5  # type: ignore[attr-defined]
            base_tel.deep_snow_mode = "deep_snow_bite"  # type: ignore[attr-defined]
            base_tel.crowd_count = 3  # type: ignore[attr-defined]
            base_tel.chute_safety_override = True  # type: ignore[attr-defined]
            base_tel.nav_engine = "ros2_nav2"  # type: ignore[attr-defined]
            base_tel.nav2_wsl_connected = True  # type: ignore[attr-defined]
            base_tel.pedestrians = [  # type: ignore[attr-defined]
                {"id": "w1_ped_1", "x": -12.0, "y": -5.0, "yaw_deg": 90.0, "distance_m": 2.1, "active": True},
            ]
            base_tel.deep_snow_hazards = [  # type: ignore[attr-defined]
                {"id": "w1_wall_1", "x": -9.0, "y": -4.0, "radius_m": 1.3, "depth_m": 0.92, "kind": "wall"},
            ]
            return base_tel

        with mock.patch.object(self.adapter, "get_telemetry", side_effect=_fake_stage5_tel):
            st_live = self.client.get("/api/v1/system/status").json()
            self.assertAlmostEqual(st_live["auger_load_pct"], 91.5, places=1)
            self.assertEqual(st_live["deep_snow_mode"], "deep_snow_bite")
            self.assertEqual(st_live["crowd_count"], 3)
            self.assertTrue(st_live["chute_safety_override"])
            self.assertEqual(st_live["nav_engine"], "ros2_nav2")
            self.assertTrue(st_live["nav2_wsl_connected"])
            self.assertEqual(st_live["pedestrians"][0]["id"], "w1_ped_1")
            self.assertEqual(st_live["deep_snow_hazards"][0]["kind"], "wall")

            with self.client.websocket_connect("/ws/telemetry") as ws_live:
                rob_live = ws_live.receive_json()["robot"]
                self.assertAlmostEqual(rob_live["auger_load_pct"], 91.5, places=1)
                self.assertEqual(rob_live["deep_snow_mode"], "deep_snow_bite")
                self.assertTrue(rob_live["chute_safety_override"])
                self.assertEqual(rob_live["nav_engine"], "ros2_nav2")
                self.assertTrue(rob_live["nav2_wsl_connected"])

        # 7. Verify live TCP :8227 forwarding for crowd & deep-snow in isaac mode
        kit_port = _pick_unused_local_port()
        unused_cam_port = _pick_unused_local_port()
        kit_cmds: list[dict[str, object]] = []

        class _Stage5KitHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    kit_cmds.append(req)
                    self.wfile.write((json.dumps({"ok": True, "cmd": req.get("cmd")}) + "\n").encode("utf-8"))
                    self.wfile.flush()

        srv = _ReuseMockKitTcpServer(("127.0.0.1", kit_port), _Stage5KitHandler)
        t_srv = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp3:
                root3 = Path(tmp3)
                sim3 = SimCleanerAdapter(
                    SimCleanerConfig(host="127.0.0.1", kit_port=kit_port, camera_port=unused_cam_port, timeout_s=0.5, camera_timeout_s=0.15),
                    site_id="street_plaza",
                )
                app3 = create_app(
                    db_path=root3 / "c3.db",
                    media_dir=root3 / "m3",
                    outbox_path=root3 / "o3.jsonl",
                    sim_adapter=sim3,
                    seed_historical=False,
                )
                with TestClient(app3) as c3:
                    self.assertEqual(c3.post("/api/v1/system/mode", json={"mode": "isaac"}).status_code, 200)
                    r_sc1 = c3.post("/api/v1/system/isaac/crowd", json={"action": "spawn", "count": 4, "zone_id": "E1"})
                    self.assertTrue(r_sc1.json()["isaac_synced"])
                    r_sc2 = c3.post("/api/v1/system/isaac/crowd", json={"action": "clear"})
                    self.assertTrue(r_sc2.json()["isaac_synced"])
                    r_sd1 = c3.post("/api/v1/system/isaac/deep-snow", json={"action": "spawn", "kind": "wall", "x": -10.0, "y": -5.0})
                    self.assertTrue(r_sd1.json()["isaac_synced"])
                    r_sd2 = c3.post("/api/v1/system/isaac/deep-snow", json={"action": "clear"})
                    self.assertTrue(r_sd2.json()["isaac_synced"])
                sent = [str(c.get("cmd")) for c in kit_cmds]
                self.assertIn("spawn_crowd", sent)
                self.assertIn("clear_crowd", sent)
                self.assertIn("spawn_deep_snow", sent)
                self.assertIn("clear_deep_snow", sent)
        finally:
            srv.shutdown()
            srv.server_close()
            t_srv.join(timeout=1.5)

    def test_stage6_services_cameras_blackbox_and_telemetry(self) -> None:
        # 1. Stage 6 fields present in /api/v1/system/status, /api/v1/telemetry, and /ws/telemetry
        st0 = self.client.get("/api/v1/system/status").json()
        for key in (
            "active_camera",
            "watchdog_ok",
            "watchdog_age_ms",
            "wheel_slip_pct",
            "blackbox_frames",
            "cv_backend_active",
        ):
            self.assertIn(key, st0)
        self.assertEqual(st0["active_camera"], "front")
        self.assertTrue(st0["watchdog_ok"])
        self.assertEqual(st0["watchdog_age_ms"], 0.0)
        self.assertEqual(st0["wheel_slip_pct"], 0.0)
        self.assertTrue(st0["cv_backend_active"])

        tel0 = self.client.get("/api/v1/telemetry").json()
        for key in ("active_camera", "watchdog_ok", "watchdog_age_ms", "wheel_slip_pct", "blackbox_frames"):
            self.assertIn(key, tel0["robot"])
        self.assertIn("mission", tel0)
        self.assertIn("blackbox_frames", tel0["mission"])
        self.assertIn("backend_active", tel0["cv"])
        self.assertIn("engine", tel0["cv"])

        # 2. Default app refuses real OS process spawning (allow_real_spawn=False) and validates service names
        r_svcs = self.client.get("/api/v1/system/services")
        self.assertEqual(r_svcs.status_code, 200)
        svcs_body = r_svcs.json()
        self.assertTrue(svcs_body["ok"])
        self.assertEqual(set(svcs_body["services"].keys()), {"isaac_sim", "wsl_nav2", "rviz2"})
        self.assertEqual(svcs_body["auto_attach"], {"isaac_active": False, "nav2_active": False})

        with mock.patch("backend.process_orchestrator.subprocess.Popen") as m_popen:
            r_refused = self.client.post("/api/v1/system/services/isaac_sim/start")
            self.assertEqual(r_refused.status_code, 200)
            self.assertFalse(r_refused.json()["ok"])
            r_refused_rviz = self.client.post("/api/v1/system/services/rviz2/start")
            self.assertEqual(r_refused_rviz.status_code, 200)
            self.assertFalse(r_refused_rviz.json()["ok"])
            m_popen.assert_not_called()

        self.assertEqual(self.client.post("/api/v1/system/services/invalid_svc/start").status_code, 400)
        self.assertEqual(self.client.post("/api/v1/system/services/invalid_svc/stop").status_code, 400)

        # 3. Mock orchestrator start/stop through REST endpoints (zero real spawns)
        class _FakeProc:
            def __init__(self, pid: int) -> None:
                self.pid = pid
                self.rc: int | None = None

            def poll(self) -> int | None:
                return self.rc

            def terminate(self) -> None:
                self.rc = 0

        pid_counter = {"n": 7100}

        def _mock_spawn(_svc: str, _cmd: list[str], _cwd: Path) -> _FakeProc:
            pid_counter["n"] += 1
            return _FakeProc(pid_counter["n"])

        with tempfile.TemporaryDirectory() as tmp_orch:
            root_o = Path(tmp_orch)
            mock_orch = ProcessOrchestrator(
                spawner=_mock_spawn,
                health_probes={"isaac_sim": lambda: False, "wsl_nav2": lambda: False},
                allow_real_spawn=False,
            )
            app_o = create_app(
                db_path=root_o / "o.db",
                media_dir=root_o / "m",
                outbox_path=root_o / "outbox.jsonl",
                blackbox_dir=root_o / "bb",
                process_orchestrator=mock_orch,
                allow_real_spawn=False,
                seed_historical=False,
            )
            with TestClient(app_o) as co:
                for svc_name in ("isaac_sim", "wsl_nav2", "rviz2"):
                    rs = co.post(f"/api/v1/system/services/{svc_name}/start")
                    self.assertEqual(rs.status_code, 200)
                    self.assertTrue(rs.json()["ok"])
                    self.assertTrue(rs.json()["service"]["running"])
                    self.assertIsNotNone(rs.json()["service"]["pid"])
                    rp = co.post(f"/api/v1/system/services/{svc_name}/stop")
                    self.assertEqual(rp.status_code, 200)
                    self.assertTrue(rp.json()["ok"])
                    self.assertTrue(rp.json()["stopped"])
                    self.assertEqual(rp.json()["service"]["state"], "stopped")

        # 4. 4-camera switching + latest.jpg + MJPEG stream (verify left/right are NOT collapsed to front)
        captured_roles: list[str] = []
        orig_capture = self.adapter.capture_frame

        def _spy_capture(camera_role: str = "front", *args: object, **kwargs: object):
            captured_roles.append(camera_role)
            return orig_capture(camera_role=camera_role, *args, **kwargs)  # type: ignore[misc]

        with mock.patch.object(self.adapter, "capture_frame", side_effect=_spy_capture):
            for cam_name in ("front", "left", "right", "floor"):
                r_act = self.client.post("/api/v1/camera/active", json={"camera": cam_name})
                self.assertEqual(r_act.status_code, 200)
                body_act = r_act.json()
                self.assertTrue(body_act["ok"])
                self.assertEqual(body_act["active_camera"], cam_name)
                self.assertEqual(body_act["cameras"], ["front", "left", "right", "floor"])
                self.assertEqual(self.client.get("/api/v1/system/status").json()["active_camera"], cam_name)

                r_jpg = self.client.get(f"/api/v1/camera/latest.jpg?overlay=1&camera={cam_name}")
                self.assertEqual(r_jpg.status_code, 200)
                self.assertTrue(r_jpg.content.startswith(b"\xff\xd8\xff"))

            r_mjpeg_l = self.client.get("/api/v1/camera/stream?overlay=0&camera=left&max_frames=1")
            self.assertEqual(r_mjpeg_l.status_code, 200)
            self.assertIn(b"--frame", r_mjpeg_l.content)

        self.assertIn("left", captured_roles)
        self.assertIn("right", captured_roles)
        self.assertIn("floor", captured_roles)
        self.assertEqual(self.client.post("/api/v1/camera/active", json={"camera": "rear_roof"}).status_code, 422)
        self.assertEqual(self.client.get("/api/v1/camera/latest.jpg?camera=rear_roof").status_code, 400)

        # 5. Defensive passthrough of post-merge Stage 6 adapter telemetry on WS & status
        orig_get_tel = self.adapter.get_telemetry

        def _fake_stage6_tel():
            base_tel = orig_get_tel()
            base_tel.active_camera = "right"  # type: ignore[attr-defined]
            base_tel.watchdog_ok = False  # type: ignore[attr-defined]
            base_tel.watchdog_age_ms = 640.5  # type: ignore[attr-defined]
            base_tel.wheel_slip_pct = 29.4  # type: ignore[attr-defined]
            return base_tel

        with mock.patch.object(self.adapter, "get_telemetry", side_effect=_fake_stage6_tel):
            st6 = self.client.get("/api/v1/system/status").json()
            self.assertEqual(st6["active_camera"], "right")
            self.assertFalse(st6["watchdog_ok"])
            self.assertAlmostEqual(st6["watchdog_age_ms"], 640.5, places=1)
            self.assertAlmostEqual(st6["wheel_slip_pct"], 29.4, places=1)
            with self.client.websocket_connect("/ws/telemetry") as ws6:
                msg6 = ws6.receive_json()
                self.assertEqual(msg6["robot"]["active_camera"], "right")
                self.assertFalse(msg6["robot"]["watchdog_ok"])
                self.assertAlmostEqual(msg6["robot"]["watchdog_age_ms"], 640.5, places=1)
                self.assertAlmostEqual(msg6["robot"]["wheel_slip_pct"], 29.4, places=1)

        # 6. Mission Blackbox endpoints (/blackbox summary & /blackbox.jsonl download + 404 guards)
        self.assertEqual(self.client.get("/api/v1/missions/99999/blackbox").status_code, 404)
        self.assertEqual(self.client.get("/api/v1/missions/99999/blackbox.jsonl").status_code, 404)

        r_demo = self.client.post(
            "/api/v1/demo/trigger",
            json={"scenario_id": "winter_snow_clear", "wait_for_completion": True},
        )
        self.assertEqual(r_demo.status_code, 200)
        mid = int(r_demo.json()["mission_id"])

        # Trigger an explicit safety event on the mission blackbox to verify counts
        self.app.state.services()["blackbox"].record_safety_event(
            mid,
            "chute_safety_override",
            severity="warning",
            message="Тест отворота жёлоба",
        )

        r_bb = self.client.get(f"/api/v1/missions/{mid}/blackbox")
        self.assertEqual(r_bb.status_code, 200)
        bb_sum = r_bb.json()
        self.assertTrue(bb_sum["ok"])
        self.assertTrue(bb_sum["exists"])
        self.assertEqual(bb_sum["mission_id"], mid)
        self.assertEqual(bb_sum["file_name"], f"mission_{mid}.jsonl")
        self.assertGreaterEqual(bb_sum["total_frames"], 2)
        self.assertGreaterEqual(bb_sum["telemetry_frames"], 1)
        self.assertEqual(bb_sum["safety_event_counts"]["chute_safety_override"], 1)
        self.assertEqual(bb_sum["download_url"], f"/api/v1/missions/{mid}/blackbox.jsonl")

        r_dl = self.client.get(f"/api/v1/missions/{mid}/blackbox.jsonl")
        self.assertEqual(r_dl.status_code, 200)
        self.assertIn("application/x-ndjson", r_dl.headers["content-type"])
        self.assertIn(f'mission_{mid}.jsonl', r_dl.headers["content-disposition"])
        self.assertFalse(r_dl.content.startswith(b"\xef\xbb\xbf"))
        parsed_lines = [json.loads(ln) for ln in r_dl.content.decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(parsed_lines), bb_sum["total_frames"])

        # Status & WS reflect non-zero blackbox_frames for the mission
        self.assertGreaterEqual(self.client.get("/api/v1/system/status").json()["blackbox_frames"], 2)
        with self.client.websocket_connect("/ws/telemetry") as ws_bb:
            msg_bb = ws_bb.receive_json()
            self.assertGreaterEqual(msg_bb["robot"]["blackbox_frames"], 2)
            self.assertGreaterEqual(msg_bb["mission"]["blackbox_frames"], 2)

        # 7. Verify POST /api/v1/camera/active forwards set_active_camera over TCP :8227 in isaac mode
        kit_port = _pick_unused_local_port()
        unused_cam_port = _pick_unused_local_port()
        kit_cmds: list[dict[str, object]] = []

        class _CamKitHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    kit_cmds.append(req)
                    self.wfile.write((json.dumps({"ok": True, "cmd": req.get("cmd")}) + "\n").encode("utf-8"))
                    self.wfile.flush()

        srv = _ReuseMockKitTcpServer(("127.0.0.1", kit_port), _CamKitHandler)
        t_srv = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_srv.start()
        try:
            with tempfile.TemporaryDirectory() as tmp_cam:
                root_cam = Path(tmp_cam)
                sim_cam = SimCleanerAdapter(
                    SimCleanerConfig(host="127.0.0.1", kit_port=kit_port, camera_port=unused_cam_port, timeout_s=0.5, camera_timeout_s=0.15),
                    site_id="street_plaza",
                )
                app_cam = create_app(
                    db_path=root_cam / "cam.db",
                    media_dir=root_cam / "m",
                    outbox_path=root_cam / "o.jsonl",
                    blackbox_dir=root_cam / "bb",
                    sim_adapter=sim_cam,
                    allow_real_spawn=False,
                    seed_historical=False,
                )
                with TestClient(app_cam) as c_cam:
                    self.assertEqual(c_cam.post("/api/v1/system/mode", json={"mode": "isaac"}).status_code, 200)
                    r_sw = c_cam.post("/api/v1/camera/active", json={"camera": "left"})
                    self.assertEqual(r_sw.status_code, 200)
                    self.assertTrue(r_sw.json()["isaac_synced"])
                self.assertTrue(any(c.get("cmd") == "set_active_camera" and c.get("camera") == "left" for c in kit_cmds))
        finally:
            srv.shutdown()
            srv.server_close()
            t_srv.join(timeout=1.5)


class _ReuseMockKitTcpServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _pick_unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestOneClick3DLauncherAndAutoIsaac(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parents[1]

    def test_run_in_kit_syntax_parse_args_and_start_cleaner_compat(self) -> None:
        run_in_kit_path = self.REPO_ROOT / "tools" / "isaac" / "run_in_kit.py"
        start_cleaner_path = self.REPO_ROOT / "tools" / "isaac" / "start_cleaner.py"
        self.assertTrue(run_in_kit_path.is_file())
        self.assertTrue(start_cleaner_path.is_file())

        raw_bytes = run_in_kit_path.read_bytes()
        self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), "run_in_kit.py must be UTF-8 without BOM")
        src = raw_bytes.decode("utf-8")
        ast.parse(src)
        self.assertIn("PyCF_ALLOW_TOP_LEVEL_AWAIT", src)
        self.assertIn("carb.log_warn", src)
        self.assertIn("carb.log_error", src)

        self.assertEqual(run_in_kit.WARMUP_FRAMES, 60)
        self.assertTrue(run_in_kit.DEFAULT_TARGET.endswith("tools/isaac/start_cleaner.py"))

        parsed = run_in_kit._parse_args(
            [
                "site_id=campus_hall",
                "tcp_port=8227",
                "autoplay=True",
                "speed=0.5",
                "label='cleanbot'",
                "ignored_positional",
                "=no_key",
            ]
        )
        self.assertEqual(
            parsed,
            {
                "site_id": "campus_hall",
                "tcp_port": 8227,
                "autoplay": True,
                "speed": 0.5,
                "label": "cleanbot",
            },
        )

        # start_cleaner.py must compile both with standard ast.parse and PyCF_ALLOW_TOP_LEVEL_AWAIT
        sc_src = start_cleaner_path.read_text(encoding="utf-8")
        ast.parse(sc_src)
        compile(sc_src, str(start_cleaner_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

        # Verify run_in_kit._run awaits top-level await & injects args using mocked carb + omni.kit.app
        with tempfile.TemporaryDirectory() as tmp:
            probe_script = Path(tmp) / "probe_top_level_await.py"
            out_file = Path(tmp) / "out.json"
            probe_script.write_text(
                "import asyncio, json\n"
                "await asyncio.sleep(0)\n"
                "with open(out_path, 'w', encoding='utf-8') as f:\n"
                "    json.dump({'site_id': site_id, 'port': port}, f)\n",
                encoding="utf-8",
            )
            frames = {"count": 0}
            logs: list[str] = []

            class _FakeApp:
                async def next_update_async(self) -> None:
                    frames["count"] += 1

            fake_carb = types.SimpleNamespace(
                log_warn=lambda m: logs.append(f"WARN:{m}"),
                log_error=lambda m: logs.append(f"ERR:{m}"),
            )
            fake_omni = types.SimpleNamespace(
                kit=types.SimpleNamespace(app=types.SimpleNamespace(get_app=lambda: _FakeApp()))
            )
            old_carb, old_omni = run_in_kit.carb, run_in_kit.omni
            try:
                run_in_kit.carb = fake_carb
                run_in_kit.omni = fake_omni
                asyncio.run(
                    run_in_kit._run(
                        str(probe_script),
                        {"site_id": "street_plaza", "port": 8227, "out_path": str(out_file)},
                    )
                )
            finally:
                run_in_kit.carb = old_carb
                run_in_kit.omni = old_omni

            self.assertEqual(frames["count"], 60)
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8")), {"site_id": "street_plaza", "port": 8227})
            self.assertTrue(any("finished" in line for line in logs))

    def test_oneclick_bat_launchers_and_no_port_collision(self) -> None:
        start_3d = self.REPO_ROOT / "start_cleaner_3d.bat"
        full_3d = self.REPO_ROOT / "Cleaner_Full_3D_Start.bat"
        self.assertTrue(start_3d.is_file(), "start_cleaner_3d.bat must exist")
        self.assertTrue(full_3d.is_file(), "Cleaner_Full_3D_Start.bat must exist")

        raw_start = start_3d.read_bytes()
        raw_full = full_3d.read_bytes()
        self.assertFalse(raw_start.startswith(b"\xef\xbb\xbf"), "start_cleaner_3d.bat must be UTF-8 without BOM")
        self.assertFalse(raw_full.startswith(b"\xef\xbb\xbf"), "Cleaner_Full_3D_Start.bat must be UTF-8 without BOM")

        start_txt = raw_start.decode("utf-8")
        full_txt = raw_full.decode("utf-8")

        # start_cleaner_3d.bat checks Isaac dir, no-space path, scene file, and separates :8226 vs :8227
        self.assertIn("cleaner.local.bat", start_txt)
        self.assertIn("CLEANER_ISAAC_DIR", start_txt)
        self.assertIn("isaac-sim.bat", start_txt)
        self.assertIn("%CD: =%", start_txt)
        self.assertIn("street_plaza", start_txt)
        self.assertIn("campus_hall", start_txt)
        self.assertIn(r"scenes\%CLEANER_SITE%.usda", start_txt)
        self.assertIn("isaacsim.code_editor.python_server/port=8226", start_txt)
        self.assertNotIn("isaacsim.code_editor.python_server/port=8227", start_txt)
        self.assertIn("run_in_kit.py", start_txt)
        self.assertIn("start_cleaner.py", start_txt)
        self.assertIn("site_id=%CLEANER_SITE%", start_txt)

        # Cleaner_Full_3D_Start.bat probes :8227, spawns start_cleaner_3d.bat, and runs launcher.py --auto-isaac
        self.assertIn("8227", full_txt)
        self.assertIn("start_cleaner_3d.bat", full_txt)
        self.assertIn("launcher.py --auto-isaac", full_txt)

        # Verify launcher CLI accepts --auto-isaac cleanly
        self.assertEqual(launcher.main(["--check-only", "--auto-isaac"]), 0)

    def test_auto_isaac_watcher_switches_mock_to_isaac_and_emits_ws_event(self) -> None:
        mock_kit_port = _pick_unused_local_port()
        mock_cam_port = _pick_unused_local_port()
        received_cmds: list[dict[str, object]] = []
        cmd_lock = threading.Lock()

        class _MockKitHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    req = json.loads(line)
                    with cmd_lock:
                        received_cmds.append(req)
                    cmd = req.get("cmd")
                    if cmd == "ping":
                        resp = {"ok": True, "cmd": "ping", "pong": True, "site_id": "street_plaza"}
                    elif cmd == "get_state":
                        resp = {
                            "ok": True,
                            "cmd": "get_state",
                            "site_id": "street_plaza",
                            "attachment_type": "snow_plow_auger",
                            "pose": {"x": -17.2, "y": -10.8, "yaw_deg": 0.0},
                            "vx": 0.0,
                            "wz": 0.0,
                            "estop_active": False,
                        }
                    else:
                        resp = {"ok": True, "cmd": cmd}
                    self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                    self.wfile.flush()

        tcp_server: _ReuseMockKitTcpServer | None = None
        tcp_thread: threading.Thread | None = None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
            sim_ad = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=mock_kit_port,
                    camera_port=mock_cam_port,
                    timeout_s=0.35,
                    camera_timeout_s=0.15,
                ),
                site_id="street_plaza",
            )
            app = create_app(
                db_path=root / "cleaner.db",
                media_dir=root / "media",
                outbox_path=root / "outbox.jsonl",
                adapter=mock_ad,
                sim_adapter=sim_ad,
                seed_historical=False,
                auto_isaac=True,
                auto_monitor_interval_s=0.1,
                probe_timeout_s=0.2,
            )

            try:
                with TestClient(app) as client:
                    # 1. Before :8227 is online, SCADA is immediately live in Mock mode & watching
                    st0 = client.get("/api/v1/system/status").json()
                    self.assertEqual(st0["active_mode"], "mock")
                    self.assertFalse(st0["isaac_connected"])
                    self.assertTrue(st0["auto_isaac_watching"])
                    self.assertTrue(st0["isaac_starting"])

                    # 2. Subscribe to /ws/events, then bring up mock :8227 TCP server
                    with client.websocket_connect("/ws/events") as ws_ev:
                        tcp_server = _ReuseMockKitTcpServer(("127.0.0.1", mock_kit_port), _MockKitHandler)
                        tcp_thread = threading.Thread(
                            target=tcp_server.serve_forever,
                            kwargs={"poll_interval": 0.05},
                            daemon=True,
                        )
                        tcp_thread.start()

                        # Wait until watcher auto-switches mock -> isaac and persists ISAAC_AUTO_CONNECTED
                        deadline = time.monotonic() + 4.0
                        auto_event_recorded = False
                        st1 = st0
                        while time.monotonic() < deadline:
                            st1 = client.get("/api/v1/system/status").json()
                            events = client.get("/api/v1/events?limit=20").json()["items"]
                            if st1["active_mode"] == "isaac" and any(e["code"] == "ISAAC_AUTO_CONNECTED" for e in events):
                                auto_event_recorded = True
                                break
                            time.sleep(0.05)

                        self.assertTrue(auto_event_recorded, f"Auto-switch did not complete in time: {st1}")
                        self.assertEqual(st1["active_mode"], "isaac")
                        self.assertTrue(st1["isaac_connected"])
                        self.assertFalse(st1["isaac_starting"])
                        self.assertTrue(st1["isaac_auto_switched"])

                        # Confirm WS /ws/events delivered ISAAC_AUTO_CONNECTED
                        ws_evt = ws_ev.receive_json()
                        self.assertEqual(ws_evt["code"], "ISAAC_AUTO_CONNECTED")
                        self.assertEqual(ws_evt["payload"]["mode"], "isaac")
                        self.assertTrue(ws_evt["payload"]["auto_switched"])

                    # Confirm SimCleanerAdapter synced active site & attachment to mock :8227
                    with cmd_lock:
                        cmd_names = [c.get("cmd") for c in received_cmds]
                        set_sites = [c for c in received_cmds if c.get("cmd") == "set_site"]
                        set_atts = [c for c in received_cmds if c.get("cmd") == "set_attachment"]
                    self.assertIn("ping", cmd_names)
                    self.assertTrue(any(c.get("site_id") == "street_plaza" for c in set_sites))
                    self.assertTrue(any(c.get("attachment_type") == "snow_plow_auger" for c in set_atts))

                    # 3. Manual switch back to Mock pins user override (watcher must NOT fight operator)
                    r_mock = client.post("/api/v1/system/mode", json={"mode": "mock"})
                    self.assertEqual(r_mock.status_code, 200)
                    self.assertEqual(r_mock.json()["active_mode"], "mock")
                    self.assertTrue(r_mock.json()["user_pinned_mock"])
                    time.sleep(0.35)
                    st_pinned = client.get("/api/v1/system/status").json()
                    self.assertEqual(st_pinned["active_mode"], "mock")
                    self.assertTrue(st_pinned["user_pinned_mock"])
                    self.assertFalse(st_pinned["isaac_starting"])

                # 4. After lifespan exit, background monitor thread must be cleanly stopped
                sys_mgr = app.state.services()["system_manager"]
                self.assertIsNone(sys_mgr._monitor_thread)
                self.assertTrue(sys_mgr._monitor_stop_event.is_set())
            finally:
                if tcp_server is not None:
                    tcp_server.shutdown()
                    tcp_server.server_close()
                if tcp_thread is not None and tcp_thread.is_alive():
                    tcp_thread.join(timeout=1.5)


class TestLauncherRestartExistingGuard(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parents[1]

    def test_parsers_for_netstat_and_tasklist_are_exact_and_locale_safe(self) -> None:
        netstat_sample = (
            "\n"
            "Active Connections\n"
            "  Proto  Local Address          Foreign Address        State           PID\n"
            "  TCP    127.0.0.1:8000         0.0.0.0:0              LISTENING       4242\n"
            "  TCP    0.0.0.0:8000           0.0.0.0:0              LISTENING       4242\n"
            "  TCP    127.0.0.1:80001        0.0.0.0:0              LISTENING       9999\n"
            "  TCP    127.0.0.1:18000        0.0.0.0:0              LISTENING       8888\n"
            "  TCP    127.0.0.1:8000         127.0.0.1:51234        ESTABLISHED     7777\n"
            "  TCP    [::1]:8000             [::]:0                 LISTENING       5151\n"
            "  UDP    0.0.0.0:8000           *:*                                    6161\n"
        )
        self.assertEqual(launcher.parse_netstat_listening_pids(netstat_sample, 8000), [4242, 5151])
        self.assertEqual(launcher.parse_netstat_listening_pids(netstat_sample, 8227), [])

        tasklist_py = '"python.exe","4242","Console","1","82 124 K"\n'
        self.assertEqual(launcher.parse_tasklist_image_name(tasklist_py, 4242), "python.exe")
        self.assertIsNone(launcher.parse_tasklist_image_name(tasklist_py, 4243))

        tasklist_kit = '"kit.exe","5151","Console","1","1 900 000 K"\n'
        self.assertEqual(launcher.parse_tasklist_image_name(tasklist_kit, 5151), "kit.exe")

        tasklist_missing = "ИНФОРМАЦИЯ: Задачи, отвечающие заданным критериям, отсутствуют.\n"
        self.assertIsNone(launcher.parse_tasklist_image_name(tasklist_missing, 4242))

    def test_probe_cleanbot_server_verifies_payload_and_rejects_foreign_services(self) -> None:
        valid_payload = {
            "ok": True,
            "backend_ready": True,
            "active_mode": "mock",
            "active_site_id": "street_plaza",
            "active_attachment_type": "snow_plow_auger",
        }
        foreign_payload = {"ok": True, "service": "some-other-app"}

        class _FakeResp:
            def __init__(self, status: int, body: bytes) -> None:
                self.status = status
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        with mock.patch(
            "launcher.urllib.request.urlopen",
            return_value=_FakeResp(200, json.dumps(valid_payload).encode("utf-8")),
        ) as m_open:
            self.assertTrue(launcher.probe_cleanbot_server(8000, host="127.0.0.1", timeout_s=1.8))
            m_open.assert_called_once_with("http://127.0.0.1:8000/api/v1/system/status", timeout=1.8)

        with mock.patch(
            "launcher.urllib.request.urlopen",
            return_value=_FakeResp(200, json.dumps(foreign_payload).encode("utf-8")),
        ):
            self.assertFalse(launcher.probe_cleanbot_server(8000))

        with mock.patch(
            "launcher.urllib.request.urlopen",
            return_value=_FakeResp(503, b"unavailable"),
        ):
            self.assertFalse(launcher.probe_cleanbot_server(8000))

        with mock.patch("launcher.urllib.request.urlopen", side_effect=OSError("refused")):
            self.assertFalse(launcher.probe_cleanbot_server(8000))

    def test_restart_existing_handles_free_port_cleanly(self) -> None:
        with (
            mock.patch("launcher.is_port_occupied", return_value=False) as m_occ,
            mock.patch("launcher.probe_cleanbot_server") as m_probe,
            mock.patch("launcher.find_listening_pids_windows") as m_pids,
            mock.patch("launcher.kill_pid_windows") as m_kill,
        ):
            res = launcher.restart_existing_cleanbot_server("127.0.0.1", 8000, platform_name="win32")
            self.assertTrue(res["ok"])
            self.assertEqual(res["action"], "port_free")
            self.assertEqual(res["killed_pids"], [])
            m_occ.assert_called_once_with("127.0.0.1", 8000)
            m_probe.assert_not_called()
            m_pids.assert_not_called()
            m_kill.assert_not_called()

    def test_restart_existing_kills_verified_cleanbot_python_pid(self) -> None:
        stale_pid = os.getpid() + 10000
        with (
            mock.patch("launcher.is_port_occupied", return_value=True),
            mock.patch("launcher.probe_cleanbot_server", return_value=True) as m_probe,
            mock.patch("launcher.find_listening_pids_windows", return_value=[stale_pid]) as m_pids,
            mock.patch("launcher.get_process_image_name_windows", return_value="python.exe") as m_img,
            mock.patch(
                "launcher.subprocess.run",
                return_value=subprocess.CompletedProcess(["taskkill"], 0, stdout=b"SUCCESS", stderr=b""),
            ) as m_run,
            mock.patch("launcher.wait_for_port_release", return_value=True) as m_wait,
        ):
            res = launcher.restart_existing_cleanbot_server("127.0.0.1", 8000, platform_name="win32")
            self.assertTrue(res["ok"])
            self.assertEqual(res["action"], "restarted")
            self.assertEqual(res["killed_pids"], [stale_pid])
            m_probe.assert_called_once_with(8000, host="127.0.0.1", timeout_s=1.8)
            m_pids.assert_called_once_with(8000)
            m_img.assert_called_once_with(stale_pid)
            m_run.assert_called_once_with(
                ["taskkill", "/PID", str(stale_pid), "/F"],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            m_wait.assert_called_once_with("127.0.0.1", 8000, timeout_s=5.0)

    def test_restart_existing_refuses_non_cleanbot_server(self) -> None:
        with (
            mock.patch("launcher.is_port_occupied", return_value=True),
            mock.patch("launcher.probe_cleanbot_server", return_value=False),
            mock.patch("launcher.find_listening_pids_windows") as m_pids,
            mock.patch("launcher.kill_pid_windows") as m_kill,
        ):
            res = launcher.restart_existing_cleanbot_server("127.0.0.1", 8000, platform_name="win32")
            self.assertFalse(res["ok"])
            self.assertEqual(res["action"], "refused_not_cleanbot")
            self.assertEqual(res["killed_pids"], [])
            m_pids.assert_not_called()
            m_kill.assert_not_called()

    def test_restart_existing_refuses_non_python_process_such_as_kit_exe(self) -> None:
        for foreign_img in ("kit.exe", "node.exe", "nginx.exe", None):
            with self.subTest(image=foreign_img):
                foreign_pid = os.getpid() + 20000
                with (
                    mock.patch("launcher.is_port_occupied", return_value=True),
                    mock.patch("launcher.probe_cleanbot_server", return_value=True),
                    mock.patch("launcher.find_listening_pids_windows", return_value=[foreign_pid]),
                    mock.patch("launcher.get_process_image_name_windows", return_value=foreign_img),
                    mock.patch("launcher.kill_pid_windows") as m_kill,
                ):
                    res = launcher.restart_existing_cleanbot_server("127.0.0.1", 8000, platform_name="win32")
                    self.assertFalse(res["ok"])
                    self.assertEqual(res["action"], "refused_non_python")
                    self.assertEqual(res["killed_pids"], [])
                    m_kill.assert_not_called()

    def test_restart_existing_never_kills_self_pid(self) -> None:
        my_pid = os.getpid()
        with (
            mock.patch("launcher.is_port_occupied", return_value=True),
            mock.patch("launcher.probe_cleanbot_server", return_value=True),
            mock.patch("launcher.find_listening_pids_windows", return_value=[my_pid]),
            mock.patch("launcher.get_process_image_name_windows") as m_img,
            mock.patch("launcher.kill_pid_windows") as m_kill,
        ):
            res = launcher.restart_existing_cleanbot_server("127.0.0.1", 8000, current_pid=my_pid, platform_name="win32")
            self.assertFalse(res["ok"])
            self.assertEqual(res["action"], "refused_self_pid")
            self.assertEqual(res["killed_pids"], [])
            m_img.assert_not_called()
            m_kill.assert_not_called()

        # Defense-in-depth inside kill_pid_windows itself
        with mock.patch("launcher.subprocess.run") as m_sub:
            self.assertFalse(launcher.kill_pid_windows(my_pid))
            self.assertFalse(launcher.kill_pid_windows(0))
            m_sub.assert_not_called()

    def test_launcher_main_restart_existing_cli_and_bat_scripts(self) -> None:
        # 1. --check-only --restart-existing exits 0 without probing/killing port
        with mock.patch("launcher.restart_existing_cleanbot_server") as m_rst:
            self.assertEqual(launcher.main(["--check-only", "--restart-existing"]), 0)
            m_rst.assert_not_called()

        # 2. --restart-existing calls restart helper before starting uvicorn
        fake_uvicorn = types.SimpleNamespace(run=mock.MagicMock())
        with (
            mock.patch(
                "launcher.restart_existing_cleanbot_server",
                return_value={"ok": True, "action": "restarted", "killed_pids": [12345], "skipped_pids": [], "message": "ok"},
            ) as m_rst,
            mock.patch.dict("sys.modules", {"uvicorn": fake_uvicorn}),
        ):
            rc = launcher.main(["--restart-existing", "--no-browser", "--host", "127.0.0.1", "--port", "8000"])
            self.assertEqual(rc, 0)
            m_rst.assert_called_once_with(host="127.0.0.1", port=8000)
            fake_uvicorn.run.assert_called_once_with(
                "backend.main:app",
                host="127.0.0.1",
                port=8000,
                log_level="info",
            )

        # 3. When restart refuses (e.g., foreign service / kit.exe), main exits 1 and does NOT start uvicorn
        fake_uvicorn_fail = types.SimpleNamespace(run=mock.MagicMock())
        with (
            mock.patch(
                "launcher.restart_existing_cleanbot_server",
                return_value={"ok": False, "action": "refused_not_cleanbot", "killed_pids": [], "skipped_pids": [], "message": "refused"},
            ),
            mock.patch.dict("sys.modules", {"uvicorn": fake_uvicorn_fail}),
        ):
            rc_fail = launcher.main(["--restart-existing", "--no-browser", "--port", "8000"])
            self.assertEqual(rc_fail, 1)
            fake_uvicorn_fail.run.assert_not_called()

        # 4. All .bat launch scripts must pass --restart-existing and remain UTF-8 without BOM
        for bat_name, expected_cmd in (
            ("Cleaner_Full_3D_Start.bat", "launcher.py --auto-isaac --restart-existing"),
            ("Cleaner_Mock_Start.bat", "launcher.py --mode mock --restart-existing"),
            ("CleanBot_Start.bat", "launcher.py --auto-isaac --restart-existing"),
        ):
            bat_path = self.REPO_ROOT / bat_name
            self.assertTrue(bat_path.is_file(), f"{bat_name} must exist")
            raw = bat_path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{bat_name} must be UTF-8 without BOM")
            txt = raw.decode("utf-8")
            self.assertIn(expected_cmd, txt)

        unified_txt = (self.REPO_ROOT / "CleanBot_Start.bat").read_text(encoding="utf-8")
        self.assertIn("CLEANBOT_ALLOW_REAL_SPAWN=1", unified_txt)
        self.assertIn("Службы", unified_txt)
        self.assertNotIn("start_cleaner_3d.bat", unified_txt)

    def test_camera_live_rtx_flag_and_live_cv_telemetry_sync(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import cv2
        import numpy as np

        kit_port = _pick_unused_local_port()
        cam_port = _pick_unused_local_port()
        cam_state = {"serve_live": False}

        class _LiveKitHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    cmd = req.get("cmd")
                    if cmd == "get_state":
                        resp = {
                            "ok": True,
                            "pose": {"x": -17.2, "y": -10.8, "yaw_deg": 0.0},
                            "vx": 0.0,
                            "wz": 0.0,
                            "active_camera": "front",
                        }
                    else:
                        resp = {"ok": True, "cmd": cmd}
                    self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                    self.wfile.flush()

        class _ToggleCamHttpHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/health"):
                    body = json.dumps({
                        "ok": True,
                        "cameras": {
                            "front": {
                                "frames": 5 if cam_state["serve_live"] else 0,
                                "ready": bool(cam_state["serve_live"]),
                                "live_rtx": bool(cam_state["serve_live"]),
                            }
                        },
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.startswith("/frame.jpg"):
                    if not cam_state["serve_live"]:
                        self.send_response(503)
                        self.end_headers()
                        return
                    img = np.full((180, 320, 3), (180, 200, 220), dtype=np.uint8)
                    ok, enc = cv2.imencode(".jpg", img)
                    data = enc.tobytes() if ok else b""
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("X-CleanBot-Live-RTX", "1")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()

        tcp_srv = _ReuseMockKitTcpServer(("127.0.0.1", kit_port), _LiveKitHandler)
        http_srv = ThreadingHTTPServer(("127.0.0.1", cam_port), _ToggleCamHttpHandler)
        t1 = threading.Thread(target=tcp_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t2 = threading.Thread(target=http_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t1.start()
        t2.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                sim = SimCleanerAdapter(
                    SimCleanerConfig(
                        host="127.0.0.1",
                        kit_port=kit_port,
                        camera_port=cam_port,
                        timeout_s=0.5,
                        camera_timeout_s=0.3,
                    ),
                    site_id="street_plaza",
                )
                app = create_app(
                    db_path=root / "t.db",
                    media_dir=root / "m",
                    outbox_path=root / "o.jsonl",
                    blackbox_dir=root / "bb",
                    sim_adapter=sim,
                    allow_real_spawn=False,
                    seed_historical=False,
                )
                with TestClient(app) as client:
                    # 1. Switch to isaac mode while :8765 has frames=0 -> camera_live_rtx MUST be False!
                    r_mode = client.post("/api/v1/system/mode", json={"mode": "isaac"})
                    self.assertEqual(r_mode.status_code, 200)
                    self.assertFalse(r_mode.json()["camera_live_rtx"])

                    r_jpg_fb = client.get("/api/v1/camera/latest.jpg?overlay=1&camera=front")
                    self.assertEqual(r_jpg_fb.status_code, 200)
                    tel_fb = client.get("/api/v1/telemetry").json()
                    self.assertFalse(tel_fb["camera_live_rtx"])
                    self.assertFalse(tel_fb["robot"]["camera_live_rtx"])

                    # Live CV analysis from CameraStreamManager MUST propagate into telemetry.cv!
                    cam_mgr = app.state.services()["camera_manager"]
                    last_an = cam_mgr.get_last_analysis("front")
                    self.assertIsNotNone(last_an)
                    assert last_an is not None
                    self.assertGreater(last_an["processing_ms"], 0.0)
                    self.assertAlmostEqual(
                        tel_fb["cv"]["last_cleanliness_score"], last_an["last_cleanliness_score"], places=2
                    )
                    self.assertAlmostEqual(tel_fb["cv"]["processing_ms"], last_an["processing_ms"], places=2)
                    self.assertEqual(tel_fb["cv"]["active_detections"], last_an["active_detections"])

                    # 2. When :8765 starts serving live RTX frames -> camera_live_rtx flips True!
                    cam_state["serve_live"] = True
                    time.sleep(0.20)  # expire 0.18s overlay cache so fresh live frame is fetched
                    r_jpg_live = client.get("/api/v1/camera/latest.jpg?overlay=1&camera=front")
                    self.assertEqual(r_jpg_live.status_code, 200)
                    tel_live = client.get("/api/v1/telemetry").json()
                    st_live = client.get("/api/v1/system/status").json()
                    self.assertTrue(tel_live["camera_live_rtx"])
                    self.assertTrue(tel_live["robot"]["camera_live_rtx"])
                    self.assertTrue(st_live["camera_live_rtx"])

                    # 3. Fresher mission checkpoint takes precedence over older camera_manager analysis
                    mm = app.state.services()["mission_manager"]
                    with mm._lock:
                        mm._last_cv = {
                            "last_cleanliness_score": 41.5,
                            "sensor_occlusion_pct": 12.0,
                            "processing_ms": 9.9,
                            "active_detections": 7,
                        }
                        mm._last_cv_ts = time.monotonic() + 10.0
                    tel_mission = client.get("/api/v1/telemetry").json()
                    self.assertAlmostEqual(tel_mission["cv"]["last_cleanliness_score"], 41.5, places=2)
                    self.assertEqual(tel_mission["cv"]["active_detections"], 7)
        finally:
            tcp_srv.shutdown()
            tcp_srv.server_close()
            http_srv.shutdown()
            http_srv.server_close()
            t1.join(timeout=1.5)
            t2.join(timeout=1.5)


if __name__ == "__main__":
    unittest.main()
