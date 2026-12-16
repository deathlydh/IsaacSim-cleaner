"""Comprehensive FastAPI TestClient & WebSocket tests for CleanBot S1 backend."""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
import socket
import socketserver
import tempfile
import threading
import time
import types
import unittest

from fastapi.testclient import TestClient

from adapters.mock_cleaner import MockCleanerAdapter
from adapters.sim_cleaner import SimCleanerAdapter, SimCleanerConfig
from backend.main import create_app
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


if __name__ == "__main__":
    unittest.main()
