"""Unit tests for CleanBot S1 HAL adapters, 3-module interlock, and ResourceSimulator."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import socketserver
import threading
import unittest
from typing import Any

import cv2
import numpy as np

from adapters.base import AttachmentType, CleaningMode
from adapters.mock_cleaner import MockCleanerAdapter
from adapters.real_cleaner import RealCleanerAdapter
from adapters.resource_sim import ResourceSimulator
from adapters.sim_cleaner import SimCleanerAdapter, SimCleanerConfig


class _MockKitHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        line = self.rfile.readline()
        if not line:
            return
        req = json.loads(line.decode("utf-8"))
        cmd = req.get("cmd")
        self.server.commands.append(req)  # type: ignore[attr-defined]
        if cmd == "get_state":
            resp = {"ok": True, "pose": {"x": 1.2, "y": -0.5, "yaw_deg": 15.0}, "vx": 0.0, "wz": 0.0, "estop_active": False}
        else:
            resp = {"ok": True, "cmd": cmd}
        self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))


class _MockCameraHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            body = json.dumps({"ok": True, "cameras": ["front", "floor"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/frame.jpg"):
            img = np.full((120, 160, 3), (40, 80, 120), dtype=np.uint8)
            ok, enc = cv2.imencode(".jpg", img)
            data = enc.tobytes() if ok else b""
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()


class TestResourceSimulator(unittest.TestCase):
    def test_snow_vs_vacuum_dynamics_and_return_triggers(self) -> None:
        winter = ResourceSimulator(attachment_type=AttachmentType.SNOW_PLOW_AUGER.value, environment="outdoor_winter")
        indoor = ResourceSimulator(attachment_type=AttachmentType.INDOOR_VACUUM.value, environment="indoor")

        w_start = winter.snapshot().battery_pct
        i_start = indoor.snapshot().battery_pct

        # Step 10 seconds in heavy wet snow turbo vs indoor eco
        w_after = winter.step(10.0, vx=0.45, wz=0.0, cleaning_mode=CleaningMode.TURBO, attachment_active=True, in_wet_snow=True)
        i_after = indoor.step(10.0, vx=0.45, wz=0.0, cleaning_mode=CleaningMode.VACUUM_ECO, attachment_active=True, in_wet_snow=False)

        self.assertGreater(w_start - w_after.battery_pct, i_start - i_after.battery_pct)
        self.assertFalse(w_after.uses_hopper)
        self.assertGreater(w_after.snow_cleared_m3, 0.0)
        self.assertGreater(w_after.snow_pushed_kg, 0.0)
        self.assertGreater(w_after.sensor_occlusion_pct, 0.0)

        self.assertTrue(i_after.uses_hopper)
        self.assertGreater(i_after.hopper_fill_pct, 0.0)
        self.assertGreater(i_after.hopper_collected_kg, 0.0)

        # Low battery trigger <= 20%
        winter.set_battery_pct(19.5)
        need, reason = winter.needs_dock_return()
        self.assertTrue(need)
        self.assertEqual(reason, "low_battery")

        # Indoor hopper >= 95% trigger
        indoor.set_hopper_fill_pct(96.0)
        need_h, reason_h = indoor.needs_dock_return()
        self.assertTrue(need_h)
        self.assertEqual(reason_h, "hopper_full")

    def test_wet_snow_occlusion_and_optical_heater_recovery(self) -> None:
        sim = ResourceSimulator(attachment_type=AttachmentType.SNOW_PLOW_AUGER.value, environment="outdoor_winter")
        sim.set_sensor_occlusion(54.0, heater_blocked=False)
        self.assertTrue(sim.is_sensor_fouled())
        sim.set_sensor_heater(True)

        # Heater clears at 18%/s -> 2.0 s drops by 36% (54 -> 18)
        snap = sim.step(2.0, vx=0.0, wz=0.0, cleaning_mode=CleaningMode.IDLE, attachment_active=False)
        self.assertAlmostEqual(snap.sensor_occlusion_pct, 18.0, places=1)
        self.assertFalse(sim.is_sensor_fouled())

        # Persistent heater-blocked occlusion triggers dock return
        sim.set_sensor_occlusion(65.0, heater_blocked=True)
        need, reason = sim.needs_dock_return()
        self.assertTrue(need)
        self.assertEqual(reason, "sensor_fouled")


class TestMockCleanerInterlock(unittest.TestCase):
    def test_strict_3_module_interlock_snow_and_vacuum(self) -> None:
        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        tel0 = ad.get_telemetry()
        self.assertEqual(tel0.site_id, "street_plaza")
        self.assertEqual(tel0.attachment_type, AttachmentType.SNOW_PLOW_AUGER.value)
        self.assertEqual(len(tel0.lidar_points), 90)

        # Stationary with snow_blower selected -> HARD interlock MUST keep attachment OFF
        ad.set_cleaning_mode(CleaningMode.SNOW_BLOWER, chute_angle_deg=35.0)
        tel_stat = ad.get_telemetry()
        self.assertFalse(tel_stat.modules.drive_base_moving)
        self.assertFalse(tel_stat.modules.attachment_interlock_ok)
        self.assertFalse(tel_stat.modules.attachment_active)
        self.assertFalse(tel_stat.auger_active)
        self.assertFalse(tel_stat.plow_down)
        self.assertFalse(tel_stat.brushes_active)

        # Base moving -> interlock engages auger & plow
        ok_move = ad.set_velocity(0.42, 0.0, 0.0, duration_s=1.0)
        self.assertTrue(ok_move)
        tel_mov = ad.get_telemetry()
        self.assertTrue(tel_mov.modules.drive_base_moving)
        self.assertTrue(tel_mov.modules.attachment_interlock_ok)
        self.assertTrue(tel_mov.modules.attachment_active)
        self.assertTrue(tel_mov.auger_active)
        self.assertTrue(tel_mov.plow_down)
        self.assertFalse(tel_mov.brushes_active)

        # Soft stop -> interlock immediately shuts off auger & plow
        ad.stop()
        tel_stop = ad.get_telemetry()
        self.assertFalse(tel_stop.modules.drive_base_moving)
        self.assertFalse(tel_stop.modules.attachment_active)
        self.assertFalse(tel_stop.auger_active)
        self.assertFalse(tel_stop.plow_down)

        # E-STOP latches and blocks teleop
        ad.safe_stop()
        self.assertFalse(ad.set_velocity(0.4, 0.0, 0.0, duration_s=0.5))
        tel_es = ad.get_telemetry()
        self.assertTrue(tel_es.estop_active)
        self.assertFalse(tel_es.modules.attachment_active)
        self.assertFalse(tel_es.auger_active)
        ad.clear_safe_stop()

        # Swap to campus_hall + indoor_vacuum and check brushes interlock
        ad.set_site("campus_hall")
        tel_c = ad.get_telemetry()
        self.assertEqual(tel_c.site_id, "campus_hall")
        self.assertEqual(tel_c.attachment_type, AttachmentType.INDOOR_VACUUM.value)
        self.assertTrue(tel_c.resources.uses_hopper)

        ad.set_cleaning_mode(CleaningMode.VACUUM_TURBO)
        self.assertFalse(ad.get_telemetry().brushes_active)
        ad.set_velocity(0.45, 0.0, 0.0, duration_s=1.0)
        tel_cmov = ad.get_telemetry()
        self.assertTrue(tel_cmov.modules.attachment_interlock_ok)
        self.assertTrue(tel_cmov.brushes_active)
        self.assertFalse(tel_cmov.auger_active)
        ad.stop()
        self.assertFalse(ad.get_telemetry().brushes_active)


class TestRealAndSimAdapters(unittest.TestCase):
    def test_real_cleaner_dry_run_topics_and_interlock(self) -> None:
        real = RealCleanerAdapter(site_id="street_plaza", dry_run=True)
        self.assertTrue(real.connect())
        real.set_cleaning_mode(CleaningMode.SNOW_BLOWER, chute_angle_deg=-30.0)
        # Stationary publish must have active=False
        snow_msgs = [m for m in real.published_messages if m["topic"] == "/attachment/snow/cmd"]
        self.assertTrue(snow_msgs)
        self.assertFalse(snow_msgs[-1]["payload"]["active"])

        # Moving publish must have active=True and publish /base/cmd_vel
        self.assertTrue(real.set_velocity(0.4, 0.0, 0.0, duration_s=0.2))
        topics_seen = {m["topic"] for m in real.published_messages}
        self.assertIn("/base/cmd_vel", topics_seen)
        self.assertIn("/attachment/snow/cmd", topics_seen)
        self.assertIn("/attachment/snow/chute_angle", topics_seen)
        snow_msgs_after = [m for m in real.published_messages if m["topic"] == "/attachment/snow/cmd"]
        self.assertTrue(snow_msgs_after[-1]["payload"]["active"])

        # Switch to indoor vacuum and verify /attachment/vacuum/cmd + heater topic
        real.set_attachment(AttachmentType.INDOOR_VACUUM)
        real.set_cleaning_mode(CleaningMode.VACUUM_ECO)
        real.activate_sensor_heater(True)
        topics_seen = {m["topic"] for m in real.published_messages}
        self.assertIn("/attachment/vacuum/cmd", topics_seen)
        self.assertIn("/perception/sensor_health", topics_seen)

        # E-STOP publishes /base/estop and blocks velocity
        real.safe_stop()
        self.assertIn("/base/estop", {m["topic"] for m in real.published_messages})
        self.assertFalse(real.set_velocity(0.3, 0.0, 0.0))
        real.disconnect()

    def test_sim_cleaner_offline_probe_graceful(self) -> None:
        # Pick an ephemeral unbound port to ensure offline probe never hits a live Kit instance
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        sim = SimCleanerAdapter(SimCleanerConfig(host="127.0.0.1", kit_port=closed_port, camera_port=closed_port, timeout_s=0.2))
        probe = sim.probe()
        self.assertFalse(probe["reachable"])
        self.assertFalse(probe["kit_tcp_ok"])
        self.assertFalse(probe["camera_http_ok"])
        self.assertIsNotNone(probe["error"])

    def test_sim_cleaner_mock_socket_and_http_camera(self) -> None:
        tcp_server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockKitHandler)
        tcp_server.commands = []  # type: ignore[attr-defined]
        tcp_port = tcp_server.server_address[1]
        http_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockCameraHandler)
        http_port = http_server.server_address[1]

        t1 = threading.Thread(target=tcp_server.serve_forever, daemon=True)
        t2 = threading.Thread(target=http_server.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            sim = SimCleanerAdapter(SimCleanerConfig(host="127.0.0.1", kit_port=tcp_port, camera_port=http_port, timeout_s=1.0))
            probe = sim.probe()
            self.assertTrue(probe["reachable"])
            self.assertTrue(probe["kit_tcp_ok"])
            self.assertTrue(probe["camera_http_ok"])

            self.assertTrue(sim.connect())
            sim.set_lighting("night")
            sim.set_cleaning_mode(CleaningMode.SNOW_BLOWER, chute_angle_deg=40.0)
            # Stationary deck command must have active=False
            deck_cmds = [c for c in tcp_server.commands if c["cmd"] == "set_cleaning_deck"]  # type: ignore[attr-defined]
            self.assertTrue(deck_cmds)
            self.assertFalse(deck_cmds[-1]["active"])

            # Moving deck command must have active=True
            self.assertTrue(sim.set_velocity(0.45, 0.0, 0.0))
            deck_cmds = [c for c in tcp_server.commands if c["cmd"] == "set_cleaning_deck"]  # type: ignore[attr-defined]
            self.assertTrue(deck_cmds[-1]["active"])

            # Navigation, target spawn/clear, E-STOP, and HTTP camera frame
            nav = sim.navigate_to(2.0, 1.0, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER)
            self.assertEqual(nav.status, "reached")
            sim.spawn_target("t_cone", "large_obstacle", 3.0, 1.0, 0.4)
            sim.clear_target("t_cone")
            sim.safe_stop()
            sim.clear_safe_stop()

            frame = sim.capture_frame(camera_role="floor")
            self.assertEqual(frame.image_rgb.shape, (120, 160, 3))
            self.assertEqual(frame.source, "isaac")

            sent_cmds = {c["cmd"] for c in tcp_server.commands}  # type: ignore[attr-defined]
            for expected in ("ping", "get_state", "set_lighting", "set_cleaning_deck", "set_robot_velocity", "drive_to_pose", "spawn_target", "clear_target", "safe_stop", "clear_safe_stop"):
                self.assertIn(expected, sent_cmds)
        finally:
            tcp_server.shutdown()
            tcp_server.server_close()
            http_server.shutdown()
            http_server.server_close()


if __name__ == "__main__":
    unittest.main()
