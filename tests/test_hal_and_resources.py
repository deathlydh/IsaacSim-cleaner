"""Unit tests for CleanBot S1 HAL adapters, 3-module interlock, and ResourceSimulator."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
import socketserver
import sys
import threading
import time
import unittest
from typing import Any

import cv2
import numpy as np

from adapters.base import VALID_CAMERAS, AttachmentType, CleaningMode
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
        state = self.server.sim_state  # type: ignore[attr-defined]
        if cmd == "drive_to_pose":
            yaw_raw = req.get("yaw_deg", None)
            gyaw = state["yaw_deg"] if yaw_raw is None else float(yaw_raw)
            state["goal"] = (float(req.get("x", state["x"])), float(req.get("y", state["y"])), gyaw)
            state["drive_status"] = "driving"
            resp = {"ok": True, "cmd": cmd, "drive_status": "driving", "pose": {"x": state["x"], "y": state["y"], "yaw_deg": state["yaw_deg"]}}
        elif cmd == "set_robot_velocity":
            state["vx"] = float(req.get("vx", 0.0))
            state["wz"] = float(req.get("wz", 0.0))
            state["goal"] = None
            state["drive_status"] = "idle"
            resp = {"ok": True, "cmd": cmd, "vx": state["vx"], "wz": state["wz"]}
        elif cmd == "get_state":
            # Advance incrementally toward goal across get_state polls (no instant teleport)
            goal = state.get("goal")
            if goal is not None:
                gx, gy, gyaw = goal
                dx, dy = gx - state["x"], gy - state["y"]
                dist = math.hypot(dx, dy)
                if dist <= 0.20:
                    state["x"], state["y"], state["yaw_deg"] = gx, gy, gyaw
                    state["vx"], state["wz"] = 0.0, 0.0
                    state["goal"] = None
                    state["drive_status"] = "reached"
                else:
                    step = min(dist, 0.65)
                    state["x"] += (dx / dist) * step
                    state["y"] += (dy / dist) * step
                    state["yaw_deg"] = math.degrees(math.atan2(dy, dx))
                    state["vx"] = 0.45
                    state["wz"] = 0.0
                    state["drive_status"] = "driving"
            lidar = [[round(state["x"] + 5.0 * math.cos(2.0 * math.pi * i / 90), 3), round(state["y"] + 5.0 * math.sin(2.0 * math.pi * i / 90), 3)] for i in range(90)]
            resp = {
                "ok": True,
                "pose": {"x": round(state["x"], 3), "y": round(state["y"], 3), "yaw_deg": round(state["yaw_deg"], 2)},
                "vx": state["vx"],
                "wz": state["wz"],
                "drive_status": state["drive_status"],
                "estop_active": False,
                "lidar_points": lidar,
                "obstacle_detected": False,
                "obstacle_distance_m": 5.0,
                "pedestrian": {"running": False, "position": [-8.0, 8.0, 0.0]},
            }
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
        tcp_server.sim_state = {"x": 1.2, "y": -0.5, "yaw_deg": 15.0, "vx": 0.0, "wz": 0.0, "goal": None, "drive_status": "idle"}  # type: ignore[attr-defined]
        tcp_port = tcp_server.server_address[1]
        http_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockCameraHandler)
        http_port = http_server.server_address[1]

        t1 = threading.Thread(target=tcp_server.serve_forever, daemon=True)
        t2 = threading.Thread(target=http_server.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            sim = SimCleanerAdapter(
                SimCleanerConfig(host="127.0.0.1", kit_port=tcp_port, camera_port=http_port, timeout_s=1.0, nav_poll_interval_s=0.005)
            )
            probe = sim.probe()
            self.assertTrue(probe["reachable"])
            self.assertTrue(probe["kit_tcp_ok"])
            self.assertTrue(probe["camera_http_ok"])

            self.assertTrue(sim.connect())
            tel_init = sim.get_telemetry()
            self.assertEqual(len(tel_init.lidar_points), 90)
            self.assertEqual(tel_init.obstacle_distance_m, 5.0)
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

            # Closed-loop navigation (must poll get_state multiple times, NOT teleport!)
            polls_before = sum(1 for c in tcp_server.commands if c["cmd"] == "get_state")  # type: ignore[attr-defined]
            nav = sim.navigate_to(2.4, 0.5, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER)
            self.assertEqual(nav.status, "reached")
            polls_after = sum(1 for c in tcp_server.commands if c["cmd"] == "get_state")  # type: ignore[attr-defined]
            self.assertGreaterEqual(polls_after - polls_before, 3)
            self.assertLessEqual(math.hypot(nav.final_pose.x - 2.4, nav.final_pose.y - 0.5), 0.25)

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

    def test_sim_cleaner_stage3_fast_speeds_yaw_policy_and_reset_snow_blanket(self) -> None:
        tcp_server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockKitHandler)
        tcp_server.commands = []  # type: ignore[attr-defined]
        tcp_server.sim_state = {  # type: ignore[attr-defined]
            "x": -14.0,
            "y": -6.0,
            "yaw_deg": 0.0,
            "vx": 0.0,
            "wz": 0.0,
            "goal": None,
            "drive_status": "idle",
        }
        tcp_port = tcp_server.server_address[1]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_cam:
            s_cam.bind(("127.0.0.1", 0))
            unused_cam_port = int(s_cam.getsockname()[1])

        t1 = threading.Thread(target=tcp_server.serve_forever, daemon=True)
        t1.start()
        try:
            sim = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=tcp_port,
                    camera_port=unused_cam_port,
                    timeout_s=1.0,
                    nav_poll_interval_s=0.005,
                ),
                site_id="street_plaza",
            )
            self.assertTrue(sim.connect())

            # 1. Stage 3 fast speed defaults (work both before & after robots/cleanbot_s1.json merge)
            self.assertGreaterEqual(sim.get_mode_speed_mps(CleaningMode.SNOW_BLOWER), 1.15)
            self.assertGreaterEqual(sim.get_mode_speed_mps(CleaningMode.TURBO), 1.15)
            self.assertGreaterEqual(sim.get_mode_speed_mps(CleaningMode.SNOW_PLOW), 1.25)
            self.assertGreaterEqual(sim.get_mode_speed_mps(CleaningMode.VACUUM_ECO), 1.35)
            self.assertGreaterEqual(sim.get_mode_speed_mps(CleaningMode.VACUUM_TURBO), 1.35)
            self.assertGreaterEqual(sim.get_mode_speed_mps(CleaningMode.IDLE), 1.80)

            # Velocity clamp honors Stage 3 max_vx=1.85 and max_wz=2.20
            self.assertTrue(sim.set_velocity(2.5, 0.0, 3.0))
            vel_cmds = [c for c in tcp_server.commands if c["cmd"] == "set_robot_velocity"]  # type: ignore[attr-defined]
            self.assertAlmostEqual(vel_cmds[-1]["vx"], 1.85, places=2)
            self.assertAlmostEqual(vel_cmds[-1]["wz"], 2.20, places=2)

            # 2. Non-dock navigation MUST send yaw_deg=None on ALL waypoints and fast snow_blower speed (1.15 m/s)
            tcp_server.commands.clear()  # type: ignore[attr-defined]
            nav_field = sim.navigate_to(-2.0, -2.0, 45.0, cleaning_mode=CleaningMode.SNOW_BLOWER)
            self.assertEqual(nav_field.status, "reached")
            drive_cmds_field = [c for c in tcp_server.commands if c["cmd"] == "drive_to_pose"]  # type: ignore[attr-defined]
            self.assertGreaterEqual(len(drive_cmds_field), 1)
            for dc in drive_cmds_field:
                self.assertIsNone(dc.get("yaw_deg"), f"Non-dock waypoint must send yaw_deg=None, got {dc}")
                self.assertAlmostEqual(float(dc["max_speed_mps"]), 1.15, places=2)

            # Snow plow speed = 1.25 m/s, also yaw_deg=None away from dock
            tcp_server.commands.clear()  # type: ignore[attr-defined]
            nav_plow = sim.navigate_to(2.0, -2.0, 90.0, cleaning_mode=CleaningMode.SNOW_PLOW)
            self.assertEqual(nav_plow.status, "reached")
            drive_cmds_plow = [c for c in tcp_server.commands if c["cmd"] == "drive_to_pose"]  # type: ignore[attr-defined]
            self.assertTrue(all(dc.get("yaw_deg") is None for dc in drive_cmds_plow))
            self.assertAlmostEqual(float(drive_cmds_plow[0]["max_speed_mps"]), 1.25, places=2)

            # 3. Dock return navigation MUST keep yaw_deg=None on intermediate waypoints,
            #    align final yaw_deg ONLY at dock, and use fast transit speed (1.80 m/s)
            tcp_server.commands.clear()  # type: ignore[attr-defined]
            dock_x, dock_y = sim._dock_xy
            nav_dock = sim.navigate_to(dock_x, dock_y, 0.0, cleaning_mode=CleaningMode.IDLE)
            self.assertEqual(nav_dock.status, "reached")
            drive_cmds_dock = [c for c in tcp_server.commands if c["cmd"] == "drive_to_pose"]  # type: ignore[attr-defined]
            self.assertGreaterEqual(len(drive_cmds_dock), 1)
            for mid_dc in drive_cmds_dock[:-1]:
                self.assertIsNone(mid_dc.get("yaw_deg"), f"Intermediate dock approach must send yaw_deg=None, got {mid_dc}")
            self.assertEqual(drive_cmds_dock[-1].get("yaw_deg"), 0.0)
            self.assertAlmostEqual(float(drive_cmds_dock[-1]["max_speed_mps"]), 1.80, places=2)

            # 4. clear_faults() and reset_site_state() MUST send reset_snow_blanket to :8227
            tcp_server.commands.clear()  # type: ignore[attr-defined]
            sim.clear_faults()
            cmds_after_clear = [c["cmd"] for c in tcp_server.commands]  # type: ignore[attr-defined]
            self.assertIn("stop_pedestrian_patrol", cmds_after_clear)
            self.assertIn("reset_snow_blanket", cmds_after_clear)

            tcp_server.commands.clear()  # type: ignore[attr-defined]
            sim.reset_site_state()
            cmds_after_reset = [c["cmd"] for c in tcp_server.commands]  # type: ignore[attr-defined]
            self.assertIn("set_site", cmds_after_reset)
            self.assertIn("reset_snow_blanket", cmds_after_reset)
            self.assertIn("clear_safe_stop", cmds_after_reset)
            self.assertEqual(sim.get_lighting(), "day")
        finally:
            tcp_server.shutdown()
            tcp_server.server_close()

    def test_sim_cleaner_end_to_end_live_controller_closed_loop_lidar_and_cancel(self) -> None:
        root = Path(__file__).resolve().parents[1]
        isaac_dir = root / "tools" / "isaac"
        if str(isaac_dir) not in sys.path:
            sys.path.insert(0, str(isaac_dir))
        from live_scene_controller import LiveCleanerController
        from usd_env import import_pxr

        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(root / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=root)
        # Place robot 2.0 m from snow_01 (-13.0, -4.5) with clear straight approach
        ctrl.teleport_to_pose(stage, -15.0, -4.5, 0.0)
        tcp_info = ctrl.start_tcp_server(host="127.0.0.1", port=0, attach_kit_stream=False)
        port = int(tcp_info["port"])

        stop_stepper = threading.Event()

        def _stepper() -> None:
            while not stop_stepper.is_set():
                ctrl.step(0.12, stage=stage)
                time.sleep(0.01)

        stepper_t = threading.Thread(target=_stepper, daemon=True)
        stepper_t.start()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_cam:
                s_cam.bind(("127.0.0.1", 0))
                unused_cam_port = int(s_cam.getsockname()[1])
            sim = SimCleanerAdapter(
                SimCleanerConfig(host="127.0.0.1", kit_port=port, camera_port=unused_cam_port, timeout_s=1.5, nav_poll_interval_s=0.015),
                site_id="street_plaza",
            )
            self.assertTrue(sim.connect())
            tel0 = sim.get_telemetry()
            self.assertEqual(len(tel0.lidar_points), 90)
            batt_before = tel0.resources.battery_pct

            # Drive smoothly over snow_01 (-13.0, -4.5): real-time resources + target clearing in 3D!
            nav = sim.navigate_to(-13.0, -4.5, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, timeout_s=15.0)
            self.assertEqual(nav.status, "reached")
            self.assertIn("snow_01", nav.cleared_target_ids)
            self.assertTrue(bool(stage.GetPrimAtPath("/World/Targets/snow_01").GetAttribute("cleaner:cleared").Get()))
            self.assertLess(sim.get_telemetry().resources.battery_pct, batt_before)

            # Cancel check aborts long navigation mid-way cleanly
            cancel_flag = {"hit": 0}

            def _cancel_after_2() -> str | None:
                cancel_flag["hit"] += 1
                return "cancelled" if cancel_flag["hit"] >= 3 else None

            nav_c = sim.navigate_to(6.0, -4.5, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, cancel_check=_cancel_after_2)
            self.assertEqual(nav_c.status, "cancelled")
            self.assertLess(nav_c.final_pose.x, 4.0)
        finally:
            stop_stepper.set()
            stepper_t.join(timeout=1.5)
            ctrl.stop_tcp_server()

    def test_mock_and_sim_swept_path_recording_and_pass_through(self) -> None:
        # 1. MockCleanerAdapter: IDLE transit produces 0 swept points; active snow_blower records ~0.20 m samples
        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        ad.consume_swept_path()
        nav_idle = ad.navigate_to(-15.0, -8.0, 0.0, cleaning_mode=CleaningMode.IDLE)
        self.assertEqual(nav_idle.status, "reached")
        self.assertEqual(ad.consume_swept_path(), [], "IDLE transit must never record swept coverage points")

        nav_work = ad.navigate_to(-10.0, -8.0, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER)
        self.assertEqual(nav_work.status, "reached")
        swept = ad.consume_swept_path()
        self.assertGreaterEqual(len(swept), 20, "5 m active stripe must record ~0.20 m swept samples")
        self.assertAlmostEqual(swept[0][0], -15.0, delta=0.25)
        self.assertAlmostEqual(swept[-1][0], -10.0, delta=0.25)
        self.assertEqual(ad.consume_swept_path(), [], "consume_swept_path must atomically drain buffer")

        # 2. SimCleanerAdapter: swept path recording + backward-compatible optional pass_through flag
        tcp_server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockKitHandler)
        tcp_server.commands = []  # type: ignore[attr-defined]
        tcp_server.sim_state = {  # type: ignore[attr-defined]
            "x": -16.0,
            "y": -8.0,
            "yaw_deg": 0.0,
            "vx": 0.0,
            "wz": 0.0,
            "goal": None,
            "drive_status": "idle",
        }
        tcp_port = tcp_server.server_address[1]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_cam:
            s_cam.bind(("127.0.0.1", 0))
            unused_cam_port = int(s_cam.getsockname()[1])

        t1 = threading.Thread(target=tcp_server.serve_forever, daemon=True)
        t1.start()
        try:
            sim = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=tcp_port,
                    camera_port=unused_cam_port,
                    timeout_s=1.0,
                    nav_poll_interval_s=0.005,
                ),
                site_id="street_plaza",
            )
            self.assertTrue(sim.connect())
            sim.consume_swept_path()

            # IDLE transit -> 0 swept points, default pass_through=False omits pass_through key
            tcp_server.commands.clear()  # type: ignore[attr-defined]
            sim.navigate_to(-14.0, -8.0, 0.0, cleaning_mode=CleaningMode.IDLE)
            self.assertEqual(sim.consume_swept_path(), [])
            d_idle = [c for c in tcp_server.commands if c["cmd"] == "drive_to_pose"]  # type: ignore[attr-defined]
            self.assertTrue(d_idle)
            self.assertNotIn("pass_through", d_idle[-1])

            # Active pass with pass_through=True -> sends pass_through=True, skips stop(), records swept points
            tcp_server.commands.clear()  # type: ignore[attr-defined]
            nav_pt = sim.navigate_to(-10.0, -8.0, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, pass_through=True)
            self.assertEqual(nav_pt.status, "reached")
            d_pt = [c for c in tcp_server.commands if c["cmd"] == "drive_to_pose"]  # type: ignore[attr-defined]
            self.assertTrue(d_pt and d_pt[-1].get("pass_through") is True)
            vel_stops = [c for c in tcp_server.commands if c["cmd"] == "set_robot_velocity" and c.get("vx") == 0.0]  # type: ignore[attr-defined]
            self.assertEqual(len(vel_stops), 0, "pass_through=True must not slam brakes on arrival")
            sim_swept = sim.consume_swept_path()
            self.assertGreaterEqual(len(sim_swept), 15)
            self.assertEqual(sim.consume_swept_path(), [])
        finally:
            tcp_server.shutdown()
            tcp_server.server_close()

    def test_stage5_telemetry_fields_nav_engine_crowd_and_deep_snow(self) -> None:
        class _FakeNav2Bridge:
            def __init__(self, connected: bool) -> None:
                self._connected = connected
                self.calls = 0

            def is_connected(self) -> bool:
                return self._connected

            def compute_cmd_vel(self, pose, goal, lidar_points, fallback_fn=None):
                self.calls += 1
                return {"vx": 0.42, "wz": 0.05, "source": "ros2_nav2"}

        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        tel0 = ad.get_telemetry()
        self.assertEqual(tel0.auger_load_pct, 0.0)
        self.assertEqual(tel0.deep_snow_mode, "normal")
        self.assertEqual(tel0.crowd_count, 0)
        self.assertFalse(tel0.chute_safety_override)
        self.assertEqual(tel0.nav_engine, "python_a_star")
        self.assertFalse(tel0.nav2_wsl_connected)
        self.assertEqual(tel0.pedestrians, [])
        self.assertEqual(tel0.deep_snow_hazards, [])

        # Nav engine switch: connected bridge consulted, disconnected falls back cleanly
        bridge_ok = _FakeNav2Bridge(connected=True)
        r_eng = ad.set_nav_engine("ros2_nav2", nav2_bridge=bridge_ok)
        self.assertTrue(r_eng["ok"])
        self.assertEqual(r_eng["nav_engine"], "ros2_nav2")
        self.assertTrue(r_eng["nav2_wsl_connected"])
        self.assertFalse(r_eng["fallback_active"])
        nav1 = ad.navigate_to(-15.0, -10.8, 0.0, cleaning_mode=CleaningMode.IDLE)
        self.assertEqual(nav1.status, "reached")
        self.assertGreaterEqual(bridge_ok.calls, 1)

        bridge_off = _FakeNav2Bridge(connected=False)
        r_fb = ad.set_nav_engine("ros2_nav2", nav2_bridge=bridge_off)
        self.assertFalse(r_fb["nav2_wsl_connected"])
        self.assertTrue(r_fb["fallback_active"])
        nav2 = ad.navigate_to(-14.0, -10.8, 0.0, cleaning_mode=CleaningMode.IDLE)
        self.assertEqual(nav2.status, "reached")
        self.assertEqual(bridge_off.calls, 0)

        # Crowd spawn & clear
        rc = ad.spawn_crowd(count=4, zone_id="E1", speed_mps=0.9)
        self.assertTrue(rc["ok"])
        self.assertEqual(rc["crowd_count"], 4)
        tel_c = ad.get_telemetry()
        self.assertEqual(tel_c.crowd_count, 4)
        self.assertEqual(len(tel_c.pedestrians), 4)
        for p in tel_c.pedestrians:
            self.assertIn("id", p)
            self.assertIn("distance_m", p)
            self.assertTrue(p["active"])
        r_cc = ad.clear_crowd()
        self.assertEqual(r_cc["crowd_count"], 0)
        self.assertEqual(ad.get_telemetry().crowd_count, 0)

        # Deep snow drift (Bite & Retract with >85% unload relief) & wall (refused)
        rd = ad.spawn_deep_snow(kind="drift", x=-12.5, y=-4.5, depth_m=0.50, hazard_id="d_test")
        rw = ad.spawn_deep_snow(kind="wall", x=-10.0, y=-1.5, depth_m=0.95, hazard_id="w_test")
        self.assertTrue(rd["ok"] and rw["ok"])
        self.assertEqual(len(ad.get_telemetry().deep_snow_hazards), 2)

        bite_wall = ad.execute_bite_and_retract("w_test")
        self.assertFalse(bite_wall["ok"])
        self.assertTrue(bite_wall.get("wall_refused"))

        bite_drift = ad.execute_bite_and_retract("d_test")
        self.assertTrue(bite_drift["ok"])
        self.assertGreaterEqual(bite_drift["bites"], 1)
        self.assertGreaterEqual(bite_drift["unload_reliefs"], 1)
        self.assertGreater(bite_drift["peak_auger_load_pct"], 85.0)

        r_clr_ds = ad.clear_deep_snow()
        self.assertEqual(r_clr_ds["remaining"], 0)
        self.assertEqual(ad.get_telemetry().deep_snow_hazards, [])

        # SimCleanerAdapter offline contract helpers & LOCKED_KIT_COMMANDS check
        from adapters.sim_cleaner import LOCKED_KIT_COMMANDS

        sim_off = SimCleanerAdapter(site_id="street_plaza")
        for cmd in ("spawn_crowd", "clear_crowd", "spawn_deep_snow", "clear_deep_snow"):
            self.assertIn(cmd, LOCKED_KIT_COMMANDS)
        r_se = sim_off.set_nav_engine("ros2_nav2", nav2_bridge=bridge_off)
        self.assertTrue(r_se["ok"] and r_se["fallback_active"])
        self.assertEqual(sim_off.spawn_crowd(count=3, zone_id="E1")["crowd_count"], 3)
        self.assertEqual(sim_off.clear_crowd()["crowd_count"], 0)
        self.assertTrue(sim_off.spawn_deep_snow(kind="wall", depth_m=0.95)["ok"])
        self.assertEqual(sim_off.clear_deep_snow()["remaining"], 0)

    def test_sim_cleaner_static_obstacle_reverse_escape_and_astar_detour(self) -> None:
        # Mock Kit with an unmapped static pillar at (-12.0, -5.0) directly on (-15.0, -5.0) -> (-9.0, -5.0).
        # Must NOT deadlock in drive_status="obstacle_waiting" until NAV_TIMEOUT:
        # must trigger fast static escape (< 8 s), send vx < 0 reverse escape with auger OFF,
        # remember obstacle_xy (r >= 0.85 m) in A*, and successfully detour to goal!
        pillar_xy = (-12.0, -5.0)

        class _StaticObstacleKitHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                line = self.rfile.readline()
                if not line:
                    return
                req = json.loads(line.decode("utf-8"))
                cmd = req.get("cmd")
                self.server.commands.append(req)  # type: ignore[attr-defined]
                st = self.server.sim_state  # type: ignore[attr-defined]

                def _pillar_in_front() -> tuple[bool, float]:
                    dxp = pillar_xy[0] - st["x"]
                    dyp = pillar_xy[1] - st["y"]
                    d = math.hypot(dxp, dyp)
                    ang = (math.degrees(math.atan2(dyp, dxp)) - st["yaw_deg"] + 180.0) % 360.0 - 180.0
                    return (d < 1.15 and abs(ang) <= 45.0), d

                if cmd == "drive_to_pose":
                    yaw_raw = req.get("yaw_deg", None)
                    gyaw = st["yaw_deg"] if yaw_raw is None else float(yaw_raw)
                    st["goal"] = (float(req.get("x", st["x"])), float(req.get("y", st["y"])), gyaw)
                    st["vx"] = 0.0
                    st["wz"] = 0.0
                    st["drive_status"] = "driving"
                    resp = {"ok": True, "cmd": cmd, "drive_status": "driving"}
                elif cmd == "set_robot_velocity":
                    st["vx"] = float(req.get("vx", 0.0))
                    st["wz"] = float(req.get("wz", 0.0))
                    st["goal"] = None
                    st["drive_status"] = "manual" if abs(st["vx"]) > 1e-3 or abs(st["wz"]) > 1e-3 else "idle"
                    resp = {"ok": True, "cmd": cmd, "vx": st["vx"], "wz": st["wz"], "drive_status": st["drive_status"]}
                elif cmd == "get_state":
                    if st.get("goal") is not None:
                        gx, gy, gyaw = st["goal"]
                        dx, dy = gx - st["x"], gy - st["y"]
                        dist = math.hypot(dx, dy)
                        if dist <= 0.20:
                            st["x"], st["y"], st["yaw_deg"] = gx, gy, gyaw
                            st["vx"], st["wz"] = 0.0, 0.0
                            st["goal"] = None
                            st["drive_status"] = "reached"
                        else:
                            target_yaw = math.degrees(math.atan2(dy, dx))
                            st["yaw_deg"] = target_yaw
                            blocked, _ = _pillar_in_front()
                            if blocked:
                                st["vx"], st["wz"] = 0.0, 0.0
                                st["drive_status"] = "obstacle_waiting"
                            else:
                                step = min(dist, 0.45)
                                nx = st["x"] + (dx / dist) * step
                                ny = st["y"] + (dy / dist) * step
                                # Halt right in front of pillar if step enters stop zone
                                if math.hypot(nx - pillar_xy[0], ny - pillar_xy[1]) < 1.05:
                                    ang_to_p = math.atan2(pillar_xy[1] - st["y"], pillar_xy[0] - st["x"])
                                    st["x"] = pillar_xy[0] - 0.95 * math.cos(ang_to_p)
                                    st["y"] = pillar_xy[1] - 0.95 * math.sin(ang_to_p)
                                    st["vx"], st["wz"] = 0.0, 0.0
                                    st["drive_status"] = "obstacle_waiting"
                                else:
                                    st["x"], st["y"] = nx, ny
                                    st["vx"] = 0.65
                                    st["wz"] = 0.0
                                    st["drive_status"] = "driving"
                    elif st["vx"] < -0.05:
                        # Reverse escape is allowed even when pillar is in front!
                        yr = math.radians(st["yaw_deg"])
                        st["x"] += st["vx"] * math.cos(yr) * 0.25
                        st["y"] += st["vx"] * math.sin(yr) * 0.25
                        st["drive_status"] = "manual"

                    blocked_now, d_pillar = _pillar_in_front()
                    lidar = [
                        [round(st["x"] + 5.0 * math.cos(2.0 * math.pi * i / 90), 3), round(st["y"] + 5.0 * math.sin(2.0 * math.pi * i / 90), 3)]
                        for i in range(90)
                    ]
                    resp = {
                        "ok": True,
                        "pose": {"x": round(st["x"], 3), "y": round(st["y"], 3), "yaw_deg": round(st["yaw_deg"], 2)},
                        "vx": st["vx"],
                        "wz": st["wz"],
                        "drive_status": st["drive_status"],
                        "estop_active": False,
                        "lidar_points": lidar,
                        "obstacle_detected": blocked_now,
                        "obstacle_distance_m": round(d_pillar, 3) if blocked_now else 5.0,
                        "obstacle_xy": [pillar_xy[0], pillar_xy[1]] if blocked_now else None,
                        "pedestrian": {"running": False, "position": [-8.0, 12.2, 0.0]},
                        "pedestrians": [],
                    }
                else:
                    resp = {"ok": True, "cmd": cmd}
                self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))

        tcp_srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _StaticObstacleKitHandler)
        tcp_srv.commands = []  # type: ignore[attr-defined]
        tcp_srv.sim_state = {  # type: ignore[attr-defined]
            "x": -15.0,
            "y": -5.0,
            "yaw_deg": 0.0,
            "vx": 0.0,
            "wz": 0.0,
            "goal": None,
            "drive_status": "idle",
        }
        t_tcp = threading.Thread(target=tcp_srv.serve_forever, daemon=True)
        t_tcp.start()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_cam:
                s_cam.bind(("127.0.0.1", 0))
                unused_cam_port = int(s_cam.getsockname()[1])
            sim = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=tcp_srv.server_address[1],
                    camera_port=unused_cam_port,
                    timeout_s=1.0,
                    nav_poll_interval_s=0.015,
                    static_obstacle_wait_limit_s=0.35,
                    reverse_escape_duration_s=0.45,
                ),
                site_id="street_plaza",
            )
            self.assertTrue(sim.connect())
            nav = sim.navigate_to(-9.0, -5.0, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, timeout_s=10.0)
            self.assertEqual(nav.status, "blocked_rerouted", f"Expected rerouted success, got {nav}")
            self.assertTrue(nav.rerouted)
            self.assertIsNone(nav.error_code)
            self.assertLess(nav.duration_s, 7.0, "Static obstacle escape must not wait 8 s or hit NAV_TIMEOUT")
            self.assertLessEqual(math.hypot(nav.final_pose.x - (-9.0), nav.final_pose.y - (-5.0)), 0.25)

            # Verify reverse escape vx < 0 command was issued and auger was disabled during reverse
            rev_cmds = [
                c for c in tcp_srv.commands  # type: ignore[attr-defined]
                if c.get("cmd") == "set_robot_velocity" and float(c.get("vx", 0.0)) < -0.05
            ]
            self.assertGreaterEqual(len(rev_cmds), 1, "Must issue reverse escape set_robot_velocity(vx < 0)")
            self.assertAlmostEqual(float(rev_cmds[0]["vx"]), -0.38, places=2)
            self.assertAlmostEqual(float(rev_cmds[0]["wz"]), 0.0, places=2)

            first_rev_idx = tcp_srv.commands.index(rev_cmds[0])  # type: ignore[attr-defined]
            prior_decks = [
                c for c in tcp_srv.commands[:first_rev_idx]  # type: ignore[attr-defined]
                if c.get("cmd") == "set_cleaning_deck"
            ]
            self.assertTrue(prior_decks and prior_decks[-1].get("active") is False, "Auger must be OFF on reverse escape")

            # Verify obstacle_xy was stored in dynamic obstacles with radius >= 0.85 m for A*
            dyn_obs = sim._dynamic_obstacles_unlocked()
            self.assertTrue(
                any(
                    math.hypot(o["x"] - pillar_xy[0], o["y"] - pillar_xy[1]) <= 0.4
                    and float(o.get("radius_m", 0.0)) >= 0.85
                    for o in dyn_obs
                ),
                f"Expected remembered obstacle_xy {pillar_xy} with radius >= 0.85 m in {dyn_obs}",
            )

            # Verify A* detour sent a laterally displaced drive_to_pose waypoint around the pillar
            drive_cmds = [c for c in tcp_srv.commands[first_rev_idx:] if c.get("cmd") == "drive_to_pose"]  # type: ignore[attr-defined]
            self.assertTrue(
                any(abs(float(c["y"]) - (-5.0)) >= 0.8 for c in drive_cmds),
                f"Detour waypoints must steer laterally around pillar, got {drive_cmds}",
            )

            # Part B: Progress-based stuck detector (Kit stays in 'driving' with < 0.08 m progress while wedged)
            tcp_srv.commands.clear()  # type: ignore[attr-defined]
            tcp_srv.sim_state.update({"x": -13.3, "y": -5.0, "yaw_deg": 0.0, "vx": 0.0, "wz": 0.0, "goal": None, "drive_status": "idle"})  # type: ignore[attr-defined]
            sim._remembered_obstacles.clear()
            sim_stuck = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=tcp_srv.server_address[1],
                    camera_port=unused_cam_port,
                    timeout_s=1.0,
                    nav_poll_interval_s=0.015,
                    static_obstacle_wait_limit_s=5.0,  # force stuck detector (0.35 s) to fire first
                    stuck_window_s=0.35,
                    stuck_min_progress_m=0.08,
                    reverse_escape_duration_s=0.40,
                ),
                site_id="street_plaza",
            )
            self.assertTrue(sim_stuck.connect())
            nav_stuck = sim_stuck.navigate_to(-9.0, -5.0, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, timeout_s=10.0)
            self.assertEqual(nav_stuck.status, "blocked_rerouted")
            self.assertTrue(nav_stuck.rerouted)
            self.assertLess(nav_stuck.duration_s, 4.5, "Progress-based stuck detector must trigger fast escape")
            self.assertLessEqual(math.hypot(nav_stuck.final_pose.x - (-9.0), nav_stuck.final_pose.y - (-5.0)), 0.25)
        finally:
            tcp_srv.shutdown()
            tcp_srv.server_close()


class TestStage6CamerasWatchdogAndSlip(unittest.TestCase):
    def test_four_cameras_mock_sim_and_live_controller_http_server(self) -> None:
        import io
        import urllib.error
        import urllib.parse
        import urllib.request
        from PIL import Image

        from adapters.sim_cleaner import LOCKED_KIT_COMMANDS

        root = Path(__file__).resolve().parents[1]
        isaac_dir = root / "tools" / "isaac"
        if str(isaac_dir) not in sys.path:
            sys.path.insert(0, str(isaac_dir))
        from live_scene_controller import (
            LOCKED_COMMANDS,
            VALID_CAMERAS as KIT_VALID_CAMERAS,
            CleanerCameraHttpServer,
            LiveCleanerController,
        )
        from usd_env import import_pxr

        self.assertEqual(VALID_CAMERAS, ("front", "left", "right", "floor"))
        self.assertEqual(KIT_VALID_CAMERAS, ("front", "left", "right", "floor"))
        self.assertIn("set_active_camera", LOCKED_COMMANDS)
        self.assertIn("set_active_camera", LOCKED_KIT_COMMANDS)

        # Verify zero RenderProduct destruction or viewport pausing in live_scene_controller.py
        ctrl_src = (isaac_dir / "live_scene_controller.py").read_text(encoding="utf-8")
        self.assertNotIn("destroy.render_product", ctrl_src)
        self.assertNotIn("destroy_render_product", ctrl_src)

        # 1. MockCleanerAdapter: all 4 cameras selectable & synthesize pairwise distinguishable RGB frames
        mock_ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        self.assertEqual(mock_ad.get_active_camera(), "front")
        self.assertEqual(mock_ad.get_telemetry().active_camera, "front")
        with self.assertRaises(ValueError):
            mock_ad.set_active_camera("rear_invalid")
        with self.assertRaises(ValueError):
            mock_ad.capture_frame(camera_role="rear_invalid")

        mock_frames: dict[str, np.ndarray] = {}
        for cam in VALID_CAMERAS:
            self.assertEqual(mock_ad.set_active_camera(cam), cam)
            self.assertEqual(mock_ad.get_active_camera(), cam)
            self.assertEqual(mock_ad.get_telemetry().active_camera, cam)
            fr = mock_ad.capture_frame(camera_role=cam)
            self.assertEqual(fr.camera_role, cam)
            self.assertEqual(fr.image_rgb.shape, (720, 1280, 3))
            mock_frames[cam] = fr.image_rgb

        for i, c1 in enumerate(VALID_CAMERAS):
            for c2 in VALID_CAMERAS[i + 1 :]:
                diff = float(np.mean(np.abs(mock_frames[c1].astype(np.float32) - mock_frames[c2].astype(np.float32))))
                self.assertGreater(diff, 5.0, f"Mock cameras {c1!r} and {c2!r} must be visually distinct (diff={diff:.2f})")

        # 2. SimCleanerAdapter with mocked Kit TCP + 4-camera HTTP server
        cam_bgr_colors: dict[str, tuple[int, int, int]] = {
            "front": (30, 30, 230),   # RGB red
            "left": (30, 225, 30),    # RGB green
            "right": (30, 220, 225),  # RGB yellow
            "floor": (230, 40, 30),   # RGB blue
        }
        requested_http_cams: list[str] = []

        class _FourCamHttpHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/health":
                    body = json.dumps({"ok": True, "cameras": list(VALID_CAMERAS)}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path in ("/frame.jpg", "/latest.jpg"):
                    qs = urllib.parse.parse_qs(parsed.query)
                    cam_q = (qs.get("camera") or ["front"])[0]
                    requested_http_cams.append(cam_q)
                    bgr = cam_bgr_colors.get(cam_q)
                    if bgr is None:
                        self.send_response(400)
                        self.end_headers()
                        return
                    img = np.full((90, 160, 3), bgr, dtype=np.uint8)
                    ok, enc = cv2.imencode(".jpg", img)
                    data = enc.tobytes() if ok else b""
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()

        tcp_srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockKitHandler)
        tcp_srv.commands = []  # type: ignore[attr-defined]
        tcp_srv.sim_state = {"x": -15.0, "y": -6.0, "yaw_deg": 0.0, "vx": 0.0, "wz": 0.0, "goal": None, "drive_status": "idle"}  # type: ignore[attr-defined]
        http_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FourCamHttpHandler)
        t1 = threading.Thread(target=tcp_srv.serve_forever, daemon=True)
        t2 = threading.Thread(target=http_srv.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            sim = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=tcp_srv.server_address[1],
                    camera_port=http_srv.server_address[1],
                    timeout_s=1.0,
                )
            )
            self.assertTrue(sim.connect())
            with self.assertRaises(ValueError):
                sim.set_active_camera("top_invalid")
            with self.assertRaises(ValueError):
                sim.get_live_camera_jpeg("top_invalid")

            for cam, exp_rgb_dom in (("front", (220, 40, 40)), ("left", (40, 215, 40)), ("right", (215, 210, 40)), ("floor", (40, 45, 220))):
                self.assertEqual(sim.set_active_camera(cam), cam)
                self.assertEqual(sim.get_active_camera(), cam)
                self.assertEqual(sim.get_telemetry().active_camera, cam)
                jpeg = sim.get_live_camera_jpeg(cam)
                self.assertIsNotNone(jpeg)
                assert jpeg is not None
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
                fr = sim.capture_frame(camera_role=cam)
                self.assertEqual(fr.camera_role, cam)
                mean_rgb = fr.image_rgb.mean(axis=(0, 1))
                for ch_i in range(3):
                    self.assertAlmostEqual(float(mean_rgb[ch_i]), float(exp_rgb_dom[ch_i]), delta=28.0)

            cam_cmds = [c for c in tcp_srv.commands if c["cmd"] == "set_active_camera"]  # type: ignore[attr-defined]
            self.assertEqual([c["camera"] for c in cam_cmds], list(VALID_CAMERAS))
            for cam in VALID_CAMERAS:
                self.assertIn(cam, requested_http_cams)
        finally:
            tcp_srv.shutdown()
            tcp_srv.server_close()
            http_srv.shutdown()
            http_srv.server_close()

        # 3. Offline LiveCleanerController + CleanerCameraHttpServer for all 4 cameras
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        stage = Usd.Stage.Open(str(root / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=root)
        r_bad = ctrl.handle_command({"cmd": "set_active_camera", "camera": "invalid_cam"})
        self.assertFalse(r_bad["ok"])
        self.assertEqual(r_bad["cameras"], list(VALID_CAMERAS))

        for cam in VALID_CAMERAS:
            r_ok = ctrl.handle_command({"cmd": "set_active_camera", "camera": cam})
            self.assertTrue(r_ok["ok"])
            self.assertEqual(r_ok["active_camera"], cam)
            self.assertEqual(r_ok["cameras"], list(VALID_CAMERAS))
            st_cam = ctrl.handle_command({"cmd": "get_state"})
            self.assertEqual(st_cam["active_camera"], cam)

        # Verify _ensure_camera_prim creates missing LeftCamera (+90 deg) & RightCamera (-90 deg) on session layer
        min_stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(min_stage, "/World/Robot/PerceptionDeck")
        min_ctrl = LiveCleanerController(stage=min_stage, root=root)
        for cam, exp_yaw in (("left", 90.0), ("right", -90.0)):
            r_m = min_ctrl.handle_command({"cmd": "set_active_camera", "camera": cam})
            self.assertTrue(r_m["ok"])
            c_prim = min_stage.GetPrimAtPath(r_m["camera_prim"])
            self.assertTrue(c_prim and c_prim.IsValid())
            self.assertEqual(c_prim.GetTypeName(), "Camera")
            self.assertAlmostEqual(float(c_prim.GetAttribute("cleaner:yawDeg").Get()), exp_yaw, places=2)

        # CleanerCameraHttpServer serves all 4 slots + health + synthetic fallback + rejects invalid camera
        cam_srv = CleanerCameraHttpServer(host="127.0.0.1", port=0, fps=10.0)
        st_srv = cam_srv.start(attach_kit_stream=False)
        self.assertTrue(st_srv["ok"] and st_srv["running"])
        cport = int(st_srv["port"])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cport}/health", timeout=2.0) as resp:
                h = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(h["ok"])
                for cam in VALID_CAMERAS:
                    self.assertIn(cam, h["cameras"])

            with self.assertRaises(urllib.error.HTTPError) as err_400:
                urllib.request.urlopen(f"http://127.0.0.1:{cport}/frame.jpg?camera=bogus", timeout=2.0)
            self.assertEqual(err_400.exception.code, 400)

            palette = {
                "front": (220, 30, 30),
                "left": (30, 220, 40),
                "right": (225, 210, 30),
                "floor": (30, 50, 225),
            }
            for cam, col in palette.items():
                arr = np.full((120, 200, 3), col, dtype=np.uint8)
                self.assertTrue(cam_srv.update_frame(arr, camera=cam))

            for cam, col in palette.items():
                for ep in ("frame.jpg", "latest.jpg"):
                    with urllib.request.urlopen(f"http://127.0.0.1:{cport}/{ep}?camera={cam}", timeout=2.0) as resp:
                        self.assertEqual(resp.status, 200)
                        dec = np.asarray(Image.open(io.BytesIO(resp.read())).convert("RGB"))
                        self.assertEqual(dec.shape, (120, 200, 3))
                        mean_c = dec.mean(axis=(0, 1))
                        for idx_c in range(3):
                            self.assertAlmostEqual(float(mean_c[idx_c]), float(col[idx_c]), delta=25.0)
        finally:
            cam_srv.stop()

        # Synthetic fallback server serves distinct labeled JPEGs for all 4 cameras with zero RTX annotators
        fb_srv = CleanerCameraHttpServer(host="127.0.0.1", port=0, fps=10.0, synthetic_fallback=True)
        fb_st = fb_srv.start(attach_kit_stream=False)
        fb_port = int(fb_st["port"])
        try:
            synth_imgs: dict[str, np.ndarray] = {}
            for cam in VALID_CAMERAS:
                with urllib.request.urlopen(f"http://127.0.0.1:{fb_port}/frame.jpg?camera={cam}", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    synth_imgs[cam] = np.asarray(Image.open(io.BytesIO(resp.read())).convert("RGB"))
            for i, c1 in enumerate(VALID_CAMERAS):
                for c2 in VALID_CAMERAS[i + 1 :]:
                    d = float(np.mean(np.abs(synth_imgs[c1].astype(np.float32) - synth_imgs[c2].astype(np.float32))))
                    self.assertGreater(d, 5.0)
        finally:
            fb_srv.stop()

    def test_hardware_safety_watchdog_500ms_trip_and_recovery(self) -> None:
        root = Path(__file__).resolve().parents[1]
        isaac_dir = root / "tools" / "isaac"
        if str(isaac_dir) not in sys.path:
            sys.path.insert(0, str(isaac_dir))
        from live_scene_controller import LiveCleanerController
        from usd_env import import_pxr

        # 1. MockCleanerAdapter: no false alarm at rest; trips at >= 500 ms; recovers on stop / clear_safe_stop / set_velocity / feed_watchdog
        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0, watchdog_timeout_s=0.5)
        t_rest = ad.get_telemetry()
        self.assertTrue(t_rest.watchdog_ok)
        self.assertEqual(t_rest.watchdog_age_ms, 0.0)
        self.assertTrue(ad.check_watchdog(now_monotonic=time.monotonic() + 30.0))
        self.assertTrue(ad.get_telemetry().watchdog_ok)
        self.assertEqual(ad.get_telemetry().watchdog_age_ms, 0.0)

        ad.set_cleaning_mode(CleaningMode.SNOW_BLOWER, chute_angle_deg=35.0)
        self.assertTrue(ad.set_velocity(0.65, 0.0, 0.0, duration_s=2.0))
        t_feed = ad._watchdog_last_feed_mono
        assert t_feed is not None
        self.assertTrue(ad.check_watchdog(now_monotonic=t_feed + 0.20))
        tel_ok = ad.get_telemetry()
        self.assertTrue(tel_ok.watchdog_ok)
        self.assertTrue(tel_ok.modules.attachment_interlock_ok)
        self.assertTrue(tel_ok.auger_active)
        self.assertTrue(tel_ok.plow_down)

        # Trip after > 500 ms silence
        self.assertFalse(ad.check_watchdog(now_monotonic=t_feed + 0.62))
        tel_trip = ad.get_telemetry()
        self.assertFalse(tel_trip.watchdog_ok)
        self.assertGreaterEqual(tel_trip.watchdog_age_ms, 500.0)
        self.assertEqual(tel_trip.vx, 0.0)
        self.assertEqual(tel_trip.vy, 0.0)
        self.assertEqual(tel_trip.wz, 0.0)
        self.assertFalse(tel_trip.modules.attachment_interlock_ok)
        self.assertFalse(tel_trip.modules.attachment_active)
        self.assertFalse(tel_trip.auger_active)
        self.assertFalse(tel_trip.plow_down)
        self.assertFalse(tel_trip.brushes_active)

        # Recover via explicit stop()
        ad.stop()
        self.assertTrue(ad.get_telemetry().watchdog_ok)
        self.assertEqual(ad.get_telemetry().watchdog_age_ms, 0.0)

        # Trip again -> recover via clear_safe_stop()
        ad.set_velocity(0.5, 0.0, 0.0, duration_s=2.0)
        self.assertFalse(ad.check_watchdog(now_monotonic=(ad._watchdog_last_feed_mono or time.monotonic()) + 0.55))
        self.assertFalse(ad.watchdog_ok)
        ad.clear_safe_stop()
        self.assertTrue(ad.get_telemetry().watchdog_ok)

        # Trip again -> recover via fresh valid set_velocity(...) and feed_watchdog()
        ad.set_velocity(0.5, 0.0, 0.0, duration_s=2.0)
        self.assertFalse(ad.check_watchdog(now_monotonic=(ad._watchdog_last_feed_mono or time.monotonic()) + 0.55))
        self.assertTrue(ad.set_velocity(0.45, 0.0, 0.0, duration_s=2.0))
        tel_rec = ad.get_telemetry()
        self.assertTrue(tel_rec.watchdog_ok)
        self.assertTrue(tel_rec.modules.attachment_interlock_ok)
        self.assertTrue(tel_rec.auger_active)
        self.assertFalse(ad.check_watchdog(now_monotonic=(ad._watchdog_last_feed_mono or time.monotonic()) + 0.55))
        ad.feed_watchdog()
        self.assertTrue(ad.get_telemetry().watchdog_ok)

        # 2. SimCleanerAdapter connected to mock Kit TCP
        tcp_srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockKitHandler)
        tcp_srv.commands = []  # type: ignore[attr-defined]
        tcp_srv.sim_state = {"x": -15.0, "y": -6.0, "yaw_deg": 0.0, "vx": 0.0, "wz": 0.0, "goal": None, "drive_status": "idle"}  # type: ignore[attr-defined]
        t_tcp = threading.Thread(target=tcp_srv.serve_forever, daemon=True)
        t_tcp.start()
        try:
            sim = SimCleanerAdapter(
                SimCleanerConfig(host="127.0.0.1", kit_port=tcp_srv.server_address[1], timeout_s=1.0, watchdog_timeout_s=0.5)
            )
            self.assertTrue(sim.connect())
            self.assertTrue(sim.get_telemetry().watchdog_ok)
            self.assertEqual(sim.get_telemetry().watchdog_age_ms, 0.0)

            sim.set_cleaning_mode(CleaningMode.SNOW_BLOWER)
            self.assertTrue(sim.set_velocity(0.7, 0.0, 0.0))
            self.assertTrue(sim.get_telemetry().modules.attachment_interlock_ok)
            t_s = sim._watchdog_last_feed_mono
            assert t_s is not None
            tcp_srv.commands.clear()  # type: ignore[attr-defined]
            self.assertFalse(sim.check_watchdog(now_monotonic=t_s + 0.65))
            tel_st = sim.get_telemetry()
            self.assertFalse(tel_st.watchdog_ok)
            self.assertGreaterEqual(tel_st.watchdog_age_ms, 500.0)
            self.assertEqual(tel_st.vx, 0.0)
            self.assertEqual(tel_st.wz, 0.0)
            self.assertFalse(tel_st.modules.attachment_interlock_ok)
            self.assertFalse(tel_st.auger_active)
            vel_cmds = [c for c in tcp_srv.commands if c["cmd"] == "set_robot_velocity"]  # type: ignore[attr-defined]
            self.assertTrue(vel_cmds and vel_cmds[-1]["vx"] == 0.0 and vel_cmds[-1]["wz"] == 0.0)
            deck_cmds = [c for c in tcp_srv.commands if c["cmd"] == "set_cleaning_deck"]  # type: ignore[attr-defined]
            self.assertTrue(deck_cmds and deck_cmds[-1]["active"] is False)

            sim.stop()
            self.assertTrue(sim.get_telemetry().watchdog_ok)
        finally:
            tcp_srv.shutdown()
            tcp_srv.server_close()

        # 3. Offline LiveCleanerController watchdog
        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(root / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=root, watchdog_timeout_s=0.5)
        st0 = ctrl.handle_command({"cmd": "get_state"})
        self.assertTrue(st0["watchdog_ok"])
        self.assertEqual(st0["watchdog_age_ms"], 0.0)

        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True})
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.9, "wz": 0.0})
        st_mov = ctrl.handle_command({"cmd": "get_state"})
        self.assertTrue(st_mov["watchdog_ok"])
        self.assertTrue(st_mov["modules"]["attachment_interlock_ok"])
        self.assertTrue(st_mov["attachment_active"])

        t_k = ctrl._watchdog_last_feed_mono
        assert t_k is not None
        self.assertFalse(ctrl.check_watchdog(now_monotonic=t_k + 0.58, stage=stage))
        st_trip = ctrl.handle_command({"cmd": "get_state"})
        self.assertFalse(st_trip["watchdog_ok"])
        self.assertGreaterEqual(st_trip["watchdog_age_ms"], 500.0)
        self.assertEqual(st_trip["vx"], 0.0)
        self.assertEqual(st_trip["wz"], 0.0)
        self.assertFalse(st_trip["attachment_active"])
        self.assertFalse(st_trip["modules"]["attachment_interlock_ok"])
        self.assertEqual(st_trip["drive_status"], "watchdog_stop")

        # Recovery on fresh set_robot_velocity
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.6, "wz": 0.0})
        st_rec = ctrl.handle_command({"cmd": "get_state"})
        self.assertTrue(st_rec["watchdog_ok"])
        self.assertTrue(st_rec["modules"]["attachment_interlock_ok"])

    def test_4wd_wheel_slip_model_across_surfaces_mock_sim_and_kit(self) -> None:
        root = Path(__file__).resolve().parents[1]
        isaac_dir = root / "tools" / "isaac"
        if str(isaac_dir) not in sys.path:
            sys.path.insert(0, str(isaac_dir))
        from live_scene_controller import LiveCleanerController
        from usd_env import import_pxr

        # 1. MockCleanerAdapter: stationary -> indoor -> dry snow -> wet_snow -> deep_snow_bite -> ice_patch
        ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
        self.assertEqual(ad.get_telemetry().wheel_slip_pct, 0.0)

        # Indoor campus_hall low slip (~1-3%)
        ad.set_site("campus_hall")
        ad.set_velocity(0.6, 0.0, 0.0, duration_s=2.0)
        slip_indoor = ad.get_telemetry().wheel_slip_pct
        self.assertGreaterEqual(slip_indoor, 1.0)
        self.assertLessEqual(slip_indoor, 3.5)

        # Outdoor street_plaza clear / dry snow (~2-7%)
        ad.set_site("street_plaza")
        ad.set_velocity(0.6, 0.0, 0.0, duration_s=2.0)
        slip_dry = ad.get_telemetry().wheel_slip_pct
        self.assertGreaterEqual(slip_dry, 2.0)
        self.assertLessEqual(slip_dry, 7.0)

        # wet_snow target (~14-24%)
        ad.stop()
        ad.inject_fault("spawn_target", {"id": "slip_wet", "kind": "wet_snow", "x": ad._pose.x, "y": ad._pose.y, "radius_m": 1.2})
        ad.set_velocity(0.6, 0.0, 0.0, duration_s=2.0)
        slip_wet = ad.get_telemetry().wheel_slip_pct
        self.assertGreaterEqual(slip_wet, 14.0)
        self.assertLessEqual(slip_wet, 24.0)

        # deep_snow_bite (~20-34%)
        ad.stop()
        ad.spawn_deep_snow(kind="drift", x=ad._pose.x, y=ad._pose.y, depth_m=0.50, radius_m=1.4, hazard_id="slip_drift")
        ad.set_velocity(0.6, 0.0, 0.0, duration_s=2.0)
        slip_bite = ad.get_telemetry().wheel_slip_pct
        self.assertGreaterEqual(slip_bite, 20.0)
        self.assertLessEqual(slip_bite, 34.0)

        # ice_patch (~28-45%, strictly clamped <= 45.0)
        ad.stop()
        ad.inject_fault("spawn_target", {"id": "slip_ice", "kind": "ice_patch", "x": ad._pose.x, "y": ad._pose.y, "radius_m": 1.4})
        ad.set_velocity(0.6, 0.0, 0.0, duration_s=2.0)
        slip_ice = ad.get_telemetry().wheel_slip_pct
        self.assertGreaterEqual(slip_ice, 28.0)
        self.assertLessEqual(slip_ice, 45.0)

        # Strict monotonic progression & hard 45% ceiling at max speed + turn
        self.assertLess(0.0, slip_indoor)
        self.assertLess(slip_indoor, slip_dry)
        self.assertLess(slip_dry, slip_wet)
        self.assertLess(slip_wet, slip_bite)
        self.assertLess(slip_bite, slip_ice)
        ad.set_velocity(1.85, 0.0, 2.20, duration_s=2.0)
        self.assertLessEqual(ad.get_telemetry().wheel_slip_pct, 45.0)
        ad.stop()
        self.assertEqual(ad.get_telemetry().wheel_slip_pct, 0.0)

        # 2. SimCleanerAdapter offline wheel slip parity
        sim = SimCleanerAdapter(site_id="street_plaza")
        self.assertEqual(sim.get_telemetry().wheel_slip_pct, 0.0)
        sim.set_velocity(0.7, 0.0, 0.0)
        s_dry = sim.get_telemetry().wheel_slip_pct
        self.assertTrue(2.0 <= s_dry <= 7.0)
        sim.spawn_target("s_wet", "wet_snow", sim._pose.x, sim._pose.y, 1.2)
        s_wet = sim.get_telemetry().wheel_slip_pct
        self.assertTrue(14.0 <= s_wet <= 24.0)
        sim.spawn_deep_snow(kind="drift", x=sim._pose.x, y=sim._pose.y, depth_m=0.50, radius_m=1.4, hazard_id="s_drift")
        s_bite = sim.get_telemetry().wheel_slip_pct
        self.assertTrue(20.0 <= s_bite <= 34.0)
        sim.spawn_target("s_ice", "ice_patch", sim._pose.x, sim._pose.y, 1.4)
        s_ice = sim.get_telemetry().wheel_slip_pct
        self.assertTrue(28.0 <= s_ice <= 45.0)
        sim.stop()
        self.assertEqual(sim.get_telemetry().wheel_slip_pct, 0.0)

        # 3. LiveCleanerController get_state wheel_slip_pct parity
        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(root / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=root)
        self.assertEqual(ctrl.handle_command({"cmd": "get_state"})["wheel_slip_pct"], 0.0)
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.8, "wz": 0.0})
        k_dry = float(ctrl.handle_command({"cmd": "get_state"})["wheel_slip_pct"])
        self.assertTrue(2.0 <= k_dry <= 7.0)
        ctrl.handle_command({"cmd": "spawn_target", "target_id": "k_ice", "kind": "ice_patch", "x": ctrl.pose[0], "y": ctrl.pose[1], "radius_m": 1.3})
        k_ice = float(ctrl.handle_command({"cmd": "get_state"})["wheel_slip_pct"])
        self.assertTrue(28.0 <= k_ice <= 45.0)
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.0, "wz": 0.0})
        self.assertEqual(ctrl.handle_command({"cmd": "get_state"})["wheel_slip_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
