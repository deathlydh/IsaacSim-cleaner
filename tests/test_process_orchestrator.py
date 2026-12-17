"""Unit & integration tests for ProcessOrchestrator, SystemManager auto-pickup, and MissionBlackbox.

ZERO real OS processes are ever spawned: all tests inject mock spawners/stoppers/probes
and enforce allow_real_spawn=False / CLEANBOT_DISABLE_REAL_SPAWN=1.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import socketserver
import tempfile
import threading
import time
import unittest
from unittest import mock

from adapters.mock_cleaner import MockCleanerAdapter
from adapters.sim_cleaner import SimCleanerAdapter, SimCleanerConfig
from backend.blackbox import MissionBlackbox, SAFETY_EVENT_KINDS
from backend.database import DataService
from backend.process_orchestrator import (
    DEFAULT_LOG_CAPACITY,
    ProcessOrchestrator,
    VALID_SERVICES,
    build_service_command,
    windows_path_to_wsl,
)
from backend.seed import seed_database_if_empty
from backend.system_manager import SystemManager
from mission.manager import MissionManager
from mission.outbox import PersistentOutbox


class _FakeProcess:
    """Deterministic in-memory stand-in for subprocess.Popen."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9


class _ReuseMockKitServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestProcessOrchestrator(unittest.TestCase):
    def test_windows_path_to_wsl_and_service_commands(self) -> None:
        self.assertEqual(windows_path_to_wsl(r"D:\IsaacSim-cleaner"), "/mnt/d/IsaacSim-cleaner")
        self.assertEqual(windows_path_to_wsl("C:/Users/Admin/work/repo/"), "/mnt/c/Users/Admin/work/repo")
        self.assertEqual(windows_path_to_wsl("/mnt/d/IsaacSim-cleaner"), "/mnt/d/IsaacSim-cleaner")

        repo = Path(r"D:\IsaacSim-cleaner")
        cmd_isaac = build_service_command("isaac_sim", repo)
        self.assertIn("start_cleaner_3d.bat", " ".join(cmd_isaac))

        cmd_nav2 = build_service_command("wsl_nav2", repo)
        self.assertEqual(cmd_nav2[:4], ["wsl", "-d", "Ubuntu-22.04", "--"])
        self.assertIn("/mnt/d/IsaacSim-cleaner", cmd_nav2[-1])
        self.assertIn("bash tools/ros/cleanbot_nav2.sh all", cmd_nav2[-1])

        cmd_rviz = build_service_command("rviz2", repo)
        self.assertEqual(cmd_rviz[:4], ["wsl", "-d", "Ubuntu-22.04", "--"])
        self.assertIn("ROS_DOMAIN_ID=47", cmd_rviz[-1])
        self.assertIn("rviz2", cmd_rviz[-1])

        with self.assertRaises(ValueError):
            build_service_command("unknown_svc", repo)

    def test_refuses_real_spawn_when_disabled_and_never_calls_popen(self) -> None:
        orch = ProcessOrchestrator(
            allow_real_spawn=False,
            health_probes={svc: (lambda: False) for svc in VALID_SERVICES},
        )
        with mock.patch("backend.process_orchestrator.subprocess.Popen") as m_popen:
            for svc in VALID_SERVICES:
                res = orch.start_service(svc)
                self.assertFalse(res["ok"])
                self.assertIn("allow_real_spawn=False", res["message"])
                self.assertFalse(res["service"]["running"])
                self.assertIsNone(res["service"]["pid"])
                self.assertEqual(res["service"]["state"], "error")
            m_popen.assert_not_called()

        # CLEANBOT_DISABLE_REAL_SPAWN=1 overrides allow_real_spawn=True
        with mock.patch.dict(os.environ, {"CLEANBOT_DISABLE_REAL_SPAWN": "1"}):
            orch_env = ProcessOrchestrator(
                allow_real_spawn=True,
                health_probes={svc: (lambda: False) for svc in VALID_SERVICES},
            )
            self.assertFalse(orch_env.allow_real_spawn)
            with mock.patch("backend.process_orchestrator.subprocess.Popen") as m_popen2:
                res_env = orch_env.start_service("isaac_sim")
                self.assertFalse(res_env["ok"])
                m_popen2.assert_not_called()

    def test_mock_spawner_lifecycle_status_schema_and_ring_buffer_logs(self) -> None:
        spawned_calls: list[tuple[str, list[str]]] = []
        stopped_calls: list[tuple[str, int]] = []
        procs: dict[str, _FakeProcess] = {}
        health_flags = {"isaac_sim": False, "wsl_nav2": False}
        next_pid = {"val": 5000}

        def fake_spawner(service: str, cmd: list[str], _cwd: Path) -> _FakeProcess:
            next_pid["val"] += 1
            p = _FakeProcess(next_pid["val"])
            procs[service] = p
            spawned_calls.append((service, list(cmd)))
            return p

        def fake_stopper(service: str, proc: _FakeProcess) -> None:
            proc.terminate()
            stopped_calls.append((service, proc.pid))

        orch = ProcessOrchestrator(
            spawner=fake_spawner,
            stopper=fake_stopper,
            health_probes={
                "isaac_sim": lambda: health_flags["isaac_sim"],
                "wsl_nav2": lambda: health_flags["wsl_nav2"],
            },
            allow_real_spawn=False,
        )

        # 1. Initial stopped state & exact JSON schema
        st0 = orch.get_services_status()
        self.assertTrue(st0["ok"])
        self.assertEqual(set(st0["services"].keys()), set(VALID_SERVICES))
        self.assertEqual(st0["auto_attach"], {"isaac_active": False, "nav2_active": False})
        for svc_name, expected_ports in (
            ("isaac_sim", [8227, 8765]),
            ("wsl_nav2", [19610, 19611]),
            ("rviz2", []),
        ):
            item = st0["services"][svc_name]
            for key in (
                "name",
                "label",
                "state",
                "running",
                "healthy",
                "pid",
                "managed_by_orchestrator",
                "ports",
                "message",
                "started_at",
                "logs",
            ):
                self.assertIn(key, item)
            self.assertEqual(item["ports"], expected_ports)
            self.assertEqual(item["state"], "stopped")
            self.assertFalse(item["running"])
            self.assertFalse(item["healthy"])
            self.assertIsNone(item["pid"])

        # 2. Start all 3 services: isaac_sim & wsl_nav2 enter "starting", rviz2 enters "running"
        r_is = orch.start_service("isaac_sim")
        self.assertTrue(r_is["ok"])
        self.assertEqual(r_is["service"]["state"], "starting")
        self.assertTrue(r_is["service"]["running"])
        self.assertFalse(r_is["service"]["healthy"])
        self.assertTrue(r_is["service"]["managed_by_orchestrator"])
        self.assertEqual(r_is["service"]["pid"], 5001)
        self.assertIsNotNone(r_is["service"]["started_at"])

        r_n2 = orch.start_service("wsl_nav2")
        self.assertTrue(r_n2["ok"])
        self.assertEqual(r_n2["service"]["state"], "starting")

        r_rv = orch.start_service("rviz2")
        self.assertTrue(r_rv["ok"])
        self.assertEqual(r_rv["service"]["state"], "running")
        self.assertTrue(r_rv["service"]["healthy"])

        # Duplicate start is a clean no-op
        r_dup = orch.start_service("isaac_sim")
        self.assertTrue(r_dup["ok"])
        self.assertTrue(r_dup["already_running"])
        self.assertEqual(len(spawned_calls), 3)

        # 3. Flip health probes online -> state becomes "running"
        health_flags["isaac_sim"] = True
        health_flags["wsl_nav2"] = True
        st_up = orch.get_services_status()
        self.assertEqual(st_up["services"]["isaac_sim"]["state"], "running")
        self.assertTrue(st_up["services"]["isaac_sim"]["healthy"])
        self.assertEqual(st_up["services"]["wsl_nav2"]["state"], "running")
        self.assertTrue(st_up["services"]["wsl_nav2"]["healthy"])

        # 4. Stop services cleanly
        health_flags["isaac_sim"] = False
        r_stop_is = orch.stop_service("isaac_sim")
        self.assertTrue(r_stop_is["ok"])
        self.assertTrue(r_stop_is["stopped"])
        self.assertEqual(r_stop_is["service"]["state"], "stopped")
        self.assertIsNone(r_stop_is["service"]["pid"])
        self.assertFalse(r_stop_is["service"]["managed_by_orchestrator"])

        # shutdown(stop_managed=False) leaves remaining running processes alone
        orch.shutdown(stop_managed=False)
        self.assertFalse(procs["rviz2"].terminated)

        # shutdown(stop_managed=True) stops remaining managed processes
        health_flags["wsl_nav2"] = False
        orch.shutdown(stop_managed=True)
        self.assertTrue(procs["wsl_nav2"].terminated)
        self.assertTrue(procs["rviz2"].terminated)
        self.assertEqual(len(stopped_calls), 3)

        # 5. Ring buffer strictly caps global & per-service logs at maxlen=50
        for _ in range(70):
            orch.stop_service("rviz2")
        st_logs = orch.get_services_status()
        self.assertLessEqual(len(st_logs["logs"]), DEFAULT_LOG_CAPACITY)
        self.assertEqual(len(st_logs["logs"]), DEFAULT_LOG_CAPACITY)
        self.assertLessEqual(len(st_logs["services"]["rviz2"]["logs"]), DEFAULT_LOG_CAPACITY)
        self.assertEqual(len(st_logs["services"]["rviz2"]["logs"]), DEFAULT_LOG_CAPACITY)

        # Invalid service raises ValueError
        with self.assertRaises(ValueError):
            orch.start_service("bogus_service")


class TestSystemManagerAutoPickup(unittest.TestCase):
    def test_start_service_isaac_and_nav2_trigger_automatic_pickup(self) -> None:
        kit_port = _pick_free_port()
        unused_cam_port = _pick_free_port()
        nav2_ready = {"ok": False}

        class _MockKitHandler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    raw = self.rfile.readline(65536)
                    if not raw:
                        break
                    req = json.loads(raw.decode("utf-8", errors="replace"))
                    cmd = req.get("cmd")
                    if cmd == "ping":
                        resp = {"ok": True, "cmd": "ping", "pong": True}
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

        srv: _ReuseMockKitServer | None = None
        srv_thread: threading.Thread | None = None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = DataService(db_path=root / "auto.db", media_dir=root / "media")
            seed_database_if_empty(db, include_historical=False)
            mock_ad = MockCleanerAdapter(site_id="street_plaza", step_sleep_s=0.0)
            sim_ad = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=kit_port,
                    camera_port=unused_cam_port,
                    timeout_s=0.35,
                    camera_timeout_s=0.15,
                ),
                site_id="street_plaza",
            )
            mm = MissionManager(
                data_service=db,
                adapter=mock_ad,
                outbox=PersistentOutbox(root / "outbox.jsonl"),
            )

            next_pid = {"val": 9000}

            def mock_spawner(_svc: str, _cmd: list[str], _cwd: Path) -> _FakeProcess:
                next_pid["val"] += 1
                return _FakeProcess(next_pid["val"])

            orch = ProcessOrchestrator(
                spawner=mock_spawner,
                health_probes={"wsl_nav2": lambda: nav2_ready["ok"]},
                allow_real_spawn=False,
            )
            sys_mgr = SystemManager(
                db=db,
                mission_manager=mm,
                mock_adapter=mock_ad,
                sim_adapter=sim_ad,
                auto_isaac=False,
                auto_monitor_interval_s=0.08,
                probe_timeout_s=0.2,
                initial_nav_engine="python_a_star",
                process_orchestrator=orch,
            )
            try:
                # Operator previously pinned mock mode manually
                sys_mgr.set_mode("mock", manual=True)
                self.assertTrue(sys_mgr.get_status()["user_pinned_mock"])
                self.assertEqual(sys_mgr.get_status()["nav_engine"], "python_a_star")

                # 1. Start isaac_sim via orchestrator -> clears pin, starts background watcher
                r_start_is = sys_mgr.start_service("isaac_sim")
                self.assertTrue(r_start_is["ok"])
                st_wait = sys_mgr.get_status()
                self.assertFalse(st_wait["user_pinned_mock"])
                self.assertTrue(st_wait["isaac_starting"])
                self.assertTrue(st_wait["auto_isaac_watching"])

                # Bring mock :8227 online -> auto-pickup switches mock -> isaac
                srv = _ReuseMockKitServer(("127.0.0.1", kit_port), _MockKitHandler)
                srv_thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                srv_thread.start()

                deadline = time.monotonic() + 3.5
                while time.monotonic() < deadline:
                    if sys_mgr.get_status()["active_mode"] == "isaac":
                        break
                    time.sleep(0.05)

                st_is = sys_mgr.get_status()
                self.assertEqual(st_is["active_mode"], "isaac")
                self.assertTrue(st_is["isaac_connected"])
                self.assertTrue(st_is["isaac_auto_switched"])
                self.assertTrue(sys_mgr.get_services_status()["auto_attach"]["isaac_active"])

                # 2. Start wsl_nav2 -> flips python_a_star -> ros2_nav2 once probe becomes ready
                r_start_n2 = sys_mgr.start_service("wsl_nav2")
                self.assertTrue(r_start_n2["ok"])
                self.assertEqual(sys_mgr.get_status()["nav_engine"], "python_a_star")
                self.assertFalse(sys_mgr.get_status()["nav2_wsl_connected"])

                nav2_ready["ok"] = True
                deadline2 = time.monotonic() + 3.5
                while time.monotonic() < deadline2:
                    cur_st = sys_mgr.get_status()
                    if cur_st["nav_engine"] == "ros2_nav2" and cur_st["nav2_wsl_connected"]:
                        break
                    time.sleep(0.05)

                st_n2 = sys_mgr.get_status()
                self.assertEqual(st_n2["nav_engine"], "ros2_nav2")
                self.assertTrue(st_n2["nav2_wsl_connected"])
                self.assertFalse(st_n2["nav_fallback_active"])
                self.assertTrue(st_n2["nav2_auto_switched"])
                self.assertTrue(sys_mgr.get_services_status()["auto_attach"]["nav2_active"])

                # Verify NAV2_AUTO_CONNECTED event recorded in DB
                ev_codes = [e["code"] for e in db.list_events(limit=50)]
                self.assertIn("ISAAC_AUTO_CONNECTED", ev_codes)
                self.assertIn("NAV2_AUTO_CONNECTED", ev_codes)
            finally:
                sys_mgr.shutdown()
                db.close()
                if srv is not None:
                    srv.shutdown()
                    srv.server_close()
                if srv_thread is not None and srv_thread.is_alive():
                    srv_thread.join(timeout=1.5)


class TestMissionBlackbox(unittest.TestCase):
    def _sample_payload(self, **robot_overrides: object) -> dict[str, object]:
        robot: dict[str, object] = {
            "pose": {"x": -10.5, "y": -4.2, "yaw_deg": 15.0},
            "vx": 0.9,
            "wz": 0.1,
            "cleaning_mode": "snow_blower",
            "auger_load_pct": 54.0,
            "wheel_slip_pct": 8.5,
            "watchdog_ok": True,
            "watchdog_age_ms": 24.0,
            "active_camera": "front",
            "deep_snow_mode": "normal",
            "crowd_count": 0,
            "chute_safety_override": False,
            "chute_angle_deg": 45.0,
            "estop_active": False,
            "modules": {
                "drive_base_moving": True,
                "attachment_interlock_ok": True,
                "attachment_active": True,
            },
        }
        robot.update(robot_overrides)
        return {
            "ts": "2026-12-17T08:55:00.000Z",
            "mission_id": 7,
            "robot": robot,
            "resources": {"battery_pct": 88.5},
            "coverage": {"coverage_pct": 33.4},
        }

    def test_blackbox_5hz_telemetry_safety_events_dedupe_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bb = MissionBlackbox(blackbox_dir=Path(tmp) / "blackbox", sample_interval_s=0.2)

            # Empty summary before mission starts
            empty = bb.get_summary(7)
            self.assertTrue(empty["ok"])
            self.assertFalse(empty["exists"])
            self.assertEqual(empty["total_frames"], 0)
            self.assertEqual(empty["download_url"], "/api/v1/missions/7/blackbox.jsonl")

            # 5 Hz throttling: t=1.00 writes, t=1.05 throttled, t=1.21 writes
            f1 = bb.record_telemetry(7, self._sample_payload(), now_monotonic=1.00)
            self.assertIsNotNone(f1)
            assert f1 is not None
            self.assertEqual(f1["type"], "telemetry")
            for key in (
                "ts",
                "mission_id",
                "pose",
                "vx",
                "wz",
                "cleaning_mode",
                "auger_load_pct",
                "wheel_slip_pct",
                "watchdog_ok",
                "watchdog_age_ms",
                "active_camera",
                "deep_snow_mode",
                "crowd_count",
                "chute_safety_override",
                "estop_active",
                "battery_pct",
                "coverage_pct",
                "modules",
            ):
                self.assertIn(key, f1)

            f_skip = bb.record_telemetry(7, self._sample_payload(), now_monotonic=1.05)
            self.assertIsNone(f_skip)

            f2 = bb.record_telemetry(7, self._sample_payload(active_camera="left", wheel_slip_pct=21.5), now_monotonic=1.21)
            self.assertIsNotNone(f2)
            assert f2 is not None
            self.assertEqual(f2["active_camera"], "left")
            self.assertAlmostEqual(f2["wheel_slip_pct"], 21.5, places=1)

            # Trigger all 5 safety events via telemetry transitions (must not duplicate on repeated ticks!)
            hazard_payload = self._sample_payload(
                estop_active=True,
                watchdog_ok=False,
                watchdog_age_ms=610.0,
                chute_safety_override=True,
                deep_snow_mode="deep_snow_wall",
                crowd_count=4,
            )
            bb.record_telemetry(7, hazard_payload, now_monotonic=1.25)  # throttled telemetry, immediate safety events!
            bb.record_telemetry(7, hazard_payload, now_monotonic=1.45)  # latched -> must NOT duplicate safety events!

            # DB listener dedupe check: OPERATOR_ESTOP while already latched must NOT duplicate
            dup_evt = bb.on_system_event({
                "code": "OPERATOR_ESTOP",
                "mission_id": 7,
                "severity": "critical",
                "message": "Duplicate E-STOP",
            })
            self.assertIsNone(dup_evt)

            # Clear E-STOP via DB event, then re-trigger -> records a second estop event!
            bb.on_system_event({"code": "ESTOP_CLEARED", "mission_id": 7})
            second_estop = bb.on_system_event({
                "code": "OPERATOR_ESTOP",
                "mission_id": 7,
                "severity": "critical",
                "message": "Second E-STOP",
            })
            self.assertIsNotNone(second_estop)
            assert second_estop is not None
            self.assertEqual(second_estop["event_kind"], "estop")

            # Verify NDJSON file format & UTF-8 without BOM
            file_path = bb.get_file_path(7)
            self.assertTrue(file_path.is_file())
            raw_bytes = file_path.read_bytes()
            self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), "blackbox .jsonl must be UTF-8 without BOM")
            lines = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), bb.get_frame_count(7))

            # Verify get_summary exact contract
            summary = bb.get_summary(7, recent_limit=5)
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["exists"])
            self.assertEqual(summary["mission_id"], 7)
            self.assertEqual(summary["file_name"], "mission_7.jsonl")
            self.assertEqual(summary["telemetry_frames"], 3)
            self.assertEqual(summary["safety_events_count"], 6)
            self.assertEqual(summary["total_frames"], 9)
            self.assertEqual(summary["safety_event_counts"]["estop"], 2)
            for kind in ("watchdog", "chute_safety_override", "deep_snow_wall", "crowd"):
                self.assertEqual(summary["safety_event_counts"][kind], 1)
            self.assertEqual(set(summary["safety_event_counts"].keys()), set(SAFETY_EVENT_KINDS))
            self.assertGreater(summary["size_bytes"], 100)
            self.assertEqual(len(summary["recent_frames"]), 5)


if __name__ == "__main__":
    unittest.main()
