"""Unit tests for CleanBot S1 Stage 5 ROS 2 Humble / Nav2 / SLAM / URDF / Bridge stack."""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
import types
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import yaml

from adapters.base import AttachmentType, CleaningMode, RobotPose
from adapters.real_cleaner import RealCleanerAdapter
from adapters.ros2_nav2_bridge import (
    CLEANBOT_ROS_DOMAIN_BRIDGE,
    CLEANBOT_ROS_DOMAIN_NAV2,
    Ros2Nav2Bridge,
    Ros2Nav2BridgeConfig,
)
import launcher


REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_JSON_PATH = REPO_ROOT / "robots" / "cleanbot_s1.json"
URDF_PATH = REPO_ROOT / "robots" / "cleanbot_s1.urdf"
ROS_DIR = REPO_ROOT / "tools" / "ros"


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_xyz(raw: str | None) -> tuple[float, float, float]:
    parts = [float(v) for v in (raw or "0 0 0").split()]
    return (parts[0], parts[1], parts[2])


class _MockRosPublisher:
    def __init__(self, msg_type: Any, topic: str, qos: int) -> None:
        self.msg_type = msg_type
        self.topic = topic
        self.qos = qos
        self.messages: list[Any] = []

    def publish(self, msg: Any) -> None:
        self.messages.append(msg)


class _MockRosSubscription:
    def __init__(self, msg_type: Any, topic: str, callback: Any, qos: int) -> None:
        self.msg_type = msg_type
        self.topic = topic
        self.callback = callback
        self.qos = qos


class _MockRclpyNode:
    def __init__(self, name: str = "mock_cleanbot_node") -> None:
        self.name = name
        self.publishers: dict[str, _MockRosPublisher] = {}
        self.subscriptions: dict[str, _MockRosSubscription] = {}
        self.destroyed = False

    def create_publisher(self, msg_type: Any, topic: str, qos: int) -> _MockRosPublisher:
        pub = _MockRosPublisher(msg_type, topic, qos)
        self.publishers[topic] = pub
        return pub

    def create_subscription(self, msg_type: Any, topic: str, callback: Any, qos: int) -> _MockRosSubscription:
        sub = _MockRosSubscription(msg_type, topic, callback, qos)
        self.subscriptions[topic] = sub
        return sub

    def destroy_node(self) -> None:
        self.destroyed = True


class _LoopbackMockRelay:
    """In-process UDP mock mimicking tools/ros/wsl_cleanbot_relay.py on an ephemeral port."""

    def __init__(
        self,
        *,
        cmd_vx: float = 0.72,
        cmd_wz: float = -0.25,
        nav2_status: str = "navigating",
        planner_path: list[list[float]] | None = None,
    ) -> None:
        self.cmd_vx = cmd_vx
        self.cmd_wz = cmd_wz
        self.nav2_status = nav2_status
        self.planner_path = planner_path or [[-17.2, -10.8], [-14.0, -8.0], [-10.0, -4.5]]
        self.received_packets: list[dict] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.05)
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="mock-wsl-relay", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        relay_mod = _load_module_from_path("wsl_cleanbot_relay_test_helper", ROS_DIR / "wsl_cleanbot_relay.py")
        seq = 0
        while not self._stop.is_set():
            try:
                raw, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            pkt = relay_mod.parse_udp_packet(raw)
            if pkt is None:
                continue
            self.received_packets.append(pkt)
            seq += 1
            reply_port = int(pkt.get("reply_port", addr[1]))
            if pkt.get("type") == "probe":
                resp = relay_mod.build_probe_reply_packet(
                    bridge_domain=CLEANBOT_ROS_DOMAIN_BRIDGE,
                    nav2_domain=CLEANBOT_ROS_DOMAIN_NAV2,
                    nav2_status=self.nav2_status,
                    ros_connected=True,
                    seq=seq,
                )
            else:
                resp = relay_mod.build_reply_packet(
                    vx=self.cmd_vx,
                    wz=self.cmd_wz,
                    status=self.nav2_status,
                    planner_path=self.planner_path,
                    seq=seq,
                    bridge_domain=CLEANBOT_ROS_DOMAIN_BRIDGE,
                    nav2_domain=CLEANBOT_ROS_DOMAIN_NAV2,
                    relay_alive=True,
                )
            try:
                self._sock.sendto(json.dumps(resp).encode("utf-8"), (addr[0], reply_port))
            except OSError:
                pass


class TestCleanBotURDF(unittest.TestCase):
    def test_urdf_xml_dimensions_inertia_and_full_tf_chain(self) -> None:
        self.assertTrue(URDF_PATH.is_file(), "robots/cleanbot_s1.urdf must exist")
        raw = URDF_PATH.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "URDF must be UTF-8 without BOM")

        cfg = json.loads(ROBOT_JSON_PATH.read_text(encoding="utf-8"))
        root = ET.fromstring(raw.decode("utf-8"))
        self.assertEqual(root.tag, "robot")
        self.assertEqual(root.attrib.get("name"), "cleanbot_s1")

        links = {el.attrib["name"]: el for el in root.findall("link")}
        joints = {el.attrib["name"]: el for el in root.findall("joint")}

        expected_links = {
            "base_footprint",
            "base_link",
            "perception_deck",
            "lidar_link",
            "front_cam_link",
            "left_cam_link",
            "right_cam_link",
            "floor_cam_link",
            "imu_link",
            "front_left_wheel",
            "front_right_wheel",
            "rear_left_wheel",
            "rear_right_wheel",
            "cleaning_attachment",
            "auger_link",
            "chute_link",
        }
        self.assertTrue(expected_links.issubset(links.keys()), f"Missing links: {expected_links - links.keys()}")

        # Build child -> (parent, joint_el) map and verify single-root tree from base_footprint
        child_to_joint: dict[str, tuple[str, ET.Element]] = {}
        for j_el in joints.values():
            parent_el = j_el.find("parent")
            child_el = j_el.find("child")
            self.assertIsNotNone(parent_el)
            self.assertIsNotNone(child_el)
            parent_name = parent_el.attrib["link"]  # type: ignore[union-attr]
            child_name = child_el.attrib["link"]  # type: ignore[union-attr]
            self.assertIn(parent_name, links)
            self.assertIn(child_name, links)
            self.assertNotIn(child_name, child_to_joint, f"Duplicate parent for {child_name}")
            child_to_joint[child_name] = (parent_name, j_el)

        def _chain_to_root(link_name: str) -> list[str]:
            chain = [link_name]
            cur = link_name
            while cur in child_to_joint:
                cur = child_to_joint[cur][0]
                self.assertNotIn(cur, chain, "Cycle detected in URDF TF tree")
                chain.append(cur)
            chain.reverse()
            return chain

        def _world_xyz(link_name: str) -> tuple[float, float, float]:
            # All link joint frames are axis-aligned translations up to sensors/chute base
            x = y = z = 0.0
            cur = link_name
            while cur in child_to_joint:
                parent_name, j_el = child_to_joint[cur]
                orig = j_el.find("origin")
                dx, dy, dz = _parse_xyz(orig.attrib.get("xyz") if orig is not None else None)
                x += dx
                y += dy
                z += dz
                cur = parent_name
            return (x, y, z)

        # Verify required TF chains
        self.assertEqual(_chain_to_root("lidar_link"), ["base_footprint", "base_link", "perception_deck", "lidar_link"])
        for sensor_link in ("front_cam_link", "left_cam_link", "right_cam_link", "floor_cam_link", "imu_link"):
            self.assertEqual(
                _chain_to_root(sensor_link),
                ["base_footprint", "base_link", "perception_deck", sensor_link],
            )
        for wheel_link in ("front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"):
            self.assertEqual(_chain_to_root(wheel_link), ["base_footprint", "base_link", wheel_link])
            self.assertEqual(child_to_joint[wheel_link][1].attrib.get("type"), "continuous")
        self.assertEqual(_chain_to_root("auger_link"), ["base_footprint", "base_link", "cleaning_attachment", "auger_link"])
        self.assertEqual(_chain_to_root("chute_link"), ["base_footprint", "base_link", "cleaning_attachment", "chute_link"])

        # Verify chute revolute limits (-75..+75 deg)
        chute_joint = child_to_joint["chute_link"][1]
        self.assertEqual(chute_joint.attrib.get("type"), "revolute")
        limit_el = chute_joint.find("limit")
        self.assertIsNotNone(limit_el)
        self.assertAlmostEqual(float(limit_el.attrib["lower"]), -math.radians(75.0), places=3)  # type: ignore[union-attr]
        self.assertAlmostEqual(float(limit_el.attrib["upper"]), math.radians(75.0), places=3)  # type: ignore[union-attr]

        # Verify exact dimensions & sensor mount XYZ against robots/cleanbot_s1.json
        overall = cfg["overall_dimensions_m"]
        db_dim = cfg["modules"]["drive_base"]["dimensions_m"]
        sensors = cfg["modules"]["perception_deck"]["sensors"]
        snow_cfg = cfg["modules"]["attachments"]["snow_plow_auger"]

        self.assertAlmostEqual(_world_xyz("base_link")[2], overall["ground_clearance_m"], places=3)

        fl_xyz = _world_xyz("front_left_wheel")
        fr_xyz = _world_xyz("front_right_wheel")
        rl_xyz = _world_xyz("rear_left_wheel")
        self.assertAlmostEqual(fl_xyz[0] - rl_xyz[0], db_dim["wheelbase_m"], places=3)
        self.assertAlmostEqual(fl_xyz[1] - fr_xyz[1], db_dim["wheel_track_m"], places=3)
        self.assertAlmostEqual(fl_xyz[2], db_dim["wheel_radius_m"], places=3)

        # Verify wheel cylinder radius & length
        w_cyl = links["front_left_wheel"].find("./visual/geometry/cylinder")
        self.assertIsNotNone(w_cyl)
        self.assertAlmostEqual(float(w_cyl.attrib["radius"]), db_dim["wheel_radius_m"], places=3)  # type: ignore[union-attr]
        self.assertAlmostEqual(float(w_cyl.attrib["length"]), db_dim["wheel_width_m"], places=3)  # type: ignore[union-attr]

        # Verify overall length (chassis rear to snow scoop front = 1.42 m), width (0.92 m), height (1.04 m)
        chassis_box = links["base_link"].find("./visual/geometry/box")
        scoop_box = links["cleaning_attachment"].find("./visual/geometry/box")
        scoop_orig = links["cleaning_attachment"].find("./visual/origin")
        chute_cyl = links["chute_link"].find("./visual/geometry/cylinder")
        chute_orig = links["chute_link"].find("./visual/origin")
        assert chassis_box is not None and scoop_box is not None and scoop_orig is not None
        assert chute_cyl is not None and chute_orig is not None
        c_l, _c_w, _c_h = _parse_xyz(chassis_box.attrib["size"])
        s_l, s_w, _s_h = _parse_xyz(scoop_box.attrib["size"])
        s_ox, _, _ = _parse_xyz(scoop_orig.attrib["xyz"])
        att_x, _, _ = _world_xyz("cleaning_attachment")
        total_len = (att_x + s_ox + s_l * 0.5) - (-c_l * 0.5)
        self.assertAlmostEqual(total_len, overall["total_length"], places=3)
        self.assertAlmostEqual(s_w, overall["width"], places=3)
        _, _, chute_base_z = _world_xyz("chute_link")
        _, _, chute_off_z = _parse_xyz(chute_orig.attrib["xyz"])
        total_height = chute_base_z + chute_off_z + float(chute_cyl.attrib["length"]) * 0.5
        self.assertAlmostEqual(total_height, overall["height"], places=3)

        # Verify exact sensor and attachment XYZ mounts
        mount_checks = {
            "lidar_link": sensors["lidar_360"]["mount_xyz_m"],
            "front_cam_link": sensors["front_camera"]["mount_xyz_m"],
            "left_cam_link": sensors["left_camera"]["mount_xyz_m"],
            "right_cam_link": sensors["right_camera"]["mount_xyz_m"],
            "floor_cam_link": sensors["floor_camera"]["mount_xyz_m"],
            "imu_link": sensors["imu"]["mount_xyz_m"],
            "cleaning_attachment": cfg["modules"]["drive_base"]["front_hitch_xyz_m"],
            "chute_link": snow_cfg["chute_mount_xyz_m"],
        }
        for link_name, expected_xyz in mount_checks.items():
            actual = _world_xyz(link_name)
            for axis_i in range(3):
                self.assertAlmostEqual(actual[axis_i], float(expected_xyz[axis_i]), places=3, msg=f"{link_name} axis {axis_i}")

        # Verify positive mass & valid diagonal inertia (with triangle inequality) on every physical link
        total_mass = 0.0
        for link_name, link_el in links.items():
            if link_name == "base_footprint":
                continue
            inertial = link_el.find("inertial")
            self.assertIsNotNone(inertial, f"Link {link_name} missing <inertial>")
            mass = float(inertial.find("mass").attrib["value"])  # type: ignore[union-attr]
            self.assertGreater(mass, 0.0, f"Link {link_name} mass must be positive")
            total_mass += mass
            inert = inertial.find("inertia")  # type: ignore[union-attr]
            ixx = float(inert.attrib["ixx"])  # type: ignore[union-attr]
            iyy = float(inert.attrib["iyy"])  # type: ignore[union-attr]
            izz = float(inert.attrib["izz"])  # type: ignore[union-attr]
            self.assertGreater(ixx, 0.0)
            self.assertGreater(iyy, 0.0)
            self.assertGreater(izz, 0.0)
            self.assertGreaterEqual(ixx + iyy + 1e-6, izz, f"{link_name} inertia triangle inequality failed")
            self.assertGreaterEqual(ixx + izz + 1e-6, iyy, f"{link_name} inertia triangle inequality failed")
            self.assertGreaterEqual(iyy + izz + 1e-6, ixx, f"{link_name} inertia triangle inequality failed")
        self.assertGreater(total_mass, 100.0)


class TestRos2ConfigsAndScripts(unittest.TestCase):
    def test_nav2_and_slam_yaml_validity_and_parameters(self) -> None:
        nav2_yaml_path = ROS_DIR / "cleanbot_nav2.yaml"
        slam_yaml_path = ROS_DIR / "cleanbot_slam.yaml"
        fastdds_path = ROS_DIR / "cleanbot_fastdds_udp.xml"
        launch_path = ROS_DIR / "cleanbot_nav2.launch.py"
        readme_path = ROS_DIR / "README_WSL_NAV2.md"

        for path in (nav2_yaml_path, slam_yaml_path, fastdds_path, launch_path, readme_path):
            self.assertTrue(path.is_file(), f"Missing required file: {path}")

        nav2_cfg = yaml.safe_load(nav2_yaml_path.read_text(encoding="utf-8"))
        slam_cfg = yaml.safe_load(slam_yaml_path.read_text(encoding="utf-8"))
        self.assertIsInstance(nav2_cfg, dict)
        self.assertIsInstance(slam_cfg, dict)

        # Nav2 footprint polygon MUST match 1.42 x 0.92 m in both costmaps
        for cmap_key in ("local_costmap", "global_costmap"):
            params = nav2_cfg[cmap_key][cmap_key]["ros__parameters"]
            self.assertEqual(params["robot_base_frame"], "base_footprint")
            fp = json.loads(params["footprint"])
            xs = [pt[0] for pt in fp]
            ys = [pt[1] for pt in fp]
            self.assertAlmostEqual(max(xs) - min(xs), 1.42, places=2)
            self.assertAlmostEqual(max(ys) - min(ys), 0.92, places=2)
            # Pedestrian crowd safety inflation >= 1.4 m
            self.assertGreaterEqual(float(params["inflation_layer"]["inflation_radius"]), 1.4)
            # Scan topic aligned with CleanBot PerceptionDeck
            self.assertEqual(params["obstacle_layer"]["scan"]["topic"], "/perception/scan")

        # 4WD skid/diff-drive velocity limits matching robots/cleanbot_s1.json
        follow = nav2_cfg["controller_server"]["ros__parameters"]["FollowPath"]
        self.assertAlmostEqual(float(follow["max_vel_x"]), 1.85, places=2)
        self.assertAlmostEqual(float(follow["max_vel_theta"]), 2.20, places=2)
        self.assertAlmostEqual(float(follow["max_vel_y"]), 0.0, places=3)
        self.assertAlmostEqual(float(follow["min_vel_y"]), 0.0, places=3)

        # SLAM toolbox parameters
        sp = slam_cfg["slam_toolbox"]["ros__parameters"]
        self.assertEqual(sp["scan_topic"], "/perception/scan")
        self.assertEqual(sp["base_frame"], "base_footprint")
        self.assertEqual(sp["odom_frame"], "odom")
        self.assertEqual(sp["map_frame"], "map")
        self.assertAlmostEqual(float(sp["min_laser_range"]), 0.25, places=2)
        self.assertAlmostEqual(float(sp["max_laser_range"]), 20.0, places=2)

        # FastDDS XML validity
        dds_root = ET.fromstring(fastdds_path.read_text(encoding="utf-8"))
        self.assertIn("UDPv4", ET.tostring(dds_root, encoding="unicode"))

        # Launch file syntax & path helpers
        launch_src = launch_path.read_text(encoding="utf-8")
        ast.parse(launch_src)
        launch_mod = _load_module_from_path("cleanbot_nav2_launch_mod", launch_path)
        paths = launch_mod.resolve_cleanbot_paths()
        self.assertTrue(paths["urdf"].is_file())
        self.assertTrue(paths["nav2_yaml"].is_file())
        self.assertTrue(paths["slam_yaml"].is_file())
        self.assertEqual(launch_mod.CLEANBOT_BRIDGE_DOMAIN_ID, 46)
        self.assertEqual(launch_mod.CLEANBOT_NAV2_DOMAIN_ID, 47)
        with self.assertRaises(ValueError):
            launch_mod._validate_domain_id("44")
        with self.assertRaises(ValueError):
            launch_mod._validate_domain_id("45")

    def test_domains_46_47_and_unix_lf_line_endings(self) -> None:
        sh_path = ROS_DIR / "cleanbot_nav2.sh"
        self.assertTrue(sh_path.is_file())

        # Every Linux file inside tools/ros/ MUST be UTF-8 without BOM and pure LF (no CRLF)
        for path in sorted(ROS_DIR.glob("*")):
            if path.is_file():
                raw = path.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{path.name} has UTF-8 BOM")
                self.assertNotIn(b"\r\n", raw, f"{path.name} has CRLF line endings; WSL2 requires LF")

        sh_txt = sh_path.read_text(encoding="utf-8")
        self.assertTrue(sh_txt.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("CLEANBOT_BRIDGE_DOMAIN_ID:-46", sh_txt)
        self.assertIn("CLEANBOT_NAV2_DOMAIN_ID:-47", sh_txt)
        self.assertIn("cleanbot_fastdds_udp.xml", sh_txt)
        self.assertIn("/opt/ros/humble/setup.bash", sh_txt)
        # Guard against go2-inspection domains 44/45
        self.assertIn('"44"', sh_txt)
        self.assertIn('"45"', sh_txt)

        # Bridge & RealCleaner domain constants & forbidden-domain rejection
        self.assertEqual(CLEANBOT_ROS_DOMAIN_BRIDGE, 46)
        self.assertEqual(CLEANBOT_ROS_DOMAIN_NAV2, 47)
        for bad_dom in (44, 45):
            with self.assertRaises(ValueError):
                Ros2Nav2BridgeConfig(ros_domain_bridge=bad_dom).validate()
            with self.assertRaises(ValueError):
                Ros2Nav2BridgeConfig(ros_domain_nav2=bad_dom).validate()
            with self.assertRaises(ValueError):
                RealCleanerAdapter(ros_domain_id=bad_dom, dry_run=True)

    def test_wsl_relay_pure_python_message_helpers(self) -> None:
        relay_mod = _load_module_from_path("wsl_cleanbot_relay_mod", ROS_DIR / "wsl_cleanbot_relay.py")
        self.assertEqual(relay_mod.DEFAULT_BRIDGE_DOMAIN_ID, 46)
        self.assertEqual(relay_mod.DEFAULT_NAV2_DOMAIN_ID, 47)

        # Quaternion yaw roundtrip
        for yaw in (-135.0, -45.0, 0.0, 30.0, 90.0, 175.0):
            qx, qy, qz, qw = relay_mod.yaw_deg_to_quaternion(yaw)
            self.assertAlmostEqual(relay_mod.quaternion_to_yaw_deg(qx, qy, qz, qw), yaw, places=2)

        # 90-ray world lidar points -> LaserScan
        pose = {"x": 2.0, "y": -1.0, "yaw_deg": 0.0}
        # Place a ring of 90 points at 4.0 m around lidar mount (2.24, -1.0)
        pts = [
            [2.24 + 4.0 * math.cos(2.0 * math.pi * i / 90.0), -1.0 + 4.0 * math.sin(2.0 * math.pi * i / 90.0)]
            for i in range(90)
        ]
        scan = relay_mod.lidar_points_to_laserscan_dict(pts, pose)
        self.assertEqual(scan["frame_id"], "lidar_link")
        self.assertEqual(len(scan["ranges"]), 90)
        finite_ranges = [r for r in scan["ranges"] if math.isfinite(r)]
        self.assertGreaterEqual(len(finite_ranges), 85)
        self.assertTrue(all(abs(r - 4.0) < 0.05 for r in finite_ranges))

        # Odometry & goal conversion
        odom = relay_mod.state_packet_to_odom_dict({"pose": pose, "vx": 0.9, "wz": 0.3})
        self.assertEqual(odom["frame_id"], "odom")
        self.assertEqual(odom["child_frame_id"], "base_footprint")
        self.assertAlmostEqual(odom["linear_velocity"]["x"], 0.9, places=3)
        self.assertAlmostEqual(odom["angular_velocity"]["z"], 0.3, places=3)

        goal = relay_mod.goal_to_pose_stamped_dict({"goal_x": 5.5, "goal_y": 3.0, "goal_yaw_deg": 90.0})
        self.assertIsNotNone(goal)
        self.assertEqual(goal["frame_id"], "map")  # type: ignore[index]
        self.assertAlmostEqual(goal["position"]["x"], 5.5, places=3)  # type: ignore[index]


class TestRos2Nav2BridgeUDPAndFallback(unittest.TestCase):
    def test_loopback_udp_roundtrip_with_mock_relay(self) -> None:
        relay = _LoopbackMockRelay(cmd_vx=0.72, cmd_wz=-0.25, nav2_status="navigating")
        relay.start()
        cfg = Ros2Nav2BridgeConfig(
            remote_host="127.0.0.1",
            remote_port=relay.port,
            listen_host="127.0.0.1",
            listen_port=0,
            ros_domain_bridge=46,
            ros_domain_nav2=47,
        )
        bridge = Ros2Nav2Bridge(cfg)
        try:
            # 1. Standalone probe before start()
            probe_pre = bridge.probe(timeout_s=0.5)
            self.assertTrue(probe_pre["connected"])
            self.assertTrue(probe_pre["wsl_relay_alive"])
            self.assertEqual(probe_pre["ros_domain_bridge"], 46)
            self.assertEqual(probe_pre["ros_domain_nav2"], 47)

            # 2. Persistent background receiver start() + active probe
            self.assertTrue(bridge.start())
            probe_live = bridge.probe(timeout_s=0.5)
            self.assertTrue(probe_live["connected"])
            self.assertTrue(bridge.is_connected())

            # 3. Send 90-ray scan + odom + goal + crowd metadata -> receive cmd_vel & status
            pose = RobotPose(-15.0, -6.0, 10.0)
            lidar = [[-15.0 + 6.0 * math.cos(2 * math.pi * i / 90), -6.0 + 6.0 * math.sin(2 * math.pi * i / 90)] for i in range(90)]
            peds = [{"id": "Pedestrian01", "x": -10.0, "y": -5.0, "yaw_deg": 0.0, "active": True}]
            ok = bridge.send_state_and_goal(
                pose,
                0.45,
                0.05,
                lidar,
                goal=(-9.0, -4.0, 0.0),
                crowd_pedestrians=peds,
            )
            self.assertTrue(ok)

            # Wait briefly for loopback reply packet
            deadline = time.monotonic() + 1.0
            cmd = None
            while time.monotonic() < deadline:
                cmd = bridge.get_cmd_vel(max_age_s=1.0)
                if cmd is not None:
                    break
                time.sleep(0.01)
            self.assertIsNotNone(cmd)
            assert cmd is not None
            self.assertAlmostEqual(cmd[0], 0.72, places=2)
            self.assertAlmostEqual(cmd[1], -0.25, places=2)

            # Verify transmitted state packet carried 90 rays, goal, and crowd count
            state_pkts = [p for p in relay.received_packets if p.get("type") == "state"]
            self.assertTrue(state_pkts)
            self.assertEqual(len(state_pkts[-1]["lidar_points"]), 90)
            self.assertAlmostEqual(state_pkts[-1]["goal_x"], -9.0, places=2)
            self.assertEqual(state_pkts[-1]["crowd_count"], 1)

            # 4. compute_cmd_vel uses ros2_nav2 when connected
            res = bridge.compute_cmd_vel(pose, (-9.0, -4.0, 0.0), lidar)
            self.assertEqual(res["source"], "ros2_nav2")
            self.assertTrue(res["connected"])
            self.assertEqual(res["status"], "navigating")
            self.assertAlmostEqual(res["vx"], 0.72, places=2)
            self.assertAlmostEqual(res["wz"], -0.25, places=2)
            self.assertGreaterEqual(len(res["planner_path"]), 2)

            st = bridge.get_status()
            self.assertTrue(st["connected"])
            self.assertFalse(st["fallback_active"])
            self.assertEqual(st["ros_domain_bridge"], 46)
            self.assertEqual(st["ros_domain_nav2"], 47)
        finally:
            bridge.close()
            relay.stop()

    def test_offline_probe_and_graceful_python_a_star_fallback(self) -> None:
        # Allocate an unbound UDP port so we are guaranteed never to hit a live WSL2 relay
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tmp:
            tmp.bind(("127.0.0.1", 0))
            closed_port = int(tmp.getsockname()[1])

        cfg = Ros2Nav2BridgeConfig(
            remote_host="127.0.0.1",
            remote_port=closed_port,
            listen_host="127.0.0.1",
            listen_port=0,
        )
        bridge = Ros2Nav2Bridge(cfg)
        try:
            probe = bridge.probe(timeout_s=0.12)
            self.assertFalse(probe["connected"])
            self.assertFalse(probe["wsl_relay_alive"])
            self.assertEqual(probe["ros_domain_bridge"], 46)
            self.assertEqual(probe["ros_domain_nav2"], 47)
            self.assertEqual(probe["nav2_status"], "offline")

            pose = RobotPose(-15.0, -6.0, 0.0)
            goal = (-10.0, -6.0, 0.0)
            lidar = [[-15.0 + 10.0 * math.cos(2 * math.pi * i / 90), -6.0 + 10.0 * math.sin(2 * math.pi * i / 90)] for i in range(90)]

            # 1. Built-in Python A* fallback when fallback_fn is None
            res_astar = bridge.compute_cmd_vel(pose, goal, lidar)
            self.assertEqual(res_astar["source"], "python_a_star_fallback")
            self.assertFalse(res_astar["connected"])
            self.assertGreater(res_astar["vx"], 0.1)
            self.assertGreaterEqual(len(res_astar["planner_path"]), 2)

            # 2. Pedestrian < 1.4 m causes safe zero-velocity stop in built-in fallback
            res_ped = bridge.compute_cmd_vel(
                pose,
                goal,
                lidar,
                crowd_pedestrians=[{"id": "Ped01", "x": -14.1, "y": -6.0, "active": True}],
            )
            self.assertEqual(res_ped["source"], "python_a_star_fallback")
            self.assertAlmostEqual(res_ped["vx"], 0.0, places=3)
            self.assertAlmostEqual(res_ped["wz"], 0.0, places=3)

            # 3. Custom caller fallback_fn is honored cleanly
            res_custom = bridge.compute_cmd_vel(
                pose,
                goal,
                lidar,
                fallback_fn=lambda _p, _g, _l: (0.55, 0.12),
            )
            self.assertEqual(res_custom["source"], "python_a_star_fallback")
            self.assertAlmostEqual(res_custom["vx"], 0.55, places=3)
            self.assertAlmostEqual(res_custom["wz"], 0.12, places=3)
        finally:
            bridge.close()


class TestRealCleanerAdapterRclpy(unittest.TestCase):
    def test_real_cleaner_dry_run_default_domain_46(self) -> None:
        ad = RealCleanerAdapter(site_id="street_plaza", dry_run=True)
        self.assertEqual(ad.ros_domain_id, 46)
        self.assertTrue(ad.connect())
        ad.set_cleaning_mode(CleaningMode.SNOW_BLOWER, chute_angle_deg=30.0)
        self.assertFalse(ad.get_telemetry().auger_active)
        self.assertTrue(ad.set_velocity(0.6, 0.0, 0.0, duration_s=0.2))
        self.assertTrue(ad.get_telemetry().auger_active)
        ad.disconnect()

    def test_real_cleaner_with_mock_rclpy_node_pubsub_and_interlock(self) -> None:
        mock_node = _MockRclpyNode("cleanbot_s1_hal_test")
        ad = RealCleanerAdapter(
            site_id="street_plaza",
            dry_run=False,
            ros_domain_id=46,
            ros_node=mock_node,
        )
        self.assertTrue(ad.connect())

        # All core publishers and subscribers MUST be registered on the ROS 2 node
        for expected_pub in (
            "/base/cmd_vel",
            "/base/estop",
            "/attachment/snow/cmd",
            "/attachment/snow/chute_angle",
            "/attachment/vacuum/cmd",
            "/perception/sensor_health",
        ):
            self.assertIn(expected_pub, mock_node.publishers, f"Missing ROS publisher: {expected_pub}")
        for expected_sub in (
            "/base/odom",
            "/perception/scan",
            "/base/battery_state",
            "/attachment/snow/status",
            "/attachment/vacuum/status",
            "/attachment/vacuum/hopper_level",
        ):
            self.assertIn(expected_sub, mock_node.subscriptions, f"Missing ROS subscription: {expected_sub}")

        # 1. Stationary snow_blower request -> interlock MUST publish active=False
        ad.set_cleaning_mode(CleaningMode.SNOW_BLOWER, chute_angle_deg=-35.0)
        snow_pub = mock_node.publishers["/attachment/snow/cmd"]
        chute_pub = mock_node.publishers["/attachment/snow/chute_angle"]
        self.assertTrue(snow_pub.messages)
        last_snow = json.loads(snow_pub.messages[-1].data)
        self.assertFalse(last_snow["active"])
        self.assertFalse(last_snow["interlock_ok"])
        self.assertAlmostEqual(float(chute_pub.messages[-1].data), -35.0, places=2)

        # 2. Moving via set_velocity -> publishes /base/cmd_vel Twist AND interlock engages auger
        self.assertTrue(ad.set_velocity(0.75, 0.0, 0.2, duration_s=0.1))
        vel_pub = mock_node.publishers["/base/cmd_vel"]
        self.assertTrue(vel_pub.messages)
        self.assertAlmostEqual(vel_pub.messages[-1].linear.x, 0.75, places=3)
        self.assertAlmostEqual(vel_pub.messages[-1].angular.z, 0.2, places=3)
        last_snow_moving = json.loads(snow_pub.messages[-1].data)
        self.assertTrue(last_snow_moving["active"])
        self.assertTrue(last_snow_moving["auger_active"])
        self.assertTrue(last_snow_moving["interlock_ok"])

        # 3. Incoming /base/odom and /perception/scan callbacks update telemetry
        odom_msg = types.SimpleNamespace(
            pose=types.SimpleNamespace(
                pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=-5.25, y=2.5, z=0.0),
                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(math.radians(45.0)), w=math.cos(math.radians(45.0))),
                )
            ),
            twist=types.SimpleNamespace(
                twist=types.SimpleNamespace(
                    linear=types.SimpleNamespace(x=0.8, y=0.0, z=0.0),
                    angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.1),
                )
            ),
        )
        mock_node.subscriptions["/base/odom"].callback(odom_msg)

        scan_ranges = [5.0] * 90
        scan_ranges[45] = 1.1  # dead-ahead ray at 0 rad (angle_min=-pi, idx=45)
        scan_msg = types.SimpleNamespace(
            angle_min=-math.pi,
            angle_increment=(2.0 * math.pi) / 90.0,
            range_min=0.25,
            range_max=20.0,
            ranges=scan_ranges,
        )
        mock_node.subscriptions["/perception/scan"].callback(scan_msg)

        tel = ad.get_telemetry()
        self.assertAlmostEqual(tel.pose.x, -5.25, places=2)
        self.assertAlmostEqual(tel.pose.y, 2.5, places=2)
        self.assertAlmostEqual(tel.pose.yaw_deg, 90.0, places=1)
        self.assertEqual(len(tel.lidar_points), 90)
        self.assertTrue(tel.obstacle_detected)
        self.assertAlmostEqual(tel.obstacle_distance_m or 0.0, 1.1, places=2)

        # 4. E-STOP publishes Bool(True) on /base/estop, zero Twist on /base/cmd_vel, and disables auger
        ad.safe_stop()
        estop_pub = mock_node.publishers["/base/estop"]
        self.assertTrue(estop_pub.messages)
        self.assertTrue(estop_pub.messages[-1].data)
        self.assertAlmostEqual(vel_pub.messages[-1].linear.x, 0.0, places=3)
        self.assertFalse(json.loads(snow_pub.messages[-1].data)["active"])
        self.assertFalse(ad.set_velocity(0.5, 0.0, 0.0))

        ad.clear_safe_stop()
        self.assertFalse(estop_pub.messages[-1].data)

        # 5. Swap to indoor vacuum and verify /attachment/vacuum/cmd publisher
        ad.set_attachment(AttachmentType.INDOOR_VACUUM)
        ad.set_cleaning_mode(CleaningMode.VACUUM_TURBO)
        ad.set_velocity(0.5, 0.0, 0.0, duration_s=0.1)
        vac_pub = mock_node.publishers["/attachment/vacuum/cmd"]
        self.assertTrue(vac_pub.messages)
        self.assertTrue(json.loads(vac_pub.messages[-1].data)["brushes_active"])

        ad.disconnect()

    def test_real_cleaner_with_mock_rclpy_module_lifecycle(self) -> None:
        created_nodes: list[_MockRclpyNode] = []
        state = {"inited": False}

        def _ok() -> bool:
            return state["inited"]

        def _init(*args: Any, **kwargs: Any) -> None:
            state["inited"] = True

        def _create_node(name: str) -> _MockRclpyNode:
            n = _MockRclpyNode(name)
            created_nodes.append(n)
            return n

        fake_rclpy = types.SimpleNamespace(ok=_ok, init=_init, create_node=_create_node, spin_once=None)
        ad = RealCleanerAdapter(
            site_id="street_plaza",
            dry_run=False,
            ros_domain_id=46,
            rclpy_module=fake_rclpy,
            auto_spin=False,
        )
        self.assertTrue(ad.connect())
        self.assertEqual(len(created_nodes), 1)
        self.assertEqual(os.environ.get("ROS_DOMAIN_ID"), "46")
        ad.disconnect()
        self.assertTrue(created_nodes[0].destroyed)


class TestLauncherNavEngineAndBat(unittest.TestCase):
    def test_launcher_cli_nav_engine_parsing_and_env_propagation(self) -> None:
        parser = launcher.build_arg_parser()

        args_default = parser.parse_args([])
        self.assertEqual(args_default.nav_engine, "python_a_star")

        args_py = parser.parse_args(["--nav-engine", "python_a_star"])
        self.assertEqual(args_py.nav_engine, "python_a_star")

        args_ros = parser.parse_args(["--nav-engine", "ros2_nav2"])
        self.assertEqual(args_ros.nav_engine, "ros2_nav2")

        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(["--nav-engine", "invalid_engine"])

        # Verify CLEANBOT_NAV_ENGINE propagation and startup banner
        fake_uvicorn = types.SimpleNamespace(run=mock.MagicMock())
        prev_env = os.environ.get("CLEANBOT_NAV_ENGINE")
        try:
            buf = io.StringIO()
            with (
                mock.patch.dict("sys.modules", {"uvicorn": fake_uvicorn}),
                contextlib.redirect_stdout(buf),
            ):
                rc = launcher.main(["--nav-engine", "ros2_nav2", "--no-browser"])
            self.assertEqual(rc, 0)
            self.assertEqual(os.environ.get("CLEANBOT_NAV_ENGINE"), "ros2_nav2")
            out = buf.getvalue()
            self.assertIn("nav_engine=ros2_nav2", out)
            self.assertIn("19610", out)
            self.assertIn("bridge=46", out)
            self.assertIn("nav2=47", out)
        finally:
            if prev_env is None:
                os.environ.pop("CLEANBOT_NAV_ENGINE", None)
            else:
                os.environ["CLEANBOT_NAV_ENGINE"] = prev_env

    def test_cleaner_nav2_wsl_start_bat_valid_and_no_bom(self) -> None:
        bat_path = REPO_ROOT / "Cleaner_Nav2_WSL_Start.bat"
        self.assertTrue(bat_path.is_file(), "Cleaner_Nav2_WSL_Start.bat must exist")
        raw = bat_path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "Cleaner_Nav2_WSL_Start.bat must be UTF-8 without BOM")
        txt = raw.decode("utf-8")
        self.assertIn("--nav-engine ros2_nav2", txt)
        self.assertIn("tools/ros/cleanbot_nav2.sh", txt)
        self.assertIn("19610", txt)
        self.assertIn("46", txt)
        self.assertIn("47", txt)


class TestNav2ClosedLoopAndFallback(unittest.TestCase):
    def test_nav2_closed_loop_config_env_and_setter(self) -> None:
        from adapters.sim_cleaner import SimCleanerAdapter, SimCleanerConfig

        prev = os.environ.pop("CLEANBOT_NAV2_CLOSED_LOOP", None)
        try:
            # Default is False
            cfg_def = Ros2Nav2BridgeConfig.from_env()
            self.assertFalse(cfg_def.nav2_closed_loop)
            bridge = Ros2Nav2Bridge(cfg_def)
            self.assertFalse(bridge.nav2_closed_loop)
            self.assertFalse(bridge.get_status()["nav2_closed_loop"])

            # Setter toggles cleanly
            self.assertTrue(bridge.set_nav2_closed_loop(True))
            self.assertTrue(bridge.nav2_closed_loop)
            self.assertTrue(bridge.get_status()["nav2_closed_loop"])
            self.assertFalse(bridge.set_nav2_closed_loop(False))
            self.assertFalse(bridge.nav2_closed_loop)

            sim_def = SimCleanerAdapter(site_id="street_plaza")
            self.assertFalse(sim_def.nav2_closed_loop)
            self.assertTrue(sim_def.set_nav2_closed_loop(True))
            self.assertTrue(sim_def.nav2_closed_loop)

            # Env var CLEANBOT_NAV2_CLOSED_LOOP=1 enables on both Bridge and SimCleanerAdapter
            os.environ["CLEANBOT_NAV2_CLOSED_LOOP"] = "1"
            cfg_env = Ros2Nav2BridgeConfig.from_env()
            self.assertTrue(cfg_env.nav2_closed_loop)
            bridge_env = Ros2Nav2Bridge(cfg_env)
            self.assertTrue(bridge_env.nav2_closed_loop)
            sim_env = SimCleanerAdapter(SimCleanerConfig(), site_id="street_plaza")
            self.assertTrue(sim_env.nav2_closed_loop)
        finally:
            if prev is None:
                os.environ.pop("CLEANBOT_NAV2_CLOSED_LOOP", None)
            else:
                os.environ["CLEANBOT_NAV2_CLOSED_LOOP"] = prev

    def test_sim_cleaner_nav2_closed_loop_streams_cmd_vel_to_kit_and_auto_fallbacks_to_pure_pursuit(self) -> None:
        import sys
        from adapters.sim_cleaner import SimCleanerAdapter, SimCleanerConfig

        isaac_dir = REPO_ROOT / "tools" / "isaac"
        if str(isaac_dir) not in sys.path:
            sys.path.insert(0, str(isaac_dir))
        from live_scene_controller import LiveCleanerController
        from usd_env import import_pxr

        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(REPO_ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=REPO_ROOT, watchdog_timeout_s=0.5)
        ctrl.teleport_to_pose(stage, -15.5, -4.5, 0.0)

        recorded_cmds: list[dict[str, Any]] = []
        orig_handle = ctrl.handle_command

        def _spy_handle(req: dict[str, Any], *, allow_deferred: bool = False) -> Any:
            recorded_cmds.append(dict(req))
            return orig_handle(req, allow_deferred=allow_deferred)

        ctrl.handle_command = _spy_handle  # type: ignore[method-assign]
        tcp_info = ctrl.start_tcp_server(host="127.0.0.1", port=0, attach_kit_stream=False)
        tcp_port = int(tcp_info["port"])

        stop_stepper = threading.Event()

        def _stepper() -> None:
            while not stop_stepper.is_set():
                ctrl.step(0.08, stage=stage)
                time.sleep(0.01)

        stepper_t = threading.Thread(target=_stepper, daemon=True)
        stepper_t.start()

        relay = _LoopbackMockRelay(cmd_vx=0.95, cmd_wz=0.0, nav2_status="navigating")
        relay.start()
        bridge = Ros2Nav2Bridge(
            Ros2Nav2BridgeConfig(
                remote_host="127.0.0.1",
                remote_port=relay.port,
                listen_host="127.0.0.1",
                listen_port=0,
                heartbeat_timeout_s=0.12,
                cmd_vel_max_age_s=0.12,
                nav2_closed_loop=True,
            )
        )
        try:
            self.assertTrue(bridge.start())
            self.assertTrue(bridge.probe(timeout_s=0.5)["connected"])
            # Prime initial fresh /cmd_vel from loopback mock relay
            bridge.send_state_and_goal(RobotPose(-15.5, -4.5, 0.0), 0.0, 0.0, [], goal=(-13.5, -4.5, 0.0))
            deadline = time.monotonic() + 1.0
            while bridge.get_cmd_vel() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNotNone(bridge.get_cmd_vel())

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_cam:
                s_cam.bind(("127.0.0.1", 0))
                unused_cam_port = int(s_cam.getsockname()[1])

            sim = SimCleanerAdapter(
                SimCleanerConfig(
                    host="127.0.0.1",
                    kit_port=tcp_port,
                    camera_port=unused_cam_port,
                    timeout_s=1.5,
                    nav_poll_interval_s=0.015,
                    nav2_closed_loop=True,
                ),
                site_id="street_plaza",
            )
            self.assertTrue(sim.connect())
            eng_res = sim.set_nav_engine("ros2_nav2", nav2_bridge=bridge, nav2_closed_loop=True)
            self.assertTrue(eng_res["ok"] and eng_res["nav2_wsl_connected"] and eng_res["nav2_closed_loop"])

            # Phase A: Nav2 connected & fresh /cmd_vel -> streams set_robot_velocity directly to Kit!
            recorded_cmds.clear()
            nav_cl = sim.navigate_to(-13.5, -4.5, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, timeout_s=10.0)
            self.assertEqual(nav_cl.status, "reached")
            self.assertLessEqual(math.hypot(nav_cl.final_pose.x - (-13.5), nav_cl.final_pose.y - (-4.5)), 0.30)

            vel_moves = [c for c in recorded_cmds if c.get("cmd") == "set_robot_velocity" and float(c.get("vx", 0.0)) > 0.3]
            dtp_phase_a = [c for c in recorded_cmds if c.get("cmd") == "drive_to_pose"]
            self.assertGreaterEqual(len(vel_moves), 2, "Nav2 closed-loop must drive Kit via set_robot_velocity stream")
            self.assertEqual(len(dtp_phase_a), 0, "Fresh Nav2 closed-loop should not need Pure Pursuit drive_to_pose")
            self.assertTrue(sim.get_telemetry().watchdog_ok, "Watchdog must remain healthy and cleanly disarmed on arrival")

            # Phase B: Stop relay so Nav2 goes offline/stale -> automatic safe fallback to Pure Pursuit (drive_to_pose)
            relay.stop()
            time.sleep(0.18)
            self.assertFalse(bridge.is_connected())
            self.assertIsNone(bridge.get_cmd_vel())

            recorded_cmds.clear()
            nav_fb = sim.navigate_to(-11.5, -4.5, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, timeout_s=10.0)
            self.assertEqual(nav_fb.status, "reached")
            self.assertLessEqual(math.hypot(nav_fb.final_pose.x - (-11.5), nav_fb.final_pose.y - (-4.5)), 0.30)
            dtp_phase_b = [c for c in recorded_cmds if c.get("cmd") == "drive_to_pose"]
            self.assertGreaterEqual(len(dtp_phase_b), 1, "Stale/offline Nav2 MUST fall back to Pure Pursuit drive_to_pose")

            # Phase C: Mid-leg drop (fresh Nav2 for 3 ticks, then stale/offline) -> seamless mid-leg fallback!
            class _FlakyNav2Bridge:
                def __init__(self) -> None:
                    self.ticks = 0
                    self.nav2_closed_loop = True

                def is_connected(self) -> bool:
                    return self.ticks < 3

                def get_closed_loop_cmd_vel(self, pose, goal, lidar_points, **kwargs) -> dict[str, Any]:
                    self.ticks += 1
                    if self.ticks <= 3:
                        return {"use_closed_loop": True, "vx": 0.9, "wz": 0.0, "source": "ros2_nav2", "connected": True}
                    return {"use_closed_loop": False, "vx": None, "wz": None, "source": "pure_pursuit_fallback", "connected": False}

            flaky = _FlakyNav2Bridge()
            sim.set_nav_engine("ros2_nav2", nav2_bridge=flaky, nav2_closed_loop=True)
            recorded_cmds.clear()
            nav_mid = sim.navigate_to(-9.5, -4.5, 0.0, cleaning_mode=CleaningMode.SNOW_BLOWER, timeout_s=10.0)
            self.assertEqual(nav_mid.status, "reached")
            vel_mid = [c for c in recorded_cmds if c.get("cmd") == "set_robot_velocity" and float(c.get("vx", 0.0)) > 0.3]
            dtp_mid = [c for c in recorded_cmds if c.get("cmd") == "drive_to_pose"]
            self.assertGreaterEqual(len(vel_mid), 1, "Should stream set_robot_velocity while Nav2 is fresh")
            self.assertGreaterEqual(len(dtp_mid), 1, "Should seamlessly switch to drive_to_pose when Nav2 drops mid-leg")
        finally:
            stop_stepper.set()
            stepper_t.join(timeout=1.5)
            ctrl.stop_tcp_server()
            bridge.close()
            relay.stop()


if __name__ == "__main__":
    unittest.main()
