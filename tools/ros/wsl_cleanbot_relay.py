"""WSL2 ROS 2 Humble UDP/JSON <-> ROS 2 Relay Node for CleanBot S1.

Bridges Windows CleanBot S1 SCADA/HAL (`adapters/ros2_nav2_bridge.py`) with the
WSL2 Ubuntu-22.04 ROS 2 Humble Nav2 + slam_toolbox stack over lightweight UDP/JSON:
  - Inbound (Windows -> WSL2, UDP :19610):
      * 90-ray LiDAR scan -> `/perception/scan` (`sensor_msgs/LaserScan`)
      * Odometry (pose, vx, wz) -> `/base/odom` (`nav_msgs/Odometry`) + TF `odom -> base_footprint`
      * Navigation goal -> `/goal_pose` (`geometry_msgs/PoseStamped`)
      * Joint states (wheels, auger, chute) -> `/joint_states` (`sensor_msgs/JointState`)
      * Probe / heartbeat -> immediate UDP pong with domain & Nav2 status
  - Outbound (WSL2 -> Windows, UDP :19611 or sender reply_port):
      * `/cmd_vel` & `/base/cmd_vel` (`geometry_msgs/Twist`) -> `cmd_vel` (`vx`, `wz`)
      * `/plan` (`nav_msgs/Path`) -> optional downsampled `planner_path` (`[[x, y], ...]`)
      * `nav2_status` (`idle|navigating|succeeded|aborted|offline`) + heartbeat timestamp

Pure-Python conversion and packet-processing helpers at the top of this module have
ZERO ROS 2 (`rclpy`) import dependencies so they are 100% unit-testable on Windows.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Sequence


DEFAULT_BRIDGE_DOMAIN_ID = 46
DEFAULT_NAV2_DOMAIN_ID = 47
FORBIDDEN_GO2_DOMAINS = frozenset({44, 45})

DEFAULT_LISTEN_HOST = "0.0.0.0"
DEFAULT_LISTEN_PORT = 19610
DEFAULT_REPLY_HOST = "127.0.0.1"
DEFAULT_REPLY_PORT = 19611

DEFAULT_NUM_RAYS = 90
DEFAULT_RANGE_MIN_M = 0.25
DEFAULT_RANGE_MAX_M = 20.0
DEFAULT_MAX_VX_MPS = 1.85
DEFAULT_MAX_WZ_RPS = 2.20


def wrap_angle_rad(angle_rad: float) -> float:
    """Wrap angle into [-pi, +pi)."""
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def yaw_deg_to_quaternion(yaw_deg: float) -> tuple[float, float, float, float]:
    """Convert planar yaw angle (degrees) to quaternion (qx, qy, qz, qw)."""
    half = math.radians(float(yaw_deg)) * 0.5
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quaternion_to_yaw_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract planar yaw angle (degrees) from quaternion (qx, qy, qz, qw)."""
    siny_cosp = 2.0 * (float(qw) * float(qz) + float(qx) * float(qy))
    cosy_cosp = 1.0 - 2.0 * (float(qy) * float(qy) + float(qz) * float(qz))
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def _extract_pose_tuple(pose: Any) -> tuple[float, float, float]:
    if isinstance(pose, dict):
        return (
            float(pose.get("x", 0.0)),
            float(pose.get("y", 0.0)),
            float(pose.get("yaw_deg", 0.0)),
        )
    if isinstance(pose, (list, tuple)) and len(pose) >= 3:
        return (float(pose[0]), float(pose[1]), float(pose[2]))
    return (
        float(getattr(pose, "x", 0.0)),
        float(getattr(pose, "y", 0.0)),
        float(getattr(pose, "yaw_deg", 0.0)),
    )


def lidar_points_to_laserscan_dict(
    lidar_points: Sequence[Any],
    pose: Any,
    *,
    num_rays: int = DEFAULT_NUM_RAYS,
    range_min: float = DEFAULT_RANGE_MIN_M,
    range_max: float = DEFAULT_RANGE_MAX_M,
    frame_id: str = "lidar_link",
    lidar_offset_xy: tuple[float, float] = (0.24, 0.0),
) -> dict[str, Any]:
    """Convert 90-ray CleanBot world `[wx, wy]` points (or raw ranges) to LaserScan fields.

    Produces a uniform 360-degree scan spanning `[-pi, +pi - angle_increment]` in `lidar_link`.
    """
    n = max(1, int(num_rays))
    angle_min = -math.pi
    angle_increment = (2.0 * math.pi) / float(n)
    angle_max = angle_min + angle_increment * (n - 1)
    r_min = float(range_min)
    r_max = float(range_max)

    ranges: list[float] = [float("inf")] * n
    ox, oy, yaw_deg = _extract_pose_tuple(pose)
    yaw_rad = math.radians(yaw_deg)
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    lx = ox + lidar_offset_xy[0] * cos_y - lidar_offset_xy[1] * sin_y
    ly = oy + lidar_offset_xy[0] * sin_y + lidar_offset_xy[1] * cos_y

    if lidar_points:
        first = lidar_points[0]
        if isinstance(first, (int, float)):
            # Direct range array (assume rays start at 0 rad or -pi rad aligned to length)
            m = len(lidar_points)
            for idx, val in enumerate(lidar_points):
                if val is None or not math.isfinite(float(val)):
                    continue
                r = float(val)
                if r < r_min or r > r_max:
                    continue
                # Map index [0..m-1] over 0..2*pi into [-pi..+pi) bin
                rel_ang = wrap_angle_rad((2.0 * math.pi * idx) / float(max(1, m)))
                bin_idx = int(round((rel_ang - angle_min) / angle_increment)) % n
                if r < ranges[bin_idx]:
                    ranges[bin_idx] = round(r, 4)
        else:
            # World-frame [[wx, wy], ...] points from MockCleanerAdapter / LiveCleanerController
            for pt in lidar_points:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    continue
                wx, wy = float(pt[0]), float(pt[1])
                dx = wx - lx
                dy = wy - ly
                dist = math.hypot(dx, dy)
                if not math.isfinite(dist) or dist < r_min or dist > r_max:
                    continue
                world_ang = math.atan2(dy, dx)
                rel_ang = wrap_angle_rad(world_ang - yaw_rad)
                bin_idx = int(round((rel_ang - angle_min) / angle_increment)) % n
                if dist < ranges[bin_idx]:
                    ranges[bin_idx] = round(dist, 4)

    return {
        "frame_id": str(frame_id),
        "angle_min": angle_min,
        "angle_max": angle_max,
        "angle_increment": angle_increment,
        "time_increment": 0.0,
        "scan_time": 0.1,
        "range_min": r_min,
        "range_max": r_max,
        "ranges": ranges,
    }


def state_packet_to_odom_dict(
    packet: dict[str, Any],
    *,
    odom_frame: str = "odom",
    base_frame: str = "base_footprint",
) -> dict[str, Any]:
    """Convert incoming UDP state packet into Odometry + TF dictionary."""
    pose = packet.get("pose", {})
    x, y, yaw_deg = _extract_pose_tuple(pose)
    qx, qy, qz, qw = yaw_deg_to_quaternion(yaw_deg)
    vx = float(packet.get("vx", 0.0))
    wz = float(packet.get("wz", 0.0))
    return {
        "frame_id": str(odom_frame),
        "child_frame_id": str(base_frame),
        "position": {"x": x, "y": y, "z": 0.0},
        "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
        "linear_velocity": {"x": vx, "y": 0.0, "z": 0.0},
        "angular_velocity": {"x": 0.0, "y": 0.0, "z": wz},
        "yaw_deg": yaw_deg,
    }


def goal_to_pose_stamped_dict(
    goal: dict[str, Any],
    *,
    frame_id: str = "map",
) -> dict[str, Any] | None:
    """Convert goal fields from UDP packet to PoseStamped dictionary."""
    if not isinstance(goal, dict):
        return None
    gx = goal.get("goal_x", goal.get("x"))
    gy = goal.get("goal_y", goal.get("y"))
    if gx is None or gy is None:
        return None
    gyaw = float(goal.get("goal_yaw_deg", goal.get("yaw_deg", 0.0)))
    qx, qy, qz, qw = yaw_deg_to_quaternion(gyaw)
    return {
        "frame_id": str(frame_id),
        "position": {"x": float(gx), "y": float(gy), "z": 0.0},
        "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
        "yaw_deg": gyaw,
    }


def build_reply_packet(
    *,
    vx: float,
    wz: float,
    status: str = "idle",
    planner_path: Sequence[Sequence[float]] | None = None,
    seq: int = 0,
    bridge_domain: int = DEFAULT_BRIDGE_DOMAIN_ID,
    nav2_domain: int = DEFAULT_NAV2_DOMAIN_ID,
    relay_alive: bool = True,
    timestamp_s: float | None = None,
) -> dict[str, Any]:
    """Build outbound UDP JSON reply sent from WSL2 relay back to Windows."""
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    clamped_vx = max(-DEFAULT_MAX_VX_MPS, min(DEFAULT_MAX_VX_MPS, float(vx)))
    clamped_wz = max(-DEFAULT_MAX_WZ_RPS, min(DEFAULT_MAX_WZ_RPS, float(wz)))
    path_out: list[list[float]] = []
    if planner_path:
        for pt in list(planner_path)[:64]:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                path_out.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
    return {
        "type": "nav2_cmd",
        "seq": int(seq),
        "wsl_relay_alive": bool(relay_alive),
        "cmd_vel": {
            "vx": round(clamped_vx, 4),
            "wz": round(clamped_wz, 4),
        },
        "nav2_status": str(status),
        "planner_path": path_out,
        "ros_domain_bridge": int(bridge_domain),
        "ros_domain_nav2": int(nav2_domain),
        "heartbeat_ts": round(ts, 4),
    }


def build_probe_reply_packet(
    *,
    bridge_domain: int = DEFAULT_BRIDGE_DOMAIN_ID,
    nav2_domain: int = DEFAULT_NAV2_DOMAIN_ID,
    nav2_status: str = "idle",
    ros_connected: bool = True,
    seq: int = 0,
    timestamp_s: float | None = None,
) -> dict[str, Any]:
    """Build outbound UDP JSON pong packet answering a Windows probe request."""
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    return {
        "type": "pong",
        "seq": int(seq),
        "wsl_relay_alive": True,
        "ros_connected": bool(ros_connected),
        "nav2_status": str(nav2_status),
        "ros_domain_bridge": int(bridge_domain),
        "ros_domain_nav2": int(nav2_domain),
        "heartbeat_ts": round(ts, 4),
    }


def parse_udp_packet(raw: bytes) -> dict[str, Any] | None:
    """Safely decode an incoming UTF-8 JSON UDP datagram."""
    try:
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def validate_domains(bridge_domain: int, nav2_domain: int) -> None:
    """Enforce CleanBot S1 domain isolation (46/47; never go2-inspection 44/45)."""
    for label, dom in (("bridge_domain", bridge_domain), ("nav2_domain", nav2_domain)):
        if int(dom) in FORBIDDEN_GO2_DOMAINS:
            raise ValueError(
                f"{label}={dom} collides with go2-inspection (44/45); "
                f"use {DEFAULT_BRIDGE_DOMAIN_ID} and {DEFAULT_NAV2_DOMAIN_ID}."
            )
    if int(bridge_domain) == int(nav2_domain):
        raise ValueError("bridge_domain and nav2_domain must be distinct (default 46 and 47).")


def run_ros2_relay(
    *,
    listen_host: str = DEFAULT_LISTEN_HOST,
    listen_port: int = DEFAULT_LISTEN_PORT,
    reply_host: str = DEFAULT_REPLY_HOST,
    reply_port: int = DEFAULT_REPLY_PORT,
    bridge_domain: int = DEFAULT_BRIDGE_DOMAIN_ID,
    nav2_domain: int = DEFAULT_NAV2_DOMAIN_ID,
) -> int:
    """Run the live ROS 2 Humble relay node inside WSL2 Ubuntu-22.04."""
    validate_domains(bridge_domain, nav2_domain)

    import rclpy  # type: ignore
    from geometry_msgs.msg import PoseStamped, TransformStamped, Twist  # type: ignore
    from nav_msgs.msg import Odometry, Path as RosPath  # type: ignore
    from rclpy.qos import qos_profile_sensor_data  # type: ignore
    from sensor_msgs.msg import JointState, LaserScan  # type: ignore
    from tf2_msgs.msg import TFMessage  # type: ignore

    os.environ["ROS_DOMAIN_ID"] = str(int(nav2_domain))
    rclpy.init(args=[])
    node = rclpy.create_node("cleanbot_wsl_relay")

    scan_pub = node.create_publisher(LaserScan, "/perception/scan", qos_profile_sensor_data)
    odom_pub = node.create_publisher(Odometry, "/base/odom", 10)
    tf_pub = node.create_publisher(TFMessage, "/tf", 50)
    joint_pub = node.create_publisher(JointState, "/joint_states", 10)
    goal_pub = node.create_publisher(PoseStamped, "/goal_pose", 10)

    state_lock = threading.Lock()
    shared: dict[str, Any] = {
        "cmd_vx": 0.0,
        "cmd_wz": 0.0,
        "cmd_ts": 0.0,
        "nav2_status": "idle",
        "planner_path": [],
        "last_goal": None,
        "last_goal_pub_ts": 0.0,
        "last_pose": (0.0, 0.0, 0.0),
        "last_reply_addr": (reply_host, int(reply_port)),
        "wheel_angle": 0.0,
        "auger_angle": 0.0,
        "chute_rad": 0.0,
        "last_step_t": time.monotonic(),
        "seq": 0,
    }

    def _on_cmd_vel(msg: Any) -> None:
        with state_lock:
            shared["cmd_vx"] = float(msg.linear.x)
            shared["cmd_wz"] = float(msg.angular.z)
            shared["cmd_ts"] = time.monotonic()
            if abs(shared["cmd_vx"]) > 0.01 or abs(shared["cmd_wz"]) > 0.01:
                shared["nav2_status"] = "navigating"

    def _on_plan(msg: Any) -> None:
        pts: list[list[float]] = []
        poses = getattr(msg, "poses", []) or []
        stride = max(1, len(poses) // 48)
        for p in poses[::stride]:
            pts.append([round(float(p.pose.position.x), 3), round(float(p.pose.position.y), 3)])
        if poses:
            last = poses[-1].pose.position
            end_pt = [round(float(last.x), 3), round(float(last.y), 3)]
            if not pts or pts[-1] != end_pt:
                pts.append(end_pt)
        with state_lock:
            shared["planner_path"] = pts

    node.create_subscription(Twist, "/cmd_vel", _on_cmd_vel, 10)
    node.create_subscription(Twist, "/base/cmd_vel", _on_cmd_vel, 10)
    node.create_subscription(RosPath, "/plan", _on_plan, 5)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((listen_host, int(listen_port)))
    sock.settimeout(0.05)

    stop_event = threading.Event()

    def _send_reply(addr: tuple[str, int], payload: dict[str, Any]) -> None:
        try:
            sock.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), addr)
        except OSError:
            pass

    def _publish_state(pkt: dict[str, Any]) -> None:
        now_msg = node.get_clock().now().to_msg()
        odom_d = state_packet_to_odom_dict(pkt)

        # 1. Publish /base/odom
        odom_msg = Odometry()
        odom_msg.header.stamp = now_msg
        odom_msg.header.frame_id = odom_d["frame_id"]
        odom_msg.child_frame_id = odom_d["child_frame_id"]
        odom_msg.pose.pose.position.x = odom_d["position"]["x"]
        odom_msg.pose.pose.position.y = odom_d["position"]["y"]
        odom_msg.pose.pose.position.z = 0.0
        odom_msg.pose.pose.orientation.x = odom_d["orientation"]["x"]
        odom_msg.pose.pose.orientation.y = odom_d["orientation"]["y"]
        odom_msg.pose.pose.orientation.z = odom_d["orientation"]["z"]
        odom_msg.pose.pose.orientation.w = odom_d["orientation"]["w"]
        odom_msg.twist.twist.linear.x = odom_d["linear_velocity"]["x"]
        odom_msg.twist.twist.angular.z = odom_d["angular_velocity"]["z"]
        odom_pub.publish(odom_msg)

        # 2. Publish TF odom -> base_footprint
        tf_item = TransformStamped()
        tf_item.header.stamp = now_msg
        tf_item.header.frame_id = odom_d["frame_id"]
        tf_item.child_frame_id = odom_d["child_frame_id"]
        tf_item.transform.translation.x = odom_d["position"]["x"]
        tf_item.transform.translation.y = odom_d["position"]["y"]
        tf_item.transform.translation.z = 0.0
        tf_item.transform.rotation.x = odom_d["orientation"]["x"]
        tf_item.transform.rotation.y = odom_d["orientation"]["y"]
        tf_item.transform.rotation.z = odom_d["orientation"]["z"]
        tf_item.transform.rotation.w = odom_d["orientation"]["w"]
        tf_msg = TFMessage()
        tf_msg.transforms = [tf_item]
        tf_pub.publish(tf_msg)

        # 3. Publish /perception/scan
        lidar_pts = pkt.get("lidar_points", [])
        scan_d = lidar_points_to_laserscan_dict(lidar_pts, pkt.get("pose", {}))
        scan_msg = LaserScan()
        scan_msg.header.stamp = now_msg
        scan_msg.header.frame_id = scan_d["frame_id"]
        scan_msg.angle_min = scan_d["angle_min"]
        scan_msg.angle_max = scan_d["angle_max"]
        scan_msg.angle_increment = scan_d["angle_increment"]
        scan_msg.time_increment = scan_d["time_increment"]
        scan_msg.scan_time = scan_d["scan_time"]
        scan_msg.range_min = scan_d["range_min"]
        scan_msg.range_max = scan_d["range_max"]
        scan_msg.ranges = scan_d["ranges"]
        scan_pub.publish(scan_msg)

        # 4. Publish /joint_states for wheels, auger, and chute
        now_m = time.monotonic()
        with state_lock:
            dt = max(0.0, min(0.5, now_m - shared["last_step_t"]))
            shared["last_step_t"] = now_m
            shared["wheel_angle"] = (shared["wheel_angle"] + (odom_d["linear_velocity"]["x"] / 0.19) * dt) % (2.0 * math.pi)
            if abs(odom_d["linear_velocity"]["x"]) > 0.03:
                shared["auger_angle"] = (shared["auger_angle"] + 12.0 * dt) % (2.0 * math.pi)
            chute_deg = float(pkt.get("chute_angle_deg", math.degrees(shared["chute_rad"])))
            shared["chute_rad"] = math.radians(max(-75.0, min(75.0, chute_deg)))
            w_ang = shared["wheel_angle"]
            a_ang = shared["auger_angle"]
            c_rad = shared["chute_rad"]
            shared["last_pose"] = (odom_d["position"]["x"], odom_d["position"]["y"], odom_d["yaw_deg"])

        js = JointState()
        js.header.stamp = now_msg
        js.name = [
            "front_left_wheel_joint",
            "front_right_wheel_joint",
            "rear_left_wheel_joint",
            "rear_right_wheel_joint",
            "auger_joint",
            "chute_joint",
        ]
        js.position = [w_ang, w_ang, w_ang, w_ang, a_ang, c_rad]
        joint_pub.publish(js)

        # 5. Publish /goal_pose when goal changes significantly
        goal_d = goal_to_pose_stamped_dict(pkt)
        if goal_d is not None:
            gx, gy, gyaw = goal_d["position"]["x"], goal_d["position"]["y"], goal_d["yaw_deg"]
            px, py = odom_d["position"]["x"], odom_d["position"]["y"]
            dist_to_goal = math.hypot(gx - px, gy - py)
            publish_goal = False
            with state_lock:
                prev = shared["last_goal"]
                goal_changed = prev is None or math.hypot(gx - prev[0], gy - prev[1]) > 0.08 or abs(gyaw - prev[2]) > 5.0
                no_recent_cmd = (now_m - shared["cmd_ts"]) > 1.5
                need_retry = (dist_to_goal > 0.28) and no_recent_cmd and ((now_m - shared["last_goal_pub_ts"]) >= 2.0)
                if goal_changed or need_retry:
                    shared["last_goal"] = (gx, gy, gyaw)
                    shared["last_goal_pub_ts"] = now_m
                    publish_goal = True
                if dist_to_goal <= 0.28:
                    shared["nav2_status"] = "succeeded"
                elif publish_goal:
                    shared["nav2_status"] = "navigating"
            if publish_goal:
                goal_msg = PoseStamped()
                goal_msg.header.stamp = now_msg
                goal_msg.header.frame_id = goal_d["frame_id"]
                goal_msg.pose.position.x = gx
                goal_msg.pose.position.y = gy
                goal_msg.pose.position.z = 0.0
                goal_msg.pose.orientation.x = goal_d["orientation"]["x"]
                goal_msg.pose.orientation.y = goal_d["orientation"]["y"]
                goal_msg.pose.orientation.z = goal_d["orientation"]["z"]
                goal_msg.pose.orientation.w = goal_d["orientation"]["w"]
                goal_pub.publish(goal_msg)

    def _udp_rx_loop() -> None:
        while not stop_event.is_set():
            try:
                raw, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            pkt = parse_udp_packet(raw)
            if pkt is None:
                continue
            target_port = int(pkt.get("reply_port", reply_port))
            target_addr = (addr[0], target_port)
            pkt_type = str(pkt.get("type", "state")).lower()
            with state_lock:
                shared["last_reply_addr"] = target_addr
                shared["seq"] += 1
                seq_now = shared["seq"]

            if pkt_type == "probe":
                with state_lock:
                    status_now = shared["nav2_status"]
                pong = build_probe_reply_packet(
                    bridge_domain=bridge_domain,
                    nav2_domain=nav2_domain,
                    nav2_status=status_now,
                    ros_connected=True,
                    seq=seq_now,
                )
                _send_reply(target_addr, pong)
                continue

            _publish_state(pkt)

            now_m = time.monotonic()
            with state_lock:
                fresh = (now_m - shared["cmd_ts"]) <= 0.6
                vx_out = shared["cmd_vx"] if fresh else 0.0
                wz_out = shared["cmd_wz"] if fresh else 0.0
                status_out = shared["nav2_status"]
                path_out = list(shared["planner_path"])
            reply = build_reply_packet(
                vx=vx_out,
                wz=wz_out,
                status=status_out,
                planner_path=path_out,
                seq=seq_now,
                bridge_domain=bridge_domain,
                nav2_domain=nav2_domain,
                relay_alive=True,
            )
            _send_reply(target_addr, reply)

    rx_thread = threading.Thread(target=_udp_rx_loop, name="cleanbot-wsl-udp-rx", daemon=True)
    rx_thread.start()

    print(
        f"[CleanBot S1 Relay] Ready on UDP {listen_host}:{listen_port} -> reply :{reply_port} "
        f"(bridge_domain={bridge_domain}, nav2_domain={nav2_domain})",
        file=sys.stderr,
        flush=True,
    )

    if not sys.platform.startswith("win"):
        signal.signal(signal.SIGTERM, lambda _s, _f: stop_event.set())

    try:
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        sock.close()
        rx_thread.join(timeout=1.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CleanBot S1 Windows <-> WSL2 ROS 2 Humble Relay")
    parser.add_argument("--listen-host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--listen-port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--reply-host", default=DEFAULT_REPLY_HOST)
    parser.add_argument("--reply-port", type=int, default=DEFAULT_REPLY_PORT)
    parser.add_argument("--bridge-domain", type=int, default=DEFAULT_BRIDGE_DOMAIN_ID)
    parser.add_argument("--nav2-domain", type=int, default=DEFAULT_NAV2_DOMAIN_ID)
    args = parser.parse_args(argv)
    return run_ros2_relay(
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        reply_host=args.reply_host,
        reply_port=args.reply_port,
        bridge_domain=args.bridge_domain,
        nav2_domain=args.nav2_domain,
    )


if __name__ == "__main__":
    raise SystemExit(main())
