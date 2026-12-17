"""Windows <-> WSL2 ROS 2 Humble Nav2 UDP/JSON Bridge with Graceful Python A* Fallback.

Provides low-latency UDP/JSON communication between the Windows CleanBot S1 backend/HAL
and the WSL2 Ubuntu-22.04 ROS 2 Humble relay (`tools/ros/wsl_cleanbot_relay.py`):
  - Dedicated CleanBot S1 ROS domains:
      * Bridge / Relay: ROS_DOMAIN_ID=46
      * Nav2 / SLAM:    ROS_DOMAIN_ID=47
      (Strictly isolated from go2-inspection 44/45.)
  - Dedicated CleanBot S1 UDP ports:
      * Windows -> WSL2: 19610 (90-ray LiDAR, odometry, goal, crowd/obstacle metadata)
      * WSL2 -> Windows: 19611 (cmd_vel, nav2_status, planner_path, heartbeat)
  - Graceful fallback: whenever WSL2 Nav2 is offline or cmd_vel goes stale,
    `compute_cmd_vel(...)` seamlessly falls back to `fallback_fn` or the built-in
    Python A* (`planner.obstacle_avoidance.ObstacleAvoider`) controller.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

try:
    from planner.obstacle_avoidance import ObstacleAvoider
except Exception:  # pragma: no cover - fallback when planner package is unavailable
    from mission._fallbacks import ObstacleAvoider  # type: ignore

from mission._fallbacks import load_site_config


CLEANBOT_ROS_DOMAIN_BRIDGE = 46
CLEANBOT_ROS_DOMAIN_NAV2 = 47
FORBIDDEN_GO2_DOMAINS = frozenset({44, 45})

DEFAULT_NAV2_HOST = "127.0.0.1"
DEFAULT_NAV2_LISTEN_HOST = "0.0.0.0"
DEFAULT_NAV2_TX_PORT = 19610
DEFAULT_NAV2_RX_PORT = 19611

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _detect_running_wsl_ip(distro: str = "Ubuntu-22.04", timeout_s: float = 0.8) -> str | None:
    """Detect running WSL2 NAT IPv4 on Windows without ever booting a stopped distro."""
    if not sys.platform.startswith("win"):
        return None
    try:
        proc = subprocess.run(
            ["wsl.exe", "--list", "--running", "-q"],
            capture_output=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        raw = proc.stdout
        text = raw.decode("utf-16-le", errors="ignore") if b"\x00" in raw else raw.decode("utf-8", errors="ignore")
        running = [line.strip().lstrip("\ufeff") for line in text.splitlines() if line.strip()]
        if not running:
            return None
        chosen = distro if distro in running else next(
            (d for d in running if "docker" not in d.lower()),
            running[0],
        )
        ip_proc = subprocess.run(
            ["wsl.exe", "-d", chosen, "--", "hostname", "-I"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if ip_proc.returncode != 0:
            return None
        match = _IPV4_RE.search(ip_proc.stdout or "")
        if match:
            ip = match.group(0)
            if ip != "127.0.0.1":
                return ip
    except Exception:
        return None
    return None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw and raw.lstrip("-").isdigit():
        return int(raw)
    return int(default)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _wrap_angle_rad(angle_rad: float) -> float:
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_pose(pose: Any) -> dict[str, float]:
    if isinstance(pose, dict):
        return {
            "x": round(float(pose.get("x", 0.0)), 4),
            "y": round(float(pose.get("y", 0.0)), 4),
            "yaw_deg": round(float(pose.get("yaw_deg", 0.0)), 2),
        }
    if isinstance(pose, (list, tuple)) and len(pose) >= 3:
        return {
            "x": round(float(pose[0]), 4),
            "y": round(float(pose[1]), 4),
            "yaw_deg": round(float(pose[2]), 2),
        }
    return {
        "x": round(float(getattr(pose, "x", 0.0)), 4),
        "y": round(float(getattr(pose, "y", 0.0)), 4),
        "yaw_deg": round(float(getattr(pose, "yaw_deg", 0.0)), 2),
    }


def _normalize_goal(goal: Any) -> dict[str, float] | None:
    if goal is None:
        return None
    if isinstance(goal, dict):
        gx = goal.get("goal_x", goal.get("x"))
        gy = goal.get("goal_y", goal.get("y"))
        if gx is None or gy is None:
            return None
        gyaw = goal.get("goal_yaw_deg", goal.get("yaw_deg", 0.0))
        return {
            "goal_x": round(float(gx), 4),
            "goal_y": round(float(gy), 4),
            "goal_yaw_deg": round(float(gyaw if gyaw is not None else 0.0), 2),
        }
    if isinstance(goal, (list, tuple)) and len(goal) >= 2:
        gyaw = float(goal[2]) if len(goal) >= 3 and goal[2] is not None else 0.0
        return {
            "goal_x": round(float(goal[0]), 4),
            "goal_y": round(float(goal[1]), 4),
            "goal_yaw_deg": round(gyaw, 2),
        }
    gx = getattr(goal, "x", None)
    gy = getattr(goal, "y", None)
    if gx is None or gy is None:
        return None
    gyaw = getattr(goal, "yaw_deg", 0.0)
    return {
        "goal_x": round(float(gx), 4),
        "goal_y": round(float(gy), 4),
        "goal_yaw_deg": round(float(gyaw if gyaw is not None else 0.0), 2),
    }


def _normalize_lidar(lidar_points: Sequence[Any] | None) -> list[Any]:
    if not lidar_points:
        return []
    out: list[Any] = []
    for pt in list(lidar_points)[:180]:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
        elif isinstance(pt, (int, float)) and math.isfinite(float(pt)):
            out.append(round(float(pt), 3))
    return out


@dataclass
class Ros2Nav2BridgeConfig:
    """Configuration for Windows <-> WSL2 ROS 2 Nav2 UDP/JSON bridge."""

    remote_host: str = DEFAULT_NAV2_HOST
    remote_port: int = DEFAULT_NAV2_TX_PORT
    listen_host: str = DEFAULT_NAV2_LISTEN_HOST
    listen_port: int = DEFAULT_NAV2_RX_PORT
    ros_domain_bridge: int = CLEANBOT_ROS_DOMAIN_BRIDGE
    ros_domain_nav2: int = CLEANBOT_ROS_DOMAIN_NAV2
    heartbeat_timeout_s: float = 1.5
    cmd_vel_max_age_s: float = 0.6
    site_id: str = "street_plaza"
    max_vx_mps: float = 1.85
    max_wz_rps: float = 2.20
    default_cruise_vx_mps: float = 1.15
    pedestrian_stop_distance_m: float = 1.4
    nav2_closed_loop: bool = False

    @classmethod
    def from_env(cls, *, site_id: str = "street_plaza") -> "Ros2Nav2BridgeConfig":
        return cls(
            remote_host=os.environ.get("CLEANBOT_NAV2_HOST", DEFAULT_NAV2_HOST).strip() or DEFAULT_NAV2_HOST,
            remote_port=_env_int("CLEANBOT_NAV2_TX_PORT", DEFAULT_NAV2_TX_PORT),
            listen_host=DEFAULT_NAV2_LISTEN_HOST,
            listen_port=_env_int("CLEANBOT_NAV2_RX_PORT", DEFAULT_NAV2_RX_PORT),
            ros_domain_bridge=_env_int("CLEANBOT_BRIDGE_DOMAIN_ID", CLEANBOT_ROS_DOMAIN_BRIDGE),
            ros_domain_nav2=_env_int("CLEANBOT_NAV2_DOMAIN_ID", CLEANBOT_ROS_DOMAIN_NAV2),
            site_id=site_id,
            nav2_closed_loop=_env_bool("CLEANBOT_NAV2_CLOSED_LOOP", False),
        )

    def validate(self) -> None:
        for label, dom in (("ros_domain_bridge", self.ros_domain_bridge), ("ros_domain_nav2", self.ros_domain_nav2)):
            if int(dom) in FORBIDDEN_GO2_DOMAINS:
                raise ValueError(
                    f"{label}={dom} overlaps go2-inspection (44/45); "
                    f"CleanBot S1 must use {CLEANBOT_ROS_DOMAIN_BRIDGE}/{CLEANBOT_ROS_DOMAIN_NAV2}."
                )
        if int(self.ros_domain_bridge) == int(self.ros_domain_nav2):
            raise ValueError("ros_domain_bridge and ros_domain_nav2 must be distinct.")


class Ros2Nav2Bridge:
    """UDP/JSON bridge to WSL2 ROS 2 Humble Nav2 + SLAM with Python A* fallback."""

    def __init__(
        self,
        config: Ros2Nav2BridgeConfig | None = None,
        *,
        nav2_closed_loop: bool | None = None,
    ) -> None:
        self.cfg = config or Ros2Nav2BridgeConfig.from_env()
        if nav2_closed_loop is not None:
            self.cfg.nav2_closed_loop = bool(nav2_closed_loop)
        self.cfg.validate()

        self._lock = threading.RLock()
        self._nav2_closed_loop: bool = bool(self.cfg.nav2_closed_loop)
        self._sock: socket.socket | None = None
        self._local_port: int = int(self.cfg.listen_port)
        self._effective_remote_host: str = str(self.cfg.remote_host)
        self._running = False
        self._stop_event = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._reply_event = threading.Event()

        self._seq: int = 0
        self._tx_count: int = 0
        self._rx_count: int = 0
        self._last_rx_mono: float | None = None
        self._last_heartbeat_ts: float | None = None
        self._last_cmd_mono: float | None = None
        self._last_cmd_vel: tuple[float, float] = (0.0, 0.0)
        self._nav2_status: str = "offline"
        self._planner_path: list[list[float]] = []
        self._remote_bridge_domain: int = int(self.cfg.ros_domain_bridge)
        self._remote_nav2_domain: int = int(self.cfg.ros_domain_nav2)
        self._last_error: str | None = None

        self._avoider_site_id: str | None = None
        self._avoider: ObstacleAvoider | None = None

    def __enter__(self) -> "Ros2Nav2Bridge":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def local_port(self) -> int:
        with self._lock:
            return int(self._local_port)

    @property
    def nav2_closed_loop(self) -> bool:
        with self._lock:
            return bool(self._nav2_closed_loop)

    def set_nav2_closed_loop(self, enabled: bool) -> bool:
        """Enable/disable direct closed-loop Nav2 `/cmd_vel` streaming into Isaac Sim."""
        with self._lock:
            self._nav2_closed_loop = bool(enabled)
            self.cfg.nav2_closed_loop = self._nav2_closed_loop
            return self._nav2_closed_loop

    def start(self) -> bool:
        """Bind UDP socket and start background receiver thread."""
        with self._lock:
            if self._running and self._sock is not None:
                return True
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((self.cfg.listen_host, int(self.cfg.listen_port)))
            except OSError:
                # Fall back to an ephemeral port if the default RX port is busy
                sock.bind((self.cfg.listen_host, 0))
            sock.settimeout(0.05)
            self._sock = sock
            self._local_port = int(sock.getsockname()[1])
            self._stop_event.clear()
            self._running = True
            self._rx_thread = threading.Thread(
                target=self._rx_loop,
                name="cleanbot-ros2-nav2-rx",
                daemon=True,
            )
            self._rx_thread.start()
            return True

    def stop(self) -> None:
        """Stop background listener thread and close UDP socket."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            sock = self._sock
            self._sock = None
            thread = self._rx_thread
            self._rx_thread = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def close(self) -> None:
        """Alias for stop() to release socket & thread resources cleanly."""
        self.stop()

    def _apply_incoming_packet(self, pkt: dict[str, Any], rx_mono: float) -> None:
        with self._lock:
            self._rx_count += 1
            self._last_rx_mono = rx_mono
            self._last_error = None
            if "heartbeat_ts" in pkt:
                try:
                    self._last_heartbeat_ts = float(pkt["heartbeat_ts"])
                except (TypeError, ValueError):
                    pass
            if "ros_domain_bridge" in pkt:
                try:
                    self._remote_bridge_domain = int(pkt["ros_domain_bridge"])
                except (TypeError, ValueError):
                    pass
            if "ros_domain_nav2" in pkt:
                try:
                    self._remote_nav2_domain = int(pkt["ros_domain_nav2"])
                except (TypeError, ValueError):
                    pass
            status = str(pkt.get("nav2_status", "")).strip().lower()
            if status in ("idle", "navigating", "succeeded", "aborted", "offline"):
                self._nav2_status = status
            elif self._nav2_status == "offline":
                self._nav2_status = "idle"

            cmd = pkt.get("cmd_vel")
            if isinstance(cmd, dict) and ("vx" in cmd or "wz" in cmd):
                vx = max(-self.cfg.max_vx_mps, min(self.cfg.max_vx_mps, float(cmd.get("vx", 0.0))))
                wz = max(-self.cfg.max_wz_rps, min(self.cfg.max_wz_rps, float(cmd.get("wz", 0.0))))
                self._last_cmd_vel = (round(vx, 4), round(wz, 4))
                self._last_cmd_mono = rx_mono

            raw_path = pkt.get("planner_path")
            if isinstance(raw_path, list):
                parsed: list[list[float]] = []
                for pt in raw_path[:128]:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        parsed.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
                self._planner_path = parsed

            self._reply_event.set()

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                raw, _addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except ConnectionResetError:
                # Windows raises WinError 10054 after UDP send to a closed localhost port
                continue
            except OSError:
                break
            try:
                pkt = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            if isinstance(pkt, dict):
                self._apply_incoming_packet(pkt, time.monotonic())

    def is_connected(self) -> bool:
        """Return True iff the WSL2 relay responded within heartbeat_timeout_s."""
        with self._lock:
            if self._last_rx_mono is None:
                return False
            age = time.monotonic() - self._last_rx_mono
            return age <= float(self.cfg.heartbeat_timeout_s) and self._nav2_status != "offline"

    def _candidate_probe_hosts(self) -> list[str]:
        hosts: list[str] = [self._effective_remote_host]
        if self.cfg.remote_host not in hosts:
            hosts.append(self.cfg.remote_host)
        if (
            self.cfg.remote_host == DEFAULT_NAV2_HOST
            and int(self.cfg.remote_port) == DEFAULT_NAV2_TX_PORT
            and not os.environ.get("CLEANBOT_NAV2_HOST", "").strip()
        ):
            wsl_ip = _detect_running_wsl_ip()
            if wsl_ip and wsl_ip not in hosts:
                hosts.append(wsl_ip)
        return hosts

    def probe(self, timeout_s: float = 0.25) -> dict[str, Any]:
        """Actively probe the WSL2 ROS 2 Nav2 relay and report connection status."""
        timeout = max(0.05, float(timeout_s))
        t0 = time.monotonic()
        with self._lock:
            running = self._running and self._sock is not None

        candidate_hosts = [self._effective_remote_host]
        if self.cfg.remote_host not in candidate_hosts:
            candidate_hosts.append(self.cfg.remote_host)

        def _probe_single_host(target_host: str, per_timeout: float) -> tuple[bool, float | None, str | None]:
            with self._lock:
                self._seq += 1
                seq = self._seq
            if running:
                self._reply_event.clear()
                payload = {
                    "type": "probe",
                    "seq": seq,
                    "reply_port": self.local_port,
                    "ros_domain_bridge": int(self.cfg.ros_domain_bridge),
                    "ros_domain_nav2": int(self.cfg.ros_domain_nav2),
                    "timestamp_s": round(time.time(), 4),
                }
                try:
                    assert self._sock is not None
                    self._sock.sendto(
                        json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                        (target_host, int(self.cfg.remote_port)),
                    )
                    with self._lock:
                        self._tx_count += 1
                except OSError as exc:
                    return (False, None, str(exc))

                got = self._reply_event.wait(timeout=per_timeout)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2) if got else None
                connected = bool(got and self.is_connected())
                return (
                    connected,
                    latency_ms,
                    None if connected else "WSL2 ROS 2 Nav2 relay did not respond to UDP probe",
                )

            # Standalone probe without persistent background socket/thread
            temp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                bind_host = self.cfg.listen_host if target_host == "127.0.0.1" else "0.0.0.0"
                temp_sock.bind((bind_host, 0))
                temp_port = int(temp_sock.getsockname()[1])
                temp_sock.settimeout(per_timeout)
                payload = {
                    "type": "probe",
                    "seq": seq,
                    "reply_port": temp_port,
                    "ros_domain_bridge": int(self.cfg.ros_domain_bridge),
                    "ros_domain_nav2": int(self.cfg.ros_domain_nav2),
                    "timestamp_s": round(time.time(), 4),
                }
                temp_sock.sendto(
                    json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                    (target_host, int(self.cfg.remote_port)),
                )
                deadline = time.monotonic() + per_timeout
                while time.monotonic() < deadline:
                    remaining = max(0.01, deadline - time.monotonic())
                    temp_sock.settimeout(remaining)
                    try:
                        raw, _addr = temp_sock.recvfrom(65535)
                    except ConnectionResetError:
                        break
                    except socket.timeout:
                        break
                    try:
                        pkt = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    if isinstance(pkt, dict):
                        self._apply_incoming_packet(pkt, time.monotonic())
                        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                        return (True, latency_ms, None)
                return (False, None, "WSL2 ROS 2 Nav2 relay unreachable")
            except OSError as exc:
                return (False, None, str(exc))
            finally:
                try:
                    temp_sock.close()
                except OSError:
                    pass

        last_err: str | None = None
        for host_try in candidate_hosts:
            ok, lat, err = _probe_single_host(host_try, timeout)
            if ok:
                with self._lock:
                    self._effective_remote_host = host_try
                    self._last_error = None
                return self._build_probe_result(connected=True, latency_ms=lat, error=None)
            last_err = err

        # On Windows WSL2 NAT mode, 127.0.0.1 does not forward UDP: auto-discover running WSL2 eth0 IP
        if (
            self.cfg.remote_host == DEFAULT_NAV2_HOST
            and int(self.cfg.remote_port) == DEFAULT_NAV2_TX_PORT
            and not os.environ.get("CLEANBOT_NAV2_HOST", "").strip()
        ):
            wsl_ip = _detect_running_wsl_ip()
            if wsl_ip and wsl_ip not in candidate_hosts:
                ok, lat, err = _probe_single_host(wsl_ip, timeout)
                if ok:
                    with self._lock:
                        self._effective_remote_host = wsl_ip
                        self._last_error = None
                    return self._build_probe_result(connected=True, latency_ms=lat, error=None)
                last_err = err

        with self._lock:
            self._nav2_status = "offline"
            self._last_error = last_err or "WSL2 ROS 2 Nav2 relay unreachable"
        return self._build_probe_result(connected=False, latency_ms=None, error=self._last_error)

    def _build_probe_result(
        self,
        *,
        connected: bool,
        latency_ms: float | None,
        error: str | None,
    ) -> dict[str, Any]:
        with self._lock:
            age = (
                round(time.monotonic() - self._last_rx_mono, 3)
                if self._last_rx_mono is not None
                else None
            )
            return {
                "connected": bool(connected),
                "wsl_relay_alive": bool(connected),
                "ros_domain_bridge": int(self._remote_bridge_domain),
                "ros_domain_nav2": int(self._remote_nav2_domain),
                "remote_host": self._effective_remote_host,
                "remote_port": int(self.cfg.remote_port),
                "listen_port": int(self._local_port),
                "nav2_status": self._nav2_status if connected else "offline",
                "latency_ms": latency_ms,
                "last_heartbeat_age_s": age,
                "error": error,
            }

    def send_state_and_goal(
        self,
        pose: Any,
        vx: float,
        wz: float,
        lidar_points: Sequence[Any] | None,
        goal: Any = None,
        timestamp_s: float | None = None,
        *,
        crowd_pedestrians: Sequence[dict[str, Any]] | None = None,
        obstacles: Sequence[dict[str, Any]] | None = None,
        chute_angle_deg: float | None = None,
        site_id: str | None = None,
    ) -> bool:
        """Send 90-ray LiDAR scan, odometry, optional goal, and crowd metadata to WSL2 relay."""
        if not self._running or self._sock is None:
            self.start()
        with self._lock:
            self._seq += 1
            seq = self._seq
            sock = self._sock
            reply_port = self._local_port
        if sock is None:
            return False

        pose_d = _normalize_pose(pose)
        goal_d = _normalize_goal(goal)
        ts = time.time() if timestamp_s is None else float(timestamp_s)

        packet: dict[str, Any] = {
            "type": "state",
            "seq": seq,
            "reply_port": int(reply_port),
            "timestamp_s": round(ts, 4),
            "site_id": str(site_id or self.cfg.site_id),
            "pose": pose_d,
            "vx": round(float(vx), 4),
            "wz": round(float(wz), 4),
            "lidar_points": _normalize_lidar(lidar_points),
            "crowd_count": len(crowd_pedestrians) if crowd_pedestrians else 0,
            "pedestrians": list(crowd_pedestrians)[:8] if crowd_pedestrians else [],
            "obstacles": list(obstacles)[:16] if obstacles else [],
        }
        if chute_angle_deg is not None:
            packet["chute_angle_deg"] = round(float(chute_angle_deg), 2)
        if goal_d is not None:
            packet.update(goal_d)

        try:
            raw = json.dumps(packet, separators=(",", ":")).encode("utf-8")
            sock.sendto(raw, (self._effective_remote_host, int(self.cfg.remote_port)))
            with self._lock:
                self._tx_count += 1
            return True
        except OSError as exc:
            with self._lock:
                self._last_error = str(exc)
            return False

    def get_cmd_vel(self, max_age_s: float | None = None) -> tuple[float, float] | None:
        """Return latest `(vx, wz)` from WSL2 Nav2 if fresh within `max_age_s`, else None."""
        limit = float(self.cfg.cmd_vel_max_age_s if max_age_s is None else max_age_s)
        with self._lock:
            if self._last_cmd_mono is None:
                return None
            if (time.monotonic() - self._last_cmd_mono) > max(0.01, limit):
                return None
            if not self.is_connected():
                return None
            return self._last_cmd_vel

    def _get_avoider(self, site_id: str) -> ObstacleAvoider:
        with self._lock:
            if self._avoider is None or self._avoider_site_id != site_id:
                site_cfg = load_site_config(site_id)
                self._avoider = ObstacleAvoider(site_cfg, resolution_m=0.5, inflation_m=0.65)
                self._avoider_site_id = site_id
            return self._avoider

    def _builtin_a_star_fallback(
        self,
        pose_d: dict[str, float],
        goal_d: dict[str, float] | None,
        lidar_points: Sequence[Any] | None,
        *,
        crowd_pedestrians: Sequence[dict[str, Any]] | None = None,
        obstacles: Sequence[dict[str, Any]] | None = None,
        site_id: str | None = None,
    ) -> tuple[float, float, list[list[float]]]:
        if goal_d is None:
            return (0.0, 0.0, [])

        px, py, yaw_deg = pose_d["x"], pose_d["y"], pose_d["yaw_deg"]
        gx, gy = goal_d["goal_x"], goal_d["goal_y"]
        dist_goal = math.hypot(gx - px, gy - py)
        if dist_goal <= 0.20:
            return (0.0, 0.0, [[round(px, 3), round(py, 3)], [round(gx, 3), round(gy, 3)]])

        dyn_obs: list[dict[str, Any]] = []
        if obstacles:
            for o in obstacles:
                if isinstance(o, dict) and "x" in o and "y" in o:
                    dyn_obs.append(dict(o))
        if crowd_pedestrians:
            for p in crowd_pedestrians:
                if isinstance(p, dict) and p.get("active", True) and "x" in p and "y" in p:
                    dyn_obs.append({"x": float(p["x"]), "y": float(p["y"]), "radius_m": 0.65})
                    if math.hypot(float(p["x"]) - px, float(p["y"]) - py) < self.cfg.pedestrian_stop_distance_m:
                        return (0.0, 0.0, [[round(px, 3), round(py, 3)]])

        avoider = self._get_avoider(site_id or self.cfg.site_id)
        path_tuples = avoider.plan_path((px, py), (gx, gy), dynamic_obstacles=dyn_obs or None)
        path_list = [[round(pt[0], 3), round(pt[1], 3)] for pt in path_tuples]

        # Choose first lookahead waypoint at least 0.35 m away
        target_x, target_y = gx, gy
        for pt in path_tuples[1:]:
            if math.hypot(pt[0] - px, pt[1] - py) >= 0.35:
                target_x, target_y = pt[0], pt[1]
                break

        yaw_rad = math.radians(yaw_deg)
        desired_yaw = math.atan2(target_y - py, target_x - px)
        err = _wrap_angle_rad(desired_yaw - yaw_rad)

        # Forward cone LiDAR safety check (stop < 1.0 m, slow < 2.2 m)
        min_front = 20.0
        if lidar_points:
            for pt in lidar_points:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    dx = float(pt[0]) - px
                    dy = float(pt[1]) - py
                    d = math.hypot(dx, dy)
                    rel = abs(_wrap_angle_rad(math.atan2(dy, dx) - yaw_rad))
                    if rel <= math.radians(35.0) and d < min_front:
                        min_front = d

        wz = max(-self.cfg.max_wz_rps, min(self.cfg.max_wz_rps, 2.2 * err))
        if min_front < 0.95:
            vx = 0.0
        elif abs(err) > math.radians(65.0):
            vx = 0.0
        else:
            speed_cap = min(self.cfg.default_cruise_vx_mps, self.cfg.max_vx_mps)
            if min_front < 2.2:
                speed_cap = min(speed_cap, 0.45)
            vx = speed_cap * max(0.15, math.cos(err)) * min(1.0, dist_goal / 0.8)

        return (round(vx, 4), round(wz, 4), path_list)

    def compute_cmd_vel(
        self,
        pose: Any,
        goal: Any,
        lidar_points: Sequence[Any] | None,
        fallback_fn: Callable[..., Any] | None = None,
        *,
        vx: float = 0.0,
        wz: float = 0.0,
        crowd_pedestrians: Sequence[dict[str, Any]] | None = None,
        obstacles: Sequence[dict[str, Any]] | None = None,
        max_age_s: float | None = None,
        site_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute `(vx, wz)` via WSL2 Nav2 when connected, else gracefully fall back to Python A*."""
        pose_d = _normalize_pose(pose)
        goal_d = _normalize_goal(goal)

        if self._running and self._sock is not None:
            self.send_state_and_goal(
                pose_d,
                vx,
                wz,
                lidar_points,
                goal=goal_d,
                crowd_pedestrians=crowd_pedestrians,
                obstacles=obstacles,
                site_id=site_id,
            )

        nav2_cmd = self.get_cmd_vel(max_age_s=max_age_s)
        if nav2_cmd is not None:
            with self._lock:
                status = self._nav2_status
                path = list(self._planner_path)
            return {
                "vx": round(nav2_cmd[0], 4),
                "wz": round(nav2_cmd[1], 4),
                "source": "ros2_nav2",
                "connected": True,
                "status": status,
                "planner_path": path,
            }

        # Graceful fallback to caller-supplied fallback_fn or built-in Python A*
        fb_path: list[list[float]] = []
        if fallback_fn is not None:
            try:
                fb_res = fallback_fn(pose, goal, lidar_points)
            except TypeError:
                fb_res = fallback_fn()
            if isinstance(fb_res, dict):
                fb_vx = float(fb_res.get("vx", 0.0))
                fb_wz = float(fb_res.get("wz", 0.0))
                fb_path = list(fb_res.get("planner_path", []))
            elif isinstance(fb_res, (list, tuple)) and len(fb_res) >= 2:
                fb_vx = float(fb_res[0])
                fb_wz = float(fb_res[1])
                if len(fb_res) >= 3 and isinstance(fb_res[2], list):
                    fb_path = fb_res[2]
            else:
                fb_vx, fb_wz = 0.0, 0.0
        else:
            fb_vx, fb_wz, fb_path = self._builtin_a_star_fallback(
                pose_d,
                goal_d,
                lidar_points,
                crowd_pedestrians=crowd_pedestrians,
                obstacles=obstacles,
                site_id=site_id,
            )

        fb_vx = max(-self.cfg.max_vx_mps, min(self.cfg.max_vx_mps, fb_vx))
        fb_wz = max(-self.cfg.max_wz_rps, min(self.cfg.max_wz_rps, fb_wz))
        connected = self.is_connected()
        return {
            "vx": round(fb_vx, 4),
            "wz": round(fb_wz, 4),
            "source": "python_a_star_fallback",
            "connected": connected,
            "status": "fallback" if connected else "offline",
            "planner_path": fb_path,
        }

    def get_closed_loop_cmd_vel(
        self,
        pose: Any,
        goal: Any,
        lidar_points: Sequence[Any] | None,
        *,
        vx: float = 0.0,
        wz: float = 0.0,
        crowd_pedestrians: Sequence[dict[str, Any]] | None = None,
        obstacles: Sequence[dict[str, Any]] | None = None,
        max_age_s: float | None = None,
        site_id: str | None = None,
    ) -> dict[str, Any]:
        """Stream state+goal to WSL2 Nav2 and return fresh `(vx, wz)` iff `nav2_closed_loop` is enabled and fresh."""
        with self._lock:
            closed_loop_enabled = bool(self._nav2_closed_loop)
        if not closed_loop_enabled:
            return {
                "use_closed_loop": False,
                "vx": None,
                "wz": None,
                "source": "disabled",
                "connected": self.is_connected(),
                "status": "disabled",
                "planner_path": [],
            }

        pose_d = _normalize_pose(pose)
        goal_d = _normalize_goal(goal)
        if self._running and self._sock is not None:
            self.send_state_and_goal(
                pose_d,
                vx,
                wz,
                lidar_points,
                goal=goal_d,
                crowd_pedestrians=crowd_pedestrians,
                obstacles=obstacles,
                site_id=site_id,
            )

        nav2_cmd = self.get_cmd_vel(max_age_s=max_age_s)
        if nav2_cmd is not None:
            with self._lock:
                status = self._nav2_status
                path = list(self._planner_path)
            return {
                "use_closed_loop": True,
                "vx": round(nav2_cmd[0], 4),
                "wz": round(nav2_cmd[1], 4),
                "source": "ros2_nav2",
                "connected": True,
                "status": status,
                "planner_path": path,
            }

        connected = self.is_connected()
        return {
            "use_closed_loop": False,
            "vx": None,
            "wz": None,
            "source": "pure_pursuit_fallback",
            "connected": connected,
            "status": "stale" if connected else "offline",
            "planner_path": [],
        }

    def get_status(self) -> dict[str, Any]:
        """Return full diagnostic status of the Windows <-> WSL2 Nav2 bridge."""
        with self._lock:
            connected = self.is_connected()
            age = (
                round(time.monotonic() - self._last_rx_mono, 3)
                if self._last_rx_mono is not None
                else None
            )
            return {
                "connected": connected,
                "wsl_relay_alive": connected,
                "fallback_active": not connected,
                "nav2_closed_loop": bool(self._nav2_closed_loop),
                "nav2_status": self._nav2_status if connected else "offline",
                "ros_domain_bridge": int(self._remote_bridge_domain),
                "ros_domain_nav2": int(self._remote_nav2_domain),
                "remote_host": self._effective_remote_host,
                "remote_port": int(self.cfg.remote_port),
                "listen_port": int(self._local_port),
                "running": bool(self._running),
                "tx_count": int(self._tx_count),
                "rx_count": int(self._rx_count),
                "last_cmd_vel": {"vx": self._last_cmd_vel[0], "wz": self._last_cmd_vel[1]},
                "planner_path_len": len(self._planner_path),
                "last_heartbeat_age_s": age,
                "last_heartbeat_ts": self._last_heartbeat_ts,
                "error": self._last_error,
            }
