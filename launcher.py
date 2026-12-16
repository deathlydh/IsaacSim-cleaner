"""Zero-CLI 1-Click Launcher for CleanBot S1 Modular Snow & Campus Cleaning System.

Starts the FastAPI + WebSocket SCADA backend via uvicorn on http://127.0.0.1:8000,
supports --mode mock|isaac and --auto-isaac (boots immediately in responsive Mock mode
while watching 127.0.0.1:8227 in background and auto-switching to 3D Isaac Sim when ready),
waits until /api/v1/system/status returns HTTP 200, and opens the default browser automatically.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request
import webbrowser


REQUIRED_PACKAGES = (
    "fastapi",
    "uvicorn",
    "pydantic",
    "cv2",
    "numpy",
    "PIL",
    "reportlab",
)

CLEANBOT_STATUS_REQUIRED_KEYS = frozenset({
    "backend_ready",
    "active_mode",
    "active_site_id",
    "active_attachment_type",
})

ALLOWED_RESTART_IMAGE_NAMES = frozenset({"python.exe"})
NAV_ENGINE_CHOICES = ("python_a_star", "ros2_nav2")


def _probe_host_for(host: str) -> str:
    cleaned = str(host or "").strip()
    if cleaned in ("", "0.0.0.0", "::", "localhost"):
        return "127.0.0.1"
    return cleaned


def is_port_occupied(host: str, port: int, timeout_s: float = 0.5) -> bool:
    """Return True if a TCP listener is currently accepting connections on host:port."""
    probe_host = _probe_host_for(host)
    try:
        with socket.create_connection((probe_host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def is_cleanbot_status_payload(payload: Any) -> bool:
    """Return True only if JSON payload matches CleanBot S1 /api/v1/system/status schema."""
    if not isinstance(payload, dict):
        return False
    if payload.get("ok") is not True or payload.get("backend_ready") is not True:
        return False
    return CLEANBOT_STATUS_REQUIRED_KEYS.issubset(payload.keys())


def probe_cleanbot_server(port: int, host: str = "127.0.0.1", timeout_s: float = 1.8) -> bool:
    """Confirm that a CleanBot S1 SCADA backend is responding on http://127.0.0.1:<port>/api/v1/system/status."""
    probe_host = _probe_host_for(host)
    url = f"http://{probe_host}:{int(port)}/api/v1/system/status"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if getattr(resp, "status", None) != 200:
                return False
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        return is_cleanbot_status_payload(data)
    except Exception:
        return False


def parse_netstat_listening_pids(netstat_output: str, port: int) -> list[int]:
    """Extract unique positive PIDs listening on the exact TCP port from Windows netstat -ano output."""
    target_port = str(int(port))
    pids: list[int] = []
    seen: set[int] = set()
    for line in netstat_output.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        proto, local_addr, _foreign_addr, state, pid_str = (
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            parts[4],
        )
        if not proto.upper().startswith("TCP"):
            continue
        if state.upper() not in ("LISTENING", "LISTEN", "СЛУШАЕТ"):
            continue
        if ":" not in local_addr:
            continue
        _, addr_port = local_addr.rsplit(":", 1)
        if addr_port != target_port:
            continue
        if not pid_str.isdigit():
            continue
        pid = int(pid_str)
        if pid > 0 and pid not in seen:
            seen.add(pid)
            pids.append(pid)
    return pids


def find_listening_pids_windows(port: int, *, timeout_s: float = 5.0) -> list[int]:
    """Identify PID(s) listening on TCP <port> on Windows via netstat -ano -p TCP."""
    try:
        proc = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"],
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return []
    stdout = proc.stdout.decode("utf-8", errors="replace") if isinstance(proc.stdout, bytes) else str(proc.stdout or "")
    return parse_netstat_listening_pids(stdout, port)


def parse_tasklist_image_name(tasklist_output: str, pid: int) -> str | None:
    """Extract process image name matching exact PID from Windows `tasklist /FO CSV /NH` output."""
    target_pid = str(int(pid))
    for line in tasklist_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = next(csv.reader([stripped]))
        except Exception:
            continue
        if len(row) >= 2 and row[1].strip() == target_pid:
            image = row[0].strip()
            return image or None
    return None


def get_process_image_name_windows(pid: int, *, timeout_s: float = 5.0) -> str | None:
    """Return Windows process image name (e.g. 'python.exe') for a PID via tasklist."""
    if int(pid) <= 0:
        return None
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return None
    stdout = proc.stdout.decode("utf-8", errors="replace") if isinstance(proc.stdout, bytes) else str(proc.stdout or "")
    return parse_tasklist_image_name(stdout, pid)


def kill_pid_windows(pid: int, *, timeout_s: float = 5.0) -> bool:
    """Force-terminate a verified Windows PID via taskkill (never kills self or non-positive PID)."""
    target_pid = int(pid)
    if target_pid <= 0 or target_pid == os.getpid():
        return False
    try:
        proc = subprocess.run(
            ["taskkill", "/PID", str(target_pid), "/F"],
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def wait_for_port_release(
    host: str,
    port: int,
    *,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.15,
) -> bool:
    """Wait briefly until host:port stops accepting connections."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if not is_port_occupied(host, port, timeout_s=0.35):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(max(0.01, float(poll_interval_s)))


def restart_existing_cleanbot_server(
    host: str,
    port: int,
    *,
    probe_timeout_s: float = 1.8,
    wait_release_s: float = 5.0,
    current_pid: int | None = None,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Safely stop a stale CleanBot python.exe server listening on host:port before uvicorn binds.

    Safety invariants:
    - Never kills anything if the port is free.
    - Never kills non-CleanBot services (requires verified /api/v1/system/status JSON).
    - Never kills non-python.exe processes (e.g. kit.exe, node.exe, system services).
    - Never kills current_pid (os.getpid()).
    """
    if not is_port_occupied(host, port):
        return {
            "ok": True,
            "action": "port_free",
            "killed_pids": [],
            "skipped_pids": [],
            "message": f"Port {port} is free.",
        }

    if not probe_cleanbot_server(port, host=host, timeout_s=probe_timeout_s):
        return {
            "ok": False,
            "action": "refused_not_cleanbot",
            "killed_pids": [],
            "skipped_pids": [],
            "message": (
                f"Port {port} is occupied by a service that did not verify as CleanBot S1 "
                f"(/api/v1/system/status); refusing to terminate."
            ),
        }

    eff_platform = (platform_name if platform_name is not None else sys.platform).lower()
    if not eff_platform.startswith("win"):
        return {
            "ok": False,
            "action": "unsupported_os",
            "killed_pids": [],
            "skipped_pids": [],
            "message": f"Automatic --restart-existing PID termination is only supported on Windows (got {eff_platform}).",
        }

    self_pid = os.getpid() if current_pid is None else int(current_pid)
    pids = find_listening_pids_windows(port)
    if not pids:
        if not is_port_occupied(host, port):
            return {
                "ok": True,
                "action": "port_free",
                "killed_pids": [],
                "skipped_pids": [],
                "message": f"Port {port} released before restart.",
            }
        return {
            "ok": False,
            "action": "no_pid_found",
            "killed_pids": [],
            "skipped_pids": [],
            "message": f"Verified CleanBot server on port {port}, but could not identify listening PID.",
        }

    killed_pids: list[int] = []
    skipped_pids: list[dict[str, Any]] = []
    for pid in pids:
        if pid == self_pid:
            skipped_pids.append({"pid": pid, "reason": "self_pid", "image_name": None})
            continue
        image_name = get_process_image_name_windows(pid)
        if (image_name or "").strip().lower() not in ALLOWED_RESTART_IMAGE_NAMES:
            skipped_pids.append({"pid": pid, "reason": "non_python", "image_name": image_name})
            continue
        if kill_pid_windows(pid):
            killed_pids.append(pid)
        else:
            skipped_pids.append({"pid": pid, "reason": "kill_failed", "image_name": image_name})

    if not killed_pids:
        reasons = {entry["reason"] for entry in skipped_pids}
        if "non_python" in reasons:
            action = "refused_non_python"
            detail = ", ".join(
                f"PID {e['pid']} ({e['image_name'] or 'unknown'})" for e in skipped_pids if e["reason"] == "non_python"
            )
            msg = f"Refusing to terminate non-python.exe process on port {port}: {detail}."
        elif "self_pid" in reasons:
            action = "refused_self_pid"
            msg = f"Refusing to terminate current launcher process (PID {self_pid}) on port {port}."
        else:
            action = "kill_failed"
            msg = f"Failed to terminate stale CleanBot python.exe process on port {port}."
        return {
            "ok": False,
            "action": action,
            "killed_pids": [],
            "skipped_pids": skipped_pids,
            "message": msg,
        }

    released = wait_for_port_release(host, port, timeout_s=wait_release_s)
    if not released:
        return {
            "ok": False,
            "action": "port_still_busy",
            "killed_pids": killed_pids,
            "skipped_pids": skipped_pids,
            "message": f"Terminated PID(s) {killed_pids}, but port {port} did not release within {wait_release_s:.1f}s.",
        }

    return {
        "ok": True,
        "action": "restarted",
        "killed_pids": killed_pids,
        "skipped_pids": skipped_pids,
        "message": f"Stopped stale CleanBot python.exe server on port {port} (PID: {', '.join(map(str, killed_pids))}).",
    }


def check_dependencies() -> list[str]:
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except Exception:
            missing.append(pkg)
    return missing


def wait_for_server(url: str, timeout_s: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CleanBot S1 Modular Cleaner SCADA Launcher")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--mode", choices=("mock", "isaac"), default="mock", help="Initial HAL mode (default: mock)")
    parser.add_argument(
        "--nav-engine",
        choices=NAV_ENGINE_CHOICES,
        default="python_a_star",
        help="Navigation engine: python_a_star (default) or ros2_nav2 (WSL2 ROS 2 Humble Nav2)",
    )
    parser.add_argument(
        "--auto-isaac",
        action="store_true",
        help="Start immediately in responsive Mock mode and auto-switch to 3D Isaac Sim when :8227 comes online",
    )
    parser.add_argument(
        "--restart-existing",
        action="store_true",
        help="Safely stop a stale CleanBot python.exe server already bound to --port before starting uvicorn",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open web browser automatically")
    parser.add_argument("--check-only", action="store_true", help="Verify environment & dependencies and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    missing = check_dependencies()
    if missing:
        print(f"[ERROR] Missing required Python packages: {', '.join(missing)}", file=sys.stderr)
        print(
            "Install with: pip install fastapi uvicorn websockets pydantic opencv-python numpy pillow reportlab",
            file=sys.stderr,
        )
        return 1

    env_auto_isaac = os.environ.get("CLEANBOT_AUTO_ISAAC", "").strip().lower() in ("1", "true", "yes", "on")
    auto_isaac = bool(args.auto_isaac or env_auto_isaac)
    nav_engine = str(args.nav_engine)

    if args.check_only:
        print(
            f"[OK] Python environment verified (mode={args.mode}, auto_isaac={auto_isaac}, "
            f"nav_engine={nav_engine})."
        )
        return 0

    if args.restart_existing:
        restart_res = restart_existing_cleanbot_server(host=args.host, port=args.port)
        if not restart_res["ok"]:
            print(f"[ERROR] {restart_res['message']}", file=sys.stderr)
            return 1
        if restart_res["killed_pids"]:
            print(f"[CleanBot S1] {restart_res['message']}")

    os.environ["CLEANBOT_MODE"] = args.mode
    os.environ["CLEANBOT_AUTO_ISAAC"] = "1" if auto_isaac else "0"
    os.environ["CLEANBOT_NAV_ENGINE"] = nav_engine

    base_url = f"http://localhost:{args.port}"
    status_url = f"http://{args.host}:{args.port}/api/v1/system/status"

    if not args.no_browser:
        def _open_when_ready() -> None:
            if wait_for_server(status_url, timeout_s=30.0):
                mode_label = f"{args.mode} + auto-isaac" if auto_isaac else args.mode
                print(f"[CleanBot S1] Ready ({mode_label}, nav_engine={nav_engine}) -> opening {base_url}")
                try:
                    webbrowser.open(base_url)
                except Exception:
                    pass

        threading.Thread(target=_open_when_ready, name="cleanbot-browser-opener", daemon=True).start()

    if auto_isaac:
        print(
            f"[CleanBot S1] Starting SCADA backend (mode={args.mode}, nav_engine={nav_engine}, "
            f"auto-isaac watcher ON -> 127.0.0.1:8227) on {base_url} ..."
        )
    else:
        print(
            f"[CleanBot S1] Starting SCADA backend (mode={args.mode}, nav_engine={nav_engine}) "
            f"on {base_url} ..."
        )
    if nav_engine == "ros2_nav2":
        bridge_host = os.environ.get("CLEANBOT_NAV2_HOST", "127.0.0.1")
        tx_port = os.environ.get("CLEANBOT_NAV2_TX_PORT", "19610")
        rx_port = os.environ.get("CLEANBOT_NAV2_RX_PORT", "19611")
        dom_bridge = os.environ.get("CLEANBOT_BRIDGE_DOMAIN_ID", "46")
        dom_nav2 = os.environ.get("CLEANBOT_NAV2_DOMAIN_ID", "47")
        print(
            f"[CleanBot S1] WSL2 ROS 2 Nav2 bridge configured: UDP {bridge_host}:{tx_port} <-> :{rx_port} "
            f"(ROS_DOMAIN_ID bridge={dom_bridge}, nav2={dom_nav2}; auto-fallback=python_a_star)"
        )
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
