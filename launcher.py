"""Zero-CLI 1-Click Launcher for CleanBot S1 Modular Snow & Campus Cleaning System.

Starts the FastAPI + WebSocket SCADA backend via uvicorn on http://127.0.0.1:8000,
supports --mode mock|isaac and --auto-isaac (boots immediately in responsive Mock mode
while watching 127.0.0.1:8227 in background and auto-switching to 3D Isaac Sim when ready),
waits until /api/v1/system/status returns HTTP 200, and opens the default browser automatically.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import threading
import time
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CleanBot S1 Modular Cleaner SCADA Launcher")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--mode", choices=("mock", "isaac"), default="mock", help="Initial HAL mode (default: mock)")
    parser.add_argument(
        "--auto-isaac",
        action="store_true",
        help="Start immediately in responsive Mock mode and auto-switch to 3D Isaac Sim when :8227 comes online",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open web browser automatically")
    parser.add_argument("--check-only", action="store_true", help="Verify environment & dependencies and exit")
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

    if args.check_only:
        print(f"[OK] Python environment verified (mode={args.mode}, auto_isaac={auto_isaac}).")
        return 0

    os.environ["CLEANBOT_MODE"] = args.mode
    os.environ["CLEANBOT_AUTO_ISAAC"] = "1" if auto_isaac else "0"

    base_url = f"http://localhost:{args.port}"
    status_url = f"http://{args.host}:{args.port}/api/v1/system/status"

    if not args.no_browser:
        def _open_when_ready() -> None:
            if wait_for_server(status_url, timeout_s=30.0):
                mode_label = f"{args.mode} + auto-isaac" if auto_isaac else args.mode
                print(f"[CleanBot S1] Ready ({mode_label}) -> opening {base_url}")
                try:
                    webbrowser.open(base_url)
                except Exception:
                    pass

        threading.Thread(target=_open_when_ready, name="cleanbot-browser-opener", daemon=True).start()

    if auto_isaac:
        print(
            f"[CleanBot S1] Starting SCADA backend (mode={args.mode}, auto-isaac watcher ON -> 127.0.0.1:8227) "
            f"on {base_url} ..."
        )
    else:
        print(f"[CleanBot S1] Starting SCADA backend (mode={args.mode}) on {base_url} ...")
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
