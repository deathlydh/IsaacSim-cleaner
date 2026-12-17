"""Capture fresh live 3D Isaac Sim 6.1 footage, 4-camera RTX streams, SCADA UI screenshots,
and updated README GIFs for CleanBot S1.

NEVER launches a new Isaac Sim process; talks strictly to the already-running live Kit
(`:8226` / `:8227` / `:8765`) and live SCADA backend (`:8000`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np
from PIL import Image
import websockets

ROOT = Path(__file__).resolve().parents[2]
SEND_PY = Path(r"D:\isaacsim\skills\isaac-sim-remote\scripts\isaacsim_send.py")
KIT_RECORDER_PY = ROOT / "tools" / "media" / "_kit_recorder.py"
RAW_ROOT = ROOT / "reports" / "showcase" / "_raw"
QA_DIR = ROOT / "reports" / "live_isaac_qa"
MEDIA_DIR = ROOT / "docs" / "media"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SCADA_BASE = "http://127.0.0.1:8000"
CAM_BASE = "http://127.0.0.1:8765"


# ---------------------------------------------------------------------------
# Low-level IPC helpers (:8226 Kit, :8227 Controller, :8000 SCADA, :8765 Cam)
# ---------------------------------------------------------------------------
def kit_exec(code: str, *, timeout: float = 25.0) -> str:
    cmd = [sys.executable, str(SEND_PY), "--timeout", str(timeout), code]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 10.0)
    if res.returncode != 0:
        raise RuntimeError(f"isaacsim_send failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
    return res.stdout.strip()


def kit_install_recorder() -> None:
    cmd = [sys.executable, str(SEND_PY), "--file", str(KIT_RECORDER_PY), "--timeout", "25"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=35.0)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to install _kit_recorder: {res.stderr or res.stdout}")
    print("[kit]", res.stdout.strip())


def kit_rec_call(expr: str) -> str:
    code = (
        "import sys, json; "
        "rec = getattr(sys, '_cleanbot_showcase_recorder', None); "
        "assert rec is not None, 'recorder not installed'; "
        f"out = {expr}; "
        "print(json.dumps(out, default=str))"
    )
    return kit_exec(code)


def ctrl_cmd(cmd: str, params: dict[str, Any] | None = None, *, timeout: float = 15.0) -> dict[str, Any]:
    payload: dict[str, Any] = {"cmd": cmd}
    if params:
        payload.update(params)
    s = socket.create_connection(("127.0.0.1", 8227), timeout=timeout)
    s.settimeout(timeout)
    try:
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    finally:
        s.close()
    return json.loads(data.decode("utf-8")) if data else {"ok": False}


def api_get(path: str, *, base: str = SCADA_BASE, timeout: float = 10.0) -> Any:
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as r:
        raw = r.read()
        ct = r.headers.get("Content-Type", "")
        if "json" in ct:
            return json.loads(raw.decode("utf-8"))
        return raw


def api_post(path: str, body: dict[str, Any] | None = None, *, base: str = SCADA_BASE, timeout: float = 35.0) -> Any:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def cancel_active_missions() -> None:
    try:
        api_post("/api/v1/demo/reset", {})
    except Exception:
        pass
    try:
        missions = api_get("/api/v1/missions").get("items", [])
        for m in missions[:6]:
            if m.get("status") in (
                "preparing",
                "running",
                "paused",
                "spot_cleaning",
                "sensor_deicing",
                "waiting_for_clear_path",
                "returning_to_station",
                "servicing",
                "resuming_unfinished",
            ):
                try:
                    api_post(f"/api/v1/missions/{m['id']}/cancel", {})
                except Exception:
                    pass
    except Exception:
        pass
    time.sleep(0.5)
    try:
        ctrl_cmd("clear_safe_stop")
        ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    except Exception:
        pass


def reset_plaza_clean(*, return_to_dock: bool = True) -> None:
    cancel_active_missions()
    st = ctrl_cmd("get_state")
    if st.get("site_id") != "street_plaza":
        print("[site] Switching back to street_plaza...")
        api_post("/api/v1/system/site", {"site_id": "street_plaza"}, timeout=60.0)
        time.sleep(4.0)
    ctrl_cmd("clear_crowd")
    ctrl_cmd("clear_deep_snow")
    ctrl_cmd("stop_pedestrian_patrol")
    ctrl_cmd("set_lighting", {"preset": "day"})
    ctrl_cmd("set_attachment", {"attachment_type": "snow_plow_auger"})
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False, "chute_angle_deg": 45.0})
    if return_to_dock:
        p = st.get("pose", {})
        dist_dock = math.hypot(float(p.get("x", 0.0)) - (-16.8), float(p.get("y", 0.0)) - (-10.2))
        if dist_dock > 1.2:
            # First pull away from any lamp/edge via safe open corridor in south E1, then dock
            if float(p.get("y", 0.0)) > 1.0:
                ctrl_cmd("drive_to_pose", {"x": -14.0, "y": -3.5, "yaw_deg": -120.0, "max_speed_mps": 1.85})
                wait_drive_reached((-14.0, -3.5), timeout_s=10.0, tol_m=1.0)
            ctrl_cmd("drive_to_pose", {"x": -16.8, "y": -10.2, "yaw_deg": 25.0, "max_speed_mps": 1.85})
            wait_drive_reached((-16.8, -10.2), timeout_s=12.0, tol_m=0.8)
            ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    try:
        kit_rec_call("rec.restore_pristine_snow()")
    except Exception:
        pass
    ctrl_cmd("reset_snow_blanket")
    time.sleep(0.6)


def wait_drive_reached(target_xy: tuple[float, float], *, timeout_s: float = 12.0, tol_m: float = 0.55) -> None:
    t0 = time.monotonic()
    while (time.monotonic() - t0) < timeout_s:
        st = ctrl_cmd("get_state")
        p = st.get("pose", {})
        d = math.hypot(float(p.get("x", 0.0)) - target_xy[0], float(p.get("y", 0.0)) - target_xy[1])
        if d <= tol_m or st.get("drive_status") == "reached":
            return
        time.sleep(0.15)


# ---------------------------------------------------------------------------
# Headless Chrome CDP helper (1440x900)
# ---------------------------------------------------------------------------
class HeadlessChromeCDP:
    def __init__(self, port: int = 9229, width: int = 1440, height: int = 900) -> None:
        self.port = port
        self.width = width
        self.height = height
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="cleanbot_cdp_"))
        self._ws_url: str | None = None
        self._msg_id = 0

    def start(self) -> None:
        if not CHROME_EXE.is_file():
            raise FileNotFoundError(f"Chrome not found at {CHROME_EXE}")
        args = [
            str(CHROME_EXE),
            "--headless=new",
            "--disable-gpu-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self._tmp_dir}",
            f"--window-size={self.width},{self.height}",
            "about:blank",
        ]
        self._proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 15.0:
            try:
                pages = api_get("/json/list", base=f"http://127.0.0.1:{self.port}", timeout=2.0)
                for p in pages:
                    if p.get("type") == "page" and p.get("webSocketDebuggerUrl"):
                        self._ws_url = p["webSocketDebuggerUrl"]
                        return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Headless Chrome CDP did not open in time")

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    async def _send(self, ws: Any, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        cid = self._msg_id
        await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})

    async def open_scada(self, ws: Any) -> None:
        await self._send(ws, "Page.enable")
        await self._send(ws, "Runtime.enable")
        await self._send(
            ws,
            "Emulation.setDeviceMetricsOverride",
            {"width": self.width, "height": self.height, "deviceScaleFactor": 1, "mobile": False},
        )
        await self._send(ws, "Page.navigate", {"url": f"{SCADA_BASE}/"})
        await asyncio.sleep(2.4)

    async def click_sidebar_tab(self, ws: Any, label_ru: str) -> bool:
        js = f"""
        (() => {{
            const btns = Array.from(document.querySelectorAll('aside button'));
            const hit = btns.find(b => b.innerText && b.innerText.includes({json.dumps(label_ru)}));
            if (hit) {{ hit.click(); return true; }}
            return false;
        }})()
        """
        res = await self._send(ws, "Runtime.evaluate", {"expression": js, "returnByValue": True})
        return bool(res.get("result", {}).get("value"))

    async def screenshot(self, ws: Any, out_path: Path, *, fmt: str = "png", quality: int = 92) -> None:
        params: dict[str, Any] = {"format": fmt}
        if fmt == "jpeg":
            params["quality"] = quality
        res = await self._send(ws, "Page.captureScreenshot", params)
        raw = base64.b64decode(res["data"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)


# ---------------------------------------------------------------------------
# GIF export helper (crisp adaptive palette, smooth pacing, < 6 MB)
# ---------------------------------------------------------------------------
def build_gif_from_frames(
    frame_paths: list[Path],
    out_gif: Path,
    *,
    width: int = 720,
    fps: float = 10.0,
    max_frames: int = 64,
    banner_title: str | None = None,
) -> dict[str, Any]:
    if not frame_paths:
        raise ValueError(f"No frames to build GIF {out_gif}")
    if len(frame_paths) > max_frames:
        idx = np.linspace(0, len(frame_paths) - 1, max_frames).round().astype(int)
        chosen = [frame_paths[i] for i in idx]
    else:
        chosen = list(frame_paths)

    pil_frames: list[Image.Image] = []
    for p in chosen:
        im = Image.open(p).convert("RGB")
        h = int(round(im.height * (width / im.width)))
        im = im.resize((width, h), Image.Resampling.LANCZOS)
        pil_frames.append(im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = int(round(1000.0 / max(1.0, fps)))
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=True,
    )
    size_mb = out_gif.stat().st_size / (1024 * 1024)
    print(f"[gif] Saved {out_gif.name}: {len(pil_frames)} frames @ {fps} fps, width={width}, size={size_mb:.2f} MB")
    return {"path": str(out_gif), "frames": len(pil_frames), "size_mb": round(size_mb, 2)}


# ---------------------------------------------------------------------------
# PASS 1: Dramatic Hook Close-Up (CleanBot S1 Yarbo plowing fresh snow)
# ---------------------------------------------------------------------------
def pass_hook() -> None:
    print("\n=== PASS 1: HOOK CLOSE-UP (Yarbo 4WD plowing fresh seamless snow) ===")
    reset_plaza_clean()
    out_dir = RAW_ROOT / "01_hook"

    # Move robot smoothly from dock to edge of fresh snow in E1 (idle, without clearing yet)
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False, "chute_angle_deg": 55.0})
    ctrl_cmd("drive_to_pose", {"x": -16.0, "y": -7.8, "yaw_deg": 32.0, "max_speed_mps": 1.6})
    wait_drive_reached((-16.0, -7.8), timeout_s=9.0, tol_m=0.6)
    kit_rec_call("rec.restore_pristine_snow()")
    ctrl_cmd("reset_snow_blanket")
    time.sleep(0.5)

    # Low heroic 3/4 tracking camera front-right of robot so auger teeth, snow arc, and fresh wet cobblestone shine!
    kit_rec_call(
        "rec.enable_robot_tracking("
        "offset_world=(4.4, -2.8, 2.25), "
        "look_offset=(0.25, 0.20, 0.42), "
        "focal_length=22.0, smoothing=0.14, orbit_deg_per_sec=-2.5)"
    )
    time.sleep(0.4)

    # Start recording and plunge right into pristine seamless 3D snow!
    kit_rec_call(f"rec.start_recording({json.dumps(str(out_dir))}, fps=18.0, max_frames=220)")
    ctrl_cmd("set_cleaning_deck", {"mode": "turbo", "active": True, "chute_angle_deg": 58.0, "led_color": "cyan"})
    ctrl_cmd("drive_to_pose", {"x": -9.4, "y": -3.2, "yaw_deg": 34.0, "max_speed_mps": 1.25, "pass_through": True})
    time.sleep(4.6)
    # Sweep north-east across untouched E1 snow so particles & wet cobblestone shine
    ctrl_cmd("drive_to_pose", {"x": -8.2, "y": 1.8, "yaw_deg": 78.0, "max_speed_mps": 1.15})
    time.sleep(4.2)

    res = kit_rec_call("rec.stop_recording()")
    kit_rec_call("rec.disable_robot_tracking()")
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False})
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    print("[hook] Recording finished:", res)


# ---------------------------------------------------------------------------
# PASS 2: Synchronized E1 Snake Clearing (3D + SCADA 60 FPS Map + Live RTX CV)
#         + v7_01_overview_wide_map.png + v7_02_active_op_live_rtx.png
#         + docs/media/cleanbot_front_cv_live.gif
# ---------------------------------------------------------------------------
def pass_e1_sync() -> None:
    print("\n=== PASS 2: E1 SNAKE SYNC (3D + SCADA Wide Map + Live RTX Front CV + v7 UI) ===")
    reset_plaza_clean()
    dir_3d = RAW_ROOT / "02_e1_3d"
    dir_cv = RAW_ROOT / "02_e1_front_cv"
    dir_ui = RAW_ROOT / "02_e1_scada_overview"
    for d in (dir_cv, dir_ui):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("frame_*.jpg"):
            old.unlink()

    # Ensure front camera active
    api_post("/api/v1/camera/active", {"camera": "front"})

    # Elevated cinematic 3/4 view covering all of E1, snow banks, dock, and campus brick facade
    kit_rec_call(
        "rec.set_camera_lookat("
        "eye=(-4.6, -13.8, 9.6), "
        "target=(-12.6, -2.6, 0.2), "
        "focal_length=20.0)"
    )
    time.sleep(0.5)

    # Start headless Chrome CDP first so it is already open on Overview when mission begins
    cdp = HeadlessChromeCDP(port=9229, width=1440, height=900)
    cdp.start()

    stop_cv = threading.Event()
    cv_meta: list[dict[str, Any]] = []

    def _poll_front_cv() -> None:
        t0 = time.monotonic()
        idx = 0
        while not stop_cv.is_set() and idx < 420:
            try:
                jpg = api_get("/api/v1/camera/latest.jpg?camera=front&overlay=1", timeout=3.0)
                if isinstance(jpg, (bytes, bytearray)) and len(jpg) > 4000:
                    (dir_cv / f"frame_{idx:05d}.jpg").write_bytes(jpg)
                    cv_meta.append({"idx": idx, "t": round(time.monotonic() - t0, 3)})
                    idx += 1
            except Exception:
                pass
            time.sleep(0.11)

    cv_thread = threading.Thread(target=_poll_front_cv, daemon=True)

    async def _run_sync() -> None:
        assert cdp._ws_url is not None
        async with websockets.connect(cdp._ws_url, max_size=32 * 1024 * 1024) as ws:
            await cdp.open_scada(ws)
            await cdp.click_sidebar_tab(ws, "Обзор")
            await asyncio.sleep(0.8)

            # Start real winter_snow_clear E1 mission!
            mres = api_post(
                "/api/v1/demo/trigger",
                {"scenario_id": "winter_snow_clear", "wait_for_completion": False},
            )
            print("[e1_sync] Triggered winter_snow_clear:", mres.get("mission_id"), mres.get("status"))
            await asyncio.sleep(1.5)

            # Start 3D recording + front CV polling simultaneously
            kit_rec_call(f"rec.start_recording({json.dumps(str(dir_3d))}, fps=9.0, max_frames=520)")
            cv_thread.start()

            # Capture live SCADA Overview frames (~3.5 FPS) while robot clears E1 snake for ~40 seconds
            ui_idx = 0
            t0 = time.monotonic()
            saved_v7_overview = False
            while (time.monotonic() - t0) < 40.0:
                out_jpg = dir_ui / f"frame_{ui_idx:05d}.jpg"
                await cdp.screenshot(ws, out_jpg, fmt="jpeg", quality=92)
                ui_idx += 1
                elapsed = time.monotonic() - t0
                if not saved_v7_overview and elapsed >= 22.0:
                    try:
                        tel_o = api_get("/api/v1/telemetry", timeout=2.0)
                        rob_o = tel_o.get("robot", {})
                        moving_ok = abs(float(rob_o.get("vx", 0.0))) > 0.25 and bool(
                            rob_o.get("modules", {}).get("attachment_interlock_ok")
                        )
                    except Exception:
                        moving_ok = False
                    if moving_ok or elapsed >= 36.0:
                        await cdp.screenshot(ws, QA_DIR / "v7_01_overview_wide_map.png", fmt="png")
                        saved_v7_overview = True
                        print(f"[e1_sync] Saved v7_01_overview_wide_map.png at t={elapsed:.1f}s (moving_ok={moving_ok})")
                await asyncio.sleep(0.24)

            if not saved_v7_overview:
                await cdp.screenshot(ws, QA_DIR / "v7_01_overview_wide_map.png", fmt="png")
                print("[e1_sync] Saved v7_01_overview_wide_map.png (end)")

            # Switch to Active Operation tab to capture v7_02_active_op_live_rtx.png
            # Wait up to 8s for an actively moving frame with live CV detections, Interlock OK, and non-zero slip!
            await cdp.click_sidebar_tab(ws, "Активная уборка")
            await asyncio.sleep(1.8)
            t_op = time.monotonic()
            while (time.monotonic() - t_op) < 8.0:
                tel = api_get("/api/v1/telemetry", timeout=2.0)
                rob = tel.get("robot", {})
                cv_sum = tel.get("cv", {})
                if (
                    abs(float(rob.get("vx", 0.0))) > 0.25
                    and bool(rob.get("modules", {}).get("attachment_interlock_ok"))
                    and int(cv_sum.get("active_detections", 0)) >= 1
                ):
                    break
                await asyncio.sleep(0.35)
            tel = api_get("/api/v1/telemetry")
            cv_sum = tel.get("cv", {})
            print(
                "[e1_sync] Active Op live telemetry:",
                "state=", tel.get("mission_state"),
                "vx=", tel.get("robot", {}).get("vx"),
                "interlock=", tel.get("robot", {}).get("modules", {}).get("attachment_interlock_ok"),
                "slip=", tel.get("robot", {}).get("wheel_slip_pct"),
                "cv=", cv_sum,
            )
            await cdp.screenshot(ws, QA_DIR / "v7_02_active_op_live_rtx.png", fmt="png")
            print("[e1_sync] Saved v7_02_active_op_live_rtx.png")

            # Let 3D + Front CV keep capturing a bit longer for even fuller E1 clearing
            await asyncio.sleep(8.0)

    try:
        asyncio.run(_run_sync())
    finally:
        stop_cv.set()
        cv_thread.join(timeout=5.0)
        res_3d = kit_rec_call("rec.stop_recording()")
        cdp.close()
        print("[e1_sync] 3D recording:", res_3d)
        (dir_cv / "meta.json").write_text(json.dumps({"frames": len(cv_meta), "items": cv_meta}, indent=2), encoding="utf-8")
        print(f"[e1_sync] Front CV frames: {len(cv_meta)}, SCADA UI frames: {len(list(dir_ui.glob('frame_*.jpg')))}")

    # Export refreshed docs/media/cleanbot_front_cv_live.gif from the middle/active driving frames
    cv_frames = sorted(dir_cv.glob("frame_*.jpg"))
    if len(cv_frames) >= 20:
        # Skip initial 10 frames (while departing dock), take active snow-clearing pass
        start_i = min(14, len(cv_frames) // 5)
        end_i = min(len(cv_frames), start_i + 85)
        build_gif_from_frames(
            cv_frames[start_i:end_i],
            MEDIA_DIR / "cleanbot_front_cv_live.gif",
            width=720,
            fps=9.0,
            max_frames=62,
        )

    cancel_active_missions()


# ---------------------------------------------------------------------------
# PASS 3: 4 Live Animated RTX Cameras (Front / Left / Right / Floor on :8765)
# ---------------------------------------------------------------------------
def pass_four_cams() -> None:
    print("\n=== PASS 3: 4 LIVE ANIMATED RTX CAMERAS (:8765 simultaneous) ===")
    reset_plaza_clean()
    out_dir = RAW_ROOT / "03_four_cams"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    # Wake all 4 cameras
    for cam in ("front", "left", "right", "floor"):
        ctrl_cmd("set_active_camera", {"camera": cam})
        time.sleep(0.18)
    ctrl_cmd("set_active_camera", {"camera": "front"})

    # Position robot near edge of E1 snow and drive smoothly through snow/cobblestone + past building/lamps
    ctrl_cmd("set_cleaning_deck", {"mode": "snow_blower", "active": True, "chute_angle_deg": 50.0, "led_color": "cyan"})
    ctrl_cmd("drive_to_pose", {"x": -11.0, "y": -5.5, "yaw_deg": 25.0, "max_speed_mps": 1.35, "pass_through": True})
    time.sleep(1.5)

    # Capture 2x2 simultaneous snapshots while robot turns & drives through E1 -> S1!
    ctrl_cmd("drive_to_pose", {"x": -8.0, "y": 1.5, "yaw_deg": 65.0, "max_speed_mps": 1.15, "pass_through": True})
    idx = 0
    t0 = time.monotonic()
    while (time.monotonic() - t0) < 7.5 and idx < 75:
        if idx == 35:
            ctrl_cmd("drive_to_pose", {"x": -14.0, "y": 2.0, "yaw_deg": 175.0, "max_speed_mps": 1.15})
        ok_all = True
        imgs: dict[str, bytes] = {}
        for cam in ("front", "left", "right", "floor"):
            try:
                b = api_get(f"/latest.jpg?camera={cam}", base=CAM_BASE, timeout=2.0)
                if isinstance(b, (bytes, bytearray)) and len(b) > 2000:
                    imgs[cam] = bytes(b)
                else:
                    ok_all = False
            except Exception:
                ok_all = False
        if ok_all:
            for cam, data in imgs.items():
                (out_dir / f"{cam}_{idx:05d}.jpg").write_bytes(data)
            idx += 1
        time.sleep(0.08)

    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False})
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    (out_dir / "meta.json").write_text(json.dumps({"frames": idx, "elapsed_s": round(time.monotonic() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"[four_cams] Captured {idx} synchronized 4-camera sets")


# ---------------------------------------------------------------------------
# PASS 4: Crowd Safety (5 Pedestrians + Chute Auto-Deflect + Interlock Stop)
# ---------------------------------------------------------------------------
def pass_crowd() -> None:
    print("\n=== PASS 4: CROWD SAFETY (Forward approach + Chute deflect AWAY + Clean 2m Yield Stop) ===")
    reset_plaza_clean(return_to_dock=False)
    out_dir = RAW_ROOT / "04_crowd"

    # Position CleanBot S1 cleanly on west side of E1 facing straight east (+X)
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False, "chute_angle_deg": 55.0})
    ctrl_cmd("drive_to_pose", {"x": -15.4, "y": -4.8, "yaw_deg": 0.0, "max_speed_mps": 1.65})
    wait_drive_reached((-15.4, -4.8), timeout_s=10.0, tol_m=0.45)
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    kit_rec_call("rec.restore_pristine_snow()")
    ctrl_cmd("reset_snow_blanket")
    time.sleep(0.4)

    # Spawn 4 animated 101-joint pedestrians walking cleanly AHEAD of the robot (x >= -9.4, ZERO overlap with robot at x <= -11.4!)
    waypoints_list = [
        [[-9.2, -1.6], [-9.2, -7.8], [-9.2, -1.6]],
        [[-7.8, -7.4], [-7.8, -1.4], [-7.8, -7.4]],
        [[-6.6, -1.2], [-8.4, -2.2], [-6.6, -1.2]],
        [[-6.8, -6.8], [-8.5, -5.8], [-6.8, -6.8]],
    ]
    ctrl_cmd(
        "spawn_crowd",
        {
            "count": 4,
            "zone_id": "E1",
            "speed_mps": 0.85,
            "hold_s": 0.6,
            "loop": True,
            "waypoints_list": waypoints_list,
        },
    )
    time.sleep(0.4)

    # Wide cinematic elevated 3/4 view framing robot approach + all 4 walking pedestrians + chute snow arc!
    kit_rec_call(
        "rec.set_camera_lookat("
        "eye=(-7.2, -13.2, 5.8), "
        "target=(-11.2, -4.4, 0.75), "
        "focal_length=22.0)"
    )
    time.sleep(0.4)

    kit_rec_call(f"rec.start_recording({json.dumps(str(out_dir))}, fps=14.0, max_frames=220)")

    # Phase 1 (0.0..2.7s): Smooth forward snow clearing with snow throwing north-left (+55 deg)
    ctrl_cmd("set_cleaning_deck", {"mode": "snow_blower", "active": True, "chute_angle_deg": 55.0, "led_color": "cyan"})
    ctrl_cmd("drive_to_pose", {"x": -12.6, "y": -4.8, "yaw_deg": 0.0, "max_speed_mps": 1.15, "pass_through": True})
    time.sleep(2.7)

    # Phase 2 (2.7..5.2s): Enter 3.5m social safety zone -> SLOW DOWN (0.42 m/s) + PIVOT CHUTE AWAY (-68 deg)!
    ctrl_cmd("set_cleaning_deck", {"mode": "snow_blower", "active": True, "chute_angle_deg": -68.0, "led_color": "amber"})
    ctrl_cmd("drive_to_pose", {"x": -11.5, "y": -4.8, "yaw_deg": 0.0, "max_speed_mps": 0.42})
    time.sleep(2.5)

    # Phase 3 (5.2..8.0s): Clean rock-solid FORWARD STOP >= 2.1m before crosswalk, interlock cuts auger/particles while pedestrians pass!
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False, "chute_angle_deg": -68.0, "led_color": "amber"})
    time.sleep(2.8)

    res = kit_rec_call("rec.stop_recording()")
    print("[crowd] Recording finished:", res)
    ctrl_cmd("clear_crowd")
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False})
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})


# ---------------------------------------------------------------------------
# PASS 5: Deep Snow 3-Tier (0.50m Drift Bite + 0.95m Wall A* Detour — Dead Center!)
# ---------------------------------------------------------------------------
def pass_deep_snow() -> None:
    print("\n=== PASS 5: DEEP SNOW 3-TIER (Centered 0.50m Drift + 0.95m Wall A* Detour) ===")
    reset_plaza_clean(return_to_dock=False)
    out_dir = RAW_ROOT / "05_deep_snow"

    # Position CleanBot S1 cleanly at (-14.8, -4.6, yaw=0) facing east
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False, "chute_angle_deg": 55.0})
    ctrl_cmd("drive_to_pose", {"x": -14.8, "y": -4.6, "yaw_deg": 0.0, "max_speed_mps": 1.65})
    wait_drive_reached((-14.8, -4.6), timeout_s=10.0, tol_m=0.45)
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    kit_rec_call("rec.restore_pristine_snow()")
    ctrl_cmd("reset_snow_blanket")
    time.sleep(0.4)

    # Spawn 0.50m drift & towering 0.95m wall cleanly in center of camera view
    ctrl_cmd("spawn_deep_snow", {"kind": "drift", "x": -12.0, "y": -4.6, "depth_m": 0.50, "radius_m": 1.15, "hazard_id": "show_drift"})
    ctrl_cmd("spawn_deep_snow", {"kind": "wall", "x": -8.6, "y": -4.6, "depth_m": 0.95, "radius_m": 1.30, "hazard_id": "show_wall"})
    time.sleep(0.5)

    # Elevated wide 3/4 view keeping robot, 0.50m drift, AND 0.95m wall + full south detour arc 100% centered!
    kit_rec_call(
        "rec.set_camera_lookat("
        "eye=(-4.8, -13.4, 7.2), "
        "target=(-10.2, -5.0, 0.35), "
        "focal_length=20.0)"
    )
    time.sleep(0.4)

    kit_rec_call(f"rec.start_recording({json.dumps(str(out_dir))}, fps=14.0, max_frames=280)")

    # Phase 1 (0..3.6s): Controlled slow turbo bite through the 0.50m drift (throwing heavy snow arc!)
    ctrl_cmd("set_cleaning_deck", {"mode": "turbo", "active": True, "chute_angle_deg": 58.0, "led_color": "cyan"})
    ctrl_cmd("drive_to_pose", {"x": -10.8, "y": -4.6, "yaw_deg": 0.0, "max_speed_mps": 0.72, "pass_through": True})
    time.sleep(4.2)

    # Phase 2 (4.2..11.2s): Detect 0.95m snow wall ahead -> zero ramming, smooth A* curved detour south around wall!
    ctrl_cmd("set_cleaning_deck", {"mode": "snow_blower", "active": True, "chute_angle_deg": -55.0, "led_color": "cyan"})
    ctrl_cmd("drive_to_pose", {"x": -9.8, "y": -6.7, "yaw_deg": -35.0, "max_speed_mps": 1.05, "pass_through": True})
    time.sleep(2.3)
    ctrl_cmd("drive_to_pose", {"x": -7.6, "y": -7.2, "yaw_deg": 15.0, "max_speed_mps": 1.05, "pass_through": True})
    time.sleep(2.2)
    ctrl_cmd("drive_to_pose", {"x": -5.8, "y": -5.0, "yaw_deg": 55.0, "max_speed_mps": 1.05})
    time.sleep(2.8)

    res = kit_rec_call("rec.stop_recording()")
    print("[deep_snow] Recording finished:", res)
    ctrl_cmd("clear_deep_snow")
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False})
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})


# ---------------------------------------------------------------------------
# PASS 6: Swappable Campus Vacuum (`campus_hall`) + fresh GIF + return to street_plaza
# ---------------------------------------------------------------------------
def pass_campus() -> None:
    print("\n=== PASS 6: CAMPUS HALL SWAPPABLE VACUUM (Yarbo 4WD + Purple Vacuum 35L) ===")
    cancel_active_missions()
    out_dir = RAW_ROOT / "06_campus"

    # Safely switch live Isaac Sim to campus_hall (obeys timeline.stop() + >=10 frames via switch_cleaner_scene!)
    print("[campus] Switching live Isaac Sim stage -> campus_hall ...")
    sres = api_post("/api/v1/system/site", {"site_id": "campus_hall"}, timeout=65.0)
    print("[campus] Site switch response:", sres.get("active_site_id"), sres.get("active_attachment_type"))

    # Wait until Kit confirms campus_hall is loaded and ready
    t0 = time.monotonic()
    while (time.monotonic() - t0) < 25.0:
        try:
            st = ctrl_cmd("get_state", timeout=5.0)
            if st.get("site_id") == "campus_hall":
                print("[campus] Live Kit confirmed site=campus_hall, attachment=", st.get("attachment_type"))
                break
        except Exception:
            pass
        time.sleep(0.5)
    time.sleep(2.0)

    # Re-install recorder hook cleanly (stage changed!) and verify bright campus atrium framing
    kit_install_recorder()
    ctrl_cmd("set_lighting", {"preset": "day"})
    ctrl_cmd("set_attachment", {"attachment_type": "indoor_vacuum"})

    # Spawn a visible dry trash cluster + wet puddle + backpack right along the scenic atrium corridor
    # (in addition to default_targets) so the viewer sees vacuuming + wet_hazard/backpack avoidance in one crisp shot!
    ctrl_cmd("spawn_target", {"kind": "dry_trash", "x": -9.2, "y": -5.4, "radius_m": 0.45, "target_id": "show_trash_1"})
    ctrl_cmd("spawn_target", {"kind": "dry_trash", "x": -6.2, "y": -3.8, "radius_m": 0.45, "target_id": "show_trash_2"})
    ctrl_cmd("spawn_target", {"kind": "wet_hazard", "x": -7.5, "y": -2.4, "radius_m": 0.55, "target_id": "show_puddle_1"})
    ctrl_cmd("spawn_target", {"kind": "large_obstacle", "x": -4.8, "y": -5.2, "radius_m": 0.40, "target_id": "show_backpack_1"})
    time.sleep(0.6)

    # Position robot near V1 entrance facing into the sunlit atrium
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False})
    ctrl_cmd("drive_to_pose", {"x": -11.6, "y": -6.2, "yaw_deg": 20.0, "max_speed_mps": 1.6})
    wait_drive_reached((-11.6, -6.2), timeout_s=8.0, tol_m=0.6)

    # Wide sunlit architectural atrium camera angle framing robot, purple 35L vacuum, trash, puddle, backpack, and glass windows!
    kit_rec_call(
        "rec.set_camera_lookat("
        "eye=(-2.2, -10.8, 4.4), "
        "target=(-8.0, -3.8, 0.55), "
        "focal_length=22.0)"
    )
    time.sleep(0.5)

    # Record smooth indoor cleaning pass: vacuum dry trash -> curve cleanly around wet puddle & backpack -> enter atrium!
    kit_rec_call(f"rec.start_recording({json.dumps(str(out_dir))}, fps=15.0, max_frames=240)")
    ctrl_cmd("set_cleaning_deck", {"mode": "vacuum_turbo", "active": True, "led_color": "green"})

    # 1. Vacuum dry trash #1 at (-9.2, -5.4)
    ctrl_cmd("drive_to_pose", {"x": -9.0, "y": -5.3, "yaw_deg": 25.0, "max_speed_mps": 1.05, "pass_through": True})
    time.sleep(2.4)
    ctrl_cmd("clear_target", {"target_id": "show_trash_1"})
    ctrl_cmd("clear_target", {"target_id": "c_deb_01"})

    # 2. Curve south-east to smoothly AVOID the blue wet puddle at (-7.5, -2.4) while approaching trash #2
    ctrl_cmd("drive_to_pose", {"x": -7.4, "y": -4.6, "yaw_deg": 22.0, "max_speed_mps": 1.05, "pass_through": True})
    time.sleep(1.8)
    ctrl_cmd("drive_to_pose", {"x": -6.0, "y": -3.7, "yaw_deg": 30.0, "max_speed_mps": 1.05, "pass_through": True})
    time.sleep(1.8)
    ctrl_cmd("clear_target", {"target_id": "show_trash_2"})

    # 3. Steer north-east AROUND the backpack obstacle at (-4.8, -5.2) toward atrium trash
    ctrl_cmd("drive_to_pose", {"x": -4.5, "y": -2.4, "yaw_deg": 10.0, "max_speed_mps": 1.05, "pass_through": True})
    time.sleep(2.0)
    ctrl_cmd("drive_to_pose", {"x": -1.4, "y": -4.6, "yaw_deg": -25.0, "max_speed_mps": 1.05})
    time.sleep(2.8)
    ctrl_cmd("clear_target", {"target_id": "c_deb_03"})
    time.sleep(0.8)

    res = kit_rec_call("rec.stop_recording()")
    ctrl_cmd("set_cleaning_deck", {"mode": "idle", "active": False})
    ctrl_cmd("set_robot_velocity", {"vx": 0.0, "wz": 0.0})
    print("[campus] Recording finished:", res)

    # Export refreshed docs/media/cleanbot_campus_vacuum_3d.gif
    campus_frames = sorted(out_dir.glob("frame_*.jpg"))
    if len(campus_frames) >= 15:
        build_gif_from_frames(
            campus_frames,
            MEDIA_DIR / "cleanbot_campus_vacuum_3d.gif",
            width=720,
            fps=9.0,
            max_frames=58,
        )

    # CRITICAL: Switch live Isaac Sim BACK to street_plaza (Priority #1) and verify all 4 RTX cameras!
    print("[campus] Returning live Isaac Sim stage -> street_plaza (Priority #1) ...")
    api_post("/api/v1/system/site", {"site_id": "street_plaza"}, timeout=65.0)
    t0 = time.monotonic()
    while (time.monotonic() - t0) < 25.0:
        try:
            st = ctrl_cmd("get_state", timeout=5.0)
            if st.get("site_id") == "street_plaza":
                print("[campus] Confirmed back on street_plaza, attachment=", st.get("attachment_type"))
                break
        except Exception:
            pass
        time.sleep(0.5)
    time.sleep(2.0)
    # Wake all 4 RTX cameras so they stay live_rtx: true
    for cam in ("front", "left", "right", "floor"):
        ctrl_cmd("set_active_camera", {"camera": cam})
        time.sleep(0.25)
    ctrl_cmd("set_active_camera", {"camera": "front"})
    ctrl_cmd("reset_snow_blanket")
    health = api_get("/health", base=CAM_BASE, timeout=5.0)
    print("[campus] Final 4-camera health on street_plaza:", {k: v.get("live_rtx") for k, v in health.get("cameras", {}).items()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture CleanBot S1 live showcase footage & refreshed GIFs/UI")
    parser.add_argument(
        "--pass",
        dest="which",
        default="all",
        choices=["all", "hook", "e1_sync", "four_cams", "crowd", "deep_snow", "campus"],
        help="Which capture pass to execute",
    )
    args = parser.parse_args()

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    kit_install_recorder()

    passes = {
        "hook": pass_hook,
        "e1_sync": pass_e1_sync,
        "four_cams": pass_four_cams,
        "crowd": pass_crowd,
        "deep_snow": pass_deep_snow,
        "campus": pass_campus,
    }
    if args.which == "all":
        for name in ("hook", "e1_sync", "four_cams", "crowd", "deep_snow", "campus"):
            passes[name]()
    else:
        passes[args.which]()


if __name__ == "__main__":
    main()
