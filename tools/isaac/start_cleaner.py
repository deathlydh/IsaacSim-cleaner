"""Isaac Sim 6.1 Kit Entrypoint for CleanBot S1 (executed inside running Kit via `:8226`).

NEVER run this directly from a headless agent; invoke inside a user-launched Isaac Sim 6.1
session via `isaacsim_send.py --file tools/isaac/start_cleaner.py`.

Follows NVIDIA Isaac Sim 6.1 lifecycle safety rules:
  1. Stops timeline (`timeline.stop()`) and awaits 10 app update frames BEFORE `open_stage`.
  2. Opens `scenes/street_plaza.usda` (default) or `scenes/campus_hall.usda`.
  3. Attaches `FrontCamera` and `FloorCamera` RTX sensors read-only (never closes active
     render products mid-session; cleans up strictly on `StageEventType.CLOSING`).
  4. Starts `LiveCleanerController` on TCP `127.0.0.1:8227` and `CleanerCameraHttpServer` on
     HTTP `127.0.0.1:8765`, aims viewport to `/World/Review/Overview`, and plays timeline.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CLEANBOT_PROJECT_ROOT", str(HERE.parents[1]))).resolve()
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SITE_SCENE_MAP = {
    "street_plaza": ROOT / "scenes" / "street_plaza.usda",
    "campus_hall": ROOT / "scenes" / "campus_hall.usda",
}

DEFAULT_SITE_ID = "street_plaza"


async def safe_open_cleaner_scene(
    site_id: str = DEFAULT_SITE_ID,
    *,
    wait_frames: int = 10,
    tcp_port: int = 8227,
    http_port: int = 8765,
) -> dict[str, Any]:
    """Safely stop timeline, wait ~10 frames, open the target CleanBot scene, and launch controllers."""
    import carb
    import omni.kit.app
    import omni.timeline
    import omni.usd

    from live_scene_controller import start_live_services, stop_live_services

    if site_id not in SITE_SCENE_MAP:
        raise ValueError(f"Unsupported site_id {site_id!r}; expected one of {tuple(SITE_SCENE_MAP)}")
    scene_path = SITE_SCENE_MAP[site_id]
    if not scene_path.is_file():
        raise FileNotFoundError(f"USD scene not found: {scene_path}")

    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    ctx = omni.usd.get_context()

    # 1. Stop live services & timeline, then wait >= 10 frames before open_stage (Isaac Sim 6.1 ironclad rule!)
    stop_live_services()
    if timeline.is_playing():
        timeline.stop()
    for _ in range(max(10, int(wait_frames))):
        await app.next_update_async()

    # 2. Open target OpenUSD stage cleanly
    ok, err = await ctx.open_stage_async(scene_path.as_posix())
    if not ok:
        raise RuntimeError(f"Failed to open stage {scene_path}: {err}")
    for _ in range(4):
        await app.next_update_async()

    stage = ctx.get_stage()

    # 3. Attach read-only RTX camera sensors for FrontCamera & FloorCamera (never pause/close render products)
    cameras: dict[str, Any] = {}
    try:
        from isaacsim.sensors.camera import Camera

        for role, prim_path in (
            ("front", "/World/Robot/PerceptionDeck/Sensors/FrontCamera"),
            ("floor", "/World/Robot/PerceptionDeck/Sensors/FloorCamera"),
        ):
            if stage and stage.GetPrimAtPath(prim_path).IsValid():
                cam = Camera(prim_path=prim_path, resolution=(1280, 720), frequency=10)
                cam.initialize()
                cameras[role] = cam
    except Exception as exc:
        carb.log_warn(f"CleanBot RTX camera sensor attach skipped/partial: {exc!r}")
    setattr(sys, "_cleanbot_cameras", cameras)

    # 4. Aim primary viewport to Overview camera
    try:
        from omni.kit.viewport.utility import get_viewport_from_window_name

        viewport = get_viewport_from_window_name()
        overview = "/World/Review/Overview"
        if viewport is not None and stage and stage.GetPrimAtPath(overview).IsValid():
            viewport.camera_path = overview
    except Exception as exc:
        carb.log_warn(f"CleanBot overview camera select skipped: {exc!r}")

    # 5. Play timeline & start TCP :8227 + HTTP :8765 services
    timeline.play()
    for _ in range(3):
        await app.next_update_async()

    services = start_live_services(tcp_port=tcp_port, http_port=http_port, stage=stage, attach_kit_stream=True)
    return {
        "ok": bool(services.get("ok")),
        "site_id": site_id,
        "scene_path": scene_path.as_posix(),
        "cameras_attached": sorted(cameras.keys()),
        "services": services,
    }


def _run_from_kit_exec() -> Any:
    """Entrypoint when executed via `run_in_kit.py` (--exec) or `isaacsim_send.py --file`."""
    raw_site = globals().get("site_id") or os.environ.get("CLEANBOT_SITE_ID") or DEFAULT_SITE_ID
    target_site = str(raw_site).strip() or DEFAULT_SITE_ID
    tcp_port = int(globals().get("tcp_port", 8227))
    http_port = int(globals().get("http_port", 8765))
    return asyncio.ensure_future(
        safe_open_cleaner_scene(site_id=target_site, tcp_port=tcp_port, http_port=http_port)
    )


if __name__ == "__main__":
    # Only runs when invoked inside a live Kit session (never from offline unittest imports)
    try:
        import omni.kit.app  # noqa: F401

        _kit_task = _run_from_kit_exec()
    except ImportError:
        print("start_cleaner.py is an Isaac Sim 6.1 Kit entrypoint (run via run_in_kit.py or python_server :8226).")
