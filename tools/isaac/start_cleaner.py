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


def _enable_realtime_stepping() -> None:
    """Disable Kit fixed-dt manual run-loop mode so CPU PhysX runs at true 1.0x wall-clock speed."""
    try:
        import carb.settings

        settings = carb.settings.get_settings()
        settings.set("/app/player/useFixedTimeStepping", False)
        settings.set("/app/player/useFastMode", False)
        settings.set("/persistent/simulation/minFrameRate", 10)
    except Exception:
        pass
    try:
        import omni.kit.loop

        iface = omni.kit.loop._loop.acquire_loop_interface()
        iface.set_manual_mode(False, "main")
        iface.set_manual_mode(False, "rendering_0")
    except Exception:
        pass


def _sync_rtx_camera_exposure(stage: Any, prim_paths: tuple[str, ...]) -> None:
    """Author canonical physical camera exposure on session layer so USDRT/Fabric never drifts to f/1.0, 1.0s after stage switches."""
    if stage is None:
        return
    try:
        from pxr import Sdf, Usd

        session = stage.GetSessionLayer() or stage.GetRootLayer()
        with Usd.EditContext(stage, session):
            for path in prim_paths:
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.IsValid():
                    continue
                prim.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(5.0)
                prim.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(100.0)
                prim.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float).Set(0.02)
                prim.CreateAttribute("exposure:responsivity", Sdf.ValueTypeNames.Float).Set(1.1026709)
    except Exception:
        pass


def _tune_physx_realtime(stage: Any) -> None:
    """Tune CPU PhysX scene timestep to 60 Hz on session layer for >=25 FPS live 4WD + heightfield sim."""
    if stage is None:
        return
    try:
        from pxr import Usd

        ps = stage.GetPrimAtPath("/PhysicsScene")
        if ps and ps.IsValid():
            session = stage.GetSessionLayer() or stage.GetRootLayer()
            with Usd.EditContext(stage, session):
                attr = ps.GetAttribute("physxScene:timeStepsPerSecond")
                if attr:
                    attr.Set(60)
    except Exception:
        pass


def _attach_cleanbot_cameras(stage: Any) -> dict[str, Any]:
    """Attach read-only RTX camera sensors for FrontCamera & FloorCamera (never closes render products)."""
    import carb

    _sync_rtx_camera_exposure(
        stage,
        (
            "/World/Robot/PerceptionDeck/Sensors/FrontCamera",
            "/World/Robot/PerceptionDeck/Sensors/FloorCamera",
        ),
    )
    cameras: dict[str, Any] = {}
    try:
        from isaacsim.sensors.camera import Camera
    except Exception as exc:
        carb.log_warn(f"CleanBot RTX camera import skipped: {exc!r}")
        setattr(sys, "_cleanbot_cameras", cameras)
        return cameras

    for role, prim_path, res in (
        ("front", "/World/Robot/PerceptionDeck/Sensors/FrontCamera", (1280, 720)),
        ("floor", "/World/Robot/PerceptionDeck/Sensors/FloorCamera", (640, 360)),
    ):
        if not (stage and stage.GetPrimAtPath(prim_path).IsValid()):
            continue
        try:
            cam = Camera(prim_path=prim_path, resolution=res)
            cam.initialize()
            cameras[role] = cam
        except Exception as exc:
            carb.log_warn(f"CleanBot RTX camera '{role}' ({prim_path}) attach failed: {exc!r}")
    setattr(sys, "_cleanbot_cameras", cameras)
    return cameras


def _aim_overview_camera(stage: Any) -> bool:
    """Aim primary Isaac Sim viewport to `/World/Review/Overview` and sync physical exposure."""
    import carb

    overview = "/World/Review/Overview"
    _sync_rtx_camera_exposure(stage, (overview,))
    try:
        from omni.kit.viewport.utility import get_viewport_from_window_name

        viewport = get_viewport_from_window_name()
        if viewport is not None and stage and stage.GetPrimAtPath(overview).IsValid():
            viewport.camera_path = overview
            return True
    except Exception as exc:
        carb.log_warn(f"CleanBot overview camera select skipped: {exc!r}")
    return False


async def switch_cleaner_scene(
    site_id: str,
    *,
    wait_frames: int = 10,
) -> dict[str, Any]:
    """Live Isaac Sim 6.1 async site switch (`street_plaza` <-> `campus_hall`) keeping `:8227`/`:8765` alive.

    Strictly follows Isaac Sim 6.1 safety rules:
      - NEVER manually closes or destroys active camera render products.
      - Pauses polling/stepping (`begin_stage_switch`), calls `timeline.stop()`, waits >= 10 frames.
      - Opens `scenes/<site_id>.usda` via `open_stage_async`.
      - Re-attaches `FrontCamera`/`FloorCamera`, selects `/World/Review/Overview`, calls `timeline.play()`.
      - Updates stage on `LiveCleanerController` and resumes camera HTTP polling.
    """
    import omni.kit.app
    import omni.timeline
    import omni.usd

    from live_scene_controller import _CAM_HTTP_SYS_ATTR, _CTRL_SYS_ATTR

    if site_id not in SITE_SCENE_MAP:
        raise ValueError(f"Unsupported site_id {site_id!r}; expected one of {tuple(SITE_SCENE_MAP)}")
    scene_path = SITE_SCENE_MAP[site_id]
    if not scene_path.is_file():
        raise FileNotFoundError(f"USD scene not found: {scene_path}")

    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    ctx = omni.usd.get_context()

    ctrl = getattr(sys, _CTRL_SYS_ATTR, None)
    cam_srv = getattr(sys, _CAM_HTTP_SYS_ATTR, None)

    if ctrl is not None and callable(getattr(ctrl, "begin_stage_switch", None)):
        ctrl.begin_stage_switch()
    if cam_srv is not None and callable(getattr(cam_srv, "begin_stage_switch", None)):
        cam_srv.begin_stage_switch()

    new_stage = None
    try:
        # 1. Stop timeline and wait >= 10 frames BEFORE open_stage_async (Isaac Sim 6.1 ironclad rule!)
        timeline.stop()
        for _ in range(max(10, int(wait_frames))):
            await app.next_update_async()

        # 2. Open target OpenUSD stage cleanly (Kit tears down old stage resources safely)
        ok, err = await ctx.open_stage_async(scene_path.as_posix())
        if not ok:
            raise RuntimeError(f"Failed to open stage {scene_path}: {err}")
        for _ in range(4):
            await app.next_update_async()

        new_stage = ctx.get_stage()
        _tune_physx_realtime(new_stage)

        # 3. Aim primary viewport to `/World/Review/Overview`
        overview_ok = _aim_overview_camera(new_stage)

        # 4. Extend timeline range, play physics, settle, then disable Kit fixed-dt manual_mode for true 1.0x real-time
        try:
            timeline.set_end_time(max(3600.0, float(timeline.get_end_time())))
            timeline.set_looping(True)
        except Exception:
            pass
        timeline.play()
        for _ in range(3):
            await app.next_update_async()
        if not timeline.is_playing():
            timeline.play()
            await app.next_update_async()
        _enable_realtime_stepping()

        # 5. Re-attach FrontCamera & FloorCamera RTX sensors read-only AFTER timeline.play() so Replicator annotators stay bound
        cameras = _attach_cleanbot_cameras(new_stage)
        for _ in range(3):
            await app.next_update_async()

        # 6. Update LiveCleanerController stage
        if ctrl is not None and callable(getattr(ctrl, "set_stage", None)):
            ctrl.set_stage(new_stage)

        return {
            "ok": True,
            "site_id": site_id,
            "scene_path": scene_path.as_posix(),
            "cameras_attached": sorted(cameras.keys()),
            "overview_selected": overview_ok,
        }
    finally:
        if ctrl is not None and callable(getattr(ctrl, "end_stage_switch", None)):
            ctrl.end_stage_switch(new_stage)
        if cam_srv is not None and callable(getattr(cam_srv, "end_stage_switch", None)):
            cam_srv.end_stage_switch()


async def safe_open_cleaner_scene(
    site_id: str = DEFAULT_SITE_ID,
    *,
    wait_frames: int = 10,
    tcp_port: int = 8227,
    http_port: int = 8765,
) -> dict[str, Any]:
    """Safely stop timeline, wait ~10 frames, open the target CleanBot scene, and launch controllers."""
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
    _tune_physx_realtime(stage)

    # 3. Aim primary viewport to Overview camera
    _aim_overview_camera(stage)

    # 4. Extend timeline range, play physics, settle, then disable Kit fixed-dt manual_mode for true 1.0x real-time
    try:
        timeline.set_end_time(max(3600.0, float(timeline.get_end_time())))
        timeline.set_looping(True)
    except Exception:
        pass
    timeline.play()
    for _ in range(3):
        await app.next_update_async()
    if not timeline.is_playing():
        timeline.play()
        await app.next_update_async()
    _enable_realtime_stepping()

    # 5. Attach read-only RTX camera sensors AFTER timeline.play() so Replicator annotators stay bound across stage reloads
    cameras = _attach_cleanbot_cameras(stage)
    for _ in range(3):
        await app.next_update_async()

    services = start_live_services(
        tcp_port=tcp_port,
        http_port=http_port,
        stage=stage,
        attach_kit_stream=True,
        site_switch_callback=switch_cleaner_scene,
    )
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
