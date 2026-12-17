"""FastAPI application for CleanBot S1 Modular Autonomous Snow & Campus Cleaning System.

Implements ALL REST endpoints (/api/v1/*), WebSockets (/ws/telemetry @ 10 Hz, /ws/events),
live MJPEG/JPEG camera streaming, Cyrillic PDF & UTF-8 BOM CSV reports, and frontend SPA mount.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
import threading
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

from adapters.mock_cleaner import MockCleanerAdapter
from adapters.real_cleaner import RealCleanerAdapter
from adapters.sim_cleaner import SimCleanerAdapter
from backend.blackbox import MissionBlackbox
from backend.camera_stream import CameraStreamManager, VALID_CAMERAS
from backend.database import DataService
from backend.models import (
    CameraActiveRequest,
    CleaningModeRequest,
    CreateMissionRequest,
    DemoTriggerRequest,
    IncidentReviewRequest,
    IsaacCrowdRequest,
    IsaacDeepSnowRequest,
    IsaacPedestrianRequest,
    IsaacSpawnTargetRequest,
    SensorHeaterRequest,
    SystemAttachmentRequest,
    SystemLightingRequest,
    SystemModeRequest,
    SystemNavEngineRequest,
    SystemSiteRequest,
    TeleopRequest,
    ZonesConfigRequest,
)
from backend.process_orchestrator import ProcessOrchestrator
from backend.reports import (
    build_mission_report,
    render_mission_report_csv,
    render_mission_report_pdf,
)
from backend.seed import seed_database_if_empty
from backend.system_manager import SystemManager
from mission._fallbacks import CoveragePlanner, load_robot_config, load_site_config
from mission.demo_scenarios import list_demo_scenarios
from mission.faults import FaultController
from mission.fsm import InvalidTransitionError
from mission.manager import MissionManager
from mission.outbox import PersistentOutbox


REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"


class EventBroadcastHub:
    """Thread-safe pub-sub hub bridging synchronous DataService events to async WS /ws/events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queues: set[asyncio.Queue[dict[str, Any]]] = set()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._queues.discard(q)

    def publish_from_thread(self, event: dict[str, Any]) -> None:
        with self._lock:
            loop = self._loop
            queues = list(self._queues)
        if loop is None or not queues or loop.is_closed():
            return

        def _deliver() -> None:
            for q in queues:
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    try:
                        q.get_nowait()
                        q.put_nowait(event)
                    except Exception:
                        pass

        try:
            loop.call_soon_threadsafe(_deliver)
        except RuntimeError:
            pass


def create_app(
    *,
    db_path: str | Path | None = None,
    media_dir: str | Path | None = None,
    outbox_path: str | Path | None = None,
    blackbox_dir: str | Path | None = None,
    adapter: MockCleanerAdapter | None = None,
    sim_adapter: SimCleanerAdapter | None = None,
    real_adapter: RealCleanerAdapter | None = None,
    process_orchestrator: ProcessOrchestrator | None = None,
    allow_real_spawn: bool | None = None,
    blackbox_interval_s: float = 0.2,
    seed_historical: bool = True,
    frontend_dist_dir: str | Path = FRONTEND_DIST_DIR,
    initial_mode: str | None = None,
    initial_nav_engine: str | None = None,
    auto_isaac: bool | None = None,
    auto_monitor_interval_s: float = 2.0,
    probe_timeout_s: float = 0.35,
) -> FastAPI:
    """Create a configured CleanBot S1 FastAPI application (isolated paths supported for tests)."""
    data_root = Path(os.environ.get("CLEANBOT_DATA_DIR", str(REPO_ROOT / "data")))
    eff_db = Path(db_path) if db_path else data_root / "cleaner.db"
    eff_media = Path(media_dir) if media_dir else data_root / "media"
    eff_outbox = Path(outbox_path) if outbox_path else data_root / "outbox.jsonl"
    if blackbox_dir is not None:
        eff_blackbox_dir = Path(blackbox_dir)
    elif db_path is not None:
        eff_blackbox_dir = eff_db.parent / "blackbox"
    else:
        eff_blackbox_dir = data_root / "blackbox"
    eff_dist = Path(frontend_dist_dir)
    eff_mode = initial_mode or os.environ.get("CLEANBOT_MODE", "mock")
    eff_nav_engine = initial_nav_engine or os.environ.get("CLEANBOT_NAV_ENGINE", "python_a_star")
    if auto_isaac is None:
        eff_auto_isaac = os.environ.get("CLEANBOT_AUTO_ISAAC", "").strip().lower() in ("1", "true", "yes", "on")
    else:
        eff_auto_isaac = bool(auto_isaac)

    if os.environ.get("CLEANBOT_DISABLE_REAL_SPAWN", "").strip().lower() in ("1", "true", "yes", "on"):
        eff_allow_real_spawn = False
    elif allow_real_spawn is not None:
        eff_allow_real_spawn = bool(allow_real_spawn)
    else:
        env_allow = os.environ.get("CLEANBOT_ALLOW_REAL_SPAWN", "").strip().lower()
        if env_allow in ("1", "true", "yes", "on"):
            eff_allow_real_spawn = True
        elif env_allow in ("0", "false", "no", "off"):
            eff_allow_real_spawn = False
        else:
            eff_allow_real_spawn = ("unittest" not in sys.modules) and ("pytest" not in sys.modules)

    state_holder: dict[str, Any] = {}
    event_hub = EventBroadcastHub()

    def _init_services() -> None:
        if state_holder.get("initialized"):
            return
        db = DataService(db_path=eff_db, media_dir=eff_media)
        seed_database_if_empty(db, include_historical=seed_historical)
        db.add_event_listener(event_hub.publish_from_thread)

        blackbox = MissionBlackbox(
            blackbox_dir=eff_blackbox_dir,
            sample_interval_s=blackbox_interval_s,
        )
        db.add_event_listener(blackbox.on_system_event)

        active_site = db.get_active_site()
        start_site_id = active_site["id"] if active_site else "street_plaza"

        mock_ad = adapter or MockCleanerAdapter(site_id=start_site_id)
        sim_ad = sim_adapter or SimCleanerAdapter(site_id=start_site_id)
        real_ad = real_adapter or RealCleanerAdapter(site_id=start_site_id, dry_run=True)

        outbox = PersistentOutbox(eff_outbox)
        faults = FaultController()
        cam_mgr = CameraStreamManager(lambda: state_holder["mission_manager"].adapter)
        mm = MissionManager(
            data_service=db,
            adapter=mock_ad,
            outbox=outbox,
            fault_controller=faults,
            on_frame_captured=cam_mgr.update_frames,
        )
        blackbox.set_active_mission_getter(mm.get_active_mission_id)
        sys_mgr = SystemManager(
            db=db,
            mission_manager=mm,
            mock_adapter=mock_ad,
            sim_adapter=sim_ad,
            real_adapter=real_ad,
            auto_isaac=eff_auto_isaac,
            auto_monitor_interval_s=auto_monitor_interval_s,
            probe_timeout_s=probe_timeout_s,
            initial_nav_engine=eff_nav_engine,
            process_orchestrator=process_orchestrator,
            blackbox=blackbox,
            camera_manager=cam_mgr,
            allow_real_spawn=eff_allow_real_spawn,
        )

        state_holder.update({
            "initialized": True,
            "db": db,
            "blackbox": blackbox,
            "process_orchestrator": sys_mgr.process_orchestrator,
            "mock_adapter": mock_ad,
            "sim_adapter": sim_ad,
            "real_adapter": real_ad,
            "outbox": outbox,
            "faults": faults,
            "camera_manager": cam_mgr,
            "mission_manager": mm,
            "system_manager": sys_mgr,
        })

        if eff_mode in ("isaac", "real_cleanbot"):
            try:
                sys_mgr.set_mode(eff_mode)
            except Exception:
                pass

    def svc() -> dict[str, Any]:
        if not state_holder.get("initialized"):
            _init_services()
        return state_holder

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _init_services()
        event_hub.bind_loop(asyncio.get_running_loop())
        bb_stop = asyncio.Event()

        async def _blackbox_sampler() -> None:
            interval = max(0.05, float(blackbox_interval_s))
            while not bb_stop.is_set():
                try:
                    s = svc()
                    mm_local: MissionManager = s["mission_manager"]
                    active_mid = mm_local.get_active_mission_id()
                    if active_mid is not None:
                        payload = await asyncio.to_thread(s["system_manager"].get_telemetry_payload)
                        await asyncio.to_thread(s["blackbox"].record_telemetry, active_mid, payload)
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(bb_stop.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    continue

        bb_task = asyncio.create_task(_blackbox_sampler())
        try:
            yield
        finally:
            bb_stop.set()
            bb_task.cancel()
            try:
                await bb_task
            except (asyncio.CancelledError, Exception):
                pass
            if state_holder.get("initialized"):
                sys_mgr: SystemManager | None = state_holder.get("system_manager")
                if sys_mgr is not None:
                    sys_mgr.shutdown()
                mm: MissionManager = state_holder["mission_manager"]
                active_mid = mm.get_active_mission_id()
                if active_mid is not None and mm.is_running():
                    mm.cancel_mission(active_mid)
                    mm.wait_for_mission(timeout_s=3.0)
                state_holder["db"].close()

    app = FastAPI(
        title="CleanBot S1 — Modular Autonomous Snow & Campus Cleaner SCADA API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.services = svc

    # -----------------------------------------------------------------------
    # 1. System & Configuration Endpoints
    # -----------------------------------------------------------------------
    @app.get("/api/v1/system/status")
    def get_system_status() -> dict[str, Any]:
        return svc()["system_manager"].get_status()

    @app.get("/api/v1/telemetry")
    def get_telemetry() -> dict[str, Any]:
        return svc()["system_manager"].get_telemetry_payload()

    @app.post("/api/v1/system/nav-engine")
    def post_system_nav_engine(req: SystemNavEngineRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].set_nav_engine(req.nav_engine)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/mode")
    def post_system_mode(req: SystemModeRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].set_mode(req.mode, manual=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/site")
    def post_system_site(req: SystemSiteRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].set_site(req.site_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/attachment")
    def post_system_attachment(req: SystemAttachmentRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].set_attachment(req.attachment_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/isaac/probe")
    def post_isaac_probe() -> dict[str, Any]:
        return svc()["system_manager"].probe_isaac()

    @app.post("/api/v1/system/isaac/pedestrian")
    def post_isaac_pedestrian(req: IsaacPedestrianRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].control_isaac_pedestrian(
                req.action,
                speed_mps=req.speed_mps,
                hold_s=req.hold_s,
                loop=req.loop,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/isaac/spawn-target")
    def post_isaac_spawn_target(req: IsaacSpawnTargetRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].spawn_isaac_target(
                req.kind,
                x=req.x,
                y=req.y,
                radius_m=req.radius_m,
                target_id=req.target_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/isaac/crowd")
    def post_isaac_crowd(req: IsaacCrowdRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].control_isaac_crowd(
                req.action,
                count=req.count,
                zone_id=req.zone_id,
                speed_mps=req.speed_mps,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/isaac/deep-snow")
    def post_isaac_deep_snow(req: IsaacDeepSnowRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].control_isaac_deep_snow(
                req.action,
                kind=req.kind,
                x=req.x,
                y=req.y,
                depth_m=req.depth_m,
                radius_m=req.radius_m,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/lighting")
    def post_system_lighting(req: SystemLightingRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].set_lighting(req.resolved())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/system/services")
    def get_system_services() -> dict[str, Any]:
        return svc()["system_manager"].get_services_status()

    @app.post("/api/v1/system/services/{service}/start")
    def post_system_service_start(service: str) -> dict[str, Any]:
        try:
            return svc()["system_manager"].start_service(service)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/system/services/{service}/stop")
    def post_system_service_stop(service: str) -> dict[str, Any]:
        try:
            return svc()["system_manager"].stop_service(service)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # -----------------------------------------------------------------------
    # 2. Map & Zones Endpoints
    # -----------------------------------------------------------------------
    @app.get("/api/v1/map")
    def get_map(site_id: str | None = Query(default=None)) -> dict[str, Any]:
        s = svc()
        db: DataService = s["db"]
        mm: MissionManager = s["mission_manager"]
        tel = mm.adapter.get_telemetry()
        eff_site = site_id or tel.site_id

        try:
            site_cfg = load_site_config(eff_site)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Site {eff_site!r} not found")

        db_site = db.get_site(eff_site) or {
            "id": eff_site,
            "site_id": eff_site,
            "name": site_cfg["name"],
            "environment": site_cfg["environment"],
            "attachment_type": site_cfg["attachment_type"],
            "uses_hopper": bool(site_cfg.get("uses_hopper", False)),
        }

        color_map = {z["id"]: z.get("color", "#818cf8") for z in site_cfg.get("zones", [])}
        rect_map = {z["id"]: z.get("rect_m", []) for z in site_cfg.get("zones", [])}
        zones = db.list_zones(site_id=eff_site)
        for z in zones:
            z["color"] = color_map.get(z["id"], "#818cf8")
            if not z.get("rect_m") and z["id"] in rect_map:
                z["rect_m"] = rect_map[z["id"]]

        # Active targets from live adapter when viewing active site, else default site targets
        if eff_site == tel.site_id and hasattr(mm.adapter, "get_targets"):
            targets = mm.adapter.get_targets()  # type: ignore[attr-defined]
        else:
            targets = [dict(t, cleared=False, flagged=False, bypassed=False) for t in site_cfg.get("default_targets", [])]

        # Coverage cells from active/latest mission on this site, else planned pending grid
        coverage_cells: list[dict[str, Any]] = []
        active_mid = mm.get_active_mission_id()
        if active_mid is not None:
            am = db.get_mission(active_mid)
            if am and am["site_id"] == eff_site:
                coverage_cells = db.list_coverage_cells(active_mid)
        if not coverage_cells:
            site_missions = db.list_missions(site_id=eff_site, limit=1)
            if site_missions:
                coverage_cells = db.list_coverage_cells(site_missions[0]["id"])
        if not coverage_cells:
            planner = CoveragePlanner(site_cfg, load_robot_config())
            coverage_cells = [
                {
                    "zone_id": c.zone_id,
                    "cell_index": c.cell_index,
                    "gx": c.gx,
                    "gy": c.gy,
                    "x": c.x,
                    "y": c.y,
                    "status": c.status,
                    "passes": c.passes,
                }
                for c in planner.plan()
            ]

        heatmap = [
            {
                "x": float(t["x"]),
                "y": float(t["y"]),
                "radius_m": float(t.get("radius_m", 0.9)),
                "kind": str(t["kind"]),
                "intensity": 0.15 if t.get("cleared") else (0.95 if t["kind"] in ("wet_snow", "wet_hazard", "ice_patch") else 0.7),
            }
            for t in targets
        ]

        return {
            "site": db_site,
            "bounds_m": site_cfg["bounds_m"],
            "dock_station": site_cfg["dock_station"],
            "snow_dump_zones": site_cfg.get("snow_dump_zones", []),
            "zones": zones,
            "static_obstacles": site_cfg.get("static_obstacles", []),
            "targets": targets,
            "coverage_cells": coverage_cells,
            "heatmap": heatmap,
        }

    @app.get("/api/v1/zones")
    def get_zones(site_id: str | None = Query(default=None)) -> dict[str, Any]:
        s = svc()
        eff_site = site_id or s["mission_manager"].adapter.get_telemetry().site_id
        zones = s["db"].list_zones(site_id=eff_site)
        return {"site_id": eff_site, "zones": zones, "items": zones}

    @app.put("/api/v1/zones/config")
    def put_zones_config(req: ZonesConfigRequest) -> dict[str, Any]:
        s = svc()
        eff_site = req.site_id or s["mission_manager"].adapter.get_telemetry().site_id
        updated = s["db"].update_zones_config([z.model_dump() for z in req.zones], site_id=eff_site)
        s["db"].record_event(
            category="operator",
            code="ZONES_CONFIG_UPDATED",
            message=f"Обновлена конфигурация зон для локации {eff_site}",
            actor=s["db"].get_active_user()["username"],
            payload={"site_id": eff_site, "zones_count": len(req.zones)},
        )
        return {"ok": True, "site_id": eff_site, "zones": updated, "items": updated}

    # -----------------------------------------------------------------------
    # 3. Missions Lifecycle Endpoints
    # -----------------------------------------------------------------------
    @app.get("/api/v1/missions")
    def get_missions(site_id: str | None = Query(default=None), limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        items = svc()["db"].list_missions(site_id=site_id, limit=limit)
        return {"items": items}

    @app.get("/api/v1/missions/{mission_id}")
    def get_mission_detail(mission_id: int) -> dict[str, Any]:
        s = svc()
        db: DataService = s["db"]
        mission = db.get_mission(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        out = dict(mission)
        out["incidents"] = db.list_incidents(mission_id=mission_id)
        out["service_cycles"] = db.list_service_cycles(mission_id)
        out["events"] = db.list_events(mission_id=mission_id, limit=100)
        out["blackbox_frames"] = s["blackbox"].get_frame_count(mission_id)
        return out

    @app.get("/api/v1/missions/{mission_id}/blackbox")
    def get_mission_blackbox(
        mission_id: int,
        recent_limit: int = Query(default=25, ge=0, le=200),
    ) -> dict[str, Any]:
        s = svc()
        if s["db"].get_mission(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        return s["blackbox"].get_summary(mission_id, recent_limit=recent_limit)

    @app.get("/api/v1/missions/{mission_id}/blackbox.jsonl")
    def get_mission_blackbox_jsonl(mission_id: int) -> Response:
        s = svc()
        if s["db"].get_mission(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        bb_path = s["blackbox"].get_file_path(mission_id)
        if not bb_path.is_file():
            raise HTTPException(status_code=404, detail=f"Blackbox file for mission {mission_id} not found")
        return Response(
            content=bb_path.read_bytes(),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="mission_{mission_id}.jsonl"'},
        )

    @app.post("/api/v1/missions")
    def post_create_mission(req: CreateMissionRequest) -> dict[str, Any]:
        try:
            return svc()["mission_manager"].create_mission(
                name=req.name,
                site_id=req.site_id,
                attachment_type=req.attachment_type,
                cleaning_mode=req.cleaning_mode,
                zone_ids=req.zone_ids,
                scenario_name=req.scenario_name,
                seed=req.seed,
                auto_start=req.auto_start,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/missions/{mission_id}/start")
    def post_start_mission(mission_id: int) -> dict[str, Any]:
        s = svc()
        try:
            res = s["mission_manager"].start_mission(mission_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        try:
            s["blackbox"].record_telemetry(
                mission_id,
                s["system_manager"].get_telemetry_payload(),
                force=True,
            )
        except Exception:
            pass
        return res

    @app.post("/api/v1/missions/{mission_id}/pause")
    def post_pause_mission(mission_id: int) -> dict[str, Any]:
        try:
            return svc()["mission_manager"].pause_mission(mission_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/v1/missions/{mission_id}/resume")
    def post_resume_mission(mission_id: int) -> dict[str, Any]:
        try:
            return svc()["mission_manager"].resume_mission(mission_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/v1/missions/{mission_id}/cancel")
    def post_cancel_mission(mission_id: int) -> dict[str, Any]:
        try:
            return svc()["mission_manager"].cancel_mission(mission_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/v1/missions/{mission_id}/return-to-station")
    def post_return_to_station(mission_id: int) -> dict[str, Any]:
        try:
            return svc()["mission_manager"].request_return_to_station(mission_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/v1/missions/{mission_id}/safe-stop")
    def post_mission_safe_stop(mission_id: int) -> dict[str, Any]:
        s = svc()
        if s["db"].get_mission(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        return s["mission_manager"].trigger_safe_stop(mission_id, actor=s["db"].get_active_user()["username"])

    # -----------------------------------------------------------------------
    # 4. Robot Direct Control Endpoints (E-STOP, Teleop, Attachment, Heater)
    # -----------------------------------------------------------------------
    @app.post("/api/v1/robot/safe-stop")
    def post_robot_safe_stop() -> dict[str, Any]:
        s = svc()
        return s["mission_manager"].trigger_safe_stop(actor=s["db"].get_active_user()["username"])

    @app.post("/api/v1/robot/clear-estop")
    def post_robot_clear_estop() -> dict[str, Any]:
        s = svc()
        return s["mission_manager"].clear_safe_stop(actor=s["db"].get_active_user()["username"])

    @app.post("/api/v1/robot/teleop")
    def post_robot_teleop(req: TeleopRequest) -> dict[str, Any]:
        mm: MissionManager = svc()["mission_manager"]
        ok = mm.adapter.set_velocity(req.vx, req.vy, req.wz, duration_s=req.duration_s)
        tel = mm.adapter.get_telemetry()
        return {
            "ok": ok,
            "estop_active": tel.estop_active,
            "pose": tel.pose.to_dict(),
            "vx": tel.vx,
            "wz": tel.wz,
            "modules": tel.modules.to_dict(),
        }

    @app.post("/api/v1/robot/cleaning-mode")
    def post_robot_cleaning_mode(req: CleaningModeRequest) -> dict[str, Any]:
        mm: MissionManager = svc()["mission_manager"]
        try:
            ok = mm.adapter.set_cleaning_mode(req.mode, chute_angle_deg=req.chute_angle_deg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        tel = mm.adapter.get_telemetry()
        return {
            "ok": ok,
            "cleaning_mode": tel.cleaning_mode,
            "chute_angle_deg": tel.chute_angle_deg,
            "modules": tel.modules.to_dict(),
            "auger_active": tel.auger_active,
            "plow_down": tel.plow_down,
            "brushes_active": tel.brushes_active,
        }

    @app.post("/api/v1/robot/sensor-heater")
    def post_robot_sensor_heater(req: SensorHeaterRequest) -> dict[str, Any]:
        mm: MissionManager = svc()["mission_manager"]
        enabled = mm.adapter.activate_sensor_heater(req.enabled)
        if enabled and hasattr(mm.adapter, "run_heater_step"):
            mm.adapter.run_heater_step(0.4)  # type: ignore[attr-defined]
        tel = mm.adapter.get_telemetry()
        svc()["db"].record_event(
            category="operator",
            code="SENSOR_HEATER_TOGGLED",
            message=f"Обогрев датчиков {'включён' if enabled else 'выключен'} оператором",
            actor=svc()["db"].get_active_user()["username"],
            payload={"enabled": enabled, "sensor_occlusion_pct": tel.resources.sensor_occlusion_pct},
        )
        return {
            "ok": True,
            "sensor_heater_active": tel.resources.sensor_heater_active,
            "sensor_occlusion_pct": tel.resources.sensor_occlusion_pct,
        }

    # -----------------------------------------------------------------------
    # 5. Incidents & Events Endpoints
    # -----------------------------------------------------------------------
    @app.get("/api/v1/incidents")
    def get_incidents(
        mission_id: int | None = Query(default=None),
        site_id: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        operator_status: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, Any]:
        items = svc()["db"].list_incidents(
            mission_id=mission_id,
            site_id=site_id,
            kind=kind,
            operator_status=operator_status,
            limit=limit,
        )
        return {"items": items}

    @app.patch("/api/v1/incidents/{incident_id}/review")
    def patch_incident_review(incident_id: int, req: IncidentReviewRequest) -> dict[str, Any]:
        s = svc()
        updated = s["db"].review_incident(
            incident_id,
            operator_status=req.operator_status,
            operator_note=req.operator_note,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
        s["db"].record_event(
            category="operator",
            code="INCIDENT_REVIEWED",
            message=f"Инцидент #{incident_id} ({updated['kind_ru']}) -> {updated['operator_status_ru']}",
            mission_id=updated["mission_id"],
            actor=s["db"].get_active_user()["username"],
            payload={"incident_id": incident_id, "operator_status": req.operator_status},
        )
        return updated

    @app.get("/api/v1/events")
    def get_events(
        mission_id: int | None = Query(default=None),
        category: str | None = Query(default=None),
        severity: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, Any]:
        items = svc()["db"].list_events(
            mission_id=mission_id,
            category=category,
            severity=severity,
            limit=limit,
        )
        return {"items": items}

    # -----------------------------------------------------------------------
    # 6. Camera Stream & Media Files
    # -----------------------------------------------------------------------
    @app.post("/api/v1/camera/active")
    def post_camera_active(req: CameraActiveRequest) -> dict[str, Any]:
        try:
            return svc()["system_manager"].set_active_camera(req.camera)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/camera/stream")
    async def get_camera_stream(
        request: Request,
        overlay: int = Query(default=1),
        camera: str = Query(default="front"),
        fps: float | None = Query(default=None),
        max_frames: int | None = Query(default=None),
    ) -> StreamingResponse:
        cam_role = str(camera or "front").strip().lower()
        if cam_role not in VALID_CAMERAS:
            raise HTTPException(status_code=400, detail=f"Unsupported camera {camera!r}. Valid: {VALID_CAMERAS}")
        cam: CameraStreamManager = svc()["camera_manager"]
        return StreamingResponse(
            cam.mjpeg_generator(
                overlay=bool(overlay),
                camera=cam_role,
                fps=fps,
                request=request,
                max_frames=max_frames,
            ),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/api/v1/camera/latest.jpg")
    def get_camera_latest(
        overlay: int = Query(default=1),
        camera: str = Query(default="front"),
    ) -> Response:
        cam_role = str(camera or "front").strip().lower()
        if cam_role not in VALID_CAMERAS:
            raise HTTPException(status_code=400, detail=f"Unsupported camera {camera!r}. Valid: {VALID_CAMERAS}")
        cam: CameraStreamManager = svc()["camera_manager"]
        jpeg = cam.get_latest_jpeg(overlay=bool(overlay), camera=cam_role)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/api/v1/media/{subpath:path}")
    def get_media_file(subpath: str) -> FileResponse:
        media_root = svc()["db"].media_dir.resolve()
        candidate = (media_root / subpath).resolve()
        if not str(candidate).startswith(str(media_root)) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(str(candidate))

    # -----------------------------------------------------------------------
    # 7. Mission Reports (JSON / Cyrillic PDF / UTF-8 BOM CSV)
    # -----------------------------------------------------------------------
    @app.get("/api/v1/reports/mission/{mission_id}")
    def get_mission_report_json(mission_id: int) -> dict[str, Any]:
        rep = build_mission_report(svc()["db"], mission_id)
        if rep is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        return rep

    @app.get("/api/v1/reports/mission/{mission_id}/pdf")
    def get_mission_report_pdf(mission_id: int) -> Response:
        pdf_bytes = render_mission_report_pdf(svc()["db"], mission_id)
        if pdf_bytes is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="cleanbot_mission_{mission_id}.pdf"'},
        )

    @app.get("/api/v1/reports/mission/{mission_id}/csv")
    def get_mission_report_csv(mission_id: int) -> Response:
        csv_bytes = render_mission_report_csv(svc()["db"], mission_id)
        if csv_bytes is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="cleanbot_mission_{mission_id}.csv"'},
        )

    # -----------------------------------------------------------------------
    # 8. Settings & 1-Click Demo Scenarios
    # -----------------------------------------------------------------------
    @app.get("/api/v1/settings")
    def get_settings() -> dict[str, Any]:
        return svc()["db"].get_settings()

    @app.put("/api/v1/settings")
    def put_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        s = svc()
        updates = payload["settings"] if ("settings" in payload and isinstance(payload["settings"], dict)) else payload
        return s["db"].update_settings(updates, actor=s["db"].get_active_user()["username"])

    @app.get("/api/v1/demo/scenarios")
    def get_demo_scenarios() -> dict[str, Any]:
        return {"items": list_demo_scenarios()}

    @app.post("/api/v1/demo/trigger")
    def post_demo_trigger(req: DemoTriggerRequest) -> dict[str, Any]:
        s = svc()
        try:
            sid = req.resolved_scenario_id()
            res = s["mission_manager"].trigger_demo_scenario(
                sid,
                params=req.params,
                wait_for_completion=req.wait_for_completion,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        mid = res.get("mission_id")
        if mid is not None:
            try:
                s["blackbox"].record_telemetry(
                    int(mid),
                    s["system_manager"].get_telemetry_payload(),
                    force=True,
                )
            except Exception:
                pass
        return res

    @app.post("/api/v1/demo/reset")
    def post_demo_reset() -> dict[str, Any]:
        s = svc()
        s["system_manager"].clear_local_stage5_hazards()
        return s["mission_manager"].reset_demo_faults()

    # -----------------------------------------------------------------------
    # 9. WebSockets: /ws/telemetry (~10 Hz) and /ws/events
    # -----------------------------------------------------------------------
    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        sys_mgr: SystemManager = svc()["system_manager"]
        try:
            while True:
                payload = await asyncio.to_thread(sys_mgr.get_telemetry_payload)
                await websocket.send_json(payload)
                await asyncio.sleep(0.1)  # ~10 Hz
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception:
            pass

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        q = event_hub.subscribe()
        try:
            while True:
                evt = await q.get()
                await websocket.send_json(evt)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            event_hub.unsubscribe(q)

    # -----------------------------------------------------------------------
    # 10. Frontend SPA Serving (frontend/dist) + Friendly Fallback
    # -----------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend_spa(full_path: str = "") -> Response:
        if full_path.startswith("api/") or full_path.startswith("ws/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        index_html = eff_dist / "index.html"
        if eff_dist.is_dir():
            candidate = (eff_dist / full_path).resolve()
            if full_path and str(candidate).startswith(str(eff_dist.resolve())) and candidate.is_file():
                return FileResponse(str(candidate))
            if index_html.is_file():
                return FileResponse(str(index_html))
        return HTMLResponse(
            content="""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>CleanBot S1 — Пульт диспетчера SCADA</title>
<style>
  body { background:#090D16; color:#E2E8F0; font-family:Segoe UI,Inter,sans-serif; display:flex; align-items:center; justify-content:center; min-height:100vh; margin:0; }
  .card { background:#111827; border:1px solid rgba(139,92,246,0.35); border-radius:14px; padding:32px 36px; max-width:580px; box-shadow:0 20px 50px rgba(0,0,0,0.5); }
  h1 { color:#A78BFA; margin:0 0 10px; font-size:22px; }
  p { color:#94A3B8; line-height:1.55; font-size:14px; }
  a { color:#38BDF8; text-decoration:none; font-weight:600; }
  code { background:#1E293B; padding:2px 6px; border-radius:4px; color:#C4B5FD; }
</style></head>
<body><div class="card">
  <h1>CleanBot S1 — Снегоуборка и кампусный пылесос (SCADA API)</h1>
  <p>Сервер FastAPI, БД SQLite WAL (<code>street_plaza</code> активна по умолчанию + <code>campus_hall</code>), 16-состояний FSM, 3-модульный interlock и WebSocket 10 Гц работают штатно.</p>
  <p>Фронтенд <code>frontend/dist</code> ещё не собран. После слияния веток он автоматически откроется здесь.</p>
  <p>Ссылки: <a href="/api/v1/system/status">/api/v1/system/status</a> · <a href="/docs">/docs (Swagger API)</a> · <a href="/api/v1/camera/latest.jpg">Камера (JPEG)</a></p>
</div></body></html>""",
            status_code=200,
        )

    return app


app = create_app()
