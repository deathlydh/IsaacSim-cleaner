"""Idempotent database seeder for CleanBot S1 (street_plaza active by default + 2 historical shifts)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2

from backend.database import DataService
from backend.models import DEFAULT_SYSTEM_SETTINGS
from mission._fallbacks import (
    CoveragePlanner,
    DebrisSceneSimulator,
    analyze_floor_frame,
    annotate_frame,
    compare_before_after,
    load_robot_config,
    load_site_config,
)


def _iso_ago(minutes: int) -> str:
    dt = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _rect_to_polygon(rect_m: list[float]) -> tuple[list[list[float]], float]:
    x0, y0, x1, y1 = [float(v) for v in rect_m]
    poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    area = max(0.0, (x1 - x0) * (y1 - y0))
    return poly, round(area, 2)


def _save_jpeg(path: Path, rgb: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])


def _seed_site_and_zones(db: DataService, site_id: str, *, is_active: bool) -> dict[str, Any]:
    cfg = load_site_config(site_id)
    bounds = cfg["bounds_m"]
    dock = cfg["dock_station"]
    db.upsert_site(
        {
            "id": site_id,
            "name": cfg["name"],
            "environment": cfg["environment"],
            "attachment_type": cfg["attachment_type"],
            "width_m": bounds["width"],
            "height_m": bounds["height"],
            "dock_x": dock["x"],
            "dock_y": dock["y"],
            "dock_yaw_deg": dock.get("yaw_deg", 0.0),
            "uses_hopper": bool(cfg.get("uses_hopper", False)),
        },
        is_active=is_active,
    )
    for idx, z in enumerate(cfg["zones"]):
        poly, area_m2 = _rect_to_polygon(z["rect_m"])
        db.upsert_zone({
            "id": z["id"],
            "site_id": site_id,
            "code": z.get("code", z["id"]),
            "name": z["name"],
            "default_mode": z.get("default_mode", cfg.get("default_cleaning_mode", "snow_blower")),
            "priority": int(z.get("priority", idx + 1)),
            "area_m2": area_m2,
            "polygon": poly,
            "enabled": True,
            "order_index": idx,
        })
    return cfg


def _seed_historical_missions(db: DataService) -> None:
    if db.list_missions(limit=1):
        return

    robot_cfg = load_robot_config()

    # ------------------------------------------------------------------
    # Historical Mission #1: Winter Snow Clearing on street_plaza
    # ------------------------------------------------------------------
    winter_cfg = load_site_config("street_plaza")
    w_planner = CoveragePlanner(winter_cfg, robot_cfg)
    w_cells = w_planner.plan()
    w_sim = DebrisSceneSimulator(site_id="street_plaza", seed=101)
    m1_dir = db.media_dir / "seed_m1"
    m1_dir.mkdir(parents=True, exist_ok=True)

    m1 = db.create_mission(
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        name="Утренняя зимняя снегоуборка площади (Отвал + Шнек)",
        status="completed_with_warnings",
        adapter_mode="mock",
        scenario_name="winter_snow_clear",
        seed=101,
        cleaning_mode="snow_blower",
        started_by="operator",
        created_at=_iso_ago(240),
        started_at=_iso_ago(238),
        finished_at=_iso_ago(185),
        summary={
            "scenario_name": "winter_snow_clear",
            "warnings_count": 2,
            "service_cycles_done": 1,
            "deicing_count": 1,
            "final_battery_pct": 78.4,
            "final_sensor_occlusion_pct": 4.0,
        },
    )
    m1_id = m1["id"]

    # Persist cell coverage (~94% cleaned, 2 cells flagged/skipped)
    m1_cells_db = []
    cleaned_cnt = 0
    skipped_cnt = 0
    for c in w_cells:
        if c.cell_index == 42:
            st = "ice_flagged"
            skipped_cnt += 1
        elif c.cell_index == 85:
            st = "skipped_obstacle"
            skipped_cnt += 1
        elif c.cell_index % 19 == 0:
            st = "pending"
        else:
            st = "spot_turbo" if c.zone_id == "G1" else "cleaned"
            cleaned_cnt += 1
        m1_cells_db.append({
            "zone_id": c.zone_id,
            "cell_index": c.cell_index,
            "gx": c.gx,
            "gy": c.gy,
            "x": c.x,
            "y": c.y,
            "status": st,
            "passes": 1 if st in ("cleaned", "spot_turbo") else 0,
            "cleaned_at": _iso_ago(200) if st in ("cleaned", "spot_turbo") else None,
        })
    db.replace_coverage_cells(m1_id, m1_cells_db)

    cell_area_w = 0.75 * 0.75
    cov_w = round((cleaned_cnt / max(1, len(w_cells))) * 100.0, 2)
    area_w = round(cleaned_cnt * cell_area_w, 2)
    db.update_mission(
        m1_id,
        total_cells=len(w_cells),
        cleaned_cells=cleaned_cnt,
        skipped_cells=skipped_cnt,
        cleaned_area_m2=area_w,
        coverage_pct=cov_w,
        snow_cleared_m3=round(area_w * 0.11, 2),
        collected_items=7,
        collected_kg=round(area_w * 0.11 * 220.0, 1),
        service_cycles=1,
    )

    winter_targets = [
        ("snow_01", "E1", "dry_snow", "cleared_blower", -13.0, -4.5, True, 0.0),
        ("snow_06", "G1", "wet_snow", "cleared_blower", 10.2, -6.8, True, 18.0),
        ("sensor_occ_01", "G1", "sensor_snow_fouled", "heater_cleared", 12.0, -4.0, True, 62.0),
        ("snow_04", "S1", "ice_patch", "flagged_ice", 3.2, -2.5, False, 0.0),
        ("snow_08", "G1", "large_obstacle", "bypassed", 11.2, 1.2, False, 0.0),
    ]
    for idx_t, (tid, zid, kind, action, tx, ty, has_after, occ_pct) in enumerate(winter_targets):
        tgt_payload = [] if kind == "sensor_snow_fouled" else [{"id": tid, "kind": kind, "x": tx, "y": ty, "radius_m": 1.1}]
        before_rgb = w_sim.render_frame(site_id="street_plaza", lighting="day", targets=tgt_payload, cleaned=False, sensor_occlusion_pct=occ_pct)
        before_fn = f"before_{tid}.jpg"
        ann_fn = f"annotated_{tid}.jpg"
        after_fn = f"after_{tid}.jpg" if has_after else None

        _save_jpeg(m1_dir / before_fn, before_rgb)
        if has_after:
            after_rgb = w_sim.render_frame(site_id="street_plaza", lighting="day", targets=[], cleaned=True, sensor_occlusion_pct=0.0)
            cmp_res = compare_before_after(
                before_rgb,
                after_rgb,
                site_id="street_plaza",
                lighting="day",
                save_before_path=str(m1_dir / before_fn),
                save_after_path=str(m1_dir / after_fn),  # type: ignore[arg-type]
            )
            ann_img = annotate_frame(before_rgb, cmp_res["before_result"])
            _save_jpeg(m1_dir / ann_fn, ann_img)
            b_score = float(cmp_res["before_score"])
            a_score = float(cmp_res["after_score"])
        else:
            res_cv = analyze_floor_frame(before_rgb, site_id="street_plaza", lighting="day", save_annotated_path=str(m1_dir / ann_fn))
            b_score = float(res_cv["cleanliness_score"])
            a_score = b_score

        db.record_incident({
            "client_event_id": f"seed-m1-{tid}",
            "mission_id": m1_id,
            "site_id": "street_plaza",
            "zone_id": zid,
            "target_id": tid,
            "kind": kind,
            "action_taken": action,
            "x": tx,
            "y": ty,
            "confidence": 0.91 - idx_t * 0.01,
            "before_score": b_score,
            "after_score": a_score,
            "before_image_url": f"/api/v1/media/seed_m1/{before_fn}",
            "after_image_url": f"/api/v1/media/seed_m1/{after_fn}" if after_fn else None,
            "annotated_image_url": f"/api/v1/media/seed_m1/{ann_fn}",
            "operator_status": "confirmed" if kind in ("dry_snow", "wet_snow") else "pending",
            "operator_note": "Проверено диспетчером смены" if kind == "dry_snow" else None,
            "created_at": _iso_ago(225 - idx_t * 8),
        })

    db.record_service_cycle(
        mission_id=m1_id,
        trigger_reason="sensor_fouled",
        battery_before=38.5,
        battery_after=86.0,
        hopper_before=0.0,
        hopper_after=0.0,
        occlusion_before=62.0,
        occlusion_after=0.0,
        started_at=_iso_ago(210),
        finished_at=_iso_ago(204),
    )
    db.record_event(
        client_event_id="seed-m1-evt-start",
        mission_id=m1_id,
        category="mission",
        code="MISSION_STARTED",
        message="Запущена зимняя смена снегоуборки на площади (модуль snow_plow_auger)",
        actor="operator",
        created_at=_iso_ago(238),
    )
    db.record_event(
        client_event_id="seed-m1-evt-deice",
        mission_id=m1_id,
        zone_id="G1",
        category="cv",
        severity="warning",
        code="SENSOR_DEICED_HEATER",
        message="Зафиксировано налипание мокрого снега на оптику (62%) -> оттайка на станции и обогрев",
        created_at=_iso_ago(210),
    )
    db.record_event(
        client_event_id="seed-m1-evt-end",
        mission_id=m1_id,
        category="mission",
        code="STATE_COMPLETED_WITH_WARNINGS",
        message=f"Зимняя снегоуборка завершена с замечаниями (наледь + дорожный конус), покрытие {cov_w:.1f}%",
        created_at=_iso_ago(185),
    )

    # ------------------------------------------------------------------
    # Historical Mission #2: Indoor Campus Hall Vacuum Shift
    # ------------------------------------------------------------------
    campus_cfg = load_site_config("campus_hall")
    c_planner = CoveragePlanner(campus_cfg, robot_cfg)
    c_cells = c_planner.plan()
    c_sim = DebrisSceneSimulator(site_id="campus_hall", seed=202)
    m2_dir = db.media_dir / "seed_m2"
    m2_dir.mkdir(parents=True, exist_ok=True)

    m2 = db.create_mission(
        site_id="campus_hall",
        attachment_type="indoor_vacuum",
        name="Дневная уборка атриума кампуса (Модуль пылесоса)",
        status="completed_with_warnings",
        adapter_mode="mock",
        scenario_name="campus_vacuum_swap",
        seed=202,
        cleaning_mode="vacuum_turbo",
        started_by="operator",
        created_at=_iso_ago(120),
        started_at=_iso_ago(118),
        finished_at=_iso_ago(75),
        summary={
            "scenario_name": "campus_vacuum_swap",
            "warnings_count": 2,
            "service_cycles_done": 1,
            "final_battery_pct": 81.2,
            "final_hopper_fill_pct": 14.0,
        },
    )
    m2_id = m2["id"]

    m2_cells_db = []
    c_cleaned = 0
    c_skipped = 0
    for c in c_cells:
        if c.cell_index in (28, 74):
            st = "skipped_obstacle"
            c_skipped += 1
        elif c.cell_index % 29 == 0:
            st = "pending"
        else:
            st = "cleaned"
            c_cleaned += 1
        m2_cells_db.append({
            "zone_id": c.zone_id,
            "cell_index": c.cell_index,
            "gx": c.gx,
            "gy": c.gy,
            "x": c.x,
            "y": c.y,
            "status": st,
            "passes": 1 if st == "cleaned" else 0,
            "cleaned_at": _iso_ago(95) if st == "cleaned" else None,
        })
    db.replace_coverage_cells(m2_id, m2_cells_db)

    cell_area_c = 0.60 * 0.60
    cov_c = round((c_cleaned / max(1, len(c_cells))) * 100.0, 2)
    area_c = round(c_cleaned * cell_area_c, 2)
    db.update_mission(
        m2_id,
        total_cells=len(c_cells),
        cleaned_cells=c_cleaned,
        skipped_cells=c_skipped,
        cleaned_area_m2=area_c,
        coverage_pct=cov_c,
        snow_cleared_m3=0.0,
        collected_items=8,
        collected_kg=11.4,
        service_cycles=1,
    )

    campus_targets = [
        ("c_deb_01", "V1", "dry_trash", "vacuumed", -10.5, -5.0, True),
        ("c_deb_02", "V1", "wet_hazard", "bypassed", -7.8, -1.2, False),
        ("c_deb_08", "K1", "large_obstacle", "bypassed", 10.2, 0.5, False),
    ]
    for idx_t, (tid, zid, kind, action, tx, ty, has_after) in enumerate(campus_targets):
        tgt_payload = [{"id": tid, "kind": kind, "x": tx, "y": ty, "radius_m": 0.45}]
        before_rgb = c_sim.render_frame(site_id="campus_hall", lighting="day", targets=tgt_payload, cleaned=False)
        before_fn = f"before_{tid}.jpg"
        ann_fn = f"annotated_{tid}.jpg"
        after_fn = f"after_{tid}.jpg" if has_after else None

        _save_jpeg(m2_dir / before_fn, before_rgb)
        if has_after:
            after_rgb = c_sim.render_frame(site_id="campus_hall", lighting="day", targets=[], cleaned=True)
            cmp_res = compare_before_after(
                before_rgb,
                after_rgb,
                site_id="campus_hall",
                lighting="day",
                save_before_path=str(m2_dir / before_fn),
                save_after_path=str(m2_dir / after_fn),  # type: ignore[arg-type]
            )
            ann_img = annotate_frame(before_rgb, cmp_res["before_result"])
            _save_jpeg(m2_dir / ann_fn, ann_img)
            b_score = float(cmp_res["before_score"])
            a_score = float(cmp_res["after_score"])
        else:
            res_cv = analyze_floor_frame(before_rgb, site_id="campus_hall", lighting="day", save_annotated_path=str(m2_dir / ann_fn))
            b_score = float(res_cv["cleanliness_score"])
            a_score = b_score

        db.record_incident({
            "client_event_id": f"seed-m2-{tid}",
            "mission_id": m2_id,
            "site_id": "campus_hall",
            "zone_id": zid,
            "target_id": tid,
            "kind": kind,
            "action_taken": action,
            "x": tx,
            "y": ty,
            "confidence": 0.93 - idx_t * 0.02,
            "before_score": b_score,
            "after_score": a_score,
            "before_image_url": f"/api/v1/media/seed_m2/{before_fn}",
            "after_image_url": f"/api/v1/media/seed_m2/{after_fn}" if after_fn else None,
            "annotated_image_url": f"/api/v1/media/seed_m2/{ann_fn}",
            "operator_status": "confirmed" if kind == "dry_trash" else "pending",
            "created_at": _iso_ago(108 - idx_t * 7),
        })

    db.record_service_cycle(
        mission_id=m2_id,
        trigger_reason="hopper_full",
        battery_before=54.0,
        battery_after=86.0,
        hopper_before=96.0,
        hopper_after=0.0,
        occlusion_before=0.0,
        occlusion_after=0.0,
        started_at=_iso_ago(92),
        finished_at=_iso_ago(89),
    )
    db.record_event(
        client_event_id="seed-m2-evt-puddle",
        mission_id=m2_id,
        zone_id="V1",
        category="cv",
        severity="warning",
        code="HAZARD_WET_HAZARD",
        message="Обнаружена лужа талой воды у входа — сухой пылесос выполнил A* объезд (фильтр защищён)",
        created_at=_iso_ago(105),
    )
    db.record_event(
        client_event_id="seed-m2-evt-end",
        mission_id=m2_id,
        category="mission",
        code="STATE_COMPLETED_WITH_WARNINGS",
        message=f"Уборка кампуса пылесосом завершена (автосброс бункера 96% -> 0%), покрытие {cov_c:.1f}%",
        created_at=_iso_ago(75),
    )


def seed_database_if_empty(db: DataService, *, include_historical: bool = True) -> None:
    """Idempotently populate default users, settings, both sites (street_plaza active), 8 zones, and 2 historical shifts."""
    if not db.list_users():
        db.upsert_user("operator", "Диспетчер смены", role="operator", is_active=True)
        db.upsert_user("admin", "Инженер робототехники", role="admin", is_active=False)

    existing_sites = db.list_sites()
    if not existing_sites:
        # street_plaza is active by default (Priority #1: winter snow clearing)
        _seed_site_and_zones(db, "street_plaza", is_active=True)
        _seed_site_and_zones(db, "campus_hall", is_active=False)
    else:
        existing_ids = {s["id"] for s in existing_sites}
        if "street_plaza" not in existing_ids:
            _seed_site_and_zones(db, "street_plaza", is_active=True)
        if "campus_hall" not in existing_ids:
            _seed_site_and_zones(db, "campus_hall", is_active=False)

    # Seed defaults if missing
    db.update_settings(DEFAULT_SYSTEM_SETTINGS, actor="system") if not db.list_missions(limit=1) else None

    if include_historical:
        _seed_historical_missions(db)
