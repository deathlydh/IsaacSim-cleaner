"""Parallel-safe bridge to cv/, sim/, and planner/ with exact-signature fallbacks.

When cv/, sim/, and planner/ are merged into the repository, their real implementations
are imported automatically. In isolated backend-mission worktrees where those packages
do not exist yet, these internal fallbacks honor the exact frozen cross-worker contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBOT_CONFIG_PATH = REPO_ROOT / "robots" / "cleanbot_s1.json"


def load_robot_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROBOT_CONFIG_PATH
    return json.loads(cfg_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Planner bridge (planner.coverage_planner / obstacle_avoidance / safety_supervisor)
# ---------------------------------------------------------------------------
PLANNER_REAL_LOADED = False

try:
    from planner.coverage_planner import CoverageCell, CoveragePlanner, load_site_config  # type: ignore
    from planner.obstacle_avoidance import ObstacleAvoider  # type: ignore
    from planner.safety_supervisor import (  # type: ignore
        DEEP_SNOW_WALL_CRITICAL_MSG_RU,
        SafetySupervisor,
        SocialSafetySupervisor,
        classify_deep_snow,
    )

    PLANNER_REAL_LOADED = True
except ImportError:
    DEEP_SNOW_WALL_CRITICAL_MSG_RU = "Снежный завал > 0.8 м — требуется тяжёлая техника"

    def classify_deep_snow(depth_m: float, auger_load_pct: float = 0.0) -> dict[str, Any]:
        d = max(0.0, float(depth_m))
        load = max(0.0, min(100.0, float(auger_load_pct)))
        if d > 0.65:
            return {
                "mode": "deep_snow_wall",
                "depth_m": round(d, 3),
                "allow_ram": False,
                "bypass_required": True,
                "max_speed_mps": 0.45,
                "recommended_mode": "idle",
                "advance_m": 0.0,
                "retract_m": 0.0,
                "auger_unload_required": False,
                "incident_kind": "deep_snow_wall",
                "reason": DEEP_SNOW_WALL_CRITICAL_MSG_RU,
            }
        if d > 0.30:
            return {
                "mode": "deep_snow_bite",
                "depth_m": round(d, 3),
                "allow_ram": True,
                "bypass_required": False,
                "max_speed_mps": 0.25,
                "recommended_mode": "turbo",
                "advance_m": 0.45,
                "retract_m": 0.35,
                "auger_unload_required": load > 85.0,
                "incident_kind": None,
                "reason": f"Глубокий сугроб ({d:.2f} м): режим «Надкусывание и откат»",
            }
        return {
            "mode": "normal",
            "depth_m": round(d, 3),
            "allow_ram": True,
            "bypass_required": False,
            "max_speed_mps": None,
            "recommended_mode": "snow_blower",
            "advance_m": 0.0,
            "retract_m": 0.0,
            "auger_unload_required": False,
            "incident_kind": None,
            "reason": f"Штатный слой снега ({d:.2f} м)",
        }

    def load_site_config(site_id: str) -> dict[str, Any]:
        site_path = REPO_ROOT / "sites" / site_id / "site.json"
        if not site_path.is_file():
            raise FileNotFoundError(f"Unknown site_id={site_id!r}: {site_path} not found")
        return json.loads(site_path.read_text(encoding="utf-8"))

    @dataclass
    class CoverageCell:
        cell_index: int
        zone_id: str
        gx: int
        gy: int
        x: float
        y: float
        status: str = "pending"
        passes: int = 0
        chute_angle_deg: float = 45.0

    class CoveragePlanner:
        """Fallback boustrophedon coverage planner honoring frozen planner contract."""

        def __init__(
            self,
            site_config: dict[str, Any],
            robot_config: dict[str, Any] | None = None,
            enabled_zone_ids: list[str] | None = None,
        ) -> None:
            self.site_config = site_config
            self.robot_config = robot_config or load_robot_config()
            self.enabled_zone_ids = set(enabled_zone_ids) if enabled_zone_ids is not None else None
            att_type = str(site_config.get("attachment_type", "snow_plow_auger"))
            att_cfg = (
                self.robot_config.get("modules", {})
                .get("attachments", {})
                .get(att_type, {})
            )
            self.cell_size_m = float(
                att_cfg.get("coverage_cell_m", 0.75 if att_type == "snow_plow_auger" else 0.60)
            )
            self.clearance_m = 0.52
            self.cells: list[CoverageCell] = []
            self._cell_by_index: dict[int, CoverageCell] = {}

        def _collides_static(self, x: float, y: float) -> bool:
            for obs in self.site_config.get("static_obstacles", []):
                ox = float(obs["x"])
                oy = float(obs["y"])
                hw = float(obs["w"]) * 0.5 + self.clearance_m
                hh = float(obs["h"]) * 0.5 + self.clearance_m
                if abs(x - ox) <= hw and abs(y - oy) <= hh:
                    return True
            return False

        def compute_chute_angle_deg(self, x: float, y: float, yaw_deg: float) -> float:
            dumps = self.site_config.get("snow_dump_zones") or []
            bounds = self.site_config.get("bounds_m", {})
            best_target: tuple[float, float] | None = None
            best_dist = float("inf")
            for dz in dumps:
                rx0, ry0, rx1, ry1 = [float(v) for v in dz["rect_m"]]
                cx = max(rx0, min(x, rx1))
                cy = max(ry0, min(y, ry1))
                d = math.hypot(cx - x, cy - y)
                if d < best_dist:
                    best_dist = d
                    best_target = (cx, cy)
            if best_target is None:
                y_min = float(bounds.get("y_min", -14.0))
                y_max = float(bounds.get("y_max", 14.0))
                best_target = (x, y_max if abs(y_max - y) < abs(y - y_min) else y_min)
            ang_world = math.degrees(math.atan2(best_target[1] - y, best_target[0] - x))
            rel = (ang_world - yaw_deg + 180.0) % 360.0 - 180.0
            return round(max(-75.0, min(75.0, rel)), 1)

        def plan(self) -> list[CoverageCell]:
            zones = list(self.site_config.get("zones", []))
            zones.sort(key=lambda z: (int(z.get("priority", 99)), str(z.get("id", ""))))
            cells: list[CoverageCell] = []
            idx = 0
            step = self.cell_size_m
            bounds = self.site_config.get("bounds_m", {})
            x_origin = float(bounds.get("x_min", -20.0))
            y_origin = float(bounds.get("y_min", -14.0))

            for z in zones:
                zid = str(z["id"])
                if self.enabled_zone_ids is not None and zid not in self.enabled_zone_ids:
                    continue
                if not z.get("enabled", True):
                    continue
                x0, y0, x1, y1 = [float(v) for v in z["rect_m"]]
                ys: list[float] = []
                cy = y0 + step * 0.5
                while cy <= y1 - step * 0.25:
                    ys.append(cy)
                    cy += step
                xs: list[float] = []
                cx = x0 + step * 0.5
                while cx <= x1 - step * 0.25:
                    xs.append(cx)
                    cx += step
                for row_i, y_val in enumerate(ys):
                    row_xs = xs if (row_i % 2 == 0) else list(reversed(xs))
                    yaw = 0.0 if (row_i % 2 == 0) else 180.0
                    for x_val in row_xs:
                        if self._collides_static(x_val, y_val):
                            continue
                        gx = int(round((x_val - x_origin) / step))
                        gy = int(round((y_val - y_origin) / step))
                        chute = self.compute_chute_angle_deg(x_val, y_val, yaw)
                        c = CoverageCell(
                            cell_index=idx,
                            zone_id=zid,
                            gx=gx,
                            gy=gy,
                            x=round(x_val, 3),
                            y=round(y_val, 3),
                            status="pending",
                            passes=0,
                            chute_angle_deg=chute,
                        )
                        cells.append(c)
                        idx += 1

            self.cells = cells
            self._cell_by_index = {c.cell_index: c for c in cells}
            return cells

        def get_next_pending_index(self) -> int | None:
            for c in self.cells:
                if c.status == "pending":
                    return c.cell_index
            return None

        def mark_cell(self, cell_index: int, status: str) -> None:
            cell = self._cell_by_index.get(cell_index)
            if cell is not None:
                cell.status = status
                if status in ("cleaned", "spot_turbo"):
                    cell.passes += 1

        def stats(self) -> dict[str, Any]:
            total = len(self.cells)
            cleaned = sum(1 for c in self.cells if c.status in ("cleaned", "spot_turbo"))
            skipped = sum(1 for c in self.cells if c.status in ("skipped_obstacle", "ice_flagged"))
            cell_area = self.cell_size_m * self.cell_size_m
            cleaned_area = cleaned * cell_area
            total_area = total * cell_area
            cov_pct = (cleaned / total * 100.0) if total > 0 else 0.0
            est_snow_m3 = cleaned_area * 0.11 if self.site_config.get("attachment_type") == "snow_plow_auger" else 0.0
            return {
                "total_cells": total,
                "cleaned_cells": cleaned,
                "skipped_cells": skipped,
                "cleaned_area_m2": round(cleaned_area, 2),
                "total_area_m2": round(total_area, 2),
                "coverage_pct": round(cov_pct, 2),
                "estimated_snow_m3": round(est_snow_m3, 3),
            }

    class ObstacleAvoider:
        """Fallback 2D grid A* path planner avoiding static and dynamic obstacles."""

        def __init__(
            self,
            site_config: dict[str, Any],
            resolution_m: float = 0.5,
            inflation_m: float = 0.92,
        ) -> None:
            self.site_config = site_config
            self.resolution_m = float(resolution_m)
            self.inflation_m = float(inflation_m)
            b = site_config.get("bounds_m", {})
            self.x_min = float(b.get("x_min", -20.0))
            self.x_max = float(b.get("x_max", 20.0))
            self.y_min = float(b.get("y_min", -14.0))
            self.y_max = float(b.get("y_max", 14.0))
            self.nx = max(4, int(math.ceil((self.x_max - self.x_min) / self.resolution_m)))
            self.ny = max(4, int(math.ceil((self.y_max - self.y_min) / self.resolution_m)))

        def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
            gx = int(max(0, min(self.nx - 1, round((x - self.x_min) / self.resolution_m))))
            gy = int(max(0, min(self.ny - 1, round((y - self.y_min) / self.resolution_m))))
            return gx, gy

        def _grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
            return (
                round(self.x_min + gx * self.resolution_m, 3),
                round(self.y_min + gy * self.resolution_m, 3),
            )

        def _is_blocked(
            self,
            x: float,
            y: float,
            dynamic_obstacles: list[dict[str, Any]] | None,
        ) -> bool:
            if x < self.x_min + 0.35 or x > self.x_max - 0.35 or y < self.y_min + 0.35 or y > self.y_max - 0.35:
                return True
            for obs in self.site_config.get("static_obstacles", []):
                ox, oy = float(obs["x"]), float(obs["y"])
                hw = float(obs["w"]) * 0.5 + self.inflation_m
                hh = float(obs["h"]) * 0.5 + self.inflation_m
                if abs(x - ox) <= hw and abs(y - oy) <= hh:
                    return True
            for dob in dynamic_obstacles or []:
                ox, oy = float(dob["x"]), float(dob["y"])
                rad = float(dob.get("radius_m", 0.55)) + self.inflation_m
                if math.hypot(x - ox, y - oy) <= rad:
                    return True
            return False

        def plan_path(
            self,
            start_xy: tuple[float, float],
            goal_xy: tuple[float, float],
            dynamic_obstacles: list[dict[str, Any]] | None = None,
        ) -> list[tuple[float, float]]:
            sx, sy = float(start_xy[0]), float(start_xy[1])
            gx_w, gy_w = float(goal_xy[0]), float(goal_xy[1])
            start = self._world_to_grid(sx, sy)
            goal = self._world_to_grid(gx_w, gy_w)
            if start == goal:
                return [(sx, sy), (gx_w, gy_w)]

            open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
            came_from: dict[tuple[int, int], tuple[int, int]] = {}
            g_score: dict[tuple[int, int], float] = {start: 0.0}
            neighbors = (
                (1, 0, 1.0),
                (-1, 0, 1.0),
                (0, 1, 1.0),
                (0, -1, 1.0),
                (1, 1, 1.414),
                (1, -1, 1.414),
                (-1, 1, 1.414),
                (-1, -1, 1.414),
            )
            visited: set[tuple[int, int]] = set()
            expansions = 0
            found = False

            while open_heap and expansions < 6000:
                _, cur = heapq.heappop(open_heap)
                if cur in visited:
                    continue
                visited.add(cur)
                expansions += 1
                if cur == goal:
                    found = True
                    break
                cx, cy = cur
                for dx, dy, cost in neighbors:
                    nx_i, ny_i = cx + dx, cy + dy
                    if not (0 <= nx_i < self.nx and 0 <= ny_i < self.ny):
                        continue
                    nxt = (nx_i, ny_i)
                    if nxt in visited:
                        continue
                    wx, wy = self._grid_to_world(nx_i, ny_i)
                    if nxt != goal and self._is_blocked(wx, wy, dynamic_obstacles):
                        continue
                    tentative = g_score[cur] + cost
                    if tentative < g_score.get(nxt, float("inf")):
                        came_from[nxt] = cur
                        g_score[nxt] = tentative
                        h = math.hypot(goal[0] - nx_i, goal[1] - ny_i)
                        heapq.heappush(open_heap, (tentative + h, nxt))

            if not found:
                return [(sx, sy), (gx_w, gy_w)]

            path_grid: list[tuple[int, int]] = [goal]
            cur = goal
            while cur in came_from:
                cur = came_from[cur]
                path_grid.append(cur)
            path_grid.reverse()

            pts = [self._grid_to_world(ix, iy) for ix, iy in path_grid]
            pts[0] = (round(sx, 3), round(sy, 3))
            pts[-1] = (round(gx_w, 3), round(gy_w, 3))
            # Decimate collinear intermediate points
            if len(pts) <= 2:
                return pts
            simplified: list[tuple[float, float]] = [pts[0]]
            for p in pts[1:-1]:
                if math.hypot(p[0] - simplified[-1][0], p[1] - simplified[-1][1]) >= 0.85:
                    simplified.append(p)
            simplified.append(pts[-1])
            return simplified

        def plan_return_to_dock(
            self,
            current_xy: tuple[float, float],
            dynamic_obstacles: list[dict[str, Any]] | None = None,
        ) -> list[tuple[float, float]]:
            dock = self.site_config.get("dock_station", {})
            approach = (float(dock.get("approach_x", dock.get("x", -17.2))), float(dock.get("approach_y", dock.get("y", -10.8))))
            dock_xy = (float(dock.get("x", -17.2)), float(dock.get("y", -10.8)))
            path = self.plan_path(current_xy, approach, dynamic_obstacles=dynamic_obstacles)
            if math.hypot(path[-1][0] - dock_xy[0], path[-1][1] - dock_xy[1]) > 0.2:
                path.append(dock_xy)
            return path

    class SafetySupervisor:
        """Fallback SafetySupervisor honoring frozen planner contract."""

        def __init__(
            self,
            stop_distance_m: float = 1.2,
            wait_limit_s: float = 8.0,
            occlusion_threshold_pct: float = 45.0,
        ) -> None:
            self.stop_distance_m = float(stop_distance_m)
            self.wait_limit_s = float(wait_limit_s)
            self.occlusion_threshold_pct = float(occlusion_threshold_pct)

        def evaluate(
            self,
            obstacle_distance_m: float | None,
            wait_elapsed_s: float,
            sensor_occlusion_pct: float,
            estop_active: bool,
        ) -> dict[str, Any]:
            if estop_active:
                return {
                    "action": "estop",
                    "reason": "Активирован аппаратный E-STOP",
                    "allow_motion": False,
                    "allow_attachment": False,
                }
            if float(sensor_occlusion_pct) >= self.occlusion_threshold_pct:
                return {
                    "action": "deice_sensors",
                    "reason": f"Залепление оптики мокрым снегом ({sensor_occlusion_pct:.1f}% >= {self.occlusion_threshold_pct:.0f}%)",
                    "allow_motion": False,
                    "allow_attachment": False,
                }
            if obstacle_distance_m is not None and float(obstacle_distance_m) < self.stop_distance_m:
                if float(wait_elapsed_s) >= self.wait_limit_s:
                    return {
                        "action": "reroute",
                        "reason": f"Препятствие ({obstacle_distance_m:.2f} м) не освободило путь за {wait_elapsed_s:.1f} с — перестроение",
                        "allow_motion": True,
                        "allow_attachment": False,
                    }
                return {
                    "action": "stop_wait",
                    "reason": f"Безопасный стоп: препятствие на дистанции {obstacle_distance_m:.2f} м",
                    "allow_motion": False,
                    "allow_attachment": False,
                }
            return {
                "action": "proceed",
                "reason": "Путь свободен, датчики чистые",
                "allow_motion": True,
                "allow_attachment": True,
            }

    class SocialSafetySupervisor(SafetySupervisor):
        """Fallback SocialSafetySupervisor mirroring planner.safety_supervisor."""

        def __init__(
            self,
            stop_distance_m: float = 1.2,
            wait_limit_s: float = 8.0,
            occlusion_threshold_pct: float = 45.0,
            *,
            pedestrian_stop_distance_m: float = 1.4,
            pedestrian_slow_distance_m: float = 4.0,
            social_slow_speed_mps: float = 0.45,
            crowd_defer_count: int = 3,
            crowd_defer_wait_s: float = 6.0,
            chute_deflect_mag_deg: float = 65.0,
        ) -> None:
            super().__init__(stop_distance_m, wait_limit_s, occlusion_threshold_pct)
            self.pedestrian_stop_distance_m = float(pedestrian_stop_distance_m)
            self.pedestrian_slow_distance_m = float(pedestrian_slow_distance_m)
            self.social_slow_speed_mps = float(social_slow_speed_mps)
            self.crowd_defer_count = max(1, int(crowd_defer_count))
            self.crowd_defer_wait_s = max(0.5, float(crowd_defer_wait_s))
            self.chute_deflect_mag_deg = max(30.0, min(75.0, float(chute_deflect_mag_deg)))

        def compute_safe_chute_angle(
            self,
            robot_pose: Any,
            pedestrians: Any,
            nominal_chute_angle_deg: float,
            *,
            chute_range_deg: tuple[float, float] = (-75.0, 75.0),
        ) -> tuple[float, bool, dict[str, Any] | None]:
            rx, ry, yaw_deg = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
            lo, hi = float(chute_range_deg[0]), float(chute_range_deg[1])
            nearest: dict[str, Any] | None = None
            min_d = float("inf")
            for p in pedestrians:
                if not p.get("active", True):
                    continue
                px, py = float(p["x"]), float(p["y"])
                d = math.hypot(px - rx, py - ry)
                if d < min_d:
                    min_d = d
                    nearest = {"id": str(p.get("id", "Pedestrian")), "x": px, "y": py, "distance_m": round(d, 3)}
            if nearest is None or min_d > self.pedestrian_slow_distance_m:
                return (round(max(lo, min(hi, float(nominal_chute_angle_deg))), 2), False, nearest)
            rel_deg = (math.degrees(math.atan2(nearest["y"] - ry, nearest["x"] - rx)) - yaw_deg + 180.0) % 360.0 - 180.0
            opp = -1.0 if rel_deg >= 0.0 else 1.0
            return (round(max(lo, min(hi, opp * self.chute_deflect_mag_deg)), 2), True, nearest)

        def evaluate_social(
            self,
            *,
            robot_pose: Any,
            pedestrians: Any,
            nominal_chute_angle_deg: float = 45.0,
            zone_rect: tuple[float, float, float, float] | None = None,
            crowd_block_elapsed_s: float = 0.0,
            obstacle_distance_m: float | None = None,
            wait_elapsed_s: float = 0.0,
            sensor_occlusion_pct: float = 0.0,
            estop_active: bool = False,
            chute_range_deg: tuple[float, float] = (-75.0, 75.0),
        ) -> dict[str, Any]:
            rx, ry = float(robot_pose[0]), float(robot_pose[1])
            active_peds = [p for p in pedestrians if p.get("active", True)]
            safe_chute, chute_override, nearest = self.compute_safe_chute_angle(
                robot_pose, active_peds, nominal_chute_angle_deg, chute_range_deg=chute_range_deg
            )
            nearest_d = float(nearest["distance_m"]) if nearest is not None else None
            in_zone = 0
            for p in active_peds:
                px, py = float(p["x"]), float(p["y"])
                if zone_rect is not None:
                    if (zone_rect[0] - 0.8) <= px <= (zone_rect[2] + 0.8) and (zone_rect[1] - 0.8) <= py <= (zone_rect[3] + 0.8):
                        in_zone += 1
                elif math.hypot(px - rx, py - ry) <= 6.0:
                    in_zone += 1
            if estop_active or float(sensor_occlusion_pct) >= self.occlusion_threshold_pct:
                base = self.evaluate(obstacle_distance_m, wait_elapsed_s, sensor_occlusion_pct, estop_active)
                base.update({"max_speed_mps": 0.0, "safe_chute_angle_deg": safe_chute, "chute_safety_override": False, "nearest_pedestrian_m": nearest_d, "crowd_in_zone": in_zone, "zone_deferred": False})
                return base
            if in_zone >= self.crowd_defer_count and float(crowd_block_elapsed_s) > self.crowd_defer_wait_s:
                return {"action": "zone_deferred", "reason": "Зона отложена из-за толпы", "allow_motion": True, "allow_attachment": False, "max_speed_mps": self.social_slow_speed_mps, "safe_chute_angle_deg": safe_chute, "chute_safety_override": True, "nearest_pedestrian_m": nearest_d, "crowd_in_zone": in_zone, "zone_deferred": True}
            if nearest_d is not None and nearest_d < self.pedestrian_stop_distance_m:
                if float(wait_elapsed_s) >= self.wait_limit_s and in_zone < self.crowd_defer_count:
                    return {"action": "reroute", "reason": "A* объезд пешехода", "allow_motion": True, "allow_attachment": False, "max_speed_mps": self.social_slow_speed_mps, "safe_chute_angle_deg": safe_chute, "chute_safety_override": True, "nearest_pedestrian_m": nearest_d, "crowd_in_zone": in_zone, "zone_deferred": False}
                return {"action": "stop_wait", "reason": "Стоп перед пешеходом <1.4 м", "allow_motion": False, "allow_attachment": False, "max_speed_mps": 0.0, "safe_chute_angle_deg": safe_chute, "chute_safety_override": True, "nearest_pedestrian_m": nearest_d, "crowd_in_zone": in_zone, "zone_deferred": False}
            if nearest_d is not None and nearest_d <= self.pedestrian_slow_distance_m:
                return {"action": "slow_deflect", "reason": "Социальное замедление и отворот жёлоба", "allow_motion": True, "allow_attachment": True, "max_speed_mps": self.social_slow_speed_mps, "safe_chute_angle_deg": safe_chute, "chute_safety_override": True, "nearest_pedestrian_m": nearest_d, "crowd_in_zone": in_zone, "zone_deferred": False}
            base = self.evaluate(obstacle_distance_m, wait_elapsed_s, sensor_occlusion_pct, False)
            base.update({"max_speed_mps": None if base["allow_motion"] else 0.0, "safe_chute_angle_deg": safe_chute, "chute_safety_override": chute_override, "nearest_pedestrian_m": nearest_d, "crowd_in_zone": in_zone, "zone_deferred": False})
            return base


# ---------------------------------------------------------------------------
# 2. Scene Simulator bridge (sim.debris_simulator)
# ---------------------------------------------------------------------------
SIM_REAL_LOADED = False

try:
    from sim.debris_simulator import DebrisSceneSimulator  # type: ignore

    SIM_REAL_LOADED = True
except ImportError:

    class DebrisSceneSimulator:
        """Fallback deterministic 1280x720 RGB simulator for street_plaza & campus_hall."""

        def __init__(self, site_id: str = "street_plaza", seed: int = 42) -> None:
            self.site_id = site_id
            self.seed = int(seed)

        def render_frame(
            self,
            site_id: str | None = None,
            camera_role: str = "front",
            lighting: str = "day",
            targets: list[dict[str, Any]] | None = None,
            cleaned: bool = False,
            sensor_occlusion_pct: float = 0.0,
            robot_pose: tuple[float, float, float] | None = None,
            pedestrian_visible: bool = False,
        ) -> np.ndarray:
            eff_site = site_id or self.site_id
            h, w = 720, 1280
            rng = np.random.default_rng(self.seed + (101 if eff_site == "campus_hall" else 0))

            light_scale = {"day": 1.0, "dusk": 0.68, "night": 0.36}.get(lighting, 1.0)
            horizon_y = int(h * (0.28 if camera_role == "front" else 0.06))

            img = np.zeros((h, w, 3), dtype=np.uint8)
            if eff_site == "street_plaza":
                # Sky / campus buildings horizon
                sky = (
                    int(175 * light_scale),
                    int(195 * light_scale),
                    int(218 * light_scale),
                )
                img[:horizon_y, :] = sky
                # Dark wet winter cobblestone ground
                base_col = np.array([58, 63, 72], dtype=np.float32) * light_scale
                noise = rng.integers(-10, 11, size=(h - horizon_y, w, 3), dtype=np.int16)
                ground = np.clip(base_col + noise, 8, 255).astype(np.uint8)
                # Cobblestone grid lines
                for gy in range(0, h - horizon_y, 34):
                    ground[gy : gy + 2, :] = np.clip(ground[gy : gy + 2, :].astype(np.int16) - 22, 0, 255).astype(np.uint8)
                for gx in range(0, w, 58):
                    ground[:, gx : gx + 2] = np.clip(ground[:, gx : gx + 2].astype(np.int16) - 18, 0, 255).astype(np.uint8)
                img[horizon_y:, :] = ground
                if lighting == "night":
                    # Warm street lamp pools
                    cv2.circle(img, (260, horizon_y + 120), 190, (95, 86, 62), -1)
                    cv2.circle(img, (1010, horizon_y + 140), 180, (90, 82, 58), -1)
                    img[horizon_y:, :] = cv2.addWeighted(ground, 0.72, img[horizon_y:, :], 0.28, 0)
            else:
                # Indoor campus hall porcelain tiles
                wall = (int(212 * light_scale), int(214 * light_scale), int(218 * light_scale))
                img[:horizon_y, :] = wall
                base_col = np.array([194, 190, 182], dtype=np.float32) * light_scale
                noise = rng.integers(-5, 6, size=(h - horizon_y, w, 3), dtype=np.int16)
                floor = np.clip(base_col + noise, 20, 255).astype(np.uint8)
                for gy in range(0, h - horizon_y, 64):
                    floor[gy : gy + 2, :] = np.clip(floor[gy : gy + 2, :].astype(np.int16) - 24, 0, 255).astype(np.uint8)
                for gx in range(0, w, 80):
                    floor[:, gx : gx + 2] = np.clip(floor[:, gx : gx + 2].astype(np.int16) - 20, 0, 255).astype(np.uint8)
                img[horizon_y:, :] = floor

            # Draw active targets when not cleaned
            if not cleaned and targets:
                for idx, tgt in enumerate(targets[:4]):
                    kind = str(tgt.get("kind", "dry_snow"))
                    cx = int(w * (0.34 + 0.16 * (idx % 3)))
                    cy = int(h * (0.58 + 0.12 * (idx // 2)))
                    rx = int(115 * float(tgt.get("radius_m", 1.0)) * 0.75)
                    ry = max(36, int(rx * 0.55))
                    if kind == "dry_snow":
                        c = int(242 * max(0.55, light_scale))
                        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (c, c, min(255, c + 8)), -1)
                    elif kind == "wet_snow":
                        c = int(172 * max(0.55, light_scale))
                        cv2.ellipse(img, (cx, cy), (rx, ry), 8, 0, 360, (c - 10, c, c + 14), -1)
                    elif kind == "ice_patch":
                        cv2.ellipse(
                            img,
                            (cx, cy),
                            (max(70, rx), max(38, ry)),
                            -6,
                            0,
                            360,
                            (int(120 * max(0.6, light_scale)), int(212 * max(0.6, light_scale)), int(242 * max(0.6, light_scale))),
                            -1,
                        )
                    elif kind == "dry_trash":
                        cv2.rectangle(img, (cx - 48, cy - 28), (cx + 48, cy + 28), (92, 68, 46), -1)
                        cv2.circle(img, (cx + 22, cy - 8), 18, (235, 225, 210), -1)
                    elif kind == "wet_hazard":
                        cv2.ellipse(img, (cx, cy), (95, 48), 0, 0, 360, (28, 66, 118), -1)
                        cv2.ellipse(img, (cx - 24, cy - 10), (32, 10), 0, 0, 360, (120, 175, 225), -1)
                    elif kind == "large_obstacle":
                        if eff_site == "street_plaza":
                            pts = np.array([[cx, cy - 85], [cx - 42, cy + 35], [cx + 42, cy + 35]], dtype=np.int32)
                            cv2.fillPoly(img, [pts], (242, 102, 24))
                            cv2.rectangle(img, (cx - 22, cy - 30), (cx + 22, cy - 12), (245, 245, 245), -1)
                        else:
                            cv2.rectangle(img, (cx - 52, cy - 64), (cx + 52, cy + 44), (36, 40, 56), -1)
                            cv2.rectangle(img, (cx - 34, cy - 26), (cx + 34, cy + 16), (62, 68, 92), -1)

            if pedestrian_visible:
                px, py = w // 2 + 120, horizon_y + 70
                cv2.circle(img, (px, py - 45), 24, (220, 185, 160), -1)
                cv2.rectangle(img, (px - 34, py - 18), (px + 34, py + 110), (35, 92, 165), -1)
                cv2.rectangle(img, (px - 28, py + 110), (px - 6, py + 215), (38, 42, 52), -1)
                cv2.rectangle(img, (px + 6, py + 110), (px + 28, py + 215), (38, 42, 52), -1)

            # Wet-snow lens occlusion blobs proportional to sensor_occlusion_pct
            occ = max(0.0, min(100.0, float(sensor_occlusion_pct)))
            if occ > 3.0:
                mask = np.zeros((h, w), dtype=np.float32)
                n_blobs = max(2, int(occ / 6.0))
                brng = np.random.default_rng(self.seed + 777)
                for b_i in range(n_blobs):
                    bx = int(brng.integers(40, w - 40))
                    by = int(brng.integers(30, h - 30))
                    rad = int(55 + (occ / 100.0) * 155)
                    cv2.circle(mask, (bx, by), rad, 1.0, -1)
                mask = cv2.GaussianBlur(mask, (61, 61), 0)
                mask = np.clip(mask * min(1.0, occ / 50.0), 0.0, 0.96)
                snow_layer = np.full_like(img, (238, 244, 250))
                img = (img.astype(np.float32) * (1.0 - mask[:, :, None]) + snow_layer.astype(np.float32) * mask[:, :, None]).astype(np.uint8)

            return img


# ---------------------------------------------------------------------------
# 3. CV Pipeline & Annotator bridge (cv.pipeline / cv.annotator)
# ---------------------------------------------------------------------------
CV_REAL_LOADED = False

try:
    from cv.annotator import annotate_frame  # type: ignore
    from cv.pipeline import analyze_floor_frame, compare_before_after  # type: ignore

    CV_REAL_LOADED = True
except ImportError:

    _KIND_RU_MAP = {
        "dry_snow": "Сухой снег",
        "wet_snow": "Мокрый снег",
        "ice_patch": "Наледь / гололёд",
        "dry_trash": "Сухой мусор",
        "wet_hazard": "Лужа (опасно для фильтра)",
        "large_obstacle": "Крупное препятствие",
    }

    def annotate_frame(
        image_rgb: np.ndarray,
        analysis: dict[str, Any],
        telemetry: dict[str, Any] | None = None,
    ) -> np.ndarray:
        out = image_rgb.copy()
        h, w = out.shape[:2]
        for det in analysis.get("detections", []):
            x1, y1, x2, y2 = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
            kind = str(det.get("kind", "unknown"))
            color = (239, 68, 68) if det.get("avoid_contact") else (168, 85, 247)
            if kind == "ice_patch":
                color = (56, 189, 248)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            lbl = f"{kind} {int(round(float(det.get('confidence', 0.8)) * 100))}%"
            cv2.rectangle(out, (x1, max(0, y1 - 24)), (min(w - 1, x1 + 210), y1), color, -1)
            cv2.putText(out, lbl, (x1 + 6, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # HUD top bar
        cv2.rectangle(out, (0, 0), (w, 42), (12, 18, 30), -1)
        score = float(analysis.get("cleanliness_score", 100.0))
        occ = float(analysis.get("sensor_occlusion_pct", 0.0))
        action = str(analysis.get("recommended_action", "continue"))
        hud = f"CLEANBOT S1 CV | Cleanliness: {score:.1f}% | Occlusion: {occ:.1f}% | Action: {action}"
        cv2.putText(out, hud, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (125, 242, 255), 2, cv2.LINE_AA)

        if analysis.get("sensor_fouled"):
            cv2.rectangle(out, (0, h - 48), (w, h), (185, 28, 28), -1)
            cv2.putText(
                out,
                f"WARNING: WET SNOW SENSOR OCCLUSION ({occ:.1f}%) - ACTIVATE HEATER / DOCK",
                (20, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return out

    def analyze_floor_frame(
        image_rgb: np.ndarray,
        site_id: str = "street_plaza",
        camera_role: str = "front",
        lighting: str = "day",
        save_annotated_path: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
            return {
                "ok": False,
                "engine": "fallback_opencv",
                "processing_ms": 0.0,
                "cleanliness_score": 0.0,
                "is_clean": False,
                "sensor_occlusion_pct": 0.0,
                "sensor_fouled": False,
                "recommended_action": "continue",
                "detections": [],
                "frame_quality": {"brightness": 0.0, "sharpness": 0.0},
                "annotated_path": None,
            }

        h, w = image_rgb.shape[:2]
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        sharpness = float(lap.var())
        brightness = float(gray.mean())

        # Pixel-only wet-snow lens occlusion estimator: bright + locally smooth regions
        local_var = cv2.blur(lap * lap, (35, 35))
        occ_mask = (gray > 215) & (local_var < 120.0)
        sensor_occlusion_pct = round(float(occ_mask.mean() * 100.0), 2)
        sensor_fouled = sensor_occlusion_pct >= 45.0

        roi_y0 = int(h * 0.30)
        roi = image_rgb[roi_y0:, :, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        detections: list[dict[str, Any]] = []

        def _extract(mask: np.ndarray, kind: str, avoid: bool, min_area: int = 1800) -> None:
            num, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for lbl in range(1, num):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < min_area:
                    continue
                x = int(stats[lbl, cv2.CC_STAT_LEFT])
                y = int(stats[lbl, cv2.CC_STAT_TOP]) + roi_y0
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                detections.append({
                    "kind": kind,
                    "label_ru": _KIND_RU_MAP.get(kind, kind),
                    "confidence": round(min(0.97, 0.74 + area / float(h * w) * 1.4), 3),
                    "bbox": [x, y, x + bw, y + bh],
                    "area_ratio": round(area / float(h * w), 4),
                    "ground_offset_m": [round((1.0 - (y + bh * 0.5) / h) * 3.5, 2), round(((x + bw * 0.5) / w - 0.5) * 2.5, 2)],
                    "avoid_contact": avoid,
                })

        if not sensor_fouled:
            if site_id == "street_plaza":
                # Orange cone (large_obstacle)
                cone_mask = (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 120)
                _extract(cone_mask, "large_obstacle", True, min_area=900)
                # Cyan glossy ice patch
                ice_mask = (hsv[:, :, 0] >= 80) & (hsv[:, :, 0] <= 112) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 100)
                _extract(ice_mask, "ice_patch", False, min_area=1800)
                # Bright dry snow
                dry_mask = (hsv[:, :, 1] < 38) & (hsv[:, :, 2] >= 200)
                _extract(dry_mask, "dry_snow", False, min_area=2400)
                # Medium grey-blue wet snow
                wet_mask = (hsv[:, :, 1] >= 12) & (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 120) & (hsv[:, :, 2] < 200)
                _extract(wet_mask, "wet_snow", False, min_area=2600)
            else:
                # Blue reflective meltwater puddle (wet_hazard)
                puddle_mask = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] < 160)
                _extract(puddle_mask, "wet_hazard", True, min_area=1600)
                # Dark backpack (large_obstacle)
                bag_mask = (hsv[:, :, 2] < 65) & (hsv[:, :, 1] < 110)
                _extract(bag_mask, "large_obstacle", True, min_area=2000)
                # Brownish dry trash
                trash_mask = (hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 50) & (hsv[:, :, 2] <= 165)
                _extract(trash_mask, "dry_trash", False, min_area=900)

        total_area_ratio = sum(float(d["area_ratio"]) for d in detections)
        cleanliness_score = round(max(0.0, min(100.0, 100.0 - total_area_ratio * 220.0 - len(detections) * 6.0)), 2)
        if sensor_fouled:
            cleanliness_score = min(cleanliness_score, 40.0)
            recommended_action = "activate_heater_or_dock"
        elif any(d["avoid_contact"] for d in detections):
            recommended_action = "bypass_obstacle"
        elif any(d["kind"] == "ice_patch" for d in detections):
            recommended_action = "slow_ice"
        elif any(d["kind"] == "wet_snow" for d in detections):
            recommended_action = "snow_turbo"
        elif any(d["kind"] == "dry_trash" for d in detections):
            recommended_action = "vacuum_turbo"
        else:
            recommended_action = "continue"

        is_clean = (cleanliness_score >= 82.0) and (not sensor_fouled) and (len(detections) == 0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        res: dict[str, Any] = {
            "ok": True,
            "engine": "fallback_opencv",
            "processing_ms": elapsed_ms,
            "cleanliness_score": cleanliness_score,
            "is_clean": is_clean,
            "sensor_occlusion_pct": sensor_occlusion_pct,
            "sensor_fouled": sensor_fouled,
            "recommended_action": recommended_action,
            "detections": detections,
            "frame_quality": {
                "brightness": round(brightness, 2),
                "sharpness": round(sharpness, 2),
            },
            "annotated_path": None,
        }

        if save_annotated_path:
            out_path = Path(save_annotated_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ann = annotate_frame(image_rgb, res)
            cv2.imwrite(str(out_path), cv2.cvtColor(ann, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            res["annotated_path"] = str(out_path)

        return res

    def compare_before_after(
        before_rgb: np.ndarray,
        after_rgb: np.ndarray,
        site_id: str = "street_plaza",
        lighting: str = "day",
        save_before_path: str | None = None,
        save_after_path: str | None = None,
    ) -> dict[str, Any]:
        before_res = analyze_floor_frame(before_rgb, site_id=site_id, lighting=lighting)
        after_res = analyze_floor_frame(after_rgb, site_id=site_id, lighting=lighting)
        if save_before_path:
            p = Path(save_before_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), cv2.cvtColor(before_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if save_after_path:
            p = Path(save_after_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), cv2.cvtColor(after_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        b_score = float(before_res["cleanliness_score"])
        a_score = float(after_res["cleanliness_score"])
        improvement = round(a_score - b_score, 2)
        return {
            "before_score": b_score,
            "after_score": a_score,
            "improvement_pct": improvement,
            "verified_clean": bool(a_score >= 80.0 and a_score >= b_score),
            "before_result": before_res,
            "after_result": after_res,
            "before_path": str(save_before_path) if save_before_path else None,
            "after_path": str(save_after_path) if save_after_path else None,
        }
