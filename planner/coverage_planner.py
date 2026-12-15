"""Coverage Path Planner (CPP) for CleanBot S1.

Generates boustrophedon (snake) + perimeter edge coverage grids across enabled
zones ordered by priority, excluding static obstacles with robot clearance,
computing optimal winter snow discharge chute angles toward snow dump zones /
curb edges, and preserving exact resume indices across dock service cycles.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SITES_DIR = REPO_ROOT / "sites"
ROBOT_CONFIG_PATH = REPO_ROOT / "robots" / "cleanbot_s1.json"

DEFAULT_CELL_SIZES_M: dict[str, float] = {
    "snow_plow_auger": 0.75,
    "indoor_vacuum": 0.60,
}

DEFAULT_CLEARANCE_M: dict[str, float] = {
    "snow_plow_auger": 0.48,
    "indoor_vacuum": 0.42,
}


def load_site_config(site_id: str) -> dict[str, Any]:
    """Load site configuration JSON from sites/<site_id>/site.json."""
    clean_id = str(site_id).strip()
    if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
        raise ValueError(f"Invalid site_id: {site_id!r}")
    path = SITES_DIR / clean_id / "site.json"
    if not path.is_file():
        raise FileNotFoundError(f"Site config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_robot_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load robot hardware specification JSON from robots/cleanbot_s1.json."""
    cfg_path = Path(path) if path is not None else ROBOT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Robot config not found: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _wrap_angle_deg(angle_deg: float) -> float:
    """Wrap angle in degrees to (-180.0, 180.0]."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    if wrapped <= -180.0:
        wrapped += 360.0
    return wrapped


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_index": self.cell_index,
            "zone_id": self.zone_id,
            "gx": self.gx,
            "gy": self.gy,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "status": self.status,
            "passes": self.passes,
            "chute_angle_deg": round(self.chute_angle_deg, 2),
        }


class CoveragePlanner:
    """Boustrophedon + perimeter coverage planner with winter chute targeting."""

    def __init__(
        self,
        site_config: dict[str, Any],
        robot_config: dict[str, Any] | None = None,
        enabled_zone_ids: list[str] | None = None,
    ) -> None:
        self.site_config: dict[str, Any] = site_config
        self.robot_config: dict[str, Any] = (
            robot_config if robot_config is not None else self._try_load_default_robot_config()
        )
        self.enabled_zone_ids: list[str] | None = (
            list(enabled_zone_ids) if enabled_zone_ids is not None else None
        )
        self.attachment_type: str = str(
            site_config.get(
                "attachment_type",
                self.robot_config.get("default_attachment_type", "snow_plow_auger"),
            )
        )
        self.cell_size_m: float = self._resolve_cell_size_m()
        self.obstacle_clearance_m: float = self._resolve_clearance_m()
        self.chute_range_deg: tuple[float, float] = self._resolve_chute_range_deg()
        self.avg_snow_depth_m: float = self._estimate_avg_snow_depth_m()
        self.cells: list[CoverageCell] = []
        self._cell_by_index: dict[int, CoverageCell] = {}

    @staticmethod
    def _try_load_default_robot_config() -> dict[str, Any]:
        if ROBOT_CONFIG_PATH.is_file():
            return json.loads(ROBOT_CONFIG_PATH.read_text(encoding="utf-8"))
        return {}

    def _resolve_cell_size_m(self) -> float:
        attachments = (
            self.robot_config.get("modules", {}).get("attachments", {})
            if isinstance(self.robot_config, dict)
            else {}
        )
        att_cfg = attachments.get(self.attachment_type, {})
        if isinstance(att_cfg, dict) and "coverage_cell_m" in att_cfg:
            return float(att_cfg["coverage_cell_m"])
        return float(DEFAULT_CELL_SIZES_M.get(self.attachment_type, 0.75))

    def _resolve_clearance_m(self) -> float:
        attachments = (
            self.robot_config.get("modules", {}).get("attachments", {})
            if isinstance(self.robot_config, dict)
            else {}
        )
        att_cfg = attachments.get(self.attachment_type, {})
        if isinstance(att_cfg, dict) and "clearing_width_m" in att_cfg:
            # Half attachment width plus a small safety buffer
            return round(float(att_cfg["clearing_width_m"]) * 0.5 + 0.04, 3)
        return float(DEFAULT_CLEARANCE_M.get(self.attachment_type, 0.48))

    def _resolve_chute_range_deg(self) -> tuple[float, float]:
        attachments = (
            self.robot_config.get("modules", {}).get("attachments", {})
            if isinstance(self.robot_config, dict)
            else {}
        )
        snow_cfg = attachments.get("snow_plow_auger", {})
        rng = snow_cfg.get("chute_angle_range_deg")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            return (float(rng[0]), float(rng[1]))
        return (-75.0, 75.0)

    def _estimate_avg_snow_depth_m(self) -> float:
        if self.attachment_type != "snow_plow_auger":
            return 0.0
        depths = [
            float(t["depth_cm"]) / 100.0
            for t in self.site_config.get("default_targets", [])
            if t.get("kind") in ("dry_snow", "wet_snow") and float(t.get("depth_cm", 0.0)) > 0.0
        ]
        if depths:
            return sum(depths) / len(depths)
        return 0.11

    def _collides_static_obstacle(self, x: float, y: float) -> bool:
        clearance = self.obstacle_clearance_m
        for obs in self.site_config.get("static_obstacles", []):
            ox = float(obs["x"])
            oy = float(obs["y"])
            half_w = float(obs.get("w", 0.6)) * 0.5
            half_h = float(obs.get("h", 0.6)) * 0.5
            dx = max(0.0, abs(x - ox) - half_w)
            dy = max(0.0, abs(y - oy) - half_h)
            if math.hypot(dx, dy) < clearance:
                return True
        return False

    def _selected_zones(self) -> list[dict[str, Any]]:
        zones = list(self.site_config.get("zones", []))
        if self.enabled_zone_ids is not None:
            allowed = set(self.enabled_zone_ids)
            zones = [z for z in zones if z.get("id") in allowed]
        else:
            zones = [z for z in zones if z.get("enabled", True)]
        zones.sort(
            key=lambda z: (
                int(z.get("priority", 999)),
                int(z.get("order_index", 0)),
                str(z.get("id", "")),
            )
        )
        return zones

    def _order_zone_cells(
        self,
        grid_coords: list[tuple[int, int, float, float]],
    ) -> list[tuple[int, int, float, float]]:
        """Order zone cells as a continuous perimeter edge pass followed by boustrophedon snake."""
        if not grid_coords:
            return []

        gx_vals = sorted({c[0] for c in grid_coords})
        gy_vals = sorted({c[1] for c in grid_coords})
        min_gx, max_gx = gx_vals[0], gx_vals[-1]
        min_gy, max_gy = gy_vals[0], gy_vals[-1]

        coord_map: dict[tuple[int, int], tuple[int, int, float, float]] = {
            (c[0], c[1]): c for c in grid_coords
        }

        ordered: list[tuple[int, int, float, float]] = []
        visited: set[tuple[int, int]] = set()

        def _visit(key: tuple[int, int]) -> None:
            if key in coord_map and key not in visited:
                visited.add(key)
                ordered.append(coord_map[key])

        # 1. Perimeter edge pass (counter-clockwise loop around zone boundary)
        # Bottom edge: left -> right
        for gx in gx_vals:
            _visit((gx, min_gy))
        # Right edge: bottom -> top
        for gy in gy_vals:
            _visit((max_gx, gy))
        # Top edge: right -> left
        for gx in reversed(gx_vals):
            _visit((gx, max_gy))
        # Left edge: top -> bottom
        for gy in reversed(gy_vals):
            _visit((min_gx, gy))

        # 2. Interior boustrophedon (snake) rows alternating +X and -X
        interior_gys = [gy for gy in gy_vals if min_gy < gy < max_gy]
        for row_idx, gy in enumerate(interior_gys):
            row_gxs = [gx for gx in gx_vals if (gx, gy) in coord_map and (gx, gy) not in visited]
            if row_idx % 2 == 1:
                row_gxs.reverse()
            for gx in row_gxs:
                _visit((gx, gy))

        # Fallback: any remaining cells (e.g., if zone had irregular cutouts)
        if len(visited) < len(coord_map):
            for gy in gy_vals:
                for gx in gx_vals:
                    _visit((gx, gy))

        return ordered

    def compute_chute_angle_deg(self, x: float, y: float, yaw_deg: float) -> float:
        """Compute snow discharge chute angle in [-75, 75] aimed toward nearest dump zone or curb."""
        lo, hi = self.chute_range_deg
        dump_zones = self.site_config.get("snow_dump_zones", [])
        best_target: tuple[float, float] | None = None
        best_dist = float("inf")

        for dz in dump_zones:
            rect = dz.get("rect_m")
            if not rect or len(rect) != 4:
                continue
            dx0, dy0, dx1, dy1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
            cx = _clamp(x, dx0, dx1)
            cy = _clamp(y, dy0, dy1)
            dist = math.hypot(cx - x, cy - y)
            if dist < best_dist:
                best_dist = dist
                best_target = (cx, cy)

        # Fallback to nearest site outer curb edge when no snow dump zones are defined
        if best_target is None:
            bounds = self.site_config.get("bounds_m", {})
            x_min = float(bounds.get("x_min", -20.0))
            x_max = float(bounds.get("x_max", 20.0))
            y_min = float(bounds.get("y_min", -14.0))
            y_max = float(bounds.get("y_max", 14.0))
            candidates = [
                (x_min, y),
                (x_max, y),
                (x, y_min),
                (x, y_max),
            ]
            best_target = min(candidates, key=lambda p: math.hypot(p[0] - x, p[1] - y))

        dx = best_target[0] - x
        dy = best_target[1] - y
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return 0.0

        world_bearing_deg = math.degrees(math.atan2(dy, dx))
        rel_deg = _wrap_angle_deg(world_bearing_deg - yaw_deg)

        # Avoid throwing straight backward across freshly cleared interior;
        # break near-180 deg ambiguity toward the outer curb side.
        if abs(rel_deg) > 165.0:
            bounds = self.site_config.get("bounds_m", {})
            cx_site = 0.5 * (float(bounds.get("x_min", -20.0)) + float(bounds.get("x_max", 20.0)))
            cy_site = 0.5 * (float(bounds.get("y_min", -14.0)) + float(bounds.get("y_max", 14.0)))
            outward_bearing = math.degrees(math.atan2(y - cy_site, x - cx_site))
            outward_rel = _wrap_angle_deg(outward_bearing - yaw_deg)
            rel_deg = hi if outward_rel >= 0.0 else lo

        return round(_clamp(rel_deg, lo, hi), 2)

    def plan(self) -> list[CoverageCell]:
        """Build ordered CoverageCell list for all enabled zones."""
        bounds = self.site_config.get("bounds_m", {})
        origin_x = float(bounds.get("x_min", -20.0))
        origin_y = float(bounds.get("y_min", -14.0))
        cs = self.cell_size_m

        planned: list[CoverageCell] = []
        used_grid: set[tuple[int, int]] = set()
        cell_index = 0

        for zone in self._selected_zones():
            rect = zone.get("rect_m")
            if not rect or len(rect) != 4:
                continue
            x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
            zone_id = str(zone["id"])

            gx_start = math.floor((x0 - origin_x) / cs)
            gx_end = math.ceil((x1 - origin_x) / cs)
            gy_start = math.floor((y0 - origin_y) / cs)
            gy_end = math.ceil((y1 - origin_y) / cs)

            valid_coords: list[tuple[int, int, float, float]] = []
            for gy in range(gy_start, gy_end + 1):
                cy = origin_y + (gy + 0.5) * cs
                if cy < y0 or cy > y1:
                    continue
                for gx in range(gx_start, gx_end + 1):
                    cx = origin_x + (gx + 0.5) * cs
                    if cx < x0 or cx > x1:
                        continue
                    if (gx, gy) in used_grid:
                        continue
                    if self._collides_static_obstacle(cx, cy):
                        continue
                    valid_coords.append((gx, gy, round(cx, 3), round(cy, 3)))

            ordered = self._order_zone_cells(valid_coords)
            for idx_in_zone, (gx, gy, cx, cy) in enumerate(ordered):
                used_grid.add((gx, gy))
                if idx_in_zone + 1 < len(ordered):
                    nx, ny = ordered[idx_in_zone + 1][2], ordered[idx_in_zone + 1][3]
                    yaw_deg = math.degrees(math.atan2(ny - cy, nx - cx))
                elif idx_in_zone > 0:
                    px, py = ordered[idx_in_zone - 1][2], ordered[idx_in_zone - 1][3]
                    yaw_deg = math.degrees(math.atan2(cy - py, cx - px))
                else:
                    yaw_deg = 0.0

                chute_angle = (
                    self.compute_chute_angle_deg(cx, cy, yaw_deg)
                    if self.attachment_type == "snow_plow_auger"
                    else 0.0
                )
                planned.append(
                    CoverageCell(
                        cell_index=cell_index,
                        zone_id=zone_id,
                        gx=gx,
                        gy=gy,
                        x=cx,
                        y=cy,
                        status="pending",
                        passes=0,
                        chute_angle_deg=chute_angle,
                    )
                )
                cell_index += 1

        self.cells = planned
        self._cell_by_index = {c.cell_index: c for c in planned}
        return self.cells

    def get_next_pending_index(self) -> int | None:
        """Return the exact index of the first still-pending cell, or None if finished."""
        for cell in self.cells:
            if cell.status == "pending":
                return cell.cell_index
        return None

    def mark_cell(self, cell_index: int, status: str) -> None:
        """Update status of a coverage cell (e.g., cleaned, skipped_obstacle, ice_flagged, spot_turbo)."""
        cell = self._cell_by_index.get(cell_index)
        if cell is None:
            raise IndexError(f"Unknown cell_index: {cell_index}")
        cell.status = str(status)
        if status in ("cleaned", "spot_turbo"):
            cell.passes += 1

    def stats(self) -> dict[str, Any]:
        """Compute coverage summary metrics for telemetry and mission reporting."""
        total_cells = len(self.cells)
        cleaned_cells = sum(1 for c in self.cells if c.status in ("cleaned", "spot_turbo"))
        skipped_cells = sum(
            1
            for c in self.cells
            if c.status in ("skipped_obstacle", "ice_flagged") or c.status.startswith("skipped")
        )
        cell_area = self.cell_size_m * self.cell_size_m
        total_area_m2 = total_cells * cell_area
        cleaned_area_m2 = cleaned_cells * cell_area
        coverage_pct = (100.0 * cleaned_cells / total_cells) if total_cells > 0 else 0.0
        estimated_snow_m3 = (
            cleaned_area_m2 * self.avg_snow_depth_m
            if self.attachment_type == "snow_plow_auger"
            else 0.0
        )
        return {
            "total_cells": total_cells,
            "cleaned_cells": cleaned_cells,
            "skipped_cells": skipped_cells,
            "cleaned_area_m2": round(cleaned_area_m2, 2),
            "total_area_m2": round(total_area_m2, 2),
            "coverage_pct": round(coverage_pct, 2),
            "estimated_snow_m3": round(estimated_snow_m3, 3),
        }
