"""Coverage Path Planner (CPP) for CleanBot S1.

Generates dense boustrophedon (snake) coverage grids and continuous obstacle-split
stripes across enabled zones ordered by priority, excluding static obstacles with
robot clearance, computing optimal winter snow discharge chute angles strictly away
from already-cleaned lanes (toward uncleaned shoulders / snow dump zones), and
preserving exact resume indices across dock service cycles.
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

DEFAULT_LANE_SPACING_M: dict[str, float] = {
    "snow_plow_auger": 0.74,  # 0.92 m clearing width (1.12 m carve) -> generous overlap, zero snow slivers
    "indoor_vacuum": 0.65,    # 0.76 m clearing width -> ~14.5% overlap
}

DEFAULT_CLEARING_WIDTH_M: dict[str, float] = {
    "snow_plow_auger": 0.92,
    "indoor_vacuum": 0.76,
}

DEFAULT_CLEARANCE_M: dict[str, float] = {
    "snow_plow_auger": 0.92,
    "indoor_vacuum": 0.90,
}

HONEST_SWEEP_RADIUS_FACTOR: float = 0.58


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
    """Dense boustrophedon coverage planner with obstacle splitting and smart winter chute targeting."""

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
        self.clearing_width_m: float = self._resolve_clearing_width_m()
        self.cell_size_m: float = self._resolve_cell_size_m()
        self.lane_spacing_m: float = self._resolve_lane_spacing_m()
        self.honest_sweep_radius_m: float = round(self.clearing_width_m * HONEST_SWEEP_RADIUS_FACTOR, 4)
        self.obstacle_clearance_m: float = self._resolve_clearance_m()
        self.chute_range_deg: tuple[float, float] = self._resolve_chute_range_deg()
        self.avg_snow_depth_m: float = self._estimate_avg_snow_depth_m()
        self.cells: list[CoverageCell] = []
        self.stripes: list[dict[str, Any]] = []
        self._cell_by_index: dict[int, CoverageCell] = {}

    @staticmethod
    def _try_load_default_robot_config() -> dict[str, Any]:
        if ROBOT_CONFIG_PATH.is_file():
            return json.loads(ROBOT_CONFIG_PATH.read_text(encoding="utf-8"))
        return {}

    def _attachment_cfg(self) -> dict[str, Any]:
        attachments = (
            self.robot_config.get("modules", {}).get("attachments", {})
            if isinstance(self.robot_config, dict)
            else {}
        )
        att_cfg = attachments.get(self.attachment_type, {})
        return att_cfg if isinstance(att_cfg, dict) else {}

    def _resolve_clearing_width_m(self) -> float:
        att_cfg = self._attachment_cfg()
        if "clearing_width_m" in att_cfg:
            return float(att_cfg["clearing_width_m"])
        return float(DEFAULT_CLEARING_WIDTH_M.get(self.attachment_type, 0.92))

    def _resolve_cell_size_m(self) -> float:
        att_cfg = self._attachment_cfg()
        if "coverage_cell_m" in att_cfg:
            return float(att_cfg["coverage_cell_m"])
        return float(DEFAULT_CELL_SIZES_M.get(self.attachment_type, 0.75))

    def _resolve_lane_spacing_m(self) -> float:
        att_cfg = self._attachment_cfg()
        if "lane_spacing_m" in att_cfg:
            return float(att_cfg["lane_spacing_m"])
        if self.attachment_type in DEFAULT_LANE_SPACING_M:
            return float(DEFAULT_LANE_SPACING_M[self.attachment_type])
        overlap = float(att_cfg.get("overlap_ratio", 0.14))
        return round(self.clearing_width_m * (1.0 - overlap), 2)

    def _resolve_clearance_m(self) -> float:
        overall = (
            self.robot_config.get("overall_dimensions_m", {})
            if isinstance(self.robot_config, dict)
            else {}
        )
        att_cfg = self._attachment_cfg()
        footprint_r = float(overall.get("footprint_radius_m", 0.78))
        half_w = float(att_cfg.get("clearing_width_m", self.clearing_width_m)) * 0.5
        base = float(DEFAULT_CLEARANCE_M.get(self.attachment_type, 0.90))
        # Ensure >= 0.90 m clearance around static poles/planters for the 1.42x0.92 m chassis + front scoop
        return round(max(0.90, base, footprint_r + 0.12, half_w + 0.46), 3)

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
            if obs.get("passable") is True:
                continue
            ox = float(obs["x"])
            oy = float(obs["y"])
            if "w" in obs or "h" in obs:
                half_w = float(obs.get("w", 0.6)) * 0.5
                half_h = float(obs.get("h", 0.6)) * 0.5
                dx = max(0.0, abs(x - ox) - half_w)
                dy = max(0.0, abs(y - oy) - half_h)
                if math.hypot(dx, dy) < clearance:
                    return True
            else:
                radius = float(obs.get("radius_m", obs.get("radius", 0.45)))
                if math.hypot(x - ox, y - oy) < (radius + clearance):
                    return True
        return False

    def _segment_collides_static_obstacle(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
    ) -> bool:
        """Check whether any point along horizontal/linear segment (x0,y0)->(x1,y1) violates obstacle_clearance_m."""
        clearance = self.obstacle_clearance_m
        x_lo, x_hi = (x0, x1) if x0 <= x1 else (x1, x0)
        y_lo, y_hi = (y0, y1) if y0 <= y1 else (y1, y0)
        is_horiz = abs(y1 - y0) <= 1e-6
        for obs in self.site_config.get("static_obstacles", []):
            if obs.get("passable") is True:
                continue
            ox = float(obs["x"])
            oy = float(obs["y"])
            if is_horiz and ("w" in obs or "h" in obs):
                half_w = float(obs.get("w", 0.6)) * 0.5
                half_h = float(obs.get("h", 0.6)) * 0.5
                dx = max(0.0, (ox - half_w) - x_hi, x_lo - (ox + half_w))
                dy = max(0.0, abs(y0 - oy) - half_h)
                if math.hypot(dx, dy) < clearance:
                    return True
            else:
                # General fallback: 5-point sampling along segment
                for i in range(1, 5):
                    t = i / 5.0
                    if self._collides_static_obstacle(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t):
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

    def _zone_rect_map(self) -> dict[str, tuple[float, float, float, float]]:
        out: dict[str, tuple[float, float, float, float]] = {}
        for z in self.site_config.get("zones", []):
            rect = z.get("rect_m")
            if rect and len(rect) == 4:
                out[str(z["id"])] = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        return out

    def _split_sorted_row_runs(self, sorted_items: list[Any]) -> list[list[Any]]:
        """Split a single-gy row (sorted by gx asc) into contiguous obstacle-free runs."""
        if not sorted_items:
            return []
        runs: list[list[Any]] = [[sorted_items[0]]]
        for item in sorted_items[1:]:
            prev = runs[-1][-1]
            if isinstance(item, CoverageCell):
                gx_prev, gx_cur = prev.gx, item.gx
                x0, y0, x1, y1 = prev.x, prev.y, item.x, item.y
            else:
                gx_prev, gx_cur = int(prev[0]), int(item[0])
                x0, y0, x1, y1 = float(prev[2]), float(prev[3]), float(item[2]), float(item[3])
            if (gx_cur - gx_prev) > 1 or self._segment_collides_static_obstacle(x0, y0, x1, y1):
                runs.append([item])
            else:
                runs[-1].append(item)
        return runs

    def _order_zone_cells(
        self,
        grid_coords: list[tuple[int, int, float, float]],
    ) -> list[tuple[int, int, float, float]]:
        """Order zone cells strictly row-by-row as a dense boustrophedon snake (alternating +X / -X)."""
        if not grid_coords:
            return []

        rows_by_gy: dict[int, list[tuple[int, int, float, float]]] = {}
        for item in grid_coords:
            rows_by_gy.setdefault(item[1], []).append(item)

        ordered: list[tuple[int, int, float, float]] = []
        for row_idx, gy in enumerate(sorted(rows_by_gy.keys())):
            row_sorted = sorted(rows_by_gy[gy], key=lambda c: c[0])
            runs = self._split_sorted_row_runs(row_sorted)
            if row_idx % 2 == 1:
                for run in reversed(runs):
                    ordered.extend(reversed(run))
            else:
                for run in runs:
                    ordered.extend(run)
        return ordered

    def compute_chute_angle_deg(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        *,
        y_progress_dir: int | None = None,
        is_final_row: bool = False,
        zone_rect: tuple[float, float, float, float] | None = None,
    ) -> float:
        """Compute snow discharge chute angle in [-75, 75].

        When ``y_progress_dir`` (+1 south->north or -1 north->south) is provided, the
        chute is guaranteed to throw strictly toward the uncleaned side / progress
        direction (or an outer snow dump zone on that allowed side), NEVER back onto
        already-cleared previous boustrophedon lanes.
        """
        lo, hi = self.chute_range_deg
        max_mag = min(abs(lo), abs(hi))
        dump_zones = self.site_config.get("snow_dump_zones", [])

        if y_progress_dir in (-1, 1):
            prog = 1 if y_progress_dir > 0 else -1
            # Target world side perpendicular to horizontal snake lane: +90 deg (+Y) or -90 deg (-Y)
            target_side_world_deg = 90.0 if prog > 0 else -90.0
            side_rel = _wrap_angle_deg(target_side_world_deg - yaw_deg)
            side_sign = 1.0 if side_rel >= 0.0 else -1.0

            # Default safe forward-sideways throw angle away from cleared lanes
            base_mag = min(max_mag, 68.0 if is_final_row else 62.0)

            # Check if there is a snow dump zone strictly on the ALLOWED (uncleaned/outward) side
            best_dump: tuple[float, float] | None = None
            best_dump_dist = float("inf")
            for dz in dump_zones:
                rect = dz.get("rect_m")
                if not rect or len(rect) != 4:
                    continue
                dx0, dy0, dx1, dy1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
                cx = _clamp(x, dx0, dx1)
                cy = _clamp(y, dy0, dy1)
                if (cy - y) * prog <= 0.25:
                    continue
                dist = math.hypot(cx - x, cy - y)
                if dist < best_dump_dist:
                    best_dump_dist = dist
                    best_dump = (cx, cy)

            if best_dump is not None and (is_final_row or best_dump_dist <= 5.5):
                world_bearing = math.degrees(math.atan2(best_dump[1] - y, best_dump[0] - x))
                rel_deg = _wrap_angle_deg(world_bearing - yaw_deg)
                # Keep angle strictly on the allowed side with healthy lateral throw (>= 55 deg)
                if rel_deg * side_sign > 0.0:
                    mag = _clamp(abs(rel_deg), 55.0, max_mag)
                    candidate = side_sign * mag
                else:
                    candidate = side_sign * base_mag
            else:
                candidate = side_sign * base_mag

            # Final invariant guard: world throw Y-component must strictly match y_progress_dir
            world_throw_y = math.sin(math.radians(yaw_deg + candidate))
            if world_throw_y * prog <= 0.15:
                candidate = side_sign * min(max_mag, 65.0)
            return round(_clamp(candidate, lo, hi), 2)

        # Legacy / standalone 3-arg call: aim toward nearest snow dump zone or outer curb edge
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

    def recommend_chute_angle(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        *,
        y_progress_dir: int | None = None,
        is_final_row: bool = False,
        zone_rect: tuple[float, float, float, float] | None = None,
    ) -> float:
        """Recommended discharge chute angle for a boustrophedon stripe (alias of compute_chute_angle_deg)."""
        return self.compute_chute_angle_deg(
            x,
            y,
            yaw_deg,
            y_progress_dir=y_progress_dir,
            is_final_row=is_final_row,
            zone_rect=zone_rect,
        )

    def plan(self) -> list[CoverageCell]:
        """Build ordered CoverageCell list across all enabled zones with exact lane_spacing_m rows."""
        bounds = self.site_config.get("bounds_m", {})
        origin_x = float(bounds.get("x_min", -20.0))
        origin_y = float(bounds.get("y_min", -14.0))
        dx = self.cell_size_m
        dy = self.lane_spacing_m

        planned: list[CoverageCell] = []
        used_grid: set[tuple[int, int]] = set()
        cell_index = 0

        for zone in self._selected_zones():
            rect = zone.get("rect_m")
            if not rect or len(rect) != 4:
                continue
            x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
            zone_id = str(zone["id"])
            zone_rect = (x0, y0, x1, y1)

            x_span = max(0.0, x1 - x0)
            y_span = max(0.0, y1 - y0)
            n_cols = max(1, int(math.ceil(x_span / dx - 1e-6)))
            n_rows = max(1, int(math.ceil(y_span / dy - 1e-6)))
            x_margin = max(0.0, 0.5 * (x_span - (n_cols - 1) * dx))
            y_margin = max(0.0, 0.5 * (y_span - (n_rows - 1) * dy))
            if n_cols > 1 and x_margin < 0.08:
                n_cols = max(1, int(math.floor(x_span / dx + 1e-6)))
                x_margin = max(0.0, 0.5 * (x_span - (n_cols - 1) * dx))
            if n_rows > 1 and y_margin < 0.08:
                n_rows = max(1, int(math.floor(y_span / dy + 1e-6)))
                y_margin = max(0.0, 0.5 * (y_span - (n_rows - 1) * dy))

            valid_coords: list[tuple[int, int, float, float]] = []
            gy_base = math.floor((y0 + y_margin - origin_y) / dy + 0.5)
            gx_base = math.floor((x0 + x_margin - origin_x) / dx + 0.5)
            for r_idx in range(n_rows):
                cy = (0.5 * (y0 + y1)) if n_rows == 1 else (y0 + y_margin + r_idx * dy)
                if cy < y0 - 1e-6 or cy > y1 + 1e-6:
                    continue
                gy = gy_base + r_idx
                for c_idx in range(n_cols):
                    cx = (0.5 * (x0 + x1)) if n_cols == 1 else (x0 + x_margin + c_idx * dx)
                    if cx < x0 - 1e-6 or cx > x1 + 1e-6:
                        continue
                    gx = gx_base + c_idx
                    if (gx, gy) in used_grid:
                        continue
                    if self._collides_static_obstacle(cx, cy):
                        continue
                    valid_coords.append((gx, gy, round(cx, 3), round(cy, 3)))

            ordered = self._order_zone_cells(valid_coords)
            if not ordered:
                continue

            unique_gys = sorted({c[1] for c in ordered})
            gy_to_rank = {gy_val: rank for rank, gy_val in enumerate(unique_gys)}
            max_rank = len(unique_gys) - 1

            for gx, gy, cx, cy in ordered:
                used_grid.add((gx, gy))
                row_rank = gy_to_rank[gy]
                going_east = (row_rank % 2) == 0
                yaw_deg = 0.0 if going_east else 180.0
                chute_angle = (
                    self.compute_chute_angle_deg(
                        cx,
                        cy,
                        yaw_deg,
                        y_progress_dir=1,
                        is_final_row=(row_rank == max_rank),
                        zone_rect=zone_rect,
                    )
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
        self.stripes = self.build_stripe_plan(start_xy=None, reorder_cells=False)
        return self.cells

    def build_stripe_plan(
        self,
        start_xy: tuple[float, float] | None = None,
        *,
        reorder_cells: bool = False,
    ) -> list[dict[str, Any]]:
        """Build full dense boustrophedon stripes (0.74 m snow / 0.65 m vacuum) with obstacle splitting.

        Every free contiguous run of each lane row becomes one continuous straight stripe from
        zone edge to zone edge (automatically split wherever a static obstacle intersects a row).
        When ``reorder_cells=True``, ``self.cells`` is re-indexed to match exact stripe traversal order.
        """
        if not self.cells:
            return []

        zone_rects = self._zone_rect_map()

        # Preserve exact priority zone order from self.cells
        zone_order: list[str] = []
        cells_by_zone: dict[str, list[CoverageCell]] = {}
        for cell in self.cells:
            if cell.zone_id not in cells_by_zone:
                zone_order.append(cell.zone_id)
                cells_by_zone[cell.zone_id] = []
            cells_by_zone[cell.zone_id].append(cell)

        plan: list[dict[str, Any]] = []
        reordered_cells: list[CoverageCell] = []
        cur_x = float(start_xy[0]) if start_xy is not None else None
        cur_y = float(start_xy[1]) if start_xy is not None else None

        for zid in zone_order:
            z_cells = cells_by_zone[zid]
            rows_by_gy: dict[int, list[CoverageCell]] = {}
            for c in z_cells:
                rows_by_gy.setdefault(c.gy, []).append(c)
            for gy_k in rows_by_gy:
                rows_by_gy[gy_k].sort(key=lambda c: c.gx)

            gys = sorted(rows_by_gy.keys())
            if not gys:
                continue

            y_bot = float(rows_by_gy[gys[0]][0].y)
            y_top = float(rows_by_gy[gys[-1]][0].y)
            if cur_y is not None and abs(cur_y - y_top) + 0.5 < abs(cur_y - y_bot):
                ordered_gys = list(reversed(gys))
                y_progress_dir = -1
            else:
                ordered_gys = list(gys)
                y_progress_dir = 1

            # Voronoi Y-band intervals per row so every zone target belongs to its nearest stripe
            row_ys = [float(rows_by_gy[gy_k][0].y) for gy_k in ordered_gys]
            sorted_idx_by_y = sorted(range(len(ordered_gys)), key=lambda idx_r: row_ys[idx_r])
            y_bounds_by_row: dict[int, tuple[float, float]] = {}
            for rank, idx_r in enumerate(sorted_idx_by_y):
                y_lo = -1e9 if rank == 0 else 0.5 * (row_ys[sorted_idx_by_y[rank - 1]] + row_ys[idx_r])
                y_hi = 1e9 if rank == len(ordered_gys) - 1 else 0.5 * (row_ys[idx_r] + row_ys[sorted_idx_by_y[rank + 1]])
                y_bounds_by_row[idx_r] = (y_lo, y_hi)

            zone_rect = zone_rects.get(zid)
            total_rows = len(ordered_gys)
            stripe_in_zone = 0
            going_east = True

            for row_idx, gy in enumerate(ordered_gys):
                runs = self._split_sorted_row_runs(rows_by_gy[gy])
                if not runs:
                    continue

                if row_idx == 0:
                    if cur_x is not None:
                        going_east = abs(cur_x - float(runs[0][0].x)) <= abs(cur_x - float(runs[-1][-1].x))
                    else:
                        going_east = True
                else:
                    going_east = not going_east

                ordered_runs: list[list[CoverageCell]] = (
                    [list(r) for r in runs]
                    if going_east
                    else [list(reversed(r)) for r in reversed(runs)]
                )
                heading_deg = 0.0 if going_east else 180.0
                is_final_row = row_idx == (total_rows - 1)
                y_lo, y_hi = y_bounds_by_row[row_idx]

                for run_idx, run in enumerate(ordered_runs):
                    start_cell = run[0]
                    end_cell = run[-1]
                    mid_cell = run[len(run) // 2]
                    chute_deg = (
                        self.compute_chute_angle_deg(
                            float(mid_cell.x),
                            float(mid_cell.y),
                            heading_deg,
                            y_progress_dir=y_progress_dir,
                            is_final_row=is_final_row,
                            zone_rect=zone_rect,
                        )
                        if self.attachment_type == "snow_plow_auger"
                        else 0.0
                    )
                    for c in run:
                        c.chute_angle_deg = chute_deg

                    stripe_dict: dict[str, Any] = {
                        "zone_id": zid,
                        "stripe_index": stripe_in_zone,
                        "row_index": row_idx,
                        "total_rows": total_rows,
                        "run_index": run_idx,
                        "gy": gy,
                        "y": float(mid_cell.y),
                        "start_x": float(start_cell.x),
                        "start_y": float(start_cell.y),
                        "end_x": float(end_cell.x),
                        "end_y": float(end_cell.y),
                        "mid_x": float(mid_cell.x),
                        "mid_y": float(mid_cell.y),
                        "start_cell": start_cell,
                        "mid_cell": mid_cell,
                        "end_cell": end_cell,
                        "y_band_lo": y_lo,
                        "y_band_hi": y_hi,
                        "going_east": going_east,
                        "y_progress_dir": y_progress_dir,
                        "is_final_row": is_final_row,
                        "heading_deg": heading_deg,
                        "chute_angle_deg": chute_deg,
                        "cells": run,
                    }
                    if reorder_cells:
                        c0 = len(reordered_cells)
                        for c in run:
                            c.cell_index = len(reordered_cells)
                            reordered_cells.append(c)
                        c1 = len(reordered_cells) - 1
                        stripe_dict["start_idx"] = c0
                        stripe_dict["end_idx"] = c1
                        stripe_dict["cell_indices"] = list(range(c0, c1 + 1))
                    else:
                        idxs = [c.cell_index for c in run]
                        stripe_dict["start_idx"] = min(idxs)
                        stripe_dict["end_idx"] = max(idxs)
                        stripe_dict["cell_indices"] = idxs

                    plan.append(stripe_dict)
                    stripe_in_zone += 1
                    cur_x = float(end_cell.x)
                    cur_y = float(end_cell.y)

        if reorder_cells and len(reordered_cells) == len(self.cells):
            self.cells = reordered_cells
            self._cell_by_index = {c.cell_index: c for c in self.cells}

        self.stripes = plan
        return plan

    def plan_stripes(
        self,
        start_xy: tuple[float, float] | None = None,
        *,
        reorder_cells: bool = False,
    ) -> list[dict[str, Any]]:
        """Ensure cells are planned and return dense boustrophedon stripes."""
        if not self.cells:
            self.plan()
        return self.build_stripe_plan(start_xy=start_xy, reorder_cells=reorder_cells)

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
        cell_area = self.cell_size_m * self.lane_spacing_m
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
