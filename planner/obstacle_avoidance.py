"""Grid-based A* obstacle avoidance and dock return planner for CleanBot S1."""
from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any

import numpy as np


class ObstacleAvoider:
    """2D occupancy-grid A* pathfinder avoiding static and dynamic hazards."""

    _NEIGHBORS: tuple[tuple[int, int, float], ...] = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )

    def __init__(
        self,
        site_config: dict[str, Any],
        resolution_m: float = 0.5,
        inflation_m: float = 0.92,
    ) -> None:
        self.site_config = site_config
        self.resolution_m = max(0.1, float(resolution_m))
        self.inflation_m = max(0.0, float(inflation_m))

        bounds = site_config.get("bounds_m", {})
        self.x_min = float(bounds.get("x_min", -20.0))
        self.x_max = float(bounds.get("x_max", 20.0))
        self.y_min = float(bounds.get("y_min", -14.0))
        self.y_max = float(bounds.get("y_max", 14.0))

        self.nx = max(2, int(math.ceil((self.x_max - self.x_min) / self.resolution_m)))
        self.ny = max(2, int(math.ceil((self.y_max - self.y_min) / self.resolution_m)))

        self._xs = self.x_min + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.resolution_m
        self._ys = self.y_min + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.resolution_m
        self._grid_x, self._grid_y = np.meshgrid(self._xs, self._ys)  # shape (ny, nx)

        self._static_grid = self._build_static_grid()

    def _build_static_grid(self) -> np.ndarray:
        blocked = np.zeros((self.ny, self.nx), dtype=bool)
        wall_margin = min(0.45, self.inflation_m * 0.75)
        blocked |= self._grid_x < (self.x_min + wall_margin)
        blocked |= self._grid_x > (self.x_max - wall_margin)
        blocked |= self._grid_y < (self.y_min + wall_margin)
        blocked |= self._grid_y > (self.y_max - wall_margin)

        for obs in self.site_config.get("static_obstacles", []):
            self._stamp_obstacle(blocked, obs, self.inflation_m)
        return blocked

    def _stamp_obstacle(
        self,
        grid: np.ndarray,
        obs: dict[str, Any],
        inflation_m: float,
    ) -> None:
        if obs.get("passable") is True:
            return
        ox = float(obs["x"])
        oy = float(obs["y"])
        if "w" in obs and "h" in obs:
            half_w = float(obs["w"]) * 0.5
            half_h = float(obs["h"]) * 0.5
            dx = np.maximum(0.0, np.abs(self._grid_x - ox) - half_w)
            dy = np.maximum(0.0, np.abs(self._grid_y - oy) - half_h)
            grid |= (dx * dx + dy * dy) <= (inflation_m * inflation_m)
        else:
            radius = float(obs.get("radius_m", obs.get("radius", 0.45)))
            eff_r = radius + inflation_m
            dx = self._grid_x - ox
            dy = self._grid_y - oy
            grid |= (dx * dx + dy * dy) <= (eff_r * eff_r)

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(math.floor((x - self.x_min) / self.resolution_m))
        gy = int(math.floor((y - self.y_min) / self.resolution_m))
        gx = max(0, min(self.nx - 1, gx))
        gy = max(0, min(self.ny - 1, gy))
        return (gx, gy)

    def _grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        return (round(float(self._xs[gx]), 3), round(float(self._ys[gy]), 3))

    def _nearest_free_cell(
        self,
        cell: tuple[int, int],
        grid: np.ndarray,
        max_radius_cells: int = 8,
    ) -> tuple[int, int] | None:
        sx, sy = cell
        if not grid[sy, sx]:
            return cell
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, 0)])
        seen: set[tuple[int, int]] = {(sx, sy)}
        while queue:
            cx, cy, dist = queue.popleft()
            if dist >= max_radius_cells:
                continue
            for dx, dy, _ in self._NEIGHBORS:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and (nx, ny) not in seen:
                    if not grid[ny, nx]:
                        return (nx, ny)
                    seen.add((nx, ny))
                    queue.append((nx, ny, dist + 1))
        return None

    def _line_of_sight_free(
        self,
        p0: tuple[int, int],
        p1: tuple[int, int],
        grid: np.ndarray,
    ) -> bool:
        x0, y0 = p0
        x1, y1 = p1
        steps = max(abs(x1 - x0), abs(y1 - y0)) * 3
        if steps == 0:
            return not bool(grid[y0, x0])
        for i in range(steps + 1):
            t = i / steps
            fx = x0 + (x1 - x0) * t
            fy = y0 + (y1 - y0) * t
            for ix in (int(math.floor(fx)), int(math.ceil(fx))):
                for iy in (int(math.floor(fy)), int(math.ceil(fy))):
                    if ix < 0 or ix >= self.nx or iy < 0 or iy >= self.ny or grid[iy, ix]:
                        return False
        return True

    def _smooth_grid_path(
        self,
        path_cells: list[tuple[int, int]],
        grid: np.ndarray,
    ) -> list[tuple[int, int]]:
        if len(path_cells) <= 2:
            return path_cells
        smoothed: list[tuple[int, int]] = [path_cells[0]]
        anchor = 0
        n = len(path_cells)
        while anchor < n - 1:
            furthest = anchor + 1
            for cand in range(n - 1, anchor + 1, -1):
                if self._line_of_sight_free(path_cells[anchor], path_cells[cand], grid):
                    furthest = cand
                    break
            smoothed.append(path_cells[furthest])
            anchor = furthest
        return smoothed

    @staticmethod
    def _octile(a: tuple[int, int], b: tuple[int, int]) -> float:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)

    def build_occupancy_grid(
        self,
        dynamic_obstacles: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        """Return boolean occupancy grid (True = blocked) with static + dynamic obstacles."""
        grid = self._static_grid.copy()
        if dynamic_obstacles:
            for obs in dynamic_obstacles:
                self._stamp_obstacle(grid, obs, self.inflation_m)
        return grid

    def plan_path(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        dynamic_obstacles: list[dict[str, Any]] | None = None,
    ) -> list[tuple[float, float]]:
        """Compute collision-free A* path from start_xy to goal_xy."""
        sx_w, sy_w = float(start_xy[0]), float(start_xy[1])
        gx_w, gy_w = float(goal_xy[0]), float(goal_xy[1])

        grid = self.build_occupancy_grid(dynamic_obstacles)
        raw_start = self._world_to_grid(sx_w, sy_w)
        raw_goal = self._world_to_grid(gx_w, gy_w)

        start = self._nearest_free_cell(raw_start, grid)
        goal = self._nearest_free_cell(raw_goal, grid)
        if start is None or goal is None:
            return []

        if start == goal:
            if math.hypot(gx_w - sx_w, gy_w - sy_w) < 1e-3:
                return [(round(sx_w, 3), round(sy_w, 3))]
            return [(round(sx_w, 3), round(sy_w, 3)), (round(gx_w, 3), round(gy_w, 3))]

        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        heapq.heappush(open_heap, (self._octile(start, goal), 0.0, start))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        closed: set[tuple[int, int]] = set()

        found = False
        while open_heap:
            _, cur_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                found = True
                break
            closed.add(current)

            cx, cy = current
            for dx, dy, step_cost in self._NEIGHBORS:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self.nx and 0 <= ny < self.ny):
                    continue
                if grid[ny, nx]:
                    continue
                # Prevent diagonal corner cutting through obstacles
                if dx != 0 and dy != 0 and (grid[cy, nx] or grid[ny, cx]):
                    continue
                nxt = (nx, ny)
                if nxt in closed:
                    continue
                tentative_g = cur_g + step_cost
                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    f_score = tentative_g + self._octile(nxt, goal)
                    heapq.heappush(open_heap, (f_score, tentative_g, nxt))

        if not found:
            return []

        cell_path: list[tuple[int, int]] = []
        node = goal
        while node != start:
            cell_path.append(node)
            node = came_from[node]
        cell_path.append(start)
        cell_path.reverse()

        smoothed = self._smooth_grid_path(cell_path, grid)
        world_path: list[tuple[float, float]] = [(round(sx_w, 3), round(sy_w, 3))]
        if start != raw_start:
            start_free_pt = self._grid_to_world(start[0], start[1])
            if math.hypot(start_free_pt[0] - world_path[-1][0], start_free_pt[1] - world_path[-1][1]) >= 0.15:
                world_path.append(start_free_pt)
        for c in smoothed[1:-1]:
            pt = self._grid_to_world(c[0], c[1])
            if math.hypot(pt[0] - world_path[-1][0], pt[1] - world_path[-1][1]) >= 0.05:
                world_path.append(pt)
        goal_pt = (round(gx_w, 3), round(gy_w, 3))
        if math.hypot(goal_pt[0] - world_path[-1][0], goal_pt[1] - world_path[-1][1]) >= 0.02:
            world_path.append(goal_pt)
        return world_path

    def plan_return_to_dock(
        self,
        current_xy: tuple[float, float],
        dynamic_obstacles: list[dict[str, Any]] | None = None,
    ) -> list[tuple[float, float]]:
        """Plan collision-free path back to the site's dock approach and docking pose."""
        dock = self.site_config.get("dock_station", {})
        dock_xy = (float(dock.get("x", -17.2)), float(dock.get("y", -10.8)))
        approach_xy = (
            float(dock.get("approach_x", dock_xy[0])),
            float(dock.get("approach_y", dock_xy[1])),
        )

        if math.hypot(approach_xy[0] - dock_xy[0], approach_xy[1] - dock_xy[1]) < 0.1:
            return self.plan_path(current_xy, dock_xy, dynamic_obstacles=dynamic_obstacles)

        path_to_approach = self.plan_path(current_xy, approach_xy, dynamic_obstacles=dynamic_obstacles)
        if not path_to_approach:
            return self.plan_path(current_xy, dock_xy, dynamic_obstacles=dynamic_obstacles)

        dock_pt = (round(dock_xy[0], 3), round(dock_xy[1], 3))
        if math.hypot(dock_pt[0] - path_to_approach[-1][0], dock_pt[1] - path_to_approach[-1][1]) >= 0.02:
            path_to_approach.append(dock_pt)
        return path_to_approach
