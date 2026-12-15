"""Unit tests for CoveragePlanner, ObstacleAvoider (A*), and SafetySupervisor."""
from __future__ import annotations

import math
import unittest

from planner.coverage_planner import CoverageCell, CoveragePlanner, load_robot_config, load_site_config
from planner.obstacle_avoidance import ObstacleAvoider
from planner.safety_supervisor import SafetySupervisor


class CoveragePlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.street_cfg = load_site_config("street_plaza")
        cls.campus_cfg = load_site_config("campus_hall")
        cls.robot_cfg = load_robot_config()

    def test_load_site_config_validation(self) -> None:
        self.assertEqual(self.street_cfg["site_id"], "street_plaza")
        self.assertEqual(self.campus_cfg["site_id"], "campus_hall")
        with self.assertRaises(FileNotFoundError):
            load_site_config("unknown_site_xyz")
        with self.assertRaises(ValueError):
            load_site_config("../robots")

    def test_grid_sizing_snow_vs_vacuum(self) -> None:
        snow_planner = CoveragePlanner(self.street_cfg, self.robot_cfg)
        vac_planner = CoveragePlanner(self.campus_cfg, self.robot_cfg)
        self.assertAlmostEqual(snow_planner.cell_size_m, 0.75, places=3)
        self.assertAlmostEqual(vac_planner.cell_size_m, 0.60, places=3)

        snow_cells = snow_planner.plan()
        vac_cells = vac_planner.plan()
        self.assertGreater(len(snow_cells), 600)
        self.assertGreater(len(vac_cells), 800)
        self.assertIsInstance(snow_cells[0], CoverageCell)

    def test_priority_order_unique_cells_and_boustrophedon(self) -> None:
        planner = CoveragePlanner(self.street_cfg)
        cells = planner.plan()

        # Zones ordered by priority: E1 -> S1 -> G1 -> P1
        seen_order: list[str] = []
        for c in cells:
            if not seen_order or seen_order[-1] != c.zone_id:
                seen_order.append(c.zone_id)
        self.assertEqual(seen_order, ["E1", "S1", "G1", "P1"])

        # Unique (gx, gy) and sequential cell_index
        coords = [(c.gx, c.gy) for c in cells]
        self.assertEqual(len(coords), len(set(coords)))
        self.assertEqual([c.cell_index for c in cells], list(range(len(cells))))

        # Verify interior boustrophedon alternating row direction in zone E1
        e1_cells = [c for c in cells if c.zone_id == "E1"]
        min_gy = min(c.gy for c in e1_cells)
        max_gy = max(c.gy for c in e1_cells)
        # First pass visits perimeter (bottom row min_gy), then interior rows alternate dx sign
        interior = [c for c in e1_cells if min_gy < c.gy < max_gy]
        rows_seen: list[tuple[int, int]] = []
        for row_gy in sorted({c.gy for c in interior}):
            row = [c for c in interior if c.gy == row_gy]
            if len(row) >= 3:
                # Interior cells excluding left/right perimeter columns
                min_gx = min(c.gx for c in e1_cells)
                max_gx = max(c.gx for c in e1_cells)
                inner_row = [c for c in row if min_gx < c.gx < max_gx]
                if len(inner_row) >= 2:
                    direction = 1 if inner_row[-1].gx > inner_row[0].gx else -1
                    rows_seen.append((row_gy, direction))
        self.assertGreaterEqual(len(rows_seen), 4)
        # Consecutive interior rows alternate direction (+1, -1, +1, -1...)
        for i in range(len(rows_seen) - 1):
            self.assertEqual(rows_seen[i][1], -rows_seen[i + 1][1])

    def test_enabled_zones_filter(self) -> None:
        planner = CoveragePlanner(self.street_cfg, enabled_zone_ids=["P1", "E1"])
        cells = planner.plan()
        zone_set = {c.zone_id for c in cells}
        self.assertEqual(zone_set, {"E1", "P1"})
        # E1 has priority 1, P1 has priority 4
        self.assertEqual(cells[0].zone_id, "E1")
        self.assertEqual(cells[-1].zone_id, "P1")

    def test_static_obstacle_exclusion(self) -> None:
        for cfg in (self.street_cfg, self.campus_cfg):
            planner = CoveragePlanner(cfg)
            cells = planner.plan()
            for c in cells:
                for obs in cfg["static_obstacles"]:
                    ox, oy = float(obs["x"]), float(obs["y"])
                    hw, hh = float(obs["w"]) * 0.5, float(obs["h"]) * 0.5
                    dx = max(0.0, abs(c.x - ox) - hw)
                    dy = max(0.0, abs(c.y - oy) - hh)
                    dist = math.hypot(dx, dy)
                    self.assertGreaterEqual(
                        dist,
                        planner.obstacle_clearance_m - 1e-3,
                        f"Cell {c} collides with {obs['id']} (dist={dist:.3f}m)",
                    )

    def test_compute_chute_angle_toward_dump_zones_and_edges(self) -> None:
        planner = CoveragePlanner(self.street_cfg)
        # Near DUMP_NORTH (y in [12.0, 13.6]): heading East (0 deg) -> throw LEFT (+75 deg)
        ang_north_east = planner.compute_chute_angle_deg(0.0, 9.0, 0.0)
        self.assertGreater(ang_north_east, 45.0)
        self.assertLessEqual(ang_north_east, 75.0)

        # Same spot heading West (180 deg) -> throw RIGHT (-75 deg) so snow still lands on DUMP_NORTH
        ang_north_west = planner.compute_chute_angle_deg(0.0, 9.0, 180.0)
        self.assertLess(ang_north_west, -45.0)
        self.assertGreaterEqual(ang_north_west, -75.0)

        # Near DUMP_SOUTH (y in [-13.5, -11.4]): heading East (0 deg) -> throw RIGHT (-75 deg)
        ang_south_east = planner.compute_chute_angle_deg(0.0, -9.0, 0.0)
        self.assertLess(ang_south_east, -45.0)
        self.assertGreaterEqual(ang_south_east, -75.0)

        # Fallback site without snow_dump_zones -> stays bounded in [-75, 75]
        campus_planner = CoveragePlanner(self.campus_cfg)
        for yaw in (-135.0, -45.0, 0.0, 90.0, 180.0):
            ang = campus_planner.compute_chute_angle_deg(10.0, 8.0, yaw)
            self.assertGreaterEqual(ang, -75.0)
            self.assertLessEqual(ang, 75.0)

    def test_resume_index_and_stats(self) -> None:
        planner = CoveragePlanner(self.street_cfg, enabled_zone_ids=["E1"])
        cells = planner.plan()
        self.assertEqual(planner.get_next_pending_index(), 0)

        for i in range(15):
            planner.mark_cell(i, "cleaned")
        planner.mark_cell(15, "skipped_obstacle")
        planner.mark_cell(16, "spot_turbo")
        self.assertEqual(planner.get_next_pending_index(), 17)
        self.assertEqual(cells[16].passes, 1)

        st = planner.stats()
        expected_keys = {
            "total_cells",
            "cleaned_cells",
            "skipped_cells",
            "cleaned_area_m2",
            "total_area_m2",
            "coverage_pct",
            "estimated_snow_m3",
        }
        self.assertEqual(set(st.keys()), expected_keys)
        self.assertEqual(st["total_cells"], len(cells))
        self.assertEqual(st["cleaned_cells"], 16)
        self.assertEqual(st["skipped_cells"], 1)
        self.assertGreater(st["cleaned_area_m2"], 0.0)
        self.assertGreater(st["estimated_snow_m3"], 0.0)
        self.assertAlmostEqual(st["coverage_pct"], round(100.0 * 16 / len(cells), 2), places=2)

        # Indoor vacuum reports 0.0 estimated snow volume
        vac = CoveragePlanner(self.campus_cfg, enabled_zone_ids=["V1"])
        vac.plan()
        vac.mark_cell(0, "cleaned")
        self.assertEqual(vac.stats()["estimated_snow_m3"], 0.0)

    def test_obstacle_avoider_static_and_dynamic_hazards(self) -> None:
        # 1. Street plaza path crossing directly through static tree_1 at (-4.0, -4.5, 2.2x2.2)
        avoider_street = ObstacleAvoider(self.street_cfg, resolution_m=0.5, inflation_m=0.65)
        path = avoider_street.plan_path((-9.0, -4.5), (1.0, -4.5))
        self.assertGreaterEqual(len(path), 3)
        self.assertEqual(path[0], (-9.0, -4.5))
        self.assertEqual(path[-1], (1.0, -4.5))
        # Path must detour around tree_1 (cannot stay on y=-4.5)
        self.assertTrue(any(abs(pt[1] - (-4.5)) > 1.2 for pt in path))

        # 2. Campus hall path avoiding dynamic wet_hazard puddle + large_obstacle backpack
        avoider_campus = ObstacleAvoider(self.campus_cfg, resolution_m=0.5, inflation_m=0.65)
        dyn = [
            {"id": "puddle", "kind": "wet_hazard", "x": 0.0, "y": 7.5, "radius_m": 0.6},
            {"id": "bag", "kind": "large_obstacle", "x": 3.0, "y": 7.5, "radius_m": 0.5},
        ]
        c_path = avoider_campus.plan_path((-4.0, 7.5), (6.0, 7.5), dynamic_obstacles=dyn)
        self.assertGreaterEqual(len(c_path), 3)
        # Verify every sampled point along every segment keeps safe clearance from dynamic hazards
        for p0, p1 in zip(c_path, c_path[1:]):
            for step in range(11):
                t = step / 10.0
                px = p0[0] + (p1[0] - p0[0]) * t
                py = p0[1] + (p1[1] - p0[1]) * t
                for obs in dyn:
                    dist = math.hypot(px - obs["x"], py - obs["y"])
                    self.assertGreater(dist, obs["radius_m"], f"Path grazed dynamic obstacle {obs['id']}")

    def test_obstacle_avoider_return_to_dock(self) -> None:
        for cfg in (self.street_cfg, self.campus_cfg):
            avoider = ObstacleAvoider(cfg)
            dock = cfg["dock_station"]
            path = avoider.plan_return_to_dock((10.0, 8.0))
            self.assertGreaterEqual(len(path), 3)
            self.assertEqual(path[0], (10.0, 8.0))
            self.assertAlmostEqual(path[-1][0], dock["x"], places=2)
            self.assertAlmostEqual(path[-1][1], dock["y"], places=2)
            # Second-to-last waypoint should be near dock approach pose
            self.assertAlmostEqual(path[-2][0], dock["approach_x"], places=1)
            self.assertAlmostEqual(path[-2][1], dock["approach_y"], places=1)

    def test_safety_supervisor_rules(self) -> None:
        sup = SafetySupervisor(stop_distance_m=1.2, wait_limit_s=8.0, occlusion_threshold_pct=45.0)

        # Free path -> proceed
        r_ok = sup.evaluate(obstacle_distance_m=3.5, wait_elapsed_s=0.0, sensor_occlusion_pct=5.0, estop_active=False)
        self.assertEqual(r_ok["action"], "proceed")
        self.assertTrue(r_ok["allow_motion"])
        self.assertTrue(r_ok["allow_attachment"])

        # Pedestrian < 1.2 m, wait < 8 s -> stop_wait
        r_wait = sup.evaluate(obstacle_distance_m=0.85, wait_elapsed_s=3.5, sensor_occlusion_pct=10.0, estop_active=False)
        self.assertEqual(r_wait["action"], "stop_wait")
        self.assertFalse(r_wait["allow_motion"])
        self.assertFalse(r_wait["allow_attachment"])

        # Pedestrian < 1.2 m, wait >= 8 s -> reroute (motion allowed, attachment off)
        r_reroute = sup.evaluate(obstacle_distance_m=0.90, wait_elapsed_s=8.0, sensor_occlusion_pct=10.0, estop_active=False)
        self.assertEqual(r_reroute["action"], "reroute")
        self.assertTrue(r_reroute["allow_motion"])
        self.assertFalse(r_reroute["allow_attachment"])

        # Wet-snow sensor occlusion >= 45% -> deice_sensors (blocks motion & attachment)
        r_deice = sup.evaluate(obstacle_distance_m=0.80, wait_elapsed_s=9.0, sensor_occlusion_pct=45.0, estop_active=False)
        self.assertEqual(r_deice["action"], "deice_sensors")
        self.assertFalse(r_deice["allow_motion"])
        self.assertFalse(r_deice["allow_attachment"])

        # E-STOP overrides everything
        r_estop = sup.evaluate(obstacle_distance_m=5.0, wait_elapsed_s=0.0, sensor_occlusion_pct=80.0, estop_active=True)
        self.assertEqual(r_estop["action"], "estop")
        self.assertFalse(r_estop["allow_motion"])
        self.assertFalse(r_estop["allow_attachment"])


if __name__ == "__main__":
    unittest.main()
