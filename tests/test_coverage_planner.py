"""Unit tests for CoveragePlanner, ObstacleAvoider (A*), and SafetySupervisor."""
from __future__ import annotations

import math
import unittest

from planner.coverage_planner import CoverageCell, CoveragePlanner, load_robot_config, load_site_config
from planner.obstacle_avoidance import ObstacleAvoider
from planner.safety_supervisor import (
    DEEP_SNOW_WALL_CRITICAL_MSG_RU,
    SafetySupervisor,
    SocialSafetySupervisor,
    classify_deep_snow,
)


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

    def test_dense_lane_spacing_snow_and_vacuum_and_obstacle_splitting(self) -> None:
        # Snow module: Stage 5 tightened 0.74 m lane spacing (0.92 m blade -> ~19.6% overlap, zero snow slivers)
        snow_e1 = CoveragePlanner(self.street_cfg, self.robot_cfg, enabled_zone_ids=["E1"])
        self.assertAlmostEqual(snow_e1.lane_spacing_m, 0.74, places=3)
        self.assertAlmostEqual(snow_e1.clearing_width_m, 0.92, places=3)
        self.assertAlmostEqual(snow_e1.honest_sweep_radius_m, 0.92 * 0.58, places=4)
        snow_e1.plan()
        e1_stripes = snow_e1.build_stripe_plan(start_xy=(-17.2, -10.8), reorder_cells=True)
        # 15 rows at exact 0.74 m spacing; north row splits safely around lamp_1 (-11.0, 3.8) -> 16 stripes
        e1_unique_ys = sorted({round(float(s["y"]), 3) for s in e1_stripes})
        self.assertEqual(len(e1_unique_ys), 15)
        self.assertEqual(len(e1_stripes), 16)
        for y0, y1 in zip(e1_unique_ys, e1_unique_ys[1:]):
            self.assertAlmostEqual(y1 - y0, 0.74, places=3)

        # Indoor vacuum module: exact 0.65 m lane spacing (0.76 m deck -> ~14.5% overlap)
        vac_v1 = CoveragePlanner(self.campus_cfg, self.robot_cfg, enabled_zone_ids=["V1"])
        self.assertAlmostEqual(vac_v1.lane_spacing_m, 0.65, places=3)
        self.assertAlmostEqual(vac_v1.clearing_width_m, 0.76, places=3)
        self.assertAlmostEqual(vac_v1.honest_sweep_radius_m, 0.76 * 0.58, places=4)
        vac_v1.plan()
        v1_ys = sorted({round(float(c.y), 3) for c in vac_v1.cells})
        self.assertGreaterEqual(len(v1_ys), 13)
        for y0, y1 in zip(v1_ys, v1_ys[1:]):
            self.assertAlmostEqual(y1 - y0, 0.65, places=3)

        # Static obstacle splitting: tree_1 (-4.0, -4.5, 2.2x2.2) in S1 splits intersecting lanes into 2 clean runs
        snow_s1 = CoveragePlanner(self.street_cfg, self.robot_cfg, enabled_zone_ids=["S1"])
        snow_s1.plan()
        s1_stripes = snow_s1.build_stripe_plan(start_xy=(-7.0, -10.5), reorder_cells=True)
        tree_rows = [s for s in s1_stripes if abs(float(s["y"]) - (-4.5)) <= 1.1]
        self.assertGreaterEqual(len(tree_rows), 4, "Rows crossing tree_1 must split into west & east segments")
        for seg in tree_rows:
            sx, ex = min(float(seg["start_x"]), float(seg["end_x"])), max(float(seg["start_x"]), float(seg["end_x"]))
            # No stripe segment may bridge straight across tree_1 x=-4.0
            self.assertFalse(sx < -4.0 < ex, f"Stripe {seg} illegally bridges across static obstacle tree_1")

    def test_dynamic_chute_angle_never_throws_back_onto_cleaned_lanes(self) -> None:
        planner = CoveragePlanner(self.street_cfg, self.robot_cfg)

        # 1. South -> North snake (+Y progress, cleaned lanes are SOUTH -Y):
        #    Going East (0 deg) -> LEFT (+55..+75 -> +Y), Going West (180 deg) -> RIGHT (-75..-55 -> +Y)
        chute_sn_east = planner.recommend_chute_angle(-12.0, -4.0, 0.0, y_progress_dir=1)
        chute_sn_west = planner.recommend_chute_angle(-12.0, -3.2, 180.0, y_progress_dir=1)
        self.assertGreaterEqual(chute_sn_east, 55.0)
        self.assertLessEqual(chute_sn_east, 75.0)
        self.assertLessEqual(chute_sn_west, -55.0)
        self.assertGreaterEqual(chute_sn_west, -75.0)
        self.assertGreater(math.sin(math.radians(0.0 + chute_sn_east)), 0.7)
        self.assertGreater(math.sin(math.radians(180.0 + chute_sn_west)), 0.7)

        # Final north row must still throw strictly NORTH (+Y), never back south across the cleaned zone
        chute_sn_final_w = planner.recommend_chute_angle(-12.0, 2.4, 180.0, y_progress_dir=1, is_final_row=True)
        self.assertGreater(math.sin(math.radians(180.0 + chute_sn_final_w)), 0.7)

        # 2. North -> South snake (-Y progress, cleaned lanes are NORTH +Y):
        #    Going East (0 deg) -> RIGHT (-75..-55 -> -Y), Going West (180 deg) -> LEFT (+55..+75 -> -Y)
        chute_ns_east = planner.recommend_chute_angle(0.0, -2.0, 0.0, y_progress_dir=-1)
        chute_ns_west = planner.recommend_chute_angle(0.0, -2.8, 180.0, y_progress_dir=-1)
        self.assertLessEqual(chute_ns_east, -55.0)
        self.assertGreaterEqual(chute_ns_east, -75.0)
        self.assertGreaterEqual(chute_ns_west, 55.0)
        self.assertLessEqual(chute_ns_west, 75.0)
        self.assertLess(math.sin(math.radians(0.0 + chute_ns_east)), -0.7)
        self.assertLess(math.sin(math.radians(180.0 + chute_ns_west)), -0.7)

        # Final south row throws strictly SOUTH (-Y) toward DUMP_SOUTH
        chute_ns_final_e = planner.recommend_chute_angle(0.0, -10.4, 0.0, y_progress_dir=-1, is_final_row=True)
        self.assertLess(math.sin(math.radians(0.0 + chute_ns_final_e)), -0.7)

        # 3. Full stripe plan check across E1 (+Y) and S1 (-Y): EVERY stripe throws strictly away from cleared lanes
        planner.plan()
        stripes = planner.build_stripe_plan(start_xy=(-17.2, -10.8), reorder_cells=True)
        for seg in stripes:
            heading = float(seg["heading_deg"])
            chute = float(seg["chute_angle_deg"])
            prog = int(seg["y_progress_dir"])
            self.assertGreaterEqual(chute, -75.0)
            self.assertLessEqual(chute, 75.0)
            world_throw_y = math.sin(math.radians(heading + chute))
            self.assertGreater(
                world_throw_y * prog,
                0.5,
                f"Stripe {seg['zone_id']}#{seg['stripe_index']} threw snow backward onto cleared lanes: "
                f"heading={heading}, chute={chute}, prog={prog}",
            )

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

    def test_safe_clearance_around_lamps_planters_and_full_zone_passability(self) -> None:
        # 1. Verify default ObstacleAvoider inflation (>= 0.90 m) and CoveragePlanner clearance (>= 0.90 m)
        av_street = ObstacleAvoider(self.street_cfg)
        self.assertGreaterEqual(av_street.inflation_m, 0.90)
        self.assertLessEqual(av_street.inflation_m, 0.95)

        pl_street = CoveragePlanner(self.street_cfg, self.robot_cfg)
        self.assertGreaterEqual(pl_street.obstacle_clearance_m, 0.90)
        pl_street.plan()
        stripes = pl_street.build_stripe_plan(start_xy=(-17.2, -10.8), reorder_cells=True)

        # Every coverage stripe segment must keep >= 0.90 m clearance from lamp_1..3 and tree_1..2
        key_obs = {
            obs["id"]: obs
            for obs in self.street_cfg["static_obstacles"]
            if obs["id"] in ("lamp_1", "lamp_2", "lamp_3", "tree_1", "tree_2")
        }
        self.assertEqual(set(key_obs.keys()), {"lamp_1", "lamp_2", "lamp_3", "tree_1", "tree_2"})
        for seg in stripes:
            sx, sy = float(seg["start_x"]), float(seg["start_y"])
            ex, ey = float(seg["end_x"]), float(seg["end_y"])
            x_lo, x_hi = min(sx, ex), max(sx, ex)
            for oid, obs in key_obs.items():
                ox, oy = float(obs["x"]), float(obs["y"])
                hw, hh = float(obs["w"]) * 0.5, float(obs["h"]) * 0.5
                dx = max(0.0, (ox - hw) - x_hi, x_lo - (ox + hw))
                dy = max(0.0, abs(sy - oy) - hh)
                dist = math.hypot(dx, dy)
                self.assertGreaterEqual(
                    dist,
                    0.90 - 1e-3,
                    f"Stripe {seg['zone_id']}#{seg['stripe_index']} ({sx},{sy})->({ex},{ey}) too close to {oid}: {dist:.3f} m",
                )

        # North row of E1 must NOT bridge straight beneath lamp_1 (-11.0, 3.8)
        e1_north = [s for s in stripes if s["zone_id"] == "E1" and float(s["y"]) > 2.4]
        self.assertEqual(len(e1_north), 2, "E1 north row must split safely around lamp_1")
        for seg in e1_north:
            x_lo, x_hi = min(float(seg["start_x"]), float(seg["end_x"])), max(float(seg["start_x"]), float(seg["end_x"]))
            self.assertFalse(x_lo < -11.0 < x_hi, "E1 north stripe must not drive through lamp_1 safety buffer")

        # 2. Verify 100% passability across all 4 zones, all inter-zone transitions, and dock on BOTH sites
        for cfg in (self.street_cfg, self.campus_cfg):
            av = ObstacleAvoider(cfg)
            dock = cfg["dock_station"]
            dock_xy = (float(dock["x"]), float(dock["y"]))
            zone_centers: dict[str, tuple[float, float]] = {}
            for z in cfg["zones"]:
                x0, y0, x1, y1 = [float(v) for v in z["rect_m"]]
                zone_centers[str(z["id"])] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))

            for zid, zpt in zone_centers.items():
                p_from_dock = av.plan_path(dock_xy, zpt)
                self.assertGreaterEqual(len(p_from_dock), 2, f"{cfg['site_id']}: dock -> {zid} blocked!")
                p_to_dock = av.plan_return_to_dock(zpt)
                self.assertGreaterEqual(len(p_to_dock), 2, f"{cfg['site_id']}: {zid} -> dock blocked!")
                for zid2, zpt2 in zone_centers.items():
                    if zid == zid2:
                        continue
                    p_trans = av.plan_path(zpt, zpt2)
                    self.assertGreaterEqual(len(p_trans), 2, f"{cfg['site_id']}: {zid} -> {zid2} blocked!")

            # Verify every planned stripe end -> next stripe start transition is passable via A*
            pl = CoveragePlanner(cfg, self.robot_cfg)
            self.assertGreaterEqual(pl.obstacle_clearance_m, 0.90)
            pl.plan()
            st_list = pl.build_stripe_plan(start_xy=dock_xy, reorder_cells=True)
            for s_prev, s_next in zip(st_list, st_list[1:]):
                p_link = av.plan_path(
                    (float(s_prev["end_x"]), float(s_prev["end_y"])),
                    (float(s_next["start_x"]), float(s_next["start_y"])),
                )
                self.assertGreaterEqual(
                    len(p_link),
                    2,
                    f"{cfg['site_id']}: transition {s_prev['zone_id']}#{s_prev['stripe_index']} -> {s_next['zone_id']}#{s_next['stripe_index']} blocked!",
                )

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

    def test_social_safety_supervisor_and_deep_snow_tiers(self) -> None:
        soc = SocialSafetySupervisor()
        self.assertIsInstance(soc, SafetySupervisor)

        # 1. Pedestrian at 2.5..4.0 m on the LEFT (+Y when heading East yaw=0):
        #    -> slow_deflect <= 0.45 m/s AND auto-deflect chute RIGHT (< 0) away from pedestrian!
        ped_left = [{"id": "Pedestrian01", "x": 1.5, "y": 2.6, "yaw_deg": 0.0, "active": True}]
        res_l = soc.evaluate_social(
            robot_pose=(0.0, 0.0, 0.0),
            pedestrians=ped_left,
            nominal_chute_angle_deg=60.0,
            zone_rect=(-5.0, -5.0, 5.0, 5.0),
            crowd_block_elapsed_s=0.0,
        )
        self.assertEqual(res_l["action"], "slow_deflect")
        self.assertLessEqual(float(res_l["max_speed_mps"]), 0.45)
        self.assertTrue(res_l["chute_safety_override"])
        self.assertLess(float(res_l["safe_chute_angle_deg"]), -45.0)

        # Pedestrian on the RIGHT (-Y when heading East yaw=0) -> chute deflects LEFT (> 0)
        ped_right = [{"id": "Pedestrian01", "x": 1.5, "y": -2.6, "yaw_deg": 0.0, "active": True}]
        res_r = soc.evaluate_social(
            robot_pose=(0.0, 0.0, 0.0),
            pedestrians=ped_right,
            nominal_chute_angle_deg=-60.0,
            zone_rect=(-5.0, -5.0, 5.0, 5.0),
            crowd_block_elapsed_s=0.0,
        )
        self.assertEqual(res_r["action"], "slow_deflect")
        self.assertTrue(res_r["chute_safety_override"])
        self.assertGreater(float(res_r["safe_chute_angle_deg"]), 45.0)

        # 2. Pedestrian < 1.4 m -> immediate stop_wait + interlock OFF
        ped_close = [{"id": "Pedestrian01", "x": 1.1, "y": 0.2, "yaw_deg": 0.0, "active": True}]
        res_stop = soc.evaluate_social(
            robot_pose=(0.0, 0.0, 0.0),
            pedestrians=ped_close,
            nominal_chute_angle_deg=60.0,
            zone_rect=(-5.0, -5.0, 5.0, 5.0),
            crowd_block_elapsed_s=1.0,
        )
        self.assertEqual(res_stop["action"], "stop_wait")
        self.assertFalse(res_stop["allow_motion"])
        self.assertFalse(res_stop["allow_attachment"])

        # 3. >= 3 pedestrians in active zone for > 6.0 s -> zone_deferred
        crowd3 = [
            {"id": "Pedestrian01", "x": 1.2, "y": 0.0, "yaw_deg": 0.0, "active": True},
            {"id": "Pedestrian02", "x": 2.0, "y": 1.5, "yaw_deg": 0.0, "active": True},
            {"id": "Pedestrian03", "x": -1.0, "y": 2.0, "yaw_deg": 0.0, "active": True},
        ]
        res_def = soc.evaluate_social(
            robot_pose=(0.0, 0.0, 0.0),
            pedestrians=crowd3,
            nominal_chute_angle_deg=60.0,
            zone_rect=(-5.0, -5.0, 5.0, 5.0),
            crowd_block_elapsed_s=6.5,
        )
        self.assertEqual(res_def["action"], "zone_deferred")
        self.assertTrue(res_def["zone_deferred"])
        self.assertGreaterEqual(int(res_def["crowd_in_zone"]), 3)

        # 4. 3-tier deep snow classification
        t1 = classify_deep_snow(0.18, auger_load_pct=40.0)
        self.assertEqual(t1["mode"], "normal")
        self.assertTrue(t1["allow_ram"])
        self.assertFalse(t1["bypass_required"])
        self.assertFalse(t1["auger_unload_required"])

        t2 = classify_deep_snow(0.50, auger_load_pct=65.0)
        self.assertEqual(t2["mode"], "deep_snow_bite")
        self.assertAlmostEqual(float(t2["max_speed_mps"]), 0.25, places=2)
        self.assertEqual(t2["recommended_mode"], "turbo")
        self.assertAlmostEqual(float(t2["advance_m"]), 0.45, places=2)
        self.assertAlmostEqual(float(t2["retract_m"]), 0.35, places=2)
        self.assertFalse(t2["auger_unload_required"])

        t2_ov = classify_deep_snow(0.50, auger_load_pct=91.0)
        self.assertEqual(t2_ov["mode"], "deep_snow_bite")
        self.assertTrue(t2_ov["auger_unload_required"])

        t3 = classify_deep_snow(0.95, auger_load_pct=0.0)
        self.assertEqual(t3["mode"], "deep_snow_wall")
        self.assertFalse(t3["allow_ram"])
        self.assertTrue(t3["bypass_required"])
        self.assertEqual(t3["reason"], DEEP_SNOW_WALL_CRITICAL_MSG_RU)
        self.assertIn("Снежный завал > 0.8 м", str(t3["reason"]))


if __name__ == "__main__":
    unittest.main()
