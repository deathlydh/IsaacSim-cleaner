"""Offline OpenUSD, Blender 3D Asset, PBR Texture, and Live Controller Verification Tests."""
from __future__ import annotations

import ast
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ISAAC_DIR = ROOT / "tools" / "isaac"
for _p in (str(ROOT), str(ISAAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cleanbot import (
    camera_orientation_wxyz,
    load_robot_config,
    resolve_module_asset_path,
    set_robot_attachment,
)
from generate_textures import PBR_MATERIAL_SPECS, SIGN_FILES
from humanoid_actor import CHARACTER_USD_URL, SKELETON_REL_PATH
from live_scene_controller import (
    LOCKED_COMMANDS,
    CleanerCameraHttpServer,
    LiveCleanerController,
    send_tcp_command,
)
from usd_env import ensure_pxr_available, import_pxr

EXPECTED_USDC_FILES = (
    "drive_base_shell.usdc",
    "wheel_chained.usdc",
    "perception_deck_shell.usdc",
    "snow_plow_auger_shell.usdc",
    "snow_auger.usdc",
    "snow_chute.usdc",
    "plow_blade.usdc",
    "indoor_vacuum_shell.usdc",
    "side_brush.usdc",
    "service_dock.usdc",
    "street_lamp.usdc",
    "bench.usdc",
    "planter.usdc",
    "trash_bin.usdc",
    "traffic_cone.usdc",
    "backpack.usdc",
    "snow_mound.usdc",
    "debris_cluster.usdc",
)


class TestBlenderUsdcMeshes(unittest.TestCase):
    def test_pxr_loads_offline_without_skip(self) -> None:
        self.assertTrue(ensure_pxr_available(), "OpenUSD pxr must load offline via omni.usd.libs")

    def test_all_usdc_meshes_exist_and_contain_geometry(self) -> None:
        _Gf, _Sdf, Usd, *_ = import_pxr()
        mesh_dir = ROOT / "assets" / "meshes"
        for fname in EXPECTED_USDC_FILES:
            fpath = mesh_dir / fname
            self.assertTrue(fpath.is_file(), f"Missing exported USDC mesh: {fpath}")
            self.assertGreater(fpath.stat().st_size, 1024, f"USDC mesh unexpectedly small: {fpath}")
            stage = Usd.Stage.Open(str(fpath))
            self.assertIsNotNone(stage, f"Failed to open USDC with pxr: {fpath}")
            meshes = [p for p in stage.Traverse() if p.GetTypeName() == "Mesh"]
            self.assertGreater(len(meshes), 0, f"USDC contains zero Mesh prims: {fpath}")


class TestPbrTexturesAndPreviews(unittest.TestCase):
    def test_pbr_maps_and_signage_exist(self) -> None:
        tex_dir = ROOT / "assets" / "textures"
        for mat_name, slots in PBR_MATERIAL_SPECS.items():
            for slot, fname in slots.items():
                p = tex_dir / fname
                self.assertTrue(p.is_file(), f"Missing PBR map {mat_name}.{slot}: {p}")
                with Image.open(p) as im:
                    self.assertEqual(im.size, (1024, 1024), f"Expected 1024x1024 texture for {p}")

        for sign_key, fname in SIGN_FILES.items():
            p = tex_dir / fname
            self.assertTrue(p.is_file(), f"Missing sign/decal PNG {sign_key}: {p}")
            with Image.open(p) as im:
                self.assertGreaterEqual(im.width, 512)
                self.assertGreaterEqual(im.height, 160)

    def test_4view_preview_renders_exist_and_non_blank(self) -> None:
        for fname in ("cleanbot_snow_views.png", "cleanbot_vacuum_views.png"):
            p = ROOT / "reports" / "scene_preview" / fname
            self.assertTrue(p.is_file(), f"Missing 4-view visual QA preview: {p}")
            with Image.open(p) as im:
                self.assertGreaterEqual(im.width, 1200)
                self.assertGreaterEqual(im.height, 900)
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                self.assertGreater(float(arr.std()), 20.0, f"Preview PNG appears blank/flat: {p}")

    def test_scene_overview_renders_exist_and_valid_high_res(self) -> None:
        renderer_py = ROOT / "tools" / "blender" / "render_scene_previews.py"
        self.assertTrue(renderer_py.is_file(), f"Missing Blender scene renderer: {renderer_py}")
        ast.parse(renderer_py.read_text(encoding="utf-8"))

        for fname in ("street_plaza_overview.png", "campus_hall_overview.png"):
            p = ROOT / "reports" / "scene_preview" / fname
            self.assertTrue(p.is_file(), f"Missing 3D scene overview preview: {p}")
            self.assertGreater(p.stat().st_size, 100_000, f"Scene overview PNG unexpectedly small: {p}")
            with Image.open(p) as im:
                self.assertEqual(im.format, "PNG")
                self.assertGreaterEqual(im.width, 1920)
                self.assertGreaterEqual(im.height, 1200)
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                self.assertGreater(float(arr.std()), 25.0, f"Scene overview PNG appears blank/flat: {p}")
                self.assertGreater(float(arr.mean()), 25.0, f"Scene overview PNG appears pitch black: {p}")
                self.assertLess(float(arr.mean()), 235.0, f"Scene overview PNG appears blown out white: {p}")


class TestCleanBotS1Usd(unittest.TestCase):
    def test_cleanbot_prims_physics_sensors_and_variants(self) -> None:
        Gf, _Sdf, Usd, UsdGeom, _UsdLux, UsdPhysics, *_ = import_pxr()
        cfg = load_robot_config(ROOT / "robots" / "cleanbot_s1.json")
        usd_path = ROOT / "scenes" / "cleanbot_s1.usda"
        self.assertTrue(usd_path.is_file())

        stage = Usd.Stage.Open(str(usd_path))
        self.assertIsNotNone(stage)

        # CPU Physics check (enableGPUDynamics=False, broadphaseType=MBP)
        phys = stage.GetPrimAtPath("/PhysicsScene")
        self.assertTrue(phys.IsValid())
        self.assertEqual(phys.GetAttribute("physxScene:enableGPUDynamics").Get(), False)
        self.assertEqual(phys.GetAttribute("physxScene:broadphaseType").Get(), "MBP")

        # All contract prim paths from robots/cleanbot_s1.json
        for key, path in cfg["usd_prims"].items():
            prim = stage.GetPrimAtPath(path)
            self.assertTrue(prim and prim.IsValid(), f"Missing robot prim {key}: {path}")

        # Articulation root & full-size dimensions metadata
        robot = stage.GetPrimAtPath("/World/Robot")
        self.assertTrue(robot.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.assertAlmostEqual(robot.GetAttribute("cleaner:totalLengthM").Get(), 1.42, places=3)
        self.assertAlmostEqual(robot.GetAttribute("cleaner:widthM").Get(), 0.92, places=3)
        self.assertAlmostEqual(robot.GetAttribute("cleaner:heightM").Get(), 1.04, places=3)

        # 4WD articulated wheels & RevoluteJoints
        for w_name in cfg["modules"]["drive_base"]["wheels"]:
            w_prim = stage.GetPrimAtPath(f"/World/Robot/DriveBase/{w_name}")
            self.assertTrue(w_prim and w_prim.IsValid(), f"Missing wheel prim: {w_name}")
            self.assertTrue(w_prim.HasAPI(UsdPhysics.RigidBodyAPI))
            j_prim = stage.GetPrimAtPath(f"/World/Robot/Joints/{w_name}Joint")
            self.assertTrue(j_prim and j_prim.IsValid(), f"Missing wheel joint: {w_name}Joint")
            self.assertEqual(j_prim.GetTypeName(), "PhysicsRevoluteJoint")
            self.assertTrue(j_prim.HasAPI(UsdPhysics.DriveAPI, "angular"))

        # PerceptionDeck sensors
        for rel in ("Sensors/Lidar360", "Sensors/FrontCamera", "Sensors/FloorCamera", "Sensors/IMU"):
            sp = stage.GetPrimAtPath(f"/World/Robot/PerceptionDeck/{rel}")
            self.assertTrue(sp and sp.IsValid(), f"Missing sensor prim: {rel}")

        front_cam = stage.GetPrimAtPath("/World/Robot/PerceptionDeck/Sensors/FrontCamera")
        floor_cam = stage.GetPrimAtPath("/World/Robot/PerceptionDeck/Sensors/FloorCamera")
        self.assertEqual(front_cam.GetTypeName(), "Camera")
        self.assertEqual(floor_cam.GetTypeName(), "Camera")
        self.assertAlmostEqual(front_cam.GetAttribute("cleaner:pitchDeg").Get(), -22.0, places=2)
        self.assertAlmostEqual(floor_cam.GetAttribute("cleaner:pitchDeg").Get(), -50.0, places=2)

        # Verify camera orientation math (pitch -22 deg tilts optical axis -Z downward along +X/-Z)
        qw, qx, qy, qz = camera_orientation_wxyz(-22.0)
        q = Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz))
        fwd = q.Transform(Gf.Vec3d(0.0, 0.0, -1.0))
        self.assertAlmostEqual(fwd[0], math.cos(math.radians(22.0)), places=5)
        self.assertAlmostEqual(fwd[2], -math.sin(math.radians(22.0)), places=5)

        # Verify snow_plow_auger vs indoor_vacuum visibility toggling
        auger = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Robot/CleaningAttachment/SnowAuger"))
        lbrush = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Robot/CleaningAttachment/LeftSideBrush"))
        self.assertEqual(auger.ComputeVisibility(), UsdGeom.Tokens.inherited)
        self.assertEqual(lbrush.ComputeVisibility(), UsdGeom.Tokens.invisible)

        set_robot_attachment(stage, "indoor_vacuum")
        self.assertEqual(auger.ComputeVisibility(), UsdGeom.Tokens.invisible)
        self.assertEqual(lbrush.ComputeVisibility(), UsdGeom.Tokens.inherited)

        set_robot_attachment(stage, "snow_plow_auger")
        self.assertEqual(auger.ComputeVisibility(), UsdGeom.Tokens.inherited)
        self.assertEqual(lbrush.ComputeVisibility(), UsdGeom.Tokens.invisible)

    def test_custom_glb_override_and_isaac_cad_precedence(self) -> None:
        cfg = load_robot_config(ROOT / "robots" / "cleanbot_s1.json")

        # 1. Offline default -> Blender USDC
        res_offline = resolve_module_asset_path("drive_base", cfg, root=ROOT, isaac_assets_root=None)
        self.assertEqual(res_offline["source"], "blender_usdc")
        self.assertTrue(res_offline["relative_path"].endswith("drive_base_shell.usdc"))

        # 2. Isaac assets root available -> Clearpath Husky CAD preferred
        res_isaac = resolve_module_asset_path(
            "drive_base", cfg, root=ROOT, isaac_assets_root="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1"
        )
        self.assertEqual(res_isaac["source"], "isaac_cad_asset")
        self.assertIn("Clearpath/Husky/husky.usd", res_isaac["asset_path"])

        # 3. Custom GLB override placed on disk -> highest precedence for ALL 4 modules!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for mod_key, rel_glb in cfg["custom_glb_overrides"].items():
                glb_path = tmp_root / rel_glb
                glb_path.parent.mkdir(parents=True, exist_ok=True)
                glb_path.write_bytes(b"glTF" + b"\x00" * 64)
                res_custom = resolve_module_asset_path(
                    mod_key, cfg, root=tmp_root, isaac_assets_root="https://example.com/Assets/Isaac/6.1"
                )
                self.assertEqual(res_custom["source"], "custom_glb_override")
                self.assertTrue(res_custom["asset_path"].endswith(Path(rel_glb).name))


class TestStreetPlazaAndCampusHallScenes(unittest.TestCase):
    def _assert_site_scene_matches_json(self, site_id: str) -> None:
        _Gf, _Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, _UsdShade, UsdSkel, *_ = import_pxr()

        site = json.loads((ROOT / "sites" / site_id / "site.json").read_text(encoding="utf-8"))
        usda_path = ROOT / "scenes" / f"{site_id}.usda"
        self.assertTrue(usda_path.is_file(), f"Missing scene USDA: {usda_path}")
        raw_txt = usda_path.read_text(encoding="utf-8")
        # Portable relative asset paths (never hardcoded absolute checkout path)
        self.assertNotIn("C:/Users/", raw_txt)
        self.assertNotIn("worktrees/", raw_txt)

        stage = Usd.Stage.Open(str(usda_path))
        self.assertIsNotNone(stage)
        world = stage.GetDefaultPrim()
        self.assertEqual(str(world.GetPath()), "/World")
        self.assertEqual(world.GetAttribute("cleaner:siteId").Get(), site_id)

        # CPU Physics
        phys = stage.GetPrimAtPath("/PhysicsScene")
        self.assertEqual(phys.GetAttribute("physxScene:enableGPUDynamics").Get(), False)
        self.assertEqual(phys.GetAttribute("physxScene:broadphaseType").Get(), "MBP")

        # Robot at exact robot_spawn with matching attachment
        robot = stage.GetPrimAtPath("/World/Robot")
        self.assertTrue(robot and robot.IsValid())
        r_tr, *_ = UsdGeom.XformCommonAPI(robot).GetXformVectors(0)
        self.assertAlmostEqual(float(r_tr[0]), float(site["robot_spawn"]["x"]), places=3)
        self.assertAlmostEqual(float(r_tr[1]), float(site["robot_spawn"]["y"]), places=3)
        self.assertEqual(robot.GetAttribute("cleaner:activeAttachment").Get(), site["attachment_type"])

        # Dock station at exact coordinates
        dock = site["dock_station"]
        dock_prim = stage.GetPrimAtPath(f"/World/Dock/{dock['id']}")
        self.assertTrue(dock_prim and dock_prim.IsValid(), f"Missing dock prim {dock['id']}")
        d_tr, *_ = UsdGeom.XformCommonAPI(dock_prim).GetXformVectors(0)
        self.assertAlmostEqual(float(d_tr[0]), float(dock["x"]), places=3)
        self.assertAlmostEqual(float(d_tr[1]), float(dock["y"]), places=3)

        # All zones at exact center & rect_m
        for z in site["zones"]:
            zp = stage.GetPrimAtPath(f"/World/Zones/{z['id']}")
            self.assertTrue(zp and zp.IsValid(), f"Missing zone {z['id']}")
            x0, y0, x1, y1 = [float(v) for v in z["rect_m"]]
            z_tr, *_ = UsdGeom.XformCommonAPI(zp).GetXformVectors(0)
            self.assertAlmostEqual(float(z_tr[0]), 0.5 * (x0 + x1), places=3)
            self.assertAlmostEqual(float(z_tr[1]), 0.5 * (y0 + y1), places=3)

        # Snow dump zones (winter street_plaza)
        for dump in site.get("snow_dump_zones", []):
            dp = stage.GetPrimAtPath(f"/World/SnowDumps/{dump['id']}")
            self.assertTrue(dp and dp.IsValid(), f"Missing snow dump {dump['id']}")
            self.assertTrue(stage.GetPrimAtPath(f"/World/SnowDumps/{dump['id']}/SnowBank").IsValid())

        # All static obstacles at exact XY with Collider
        for obs in site["static_obstacles"]:
            op = stage.GetPrimAtPath(f"/World/Obstacles/{obs['id']}")
            self.assertTrue(op and op.IsValid(), f"Missing obstacle {obs['id']}")
            o_tr, *_ = UsdGeom.XformCommonAPI(op).GetXformVectors(0)
            self.assertAlmostEqual(float(o_tr[0]), float(obs["x"]), places=3)
            self.assertAlmostEqual(float(o_tr[1]), float(obs["y"]), places=3)
            col = stage.GetPrimAtPath(f"/World/Obstacles/{obs['id']}/Collider")
            self.assertTrue(col and col.HasAPI(UsdPhysics.CollisionAPI))

        # All default targets at exact XY & kind
        for tgt in site["default_targets"]:
            tp = stage.GetPrimAtPath(f"/World/Targets/{tgt['id']}")
            self.assertTrue(tp and tp.IsValid(), f"Missing target {tgt['id']}")
            t_tr, *_ = UsdGeom.XformCommonAPI(tp).GetXformVectors(0)
            self.assertAlmostEqual(float(t_tr[0]), float(tgt["x"]), places=3)
            self.assertAlmostEqual(float(t_tr[1]), float(tgt["y"]), places=3)
            self.assertEqual(tp.GetAttribute("cleaner:kind").Get(), tgt["kind"])

        # 101-joint NVIDIA pedestrian actor
        actor_id = site["pedestrian_patrol"]["actor_id"]
        ped_path = f"/World/Actors/{actor_id}"
        ped = stage.GetPrimAtPath(ped_path)
        self.assertTrue(ped and ped.IsValid())
        self.assertEqual(ped.GetAttribute("cleaner:characterAssetUrl").Get(), CHARACTER_USD_URL)
        idle_anim = stage.GetPrimAtPath(f"{ped_path}/Animations/Idle")
        walk_anim = stage.GetPrimAtPath(f"{ped_path}/Animations/Walk")
        self.assertEqual(len(UsdSkel.Animation(idle_anim).GetJointsAttr().Get()), 101)
        self.assertEqual(len(UsdSkel.Animation(walk_anim).GetJointsAttr().Get()), 101)
        self.assertTrue(stage.GetPrimAtPath(f"{ped_path}/LidarCollider").HasAPI(UsdPhysics.CollisionAPI))
        self.assertTrue(stage.GetPrimAtPath(f"{ped_path}/{SKELETON_REL_PATH}").HasAPI(UsdSkel.BindingAPI))

        # 3 USD lighting variants (day, dusk, night) with genuine intensity contrast
        lset = world.GetVariantSet("lighting")
        self.assertEqual(set(lset.GetVariantNames()), {"day", "dusk", "night"})
        if site_id == "street_plaza":
            lset.SetVariantSelection("day")
            sun_day = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Lights/SunLight")).GetIntensityAttr().Get()
            lamp_day = UsdLux.SphereLight(stage.GetPrimAtPath("/World/Lights/StreetLamp_lamp_1")).GetIntensityAttr().Get()
            lset.SetVariantSelection("night")
            sun_night = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Lights/SunLight")).GetIntensityAttr().Get()
            lamp_night = UsdLux.SphereLight(stage.GetPrimAtPath("/World/Lights/StreetLamp_lamp_1")).GetIntensityAttr().Get()
            lset.SetVariantSelection("day")
            self.assertGreater(sun_day, sun_night * 10.0)
            self.assertEqual(lamp_day, 0.0)
            self.assertGreater(lamp_night, 20000.0)
        else:
            lset.SetVariantSelection("day")
            dome_day = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Lights/AtriumDome")).GetIntensityAttr().Get()
            lset.SetVariantSelection("night")
            dome_night = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Lights/AtriumDome")).GetIntensityAttr().Get()
            lset.SetVariantSelection("day")
            self.assertGreater(dome_day, dome_night * 5.0)

    def test_street_plaza_usda_matches_site_json(self) -> None:
        self._assert_site_scene_matches_json("street_plaza")

    def test_campus_hall_usda_matches_site_json(self) -> None:
        self._assert_site_scene_matches_json("campus_hall")


class TestLiveCleanerControllerOffline(unittest.TestCase):
    def test_all_14_locked_tcp_commands_and_session_layer_updates(self) -> None:
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        tcp_info = ctrl.start_tcp_server(host="127.0.0.1", port=0, attach_kit_stream=False)
        self.assertTrue(tcp_info["ok"] and tcp_info["running"])
        port = int(tcp_info["port"])

        try:
            # 1. ping & 2. get_state
            r_ping = send_tcp_command({"cmd": "ping"}, port=port)
            self.assertTrue(r_ping["ok"] and r_ping["pong"])
            r_st = send_tcp_command({"cmd": "get_state"}, port=port)
            self.assertTrue(r_st["ok"])
            self.assertEqual(r_st["site_id"], "street_plaza")
            self.assertEqual(r_st["targets"]["total"], 11)

            # 3. set_robot_velocity & 4. drive_to_pose
            r_vel = send_tcp_command({"cmd": "set_robot_velocity", "vx": 0.45, "wz": 0.15}, port=port)
            self.assertTrue(r_vel["ok"])
            r_pose = send_tcp_command({"cmd": "drive_to_pose", "x": -12.5, "y": -4.2, "yaw_deg": 18.0}, port=port)
            self.assertTrue(r_pose["ok"])
            r_tr, *_ = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Robot")).GetXformVectors(0)
            self.assertAlmostEqual(float(r_tr[0]), -12.5, places=3)
            self.assertAlmostEqual(float(r_tr[1]), -4.2, places=3)

            # 5. set_attachment & 6. set_cleaning_deck
            r_att = send_tcp_command({"cmd": "set_attachment", "attachment_type": "indoor_vacuum"}, port=port)
            self.assertTrue(r_att["ok"])
            self.assertEqual(r_att["attachment_type"], "indoor_vacuum")
            send_tcp_command({"cmd": "set_attachment", "attachment_type": "snow_plow_auger"}, port=port)

            r_deck = send_tcp_command(
                {"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True, "chute_angle_deg": -52.0, "led_color": "violet"},
                port=port,
            )
            self.assertTrue(r_deck["ok"])
            self.assertAlmostEqual(r_deck["chute_angle_deg"], -52.0, places=2)
            self.assertEqual(r_deck["led_color"], "violet")
            # Step controller so auger visibly rotates
            ctrl.step(0.20, stage=stage)
            self.assertGreater(ctrl._auger_angle_deg, 0.0)

            # 7. clear_target hides target AND grows nearest snow dump bank!
            dump_bank = stage.GetPrimAtPath("/World/SnowDumps/DUMP_SOUTH/SnowBank")
            z_before = float(UsdGeom.XformCommonAPI(dump_bank).GetXformVectors(0)[2][2])
            r_clr = send_tcp_command({"cmd": "clear_target", "target_id": "snow_03"}, port=port)
            self.assertTrue(r_clr["ok"] and r_clr["cleared"])
            self.assertEqual(r_clr["snow_dump_grown"], "DUMP_SOUTH")
            self.assertEqual(
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/Targets/snow_03")).ComputeVisibility(),
                UsdGeom.Tokens.invisible,
            )
            z_after = float(UsdGeom.XformCommonAPI(dump_bank).GetXformVectors(0)[2][2])
            self.assertGreater(z_after, z_before)

            # 8. spawn_target creates new target on session layer
            r_sp = send_tcp_command(
                {"cmd": "spawn_target", "target_id": "snow_live_99", "kind": "wet_snow", "x": 1.5, "y": -1.5, "radius_m": 0.9},
                port=port,
            )
            self.assertTrue(r_sp["ok"])
            self.assertTrue(stage.GetPrimAtPath("/World/Targets/snow_live_99").IsValid())

            # 9. set_lighting switches USD variant
            r_lit = send_tcp_command({"cmd": "set_lighting", "preset": "night"}, port=port)
            self.assertTrue(r_lit["ok"] and r_lit["preset"] == "night")
            self.assertEqual(stage.GetPrimAtPath("/World").GetVariantSet("lighting").GetVariantSelection(), "night")

            # 10 & 11. start_pedestrian_patrol -> step -> stop_pedestrian_patrol
            r_pstart = send_tcp_command({"cmd": "start_pedestrian_patrol", "speed_mps": 1.1, "hold_s": 2.0}, port=port)
            self.assertTrue(r_pstart["ok"] and r_pstart["running"])
            x_p0 = r_pstart["position"][0]
            ctrl.step(0.25, stage=stage)
            ctrl.step(0.25, stage=stage)
            self.assertGreater(ctrl._ped_pos[0], x_p0)
            r_pstop = send_tcp_command({"cmd": "stop_pedestrian_patrol"}, port=port)
            self.assertTrue(r_pstop["ok"] and not r_pstop["running"])

            # 12 & 13. safe_stop & clear_safe_stop
            r_es = send_tcp_command({"cmd": "safe_stop"}, port=port)
            self.assertTrue(r_es["ok"] and r_es["estop_active"])
            self.assertEqual(r_es["led_color"], "red")
            r_rej = send_tcp_command({"cmd": "set_robot_velocity", "vx": 0.5, "wz": 0.0}, port=port)
            self.assertFalse(r_rej["ok"])
            r_ces = send_tcp_command({"cmd": "clear_safe_stop"}, port=port)
            self.assertTrue(r_ces["ok"] and not r_ces["estop_active"])

            # 14. set_site switches site metadata & default attachment
            r_site = send_tcp_command({"cmd": "set_site", "site_id": "campus_hall"}, port=port)
            self.assertTrue(r_site["ok"])
            self.assertEqual(r_site["attachment_type"], "indoor_vacuum")

            self.assertEqual(len(LOCKED_COMMANDS), 14)
        finally:
            ctrl.stop_tcp_server()

    def test_camera_http_server_dual_channels_and_health(self) -> None:
        srv = CleanerCameraHttpServer(host="127.0.0.1", port=0, fps=10.0)
        st = srv.start(attach_kit_stream=False)
        self.assertTrue(st["ok"] and st["running"])
        port = int(st["port"])
        try:
            # Before any frame -> /health is 200 and /frame.jpg returns 503
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                h0 = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(h0["ok"] and h0["running"])
                self.assertIn("front", h0["cameras"])
                self.assertIn("floor", h0["cameras"])

            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/frame.jpg?camera=front", timeout=2.0)
            self.assertEqual(ctx_err.exception.code, 503)

            # Push distinct front (red) and floor (blue) frames
            front_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
            front_rgb[:, :] = (220, 30, 30)
            floor_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
            floor_rgb[:, :] = (30, 60, 230)
            self.assertTrue(srv.update_frame(front_rgb, camera="front"))
            self.assertTrue(srv.update_frame(floor_rgb, camera="floor"))

            for cam, dom_idx in (("front", 0), ("floor", 2)):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/frame.jpg?camera={cam}", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "image/jpeg")
                    raw = resp.read()
                    self.assertTrue(raw.startswith(b"\xff\xd8"))
                    dec = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
                    self.assertEqual(dec.shape, (180, 320, 3))
                    self.assertGreater(float(dec[:, :, dom_idx].mean()), 180.0)
        finally:
            srv.stop()

    def test_start_cleaner_script_is_valid_and_follows_kit_safety(self) -> None:
        src = (ROOT / "tools" / "isaac" / "start_cleaner.py").read_text(encoding="utf-8")
        ast.parse(src)
        self.assertIn("timeline.stop()", src)
        self.assertIn("next_update_async", src)
        self.assertIn("open_stage_async", src)


if __name__ == "__main__":
    unittest.main()
