"""Offline OpenUSD, Blender 3D Asset, PBR Texture, and Live Controller Verification Tests."""
from __future__ import annotations

import ast
import asyncio
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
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
    STREET_PLAZA_PED_PARK_POS,
    STREET_PLAZA_PED_PARK_YAW_DEG,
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

        # 4WD articulated wheels, RevoluteJoints, tire friction & explicit CoM/inertia
        tire_mat = stage.GetPrimAtPath("/World/Robot/Materials/WheelTirePhysicsMat")
        self.assertTrue(tire_mat and tire_mat.IsValid())
        self.assertTrue(tire_mat.HasAPI(UsdPhysics.MaterialAPI))
        chassis_col = stage.GetPrimAtPath("/World/Robot/DriveBase/ChassisCollider")
        self.assertTrue(chassis_col and chassis_col.HasAPI(UsdPhysics.MeshCollisionAPI))
        db_mass = UsdPhysics.MassAPI(stage.GetPrimAtPath("/World/Robot/DriveBase"))
        self.assertIsNotNone(db_mass.GetCenterOfMassAttr().Get())
        self.assertIsNotNone(db_mass.GetDiagonalInertiaAttr().Get())

        for w_name in cfg["modules"]["drive_base"]["wheels"]:
            w_prim = stage.GetPrimAtPath(f"/World/Robot/DriveBase/{w_name}")
            self.assertTrue(w_prim and w_prim.IsValid(), f"Missing wheel prim: {w_name}")
            self.assertTrue(w_prim.HasAPI(UsdPhysics.RigidBodyAPI))
            j_prim = stage.GetPrimAtPath(f"/World/Robot/Joints/{w_name}Joint")
            self.assertTrue(j_prim and j_prim.IsValid(), f"Missing wheel joint: {w_name}Joint")
            self.assertEqual(j_prim.GetTypeName(), "PhysicsRevoluteJoint")
            self.assertTrue(j_prim.HasAPI(UsdPhysics.DriveAPI, "angular"))
            drv = UsdPhysics.DriveAPI.Get(j_prim, "angular")
            self.assertGreaterEqual(float(drv.GetDampingAttr().Get()), 150.0)
            self.assertGreaterEqual(float(drv.GetMaxForceAttr().Get()), 500.0)

        # PerceptionDeck sensors (including flush LeftCamera & RightCamera)
        for rel in (
            "Sensors/Lidar360",
            "Sensors/FrontCamera",
            "Sensors/FloorCamera",
            "Sensors/LeftCamera",
            "Sensors/RightCamera",
            "Sensors/IMU",
        ):
            sp = stage.GetPrimAtPath(f"/World/Robot/PerceptionDeck/{rel}")
            self.assertTrue(sp and sp.IsValid(), f"Missing sensor prim: {rel}")

        sensors_cfg = cfg["modules"]["perception_deck"]["sensors"]
        expected_cams = {
            "FrontCamera": (
                tuple(float(v) for v in sensors_cfg["front_camera"]["mount_xyz_m"]),
                float(sensors_cfg["front_camera"]["yaw_deg"]),
                float(sensors_cfg["front_camera"]["pitch_deg"]),
            ),
            "FloorCamera": (
                tuple(float(v) for v in sensors_cfg["floor_camera"]["mount_xyz_m"]),
                float(sensors_cfg["floor_camera"]["yaw_deg"]),
                float(sensors_cfg["floor_camera"]["pitch_deg"]),
            ),
            "LeftCamera": (
                tuple(float(v) for v in sensors_cfg["left_camera"]["mount_xyz_m"]),
                float(sensors_cfg["left_camera"]["yaw_deg"]),
                float(sensors_cfg["left_camera"]["pitch_deg"]),
            ),
            "RightCamera": (
                tuple(float(v) for v in sensors_cfg["right_camera"]["mount_xyz_m"]),
                float(sensors_cfg["right_camera"]["yaw_deg"]),
                float(sensors_cfg["right_camera"]["pitch_deg"]),
            ),
        }
        self.assertEqual(expected_cams["FrontCamera"], ((0.46, 0.25, 0.725), 0.0, -18.0))
        for cam_name, (exp_xyz, exp_yaw, exp_pitch) in expected_cams.items():
            c_prim = stage.GetPrimAtPath(f"/World/Robot/PerceptionDeck/Sensors/{cam_name}")
            self.assertEqual(c_prim.GetTypeName(), "Camera")
            self.assertAlmostEqual(c_prim.GetAttribute("cleaner:yawDeg").Get(), exp_yaw, places=2)
            self.assertAlmostEqual(c_prim.GetAttribute("cleaner:pitchDeg").Get(), exp_pitch, places=2)
            xf_ops = UsdGeom.Xformable(c_prim).GetOrderedXformOps()
            t_op = next(op for op in xf_ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate)
            tr = t_op.Get()
            for idx_axis in range(3):
                self.assertAlmostEqual(float(tr[idx_axis]), exp_xyz[idx_axis], places=3)

        # Verify camera orientation math for front, floor, and outward left/right side cameras
        for pitch_deg, yaw_deg in ((-18.0, 0.0), (-42.0, 0.0), (-15.0, 90.0), (-15.0, -90.0)):
            qw, qx, qy, qz = camera_orientation_wxyz(pitch_deg, yaw_deg)
            q = Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz))
            fwd = q.Transform(Gf.Vec3d(0.0, 0.0, -1.0))
            pr, yr = math.radians(pitch_deg), math.radians(yaw_deg)
            self.assertAlmostEqual(fwd[0], math.cos(pr) * math.cos(yr), places=5)
            self.assertAlmostEqual(fwd[1], math.cos(pr) * math.sin(yr), places=5)
            self.assertAlmostEqual(fwd[2], math.sin(pr), places=5)

        # Verify off-center DischargeChute at y = -0.22 m (clear of FrontCamera at y = +0.25 m)
        chute_prim = stage.GetPrimAtPath("/World/Robot/CleaningAttachment/DischargeChute")
        chute_t_op = next(
            op for op in UsdGeom.Xformable(chute_prim).GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
        )
        chute_tr = chute_t_op.Get()
        self.assertAlmostEqual(float(chute_tr[0]), 0.68, places=3)
        self.assertAlmostEqual(float(chute_tr[1]), -0.22, places=3)
        self.assertAlmostEqual(float(chute_tr[2]), 0.48, places=3)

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
            sun_prim = stage.GetPrimAtPath("/World/Lights/SunLight")
            dome_prim = stage.GetPrimAtPath("/World/Lights/SkyDome")
            sun_day = UsdLux.DistantLight(sun_prim).GetIntensityAttr().Get()
            dome_day = UsdLux.DomeLight(dome_prim).GetIntensityAttr().Get()
            lamp_day = UsdLux.SphereLight(stage.GetPrimAtPath("/World/Lights/StreetLamp_lamp_1")).GetIntensityAttr().Get()
            lset.SetVariantSelection("night")
            sun_night = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Lights/SunLight")).GetIntensityAttr().Get()
            lamp_night = UsdLux.SphereLight(stage.GetPrimAtPath("/World/Lights/StreetLamp_lamp_1")).GetIntensityAttr().Get()
            lset.SetVariantSelection("day")
            self.assertGreater(sun_day, sun_night * 10.0)
            self.assertLessEqual(sun_day, 2000.0)
            self.assertLessEqual(dome_day, 500.0)
            self.assertEqual(lamp_day, 0.0)
            self.assertGreater(lamp_night, 20000.0)

            # Verify RTX anti-glare calibration on wet_cobblestone (darkened albedo, raised roughness, reduced IOR)
            cobble_alb = stage.GetPrimAtPath("/World/Materials/wet_cobblestone/AlbedoTex")
            cobble_rgh = stage.GetPrimAtPath("/World/Materials/wet_cobblestone/RoughnessTex")
            cobble_srf = stage.GetPrimAtPath("/World/Materials/wet_cobblestone/Surface")
            self.assertLessEqual(float(cobble_alb.GetAttribute("inputs:scale").Get()[0]), 0.65)
            self.assertGreaterEqual(float(cobble_rgh.GetAttribute("inputs:bias").Get()[0]), 0.75)
            self.assertLessEqual(float(cobble_srf.GetAttribute("inputs:ior").Get()), 1.20)

            # Verify seamless 161x113 3D SnowHeightfield (/World/SnowField/Surface) & NO legacy SnowBlanket tiles
            self.assertFalse(stage.GetPrimAtPath("/World/SnowBlanket").IsValid(), "Legacy /World/SnowBlanket tiles must be removed")
            snow_scope = stage.GetPrimAtPath("/World/SnowField")
            self.assertTrue(snow_scope and snow_scope.IsValid(), "Missing /World/SnowField scope")
            self.assertFalse(snow_scope.HasAPI(UsdPhysics.CollisionAPI))
            surf_prim = stage.GetPrimAtPath("/World/SnowField/Surface")
            self.assertTrue(surf_prim and surf_prim.IsValid(), "Missing /World/SnowField/Surface heightfield mesh")
            self.assertEqual(surf_prim.GetTypeName(), "Mesh")
            self.assertFalse(surf_prim.HasAPI(UsdPhysics.CollisionAPI), "/World/SnowField/Surface must NOT have CollisionAPI")
            self.assertEqual(int(surf_prim.GetAttribute("cleaner:nx").Get()), 161)
            self.assertEqual(int(surf_prim.GetAttribute("cleaner:ny").Get()), 113)
            self.assertAlmostEqual(float(surf_prim.GetAttribute("cleaner:stepM").Get()), 0.25, places=4)
            self.assertAlmostEqual(float(surf_prim.GetAttribute("cleaner:xMin").Get()), -20.0, places=3)
            self.assertAlmostEqual(float(surf_prim.GetAttribute("cleaner:yMin").Get()), -14.0, places=3)

            sf_mesh = UsdGeom.Mesh(surf_prim)
            self.assertEqual(sf_mesh.GetSubdivisionSchemeAttr().Get(), "none")
            sf_pts = np.asarray(sf_mesh.GetPointsAttr().Get(), dtype=np.float32)
            sf_nrm = np.asarray(sf_mesh.GetNormalsAttr().Get(), dtype=np.float32)
            sf_uvs = np.asarray(UsdGeom.PrimvarsAPI(sf_mesh).GetPrimvar("st").Get(), dtype=np.float32)
            sf_cnt = np.asarray(sf_mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            self.assertEqual(sf_pts.shape, (161 * 113, 3))
            self.assertEqual(sf_nrm.shape, (161 * 113, 3))
            self.assertEqual(sf_mesh.GetNormalsInterpolation(), UsdGeom.Tokens.vertex)
            self.assertEqual(sf_uvs.shape, (161 * 113, 2))
            self.assertEqual(UsdGeom.PrimvarsAPI(sf_mesh).GetPrimvar("st").GetInterpolation(), UsdGeom.Tokens.vertex)
            self.assertEqual(len(sf_cnt), 160 * 112)
            self.assertTrue(np.all(sf_cnt == 4))
            self.assertAlmostEqual(float(sf_uvs[:, 0].max()), 12.0, places=2)
            self.assertAlmostEqual(float(sf_uvs[:, 1].max()), 8.4, places=2)

            X = sf_pts[:, 0].reshape(113, 161)
            Y = sf_pts[:, 1].reshape(113, 161)
            H = sf_pts[:, 2].reshape(113, 161)
            # Every cleaning zone E1, S1, G1, P1 must be broadly covered in seamless snow (0.08..0.15 m base)
            for z in site["zones"]:
                x0, y0, x1, y1 = [float(v) for v in z["rect_m"]]
                zm = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
                snow_frac = float(np.count_nonzero(H[zm] > 0.02)) / max(1, int(np.count_nonzero(zm)))
                self.assertGreaterEqual(snow_frac, 0.85, f"Zone {z['id']} snow heightfield coverage unexpectedly low")
                med_h = float(np.median(H[zm]))
                self.assertGreaterEqual(med_h, 0.08, f"Zone {z['id']} median snow height < 0.08 m")
                self.assertLessEqual(med_h, 0.16, f"Zone {z['id']} median snow height > 0.16 m")

            # DOCK_WINTER (r <= 3.0), approach (r <= 1.8), static obstacles, ice_patch, traffic_cone must be clear (H <= 0.0)
            dock_x, dock_y = float(dock["x"]), float(dock["y"])
            app_x, app_y = float(dock["approach_x"]), float(dock["approach_y"])
            self.assertLessEqual(float(H[np.hypot(X - dock_x, Y - dock_y) <= 3.0].max()), 0.0, "SnowField must leave DOCK_WINTER clear")
            self.assertLessEqual(float(H[np.hypot(X - app_x, Y - app_y) <= 1.8].max()), 0.0, "SnowField must leave DOCK_WINTER approach clear")
            for obs in site["static_obstacles"]:
                ox, oy, ow, oh = float(obs["x"]), float(obs["y"]), float(obs["w"]), float(obs["h"])
                om = (np.abs(X - ox) <= ow * 0.5) & (np.abs(Y - oy) <= oh * 0.5)
                if np.any(om):
                    self.assertLessEqual(float(H[om].max()), 0.0, f"SnowField must be clear under obstacle {obs['id']}")
            for tgt in site["default_targets"]:
                if tgt["kind"] in ("ice_patch", "large_obstacle"):
                    tm = np.hypot(X - float(tgt["x"]), Y - float(tgt["y"])) <= float(tgt["radius_m"])
                    self.assertLessEqual(float(H[tm].max()), 0.0, f"SnowField must keep {tgt['id']} ({tgt['kind']}) exposed")

            # Ballistic Snow Ejecta PointInstancer (/World/SnowField/EjectaParticles, 72 clumps, hidden underground)
            ej_prim = stage.GetPrimAtPath("/World/SnowField/EjectaParticles")
            self.assertTrue(ej_prim and ej_prim.IsValid(), "Missing /World/SnowField/EjectaParticles PointInstancer")
            self.assertEqual(ej_prim.GetTypeName(), "PointInstancer")
            self.assertFalse(ej_prim.HasAPI(UsdPhysics.CollisionAPI))
            ej_inst = UsdGeom.PointInstancer(ej_prim)
            ej_pos = np.asarray(ej_inst.GetPositionsAttr().Get(), dtype=np.float32)
            self.assertEqual(ej_pos.shape, (72, 3))
            self.assertLessEqual(float(ej_pos[:, 2].max()), -4.0)
            self.assertEqual(UsdGeom.Imageable(ej_prim).ComputeVisibility(), UsdGeom.Tokens.invisible)
            self.assertTrue(UsdGeom.PrimvarsAPI(ej_prim).GetPrimvar("doNotCastShadows").Get())
            self.assertGreaterEqual(len(ej_inst.GetPrototypesRel().GetTargets()), 1)

            dry_snow_alb = stage.GetPrimAtPath("/World/Materials/dry_snow/AlbedoTex")
            self.assertTrue(dry_snow_alb and dry_snow_alb.IsValid())
            self.assertGreaterEqual(float(dry_snow_alb.GetAttribute("inputs:scale").Get()[0]), 1.05)

            # Verify Pedestrian01 parked on flat cobblestone z=0.0 outside P1 (y>11.4), EntranceLanding, bench_s3 & DUMP_NORTH
            ped_tr, ped_rot, *_ = UsdGeom.XformCommonAPI(ped).GetXformVectors(0)
            px, py, pz = float(ped_tr[0]), float(ped_tr[1]), float(ped_tr[2])
            self.assertAlmostEqual(px, STREET_PLAZA_PED_PARK_POS[0], places=3)
            self.assertAlmostEqual(py, STREET_PLAZA_PED_PARK_POS[1], places=3)
            self.assertAlmostEqual(pz, 0.0, places=4)
            self.assertGreater(py, 11.4, "Parked Pedestrian01 must be outside P1 alley roadway")
            self.assertAlmostEqual(float(ped_rot[2]), STREET_PLAZA_PED_PARK_YAW_DEG, places=1)
            # Clear of SnowField right under boots
            self.assertLessEqual(float(H[np.hypot(X - px, Y - py) <= 0.55].max()), 0.0)
            # Strictly outside EntranceLanding, EntranceStep, bench_s3, and DUMP_NORTH snow banks
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            for block_path in (
                "/World/Environment/EntranceLanding",
                "/World/Environment/EntranceStep",
                "/World/Obstacles/bench_s3",
                "/World/SnowDumps/DUMP_NORTH/SnowBank",
                "/World/SnowDumps/DUMP_NORTH/FlankBank_0",
                "/World/SnowDumps/DUMP_NORTH/FlankBank_1",
            ):
                b_prim = stage.GetPrimAtPath(block_path)
                self.assertTrue(b_prim and b_prim.IsValid(), f"Missing structure {block_path}")
                rng = bbox_cache.ComputeWorldBound(b_prim).ComputeAlignedRange()
                mn, mx = rng.GetMin(), rng.GetMax()
                dx_b = max(0.0, float(mn[0]) - px, px - float(mx[0]))
                dy_b = max(0.0, float(mn[1]) - py, py - float(mx[1]))
                self.assertGreaterEqual(
                    math.hypot(dx_b, dy_b),
                    0.45,
                    f"Parked Pedestrian01 ({px}, {py}) too close to or overlapping {block_path}",
                )
        else:
            lset.SetVariantSelection("day")
            dome_day = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Lights/AtriumDome")).GetIntensityAttr().Get()
            ceil_day = UsdLux.RectLight(stage.GetPrimAtPath("/World/Lights/CeilingLight_0")).GetIntensityAttr().Get()
            sky_day = UsdLux.RectLight(stage.GetPrimAtPath("/World/Lights/AtriumSkylight_0")).GetIntensityAttr().Get()
            sun_day = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Lights/AtriumSun")).GetIntensityAttr().Get()
            kiosk_day = UsdLux.RectLight(stage.GetPrimAtPath("/World/Lights/CoffeeKioskLight")).GetIntensityAttr().Get()
            cl_tr, *_ = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Lights/CeilingLight_0")).GetXformVectors(0)
            lset.SetVariantSelection("dusk")
            sky_dusk = UsdLux.RectLight(stage.GetPrimAtPath("/World/Lights/AtriumSkylight_0")).GetIntensityAttr().Get()
            lset.SetVariantSelection("night")
            dome_night = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Lights/AtriumDome")).GetIntensityAttr().Get()
            ceil_night = UsdLux.RectLight(stage.GetPrimAtPath("/World/Lights/CeilingLight_0")).GetIntensityAttr().Get()
            sky_night = UsdLux.RectLight(stage.GetPrimAtPath("/World/Lights/AtriumSkylight_0")).GetIntensityAttr().Get()
            lset.SetVariantSelection("day")
            self.assertGreaterEqual(dome_day, 500.0, "Campus Hall day AtriumDome must be bright for live RTX")
            self.assertGreater(dome_day, dome_night * 10.0)
            self.assertGreaterEqual(ceil_day, 20000.0, "Campus Hall day CeilingLight RectLights must be bright")
            self.assertGreater(ceil_day, ceil_night * 2.5)
            self.assertLessEqual(float(cl_tr[2]), 6.12, "CeilingLight must sit below acoustic baffles to avoid self-shadowing")
            self.assertGreaterEqual(sky_day, 35000.0, "Campus Hall day AtriumSkylight RectLights must illuminate atrium")
            self.assertGreater(sky_day, sky_dusk)
            self.assertGreater(sky_dusk, sky_night)
            self.assertGreaterEqual(sun_day, 1000.0)
            self.assertGreaterEqual(kiosk_day, 5000.0)
            for idx_cl in range(16):
                self.assertTrue(stage.GetPrimAtPath(f"/World/Lights/CeilingLight_{idx_cl}").IsValid())
            for idx_sk in range(4):
                self.assertTrue(stage.GetPrimAtPath(f"/World/Lights/AtriumSkylight_{idx_sk}").IsValid())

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
            # 1. ping & 2. get_state (includes real 90-ray 360-degree lidar_points)
            r_ping = send_tcp_command({"cmd": "ping"}, port=port)
            self.assertTrue(r_ping["ok"] and r_ping["pong"])
            r_st = send_tcp_command({"cmd": "get_state"}, port=port)
            self.assertTrue(r_st["ok"])
            self.assertEqual(r_st["site_id"], "street_plaza")
            self.assertEqual(r_st["targets"]["total"], 11)
            self.assertEqual(len(r_st["lidar_points"]), 90)

            # 3. set_robot_velocity & 4. smooth closed-loop drive_to_pose (NO instant teleport!)
            r_vel = send_tcp_command({"cmd": "set_robot_velocity", "vx": 0.45, "wz": 0.15}, port=port)
            self.assertTrue(r_vel["ok"])
            spawn_x, spawn_y = ctrl.pose[0], ctrl.pose[1]
            r_pose = send_tcp_command(
                {"cmd": "drive_to_pose", "x": -14.8, "y": -10.8, "yaw_deg": 0.0, "max_speed_mps": 0.65},
                port=port,
            )
            self.assertTrue(r_pose["ok"])
            self.assertEqual(r_pose["drive_status"], "driving")
            # Must NOT teleport instantaneously on TCP reply
            self.assertAlmostEqual(ctrl.pose[0], spawn_x, places=2)

            # 5. set_attachment & 6. set_cleaning_deck while moving -> auger spins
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

            # Step closed-loop drive until arrival within tol <= 0.25 m
            for _ in range(120):
                ctrl.step(0.10, stage=stage)
                if ctrl._drive_status == "reached":
                    break
            self.assertEqual(ctrl._drive_status, "reached")
            r_tr, *_ = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Robot")).GetXformVectors(0)
            self.assertLessEqual(math.hypot(float(r_tr[0]) - (-14.8), float(r_tr[1]) - (-10.8)), 0.25)
            self.assertGreater(ctrl._auger_angle_deg, 0.0)
            self.assertNotEqual(ctrl._wheel_angle_left_deg, 0.0)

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

            # 14. reset_snow_blanket restores snow heightfield & targets on session layer
            r_rst = send_tcp_command({"cmd": "reset_snow_blanket"}, port=port)
            self.assertTrue(r_rst["ok"])
            self.assertGreater(r_rst["tiles_restored"], 10000)
            self.assertEqual(r_rst["snow_blanket"]["cleared"], 0)
            self.assertEqual(r_rst["snow_blanket"]["snow_cut_m3"], 0.0)
            self.assertEqual(r_rst["snow_blanket"]["piles_m3"], 0.0)
            self.assertEqual(
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/Targets/snow_03")).ComputeVisibility(),
                UsdGeom.Tokens.inherited,
            )

            # 15. set_site switches site metadata & default attachment
            r_site = send_tcp_command({"cmd": "set_site", "site_id": "campus_hall"}, port=port)
            self.assertTrue(r_site["ok"])
            self.assertEqual(r_site["attachment_type"], "indoor_vacuum")

            self.assertEqual(len(LOCKED_COMMANDS), 20)
            for req_cmd in (
                "reset_snow_blanket",
                "spawn_crowd",
                "clear_crowd",
                "spawn_deep_snow",
                "clear_deep_snow",
                "set_active_camera",
            ):
                self.assertIn(req_cmd, LOCKED_COMMANDS)
        finally:
            ctrl.stop_tcp_server()

    def test_heightfield_snow_physics_piles_berms_ejecta_and_strict_interlock(self) -> None:
        Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)
        surf_mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/SnowField/Surface"))
        ej_prim = stage.GetPrimAtPath("/World/SnowField/EjectaParticles")
        ej_img = UsdGeom.Imageable(ej_prim)
        ej_inst = UsdGeom.PointInstancer(ej_prim)

        st0 = ctrl.handle_command({"cmd": "get_state"})
        self.assertIn("snow_blanket", st0)
        total_verts = int(st0["snow_blanket"]["total"])
        self.assertGreater(total_verts, 10000)
        self.assertEqual(st0["snow_blanket"]["cleared"], 0)
        self.assertEqual(st0["snow_blanket"]["pct"], 0.0)
        self.assertEqual(st0["snow_blanket"]["snow_cut_m3"], 0.0)
        self.assertEqual(st0["snow_blanket"]["piles_m3"], 0.0)
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)
        H0_copy = ctrl._snow_H0.copy()

        # 1. Stationary with snow_blower active=True -> interlock OFF -> ZERO cut, ZERO piles, Ejecta hidden
        ctrl.teleport_to_pose(stage, -15.5, -4.0, 0.0)
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True, "chute_angle_deg": 55.0})
        for _ in range(4):
            ctrl.step(0.10, stage=stage)
        self.assertTrue(np.array_equal(ctrl._snow_H, H0_copy))
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)

        # 2. STRICT INTERLOCK: turning in place (vx=0.0, wz=1.0) -> ZERO cut, ZERO piles, Ejecta MUST stay invisible!
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.0, "wz": 1.0})
        for _ in range(8):
            ctrl.step(0.08, stage=stage)
        st_spin = ctrl.handle_command({"cmd": "get_state"})["snow_blanket"]
        self.assertEqual(st_spin["cleared"], 0)
        self.assertEqual(st_spin["snow_cut_m3"], 0.0)
        self.assertEqual(st_spin["piles_m3"], 0.0)
        self.assertTrue(np.array_equal(ctrl._snow_H, H0_copy))
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)

        # 3. Forward driving with idle mode -> attachment_active False -> ZERO cut, Ejecta hidden
        ctrl.teleport_to_pose(stage, -16.0, -4.0, 0.0)
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "idle", "active": False})
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 1.2, "wz": 0.0})
        for _ in range(5):
            ctrl.step(0.10, stage=stage)
        self.assertTrue(np.array_equal(ctrl._snow_H, H0_copy))
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)

        # 4. Forward snow_blower (vx > 0.3, chute_angle_deg = +60 deg):
        #    - cuts track down to -0.025 m under front bucket
        #    - grows real 3D snow pile at chute landing point (H_after > H_before + 0.02, piles_m3 > 0)
        #    - animates visible 72-particle ballistic EjectaParticles stream
        ctrl.teleport_to_pose(stage, -16.0, -4.0, 0.0)
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True, "chute_angle_deg": 60.0})
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 1.15, "wz": 0.0})
        # Mid-drive robot pose ~(-14.5, -4.0, yaw=0) -> chute landing at (-14.5 + 3.2*cos60, -4.0 + 3.2*sin60) = (-12.9, -1.23)
        ix_l = int(round((-12.9 - ctrl._snow_x_min) / ctrl._snow_step_m))
        iy_l = int(round((-1.23 - ctrl._snow_y_min) / ctrl._snow_step_m))
        h_land_before = float(ctrl._snow_H[iy_l, ix_l])

        for _ in range(28):
            ctrl.step(0.08, stage=stage)

        st_blow = ctrl.handle_command({"cmd": "get_state"})["snow_blanket"]
        self.assertGreater(st_blow["cleared"], 20)
        self.assertGreater(st_blow["pct"], 0.0)
        self.assertGreater(st_blow["snow_cut_m3"], 0.1)
        self.assertGreater(st_blow["piles_m3"], 0.1)

        # Track cut cleanly down to -0.025 m beneath cobblestone
        ix_t = int(round((-14.5 - ctrl._snow_x_min) / ctrl._snow_step_m))
        iy_t = int(round((-4.0 - ctrl._snow_y_min) / ctrl._snow_step_m))
        self.assertLessEqual(float(ctrl._snow_H[iy_t, ix_t]), -0.02)

        # Real 3D snow pile visibly grew at chute throw landing coordinates!
        h_land_after = float(ctrl._snow_H[iy_l, ix_l])
        self.assertGreater(
            h_land_after,
            h_land_before + 0.02,
            f"Expected real 3D snow pile growth > +0.02 m at landing point, got {h_land_before:.4f} -> {h_land_after:.4f}",
        )

        # Verify USD session-layer mesh points actually reflect the cut track AND grown 3D pile
        usd_pts = np.asarray(surf_mesh.GetPointsAttr().Get(), dtype=np.float32)
        usd_H = usd_pts[:, 2].reshape(113, 161)
        self.assertLessEqual(float(usd_H[iy_t, ix_t]), -0.02)
        self.assertGreater(float(usd_H[iy_l, ix_l]), h_land_before + 0.02)

        # Verify ballistic EjectaParticles visible, parabolic arc & valid clump scales [0.028..0.062]
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.inherited)
        ej_pos = np.asarray(ej_inst.GetPositionsAttr().Get(), dtype=np.float32)
        ej_sc = np.asarray(ej_inst.GetScalesAttr().Get(), dtype=np.float32)
        self.assertEqual(ej_pos.shape, (72, 3))
        self.assertGreater(float(ej_pos[:, 2].max()), 1.0, "Ballistic snow arc must rise well above chute nozzle")
        self.assertGreaterEqual(float(ej_sc[:, 0].min()), 0.027)
        self.assertLessEqual(float(ej_sc[:, 0].max()), 0.063)

        # Verify ChuteNozzle prim is respected via ComputeLocalToWorldTransform (zero XformCommonAPI warnings!)
        nozzle_path = "/World/Robot/CleaningAttachment/DischargeChute/ChuteNozzle"
        nz_prim = stage.GetPrimAtPath(nozzle_path)
        if not nz_prim.IsValid():
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                nz = UsdGeom.Xform.Define(stage, nozzle_path)
                nz.AddTranslateOp().Set(Gf.Vec3d(0.14, 0.0, 0.56))
                nz.AddRotateYOp().Set(12.0)
        nz_world = ctrl._compute_chute_nozzle_world_xyz(stage)
        self.assertGreater(nz_world[2], 0.90)
        ctrl.step(0.08, stage=stage)
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.inherited)

        # Immediately hides EjectaParticles when switching to turn-in-place, stop, indoor_vacuum, or safe_stop
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.0, "wz": 1.0})
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 1.15, "wz": 0.0})
        ctrl.step(0.08, stage=stage)
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.inherited)
        ctrl.handle_command({"cmd": "set_attachment", "attachment_type": "indoor_vacuum"})
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)
        ctrl.handle_command({"cmd": "set_attachment", "attachment_type": "snow_plow_auger"})
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "turbo", "active": True})
        for _ in range(3):
            ctrl.step(0.08, stage=stage)
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.inherited)
        ctrl.handle_command({"cmd": "safe_stop"})
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)
        ctrl.handle_command({"cmd": "clear_safe_stop"})

        # 5. Reset restores H == H0 identically (controller + USD mesh) and restores cleared targets!
        ctrl.handle_command({"cmd": "clear_target", "target_id": "snow_01"})
        self.assertEqual(
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Targets/snow_01")).ComputeVisibility(),
            UsdGeom.Tokens.invisible,
        )
        r_rst = ctrl.handle_command({"cmd": "reset_snow_blanket"})
        self.assertTrue(r_rst["ok"])
        self.assertEqual(r_rst["tiles_restored"], total_verts)
        self.assertEqual(r_rst["targets_restored"], 11)
        self.assertEqual(
            r_rst["snow_blanket"],
            {"total": total_verts, "cleared": 0, "pct": 0.0, "snow_cut_m3": 0.0, "piles_m3": 0.0},
        )
        self.assertTrue(np.allclose(ctrl._snow_H, H0_copy, atol=1e-6))
        usd_H_rst = np.asarray(surf_mesh.GetPointsAttr().Get(), dtype=np.float32)[:, 2].reshape(113, 161)
        self.assertTrue(np.allclose(usd_H_rst, H0_copy, atol=1e-5))
        self.assertEqual(
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Targets/snow_01")).ComputeVisibility(),
            UsdGeom.Tokens.inherited,
        )

        # 6. snow_plow mode carves clean track AND builds real lateral snow berms alongside edges (no airborne ejecta!)
        ctrl.teleport_to_pose(stage, -16.0, -1.0, 0.0)
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_plow", "active": True, "chute_angle_deg": 0.0})
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 1.15, "wz": 0.0})
        ix_b = int(round((-14.5 - ctrl._snow_x_min) / ctrl._snow_step_m))
        iy_c = int(round((-1.0 - ctrl._snow_y_min) / ctrl._snow_step_m))
        iy_bl = int(round((-1.0 + 0.78 - ctrl._snow_y_min) / ctrl._snow_step_m))
        iy_br = int(round((-1.0 - 0.78 - ctrl._snow_y_min) / ctrl._snow_step_m))
        h_bl_0, h_br_0 = float(ctrl._snow_H[iy_bl, ix_b]), float(ctrl._snow_H[iy_br, ix_b])

        for _ in range(25):
            ctrl.step(0.08, stage=stage)

        self.assertLessEqual(float(ctrl._snow_H[iy_c, ix_b]), -0.02, "snow_plow center track must be cleanly cut")
        self.assertGreater(float(ctrl._snow_H[iy_bl, ix_b]), h_bl_0 + 0.02, "snow_plow must build left lateral berm")
        self.assertGreater(float(ctrl._snow_H[iy_br, ix_b]), h_br_0 + 0.02, "snow_plow must build right lateral berm")
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible, "snow_plow must NOT show airborne ejecta")
        self.assertGreater(ctrl.handle_command({"cmd": "get_state"})["snow_blanket"]["piles_m3"], 0.05)

        # 7. Driving over already-cleared ground (>0.25s with no snow cut) hides EjectaParticles automatically
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True})
        ctrl.teleport_to_pose(stage, -17.2, -10.8, 0.0)  # DOCK_WINTER bare cobblestone
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.50, "wz": 0.0})
        for _ in range(5):
            ctrl.step(0.10, stage=stage)
        self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible)

    def test_pedestrian_parked_outside_p1_and_returns_on_stop(self) -> None:
        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        # 1. Initially parked at [-7.2, 12.2, 0.0] (outside P1 y_max=11.4, EntranceLanding, bench_s3 & snow_09)
        st0 = ctrl.handle_command({"cmd": "get_state"})
        self.assertFalse(st0["pedestrian"]["running"])
        self.assertAlmostEqual(st0["pedestrian"]["position"][0], STREET_PLAZA_PED_PARK_POS[0], places=3)
        self.assertAlmostEqual(st0["pedestrian"]["position"][1], STREET_PLAZA_PED_PARK_POS[1], places=3)
        self.assertAlmostEqual(st0["pedestrian"]["position"][2], 0.0, places=3)
        self.assertGreater(st0["pedestrian"]["position"][1], 11.4)

        # Robot approaching snow_09 (-9.5, 7.8) must NOT be blocked by parked pedestrian!
        ctrl.teleport_to_pose(stage, -10.8, 7.8, 0.0)
        scan = ctrl.compute_lidar_scan(stage, force=True)
        self.assertFalse(scan["obstacle_detected"], "Parked Pedestrian01 must NOT block snow_09 clearing")

        # 2. start_pedestrian_patrol moves actor onto patrol waypoints
        r_start = ctrl.handle_command({"cmd": "start_pedestrian_patrol", "speed_mps": 1.1, "hold_s": 2.0})
        self.assertTrue(r_start["ok"] and r_start["running"])
        self.assertAlmostEqual(r_start["position"][0], -8.0, places=2)
        self.assertAlmostEqual(r_start["position"][1], 8.0, places=2)
        ctrl.step(0.5, stage=stage)
        self.assertGreater(ctrl._ped_pos[0], -8.0)

        # 3. stop_pedestrian_patrol returns actor cleanly to exact parking [-7.2, 12.2, 0.0]
        r_stop = ctrl.handle_command({"cmd": "stop_pedestrian_patrol"})
        self.assertTrue(r_stop["ok"] and not r_stop["running"])
        self.assertEqual(r_stop["phase"], "parked")
        self.assertAlmostEqual(r_stop["position"][0], STREET_PLAZA_PED_PARK_POS[0], places=3)
        self.assertAlmostEqual(r_stop["position"][1], STREET_PLAZA_PED_PARK_POS[1], places=3)
        ped_tr, ped_rot, *_ = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Actors/Pedestrian01")).GetXformVectors(0)
        self.assertAlmostEqual(float(ped_tr[0]), STREET_PLAZA_PED_PARK_POS[0], places=3)
        self.assertAlmostEqual(float(ped_tr[1]), STREET_PLAZA_PED_PARK_POS[1], places=3)
        self.assertAlmostEqual(float(ped_tr[2]), 0.0, places=3)
        self.assertAlmostEqual(float(ped_rot[2]), STREET_PLAZA_PED_PARK_YAW_DEG, places=1)

    def test_fast_4wd_limits_smooth_75deg_turn_and_yaw_none(self) -> None:
        _Gf, _Sdf, Usd, _UsdGeom, _UsdLux, UsdPhysics, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        # 1. Raised speed limits: vx <= 1.85, wz <= 2.40 + exact wheel joint angular velocity check
        r_fast = ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 1.85, "wz": 0.0})
        self.assertTrue(r_fast["ok"])
        self.assertAlmostEqual(r_fast["vx"], 1.85, places=3)
        fl_drv = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/World/Robot/Joints/FrontLeftWheelJoint"), "angular")
        self.assertAlmostEqual(float(fl_drv.GetTargetVelocityAttr().Get()), math.degrees(1.85 / 0.19), places=2)

        r_clamp = ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 3.5, "wz": 4.0})
        self.assertTrue(r_clamp["ok"])
        self.assertAlmostEqual(r_clamp["vx"], 1.85, places=3)
        self.assertAlmostEqual(r_clamp["wz"], 2.40, places=3)

        r_dtp = ctrl.handle_command(
            {"cmd": "drive_to_pose", "x": -10.0, "y": -4.5, "yaw_deg": None, "max_speed_mps": 2.5}
        )
        self.assertTrue(r_dtp["ok"])
        self.assertAlmostEqual(r_dtp["max_speed_mps"], 1.85, places=3)

        # 2. Smooth turning while driving when abs(err_deg) <= 75 deg (e.g. 60 deg -> vx > 0 AND wz > 0!)
        ctrl.teleport_to_pose(stage, -14.0, -4.5, 0.0)
        gx60 = -14.0 + 4.0 * math.cos(math.radians(60.0))
        gy60 = -4.5 + 4.0 * math.sin(math.radians(60.0))
        ctrl.handle_command({"cmd": "drive_to_pose", "x": gx60, "y": gy60, "yaw_deg": None, "max_speed_mps": 1.85})
        ctrl.step(0.05, stage=stage)
        self.assertGreater(ctrl.vx, 0.25, "At 60 deg heading error (<=75 deg), robot MUST turn smoothly in motion (vx > 0)")
        self.assertGreater(ctrl.wz, 0.50)

        # 3. Pivot in place ONLY when abs(err_deg) > 75 deg (e.g. 110 deg -> vx == 0 and brisk wz > 0!)
        ctrl.teleport_to_pose(stage, -14.0, -4.5, 0.0)
        gx110 = -14.0 + 4.0 * math.cos(math.radians(110.0))
        gy110 = -4.5 + 4.0 * math.sin(math.radians(110.0))
        ctrl.handle_command({"cmd": "drive_to_pose", "x": gx110, "y": gy110, "yaw_deg": None, "max_speed_mps": 1.85})
        ctrl.step(0.05, stage=stage)
        self.assertAlmostEqual(ctrl.vx, 0.0, places=5, msg="At 110 deg heading error (>75 deg), robot pivots in place")
        self.assertGreaterEqual(ctrl.wz, 1.5, "In-place pivot must use raised wz up to 2.40 rad/s")

        # 4. yaw_deg=None finishes immediately at dist <= pos_tol without spinning in place
        ctrl.teleport_to_pose(stage, -14.0, -4.5, 135.0)
        r_near = ctrl.handle_command(
            {"cmd": "drive_to_pose", "x": -13.9, "y": -4.5, "yaw_deg": None, "pos_tol_m": 0.22}
        )
        self.assertTrue(r_near["ok"])
        self.assertEqual(r_near["drive_status"], "reached")
        self.assertAlmostEqual(ctrl.pose[2], 135.0, places=1)

        ctrl.teleport_to_pose(stage, -15.0, -4.5, 30.0)
        ctrl.handle_command(
            {"cmd": "drive_to_pose", "x": -12.0, "y": -4.5, "yaw_deg": None, "max_speed_mps": 1.85, "pos_tol_m": 0.22}
        )
        for _ in range(80):
            ctrl.step(0.08, stage=stage)
            if ctrl._drive_status == "reached":
                break
        self.assertEqual(ctrl._drive_status, "reached")
        self.assertAlmostEqual(ctrl.wz, 0.0, places=4)
        self.assertLessEqual(math.hypot(ctrl.pose[0] - (-12.0), ctrl.pose[1] - (-4.5)), 0.25)

        # 5. Smooth Pure Pursuit hysteresis (near <0.9m pivots >50 deg, exits <25 deg) & pass_through=True
        ctrl.teleport_to_pose(stage, -14.0, -4.5, 0.0)
        gx_near = -14.0 + 0.70 * math.cos(math.radians(65.0))
        gy_near = -4.5 + 0.70 * math.sin(math.radians(65.0))
        ctrl.handle_command({"cmd": "drive_to_pose", "x": gx_near, "y": gy_near, "yaw_deg": None, "max_speed_mps": 1.25})
        ctrl.step(0.05, stage=stage)
        self.assertAlmostEqual(ctrl.vx, 0.0, places=4, msg="Near-goal error 65 deg (>50 deg) enters in-place pivot")
        self.assertTrue(ctrl._drive_pivoting)
        # Keep stepping until hysteresis exits (<25 deg) and robot finishes cleanly
        for _ in range(40):
            ctrl.step(0.08, stage=stage)
            if ctrl._drive_status == "reached":
                break
        self.assertEqual(ctrl._drive_status, "reached")

        # pass_through=True glides through intermediate snake waypoint without braking to 0.0
        ctrl.teleport_to_pose(stage, -16.0, -4.5, 0.0)
        r_pt = ctrl.handle_command(
            {"cmd": "drive_to_pose", "x": -13.0, "y": -4.5, "yaw_deg": None, "max_speed_mps": 1.25, "pass_through": True}
        )
        self.assertTrue(r_pt["ok"] and r_pt["pass_through"])
        for _ in range(60):
            ctrl.step(0.08, stage=stage)
            if ctrl._drive_status == "reached":
                break
        self.assertEqual(ctrl._drive_status, "reached")
        self.assertGreater(ctrl.vx, 0.30, "pass_through=True must keep forward cruise speed without braking to 0")
        # If no follow-up waypoint arrives, brief coast window safely decays speed back to 0
        for _ in range(5):
            ctrl.step(0.08, stage=stage)
        self.assertAlmostEqual(ctrl.vx, 0.0, places=4)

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
        self.assertIn("site_switch_callback=switch_cleaner_scene", src)

    def test_main_thread_command_queue_when_attach_kit_stream_true(self) -> None:
        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT, command_dispatch_timeout_s=1.5)

        captured_callbacks: dict[str, object] = {}

        class _FakeUpdateStream:
            def create_subscription_to_pop(self, fn, name: str = ""):
                captured_callbacks["on_update"] = fn
                return object()

        class _FakeEventDispatcher:
            def observe_event(self, event_name: str, on_event, observer_name: str = ""):
                captured_callbacks["on_closing"] = on_event
                return object()

        fake_app = types.SimpleNamespace(get_update_event_stream=lambda: _FakeUpdateStream())
        fake_ctx = types.SimpleNamespace(
            get_stage=lambda: stage,
            stage_event_name=lambda ev: f"stage:{ev}",
        )
        fake_carb_ed = types.SimpleNamespace(get_eventdispatcher=lambda: _FakeEventDispatcher())
        fake_carb = types.SimpleNamespace(eventdispatcher=fake_carb_ed)
        fake_omni_kit_app = types.SimpleNamespace(get_app=lambda: fake_app)
        fake_omni_kit = types.SimpleNamespace(app=fake_omni_kit_app)
        fake_omni_usd = types.SimpleNamespace(
            get_context=lambda: fake_ctx,
            StageEventType=types.SimpleNamespace(CLOSING="CLOSING"),
        )
        fake_omni_tl = types.SimpleNamespace(
            get_timeline_interface=lambda: types.SimpleNamespace(is_playing=lambda: False)
        )
        fake_omni = types.SimpleNamespace(kit=fake_omni_kit, usd=fake_omni_usd, timeline=fake_omni_tl)
        fake_modules = {
            "carb": fake_carb,
            "carb.eventdispatcher": fake_carb_ed,
            "omni": fake_omni,
            "omni.kit": fake_omni_kit,
            "omni.kit.app": fake_omni_kit_app,
            "omni.usd": fake_omni_usd,
            "omni.timeline": fake_omni_tl,
        }
        saved = {k: sys.modules.get(k) for k in fake_modules}
        sys.modules.update(fake_modules)
        try:
            tcp_info = ctrl.start_tcp_server(host="127.0.0.1", port=0, attach_kit_stream=True)
            self.assertTrue(tcp_info["ok"] and tcp_info["running"])
            self.assertTrue(ctrl._use_main_thread_queue)
            port = int(tcp_info["port"])

            exec_thread_ids: list[int] = []
            orig_handle = ctrl.handle_command

            def _wrapped_handle(req, *, allow_deferred: bool = False):
                exec_thread_ids.append(threading.get_ident())
                return orig_handle(req, allow_deferred=allow_deferred)

            ctrl.handle_command = _wrapped_handle  # type: ignore[method-assign]

            client_result: dict[str, object] = {}

            def _client_call() -> None:
                client_result["resp"] = send_tcp_command({"cmd": "set_lighting", "preset": "dusk"}, port=port, timeout_s=3.0)

            t_cli = threading.Thread(target=_client_call, daemon=True)
            t_cli.start()

            # Wait briefly until TCP handler enqueues command; MUST NOT execute on background thread!
            deadline = time.monotonic() + 1.5
            while ctrl._cmd_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(ctrl._cmd_queue.empty(), "TCP handler did not enqueue command to main-thread queue")
            self.assertEqual(exec_thread_ids, [], "USD command must NOT execute on background TCP thread")

            # Pump Kit _on_update on MAIN thread -> drains queue & wakes client
            on_update = captured_callbacks["on_update"]
            self.assertTrue(callable(on_update))
            on_update(types.SimpleNamespace(payload={"dt": 0.016}))

            t_cli.join(timeout=2.0)
            self.assertFalse(t_cli.is_alive())
            resp = client_result["resp"]
            self.assertTrue(resp["ok"])  # type: ignore[index]
            self.assertEqual(resp["preset"], "dusk")  # type: ignore[index]
            self.assertEqual(exec_thread_ids, [threading.main_thread().ident])

            # Verify timeout works cleanly when _on_update does NOT pump
            ctrl.command_dispatch_timeout_s = 0.15
            timeout_resp = send_tcp_command({"cmd": "ping"}, port=port, timeout_s=2.0)
            self.assertFalse(timeout_resp["ok"])
            self.assertIn("main_thread_dispatch_timeout", str(timeout_resp.get("error", "")))
        finally:
            ctrl.stop_tcp_server()
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_strict_interlock_auger_and_brushes_stop_when_stationary(self) -> None:
        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        # Stationary with snow_blower active=True requested -> strict interlock MUST block auger!
        r_deck = ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True})
        self.assertTrue(r_deck["ok"])
        self.assertFalse(r_deck["active"])
        st0 = ctrl.handle_command({"cmd": "get_state"})
        self.assertFalse(st0["attachment_active"])
        self.assertFalse(st0["modules"]["drive_base_moving"])
        self.assertFalse(st0["modules"]["attachment_interlock_ok"])
        self.assertFalse(st0["modules"]["attachment_active"])

        for _ in range(5):
            ctrl.step(0.10, stage=stage)
        self.assertEqual(ctrl._auger_angle_deg, 0.0, "SnowAuger MUST NOT spin when vx=0, wz=0")

        # Start driving -> interlock engages -> SnowAuger spins
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.40, "wz": 0.0})
        st_mov = ctrl.handle_command({"cmd": "get_state"})
        self.assertTrue(st_mov["modules"]["drive_base_moving"])
        self.assertTrue(st_mov["modules"]["attachment_interlock_ok"])
        self.assertTrue(st_mov["modules"]["attachment_active"])
        ctrl.step(0.15, stage=stage)
        self.assertGreater(ctrl._auger_angle_deg, 0.0)

        # Stop base -> SnowAuger MUST freeze immediately!
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.0, "wz": 0.0})
        frozen_auger = ctrl._auger_angle_deg
        st_stop = ctrl.handle_command({"cmd": "get_state"})
        self.assertFalse(st_stop["attachment_active"])
        self.assertFalse(st_stop["modules"]["attachment_active"])
        for _ in range(4):
            ctrl.step(0.15, stage=stage)
        self.assertAlmostEqual(ctrl._auger_angle_deg, frozen_auger, places=6)

        # Same strict interlock for indoor_vacuum side brushes
        ctrl.handle_command({"cmd": "set_attachment", "attachment_type": "indoor_vacuum"})
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "vacuum_turbo", "active": True})
        ctrl.step(0.20, stage=stage)
        self.assertEqual(ctrl._brush_angle_deg, 0.0, "Side brushes MUST NOT spin when stationary")
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.50, "wz": 0.0})
        ctrl.step(0.20, stage=stage)
        self.assertGreater(ctrl._brush_angle_deg, 0.0)
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 0.0, "wz": 0.0})
        frozen_brush = ctrl._brush_angle_deg
        ctrl.step(0.20, stage=stage)
        self.assertAlmostEqual(ctrl._brush_angle_deg, frozen_brush, places=6)

    def test_smooth_drive_to_pose_no_physx_double_write_and_90_ray_lidar(self) -> None:
        _Gf, _Sdf, Usd, UsdGeom, _UsdLux, UsdPhysics, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        # 1. Smooth drive_to_pose convergence + 90-ray LiDAR
        x0, y0 = ctrl.pose[0], ctrl.pose[1]
        resp = ctrl.handle_command({"cmd": "drive_to_pose", "x": x0 + 2.2, "y": y0 + 1.1, "yaw_deg": 25.0, "max_speed_mps": 0.6})
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["drive_status"], "driving")
        self.assertAlmostEqual(ctrl.pose[0], x0, places=3)

        steps_taken = 0
        for _ in range(180):
            ctrl.step(0.08, stage=stage)
            steps_taken += 1
            if ctrl._drive_status == "reached":
                break
        self.assertEqual(ctrl._drive_status, "reached")
        self.assertGreater(steps_taken, 5, "drive_to_pose must converge smoothly over multiple steps, not teleport")
        self.assertLessEqual(math.hypot(ctrl.pose[0] - (x0 + 2.2), ctrl.pose[1] - (y0 + 1.1)), 0.25)

        st = ctrl.handle_command({"cmd": "get_state"})
        self.assertEqual(len(st["lidar_points"]), 90)
        self.assertEqual(st["lidar_source"], "geometric_fallback")

        # Spawn a large_obstacle 0.85 m straight ahead -> LiDAR MUST detect obstacle < 1.2 m
        rad = math.radians(ctrl.pose[2])
        ox = ctrl.pose[0] + math.cos(rad) * 0.85
        oy = ctrl.pose[1] + math.sin(rad) * 0.85
        ctrl.handle_command({"cmd": "spawn_target", "target_id": "lidar_test_cone", "kind": "large_obstacle", "x": ox, "y": oy, "radius_m": 0.35})
        st_obs = ctrl.handle_command({"cmd": "get_state"})
        self.assertTrue(st_obs["obstacle_detected"])
        self.assertIsNotNone(st_obs["obstacle_distance_m"])
        self.assertLess(float(st_obs["obstacle_distance_m"]), 1.2)

        # 2. Dynamic PhysX mode: NEVER calls SetTranslate on /World/Robot while driving — ONLY sets DriveAPI!
        stage_phys = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl_phys = LiveCleanerController(stage=stage_phys, root=ROOT, physics_mode=True)
        root_before, *_ = UsdGeom.XformCommonAPI(stage_phys.GetPrimAtPath("/World/Robot")).GetXformVectors(0)
        ctrl_phys.handle_command({"cmd": "drive_to_pose", "x": -10.0, "y": -10.8, "yaw_deg": 0.0})
        ctrl_phys.step(0.05, stage=stage_phys)
        root_after, *_ = UsdGeom.XformCommonAPI(stage_phys.GetPrimAtPath("/World/Robot")).GetXformVectors(0)
        self.assertAlmostEqual(float(root_after[0]), float(root_before[0]), places=5)
        self.assertAlmostEqual(float(root_after[1]), float(root_before[1]), places=5)
        fl_drive = UsdPhysics.DriveAPI.Get(stage_phys.GetPrimAtPath("/World/Robot/Joints/FrontLeftWheelJoint"), "angular")
        self.assertNotEqual(float(fl_drive.GetTargetVelocityAttr().Get()), 0.0)

    def test_live_site_switch_callback_and_start_cleaner_async_reload(self) -> None:
        import start_cleaner

        _Gf, _Sdf, Usd, *_ = import_pxr()
        plaza_stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        campus_stage = Usd.Stage.Open(str(ROOT / "scenes" / "campus_hall.usda"))

        # 1. Verify LiveCleanerController invokes site_switch_callback on street_plaza <-> campus_hall
        called_sites: list[str] = []

        def _sync_cb(new_site: str) -> bool:
            called_sites.append(new_site)
            ctrl.set_stage(campus_stage if new_site == "campus_hall" else plaza_stage)
            return True

        ctrl = LiveCleanerController(stage=plaza_stage, root=ROOT, site_switch_callback=_sync_cb)
        # Same site does NOT unnecessarily reload stage
        r_same = ctrl.handle_command({"cmd": "set_site", "site_id": "street_plaza"})
        self.assertTrue(r_same["ok"] and not r_same["stage_reloaded"])
        self.assertEqual(called_sites, [])

        # Switch street_plaza -> campus_hall -> street_plaza invokes callback both times
        r_to_campus = ctrl.handle_command({"cmd": "set_site", "site_id": "campus_hall"})
        self.assertTrue(r_to_campus["ok"] and r_to_campus["stage_reloaded"])
        self.assertEqual(r_to_campus["attachment_type"], "indoor_vacuum")
        r_to_plaza = ctrl.handle_command({"cmd": "set_site", "site_id": "street_plaza"})
        self.assertTrue(r_to_plaza["ok"] and r_to_plaza["stage_reloaded"])
        self.assertEqual(r_to_plaza["attachment_type"], "snow_plow_auger")
        self.assertEqual(called_sites, ["campus_hall", "street_plaza"])

        # 2. Verify start_cleaner.switch_cleaner_scene obeys Isaac Sim 6.1 safety lifecycle
        lifecycle: list[str] = []
        current_stage_holder = {"stage": plaza_stage}
        attached_cams: list[str] = []
        viewport_obj = types.SimpleNamespace(camera_path="")

        class _FakeApp:
            async def next_update_async(self) -> None:
                lifecycle.append("frame")

        class _FakeTimeline:
            def __init__(self) -> None:
                self.playing = True

            def is_playing(self) -> bool:
                return self.playing

            def stop(self) -> None:
                self.playing = False
                lifecycle.append("timeline.stop")

            def play(self) -> None:
                self.playing = True
                lifecycle.append("timeline.play")

        class _FakeCtx:
            async def open_stage_async(self, path: str):
                lifecycle.append(f"open_stage:{Path(path).name}")
                current_stage_holder["stage"] = campus_stage if "campus_hall" in path else plaza_stage
                return True, ""

            def get_stage(self):
                return current_stage_holder["stage"]

        class _FakeCamera:
            def __init__(self, prim_path: str, resolution=(1280, 720), frequency: int = 10) -> None:
                self.prim_path = prim_path

            def initialize(self) -> None:
                attached_cams.append(self.prim_path)

        fake_tl = _FakeTimeline()
        fake_omni_kit_app = types.SimpleNamespace(get_app=lambda: _FakeApp())
        fake_omni_vp_util = types.SimpleNamespace(get_viewport_from_window_name=lambda: viewport_obj)
        fake_omni_vp = types.SimpleNamespace(utility=fake_omni_vp_util)
        fake_omni_kit = types.SimpleNamespace(app=fake_omni_kit_app, viewport=fake_omni_vp)
        fake_omni_tl = types.SimpleNamespace(get_timeline_interface=lambda: fake_tl)
        fake_omni_usd = types.SimpleNamespace(get_context=lambda: _FakeCtx())
        fake_omni = types.SimpleNamespace(kit=fake_omni_kit, timeline=fake_omni_tl, usd=fake_omni_usd)
        fake_isaac_cam = types.SimpleNamespace(Camera=_FakeCamera)
        fake_isaac_sensors = types.SimpleNamespace(camera=fake_isaac_cam)
        fake_isaac = types.SimpleNamespace(sensors=fake_isaac_sensors)
        fake_mods = {
            "carb": types.SimpleNamespace(log_warn=lambda _m: None),
            "omni": fake_omni,
            "omni.kit": fake_omni_kit,
            "omni.kit.app": fake_omni_kit_app,
            "omni.timeline": fake_omni_tl,
            "omni.usd": fake_omni_usd,
            "omni.kit.viewport": fake_omni_vp,
            "omni.kit.viewport.utility": fake_omni_vp_util,
            "isaacsim": fake_isaac,
            "isaacsim.sensors": fake_isaac_sensors,
            "isaacsim.sensors.camera": fake_isaac_cam,
        }
        saved_mods = {k: sys.modules.get(k) for k in fake_mods}
        old_ctrl_attr = getattr(sys, "_cleanbot_live_controller", None)
        sys.modules.update(fake_mods)
        setattr(sys, "_cleanbot_live_controller", ctrl)
        try:
            res = asyncio.run(start_cleaner.switch_cleaner_scene("campus_hall", wait_frames=10))
            self.assertTrue(res["ok"])
            self.assertEqual(res["site_id"], "campus_hall")
            self.assertEqual(res["cameras_attached"], ["floor", "front"])
            self.assertEqual(viewport_obj.camera_path, "/World/Review/Overview")
            self.assertTrue(fake_tl.playing)
            self.assertEqual(ctrl.site_id, "campus_hall")
            self.assertEqual(ctrl.attachment_type, "indoor_vacuum")

            # Verify exact Isaac Sim 6.1 safety order: timeline.stop -> >=10 frames -> open_stage -> timeline.play
            stop_idx = lifecycle.index("timeline.stop")
            open_idx = lifecycle.index("open_stage:campus_hall.usda")
            play_idx = lifecycle.index("timeline.play")
            self.assertLess(stop_idx, open_idx)
            self.assertGreaterEqual(lifecycle[stop_idx + 1 : open_idx].count("frame"), 10)
            self.assertLess(open_idx, play_idx)
            self.assertIn("/World/Robot/PerceptionDeck/Sensors/FrontCamera", attached_cams)
            self.assertIn("/World/Robot/PerceptionDeck/Sensors/FloorCamera", attached_cams)
        finally:
            setattr(sys, "_cleanbot_live_controller", old_ctrl_attr)
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_stage5_zero_e1_snow_slivers_and_zero_chute_nozzle_xform_warning(self) -> None:
        import os
        import tempfile
        from planner.coverage_planner import CoveragePlanner, load_robot_config, load_site_config

        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        # 1. Verify ZERO C++ USD stderr warnings from ChuteNozzle incompatible xform ops during stepping
        ctrl.teleport_to_pose(stage, -16.0, -4.0, 0.0)
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True, "chute_angle_deg": 62.0})
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": 1.15, "wz": 0.0})
        sys.stderr.flush()
        saved_fd2 = os.dup(2)
        with tempfile.TemporaryFile() as tmp_err:
            os.dup2(tmp_err.fileno(), 2)
            try:
                for _ in range(6):
                    nz_xyz = ctrl._compute_chute_nozzle_world_xyz(stage)
                    self.assertGreater(nz_xyz[2], 0.80)
                    ctrl.step(0.08, stage=stage)
                sys.stderr.flush()
            finally:
                os.dup2(saved_fd2, 2)
                os.close(saved_fd2)
            tmp_err.seek(0)
            captured_c_stderr = tmp_err.read().decode("utf-8", errors="replace")
        self.assertNotIn("incompatible xformable", captured_c_stderr)
        self.assertNotIn("ChuteNozzle", captured_c_stderr)

        # 2. Reset snow & run full 0.74 m E1 boustrophedon snake (15 rows; north row split safely around lamp_1)
        #    -> ZERO uncarved snow sliver vertices anywhere in E1 outside lamp_1's 0.90 m safety buffer!
        ctrl.handle_command({"cmd": "reset_snow_blanket"})
        site_cfg = load_site_config("street_plaza")
        robot_cfg = load_robot_config()
        planner = CoveragePlanner(site_cfg, robot_cfg, enabled_zone_ids=["E1"])
        planner.plan()
        stripes = planner.build_stripe_plan(start_xy=(-17.2, -10.8), reorder_cells=True)
        unique_row_ys = sorted({round(float(s["y"]), 3) for s in stripes})
        self.assertEqual(len(unique_row_ys), 15)
        self.assertEqual(len(stripes), 16)

        for seg in stripes:
            sx, sy = float(seg["start_x"]), float(seg["start_y"])
            ex, ey = float(seg["end_x"]), float(seg["end_y"])
            heading = float(seg["heading_deg"])
            chute = float(seg["chute_angle_deg"])
            ctrl.teleport_to_pose(stage, sx, sy, heading)
            ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True, "chute_angle_deg": chute})
            ctrl.handle_command({"cmd": "drive_to_pose", "x": ex, "y": ey, "yaw_deg": None, "max_speed_mps": 1.85})
            for _ in range(120):
                ctrl.step(0.08, stage=stage)
                if ctrl._drive_status == "reached":
                    break

        xs = ctrl._snow_x_min + np.arange(ctrl._snow_nx) * ctrl._snow_step_m
        ys = ctrl._snow_y_min + np.arange(ctrl._snow_ny) * ctrl._snow_step_m
        X, Y = np.meshgrid(xs, ys)
        lamp1_dx = np.maximum(0.0, np.abs(X - (-11.0)) - 0.3)
        lamp1_dy = np.maximum(0.0, np.abs(Y - 3.8) - 0.3)
        lamp1_keepout = np.hypot(lamp1_dx, lamp1_dy) < 0.90
        e1_mask = (X >= -18.0) & (X <= -7.5) & (Y >= -8.0) & (Y <= 3.0) & (~lamp1_keepout)
        uncarved = int(np.sum(e1_mask & (ctrl._snow_H > 0.005)))
        self.assertEqual(uncarved, 0, f"Found {uncarved} uncarved snow sliver vertices inside E1!")

    def test_stage5_crowd_five_pedestrians_flat_pavement_and_deep_snow_heightfield(self) -> None:
        import tempfile
        from build_street_plaza import build_street_plaza_stage
        from humanoid_actor import CROWD_ACTOR_IDS

        _Gf, _Sdf, Usd, UsdGeom, *_ = import_pxr()

        # 1. Build fresh street_plaza.usda in temp dir -> verify Pedestrian01..Pedestrian05 authored flat at z=0.0
        with tempfile.TemporaryDirectory() as td:
            out_usda = Path(td) / "street_plaza_stage5.usda"
            build_street_plaza_stage(out_path=out_usda)
            stage_built = Usd.Stage.Open(str(out_usda))
            for aid in CROWD_ACTOR_IDS:
                prim = stage_built.GetPrimAtPath(f"/World/Actors/{aid}")
                self.assertTrue(prim.IsValid(), f"Missing crowd actor prim {aid}")
                tr, *_ = UsdGeom.XformCommonAPI(prim).GetXformVectors(0)
                self.assertAlmostEqual(float(tr[2]), 0.0, places=3, msg=f"{aid} must stand flat at z=0.0")
                # Never inside north building/stairs (y >= 12.6) or dock (x < -15.2, y < -8.8)
                self.assertLess(float(tr[1]), 12.6)

            # 2. Test TCP :8227 commands spawn_crowd / clear_crowd / spawn_deep_snow / clear_deep_snow
            ctrl = LiveCleanerController(stage=stage_built, root=ROOT)
            tcp_info = ctrl.start_tcp_server(host="127.0.0.1", port=0, attach_kit_stream=False)
            port = int(tcp_info["port"])
            try:
                r_crowd = send_tcp_command(
                    {"cmd": "spawn_crowd", "count": 5, "zone_id": "E1", "speed_mps": 0.9, "hold_s": 2.0, "loop": True},
                    port=port,
                )
                self.assertTrue(r_crowd["ok"])
                self.assertEqual(r_crowd["crowd_count"], 5)
                self.assertEqual(len(r_crowd["pedestrians"]), 5)

                # Step crowd 30 frames -> all 5 pedestrians stay strictly on flat pavement z=0.0 and inside valid bounds
                for _ in range(30):
                    ctrl.step(0.12, stage=stage_built)
                st_c = send_tcp_command({"cmd": "get_state"}, port=port)
                self.assertEqual(st_c["crowd_count"], 5)
                self.assertEqual(len(st_c["pedestrians"]), 5)
                for aid in CROWD_ACTOR_IDS:
                    prim = stage_built.GetPrimAtPath(f"/World/Actors/{aid}")
                    tr, *_ = UsdGeom.XformCommonAPI(prim).GetXformVectors(0)
                    self.assertAlmostEqual(float(tr[2]), 0.0, places=3)
                    self.assertGreaterEqual(float(tr[0]), -18.5)
                    self.assertLessEqual(float(tr[0]), 18.5)
                    self.assertGreaterEqual(float(tr[1]), -11.0)
                    self.assertLessEqual(float(tr[1]), 12.4)

                # 3. Pedestrian < 1.4 m triggers immediate stop + hardware interlock disables auger AND EjectaParticles!
                p0 = st_c["pedestrians"][0]
                px0, py0 = float(p0["x"]), float(p0["y"])
                ctrl.teleport_to_pose(stage_built, px0 - 1.15, py0, 0.0)
                ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True, "chute_angle_deg": 60.0})
                ctrl.handle_command({"cmd": "drive_to_pose", "x": px0 + 2.0, "y": py0, "yaw_deg": None, "max_speed_mps": 1.15})
                ctrl.step(0.08, stage=stage_built)
                ctrl.step(0.08, stage=stage_built)
                ej_img = UsdGeom.Imageable(stage_built.GetPrimAtPath("/World/SnowField/EjectaParticles"))
                self.assertAlmostEqual(ctrl.vx, 0.0, places=3, msg="Robot must stop immediately at < 1.4 m from pedestrian")
                self.assertEqual(ej_img.ComputeVisibility(), UsdGeom.Tokens.invisible, "Interlock must disable EjectaParticles")

                r_clr_c = send_tcp_command({"cmd": "clear_crowd"}, port=port)
                self.assertTrue(r_clr_c["ok"])
                self.assertEqual(r_clr_c["crowd_count"], 0)
                self.assertEqual(r_clr_c["pedestrians"], [])

                # 4. spawn_deep_snow directly raises 161x113 heightfield (0.50 m drift & 0.95 m wall)
                H0_copy = ctrl._snow_H0.copy()
                r_drift = send_tcp_command(
                    {"cmd": "spawn_deep_snow", "kind": "drift", "x": -12.5, "y": -4.5, "depth_m": 0.50, "radius_m": 1.25},
                    port=port,
                )
                self.assertTrue(r_drift["ok"])
                self.assertAlmostEqual(float(r_drift["depth_m"]), 0.50, places=2)
                ix_d = int(round((-12.5 - ctrl._snow_x_min) / ctrl._snow_step_m))
                iy_d = int(round((-4.5 - ctrl._snow_y_min) / ctrl._snow_step_m))
                self.assertGreaterEqual(float(ctrl._snow_H[iy_d, ix_d]), 0.48)

                r_wall = send_tcp_command(
                    {"cmd": "spawn_deep_snow", "kind": "wall", "x": -10.0, "y": -1.5, "depth_m": 0.95, "radius_m": 1.40},
                    port=port,
                )
                self.assertTrue(r_wall["ok"])
                self.assertAlmostEqual(float(r_wall["depth_m"]), 0.95, places=2)
                ix_w = int(round((-10.0 - ctrl._snow_x_min) / ctrl._snow_step_m))
                iy_w = int(round((-1.5 - ctrl._snow_y_min) / ctrl._snow_step_m))
                self.assertGreaterEqual(float(ctrl._snow_H[iy_w, ix_w]), 0.90)

                st_ds = send_tcp_command({"cmd": "get_state"}, port=port)
                self.assertEqual(len(st_ds["deep_snow_hazards"]), 2)

                # clear_deep_snow restores heightfield cleanly
                r_clr_ds = send_tcp_command({"cmd": "clear_deep_snow"}, port=port)
                self.assertTrue(r_clr_ds["ok"])
                self.assertEqual(r_clr_ds["remaining"], 0)
                self.assertTrue(np.allclose(ctrl._snow_H, H0_copy, atol=1e-5))
            finally:
                ctrl.stop_tcp_server()

    def test_rtx_camera_attach_no_frequency10_per_camera_isolation_and_retry_after_cooldown(self) -> None:
        import start_cleaner

        # 1. Static regression check: neither start_cleaner.py nor live_scene_controller.py passes frequency=10
        for rel_path in ("tools/isaac/start_cleaner.py", "tools/isaac/live_scene_controller.py"):
            src = (ROOT / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("frequency=10", src, f"{rel_path} must not hardcode frequency=10 on Camera(...)")

        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))

        cam_calls: list[dict[str, object]] = []
        warn_logs: list[str] = []
        fail_state = {"front_fails": True, "left_fails": True}

        class _StrictCamera:
            def __init__(self, prim_path: str, resolution=(1280, 720), **kwargs) -> None:
                if "frequency" in kwargs and kwargs["frequency"] is not None:
                    raise RuntimeError(f"Camera must not set fixed frequency={kwargs['frequency']!r}")
                self.prim_path = prim_path
                self.resolution = resolution
                self.kwargs = dict(kwargs)
                cam_calls.append({"prim_path": prim_path, "resolution": resolution, "kwargs": dict(kwargs)})

            def initialize(self) -> None:
                if self.prim_path.endswith("/FrontCamera") and fail_state["front_fails"]:
                    raise RuntimeError("transient FrontCamera attach error")
                if self.prim_path.endswith("/LeftCamera") and fail_state["left_fails"]:
                    raise RuntimeError("transient LeftCamera attach error")

            def get_rgb(self):
                return np.full((self.resolution[1], self.resolution[0], 3), 128, dtype=np.uint8)

        fake_carb = types.SimpleNamespace(log_warn=lambda msg: warn_logs.append(str(msg)))
        fake_isaac_cam = types.SimpleNamespace(Camera=_StrictCamera)
        fake_isaac_sensors = types.SimpleNamespace(camera=fake_isaac_cam)
        fake_isaac = types.SimpleNamespace(sensors=fake_isaac_sensors)
        fake_mods = {
            "carb": fake_carb,
            "isaacsim": fake_isaac,
            "isaacsim.sensors": fake_isaac_sensors,
            "isaacsim.sensors.camera": fake_isaac_cam,
        }
        saved_mods = {k: sys.modules.get(k) for k in fake_mods}
        old_cams = getattr(sys, "_cleanbot_cameras", None)
        sys.modules.update(fake_mods)
        try:
            # 2. Per-camera try/except isolation in start_cleaner._attach_cleanbot_cameras:
            #    FrontCamera fails -> FloorCamera MUST still attach and carb.log_warn must fire!
            attached = start_cleaner._attach_cleanbot_cameras(stage)
            self.assertNotIn("front", attached)
            self.assertIn("floor", attached)
            self.assertTrue(any("front" in msg.lower() for msg in warn_logs))
            self.assertTrue(all(c["kwargs"].get("frequency") is None for c in cam_calls))

            # 3. CleanerCameraHttpServer._maybe_attach_live_rtx_camera must NOT permanently ban
            #    a camera after a transient attach error when frames == 0: retries after cooldown!
            setattr(sys, "_cleanbot_cameras", {})
            cam_calls.clear()
            warn_logs.clear()
            srv = CleanerCameraHttpServer(host="127.0.0.1", port=0, fps=10.0, rtx_attach_cooldown_s=0.05)

            # First attempt on front fails transiently -> returns None, logs warning, frames stay 0
            self.assertIsNone(srv._maybe_attach_live_rtx_camera("front", stage=stage))
            self.assertEqual(len(cam_calls), 1)
            self.assertEqual(srv.health()["cameras"]["front"]["frames"], 0)
            self.assertTrue(any("front" in msg.lower() for msg in warn_logs))

            # Immediate retry within cooldown is throttled (no tight-loop spam)
            fail_state["front_fails"] = False
            self.assertIsNone(srv._maybe_attach_live_rtx_camera("front", stage=stage))
            self.assertEqual(len(cam_calls), 1)

            # After cooldown elapses -> retries cleanly and attaches front without frequency=10
            time.sleep(0.07)
            cam_ok = srv._maybe_attach_live_rtx_camera("front", stage=stage)
            self.assertIsNotNone(cam_ok)
            self.assertEqual(len(cam_calls), 2)
            self.assertIn("front", getattr(sys, "_cleanbot_cameras", {}))
            self.assertTrue(all(c["kwargs"].get("frequency") is None for c in cam_calls))

            # Same non-permanent retry behavior for lazy side camera ('left')
            self.assertIsNone(srv._maybe_attach_live_rtx_camera("left", stage=stage))
            self.assertEqual(srv.health()["cameras"]["left"]["frames"], 0)
            fail_state["left_fails"] = False
            time.sleep(0.07)
            left_ok = srv._maybe_attach_live_rtx_camera("left", stage=stage)
            self.assertIsNotNone(left_ok)
            self.assertIn("left", getattr(sys, "_cleanbot_cameras", {}))
        finally:
            setattr(sys, "_cleanbot_cameras", old_cams)
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_reverse_escape_and_turn_away_on_front_static_obstacle(self) -> None:
        _Gf, _Sdf, Usd, *_ = import_pxr()
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "street_plaza.usda"))
        ctrl = LiveCleanerController(stage=stage, root=ROOT)

        # Place robot 0.80 m west of lamp_1 (-11.0, 3.8, w=0.6) facing East directly into lamp_1
        ctrl.teleport_to_pose(stage, -12.10, 3.8, 0.0)
        st_front = ctrl.handle_command({"cmd": "get_state"})
        self.assertTrue(st_front["obstacle_detected"], "LiDAR must detect lamp_1 straight ahead")
        self.assertIsNotNone(st_front["obstacle_distance_m"])
        self.assertLess(float(st_front["obstacle_distance_m"]), 1.15)

        # 1. Reverse escape set_robot_velocity(vx=-0.38) MUST NOT be blocked by front obstacle < 1.15 m
        #    and hardware interlock must keep auger/attachment OFF while reversing!
        ctrl.handle_command({"cmd": "set_cleaning_deck", "mode": "snow_blower", "active": True})
        r_rev = ctrl.handle_command({"cmd": "set_robot_velocity", "vx": -0.38, "wz": 0.0})
        self.assertTrue(r_rev["ok"])
        x_before = ctrl.pose[0]
        for _ in range(8):
            ctrl.feed_watchdog(arm=True)
            ctrl.step(0.10, stage=stage)
        self.assertAlmostEqual(ctrl.vx, -0.38, places=2)
        self.assertEqual(ctrl._drive_status, "manual")
        self.assertLess(ctrl.pose[0], x_before - 0.25, "Robot must physically back away from lamp_1")
        st_rev = ctrl.handle_command({"cmd": "get_state"})
        self.assertFalse(st_rev["attachment_active"], "Attachment/auger must stay OFF during reverse escape")

        # 2. Rear pedestrian (< 1.4 m behind robot) MUST still halt reverse motion safely
        ctrl.teleport_to_pose(stage, -12.10, 3.8, 0.0)
        ctrl._ped_running = True
        ctrl._ped_pos = [-13.10, 3.8, 0.0]  # 1.0 m directly behind robot
        ctrl.handle_command({"cmd": "set_robot_velocity", "vx": -0.38, "wz": 0.0})
        ctrl.step(0.10, stage=stage)
        self.assertEqual(ctrl._drive_status, "obstacle_waiting")
        self.assertAlmostEqual(ctrl.vx, 0.0, places=3)
        ctrl._ped_running = False
        ctrl._ped_pos = list(STREET_PLAZA_PED_PARK_POS)

        # 3. drive_to_pose with front static obstacle (< 1.15 m) and detour angle > 25 deg (<= 72 deg)
        #    MUST pivot in place (vx=0, wz!=0) instead of freezing wz_cmd=0.0!
        ctrl.teleport_to_pose(stage, -12.10, 3.8, 0.0)
        ctrl.handle_command({"cmd": "drive_to_pose", "x": -10.5, "y": 2.0, "yaw_deg": None, "max_speed_mps": 1.15})
        ctrl.step(0.08, stage=stage)
        self.assertEqual(ctrl._drive_status, "driving")
        self.assertAlmostEqual(ctrl.vx, 0.0, places=3)
        self.assertLess(ctrl.wz, -0.45, "Robot must pivot clockwise toward (-10.5, 2.0) away from lamp_1")

        # 4. drive_to_pose straight INTO lamp_1 (|yaw_err| <= 25 deg) still holds safely in obstacle_waiting
        ctrl.teleport_to_pose(stage, -12.10, 3.8, 0.0)
        ctrl.handle_command({"cmd": "drive_to_pose", "x": -9.0, "y": 3.8, "yaw_deg": None, "max_speed_mps": 1.15})
        ctrl.step(0.08, stage=stage)
        self.assertEqual(ctrl._drive_status, "obstacle_waiting")
        self.assertAlmostEqual(ctrl.vx, 0.0, places=3)
        self.assertAlmostEqual(ctrl.wz, 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
