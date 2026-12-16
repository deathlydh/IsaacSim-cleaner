"""3-Module CleanBot S1 OpenUSD Robot Builder (`scenes/cleanbot_s1.usda`).

Reads `robots/cleanbot_s1.json` and builds the modular Sim-to-Real CleanBot S1 assembly:
  - `/World/Robot` (`ArticulationRootAPI`, `attachment` USD variant set: `snow_plow_auger` | `indoor_vacuum`)
  - `/World/Robot/DriveBase` (4WD chassis + 4 articulated wheels `FrontLeftWheel`, `FrontRightWheel`,
    `RearLeftWheel`, `RearRightWheel` with `UsdPhysics.RevoluteJoint` + angular DriveAPI; prefers
    Clearpath Husky/Jackal CAD asset when `isaac_assets_root` is provided, automatically picks up
    `custom_glb_overrides` when present on disk, and uses Blender 5.0 `drive_base_shell.usdc` offline)
  - `/World/Robot/PerceptionDeck` (fixed to DriveBase; `LedStatusBar`, `SafetyBeacon`,
    `Sensors/Lidar360`, `Sensors/FrontCamera`, `Sensors/FloorCamera`, `Sensors/LeftCamera`,
    `Sensors/RightCamera`, `Sensors/IMU`)
  - `/World/Robot/CleaningAttachment` (fixed at front quick-hitch `[0.50, 0.0, 0.28]`; contains
    `SnowShell`, `SnowAuger`, `DischargeChute`, `PlowBlade`, `VacuumShell`, `LeftSideBrush`,
    `RightSideBrush`, with clean visibility toggling between `snow_plow_auger` and `indoor_vacuum`)
  - CPU PhysX scene (`enableGPUDynamics=False`, `broadphaseType='MBP'`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ISAAC_DIR = Path(__file__).resolve().parent
ROOT = ISAAC_DIR.parents[1]
for _p in (str(ROOT), str(ISAAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from usd_env import import_pxr
from usd_helpers import (
    define_pbr_material,
    ensure_cpu_physics_scene,
    export_stage_with_relative_paths,
    uv_box_mesh,
)

ROBOT_CFG_PATH = ROOT / "robots" / "cleanbot_s1.json"
DEFAULT_OUTPUT_USD = ROOT / "scenes" / "cleanbot_s1.usda"

VALID_ATTACHMENTS = ("snow_plow_auger", "indoor_vacuum")

SNOW_CHILD_NAMES = ("SnowShell", "SnowAuger", "DischargeChute", "PlowBlade")
VACUUM_CHILD_NAMES = ("VacuumShell", "LeftSideBrush", "RightSideBrush")

LED_COLOR_PALETTE: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "green": ((0.08, 0.92, 0.36), (0.12, 1.40, 0.55)),
    "cyan": ((0.08, 0.85, 0.98), (0.12, 1.35, 1.60)),
    "violet": ((0.56, 0.24, 0.96), (0.85, 0.36, 1.55)),
    "blue": ((0.12, 0.48, 0.98), (0.18, 0.72, 1.50)),
    "amber": ((0.98, 0.64, 0.06), (1.50, 0.92, 0.08)),
    "red": ((0.96, 0.12, 0.10), (1.60, 0.16, 0.14)),
}


def load_robot_config(cfg_path: Path = ROBOT_CFG_PATH) -> dict[str, Any]:
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def camera_orientation_wxyz(pitch_deg: float = 0.0, yaw_deg: float = 0.0) -> tuple[float, float, float, float]:
    """Return local `(w, x, y, z)` quaternion for a USD Camera looking along `yaw_deg` pitched by `pitch_deg`.

    `yaw_deg = 0` looks along robot `+X` (Front/Floor); `+90` looks along `+Y` (Left); `-90` looks along `-Y` (Right).
    Positive `pitch_deg` tilts upward toward `+Z`; negative `pitch_deg` (e.g. `-20`, `-42`, `-15`) tilts downward.
    """
    half_p = math.radians(float(pitch_deg)) * 0.5
    cp, sp = math.cos(half_p), math.sin(half_p)
    w2 = 0.5 * (cp - sp)
    x2 = 0.5 * (cp + sp)
    y2 = -0.5 * (cp + sp)
    z2 = -0.5 * (cp - sp)

    half_y = math.radians(float(yaw_deg)) * 0.5
    cy, sy = math.cos(half_y), math.sin(half_y)
    # Left-multiply by Z-axis yaw quaternion (cy, 0, 0, sy)
    return (
        cy * w2 - sy * z2,
        cy * x2 - sy * y2,
        cy * y2 + sy * x2,
        cy * z2 + sy * w2,
    )


def focal_length_for_hfov(hfov_deg: float, horizontal_aperture_mm: float = 36.0) -> float:
    half_rad = math.radians(max(10.0, min(160.0, float(hfov_deg))) * 0.5)
    return float(horizontal_aperture_mm) / (2.0 * math.tan(half_rad))


def resolve_module_asset_path(
    module_key: str,
    cfg: dict[str, Any],
    *,
    root: Path = ROOT,
    isaac_assets_root: str | None = None,
) -> dict[str, str]:
    """Resolve the active 3D asset reference for a robot module with strict override precedence:

    1. User custom GLB override from `robots/cleanbot_s1.json -> custom_glb_overrides` if present on disk.
    2. Preferred NVIDIA Isaac Sim CAD rover (`Clearpath Husky / Jackal`) for `drive_base` when
       `isaac_assets_root` is provided (e.g. from `get_assets_root_path()` inside live Isaac Sim).
    3. Offline Blender 5.0 industrial `.usdc` mesh under `assets/meshes/`.
    """
    overrides = cfg.get("custom_glb_overrides", {})
    override_rel = overrides.get(module_key)
    if override_rel:
        override_abs = (root / override_rel).resolve()
        if override_abs.is_file() and override_abs.stat().st_size > 0:
            return {
                "source": "custom_glb_override",
                "asset_path": override_abs.as_posix(),
                "relative_path": override_rel.replace("\\", "/"),
            }

    if module_key == "drive_base" and isaac_assets_root:
        preferred = cfg["modules"]["drive_base"].get("preferred_isaac_cad_assets", [])
        if preferred:
            base_url = isaac_assets_root.rstrip("/")
            cand = preferred[0]
            full_url = f"{base_url}{cand}" if cand.startswith("/") else f"{base_url}/{cand}"
            return {
                "source": "isaac_cad_asset",
                "asset_path": full_url,
                "relative_path": cand,
            }

    if module_key == "drive_base":
        rel = cfg["modules"]["drive_base"]["fallback_blender_mesh"]
    elif module_key == "perception_deck":
        rel = cfg["modules"]["perception_deck"]["fallback_blender_mesh"]
    elif module_key in cfg["modules"]["attachments"]:
        rel = cfg["modules"]["attachments"][module_key]["blender_mesh"]
    else:
        raise ValueError(f"Unknown CleanBot module key: {module_key!r}")

    abs_p = (root / rel).resolve()
    return {
        "source": "blender_usdc",
        "asset_path": abs_p.as_posix(),
        "relative_path": rel.replace("\\", "/"),
    }


def _add_asset_reference(prim: Any, asset_path: str) -> None:
    prim.GetReferences().AddReference(asset_path)


def _author_camera(
    stage: Any,
    prim_path: str,
    mount_xyz: tuple[float, float, float],
    pitch_deg: float,
    hfov_deg: float,
    resolution: tuple[int, int],
    *,
    yaw_deg: float = 0.0,
) -> Any:
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    cam = UsdGeom.Camera.Define(stage, prim_path)
    xf = UsdGeom.Xformable(cam)
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in mount_xyz]))
    qw, qx, qy, qz = camera_orientation_wxyz(pitch_deg, yaw_deg)
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))

    h_ap = 36.0
    w_px, h_px = int(resolution[0]), int(resolution[1])
    v_ap = h_ap * (float(h_px) / max(1.0, float(w_px)))
    focal = focal_length_for_hfov(hfov_deg, h_ap)

    cam.CreateProjectionAttr("perspective")
    cam.CreateHorizontalApertureAttr(h_ap)
    cam.CreateVerticalApertureAttr(v_ap)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 80.0))

    prim = cam.GetPrim()
    prim.CreateAttribute("cleaner:yawDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(yaw_deg))
    prim.CreateAttribute("cleaner:pitchDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(pitch_deg))
    prim.CreateAttribute("cleaner:hfovDeg", Sdf.ValueTypeNames.Double, custom=True).Set(float(hfov_deg))
    prim.CreateAttribute("cleaner:resolution", Sdf.ValueTypeNames.Int2, custom=True).Set(Gf.Vec2i(w_px, h_px))
    return cam


def author_cleanbot_into_stage(
    stage: Any,
    *,
    robot_root_path: str = "/World/Robot",
    cfg: dict[str, Any] | None = None,
    root: Path = ROOT,
    default_attachment: str | None = None,
    isaac_assets_root: str | None = None,
    spawn_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spawn_yaw_deg: float = 0.0,
) -> Any:
    """Author the full 3-module CleanBot S1 hierarchy into `stage` at `robot_root_path`."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    cfg = cfg or load_robot_config(root / "robots" / "cleanbot_s1.json")
    attachment = default_attachment or str(cfg.get("default_attachment_type", "snow_plow_auger"))
    if attachment not in VALID_ATTACHMENTS:
        raise ValueError(f"Unsupported attachment {attachment!r}; expected one of {VALID_ATTACHMENTS}")

    # Root Robot Xform + ArticulationRootAPI
    robot_xf = UsdGeom.Xform.Define(stage, robot_root_path)
    robot_api = UsdGeom.XformCommonAPI(robot_xf)
    robot_api.SetTranslate(Gf.Vec3d(*[float(v) for v in spawn_xyz]))
    robot_api.SetRotate(Gf.Vec3f(0.0, 0.0, float(spawn_yaw_deg)))

    robot_prim = robot_xf.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(robot_prim)
    robot_prim.AddAppliedSchema("PhysxArticulationAPI")
    robot_prim.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
    robot_prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int, custom=False).Set(16)
    robot_prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, custom=False).Set(4)
    robot_prim.CreateAttribute("physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float, custom=False).Set(0.005)

    overall = cfg["overall_dimensions_m"]
    robot_prim.CreateAttribute("cleaner:robotId", Sdf.ValueTypeNames.String, custom=True).Set(str(cfg["robot_id"]))
    robot_prim.CreateAttribute("cleaner:totalLengthM", Sdf.ValueTypeNames.Double, custom=True).Set(float(overall["total_length"]))
    robot_prim.CreateAttribute("cleaner:widthM", Sdf.ValueTypeNames.Double, custom=True).Set(float(overall["width"]))
    robot_prim.CreateAttribute("cleaner:heightM", Sdf.ValueTypeNames.Double, custom=True).Set(float(overall["height"]))
    robot_prim.CreateAttribute("cleaner:footprintRadiusM", Sdf.ValueTypeNames.Double, custom=True).Set(float(overall["footprint_radius_m"]))
    robot_prim.CreateAttribute("cleaner:activeAttachment", Sdf.ValueTypeNames.String, custom=True).Set(attachment)

    # Robot-local materials scope (for dynamic LED strip & beacon color overrides)
    mats_scope = f"{robot_root_path}/Materials"
    stage.DefinePrim(mats_scope, "Scope")
    led_mat = define_pbr_material(
        stage,
        f"{mats_scope}/LedStatusMat",
        diffuse_color=LED_COLOR_PALETTE["blue"][0],
        roughness=0.18,
        emissive_color=LED_COLOR_PALETTE["blue"][1],
    )
    beacon_mat = define_pbr_material(
        stage,
        f"{mats_scope}/SafetyBeaconMat",
        diffuse_color=LED_COLOR_PALETTE["amber"][0],
        roughness=0.16,
        emissive_color=LED_COLOR_PALETTE["amber"][1],
    )

    # Dedicated CPU PhysX tire friction material tuned for brisk 1.85 m/s drive & 2.20 rad/s skid-steer without tipping
    tire_phys_mat = UsdShade.Material.Define(stage, f"{mats_scope}/WheelTirePhysicsMat")
    tire_phys_api = UsdPhysics.MaterialAPI.Apply(tire_phys_mat.GetPrim())
    tire_phys_api.CreateStaticFrictionAttr(0.92)
    tire_phys_api.CreateDynamicFrictionAttr(0.76)
    tire_phys_api.CreateRestitutionAttr(0.01)
    tire_phys_mat.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    tire_phys_mat.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, custom=False).Set("average")
    tire_phys_mat.GetPrim().CreateAttribute("physxMaterial:restitutionCombineMode", Sdf.ValueTypeNames.Token, custom=False).Set("min")

    # ------------------------------------------------------------------
    # MODULE 1: DriveBase (Black 4WD CAD chassis + 4 articulated wheels)
    # ------------------------------------------------------------------
    db_cfg = cfg["modules"]["drive_base"]
    db_dims = db_cfg["dimensions_m"]
    db_path = f"{robot_root_path}/DriveBase"
    db_xf = UsdGeom.Xform.Define(stage, db_path)
    db_prim = db_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(db_prim)
    db_prim.AddAppliedSchema("PhysxRigidBodyAPI")
    db_prim.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float, custom=False).Set(0.06)
    db_prim.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float, custom=False).Set(0.30)
    db_prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(2.0)
    mass_api = UsdPhysics.MassAPI.Apply(db_prim)
    mass_api.CreateMassAttr(68.0)
    # Slightly rearward, low CoM counterbalances front attachment for zero tipping at 1.85 m/s & 2.20 rad/s
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(-0.04, 0.0, 0.22))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(4.6, 7.0, 7.8))
    db_prim.CreateAttribute("cleaner:moduleRole", Sdf.ValueTypeNames.String, custom=True).Set(str(db_cfg["role"]))

    db_asset = resolve_module_asset_path("drive_base", cfg, root=root, isaac_assets_root=isaac_assets_root)
    db_prim.CreateAttribute("cleaner:assetSource", Sdf.ValueTypeNames.String, custom=True).Set(db_asset["source"])
    db_prim.CreateAttribute("cleaner:preferredIsaacAssets", Sdf.ValueTypeNames.StringArray, custom=True).Set(
        list(db_cfg.get("preferred_isaac_cad_assets", []))
    )
    db_prim.CreateAttribute("cleaner:customGlbOverride", Sdf.ValueTypeNames.String, custom=True).Set(
        str(cfg["custom_glb_overrides"]["drive_base"])
    )

    db_vis = UsdGeom.Xform.Define(stage, f"{db_path}/Visuals")
    _add_asset_reference(db_vis.GetPrim(), db_asset["asset_path"])

    # Analytical CPU-friendly convexHull chassis collider box (no triangle-mesh warning on dynamic body)
    chassis_col = uv_box_mesh(
        stage,
        f"{db_path}/ChassisCollider",
        (0.0, 0.0, float(db_dims["z_bottom"]) + float(db_dims["height"]) * 0.5),
        (float(db_dims["length"]) * 0.94, float(db_dims["wheel_track_m"]) * 0.72, float(db_dims["height"]) * 0.90),
        None,
        solid=True,
    )
    UsdPhysics.MeshCollisionAPI.Apply(chassis_col.GetPrim()).CreateApproximationAttr("convexHull")
    UsdGeom.Imageable(chassis_col).MakeInvisible()

    # Front quick-hitch anchor prim
    hitch_xyz = tuple(float(v) for v in db_cfg["front_hitch_xyz_m"])
    hitch_xf = UsdGeom.Xform.Define(stage, f"{db_path}/FrontHitch")
    UsdGeom.XformCommonAPI(hitch_xf).SetTranslate(Gf.Vec3d(*hitch_xyz))

    # 4 Articulated 4WD Wheels + PhysX RevoluteJoints
    wb_half = float(db_dims["wheelbase_m"]) * 0.5  # 0.30
    wt_half = float(db_dims["wheel_track_m"]) * 0.5  # 0.34
    w_rad = float(db_dims["wheel_radius_m"])  # 0.19
    w_wid = float(db_dims["wheel_width_m"])   # 0.11
    wheel_mesh_path = (root / "assets" / "meshes" / "wheel_chained.usdc").resolve().as_posix()

    wheel_coords = {
        "FrontLeftWheel": (wb_half, wt_half, w_rad),
        "FrontRightWheel": (wb_half, -wt_half, w_rad),
        "RearLeftWheel": (-wb_half, wt_half, w_rad),
        "RearRightWheel": (-wb_half, -wt_half, w_rad),
    }

    joints_scope = f"{robot_root_path}/Joints"
    stage.DefinePrim(joints_scope, "Scope")

    for w_name in db_cfg["wheels"]:
        wx, wy, wz = wheel_coords[w_name]
        w_path = f"{db_path}/{w_name}"
        w_xf = UsdGeom.Xform.Define(stage, w_path)
        UsdGeom.XformCommonAPI(w_xf).SetTranslate(Gf.Vec3d(wx, wy, wz))
        w_prim = w_xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(w_prim)
        w_prim.AddAppliedSchema("PhysxRigidBodyAPI")
        w_prim.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float, custom=False).Set(0.05)
        w_mass = UsdPhysics.MassAPI.Apply(w_prim)
        w_mass.CreateMassAttr(6.5)
        w_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        w_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.09, 0.16, 0.09))

        w_vis = UsdGeom.Xform.Define(stage, f"{w_path}/Visuals")
        w_vis.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble).Set(0.0)
        _add_asset_reference(w_vis.GetPrim(), wheel_mesh_path)

        w_col = UsdGeom.Cylinder.Define(stage, f"{w_path}/Collider")
        w_col.CreateAxisAttr("Y")
        w_col.CreateRadiusAttr(w_rad)
        w_col.CreateHeightAttr(w_wid)
        w_col_prim = w_col.GetPrim()
        UsdPhysics.CollisionAPI.Apply(w_col_prim)
        w_col_prim.AddAppliedSchema("PhysxCollisionAPI")
        w_col_prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.02)
        w_col_prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
        UsdShade.MaterialBindingAPI.Apply(w_col_prim).Bind(
            tire_phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
        )
        UsdGeom.Imageable(w_col).MakeInvisible()

        # Revolute joint along Y axis with high-torque velocity DriveAPI for brisk CPU PhysX 4WD skid-steer
        j_path = f"{joints_scope}/{w_name}Joint"
        joint = UsdPhysics.RevoluteJoint.Define(stage, j_path)
        joint.CreateAxisAttr("Y")
        joint.CreateBody0Rel().SetTargets([Sdf.Path(db_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(w_path)])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(wx, wy, wz))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        j_prim = joint.GetPrim()
        j_prim.AddAppliedSchema("PhysxJointAPI")
        j_prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, custom=False).Set(0.05)
        j_prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(2000.0)
        drive = UsdPhysics.DriveAPI.Apply(j_prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateDampingAttr(240.0)
        drive.CreateStiffnessAttr(0.0)
        drive.CreateMaxForceAttr(1100.0)
        drive.CreateTargetVelocityAttr(0.0)

    # ------------------------------------------------------------------
    # MODULE 2: PerceptionDeck (Red armored sensor/ECU module)
    # ------------------------------------------------------------------
    pd_cfg = cfg["modules"]["perception_deck"]
    pd_dims = pd_cfg["dimensions_m"]
    pd_path = f"{robot_root_path}/PerceptionDeck"
    pd_xf = UsdGeom.Xform.Define(stage, pd_path)
    pd_prim = pd_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(pd_prim)
    pd_mass = UsdPhysics.MassAPI.Apply(pd_prim)
    pd_mass.CreateMassAttr(16.0)
    pd_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.64))
    pd_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.75, 1.15, 1.35))
    pd_prim.CreateAttribute("cleaner:moduleRole", Sdf.ValueTypeNames.String, custom=True).Set(str(pd_cfg["role"]))
    pd_prim.CreateAttribute("cleaner:interlockRule", Sdf.ValueTypeNames.String, custom=True).Set(str(pd_cfg["interlock_rule"]))

    pd_asset = resolve_module_asset_path("perception_deck", cfg, root=root)
    pd_prim.CreateAttribute("cleaner:assetSource", Sdf.ValueTypeNames.String, custom=True).Set(pd_asset["source"])
    pd_prim.CreateAttribute("cleaner:customGlbOverride", Sdf.ValueTypeNames.String, custom=True).Set(
        str(cfg["custom_glb_overrides"]["perception_deck"])
    )

    pd_vis = UsdGeom.Xform.Define(stage, f"{pd_path}/Visuals")
    _add_asset_reference(pd_vis.GetPrim(), pd_asset["asset_path"])

    # Fixed joint coupling PerceptionDeck to DriveBase
    pd_joint = UsdPhysics.FixedJoint.Define(stage, f"{joints_scope}/PerceptionDeckJoint")
    pd_joint.CreateBody0Rel().SetTargets([Sdf.Path(db_path)])
    pd_joint.CreateBody1Rel().SetTargets([Sdf.Path(pd_path)])
    pd_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.52))
    pd_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.52))

    # Live-controllable LED Status Bar (thin bar below Yarbo panoramic mask) & Compact Rear Safety Beacon
    led_bar = uv_box_mesh(
        stage,
        f"{pd_path}/LedStatusBar",
        (0.446, 0.0, 0.742),
        (0.008, 0.168, 0.013),
        led_mat,
        no_shadow=True,
    )
    led_bar.GetPrim().CreateAttribute("cleaner:ledColor", Sdf.ValueTypeNames.String, custom=True).Set("blue")

    beacon = UsdGeom.Cylinder.Define(stage, f"{pd_path}/SafetyBeacon")
    beacon.CreateAxisAttr("Z")
    beacon.CreateRadiusAttr(0.027)
    beacon.CreateHeightAttr(0.034)
    UsdGeom.XformCommonAPI(beacon).SetTranslate(Gf.Vec3d(-0.33, -0.115, 0.925))
    UsdShade.MaterialBindingAPI.Apply(beacon.GetPrim()).Bind(beacon_mat)

    # Sensors scope matching robots/cleanbot_s1.json exactly
    sensors = pd_cfg["sensors"]
    stage.DefinePrim(f"{pd_path}/Sensors", "Xform")

    # 360 LiDAR prim
    lidar_cfg = sensors["lidar_360"]
    lidar_xf = UsdGeom.Xform.Define(stage, f"{pd_path}/{lidar_cfg['prim_rel_path']}")
    UsdGeom.XformCommonAPI(lidar_xf).SetTranslate(Gf.Vec3d(*[float(v) for v in lidar_cfg["mount_xyz_m"]]))
    lp = lidar_xf.GetPrim()
    lp.CreateAttribute("cleaner:preferredCad", Sdf.ValueTypeNames.String, custom=True).Set(str(lidar_cfg["preferred_cad"]))
    lp.CreateAttribute("cleaner:rangeMinM", Sdf.ValueTypeNames.Double, custom=True).Set(float(lidar_cfg["range_min_m"]))
    lp.CreateAttribute("cleaner:rangeMaxM", Sdf.ValueTypeNames.Double, custom=True).Set(float(lidar_cfg["range_max_m"]))
    lp.CreateAttribute("cleaner:numRaysTelemetry", Sdf.ValueTypeNames.Int, custom=True).Set(int(lidar_cfg["num_rays_telemetry"]))

    # FrontCamera, FloorCamera & Flush Side Cameras (LeftCamera, RightCamera)
    for cam_key in ("front_camera", "floor_camera", "left_camera", "right_camera"):
        c_cfg = sensors.get(cam_key)
        if not c_cfg:
            continue
        _author_camera(
            stage,
            f"{pd_path}/{c_cfg['prim_rel_path']}",
            tuple(c_cfg["mount_xyz_m"]),
            float(c_cfg["pitch_deg"]),
            float(c_cfg["hfov_deg"]),
            tuple(c_cfg["resolution"]),
            yaw_deg=float(c_cfg.get("yaw_deg", 0.0)),
        )

    imu_xf = UsdGeom.Xform.Define(stage, f"{pd_path}/Sensors/IMU")
    UsdGeom.XformCommonAPI(imu_xf).SetTranslate(Gf.Vec3d(*[float(v) for v in sensors["imu"]["mount_xyz_m"]]))

    # ------------------------------------------------------------------
    # MODULE 3: CleaningAttachment (Violet swappable front L-unit)
    # ------------------------------------------------------------------
    att_path = f"{robot_root_path}/CleaningAttachment"
    att_xf = UsdGeom.Xform.Define(stage, att_path)
    att_prim = att_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(att_prim)
    att_mass = UsdPhysics.MassAPI.Apply(att_prim)
    att_mass.CreateMassAttr(24.0)
    att_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.58, 0.0, 0.26))
    att_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.6, 1.1, 1.8))
    att_prim.CreateAttribute("cleaner:mountType", Sdf.ValueTypeNames.String, custom=True).Set("front_quick_hitch_L_frame")
    att_prim.CreateAttribute("cleaner:activeAttachment", Sdf.ValueTypeNames.String, custom=True).Set(attachment)

    att_joint = UsdPhysics.FixedJoint.Define(stage, f"{joints_scope}/CleaningAttachmentJoint")
    att_joint.CreateBody0Rel().SetTargets([Sdf.Path(db_path)])
    att_joint.CreateBody1Rel().SetTargets([Sdf.Path(att_path)])
    att_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*hitch_xyz))
    att_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*hitch_xyz))

    # Config A: Snow Plow + Rotary Auger (Priority #1)
    snow_asset = resolve_module_asset_path("snow_plow_auger", cfg, root=root)
    snow_shell = UsdGeom.Xform.Define(stage, f"{att_path}/SnowShell")
    _add_asset_reference(snow_shell.GetPrim(), snow_asset["asset_path"])
    snow_shell.GetPrim().CreateAttribute("cleaner:assetSource", Sdf.ValueTypeNames.String, custom=True).Set(snow_asset["source"])
    snow_shell.GetPrim().CreateAttribute("cleaner:customGlbOverride", Sdf.ValueTypeNames.String, custom=True).Set(
        str(cfg["custom_glb_overrides"]["snow_plow_auger"])
    )

    auger_xf = UsdGeom.Xform.Define(stage, f"{att_path}/SnowAuger")
    auger_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.76, 0.0, 0.23))
    auger_xf.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble).Set(0.0)
    _add_asset_reference(auger_xf.GetPrim(), (root / "assets" / "meshes" / "snow_auger.usdc").resolve().as_posix())

    chute_xyz = tuple(
        float(v)
        for v in cfg["modules"]["attachments"]["snow_plow_auger"].get("chute_mount_xyz_m", [0.68, -0.22, 0.48])
    )
    chute_xf = UsdGeom.Xform.Define(stage, f"{att_path}/DischargeChute")
    chute_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*chute_xyz))
    chute_xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(-30.0)
    _add_asset_reference(chute_xf.GetPrim(), (root / "assets" / "meshes" / "snow_chute.usdc").resolve().as_posix())

    # Volumetric 3D snow throw plume child prim (strictly INVISIBLE by default; live controller enables during auger spin)
    plume_xf = UsdGeom.Xform.Define(stage, f"{att_path}/DischargeChute/SnowThrowPlume")
    _add_asset_reference(plume_xf.GetPrim(), (root / "assets" / "meshes" / "snow_throw_plume.usdc").resolve().as_posix())
    UsdGeom.Imageable(plume_xf).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    UsdGeom.PrimvarsAPI(plume_xf).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    plume_xf.GetPrim().CreateAttribute("cleaner:defaultHidden", Sdf.ValueTypeNames.Bool, custom=True).Set(True)

    blade_xf = UsdGeom.Xform.Define(stage, f"{att_path}/PlowBlade")
    blade_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.72, 0.0, 0.032))
    _add_asset_reference(blade_xf.GetPrim(), (root / "assets" / "meshes" / "plow_blade.usdc").resolve().as_posix())

    # Config B: Indoor Campus Vacuum (Module #2)
    vac_asset = resolve_module_asset_path("indoor_vacuum", cfg, root=root)
    vac_shell = UsdGeom.Xform.Define(stage, f"{att_path}/VacuumShell")
    _add_asset_reference(vac_shell.GetPrim(), vac_asset["asset_path"])
    vac_shell.GetPrim().CreateAttribute("cleaner:assetSource", Sdf.ValueTypeNames.String, custom=True).Set(vac_asset["source"])
    vac_shell.GetPrim().CreateAttribute("cleaner:customGlbOverride", Sdf.ValueTypeNames.String, custom=True).Set(
        str(cfg["custom_glb_overrides"]["indoor_vacuum"])
    )

    brush_mesh_path = (root / "assets" / "meshes" / "side_brush.usdc").resolve().as_posix()
    for b_name, by in (("LeftSideBrush", 0.31), ("RightSideBrush", -0.31)):
        b_xf = UsdGeom.Xform.Define(stage, f"{att_path}/{b_name}")
        b_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.82, by, 0.045))
        b_xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(0.0)
        _add_asset_reference(b_xf.GetPrim(), brush_mesh_path)

    # Clean USD variant set on `/World/Robot` toggling snow vs indoor vacuum visibility
    vset = robot_prim.GetVariantSets().AddVariantSet("attachment")
    for mode in VALID_ATTACHMENTS:
        vset.AddVariant(mode)
        vset.SetVariantSelection(mode)
        with vset.GetVariantEditContext():
            show_snow = mode == "snow_plow_auger"
            for name in SNOW_CHILD_NAMES:
                p = stage.GetPrimAtPath(f"{att_path}/{name}")
                if p and p.IsValid():
                    UsdGeom.Imageable(p).CreateVisibilityAttr().Set(
                        UsdGeom.Tokens.inherited if show_snow else UsdGeom.Tokens.invisible
                    )
            for name in VACUUM_CHILD_NAMES:
                p = stage.GetPrimAtPath(f"{att_path}/{name}")
                if p and p.IsValid():
                    UsdGeom.Imageable(p).CreateVisibilityAttr().Set(
                        UsdGeom.Tokens.inherited if not show_snow else UsdGeom.Tokens.invisible
                    )
            plume_p = stage.GetPrimAtPath(f"{att_path}/DischargeChute/SnowThrowPlume")
            if plume_p and plume_p.IsValid():
                UsdGeom.Imageable(plume_p).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            robot_prim.GetAttribute("cleaner:activeAttachment").Set(mode)
            att_prim.GetAttribute("cleaner:activeAttachment").Set(mode)
    vset.SetVariantSelection(attachment)
    return robot_prim


def set_robot_attachment(stage: Any, attachment_type: str, robot_root_path: str = "/World/Robot") -> None:
    """Switch active CleanBot S1 attachment (`snow_plow_auger` | `indoor_vacuum`) cleanly on an open stage."""
    _Gf, _Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    if attachment_type not in VALID_ATTACHMENTS:
        raise ValueError(f"Unsupported attachment {attachment_type!r}; expected one of {VALID_ATTACHMENTS}")
    robot = stage.GetPrimAtPath(robot_root_path)
    if not robot or not robot.IsValid():
        raise ValueError(f"Robot prim not found: {robot_root_path}")

    if robot.GetVariantSets().HasVariantSet("attachment"):
        robot.GetVariantSet("attachment").SetVariantSelection(attachment_type)

    att_path = f"{robot_root_path}/CleaningAttachment"
    show_snow = attachment_type == "snow_plow_auger"
    for name in SNOW_CHILD_NAMES:
        p = stage.GetPrimAtPath(f"{att_path}/{name}")
        if p and p.IsValid():
            UsdGeom.Imageable(p).CreateVisibilityAttr().Set(
                UsdGeom.Tokens.inherited if show_snow else UsdGeom.Tokens.invisible
            )
    for name in VACUUM_CHILD_NAMES:
        p = stage.GetPrimAtPath(f"{att_path}/{name}")
        if p and p.IsValid():
            UsdGeom.Imageable(p).CreateVisibilityAttr().Set(
                UsdGeom.Tokens.inherited if not show_snow else UsdGeom.Tokens.invisible
            )
    plume_p = stage.GetPrimAtPath(f"{att_path}/DischargeChute/SnowThrowPlume")
    if plume_p and plume_p.IsValid():
        UsdGeom.Imageable(plume_p).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    for prim_p in (robot_root_path, att_path):
        prim = stage.GetPrimAtPath(prim_p)
        if prim and prim.IsValid():
            attr = prim.GetAttribute("cleaner:activeAttachment")
            if attr:
                attr.Set(attachment_type)


def build_cleanbot_stage(
    *,
    root: Path = ROOT,
    out_path: Path = DEFAULT_OUTPUT_USD,
    default_attachment: str = "snow_plow_auger",
    isaac_assets_root: str | None = None,
) -> Path:
    """Build standalone `scenes/cleanbot_s1.usda` with portable relative asset paths."""
    _Gf, _Sdf, Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().documentation = "CleanBot S1 Modular 3-Module Autonomous Snow & Campus Robot (OpenUSD)."

    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    ensure_cpu_physics_scene(stage)

    author_cleanbot_into_stage(
        stage,
        robot_root_path="/World/Robot",
        root=root,
        default_attachment=default_attachment,
        isaac_assets_root=isaac_assets_root,
    )
    export_stage_with_relative_paths(stage, out_path, root)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_USD)
    parser.add_argument("--attachment", choices=VALID_ATTACHMENTS, default="snow_plow_auger")
    parser.add_argument("--isaac-assets-root", type=str, default=None)
    args = parser.parse_args()
    out = build_cleanbot_stage(
        root=ROOT,
        out_path=args.output,
        default_attachment=args.attachment,
        isaac_assets_root=args.isaac_assets_root,
    )
    print(f"Built CleanBot S1 OpenUSD: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
